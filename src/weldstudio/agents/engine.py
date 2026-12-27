"""Deterministic ready waves with isolated preparation branches and a single writer."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field, replace
from threading import Barrier, Condition, RLock, get_ident
from time import perf_counter

from . import nodes
from .models import AgentStepResult, StepStatus, WorkflowPlan, WorkflowRun, timestamp
from .store import archive_run, encode, step_path


def _waves(specs):
    remaining = {s.id: s for s in specs}
    if not remaining or len(remaining) != len(specs) or len({s.code for s in specs}) != len(specs):
        raise ValueError("工作流为空或节点编号重复")
    for s in specs:
        if not set(s.deps) <= remaining.keys():
            raise ValueError(f"{s.id} 缺少前置依赖")
    batches = []
    while remaining:
        ready = [s for s in remaining.values() if remaining.keys().isdisjoint(s.deps)]
        if not ready:
            raise ValueError("工作流依赖成环")
        groups = {}
        for spec in sorted(ready, key=lambda s: (s.code, s.id)):
            groups.setdefault((spec.parallel_group, None if spec.parallel_group else spec.id), []).append(spec)
            del remaining[spec.id]
        batches.extend(groups.values())
    return batches


def topological_order(specs):
    return tuple(s.id for batch in _waves(tuple(specs)) for s in batch)


def _options(value):
    if isinstance(value, nodes.WorkflowOptions):
        return value
    return nodes.WorkflowOptions(**(value or {}))


def plan_workflow(project, options=None, *, profile=None):
    options = _options(options)
    kind, brand = nodes.workstation(project, options)
    mode = options.profile if profile is None else profile
    if mode not in ("core_8", "full_12"):
        raise ValueError("未知工单模式")
    specs = nodes.FULL_SPECS if mode == "full_12" else nodes.SPECS
    return WorkflowPlan(kind, brand, specs, topological_order(specs))


class _Cancelled(Exception):
    pass


class WorkflowControl:
    """Cooperative checkpoint control. A cancellation also releases a paused worker."""

    def __init__(self):
        self._condition = Condition()
        self._paused = self._announced = self._cancelled = self._sealed = False

    def pause(self):
        with self._condition:
            if not self._cancelled and not self._sealed:
                self._paused = True

    def resume(self):
        with self._condition:
            self._paused = False
            self._condition.notify_all()

    def cancel(self):
        with self._condition:
            if not self._sealed:
                self._cancelled = True
                self._condition.notify_all()

    @property
    def cancelled(self):
        with self._condition:
            return self._cancelled

    def checkpoint(self, emit, *, seal=False):
        while True:
            with self._condition:
                if self._cancelled:
                    raise _Cancelled
                if self._paused and self._announced:
                    self._condition.wait()
                    continue
                if self._paused == self._announced:
                    if seal:
                        self._sealed = True
                    return
                self._announced = self._paused
                event = "run_paused" if self._paused else "run_resumed"
            emit(event)


@dataclass
class _Context:
    project: object
    geometry: dict
    plan: WorkflowPlan
    options: nodes.WorkflowOptions
    chains: list = field(default_factory=list)
    assignment: dict = field(default_factory=dict)
    preparation: dict = field(default_factory=dict)
    solved: object = None
    diagnostic_trajectory: object = None  # for playback only, never read by the exporter

    def snapshot(self):
        # Only stock measurement reads CAD topology. Trimesh caches and
        # project edits are private. Neither branch mutates the native CAD.
        p = deepcopy(self.project)
        g = {key: replace(geo, mesh=geo.mesh.copy()) for key, geo in self.geometry.items()}
        return _Context(p, g, self.plan, replace(self.options, scan_points=None),
                        [replace(k, model=r) for k, r in zip(self.chains, p.robots, strict=True)])


def _ms(start):
    return 1000*(perf_counter()-start)


class _Task:
    def __init__(self, context, step, control, emit):
        self.context, self.step, self.control, self.emit = context, step, control, emit
        self.metrics = step.metrics
        self.options = context.options
        self.proposal = None

    @property
    def project(self):
        return self.context.project

    @property
    def geometry(self):
        return self.context.geometry

    def note(self, text):
        self.step.reasoning_trace.append(text)

    def warn(self, text):
        self.step.warnings.append(text)

    def cancelled(self):
        try:
            self.control.checkpoint(self.emit)
        except _Cancelled:
            return True
        return False

    def progress(self, current, total, message=""):
        self.emit("step_progress", self.step, current=current, total=total, message=message)
        self.control.checkpoint(self.emit)

    def call(self, fn, *args, params=None, describe=None, **kwargs):
        self.control.checkpoint(self.emit)
        record = dict(function=getattr(fn, "__name__", type(fn).__name__), params=params or {}, thread_id=get_ident())
        self.step.tool_calls.append(record)
        start = perf_counter()
        try:
            value = fn(*args, **kwargs)
            record["result"] = describe(value) if describe else "完成"
        except Exception as exc:
            record["error"] = str(exc) or "中断"
            raise
        finally:
            record["elapsed_ms"] = _ms(start)
        self.control.checkpoint(self.emit)
        return value

    def fail(self, exc):
        s = self.step
        if isinstance(exc, _Cancelled):
            s.status, s.summary = StepStatus.CANCELLED, "工单已取消"
        else:
            s.status = StepStatus.BLOCKED if s.code == self.context.plan.code("publish") else StepStatus.FAILED
            s.error = str(exc) or type(exc).__name__
            s.summary = s.summary or s.error
            self.note("节点拒绝继续。"+s.error)

    def execute(self, barrier=None):
        start = perf_counter()
        try:
            if barrier:
                self.metrics.update(worker_thread=get_ident(), started_s=start)
                barrier.wait(timeout=30)
                self.metrics["ready_s"] = perf_counter()
            self.progress(0, 1, "开始执行")
            handlers = nodes.FULL_HANDLERS if self.context.plan.profile == "full_12" else nodes.HANDLERS
            self.proposal = handlers[self.step.agent_id](self)
            self.control.checkpoint(self.emit)
        except Exception as exc:
            self.fail(exc)
        finally:
            if barrier:
                self.metrics["finished_s"] = perf_counter()
            self.step.timing.exec_ms = _ms(start)


def _join(tasks, context):
    """Merge the two isolated proposals into a private draft or discard both."""
    if any(t.step.status != StepStatus.RUNNING for t in tasks):
        for task in tasks:
            if task.step.status == StepStatus.RUNNING:
                task.warn("同组节点中断，本分支提案未合并")
        return
    draft = replace(context, project=deepcopy(context.project))
    for task in tasks:
        task.context = draft
        start = perf_counter()
        try:
            nodes.merge_preparation(task, task.proposal)
            task.metrics["merge_thread"] = get_ident()
        except Exception as exc:
            task.fail(exc)
            for other in tasks:
                if other is not task:
                    other.warn("并发提案合并失败，已整体撤销")
            return
        finally:
            task.step.timing.exec_ms += _ms(start)
    context.assignment, context.project = draft.assignment, draft.project
    context.preparation = draft.preparation
    for task in tasks:
        task.metrics["merged"] = True


def _archive(archive, task, started):
    s = task.step
    start = perf_counter()
    if s.status == StepStatus.RUNNING:
        s.status = StepStatus.WARNING if s.warnings else StepStatus.COMPLETED
    doc = s.to_dict()
    s.metrics, s.tool_calls = doc["metrics"], doc["tool_calls"]
    if s.metrics:
        chart = archive.artifact(f"metrics_{s.code}.json", encode(s.metrics), "chart_data", s.name)
        s.outputs.append(chart)
    if s.code == task.context.plan.code("publish") and s.status == StepStatus.COMPLETED:
        s.outputs.extend(archive.artifact(*item) for item in task.proposal)
    s.finished_at = timestamp()
    archive.step(s)
    s.timing.archive_ms = _ms(start)
    s.timing.total_ms = _ms(started)
    archive.step(s)  # include measured first write, excluding this timing update
    task.emit("step_finished", s, summary=s.summary, status=s.status.value, timing=s.timing.to_dict())


def run_workflow(project, geometry=None, *, options=None, base_dir=None, control=None, on_event=None,
                 on_workspace=None, stream_details=False, profile=None):
    """Run on a private project, returning a JSON-safe record only after atomic publication.

    Callbacks are serialized and may run on a preparation worker. Use a queued
    connection in event-driven callers. Control requests take effect at safe boundaries.
    With stream_details, events carry detached step records. The optional on_workspace
    callback takes ownership of (project, trajectory) only after archive publication.
    A rejected trajectory is for diagnostics only and retains its original status.
    """
    options = _options(options)
    if profile is not None:
        options = replace(options, profile=profile)
    plan = plan_workflow(project, options)
    batches = _waves(plan.steps)
    control = control or WorkflowControl()
    steps = {s.id: AgentStepResult(s.id, s.code, s.name, s.role_type) for batch in batches for s in batch}
    run = WorkflowRun(plan, plan.workstation_kind, plan.target_brand, plan.step_order, steps)
    start = perf_counter()
    if plan.profile == "full_12":
        run.safety_disclaimers.extend(nodes.SIMULATION_NOTES)
    context = _Context(deepcopy(project), dict(geometry or {}), plan, options)
    snapshot_ms = _ms(start)
    lock = RLock()

    def emit(kind, step=None, **data):
        if on_event:
            with lock:
                if stream_details and step and (kind == "step_finished" or
                                                (kind == "step_progress" and data.get("current", 0) <= 1)):
                    data["step"] = step.to_dict()
                on_event(dict(type=kind, run_id=run.run_id, at=timestamp(),
                              agent_id=step.agent_id if step else None, **data))

    run.status = StepStatus.RUNNING
    with archive_run(run, base_dir) as archive:
        emit("run_started", plan=plan.to_dict())
        for batch in batches:
            tasks, starts = [], {}
            for spec in batch:
                step = steps[spec.id]
                starts[spec.id] = start if spec.code == "00" else perf_counter()
                step.inputs = [step_path(steps[d]) for d in spec.deps] or ["project"]
                task = _Task(context, step, control, emit)
                tasks.append(task)
                if control.cancelled:
                    task.fail(_Cancelled())
                    continue
                bad = [d for d in spec.deps if steps[d].status in (StepStatus.FAILED, StepStatus.BLOCKED)]
                if bad:
                    step.status = StepStatus.BLOCKED
                    step.summary = step.error = "前置节点未通过，已阻断 "+", ".join(bad)
                    task.note(step.summary)
                    continue
                try:
                    control.checkpoint(emit)
                    step.status, step.started_at = StepStatus.RUNNING, timestamp()
                    emit("step_started", step, parallel_group=spec.parallel_group)
                    read = perf_counter()
                    step.inputs += [a.path for d in spec.deps for a in steps[d].outputs]
                    if len(batch) > 1:
                        task.context = context.snapshot()
                    step.timing.read_ms = _ms(read) + (snapshot_ms if spec.code == "00" else 0.)
                except Exception as exc:
                    task.fail(exc)
            ready = [t for t in tasks if t.step.status == StepStatus.RUNNING]
            if len(ready) == len(batch):
                if len(batch) > 1:
                    barrier = Barrier(len(tasks))
                    with ThreadPoolExecutor(max_workers=len(tasks), thread_name_prefix="weld-prep") as pool:
                        futures = [pool.submit(t.execute, barrier) for t in tasks]
                        for f in futures:
                            f.result()
                    _join(tasks, context)
                else:
                    ready[0].execute()
            elif ready:
                for task in ready:
                    task.step.status = StepStatus.BLOCKED
                    task.step.summary = task.step.error = "并发组未能完整启动"
            if batch[-1].code == plan.code("publish") and ready:
                try:
                    control.checkpoint(emit, seal=True)
                except _Cancelled:
                    ready[0].fail(_Cancelled())
            for task in tasks:
                if control.cancelled and task.step.status == StepStatus.RUNNING:
                    task.fail(_Cancelled())
                _archive(archive, task, starts[task.step.agent_id])
        if control.cancelled:
            run.status = StepStatus.CANCELLED
            emit("run_cancelled")
        elif any(s.status in (StepStatus.FAILED, StepStatus.BLOCKED) for s in steps.values()):
            run.status = StepStatus.FAILED
        else:
            run.status = StepStatus.COMPLETED
        run.lineage = nodes.lineage(context.project, run)
        a, b = run.node("assign").metrics, run.node("recommend").metrics

        def overlap_ms(key):
            end = min(a.get("finished_s", 0.), b.get("finished_s", 0.))
            return 1000*max(0., end-max(a.get(key, end), b.get(key, end)))

        run.summary = dict(verdicts=dict(Counter(w.verdict for w in run.lineage)), weld_count=len(run.lineage),
                           program_count=sum(f.kind == "program" for f in run.node("publish").outputs),
                           profile=plan.profile, plan_status=run.node("solve").metrics.get("plan_status", "NOT_CHECKED"),
                           parallel_overlap_ms=overlap_ms("started_s"),
                           post_barrier_overlap_ms=overlap_ms("ready_s"), elapsed_ms=_ms(start))
        run.finished_at = timestamp()
    if on_workspace and run.status != StepStatus.CANCELLED and context.diagnostic_trajectory is not None:
        on_workspace(context.project, context.diagnostic_trajectory)
    emit("run_finished", status=run.status.value, summary=deepcopy(run.summary))
    return run
