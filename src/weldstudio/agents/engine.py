"""Deterministic ready waves with isolated preparation branches and a single writer."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field, replace
from threading import Barrier, Condition, RLock, get_ident
from time import perf_counter

from . import nodes, review
from .models import AgentStepResult, StepStatus, SubStep, WorkflowPlan, WorkflowRun, timestamp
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
    if options.execution_mode not in ("auto", "gates", "step"):
        raise ValueError("未知工单执行模式")
    if type(options.review_process) is not bool:
        raise ValueError("工艺确认开关无效")
    if not isinstance(options.title, str) or len(options.title) > 100 or not options.title.isprintable():
        raise ValueError("工单名须在 100 个可显示字符以内")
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
        self._gate = self._payload = self._decision = None
        self._waiting = self._next = self._continuous = False

    def wait_for_review(self, gate_id, payload, emit):
        with self._condition:
            if self._cancelled:
                raise _Cancelled
            self._gate, self._payload, self._decision = gate_id, deepcopy(payload), None
        try:
            emit("review_required", gate=gate_id, payload=deepcopy(payload))
            with self._condition:
                self._condition.wait_for(lambda: self._cancelled or self._decision is not None)
                if self._cancelled:
                    raise _Cancelled
                return self._decision
        finally:
            with self._condition:
                self._gate = self._payload = self._decision = None

    def submit_review(self, decision):
        with self._condition:
            if self._cancelled or not self._gate or self._decision is not None:
                raise ValueError("当前没有等待提交的确认关卡")
            self._decision = review.validate(self._gate, self._payload, deepcopy(decision))
            self._condition.notify_all()

    def step_next(self):
        with self._condition:
            if self._waiting:
                self._next = True
                self._condition.notify_all()

    def switch_to_auto(self):
        with self._condition:
            self._continuous = True
            self._condition.notify_all()

    def wait_for_step(self, emit, wave):
        with self._condition:
            if self._cancelled or self._continuous:
                return
            self._waiting, self._next = True, False
        try:
            emit("step_waiting", wave=wave)
            with self._condition:
                self._condition.wait_for(lambda: self._cancelled or self._next or self._continuous)
                if not self._cancelled:
                    resumed = "auto" if self._continuous else "step"
                else:
                    return
            emit("step_resumed", mode=resumed)
        finally:
            with self._condition:
                self._waiting = self._next = False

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


_SUBTITLES = {
    "workstation": "识别工作站", "load_robot": "加载机器人模型", "load_cad": "加载 CAD 几何",
    "require_verified_scope": "核验全检状态及焊缝范围",
    "world_mesh": "计算世界网格", "auto_lay_flat_on_table": "工件放平贴台", "_contact": "复核承载面接触",
    "simulate_coarse_3d_scan": "多视角粗扫仿真", "solve_icp_correction": "点云配准",
    "apply_correction": "应用配准结果", "detect_fillets": "识别角焊缝", "detect_assembly_seams": "识别装配焊缝",
    "classify_project_welds": "焊位与端面包角分类", "simulate_laser_groove_ransac": "截面重建仿真",
    "order_welds": "焊缝排序", "assign_dual_welds": "双臂任务分配", "assess_gantry_reach": "检查可达包络",
    "compute_gantry_stationing": "计算导轨站位", "_fixed_coverage": "固定台可达性分析",
    "load_builtin_process_library": "读取工艺库", "preview_process_matches": "按板厚与焊位匹配工艺",
    "apply_process_matches": "绑定工艺与道次", "simulate_thermal_penetration": "线能量与熔深估算",
    "plan_program": "单臂整机规划", "plan_dual_program": "双臂联合规划", "auto_heal_plan": "自愈并复验",
    "export_program": "校验并生成程序", "export_dual_program": "校验并生成双臂程序",
    "export_report": "生成工艺报表", "export_dual_report": "生成双臂报表",
    "apply_weld_review": "应用人工焊缝清单", "apply_process_review": "应用人工工艺参数",
}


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
        name = record["function"]
        info = "  ".join(f"{k}={v}" for k, v in record["params"].items())
        sub = SubStep(_SUBTITLES.get(name, name), StepStatus.RUNNING, name, info)
        index = len(self.step.substeps)
        self.step.substeps.append(sub)
        self.emit("step_subprogress", self.step, index=index, substep=sub.to_dict())
        start = perf_counter()
        try:
            value = fn(*args, **kwargs)
            record["result"] = describe(value) if describe else "完成"
            sub.status = StepStatus.COMPLETED
        except Exception as exc:
            sub.status = StepStatus.FAILED
            sub.detail = record["error"] = str(exc) or "中断"
            raise
        finally:
            sub.duration_ms = record["elapsed_ms"] = _ms(start)
            self.emit("step_subprogress", self.step, index=index, substep=sub.to_dict())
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
        task.context = context
        task.metrics["merged"] = True


def _review(task, run, gate):
    step, ctx = task.step, task.context
    data = review.payload(task, gate)
    step.status = run.status = StepStatus.AWAITING_REVIEW
    start = perf_counter()
    try:
        decision = task.control.wait_for_review(
            gate, data, lambda kind, **kw: task.emit(kind, step, step_detail=step.to_dict(), **kw))
    finally:
        step.status = run.status = StepStatus.RUNNING
    waited = _ms(start)
    start = perf_counter()
    if gate == "weld_review":
        record = task.call(review.apply_weld_review, ctx.project, decision)
        task.metrics["enabled"] = record["after_count"]
        text = (f"人工确认焊缝 {record['before_count']} → {record['after_count']} 条，"
                f"已删除 {record['deleted_count']} 条，禁用 {len(record['excluded_ids'])} 条，"
                f"翻转 {len(record['flipped_weld_ids'])} 条")
        if record["deleted"]:
            text += "。删除清单 " + "、".join(item["name"] for item in record["deleted"])
    else:
        record = task.call(review.apply_process_review, ctx.project, task.metrics, decision)
        ctx.preparation = task.metrics["by_weld"]
        text = f"人工确认工艺 {len(record['approved_ids'])} 条，修改 {len(record['changes'])} 条"
    record.update(gate=gate, at=timestamp(), wait_ms=waited, summary=text)
    task.metrics["review"] = record
    task.note(text)
    run.reviews.append(record)
    step.timing.exec_ms += _ms(start)
    task.emit("review_applied", step, gate=gate, review=deepcopy(record))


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
    if options.execution_mode != "auto" and control is None:
        raise ValueError("人工确认或单步运行需传入 WorkflowControl，用于提交决定或取消工单")
    control = control or WorkflowControl()
    steps = {s.id: AgentStepResult(s.id, s.code, s.name, s.role_type) for batch in batches for s in batch}
    run = WorkflowRun(plan, plan.workstation_kind, plan.target_brand, plan.step_order, steps,
                      title=options.title.strip(), execution_mode=options.execution_mode)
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
        emit("run_started", plan=plan.to_dict(), title=run.title, execution_mode=run.execution_mode)

        def preview(task, stage):
            if on_event and not control.cancelled:
                # The receiver owns detached Python data only, never a live CAD handle or Qt object.
                solved = context.diagnostic_trajectory if stage == "solve" else None
                emit("stage_preview", task.step, stage=stage,
                     project=deepcopy(context.project), trajectory=deepcopy(solved))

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
            tail = tasks[-1]
            key = plan.keys[int(tail.step.code)]
            succeeded = all(t.step.status in (StepStatus.RUNNING, StepStatus.SKIPPED) for t in tasks)
            if key == "solve" and not succeeded and context.diagnostic_trajectory is not None:
                preview(tail, key)
            if succeeded and not control.cancelled:
                try:
                    if key in ("analyze", "identify", "sequence", "solve") or (
                            key == "register" and tail.step.status != StepStatus.SKIPPED):
                        preview(tail, key)
                    if options.execution_mode == "gates":
                        if key == "identify":
                            _review(tail, run, "weld_review")
                            preview(tail, "weld_review")
                        elif key == "recommend" and options.review_process:
                            _review(tail, run, "process_review")
                except Exception as exc:
                    tail.fail(exc)
            if batch[-1].code == plan.code("publish") and ready:
                try:
                    control.checkpoint(emit, seal=True)
                except _Cancelled:
                    ready[0].fail(_Cancelled())
            for task in tasks:
                if control.cancelled and task.step.status == StepStatus.RUNNING:
                    task.fail(_Cancelled())
                _archive(archive, task, starts[task.step.agent_id])
            if (options.execution_mode == "step" and key != "publish" and
                    all(t.step.status in (StepStatus.COMPLETED, StepStatus.WARNING, StepStatus.SKIPPED)
                        for t in tasks)):
                run.status = StepStatus.AWAITING_REVIEW
                control.wait_for_step(lambda kind, **kw: emit(kind, tail.step, **kw), [s.code for s in batch])
                run.status = StepStatus.RUNNING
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
