"""One private project snapshot, solver and scene per worker."""
from copy import deepcopy
from dataclasses import dataclass
from threading import Event
from time import perf_counter

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot

from weldstudio.cad.importer import read_geometry
from weldstudio.correction import apply_correction
from weldstudio.robot import load_robot
from weldstudio.trajectory.diagnostics import AutoHealResult, auto_heal_plan
from weldstudio.trajectory.dual_plan import DualSolvedTrajectory, plan_dual_program
from weldstudio.trajectory.optimize import optimize_torch_angles
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.positioner_opt import optimize_positioner, PositionerOptimizationResult


@dataclass(frozen=True)
class AngleScan:
    weld_id: str
    angles: object
    elapsed: float
    solved: object


@dataclass(frozen=True)
class HealScan:
    source: tuple
    result: AutoHealResult


@dataclass(frozen=True)
class DualScan:
    solved: DualSolvedTrajectory


@dataclass(frozen=True)
class PositionerScan:
    source: tuple
    result: PositionerOptimizationResult


class ScanWorker(QObject):
    progress = Signal(int, int, int)
    heal_progress = Signal(int, str, int, int)
    finished = Signal(int, object)

    def __init__(self, version, project, program, axes, limits, correction=None, targets=None, optimize_id=None,
                 heal=False, dual_strategy=None, resolve_conflicts=True, boat=False, weave_strategy="native"):
        super().__init__()
        self.task_version = version
        self.weave_strategy = weave_strategy
        self.heal = heal
        self.boat = boat
        self.dual_strategy = dual_strategy
        self.resolve_conflicts = resolve_conflicts
        self.snapshot = deepcopy((project, program, axes, limits, correction, targets, optimize_id))
        self.stop = Event()

    def cancel(self):
        # A queued slot cannot run while the worker is inside plan_program.
        self.stop.set()

    @Slot()
    def run(self):
        v = self.task_version
        try:
            project, program, axes, limits, correction, targets, optimize_id = self.snapshot
            if self.boat:
                model = project.robots[0]
                kin = load_robot(model, project.assets)
                result = optimize_positioner(
                    project, model, kin, joint_limits=limits, cancel_check=self.stop.is_set,
                    progress_cb=lambda n, total: self.progress.emit(v, n, total))
                self.finished.emit(v, PositionerScan((project, axes, limits, correction, targets), result))
                return
            if self.dual_strategy is not None:
                chains = [load_robot(r, project.assets) for r in project.robots]
                fixed = {p.id: axes[p.id] for p in project.positioners
                         if axes[p.id] != tuple(a.home for a in p.axes)}
                solved = plan_dual_program(
                    project, chains, strategy=self.dual_strategy, resolve_conflicts=self.resolve_conflicts,
                    positioner_joints=fixed, joint_limits={project.robots[0].id: limits},
                    cancel_check=self.stop.is_set, progress_cb=lambda n, total: self.progress.emit(v, n, total))
                self.finished.emit(v, DualScan(solved))
                return
            model = next(r for r in project.robots if r.id == program.robot_id)
            kin = load_robot(model, project.assets)
            # Home is the automatic position in the station panel. A manually
            # moved slide stays fixed until the operator returns it to Home.
            planning_axes = dict(axes)
            for pos in project.positioners:
                if (pos.carries_robot == model.id and pos.kind == "linear_track"
                        and axes.get(pos.id) == tuple(a.home for a in pos.axes)):
                    planning_axes.pop(pos.id)
            if self.heal:
                # No native geometry, viewer or numerical chain is shared with the UI.
                geometry = {}
                for part in project.parts:
                    if self.stop.is_set():
                        break
                    geometry[part.id] = read_geometry(part)
                result = auto_heal_plan(
                    project, model, kin, geometry=geometry, positioner_joints=planning_axes, joint_limits=limits,
                    correction=correction, correction_weld_ids=targets, cancel_check=self.stop.is_set,
                    progress_cb=lambda label, n, total: self.heal_progress.emit(v, label, n, total))
                self.finished.emit(v, HealScan((project, axes, limits, correction, targets), result))
                return
            welds = {w.id: w for w in project.welds}
            ordered = [welds[s.weld_id] for s in program.segments
                       if s.phase == "weld" and s.pass_index in (None, 0)]
            start = perf_counter()
            if optimize_id:
                source = apply_correction(project, correction, weld_ids=targets) if correction else project
                weld = next(w for w in source.welds if w.id == optimize_id)
                arm = next(r for r in source.robots if r.id == model.id)
                angles = optimize_torch_angles(source, arm, kin,
                                               weld, positioner_joints=planning_axes, joint_limits=limits,
                                               cancel_check=self.stop.is_set)
                if not angles.feasible:
                    self.finished.emit(v, AngleScan(optimize_id, angles, perf_counter()-start, None))
                    return
                welds[optimize_id].work_angle_deg = angles.work_angle_deg
                welds[optimize_id].travel_angle_deg = angles.travel_angle_deg
            result = plan_program(project, model, kin, ordered, program=program, use_rrt=True,
                                  weave_strategy=self.weave_strategy,
                                  correction=correction, correction_weld_ids=targets,
                                  positioner_joints=planning_axes, joint_limits=limits,
                                  cancel_check=self.stop.is_set,
                                  progress_cb=lambda n, total: self.progress.emit(v, n, total))
            if optimize_id:
                result = AngleScan(optimize_id, angles, perf_counter()-start, result)
        except Exception as exc:
            result = RuntimeError(f"{type(exc).__name__} · {exc}")
        self.finished.emit(v, result)


class ScanJobs(QObject):
    progress = Signal(int, int, int)
    heal_progress = Signal(int, str, int, int)
    finished = Signal(int, object)

    def __init__(self, parent):
        super().__init__(parent)
        self.current_version = 0
        self.jobs = {}
        self.cancelling = False

    def cancel(self):
        self.cancelling = True
        for worker in self.jobs.values():
            worker.cancel()

    def invalidate(self):
        self.cancel()
        self.current_version += 1
        self.cancelling = False

    def start(self, project, program, axes, limits, **options):
        self.invalidate()
        worker = ScanWorker(self.current_version, project, program, axes, limits, **options)
        thread = QThread(self)
        self.jobs[thread] = worker
        worker.moveToThread(thread)
        # A cancelled search can finish immediately. Start inside the event
        # loop so quit() cannot race its initialization.
        thread.started.connect(worker.run, Qt.QueuedConnection)
        worker.progress.connect(self._progress, Qt.QueuedConnection)
        worker.heal_progress.connect(self._heal_progress, Qt.QueuedConnection)
        worker.finished.connect(self._finished, Qt.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.DirectConnection)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._retire)
        thread.start()
        return self.current_version

    @Slot(int, int, int)
    def _progress(self, version, n, total):
        if version == self.current_version and not self.cancelling:
            self.progress.emit(version, n, total)

    @Slot(int, str, int, int)
    def _heal_progress(self, version, label, n, total):
        if version == self.current_version and not self.cancelling:
            self.heal_progress.emit(version, label, n, total)

    @Slot(int, object)
    def _finished(self, version, result):
        if version == self.current_version:
            self.finished.emit(version, result)

    @Slot()
    def _retire(self):
        thread = self.sender()
        # QThread.finished precedes native thread-local cleanup. Keep both
        # Python wrappers alive until Qt has completed deferred deletions.
        thread.wait()
        self.jobs.pop(thread, None)
        thread.deleteLater()

    def shutdown(self):
        self.invalidate()
        # quit is connected directly, so shutdown never depends on a main-thread slot.
        for thread in list(self.jobs):
            thread.wait()
