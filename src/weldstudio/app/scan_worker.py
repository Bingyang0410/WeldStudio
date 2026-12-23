"""One private project snapshot, solver and scene per worker."""
from copy import deepcopy
from dataclasses import dataclass
from threading import Event
from time import perf_counter

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot

from weldstudio.correction import apply_correction
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.optimize import optimize_torch_angles
from weldstudio.trajectory.plan import plan_program


@dataclass(frozen=True)
class AngleScan:
    weld_id: str
    angles: object
    elapsed: float
    solved: object


class ScanWorker(QObject):
    progress = Signal(int, int, int)
    finished = Signal(int, object)

    def __init__(self, version, project, program, axes, limits, correction=None, targets=None, optimize_id=None):
        super().__init__()
        self.task_version = version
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
            model = next(r for r in project.robots if r.id == program.robot_id)
            kin = load_urdf(model, project.assets)
            welds = {w.id: w for w in project.welds}
            ordered = [welds[s.weld_id] for s in program.segments
                       if s.phase == "weld" and s.pass_index in (None, 0)]
            start = perf_counter()
            if optimize_id:
                source = apply_correction(project, correction, weld_ids=targets) if correction else project
                weld = next(w for w in source.welds if w.id == optimize_id)
                arm = next(r for r in source.robots if r.id == model.id)
                angles = optimize_torch_angles(source, arm, kin,
                                               weld, positioner_joints=axes, joint_limits=limits,
                                               cancel_check=self.stop.is_set)
                if not angles.feasible:
                    self.finished.emit(v, AngleScan(optimize_id, angles, perf_counter()-start, None))
                    return
                welds[optimize_id].work_angle_deg = angles.work_angle_deg
                welds[optimize_id].travel_angle_deg = angles.travel_angle_deg
            result = plan_program(project, model, kin, ordered, program=program, use_rrt=True,
                                  correction=correction, correction_weld_ids=targets,
                                  positioner_joints=axes, joint_limits=limits,
                                  cancel_check=self.stop.is_set,
                                  progress_cb=lambda n, total: self.progress.emit(v, n, total))
            if optimize_id:
                result = AngleScan(optimize_id, angles, perf_counter()-start, result)
        except Exception as exc:
            result = RuntimeError(f"{type(exc).__name__} · {exc}")
        self.finished.emit(v, result)


class ScanJobs(QObject):
    progress = Signal(int, int, int)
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
        thread.started.connect(worker.run)
        worker.progress.connect(self._progress, Qt.QueuedConnection)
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

    @Slot(int, object)
    def _finished(self, version, result):
        if version == self.current_version:
            self.finished.emit(version, result)

    @Slot()
    def _retire(self):
        thread = self.sender()
        self.jobs.pop(thread, None)
        thread.deleteLater()

    def shutdown(self):
        self.invalidate()
        # quit is connected directly, so shutdown never depends on a main-thread slot.
        for thread in list(self.jobs):
            thread.wait()
