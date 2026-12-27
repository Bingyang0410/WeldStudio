"""Qt boundary for the headless workflow. The thread owns only plain data."""
from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from weldstudio.agents import WorkflowControl, run_workflow


class AgentWorker(QThread):
    """Read result and workspace only after finished, never share native CAD with the GUI."""

    event = Signal(object)

    def __init__(self, project, *, options=None, base_dir=None, parent=None):
        super().__init__(parent)
        self.source, self.options = deepcopy((project, options))
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.control = WorkflowControl()
        self.result = self.workspace = self.error = None

    def _capture(self, project, trajectory):
        self.workspace = project, trajectory

    def run(self):
        try:
            self.result = run_workflow(self.source, options=self.options, base_dir=self.base_dir,
                                       control=self.control, on_event=self.event.emit,
                                       on_workspace=self._capture, stream_details=True)
        except Exception as exc:
            self.error = f"{type(exc).__name__} · {exc}"

    def pause(self):
        self.control.pause()

    def resume(self):
        self.control.resume()

    def submit_review(self, decision):
        self.control.submit_review(decision)

    def step_next(self):
        self.control.step_next()

    def switch_to_auto(self):
        self.control.switch_to_auto()

    def cancel(self):
        self.control.cancel()

    def shutdown(self):
        self.cancel()
        self.quit()
        self.wait()
