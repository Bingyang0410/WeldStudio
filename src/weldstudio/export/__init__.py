"""Offline export API. Only first-party plugins are loaded on import."""
from .base import (
    ExportResult, PostProcessor, discover_plugins, export_program,
    get_plugin, list_plugins, register_plugin,
)
from .ir import IRFrameRef, IRPoint, IRProcess, TrajectoryIR, build_ir
from .plugins.fanuc_ls import FanucLS
from .plugins.rapid_stub import RapidStub
from .plugins.yaskawa_stub import YaskawaStub

for _processor in (FanucLS, RapidStub, YaskawaStub):
    register_plugin(_processor)

__all__ = ["IRFrameRef", "IRPoint", "IRProcess", "TrajectoryIR", "build_ir",
           "ExportResult", "PostProcessor", "discover_plugins", "register_plugin",
           "get_plugin", "list_plugins", "export_program"]
