"""Offline export API. Only first-party plugins are loaded on import."""
from .base import (
    ExportResult, PostProcessor, discover_plugins, export_program,
    get_plugin, list_plugins, register_plugin,
)
from .ir import IRFrameRef, IRPoint, IRProcess, TrajectoryIR, build_ir
from .plugins.fanuc_ls import FanucLS
from .plugins.abb_rapid import AbbRapid
from .plugins.yaskawa_inform import YaskawaInform

for _processor in (FanucLS, AbbRapid, YaskawaInform):
    register_plugin(_processor)

__all__ = ["IRFrameRef", "IRPoint", "IRProcess", "TrajectoryIR", "build_ir",
           "ExportResult", "PostProcessor", "discover_plugins", "register_plugin",
           "get_plugin", "list_plugins", "export_program"]
