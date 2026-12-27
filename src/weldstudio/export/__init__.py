"""Offline export API. Only first-party plugins are loaded on import."""
from .base import (
    ExportResult, PostProcessor, discover_plugins, export_program,
    get_plugin, list_plugins, register_plugin,
)
from .dual import (
    DualExportResult, DualTrajectoryIR, IRSyncEvent, build_dual_ir, export_dual_program, require_dual_exportable,
)
from .report import export_dual_report
from .ir import IRFrameRef, IRPoint, IRProcess, TrajectoryIR, build_ir
from .plugins import KukaKRL
from .plugins.fanuc_ls import FanucLS
from .plugins.abb_rapid import AbbRapid
from .plugins.yaskawa_inform import YaskawaInform

for _processor in (FanucLS, AbbRapid, YaskawaInform, KukaKRL):
    register_plugin(_processor)

__all__ = ["KukaKRL", "IRFrameRef", "IRPoint", "IRProcess", "TrajectoryIR", "build_ir",
           "ExportResult", "PostProcessor", "discover_plugins", "register_plugin",
           "get_plugin", "list_plugins", "export_program", "DualTrajectoryIR", "IRSyncEvent", "DualExportResult",
           "build_dual_ir", "require_dual_exportable", "export_dual_program", "export_dual_report"]
