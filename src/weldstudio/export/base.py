"""Postprocessor registry. Discovery is explicit because entry points execute Python."""
from dataclasses import dataclass
from importlib import metadata
import re
from typing import Protocol

from weldstudio.core.models import WeldError
from .ir import TrajectoryIR, build_ir


@dataclass(frozen=True)
class ExportResult:
    plugin_id: str
    display_name: str
    filename: str
    content: bytes
    text: str
    encoding: str
    is_complete: bool
    warnings: tuple[str, ...]
    metadata: dict


class PostProcessor(Protocol):
    plugin_id: str
    display_name: str
    file_extension: str
    is_complete: bool

    def process(self, ir: TrajectoryIR, project, **options) -> ExportResult: ...


_plugins: dict[str, PostProcessor] = {}


def register_plugin(plugin):
    instance = plugin() if isinstance(plugin, type) else plugin
    key = getattr(instance, "plugin_id", "")
    if not (isinstance(key, str) and re.fullmatch(r"[a-z][a-z0-9_]*", key)
            and re.fullmatch(r"\.[a-zA-Z0-9]+", getattr(instance, "file_extension", ""))
            and isinstance(getattr(instance, "display_name", None), str)
            and type(getattr(instance, "is_complete", None)) is bool
            and callable(getattr(instance, "process", None))):
        raise WeldError("ERR_EXPORT_PLUGIN", "后处理器接口不完整")
    if key in _plugins:
        raise WeldError("ERR_EXPORT_PLUGIN", f"后处理器标识重复 {key}")
    _plugins[key] = instance
    return plugin


def discover_plugins(*, trusted=None):
    """Opt in to installed extensions. Pass trusted entry-point names to restrict loading."""
    failures = []
    try:
        entries = tuple(metadata.entry_points(group="weldstudio.postprocessors"))
    except Exception as exc:
        return (f"插件发现失败 {exc}",)
    for entry in entries:
        try:
            if trusted is None or entry.name in trusted:
                register_plugin(entry.load())
        except Exception as exc:
            failures.append(f"{getattr(entry, 'name', '?')} · {exc}")
    return tuple(failures)


def get_plugin(plugin_id) -> PostProcessor:
    if plugin_id not in _plugins:
        raise WeldError("ERR_UNKNOWN_PLUGIN", f"未知后处理器 {plugin_id}")
    return _plugins[plugin_id]


def list_plugins():
    return tuple(_plugins.values())


def export_program(plugin_id, project, solved, **options) -> ExportResult:
    plugin = get_plugin(plugin_id)
    ir_keys = ("program_name", "uframe_num", "utool_num", "allow_unsafe", "user_frame_matrix",
               "joint_speed_pct")
    ir = build_ir(project, solved, **{k: options.pop(k) for k in ir_keys if k in options})
    return _render(plugin, ir, project, **options)


def _render(plugin, ir, project, **options):
    result = plugin.process(ir, project, **options)
    if (not isinstance(result, ExportResult) or result.plugin_id != plugin.plugin_id
            or result.is_complete != plugin.is_complete or result.text.encode(result.encoding) != result.content):
        raise WeldError("ERR_EXPORT_PLUGIN", "后处理器返回值与注册声明或编码不一致")
    return result
