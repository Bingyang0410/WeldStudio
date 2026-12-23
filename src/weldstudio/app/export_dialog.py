"""Desktop export uses the same default-deny gate as the offline API."""
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QLabel, QSpinBox,
)

from weldstudio.core.models import WeldError
from weldstudio.export import export_program, get_plugin, list_plugins
from weldstudio.export.ir import require_exportable
from weldstudio.export.report import export_report


class ProgramOptions(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("导出机器人程序")
        self.setMinimumWidth(440)
        layout = QFormLayout(self)
        self.plugins = QComboBox()
        for plugin in list_plugins():
            tag = "" if plugin.is_complete else "  ·  骨架"
            self.plugins.addItem(plugin.display_name+tag, plugin.plugin_id)
        self.mode = QComboBox()
        self.mode.addItem("笛卡尔 XYZWPR", "cartesian")
        self.mode.addItem("关节 JOINT", "joint")
        self.plugins.currentIndexChanged.connect(
            lambda: self.mode.setEnabled(self.plugins.currentData() == "fanuc_ls"))
        layout.addRow("后处理器", self.plugins)
        layout.addRow("点位模式", self.mode)
        self.uframe, self.utool = QSpinBox(), QSpinBox()
        for text, spin in (("UFRAME", self.uframe), ("UTOOL", self.utool)):
            spin.setRange(0, 99)
            spin.setValue(1)
            layout.addRow(text, spin)
        caution = QLabel("仅供离线审查，未经实体控制器验证，严禁直接上机。"
                         "默认用户系与世界系重合。请核对工装、坐标、构型和焊接计划表。")
        caution.setWordWrap(True)
        layout.addRow(caution)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("选择保存路径…")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)


def _ready(window):
    station = window.station
    if station.busy or station.timer.isActive():
        raise WeldError("ERR_EXPORT_UNSAFE", "整机扫描尚未完成")
    solved = station.solved
    require_exportable(solved)
    if solved.correction != window.correction or solved.correction_weld_ids != window.correction_weld_ids:
        raise WeldError("ERR_EXPORT_UNSAFE", "纠偏已更改，请重新规划")
    if solved.program != station.program:
        raise WeldError("ERR_EXPORT_UNSAFE", "程序已更改，请重新规划")
    return solved


def _save(window, path, extension, result):
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(extension)
    if path.suffix.lower() != extension:
        raise WeldError("ERR_EXPORT_OPTION", f"保存路径必须使用 {extension} 扩展名")
    dest = QSaveFile(str(path))
    if not dest.open(QIODevice.WriteOnly):
        raise OSError(dest.errorString())
    if dest.write(result.content) != len(result.content) or not dest.commit():
        raise OSError(dest.errorString())
    note = "  ".join(result.warnings)
    window.log(f"已导出 {result.display_name}    /    {len(window.station.solved.frames)} 点"
               f"    /    {path}    {note}")
    if not result.is_complete:
        window.log("骨架仅用于格式审查，严禁上机。")
    window.tabs.setCurrentIndex(0)
    return result


def write_program(window, path, plugin_id, **options):
    solved = _ready(window)
    if options.get("allow_unsafe", False) is not False:
        raise WeldError("ERR_EXPORT_UNSAFE", "桌面端仅允许导出已通过扫描的正式结果")
    options.setdefault("program_name", Path(path).stem)
    result = export_program(plugin_id, window.project, solved, **options)
    return _save(window, path, get_plugin(plugin_id).file_extension, result)


def write_report(window, path, fmt):
    solved = _ready(window)
    fmt = fmt or Path(path).suffix or "md"
    result = export_report(window.project, solved, fmt=fmt)
    return _save(window, path, Path(result.filename).suffix, result)


def program_dialog(window):
    _ready(window)
    dialog = ProgramOptions(window)
    if not dialog.exec():
        return
    plugin = get_plugin(dialog.plugins.currentData())
    ext = plugin.file_extension
    path = QFileDialog.getSaveFileName(window, "保存机器人程序", "WELD"+ext,
                                       f"{plugin.display_name} (*{ext})")[0]
    if path:
        options = dict(uframe_num=dialog.uframe.value(), utool_num=dialog.utool.value())
        if dialog.mode.isEnabled():
            options["pose_mode"] = dialog.mode.currentData()
        window.export_robot_program(path, plugin.plugin_id, **options)


def report_dialog(window):
    _ready(window)
    path, selected = QFileDialog.getSaveFileName(window, "导出工艺报表", "report",
                                                 "Markdown (*.md);;JSON (*.json);;CSV (*.csv)")
    if path:
        fmt = Path(path).suffix or next((x for x in ("md", "json", "csv") if "*."+x in selected), "md")
        window.export_process_report(path, fmt)
