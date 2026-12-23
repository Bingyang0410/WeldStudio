"""Desktop export uses the same default-deny gate as the offline API."""
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QLabel, QSpinBox,
)

from weldstudio.core.models import WeldError
from weldstudio.export import export_program, get_plugin, list_plugins
from weldstudio.export.ir import require_exportable
from weldstudio.export.report import export_report


class ProgramOptions(QDialog):
    MODES = {
        "fanuc_ls": (("笛卡尔 XYZWPR", "cartesian"), ("关节 JOINT", "joint")),
        "abb_rapid": (("笛卡尔 ROBTARGET", "cartesian"), ("关节 JOINTTARGET", "joint")),
        "yaskawa_inform": (("笛卡尔 RECTAN", "cartesian"), ("脉冲 PULSE", "pulse")),
    }

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("导出机器人程序")
        self.setMinimumWidth(420)
        layout = QFormLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setVerticalSpacing(12)
        title = QLabel("导出机器人程序")
        title.setStyleSheet("font-size:18px; font-weight:600; color:#144565")
        layout.addRow(title)
        self.plugins = QComboBox()
        for plugin in list_plugins():
            tag = "" if plugin.is_complete else "  ·  骨架"
            self.plugins.addItem(plugin.display_name+tag, plugin.plugin_id)
        self.mode = QComboBox()
        layout.addRow("后处理器", self.plugins)
        layout.addRow("点位模式", self.mode)
        self.uframe, self.utool = QSpinBox(), QSpinBox()
        for text, spin in (("UFRAME", self.uframe), ("UTOOL", self.utool)):
            spin.setRange(0, 99)
            spin.setValue(1)
            layout.addRow(text, spin)
        self.ratio = QDoubleSpinBox()
        self.ratio.setDecimals(6)
        self.ratio.setRange(0.000001, 1e8)
        self.ratio.setValue(1000.)
        layout.addRow("脉冲 / 度", self.ratio)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color:#275372; background:#edf5fb; padding:10px")
        layout.addRow(self.note)
        caution = QLabel("仅供离线审查，未经实体控制器验证，严禁直接上机。")
        caution.setStyleSheet("color:#963d18; font-weight:600")
        caution.setWordWrap(True)
        layout.addRow(caution)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("选择保存路径…")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self.plugins.currentIndexChanged.connect(self.update_modes)
        self.mode.currentIndexChanged.connect(self.update_note)
        self.update_modes()

    def update_modes(self):
        key = self.plugins.currentData()
        modes = self.MODES.get(key, ())
        self.mode.clear()
        for title, value in modes:
            self.mode.addItem(title, value)
        self.mode.setEnabled(bool(modes))
        self.uframe.setEnabled(key != "yaskawa_inform")
        for widget in (self.uframe, self.utool):
            widget.setMinimum(1 if key == "abb_rapid" else 0)
        self.update_note()

    def update_note(self):
        key, mode = self.plugins.currentData(), self.mode.currentData()
        self.layout().setRowVisible(self.ratio, mode == "pulse")
        if mode == "pulse":
            note = "六轴共用脉冲比。请按实机核对减速比、零点与 ST1。逐轴标定请使用离线 API。"
        elif key == "yaskawa_inform":
            note = "请核对 BASE 与世界系、RCONF 构型、ST1 外轴和 ASF / AEF / WEV 工艺文件。"
        elif key == "abb_rapid":
            note = ("非焊段采用 MoveAbsJ，焊段保留 ArcL。" if mode == "joint" else "")
            note += "请核对工具负载、工件系、估算构型、外轴与 Arc 焊接计划表。"
        else:
            note = "默认用户系与世界系重合。请核对工装、坐标、构型和焊接计划表。"
        self.note.setText(note)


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
    summary = f"已导出 {result.display_name}    /    {len(window.station.solved.frames)} 点    /    {path}"
    window.log(summary+("\n                  "+note if note else ""))
    window.statusBar().showMessage(summary)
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
            if options["pose_mode"] == "pulse":
                options["pulses_per_deg"] = dialog.ratio.value()
        window.export_robot_program(path, plugin.plugin_id, **options)


def report_dialog(window):
    _ready(window)
    path, selected = QFileDialog.getSaveFileName(window, "导出工艺报表", "report",
                                                 "Markdown (*.md);;JSON (*.json);;CSV (*.csv)")
    if path:
        fmt = Path(path).suffix or next((x for x in ("md", "json", "csv") if "*."+x in selected), "md")
        window.export_process_report(path, fmt)
