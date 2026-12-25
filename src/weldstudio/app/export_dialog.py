"""Desktop export uses the same default-deny gate as the offline API."""
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QLabel, QMessageBox, QSpinBox,
)

from weldstudio.core.models import WeldError
from weldstudio.export import (export_dual_program, export_dual_report, export_program, get_plugin,
                               list_plugins, require_dual_exportable)
from weldstudio.export.dual import DUAL_WARNING, SUFFIXES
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
        self.dual = parent.station.is_dual
        heading = "导出双臂成对程序" if self.dual else "导出机器人程序"
        self.setWindowTitle(heading)
        self.setMinimumWidth(420)
        layout = QFormLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setVerticalSpacing(12)
        title = QLabel(heading)
        title.setStyleSheet("font-size:18px; font-weight:600; color:#144565")
        layout.addRow(title)
        self.plugins = QComboBox()
        for plugin in list_plugins():
            if self.dual and plugin.plugin_id not in SUFFIXES:
                continue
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
        caution = QLabel(DUAL_WARNING if self.dual else "仅供离线审查，未经实体控制器验证，严禁直接上机。")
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
        if self.dual:
            protocol = {"fanuc_ls": "DO 脉冲与 WAIT DI，须核对脉宽与接收时序。",
                        "abb_rapid": "T_ROB1 和 T_ROB2 在 WaitSyncTask 屏障会合。",
                        "yaskawa_inform": "DOUT 与 WAIT IN，须配置复位或脉冲。"}[key]
            suffix = SUFFIXES[key]
            note = (f"输出成对文件 {suffix}1 和 {suffix}2。同步握手采用 {protocol}\n"
                    "无等待屏障时两臂并行，仍须验证共同启动与安全联锁。\n"+note)
        self.note.setText(note)


def _ready(window, *, opening=False):
    station = window.station
    if station.busy or station.timer.isActive():
        raise WeldError("ERR_EXPORT_UNSAFE", "整机扫描尚未完成")
    if station.is_dual:
        solved = station.dual_solved
        if not solved or solved.strategy != station.dual_strategy:
            raise WeldError("ERR_EXPORT_UNSAFE", "双臂尚未完成当前策略的联合扫描，请先按 F8")
        if opening:
            require_dual_exportable(window.display_project(), solved)
        return solved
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
    if window.station.is_dual:
        summary = (f"已导出双臂联合工艺报表    ·    {result.metadata['point_count']} 点"
                   f"    ·    同步屏障 {result.metadata['sync_count']} 个    /    {path}")
    else:
        summary = f"已导出 {result.display_name}    /    {len(window.station.solved.frames)} 点    /    {path}"
    window.log(summary+("\n                  "+note if note else ""))
    window.statusBar().showMessage(summary)
    if not result.is_complete:
        window.log("骨架仅用于格式审查，严禁上机。")
    window.tabs.setCurrentIndex(0)
    if window.project.active_setup_id:
        result = replace(result, filename=path.name)
    return result


def _setup_path(window, path):
    path = Path(path)
    key = window.project.active_setup_id
    if not key:
        return path
    suffix = "_"+key
    stem = path.stem
    if not stem.casefold().endswith(suffix.casefold()):
        stem += suffix
    return path.with_name(stem+path.suffix)


def _pair_paths(path, plugin_id):
    path = Path(path)
    ext = get_plugin(plugin_id).file_extension
    if path.suffix and path.suffix.lower() != ext:
        raise WeldError("ERR_EXPORT_OPTION", f"保存路径必须使用 {ext} 扩展名")
    return tuple(path.with_name(f"{path.stem}{SUFFIXES[plugin_id]}{i}{ext}") for i in (1, 2))


def _stage(path, content):
    dest = QSaveFile(str(path))
    dest.setDirectWriteFallback(False)
    if not dest.open(QIODevice.WriteOnly):
        raise OSError(dest.errorString())
    if dest.write(content) != len(content):
        dest.cancelWriting()
        raise OSError(dest.errorString())
    return dest


def _commit_pair(paths, files):
    """Stage both before publishing either. QSaveFile is atomic per file only."""
    for path in paths:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise OSError(f"双臂目标不是普通文件，未写入 {path}")
    first = paths[0]
    original = first.read_bytes() if first.exists() else None
    staged = []
    try:
        for path, result in zip(paths, files, strict=True):
            staged.append(_stage(path, result.content))
        if not staged[0].commit():
            raise OSError(staged[0].errorString())
        if not staged[1].commit():
            # A failed second rename must not leave an apparently valid mixed pair.
            if first.read_bytes() != files[0].content:
                raise OSError(f"成对提交失败，目标已被其他进程修改，请隔离检查 {first}")
            if original is None:
                first.unlink()  # only this invocation's newly created file
            else:
                backup = _stage(first, original)
                if not backup.commit():
                    raise OSError(f"恢复第一份程序失败，请隔离检查 {first}")
            raise OSError("第二份程序提交失败，已回滚第一份。"+staged[1].errorString())
    finally:
        for dest in staged:
            if dest.isOpen():
                dest.cancelWriting()


def _save_pair(window, path, result):
    paths = _pair_paths(path, result.plugin_id)
    files = tuple(replace(f, filename=p.name) for p, f in zip(paths, result.files))
    _commit_pair(paths, files)
    result = replace(result, files=files, arm_results={f.metadata["robot_id"]: f for f in files},
                     metadata=dict(result.metadata, paths=tuple(map(str, paths))))
    count = len(result.sync_barriers)
    protocol = {"abb_rapid": "WaitSyncTask", "fanuc_ls": "DO / WAIT DI", "yaskawa_inform": "DOUT / WAIT IN"}
    detail = "、".join(f"#{b.sync_id} 等待 {b.wait_end_s-b.wait_start_s:.3f} s" for b in result.sync_barriers)
    summary = (f"已导出双臂成对程序    ·    {result.display_name}    ·    {result.metadata['point_count']} 点"
               f"    ·    同步屏障 {count} 个    ·    {protocol[result.plugin_id]}    {detail}")
    window.log(summary+"\n"+ "\n".join(f"                  Arm-{i}    {target}" for i, target in enumerate(paths, 1)))
    for warning in result.warnings:
        window.log(warning)
    window.tabs.setCurrentIndex(0)
    window.statusBar().showMessage(summary)
    return result


def write_program(window, path, plugin_id, **options):
    solved = _ready(window)
    if options.get("allow_unsafe", False) is not False:
        raise WeldError("ERR_EXPORT_UNSAFE", "桌面端仅允许导出已通过扫描的正式结果")
    path = _setup_path(window, path)
    options.setdefault("program_name", path.stem)
    if window.station.is_dual:
        result = export_dual_program(plugin_id, window.display_project(), solved, **options)
        return _save_pair(window, path, result)
    result = export_program(plugin_id, window.project, solved, **options)
    return _save(window, path, get_plugin(plugin_id).file_extension, result)


def write_report(window, path, fmt):
    solved = _ready(window)
    path = _setup_path(window, path)
    fmt = fmt or path.suffix or "md"
    if window.station.is_dual:
        result = export_dual_report(window.display_project(), solved, fmt=fmt)
    else:
        result = export_report(window.project, solved, fmt=fmt)
    return _save(window, path, Path(result.filename).suffix, result)


def program_dialog(window):
    _ready(window, opening=True)
    dialog = ProgramOptions(window)
    if not dialog.exec():
        return
    plugin = get_plugin(dialog.plugins.currentData())
    ext = plugin.file_extension
    default = _setup_path(window, "WELD"+ext)
    path = QFileDialog.getSaveFileName(window, "保存机器人程序", str(default),
                                       f"{plugin.display_name} (*{ext})")[0]
    if path:
        actual = _setup_path(window, path)
        if window.project.active_setup_id and not actual.suffix:
            actual = actual.with_suffix(ext)
        if not window.station.is_dual and actual != Path(path) and actual.exists():
            if QMessageBox.question(window, "替换工步程序", f"覆盖 {actual}？",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        if window.station.is_dual:
            pair = _pair_paths(actual, plugin.plugin_id)
            if any(p.exists() for p in pair):
                names = "\n".join(map(str, pair))
                if QMessageBox.question(window, "替换成对程序", f"输出目标已存在，是否替换以下成对程序？\n{names}",
                                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                    return
        options = dict(uframe_num=dialog.uframe.value(), utool_num=dialog.utool.value())
        if dialog.mode.isEnabled():
            options["pose_mode"] = dialog.mode.currentData()
            if options["pose_mode"] == "pulse":
                options["pulses_per_deg"] = dialog.ratio.value()
        window.export_robot_program(path, plugin.plugin_id, **options)


def report_dialog(window):
    _ready(window, opening=True)
    default = _setup_path(window, "report")
    path, selected = QFileDialog.getSaveFileName(window, "导出工艺报表", str(default),
                                                 "Markdown (*.md);;JSON (*.json);;CSV (*.csv)")
    if path:
        fmt = Path(path).suffix or next((x for x in ("md", "json", "csv") if "*."+x in selected), "md")
        actual = _setup_path(window, path)
        if not actual.suffix:
            actual = actual.with_suffix("."+fmt)
        if window.project.active_setup_id and actual != Path(path) and actual.exists():
            if QMessageBox.question(window, "替换工步报表", f"覆盖 {actual}？",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        window.export_process_report(path, fmt)
