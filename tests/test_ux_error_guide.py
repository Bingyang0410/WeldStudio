"""Tests for Chinese planning error catalog, readable descriptions, and ErrorGuideDialog."""
from PySide6.QtCore import Qt

from weldstudio.app.error_guide_dialog import ErrorGuideDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.app.workstation import describe
from weldstudio.core.models import (
    ALL_PE_CODES,
    Diagnostic,
    PE_COLLISION,
    PE_IK_NO_CONVERGE,
    PE_IK_UNREACHABLE,
    PE_JOINT_FLIP,
    PE_JOINT_LIMIT,
    PE_JOINT_WRAP,
    PE_NOT_CHECKED,
    PE_SINGULARITY,
)
from weldstudio.trajectory.diagnostics import ERROR_CATALOG, ERROR_CATALOG_MAP, summarize_plan_errors


def test_error_catalog_covers_all_pe_codes_and_readable_describe():
    assert set(ERROR_CATALOG_MAP) == ALL_PE_CODES
    assert len(ERROR_CATALOG) == len(ALL_PE_CODES)
    for entry in ERROR_CATALOG:
        assert entry.name_zh and entry.severity_zh and entry.cause_zh and entry.fix_zh

    samples = [
        Diagnostic(PE_IK_UNREACHABLE, {"distance_mm": 1200.0, "reach_mm": 900.0}),
        Diagnostic(PE_IK_NO_CONVERGE, {"pos_err_mm": 14.5, "rot_err_rad": 0.25}),
        Diagnostic(PE_JOINT_FLIP, {"joint": "J4", "delta_deg": 172.0}),
        Diagnostic(PE_JOINT_WRAP, {"joint": "J6", "wrap_total": 410.0}),
        Diagnostic(PE_SINGULARITY, {"type": "wrist"}),
        Diagnostic(PE_NOT_CHECKED, {"reason": "cancelled"}),
        Diagnostic(PE_JOINT_LIMIT, {"joint": "J2", "q": -52.0, "limit": (-45.0, 120.0)}),
    ]
    for ev in samples:
        text = describe(ev)
        # Never dump raw Python dict strings into the UI table.
        assert "{" not in text and "}" not in text and text.strip()


def test_error_guide_dialog_groups_errors_and_locates_station(qtbot):
    win = MainWindow()
    qtbot.addWidget(win, before_close_func=lambda w: w.modified(False))
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    win.resize(1560, 980)
    win.show()
    win.demo_robot()
    # Force deliberate collision + joint limit violation on demo_robot.
    win.properties.fields["work_angle_deg"].setValue(45.)
    win.properties.fields["j2_lower"].setValue(-45.)
    qtbot.waitUntil(lambda: win.station.solved is not None, timeout=20000)
    assert win.station.solved.status == "COLLISION"

    grouped = summarize_plan_errors(win.project, win.station.solved, win.station.diagnosis)
    codes = {g.code for g in grouped}
    assert PE_COLLISION in codes and PE_JOINT_LIMIT in codes

    dlg = ErrorGuideDialog(win)
    qtbot.addWidget(dlg)
    assert dlg.cur_table.rowCount() == len(grouped)
    assert dlg.ref_table.rowCount() == len(ERROR_CATALOG)
    assert win.diagnostic_bar.guide_button.isEnabled()

    # Locating the first grouped error selects the corresponding table row & seeks timeline.
    dlg.locate_group(0)
    assert win.station.timeline.frame is not None
    assert win.tabs.currentIndex() == 1
