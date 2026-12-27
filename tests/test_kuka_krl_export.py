"""Offline KRL acceptance, including independent decoding of the paired files."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox
from scipy.spatial.transform import Rotation

from scripts.verify_m11a_kuka_krl import audit_arm, audit_pair, dual_cell, solve_cell
from test_m10b_positioner_opt import panel
from weldstudio.app import export_dialog
from weldstudio.app.main_window import MainWindow
from weldstudio.app.workcell_wizard import WorkcellSpec, prepare_workcell
from weldstudio.core.models import PassSpec, WeldError, WeldPoint, WeldSeam
from weldstudio.core.standard_scenes import has_zhongke_urdf, standard_scenes_root
from weldstudio.export import build_ir, export_dual_program, export_program, get_plugin
from weldstudio.export.ir import xyz_wpr_to_matrix
from weldstudio.export.plugins.kuka_krl import rotation_to_kuka_abc, kuka_abc_to_rotation
from weldstudio.trajectory.dual_plan import plan_dual_program
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.positioner_opt import optimize_positioner
from weldstudio.welds.setups import create_custom_setup

KRL = "kuka_krl"


def test_import_is_pure():
    subprocess.run([sys.executable, "-c",
                    "import sys, weldstudio.export.plugins.kuka_krl\n"
                    "assert not any(s.startswith(('PySide6', 'vtk', 'pyvista')) for s in sys.modules)"], check=True)


def test_abc_convention_and_poles():
    for b in (0., 23., 90., -90., 89.999999, -89.99999999999, 91., 150.):
        expected = Rotation.from_euler("xyz", [-61., b, 34.], degrees=True).as_matrix()
        np.testing.assert_allclose(kuka_abc_to_rotation(34., b, -61.), expected, atol=1e-14)
        assert np.linalg.norm(kuka_abc_to_rotation(*rotation_to_kuka_abc(expected))-expected) < 1e-10
    for r in Rotation.random(1000, random_state=11).as_matrix():
        assert np.linalg.norm(kuka_abc_to_rotation(*rotation_to_kuka_abc(r))-r) < 1e-10
    for r in (np.diag([-1, 1, 1]), np.zeros((3, 3)), np.full((3, 3), np.nan)):
        with pytest.raises(WeldError):
            rotation_to_kuka_abc(r)


@pytest.fixture(scope="module")
def single():
    p, _, k, _ = prepare_workcell(None, WorkcellSpec(layout_mode="gantry_inverted", gantry_lateral_mm=-260.))
    pts = [WeldPoint((x, 0., 80.), (1., 0., 0.)) for x in (320., 380.)]
    p.welds = [WeldSeam("W1", pts, tuple(np.array((0., -1., 1.))/np.sqrt(2)), work_angle_deg=70.)]
    p.settings[0].passes = (PassSpec("Root", weave=True, weave_width_mm=2., speed_mm_s=10.),
                            PassSpec("Cap", height_offset_mm=2., current_a=173.))
    create_custom_setup(p, "正面装夹", flip_note="贴台 Z=0")
    s = plan_program(p, k.model, k, p.welds, use_rrt=True)
    assert s.status == "CLEAR", s.report.code_counts
    p.programs = [s.program]
    return p, s


@pytest.fixture(scope="module")
def dual():
    return dual_cell()


def test_module_structure_frames_and_schedule(single):
    p, s = single
    frame = xyz_wpr_to_matrix((1, 2, 3), (21., -35., 46.))
    result = export_program(KRL, p, s, program_name="12;a\nHALT"+"x"*90, user_frame_matrix=frame,
                            joint_speed_pct=33)
    ir = build_ir(p, s, user_frame_matrix=frame)
    row = audit_arm(ir, result, s)
    assert row["max_axis_error"] < 1e-6 and any(v[0] for pt in ir.points for v in pt.positioner_joints.values())
    src, dat = result.files
    assert src.filename.endswith("_SETUP1.src") and dat.filename.endswith("_SETUP1.dat")
    for item in (src, dat):
        assert all(t in item.text for t in ("setup_id = SETUP1", "setup_name = 正面装夹", "flip_note = 贴台 Z=0",
                                            "E1 ", "prismatic [mm]", "No ArcTech"))
        assert "HALT" not in item.text.splitlines()
    assert "DECL FRAME WSBASE={X 1, Y 2, Z 3, A 46, B -35, C 21}" in dat.text
    assert "DECL FRAME WSTOOL=" in dat.text and "WSAMP2=173" in dat.text
    assert all(token in src.text for token in ("$BASE = WSBASE", "$TOOL = WSTOOL", "$VEL_AXIS[6] = 33",
                                                "$VEL.CP = 0.01", "$APO.CDIS", "PTP WSP", "LIN WSP",
                                                "Pass 1 Root", "Pass 2 Cap", "173 A", "22 V", "10 mm/s",
                                                "WEAVE ON width 2 mm", "START placeholder 0.3 s",
                                                "END placeholder 0.5 s"))
    assert src.text.count("ARC START") == src.text.count("ARC END") == 2
    assert all(line.startswith(";") for line in src.text.splitlines() if "ARC " in line)


@pytest.mark.parametrize("one", [True, False])
def test_turntable_axes(one):
    p, k = panel(single=one)
    result = optimize_positioner(p, k)
    s = result.solved
    assert s.status == "CLEAR"
    arm = export_program(KRL, p, s, program_name="END")
    assert arm.filename != "END.src"
    assert "revolute [deg]" in arm.text
    assert ("E2 " in arm.files[1].text) == (not one)
    assert audit_arm(build_ir(p, s), arm, s)["max_axis_error"] < 1e-6


def test_refuse_incomplete_unsafe_draft_fk_and_stale(single):
    p, s = single
    changed = deepcopy(p)
    changed.welds[0].travel_angle_deg += 1.
    edited = deepcopy(p)
    edited.programs[0] = replace(s.program, home_joints=(0.,)*6)
    broken = deepcopy(s)
    broken.report.samples.pop()
    collision = deepcopy(s)
    collision.report.samples[1] = replace(collision.report.samples[1], hits=("part",))
    drift = deepcopy(s)
    drift.frames[2].tcp_matrix[:3, 3] += 8e-7  # vector > 1e-6 even though each component is smaller
    bad = deepcopy(s)
    bad.frames[1].tcp_matrix[0, 0] = np.nan
    for project, plan in ((p, None), (p, broken), (p, collision), (p, replace(s, cancelled=True)),
                          (p, drift), (p, bad), (changed, s), (edited, s)):
        with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
            export_program(KRL, project, plan)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program(KRL, p, s, allow_unsafe=True)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        get_plugin(KRL).process(build_ir(p, s, allow_unsafe=True), p)


def test_paired_handshake(dual):
    p, d = dual
    result = export_dual_program(KRL, p, d, program_name="PAIR")
    assert [f.filename for f in result.files] == ["PAIR_R1.src", "PAIR_R1.dat", "PAIR_R2.src", "PAIR_R2.dat"]
    assert sum(r["points"] for r in audit_pair(p, d, result).values()) == result.metadata["point_count"]
    b, = d.sync_barriers
    signal = result.arm_results[b.releasing_robot_id].text
    wait = result.arm_results[b.waiting_robot_id].text
    assert signal.count("PULSE($OUT[101], TRUE, 0.5)") == wait.count("WAIT FOR $IN[101]") == 1
    assert "WAIT FOR" not in signal and "PULSE(" not in wait
    assert "WAIT SEC 0\r\nPULSE(" in signal and "WAIT SEC 0\r\nWAIT FOR" in wait
    assert re.search(r"PTP WSP\d+ ; sync_wait\r?\n; OFFLINE SYNC 1 wait", wait)
    for plan in (None, replace(d, cancelled=True), replace(d, sync_barriers=())):
        with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
            export_dual_program(KRL, p, plan)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_dual_program(KRL, p, d, allow_unsafe=True)


def test_dual_setup_and_local_rails():
    from test_m9d_dual_export import cell
    p, chains = cell("rail")
    create_custom_setup(p, "正面", flip_note="双滑鞍")
    d = plan_dual_program(p, chains)
    result = export_dual_program(KRL, p, d, program_name="A"*50)
    audit_pair(p, d, result)
    for slot, arm in enumerate(result.arm_results.values(), 1):
        for f in arm.files:
            assert "_SETUP1_R"+str(slot) in f.filename and "flip_note = 双滑鞍" in f.text
            assert "E1 " in f.text and "E2 " not in f.text


@pytest.mark.parametrize("paired", [False, True])
def test_desktop_menu(qtbot, monkeypatch, tmp_path, single, dual, paired):
    p, s = dual if paired else single
    win = MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    qtbot.addWidget(win, before_close_func=lambda w: w.modified(False))
    win.set_project(deepcopy(p))
    win.show()
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        win.export_robot_program(tmp_path/"JOB.src", KRL)
    assert not list(tmp_path.iterdir())
    win.station.show_result(s)

    def choose(dialog):
        dialog.plugins.setCurrentIndex(dialog.plugins.findData(KRL))
        assert dialog.plugins.currentText() == "KUKA KRL (.src/.dat)"
        assert ".dat" in dialog.note.text()
        assert ("PULSE" in dialog.note.text()) == paired
        return 1

    monkeypatch.setattr(export_dialog.ProgramOptions, "exec", choose)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(tmp_path/"JOB.src"), ""))
    win.actions_by_key["export_robot"].trigger()
    stems = ("JOB_R1", "JOB_R2") if paired else ("JOB_SETUP1",)
    targets = {tmp_path/(name+ext) for name in stems for ext in (".src", ".dat")}
    assert set(tmp_path.iterdir()) == targets
    log = win.log_box.toPlainText()
    assert all(str(path) in log and path.read_bytes().startswith(b"&ACCESS") for path in targets)
    assert "点" in log and "严禁直接上机" in log
    # Companion-only overwrite must also get a confirmation.
    for path in targets:
        if path.suffix == ".src":
            path.unlink()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.No)
    win.actions_by_key["export_robot"].trigger()
    assert all(p.suffix == ".dat" for p in tmp_path.iterdir())


@pytest.mark.parametrize("fail_at", [2, 3, 4])
@pytest.mark.parametrize("old", [False, True])
def test_rollback_every_published_file(monkeypatch, tmp_path, single, dual, fail_at, old):
    result = (export_program(KRL, *single) if fail_at == 2 else export_dual_program(KRL, *dual))
    paths = [tmp_path/f.filename for f in result.files]
    saved = {path: path.name.encode() for path in paths} if old else {}
    for path, blob in saved.items():
        path.write_bytes(blob)

    class FailCommit(export_dialog.QSaveFile):
        def commit(self):
            if Path(self.fileName()) == paths[fail_at-1]:
                self.cancelWriting()
                if fail_at == 3:
                    raise OSError("injected failure")
                return False
            return super().commit()

    monkeypatch.setattr(export_dialog, "QSaveFile", FailCommit)
    with pytest.raises(OSError, match="回滚"):
        export_dialog._commit_pair(paths, result.files)
    assert {f: f.read_bytes() for f in tmp_path.iterdir()} == saved


@pytest.mark.parametrize("boom", [False, True], ids=["kr70", "kr120"])
def test_cached_kuka_rail(iaii_assets, boom):
    folder = standard_scenes_root()/("boom_stick_cell" if boom else "zhongke_v1")
    if not (folder/"manifest.json").is_file() or (not boom and not has_zhongke_urdf()):
        pytest.skip("缺少本机标准场景或中科机器人缓存")
    p, kin, geo, s = solve_cell(boom)
    assert ("KR 120 R2500 pro" if boom else "KR 70 R2100-2") in kin.model.name
    result = export_program(KRL, p, s)
    row = audit_arm(build_ir(p, s), result, s)
    assert row["max_axis_error"] < 1e-6 and row["max_abc_frobenius"] < 1e-10
    assert "linear_track prismatic [mm]" in result.text
    assert max(next(iter(f.positioner_joints.values()))[0] for f in s.frames) == 360.


def test_legacy_nine_hashes():
    from test_m10c_process_library import test_baseline_hashes
    test_baseline_hashes()
