"""M11a. Offline KRL round trip on two cached workcells and one synthetic dual cell."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from weldstudio.cad.importer import read_geometry
from weldstudio.core.models import Project, Workpiece, WeldPoint, WeldSeam
from weldstudio.core.standard_scenes import build_boom_stick_workcell, build_zhongke_v1_large_workcell
from weldstudio.export import build_ir, build_dual_ir, export_program, export_dual_program
from weldstudio.export.plugins.kuka_krl import rotation_to_kuka_abc, kuka_abc_to_rotation
from weldstudio.trajectory.dual_plan import plan_dual_program
from weldstudio.trajectory.plan import plan_program

OUT = Path(__file__).resolve().parents[1] / "outputs" / "mvp3_verification"
EXPORTS = OUT / "m11a_kuka_exports"


def rail_cell(boom):
    y = 1381. if boom else 0.
    beam = trimesh.creation.box((4740. if boom else 1600., 160., 90.)).apply_translation((0., y, 45.))
    rib = trimesh.creation.box((1200., 12., 75.)).apply_translation((0., y, 127.5))
    part = Workpiece("加筋试梁", "stl", trimesh.util.concatenate((beam, rib)).export(file_type="stl"))
    geo = {part.id: read_geometry(part)}
    build = build_boom_stick_workcell if boom else build_zhongke_v1_large_workcell
    cell = build(Project(parts=[part]), geo)
    p, k = cell["project"], cell["kin"]
    pts = [WeldPoint((360.+i, y+6., 90.), (1., 0., 0.)) for i in (-90, 90)]
    normal = tuple(np.array((0., 1., 1.))/np.sqrt(2.))
    p.welds = [WeldSeam("W001", pts, normal, work_angle_deg=45., travel_angle_deg=0., part_id=part.id)]
    return p, k, geo


def dual_cell():
    from weldstudio.app.workcell_wizard import WorkcellSpec, prepare_workcell
    p, _, chains, _ = prepare_workcell(None, WorkcellSpec(layout_mode="dual_floor_opposed"))
    for sign in (1., -1.):
        pts = [WeldPoint((sign*i, -4.*sign, 100.), (sign, 0., 0.)) for i in (-30, 30)]
        p.welds.append(WeldSeam(f"W00{len(p.welds)+1}", pts, (0., 0., 1.), work_angle_deg=45.))
    solved = plan_dual_program(p, chains)
    assert solved.status == "CLEAR" and len(solved.sync_barriers) == 1
    return p, solved


def audit_arm(ir, arm, solved):
    """Independently parse every movement/declaration and replay its pose in the user frame."""
    from weldstudio.robot.kinematics import world_tcp
    src, dat = arm.files
    name = src.metadata["program_name"]
    assert re.fullmatch(r"[A-Z][A-Z0-9_]{0,23}", name)
    assert (src.filename, dat.filename) == (name+".src", name+".dat")
    for f, decl, end in ((src, f"DEF {name}()", "END"), (dat, f"DEFDAT {name} PUBLIC", "ENDDAT")):
        lines = f.content.decode("utf-8").splitlines()
        assert lines[:3] == ["&ACCESS RVP", "&REL 1", decl] and lines[-1] == end
        assert all("; "+s in lines for s in ("WeldStudio sampled simulation", "NOT VERIFIED ON CONTROLLER",
                                              "DO NOT RUN ON REAL EQUIPMENT"))
    calls = re.findall(r"^(PTP|LIN) WSP(\d+) ; (\w+)\r?$", src.text, re.M)
    rows = re.findall(r"^DECL (E6AXIS|E6POS) WSP(\d+)=\{([^}]+)\}\r?$", dat.text, re.M)
    assert len(calls) == len(rows) == len(ir.points) == len(solved.frames)
    base = np.reshape(ir.frame_ref.user_frame_matrix, (4, 4))
    tcp = np.reshape(ir.frame_ref.flange_tcp, (4, 4))
    max_axis = max_joint = max_xyz = max_rotation = max_roundtrip = 0.
    for p, call, row, f in zip(ir.points, calls, rows, solved.frames, strict=True):
        kind, number, body = row
        joint = f.phase in ("home", "transition", "park", "sync_wait")
        assert call == ("PTP" if joint else "LIN", str(p.index), f.phase)
        assert number == str(p.index) and kind == ("E6AXIS" if joint else "E6POS")
        pairs = [x.split() for x in body.split(",")]
        keys = [f"A{i}" for i in range(1, 7)] if joint else list("XYZABC")
        axes = {}
        cursor = 6
        for key, units in ir.external_units.items():
            axes[key] = tuple(float(v) for _, v in pairs[cursor:cursor+len(units)])
            cursor += len(units)
            max_axis = max(max_axis, float(np.max(np.abs(np.subtract(axes[key], f.positioner_joints[key])))))
        keys.extend(f"E{i+1}" for i in range(cursor-6))
        assert [k for k, v in pairs] == keys
        vals = np.array([float(v) for k, v in pairs[:6]])
        if joint:
            max_joint = max(max_joint, float(abs(vals-f.joints_deg).max()))
            actual = world_tcp(solved.kin, tuple(vals), solved.base_at(axes), tcp)
        else:
            local = np.eye(4)
            local[:3, 3] = vals[:3]
            local[:3, :3] = Rotation.from_euler("ZYX", vals[3:], degrees=True).as_matrix()
            actual = base @ local
        expected = f.tcp_matrix
        max_xyz = max(max_xyz, float(np.linalg.norm(actual[:3, 3]-expected[:3, 3])))
        max_rotation = max(max_rotation, float(np.linalg.norm(actual[:3, :3]-expected[:3, :3])))
        r = expected[:3, :3]
        rebuilt = kuka_abc_to_rotation(*rotation_to_kuka_abc(r))
        max_roundtrip = max(max_roundtrip, float(np.linalg.norm(r-rebuilt)))
    assert max_axis < 1e-6 and max_joint < 1e-6 and max_xyz < 1e-6
    assert max_roundtrip < 1e-10 and max_rotation < 1e-10
    return dict(robot=ir.robot_name, status=ir.source_status, points=len(rows), duration_s=ir.duration_s,
                max_abc_frobenius=max_roundtrip, max_pose_rotation_frobenius=max_rotation,
                max_joint_error_deg=max_joint, max_xyz_error_mm=max_xyz, max_axis_error=max_axis,
                external_units=ir.external_units, min_j5_deg=min(float(f.joints_deg[4]) for f in solved.frames))


def audit_pair(p, solved, result):
    ir = build_dual_ir(p, solved, plugin_id="kuka_krl")
    arms = {}
    for rid in ir.robot_ids:
        arm = result.arm_results[rid]
        arms[arm.filename] = audit_arm(ir.arm_irs[rid], arm, solved.arm_trajectories[rid])
        moves = 0
        events = []
        for line in arm.text.splitlines():
            if line.startswith(("PTP ", "LIN ")):
                moves += 1
            if line.startswith(("PULSE(", "WAIT FOR")):
                events.append((moves, line))
        expected = [(e.point_index, f"WAIT FOR $IN[{e.signal_num}]" if e.role == "wait" else
                     f"PULSE($OUT[{e.signal_num}], TRUE, 0.5)") for e in ir.arm_sync_events[rid]]
        assert events == expected
    return arms


def solve_cell(boom):
    p, kin, geo = rail_cell(boom)
    solved = plan_program(p, kin.model, kin, p.welds, use_rrt=True)
    assert solved.status == "CLEAR", solved.report.code_counts
    assert all(f.joints_deg[4] > 0 for f in solved.frames)
    p.programs = [solved.program]
    return p, kin, geo, solved


def publish(result):
    from weldstudio.app.export_dialog import _commit_pair
    paths = [EXPORTS / f.filename for f in result.files]
    _commit_pair(paths, result.files)
    records = []
    for path, f in zip(paths, result.files, strict=True):
        content = path.read_bytes()
        assert content == f.content
        records.append(dict(path=str(path.relative_to(OUT)), bytes=len(content), sha256=sha256(content).hexdigest()))
    return records


def capture(p, kin, geo, solved, result):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from weldstudio.app.main_window import MainWindow
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    try:
        win.resize(1860, 1220)
        win.set_project(p, prepared_geometry=geo, prepared_kin=kin)
        win.show()
        QTest.qWait(350)
        assert win.windowHandle().isExposed()
        win.actions_by_key["show_frames"].setChecked(False)
        win.actions_by_key["show_reach"].setChecked(False)
        win.resizeDocks([win.left, win.right], [432, 390], Qt.Horizontal)
        win.resizeDocks([win.bottom], [272], Qt.Vertical)
        win.log_box.setStyleSheet("font-size:14px; color:#1f4565; padding:4px;")
        win.select("part", p.parts[0])
        win.station.show_result(solved)
        weld = [f for f in solved.frames if f.phase == "weld"]
        frame = weld[len(weld)//2]
        win.station.timeline.seek(frame.t_s)
        win.log(f"整机验证    ·    {kin.model.name}    ·    X 地轨 E1 = "
                f"{next(iter(frame.positioner_joints.values()))[0]:+.3f} mm    ·    节拍 {solved.duration_s:.3f} s")
        actual = win.export_robot_program(EXPORTS / result.filename, "kuka_krl")
        assert [f.content for f in actual.files] == [f.content for f in result.files]
        QTest.qWait(200)
        v = win.viewport
        v.fit_workcell(win.station.view.world_points(), (1.6, 3.8, 1.9))
        v.renderer.ResetCameraClippingRange()
        v.render()
        QTest.qWait(500)
        picture = win.grab()
        assert (picture.width(), picture.height()) == (1860, 1220)
        if not picture.save(str(OUT / "01_m11a_kuka_krl_export.png")):
            raise OSError("截图保存失败")
    finally:
        win.modified(False)
        win.close()


def main():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    EXPORTS.mkdir(parents=True, exist_ok=True)
    report = dict(scope="自建加筋试梁及双臂合成焊缝，无外部 STEP。离散仿真，未验证控制器、联锁或连续扫掠，严禁上机。",
                  cases={}, files=[])
    for boom, name in ((False, "KR70_RAIL"), (True, "KR120_RAIL")):
        p, kin, geo, solved = solve_cell(boom)
        result = export_program("kuka_krl", p, solved, program_name=name)
        row = audit_arm(build_ir(p, solved), result, solved)
        row["e1_range_mm"] = [op(next(iter(f.positioner_joints.values()))[0] for f in solved.frames)
                              for op in (min, max)]
        row["scene"] = "boom_stick_cell" if boom else "zhongke_v1_large"
        assert row["e1_range_mm"] == [0., 360.]
        if not boom:
            capture(p, kin, geo, solved, result)
        report["cases"][name] = row
        report["files"].extend(publish(result))
        print(name, row, flush=True)
    p, solved = dual_cell()
    pair = export_dual_program("kuka_krl", p, solved, program_name="DUAL")
    arms = audit_pair(p, solved, pair)
    barrier, = solved.sync_barriers
    report["cases"]["DUAL"] = dict(status=solved.status, duration_s=solved.duration_s,
                                   points=pair.metadata["point_count"], arms=arms,
                                   sync_id=barrier.sync_id, signal=100+barrier.sync_id,
                                   wait_s=barrier.wait_end_s-barrier.wait_start_s)
    report["files"].extend(publish(pair))
    assert len(report["files"]) == 8
    rows = [report["cases"]["KR70_RAIL"], report["cases"]["KR120_RAIL"], *arms.values()]
    report["total_points"] = sum(r["points"] for r in rows)
    for field in ("max_abc_frobenius", "max_pose_rotation_frobenius", "max_xyz_error_mm", "max_axis_error"):
        report[field] = max(r[field] for r in rows)
    (OUT / "verify_m11a_kuka_krl.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DUAL", report["cases"]["DUAL"])


if __name__ == "__main__":
    main()
