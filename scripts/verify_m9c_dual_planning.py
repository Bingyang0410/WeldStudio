"""9c. Read both original ship assemblies in memory, persist only metrics and Qt captures."""
from collections import Counter
from dataclasses import asdict
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio.app.main_window import MainWindow
from weldstudio.collision.scene import carrier_motion
from weldstudio.core.models import PE_ARM_INTERFERENCE
from weldstudio.robot.kinematics import solve_ik
from weldstudio.robot.layout import compute_gantry_stationing, place_dual_gantry_workcell
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.trajectory.dual_plan import plan_dual_program
from weldstudio.trajectory.plan import weld_targets
from weldstudio.trajectory.program import make_program
from weldstudio.welds.editor import trim_weld
from verify_m9a_dual_layout import ABB, CASES, ROOT, draft
from weldstudio.welds.detector import detect_fillets

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"


def prepare(index):
    path, mode = CASES[index]
    digest = sha256((ROOT/path).read_bytes()).hexdigest()
    assert ABB.is_file()
    p, geometry, chains, layout = draft(path, mode)
    part = p.parts[0]
    geo = geometry[part.id]
    p.welds = detect_fillets(geo, part)
    for w in p.welds:
        w.work_angle_deg = 45.
        w.travel_angle_deg = p.cell.travel_angle_deg
    data = dict(source=Path(path).name, sha256=digest, mode=mode, solids=len(geo.solids),
                watertight=bool(geo.mesh.is_watertight), detected=len(p.welds),
                robots=[r.name for r in p.robots])
    return p, geometry, chains, layout, data


def metrics(d):
    return dict(status=d.status, cancelled=d.cancelled, duration_s=d.duration_s,
                single_arm_reference_s=d.single_arm_reference_s, speedup_ratio=d.speedup_ratio,
                sample_count=len(d.sample_times_s), max_dt_s=float(np.max(np.diff(d.sample_times_s))),
                arms=[dict(id=rid, status=a.status, frames=len(a.frames), duration_s=a.duration_s,
                           errors=a.report.code_counts, rrt=a.transitions_rrt, lifted=a.transitions_lifted,
                           home_deg=a.program.home_joints,
                           stations_mm=list(dict.fromkeys(f.positioner_joints[a.carrier.pos.id][0]
                                                         for f in a.frames if f.phase == "weld")) if a.carrier else [])
                      for rid, a in d.arm_trajectories.items()],
                code_counts=d.code_counts, conflict_count=len(d.conflicts),
                conflict_frames=len({c.t_s for c in d.conflicts}),
                conflict_pairs=dict(Counter(" / ".join(c.names) for c in d.conflicts)),
                first_conflict=asdict(d.conflicts[0]) if d.conflicts else None,
                barriers=[asdict(b) for b in d.sync_barriers], wait_count=len(d.sync_barriers),
                wait_s=sum(b.wait_end_s-b.wait_start_s for b in d.sync_barriers),
                min_clearance_mm=d.min_clearance_mm, min_saddle_gap_mm=d.min_saddle_gap_mm,
                observed_min_saddle_gap_mm=d.observed_min_saddle_gap_mm, schedule=d.resolution_log)


def configure_gantry(p, g, chains, data):
    layout = place_dual_gantry_workcell(p, g, chains, gantry_height_mm=1940., gantry_lateral_mm=-500.)
    root = next(w for w in p.welds if w.name == "W018")
    length = (root.length-250.)/6
    p.welds = [trim_weld(root, 250.+i*length, (5-i)*length) for i in range(6)]
    for i, w in enumerate(p.welds):
        w.robot_id = p.robots[i//3].id
        w.name = f"W018-{i+1:02}"
    data.update(scope="仅 W018 自 250 mm 至末端，六个连续等长区间，左三段给 Arm-1，右三段给 Arm-2。",
                root_length_mm=root.length, selected_mm=[250., root.length], segment_length_mm=length,
                rail_home_mm=[-830., 830.], stroke_mm=layout["gantry_stroke_mm"],
                height_mm=layout["gantry_height_mm"], lateral_mm=layout["gantry_lateral_mm"],
                home_method="左右滑鞍对称停靠。各臂首段进枪方向反向退开 330 mm 的 IK 解作为 Home 关节角，进出场均复验。",
                note="5 个导入实体，合并网格非水密。按现有三角网格检测，包含测试仅适用于闭合分量。")
    # Set the two real parking coordinates and translate both installation datums with them.
    for i, (k, t) in enumerate(zip(chains, layout["tracks"])):
        x = data["rail_home_mm"][i]
        pose = np.reshape(k.model.base_matrix, (4, 4)).copy()
        pose[0, 3] += x-t.axes[0].home
        k.model.base_matrix = tuple(pose.ravel().tolist())
        t.axes[0].home = x
        seams = p.welds[3*i:3*i+3]
        target = weld_targets(p, seams[0])[0][1]
        axes = compute_gantry_stationing(p, seams, k)[0]
        base = carrier_motion(p, k.model).delta(axes) @ pose
        q = k.model.joint_zeros
        for lift in range(30, 331, 60):
            point = target.copy()
            point[:3, 3] += lift*point[:3, 2]
            goal = np.linalg.inv(base) @ point @ np.linalg.inv(np.reshape(p.cell.tcp_matrix, (4, 4)))
            ik = solve_ik(k, goal, prev_q=q)
            assert ik.solution is not None
            q = ik.solution.q_deg
        p.programs.append(make_program(p, k.model, seams, home_joints=q, return_home=True))


def picture(win, p, g, chains, d, gantry):
    win.set_project(p, prepared_geometry=g, prepared_kin=chains)
    win.actions_by_key["show_frames"].setChecked(gantry)
    win.actions_by_key["show_paths"].setChecked(gantry)
    win.actions_by_key["show_reach"].setChecked(False)
    win.select("welds_root", None)
    st = win.station
    st.show_dual_result(d)
    win.resizeDocks([win.left, win.right], [365, 348], Qt.Horizontal)
    win.resizeDocks([win.bottom], [353], Qt.Vertical)
    for i in range(2):
        win.program_root.child(i).setExpanded(False)
    win.tree.scrollToTop()
    QTest.qWait(150)
    view = win.viewport
    if gantry:
        name = "03_m9c_dual_sync_playback_clear.png"
        st.timeline.seek(d.duration_s*.57)
        assert all(f.phase == "weld" for f in st.timeline.frame.arm_frames.values())
        view.fit_workcell(st.view.world_points(), (2.15, -4., 1.95))
    else:
        name = "03b_m9c_dual_interference_diag.png"
        # Pick the densest real collision instant, then click its row on screen.
        count = Counter(c.t_s for c in d.conflicts)
        t = max(count, key=count.get)
        row = next(i for i, item in enumerate(st.rows) if item[0] == t)
        item = win.table.item(row, 0)
        win.table.scrollToItem(item, win.table.ScrollHint.PositionAtCenter)
        QTest.qWait(100)
        QTest.mouseClick(win.table.viewport(), Qt.LeftButton, pos=win.table.visualItemRect(item).center())
        assert st.timeline.frame.t_s == t and st.timeline.frame.conflicts
        view.fit_workcell(st.view.world_points(), (4., -1.1, 2.3))
    view.renderer.ResetCameraClippingRange()
    view.render()
    QTest.qWait(400)
    shot = win.grab()
    assert (shot.width(), shot.height()) == (1860, 1220)
    assert shot.save(str(OUT/name))
    return dict(image=name, size=[shot.width(), shot.height()], t_s=st.timeline.frame.t_s,
                positions=st.timeline.frame.positioner_joints, contacts=len(st.timeline.frame.conflicts))


def verify(win, index):
    p, g, chains, _, data = prepare(index)
    if index:
        configure_gantry(p, g, chains, data)
        p.name = "10-BM30B  ·  W018 六分区双臂联播"
    else:
        data.update(scope="36 条识别缝中仅选 W004（右侧）与 W011（中心偏左），各裁去两端 30 mm，各实测 160 mm。",
                    note="OCCT 报告 1 个未解析引用，碰撞场景包含导入成功的全部 7 个实体。")
        p.name = "Sample_asm  ·  对置双臂共享区干涉复核"
        roots = {w.name: w for w in p.welds}
        p.welds = [trim_weld(roots[name], 30., 30.) for name in ("W004", "W011")]
        for w, r, name in zip(p.welds, p.robots, ("W004", "W011")):
            w.robot_id, w.name = r.id, name
        raw = plan_dual_program(p, chains, geometry=g, resolve_conflicts=False)
        assert raw.status == "COLLISION" and raw.code_counts[PE_ARM_INTERFERENCE]
        assert all(fully_clear(a) for a in raw.arm_trajectories.values())
        data["unresolved"] = metrics(raw)
    data["selected"] = [dict(name=w.name, id=w.id, robot=w.robot_id, length_mm=w.length,
                             start=w.points[0].xyz, end=w.points[-1].xyz, work_angle=w.work_angle_deg,
                             travel_angle=w.travel_angle_deg) for w in p.welds]
    solved = plan_dual_program(p, chains, geometry=g, use_rrt=True)
    print(data["source"], solved.resolution_log, solved.duration_s, solved.speedup_ratio, flush=True)
    assert solved.matches_source(p) and solved.status == "CLEAR" and not solved.conflicts
    assert not solved.cancelled and all(fully_clear(a) for a in solved.arm_trajectories.values())
    data["resolved"] = metrics(solved)
    if index:
        assert solved.observed_min_saddle_gap_mm >= solved.min_saddle_gap_mm
        assert all(len(a["stations_mm"]) == 3 for a in data["resolved"]["arms"])
        # M8c output is ignored in version control. Keep the exact previously
        # measured comparator only for the matching source digest and interval.
        prior = OUT/"verify_m8_shipbuilding_gantry.json"
        baseline = (json.loads(prior.read_text("utf8"))["10-BM30B"] if prior.is_file() else dict(
            sha256="1465686962af70c74556dd06d9bcca081e801a3ab7ce6245b959227ae0a875b9",
            selected_mm=[250., 3265.251739448988], six_zones={"duration_s": 265.1599727863299}))
        assert baseline["sha256"] == data["sha256"]
        np.testing.assert_allclose(baseline["selected_mm"], data["selected_mm"], atol=1e-8, rtol=0)
        seconds = baseline["six_zones"]["duration_s"]
        data["m8c_comparison"] = dict(seconds=seconds, speedup_ratio=seconds/solved.duration_s,
                                     source=prior.name if prior.is_file() else "M8c 历史实测记录",
                                     note="同一 W018 区间。8c 基准未回 Home，本次含双臂回 Home，停靠位不同。")
    else:
        assert solved.sync_barriers
    data["desktop"] = picture(win, p, g, chains, solved if index else raw, bool(index))
    data["source_unchanged"] = sha256((ROOT/CASES[index][0]).read_bytes()).hexdigest() == data["sha256"]
    assert data["source_unchanged"]
    return data


def main():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.resize(1860, 1220)
    win.show()
    try:
        report = {mode: verify(win, i) for i, (_, mode) in enumerate(CASES)}
        report["method"] = ("两臂关键帧并集及 0.05 s 网格。按采样时刻与部件对计数。净距为采样 AABB 下界，"
                            "不保证连续时间安全。单臂参考为两条无等待独立程序时长之和。")
        path = OUT/"verify_m9c_dual_planning.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
        print(path)
    finally:
        win.modified(False)
        win.close()


if __name__ == "__main__":
    main()
