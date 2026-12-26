"""Verify both whole-cell kernels, then capture the installed KR120 in the live Qt window."""
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np

from weldstudio.collision.checker import reference_collision
from weldstudio.collision.scene import StaticScene, build_world, check_world
from weldstudio.core.models import Project
from weldstudio.core.project_io import save_project, load_project
from weldstudio.core.standard_scenes import BOOM_RAIL_ID, build_boom_stick_workcell
from weldstudio.robot import load_robot
from weldstudio.robot.limits import check_limits, check_singularity
from weldstudio.robot.robot_lib import iaii_cas_root

OUT = Path(__file__).resolve().parents[1] / "outputs" / "mvp3_verification"
STATIONS = (-2200., -2000., -1800., -900., 0., 900., 1800., 2000., 2200.)


def sample(project, kin):
    q = kin.model.joint_zeros
    scene = StaticScene(project, kin.model, kin, geometry={})
    assert not check_limits(kin, q) and not check_singularity(kin, q)
    rows = []
    for x in STATIONS:
        world = build_world(project, kin.model, kin, q, static_scene=scene, positioner_joints={BOOM_RAIL_ID: (x,)})
        assert not scene.missing_links and not world.diagnostics
        hits = check_world(world)
        with reference_collision():
            reference = check_world(world)
        if hits or reference:
            raise RuntimeError((x, hits, reference))
        slide = world.positioners[0].mesh.bounds
        # The moving plate is seated on the guide lands. Read their top from the combined fixed mesh.
        bed = next(f.mesh for f in world.fixtures if f.key.endswith("main_rail_rm3"))
        lands = bed.vertices[(bed.vertices[:, 2] <= slide[0, 2]+1) & (bed.vertices[:, 1] > -510.1)]
        gap = slide[0, 2]-lands[:, 2].max()
        seat = world.robot_links[0].mesh.bounds[0, 2]-slide[1, 2]
        assert abs(seat) < 1e-6 and abs(gap-.25) < 1e-3 and abs(slide[:, 0].mean()-x) < 1e-6
        rows.append(dict(x_mm=x, accelerated=len(hits), reference=len(reference), saddle_gap_mm=gap,
                         base_seating_error_mm=abs(seat), tcp_mm=world.tcp[:3, 3].tolist()))
    return rows


def verify(src):
    result = build_boom_stick_workcell(Project(), {}, robot_source=src)
    p, k = result["project"], result["kin"]
    data = dict(robot=k.model.name, home_deg=k.model.joint_zeros, base_matrix=k.model.base_matrix,
                tcp_matrix=p.cell.tcp_matrix, rm3_shift_y_mm=result["rm3_shift_y_mm"],
                fixture_offsets_mm=result["fixture_offsets_mm"], extents_mm=result["cell_extents_mm"],
                floor_z_mm=result["floor_z"], rail_y_mm=result["rail_y_mm"], original=sample(p, k))
    buf = BytesIO()
    save_project(p, buf)
    restored = load_project(buf)
    assert p == restored
    data["reloaded"] = sample(restored, load_robot(restored.robots[0], restored.assets))
    assert data["original"] == data["reloaded"]
    print(k.model.name, len(STATIONS), "stations x 2 kernels before/after reload CLEAR", flush=True)
    return result, data


def capture(result, data):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from weldstudio.app.main_window import MainWindow
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    try:
        win.resize(1860, 1220)
        win.set_project(result["project"], prepared_geometry={}, prepared_kin=result["kin"])
        win.show()
        QTest.qWait(250)
        assert win.isVisible() and win.windowHandle().isExposed()
        win.actions_by_key["show_frames"].setChecked(False)
        win.actions_by_key["show_reach"].setChecked(False)
        win.resizeDocks([win.left, win.right], [407, 320], Qt.Horizontal)
        win.resizeDocks([win.bottom], [255], Qt.Vertical)
        win.tabs.setCurrentIndex(0)
        win.log_box.setStyleSheet('font-size:14px; color:#1f4565; padding:4px;')
        win.select("station_robot", win.project.robots[0])
        win.station.view.update_home(win.station.axes)
        assert win.station.axes[BOOM_RAIL_ID] == (0.,)
        home = next(r for r in data["original"] if r["x_mm"] == 0.)
        win.summary.setText(f"Home  ·  CLEAR    /    {home['accelerated']} 对干涉    ·    平行地轨 X = 0 mm")
        win.summary.setStyleSheet("font-size:15px;color:#087453;background:#e0f7ee;padding:3px 12px;font-weight:600")
        win.diagnostic_bar.message("CLEAR", f"Home 静态复核通过    ·    行程内 {len(STATIONS)} 个位置均无干涉",
                                   "加速与参考内核结果一致。仅验证离散站位，焊接前须另做 F8 规划。", "clear")
        win.log(f"动臂斗杆    /    {data['robot']}    ·    RM3 后移 {-data['rm3_shift_y_mm']:.0f} mm"
                "    ·    平行地轨 4400 mm    ·    滑鞍高 140 mm")
        win.log("Home    /    " + "   ".join(f"J{i}  {a:g}°" for i, a in enumerate(data["home_deg"], 1))
                + f"    ·    法兰外向 −Z    ·    TCP 轴向 {data['tcp_matrix'][11]:g} mm")
        win.log(f"贴合复核    /    基座落座误差 {home['base_seating_error_mm']:.6f} mm"
                f"    ·    导轨运行间隙 {home['saddle_gap_mm']:.2f} mm    ·    左右夹具各内移 4.25 mm")
        win.log(f"双内核抽检    /    X = −2200 至 +2200 mm    ·    {len(STATIONS)} 个位置"
                "    ·    保存重载前后均为 0 对干涉    ·    离线改装验证，严禁直接上机")
        QTest.qWait(250)
        v = win.viewport
        pts = win.station.view.world_points()
        for detail in (False, True):
            if detail:
                focus = np.array([0., 480., 520.])
                v.camera_position = (focus+np.array([-7500., 9100., 2700.]), focus, (0., 0., 1.))
                v.camera.parallel_scale = 1530.
            else:
                v.fit_workcell(pts, (1.85, 4., 1.75))
            v.renderer.ResetCameraClippingRange()
            v.render()
            QTest.qWait(400)
            name = "boom_stick_kr120_" + ("detail" if detail else "home_clear") + ".png"
            image = win.grab()
            assert (image.width(), image.height()) == (1860, 1220)
            if not image.save(str(OUT / name)):
                raise OSError(name)
    finally:
        win.modified(False)
        win.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    kr120 = iaii_cas_root()/"components"/"Robot"/"KUKA"/"KR120_R2500_pro.hecz"
    result, data = verify(kr120)
    _, fallback = verify("weld6_demo")
    log = dict(kr120=data, demo=fallback, scope="Home 关节角、无工件，导轨离散位置，非连续扫掠。")
    (OUT/"boom_stick_kr120_home_check.json").write_text(
        json.dumps(log, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    capture(result, data)


if __name__ == "__main__":
    main()
