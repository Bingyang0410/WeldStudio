"""M10b visible-window acceptance with a generated ribbed specimen, no external STEP."""
from dataclasses import asdict
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
from time import monotonic, sleep

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from weldstudio.app.main_window import MainWindow
from weldstudio.robot.robot_lib import iaii_cas_root
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.core.project_io import validate_project
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from weldstudio.app.workcell_wizard import _robot_source
from weldstudio.core.models import Fixture, Positioner, PositionerAxis, WeldPoint, WeldSeam, Workpiece

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"
ABB = iaii_cas_root()/"components"/"Robot"/"ABB"/"IRB2600-20_1.65.hecz"


def pose(x=0., y=0., z=0., tilt=0.):
    m = np.eye(4)
    m[:3, 3] = x, y, z
    m[:3, :3] = Rotation.from_euler("y", tilt, degrees=True).as_matrix()
    return tuple(m.ravel().tolist())


def workcell(robot, size=1., z=-45.):
    """Two orthogonal stiffener roots. Distances are mm, in the Home work frame."""
    p, kin = _robot_source(robot)
    p.name = "BOAT"
    p.positioners = [Positioner("positioner_2axis", pose(z=z), axes=[
        PositionerAxis("revolute", pose(tilt=90), (-120., 120.), soft_limit=(-15., 100.)),
        PositionerAxis("revolute", pose(tilt=-90), (-180., 180.), soft_limit=(-105., 105.))],
        id="ROT", name="双轴倾转台")]

    def box(extents, center):
        return trimesh.creation.box(extents).apply_translation(center)

    # Two pairs of chamfered bars form true 90° grooves opening along +X and +Y.
    bodies = [box((124, 124, 12), (0, 0, 6)), box((100, 100, 110), (0, 0, 67))]
    for sign in (-1, 1):
        points = np.array([[50, 0], [60, 0], [78, sign*18], [50, sign*18]], float)
        if sign < 0:
            points = points[::-1]
        for vertical in (True, False):
            bar = trimesh.creation.extrude_triangulation(points, [[0, 1, 2], [0, 2, 3]], 100.)
            if vertical:
                bar.apply_translation((0., 0., 17.))
            else:
                bar.vertices = bar.vertices[:, [2, 0, 1]]
                bar.apply_translation((-50., 0., 74.))
            assert bar.is_volume
            bodies.append(bar)
    mesh = trimesh.util.concatenate(bodies).apply_scale(size).apply_translation((0, 0, 20))
    part = Workpiece("多面加筋组立件", "stl", mesh.export(file_type="stl"), matrix=pose(z=z))
    p.parts = [part]
    p.fixtures = [Fixture("回转夹盘", (part.id,), dict(kind="cylinder", radius_mm=80., height_mm=20.),
                          pose(z=z+10), id="CHUCK")]
    for name, mid, t, a in (("W01 立向筋", (60, 0, 67), (0., 0., 1.), (1., 0., 0.)),
                            ("W02 横向筋", (0, 60, 74), (1., 0., 0.), (0., 1., 0.))):
        pts = [WeldPoint(tuple(((np.array(mid)+dx*np.array(t))*size+[0, 0, z+20]).tolist()), t)
               for dx in (-30, 30)]
        p.welds.append(WeldSeam(name, pts, a, work_angle_deg=45., travel_angle_deg=0., part_id=part.id))
    return p, kin


def add_stand(p, kin, width):
    # Stationary trunnion supports, axle ends and base share one collision mesh.
    from weldstudio.collision.scene import build_world
    world = build_world(p, kin.model, kin, kin.model.joint_zeros)
    base = world.robot_links[0]
    ground = float((base.obstacle.mesh.vertices @ base.matrix[:3, :3].T + base.matrix[:3, 3])[:, 2].min())
    z = p.positioners[0].placement[11]
    parts = [trimesh.creation.box((2*width+120, 460, 35)).apply_translation((0, 0, ground+17.5))]
    for sign in (1, -1):
        x = sign*width
        parts.append(trimesh.creation.box((80, 145, z-ground-35)).apply_translation(
            (x, 0, (z+ground+35)/2)))
        parts.append(trimesh.creation.cylinder(radius=72., height=83., sections=48).apply_transform(
            np.reshape(pose(x, 0, z, 90), (4, 4))))
        parts.append(trimesh.creation.cylinder(radius=13., height=width-86., sections=32).apply_transform(
            np.reshape(pose(sign*(width+86.)/2, 0, z, 90), (4, 4))))
    path = "assets/fixtures/boat_stand.stl"
    p.assets[path] = trimesh.util.concatenate(parts).export(file_type="stl")
    p.fixtures.append(Fixture("耳轴支架与底座", (), dict(kind="mesh", path=path), id="STAND"))
    return ground


def verify_axes(ext, text, solved):
    """Read the actual point records, including both representations in RAPID."""
    expected = np.array([f.positioner_joints["ROT"] for f in solved.frames])
    groups = {}
    if ext == "ls":
        for idx, block in re.findall(r"P\[(\d+)]\{(.*?)\};", text, re.S):
            axes = re.findall(r"J\d+ = ([+-]?[\d.]+) deg", block.split("GP2:")[1])
            groups[int(idx)] = list(map(float, axes))
    elif ext == "mod":
        for idx, block in re.findall(r"CONST (?:joint|rob)target [jp](\d+) := .*?,\[([^][]+)]\];", text):
            values = list(map(float, block.split(",")[:expected.shape[1]]))
            assert groups.setdefault(int(idx), values) == values
    elif ext == "jbi":
        for idx, block in re.findall(r"^EC(\d+)=(.*)$", text, re.M):
            groups[int(idx)+1] = list(map(float, block.split(",")))
    assert set(groups) == set(range(1, len(expected)+1)), (ext, len(groups), len(expected))
    actual = np.array([groups[i] for i in sorted(groups)])
    assert actual.shape == expected.shape
    error = float(abs(actual-expected).max())
    assert error < 1e-6
    return error


def export(win, result):
    folder = OUT/"m10b_exports"
    folder.mkdir(parents=True, exist_ok=True)
    solved = result.solved
    exports = []
    for ext, plugin in (("ls", "fanuc_ls"), ("mod", "abb_rapid"), ("jbi", "yaskawa_inform"),
                        ("md", None), ("json", None), ("csv", None)):
        path = folder/(("BOAT" if plugin else "BOAT_REPORT")+"."+ext)
        output = win.export_robot_program(path, plugin) if plugin else win.export_process_report(path)
        raw = path.read_bytes()
        text = raw.decode(output.encoding)
        assert raw == output.content and text == output.text
        row = dict(file=path.name, sha256=sha256(raw).hexdigest())
        if plugin:
            row.update(points=len(solved.frames), max_error_deg=verify_axes(ext, text, solved))
        elif ext == "md":
            for w in result.weld_results:
                assert f"{w.before_position} → {w.after_position}" in text
                assert all(f"{q:+.9f}°" in text for q in w.after_angles_deg)
        else:
            rows = (json.loads(text)["welds"] if ext == "json" else
                    [r for r in csv.DictReader(StringIO(text)) if r["phase"] == "weld"])
            for r, w in zip(rows, result.weld_results, strict=True):
                assert r["before_position"] == w.before_position and r["after_position"] == w.after_position
                values = r["positioner_angles_deg"]
                assert tuple(json.loads(values) if ext == "csv" else values) == w.after_angles_deg
        exports.append(row)
    return exports


def capture(win, result, exports):
    win.actions_by_key["show_frames"].setChecked(False)
    win.actions_by_key["show_reach"].setChecked(False)
    win.resizeDocks([win.left, win.right], [323, 356], Qt.Horizontal)
    win.resizeDocks([win.bottom], [317], Qt.Vertical)
    frames = [f for f in result.solved.frames
              if f.phase == "weld" and f.weld_id == result.weld_results[0].weld_id]
    win.station.timeline.seek(frames[len(frames)//2].t_s)
    QTest.qWait(200)
    v = win.viewport
    v.fit_workcell(win.station.view.world_points(), (3., 2.2, 1.9))
    v.renderer.ResetCameraClippingRange()
    v.render()
    win.tabs.setCurrentIndex(0)
    win.log("双轴变位机    /    自建多面加筋件    /    单缝与整套程序均已通过整机复验")
    for row in result.weld_results:
        win.log(row.summary_zh)
    for file in exports[:3]:
        win.log(f"已导出    {file['file']}    ·    {file['points']} 站    ·    "
                f"逐点外轴最大误差 {file['max_error_deg']:.3g}°")
    win.log("已导出工艺报表    "+"    /    ".join(r["file"] for r in exports[3:]))
    win.log("离线离散采样    ·    含两次转位及返回 Home    ·    未验证连续扫掠或实体控制器，严禁直接上机。")
    win.log_box.verticalScrollBar().setValue(win.log_box.verticalScrollBar().maximum())
    QTest.qWait(350)
    image = win.grab()
    name = "02_m10b_positioner_boat_opt.png"
    assert (image.width(), image.height()) == (1860, 1220) and image.save(str(OUT/name))
    return name


def main():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.resize(1860, 1220)
    try:
        real = ABB.is_file()
        p, kin = workcell(ABB, 2.4, -25.) if real else workcell("weld6_demo")
        if real:
            add_stand(p, kin, 310.)
        validate_project(p)
        win.set_project(p, prepared_kin=kin)
        win.select("welds_root", None)
        win.show()
        QTest.qWait(250)
        start = monotonic()
        win.actions_by_key["optimize_positioner"].trigger()
        assert win.station.busy
        while win.station.busy and monotonic()-start < 480:
            QApplication.processEvents()
            sleep(.025)
        result = win.station.positioner_result
        assert result and result.verified_clear, win.log_box.toPlainText()[-1200:]
        elapsed = monotonic()-start
        solved = result.solved
        assert fully_clear(solved) and solved.matches_source(p, kin.model)
        assert [w.before_position for w in result.weld_results] == ["PF/3F", "PC/2G"]
        assert all(w.after_position == "PB/2F" and w.verified_clear for w in result.weld_results)
        assert len({w.after_angles_deg for w in result.weld_results}) == 2
        assert solved.frames[-1].phase == "park" and solved.frames[-1].positioner_joints["ROT"] == (0., 0.)
        targets = {w.weld_id: w.after_angles_deg for w in result.weld_results}
        for f in solved.frames:
            q = f.positioner_joints["ROT"]
            assert all(a.operating_limit[0] <= x <= a.operating_limit[1] for a, x in zip(p.positioners[0].axes, q))
            if f.phase in ("weld", "approach", "retract"):
                assert q == targets[f.weld_id]
        exports = export(win, result)
        data = dict(robot=kin.model.name, fallback=not real, positioner=p.positioners[0].kind,
                    source="自建多面加筋件，两组 90° 坡口，各取中部 60% 焊根", external_step=False,
                    fixtures=[f.name for f in p.fixtures], use_rrt=True, attempts=result.attempts,
                    limits_deg=[a.operating_limit for a in p.positioners[0].axes],
                    welds=[dict(asdict(r), length_mm=w.length) for r, w in zip(result.weld_results, p.welds)],
                    frames=len(solved.frames), duration_s=solved.duration_s, elapsed_s=elapsed,
                    status=solved.status, code_counts=solved.report.code_counts, exports=exports,
                    stations=[dict(t_s=f.t_s, phase=f.phase, angles_deg=f.positioner_joints["ROT"],
                                   status=f.status) for f in solved.frames],
                    screenshot=capture(win, result, exports),
                    limits="仅覆盖建模包络及离散采样，未核验实际夹紧力、管线、连续扫掠、控制器与联锁。")
        (OUT/"verify_m10b_positioner_opt.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")
        print({k: v for k, v in data.items() if k != "stations"})
    finally:
        win.modified(False)
        win.close()


if __name__ == "__main__":
    main()
