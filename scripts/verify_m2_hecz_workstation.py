"""Measure real T-joint plans and capture the live Qt/VTK workstation."""
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.app.viewport import RED
from weldstudio.cad.importer import import_part
from weldstudio.collision.scene import StaticScene
from weldstudio.core.models import Fixture, Project
from weldstudio.core.project_io import load_project, save_project
from weldstudio.robot import load_robot
from weldstudio.robot.kinematics import residuals, world_tcp
from weldstudio.robot.mount import component_station
from weldstudio.robot.robot_lib import iaii_cas_root
from weldstudio.trajectory.plan import plan_program, weld_targets
from weldstudio.welds.detector import detect_fillets

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"
ROBOTS = iaii_cas_root()/"components"/"Robot"
ABB = ROBOTS/"ABB"/"IRB2600-20_1.65.hecz"
FANUC = ROBOTS/"Fanuc"/"ARCMate120iD_M-20iD12L.hemz"
KUKA = ROBOTS/"KUKA"/"KR100-2_HA.hecz"
JOINT = EXAMPLES/"t_joint_assembly.step"


def block(size, xyz):
    pose = np.eye(4)
    pose[:3, 3] = xyz
    return Fixture("验证挡块", (), dict(kind="box", size_mm=[size]*3),
                   tuple(pose.ravel().tolist()), id="block")


def summary(solved):
    return dict(status=solved.status, stations=len(solved.frames),
                conflicts=len(solved.report.conflicts), counts=solved.report.code_counts,
                segments=len(solved.program.segments), rrt_segments=solved.transitions_rrt)


def accuracy(project, solved):
    """Compare FK with independently requested Cartesian targets, including transfer end."""
    targets = dict(weld_targets(project, project.welds[0]))
    start, end = targets[0.], targets[max(targets)]
    errors = []
    for i, (frame, sample) in enumerate(zip(solved.frames, solved.report.samples, strict=True)):
        d = sample.distance_mm
        if frame.phase == "weld":
            expected = targets[d]
        elif frame.phase == "retract":
            expected = end.copy()
            expected[:3, 3] += d*end[:3, 2]
        elif frame.phase == "approach" or (frame.phase == "transition" and
                                           solved.frames[i+1].phase == "approach"):
            expected = start.copy()
            length = solved.program.segments[2].approach_mm
            expected[:3, 3] += (length-d)*start[:3, 2]
        else:
            continue  # joint-space commands have no independent Cartesian target
        actual = world_tcp(solved.kin, frame.joints_deg, solved.base, solved.flange_tcp)
        errors.append(residuals(actual, expected))
    mm, radians = np.max(errors, axis=0)
    return dict(cartesian_targets=len(errors), max_fk_mm=float(mm), max_fk_deg=float(np.degrees(radians)))


def measure(project, kin, *, program=None):
    start = perf_counter()
    scene = StaticScene(project, kin.model, kin)
    indexed = perf_counter()
    solved = plan_program(project, kin.model, kin, project.welds[:1], static_scene=scene, program=program)
    elapsed = perf_counter()-indexed
    assert solved.status == "CLEAR", solved.report.code_counts
    faces = sum(len(o.mesh.faces) for k, o in scene.indices.items() if k.startswith("link:"))
    assert faces == sum(len(m.faces) for meshes in kin.collision_meshes.values() for m in meshes)
    return solved, dict(**summary(solved), **accuracy(project, solved), robot_triangles=faces,
                        index_s=indexed-start, plan_s=elapsed, total_s=elapsed+indexed-start,
                        base=kin.model.base_matrix, tcp=project.cell.tcp_matrix,
                        home=kin.model.joint_zeros, work_angle_deg=project.welds[0].work_angle_deg)


def compare(before, after):
    assert before.status == after.status == "CLEAR"
    assert [f.phase for f in before.frames] == [f.phase for f in after.frames]
    delta = np.subtract([f.joints_deg for f in before.frames], [f.joints_deg for f in after.frames])
    assert np.max(abs(delta)) < 1e-7
    return float(np.max(abs(delta)))


def independent(path):
    part, geometry = import_part(JOINT)
    project = Project(parts=[part])
    project.welds = detect_fillets(geometry, part, .5, cell=project.cell)[:1]
    project, kin = component_station(project, path, path.read_bytes())
    project.welds[0].work_angle_deg = 68.
    _, data = measure(project, kin)
    if path == ABB:
        # Block the nozzle during transfer, away from the final weld and the home pose.
        project.fixtures.append(block(14, (-150, -25, 180)))
        scene = StaticScene(project, kin.model, kin)
        start = perf_counter()
        direct, routed = [plan_program(project, kin.model, kin, project.welds,
                                       static_scene=scene, use_rrt=use, rrt_max_iters=30)
                          for use in (False, True)]
        assert direct.status == "COLLISION" and routed.status == "CLEAR" and routed.transitions_rrt == (1,)
        data["transfer_obstacle"] = dict(without_rrt=summary(direct), with_rrt=summary(routed),
                                         comparison_s=perf_counter()-start)
    return data


def capture():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.resize(1860, 1220)
    win.show()
    station = win.station

    def scan(action, expected):
        start = perf_counter()
        win.actions_by_key[action].trigger()
        while station.busy:
            app.processEvents()
            sleep(.01)
            if perf_counter()-start > 180:
                raise TimeoutError(win.log_box.toPlainText())
        assert station.solved and station.solved.status == expected, win.log_box.toPlainText()
        return dict(**summary(station.solved), elapsed_s=perf_counter()-start)

    def grab(name):
        app.processEvents()
        v = win.viewport
        # Frame the actual, posed mesh vertices. Exclude the floor grid from the fit.
        points = []
        for group in station.view.actors.values():
            for actor in group:
                m = actor.user_matrix
                points.append(actor.mapper.dataset.points @ m[:3, :3].T + m[:3, 3])
        direction = np.array([3.4, -2.2, 1.25])
        direction /= np.linalg.norm(direction)
        right = np.cross([0., 0., 1.], direction)
        right /= np.linalg.norm(right)
        basis = np.column_stack([right, np.cross(direction, right), direction])
        local = np.vstack(points) @ basis
        center = basis @ ((local.min(0)+local.max(0))*.5)
        width, height, _ = np.ptp(local, axis=0)
        v.camera_position = (center+direction*5000., center, (0., 0., 1.))
        v.camera.parallel_projection = True
        v.camera.parallel_scale = .56*max(height, width*v.height()/v.width())
        v.renderer.ResetCameraClippingRange()
        v.render()
        QTest.qWait(180)
        image = win.grab()
        assert (image.width(), image.height()) == (1860, 1220), image.size()
        if not image.save(str(OUT/name)):
            raise OSError(name)
        print(name, flush=True)
        return name

    try:
        win.add_part(JOINT)
        win.detect()
        win.project.fixtures.append(block(45, (96, -200, 152)))
        kin = win.set_workstation_robot_from_hecz(ABB)
        win.actions_by_key["generate_one"].trigger()
        collision = scan("scan", "COLLISION")
        win.resizeDocks([win.bottom], [304], Qt.Vertical)
        app.processEvents()
        row = next(i for i, idx in enumerate(station.rows)
                   if idx == 21 and "link_4" in win.table.item(i, 5).text())
        win.table.selectRow(row)
        win.table.cellClicked.emit(row, 0)
        frame = station.timeline.frame
        pairs = [d.detail["pair"] for d in frame.diagnostics if d.code == "PE_COLLISION"]
        hit = {k for pair in pairs for k in pair if k.startswith(("link:", "torch:"))}
        assert {"link:link_4", "torch:枪体"} <= hit
        assert all(actor.prop.color.hex_rgb.lower() == RED.lower()
                   for key in hit for actor in station.view.actors[key])
        win.table.scrollToItem(win.table.item(row, 0), win.table.ScrollHint.PositionAtTop)
        collision.update(selected_frame=station.rows[row], pairs=pairs, work_angle_deg=win.active().work_angle_deg,
                         image=grab("02_m2_abb_irb2600_collision_highlight.png"))
        print(collision, flush=True)
        optimized = scan("optimize", "CLEAR")
        best = station.last_optimization
        assert best.feasible
        optimized.update(evaluations=best.evaluations, work_angle_deg=best.work_angle_deg,
                         travel_angle_deg=best.travel_angle_deg)
        solved = station.solved
        weld = [f for f in solved.frames if f.phase == "weld"]
        station.timeline.seek(weld[len(weld)//2].t_s)
        station.timeline.play()
        optimized["image"] = grab("01_m2_abb_irb2600_workstation_clear.png")
        assert station.timeline.timer.isActive() and station.timeline.frame.phase == "weld"
        station.timeline.pause()
        f8_clear = scan("scan", "CLEAR")
        f8_clear["replay_delta_deg"] = compare(solved, station.solved)
        exports = {}
        for ext in ("ls", "md", "csv", "json"):
            dest = OUT/f"M2ABB.{ext}"
            result = win.export_robot_program(dest) if ext == "ls" else win.export_process_report(dest)
            assert result.content and dest.read_bytes() == result.content
            exports[dest.name] = dest.stat().st_size
        project = win.project
        measured, details = measure(project, kin, program=station.program)
        details["ui_delta_deg"] = compare(solved, measured)
        dest = OUT/"M2ABB.weldproj"
        save_project(project, dest)
        restored = load_project(dest)
        assert restored.robots == project.robots and restored.cell == project.cell
        assert restored.programs == project.programs and restored.assets == project.assets
        restored_kin = load_robot(restored.robots[0], restored.assets)
        replay, reopened = measure(restored, restored_kin, program=restored.programs[0])
        data = restored.assets[restored.robots[0].urdf_file]
        assert data == ABB.read_bytes()
        reopened.update(max_joint_delta_deg=compare(solved, replay), robot_sha256=sha256(data).hexdigest())
        return dict(file=ABB.name, collision=collision, f9=optimized, f8_clear=f8_clear,
                    measured=details, reopened=reopened, exports_bytes=exports)
    finally:
        win.modified(False)
        win.close()
        app.processEvents()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(abb=capture(), single_seam={p.name: independent(p) for p in (ABB, FANUC, KUKA)})
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (OUT/"verify_m2_hecz_workstation.json").write_text(text+"\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
