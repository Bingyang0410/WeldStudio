"""Exercise the live workcell UI. Only the bundled example is ever serialized."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio import EXAMPLES
from weldstudio.app.library_dialog import LibraryDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.collision.checker import check_project
from weldstudio.collision.scene import _fixture_mesh
from weldstudio.core.project_io import load_project, save_project, validate_project
from weldstudio.robot import load_robot
from weldstudio.robot.platforms import ENV_TABLE, ENV_PEDESTAL
from weldstudio.robot.robot_lib import iaii_cas_root
from weldstudio.trajectory.plan import plan_program

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"
ABB = iaii_cas_root()/"components"/"Robot"/"ABB"/"IRB2600-20_1.65.hecz"
TEE = EXAMPLES/"t_joint_assembly.step"
SHIP = Path(r"E:\Welding Software\组立数模汇总\数模汇总\1：3缩小版真实组立件\1-BK3Q.STEP")


def capture(widget, name):
    QApplication.processEvents()
    QTest.qWait(300)
    image = widget.grab()
    assert (image.width(), image.height()) == (1860, 1220), image.size()
    if not image.save(str(OUT/name)):
        raise OSError(name)
    print(name, flush=True)
    return name


def dimensions(win, result):
    fixtures = {}
    for f in win.project.fixtures:
        mesh = _fixture_mesh(f, win.project.assets).apply_transform(np.reshape(f.placement, (4, 4)))
        assert mesh.is_volume and mesh.is_watertight and np.isfinite(mesh.vertices).all()
        fixtures[f.id] = dict(bounds_mm=mesh.bounds.tolist(), dimensions_mm=mesh.extents.tolist(),
                              watertight=bool(mesh.is_watertight), volume_mm3=float(mesh.volume),
                              faces=len(mesh.faces))
    part, = win.project.parts
    table = fixtures[ENV_TABLE]["bounds_mm"]
    lo, hi = win.geometry[part.id].world_mesh(part).bounds
    errors = [abs(lo[2]-table[1][2]), abs(table[0][2]-result["floor_z"]),
              abs(win.viewport.floor_z-result["floor_z"])]
    data = dict(fixtures=fixtures, table_mm=result["table_dims_mm"], z_floor_mm=result["floor_z"],
                part_bounds_mm=[lo.tolist(), hi.tolist()], table_contact_error_mm=float(errors[0]))
    if ENV_PEDESTAL in fixtures:
        pedestal = fixtures[ENV_PEDESTAL]["bounds_mm"]
        view = win.station.view
        base_min = min(a.bounds[4] for a in view.actors["link:"+view.kin.links[0]])
        errors += [abs(pedestal[0][2]-table[0][2]), abs(pedestal[1][2]-base_min)]
        data.update(pedestal_height_mm=pedestal[1][2]-pedestal[0][2], coplanar_error_mm=errors[-2],
                    base_contact_error_mm=errors[-1])
    assert max(errors) <= 1e-6, errors
    return data


def cad_verification(win):
    win.project.name = "T 型接头 · 工作环境"
    win.add_part(TEE)
    win.detect()
    assert len(win.project.welds) == 2
    result = win.setup_stable_workcell()
    data = dimensions(win, result)
    win.tabs.setCurrentWidget(win.log_box)
    win.resizeDocks([win.bottom], [194], Qt.Vertical)
    QApplication.processEvents()
    win.viewport.orient()
    data["image"] = capture(win, "01_m6_cad_worktable_grounded.png")

    # Inject an actual interference on a separate copy in free-torch mode.
    blocked = deepcopy(win.project)
    table, = blocked.fixtures
    pose = np.reshape(table.placement, (4, 4)).copy()
    pose[2, 3] += 70.
    table.placement = tuple(pose.ravel().tolist())
    reports = check_project(blocked, win.geometry)
    hits = [s for report in reports.values() for s in report.conflicts
            if any(h.startswith(table.name+" / ") for h in s.hits)]
    assert hits and all("PE_COLLISION" in s.codes for s in hits)
    data["f7"] = dict(test="raised table +70 mm on a copy", table_hit_stations=len(hits),
                      hits=sorted({h for s in hits for h in s.hits if h.startswith(table.name+" / ")}))

    library = LibraryDialog(win)
    library.resize(1860, 1220)
    library.show()
    QApplication.processEvents()
    branch = library.asset_tree.topLevelItem(0)
    assert branch.childCount() == 6
    library.asset_tree.setColumnWidth(0, 532)
    library.asset_tree.setCurrentItem(branch.child(1))
    assert not library.asset_preview.pixmap().isNull() and library.btn_platform_mount.isEnabled()
    data["library_image"] = capture(library, "03_m6_library_worktable_presets.png")
    library.reject()
    return data


def round_trip():
    # Keep the production model out of all archives, including temporary ones.
    project = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    project.positioners.clear()
    project.fixtures.clear()
    project.programs.clear()
    win = MainWindow()
    try:
        win.set_project(project)
        win.setup_stable_workcell(add_risers=True)
        win.station.generate()
        with TemporaryDirectory(dir=OUT) as folder:
            path = Path(folder)/"workcell.weldproj"
            save_project(project, path)
            restored = load_project(path)
        validate_project(restored)
        assert project == restored
        solutions = []
        for p in (project, restored):
            model = p.robots[0]
            kin = load_robot(model, p.assets)
            solved = plan_program(p, model, kin, p.welds, program=p.programs[0])
            assert solved.status == "CLEAR", solved.report.code_counts
            solutions.append([frame.joints_deg for frame in solved.frames])
        np.testing.assert_allclose(*solutions, rtol=0, atol=1e-9)
        return dict(source="demo_mvp2_cell.weldproj / fixed table with risers", equal=True,
                    replan="CLEAR", stations=len(solutions[0]), fixtures=len(project.fixtures),
                    max_joint_delta_deg=float(np.max(abs(np.subtract(*solutions)))))
    finally:
        win.modified(False)
        win.close()


def robot_verification(win):
    path = SHIP if SHIP.is_file() else TEE
    digest = sha256(path.read_bytes()).digest()
    win.project.name = path.stem+" · ABB IRB 2600"
    win.add_part(path)
    win.setup_stable_workcell()
    win.detect()
    welds = win.project.welds
    if path == SHIP:
        assert len(welds) == 4
        root, = [w for w in welds if w.length > 400 and w.approach_dir[2] > 0]
        welds.insert(0, welds.pop(welds.index(root)))
        base = np.eye(4)
        base[:2, :2] = [[0., -1.], [1., 0.]]
        base[:3, 3] = [100., -1040., 0.]
    else:
        base = None
        welds[0].work_angle_deg = 68.
    kin = win.set_workstation_robot_from_hecz(ABB, base_matrix=base)
    result = win.setup_stable_workcell()
    data = dimensions(win, result)
    win.select("weld", win.project.welds[0])
    win.actions_by_key["generate_one"].trigger()
    assert sum(s.phase == "weld" for s in win.station.program.segments) == 1
    start = perf_counter()
    win.actions_by_key["scan"].trigger()
    while win.station.busy:
        QApplication.processEvents()
        sleep(.01)
        if perf_counter()-start > 240:
            win.station.cancel()
            raise TimeoutError(win.log_box.toPlainText())
    elapsed = perf_counter()-start
    solved = win.station.solved
    assert solved, win.log_box.toPlainText()
    print("F8", solved.status, solved.report.code_counts,
          sorted({h for s in solved.report.samples for h in s.hits}), flush=True)
    assert solved.status == "CLEAR" and all(f.status == "CLEAR" and not f.diagnostics for f in solved.frames)
    assert win.table.rowCount() == 5 and all(win.table.item(i, 0).text().strip() == "CLEAR" for i in range(5))
    frames = [f for f in solved.frames if f.phase == "weld"]
    win.station.timeline.seek(frames[len(frames)//2].t_s)
    assert win.station.timeline.frame.phase == "weld"
    win.resizeDocks([win.bottom], [300], Qt.Vertical)
    QApplication.processEvents()
    v = win.viewport
    v.fit_workcell(win.station.view.world_points(), (-3.2, -1.9, 1.55))
    v.renderer.ResetCameraClippingRange()
    v.render()
    image = capture(win, "02_m6_abb_irb2600_full_workcell_clear.png")
    assert digest == sha256(path.read_bytes()).digest()
    data.update(input=path.name, fallback=path == TEE, source_unchanged=True, robot=kin.model.name,
                component=ABB.name, seams=len(welds), selected_mm=welds[0].length, image=image,
                f8=dict(status=solved.status, stations=len(solved.frames), seconds=elapsed,
                        segments=win.table.rowCount(), conflicts=len(solved.report.conflicts),
                        codes=solved.report.code_counts))
    return data


def main():
    if not ABB.is_file():
        raise SystemExit("未找到授权的本地 ABB IRB 2600 组件，无法完成整机验收。")
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, verify in (("cad", cad_verification), ("robot", robot_verification)):
        win = MainWindow()
        win.resize(1860, 1220)
        win.show()
        try:
            report[name] = verify(win)
        finally:
            win.modified(False)
            win.close()
            QApplication.processEvents()
    report["round_trip"] = round_trip()
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    (OUT/"verify_m6_workcell_environment.json").write_text(text+"\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
