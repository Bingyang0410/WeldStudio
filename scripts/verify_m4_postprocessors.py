"""Re-plan stock projects, read the three listings back independently and capture the Qt UI."""
import json
import os
from pathlib import Path
import re
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation

from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_part
from weldstudio.core.models import Project
from weldstudio.export import build_ir, export_program
from weldstudio.robot.kinematics import world_tcp
from weldstudio.robot.mount import component_station
from weldstudio.robot.robot_lib import iaii_cas_root
from weldstudio.trajectory.plan import plan_program
from weldstudio.welds.detector import detect_fillets

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"
STAMP = "2026-12-23T12:00:00Z"


def quaternion_pose(xyz, quat):
    assert quat[0] >= 0 and abs(np.linalg.norm(quat)-1) < 2e-12
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(quat[1:]+quat[:1]).as_matrix()
    m[:3, 3] = xyz
    return m


def euler_pose(values):
    m = np.eye(4)
    m[:3, 3] = values[:3]
    m[:3, :3] = Rotation.from_euler("ZYX", values[3:][::-1], degrees=True).as_matrix()
    return m


def axes(ir, point):
    return [v for key in ir.external_units for v in point.positioner_joints[key]]


def compare(poses, ir):
    expected = np.asarray([p.tcp_matrix for p in ir.points])
    actual = np.asarray(poses)
    assert actual.shape == expected.shape
    error = np.max(abs(actual-expected))
    assert error <= 1e-6, error
    delta = expected[:, :3, :3].transpose(0, 2, 1) @ actual[:, :3, :3]
    return dict(max_matrix_err=float(error),
                max_pos_err_mm=float(np.linalg.norm((actual-expected)[:, :3, 3], axis=1).max()),
                max_rot_err_deg=float(np.degrees(Rotation.from_matrix(delta).magnitude()).max()))


def read_rapid(text, ir, joint=False):
    lines = [line.strip() for line in text.splitlines()]
    assert re.fullmatch(r"MODULE [A-Z][A-Z_0-9]{0,31}", lines[0])
    assert lines[-2:] == ["ENDPROC", "ENDMODULE"]
    body = lines[lines.index("PROC main()")+1:-2]
    ref = ir.frame_ref

    def record(prefix):
        row, = [line for line in lines if line.startswith(prefix+" :=")]
        return json.loads(row.split(":=")[1][:-1].replace("TRUE", "true").replace("FALSE", "false"))

    tool = record(f"PERS tooldata tool{ref.utool_num}")
    obj = record(f"PERS wobjdata wobj{ref.uframe_num}")
    assert tool[0] and obj[:3] == [False, True, ""]
    for pose, target in [(tool[1], ref.flange_tcp), (obj[3], ref.user_frame_matrix), (obj[4], np.eye(4))]:
        assert np.max(abs(quaternion_pose(*pose)-np.reshape(target, (4, 4)))) < 1e-6

    points, joints, expected_moves = {}, {}, []
    for kind, i, data in re.findall(r"CONST (robtarget p|jointtarget j)(\d+) := (.*);", text):
        table = points if kind[0] == "r" else joints
        assert int(i) not in table
        table[int(i)] = json.loads(data)
    schedules = list(dict.fromkeys(s.process for s in ir.weld_summaries))
    for k, process in enumerate(schedules, 1):
        assert record(f"LOCAL CONST speeddata v_weld{k}") == [process.speed_mm_s, 500, 5000, 1000]
        assert record(f"PERS seamdata seam{k}")
        assert record(f"PERS welddata weld{k}")[0] == process.speed_mm_s
        if process.weave:
            assert record(f"PERS weavedata weave{k}")[3] == process.weave_width_mm
    poses, qerr = [], 0.
    for p in ir.points:
        i = p.index
        ext = axes(ir, p)
        padding = ext+[9e9]*(6-len(ext))
        if joint or p.motion_type == "joint":
            q, external = joints[i]
            qerr = max(qerr, float(np.max(abs(np.subtract(q, p.joints_deg)))))
            np.testing.assert_allclose(external, padding, rtol=0, atol=1e-8)
        if not joint or p.phase == "weld":
            xyz, quat, conf, external = points[i]
            actual = quaternion_pose(xyz, quat)
            assert np.max(abs(actual-p.tcp_matrix)) <= 1e-6
            poses.append(actual)
            assert conf == [int(p.joints_deg[j]//90) for j in (0, 3, 5)]+[0]
            np.testing.assert_allclose(external, padding, rtol=0, atol=1e-8)
        if p.phase == "weld":
            k = schedules.index(p.process)+1
            ops = {"start": ["ArcLStart"], "end": ["ArcLEnd"], "none": ["ArcL"],
                   "start_end": ["ArcLStart", "ArcLEnd"]}[p.arc_event]
            for op in ops:
                expected_moves.append((op, f"p{i}", k, p.process.weave))
        elif joint or p.motion_type == "joint":
            expected_moves.append(("MoveAbsJ", f"j{i}", 0, False))
        else:
            expected_moves.append(("MoveL", f"p{i}", 0, False))
    moves = [line for line in body if line.startswith(("Move", "Arc"))]
    for line, (op, target, k, weave) in zip(moves, expected_moves, strict=True):
        assert line.startswith(f"{op} {target}, ")
        assert line.endswith(f", fine, tool{ref.utool_num}\\WObj:=wobj{ref.uframe_num};")
        assert ("\\Weave" in line) == weave
        if k:
            assert f"v_weld{k}, seam{k}, weld{k}," in line or f"v_weld{k}, seam{k}, weld{k}\\" in line
        if weave:
            assert f"\\Weave:=weave{k}," in line
    assert qerr < 1e-6
    data = dict(arc_pairs=text.count("ArcLEnd "), weave_passes=sum(
        line.startswith("ArcLStart ") and "\\Weave" in line for line in body),
        max_joint_err_deg=qerr, robtargets=len(points), jointtargets=len(joints))
    if not joint:
        data.update(compare(poses, ir))
    return data


def read_inform(text, ir, ratios=None):
    lines = text.splitlines()
    assert lines[0] == "/JOB" and re.fullmatch(r"//NAME [A-Z][A-Z_0-9]{0,7}", lines[1])
    assert lines[2] == "//POS" and lines[-1] == "END"
    n = len(ir.points)
    assert lines[3] == f"///NPOS {n},0,{n if ir.external_units else 0},0,0,0"
    assert lines[4] == f"///TOOL {ir.frame_ref.utool_num}"
    start = lines.index("//INST")
    assert re.fullmatch(r"///DATE \d{4}/\d\d/\d\d \d\d:\d\d", lines[start+1])
    assert lines[start+2:start+5] == ["///ATTR SC,RW", "///GROUP1 RB1"+(",ST1" if ir.external_units else ""), "NOP"]
    if ratios is None:
        assert lines[5:7] == ["///POSTYPE BASE", "///RECTAN"] and lines[7].startswith("///RCONF ")
    else:
        assert lines[5:7] == ["///POSTYPE PULSE", "///PULSE"]
    records = re.findall(r"^(E?C)(\d{5})=(.+)$", "\n".join(lines[:start]), re.M)
    robot = [(int(i), v) for prefix, i, v in records if prefix == "C"]
    station = [(int(i), v) for prefix, i, v in records if prefix == "EC"]
    assert [i for i, _ in robot] == list(range(n))
    assert [i for i, _ in station] == (list(range(n)) if ir.external_units else [])
    commands = [line for line in lines[start+5:-1] if not line.startswith("'")]
    actual, expected, errors = [], [], []
    schedules = list(dict.fromkeys(s.process for s in ir.weld_summaries))
    for (i, data), p in zip(robot, ir.points, strict=True):
        values = data.split(",")
        assert len(values) == 6
        if ratios is None:
            assert all(re.fullmatch(r"-?\d+\.\d{6}", v) for v in values)
            actual.append(euler_pose(list(map(float, values))))
        else:
            pulse = np.array(list(map(int, values)))
            np.testing.assert_array_equal(pulse, np.rint(np.multiply(p.joints_deg, ratios)))
            diff = abs(pulse/ratios-p.joints_deg)
            assert np.all(diff <= 1./np.asarray(ratios))
            errors.append(float(max(diff)))
        if station:
            np.testing.assert_allclose(list(map(float, station[i][1].split(","))), axes(ir, p), rtol=0, atol=1e-6)
        cmd = (f"MOVJ C{i:05d} VJ={p.speed_pct:.2f}" if p.motion_type == "joint" else
               f"MOVL C{i:05d} V={p.speed_mm_s:.2f}")
        expected.append(cmd+(f" +MOVJ EC{i:05d} VJ={p.speed_pct:.2f}" if station else ""))
        if p.arc_event == "none":
            continue
        proc = p.process
        k = schedules.index(proc)+1
        if p.arc_event in ("start", "start_end"):
            expected.append(f"ARCON ASF#({k})")
            if proc.arc_start_s:
                expected.append(f"TIMER T={proc.arc_start_s:.2f}")
            if proc.weave:
                expected.append(f"WVON WEV#({k})")
        if p.arc_event in ("end", "start_end"):
            if proc.weave:
                expected.append("WVOF")
            expected.append(f"ARCOF AEF#({k})")
            if proc.arc_end_s:
                expected.append(f"TIMER T={proc.arc_end_s:.2f}")
    assert commands == expected
    data = dict(arc_pairs=text.count("ARCOF "), weave_passes=text.count("WVOF"),
                robot_points=len(robot), station_points=len(station))
    if errors:
        data["max_joint_err_deg"] = max(errors)
    else:
        data.update(compare(actual, ir))
    return data


def read_ls(text, ir):
    assert text.startswith("/PROG") and text.endswith("/END\r\n")
    blocks = re.findall(r"P\[(\d+)\]\{(.*?)\};", text.split("/POS\r\n")[1], re.S)
    poses = []
    for (i, block), p in zip(blocks, ir.points, strict=True):
        assert int(i) == p.index
        poses.append(euler_pose([float(re.search(rf"{k} = ([-.\d]+)", block)[1]) for k in "XYZWPR"]))
        external = [float(v) for v in re.findall(r"J\d+ = ([-.\d]+)", block)]
        np.testing.assert_allclose(external, axes(ir, p), atol=1e-6, rtol=0)
    assert text.count("Arc Start[") == text.count("Arc End[") == len(ir.weld_summaries)
    return dict(**compare(poses, ir), arc_pairs=text.count("Arc End["), weave_passes=text.count("Weave End"))


def verify_file(path, result, project, solved):
    raw = path.read_bytes()
    assert result.content == raw and result.is_complete
    text = raw.decode("ascii")
    assert "DO NOT RUN" in text and "UNSAFE DRAFT" not in text
    ir = build_ir(project, solved)
    mode = result.metadata["pose_mode"]
    if path.suffix == ".ls":
        metrics = read_ls(text, ir)
    elif path.suffix == ".mod":
        metrics = read_rapid(text, ir, mode == "joint")
        if mode == "joint":
            vectors = [json.loads(data)[0] for data in re.findall(r"CONST jointtarget j\d+ := (.*);", text)]
            metrics.update(compare([world_tcp(solved.kin, q, solved.base, solved.flange_tcp) for q in vectors], ir))
    else:
        metrics = read_inform(text, ir, 1000. if mode == "pulse" else None)
    assert metrics["arc_pairs"] == len(ir.weld_summaries)
    assert metrics["weave_passes"] == sum(w.process.weave for w in ir.weld_summaries)
    passes = [w.process.pass_name for w in ir.weld_summaries if w.pass_index is not None]
    for i, name in enumerate(passes, 1):
        assert f"PASS {i} {name.upper()}" in text.upper()
    return dict(status=solved.status, points=len(ir.points), bytes=len(raw), pose_mode=mode,
                passes=passes, external_units=ir.external_units, warnings=result.warnings, **metrics)


def abb_cell():
    path = iaii_cas_root()/"components"/"Robot"/"ABB"/"IRB2600-20_1.65.hecz"
    if not path.is_file():
        return None
    part, geometry = import_part(EXAMPLES/"t_joint_assembly.step")
    project = Project(parts=[part])
    project.welds = detect_fillets(geometry, part, .5, cell=project.cell)[:1]
    project, kin = component_station(project, path, path.read_bytes())
    project.welds[0].work_angle_deg = 68.
    solved = plan_program(project, kin.model, kin, project.welds)
    assert solved.status == "CLEAR"
    result = export_program("abb_rapid", project, solved, program_name="M4_IRB2600", timestamp=STAMP)
    dest = OUT/"M4_irb2600_abb.mod"
    dest.write_bytes(result.content)
    return verify_file(dest, result, project, solved)


def capture(win):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from weldstudio.app.export_dialog import ProgramOptions

    win.resizeDocks([win.bottom], [354], Qt.Vertical)
    frames = [f for f in win.station.solved.frames if f.phase == "weld"]
    win.station.timeline.seek(frames[len(frames)//2].t_s)
    win.viewport.orient()
    win.viewport.render()
    dialog = ProgramOptions(win)
    # Keep the live options panel and its actual combo list inside the app-only grab.
    dialog.setWindowFlags(Qt.Widget)
    dialog.setAutoFillBackground(True)
    dialog.setStyleSheet("QDialog {background:white; border:1px solid #96b4ce; border-radius:8px;}")
    dialog.plugins.setCurrentIndex(dialog.plugins.findData("abb_rapid"))
    dialog.resize(445, dialog.sizeHint().height())
    dialog.move(win.width()-dialog.width()-30, 178)
    dialog.show()
    dialog.raise_()
    QTest.qWait(200)
    combo = dialog.plugins
    combo.showPopup()
    popup = combo.view().window()
    popup.setFixedHeight(popup.height())
    popup.setParent(dialog, Qt.Widget)
    dialog.layout().insertRow(2, "", popup)
    popup.show()
    popup.raise_()
    dialog.resize(445, dialog.layout().heightForWidth(445))
    QTest.qWait(200)
    image = win.grab()
    assert (image.width(), image.height()) == (1860, 1220)
    name = "01_m4_multibrand_export.png"
    assert image.save(str(OUT/name))
    combo.hidePopup()
    dialog.close()
    return name


def desktop():
    from PySide6.QtWidgets import QApplication
    from weldstudio.app.main_window import MainWindow

    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.resize(1860, 1220)
    win.show()
    files = {}

    def scan():
        win.actions_by_key["scan"].trigger()
        deadline = monotonic()+60
        while win.station.busy:
            app.processEvents()
            sleep(.01)
            if monotonic() > deadline:
                raise TimeoutError("F8")
        assert win.station.solved and win.station.solved.status == "CLEAR"

    def emit(name, plugin, mode="cartesian", *, program_name=None):
        dest = OUT/name
        result = win.export_robot_program(dest, plugin, pose_mode=mode, timestamp=STAMP,
                                          program_name=program_name or dest.stem.upper())
        files[name] = verify_file(dest, result, win.project, win.station.solved)

    try:
        win.demo_robot()
        scan()
        assert len(win.station.solved.frames) == 42
        emit("M4_cell_abb_joint.mod", "abb_rapid", "joint")
        emit("M4_cell_yaskawa_pulse.jbi", "yaskawa_inform", "pulse", program_name="M4YPULSE")
        emit("M4_cell_fanuc.ls", "fanuc_ls", program_name="M4FANUC")
        emit("M4_cell_abb.mod", "abb_rapid")
        emit("M4_cell_yaskawa_rect.jbi", "yaskawa_inform", program_name="M4YRECT")
        image = capture(win)
        win.select("setting", win.project.settings[0])
        win.properties.pass_editor.example.click()
        scan()
        assert len(win.station.solved.program.segments) == 13
        emit("M4_multipass_abb.mod", "abb_rapid")
        emit("M4_multipass_yaskawa.jbi", "yaskawa_inform", program_name="M4YPASS")
        for key in ("M4_multipass_abb.mod", "M4_multipass_yaskawa.jbi"):
            assert files[key]["passes"] == ["Root", "Fill", "Cap"]
            assert files[key]["arc_pairs"] == 3 and files[key]["weave_passes"] == 1
        return dict(image=image, files=files)
    finally:
        win.modified(False)
        win.close()
        app.processEvents()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = desktop()
    measured = abb_cell()
    if measured:
        report["files"]["M4_irb2600_abb.mod"] = measured
    report["irb2600_available"] = measured is not None
    report["scope"] = "Offline text round trips only. No controller or compiler validation."
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (OUT/"verify_m4_postprocessors.json").write_text(text+"\n", encoding="utf-8")
    for key, data in report["files"].items():
        print(key, {k: v for k, v in data.items() if k != "warnings"})


if __name__ == "__main__":
    main()
