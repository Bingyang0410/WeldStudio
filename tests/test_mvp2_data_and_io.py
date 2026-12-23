"""MVP-2a contracts. Real URDF/STL bytes, no IK, scene or Qt dependencies."""
from hashlib import sha256
import json
from zipfile import ZipFile

from jsonschema import Draft202012Validator
import pytest
import trimesh

from weldstudio import EXAMPLES
from weldstudio.core import project_io as io
from weldstudio.core.models import (
    ANGLE_UNIT, IDENTITY, LENGTH_UNIT, PE_CODES, PE_COLLISION, PE_IK_NO_CONVERGE,
    PE_IK_UNREACHABLE, PE_JOINT_LIMIT, PE_NOT_CHECKED, PE_SINGULARITY, PHASES,
    TRANSFORM_CHAIN, AssetRecord, CollisionReport, CollisionSample, CorrectionResult,
    Diagnostic, Fixture, Positioner, PositionerAxis, Program, ProgramSegment, Project,
    RobotModel, WeldError,
)
from weldstudio.core.schema import PROGRAM_SCHEMA, ROBOT_SCHEMA, SCHEMAS

URDF = "assets/robots/unit_1/model.urdf"
MESH = "assets/robots/unit_1/meshes/arm.stl"
MODEL = b"""<?xml version="1.0"?>
<robot name="probe">
  <link name="base"/>
  <link name="arm">
    <collision><geometry><mesh filename="meshes/arm.stl"/></geometry></collision>
    <visual><geometry><mesh filename="assets/robots/unit_1/meshes/arm.stl"/></geometry></visual>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
    <limit lower="-2" upper="2" effort="5" velocity="1"/>
  </joint>
</robot>"""
PLACEMENT = (0., -1., 0., 12., 1., 0., 0., 23., 0., 0., 1., 34., 0., 0., 0., 1.)
BASE = {"project.json", "welds.json", "settings.json", "cell.json"}


@pytest.fixture
def full(demo):
    robot = RobotModel("铰接臂", URDF, PLACEMENT, (12.,))
    demo.robots.append(robot)
    demo.assets = {URDF: MODEL, MESH: trimesh.creation.box([.06, .07, .2]).export(file_type="stl")}
    demo.positioners.append(Positioner("positioner_2axis", IDENTITY, robot.id, [
        PositionerAxis("revolute", PLACEMENT, (-135., 180.), 5.),
        PositionerAxis("prismatic", IDENTITY, (0., 500.), 120.),
    ]))
    demo.fixtures.append(Fixture("夹爪", (demo.parts[0].id,),
                                 {"kind": "box", "size_mm": [20., 30., 45.]}, PLACEMENT))
    wid = demo.welds[0].id
    demo.programs.append(Program(robot.id, [
        ProgramSegment("home", joint_mode="explicit", joints=(12.,)),
        ProgramSegment("approach", wid, approach_mm=35.5),
        ProgramSegment("weld", wid, speed_mm_s=11., process="默认"),
        ProgramSegment("retract", wid),
        ProgramSegment("transition", joint_mode="explicit", joints=(42.,)),
    ], (12.,)))
    return demo


def unpack(path):
    with ZipFile(path) as z:
        assert z.testzip() is None
        return {name: z.read(name) for name in z.namelist()}


def pack(path, files):
    with ZipFile(path, "w") as z:
        for name, raw in files.items():
            z.writestr(name, raw)


def rejected(code, fn, *args):
    with pytest.raises(WeldError) as exc:
        fn(*args)
    assert exc.value.code == code and exc.value.detail


@pytest.fixture
def archive(tmp_path, full):
    path = tmp_path/"device.weldproj"
    io.save_project(full, path)
    return path, unpack(path)


def test_frozen_interfaces():
    assert (LENGTH_UNIT, ANGLE_UNIT) == ("mm", "deg")
    assert TRANSFORM_CHAIN == "T_world_base · T_base_robot · … · T_flange_tcp"
    assert PHASES == ("home", "approach", "weld", "retract", "transition", "park")
    assert CorrectionResult(PLACEMENT, "manual", .8).offset_matrix == PLACEMENT
    assert PE_CODES == {"PE_COLLISION", "PE_JOINT_LIMIT", "PE_JOINT_FLIP", "PE_JOINT_WRAP",
                        "PE_IK_UNREACHABLE", "PE_IK_NO_CONVERGE", "PE_NOT_CHECKED",
                        "PE_SINGULARITY", "PE_CHAIN_UNSUPPORTED", "PE_URDF_INVALID"}
    for schema in (ROBOT_SCHEMA, PROGRAM_SCHEMA):
        Draft202012Validator.check_schema(schema)


def test_legacy_four_documents_only(tmp_path, demo):
    assert not (demo.robots or demo.positioners or demo.fixtures or demo.programs or demo.assets)
    original = unpack(EXAMPLES/"demo_project.weldproj")
    path = tmp_path/"legacy.weldproj"
    io.save_project(demo, path)
    saved = unpack(path)
    assert set(saved) == BASE | {f"parts/{demo.parts[0].id}.step"}
    assert set(SCHEMAS) == BASE
    for name, schema in SCHEMAS.items():
        data = json.loads(saved[name])
        Draft202012Validator(schema).validate(data)
        assert data == json.loads(original[name])
    assert io.load_project(path) == demo


def test_extended_round_trip(archive, full, tmp_path):
    path, files = archive
    assert set(files) == (BASE | {"robot.json", "program.json", URDF, MESH,
                                  f"parts/{full.parts[0].id}.step"})
    assert json.loads(files["robot.json"])["robot-schema"] == "weldstudio/robot/1"
    assert json.loads(files["program.json"])["program-schema"] == "weldstudio/program/1"
    assert json.loads(files["cell.json"]) == json.loads(unpack(EXAMPLES/"demo_project.weldproj")["cell.json"])
    assert "part_ids" not in json.loads(files["welds.json"])[0]
    loaded = io.load_project(path)
    assert loaded == full
    assert loaded.asset_records == [AssetRecord(k, len(v), sha256(v).hexdigest()) for k, v in full.assets.items()]
    assert not (tmp_path/"assets").exists()
    path.unlink()  # the loaded project owns its bytes, independent of the original archive
    io.save_project(loaded, path)
    assert unpack(path) == files


@pytest.mark.parametrize("envelope", [{"kind": "cylinder", "radius_mm": 7., "height_mm": 8.},
                                       {"kind": "mesh", "path": MESH}])
def test_robot_only(tmp_path, full, envelope):
    full.programs.clear()
    full.fixtures[0].envelope = envelope
    path = tmp_path/"robot.weldproj"
    io.save_project(full, path)
    assert "program.json" not in unpack(path)
    assert io.load_project(path) == full


def test_world_positioner_without_robot(tmp_path):
    project = Project(positioners=[Positioner("linear_track", IDENTITY,
                                             axes=[PositionerAxis("prismatic")])])
    path = tmp_path/"external.weldproj"
    io.save_project(project, path)
    files = unpack(path)
    assert set(files) == BASE | {"robot.json"}
    doc = json.loads(files["robot.json"])
    del doc["positioners"][0]["parent"]
    files["robot.json"] = json.dumps(doc)
    pack(path, files)
    assert io.load_project(path) == project


@pytest.mark.parametrize("change,code", [
    ("missing_urdf", "ERR_MISSING_ASSET"), ("missing_mesh", "ERR_MISSING_ASSET"),
    ("missing_record", "ERR_MISSING_ASSET"), ("duplicate_record", "ERR_DUPLICATE_ASSET"),
    ("unexpected", "ERR_PACKAGE"), ("size", "ERR_ASSET_SIZE"), ("hash", "ERR_ASSET_HASH"),
    ("missing_station", "ERR_REFERENCE"), ("root_array", "ERR_SCHEMA"),
    ("unknown_robot", "ERR_SCHEMA_VERSION"), ("unknown_program", "ERR_SCHEMA_VERSION"),
    ("missing_version", "ERR_SCHEMA"), ("missing_base", "ERR_SCHEMA"),
    ("missing_axes", "ERR_SCHEMA"), ("no_axes", "ERR_SCHEMA"), ("missing_asset_path", "ERR_SCHEMA"),
    ("missing_asset_hash", "ERR_SCHEMA"), ("missing_asset_size", "ERR_SCHEMA"),
    ("missing_robot", "ERR_SCHEMA"), ("missing_mode", "ERR_SCHEMA"),
    ("bad_phase", "ERR_SCHEMA"), ("bad_mode", "ERR_SCHEMA"),
    ("bad_parent", "ERR_REFERENCE"), ("bad_holds", "ERR_REFERENCE"),
    ("bad_robot", "ERR_REFERENCE"), ("bad_weld", "ERR_REFERENCE"),
    ("extra_field", "ERR_SCHEMA"), ("extra_envelope", "ERR_SCHEMA"),
    ("extra_segment", "ERR_SCHEMA"), ("bad_pos", "ERR_INVALID_MATRIX"),
    ("bad_axis", "ERR_INVALID_MATRIX"), ("bad_fixture", "ERR_INVALID_MATRIX"),
    ("bad_base", "ERR_INVALID_MATRIX"), ("bad_limit", "ERR_SCHEMA"),
    ("bad_home", "ERR_SCHEMA"), ("bad_joints", "ERR_SCHEMA"), ("bad_explicit", "ERR_SCHEMA"),
    ("bad_ik", "ERR_SCHEMA"), ("duplicate_robot", "ERR_SCHEMA"), ("duplicate_segment", "ERR_SCHEMA"),
    ("duplicate_program", "ERR_SCHEMA"), ("speed", "ERR_SCHEMA"),
    ("unknown_envelope", "ERR_SCHEMA"), ("bad_envelope", "ERR_MISSING_ASSET"),
])
def test_reject_inconsistent_package(archive, change, code):
    path, files = archive
    station, plans = (json.loads(files[f]) for f in ("robot.json", "program.json"))
    r, pos, fixture, record = (station[k][0] for k in ("robots", "positioners", "fixtures", "assets"))
    axis = pos["axes"][0]
    prog = plans["programs"][0]
    seg = prog["segments"][2]
    actions = {
        "missing_urdf": lambda: files.pop(URDF),
        "missing_mesh": lambda: files.pop(MESH),
        "missing_record": lambda: station["assets"].pop(0),
        "duplicate_record": lambda: station["assets"].append(record),
        "unexpected": lambda: files.update({"assets/extra.stl": b"?"}),
        "size": lambda: record.update(size=record["size"]+1),
        "hash": lambda: files.update({MESH: b"!"*len(files[MESH])}),
        "unknown_robot": lambda: station.update({"robot-schema": "weldstudio/robot/2"}),
        "unknown_program": lambda: plans.update({"program-schema": "weldstudio/program/9"}),
        "missing_version": lambda: station.pop("robot-schema"),
        "missing_base": lambda: r.pop("base_matrix"),
        "missing_axes": lambda: pos.pop("axes"),
        "no_axes": lambda: pos.update(axes=[]),
        "missing_asset_path": lambda: record.pop("path"),
        "missing_asset_hash": lambda: record.pop("sha256"),
        "missing_asset_size": lambda: record.pop("size"),
        "missing_robot": lambda: prog.pop("robot_id"),
        "missing_mode": lambda: seg.pop("joint_mode"),
        "bad_phase": lambda: seg.update(phase="walk"),
        "bad_mode": lambda: seg.update(joint_mode="guess"),
        "bad_parent": lambda: pos.update(parent="ghost"),
        "bad_holds": lambda: fixture.update(holds=["ghost"]),
        "bad_robot": lambda: prog.update(robot_id="ghost"),
        "bad_weld": lambda: seg.update(weld_id="ghost"),
        "extra_field": lambda: r.update(dummy=True),
        "extra_envelope": lambda: fixture["envelope"].update(other=10),
        "extra_segment": lambda: seg.update(extra=5),
        "bad_pos": lambda: pos.update(placement=[0]*16),
        "bad_axis": lambda: axis.update(axis_matrix=[0]*16),
        "bad_fixture": lambda: fixture.update(placement=[0]*16),
        "bad_base": lambda: r.update(base_matrix=[0]*16),
        "bad_limit": lambda: axis.update(limit=[5, -5]),
        "bad_home": lambda: axis.update(home=5000),
        "bad_joints": lambda: prog.update(home_joints=[1, 2]),
        "bad_explicit": lambda: prog["segments"][0].update(joints=[]),
        "bad_ik": lambda: seg.update(joints=[5]),
        "duplicate_robot": lambda: station["robots"].append(r),
        "duplicate_segment": lambda: prog["segments"].append(seg),
        "duplicate_program": lambda: plans["programs"].append(prog),
        "speed": lambda: seg.update(speed_mm_s=0),
        "unknown_envelope": lambda: fixture.update(envelope={"kind": "alien"}),
        "bad_envelope": lambda: fixture.update(envelope={"kind": "mesh", "path": "assets/missing.stl"}),
    }
    if change in actions:
        actions[change]()
    files["robot.json"] = json.dumps([] if change == "root_array" else station)
    files["program.json"] = json.dumps(plans)
    if change == "missing_station":
        del files["robot.json"]
    pack(path, files)
    rejected(code, io.load_project, path)


def test_duplicate_zip(archive):
    path, _ = archive
    with ZipFile(path, "a") as z, pytest.warns(UserWarning, match="Duplicate"):
        z.writestr(MESH, b"bad")
    rejected("ERR_PACKAGE", io.load_project, path)


@pytest.mark.parametrize("bad", [
    "../bad.stl", "assets/../outside.stl", "/abs.stl", "D:/temp/bad.stl", "C:rel.stl",
    r"\\host\share\m.stl", r"assets\mesh.stl", "assets//broken", "assets/./x",
    "assets/http://example.invalid", "file:///abs.stl", "package://unit/arm.stl",
    "https://example.invalid/x", "assets/%2e%2e/file", "assets/raw:stream",
])
def test_path_guard_read_and_write(archive, full, bad):
    path, files = archive
    saved = path.read_bytes()
    full.assets[bad] = b"x"
    rejected("ERR_ASSET_PATH", io.save_project, full, path)
    assert path.read_bytes() == saved
    station = json.loads(files["robot.json"])
    station["assets"][1]["path"] = bad
    files["robot.json"] = json.dumps(station)
    pack(path, files)
    rejected("ERR_ASSET_PATH", io.load_project, path)


DTD = '<!DOCTYPE robot [<!ENTITY x SYSTEM "file:///never-read">]><robot>&x;</robot>'


@pytest.mark.parametrize("xml,code", [
    (DTD.encode(), "PE_URDF_INVALID"), (DTD.encode("utf-16"), "PE_URDF_INVALID"),
    (b'<!DOCTYPE robot SYSTEM "https://example.invalid"><robot/>', "PE_URDF_INVALID"),
    (b'<!ENTITY x "abc"><robot/>', "PE_URDF_INVALID"),
    (b'<robot><mesh/></robot>', "PE_URDF_INVALID"),
    (b'<robot><link></robot>', "PE_URDF_INVALID"),
    (b'<scene/>', "PE_URDF_INVALID"),
    (b'<robot><mesh filename="meshes/gone.stl"/></robot>', "ERR_MISSING_ASSET"),
    (b'<robot><mesh filename="../escape.stl"/></robot>', "ERR_ASSET_PATH"),
    (b'<robot><mesh filename="/abs.stl"/></robot>', "ERR_ASSET_PATH"),
    (b'<robot><mesh filename="file:///something.stl"/></robot>', "ERR_ASSET_PATH"),
    (b'<robot><mesh filename="package://a/b.stl"/></robot>', "ERR_ASSET_PATH"),
    (b'<robot><mesh filename="http://example.invalid/m"/></robot>', "ERR_ASSET_PATH"),
    (b'<robot><mesh filename="&#46;&#46;/x"/></robot>', "ERR_ASSET_PATH"),
    (b'<robot xmlns:r="urn:foo"><r:mesh filename="C:/bad"/></robot>', "ERR_ASSET_PATH"),
    (b'<robot xml:base="https://example.invalid/"/>', "PE_URDF_INVALID"),
])
def test_xml_guard_read_and_write(archive, full, xml, code):
    path, files = archive
    before = path.read_bytes()
    full.assets[URDF] = xml
    rejected(code, io.save_project, full, path)
    assert path.read_bytes() == before
    # Correct checksum and byte count so only XML/reference validation can reject it.
    files[URDF] = xml
    doc = json.loads(files["robot.json"])
    doc["assets"][0].update(size=len(xml), sha256=sha256(xml).hexdigest())
    files["robot.json"] = json.dumps(doc)
    pack(path, files)
    rejected(code, io.load_project, path)


def test_all_declared_urdfs_checked(tmp_path):
    project = Project(assets={"assets/robots/unused.URDF": DTD.encode()})
    path = tmp_path/"unused.weldproj"
    rejected("PE_URDF_INVALID", io.save_project, project, path)
    assert not path.exists()


def test_removing_extensions_restores_v1(archive):
    path, _ = archive
    project = io.load_project(path)
    project.robots.clear()
    project.programs.clear()
    project.assets.clear()
    project.positioners.clear()
    project.fixtures.clear()
    io.save_project(project, path)
    assert set(unpack(path)) == BASE | {f"parts/{project.parts[0].id}.step"}


def test_xml_and_mesh_are_both_required(tmp_path, full):
    path = tmp_path/"invalid.weldproj"
    mesh = full.assets.pop(MESH)
    rejected("ERR_MISSING_ASSET", io.save_project, full, path)
    full.assets[MESH] = mesh
    full.robots[0].urdf_file = "assets/robots/gone.urdf"
    rejected("ERR_MISSING_ASSET", io.save_project, full, path)
    assert not path.exists()


@pytest.mark.parametrize("limit,code", [("MAX_PACKAGE_BYTES", "ERR_PACKAGE_SIZE"),
                                        ("MAX_JSON_BYTES", "ERR_DOCUMENT_SIZE")])
def test_size_limit_symmetric_and_atomic(archive, full, monkeypatch, limit, code):
    path, files = archive
    total = sum(map(len, files.values()))
    largest = max(len(data) for name, data in files.items() if name.endswith(".json"))
    threshold = total if limit == "MAX_PACKAGE_BYTES" else largest
    assert io.MAX_PACKAGE_BYTES == 1024**3
    monkeypatch.setattr(io, limit, threshold)
    assert io.load_project(path) == full
    io.save_project(full, path)
    before = path.read_bytes()
    monkeypatch.setattr(io, limit, threshold-1)
    rejected(code, io.load_project, path)
    rejected(code, io.save_project, full, path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("code", [PE_IK_NO_CONVERGE, PE_IK_UNREACHABLE, PE_NOT_CHECKED])
def test_unchecked_is_not_clear(code):
    s = CollisionSample(0, (0., 0., 0.), 0., IDENTITY, (), diagnostics=(Diagnostic(code, "未完成"),))
    assert CollisionReport("w", [s]).status == "NOT_CHECKED"
    assert CollisionReport("w", []).status == "NOT_CHECKED"


def test_diagnostics_preserve_all_station_events():
    s = CollisionSample(0, (0., 0., 0.), 0., IDENTITY, (), (1.,), (
        Diagnostic(PE_JOINT_LIMIT, {"joint": "j1", "q": 1., "limit": [-.5, .5]}),
        Diagnostic(PE_SINGULARITY, {"sigma_min": 0., "type": "wrist"})))
    second = CollisionSample(1, (1., 0., 0.), 1., IDENTITY, ("A / B",), (2.,),
                             (Diagnostic(PE_COLLISION, {"pair": ("A", "B"), "depth": None, "index": 1}),))
    legacy = CollisionSample(2, (2., 0., 0.), 2., IDENTITY, ("C / D",))
    report = CollisionReport("w", [s, second, legacy])
    assert report.code_counts == {PE_COLLISION: 2, PE_JOINT_LIMIT: 1, PE_SINGULARITY: 1}
    assert report.conflicts == [second, legacy] and report.status == "COLLISION"
    assert CollisionReport("w", [s]).status == "WARNING"
