"""Build the kinematic 6-axis URDF model for 中科 1.0 (KUKA KR 70 R2100-2).

Combines official KUKA KR 70 R2100 datasheet limits/speeds with exact bearing-cylinder
link dimensions verified from 中科1.0机器人模型.step (KR_70 R2100-2_V01_STP):
  d1 = 557.0 mm, a1 = 190.0 mm, a2 = 890.0 mm, a3 = 150.0 mm, d4 = 1010.0 mm, d6 = 187.0 mm
  Reach check: 190 + 890 + sqrt(150^2 + 1010^2) = 2101.08 mm (datasheet: 2101 mm)
"""
import json
from math import atan2, degrees, pi, radians
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weldstudio.core.models import Project, RobotModel
from weldstudio.collision.scene import StaticScene, build_world, check_world
from weldstudio.robot.kinematics import link_transforms, residuals, solve_ik, world_tcp
from weldstudio.robot.mount import torch_mount
from weldstudio.robot.urdf_loader import load_urdf

SRC_STEP = Path(r"E:\Welding Software\模型\模型\中科1.0机器人模型.step")
OUT_DIR = ROOT / "assets" / "standard_scenes" / "zhongke_v1" / "urdf"
MESH_DIR = OUT_DIR / "meshes"

# Exact KR 70 R2100-2 kinematics (mm) verified from STEP bearings & datasheet.
D1 = 557.0
A1 = 190.0
A2 = 890.0
A3 = 150.0
D4 = 1010.0
D6 = 187.0

# Exact joint positions in the STEP export pose (mm) measured from cylinder axes.
P2 = np.array([190.0, 0.0, 557.0])
P3 = np.array([214.8, 0.0, 1446.7])
P5 = np.array([1175.1, 0.0, 1099.7])
U4 = np.array([0.88034, 0.0, -0.47430])
U4 /= np.linalg.norm(U4)
U6 = np.array([0.468, 0.0, -0.884])
U6 /= np.linalg.norm(U6)

# Export pose joint angles (radians) in canonical URDF frame (J2=0 up, J3=0 horizontal forward, J5=0 straight).
Q2_EXP = atan2(P3[0] - P2[0], P3[2] - P2[2])         # +1.5966 deg
THETA_23_EXP = atan2(-U4[2], U4[0])                   # +28.313 deg downward from +X
Q3_EXP = THETA_23_EXP - Q2_EXP                        # +26.716 deg
THETA_235_EXP = atan2(-U6[2], U6[0])                  # +62.10 deg downward from +X
Q5_EXP = THETA_235_EXP - THETA_23_EXP                 # +33.79 deg


def _lname(label):
    attr = TDataStd_Name()
    return attr.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), attr) else ""


def _shape_to_mesh(shape, deflection=2.2, angular=0.55):
    BRepMesh_IncrementalMesh(shape, deflection, False, angular, True)
    verts, faces, offset = [], [], 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None and tri.NbNodes() >= 3 and tri.NbTriangles() >= 1:
            trsf = loc.Transformation()
            n_nodes = tri.NbNodes()
            pts = np.empty((n_nodes, 3), dtype=np.float64)
            for i in range(1, n_nodes + 1):
                p = tri.Node(i).Transformed(trsf)
                pts[i - 1] = (p.X(), p.Y(), p.Z())
            rev = face.Orientation() == TopAbs_REVERSED
            n_tris = tri.NbTriangles()
            f_arr = np.empty((n_tris, 3), dtype=np.int64)
            for i in range(1, n_tris + 1):
                a, b, c = tri.Triangle(i).Get()
                f_arr[i - 1] = (offset + a - 1, offset + c - 1, offset + b - 1) if rev else (offset + a - 1, offset + b - 1, offset + c - 1)
            verts.append(pts)
            faces.append(f_arr)
            offset += n_nodes
        exp.Next()
    if not verts:
        return None
    return trimesh.Trimesh(vertices=np.vstack(verts), faces=np.vstack(faces), process=False)


def _solids(shape):
    out = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        out.append(exp.Current())
        exp.Next()
    return out


def _pose(t_mm, rot_y_rad=0.0):
    m = np.eye(4)
    if rot_y_rad:
        m[:3, :3] = Rotation.from_euler("y", rot_y_rad).as_matrix()
    m[:3, 3] = t_mm
    return m


def build_urdf_xml():
    robot = ET.Element("robot", name="zhongke_kr70_r2100")
    links = [
        "base_link", "waist", "upper_arm", "forearm",
        "wrist_roll", "wrist_pitch", "wrist_tool", "tool_flange",
    ]
    for name in links:
        link = ET.SubElement(robot, "link", name=name)
        for tag in ("visual", "collision"):
            node = ET.SubElement(link, tag)
            geom = ET.SubElement(node, "geometry")
            ET.SubElement(geom, "mesh", filename=f"meshes/{name}.stl")

    # Joint definitions in SI meters & radians (official KUKA KR 70 R2100 limits & speeds).
    # KUKA A2 (-175..+60) centered around -90 (vertical up) -> [-85, +150] deg in our vertical-zero frame.
    # KUKA A3 (-120..+165) centered around +90 (horizontal forward) -> [-210, +75] deg in our horizontal-zero frame.
    joints = [
        ("J1", "revolute", "base_link", "waist", (0.0, 0.0, D1 / 1000.0), (0.0, 0.0, 0.0),
         (0, 0, 1), radians(-185.0), radians(185.0), radians(180.0)),
        ("J2", "revolute", "waist", "upper_arm", (A1 / 1000.0, 0.0, 0.0), (0.0, 0.0, 0.0),
         (0, 1, 0), radians(-85.0), radians(150.0), radians(158.0)),
        ("J3", "revolute", "upper_arm", "forearm", (0.0, 0.0, A2 / 1000.0), (0.0, 0.0, 0.0),
         (0, 1, 0), radians(-210.0), radians(75.0), radians(160.0)),
        ("J4", "revolute", "forearm", "wrist_roll", (D4 / 2000.0, 0.0, A3 / 1000.0), (0.0, 0.0, 0.0),
         (1, 0, 0), radians(-180.0), radians(180.0), radians(230.0)),
        ("J5", "revolute", "wrist_roll", "wrist_pitch", (D4 / 2000.0, 0.0, 0.0), (0.0, 0.0, 0.0),
         (0, 1, 0), radians(-125.0), radians(125.0), radians(230.0)),
        ("J6", "revolute", "wrist_pitch", "wrist_tool", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
         (1, 0, 0), radians(-350.0), radians(350.0), radians(320.0)),
        ("mount", "fixed", "wrist_tool", "tool_flange", (D6 / 1000.0, 0.0, 0.0), (0.0, pi / 2.0, 0.0),
         None, None, None, None),
    ]
    for jname, jtype, parent, child, xyz, rpy, axis, lo, hi, vel in joints:
        j = ET.SubElement(robot, "joint", name=jname, type=jtype)
        ET.SubElement(j, "parent", link=parent)
        ET.SubElement(j, "child", link=child)
        ET.SubElement(j, "origin", xyz=" ".join(f"{v:.6f}" for v in xyz),
                      rpy=" ".join(f"{v:.6f}" for v in rpy))
        if axis is not None:
            ET.SubElement(j, "axis", xyz=" ".join(str(v) for v in axis))
            ET.SubElement(j, "limit", effort="200", velocity=f"{vel:.6f}",
                          lower=f"{lo:.6f}", upper=f"{hi:.6f}")

    ET.indent(robot, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(robot, encoding="unicode") + "\n"


def main():
    t0 = perf_counter()
    MESH_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading XCAF from {SRC_STEP} ...", flush=True)
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if int(reader.ReadFile(str(SRC_STEP))) != 1:
        raise RuntimeError(f"Failed reading {SRC_STEP}")
    reader.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    roots = TDF_LabelSequence()
    st.GetFreeShapes(roots)
    root = roots.Value(1)
    if st.IsReference_s(root):
        ref = root.__class__()
        if st.GetReferredShape_s(root, ref):
            root = ref
    comps = TDF_LabelSequence()
    st.GetComponents_s(root, comps)

    by_name = {}
    for i in range(1, comps.Length() + 1):
        lbl = comps.Value(i)
        ref = lbl
        if st.IsReference_s(lbl):
            t = lbl.__class__()
            if st.GetReferredShape_s(lbl, t):
                ref = t
        by_name[_lname(ref)] = st.GetShape_s(lbl)

    # Extract individual solids from multi-solid robot body parts.
    nauo1_sols = _solids(by_name["KR_70 R2100-2_V01_STP"])
    nauo4_sols = _solids(by_name["臂2"])
    nauo5_sols = _solids(by_name["臂3"])
    assert len(nauo1_sols) == 2 and len(nauo4_sols) == 2 and len(nauo5_sols) == 2

    # Compute exact export-pose link transforms (mm) matching our URDF chain.
    t_base = np.eye(4)
    t_waist = _pose([0.0, 0.0, D1], 0.0)
    t_upper = _pose(P2, Q2_EXP)
    t_fore = _pose(P3, THETA_23_EXP)
    # J4 origin is at (D4/2, 0, A3) in forearm frame.
    p4_world = (t_fore @ np.array([D4 / 2.0, 0.0, A3, 1.0]))[:3]
    t_wroll = _pose(p4_world, THETA_23_EXP)
    t_wpitch = _pose(P5, THETA_235_EXP)
    t_wtool = _pose(P5, THETA_235_EXP)

    # Group real CAD shapes onto their true physical moving links!
    # Keep robot + wire spool (link2) + wire feeder (link3) + transition plate/camera (link6).
    link_groups = {
        "base_link": ([nauo1_sols[0]], t_base, 2.0),
        "waist": ([nauo1_sols[1]], t_waist, 2.0),
        "upper_arm": ([by_name["大臂1"], by_name["零件300"], by_name["AIR6ARC.2.0送丝盘部件.STEP"]], t_upper, 3.0),
        "forearm": ([nauo4_sols[1], by_name["送丝机.STEP"]], t_fore, 2.5),
        "wrist_roll": ([nauo4_sols[0]], t_wroll, 2.0),
        "wrist_pitch": ([nauo5_sols[1]], t_wpitch, 2.0),
        "wrist_tool": ([nauo5_sols[0]], t_wtool, 1.5),
    }

    for link_name, (shapes, t_link, defl) in link_groups.items():
        meshes = [m for s in shapes if (m := _shape_to_mesh(s, deflection=defl)) is not None]
        combined = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
        # Shift base_link slightly if its bottom has a -7.5 mm bolt protrusion so base datum sits at Z=0.
        if link_name == "base_link" and combined.bounds[0, 2] < 0.0:
            # Keep kinematics strictly at Z=0 floor; clip tiny under-flange fastener below Z=0? No, keep true geometry.
            pass
        inv_t = np.linalg.inv(t_link)
        combined.apply_transform(inv_t)
        combined.apply_scale(0.001)  # mm -> SI meters for URDF loader
        out_stl = MESH_DIR / f"{link_name}.stl"
        out_stl.write_bytes(combined.export(file_type="stl"))
        print(f"  link {link_name:12s} | tris={len(combined.faces):6d} | size={out_stl.stat().st_size/1024:6.1f} KB", flush=True)

    # Add thin flange disc mesh at tool_flange (local Z=0, radius 62.5 mm = Ø125 mm official KUKA flange).
    flange_mesh = trimesh.creation.cylinder(radius=0.0625, height=0.012, sections=24)
    flange_mesh.apply_translation([0.0, 0.0, -0.006])
    (MESH_DIR / "tool_flange.stl").write_bytes(flange_mesh.export(file_type="stl"))

    urdf_text = build_urdf_xml()
    urdf_rel = "assets/robots/zhongke_kr70_r2100/zhongke_kr70_r2100.urdf"
    (OUT_DIR / "zhongke_kr70_r2100.urdf").write_text(urdf_text, encoding="utf-8")

    # Home pose = real STEP export pose (well away from wrist singularity J5=0!).
    home_deg = [0.0, round(degrees(Q2_EXP), 2), round(degrees(Q3_EXP), 2), 0.0, round(degrees(Q5_EXP), 2), 0.0]
    meta = {
        "name": "中科 1.0 (KUKA KR 70 R2100-2)",
        "model_code": "KR 70 R2100-2",
        "urdf_file": urdf_rel,
        "base_link": "base_link",
        "flange": "tool_flange",
        "joint_names": ["J1", "J2", "J3", "J4", "J5", "J6"],
        "joint_zeros": home_deg,
        "kinematics_mm": {"d1": D1, "a1": A1, "a2": A2, "a3": A3, "d4": D4, "d6": D6},
        "joint_limits_deg": {
            "J1": [-185.0, 185.0],
            "J2": [-85.0, 150.0],
            "J3": [-210.0, 75.0],
            "J4": [-180.0, 180.0],
            "J5": [-125.0, 125.0],
            "J6": [-350.0, 350.0],
        },
        "joint_speeds_deg_s": [180.0, 158.0, 160.0, 230.0, 230.0, 320.0],
        "nominal_reach_mm": 2101.0,
        "nominal_payload_kg": 70.0,
        "repeatability_mm": 0.05,
        "simulation_only": True,
    }
    (OUT_DIR / "robot.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── Live Verification: load_urdf + FK match + 100-point FK->IK + Home self-collision ──
    assets = {urdf_rel: urdf_text.encode("utf-8")}
    for stl in sorted(MESH_DIR.glob("*.stl")):
        assets[f"assets/robots/zhongke_kr70_r2100/meshes/{stl.name}"] = stl.read_bytes()
    model = RobotModel(meta["name"], urdf_rel, joint_zeros=tuple(home_deg))
    kin = load_urdf(model, assets)
    print(f"\nLoaded URDF OK | dof={kin.dof} | reach_mm={kin.reach_mm:.2f} | reach_center={kin.reach_center_mm}", flush=True)

    # Check FK at export pose against STEP-measured joint centers.
    tf = link_transforms(kin, home_deg)
    fk_p2 = tf["upper_arm"][:3, 3]
    fk_p3 = tf["forearm"][:3, 3]
    fk_p5 = tf["wrist_pitch"][:3, 3]
    fk_fl = tf["tool_flange"][:3, 3]
    e_p2 = float(np.linalg.norm(fk_p2 - P2))
    e_p3 = float(np.linalg.norm(fk_p3 - P3))
    e_p5 = float(np.linalg.norm(fk_p5 - P5))
    fl_ref = np.array([1262.6, 0.0, 934.5])
    e_fl = float(np.linalg.norm(fk_fl - fl_ref))
    print(f"Export-pose FK error vs STEP bearings: P2={e_p2:.3f} mm | P3={e_p3:.3f} mm | P5={e_p5:.3f} mm | flange={e_fl:.3f} mm", flush=True)

    # Check Home-pose self-collision (with torch mounted!).
    proj = Project(robots=[model], assets=assets)
    proj.cell.tcp_matrix = torch_mount(proj.cell)
    scene = StaticScene(proj, model, kin, geometry={})
    world = build_world(proj, model, kin, tuple(home_deg), static_scene=scene)
    hits = check_world(world)
    print(f"Home self-collision check: {len(hits)} hits {[(h.pair, h.names) for h in hits]}", flush=True)

    # 100-point FK -> IK round-trip accuracy check.
    rng = np.random.default_rng(20261225)
    lo = np.array([-150., -60., -60., -150., -100., -180.])
    hi = np.array([150., 60., 60., 150., 100., 180.])
    eye = np.eye(4)
    solved_ok, max_pos_err, max_rot_err = 0, 0.0, 0.0
    for _ in range(100):
        q_true = rng.uniform(lo, hi)
        if abs(q_true[4]) < 8.0:
            q_true[4] = 20.0
        target = world_tcp(kin, q_true, eye, eye)
        seed = np.clip(q_true + rng.normal(0.0, 8.0, 6), lo, hi)
        res = solve_ik(kin, target, seeds_deg=[seed.tolist()], retry=True)
        if res.solution is not None:
            pe, re = residuals(world_tcp(kin, res.solution.q_deg, eye, eye), target)
            if pe <= 0.1 and re <= 0.001:
                solved_ok += 1
                max_pos_err = max(max_pos_err, pe)
                max_rot_err = max(max_rot_err, re)
    print(f"100-pt FK->IK round-trip: {solved_ok}/100 passed | max_pos_err={max_pos_err:.6f} mm | max_rot_err={max_rot_err:.6f} rad | total={perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
