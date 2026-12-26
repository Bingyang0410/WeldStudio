"""Prepare local standard validation scenes (Zhongke v1 + Boom/Stick Cell) with fast STL caches.

Source STEP files are read-only; originals are copied alongside pre-meshed binary STLs
and manifest.json under assets/standard_scenes/ (Git-ignored).
"""
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import trimesh
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.STEPControl import STEPControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "assets" / "standard_scenes"

SRC_ZHONGKE = Path(r"E:\Welding Software\模型\模型")
SRC_BOOM = Path(r"E:\Welding Software\动臂斗杆总图.stp")


def _label_name(label):
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return "(unnamed)"


def _shape_to_mesh(shape, *, deflection=1.5, angular=0.5):
    BRepMesh_IncrementalMesh(shape, deflection, False, angular, True)
    verts = []
    faces = []
    offset = 0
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
                if rev:
                    f_arr[i - 1] = (offset + a - 1, offset + c - 1, offset + b - 1)
                else:
                    f_arr[i - 1] = (offset + a - 1, offset + b - 1, offset + c - 1)
            verts.append(pts)
            faces.append(f_arr)
            offset += n_nodes
        exp.Next()
    if not verts:
        raise RuntimeError("Empty triangulation")
    mesh = trimesh.Trimesh(vertices=np.vstack(verts), faces=np.vstack(faces), process=False)
    return mesh


def _read_step_mesh(path, *, deflection=1.5, angular=0.5):
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(path))
    if int(status) != 1:
        raise RuntimeError(f"STEP read failed: {path}")
    reader.TransferRoots()
    return _shape_to_mesh(reader.OneShape(), deflection=deflection, angular=angular)


def _export_stl(mesh, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(mesh.export(file_type="stl"))
    lo, hi = mesh.bounds
    return dict(
        stl=out_path.name,
        size_kb=round(out_path.stat().st_size / 1024.0, 1),
        triangles=int(len(mesh.faces)),
        bounds_min=[round(float(x), 3) for x in lo],
        bounds_max=[round(float(x), 3) for x in hi],
        extents_mm=[round(float(x), 2) for x in (hi - lo)],
    )


def prepare_zhongke():
    out_dir = DST / "zhongke_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [
        ("table", "中科标准焊接工作台", "工作台.stp", "table_zhongke_1500.stl", 1.2, "top_zero"),
        ("pedestal", "中科机器人钢制底座", "中科南京工业人工智能研究院机器人底座图纸.step", "pedestal_zhongke_700.stl", 1.0, "top_zero"),
        ("torch", "中科标准焊枪模型", "焊枪.STEP", "torch_zhongke.stl", 1.0, "raw"),
        ("robot_ref", "中科 1.0 机器人本体参考", "中科1.0机器人模型.step", "robot_zhongke_v1.stl", 2.5, "raw"),
    ]
    manifest = {"id": "zhongke_v1", "name": "中科 1.0 标准焊接工作站", "components": {}}
    for key, title, src_name, stl_name, defl, norm in items:
        src = SRC_ZHONGKE / src_name
        t0 = perf_counter()
        dst_step = out_dir / src_name
        if not dst_step.exists() or dst_step.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst_step)
        mesh = _read_step_mesh(src, deflection=defl, angular=0.5)
        raw_lo, raw_hi = mesh.bounds.copy()
        if norm == "top_zero":
            # Normalize XY center -> (0, 0) and top bearing surface -> Z = 0.
            cx = 0.5 * (raw_lo[0] + raw_hi[0])
            cy = 0.5 * (raw_lo[1] + raw_hi[1])
            mesh.apply_translation([-cx, -cy, -raw_hi[2]])
        info = _export_stl(mesh, out_dir / stl_name)
        info.update(
            title=title,
            step=src_name,
            raw_extents_mm=[round(float(x), 2) for x in (raw_hi - raw_lo)],
            elapsed_s=round(perf_counter() - t0, 2),
        )
        manifest["components"][key] = info
        print(f"[Zhongke] {key:10s} | {info['triangles']:7d} tris | {info['size_kb']:7.1f} KB | ext={info['extents_mm']} | {info['elapsed_s']}s", flush=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def prepare_boom_stick():
    out_dir = DST / "boom_stick_cell"
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_step = out_dir / SRC_BOOM.name
    if not dst_step.exists() or dst_step.stat().st_size != SRC_BOOM.stat().st_size:
        shutil.copy2(SRC_BOOM, dst_step)

    t0 = perf_counter()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    status = reader.ReadFile(str(SRC_BOOM))
    if int(status) != 1:
        raise RuntimeError("Failed reading boom_stick STEP")
    reader.Transfer(doc)
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    roots = TDF_LabelSequence()
    shape_tool.GetFreeShapes(roots)
    root = roots.Value(1)
    if shape_tool.IsReference_s(root):
        ref = root.__class__()
        if shape_tool.GetReferredShape_s(root, ref):
            root = ref
    comps = TDF_LabelSequence()
    shape_tool.GetComponents_s(root, comps)

    sub_meta = {
        "RDMTDIZUOBUJIAN": ("right_base_track", "右滑台与导轨底座 (RDMTDIZUOBUJIAN)", "fixture", 2.5),
        "ZUODIZUO": ("left_base_track", "左镜像滑台底座 (ZUODIZUO)", "fixture", 2.5),
        "RM3DIZUOBUJIAN": ("main_rail_rm3", "RM3 主导轨底座 5.4m (RM3DIZUOBUJIAN)", "fixture", 2.5),
        "JIAJUZUJIAN": ("fixture_left", "左工装夹具组件 (JIAJUZUJIAN)", "fixture", 1.8),
        "JIAJUYOU": ("fixture_right", "右镜像工装夹具 (JIAJUYOU)", "fixture", 1.8),
        "KR_35_R1820-2_E": ("kuka_kr35_ref", "KUKA KR 35 R1820-2 E 参考机器人", "robot_ref", 2.5),
    }

    raw_meshes = {}
    all_mins, all_maxs = [], []
    for i in range(1, comps.Length() + 1):
        lbl = comps.Value(i)
        name = _label_name(lbl)
        key, title, role, defl = sub_meta.get(name, (f"sub_{i}", name, "fixture", 2.5))
        t1 = perf_counter()
        shape = shape_tool.GetShape_s(lbl)
        mesh = _shape_to_mesh(shape, deflection=defl, angular=0.6)
        raw_meshes[key] = (title, role, name, mesh, perf_counter() - t1)
        if role == "fixture":
            all_mins.append(mesh.bounds[0])
            all_maxs.append(mesh.bounds[1])
        print(f"[BoomStick] extracted {key:18s} ({name}) | tris={len(mesh.faces):7d} | ext={np.round(mesh.extents,1).tolist()} | {perf_counter()-t1:.2f}s", flush=True)

    # Convert Creo/SolidWorks Y-up (shop floor at Y_min = -3265, 7.19m rail along Z)
    # into WeldStudio Z-up (shop floor horizontal, 7.19m rail along X, Z strictly up):
    # (x, y, z)_src -> (z, x, y)_world  (det = +1 proper right-handed rotation).
    r_yup_to_zup = np.array([
        [0., 0., 1., 0.],
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 0., 1.],
    ])
    for key, (title, role, raw_name, mesh, dt) in raw_meshes.items():
        mesh.apply_transform(r_yup_to_zup)

    all_mins = [m.bounds[0] for _, role, _, m, _ in raw_meshes.values() if role == "fixture"]
    all_maxs = [m.bounds[1] for _, role, _, m, _ in raw_meshes.values() if role == "fixture"]
    cell_lo = np.min(all_mins, axis=0)
    cell_hi = np.max(all_maxs, axis=0)
    cx = 0.5 * (cell_lo[0] + cell_hi[0])
    cy = 0.5 * (cell_lo[1] + cell_hi[1])
    # Anchor the top of the workpiece fixtures (fixture_left / fixture_right) at Z=0 so
    # imported workpieces land directly onto the clamping fixtures via auto_lay_flat / center_on_table!
    fix_tops = [m.bounds[1, 2] for k, (_, _, _, m, _) in raw_meshes.items() if k in ("fixture_left", "fixture_right")]
    datum_z = float(np.mean(fix_tops)) if fix_tops else float(cell_lo[2])
    shift = np.array([-cx, -cy, -datum_z])

    manifest = {
        "id": "boom_stick_cell",
        "name": "动臂斗杆多导轨焊接工作站总图 (ZONGTU_ASM)",
        "step": SRC_BOOM.name,
        "yup_to_zup": True,
        "normalization_shift_mm": [round(float(x), 3) for x in shift],
        "floor_z_mm": round(float(cell_lo[2] - datum_z), 3),
        "cell_extents_mm": [round(float(x), 2) for x in (cell_hi - cell_lo)],
        "subassemblies": {},
    }
    for key, (title, role, raw_name, mesh, dt) in raw_meshes.items():
        mesh.apply_translation(shift)
        info = _export_stl(mesh, out_dir / f"{key}.stl")
        info.update(title=title, role=role, xcaf_name=raw_name, elapsed_s=round(dt, 2))
        manifest["subassemblies"][key] = info
        print(f"[BoomStick] saved {key:18s} | {info['size_kb']:7.1f} KB | lo={info['bounds_min']} hi={info['bounds_max']}", flush=True)

    manifest["total_elapsed_s"] = round(perf_counter() - t0, 2)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    prepare_zhongke()
    prepare_boom_stick()
    print("STANDARD_SCENES_READY", flush=True)
