"""Read the 14 production models in memory and write aggregate measurements only."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_BSplineCurve
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_OUT, TopAbs_SOLID
from OCP.gp import gp_Pnt

from weldstudio.cad.importer import _children, import_part
from weldstudio.welds.detector import _candidates, detect_assembly_seams, detect_fillets

ROOT = Path(r"E:\Welding Software\组立数模汇总\数模汇总")
OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"/"verify_m5_shipbuilding.json"
GAP = .5


def topology(geo, source):
    # Recount raw topology independently of the importer, outside the timed run.
    reader = STEPControl_Reader()
    if reader.ReadStream("model.step", BytesIO(source)) != IFSelect_RetDone or not reader.TransferRoots():
        raise RuntimeError("无法复核 STEP 原始拓扑")
    raw = reader.OneShape()
    check = reader.Model().GlobalCheck()
    volume, moment = 0., np.zeros(3)
    positives = outside = valid = reversed_triangles = 0
    for solid in geo.solids:
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props)
        volume += props.Mass()
        moment += np.array(props.CentreOfMass().Coord())*props.Mass()
        positives += props.Mass() > 0.
        classifier = BRepClass3d_SolidClassifier(solid)
        classifier.PerformInfinitePoint(1e-7)
        outside += classifier.State() == TopAbs_OUT
        valid += BRepCheck_Analyzer(solid).IsValid()
    for face in geo.faces.values():
        if face.normal is not None:
            a, b, c = face.triangles.transpose(1, 0, 2)
            reversed_triangles += int(np.sum(np.cross(b-a, c-a) @ face.normal < -1e-10))
    center = moment/volume if volume else geo.mesh.centroid
    return dict(original_solids=sum(1 for _ in _children(raw, TopAbs_SOLID)), solids=len(geo.solids),
                original_faces=sum(1 for _ in _children(raw, TopAbs_FACE)),
                reader_failures=[check.CFail(i+1) for i in range(check.NbFails())],
                repaired_solids=geo.repaired_solids, inverted_solids=geo.inverted_solids,
                positive_volume=positives, outside_at_infinity=outside, valid_solids=valid,
                free_faces=sum(1 for _ in _children(geo.shape, TopAbs_FACE, TopAbs_SOLID)),
                skipped_faces=geo.skipped_faces, reversed_planar_triangles=reversed_triangles,
                faces=len(geo.faces), planar_faces=sum(f.normal is not None for f in geo.faces.values()),
                bspline_planes=sum(f.kind == "GeomAbs_BSplineSurface" and f.normal is not None
                                   for f in geo.faces.values()), edges=len(geo.edges),
                bspline_lines=sum(e.straight and BRepAdaptor_Curve(e.shape).GetType() == GeomAbs_BSplineCurve
                                  for e in geo.edges.values()),
                bbox_mm=geo.mesh.extents.round(4).tolist(), centroid_mm=center.round(4).tolist(),
                centroid_offset_mm=round(float(np.linalg.norm(center)), 4))


def audit(geo, seams):
    """Probe the exported roots at three fractions, using the output groove frame."""
    by_root = {}
    excluded = set()
    # Wider window ONLY for counting nearby unsupported gaps. Do not create welds.
    for a, b, x, y, angle, gap, maximum in _candidates(geo, 2., (45., 135.)):
        if maximum <= GAP+1e-7:
            key = tuple(np.r_[x, y].round(5))
            by_root.setdefault(key, []).append((a.normal+b.normal, gap, maximum))
        elif np.linalg.norm(y-x) >= 5.:
            excluded.add((round(float(maximum), 6), round(float(np.linalg.norm(y-x)), 3)))
    checks = []
    for solid in geo.solids:
        bounds = Bnd_Box()
        BRepBndLib.Add_s(solid, bounds, False)
        checks.append((bounds, BRepClass3d_SolidClassifier(solid)))

    def owners(x):
        p = gp_Pnt(*x)
        result = set()
        for i, (bounds, cl) in enumerate(checks):
            if not bounds.IsOut(p):
                cl.Perform(p, 1e-7)
                if cl.State() == TopAbs_IN:
                    result.add(i)
        return result

    single, issues, interfaces = 0, [], []
    worst = 0.
    for w in seams:
        start, end = np.array([p.xyz for p in w.points])
        options = by_root[tuple(np.r_[start, end].round(5))]
        _, gap, maximum = max(options, key=lambda row: row[0] @ w.approach_dir/np.linalg.norm(row[0]))
        worst = max(worst, maximum)
        angle = np.radians(w.points[0].groove_angle_deg/2)
        opening = np.array(w.approach_dir)*(gap+.02)/np.sin(angle)
        side = np.cross(w.points[0].direction, w.approach_dir)*(gap+.02)/np.cos(angle)
        for ratio in (.25, .5, .75):
            center = start+(end-start)*ratio
            air, back, left, right = [owners(center+d) for d in (opening, -opening, side, -side)]
            if air or not (back and left and right):
                issues.append(dict(weld=w.name, fraction=ratio, length_mm=round(w.length, 4),
                                   occupancy=[len(x) for x in (air, back, left, right)]))
            elif ratio == .5:
                if back & left & right:
                    single += 1
                else:
                    interfaces.append(round(w.length, 3))
    return dict(probes=3*len(seams), probe_exceptions=issues, single_solid=single,
                interface=len(interfaces), interface_lengths_mm=interfaces,
                maximum_end_gap_mm=round(float(worst), 7),
                excluded_nearby=[dict(gap_mm=d, projected_length_mm=n) for d, n in sorted(excluded)])


def measure(path):
    start = perf_counter()
    part, geo = import_part(path)
    loaded = perf_counter()
    basic = detect_fillets(geo, part, gap_tol_mm=GAP)
    first = perf_counter()
    advanced = detect_assembly_seams([part], {part.id: geo}, gap_tol_mm=GAP)
    second = perf_counter()
    data = topology(geo, part.data)
    data.update(import_s=round(loaded-start, 4), f6=len(basic), f6_s=round(first-loaded, 4),
                shift_f6=len(advanced), shift_f6_s=round(second-first, 4),
                f6_lengths_mm=[round(w.length, 3) for w in basic], **audit(geo, basic))
    notes = []
    if not geo.solids:
        notes.append("没有可判定内外的闭合实体。")
    elif not basic:
        notes.append("未找到同时通过边面贴合、角度、修剪与四象限探测的平面内角。")
    if data["single_solid"]:
        notes.append(f'含 {data["single_solid"]} 条单实体内凹边，需区分切口、倒角与实际施焊位置。')
    if data["excluded_nearby"]:
        notes.append("另有投影重合边的端点间隙超过 0.5 mm，未计入贴合焊缝。")
    short = sum(w.length < 5.-1e-7 for w in basic)
    if short:
        notes.append(f"Shift+F6 默认过滤 {short} 条短于 5 mm 的线段。")
    if data["free_faces"]:
        notes.append(f'保留 {data["free_faces"]} 个未成体面，未作为独立实体参与内外分类。')
    if data["probe_exceptions"]:
        notes.append("部分附加采样点没有完整三向材料支撑，须复核局部接触。")
    if data["reader_failures"]:
        notes.append("OCCT 报告 STEP 读取问题，仍成功转入几何。请复核源文件头与引用。")
    if sha256(part.data).digest() != sha256(path.read_bytes()).digest():
        raise RuntimeError("Source changed during measurement")
    data.update(notes=notes, unchanged=True)
    return data


def main():
    if not ROOT.is_dir():
        raise SystemExit(f"未找到授权数模目录 {ROOT}，未执行实测。")
    files = sorted(p for p in ROOT.rglob("*") if p.suffix.lower() in (".step", ".stp")
                   and p.is_file() and p.resolve().is_relative_to(ROOT.resolve()))
    if len(files) != 14:
        raise SystemExit(f"预期 14 份 STEP/STP，发现 {len(files)} 份。请核对授权目录。")
    report = dict(gap_tol_mm=GAP, shift_min_length_mm=5., files=[],
                  scope="Single-file import. Candidate grooves only. No weld process approval.",
                  audit="F6 quarter, midpoint and three-quarter probes. Gap plus 0.02 mm per plane.")
    print("file | solids sewn flipped | faces/spline edges/spline | import(s) F6/s Shift+F6/s | bbox(mm) offset(mm)")
    for path in files:
        row = dict(file=path.name)
        report["files"].append(row)
        try:
            row.update(measure(path))
            print(("{file} | {original_solids}->{solids} {repaired_solids} {inverted_solids} | "
                   "{faces}/{bspline_planes} {edges}/{bspline_lines} | {import_s:.3f} "
                   "{f6}/{f6_s:.3f} {shift_f6}/{shift_f6_s:.3f} | {bbox_mm} {centroid_offset_mm}").format(**row),
                  flush=True)
        except Exception as exc:
            row["error"] = str(exc)
            print(path.name, row["error"], flush=True)
    report["totals"] = {key: sum(row.get(key, 0) for row in report["files"])
                        for key in ("original_solids", "solids", "repaired_solids", "inverted_solids",
                                    "original_faces", "faces", "free_faces", "bspline_planes", "edges",
                                    "bspline_lines", "f6", "shift_f6", "interface", "single_solid", "probes")}
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    if any("error" in row or not row["solids"] or row["reversed_planar_triangles"] or row["probe_exceptions"] or
           row["original_faces"] != row["faces"] or row["solids"] != row["original_solids"]+row["repaired_solids"] or
           not row["solids"] == row["positive_volume"] == row["outside_at_infinity"] == row["valid_solids"]
           for row in report["files"]):
        raise SystemExit(f"实测存在读取或拓扑异常，请核对 {OUT}")


if __name__ == "__main__":
    main()
