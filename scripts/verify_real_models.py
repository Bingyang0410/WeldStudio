"""Verify the four authorized STEP inputs read-only. Geometry stays in memory."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX
from OCP.TopExp import TopExp_Explorer

from weldstudio.cad.validation import check_shape
from weldstudio.cad.repair import repair_shape

ROOT = Path(r"C:\Users\NEU\AppData\Local\Temp\opencode\realdata\模型")
OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"/"real_models.json"
# Baseline measurements count occurrences, not unique TShapes.
MODELS = {
    "base": ("中科南京工业人工智能研究院机器人底座图纸.step", 11, 11, True, (1050., 1050., 700.)),
    "table": ("工作台.stp", 85, 85, True, (1500., 1500., 645.)),
    "torch": ("焊枪.STEP", 114, 122, False, (1279.6, 125., 246.3)),
    "robot": ("中科1.0机器人模型.step", 317, 406, False, (2537.5, 1650.1, 1856.2)),
}


# The historical log rounded cubic metres to two decimal places. Preserve
# the first unrounded, read-only OCCT measurement for repeatability in litres.
REFERENCE_L = {"base": 47.26947607, "table": 77.99488572, "robot": 228.25492921, "torch": 1.21274139}


def counts(shape):
    result = {}
    for kind in (TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX):
        it = TopExp_Explorer(shape, kind)
        count = 0
        while it.More():
            count += 1
            it.Next()
        result[kind.name.removeprefix("TopAbs_")] = count
    return result


def measure(shape, issues):
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box, False)
    if box.IsVoid():
        raise ValueError("空包围盒")
    bounds = box.Get()
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return dict(counts=counts(shape), valid=not issues, invalid=len(issues),
                bbox_mm=bounds, dimensions_mm=[bounds[i+3]-bounds[i] for i in range(3)],
                volume_l=props.Mass()/1_000_000., issues=[asdict(i) for i in issues],
                reasons=dict(Counter(i.reason for i in issues)))


def verify(key, *, baseline_only=False, gap_mm=.01):
    name, solids, shells, valid, dims = MODELS[key]
    path = ROOT/name
    if not path.is_file() or path.resolve().parent != ROOT.resolve():
        raise FileNotFoundError(f"缺少授权输入 {path}")

    def progress(message):
        print(f"{name}  {perf_counter()-start:.2f}s  {message}", flush=True)

    digest = sha256(path.read_bytes()).hexdigest()
    start = perf_counter()
    progress("读取 STEP")
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path).encode()) != IFSelect_RetDone:
        raise ValueError("STEP 读取失败")
    progress("传递根节点")
    if not reader.TransferRoots():
        raise ValueError("STEP 根节点转换失败")
    shape = reader.OneShape()
    transfer = perf_counter()-start
    progress("原始 BRepCheck")
    issues = check_shape(shape)
    before = measure(shape, issues)
    baseline_s = perf_counter()-start
    match = (before["counts"]["SOLID"] == solids and before["counts"]["SHELL"] == shells
             and before["valid"] == valid and abs(before["volume_l"]-REFERENCE_L[key]) <= .01*REFERENCE_L[key]
             and all(abs(a-b) <= .01*b for a, b in zip(before["dimensions_mm"], dims)))
    row = dict(file=name, bytes=path.stat().st_size, sha256=digest, before=before,
               baseline_s=baseline_s, transfer_s=transfer, baseline_match=match, after=None)
    progress(f"基线 {before['counts']}  {before['volume_l']:.8f} L  {before['reasons']}")
    if not baseline_only:
        repair_start = perf_counter()
        result = repair_shape(shape, gap_mm=gap_mm, progress=progress)
        elapsed = perf_counter()-repair_start
        row.update(repair_s=elapsed, import_and_repair_s=transfer+elapsed,
                   stages=result.stages, gap_mm=gap_mm, after=measure(result.shape, result.issues))
        row["total_s"] = perf_counter()-start
        row["time_ok"] = key != "robot" or elapsed <= 173.4
        row["outcome"] = "accepted" if result.valid and row["time_ok"] else "diagnostic"
        progress(f"修复 {elapsed:.3f}s  {row['outcome']}  {row['after']['reasons']}")
    row["source_unchanged"] = sha256(path.read_bytes()).hexdigest() == digest
    if not match or not row["source_unchanged"]:
        raise ValueError(f"{name} 基线或原件一致性检查失败")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true", help="仅复测原件")
    parser.add_argument("--gap-mm", type=float, default=.01, help="缝合间隙，单位 mm")
    args = parser.parse_args()
    report = dict(units={"length": "mm", "volume": "L", "time": "s"},
                  baseline_only=args.baseline_only, models={})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for key in MODELS:
        report["models"][key] = verify(key, baseline_only=args.baseline_only, gap_mm=args.gap_mm)
        tmp = OUT.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")
        tmp.replace(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
