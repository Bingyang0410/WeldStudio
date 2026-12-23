"""Twelve-column interchange, preserving per-point directions and grouping by name."""
import csv
from math import isfinite
from collections import defaultdict

from weldstudio.core.models import DEFAULT, KINDS, WeldPoint, WeldSeam, WeldProcess, WeldError, unit

HEADER = ("Weld,X,Y,Z,Direction X,Direction Y,Direction Z,Groove Angle,Process Settings Name,"
          "Calibration Settings Name,Manipulator Positioner Settings Name,"
          "Workpiece Positioner Settings Name").split(",")


def read_csv(path, project):
    groups, bindings = defaultdict(list), {}
    rownum = 1
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f, strict=True)
            if next(rows, None) != HEADER:
                raise ValueError("需要标准 12 列表头")
            for rownum, row in enumerate(rows, 2):
                if not row:
                    continue
                if len(row) != 12 or not row[0].strip():
                    raise ValueError("焊缝名或列数错误")
                name = row[0].strip()
                nums = list(map(float, row[1:7]))
                angle = 90. if row[7].strip().lower() in ("", "nan") else float(row[7])
                if not all(map(isfinite, nums)) or not 0 <= angle <= 180:
                    raise ValueError("坐标、方向或角度无效")
                point = WeldPoint(tuple(nums[:3]), unit(nums[3:]), angle)
                if groups[name] and groups[name][-1].xyz == point.xyz:
                    raise ValueError("连续点重复")
                groups[name].append(point)
                settings = {k: s.strip() or DEFAULT for k, s in zip(KINDS, row[8:])}
                if settings != bindings.setdefault(name, settings):
                    raise ValueError("同一焊缝的设置须一致")
        if not groups or any(len(g) < 2 for g in groups.values()):
            raise ValueError("每条焊缝至少需要两个点")
    except (csv.Error, ValueError, UnicodeError) as exc:
        raise WeldError("ERR_INVALID_CSV", f"第 {rownum} 行 · {exc}") from exc
    result = []
    for name, pts in groups.items():
        for k, s in bindings[name].items():
            if s not in project.names(k):
                project.settings.append(WeldProcess(s, k))
        result.append(WeldSeam(name, pts, settings=bindings[name],
                               work_angle_deg=project.cell.work_angle_deg,
                               travel_angle_deg=project.cell.travel_angle_deg))
    return result


def write_csv(path, welds):
    if len({w.name for w in welds}) != len(welds):
        raise WeldError("ERR_INVALID_CSV", "导出前请确保焊缝名称唯一")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(HEADER)
        for w in welds:
            for p in w.points:
                out.writerow([w.name, *p.xyz, *p.direction, p.groove_angle_deg,
                              *(w.settings[k] for k in KINDS)])
