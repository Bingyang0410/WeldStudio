"""Human approvals on the private project only. No export authority."""
from copy import deepcopy
from dataclasses import asdict, replace
from math import isfinite

from weldstudio.welds.process_library import _rebind_program
from weldstudio.welds.setups import require_setup_scope
from .models import WeldReviewDecision


LIMITS = {"current_a": (20., 600.), "voltage_v": (10., 60.), "travel_speed_mm_s": (.1, 50.)}


ANGLES = {"work_angle_deg": (0., 90.), "travel_angle_deg": (-85., 85.)}


def remove_welds(project, ids):
    """Remove all references while retaining the other seams' rotary targets and Home."""
    keys = set(ids)
    if not keys:
        return
    if not keys <= {w.id for w in project.welds}:
        raise ValueError("待删除的焊缝已失效")
    project.welds[:] = [w for w in project.welds if w.id not in keys]
    for setup in project.setups:
        setup.weld_ids[:] = [k for k in setup.weld_ids if k not in keys]
    for program in project.programs:
        program.segments[:] = [s for s in program.segments if s.weld_id not in keys]
        if not any(s.phase == "weld" for s in program.segments):
            program.segments[:] = [s for s in program.segments if s.phase == "home"]


def payload(task, gate):
    p = task.project
    if gate == "weld_review":
        active = require_setup_scope(p)
        rows = deepcopy(task.metrics["candidates"])
        allowed = {w.id for w in p.welds if not w.needs_recompute and (not active or w.id in active.weld_ids)}
        for row in rows:
            row["selectable"] = row["weld_id"] in allowed
        return dict(welds=rows, enabled_weld_ids=[w.id for w in p.welds if w.enabled])
    rows = task.metrics["by_weld"]
    return dict(welds=[dict(weld_id=w.id, name=w.name, **deepcopy(rows[w.id])) for w in p.welds if w.enabled],
                limits=LIMITS.copy())


def validate(gate, data, decision):
    if isinstance(decision, WeldReviewDecision):
        decision = decision.to_dict()
    if not isinstance(decision, dict) or decision.get("gate", gate) != gate:
        raise ValueError("确认关卡或提交格式不正确")
    rows = {r["weld_id"]: r for r in data["welds"]}
    if gate == "weld_review":
        if set(decision)-{"enabled_weld_ids", "flipped_weld_ids", "deleted_weld_ids", "angle_updates", "gate"}:
            raise ValueError("焊缝确认包含未知操作")

        def ids(field):
            items = decision.get(field, [])
            if (not isinstance(items, (list, tuple)) or not all(isinstance(k, str) for k in items)
                    or len(set(items)) != len(items)
                    or any(k not in rows or not rows[k]["selectable"] for k in items)):
                raise ValueError("焊缝编号重复、失效或不在当前装夹范围内")
            return list(items)

        enabled, flipped = ids("enabled_weld_ids"), ids("flipped_weld_ids")
        if not enabled:
            raise ValueError("请至少勾选一条有效焊缝，再确认继续")
        if not set(flipped) <= set(enabled):
            raise ValueError("只可翻转保留的焊缝")
        deleted = ids("deleted_weld_ids")
        if set(deleted).intersection(enabled):
            raise ValueError("不能同时删除和启用同一焊缝")
        angles = decision.get("angle_updates", {})
        if not isinstance(angles, dict) or not angles.keys() <= set(enabled):
            raise ValueError("仅可调整保留的焊缝角度")
        for fields in angles.values():
            if not isinstance(fields, dict) or not fields or not fields.keys() <= ANGLES.keys():
                raise ValueError("角度字段无效")
            for key, val in fields.items():
                lo, hi = ANGLES[key]
                if type(val) not in (float, int) or not lo <= val <= hi:
                    raise ValueError(f"角度须在 {lo:g} 至 {hi:g} 度之间")
        return WeldReviewDecision(enabled, flipped, deleted, angles).to_dict()
    if gate != "process_review" or set(decision)-{"gate", "updates"}:
        raise ValueError("工艺确认包含未知操作")
    edits = decision.get("updates", {})
    if not isinstance(edits, dict) or not edits.keys() <= rows.keys():
        raise ValueError("工艺调整须对应已确认的焊缝")
    clean = {}
    for key, values in edits.items():
        if not isinstance(values, dict) or not values.keys() <= LIMITS.keys():
            raise ValueError("只可修改电流、电压和焊速")
        for name, v in values.items():
            lo, hi = LIMITS[name]
            if type(v) not in (int, float) or not lo <= v <= hi or not isfinite(v):
                raise ValueError(f"{rows[key]['name']} 的工艺参数须在 {lo:g} 至 {hi:g} 之间")
            # A supplied nominal value can still change individual passes.
            clean.setdefault(key, {})[name] = float(v)
    return dict(updates=clean)


def apply_weld_review(project, decision):
    before = [w.id for w in project.welds if w.enabled]
    enabled, flipped = set(decision["enabled_weld_ids"]), set(decision["flipped_weld_ids"])
    deleted = set(decision.get("deleted_weld_ids", []))
    removed = [dict(weld_id=w.id, name=w.name, length_mm=w.length) for w in project.welds if w.id in deleted]
    remove_welds(project, deleted)
    for weld in project.welds:
        weld.enabled = weld.id in enabled
        for field, val in decision.get("angle_updates", {}).get(weld.id, {}).items():
            setattr(weld, field, val)
        if weld.id in flipped:
            weld.flip()
    require_setup_scope(project)
    return dict(**decision, deleted=removed, deleted_count=len(removed),
                before_count=len(before), before_ids=before, after_count=len(enabled),
                excluded_ids=[w.id for w in project.welds if w.id not in enabled],
                removed_ids=[k for k in before if k not in enabled], added_ids=sorted(enabled-set(before)))


def apply_process_review(project, metrics, decision):
    """Clone a binding per edited weld, never change siblings or the library entry."""
    by_id = {w.id: w for w in project.welds if w.enabled}
    pool = {x.name: x for x in project.settings if x.kind == "weld_process"}
    rows = deepcopy(metrics["by_weld"])
    if rows.keys() != by_id.keys():
        raise ValueError("当前启用范围与工艺推荐不一致")
    changes, bindings = {}, {}
    for key, fields in decision["updates"].items():
        weld, row = by_id[key], rows[key]
        process = pool[weld.settings["weld_process"]]
        if row["process_name"] != process.name:
            raise ValueError("工艺绑定已变化，请重新运行")
        n = 1
        while (name := f"人工复核-{n:03}") in pool:
            n += 1
        edits = {("speed_mm_s" if k == "travel_speed_mm_s" else k): v for k, v in fields.items()}
        passes = tuple(replace(s, **edits) for s in process.passes)
        new = replace(process, name=name, passes=passes, **edits)
        pool[name] = bindings[key] = new
        changes[key] = dict(before={k: row[k] for k in fields}, after=fields, original=process.name, binding=name)
        row.update(fields, process_name=name, passes=[asdict(s) for s in passes],
                   estimated_time_s=sum(weld.length/(s.speed_mm_s or new.speed_mm_s)+new.arc_start_s+new.arc_end_s
                                        for s in passes),
                   heat_input_kj_mm=.8*new.voltage_v*new.current_a/(1000*new.speed_mm_s))
        for s in row["passes"]:
            s["heat_input_kj_mm"] = (.8*(s["voltage_v"] or new.voltage_v)*(s["current_a"] or new.current_a)
                                     / (1000*(s["speed_mm_s"] or new.speed_mm_s)))
    programs = [_rebind_program(pg, bindings) for pg in project.programs]
    for key, process in bindings.items():
        by_id[key].settings["weld_process"] = process.name
        project.settings.append(process)
    project.programs[:] = programs
    metrics.update(by_weld=rows, estimated_time_s=sum(r["estimated_time_s"] for r in rows.values()))
    return dict(approved_ids=list(rows), changes=changes)
