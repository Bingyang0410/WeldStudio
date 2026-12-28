"""Resolve commands against specific weld IDs on copies. GUI and review gates share these rules."""
from copy import deepcopy
from dataclasses import replace

from weldstudio.welds.classify import classify_project_welds
from weldstudio.welds.setups import _invalidate, require_setup_scope
from .commands import SOLO, length_label, make_plan
from .review import remove_welds


def project_rows(project, geometry):
    labels = classify_project_welds(project, geometry)
    setup = require_setup_scope(project)
    settings = {s.name: s for s in project.settings if s.kind == "weld_process"}
    rows = []
    for w in project.welds:
        process = settings[w.settings["weld_process"]]
        rows.append(dict(weld_id=w.id, name=w.name, enabled=w.enabled, flipped=False,
                         selectable=not w.needs_recompute and (not setup or w.id in setup.weld_ids),
                         position=labels[w.id].position_code, end_wrap=bool(labels[w.id].end_wrap),
                         length_mm=w.length, current_a=process.current_a, voltage_v=process.voltage_v,
                         travel_speed_mm_s=process.speed_mm_s, work_angle_deg=w.work_angle_deg,
                         travel_angle_deg=w.travel_angle_deg))
    return rows


def _similar_tolerance(ref):
    return max(2., .05*ref["length_mm"])


def similar(row, ref):
    return (row["position"] == ref["position"] and row["end_wrap"] == ref["end_wrap"]
            and abs(row["length_mm"]-ref["length_mm"]) <= _similar_tolerance(ref))


def _interval(params):
    if "exact_length_mm" in params:
        target = params["exact_length_mm"]
        return target, target
    target = params["approx_length_mm"]
    delta = max(1., .05*target)
    return target-delta, target+delta


def _length_hits(rows, params):
    low, high = _interval(params)
    return [r for r in rows if low <= r["length_mm"] <= high]


def _length_preview(text, p, targets):
    if "same_size_as" in p:
        ref, = _named(targets, [p["same_size_as"]])
        delta = _similar_tolerance(ref)
        length = ref["length_mm"]
        condition = (f"与 {ref['name']} 同焊位、同包角属性 · 容差 ±{delta:g} mm"
                     f" · 闭区间 [{length-delta:g}, {length+delta:g}] mm")
    elif "approx_length_mm" in p or "exact_length_mm" in p:
        low, high = _interval(p)
        label = "等于" if "exact_length_mm" in p else "约"
        target = p.get("exact_length_mm", p.get("approx_length_mm"))
        condition = (f"{label} {length_label(text, target)} · 容差 ±{(high-low)/2:g} mm"
                     f" · 闭区间 [{low:g}, {high:g}] mm")
    else:
        limits = {"shorter_than_mm": "<", "longer_than_mm": ">", "min_length_mm": "<", "max_length_mm": ">"}
        condition = " 或 ".join(f"{op} {length_label(text, p[k])}" for k, op in limits.items() if k in p)
        if not condition:
            return []
        condition = "实长 "+condition+"（严格比较，不含边界）"
    return [condition, "实测长度 · "+"、".join(f"{r['name']} {r['length_mm']:.10g} mm" for r in targets)]


def _named(rows, names):
    lookup = {}
    for r in rows:
        lookup.setdefault(r["name"].casefold(), []).append(r)
    targets = []
    for name in names:
        matches = lookup.get(name.casefold(), [])
        if len(matches) != 1 or not matches[0].get("selectable", True):
            raise ValueError(f"{name} 不存在、重名、已失效或不在当前工步")
        targets.append(matches[0])
    return targets


def _filter(p, rows):
    allowed = [r for r in rows if r["selectable"]]
    if "same_size_as" in p:
        ref, = _named(rows, [p["same_size_as"]])
        affected = [r for r in allowed if similar(r, ref)]
    elif "disable_names" in p:
        affected = _named(rows, p["disable_names"])
    elif "enable_names" in p:
        affected = _named(rows, p["enable_names"])
    elif "disable_end_wraps" in p:
        affected = [r for r in allowed if r["end_wrap"]]
    elif "approx_length_mm" in p or "exact_length_mm" in p:
        affected = _length_hits(allowed, p)
    else:
        if "keep_names" in p:
            keep = _named(rows, p["keep_names"])
        elif "position_codes" in p:
            keep = [r for r in allowed if r["position"] in p["position_codes"]]
        else:
            # Length limits only remove outliers. Never re-enable a previously excluded seam.
            affected = [r for r in allowed if not p.get("min_length_mm", 0) <= r["length_mm"] <= p.get("max_length_mm", float("inf"))]
            for r in affected:
                r["enabled"] = False
            return affected
        if not keep:
            raise ValueError("没有满足条件的可用焊缝")
        for r in allowed:
            r["enabled"] = r in keep
        return allowed
    for r in affected:
        r["enabled"] = "enable_names" in p
    return affected


def _targets(tool, p, rows):
    if "names" in p:
        return _named(rows, p["names"])
    scope = [r for r in rows if r.get("selectable", True)]
    if tool == "update_process":
        return [r for r in scope if r.get("enabled", True) and r["position"] in p["position_codes"]]
    if "end_wraps" in p:
        return [r for r in scope if r["end_wrap"]]
    if "shorter_than_mm" in p:
        return [r for r in scope if r["length_mm"] < p["shorter_than_mm"]]
    if "approx_length_mm" in p or "exact_length_mm" in p:
        return _length_hits(scope, p)
    return [r for r in scope if r["length_mm"] > p["longer_than_mm"]]


def _names(rows):
    return "、".join(r["name"] for r in rows) or "无"


LABELS = {"work_angle_deg": ("工作角", "°"), "travel_angle_deg": ("行走角", "°"),
          "current_a": ("电流", " A"), "voltage_v": ("电压", " V"), "speed_mm_s": ("焊速", " mm/s")}


def _update(targets, p):
    lines = []
    for r in targets:
        if not r.get("enabled", True):
            raise ValueError("请先启用目标焊缝")
        delta = []
        for k in LABELS:
            if k not in p:
                continue
            field = "travel_speed_mm_s" if k == "speed_mm_s" else k
            title, unit = LABELS[k]
            delta.append(f"{title} {r[field]:g} → {p[k]:g}{unit}")
            r[field] = p[k]
        lines.append(r["name"]+"   "+"，".join(delta))
    return lines


def resolve(plan, source, gate=None):
    """Simulate the entire batch. No partial proposal is returned on any failure."""
    if not plan.actions or plan.blocked_reasons:
        raise ValueError("执行计划为空或已被拦截")
    clean = make_plan(plan.raw_instruction, [(a.tool, a.params) for a in plan.actions], plan.source, plan.reasoning)
    if clean.actions != plan.actions or clean.risk_level != plan.risk_level:
        raise ValueError("执行计划被修改")
    rows, lines = deepcopy(source), []
    affected = {}
    for a in clean.actions:
        tool, p = a.tool, a.params
        if tool == "confirm_gate":
            if not gate or p.get("gate", gate) != gate:
                raise ValueError("当前没有对应的确认关卡")
            active = [r for r in rows if r.get("enabled", True)]
            if not active:
                raise ValueError("至少保留一条启用焊缝后才能提交")
            lines.append("提交并继续 · "+_names(active)+"。提交后不能撤销，仍须通过整机全检。")
            continue
        if tool in SOLO:
            if tool == "optimize_weld_angles":
                target, = _named(rows, p["names"])
                if gate or not target["enabled"]:
                    raise ValueError("请在工程台选用已启用焊缝寻优")
                lines.append(target["name"]+" · "+a.summary)
            else:
                lines.append(a.summary)
            continue
        if gate and (gate == "process_review") != (tool == "update_process"):
            raise ValueError("当前关卡不允许该操作，请在相应确认表或工程台调整")
        if tool == "filter_welds":
            targets = _filter(p, rows)
            lines.append("  ·  ".join(word+" "+_names(group) for flag, word in ((True, "启用"), (False, "禁用"))
                                     if (group := [r for r in targets if r["enabled"] == flag])))
            for r in targets:
                if not r["enabled"]:
                    r["flipped"] = False
        else:
            targets = _targets(tool, p, rows)
            if tool == "delete_welds":
                rows = [r for r in rows if r not in targets]
                lines.append(f"彻底删除 {len(targets)} 条 · "+_names(targets)+"，同步清理工步和程序引用")
            elif tool == "flip_welds":
                if any(not r["enabled"] for r in targets):
                    raise ValueError("只能翻转已启用焊缝")
                for r in targets:
                    r["flipped"] = not r.get("flipped", False)
                lines.append("翻转行走方向 · "+_names(targets))
            else:
                lines.extend(_update(targets, p))
        # A group selector may overlap a named edit even if the text is unambiguous.
        for row in targets:
            seen = affected.setdefault(id(row), set())
            changes = p.keys() & LABELS.keys() or {tool}
            if seen and (seen & changes or "delete_welds" in changes or
                         tool == "filter_welds" and not row["enabled"]):
                raise ValueError(f"{row['name']} 命中重叠或冲突的操作，请分别确认")
            seen.update(changes)
        lines.extend(_length_preview(plan.raw_instruction, p, targets))
        if not targets:
            raise ValueError("没有满足条件的焊缝")
        if not rows:
            raise ValueError("不允许清空全部焊缝")
    if gate == "weld_review" and clean.actions[0].tool != "cancel_run" and not any(r["enabled"] for r in rows):
        raise ValueError("当前关卡需至少保留一条启用焊缝")
    return replace(plan, preview_lines=lines), rows


def edited_project(project, original, rows):
    """Apply already resolved rows to a private candidate. Solved trajectories are never copied."""
    candidate = deepcopy(project)
    before = {r["weld_id"]: r for r in original}
    after = {r["weld_id"]: r for r in rows}
    remove_welds(candidate, before.keys()-after.keys())
    pool = {s.name: s for s in candidate.settings if s.kind == "weld_process"}
    changed_scope, bindings = False, {}
    for w in candidate.welds:
        r, old = after[w.id], before[w.id]
        if r == old:
            continue
        changed_scope |= w.enabled != r['enabled']
        w.enabled = r["enabled"]
        if r["flipped"]:
            w.flip()
        w.work_angle_deg, w.travel_angle_deg = r["work_angle_deg"], r["travel_angle_deg"]
        fields = {("speed_mm_s" if k == "travel_speed_mm_s" else k): r[k]
                  for k in ("current_a", "voltage_v", "travel_speed_mm_s") if r[k] != old[k]}
        if fields:
            proc = pool[w.settings["weld_process"]]
            n = 1
            while (name := f"指令复核-{n:03}") in pool:
                n += 1
            passes = tuple(replace(s, **fields) for s in proc.passes)
            pool[name] = replace(proc, name=name, passes=passes, **fields)
            candidate.settings.append(pool[name])
            w.settings["weld_process"] = name
            bindings[w.id] = pool[name]
    if changed_scope:
        if any(s.positioner_targets for pg in candidate.programs for s in pg.segments):
            raise ValueError("工程含分缝外轴目标，请在对应工单关卡中调整，避免丢失外轴绑定")
        _invalidate(candidate)  # retain custom Home, invalidate compiled selection
    else:
        # Directions and angles are read from welds. Process edits keep the
        # original pass structure, execution order, Home, park and rotary targets.
        for pg in candidate.programs:
            for s in pg.segments:
                if s.phase == "weld" and s.weld_id in bindings:
                    proc = bindings[s.weld_id]
                    spec = proc.passes[s.pass_index] if s.pass_index is not None else None
                    s.process = proc.name
                    s.speed_mm_s = (spec and spec.speed_mm_s) or proc.speed_mm_s
    require_setup_scope(candidate)
    return candidate
