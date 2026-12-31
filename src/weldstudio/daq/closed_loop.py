"""Offline, human-in-the-loop DAQ review. Never grants machine or export authorization."""
from base64 import b64encode
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from threading import RLock
from time import monotonic_ns
from uuid import uuid4

from weldstudio.core.models import WeldError

from .align import compute_wps_snapshot_sha256
from .chunk_codec import (decode_telemetry_block, decode_thermal_u16_zlib, iter_chunk_records,
                          read_chunk_header, read_chunk_index, read_chunk_slice)
from .contracts import DAQ_SIMULATION_DISCLAIMER, DaqArtifactRef, RunSeal, Suggestion
from .paths import checked
from .store import _encode, _publish


_LOCK = RLock()
_FIELDS = (("current_a", "电流", "A"), ("voltage_v", "电压", "V"), ("speed_mm_s", "焊速", "mm/s"))
_OPEN = {"proposed", "confirmed", "deferred"}
_ALLOWED = {"COLLECTED": {"ANALYZED"}, "ANALYZED": {"PROPOSED", "CLOSED"}, "PROPOSED": {"CLOSED"}}


@dataclass(frozen=True)
class Analysis:
    seal: RunSeal
    metrics: dict
    suggestions: tuple[Suggestion, ...]
    audit: tuple[dict, ...]
    simulated: bool = True
    disclaimer: str = DAQ_SIMULATION_DISCLAIMER

    @property
    def manifest(self):
        return self.seal.manifest


def _atomic(path, value, *, exclusive=False):
    path = checked(path)
    part = checked(path.with_name(uuid4().hex+".part"))
    with part.open("xb") as stream:
        stream.write(_encode(value))
        stream.flush()
        os.fsync(stream.fileno())
    if exclusive:
        # An existing rollback record must never be replaced even after a clock reset.
        os.link(part, path)
        part.unlink()
    else:
        os.replace(part, path)


def _read(store, run_id):
    manifest = store.load_manifest(run_id)
    root = store.run_dir(run_id)
    digest = sha256(checked(root/"manifest.json").read_bytes()).hexdigest()
    seal = RunSeal(manifest, digest)
    path = checked(root/"closed_loop.json")
    if not path.exists():
        if manifest.run_state != "COLLECTED":
            raise WeldError("ERR_DAQ_STATE", "采集未结束或缺少复核记录")
        return Analysis(seal, {}, (), ())
    doc = json.loads(path.read_bytes())
    if (doc["run_id"] != run_id or doc["simulated"] is not True or doc["disclaimer"] != DAQ_SIMULATION_DISCLAIMER
            or doc["wps_snapshot_sha256"] != manifest.wps_snapshot_sha256
            or doc["run_state"] != manifest.run_state or tuple(doc["flags"]) != manifest.flags):
        raise WeldError("ERR_DAQ_STATE", "复核记录与清单不一致，请人工核查")
    suggestions = []
    for item in doc["suggestions"]:
        refs = tuple(DaqArtifactRef(**r) for r in item.pop("evidence_refs"))
        suggestion = Suggestion(evidence_refs=refs, **item)
        if (suggestion.run_id != run_id or not refs
                or suggestion.wps_snapshot_sha256 != manifest.wps_snapshot_sha256):
            raise WeldError("ERR_DAQ_STATE", "建议与证据不属于当前采集快照")
        suggestions.append(suggestion)
    if len({s.suggestion_id for s in suggestions}) != len(suggestions):
        raise WeldError("ERR_DAQ_STATE", "建议编号重复")
    return Analysis(seal, doc["metrics"], tuple(suggestions), tuple(doc["audit"]))


def load_analysis(store, run_id):
    with _LOCK:
        return _read(store, run_id)


def _save(project, store, result, event, *, state=None, flags=None, **details):
    m = result.manifest
    if state and state != m.run_state and state not in _ALLOWED.get(m.run_state, set()):
        raise WeldError("ERR_DAQ_STATE", "不允许倒退或跳过采集状态")
    manifest = replace(m, run_state=state or m.run_state, flags=m.flags if flags is None else tuple(flags))
    root = store.run_dir(m.run_id)
    audit = (*result.audit, dict(event=event, run_state=manifest.run_state, run_id=m.run_id,
                                 ts_mono_ns=monotonic_ns(), simulated=True, disclaimer=result.disclaimer, **details))
    doc = dict(run_id=m.run_id, wps_snapshot_sha256=m.wps_snapshot_sha256, run_state=manifest.run_state,
               flags=manifest.flags, simulated=True, disclaimer=result.disclaimer, metrics=result.metrics,
               suggestions=[asdict(s) for s in result.suggestions], audit=audit)
    path = checked(root/"closed_loop.json")
    previous = json.loads(path.read_bytes()) if path.exists() else None
    if sha256(checked(root/"manifest.json").read_bytes()).hexdigest() != result.seal.manifest_sha256:
        raise WeldError("ERR_DAQ_STATE", "Run 清单已变化，请重新打开")
    _atomic(path, doc)
    try:
        seal = RunSeal(*_publish(root, manifest))
    except Exception:
        if previous is not None:
            _atomic(path, previous)
        else:
            path.unlink()
        raise
    if any(r["run_ref"] == m.run_id for r in project.daq_runs):
        project.attach_daq_run(seal)
    return replace(result, seal=seal, audit=audit)


def _binding(project, manifest):
    key = manifest.primary_key
    setup = project.active_setup_id
    if (key["setup_id"] != ("default" if setup is None else setup)
            or (setup is None) != manifest.active_setup_id_null):
        return None
    weld = next((w for w in project.welds if w.id == key["weld_id"]), None)
    if not weld:
        return None
    proc = next((p for p in project.settings if p.kind == "weld_process"
                 and p.name == weld.settings["weld_process"]), None)
    if not proc or key["pass_index"] >= max(1, len(proc.passes)):
        return None
    return weld, proc


def _expire(result):
    return replace(result, suggestions=tuple(replace(s, state="stale") if s.state in _OPEN else s
                                             for s in result.suggestions))


def snapshot_matches(project, manifest):
    binding = _binding(project, manifest)
    return bool(project.project_id == manifest.primary_key["project_id"] and binding
                and compute_wps_snapshot_sha256(binding[1]) == manifest.wps_snapshot_sha256)


def refresh_review(project, store, run_id):
    """Check outstanding reviews on history selection without ever generating a proposal."""
    with _LOCK:
        result = _read(store, run_id)
        if result.manifest.run_state == "PROPOSED" and not snapshot_matches(project, result.manifest):
            try:
                _checked(project, store, run_id)
            except WeldError as exc:
                if exc.code != "ERR_DAQ_STALE":
                    raise
            return _read(store, run_id)
        return result


def _checked(project, store, run_id):
    result = _read(store, run_id)
    m = result.manifest
    if project.project_id != m.primary_key["project_id"]:
        raise WeldError("ERR_REFERENCE", "采集记录属于其他工程")
    for row in project.daq_runs:
        if row["run_ref"] == run_id and row["manifest_sha256"] != result.seal.manifest_sha256:
            raise WeldError("ERR_DAQ_STATE", "RUN_DIRTY · 清单摘要失配，禁止写回")
    binding = _binding(project, m)
    if ("STALE" in m.flags or binding is None or
            compute_wps_snapshot_sha256(binding[1]) != m.wps_snapshot_sha256):
        if "STALE" not in m.flags or any(s.state in _OPEN for s in result.suggestions):
            _save(project, store, _expire(result), "stale", flags=set(m.flags) | {"STALE"},
                  state="CLOSED" if m.run_state in ("PROPOSED", "ANALYZED") else None)
        raise WeldError("ERR_DAQ_STALE", "快照已过期，禁止豁免。请重新采集。")
    return result, *binding


def _planned(proc, index):
    spec = proc.passes[index] if proc.passes else None
    values = {}
    for field, _, _ in _FIELDS:
        value = getattr(spec, field, None)
        values[field] = float(getattr(proc, field) if value is None else value)
    return values


def _measure(store, m, proc):
    """Use raw rows for sample-weighted means, SQLite for per-second extrema and spike retention."""
    rid = m.run_id
    root = store.run_dir(rid)
    plan = _planned(proc, m.primary_key["pass_index"])
    metrics = dict(planned=plan, has_passes=bool(proc.passes), channels={}, molten_pool_frames=0, thermal_frames=0,
                   thermal_peak_c=None, confidence="低 · PARTIAL，采集不完整" if "PARTIAL" in m.flags else "正常")
    refs, totals, count = [], [0., 0., 0.], 0
    for meta in m.chunks:
        path = checked(root/meta.path)
        if meta.source_id == "molten_pool":
            metrics["molten_pool_frames"] += meta.n_records or 0
            continue
        try:
            read_chunk_slice(path, (0, 1), expected_sha256=meta.sha256)
        except (OSError, ValueError):
            if "PARTIAL" in m.flags:
                continue
            raise
        if meta.source_id == "thermal":
            header = read_chunk_header(path)
            for frame in iter_chunk_records(path):
                temp = decode_thermal_u16_zlib(frame.payload, header["shape"], *header["scale_offset"])
                peak = float(temp.max())
                if not metrics["thermal_frames"] or peak > metrics["thermal_peak_c"]:
                    metrics["thermal_peak_c"] = peak
                metrics["thermal_frames"] += 1
        else:
            index = read_chunk_index(path)
            refs.append(DaqArtifactRef(rid, "sensors", meta.chunk_seq,
                                       (index[0].offset, index[-1].offset_range[1])))
            for frame in iter_chunk_records(path):
                rows = decode_telemetry_block(frame.payload)
                count += len(rows)
                for i in range(3):
                    totals[i] += float(rows[:, i].sum())
                if frame.clock_source in ("degraded", "wall"):
                    metrics["confidence"] = "低 · 时钟降级，禁止按弧长定位"
    metrics["samples"] = count
    if count:
        for ch, (field, _, _) in enumerate(_FIELDS):
            series = store.envelope_series(rid, ch, 0, 2**63-1)
            if not series:
                raise WeldError("ERR_DAQ_INDEX", "缺少秒级包络，请先恢复索引")
            mean = totals[ch]/count
            metrics["channels"][field] = dict(mean=mean, min=min(x[1] for x in series),
                                               max=max(x[2] for x in series), delta=mean-plan[field],
                                               windows=len(series))
    return metrics, tuple(refs)


def _propose(m, metrics, refs):
    """Conservative simulation heuristic, not a qualified WPS."""
    suggestions = []
    for field, name, unit in _FIELDS:
        values = metrics["channels"].get(field)
        target = metrics["planned"][field]
        if not values or not refs or target <= 0 or abs(values["delta"]) <= .02*target:
            continue
        correction = min(.05*target, max(-.05*target, -.5*values["delta"]))
        proposed = round(target+correction, 4)
        if proposed == target or proposed < (.001 if field == "speed_mm_s" else 0.):
            continue
        why = (f"{name}均值 {values['mean']:.2f} {unit}，偏差 {values['delta']:+.2f} {unit}。"
               "偏差超过 2%，反向补偿一半，限幅 5%。")
        if metrics["confidence"] != "正常":
            why += metrics["confidence"]
        prefix = f"passes[{m.primary_key['pass_index']}]." if metrics["has_passes"] else ""
        suggestions.append(Suggestion(field, m.run_id, prefix+field,
                                      target, proposed, unit, why, refs, m.wps_snapshot_sha256, True,
                                      "proposed", monotonic_ns()))
    return tuple(suggestions)


def analyze_run(project, store, run_id):
    with _LOCK:
        result, _, proc = _checked(project, store, run_id)
        if result.manifest.run_state in ("PROPOSED", "CLOSED"):
            return result  # Never resurrect a previous decision.
        metrics, refs = _measure(store, result.manifest, proc)
        if result.manifest.run_state == "COLLECTED":
            result = _save(project, store, replace(result, metrics=metrics), "analyzed", state="ANALYZED")
        items = _propose(result.manifest, metrics, refs)
        state = "PROPOSED" if items else "CLOSED"
        return _save(project, store, replace(result, metrics=metrics, suggestions=items), state.lower(), state=state)


def _item(result, suggestion_id):
    if not isinstance(suggestion_id, str):
        raise WeldError("ERR_DAQ_STATE", "每次仅可选择一条建议")
    item = next((s for s in result.suggestions if s.suggestion_id == suggestion_id), None)
    if item and item.state == "stale":
        raise WeldError("ERR_DAQ_STALE", "快照已过期，禁止豁免")
    if (not item or result.manifest.run_state != "PROPOSED"
            or item.state not in ("proposed", "deferred")):
        raise WeldError("ERR_DAQ_STATE", "未找到待复核的单条建议")
    return item


def _decide(project, store, result, item, decision, *, flags=None, **details):
    items = tuple(replace(s, state=decision) if s == item else s for s in result.suggestions)
    state = "CLOSED" if all(s.state not in _OPEN for s in items) else "PROPOSED"
    return _save(project, store, replace(result, suggestions=items), decision, state=state, flags=flags,
                 suggestion_id=item.suggestion_id, **details)


def reject_suggestion(project, store, run_id, suggestion_id):
    with _LOCK:
        result, _, _ = _checked(project, store, run_id)
        return _decide(project, store, result, _item(result, suggestion_id), "rejected")


def defer_suggestion(project, store, run_id, suggestion_id):
    with _LOCK:
        result, _, _ = _checked(project, store, run_id)
        item = _item(result, suggestion_id)
        if item.state != "proposed":
            raise WeldError("ERR_DAQ_STATE", "仅待确认建议可延后")
        return _decide(project, store, result, item, "deferred")


def close_run(project, store, run_id):
    with _LOCK:
        result, _, _ = _checked(project, store, run_id)
        if result.manifest.run_state != "PROPOSED" or any(
                s.state in ("proposed", "confirmed") for s in result.suggestions):
            raise WeldError("ERR_DAQ_STATE", "请先逐项复核或延后")
        return _save(project, store, _expire(result), "closed", state="CLOSED")


def _snapshot(project, root):
    # Capture all in-memory fields, including unsaved changes and embedded assets.
    before = deepcopy(project)
    payload = json.dumps(asdict(before), ensure_ascii=False, sort_keys=True, allow_nan=False,
                         separators=(",", ":"), default=_binary).encode("utf8")
    digest = sha256(payload).hexdigest()
    folder = checked(root/"rollback")
    folder.mkdir(exist_ok=True)
    path = checked(folder/f"{monotonic_ns()}.json")
    _atomic(path, dict(sha256=digest, project=json.loads(payload), simulated=True,
                       disclaimer=DAQ_SIMULATION_DISCLAIMER), exclusive=True)
    return before, dict(rollback_sha256=digest, rollback_file="rollback/"+path.name)


def _restore(before, record, root):
    """Verify the durable pre-image. Keep live object identities if still untouched."""
    saved = json.loads(checked(root/record["rollback_file"]).read_bytes())
    payload = _encode(saved["project"]).rstrip(b"\n")
    if sha256(payload).hexdigest() != record["rollback_sha256"] or saved["sha256"] != record["rollback_sha256"]:
        raise WeldError("ERR_DAQ_STATE", "回滚快照校验失败，候选工程未合入")
    return before


def _binary(obj):
    if isinstance(obj, bytes):
        return {"base64": b64encode(obj).decode("ascii")}
    raise TypeError(type(obj).__name__)


def _revise(project, m, item):
    weld, old = _binding(project, m)
    index = m.primary_key["pass_index"]
    field = item.suggestion_id
    suffix = f" · DAQ-{m.run_id[-12:]}-{field}"
    name = old.name[:256-len(suffix)]+suffix
    if name in project.names("weld_process"):
        raise WeldError("ERR_DAQ_STATE", "修订工艺已存在，禁止覆盖")
    change = {field: item.proposed_value}
    if old.passes:
        specs = list(old.passes)
        specs[index] = replace(specs[index], **change)
        change = {"passes": tuple(specs)}
    updated = replace(old, name=name, **change)
    project.settings.append(updated)
    weld.settings = dict(weld.settings, weld_process=name)
    for program in project.programs:
        for step in program.segments:
            if step.weld_id == weld.id and step.phase == "weld":
                if step.process not in (None, old.name):
                    raise WeldError("ERR_DAQ_STALE", "程序段与焊缝工艺不一致")
                step.process = name
                if field == "speed_mm_s" and (step.pass_index or 0) == index:
                    step.speed_mm_s = item.proposed_value
    return name


def _replan(project, target):
    # The planner may load geometry on demand. Importing DAQ itself never loads CAD/Qt.
    from weldstudio.core.project_io import validate_project
    from weldstudio.robot import load_robot
    from weldstudio.welds.setups import require_setup_scope

    if not project.robots:
        raise WeldError("ERR_EXPORT_UNSAFE", "无机器人，无法执行物理门禁复验")
    validate_project(project)
    scope = set(require_setup_scope(project).weld_ids) if project.active_setup_id else None
    welds = {w.id: w for w in project.welds if w.enabled and (scope is None or w.id in scope)}
    if target not in welds:
        raise WeldError("ERR_EXPORT_UNSAFE", "目标焊缝已禁用或不属于当前工步")
    chains = [load_robot(m, project.assets) for m in project.robots]
    if len(chains) > 1:
        from weldstudio.trajectory.dual_plan import plan_dual_program
        from weldstudio.export.dual import require_dual_exportable
        solved = plan_dual_program(project, chains, welds=list(welds.values()))
        require_dual_exportable(project, solved)
        return dict(branch="dual", frames=sum(len(a.frames) for a in solved.arm_trajectories.values()),
                    gate="require_dual_exportable", status=solved.status)

    from weldstudio.trajectory.plan import plan_program
    from weldstudio.export.ir import require_current_source, require_exportable
    affected = [p for p in project.programs if any(s.weld_id == target and s.phase == "weld" for s in p.segments)]
    frames = 0
    for program in affected or [None]:
        if program is None:
            route = list(welds.values())
        else:
            ids = [s.weld_id for s in program.segments if s.phase == "weld" and s.pass_index in (None, 0)]
            if any(w not in welds for w in ids) or target not in ids:
                raise WeldError("ERR_EXPORT_UNSAFE", "受影响程序含失效的焊缝绑定")
            route = [welds[w] for w in ids]
        solved = plan_program(project, project.robots[0], chains[0], route, program=program)
        require_exportable(solved)
        require_current_source(project, solved)
        frames += len(solved.frames)
    return dict(branch="single", frames=frames, gate="require_exportable + require_current_source",
                status=solved.status)


def confirm_and_apply_suggestion(project, store, run_id, suggestion_id):
    """A single explicit human decision, with a durable pre-image and a detached planning copy."""
    with _LOCK:
        result, weld, proc = _checked(project, store, run_id)
        m = result.manifest
        if "NEEDS_REVIEW" in m.flags:
            raise WeldError("ERR_DAQ_REVIEW", "NEEDS_REVIEW · 本次采集的回写已冻结")
        item = _item(result, suggestion_id)
        # Treat persisted proposals as data, not write instructions. Rebind to verified evidence.
        measured, refs = _measure(store, m, proc)
        candidates = _propose(m, measured, refs)
        if replace(item, state="proposed", created_mono_ns=0) not in {
                replace(s, created_mono_ns=0) for s in candidates}:
            raise WeldError("ERR_DAQ_STATE", "建议或证据与原始数据不一致，禁止回写")
        before, record = _snapshot(project, store.run_dir(run_id))
        result = _decide(project, store, result, item, "confirmed", **record)
        confirmed = next(s for s in result.suggestions if s.suggestion_id == suggestion_id)
        candidate = deepcopy(before)
        try:
            name = _revise(candidate, m, confirmed)
            verified = _replan(candidate, weld.id)
        except Exception as exc:
            # Candidate edits never reach the live project. Restore from the full
            # pre-image even if a planner modified its working copy before raising.
            if project != before:
                _checked(project, store, run_id)
            restored = _restore(before, record, store.run_dir(run_id))
            blocked = _decide(restored, store, result, confirmed, "blocked", flags=set(m.flags) | {"NEEDS_REVIEW"},
                              error=str(exc), branch="dual" if len(before.robots) > 1 else "single"
                              if before.robots else "none", **record)
            # Only the external audit link changes on rollback.
            if any(link["run_ref"] == run_id for link in project.daq_runs):
                project.attach_daq_run(blocked.seal)
            return blocked
        if project != before:
            # A concurrent edit is never overwritten with an obsolete candidate.
            _checked(project, store, run_id)
            return _decide(project, store, result, confirmed, "blocked", flags=set(m.flags) | {"NEEDS_REVIEW"},
                           error="工程在复验过程中已变化，候选工艺未合入", **record)
        flags = set(m.flags)-{"NEEDS_REVIEW"}
        # A new process name/value invalidates any other outstanding deltas.
        if any(s != confirmed and s.state in _OPEN for s in result.suggestions):
            flags.add("STALE")
            result = replace(result, suggestions=tuple(
                replace(s, state="stale") if s != confirmed and s.state in _OPEN else s
                for s in result.suggestions))
        applied = _decide(candidate, store, result, confirmed, "applied", flags=flags,
                          process=name, **verified, **record)
        project.__dict__.update(candidate.__dict__)
        return applied
