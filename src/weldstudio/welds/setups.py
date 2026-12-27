"""Rigid, absolute clamping poses in world mm. CAD readers are loaded only on demand."""
from copy import deepcopy
from dataclasses import dataclass, replace
from math import cos, degrees, isfinite, sin

import numpy as np

from weldstudio.core.models import WeldError, WeldSetup
from weldstudio.core.schema import check_matrix, validate_setups
from .classify import classify_project_welds
from .creator import transform_weld


def _poses(project):
    poses = {p.id: tuple(p.matrix) for p in project.parts}
    for m in poses.values():
        check_matrix(m)
    return poses


def _vertices(project, geometries):
    clouds = []
    for part in project.parts:
        if not part.visible:
            continue
        if geometries is None:
            from weldstudio.cad.importer import read_geometry
            geo = read_geometry(part)
        else:
            geo = geometries.get(part.id)
            if geo is None:
                raise WeldError("ERR_REFERENCE", f"{part.name} 缺少工件网格")
        vertices = np.asarray(geo.world_mesh(part).vertices)
        if not len(vertices) or not np.isfinite(vertices).all():
            raise WeldError("ERR_GEOMETRY", f"{part.name} 网格坐标无效")
        clouds.append(vertices)
    return np.vstack(clouds) if clouds else None


def auto_split_double_sided_setups(project, geometries=None, *, bearing_top_z=None):
    """Return a proposed partition without changing the input, including disabled roots."""
    from weldstudio.robot.layout import _yaw_align_long_x, bearing_surface

    poses = _poses(project)
    labels = classify_project_welds(project)
    front, back = [], []
    for w in project.welds:
        (back if labels[w.id].position_code == "PD/4F" else front).append(w.id)
    # A one-sided job only needs the current poses, even without a loaded CAD mesh.
    if bearing_top_z is not None and not isfinite(bearing_top_z):
        raise WeldError("ERR_GEOMETRY", "承载面 Z 必须是有限数值")
    first = WeldSetup("SETUP1", "Setup-1（正面装夹）", poses, front, "保留当前正面装夹姿态")
    if not back:
        first.flip_note += "。未识别到背面仰焊，无需翻身"
        return [first]
    vertices = _vertices(project, geometries)
    if vertices is None:
        raise WeldError("ERR_GEOMETRY", "翻身装夹需要可见工件网格")
    lo, hi = vertices.min(0), vertices.max(0)
    if bearing_top_z is None:
        surface = bearing_surface(project)
        bearing_top_z = surface.top_z if surface.holder_fixture else float(lo[2])
    if not isfinite(bearing_top_z):
        raise WeldError("ERR_GEOMETRY", "承载面 Z 必须是有限数值")
    datum = f"承载面 Z = {bearing_top_z:.6f} mm"
    first.flip_note += "，"+datum

    # Half-turn about the long edge of the minimum-area horizontal rectangle.
    # R = 2 uu^T - I keeps Z exactly inverted even for a skew plate.
    yaw = -_yaw_align_long_x(vertices[:, :2])
    axis = np.array([cos(yaw), sin(yaw), 0.])
    rotation = 2*np.outer(axis, axis)-np.eye(3)
    rotation[np.abs(rotation) < 1e-14] = 0.
    turned = vertices @ rotation.T
    a, b = turned.min(0), turned.max(0)
    delta = np.eye(4)
    delta[:3, :3] = rotation
    delta[:2, 3] = ((lo+hi)-(a+b))[:2]*.5
    delta[2, 3] = bearing_top_z-a[2]
    flipped = {pid: tuple((delta @ np.reshape(m, (4, 4))).ravel().tolist()) for pid, m in poses.items()}
    axis_name = ("世界 X 轴" if rotation[0, 0] == 1 else "世界 Y 轴" if rotation[1, 1] == 1
                 else f"水平长轴（相对 X 轴 {degrees(yaw):.3f}°）")
    note = f"绕{axis_name}翻身 180°，保持原装夹中心，背面贴台。{datum}"
    return [first, WeldSetup("SETUP2", "Setup-2（翻身 180° 装夹）", flipped, back, note)]


@dataclass(frozen=True)
class YawCoverage:
    setups: list[WeldSetup]
    uncovered: dict[str, str]
    seating_errors_mm: tuple[float, float]
    overhead_ids: tuple[str, ...]

    @property
    def summary(self):
        a, b = (len(s.weld_ids) for s in self.setups[:2])
        total = a+b+len(self.uncovered)
        return (f"水平调头    S1 {a} 条 / S2 新增 {b} 条    ·    几何覆盖 {a}/{total} ({a/total:.1%})"
                f" → {a+b}/{total} ({(a+b)/total:.1%})    ·    未覆盖 {len(self.uncovered)} 条"
                f"    ·    包络内仰焊 {len(self.overhead_ids)} 条仍须复核，实际可焊性以 F8 为准")


def _yaw_contact(project, geometries, surface, poses):
    from weldstudio.robot.platforms import rests_on_surface
    holder = surface.holder_fixture
    a, b = surface.bounds_xy
    support = (np.array([*a, surface.top_z]), np.array([*b, surface.top_z]))
    minimum = float("inf")
    seated = set()
    for part in project.parts:
        if geometries is None:
            from weldstudio.cad.importer import read_geometry
            geo = read_geometry(part)
        else:
            geo = geometries.get(part.id)
        if geo is None:
            raise WeldError("ERR_REFERENCE", f"{part.name} 缺少工件网格")
        bounds = geo.world_mesh(replace(part, matrix=poses[part.id])).bounds
        if not np.isfinite(bounds).all() or bounds[0, 2] <= surface.top_z-1e-5:
            raise WeldError("ERR_GEOMETRY", f"{part.name} 与承载台穿透或几何无效")
        minimum = min(minimum, bounds[0, 2])
        if rests_on_surface(bounds, support):
            seated.add(part.id)
    error = float(abs(minimum-surface.top_z))
    if error >= 1e-5 or not seated or seated != set(holder.holds):
        raise WeldError("ERR_GEOMETRY", "工件未贴台或 holds 接触与承载面不一致，请先重新贴台")
    return error


def auto_split_yaw180_setups(project, geometries=None, kin=None, *, details=False):
    """Partition entire welds by the shoulder envelope, never infer IK/collision clearance.

    The closed project schema requires a unique owner for every weld. A non-planning
    review group keeps uncovered seams explicit and out of both enabled weld sets.
    """
    from weldstudio.robot.layout import bearing_surface, rail_geometry
    if len(project.robots) != 1 or not project.parts or not project.welds:
        raise WeldError("ERR_PROGRAM", "水平调头需要单机器人、已贴台工件及焊缝")
    robot, = project.robots
    if kin is None:
        from weldstudio.robot import load_robot
        kin = load_robot(robot, project.assets)
    if kin.model != robot or any(p.carries_robot != robot.id for p in project.positioners):
        raise WeldError("ERR_PROGRAM", "水平调头仅支持单侧固定站或承载机器人的直线导轨")
    if project.positioners:
        direction, shoulder, limits = rail_geometry(project, kin)
        if len(project.positioners) != 1 or not limits[0] <= 0 <= limits[1]:
            raise WeldError("ERR_PROGRAM", "请核对唯一承载轴及有效行程")
    else:
        base = np.reshape(robot.base_matrix, (4, 4))
        shoulder = base[:3, 3]+base[:3, :3] @ kin.reach_center_mm
        direction, limits = np.zeros(3), (0., 0.)
    surface = bearing_surface(project)
    if surface.holder_fixture is None:
        raise WeldError("ERR_GEOMETRY", "水平调头需要已安装的承载工作台")
    turn = np.diag([-1., -1., 1., 1.])
    turn[:2, 3] = 2*np.array(surface.center_xy)
    before = _poses(project)
    after = {k: tuple((turn @ np.reshape(m, (4, 4))).ravel().tolist()) for k, m in before.items()}
    errors = tuple(_yaw_contact(project, geometries, surface, poses) for poses in (before, after))
    front, back, missing, overhead = [], [], {}, []
    labels = classify_project_welds(project, geometries)
    for weld in project.welds:
        xyz = np.array([pt.xyz for pt in weld.points])
        if weld.needs_recompute or len(xyz) < 2 or not np.isfinite(xyz).all():
            raise WeldError("ERR_STALE_WELD", f"{weld.name} 需重新识缝")
        reasons = []
        overhead_weld = labels[weld.id].position_code == "PD/4F"
        for group, points in ((front, xyz), (back, xyz @ turn[:3, :3]+turn[:3, 3])):
            delta = points-shoulder
            along = delta @ direction
            gap = np.linalg.norm(delta-np.clip(along, *limits)[:, None]*direction, axis=1).max()-kin.reach_mm
            if gap <= 0:
                group.append(weld.id)
                if overhead_weld:
                    overhead.append(weld.id)
                break
            transverse = np.linalg.norm(delta-along[:, None]*direction, axis=1)
            cause = ("超出固定臂包络" if not project.positioners else
                     "横向或高度超包络" if transverse.max() > kin.reach_mm else "纵向超行程")
            reasons.append(f"S{len(reasons)+1} {cause} {gap:.1f} mm")
        else:
            missing[weld.id] = "，".join(reasons)+("，PD/4F 调头不改变仰焊" if overhead_weld else "")
    total = len(project.welds)
    summary = (f"S1 {len(front)} 条 + S2 {len(back)} 条，未覆盖 {len(missing)} 条。"
               f"几何覆盖 {len(front)/total:.1%} → {(len(front)+len(back))/total:.1%}。")
    items = [WeldSetup("YAW1", "S1 原位装夹", before, front, summary+"保留原位，按 F8 复核。"),
             WeldSetup("YAW2", "S2 水平 180° 调头装夹", after, back,
                       summary+"水平绕承载台中心 Z 轴 180° 调头（非正反翻身），须人工/行车重装夹并复核定位基准。")]
    if missing:
        items.append(WeldSetup("YAW_PENDING", "未覆盖 · 待复核", before, list(missing),
                               "两侧均超几何包络，禁止规划。请调整站位或另行分段后重新评估。"))
    analysis = YawCoverage(items, missing, errors, tuple(overhead))
    return analysis if details else items


def _pending(item):
    return item is not None and item.source == "auto" and item.id == "YAW_PENDING"


def _find(project, key):
    item = next((s for s in project.setups if s.id == key), None)
    if item is None:
        raise WeldError("ERR_REFERENCE", f"找不到装夹工步 {key}")
    return item


def _validate(project):
    return validate_setups([vars(s) for s in project.setups], project.active_setup_id,
                           {p.id for p in project.parts}, {w.id for w in project.welds})


def active_setup(project):
    if project.active_setup_id is None:
        return None
    return _find(project, project.active_setup_id)


def require_setup_scope(project):
    """Fail closed if a caller enabled a weld belonging to another clamping."""
    setup = active_setup(project)
    if _pending(setup):
        raise WeldError("ERR_PROGRAM", "未覆盖焊缝仅供复核，请调整站位后重新分配")
    if setup:
        owners = _validate(project)
        if any(w.enabled and owners[w.id] != setup.id for w in project.welds):
            raise WeldError("ERR_PROGRAM", "启用焊缝不属于当前工步，请重新切换工步")
    return setup


def _invalidate(project):
    # Keep a configured Home joint vector, never the old weld or transition segments.
    homes = {r.id: r.joint_zeros for r in project.robots}
    project.programs[:] = [replace(p, segments=p.segments[:1]) for p in project.programs
                           if p.segments and p.segments[0].phase == "home"
                           and p.home_joints != homes.get(p.robot_id)]


def _delta(before, after):
    if before == after:
        return np.eye(4)
    m = np.reshape(after, (4, 4)) @ np.linalg.inv(np.reshape(before, (4, 4)))
    m[3] = (0., 0., 0., 1.)
    check_matrix(tuple(m.flat))
    return m


def activate_setup(project, setup_id):
    """Validate and prepare all dependent poses before publishing any of them."""
    item = _find(project, setup_id)
    owners = _validate(project)
    changes = {k: _delta(m, item.part_matrices[k]) for k, m in _poses(project).items()}
    updates = []
    for w in project.welds:
        refs = w.part_ids or ((w.part_id,) if w.part_id else tuple(changes))
        if not refs:
            continue
        if not changes.keys() >= set(refs):
            raise WeldError("ERR_REFERENCE", f"{w.name} 的关联部件已丢失")
        delta = changes[refs[0]]
        if any(not np.allclose(delta, changes[k], atol=1e-7, rtol=0) for k in refs[1:]):
            raise WeldError("ERR_GEOMETRY", f"{w.name} 无唯一刚体变换，请核对工步和关联部件")
        if not np.array_equal(delta, np.eye(4)):
            moved = deepcopy(w)
            transform_weld(moved, tuple(delta.flat))
            updates.append((w, moved))
    for part in project.parts:
        part.matrix = item.part_matrices[part.id]
    for w, moved in updates:
        w.points, w.approach_dir = moved.points, moved.approach_dir
    for w in project.welds:
        w.enabled = not _pending(item) and owners[w.id] == item.id
    project.active_setup_id = item.id
    _invalidate(project)
    return item


def assign_welds_to_setup(project, weld_ids, target_setup_id):
    target = _find(project, target_setup_id)
    owners = _validate(project)
    keys = list(dict.fromkeys([weld_ids] if isinstance(weld_ids, str) else weld_ids))
    if not keys or not set(keys) <= owners.keys():
        raise WeldError("ERR_REFERENCE", "请选择当前工程中的焊缝")
    moving = {k for k in keys if owners[k] != target.id}
    for item in project.setups:
        item.weld_ids[:] = [k for k in item.weld_ids if k not in moving]
    target.weld_ids.extend(k for k in keys if k in moving)
    if project.active_setup_id:
        for w in project.welds:
            if w.id in keys:
                w.enabled = not _pending(target) and target.id == project.active_setup_id
    _invalidate(project)
    return target


def create_custom_setup(project, name, *, setup_id=None, flip_note=""):
    key = setup_id
    if key is None:
        used = {s.id.casefold() for s in project.setups}
        key = next(f"SETUP{i}" for i in range(1, len(used)+2) if f"setup{i}" not in used)
    first = not project.setups
    item = WeldSetup(key, name, _poses(project), [w.id for w in project.welds] if first else [],
                     flip_note, "manual")
    _validate(replace(project, setups=[*project.setups, item]))
    project.setups.append(item)
    if first:
        activate_setup(project, item.id)
    return item


def delete_setup(project, setup_id):
    """Keep orphaned welds on the active (or first surviving) setup."""
    old = _find(project, setup_id)
    _validate(project)
    remaining = [s for s in project.setups if s is not old]
    if not remaining:
        project.setups.clear()
        project.active_setup_id = None
        for w in project.welds:
            w.enabled = True
        _invalidate(project)
        return None
    target = next((s for s in remaining if s.id == project.active_setup_id), remaining[0])
    if project.active_setup_id != target.id:
        activate_setup(project, target.id)
    if old.weld_ids:
        assign_welds_to_setup(project, old.weld_ids, target.id)
    project.setups.remove(old)
    _invalidate(project)
    return target
