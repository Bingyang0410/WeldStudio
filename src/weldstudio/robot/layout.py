"""World-space workcell layout in mm. Reach circles are geometric guides only."""
from dataclasses import dataclass, replace
from itertools import product
from math import atan2, cos, degrees, radians, sin, sqrt
from typing import NamedTuple

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh

from weldstudio.core.models import Positioner, PositionerAxis, WeldError
from weldstudio.core.schema import check_matrix
from weldstudio.welds.creator import target_bounds, transform_parts, translate_to_surface
from .platforms import (ENV_PEDESTAL, ENV_RISERS, ENV_TABLE, _base_datum, build_stable_workcell,
                        is_platform, is_standard_support, rests_on_surface, table_dimensions, visible_bounds)
from . import platforms
from .platforms import (DEFAULT_MIN_SADDLE_GAP_MM, DUAL_PEDESTALS, DUAL_TRACKS, ENV_GANTRY,
                        GANTRY_TRACK, SADDLE_HEIGHT, _fixture, _pedestal, gantry_frame)

STD_BEARING_FIXTURES = platforms.STD_BEARING_FIXTURES
SIDES = {"front": (0., -1.), "back": (0., 1.), "left": (-1., 0.), "right": (1., 0.)}
DISCLAIMER = "几何参考环，最终可达与碰撞以 F8 整机规划为准。"


class BearingSurface(NamedTuple):
    center_xy: tuple
    top_z: float
    bounds_xy: tuple | None
    holder_fixture: object


def _supports(project):
    return {f.id: f for f in project.fixtures if is_platform(f)}


def _bounds(project, fixture):
    from weldstudio.collision.scene import _fixture_mesh
    mesh = _fixture_mesh(fixture, project.assets)
    return mesh.apply_transform(np.reshape(fixture.placement, (4, 4))).bounds


def bearing_surface(project, geometries=None):
    """Measure the installed STL including its sub-micron placement correction."""
    fixtures = _supports(project)
    holder = fixtures.get(ENV_RISERS) or fixtures.get(ENV_TABLE)
    if holder is None:
        holder = next((f for f in project.fixtures if is_standard_support(f)), None)
    if holder is None:
        return BearingSurface((0., 0.), 0., None, None)
    lo, hi = _bounds(project, holder)
    return BearingSurface(tuple(((lo+hi)[:2]/2).tolist()), float(hi[2]),
                          (tuple(lo[:2].tolist()), tuple(hi[:2].tolist())), holder)


def _contacts(project, surface, result, geometries):
    live = {p.id for p in project.parts}
    moved = set(result.part_ids)
    lo, hi = np.asarray(result.after_bounds)
    for f in project.fixtures:
        held = [uid for uid in f.holds if uid in live]
        if (is_platform(f) and f.id != ENV_PEDESTAL) or is_standard_support(f):
            held = [uid for uid in held if uid not in moved]
            if is_standard_support(f):
                support = _bounds(project, f)
                held.extend(p.id for p in project.parts if p.id in moved
                            and rests_on_surface(geometries[p.id].world_mesh(p).bounds, support))
            elif f is surface.holder_fixture and abs(lo[2]-surface.top_z) <= 1e-6:
                a, b = surface.bounds_xy
                if np.all(hi[:2] >= a) and np.all(lo[:2] <= b):
                    held.extend(result.part_ids)
        f.holds = tuple(held)
    return result


def center_on_table(project, geometries, parts=None):
    support = bearing_surface(project)
    result = translate_to_surface(project, geometries, parts, support.center_xy, support.top_z)
    return _contacts(project, support, result, geometries)


def snap_to_table(project, geometries, parts=None):
    support = bearing_surface(project)
    result = translate_to_surface(project, geometries, parts, None, support.top_z)
    return _contacts(project, support, result, geometries)


def rotate_part_90(project, geometries, part, axis, *, angle_deg=90., snap=True):
    if str(axis).lower() not in ("x", "y", "z") or not np.isfinite(angle_deg):
        raise WeldError("ERR_GEOMETRY", "请指定世界 X / Y / Z 轴和有限角度")
    support = bearing_surface(project)
    targets, lo, hi = target_bounds(project, geometries, [part])
    center = (lo+hi)/2
    rotation = Rotation.from_euler(axis.lower(), angle_deg, degrees=True).as_matrix()
    if angle_deg % 90 == 0:
        rotation = rotation.round()
    vertices = geometries[part.id].world_mesh(part).vertices
    rotated = (vertices-center) @ rotation.T + center
    a, b = rotated.min(0), rotated.max(0)
    shift = np.zeros(3)
    if snap:
        shift[:2] = center[:2]-(a+b)[:2]/2
        shift[2] = support.top_z-a[2]
    delta = np.eye(4)
    delta[:3, :3] = rotation
    delta[:3, 3] = center-rotation@center+shift
    result = transform_parts(project, targets, delta, (lo, hi), (a+shift, b+shift))
    return _contacts(project, support, result, geometries)


@dataclass(frozen=True)
class LayFlatResult:
    grounding: object
    tilt_corrected_deg: float
    yaw_corrected_deg: float
    contact_area_mm2: float
    bottom_gap_mm: float
    source: str
    before_extents_mm: tuple
    after_extents_mm: tuple

    @property
    def shift_mm(self):
        return self.grounding.shift_mm

    @property
    def before_bounds(self):
        return self.grounding.before_bounds

    @property
    def after_bounds(self):
        return self.grounding.after_bounds

    @property
    def part_ids(self):
        return self.grounding.part_ids

    @property
    def affected_weld_ids(self):
        return self.grounding.affected_weld_ids


def _rotation_align_down(normal):
    """Exact orthonormal rotation mapping unit outward normal onto world -Z."""
    u = np.asarray(normal, dtype=float)
    norm = float(np.linalg.norm(u))
    if norm < 1e-12 or not np.isfinite(u).all():
        raise WeldError("ERR_GEOMETRY", "底面法向无效，无法放平")
    u /= norm
    target = np.array([0., 0., -1.])
    dot = float(np.clip(u @ target, -1., 1.))
    tilt_deg = float(degrees(np.arccos(dot)))
    if dot >= 1.-1e-12:
        return np.eye(3), 0.
    if dot <= -1.+1e-12:
        return np.diag([1., -1., -1.]), 180.
    axis = np.cross(u, target)
    axis /= np.linalg.norm(axis)
    rot = Rotation.from_rotvec(np.arccos(dot)*axis).as_matrix()
    return rot, tilt_deg


def _cluster_planes(items, *, angle_tol_deg=.35, offset_tol_mm=.5):
    """Merge coplanar oriented faces (normal, offset, area)."""
    cos_tol = cos(radians(angle_tol_deg))
    clusters = []
    for normal, offset, area in sorted(items, key=lambda x: x[2], reverse=True):
        if area <= 1e-6:
            continue
        merged = False
        for c in clusters:
            if c["normal"] @ normal >= cos_tol and abs(c["offset"]-offset) <= offset_tol_mm:
                total = c["area"]+area
                avg_n = c["normal"]*c["area"]+normal*area
                c["normal"] = avg_n/max(np.linalg.norm(avg_n), 1e-12)
                c["offset"] = (c["offset"]*c["area"]+offset*area)/total
                c["area"] = total
                merged = True
                break
        if not merged:
            clusters.append(dict(normal=normal.copy(), offset=float(offset), area=float(area)))
    clusters.sort(key=lambda c: c["area"], reverse=True)
    return clusters


def _find_bottom_plane(targets, geometries, vertices):
    """Find the largest exterior flat support plane (prefers B-Rep, falls back to convex hull)."""
    brep_items = []
    for part in targets:
        geo = geometries[part.id]
        pose = np.reshape(part.matrix, (4, 4))
        rot, trans = pose[:3, :3], pose[:3, 3]
        for face in geo.faces.values():
            if face.normal is None or not len(face.triangles):
                continue
            n = rot @ np.asarray(face.normal, dtype=float)
            n /= max(np.linalg.norm(n), 1e-12)
            tris = face.triangles @ rot.T + trans
            area = float(.5*np.linalg.norm(np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0]), axis=1).sum())
            if area <= 1e-4:
                continue
            offset = float(np.mean(tris[:, 0] @ n))
            brep_items.append((n, offset, area))

    brep_clusters = _cluster_planes(brep_items)
    max_brep = brep_clusters[0]["area"] if brep_clusters else 0.
    ext_brep = []
    for c in brep_clusters:
        protrusion = float(np.max(vertices @ c["normal"])-c["offset"])
        if protrusion <= .5:
            ext_brep.append(c)

    if ext_brep and ext_brep[0]["area"] >= .15*max_brep:
        top_area = ext_brep[0]["area"]
        # Among near-equal-area exterior support faces (e.g. symmetric plate), prefer minimal rotation.
        tied = [c for c in ext_brep if c["area"] >= .98*top_area]
        chosen = max(tied, key=lambda c: -c["normal"][2])
        return chosen["normal"], chosen["area"], "brep_exterior"

    if brep_clusters:
        # Double-sided stiffened panel or slight back overhang: level the dominant base plate,
        # placing the shallower-protrusion side downward (minimal rotation on near-ties).
        dom = brep_clusters[0]
        n = dom["normal"]
        proj = vertices @ n
        d = dom["offset"]
        pos_protrusion = float(np.max(proj)-d)
        neg_protrusion = float(d-np.min(proj))
        if abs(pos_protrusion-neg_protrusion) <= 2.:
            normal = n if -n[2] >= n[2] else -n
        else:
            normal = n if pos_protrusion < neg_protrusion else -n
        return normal, dom["area"], "brep_dominant"

    # Mesh-only STL without B-Rep planes: use largest coplanar convex-hull facet.
    hull = trimesh.convex.convex_hull(vertices)
    hull_tris = hull.triangles
    hull_areas = hull.area_faces
    hull_normals = hull.face_normals
    hull_items = [
        (hull_normals[i], float(hull_tris[i, 0] @ hull_normals[i]), float(hull_areas[i]))
        for i in range(len(hull_areas))
    ]
    hull_clusters = _cluster_planes(hull_items, angle_tol_deg=.5, offset_tol_mm=1.0)
    if not hull_clusters:
        raise WeldError("ERR_GEOMETRY", "未找到可用于放平的支撑平面")
    top_hull = hull_clusters[0]["area"]
    tied = [c for c in hull_clusters if c["area"] >= .98*top_hull]
    chosen = max(tied, key=lambda c: -c["normal"][2])
    return chosen["normal"], chosen["area"], "convex_hull"


def _yaw_align_long_x(xy_pts):
    """Rotating calipers on 2D convex hull: align minimum-area box longest edge to +X."""
    if len(xy_pts) < 3:
        return 0.
    try:
        hull = ConvexHull(xy_pts)
    except Exception:
        return 0.
    poly = xy_pts[hull.vertices]
    edges = np.roll(poly, -1, axis=0)-poly
    best = None
    for dx, dy in edges:
        if dx*dx+dy*dy < 1e-12:
            continue
        ang = -atan2(float(dy), float(dx))
        c, s = cos(ang), sin(ang)
        rot = np.array([[c, -s], [s, c]])
        proj = poly @ rot.T
        sx, sy = np.ptp(proj, axis=0)
        if sy > sx+1e-6:
            ang += np.pi/2
            sx, sy = sy, sx
        # Normalize to (-pi/2, pi/2] to avoid gratuitous 180-deg spins.
        ang = ((ang+np.pi/2) % np.pi)-np.pi/2
        if ang <= -np.pi/2+1e-12:
            ang += np.pi
        area = float(sx*sy)
        # Prefer minimum area; break near-ties by smallest rotation angle.
        if best is None or (area < best[0]*.999 or (abs(area-best[0]) <= best[0]*.001 and abs(ang) < best[1])):
            best = (area, abs(ang), ang)
    if best is None:
        return 0.
    yaw_rad = best[2]
    if abs(degrees(yaw_rad)) < 1e-3:
        return 0.
    return yaw_rad


def _apply_plane_alignment(project, geometries, targets, normal, *, support, center=True,
                           align_long_edge_x=True, contact_area=0., source="face",
                           face_ref_point=None):
    _, lo, hi = target_bounds(project, geometries, targets)
    before_ext = tuple((hi-lo).tolist())
    verts = np.vstack([geometries[p.id].world_mesh(p).vertices for p in targets])
    pivot = (lo+hi)/2
    r_tilt, tilt_deg = _rotation_align_down(normal)
    leveled = (verts-pivot) @ r_tilt.T + pivot
    yaw_rad = _yaw_align_long_x(leveled[:, :2]) if align_long_edge_x else 0.
    r_yaw = Rotation.from_euler("z", yaw_rad).as_matrix() if yaw_rad else np.eye(3)
    rotation = r_yaw @ r_tilt
    rotated = (verts-pivot) @ rotation.T + pivot
    a, b = rotated.min(0), rotated.max(0)
    shift = np.zeros(3)
    if center:
        shift[:2] = np.asarray(support.center_xy)-(a[:2]+b[:2])/2
    else:
        shift[:2] = pivot[:2]-(a[:2]+b[:2])/2
    shift[2] = support.top_z-a[2]
    delta = np.eye(4)
    delta[:3, :3] = rotation
    delta[:3, 3] = pivot-rotation@pivot+shift
    grounding = transform_parts(project, targets, delta, (lo, hi), (a+shift, b+shift))
    _contacts(project, support, grounding, geometries)
    if face_ref_point is not None:
        p_after = rotation @ (np.asarray(face_ref_point, float)-pivot) + pivot + shift
        bottom_gap = float(max(0., p_after[2]-support.top_z))
    else:
        bottom_gap = 0.
    after_ext = tuple(((b+shift)-(a+shift)).tolist())
    return LayFlatResult(
        grounding=grounding,
        tilt_corrected_deg=float(tilt_deg),
        yaw_corrected_deg=float(abs(degrees(yaw_rad))),
        contact_area_mm2=float(contact_area),
        bottom_gap_mm=bottom_gap,
        source=source,
        before_extents_mm=before_ext,
        after_extents_mm=after_ext,
    )


def auto_lay_flat_on_table(project, geometries, parts=None, *, center=True, align_long_edge_x=True):
    """Eliminate arbitrary 3D CAD tilt & in-plane skew so the part sits flush on the table."""
    support = bearing_surface(project)
    targets, _, _ = target_bounds(project, geometries, parts)
    verts = np.vstack([geometries[p.id].world_mesh(p).vertices for p in targets])
    normal, area, source = _find_bottom_plane(targets, geometries, verts)
    return _apply_plane_alignment(
        project, geometries, targets, normal, support=support,
        center=center, align_long_edge_x=align_long_edge_x,
        contact_area=area, source=source,
    )


def align_face_to_table(project, geometries, part, face_id, *, parts=None, center=True,
                        align_long_edge_x=True):
    """Rotate targets so the user-selected planar face sits flat facing down on the table."""
    if part.id not in geometries:
        raise WeldError("ERR_REFERENCE", f"{part.name} 缺少几何数据")
    geo = geometries[part.id]
    pose = np.reshape(part.matrix, (4, 4))
    rot, trans = pose[:3, :3], pose[:3, 3]
    if geo.faces:
        face = geo.faces.get(face_id)
        if face is None:
            raise WeldError("ERR_REFERENCE", f"未找到面 F{face_id}")
        if face.normal is None or not len(face.triangles):
            raise WeldError("ERR_GEOMETRY", f"面 F{face_id} 不是平面（{face.kind}），请选择平面作为贴台底面")
        n_world = rot @ np.asarray(face.normal, dtype=float)
        tris = face.triangles @ rot.T + trans
        area = float(.5*np.linalg.norm(np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0]), axis=1).sum())
        ref_pt = tris[0, 0]
    else:
        idx = int(face_id)-1
        if not 0 <= idx < len(geo.mesh.face_normals):
            raise WeldError("ERR_REFERENCE", f"未找到网格面 F{face_id}")
        n_world = rot @ np.asarray(geo.mesh.face_normals[idx], dtype=float)
        tris = geo.mesh.triangles[idx] @ rot.T + trans
        area = float(.5*np.linalg.norm(np.cross(tris[1]-tris[0], tris[2]-tris[0])))
        ref_pt = tris[0]
    support = bearing_surface(project)
    targets = [part] if parts is None else list(parts)
    targets, _, _ = target_bounds(project, geometries, targets)
    return _apply_plane_alignment(
        project, geometries, targets, n_world, support=support,
        center=center, align_long_edge_x=align_long_edge_x,
        contact_area=area, source=f"face:F{face_id}", face_ref_point=ref_pt,
    )


@dataclass(frozen=True)
class ReachEnvelope:
    shoulder_world_mm: tuple
    dz_mm: float
    max_radius_mm: float
    dead_radius_mm: float
    sweet_inner_mm: float
    sweet_outer_mm: float


def compute_reach_envelope(kin, plane_z, *, base_matrix=None):
    base = np.asarray(kin.model.base_matrix if base_matrix is None else base_matrix, dtype=float)
    check_matrix(tuple(base.flat))
    shoulder = base.reshape(4, 4) @ np.r_[kin.reach_center_mm, 1.]
    dz = float(plane_z-shoulder[2])
    if not np.isfinite(dz) or not 0 < kin.reach_mm < float("inf"):
        raise WeldError("ERR_GEOMETRY", "承载面高度或臂展无效")
    radius = sqrt(max(0., kin.reach_mm**2-dz**2))
    return ReachEnvelope(tuple(shoulder[:3].tolist()), dz, radius, .18*radius, .32*radius, .82*radius)


def assess_table_and_parts_reach(project, geometries, kin):
    support = bearing_surface(project)
    table = _supports(project).get(ENV_TABLE)
    bounds = _bounds(project, table)[:, :2] if table else None
    env = compute_reach_envelope(kin, support.top_z)
    parts = {}
    notes = []
    for p in project.parts:
        if not p.visible:
            continue
        mesh = geometries[p.id].world_mesh(p)
        lo, hi = mesh.bounds[:, :2]
        within = bool(bounds is not None and np.all(lo >= bounds[0]-1e-6) and np.all(hi <= bounds[1]+1e-6))
        center = mesh.center_mass if mesh.is_volume else mesh.centroid
        corners = list(product(*zip(lo, hi)))
        radii = np.linalg.norm(np.array([center[:2], *corners])-env.shoulder_world_mm[:2], axis=1)
        reach = (env.max_radius_mm > 0) & (env.dead_radius_mm <= radii) & (radii <= env.max_radius_mm)
        sweet = (env.max_radius_mm > 0) & (env.sweet_inner_mm <= radii) & (radii <= env.sweet_outer_mm)
        parts[p.id] = dict(on_table=within, center_in_reach=bool(reach[0]), corners_in_reach=reach[1:].tolist(),
                           center_in_sweet=bool(sweet[0]), corners_in_sweet=sweet[1:].tolist())
        notes.append(f"{p.name} · {'台面内' if within else '超出台面'} · 质心"
                     f"{'在推荐环内' if sweet[0] else '在可达环内' if reach[0] else '在参考环外'} · "
                     f"四角可达 {reach[1:].sum()}/4，推荐 {sweet[1:].sum()}/4")
    return dict(envelope=env, parts=parts, status="\n".join(notes) or "空工作站 · 等待导入工件",
                disclaimer=DISCLAIMER)


def _outward(side):
    if side not in SIDES:
        raise WeldError("ERR_REFERENCE", "未知安装方位")
    return np.array(SIDES[side])


def _mount_radius(kin):
    meshes = kin.collision_meshes.get(kin.links[0], ())
    if not meshes:
        return 195.
    vertices = np.vstack([m.vertices for m in meshes])
    rim = vertices[vertices[:, 2] <= vertices[:, 2].min()+1.]
    return max(155., float(np.ceil(np.max(np.linalg.norm(rim[:, :2], axis=1))+12))+35.)


def recommend_robot_placement(kin, table_dims_mm, bearing_z=0., side="front"):
    """Clearance is the perpendicular distance from base center to the table edge."""
    half = abs(_outward(side)) @ np.asarray(table_dims_mm[:2])/2
    reach = kin.reach_mm
    # Short arms need more height to clear the wrist at the far edge.
    lift = .30*reach if reach < 1000 else max(0., kin.reach_center_mm[2]-.16*reach)
    height = round(lift/10)*10.
    distance = round(reach*(.635 if reach < 1000 else .50)/5)*5.
    gap = max(_mount_radius(kin)+20., distance-half)
    return dict(clearance_mm=float(gap), base_z_mm=height, world_z_mm=bearing_z+height)


def place_robot_relative_to_table(project, geometries, kin, *, side="front", clearance_mm=None,
                                  lateral_offset_mm=0., base_z_mm=None, auto_base_z=True,
                                  table_preset="table_compact", custom_table_mm=None, add_risers=False,
                                  anchor=None):
    """Build at the bearing origin, or reuse the current work surface when present."""
    if len(project.robots) != 1 or kin.model.id != project.robots[0].id:
        raise WeldError("ERR_REFERENCE", "请先选择当前工作站机械臂")
    if anchor is None:
        surface = bearing_surface(project)
        anchor = (*surface.center_xy, surface.top_z)
    axis = _outward(side)
    extent = np.zeros(3)
    if project.parts:
        lo, hi = visible_bounds(project.parts, geometries)
        extent = hi-lo
    dims = table_dimensions(table_preset, extent, custom_table_mm)
    suggestion = recommend_robot_placement(kin, dims, anchor[2], side)
    gap = suggestion["clearance_mm"] if clearance_mm is None else float(clearance_mm)
    dz = suggestion["base_z_mm"] if auto_base_z or base_z_mm is None else float(base_z_mm)
    lateral = float(lateral_offset_mm)
    if not np.isfinite([gap, dz, lateral, *anchor]).all() or gap <= 0:
        raise WeldError("ERR_GEOMETRY", "安装距离必须为正，偏置和标高必须有限")
    offset = axis*(abs(axis) @ dims[:2]/2 + gap) + abs(axis[::-1])*lateral
    x, y = -offset/np.linalg.norm(offset)
    base = np.eye(4)
    base[:2, :2] = ((x, -y), (y, x))
    base[:2, 3] = anchor[:2]+offset
    base[2, 3] = anchor[2]+dz
    matrix = tuple(base.ravel().tolist())
    check_matrix(matrix)
    # Stage mesh generation and clearance checks before changing any live pose.
    model = replace(project.robots[0], base_matrix=matrix)
    draft = replace(project, robots=[model, *project.robots[1:]], fixtures=list(project.fixtures),
                    positioners=[p for p in project.positioners if p.id != GANTRY_TRACK or p.carries_robot != model.id],
                    assets=project.assets.copy())
    bottom, flange = _base_datum(draft, kin, model)
    if gap <= flange/2+35:
        raise WeldError("ERR_GEOMETRY", f"基座中心距台缘须大于 {flange/2+35:g} mm，以免底座碰台")
    if bottom[2] < anchor[2]-60*add_risers-dims[2]+60:
        raise WeldError("ERR_GEOMETRY", "基座过低，底座至少需要 60 mm 高度，请提高基座或台高")
    result = build_stable_workcell(draft, geometries, kin=replace(kin, model=model), table_preset=table_preset, anchor=anchor,
                                   custom_table_mm=custom_table_mm, add_risers=add_risers)
    assessment = assess_table_and_parts_reach(draft, geometries, replace(kin, model=model))
    project.robots[0].base_matrix = kin.model.base_matrix = matrix
    project.fixtures[:], project.assets, project.positioners[:] = draft.fixtures, draft.assets, draft.positioners
    result.update(base_matrix=matrix, side=side, clearance_mm=gap, lateral_offset_mm=lateral,
                  base_z_mm=dz, bearing_z=anchor[2], assessment=assessment)
    return result


def recompute_recommended_station(project, geometries, kin, *, side=None):
    fixtures = _supports(project)
    table = fixtures.get(ENV_TABLE)
    preset, custom = "table_adaptive", None
    if table:
        preset = table.envelope["path"].split("/env_")[-1][:-4]
        custom = tuple(np.diff(_bounds(project, table), axis=0)[0])
    surface = bearing_surface(project)
    if ENV_GANTRY in fixtures:
        return place_gantry_inverted_workcell(project, geometries, kin, table_preset=preset,
                                              custom_table_mm=custom, add_risers=ENV_RISERS in fixtures,
                                              anchor=(*surface.center_xy, surface.top_z))
    targets = [pt.xyz for w in project.welds if not w.needs_recompute for pt in w.points]
    if targets:
        center = np.mean(targets, axis=0)[:2]
    elif project.parts:
        center = np.mean(visible_bounds(project.parts, geometries), axis=0)[:2]
    else:
        center = np.asarray(surface.center_xy)
    delta = center-surface.center_xy
    if side is None:
        side = max(SIDES, key=lambda s: _outward(s) @ delta)
    lateral = abs(_outward(side)[::-1]) @ delta
    return place_robot_relative_to_table(project, geometries, kin, side=side, lateral_offset_mm=lateral,
                                         table_preset=preset, custom_table_mm=custom, add_risers=ENV_RISERS in fixtures)


def _track(project, kin):
    return next((p for p in project.positioners if p.carries_robot == kin.model.id
                 and p.kind == "linear_track"), None)


def rail_geometry(project, kin):
    """World direction, home shoulder, lower/upper displacements of the physical slide."""
    track = _track(project, kin)
    if not track or len(track.axes) != 1 or track.axes[0].kind != "prismatic":
        raise WeldError("ERR_REFERENCE", "需要单轴直线承载导轨")
    axis = track.axes[0]
    frame = np.reshape(track.placement, (4, 4)) @ np.reshape(axis.axis_matrix, (4, 4))
    if track.parent:
        parent = next(r for r in project.robots if r.id == track.parent)
        frame = np.reshape(parent.base_matrix, (4, 4)) @ frame
    base = np.reshape(kin.model.base_matrix, (4, 4))
    shoulder = base[:3, 3]+base[:3, :3] @ kin.reach_center_mm
    return frame[:3, 2], shoulder, np.asarray(axis.operating_limit)-axis.home


def compute_gantry_stationing(project, welds, kin, *, offset_mm=0.):
    """One clamped station per enabled seam. Minimize the farthest projected endpoint."""
    track = _track(project, kin)
    direction, shoulder, limits = rail_geometry(project, kin)
    targets = []
    for weld in welds:
        if not weld.enabled:
            continue
        projection = (np.array([p.xyz for p in weld.points])-shoulder) @ direction
        center = .5*(projection.min()+projection.max())
        value = float(np.clip(center+offset_mm, *limits)+track.axes[0].home)
        targets.append({track.id: (value,)})
    return targets


TRACKING_STEP_MM = 5.
TRACKING_SPEED_MM_S = 500.


def carrier_tracking(project, kin, poses):
    """Return the absolute slide samples or None for a comfortable fixed station.

    Keep at most 5% of the longitudinal motion on the arm to avoid repeatedly
    solving an identical local pose. For very long seams bound the residual
    excursion to 5% of reach. Clipping is non-expansive, including at corners.
    """
    track = _track(project, kin)
    if track is None:
        return None
    direction, shoulder, _ = rail_geometry(project, kin)
    axis = track.axes[0]
    lo, hi = axis.operating_limit
    if not lo <= axis.home <= hi:
        raise WeldError("ERR_PROGRAM", "地轨 Home 不在有效行程内")
    delta = np.array([m[:3, 3] for _, m in poses])-shoulder
    x = delta @ direction
    span = float(np.ptp(x))
    center = .5*(x.max()+x.min())
    fixed = np.clip(axis.home+center, lo, hi)-axis.home
    # The reach sphere ends at the flange. A long torch can place the TCP
    # outside that sphere even with comfortable joint margins.
    offset = np.linalg.inv(np.reshape(project.cell.tcp_matrix, (4, 4)))[:3, 3]
    flange = delta + np.array([m[:3, :3] @ offset for _, m in poses])
    far = np.linalg.norm(flange-fixed*direction, axis=1).max()
    if span <= min(800., .65*kin.reach_mm) and (span < 1e-6 or far <= .9*kin.reach_mm):
        return None
    gain = 1.-min(.05, .1*kin.reach_mm/span)
    values = np.clip(axis.home+center+gain*(x-center), lo, hi)
    if np.ptp(values) <= 1e-8:
        return None
    return values.tolist()


def assess_gantry_reach(project, geometries, kin):
    direction, shoulder, limits = rail_geometry(project, kin)
    surface = bearing_surface(project)
    envelope = compute_reach_envelope(kin, surface.top_z)

    def covered(points):
        delta = np.asarray(points)-shoulder
        along = np.clip(delta @ direction, *limits)
        return np.linalg.norm(delta-along[:, None]*direction, axis=1) <= kin.reach_mm

    parts, seams = {}, {}
    for part in project.parts:
        if part.visible:
            mesh = geometries[part.id].world_mesh(part)
            parts[part.id] = float(covered(mesh.vertices).mean())
    for weld in project.welds:
        if weld.enabled:
            seams[weld.id] = float(covered([q.xyz for q in weld.points]).mean())
    n = sum(v == 1. for v in seams.values())
    m = sum(v == 1. for v in parts.values())
    return dict(envelope=envelope, parts=parts, welds=seams, direction=tuple(direction.tolist()),
                travel_mm=tuple(limits.tolist()), covered_welds=n,
                coverage_pct=100*n/len(seams) if seams else None,
                status=f"倒挂扫掠覆盖 · 工件 {m}/{len(parts)}，焊缝 {n}/{len(seams)}", disclaimer=DISCLAIMER)


def _inverted_base(project, kin, placement):
    """Seat the actual base mesh against the underside of the carriage."""
    base = np.eye(4)
    base[:3, :3] = placement[:3, :3] @ np.diag([1., -1., -1.])
    model = replace(kin.model, base_matrix=tuple(base.ravel()))
    top, _ = _base_datum(project, kin, model)
    base[:3, 3] = placement[:3, 3]-top
    return tuple(base.ravel().tolist())


def remount_on_gantry(project, kin):
    """Keep an existing built-in slide when replacing the arm from the library."""
    track = _track(project, kin)
    if track and track.id == GANTRY_TRACK and ENV_GANTRY in _supports(project):
        kin.model.base_matrix = _inverted_base(project, kin, np.reshape(track.placement, (4, 4)))


# The local prismatic Z axis points along the beam's X direction.
RAIL_AXIS = (0., 0., 1., 0., 0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 0., 1.)


def _gantry_height(kin, part_height):
    reach = kin.reach_mm
    lift = max(.95*reach+kin.reach_center_mm[2], part_height+.72*reach) if reach < 1000 else max(
        .87*reach, part_height+.595*reach)
    return float(np.ceil((lift+SADDLE_HEIGHT)/10)*10)


def place_gantry_inverted_workcell(project, geometries, kin, *, table_preset="table_adaptive",
                                   custom_table_mm=None, add_risers=False, gantry_stroke_mm=None,
                                   gantry_height_mm=None, gantry_lateral_mm=0., anchor=None):
    """Build a floor-anchored bridge. Height is bearing-to-runner clearance (mm)."""
    if kin is None or len(project.robots) != 1 or kin.model.id != project.robots[0].id:
        raise WeldError("ERR_REFERENCE", "请先装配工作站机械臂")
    lo, hi = visible_bounds(project.parts, geometries) if project.parts else (np.zeros(3), np.zeros(3))
    if anchor is None:
        anchor = (*((lo+hi)[:2]/2), lo[2])
    extent = hi-lo
    dims = table_dimensions(table_preset, extent, custom_table_mm)
    along_y = dims[1] > dims[0]
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]) if along_y else np.eye(3)
    lateral = float(gantry_lateral_mm)
    reach = kin.reach_mm
    stroke = max(1200., max(dims[:2])) if gantry_stroke_mm is None else float(gantry_stroke_mm)
    height = _gantry_height(kin, extent[2]) if gantry_height_mm is None else float(gantry_height_mm)
    if not np.isfinite([stroke, height, lateral, *anchor]).all() or stroke <= 0 or height <= SADDLE_HEIGHT+extent[2]:
        raise WeldError("ERR_GEOMETRY", "导轨行程必须为正，横梁下方须留出工件与滑鞍净空")
    if any(p.carries_robot == kin.model.id and p.id != GANTRY_TRACK for p in project.positioners):
        raise WeldError("ERR_REFERENCE", "当前机器人已有其他承载外轴，不能自动替换")
    others = [p for p in project.positioners if p.carries_robot != kin.model.id]
    if any(p.id == GANTRY_TRACK for p in others):
        raise WeldError("ERR_REFERENCE", "龙门导轨 ID 已被占用")
    datum = np.asarray(anchor)+rotation @ [0., lateral, height-SADDLE_HEIGHT]
    placement = np.eye(4)
    placement[:3, :3], placement[:3, 3] = rotation, datum
    model = replace(kin.model, base_matrix=_inverted_base(project, kin, placement))
    draft = replace(project, robots=[model, *project.robots[1:]], fixtures=list(project.fixtures),
                    positioners=others, assets=project.assets.copy())
    result = build_stable_workcell(draft, geometries, kin=kin, table_preset=table_preset,
                                   custom_table_mm=custom_table_mm, anchor=anchor,
                                   add_pedestal=False, add_risers=add_risers)
    # Prismatic axes translate along their local +Z. Rotate this onto the beam.
    axis = PositionerAxis("prismatic", RAIL_AXIS, (-stroke/2, stroke/2))
    previous = _track(project, kin)
    if previous and previous.axes[0].soft_limit is not None:
        # Rebuilding a support (including during healing) must never widen
        # operating limits that were configured for a physical workcell.
        lower, upper = previous.axes[0].soft_limit
        if not lower <= axis.home <= upper:
            raise WeldError("ERR_REFERENCE", "原导轨软限位不含新安装零点")
        axis.soft_limit = (max(lower, axis.limit[0]), min(upper, axis.limit[1]))
    track = Positioner("linear_track", tuple(placement.ravel().tolist()), axes=[axis], id=GANTRY_TRACK,
                       name="龙门直线滑鞍", carries_robot=model.id)
    draft.positioners.append(track)
    half_span = max(max(dims[:2])/2+480, stroke/2+max(850., .78*reach))
    floor = result["floor_z"]
    frame = gantry_frame(half_span, anchor[2]+height-floor, stroke)
    fixture, data = _fixture(ENV_GANTRY, "gantry_frame", frame, (*datum[:2], floor))
    pose = np.reshape(fixture.placement, (4, 4)).copy()
    pose[:3, :3] = rotation
    fixture.placement = tuple(pose.ravel().tolist())
    path = fixture.envelope["path"]
    if any(f.envelope.get("path") == path for f in draft.fixtures):
        raise WeldError("ERR_ASSET_PATH", "龙门资产路径已被占用")
    draft.assets[path] = data
    draft.fixtures.append(fixture)
    assessment = assess_gantry_reach(draft, geometries, replace(kin, model=model))
    project.robots[0].base_matrix = kin.model.base_matrix = model.base_matrix
    project.fixtures[:], project.assets, project.positioners[:] = draft.fixtures, draft.assets, draft.positioners
    result.update(layout_mode="gantry_inverted", gantry=fixture, track=track, half_span_mm=half_span,
                  gantry_stroke_mm=stroke, gantry_height_mm=float(height), gantry_lateral_mm=lateral,
                  base_matrix=model.base_matrix, bearing_z=anchor[2], assessment=assessment)
    return result


def _dual_draft(project, kins):
    arms = list(kins.values() if isinstance(kins, dict) else kins)
    ids = [r.id for r in project.robots]
    if len(set(ids)) != 2 or len(ids) != 2 or [k.model.id for k in arms] != ids:
        raise WeldError("ERR_REFERENCE", "双臂构型需要两台独立机器人及顺序一致的运动链")
    tracks = []
    for pos in project.positioners:
        if pos.id in (GANTRY_TRACK, *DUAL_TRACKS) and pos.carries_robot in ids and pos.kind == "linear_track":
            continue
        if pos.carries_robot or pos.id in (GANTRY_TRACK, *DUAL_TRACKS):
            raise WeldError("ERR_REFERENCE", "自定义承载轴与双臂预设冲突")
        tracks.append(pos)
    draft = replace(project, robots=[replace(r) for r in project.robots], fixtures=list(project.fixtures),
                    positioners=tracks, assets=project.assets.copy())
    return draft, arms, [replace(k, model=r) for k, r in zip(arms, draft.robots)]


def _install_fixture(draft, fixture, data):
    path = fixture.envelope["path"]
    if any(f.envelope.get("path") == path for f in draft.fixtures):
        raise WeldError("ERR_ASSET_PATH", "自定义夹具引用了同名平台资产")
    draft.assets[path] = data
    draft.fixtures.append(fixture)
    return fixture


def _publish_dual(project, draft, arms, result, assessments):
    envelopes = tuple(a["envelope"] for a in assessments)
    # Distance between the two projected shoulder paths (points for floor arms).
    paths = []
    for env, a in zip(envelopes, assessments):
        start = np.asarray(env.shoulder_world_mm[:2])
        axis = np.asarray(a.get("direction", (0., 0.))[:2])
        paths.append(start+np.array(a.get("travel_mm", (0., 0.)))[:, None]*axis)
    # Parallel segments. The closest pair contains at least one endpoint.
    def nearest(point, segment):
        d = segment[1]-segment[0]
        u = np.clip((point-segment[0]) @ d / max(d @ d, 1e-12), 0., 1.)
        return np.linalg.norm(point-segment[0]-u*d)

    distance = min(nearest(pt, paths[1-i]) for i in (0, 1) for pt in paths[i])
    width = max(0., min(2*min(e.max_radius_mm for e in envelopes),
                         sum(e.max_radius_mm for e in envelopes)-distance))
    shared = set.intersection(*({uid for uid, value in a["welds"].items() if value == 1.} for a in assessments))
    result.update(assessments=tuple(assessments), envelopes=envelopes,
                  base_matrices=tuple(r.base_matrix for r in draft.robots),
                  overlap=dict(intersects=bool(width > 0.), width_mm=float(width), shared_weld_ids=tuple(sorted(shared))))
    for robot, arm, new in zip(project.robots, arms, draft.robots):
        robot.base_matrix = arm.model.base_matrix = new.base_matrix
    project.fixtures[:], project.assets, project.positioners[:] = draft.fixtures, draft.assets, draft.positioners
    return result


def place_dual_floor_workcell(project, geometries, kins, *, opposed_axis="front_back",
                              table_preset="table_standard", custom_table_mm=None, add_risers=False,
                              clearance_mm=None, lateral_offset_mm=0., base_z_mm=None, auto_base_z=True,
                              anchor=None):
    """Two opposed bases facing the bearing centre, sharing one table and floor."""
    sides = {"front_back": ("front", "back"), "left_right": ("left", "right")}.get(opposed_axis)
    if sides is None:
        raise WeldError("ERR_GEOMETRY", "请选择前后或左右对置")
    draft, arms, chains = _dual_draft(project, kins)
    if anchor is None:
        support = bearing_surface(project)
        anchor = (*support.center_xy, support.top_z)
    result = build_stable_workcell(draft, geometries, table_preset=table_preset, custom_table_mm=custom_table_mm,
                                   add_pedestal=False, add_risers=add_risers, anchor=anchor)
    dims = result["table_dims_mm"]
    recommendations = [recommend_robot_placement(k, dims, anchor[2], side) for k, side in zip(chains, sides)]
    if clearance_mm is None:
        # Keep both complete Home envelopes on their own side of the centre plane.
        from .kinematics import link_transforms
        from weldstudio.collision.torch import envelopes
        tools = envelopes(project.cell)
        gap = max(r["clearance_mm"] for r in recommendations)
        for k, side in zip(chains, sides):
            frames = link_transforms(k, k.model.joint_zeros or (0.,)*k.dof)
            tcp = frames["tool_flange"] @ np.reshape(project.cell.tcp_matrix, (4, 4))
            bodies = [(m, frames[name]) for name in k.links for m in k.collision_meshes[name]]
            bodies.extend((mesh, tcp) for mesh in tools.values())
            tip = max((mesh.vertices @ pose[0, :3]).max()+pose[0, 3] for mesh, pose in bodies)
            gap = max(gap, float(np.ceil(tip+75-abs(_outward(side)) @ dims[:2]/2)))
    else:
        gap = float(clearance_mm)
    lateral = float(lateral_offset_mm)
    if gap <= 0 or not np.isfinite([gap, lateral, *anchor]).all():
        raise WeldError("ERR_GEOMETRY", "台缘距离必须为正，偏置与坐标必须有限")
    supports, assessments = [], []
    for i, (k, side, rec) in enumerate(zip(chains, sides, recommendations)):
        axis = _outward(side)
        delta = axis*(abs(axis) @ dims[:2]/2+gap)+abs(axis[::-1])*lateral
        x, y = -delta/np.linalg.norm(delta)
        base = np.eye(4)
        base[:2, :2] = ((x, -y), (y, x))
        base[:2, 3] = anchor[:2]+delta
        base[2, 3] = anchor[2]+(rec["base_z_mm"] if auto_base_z or base_z_mm is None else float(base_z_mm))
        k.model.base_matrix = tuple(base.ravel().tolist())
        check_matrix(k.model.base_matrix)
        bottom, flange = _base_datum(draft, k)
        height = float(bottom[2]-result["floor_z"])
        if gap <= flange/2+35 or height < 60:
            raise WeldError("ERR_GEOMETRY", f"Arm-{i+1} 底座净空不足，请提高标高或增大台缘距离")
        fixture, data = _fixture(DUAL_PEDESTALS[i], "robot_pedestal", _pedestal(height, flange), bottom)
        fixture.name = f"Arm-{i+1} · 落地立柱底座"
        _install_fixture(draft, fixture, data)
        supports.append(dict(fixture=fixture, height_mm=height, foot_width_mm=flange+70,
                             robot_bottom_z=float(bottom[2]), floor_z=result["floor_z"]))
        info = assess_table_and_parts_reach(draft, geometries, k)
        shoulder = info["envelope"].shoulder_world_mm
        info["welds"] = {w.id: float(np.mean(np.linalg.norm(np.array([q.xyz for q in w.points])-shoulder,
                                                            axis=1) <= k.reach_mm))
                          for w in draft.welds if w.enabled}
        info["covered_welds"] = sum(v == 1. for v in info["welds"].values())
        assessments.append(info)
    result.update(layout_mode="dual_floor_opposed", opposed_axis=opposed_axis, sides=sides, clearance_mm=gap,
                  lateral_offset_mm=lateral, bearing_z=anchor[2], pedestals=tuple(supports),
                  pedestal_fixtures=tuple(s["fixture"] for s in supports),
                  base_z_mm=draft.robots[0].base_matrix[11]-anchor[2])
    return _publish_dual(project, draft, arms, result, assessments)


def minimum_saddle_pitch(kins):
    """100 mm clearance beyond the longitudinal extent of each saddle/base pair."""
    radii = [max([325., *(float(np.abs(m.vertices[:, 0]).max()) for m in k.collision_meshes[k.links[0]])])
             for k in kins]
    return max(DEFAULT_MIN_SADDLE_GAP_MM, float(np.ceil(sum(radii)+100.)))


def place_dual_gantry_workcell(project, geometries, kins, *, table_preset="table_adaptive",
                               custom_table_mm=None, add_risers=False, gantry_stroke_mm=None,
                               gantry_height_mm=None, gantry_lateral_mm=0., min_saddle_gap_mm=None, anchor=None):
    """Absolute rail coordinates in mm. Both carriages have the same zero and limits."""
    draft, arms, chains = _dual_draft(project, kins)
    lo, hi = visible_bounds(project.parts, geometries) if project.parts else (np.zeros(3), np.zeros(3))
    if anchor is None:
        anchor = (*((lo+hi)[:2]/2), lo[2])
    result = build_stable_workcell(draft, geometries, table_preset=table_preset, custom_table_mm=custom_table_mm,
                                   add_pedestal=False, add_risers=add_risers, anchor=anchor)
    dims = result["table_dims_mm"]
    pitch = minimum_saddle_pitch(chains)
    gap = pitch if min_saddle_gap_mm is None else float(min_saddle_gap_mm)
    reach = max(k.reach_mm for k in chains)
    stroke = (max(2400., max(dims[:2]), gap+600., 1.6*reach)
              if gantry_stroke_mm is None else float(gantry_stroke_mm))
    lateral = float(gantry_lateral_mm)
    height = (max(_gantry_height(k, hi[2]-lo[2]) for k in chains)
              if gantry_height_mm is None else float(gantry_height_mm))
    if not np.isfinite([stroke, height, lateral, gap, *anchor]).all() or height <= SADDLE_HEIGHT+hi[2]-lo[2]:
        raise WeldError("ERR_GEOMETRY", "导轨参数无效或横梁净高不足")
    if gap < pitch or stroke < gap+200:
        raise WeldError("ERR_GEOMETRY", f"滑鞍中心距至少 {pitch:g} mm，行程须比中心距多 200 mm 以保留两端余量")
    park = min(stroke/2-100., max(gap/2, stroke*.29))
    placement = np.eye(4)
    if dims[1] > dims[0]:
        placement[:2, :2] = ((0., -1.), (1., 0.))
    placement[:3, 3] = np.asarray(anchor)+placement[:3, :3] @ [0., lateral, height-SADDLE_HEIGHT]
    tracks = []
    for i, (k, home) in enumerate(zip(chains, (-park, park))):
        axis = PositionerAxis("prismatic", RAIL_AXIS, (-stroke/2, stroke/2), home=float(home))
        pos = Positioner("linear_track", tuple(placement.ravel().tolist()), axes=[axis], id=DUAL_TRACKS[i],
                         name=("龙门左滑鞍 (Arm-1)", "龙门右滑鞍 (Arm-2)")[i], carries_robot=k.model.id)
        if gap > pitch:
            pos.min_saddle_gap_mm = gap
        tracks.append(pos)
        seat = placement.copy()
        seat[:3, 3] += home*placement[:3, 0]
        k.model.base_matrix = _inverted_base(draft, k, seat)
    draft.positioners.extend(tracks)
    span = max(max(dims[:2])/2+480., stroke/2+max(850., .78*reach))
    mesh = gantry_frame(span, anchor[2]+height-result["floor_z"], stroke, dual=True)
    f, data = _fixture(ENV_GANTRY, "gantry_frame", mesh, (*placement[:2, 3], result["floor_z"]))
    pose = np.reshape(f.placement, (4, 4)).copy()
    pose[:3, :3] = placement[:3, :3]
    f.placement = tuple(pose.ravel().tolist())
    f.name = "双滑鞍共梁龙门架"
    _install_fixture(draft, f, data)
    result.update(layout_mode="dual_gantry_inverted", gantry=f, tracks=tuple(tracks), min_saddle_gap_mm=gap,
                  home_positions=(-park, park), half_span_mm=span, gantry_stroke_mm=stroke,
                  gantry_height_mm=height, gantry_lateral_mm=lateral, bearing_z=anchor[2])
    return _publish_dual(project, draft, arms, result, [assess_gantry_reach(draft, geometries, k) for k in chains])
