"""Whole-cell collision queries. The caller owns one StaticScene per geometry snapshot."""
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from io import BytesIO
from itertools import combinations
from time import perf_counter

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from weldstudio.core.models import (
    IDENTITY, CollisionReport, CollisionSample, Diagnostic, WeldError,
    PE_COLLISION, PE_IK_NO_CONVERGE, PE_JOINT_LIMIT, PE_NOT_CHECKED,
)
from weldstudio.core.schema import check_matrix
from weldstudio.robot.kinematics import (
    ORIENTATION_RAD, POSITION_MM, link_transforms, residuals, solve_ik,
)
from weldstudio.robot.platforms import (BOOM_RAIL_ID, DUAL_PEDESTALS, DUAL_TRACKS, ENV_GANTRY, ENV_PEDESTAL, ENV_RISERS, ENV_TABLE, GANTRY_TRACK,
                                        gantry_saddle, is_platform, is_standard_support, rests_on_surface)
from weldstudio.robot.limits import check_jump, check_limits, check_singularity, check_wrap
from . import torch
from .checker import Obstacle, _REFERENCE


def _matrix(value):
    m = np.asarray(value, dtype=float)
    check_matrix(tuple(m.flat))
    return m.reshape(4, 4)


def _pair(left, right):
    return tuple(sorted((left, right)))


def _world_bounds(mesh, placement):
    points = trimesh.transform_points(mesh.vertices, _matrix(placement))
    return points.min(axis=0), points.max(axis=0)


def _fixture_mesh(fixture, assets):
    env = fixture.envelope
    if env["kind"] == "box":
        return trimesh.creation.box(env["size_mm"])
    if env["kind"] == "cylinder":
        return trimesh.creation.cylinder(env["radius_mm"], env["height_mm"], sections=24)
    if env["kind"] == "mesh":
        path = env["path"]
        kind = path.rsplit(".", 1)[-1].lower()
        if kind not in {"stl", "obj", "ply"} or path not in assets:
            raise WeldError("ERR_MISSING_ASSET", path)
        # Fixture assets use project millimetres, independent of URDF mesh units.
        return trimesh.load(file_obj=BytesIO(assets[path]), file_type=kind, resolver={},
                            allow_remote=False, force="mesh", skip_materials=True)
    raise WeldError("ERR_SCHEMA", f"未知夹具包络 {fixture.name}")


def _platform(kind, carrier=False):
    # Default local envelope, with mounting surface at z=0. Override for real fixtures.
    if kind == "linear_track":
        if carrier:
            return gantry_saddle()
        return trimesh.creation.box([160, 90, 20]).apply_translation([0, 0, -10])
    return trimesh.creation.cylinder(radius=85, height=20, sections=32).apply_translation([0, 0, -10])


def has_tilt_link(pos):
    return (pos.kind == "positioner_2axis" and pos.carries_robot is None and len(pos.axes) == 2
            and all(a.kind == "revolute" for a in pos.axes))


def positioner_meshes_for(pos):
    """Split the original 20 mm disc at the bearing. Only the face follows A2."""
    if has_tilt_link(pos):
        face = trimesh.creation.cylinder(radius=85, height=12, sections=32).apply_translation([0, 0, -6])
        tilt = trimesh.creation.cylinder(radius=85, height=8, sections=32).apply_translation([0, 0, -16])
        return {pos.id: face, pos.id+":tilt": tilt}
    if pos.id == BOOM_RAIL_ID and pos.kind == "linear_track" and pos.carries_robot:
        return {pos.id: gantry_saddle(heavy=True)}
    return {pos.id: _platform(pos.kind, pos.carries_robot is not None)}


def tilt_pose(platform, values):
    # Undo only the final local-Z spin, retaining the A2 bearing offset.
    m = platform.copy()
    m[:3, :3] = platform[:3, :3] @ Rotation.from_euler("z", -values[1], degrees=True).as_matrix()
    return m


def _positioner_pose(pos, parent, values):
    if len(values) != len(pos.axes) or not pos.axes or not np.isfinite(values).all():
        raise WeldError("ERR_JOINT_VECTOR", pos.id)
    frame = parent @ _matrix(pos.placement)
    for axis, value in zip(pos.axes, values):
        motion = np.eye(4)
        if axis.kind == "revolute":
            motion[:3, :3] = Rotation.from_euler("z", value, degrees=True).as_matrix()
        elif axis.kind == "prismatic":
            motion[2, 3] = value
        else:
            raise WeldError("ERR_SCHEMA", axis.kind)
        frame = frame @ _matrix(axis.axis_matrix) @ motion
    return frame


@dataclass(frozen=True)
class CarrierMotion:
    """Small playback snapshot, independent of live project edits and collision indices."""
    pos: object
    parent: np.ndarray
    inverse_home: np.ndarray

    def delta(self, axes):
        values = (axes or {}).get(self.pos.id)
        if values is None:
            return np.eye(4)
        return _positioner_pose(self.pos, self.parent, values) @ self.inverse_home


def carrier_motion(project, robot):
    options = [p for p in project.positioners if p.carries_robot == robot.id]
    if not options:
        return None
    pos = deepcopy(options[0])
    if len(options) != 1 or pos.parent == robot.id:
        raise WeldError("ERR_REFERENCE", "承载外轴重复或循环引用")
    parent = next((_matrix(r.base_matrix) for r in project.robots if r.id == pos.parent), None)
    if pos.parent is not None and parent is None:
        raise WeldError("ERR_REFERENCE", "承载外轴父节点不存在")
    parent = np.eye(4) if parent is None else parent.copy()
    home = _positioner_pose(pos, parent, [a.home for a in pos.axes])
    return CarrierMotion(pos, parent, np.linalg.inv(home))


def declared_contacts(project, kin):
    """Materialize named exemptions. check_world never infers exemptions by proximity."""
    pairs = {_pair("link:"+j.parent, "link:"+j.child) for j in kin.joints}
    pairs.add(_pair("link:"+kin.flange_mount_link, "torch:枪体"))
    pairs.update(_pair("torch:"+x, "torch:"+y) for x, y in combinations(("喷嘴", "鹅颈", "枪体"), 2))
    pairs.update(_pair("fixture:"+f.id, "part:"+pid) for f in project.fixtures
                 if f.id != ENV_GANTRY for pid in f.holds)
    # Only the two designated installation interfaces are stationary contacts.
    ids = {f.id for f in project.fixtures if is_platform(f)}
    for pos in project.positioners:
        if pos.carries_robot == kin.model.id:
            if len(project.robots) > 1 and (pos.kind != "linear_track" or pos.id not in (GANTRY_TRACK, *DUAL_TRACKS)):
                continue
            pairs.add(_pair("link:"+kin.links[0], "positioner:"+pos.id))
            if ENV_GANTRY in ids and pos.id in (GANTRY_TRACK, *DUAL_TRACKS) and pos.kind == "linear_track":
                pairs.add(_pair("positioner:"+pos.id, "fixture:"+ENV_GANTRY))
    pedestal = ENV_PEDESTAL
    if len(project.robots) > 1:
        pedestal = next((key for r, key in zip(project.robots, DUAL_PEDESTALS) if r.id == kin.model.id), None)
    if pedestal in ids and (len(project.robots) == 1 or
                            not any(p.carries_robot == kin.model.id for p in project.positioners)):
        pairs.add(_pair("link:"+kin.links[0], "fixture:"+pedestal))
    if {ENV_TABLE, ENV_RISERS} <= ids:
        pairs.add(_pair("fixture:"+ENV_TABLE, "fixture:"+ENV_RISERS))
    return frozenset(pairs)


def _configuration(project, robot):
    """Only physical inputs affect the scene. Immutable CAD/asset bytes can be shared."""
    parts = [(p.id, p.name, p.format, p.matrix, p.data) for p in project.parts]
    return (robot, project.robots, project.cell, parts, project.fixtures,
            project.positioners, project.assets)


def _indexed_surface(mesh):
    """Join only identical CAD seam vertices within one material group.

    Retain every triangle and its winding. Never edit the render mesh or
    connect separate submeshes just because their surfaces touch.
    """
    vertices, inverse = np.unique(np.asarray(mesh.vertices), axis=0, return_inverse=True)
    if len(vertices) == len(mesh.vertices):
        return mesh
    return trimesh.Trimesh(vertices, inverse.ravel()[mesh.faces], process=False)


class StaticScene:
    """Local indices for a single cell and active arm. Rebuild when geometry changes.

    mounts maps workpiece or fixture ID to positioner ID. Placements are world
    transforms at the home configuration; a mounted fixture carries its held parts.
    Keep caller-supplied mesh objects and RobotKin immutable for this snapshot.
    """
    def __init__(self, project, robot_model, kin, *, geometry=None, mounts=None, positioner_meshes=None):
        self.project, self.robot, self.kin = project, robot_model, kin
        self._snapshot = deepcopy(_configuration(project, robot_model))
        self.allowed_pairs = declared_contacts(project, kin)
        self.indices = {}
        self.names = {}
        self.home = {}
        self.mounts = dict(mounts or {})
        self.missing_links = []
        self.parents = {r.id: _matrix(r.base_matrix) for r in project.robots}
        self.parents[robot_model.id] = _matrix(robot_model.base_matrix)
        self.parents[None] = np.eye(4)
        self.base = self.parents[robot_model.id]
        self.flange_tcp = _matrix(project.cell.tcp_matrix)
        self.options = {p.id: p for p in project.positioners}
        self.carrier_motion = carrier_motion(project, robot_model)
        self.carrier = self.options[self.carrier_motion.pos.id] if self.carrier_motion else None
        self.linear_axes = {(p.id, i) for p in project.positioners if p.carries_robot
                            for i, a in enumerate(p.axes) if a.kind == "prismatic"}
        if any(self.options[k].carries_robot for k in self.mounts.values() if k in self.options):
            raise WeldError("ERR_REFERENCE", "工件与夹具不能挂在机械臂承载轴上")
        self.platform_home = {}
        self._inverse_home = {}
        if positioner_meshes and not positioner_meshes.keys() <= self.options.keys():
            raise WeldError("ERR_REFERENCE", "平台网格对应的变位机不存在")

        def register(key, name, mesh, home=None):
            if key in self.indices or mesh.is_empty or not np.isfinite(mesh.vertices).all():
                raise WeldError("ERR_SCENE", key)
            self.indices[key] = Obstacle(mesh)
            if key == "fixture:"+ENV_GANTRY or key.startswith("part:"):
                # A bridge or a stiffened assembly may enclose mostly empty
                # space. Only prune when closed components cover every face.
                obstacle = self.indices[key]
                if len(obstacle.solids) > 1 and sum(len(s.faces) for s in obstacle.solids) == len(mesh.faces):
                    bounds = np.asarray([s.bounds for s in obstacle.solids])
                    obstacle.bridge_boxes = (bounds.mean(axis=1), (bounds[:, 1]-bounds[:, 0])*.5)
            self.names[key] = name
            if home is not None:
                self.home[key] = _matrix(home)

        for link in kin.links:
            meshes = kin.collision_meshes[link]
            if kin.flange_mount_link != "tool_flange":
                if link == "tool_flange" and not meshes:
                    # Virtual frame only. Its physical face is in the last wrist mesh.
                    continue
                meshes = tuple(_indexed_surface(m) for m in meshes)
            if not meshes:
                self.missing_links.append(link)
                continue
            mesh = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
            register("link:"+link, link, mesh)
        for name, mesh in torch.envelopes(project.cell).items():
            register("torch:"+name, name, mesh)
        # The large Zhongke cell uses a generated ENV_TABLE instead of a cached STL.
        support_fixtures = {f.id for f in project.fixtures if f.holds and (
            is_standard_support(f) or (f.id in (ENV_TABLE, ENV_RISERS) and is_platform(f)))}
        support_ids = {pid for f in project.fixtures if f.id in support_fixtures for pid in f.holds}
        part_bounds = {}
        for part in project.parts:  # hidden parts are still physical obstacles
            if geometry is None:
                from weldstudio.cad.importer import read_geometry
                geo = read_geometry(part)
            else:
                geo = geometry[part.id]
            register("part:"+part.id, part.name, geo.mesh, part.matrix)
            if part.id in support_ids:
                part_bounds[part.id] = _world_bounds(geo.mesh, part.matrix)
        supports = []
        for f in project.fixtures:
            mesh = _fixture_mesh(f, project.assets)
            register("fixture:"+f.id, f.name, mesh, f.placement)
            if f.id in support_fixtures:
                supports.append((f, _world_bounds(mesh, f.placement)))
            for pid in f.holds:
                if "part:"+pid not in self.indices:
                    raise WeldError("ERR_REFERENCE", pid)
                if f.id in self.mounts and self.mounts.setdefault(pid, self.mounts[f.id]) != self.mounts[f.id]:
                    raise WeldError("ERR_REFERENCE", f"工件挂载冲突 {pid}")
            if f.id in self.mounts:
                self.allowed_pairs |= {_pair("fixture:"+f.id, "positioner:"+self.mounts[f.id])}
        # Old files may still declare contact after a part moved off or into a support.
        # A rotary workpiece cannot keep a fixed support exemption during motion.
        for f, bounds in supports:
            for pid in f.holds:
                if (self.mounts.get(pid) != self.mounts.get(f.id)
                        or not rests_on_surface(part_bounds[pid], bounds)):
                    self.allowed_pairs -= {_pair("fixture:"+f.id, "part:"+pid)}
        for pos in project.positioners:
            if pos.parent not in self.parents:
                raise WeldError("ERR_REFERENCE", pos.parent)
            platform = (positioner_meshes or {}).get(pos.id)
            meshes = positioner_meshes_for(pos) if platform is None else {pos.id: platform}
            for key, mesh in meshes.items():
                register("positioner:"+key, pos.kind+"/"+key, mesh)
            if len(meshes) == 2:
                # The two parts touch only at their common bearing face.
                self.allowed_pairs |= {_pair("positioner:"+pos.id, "positioner:"+pos.id+":tilt")}
            self.platform_home[pos.id] = _positioner_pose(
                pos, self.parents[pos.parent], tuple(a.home for a in pos.axes))
            self._inverse_home[pos.id] = np.linalg.inv(self.platform_home[pos.id])
        for obj, platform in self.mounts.items():
            if platform not in self.options or not any(k+obj in self.home for k in ("part:", "fixture:")):
                raise WeldError("ERR_REFERENCE", f"无效挂载 {obj} → {platform}")

    def base_at(self, axes=None, *, placement=None):
        if self.carrier is None:
            return self.base
        deltas = (placement if placement is not None else self.placement(axes))[1]
        return deltas[self.carrier.id] @ self.base

    def ensure_current(self):
        if self._snapshot != _configuration(self.project, self.robot):
            raise WeldError("ERR_SCENE", "工作站配置已修改，请重新构建静态场景")

    def placement(self, positioner_joints=None):
        """Resolve absolute platform poses and deltas from the home pose."""
        supplied = positioner_joints or {}
        if not supplied.keys() <= self.options.keys():
            raise WeldError("ERR_REFERENCE", "未知变位机")
        platforms, deltas, diagnostics = {}, {}, []
        for uid, pos in self.options.items():
            home = self.platform_home[uid]
            if uid in supplied:
                values = supplied[uid]
                frame = _positioner_pose(pos, self.parents[pos.parent], values)
                for index, (value, axis) in enumerate(zip(values, pos.axes)):
                    if not axis.operating_limit[0] <= value <= axis.operating_limit[1]:
                        diagnostics.append(Diagnostic(PE_JOINT_LIMIT, dict(
                            joint=f"{uid}/{index}", q=float(value), limit=list(axis.operating_limit),
                            unit=" mm" if axis.kind == "prismatic" else "°")))
                deltas[uid] = frame @ (np.linalg.inv(home) if _REFERENCE.get() else self._inverse_home[uid])
            else:
                frame, deltas[uid] = home, np.eye(4)
            platforms[uid] = frame
            if has_tilt_link(pos):
                q = supplied[uid] if uid in supplied else tuple(a.home for a in pos.axes)
                platforms[uid+":tilt"] = tilt_pose(frame, q)
        return platforms, deltas, diagnostics


@dataclass(frozen=True)
class PlacedBody:
    key: str
    name: str
    obstacle: Obstacle
    matrix: np.ndarray

    @property
    def mesh(self):
        """Materialize world vertices only for a consumer that actually needs them."""
        return self.obstacle.mesh.copy().apply_transform(self.matrix)


@dataclass(frozen=True)
class CollisionWorld:
    robot_links: tuple[PlacedBody, ...]
    torch: tuple[PlacedBody, ...]
    parts: tuple[PlacedBody, ...]
    fixtures: tuple[PlacedBody, ...]
    positioners: tuple[PlacedBody, ...]
    tcp: np.ndarray
    allowed_pairs: frozenset
    diagnostics: tuple[Diagnostic, ...]

    @property
    def bodies(self):
        return self.robot_links + self.torch + self.parts + self.fixtures + self.positioners


@dataclass(frozen=True)
class CollisionHit:
    pair: tuple[str, str]
    names: tuple[str, str]
    point_mm: tuple[float, float, float] | None
    penetration_mm: float | None
    kind: str


def _assemble(scene, q_deg, placement):
    platforms, deltas, diagnostics = placement
    frames = link_transforms(scene.kin, q_deg)
    base = scene.base_at(placement=placement)
    tcp = base @ frames["tool_flange"] @ scene.flange_tcp
    groups = {k: [] for k in ("link", "torch", "part", "fixture", "positioner")}
    for key, obstacle in scene.indices.items():
        kind, uid = key.split(":", 1)
        if kind == "link":
            matrix = base @ frames[uid]
        elif kind == "torch":
            matrix = tcp
        elif kind == "positioner":
            matrix = platforms[uid]
        else:
            matrix = scene.home[key]
            if uid in scene.mounts:
                matrix = deltas[scene.mounts[uid]] @ matrix
        groups[kind].append(PlacedBody(key, scene.names[key], obstacle, matrix))
    return CollisionWorld(
        robot_links=tuple(groups["link"]), torch=tuple(groups["torch"]),
        parts=tuple(groups["part"]), fixtures=tuple(groups["fixture"]),
        positioners=tuple(groups["positioner"]), tcp=tcp,
        allowed_pairs=scene.allowed_pairs, diagnostics=tuple(diagnostics),
    )


def _scene(project, robot_model, kin, static_scene, options):
    if static_scene is None:
        return StaticScene(project, robot_model, kin, **options)
    if (options or static_scene.project is not project or static_scene.robot is not robot_model
            or static_scene.kin is not kin):
        raise WeldError("ERR_SCENE", "不能混用其他快照或覆盖已构建场景的几何")
    static_scene.ensure_current()
    return static_scene


def build_world(project, robot_model, kin, q_deg, *, static_scene=None, positioner_joints=None,
                **scene_options) -> CollisionWorld:
    scene = _scene(project, robot_model, kin, static_scene, scene_options)
    return _assemble(scene, q_deg, scene.placement(positioner_joints))


def arm_key(slot, key):
    """Qualify robot geometry only. The two arms share the same environment."""
    kind, _, name = key.partition(":")
    return f"{kind}:Arm-{slot}:{name}" if kind in ("link", "torch") else key


def build_dual_home_world(project, kins, geometry=None, axes=None):
    """One set of stationary bodies and saddles, two distinct physical arms."""
    chains = list(kins.values() if isinstance(kins, dict) else kins)
    ids = [k.model.id for k in chains]
    if len(ids) != 2 or len(set(ids)) != 2 or ids != [r.id for r in project.robots]:
        raise WeldError("ERR_REFERENCE", "双臂检查需要按工程顺序提供两台机器人")
    links, torches, allowed = [], [], set()
    for slot, (model, kin) in enumerate(zip(project.robots, chains), 1):
        program = next((p for p in project.programs if p.robot_id == model.id), None)
        q = program.home_joints if program else (model.joint_zeros or (0.,)*kin.dof)
        scene = StaticScene(project, model, kin, geometry=geometry)
        if scene.missing_links:
            raise WeldError("ERR_SCENE", f"Arm-{slot} 缺少连杆碰撞几何，无法确认 Home 安全")
        world = build_world(project, model, kin, q, static_scene=scene, positioner_joints=axes)
        if world.diagnostics:
            raise WeldError("ERR_JOINT_VECTOR", "外轴超出工作范围")
        if slot == 1:
            shared = world
        for bodies, output in ((world.robot_links, links), (world.torch, torches)):
            output.extend(replace(b, key=arm_key(slot, b.key), name=f"Arm-{slot} · {b.name}") for b in bodies)
        allowed.update(_pair(arm_key(slot, a), arm_key(slot, b)) for a, b in world.allowed_pairs)
    return replace(shared, robot_links=tuple(links), torch=tuple(torches), allowed_pairs=frozenset(allowed))


def probe_contacts(scene, q, placement):
    """Check a speculative pose with exactly the full scene's pair policy."""
    scene.ensure_current()
    return check_world(_assemble(scene, q, placement))


def check_dual_home_clear(project, kins, geometry=None, axes=None):
    """Return True only when the shared Home snapshot has no collision."""
    return not check_world(build_dual_home_world(project, kins, geometry, axes))


@lru_cache(maxsize=32)
def _body_pairs(count):
    # Only cache indices, never the exemption policy or a previous pose.
    return np.triu_indices(count, k=1)


def check_world(world, allowed_pairs=None) -> list[CollisionHit]:
    """Check all distinct bodies except explicit pairs. An empty set disables all exemptions."""
    allowed = world.allowed_pairs if allowed_pairs is None else {_pair(*p) for p in allowed_pairs}
    bodies = world.bodies
    matrices = np.stack([b.matrix for b in bodies])
    rot = matrices[:, :3, :3]
    center = (rot @ np.array([b.obstacle.center for b in bodies])[:, :, None])[:, :, 0] + matrices[:, :3, 3]
    radius = (abs(rot) @ np.array([b.obstacle.radius for b in bodies])[:, :, None])[:, :, 0]
    reference = _REFERENCE.get()
    i, j = np.triu_indices(len(bodies), k=1) if reference else _body_pairs(len(bodies))
    candidates = (abs(center[i]-center[j]) <= radius[i]+radius[j]+1e-7).all(1)
    hits = []
    inverses = {}
    bridge_boxes = {}
    for a, b in zip(i[candidates], j[candidates]):
        left, right = bodies[a], bodies[b]
        if _pair(left.key, right.key) in allowed:
            continue
        if not reference:
            idx, other = (a, b) if hasattr(left.obstacle, "bridge_boxes") else (b, a)
            boxes = getattr(bodies[idx].obstacle, "bridge_boxes", None)
            if boxes is not None:
                if idx not in bridge_boxes:
                    centers, radii = boxes
                    bridge_boxes[idx] = (centers @ rot[idx].T+matrices[idx, :3, 3], radii @ abs(rot[idx]).T)
                c, r = bridge_boxes[idx]
                if not np.any((abs(c-center[other]) <= r+radius[other]+1e-6).all(1)):
                    continue
        # Query the larger body in its local frame, transforming only the smaller mesh.
        tool, target = left, right
        if len(tool.obstacle.mesh.faces) > len(target.obstacle.mesh.faces):
            tool, target = target, tool
        if reference or target.key not in inverses:
            inverses[target.key] = np.linalg.inv(target.matrix)
        relative = inverses[target.key] @ tool.matrix
        contact = target.obstacle.contact(tool.obstacle, relative)
        if contact is None:
            continue
        point = contact.point
        if point is not None:
            point = tuple((target.matrix[:3, :3] @ point + target.matrix[:3, 3]).tolist())
        hits.append(CollisionHit((left.key, right.key), (left.name, right.name), point,
                                 contact.penetration_mm, contact.kind))
    return hits


@dataclass(frozen=True)
class Station:
    """Requested world TCP at home. A named mounted part carries its target with it."""
    target_tcp: np.ndarray
    distance_mm: float = 0.
    part_id: str | None = None
    positioner_joints: dict | None = None
    joints_deg: tuple[float, ...] | None = None  # exact joint-space command, never re-solve its IK


@dataclass
class ScanTiming:
    """Optional caller-owned measurements; one entry per attempted station."""
    station_ms: list[float] = field(default_factory=list)
    ik_ms: list[float] = field(default_factory=list)
    collision_ms: list[float] = field(default_factory=list)
    attempts: list[int] = field(default_factory=list)


def _operating_limits(kin, limits):
    """Narrow operating limits for diagnosis only. Do not weaken the solver's hard stops."""
    if not limits:
        return kin
    if not limits.keys() <= {j.name for j in kin.active}:
        raise WeldError("ERR_JOINT_VECTOR", "未知限位轴")
    active = []
    for joint in kin.active:
        if joint.name in limits:
            lo, hi = limits[joint.name]
            if not joint.lower <= lo <= hi <= joint.upper:
                raise WeldError("ERR_JOINT_VECTOR", f"{joint.name} 工作限位必须在机械限位内")
            joint = replace(joint, lower=lo, upper=hi)
        active.append(joint)
    return replace(kin, active=tuple(active))


def _add_wraps(kin, samples):
    """One linear pass. Never infer shaft travel across an unsolved interval."""
    start = 0
    while start < len(samples):
        if samples[start].joints is None:
            start += 1
            continue
        stop = start+1
        while stop < len(samples) and samples[stop].joints is not None:
            stop += 1
        for event in check_wrap(kin, (samples[i].joints for i in range(start, stop))):
            index = start+event.detail["station"]
            event = Diagnostic(event.code, dict(event.detail, station=index))
            sample = samples[index]
            samples[index] = replace(sample, diagnostics=(*sample.diagnostics, event))
        start = stop


def _diagnose(hits, index):
    diagnostics = []
    for hit in hits:
        diagnostics.append(Diagnostic(PE_COLLISION, dict(
            station=index, pair=hit.pair, names=hit.names, point_mm=hit.point_mm,
            penetration_mm=hit.penetration_mm, kind=hit.kind)))
    return diagnostics


def scan_stations(project, robot_model, kin, stations, *, weld_id="", static_scene=None,
                  positioner_joints=None, allowed_pairs=None, joint_limits=None,
                  cancel_check=None, progress_cb=None, timing=None, seeds_deg=None,
                  optimizer_budget=80, retry=True, jump_deg=30., initial_q=None,
                  **scene_options) -> CollisionReport:
    """Scan Station objects or 4×4 world TCP matrices, synchronously without UI objects.

    progress_cb(completed, total) receives attempted station counts; cancellation
    latches and retains a PE_NOT_CHECKED record for each remaining request.
    """
    scene = _scene(project, robot_model, kin, static_scene, scene_options)
    safety_kin = _operating_limits(kin, joint_limits)
    inverse_base = np.linalg.inv(scene.base)
    inverse_tcp = np.linalg.inv(scene.flange_tcp)
    requests = list(stations)
    samples = []
    previous = initial_q
    cancelled = False
    fixed = scene.placement(positioner_joints)
    if allowed_pairs is not None:
        allowed_pairs = tuple(allowed_pairs)
    for i, request in enumerate(requests):
        t0 = perf_counter()
        station = request if isinstance(request, Station) else Station(request)
        placement = fixed
        if station.positioner_joints is not None:
            placement = scene.placement({**(positioner_joints or {}), **station.positioner_joints})
        if station.part_id is not None and "part:"+station.part_id not in scene.home:
            raise WeldError("ERR_REFERENCE", f"站位工件不存在 {station.part_id}")
        target = _matrix(station.target_tcp)
        if station.part_id in scene.mounts:
            target = placement[1][scene.mounts[station.part_id]] @ target
        xyz = tuple(target[:3, 3].tolist())
        cancelled = cancelled or (cancel_check is not None and cancel_check())
        if cancelled:
            diagnostic = Diagnostic(PE_NOT_CHECKED, dict(station=i, reason="cancelled"))
            samples.append(CollisionSample(i, xyz, station.distance_mm, tuple(target.flat), (),
                                           diagnostics=(diagnostic,)))
            continue

        start_ik = perf_counter()
        q = station.joints_deg
        errors, attempts = [], 0
        if q is None:
            if scene.carrier is not None:
                inverse_base = np.linalg.inv(scene.base_at(placement=placement))
            flange = inverse_base @ target @ inverse_tcp
            result = solve_ik(kin, flange, seeds_deg, prev_q=previous, jump_deg=jump_deg,
                              optimizer_budget=optimizer_budget, retry=retry)
            attempts = result.attempts
            errors.extend(result.diagnostics)
            if result.solution is not None:
                q = result.solution.q_deg
        end_ik = perf_counter()
        hits, actual = [], target
        check_ms = 0.
        if q is not None:
            errors.extend(check_limits(safety_kin, q))
            if previous is not None:
                for event in check_jump(kin, previous, q, jump_deg):
                    if not any(d.code == event.code and d.detail["joint"] == event.detail["joint"]
                               for d in errors):
                        errors.append(event)
            errors.extend(check_singularity(kin, q))
            start_check = perf_counter()
            world = _assemble(scene, q, placement)
            actual = world.tcp
            pos, ang = residuals(actual, target)
            if pos > POSITION_MM or ang > ORIENTATION_RAD:
                errors.append(Diagnostic(PE_IK_NO_CONVERGE, dict(
                    station=i, reason="world_tcp_residual", residual_mm=pos,
                    orientation_error_rad=ang, optimizer_budget=optimizer_budget,
                    seed_count=attempts)))
            # Even a warning, limit violation or failed TCP check must not hide physical hits.
            hits = check_world(world, allowed_pairs)
            check_ms = (perf_counter()-start_check)*1000
            errors.extend(_diagnose(hits, i))
            if scene.missing_links:
                errors.append(Diagnostic(PE_NOT_CHECKED, dict(
                    station=i, reason="missing_link_geometry", links=tuple(scene.missing_links))))
        else:
            # Preserve the base-frame flange diagnostic and the original world target.
            errors = [Diagnostic(d.code, dict(d.detail, station=i, target_tcp_mm=xyz)) for d in errors]
        # External-axis limits remain observable even if robot IK failed.
        errors.extend(placement[2])
        previous = q
        samples.append(CollisionSample(i, xyz, station.distance_mm, tuple(actual.ravel().tolist()),
                                       tuple(" / ".join(h.names) for h in hits), q, tuple(errors)))
        if timing is not None:
            timing.ik_ms.append((end_ik-start_ik)*1000)
            timing.collision_ms.append(check_ms)
            timing.attempts.append(attempts)
            timing.station_ms.append((perf_counter()-t0)*1000)
        if progress_cb is not None:
            progress_cb(i+1, len(requests))
    scene.ensure_current()
    _add_wraps(kin, samples)
    return CollisionReport(weld_id, samples)


def scan_weld_cell(project, robot_model, kin, weld, *, step_mm=10., **options) -> CollisionReport:
    """Follow the seam with the TCP. Apply the flange calibration exactly once in scan_stations."""
    # MVP-1 pose() also accepts a free-tool offset. It must not shift the desired
    # weld root by the robot's physical flange-to-TCP calibration.
    free_cell = replace(project.cell, tcp_matrix=IDENTITY)
    frame = torch.work_frame(project, weld)
    targets = (Station(torch.pose(free_cell, weld, p, tangent, frame, local), distance, weld.part_id)
               for distance, p, tangent, local in torch.oriented_stations(weld, min(step_mm, 10.)))
    return scan_stations(project, robot_model, kin, targets, weld_id=weld.id, **options)
