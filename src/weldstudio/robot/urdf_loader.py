"""Restricted in-memory serial URDF importer. All public lengths/angles are mm/deg."""
from collections.abc import Mapping
from functools import cached_property
from dataclasses import dataclass
from io import BytesIO
from math import degrees, inf, isfinite, radians
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

import numpy as np
import trimesh
from ikpy.chain import Chain
from ikpy.joint import Joint
from scipy.spatial.transform import Rotation

from weldstudio.core.assets import require_asset, validate_urdf
from weldstudio.core.models import PE_CHAIN_UNSUPPORTED, PE_URDF_INVALID, RobotModel, WeldError
from weldstudio.core.project_io import MAX_PACKAGE_BYTES
from weldstudio.core.schema import check_matrix


@dataclass(frozen=True)
class JointSpec:
    name: str
    parent: str
    child: str
    kind: str
    origin: np.ndarray  # parent <- joint, translation in mm
    rpy_deg: tuple[float, ...]
    axis: np.ndarray  # unit vector in the joint's own frame
    lower: float
    upper: float


@dataclass(frozen=True)
class RobotKin:
    model: RobotModel
    joints: tuple[JointSpec, ...]  # ordered, including fixed transforms
    active: tuple[JointSpec, ...]
    collision_meshes: dict[str, tuple[trimesh.Trimesh, ...]]  # link-local mm, collision origin baked in
    reach_center_mm: tuple[float, float, float]
    reach_mm: float  # conservative radius about the fixed shoulder, not a reach guarantee
    chain: Chain  # private numerical adapter convention: SI, including fixed joints
    solver_scale: np.ndarray  # movable engineering coordinates -> solver coordinates
    # HECZ places the mounting face on the wrist, with a coordinate-only flange.
    flange_mount_link: str = "tool_flange"
    warnings: tuple[str, ...] = ()

    @cached_property
    def wrist_envelope(self):
        """Bound the last movable origin by the chain lengths, excluding fixed tool links."""
        tail = np.eye(4)
        n = len(self.joints)
        while n and self.joints[n-1].kind == "fixed":
            n -= 1
            tail = self.joints[n].origin @ tail
        if not n or not np.any(tail[:3, 3]):
            return None
        # Transforms up through the first moving joint origin are constant.
        origin = np.eye(4)
        radius = 0.
        moving = False
        for j in self.joints[:n]:
            if moving:
                radius += np.linalg.norm(j.origin[:3, 3])
            else:
                origin = origin @ j.origin
            moving |= j.kind != "fixed"
            if j.kind == "prismatic":
                radius += max(abs(j.lower), abs(j.upper))
        return origin[:3, 3], float(radius), np.linalg.inv(tail)[:3, 3]

    @property
    def dof(self):
        return len(self.active)

    @property
    def links(self):
        return ("base_link", *(j.child for j in self.joints))


def _invalid(detail):
    raise WeldError(PE_URDF_INVALID, detail)


def _unsupported(detail):
    raise WeldError(PE_CHAIN_UNSUPPORTED, detail)


def _one(node, tag, required=True):
    children = node.findall(tag)
    if len(children) > 1 or (required and not children):
        _invalid(f"{node.tag} · 需要唯一 {tag}")
    return children[0] if children else None


def _name(element, key="name"):
    value = element.get(key, "")
    if not value or any(c.isspace() for c in value):
        _invalid(f"{element.tag} · 无效 {key}")
    return value


def _values(element, key, count, default=None):
    raw = element.get(key, default)
    if raw is None or len(raw.split()) != count:
        _invalid(f"{element.tag}.{key} · 需要 {count} 个数值")
    values = np.array([float(v) for v in raw.split()])
    if not np.isfinite(values).all():
        _invalid(f"{element.tag}.{key} · 非有限值")
    return values


def _origin(element):
    result = np.eye(4)
    origin = _one(element, "origin", required=False)
    angles = np.zeros(3)
    if origin is not None:
        result[:3, 3] = _values(origin, "xyz", 3, "0 0 0")*1000.
        angles = np.rad2deg(_values(origin, "rpy", 3, "0 0 0"))
        result[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    check_matrix(tuple(result.flat))
    return result, tuple(angles.tolist())


def _serial(root):
    if root.tag != "robot":
        _invalid("需要 robot 根节点")
    _name(root)
    if any("}" in node.tag for node in root.iter()):
        _invalid("受限 URDF 不支持带命名空间的元素")
    links = {}
    for element in root.findall("link"):
        name = _name(element)
        if name in links:
            _invalid(f"重复 link {name}")
        links[name] = element
    if not links:
        _invalid("缺少 link")
    outgoing, incoming, seen = {}, set(), set()
    for element in root.findall("joint"):
        name = _name(element)
        if name in seen:
            _invalid(f"重复 joint {name}")
        seen.add(name)
        parent = _name(_one(element, "parent"), "link")
        child = _name(_one(element, "child"), "link")
        if parent not in links or child not in links:
            _invalid(f"{name} · 引用未知 link {parent} → {child}")
        if parent in outgoing or child in incoming or parent == child:
            _unsupported(f"{name} · 分支、并联或自环 {parent} → {child}")
        outgoing[parent] = (child, element)
        incoming.add(child)

    if "base_link" in incoming or "tool_flange" in outgoing or (incoming and incoming == set(links)):
        _unsupported("闭环或非串联端点")
    if not {"base_link", "tool_flange"} <= links.keys():
        _invalid("需要 base_link 和 tool_flange")
    order, chain = ["base_link"], []
    while order[-1] in outgoing:
        parent = order[-1]
        child, element = outgoing[parent]
        chain.append((element, parent, child))
        order.append(child)
    if order[-1] != "tool_flange" or len(order) != len(links):
        _unsupported("存在断链或独立闭环，不能截取子链")
    return {name: links[name] for name in order}, chain


def _joint(node, parent, child):
    kind, name = _name(node, "type"), _name(node)
    if node.find("mimic") is not None or kind in {"floating", "planar"}:
        _unsupported(f"{name} · 暂不支持耦合或多自由度关节")
    if kind not in {"fixed", "revolute", "continuous", "prismatic"}:
        _invalid(f"{name} · 未知关节类型 {kind}")
    origin, rpy = _origin(node)
    axis = np.array([1., 0., 0.])
    axis_node = _one(node, "axis", required=False)
    if axis_node is not None:
        axis = _values(axis_node, "xyz", 3)
        norm = np.linalg.norm(axis)
        if not isfinite(norm) or norm < 1e-12:
            _invalid(f"{name} · 轴向无效")
        axis /= norm
    lo, hi = (-inf, inf) if kind == "continuous" else (0., 0.)
    if kind in {"revolute", "prismatic"}:
        limit = _one(node, "limit")
        lo, hi = (float(_values(limit, key, 1)[0]) for key in ("lower", "upper"))
        if kind == "revolute":
            lo, hi = degrees(lo), degrees(hi)
        else:
            lo, hi = lo*1000., hi*1000.
        if not (isfinite(lo) and isfinite(hi) and lo < hi):
            _invalid(f"{name} · 关节限位无效")
    return JointSpec(name, parent, child, kind, origin, rpy, axis, lo, hi)


def _positive(element, key, n=1, default=None):
    v = _values(element, key, n, default)
    if np.any(v <= 0):
        _invalid(f"{key} 必须为正")
    return v if n > 1 else float(v[0])


def _collision(element, urdf, read, cache):
    geom = _one(element, "geometry")
    if len(geom) != 1:
        _invalid("collision.geometry 需要一个形状")
    shape = geom[0]
    if shape.tag == "mesh":
        filename = shape.attrib["filename"]
        path = filename if filename.startswith("assets/") else urdf.rpartition("/")[0]+"/"+filename
        kind = path.rsplit(".", 1)[-1].lower()
        if kind not in {"stl", "obj", "ply"}:
            _invalid(f"不支持的碰撞网格 {path}")
        if path not in cache:
            cache[path] = trimesh.load(file_obj=BytesIO(read(path)), file_type=kind,
                                       force="mesh", resolver={}, allow_remote=False,
                                       skip_materials=True)
        mesh = cache[path].copy()
        mesh.apply_scale(_positive(shape, "scale", 3, "1 1 1")*1000.)
    elif shape.tag == "cylinder":
        mesh = trimesh.creation.cylinder(radius=_positive(shape, "radius")*1000.,
                                         height=_positive(shape, "length")*1000., sections=16)
    elif shape.tag == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=1, radius=_positive(shape, "radius")*1000.)
    elif shape.tag == "box":
        mesh = trimesh.creation.box(extents=_positive(shape, "size", 3)*1000.)
    else:
        _invalid(f"未知碰撞几何 {shape.tag}")
    if mesh.is_empty or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        _invalid("无有效三角网格")
    return mesh.apply_transform(_origin(element)[0])


def _assemble(model, joints, meshes):
    active = tuple(j for j in joints if j.kind != "fixed")
    if model.joint_zeros and (len(model.joint_zeros) != len(active)
                              or not np.isfinite(model.joint_zeros).all()):
        _invalid("joint_zeros 与自由度不符或数值无效")
    adapter, factors = [], []
    # A translation along every preceding rotary axis is fixed in the base.
    # Absorb this prefix into the sphere centre instead of inflating the radius.
    center, orientation, axes = np.zeros(3), np.eye(3), []
    fixed_prefix = True
    reach = 0.
    for j in joints:
        offset = orientation @ j.origin[:3, 3]
        if fixed_prefix and all(np.linalg.norm(np.cross(v, offset)) < 1e-10 for v in axes):
            center += offset
        else:
            fixed_prefix = False
            reach += np.linalg.norm(offset)
        orientation = orientation @ j.origin[:3, :3]
        if j.kind in {"continuous", "revolute"}:
            axes.append(orientation @ j.axis)
        linear = j.kind == "prismatic"
        if linear:
            fixed_prefix = False
            reach += max(abs(j.lower), abs(j.upper))
        scale = .001 if linear else radians(1.)
        if j.kind != "fixed":
            factors.append(scale)
        adapter.append(Joint(
            name=j.name, joint_type=j.kind, origin_translation=j.origin[:3, 3]/1000.,
            origin_rotation=j.origin[:3, :3].copy(),
            rotation=j.axis.copy() if j.kind in {"revolute", "continuous"} else None,
            translation=j.axis.copy() if linear else None,
            bounds=(j.lower*scale, j.upper*scale)))
    chain = Chain(joints=adapter, name=model.name, jax_precompile=False)
    return RobotKin(model, joints, active, meshes, tuple(center.tolist()), float(reach),
                    chain, np.asarray(factors))


def load_urdf(robot_model: RobotModel, assets_or_zip: Mapping[str, bytes] | ZipFile) -> RobotKin:
    """Accept trusted project bytes or an open ZIP; no paths are opened on the host."""
    try:
        check_matrix(robot_model.base_matrix)
        path = robot_model.urdf_file
        if isinstance(assets_or_zip, ZipFile):
            entries = assets_or_zip.infolist()
            names = set(assets_or_zip.namelist())
            if (len(names) != len(entries) or any(e.filename != e.orig_filename for e in entries)
                    or sum(e.file_size for e in entries) > MAX_PACKAGE_BYTES):
                _invalid("ZIP 条目重复、路径异常或超过大小限制")
            read = assets_or_zip.read
        elif isinstance(assets_or_zip, Mapping):
            names, read = assets_or_zip.keys(), assets_or_zip.__getitem__
        else:
            _invalid("需要内存资产映射或打开的 ZipFile")
        require_asset(path, names)
        data = read(path)
        if not isinstance(data, bytes):
            _invalid("URDF 需要原始字节")
        validate_urdf(path, data, names)  # Expat blocks DTD/entities before ElementTree
        root = ET.fromstring(data)
        links, ordered = _serial(root)
        joints = tuple(_joint(*items) for items in ordered)
        cache = {}
        meshes = {name: tuple(_collision(item, path, read, cache) for item in link.findall("collision"))
                  for name, link in links.items()}
        return _assemble(robot_model, joints, meshes)
    except WeldError as exc:
        if exc.code in {PE_CHAIN_UNSUPPORTED, PE_URDF_INVALID}:
            raise
        raise WeldError(PE_URDF_INVALID, str(exc)) from exc
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, OSError,
            RuntimeError, ET.ParseError, BadZipFile) as exc:
        raise WeldError(PE_URDF_INVALID, str(exc)) from exc
