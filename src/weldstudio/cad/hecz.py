"""Static meshes and optional robot rigs from IAII-CAS containers, in mm/deg.

The binary stream contains length-prefixed [GUID, fields] records and a trailing
GUID -> type map. Field values are nested MessagePack bytes. Type strings are
labels only. We never instantiate vendor types, execute actions or unpack files.
"""
from dataclasses import dataclass
import re
import struct
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED

import numpy as np
import trimesh

from weldstudio.core.assets import MAX_COMPONENT_BYTES
from weldstudio.core.models import WeldError
from weldstudio.robot.robot_lib import _checked_archive


MAX_BODY_BYTES = 192 * 1024**2
_MAX_POINTS = 3_000_000
_MAX_DEPTH = 64
_GUID = re.compile("[0-9a-fA-F]{32}")
_FIELDS = frozenset({"position", "parent", "part", "geodata", "triangleMesh", "ThisTriSet1",
                     "VertexArray", "VertexIndexArray", "allVertexList", "allTriangleList",
                     "visible", "material", "partName"})
_JOINT_FIELDS = {"jointType", "axis", "minJointLimit", "maxJointLimit", "jointValue",
                 "jointMaxVelocity", "zeroPosition", "name"}
_MANAGER_FIELDS = {"robotType", "baseFrameList", "toolFrameList", "currentBaseIndex",
                   "currentToolIndex", "frameChain", "joints", "flange", "root", "propertyDict",
                   "JointsResetValue", "JointsResetValueIndex", "JointsLockInfo",
                   "externalJointsManager", "ExternalJointsManager"}


def _require(condition, detail):
    if not condition:
        raise WeldError("ERR_PACKAGE", detail)


class _Reader:
    """Bounded MessagePack subset. Binary values remain views until explicitly needed."""

    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0
        self.remaining = 500_000

    def take(self, count):
        start = self.pos
        self.pos += count
        _require(self.pos <= len(self.data), "MessagePack 数据截断")
        return self.data[start:self.pos]

    def byte(self):
        if self.pos >= len(self.data):
            raise WeldError("ERR_PACKAGE", "MessagePack 标记缺失")
        self.pos += 1
        return self.data[self.pos-1]

    def uint(self, size):
        return int.from_bytes(self.take(size), "big")

    def end(self):
        _require(self.pos == len(self.data), "MessagePack 记录长度不符")

    def array_size(self, tag):
        if 0x90 <= tag <= 0x9f:
            return tag - 0x90
        _require(tag in (0xdc, 0xdd), "需要 MessagePack 数组")
        return self.uint(2 if tag == 0xdc else 4)

    def read(self, depth=0):
        self.remaining -= 1
        _require(depth <= _MAX_DEPTH and self.remaining >= 0, "MessagePack 层级或元素过多")
        tag = self.byte()
        if tag < 0x80:
            return tag
        if tag >= 0xe0:
            return tag - 256
        if tag == 0xc0:
            return None
        if tag in (0xc2, 0xc3):
            return tag == 0xc3
        if 0xcc <= tag <= 0xd3:
            size = 1 << ((tag - 0xcc) % 4)
            return int.from_bytes(self.take(size), "big", signed=tag >= 0xd0)
        if tag in (0xca, 0xcb):
            return struct.unpack(">f", self.take(4))[0] if tag == 0xca else struct.unpack(">d", self.take(8))[0]
        if 0xc4 <= tag <= 0xc6:
            return self.take(self.uint(1 << (tag-0xc4)))
        if 0xa0 <= tag <= 0xbf or 0xd9 <= tag <= 0xdb:
            n = tag - 0xa0 if tag <= 0xbf else self.uint(1 << (tag-0xd9))
            _require(n <= 1024**2, "MessagePack 字符串过长")
            return bytes(self.take(n)).decode("utf-8")
        if 0x80 <= tag <= 0x8f or tag in (0xde, 0xdf):
            n = tag - 0x80 if tag <= 0x8f else self.uint(2 if tag == 0xde else 4)
            _require(2*n <= self.remaining, "MessagePack 映射过大")
            result = {}
            for _ in range(n):
                key = self.read(depth+1)
                _require(isinstance(key, (str, int)) and key not in result, "MessagePack 键无效或重复")
                result[key] = self.read(depth+1)
            return result
        n = self.array_size(tag)
        _require(n <= self.remaining and n <= len(self.data)-self.pos, "MessagePack 数组过大")
        return [self.read(depth+1) for _ in range(n)]


def _decode(raw):
    reader = _Reader(raw)
    value = reader.read()
    reader.end()
    return value


def _objects(body, *, kinematics=False):
    data = memoryview(body)
    _require(10 <= len(data) <= MAX_BODY_BYTES and data[:6] == b"binary", "组件 binary 头或长度无效")
    end = len(data) - 4 - int.from_bytes(data[-4:], "little")
    _require(6 < end < len(data)-4, "组件类型表偏移无效")
    types = _decode(data[end:-4])
    _require(isinstance(types, dict) and 0 < len(types) <= 100_000, "组件类型表无效")
    objects = {}
    offset = 6
    while offset < end:
        size = int.from_bytes(data[offset:offset+4], "little")
        offset += 4
        _require(0 < size <= end-offset, "组件对象记录截断")
        reader = _Reader(data[offset:offset+size])
        offset += size
        _require(reader.array_size(reader.byte()) == 2, "组件对象记录无效")
        key = reader.read()
        _require(isinstance(key, str) and _GUID.fullmatch(key) and key not in objects
                 and isinstance(types.get(key), str), "组件 GUID 无效或重复")
        kind = types[key].rsplit(".", 1)[-1]
        extra = ()
        if kinematics and kind == "Joint":
            extra = _JOINT_FIELDS
        elif kinematics and kind in {"RobotManager", "ExternalJointsManager"}:
            extra = _MANAGER_FIELDS
        fields = {}
        objects[key] = kind, fields
        n = reader.array_size(reader.byte())
        _require(n <= 4096, "组件字段数量过多")
        for _ in range(n):
            entry = reader.read()
            _require(isinstance(entry, list) and len(entry) == 3 and isinstance(entry[0], str),
                     "组件字段记录无效")
            name, _, raw = entry
            if name in _FIELDS or name in extra:
                # Inherited properties can recur, but conflicting values are ambiguous.
                _require(isinstance(raw, memoryview) and fields.get(name, raw) == raw,
                         "组件字段类型无效或重复值冲突")
                fields[name] = raw
        reader.end()
    _require(len(objects) == len(types), "组件对象与类型表不一致")
    return objects


def _value(fields, name, default=None):
    return _decode(fields[name]) if name in fields else default


def _vertices(raw):
    # Marker 0x93 followed by [number of axes, vertex count, X... Y... Z...].
    reader = _Reader(raw)
    _require(reader.array_size(reader.byte()) == 3 and reader.read() == 3, "顶点维度无效")
    count = reader.read()
    _require(type(count) is int and 0 <= count <= _MAX_POINTS, "顶点数量越界")
    n = reader.array_size(reader.byte())
    _require(n == count*3, "顶点数量不符")
    # Homogeneous tagged floats can be viewed directly, without millions of Python objects.
    width = len(reader.data)-reader.pos
    if n and width in (9*n, 5*n):
        size = width//n - 1
        values = np.frombuffer(reader.take(width), dtype=[("tag", "u1"), ("xyz", f">f{size}")])
        _require(np.all(values["tag"] == (0xcb if size == 8 else 0xca)), "顶点浮点标记无效")
        coords = values["xyz"].astype(np.float64)
    else:
        coords = np.asarray([reader.read() for _ in range(n)])
        _require(coords.ndim == 1 and coords.dtype.kind in "fiu", "顶点数据类型无效")
    reader.end()
    return coords.reshape(3, count).T


def _indices(raw):
    reader = _Reader(raw)
    n = reader.array_size(reader.byte())
    _require(n % 3 == 0 and n <= 3*_MAX_POINTS and n <= len(raw)-reader.pos, "三角形数量无效")

    def integers():
        for _ in range(n):
            tag = reader.byte()
            if tag < 128:
                yield tag
            elif 0xcc <= tag <= 0xd3:
                size = 1 << ((tag - 0xcc) % 4)
                yield int.from_bytes(reader.take(size), "big", signed=tag >= 0xd0)
            else:
                raise WeldError("ERR_PACKAGE", "无效三角形索引")

    indices = np.fromiter(integers(), np.int64, count=n)
    reader.end()
    return indices.reshape(-1, 3)


def _geometry(objects, fields):
    key = _value(fields, "triangleMesh")
    _require(key in objects and objects[key][0] == "TriangleMesh", "triangleMesh 引用无效")
    mesh = objects[key][1]
    ref = _value(mesh, "ThisTriSet1")
    if ref is not None:
        _require(ref in objects and objects[ref][0] == "TriangleSet", "TriangleSet 引用无效")
        data = objects[ref][1]
        v, f = _vertices(data["VertexArray"]), _indices(data["VertexIndexArray"])
        if len(v) or len(f):
            return v, f
    # Some records are empty group nodes. Accept direct lists of XYZ/index triples too.
    vertices = _value(mesh, "allVertexList", [])
    triangles = _value(mesh, "allTriangleList", [])
    if not vertices and not triangles:
        return None
    return np.asarray(vertices), np.asarray(triangles)


def _matrix(fields):
    position = _value(fields, "position")
    if position is None:
        return np.eye(4)
    # Columns are contiguous. Translation occupies slots 12..14, already in mm.
    matrix = np.asarray(position)
    _require(matrix.shape == (16,) and matrix.dtype.kind in "fiu", "组件位姿维度无效")
    matrix = matrix.astype(float).reshape(4, 4).T
    _require(np.isfinite(matrix).all() and np.allclose(matrix[3], (0, 0, 0, 1))
             and abs(np.linalg.det(matrix[:3, :3])) > 1e-12, "组件位姿无效")
    return matrix


def _assemble(objects, groups=None):
    transforms = {None: np.eye(4)}

    def transform(key, depth=0):
        _require(depth <= _MAX_DEPTH, "部件父级循环或层级过深")
        if key not in transforms:
            kind, fields = objects[key]
            # World.position is the saved view. Only the model and its descendants
            # participate in physical assembly (including joint and frame objects).
            transforms[key] = np.eye(4) if kind == "World" else (
                transform(_value(fields, "parent"), depth+1) @ _matrix(fields))
        return transforms[key]

    vertices, triangles, colors = [], [], []
    vertex_count = triangle_count = 0
    for key, (kind, fields) in objects.items():
        if kind != "GeomTriangleMesh":
            continue
        # Ignore editing/picking meshes (grabmesh/hitmesh) and hidden workspace envelopes.
        part = _value(fields, "part")
        _require(part in objects and _value(objects[part][1], "geodata") == key, "几何与部件引用不一致")
        if _value(fields, "visible", True) is False:
            continue
        pair = _geometry(objects, fields)
        if pair is None:
            continue
        v, f = pair
        _require(v.ndim == f.ndim == 2 and v.shape[1] == f.shape[1] == 3 and len(v) and len(f)
                 and v.dtype.kind in "fiu" and f.dtype.kind in "iu" and np.isfinite(v).all()
                 and f.min() >= 0 and f.max() < len(v), "组件顶点非有限或三角形索引越界")
        triangle_count += len(f)
        _require(max(vertex_count+len(v), triangle_count) <= _MAX_POINTS, "组件网格超出容量上限")
        world = transform(part) @ _matrix(fields)
        xyz = v @ world[:3, :3].T + world[:3, 3]
        _require(np.isfinite(xyz).all(), "组件坐标变换溢出")
        if np.linalg.det(world[:3, :3]) < 0:
            f = f[:, ::-1]
        if groups is not None:
            groups.append((part, vertex_count, len(v), triangle_count-len(f), len(f)))
        vertices.append(xyz)
        triangles.append(f+vertex_count)
        vertex_count += len(v)
        material = _value(fields, "material")
        rgb = material[4:7] if isinstance(material, list) and len(material) >= 7 else [.58, .67, .76]
        _require(np.isfinite(rgb).all(), "材质数据无效")
        colors.append(np.broadcast_to(np.rint(np.clip(rgb, 0, 1)*255).astype(np.uint8), (len(f), 3)))
    _require(triangles, "组件没有可显示的三角网格")
    return trimesh.Trimesh(np.vstack(vertices), np.vstack(triangles), face_colors=np.vstack(colors),
                           process=False, metadata={"units": "mm", "mesh_count": len(triangles)})


def parse_mesh(body: bytes) -> trimesh.Trimesh:
    """Parse one uncompressed binary stream, without filesystem or network resolution."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            return _assemble(_objects(body))
    except WeldError:
        raise
    except (ValueError, TypeError, ArithmeticError, LookupError, RecursionError, struct.error) as exc:
        raise WeldError("ERR_PACKAGE", f"组件对象流无效 · {exc}") from exc


def _read_body(source):
    """Open exactly one bounded geometry member after verifying the entire ZIP directory."""
    try:
        if not isinstance(source, bytes):
            with Path(source).open("rb") as file:
                source = file.read(MAX_COMPONENT_BYTES+1)
        _require(len(source) <= MAX_COMPONENT_BYTES, "组件压缩包过大")
        with _checked_archive(source) as (archive, names):
            mains = [s for s in names if s.lower().endswith((".hecz", ".hemz"))]
            _require(len(mains) == 1, "需要唯一的 HECZ / HEMZ 主体")
            entry = archive.getinfo(mains[0])
            _require(entry.compress_type in (ZIP_STORED, ZIP_DEFLATED)
                     and 0 < entry.file_size <= MAX_BODY_BYTES, "主体压缩方式或大小无效")
            with archive.open(entry) as stream:
                data = stream.read(entry.file_size+1)
            _require(len(data) == entry.file_size, "组件主体截断")
        return data
    except (OSError, ValueError, RuntimeError, ArithmeticError, LookupError, struct.error) as exc:
        if isinstance(exc, WeldError) and exc.code == "ERR_PACKAGE":
            raise
        raise WeldError("ERR_PACKAGE", f"组件读取失败 · {exc}") from exc


def read_mesh(source: bytes | str | Path) -> trimesh.Trimesh:
    """Read the original static snapshot without interpreting any joint fields."""
    return parse_mesh(_read_body(source))


@dataclass(frozen=True)
class HeczJointInfo:
    name: str
    parent: str
    child: str
    kind: str
    axis: np.ndarray
    origin: np.ndarray
    lower: float
    upper: float
    joint_value: float
    max_velocity: float
    saved_pose: np.ndarray  # parent <- child at the saved value, including fixed axes

    @property
    def locked(self):
        return self.lower == self.upper


@dataclass(frozen=True)
class HeczLinkMesh:
    """One visible group, in static file order, expressed in its owning link frame."""
    link: str
    mesh: trimesh.Trimesh
    first_vertex: int
    first_face: int


@dataclass(frozen=True)
class HeczKinematics:
    name: str
    robot_type: str
    joints: tuple[HeczJointInfo, ...]
    link_meshes: tuple[HeczLinkMesh, ...]
    frame_chain: tuple[np.ndarray, ...]  # raw manager frames, including terminal flange
    flange: np.ndarray  # last link <- flange
    base_frame: np.ndarray  # CAD <- selected user base, not an extra link transform
    tool_frame: np.ndarray  # flange <- selected tool
    reset_joints: tuple[float, ...]
    warnings: tuple[str, ...]
    auxiliary_joints: int
    lock_info: tuple[float, ...]
    external_manager: str | None

    @property
    def active(self):
        return tuple(j for j in self.joints if not j.locked)

    @property
    def dof(self):
        return len(self.active)

    @property
    def joint_values(self):
        return tuple(j.joint_value for j in self.active)


def _rigid(matrix):
    r = matrix[:3, :3]
    _require(np.isfinite(matrix).all() and np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
             and np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0) and np.linalg.det(r) > 0,
             "关节坐标系必须为右手刚体变换")
    # CAD exports can retain tiny inversion residues (ABB J6: -1.08e-19).
    matrix[3] = [0., 0., 0., 1.]
    return matrix


def _frame(raw):
    _require(isinstance(raw, list) and len(raw) == 16, "关节坐标系维度无效")
    return _rigid(np.array(raw, dtype=float).reshape(4, 4).T)


def _relative(objects, key, stop=None):
    """Static file placement from stop to key, ignoring World camera coordinates."""
    result = np.eye(4)
    for _ in range(_MAX_DEPTH):
        if key == stop or (stop is None and objects[key][0] == "World"):
            return _rigid(result)
        kind, fields = objects[key]
        _require(kind != "World", "机器人关节并非串联")
        result = _matrix(fields) @ result
        key = _value(fields, "parent")
    raise WeldError("ERR_PACKAGE", "关节父级循环或过深")


def _manager_properties(manager):
    keys = {"JointsResetValue", "JointsResetValueIndex", "JointsLockInfo"}
    props = {k: _value(manager, k) for k in keys if k in manager}
    for item in _value(manager, "propertyDict", []) or []:
        if item[0] in keys:
            props[item[0]] = _decode(item[2][1])
    return props


def _joint(fields, parent, child, origin, saved_pose):
    kinds = {"Rotation": "revolute", "Translation": "prismatic"}
    kind = kinds[_value(fields, "jointType")]
    axis = _value(fields, "axis")
    if isinstance(axis, str):
        axis = np.eye(3)[{"X": 0, "Y": 1, "Z": 2}[axis.upper()]]
    axis = np.asarray(axis, dtype=float)
    _require(axis.shape == (3,) and np.isfinite(axis).all() and 1e-12 < np.linalg.norm(axis) < np.inf,
             "关节轴无效")
    params = [_value(fields, name) for name in
              ("minJointLimit", "maxJointLimit", "jointValue", "jointMaxVelocity")]
    _require(all(type(x) in (int, float) for x in params), "关节参数应为数值")
    lo, hi, value, speed = map(float, params)
    _require(np.isfinite([lo, hi, value, speed]).all() and lo <= hi and speed >= 0
             and lo-1e-7 <= value <= hi+1e-7 and max(abs(lo), abs(hi)) <= 1e7,
             "关节限位、初始值或速度无效")
    name = _value(fields, "partName") or _value(fields, "name") or child
    _require(isinstance(name, str) and len(name) <= 512, "关节名称无效")
    return HeczJointInfo(name, parent, child, kind, axis/np.linalg.norm(axis),
                         _rigid(origin), lo, hi, value, speed, _rigid(saved_pose))


def _bind_meshes(objects, ids, groups, mesh):
    # Invert the saved *posed* joint placements, not their zeroPosition values.
    owners = {key: (f"link_{i}", np.linalg.inv(_relative(objects, key)))
              for i, key in enumerate(ids, 1)}
    owners[None] = ("base_link", np.eye(4))
    result = []
    for part, start, count, face, n in groups:
        owner = part
        for _ in range(_MAX_DEPTH):
            if owner in owners:
                break
            owner = _value(objects[owner][1], "parent")
        link, inverse = owners[owner]
        vertices = mesh.vertices[start:start+count] @ inverse[:3, :3].T + inverse[:3, 3]
        local = trimesh.Trimesh(vertices, mesh.faces[face:face+n]-start, process=False,
                                face_colors=mesh.visual.face_colors[face:face+n].copy(),
                                metadata={"units": "mm"})
        result.append(HeczLinkMesh(link, local, start, face))
    return tuple(result)


def _kinematics(objects, mesh, groups):
    managers = [d for kind, d in objects.values() if kind == "RobotManager"
                and _value(d, "robotType") not in (None, "", "*NULL*") and _value(d, "joints")]
    if not managers:
        return None
    _require(len(managers) == 1, "组件包含多条机器人主链")
    manager = managers[0]
    _require(isinstance(_value(manager, "robotType"), str), "机器人类型无效")
    ids = _value(manager, "joints")
    _require(isinstance(ids, list) and 0 < len(ids) <= _MAX_DEPTH and len(set(ids)) == len(ids),
             "主链关节列表无效")
    warnings = []
    frames = tuple(_frame(x) for x in (_value(manager, "frameChain") or []))
    complete = len(frames) == len(ids)+1
    if not complete:
        warnings.append("frameChain 缺失或长度不符，采用父链与零位坐标系")
    root = _relative(objects, _value(manager, "root"))
    joints = []
    parent = "base_link"
    for i, key in enumerate(ids):
        kind, fields = objects[key]
        _require(kind == "Joint", "主链未引用关节")
        prefix = _relative(objects, _value(fields, "parent"), ids[i-1] if i else None)
        zero = _value(fields, "zeroPosition")
        recorded = (root @ frames[i] if i == 0 else frames[i]) if complete else None
        if zero is None:
            _require(recorded is not None or _value(fields, "jointValue") == 0, "关节零位缺失")
            origin = recorded if recorded is not None else prefix @ _matrix(fields)
            warnings.append(f"J{i+1} 缺失 zeroPosition")
        else:
            origin = prefix @ _frame(zero)
            if recorded is not None and not np.allclose(origin, recorded, atol=1e-6, rtol=0):
                warnings.append(f"J{i+1} frameChain 与父链不同，采用父链")
        joint = _joint(fields, parent, f"link_{i+1}", origin, prefix @ _matrix(fields))
        if joint.locked:
            warnings.append(f"{joint.name} 上下限相同，按固定轴处理")
        elif not joint.max_velocity:
            warnings.append(f"{joint.name} 最大速度为零，演示时保持不动")
        joints.append(joint)
        parent = joint.child

    flange_id = _value(manager, "flange")
    flange = _relative(objects, flange_id, ids[-1])
    if complete and not np.allclose(flange, frames[-1], atol=1e-6, rtol=0):
        warnings.append("frameChain 末帧与法兰不同，采用法兰对象")

    def selected_frame(name, stop):
        refs = _value(manager, name.lower()+"FrameList") or []
        if not refs:
            warnings.append(f"{name} 坐标系缺失，使用单位阵")
            return np.eye(4)
        i = _value(manager, f"current{name}Index", 0)
        _require(type(i) is int and 0 <= i < len(refs), "坐标系编号无效")
        return _relative(objects, refs[i], stop)

    props = _manager_properties(manager)
    resets = props.get("JointsResetValue") or []
    idx = props.get("JointsResetValueIndex", 0)
    reset = resets[idx] if 0 <= idx < len(resets) else [j.joint_value for j in joints]
    _require(len(reset) == len(joints) and np.isfinite(reset).all(), "关节复位值无效")
    active_reset = tuple(float(np.clip(q, j.lower, j.upper))
                         for j, q in zip(joints, reset) if not j.locked)
    auxiliary = sum(k == "Joint" for k, _ in objects.values()) - len(ids)
    if auxiliary:
        warnings.append(f"{auxiliary} 个辅助关节按保存姿态随主链刚性运动")
    model = objects[_value(manager, "part")][1]
    name = _value(model, "partName") or _value(manager, "robotType")
    _require(isinstance(name, str) and len(name) <= 512, "机器人名称无效")
    return HeczKinematics(name, _value(manager, "robotType"), tuple(joints),
                          _bind_meshes(objects, ids, groups, mesh), frames, flange,
                          selected_frame("Base", None), selected_frame("Tool", flange_id),
                          active_reset, tuple(warnings), auxiliary, tuple(props.get("JointsLockInfo") or []),
                          _value(manager, "externalJointsManager") or _value(manager, "ExternalJointsManager"))


def read_component(source: bytes | str | Path) -> tuple[trimesh.Trimesh, HeczKinematics | None]:
    """Decode once for a viewer that needs both the original mesh and the robot rig."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            objects = _objects(_read_body(source), kinematics=True)
            groups = []
            mesh = _assemble(objects, groups)
            return mesh, _kinematics(objects, mesh, groups)
    except WeldError:
        raise
    except (ValueError, TypeError, ArithmeticError, LookupError, RecursionError, struct.error) as exc:
        raise WeldError("ERR_PACKAGE", f"组件运动学记录无效 · {exc}") from exc


def read_kinematics(source: bytes | str | Path) -> HeczKinematics | None:
    """Return the manager-defined serial chain, or None for static machinery."""
    return read_component(source)[1]
