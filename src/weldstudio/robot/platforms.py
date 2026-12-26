"""Project-owned workshop fixtures, in millimetres with the bearing face at local Z=0."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import trimesh

from weldstudio.core.models import Fixture, WeldError

ENV_TABLE = "env_welding_table"
ENV_RISERS = "env_riser_blocks"
ENV_PEDESTAL = "env_robot_pedestal"
ENV_GANTRY = "env_gantry_frame"
GANTRY_TRACK = "gantry_track"
BOOM_RAIL_ID = "boom_rail_track"
ENV_PEDESTAL_1 = "env_robot_pedestal_1"
ENV_PEDESTAL_2 = "env_robot_pedestal_2"
GANTRY_TRACK_1 = "gantry_track_1"
GANTRY_TRACK_2 = "gantry_track_2"
DUAL_PEDESTALS = (ENV_PEDESTAL_1, ENV_PEDESTAL_2)
DUAL_TRACKS = (GANTRY_TRACK_1, GANTRY_TRACK_2)
DEFAULT_MIN_SADDLE_GAP_MM = 750.  # centre pitch: 650 mm saddle plus 100 mm clearance
SADDLE_HEIGHT = 140.
ENV_IDS = {ENV_TABLE, ENV_RISERS, ENV_PEDESTAL, ENV_GANTRY, *DUAL_PEDESTALS}
ENV_PATH_PREFIX = "assets/fixtures/env_"


@dataclass(frozen=True)
class PlatformPreset:
    id: str
    name: str
    category: str
    dims_summary: str
    description: str


PLATFORM_PRESETS = (
    PlatformPreset("table_compact", "紧凑焊接工作台", "工作台", "900 × 700 × 750 mm", "四腿厚钢台面，适合小型接头与工装。"),
    PlatformPreset("table_standard", "标准重型焊接工作台", "工作台", "1500 × 1200 × 750 mm",
                   "四根方管支腿、周边裙架与水平拉杆。加宽脚垫与机器人底座共面落地。"),
    PlatformPreset("table_heavy", "大型钢构 / 船舶组立平台", "工作台", "2400 × 1600 × 650 mm", "六腿加固框架，用于大型组立件。"),
    PlatformPreset("table_adaptive", "自适应焊接工作台", "工作台", "按工件外扩 250 mm / 侧",
                   "最小台面 900 × 700 mm。长边超过 1800 mm 时自动增加中间支腿。"),
    PlatformPreset("riser_blocks", "平行工件垫块 / 支撑条", "支撑", "成对，高 60 mm", "按工件宽度调整间距，台面随之下移 60 mm。"),
    PlatformPreset("robot_pedestal", "机器人落地钢制立柱底座", "底座", "按基座标高定高",
                   "底板、加筋立柱及安装法兰。净高不足时使用低矮钢板，最薄 60 mm。"),
    PlatformPreset("gantry_frame", "悬臂龙门倒挂工作站", "龙门", "按工件与导轨行程定跨距",
                   "落地双柱、加筋箱形横梁、直线导轨和倒挂六轴滑鞍。"),
)
_PRESETS = {p.id: p for p in PLATFORM_PRESETS}
_PRESETS["table_custom"] = PlatformPreset("table_custom", "自定义焊接工作台", "工作台", "自定义尺寸", "")
TABLE_LIMITS = ((500., 10000.), (500., 10000.), (300., 2000.))
_FIXED = {"table_compact": (900., 700., 750.), "table_standard": (1500., 1200., 750.),
          "table_heavy": (2400., 1600., 650.)}


def _box(size, center):
    return trimesh.creation.box(size).apply_translation(center)


def _compound(items):
    mesh = trimesh.util.concatenate(items)
    if not np.isfinite(mesh.vertices).all() or not mesh.is_volume:
        raise WeldError("ERR_GEOMETRY", "内置平台网格必须闭合且具有正体积")
    return mesh


def _table(width, depth, height):
    heavy = max(width, depth) > 1800
    top, post, foot = (65., 95., 24.) if heavy else (50., 74., 18.)
    parts = [_box((width, depth, top), (0, 0, -top/2))]
    x, y = width/2-post, depth/2-post
    xs = [-x, 0, x] if heavy and width >= depth else [-x, x]
    ys = [-y, 0, y] if heavy and depth > width else [-y, y]
    for a in xs:
        for b in ys:
            parts.append(_box((post, post, height-top-foot), (a, b, -(height+top-foot)/2)))
            parts.append(_box((post+42, post+42, foot), (a, b, -height+foot/2)))
    # Perimeter skirt and lower braces terminate at the faces of the posts.
    for z, h, t in [(-top-44, 88, 46), (-height*.72, 48, 32)]:
        for b in (-y, y):
            for left, right in zip(xs, xs[1:]):
                parts.append(_box((right-left-post, t, h), ((left+right)/2, b, z)))
        for a in (-x, x):
            for front, back in zip(ys, ys[1:]):
                parts.append(_box((t, back-front-post, h), (a, (front+back)/2, z)))
    return _compound(parts)


def _risers(length=500., span=300.):
    width = min(80., span*.23)
    return _compound([_box((length, width, 60), (0, side*span*.28, -30)) for side in (-1, 1)])


def _pedestal(height, flange=320.):
    if not np.isfinite(height) or height <= 0:
        raise WeldError("ERR_GEOMETRY", "机器人底座高度无效")
    foot = flange+70
    if height <= 120:
        return _box((foot, foot, height), (0, 0, -height/2))
    post = flange*.57
    parts = [_box((foot, foot, 40), (0, 0, -height+20)),
             _box((post, post, height-72), (0, 0, -(height-8)/2)),
             _box((flange, flange, 32), (0, 0, -16))]
    # Four triangular web plates, each a closed triangular prism.
    bottom = -height+40
    section = [(post/2, bottom), (foot/2-18, bottom), (post/2, bottom+min(300., .78*(height-72)))]
    rib = trimesh.convex.convex_hull(np.array([(x, y, z) for y in (-10., 10.) for x, z in section]))
    for i in range(4):
        parts.append(rib.copy().apply_transform(trimesh.transformations.rotation_matrix(i*np.pi/2, [0, 0, 1])))
    return _compound(parts)


def gantry_frame(half_span, height, stroke, *, dual=False):
    """Floor datum at z=0. The two runners contact the top of the moving saddle."""
    if height < 700 or half_span < stroke/2+600:
        raise WeldError("ERR_GEOMETRY", "龙门高度或端部安全空间不足")
    beam = height+42
    width, depth = (540, 340) if dual else (400, 260)
    parts = [_box((2*half_span+220, width, depth), (0, 0, beam+depth/2))]
    for side in (-1, 1):
        x = side*half_span
        parts.extend([_box((420, 640, 42), (x, 0, 21)),
                      _box((216, 300, beam-42), (x, 0, (beam+42)/2)),
                      _box((2*half_span-216, 62, 42), (0, side*138, height+21)),
                      _box((54, 220, 100), (side*(stroke/2+410), 0, beam-50))])
        corners = [(x-side*108, beam), (x-side*108, beam-320), (x-side*388, beam)]
        parts.append(trimesh.convex.convex_hull(np.array(
            [(a, y, z) for y in (-42., 42.) for a, z in corners])))
    return _compound(parts)


def gantry_saddle(*, heavy=False):
    # Local +Z is the rail direction, local -X is world up.
    # The KR120 bolt circle needs a wider load-spreading plate, not a taller slide.
    cap = (30, 1040, 1040) if heavy else (30, 460, 560)
    return _compound([_box((40, 610, 650), (-20, 0, 0)),
                      _box((70, 390, 490), (-75, 0, 0)),
                      _box(cap, (15-SADDLE_HEIGHT, 0, 0))])


def visible_bounds(parts, geometries):
    boxes = []
    for part in parts:
        if part.visible:
            if part.id not in geometries:
                raise WeldError("ERR_REFERENCE", f"{part.name} 缺少几何数据")
            bounds = np.asarray(geometries[part.id].world_mesh(part).bounds)
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
                raise WeldError("ERR_GEOMETRY", f"{part.name} 包围盒无效")
            boxes.extend(bounds)
    if not boxes:
        raise WeldError("ERR_REFERENCE", "请先导入至少一个可见工件")
    return np.min(boxes, axis=0), np.max(boxes, axis=0)


def table_dimensions(preset_id, extent=(0., 0.), custom_table_mm=None):
    if preset_id in ("custom", "table_custom"):
        try:
            dims = tuple(map(float, custom_table_mm))
        except (TypeError, ValueError, OverflowError):
            dims = ()
        if len(dims) != 3 or any(not lo <= d <= hi for d, (lo, hi) in zip(dims, TABLE_LIMITS)):
            raise WeldError("ERR_GEOMETRY", "自定义台面长宽须在 500–10000 mm，高在 300–2000 mm")
        return dims
    if preset_id in _FIXED:
        return _FIXED[preset_id]
    if preset_id in ("adaptive", "table_adaptive"):
        width, depth = np.maximum([900., 700.], np.ceil(np.asarray(extent[:2])+500))
        return float(width), float(depth), 650. if max(width, depth) > 2200 else 750.
    raise WeldError("ERR_REFERENCE", f"未知工作台预设 {preset_id}")


def mesh_for_preset(preset_id, *, geometries=None, parts=None, pedestal_height=None):
    """Build library preview geometry, using representative dimensions without a project."""
    if preset_id == "riser_blocks":
        return _risers()
    if preset_id == "gantry_frame":
        return gantry_frame(2400., 2100., 3000.)
    if preset_id == "robot_pedestal":
        return _pedestal(500. if pedestal_height is None else float(pedestal_height))
    extent = np.array([700., 300.])
    if parts is not None:
        lo, hi = visible_bounds(parts, geometries or {})
        extent = hi-lo
    return _table(*table_dimensions(preset_id, extent))


@lru_cache(maxsize=8)
def render_preset_thumbnail(preset_id):
    """Render the actual mesh with depth testing. Cache PNG bytes, never a live VTK context."""
    import pyvista as pv
    from PySide6.QtCore import QByteArray, QBuffer, QIODevice
    from PySide6.QtGui import QImage

    mesh = mesh_for_preset(preset_id)
    plot = pv.Plotter(off_screen=True, window_size=(960, 600))
    try:
        data = pv.wrap(mesh)
        plot.set_background("#f4f7fb")
        plot.add_mesh(data, color="#69829b", ambient=.34, diffuse=.68, specular=.18)
        plot.add_mesh(data.extract_feature_edges(feature_angle=40), color="#31475c", line_width=1.6)
        plot.enable_parallel_projection()
        plot.view_vector((1., -1.6, .88), viewup=(0, 0, 1))
        plot.reset_camera()
        plot.camera.zoom(1.13)
        rgb = np.ascontiguousarray(plot.screenshot(return_img=True)[:, :, :3])
        png = QByteArray()
        stream = QBuffer(png)
        stream.open(QIODevice.WriteOnly)
        image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
        if not image.save(stream, "PNG"):
            raise WeldError("ERR_GEOMETRY", "平台预览失败")
        return bytes(png)
    finally:
        plot.close()


def _base_datum(project, kin, robot=None):
    robot = robot or (kin.model if kin is not None else next(iter(project.robots)))
    base = np.reshape(robot.base_matrix, (4, 4))
    if kin is None and robot.urdf_file not in project.assets:
        return base[:3, 3], 320.
    if kin is None:
        from .loader import load_robot
        kin = load_robot(robot, project.assets)
    meshes = kin.collision_meshes.get(kin.links[0], ())
    if not meshes:
        return base[:3, 3], 320.
    vertices = np.vstack([m.vertices for m in meshes]) @ base[:3, :3].T
    z = float(vertices[:, 2].max() if base[2, 2] < 0 else vertices[:, 2].min())
    rim = vertices[abs(vertices[:, 2]-z) <= 1.]
    flange = max(240., 2*np.ceil(abs(rim[:, :2]).max()+12))
    return base[:3, 3]+[0, 0, z], float(flange)


def _fixture(key, preset, mesh, xyz, holds=()):
    path = f"assets/fixtures/{key}.stl" if key in DUAL_PEDESTALS else f"{ENV_PATH_PREFIX}{preset}.stl"
    placement = np.eye(4)
    placement[:3, 3] = xyz
    # STL uses float32. Carry the rounding residual at the near-zero top surface
    # and compensate in the double-precision placement, keeping both datums exact.
    bottom = mesh.bounds[0, 2]
    residual = float(np.float32(bottom))-bottom
    if residual:
        mesh.apply_translation([0, 0, residual])
        placement[2, 3] -= residual
    fixture = Fixture(_PRESETS[preset].name, holds, {"kind": "mesh", "path": path},
                      tuple(placement.ravel().tolist()), key)
    return fixture, mesh.export(file_type="stl")


STD_BEARING_FIXTURES = (
    "std_scene_zhongke_table",
    "std_scene_boom_fixture_left",
    "std_scene_boom_fixture_right",
)


def is_standard_support(fixture):
    return (fixture.id in STD_BEARING_FIXTURES and fixture.envelope.get("kind") == "mesh"
            and fixture.envelope.get("path") == f"assets/fixtures/{fixture.id}.stl")


def rests_on_surface(bounds, support):
    lo, hi = bounds
    flo, fhi = support
    return (abs(lo[2]-fhi[2]) <= 1e-5 and np.all(hi[:2] >= flo[:2]) and np.all(lo[:2] <= fhi[:2]))


def is_platform(fixture):
    """Reserved IDs alone must not exempt a custom obstacle from collision checks."""
    if fixture.id not in ENV_IDS or fixture.envelope.get("kind") != "mesh":
        return False
    path = fixture.envelope.get("path")
    if fixture.id == ENV_TABLE:
        return any(path == f"{ENV_PATH_PREFIX}{p}.stl" for p in _PRESETS if p.startswith("table_"))
    return path == f"assets/fixtures/{fixture.id}.stl"


def cleanup_env_assets(project):
    used = {f.envelope.get("path") for f in project.fixtures}
    paths = {f"{ENV_PATH_PREFIX}{preset}.stl" for preset in _PRESETS}
    paths.update(f"assets/fixtures/{key}.stl" for key in DUAL_PEDESTALS)
    for path in paths:
        if path not in used:
            project.assets.pop(path, None)


def build_stable_workcell(project, geometries, *, kin=None, table_preset="adaptive",
                          add_pedestal=True, add_risers=False, custom_table_mm=None, anchor=None):
    if len(project.robots) > 1 and (add_pedestal or any(p.id in DUAL_TRACKS for p in project.positioners)):
        raise WeldError("ERR_REFERENCE", "请通过双臂工作站向导调整双机平台")
    track = next((p for p in project.positioners if p.id == GANTRY_TRACK and p.carries_robot), None)
    if track:
        from .layout import bearing_surface, place_gantry_inverted_workcell
        surface = bearing_surface(project)
        pose = np.reshape(track.placement, (4, 4))
        lateral = pose[:2, 1] @ (pose[:2, 3]-surface.center_xy)
        return place_gantry_inverted_workcell(
            project, geometries, kin, table_preset=table_preset, custom_table_mm=custom_table_mm,
            add_risers=add_risers, gantry_stroke_mm=float(np.ptp(track.axes[0].limit)),
            gantry_lateral_mm=lateral, gantry_height_mm=pose[2, 3]-surface.top_z+SADDLE_HEIGHT,
            anchor=anchor if anchor is not None else (*surface.center_xy, surface.top_z))
    parts = [p for p in project.parts if p.visible]
    lo, hi = visible_bounds(parts, geometries) if project.parts else (np.zeros(3), np.zeros(3))
    extent = hi-lo
    cx, cy, bearing = (*((lo+hi)[:2]/2), lo[2]) if anchor is None else anchor
    if table_preset in ("adaptive", "custom"):
        table_preset = "table_"+table_preset
    width, depth, height = table_dimensions(table_preset, extent, custom_table_mm)
    top_z = float(bearing)-(60. if add_risers else 0.)
    floor = top_z-height
    pedestal = None
    items = []
    if add_pedestal and project.robots:
        # The cell editor can pair the live mesh chain with a staged base edit.
        robot, = project.robots
        xyz, flange = _base_datum(project, kin, robot)
        floor = min(floor, float(xyz[2])-60.)
        height = top_z-floor
        pedestal = dict(height_mm=float(xyz[2])-floor, robot_bottom_z=float(xyz[2]), floor_z=floor,
                        foot_width_mm=flange+70)
        items.append(_fixture(ENV_PEDESTAL, "robot_pedestal", _pedestal(pedestal["height_mm"], flange), xyz))
    held = tuple(p.id for p in parts) if abs(lo[2]-bearing) <= 1e-6 else ()
    pad_dims = None
    if add_risers:
        length, span = (max(100., extent[0]+40), max(1., extent[1])) if parts else (500., 140.)
        pad_dims = (min(width-60, length), min(depth-40, span))
        pads = _risers(*pad_dims)
        items.append(_fixture(ENV_RISERS, "riser_blocks", pads, (cx, cy, bearing), held))
    items.append(_fixture(ENV_TABLE, table_preset, _table(width, depth, height),
                          (cx, cy, top_z), () if add_risers else held))
    # Finish all mesh generation before publishing any changes to the project.
    keep = [f for f in project.fixtures if not is_platform(f)]
    if any(f.id in ENV_IDS for f in keep):
        raise WeldError("ERR_REFERENCE", "自定义夹具占用了工作环境的保留 ID")
    fixtures = {f.id: f for f, _ in reversed(items)}
    assets = {f.envelope["path"]: data for f, data in items}
    shared = assets.keys() & {f.envelope.get("path") for f in keep}
    if any(project.assets.get(path) != assets[path] for path in shared):
        raise WeldError("ERR_ASSET_PATH", "自定义夹具引用了同名平台资产")
    project.fixtures[:] = [*keep, *fixtures.values()]
    project.assets.update(assets)
    cleanup_env_assets(project)
    return dict(table=fixtures[ENV_TABLE], risers=fixtures.get(ENV_RISERS), pedestal_fixture=fixtures.get(ENV_PEDESTAL),
                table_dims_mm=(width, depth, height), riser_dims_mm=pad_dims,
                floor_z=floor, top_z=top_z, pedestal=pedestal)


def mount_platform_preset(project, geometries, preset_id, *, kin=None):
    if preset_id not in _PRESETS:
        raise WeldError("ERR_REFERENCE", f"未知平台预设 {preset_id}")
    if preset_id == "gantry_frame":
        from .layout import place_gantry_inverted_workcell
        return place_gantry_inverted_workcell(project, geometries, kin)
    if preset_id == "robot_pedestal" and not project.robots:
        raise WeldError("ERR_REFERENCE", "请先装配工作站机器人")
    existing = {f.id: f for f in project.fixtures}
    if preset_id == "robot_pedestal" and ENV_GANTRY in existing:
        raise WeldError("ERR_REFERENCE", "请用工作站向导切换到地面立柱构型")
    table = "table_adaptive"
    if ENV_TABLE in existing:
        path = existing[ENV_TABLE].envelope.get("path")
        table = next((p for p in _PRESETS if p.startswith("table_") and path == f"{ENV_PATH_PREFIX}{p}.stl"), table)
    preset = preset_id if preset_id.startswith("table_") else table
    dims = None
    if preset == "table_custom" and ENV_TABLE in existing:
        from weldstudio.collision.scene import _fixture_mesh
        dims = _fixture_mesh(existing[ENV_TABLE], project.assets).extents
    return build_stable_workcell(project, geometries, kin=kin, table_preset=preset, custom_table_mm=dims,
                                 add_risers=preset_id == "riser_blocks" or ENV_RISERS in existing)
