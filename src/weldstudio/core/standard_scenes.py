"""Standard validation scenes (Zhongke v1 workcell & Boom/Stick multi-rail cell).

Pure core/data module with zero Qt/VTK dependency. Large CAD files and pre-meshed
binary STL caches live under assets/standard_scenes/ (Git-ignored) and are discovered
at runtime in both source checkouts and frozen PyInstaller distributions.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

import numpy as np

from weldstudio import EXAMPLES, resource_root
from weldstudio.core.models import (
    Fixture,
    Positioner,
    PositionerAxis,
    Project,
    RobotModel,
    WeldError,
)
from weldstudio.core.project_io import load_project
from weldstudio.robot.layout import RAIL_AXIS
from weldstudio.robot.loader import load_robot
from weldstudio.robot.mount import component_station, replace_arm, torch_mount
from weldstudio.robot.platforms import (
    BOOM_RAIL_ID, ENV_IDS, SADDLE_HEIGHT, _base_datum, build_stable_workcell, cleanup_env_assets,
    is_platform, is_standard_support,
    rests_on_surface, table_dimensions, visible_bounds,
)
from weldstudio.robot.robot_lib import iaii_cas_root

STD_PREFIX = "std_scene_"



@dataclass(frozen=True)
class StandardSceneSpec:
    id: str
    name: str
    summary: str
    description: str
    folder: Path
    manifest: dict


def standard_scenes_root(root=None) -> Path:
    if root is not None:
        return Path(root).expanduser()
    env = os.environ.get("WELDSTUDIO_STANDARD_SCENES_DIR")
    if env:
        return Path(env).expanduser()
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        external = exe_dir / "assets" / "standard_scenes"
        if external.is_dir():
            return external
        return Path(getattr(sys, "_MEIPASS", exe_dir)) / "assets" / "standard_scenes"
    return resource_root() / "assets" / "standard_scenes"


def _finite(x):
    return type(x) in (int, float) and -sys.float_info.max <= x <= sys.float_info.max


def _vector3(value, *, positive=False):
    return (isinstance(value, list) and len(value) == 3 and
            all(_finite(x) and (not positive or x > 0) for x in value))


def list_standard_scenes(root=None) -> list[StandardSceneSpec]:
    base = standard_scenes_root(root)
    if not base.is_dir():
        return []
    specs = []
    meta_map = {
        "zhongke_v1": (
            "1500×1500×645 工作台 + 1050×1050×700 底座 + 6轴机器人",
            "基于真实《工作台.stp》《机器人底座图纸.step》《焊枪.STEP》预缓存构建，"
            "工作台顶面精确锚定 WCS Z=0，底座共面落地 Z=-645 mm，可直接导入任意工件做 F6/F8 算法验证。",
        ),
        "zhongke_v1_large": (
            "自适应大型焊接台 (≥3000×1400) + X轴重型行走地轨 + 中科 1.0 KR 70 R2100-2",
            "针对超出 1500×1500 标准台面的中大型船舶/钢构构件，保留中科 1.0 正装人体工学姿态，"
            "将真实中科 1.0 (KUKA KR 70 R2100-2) 6 轴机器人架设在 X 轴重型行走地轨滑台上，"
            "配自适应重型焊接大平台（与中科 1.0 共用 Z=-645 mm 地面），支持 2 m ~ 6 m 超长件自动分区行走与全流程 F6/F8 验证。",
        ),
        "boom_stick_cell": (
            "动臂斗杆多导轨总装（5 大子装 + 4.4 m 平行地轨机器人）",
            "基于《动臂斗杆总图.stp》(ZONGTU_ASM) 按 XCAF 拆分的 5 大真实导轨/夹具子装配"
            "（已由 Y-up 归正为 Z-up，左右夹具顶面锚定 Z=0、地面 Z=-1509.4 mm），保留原 RM3 子装，增设 4.4 m 平行地轨承载 6 轴焊接机器人。",
        ),
    }
    for folder_name in ("zhongke_v1", "boom_stick_cell"):
        folder = base / folder_name
        mf = folder / "manifest.json"
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or data.get("id") != folder_name:
            continue
        records = data.get("components" if folder_name == "zhongke_v1" else "subassemblies")
        if not isinstance(records, dict) or not all(isinstance(r, dict) and
                all(isinstance(r.get(k), str) for k in ("title", "stl")) for r in records.values()):
            continue
        if folder_name == "zhongke_v1":
            if not all(_vector3(records.get(key, {}).get("extents_mm"), positive=True)
                       for key in ("table", "pedestal")):
                continue
        else:
            ref = records.get("kuka_kr35_ref")
            if ref is not None and not all(_vector3(ref.get(k)) for k in ("bounds_min", "bounds_max")):
                continue
            if "cell_extents_mm" in data and not _vector3(data["cell_extents_mm"], positive=True):
                continue
            floor = data.get("floor_z_mm", -1509.403)
            if not _finite(floor):
                continue
        names = [r.get(k) for r in records.values() for k in ("step", "stl")] + [data.get("step")]
        if any(not isinstance(n, str) or Path(n).name != n or n in (".", "..") or ":" in n
               or "/" in n or chr(92) in n or chr(0) in n or (folder / n).is_symlink()
               for n in names if n is not None):
            continue
        sid = folder_name
        summary, desc = meta_map.get(sid, ("标准验证场景", ""))
        specs.append(StandardSceneSpec(
            id=sid,
            name=str(data.get("name") or sid),
            summary=summary,
            description=desc,
            folder=folder,
            manifest=data,
        ))
        if sid == "zhongke_v1":
            lg_summary, lg_desc = meta_map["zhongke_v1_large"]
            specs.append(StandardSceneSpec(
                id="zhongke_v1_large",
                name="中科 1.0 大型地轨焊接工作站",
                summary=lg_summary,
                description=lg_desc,
                folder=folder,
                manifest=data,
            ))
    return specs


def list_standard_scene_files(root=None) -> list[tuple[str, str, Path]]:
    """Return (scene_label, display_title, path) for raw STEP and cached STL assets."""
    items = []
    for spec in list_standard_scenes(root):
        if spec.id == "zhongke_v1":
            for key, info in spec.manifest.get("components", {}).items():
                step = spec.folder / (info.get("step") or "")
                stl = spec.folder / info["stl"]
                if stl.is_file():
                    items.append((spec.name, f"{info['title']}（秒开 STL）", stl))
                if step.is_file():
                    items.append((spec.name, f"{info['title']}（原始 STEP）", step))
        elif spec.id == "boom_stick_cell":
            step_name = spec.manifest.get("step")
            if step_name and (spec.folder / step_name).is_file():
                items.append((spec.name, "动臂斗杆总图（原始总装 STEP · 84 MB）", spec.folder / step_name))
            for key, info in spec.manifest.get("subassemblies", {}).items():
                stl = spec.folder / info["stl"]
                if stl.is_file():
                    items.append((spec.name, f"{info['title']}（Z-up 子装 STL）", stl))
    return items


def _default_robot_path(preferred_relpaths):
    lib = iaii_cas_root() / "components" / "Robot"
    if lib.is_dir():
        for rel in preferred_relpaths:
            candidate = lib / rel
            if candidate.is_file():
                return candidate
    return "weld6_demo"


def zhongke_urdf_dir(root=None) -> Path:
    return standard_scenes_root(root) / "zhongke_v1" / "urdf"


def has_zhongke_urdf(root=None):
    """Check availability without loading robot meshes whenever the wizard opens."""
    folder = zhongke_urdf_dir(root)
    return ((folder / "robot.json").is_file() and (folder / "zhongke_kr70_r2100.urdf").is_file()
            and (folder / "meshes").is_dir())


def load_zhongke_urdf_assets(root=None):
    """Load the kinematic 6-axis 中科 1.0 (KUKA KR 70 R2100-2) URDF robot if prepared."""
    folder = zhongke_urdf_dir(root)
    meta_path = folder / "robot.json"
    urdf_path = folder / "zhongke_kr70_r2100.urdf"
    mesh_dir = folder / "meshes"
    if not has_zhongke_urdf(root):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        urdf_rel = meta["urdf_file"]
        home = meta["joint_zeros"]
        if (urdf_rel != "assets/robots/zhongke_kr70_r2100/zhongke_kr70_r2100.urdf"
                or not isinstance(meta["name"], str) or not meta["name"].strip()
                or not isinstance(home, list) or len(home) != 6
                or not all(_finite(x) for x in home)):
            raise ValueError
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise WeldError("ERR_MISSING_ASSET", "中科 1.0 机器人缓存 robot.json 无效，请重新准备模型") from exc
    prefix = urdf_rel.rpartition("/")[0]
    assets = {urdf_rel: urdf_path.read_bytes()}
    for stl in sorted(mesh_dir.glob("*.stl")):
        assets[f"{prefix}/meshes/{stl.name}"] = stl.read_bytes()
    model = RobotModel(meta["name"], urdf_rel, joint_zeros=tuple(meta["joint_zeros"]))
    return model, assets


def _mount_robot(project, source, base_matrix, *, root=None):
    if source == "zhongke_kr70_r2100":
        loaded = load_zhongke_urdf_assets(root)
        if loaded is None:
            raise WeldError("ERR_MISSING_ASSET", "未找到中科 1.0 URDF 运动学模型")
        model, assets = loaded
        model.base_matrix = tuple(float(x) for x in base_matrix)
        tcp = torch_mount(project.cell)
        updated = replace_arm(project, model, assets, tcp)
        kin = load_robot(updated.robots[0], updated.assets)
        return updated, kin
    if source == "weld6_demo" or source is None:
        template = load_project(EXAMPLES / "demo_mvp2_cell.weldproj")
        model = deepcopy(template.robots[0])
        model.base_matrix = tuple(float(x) for x in base_matrix)
        tcp = torch_mount(project.cell)
        updated = replace_arm(project, model, template.assets, tcp)
        kin = load_robot(updated.robots[0], updated.assets)
        return updated, kin
    path = Path(source)
    data = path.read_bytes()
    updated, kin = component_station(
        project, path.name, data, base_matrix=tuple(float(x) for x in base_matrix)
    )
    return updated, kin


def _clear_scene_fixtures(project):
    if len(project.robots) > 1:
        raise WeldError("ERR_REFERENCE", "标准场景为单臂工作站，请先移除多余机器人或清空工作站")
    removed_paths = set()
    kept = []
    for f in project.fixtures:
        if f.id in ENV_IDS and not is_platform(f):
            raise WeldError("ERR_REFERENCE", "自定义夹具占用了平台保留编号")
        if f.id.startswith(STD_PREFIX) and f.envelope.get("path") != f"assets/fixtures/{f.id}.stl":
            raise WeldError("ERR_REFERENCE", "自定义夹具占用了标准场景保留编号")
        if is_platform(f) or f.id.startswith(STD_PREFIX):
            p = f.envelope.get("path")
            if p:
                removed_paths.add(p)
        else:
            kept.append(f)
    project.fixtures[:] = kept
    for path in removed_paths:
        if not any(f.envelope.get("path") == path for f in project.fixtures):
            project.assets.pop(path, None)
    cleanup_env_assets(project)


def _add_stl_fixture(project, fid, name, stl_path: Path, xyz=(0., 0., 0.), holds=(), *, mesh=None):
    asset_path = f"assets/fixtures/{fid}.stl"
    data = stl_path.read_bytes() if mesh is None else mesh.export(file_type="stl")
    if asset_path in project.assets and project.assets[asset_path] != data:
        raise WeldError("ERR_ASSET_PATH", "标准场景与已有夹具资产重名")
    placement = np.eye(4)
    placement[:3, 3] = xyz
    fixture = Fixture(
        name=name,
        holds=tuple(holds),
        envelope={"kind": "mesh", "path": asset_path},
        placement=tuple(placement.ravel().tolist()),
        id=fid,
    )
    project.assets[asset_path] = data
    project.fixtures.append(fixture)
    return fixture


def _seat_parts(project, geometries):
    from weldstudio.robot.layout import _bounds
    for fixture in project.fixtures:
        if not is_standard_support(fixture):
            continue
        support = _bounds(project, fixture)
        fixture.holds = tuple(p.id for p in project.parts if p.visible and geometries and p.id in geometries
                              and rests_on_surface(geometries[p.id].world_mesh(p).bounds, support))


def build_zhongke_v1_workcell(project: Project, geometries=None, *, root=None, robot_source=None):
    """Build the Zhongke 1.0 real welding workcell (1500x1500 table + 700mm pedestal + 6-axis arm)."""
    spec = next((s for s in list_standard_scenes(root) if s.id == "zhongke_v1"), None)
    if spec is None:
        raise WeldError("ERR_REFERENCE", "未找到中科 1.0 标准场景缓存，请先运行 scripts/prepare_standard_scenes.py")
    comps = spec.manifest["components"]
    table_stl = spec.folder / comps["table"]["stl"]
    pedestal_stl = spec.folder / comps["pedestal"]["stl"]
    if not table_stl.is_file() or not pedestal_stl.is_file():
        raise WeldError("ERR_MISSING_ASSET", "中科 1.0 标准场景 STL 文件缺失")

    candidate = deepcopy(project)
    _clear_scene_fixtures(candidate)
    # Remove any old gantry/boom tracks so this is a clean floor-mounted station.
    candidate.positioners = [p for p in candidate.positioners if p.id != BOOM_RAIL_ID and p.carries_robot is None]
    # Medium-heavy arc torch envelope consistent with real 焊枪.STEP dimensions.
    candidate.cell.length_mm = 260.0
    candidate.cell.nozzle_radius_mm = 9.0
    candidate.cell.body_radius_mm = 20.0
    candidate.cell.stickout_clearance_mm = 18.0

    table_h = float(comps["table"]["extents_mm"][2])       # 645.0 mm
    table_depth = float(comps["table"]["extents_mm"][1])   # 1500.0 mm
    ped_h = float(comps["pedestal"]["extents_mm"][2])      # 700.0 mm
    ped_depth = float(comps["pedestal"]["extents_mm"][1])  # 1050.0 mm

    # Place pedestal in front of table (-Y), coplanar with table floor Z = -table_h.
    ped_y = -(table_depth / 2.0 + ped_depth / 2.0 + 150.0)
    ped_top_z = ped_h - table_h  # +55.0 mm when table_h=645, ped_h=700
    # Clear the 7.5 mm under-flange base locator studs so base_link does not falsely collide with pedestal top.
    robot_mount_z = ped_top_z + 8.0

    # Robot base faces +Y toward table center (X_robot -> +Y_world, Y_robot -> -X_world, Z -> +Z).
    base = np.array([
        [0., -1., 0., 0.],
        [1.,  0., 0., ped_y],
        [0.,  0., 1., robot_mount_z],
        [0.,  0., 0., 1.],
    ])
    src = robot_source or (
        "zhongke_kr70_r2100" if has_zhongke_urdf(root) else _default_robot_path([
            Path("ABB") / "IRB2600-20_1.65.hecz",
            Path("Fanuc") / "arcMate_120iC10L.hecz",
            Path("KUKA") / "KR120_R2500_pro.hecz",
        ])
    )
    candidate, kin = _mount_robot(candidate, src, base.ravel(), root=root)

    _add_stl_fixture(candidate, f"{STD_PREFIX}zhongke_table", "中科标准焊接工作台 (1500×1500×645)",
                     table_stl, (0., 0., 0.))
    _add_stl_fixture(candidate, f"{STD_PREFIX}zhongke_pedestal", "中科机器人钢制底座 (1050×1050×700)",
                     pedestal_stl, (0., ped_y, ped_top_z))

    _seat_parts(candidate, geometries)
    if candidate.name == "未命名工程":
        candidate.name = "中科 1.0 标准焊接工作站"

    return dict(
        project=candidate,
        kin=kin,
        scene_id="zhongke_v1",
        scene_name=spec.name,
        floor_z=-table_h,
        table_dims_mm=tuple(comps["table"]["extents_mm"]),
        pedestal_dims_mm=tuple(comps["pedestal"]["extents_mm"]),
        robot_name=kin.model.name,
    )


def build_boom_stick_workcell(project: Project, geometries=None, *, root=None,
                              include_ref_robot=False, robot_source=None):
    """Build the Z-up Boom/Stick multi-rail welding workcell (5 real subassemblies + rail robot)."""
    spec = next((s for s in list_standard_scenes(root) if s.id == "boom_stick_cell"), None)
    if spec is None:
        raise WeldError("ERR_REFERENCE", "未找到动臂斗杆总图标准场景缓存，请先运行 scripts/prepare_standard_scenes.py")
    subs = spec.manifest["subassemblies"]
    required_keys = ("right_base_track", "left_base_track", "main_rail_rm3", "fixture_left", "fixture_right")
    for k in required_keys:
        if k not in subs or not (spec.folder / subs[k]["stl"]).is_file():
            raise WeldError("ERR_MISSING_ASSET", f"动臂斗杆标准场景缺少子装 {k}")

    candidate = deepcopy(project)
    _clear_scene_fixtures(candidate)
    candidate.positioners = [p for p in candidate.positioners if p.id != BOOM_RAIL_ID and p.carries_robot is None]
    candidate.cell.length_mm = 260.0
    candidate.cell.nozzle_radius_mm = 9.0
    candidate.cell.body_radius_mm = 20.0
    candidate.cell.stickout_clearance_mm = 18.0

    import trimesh

    def cached_mesh(key):
        return trimesh.load(spec.folder / subs[key]["stl"], file_type="stl", process=False)

    floor = float(spec.manifest.get("floor_z_mm", -1509.403))
    rail_y = -130.
    top = floor + 1000.
    slide_z = top - SADDLE_HEIGHT
    # The original RM3 export already contains a stationary column/carriage.
    # Keep every triangle. Install a separate parallel guide for the wider KR120
    # in the aisle between that column and the workholding heads.
    rm3 = cached_mesh("main_rail_rm3")
    rm3_dz = floor-rm3.bounds[0, 2]
    rm3.apply_translation((0., 0., rm3_dz))
    bed = _floor_rail_mesh(5600., 760., slide_z-.25, floor).apply_translation((0., rail_y, 0.))
    low = rm3.triangles[rm3.triangles[:, :, 2].min(axis=1) <= bed.bounds[1, 2]]
    shift_y = min(-800., bed.bounds[0, 1]-200.-low[:, :, 1].max())
    rm3.apply_translation((0., shift_y, 0.))
    # The two fixed beds are separated in Y at every height below the new rails.
    # They form one fixed assembly in the portable project.
    fixed = trimesh.util.concatenate([rm3, bed])
    bounds = [fixed.bounds]

    # The two clamping heads mate along X. Measure the innermost face of each
    # upright in the clamp's Z band (the wider floor feet do not set this datum).
    offsets = {"main_rail_rm3": (0., 0., 0.)}
    for side, sign in (("left", 1.), ("right", -1.)):
        support, jaw = side+"_base_track", "fixture_"+side
        pedestal = cached_mesh(support)
        dz = floor-pedestal.bounds[0, 2]
        clamp = cached_mesh(jaw)
        triangles = pedestal.triangles
        band = triangles[(triangles[:, :, 2].max(axis=1)+dz >= clamp.bounds[0, 2]) &
                         (triangles[:, :, 2].min(axis=1)+dz <= clamp.bounds[1, 2])]
        if not len(band):
            raise WeldError("ERR_GEOMETRY", "夹具与滑台没有共同安装高度")
        face = (sign*band[:, :, 0]).min()
        correction = face - .25 - (sign*clamp.vertices[:, 0]).max()
        offsets[support] = (0., 0., dz)
        offsets[jaw] = (sign*correction, 0., 0.)
        bounds.extend((pedestal.bounds + offsets[support], clamp.bounds + offsets[jaw]))

    base = np.array([[0., -1., 0., 0.], [1., 0., 0., rail_y],
                     [0., 0., 1., top], [0., 0., 0., 1.]])
    src = robot_source or _default_robot_path([
        Path("KUKA") / "KR120_R2500_pro.hecz",
        Path("ABB") / "IRB2600-20_1.65.hecz",
        Path("Fanuc") / "arcMate_120iC10L.hecz",
    ])
    candidate, kin = _mount_robot(candidate, src, base.ravel())
    bottom, _ = _base_datum(candidate, kin)
    base[2, 3] += top-bottom[2]
    kin.model.base_matrix = tuple(base.ravel().tolist())
    if kin.model.name == "KR 120 R2500 pro" and kin.flange_mount_link == "link_6":
        # In this model link_6 occupies flange-local Z=[0,23] mm and link_5
        # extends further into +Z. The handle seats at Z=0 and points down -Z.
        outward = np.diag([1., -1., -1., 1.])
        tcp = outward @ np.reshape(torch_mount(candidate.cell), (4, 4))
        candidate.cell.tcp_matrix = tuple(tcp.ravel().tolist())
        kin.model.joint_zeros = (0., -90., 120., 0., 40., 0.)

    placement = np.eye(4)
    placement[:3, 3] = (0., rail_y, slide_z)
    track = Positioner(
        kind="linear_track",
        placement=tuple(placement.ravel().tolist()),
        axes=[PositionerAxis("prismatic", RAIL_AXIS, (-2200., 2200.))],
        id=BOOM_RAIL_ID,
        name="动臂斗杆平行行走地轨 (4400 mm)",
        carries_robot=kin.model.id,
    )
    candidate.positioners.append(track)
    for k in required_keys:
        info = subs[k]
        name = "RM3 总成与平行地轨床身" if k == "main_rail_rm3" else info["title"]
        _add_stl_fixture(candidate, f"{STD_PREFIX}boom_{k}", name, spec.folder / info["stl"],
                         offsets[k], mesh=fixed if k == "main_rail_rm3" else None)
    kr_info = subs.get("kuka_kr35_ref")
    add_ref = bool(include_ref_robot and kr_info and (spec.folder / kr_info["stl"]).is_file())
    if add_ref:
        _add_stl_fixture(candidate, f"{STD_PREFIX}boom_kuka_ref", kr_info["title"], spec.folder / kr_info["stl"],
                         (0., shift_y, rm3_dz))
        bounds.append(cached_mesh("kuka_kr35_ref").bounds + (0., shift_y, rm3_dz))

    _seat_parts(candidate, geometries)
    if candidate.name == "未命名工程":
        candidate.name = "动臂斗杆多导轨焊接工作站"

    return dict(
        project=candidate,
        kin=kin,
        scene_id="boom_stick_cell",
        scene_name=spec.name,
        floor_z=float(spec.manifest.get("floor_z_mm", -1509.403)),
        cell_extents_mm=tuple(np.ptp(np.vstack(bounds), axis=0).tolist()),
        rail_stroke_mm=4400.0, rail_y_mm=rail_y, saddle_top_z=top, rm3_shift_y_mm=shift_y,
        fixture_offsets_mm=offsets,
        robot_name=kin.model.name,
        fixture_count=len(required_keys) + int(add_ref),
    )


def _floor_rail_mesh(length_mm: float, width_mm: float, top_z: float, floor_z: float):
    """Watertight steel floor linear-rail bed resting on floor_z up to top_z."""
    import trimesh
    height = top_z - floor_z
    if not np.isfinite([length_mm, width_mm, height]).all() or height < 120 or length_mm <= 60 or width_mm <= 100:
        raise WeldError("ERR_GEOMETRY", "地轨床身尺寸无效")
    base_h = min(60.0, height * 0.22)
    rail_bar_h = 26.0
    beam_h = height - base_h - rail_bar_h
    base_plate = trimesh.creation.box((length_mm, width_mm, base_h))
    base_plate.apply_translation((0.0, 0.0, floor_z + base_h / 2.0))
    main_beam = trimesh.creation.box((length_mm - 40.0, width_mm * 0.68, beam_h))
    main_beam.apply_translation((0.0, 0.0, floor_z + base_h + beam_h / 2.0))
    rail_bars = []
    for sy in (-width_mm * 0.24, width_mm * 0.24):
        bar = trimesh.creation.box((length_mm - 60.0, 48.0, rail_bar_h))
        bar.apply_translation((0.0, sy, top_z - rail_bar_h / 2.0))
        rail_bars.append(bar)
    return trimesh.util.concatenate([base_plate, main_beam, *rail_bars])


def build_zhongke_v1_large_workcell(project: Project, geometries=None, *, root=None,
                                    robot_source=None, custom_table_mm=None,
                                    gantry_stroke_mm=None, gantry_height_mm=None):
    """Build the extended Zhongke 1.0 large floor-rail workcell for oversized (>1500mm) parts.

    Mounts the real KUKA KR 70 R2100-2 URDF upright on an X-axis heavy floor linear rail
    in front of a large adaptive heavy welding table (min 3000×1400×645 mm, coplanar
    with Zhongke 1.0 floor Z=-645 mm), preserving Zhongke 1.0's optimal front-reach posture.
    """
    spec = next((s for s in list_standard_scenes(root) if s.id == "zhongke_v1"), None)
    if spec is None:
        raise WeldError("ERR_REFERENCE", "未找到中科 1.0 标准场景缓存，请先运行 scripts/prepare_standard_scenes.py")
    candidate = deepcopy(project)
    _clear_scene_fixtures(candidate)
    candidate.positioners = [p for p in candidate.positioners if p.id != BOOM_RAIL_ID and p.carries_robot is None]
    # Medium-heavy arc torch envelope consistent with real 焊枪.STEP dimensions.
    candidate.cell.length_mm = 260.0
    candidate.cell.nozzle_radius_mm = 9.0
    candidate.cell.body_radius_mm = 20.0
    candidate.cell.stickout_clearance_mm = 18.0

    geos = geometries or {}
    table_h = 645.0
    if custom_table_mm is None:
        if candidate.parts and geos:
            lo, hi = visible_bounds(candidate.parts, geos)
            ext = hi - lo
            tx = max(3000.0, float(np.ceil((ext[0] + 600.0) / 100.0) * 100.0))
            ty = max(1400.0, float(np.ceil((ext[1] + 300.0) / 100.0) * 100.0))
            table_dims = (min(tx, 9000.0), min(ty, 4500.0), table_h)
        else:
            table_dims = (3000.0, 1400.0, table_h)
    else:
        table_dims = table_dimensions("custom", custom_table_mm=custom_table_mm)

    try:
        stroke = float(gantry_stroke_mm) if gantry_stroke_mm is not None else max(2400.0, table_dims[0] - 400.0)
    except (ValueError, TypeError, OverflowError) as exc:
        raise WeldError("ERR_GEOMETRY", "地轨行程须为正数") from exc
    if not np.isfinite(stroke) or stroke <= 0:
        raise WeldError("ERR_GEOMETRY", "地轨行程须为有限正数")
    # Place X-axis floor rail in front (-Y) at optimal reach distance (420mm from table front edge).
    # For a 1400mm-deep table: rail_y = -1120mm (covers Y in [-600, +600] inside the 2.1m sweet spot).
    rail_gap = 420.0
    rail_y = -(table_dims[1] / 2.0 + rail_gap)
    # Height is measured from the floor to the robot mounting plane.
    try:
        robot_mount_z = 63.0 if gantry_height_mm is None else float(gantry_height_mm) - table_dims[2]
    except (ValueError, TypeError, OverflowError) as exc:
        raise WeldError("ERR_GEOMETRY", "地轨安装高度无效") from exc
    if not np.isfinite(robot_mount_z):
        raise WeldError("ERR_GEOMETRY", "地轨安装高度须为有限数")
    saddle_top_z = robot_mount_z - 8.0
    saddle_h = SADDLE_HEIGHT

    base = np.array([
        [0., -1., 0., 0.],
        [1.,  0., 0., rail_y],
        [0.,  0., 1., robot_mount_z],
        [0.,  0., 0., 1.],
    ])
    src = robot_source or (
        "zhongke_kr70_r2100" if has_zhongke_urdf(root) else _default_robot_path([
            Path("KUKA") / "KR120_R2500_pro.hecz",
            Path("ABB") / "IRB2600-20_1.65.hecz",
            Path("Fanuc") / "arcMate_120iC10L.hecz",
        ])
    )
    candidate, kin = _mount_robot(candidate, src, base.ravel(), root=root)

    table_res = build_stable_workcell(
        candidate,
        geos,
        kin=kin,
        table_preset="custom",
        custom_table_mm=table_dims,
        anchor=(0.0, 0.0, 0.0),
        add_pedestal=False,
        add_risers=False,
    )
    floor_z = float(table_res["floor_z"])

    # Moving X-axis linear carrier carriage carrying the robot along the table length.
    placement = np.eye(4)
    placement[:3, 3] = (0.0, rail_y, saddle_top_z - saddle_h)
    track = Positioner(
        kind="linear_track",
        placement=tuple(placement.ravel().tolist()),
        axes=[PositionerAxis("prismatic", RAIL_AXIS, (-stroke / 2.0, stroke / 2.0))],
        id="zhongke_floor_rail",
        name=f"中科 X 轴重型行走地轨 ({stroke:.0f} mm)",
        carries_robot=kin.model.id,
    )
    candidate.positioners.append(track)

    # Solid steel floor rail bed beneath the moving carriage (5 mm clear below saddle bottom).
    rail_bed = _floor_rail_mesh(stroke + 1000.0, 580.0, saddle_top_z - saddle_h - 5.0, floor_z)
    rail_path = f"assets/fixtures/{STD_PREFIX}zhongke_rail.stl"
    rail_pose = np.eye(4)
    rail_pose[:3, 3] = (0.0, rail_y, 0.0)
    if rail_path in candidate.assets:
        raise WeldError("ERR_ASSET_PATH", "地轨床身与已有资产重名")
    candidate.assets[rail_path] = rail_bed.export(file_type="stl")
    candidate.fixtures.append(Fixture(
        name=f"中科重型地轨床身 ({stroke + 1000.0:.0f} mm)",
        holds=(),
        envelope={"kind": "mesh", "path": rail_path},
        placement=tuple(rail_pose.ravel().tolist()),
        id=f"{STD_PREFIX}zhongke_rail",
    ))

    if candidate.name == "未命名工程":
        candidate.name = "中科 1.0 大型地轨焊接工作站"

    return dict(
        project=candidate,
        kin=kin,
        scene_id="zhongke_v1_large",
        scene_name="中科 1.0 大型地轨焊接工作站",
        floor_z=floor_z,
        table_dims_mm=tuple(float(v) for v in table_res["table_dims_mm"]),
        gantry_stroke_mm=float(stroke),
        gantry_height_mm=float(robot_mount_z - floor_z),
        rail_y_mm=float(rail_y),
        robot_name=kin.model.name,
        gantry=True,
        track=track,
    )


def build_standard_scene(scene_id: str, project: Project, geometries=None, *, root=None, robot_source=None):
    if scene_id == "zhongke_v1":
        return build_zhongke_v1_workcell(project, geometries, root=root, robot_source=robot_source)
    if scene_id == "zhongke_v1_large":
        return build_zhongke_v1_large_workcell(project, geometries, root=root, robot_source=robot_source)
    if scene_id == "boom_stick_cell":
        return build_boom_stick_workcell(project, geometries, root=root, robot_source=robot_source)
    raise WeldError("ERR_REFERENCE", f"未知标准验证场景 {scene_id}")
