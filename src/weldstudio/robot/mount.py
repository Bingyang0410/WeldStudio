"""Prepare an independent cell before switching the desktop workstation."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from weldstudio.cad.hecz import read_kinematics
from weldstudio.collision import torch
from weldstudio.core.assets import COMPONENT_FORMATS
from weldstudio.core.models import IDENTITY, PE_CHAIN_UNSUPPORTED, RobotModel, WeldError
from weldstudio.core.schema import check_matrix
from .hecz_kin import build_robot_kin
from .kinematics import solve_ik
from .limits import check_singularity


def torch_mount(cell):
    """Put the end of the handle at the physical flange, with nozzle pointing out."""
    return (1., 0., 0., -.09*cell.length_mm, 0., -1., 0., 0.,
            0., 0., -1., cell.length_mm+cell.stickout_clearance_mm, 0., 0., 0., 1.)


def _matrix(value):
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise WeldError("ERR_INVALID_MATRIX", "需要 4×4 刚体变换") from exc
    if matrix.shape not in ((4, 4), (16,)):
        raise WeldError("ERR_INVALID_MATRIX", "需要 4×4 刚体变换")
    result = tuple(matrix.ravel().tolist())
    check_matrix(result)
    return result


def _suggest_base(project, reach):
    # Face the seam from its open side. Fractions of reach are initial layout
    # hints only, never evidence of reachability or clearance.
    center = np.zeros(3)
    side = np.array([0., -1.])
    if project.welds:
        weld = project.welds[0]
        center = np.mean([p.xyz for p in weld.points], axis=0)
        normal = np.asarray(weld.approach_dir[:2])
        if np.linalg.norm(normal) > 1e-6:
            side = normal / np.linalg.norm(normal)
    x, y = -side
    pose = np.eye(4)
    pose[:2, :2] = [[x, -y], [y, x]]
    pose[:3, 3] = center + reach*np.array([.57*side[0], .57*side[1], -.31])
    return _matrix(pose)


def _suggest_home(project, kin):
    """Choose a retract pose above the first approach instead of a straight wrist."""
    home = np.asarray(kin.model.joint_zeros)
    if kin.dof != 6 or any(j.kind != "revolute" for j in kin.active):
        return tuple(home.tolist())
    lower = [j.lower for j in kin.active]
    upper = [j.upper for j in kin.active]
    seeds = [np.clip(home+[0, 0, 0, 0, a, -80], lower, upper) for a in (35, -35)]
    if project.welds and not project.welds[0].needs_recompute:
        weld = project.welds[0]
        _, point, tangent, local = next(torch.oriented_stations(weld, 10.))
        target = torch.pose(replace(project.cell, tcp_matrix=IDENTITY), weld, point, tangent,
                            torch.work_frame(project, weld), local)
        target[:3, 3] += 30*target[:3, 2]
        target[2, 3] += 200
        base = np.reshape(kin.model.base_matrix, (4, 4))
        tcp = np.reshape(project.cell.tcp_matrix, (4, 4))
        result = solve_ik(kin, np.linalg.inv(base) @ target @ np.linalg.inv(tcp),
                          seeds_deg=seeds, retry=False)
        if result.solution and not check_singularity(kin, result.solution.q_deg):
            return result.solution.q_deg
    if check_singularity(kin, home):
        home = next((q for q in seeds if not check_singularity(kin, q)), home)
    return tuple(home.tolist())


def clear_missing_assignments(project):
    """Only run during an intentional station replacement, never when reading a file."""
    valid = {r.id for r in project.robots}
    for weld in project.welds:
        if weld.robot_id not in valid:
            weld.robot_id = None


def replace_arm(project, model, assets, tcp_matrix):
    """Replace only the first arm, preserving mount IDs and other robots' programs."""
    candidate = deepcopy(project)
    if any(k in candidate.assets and candidate.assets[k] != data for k, data in assets.items()):
        raise WeldError("ERR_ASSET_PATH", "机器人与现有工程资产重名")
    if candidate.robots:
        model.id = candidate.robots[0].id
        candidate.robots[0] = model
        candidate.programs = [p for p in candidate.programs if p.robot_id != model.id]
    else:
        candidate.robots.append(model)
    clear_missing_assignments(candidate)
    candidate.assets.update(assets)
    candidate.cell.tcp_matrix = _matrix(tcp_matrix)
    return candidate


def component_station(project, filename, data, *, base_matrix=None, tcp_matrix=None,
                      part=None, info=None):
    """Mount a component, consuming a preview only if it is safe to remove it."""
    suffix = Path(filename).suffix.lower()
    if suffix not in COMPONENT_FORMATS:
        raise WeldError("ERR_ASSET_PATH", "请选择 .hecz 或 .hemz 机器人")
    if part is not None:
        if (not any(p is part for p in project.parts) or part.data != data
                or any(w.part_id == part.id or part.id in w.part_ids for w in project.welds)
                or any(part.id in f.holds for f in project.fixtures)):
            raise WeldError("ERR_REFERENCE", "请选择当前工程中未被焊缝或夹具引用的机器人部件")
        if base_matrix is None and tuple(part.matrix) != IDENTITY:
            base_matrix = part.matrix
    info = info or read_kinematics(data)
    if not info or not info.dof:
        raise WeldError(PE_CHAIN_UNSUPPORTED, "组件无可动机器人主链")
    path = f"assets/robots/{sha256(data).hexdigest()[:16]}/robot{suffix}"
    model = RobotModel(info.name, path, joint_zeros=info.reset_joints)
    candidate = replace_arm(project, model, {path: data},
                            torch_mount(project.cell) if tcp_matrix is None else tcp_matrix)
    if part is not None:
        candidate.parts = [p for p in candidate.parts if p.id != part.id]
    kin = build_robot_kin(info, model=model)
    model.base_matrix = _suggest_base(candidate, kin.reach_mm) if base_matrix is None else _matrix(base_matrix)
    model.joint_zeros = _suggest_home(candidate, kin)
    return candidate, kin
