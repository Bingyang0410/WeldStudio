"""Adapter from the saved HECZ main chain to the existing RobotKin/ikpy backend."""
from dataclasses import replace
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from weldstudio.cad.hecz import HeczKinematics, read_kinematics
from weldstudio.core.models import RobotModel, WeldError
from .kinematics import link_transforms
from .urdf_loader import JointSpec, RobotKin, _assemble


def _spec(name, parent, child, kind, origin, axis, lower, upper):
    # The full rotation matrix drives the solver. RPY is descriptive only.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
        angles = Rotation.from_matrix(origin[:3, :3]).as_euler("xyz", degrees=True)
    return JointSpec(name, parent, child, kind, origin, tuple(angles.tolist()), axis, lower, upper)


def build_robot_kin(info: HeczKinematics, *, model=None) -> RobotKin:
    """Keep CAD as base_link. The user base and TCP are separate reference frames."""
    joints = []
    for j in info.joints:
        origin = j.saved_pose if j.locked else j.origin
        joints.append(_spec(j.name, j.parent, j.child, "fixed" if j.locked else j.kind,
                            origin, j.axis, j.lower, j.upper))
    joints.append(_spec("flange_mount", joints[-1].child, "tool_flange", "fixed",
                        info.flange, np.array([1., 0., 0.]), 0., 0.))
    meshes = {name: tuple(group.mesh for group in info.link_meshes if group.link == name)
              for name in ("base_link", *(j.child for j in joints))}
    if model is None:
        model = RobotModel(info.name, "", joint_zeros=info.reset_joints)
    kin = replace(_assemble(model, tuple(joints), meshes), flange_mount_link=joints[-1].parent,
                  warnings=info.warnings)
    links = link_transforms(kin, info.joint_values)
    for j in info.joints:
        # A valid zero frame and a valid scalar can still describe mutually
        # inconsistent poses. Reject that rig before driving any actor.
        if not np.allclose(links[j.parent] @ j.saved_pose, links[j.child], atol=1e-7, rtol=0):
            raise WeldError("ERR_PACKAGE", f"{j.name} 保存姿态与关节值不一致")
    return kin


def load_hecz_kin(source, *, model=None) -> RobotKin:
    info = read_kinematics(source)
    if info is None or not info.dof:
        raise WeldError("PE_CHAIN_UNSUPPORTED", "组件无机器人主链")
    return build_robot_kin(info, model=model)
