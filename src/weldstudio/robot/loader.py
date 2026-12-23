"""Load package-local robot bytes. No installation, registry or filesystem lookup."""
from __future__ import annotations

from typing import TYPE_CHECKING

from weldstudio.core.assets import COMPONENT_FORMATS, MAX_COMPONENT_BYTES, require_asset
from weldstudio.core.models import RobotModel, WeldError

if TYPE_CHECKING:
    from .urdf_loader import RobotKin


def load_robot(robot_model: RobotModel, assets) -> RobotKin:
    """FK ends at the mechanical flange. The cell alone calibrates flange → torch TCP.

    The component's selected tool_frame is for CAD preview only. In the station
    it is replaced by cell.tcp_matrix, never compounded with that calibration.
    """
    from .urdf_loader import load_urdf

    path = robot_model.urdf_file
    if not isinstance(path, str):
        raise WeldError("ERR_ASSET_PATH", "机器人资产路径必须是字符串")
    if path.lower().endswith(".urdf"):
        return load_urdf(robot_model, assets)
    if not path.lower().endswith(COMPONENT_FORMATS):
        raise WeldError("ERR_ASSET_PATH", path)

    from weldstudio.core.schema import check_matrix
    from .hecz_kin import load_hecz_kin
    from .robot_lib import inspect_component_archive

    require_asset(path, assets)
    check_matrix(robot_model.base_matrix)
    data = assets[path]
    if not isinstance(data, bytes):
        raise WeldError("ERR_PACKAGE", "机器人资产必须为原始字节")
    if len(data) > MAX_COMPONENT_BYTES:
        raise WeldError("ERR_PACKAGE", "机器人组件压缩包过大")
    inspect_component_archive(data)
    return load_hecz_kin(data, model=robot_model)
