"""Original serial-chain fixtures for demos and reproducible acceptance checks."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from weldstudio import resource_root
from weldstudio.core.models import RobotModel
from .urdf_loader import load_urdf

DEMO_DIR = resource_root()/"assets"/"robots"/"weld6_demo"


def demo_assets(folder=DEMO_DIR):
    folder = Path(folder)
    meta = json.loads((folder/"robot.json").read_text(encoding="utf-8"))
    model = RobotModel(meta["name"], meta["urdf_file"], joint_zeros=tuple(meta["joint_zeros"]))
    assets = {model.urdf_file: (folder/"weld6_demo.urdf").read_bytes()}
    for path in sorted((folder/"meshes").glob("*.stl")):
        assets["assets/robots/weld6_demo/meshes/"+path.name] = path.read_bytes()
    return model, assets


def demo_chain():
    return load_urdf(*demo_assets())


def proxy_chain():
    """The pre-design 6R benchmark, with original SI offsets and ±pi limits."""
    root = ET.Element("robot", name="proxy")
    parent = "base_link"
    ET.SubElement(root, "link", name=parent)
    offsets = ["0 0 .18", ".07 0 .16", ".32 0 0", ".26 0 0", ".1 0 0", ".08 0 0", ".10 0 0"]
    for i, (xyz, axis) in enumerate(zip(offsets, "ZYYXYXF"), 1):
        fixed = axis == "F"
        child = "tool_flange" if fixed else f"link{i}"
        ET.SubElement(root, "link", name=child)
        joint = ET.SubElement(root, "joint", name=f"j{i}", type="fixed" if fixed else "revolute")
        ET.SubElement(joint, "origin", xyz=xyz)
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        if not fixed:
            ET.SubElement(joint, "axis", xyz={"X": "1 0 0", "Y": "0 1 0", "Z": "0 0 1"}[axis])
            ET.SubElement(joint, "limit", lower="-3.141592653589793", upper="3.141592653589793",
                          effort="50", velocity="3")
        parent = child
    model = RobotModel("proxy", "assets/robots/proxy.urdf")
    return load_urdf(model, {model.urdf_file: ET.tostring(root)})
