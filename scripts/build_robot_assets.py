"""Generate the original weld6_demo fixture. All geometry in this file is SI."""
import argparse
import json
from math import pi, radians
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh

DESTINATION = Path(__file__).resolve().parents[1]/"assets"/"robots"/"weld6_demo"


def capsule(start, end, radius):
    """Low-poly round-ended link between two points along local X."""
    phi = np.linspace(-pi/2, 0, 5)
    profile = [(radius*np.cos(a), start+radius*np.sin(a)) for a in phi]
    profile.extend((radius*np.cos(a), end+radius*np.sin(a)) for a in phi+pi/2)
    mesh = trimesh.creation.revolve(profile, sections=12)
    return mesh.apply_transform(trimesh.transformations.rotation_matrix(pi/2, [0, 1, 0]))


def cylinder(radius, length, center, axis):
    endpoints = np.asarray(center)+np.array([[-.5], [.5]])*length*np.asarray(axis)
    return trimesh.creation.cylinder(radius, segment=endpoints, sections=16)


def vector(values):
    return " ".join(str(v) for v in values)


def build(folder=DESTINATION):
    folder = Path(folder)
    (folder/"meshes").mkdir(parents=True, exist_ok=True)
    x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    zero = (0, 0, 0)
    height, upper, lower, wrist, flange = .230, .360, .300, .050, .115
    # Each mesh belongs to exactly one link. The wrist axes intersect at J5.
    geometry = {
        "base_link": cylinder(.095, .105, [0, 0, .0525], z),
        "waist": cylinder(.073, .125, [0, 0, .0625], z),
        "upper_arm": capsule(.025, upper-.065, .061),
        "forearm": capsule(.012, lower-.045, .050),
        "wrist_roll": cylinder(.046, .048, [.024, 0, 0], x),
        "wrist_pitch": cylinder(.039, .082, zero, y),
        "wrist_tool": cylinder(.032, .074, [.077, 0, 0], x),
        "tool_flange": cylinder(.038, .012, [0, 0, -.006], z),
    }
    joints = [
        ("J1", "continuous", (0, 0, .105), z, None),
        ("J2", "revolute", (0, 0, height-.105), y, 150),
        ("J3", "revolute", (upper, 0, 0), y, 160),
        ("J4", "revolute", (lower, 0, 0), x, 180),
        ("J5", "revolute", (wrist, 0, 0), y, 135),
        ("J6", "revolute", zero, x, 360),
        ("mount", "fixed", (flange, 0, 0), None, None),
    ]
    root = ET.Element("robot", name="weld6_demo")
    links = list(geometry)
    for name, mesh in geometry.items():
        if not mesh.is_volume:
            raise ValueError(f"invalid mesh: {name}")
        rel = f"meshes/{name}.stl"
        (folder/rel).write_bytes(mesh.export(file_type="stl"))
        link = ET.SubElement(root, "link", name=name)
        for tag in ("visual", "collision"):
            item = ET.SubElement(link, tag)
            geom = ET.SubElement(item, "geometry")
            ET.SubElement(geom, "mesh", filename=rel)
    for i, (name, kind, xyz, axis, limit) in enumerate(joints):
        joint = ET.SubElement(root, "joint", name=name, type=kind)
        ET.SubElement(joint, "parent", link=links[i])
        ET.SubElement(joint, "child", link=links[i+1])
        ET.SubElement(joint, "origin", xyz=vector(xyz),
                      rpy=vector((0, pi/2, 0) if kind == "fixed" else zero))
        if axis:
            ET.SubElement(joint, "axis", xyz=vector(axis))
            limits = ET.SubElement(joint, "limit", effort="50", velocity=str(pi))
            if limit:
                limits.set("lower", str(-radians(limit)))
                limits.set("upper", str(radians(limit)))
    ET.indent(root)
    (folder/"weld6_demo.urdf").write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    metadata = dict(name=root.get("name"), urdf_file="assets/robots/weld6_demo/weld6_demo.urdf",
                    base_link=links[0], flange=links[-1], joint_names=[j[0] for j in joints[:-1]],
                    joint_zeros=[0., -55., 90., 20., -40., 15.],
                    shoulder_height_mm=round(height*1000),
                    reach_from_shoulder_mm=round(1000*(upper+lower+wrist+flange)),
                    nominal_payload_kg=5, simulation_only=True)
    (folder/"robot.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf8", newline="\n")
    print(folder, len(geometry), "meshes,", sum(len(m.faces) for m in geometry.values()), "triangles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DESTINATION)
    build(parser.parse_args().output_dir)
