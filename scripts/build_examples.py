"""Build original STEP assemblies from dimensioned primitives, then derive the project."""
from OCP.BRep import BRep_Builder
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.TopoDS import TopoDS_Compound

from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_part
from weldstudio.core.models import Project
from weldstudio.core.project_io import save_project
from weldstudio.welds.csv_io import write_csv
from weldstudio.welds.detector import detect_fillets


def compound(boxes):
    shape = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(shape)
    for x, y, z, dx, dy, dz in boxes:
        builder.Add(shape, BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), dx, dy, dz).Shape())
    return shape


def generate(name, boxes):
    path = EXAMPLES/name
    writer = STEPControl_Writer()
    if (writer.Transfer(compound(boxes), STEPControl_AsIs) != IFSelect_RetDone
            or writer.Write(str(path)) != IFSelect_RetDone):
        raise RuntimeError("STEP export failed")
    part, geo = import_part(path)
    seams = sorted(detect_fillets(geo, part), key=lambda w: w.points[0].xyz[1])
    for i, weld in enumerate(seams, 1):
        weld.name = f"W{i:03}"
        print(name, weld.name, weld.length, weld.points, weld.approach_dir)
    return Project("T 型接头 · 工装验证", [part], seams)


if __name__ == "__main__":
    EXAMPLES.mkdir(exist_ok=True)
    demo = generate("t_joint_assembly.step", [
        (-150, -95, -12, 300, 190, 12), (-150, -5, 0, 300, 10, 64),
        (-55, -73, 28, 78, 7, 48)])  # Suspended fixture plate
    generate("l_bracket.step", [(-100, 0, -10, 200, 100, 10), (-100, 0, 0, 200, 8, 75)])
    save_project(demo, EXAMPLES/"demo_project.weldproj")
    write_csv(EXAMPLES/"sample_welds.csv", demo.welds)
