"""Original metric STEP assemblies. All shapes are in their own local frames."""
from io import BytesIO
from math import pi
from pathlib import Path

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec


def box(x, y, z):
    return BRepPrimAPI_MakeBox(x, y, z).Shape()


def assembly_bytes(name, tree):
    """A tuple of (occurrence name, shape or child list, xyz, yaw in radians)."""
    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def assemble(title, children):
        root = tool.NewShape()
        TDataStd_Name.Set_s(root, TCollection_ExtendedString(title))
        for label, obj, xyz, angle in children:
            child = assemble(label, obj) if isinstance(obj, list) else tool.AddShape(obj, False)
            TDataStd_Name.Set_s(child, TCollection_ExtendedString(label))
            tr = gp_Trsf()
            tr.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(0, 0, 1)), angle)
            tr.SetTranslationPart(gp_Vec(*xyz))
            instance = tool.AddComponent(root, child, TopLoc_Location(tr))
            TDataStd_Name.Set_s(instance, TCollection_ExtendedString(label))
        return root

    assemble(name, tree)
    tool.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    output = BytesIO()
    if not writer.Transfer(doc, STEPControl_AsIs) or writer.WriteStream(output) != IFSelect_RetDone:
        raise RuntimeError("XCAF STEP write failed")
    return output.getvalue()


def pipe_plate():
    tube = BRepAlgoAPI_Cut(BRepPrimAPI_MakeCylinder(40., 105.).Shape(),
                           BRepPrimAPI_MakeCylinder(34., 105.).Shape()).Shape()
    return assembly_bytes("pipe_plate", [
        ("base_plate", box(220, 180, 12), (-110, -90, -12), 0),
        ("vertical_pipe", tube, (0, 0, 0), 0),
    ])


def lap():
    # World rotation of the subassembly acts on the rib's local translation.
    return assembly_bytes("lap_station", [
        ("support_plate", box(200, 140, 12), (-100, -70, -12), 0),
        ("rib_group", [("upright_rib", box(140, 10, 65), (-4, 70, 0), -pi/2)],
         (10, -10, 0), pi/2),
    ])


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1]/"examples"
    (out/"pipe_plate_assembly.step").write_bytes(pipe_plate())
    (out/"two_part_lap_assembly.step").write_bytes(lap())
