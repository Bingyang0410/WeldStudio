import csv
import pytest

from weldstudio import EXAMPLES
from weldstudio.core.models import Project, WeldError, DEFAULT, KINDS
from weldstudio.welds.csv_io import read_csv, write_csv, HEADER


def test_example(tmp_path, demo):
    file = tmp_path/"file.csv"
    write_csv(file, demo.welds)
    assert file.read_bytes() == (EXAMPLES/"sample_welds.csv").read_bytes()
    assert len(HEADER) == 12
    assert [w.points for w in read_csv(file, Project())] == [w.points for w in demo.welds]


def test_polyline(tmp_path):
    file = tmp_path/"file.csv"
    with file.open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(HEADER)
        for x, angle in enumerate(["", "NaN", 66]):
            out.writerow(["A", x, 0, 1, 2, 0, 0, angle, "自定义", "", "", ""])
    project = Project()
    w, = read_csv(file, project)
    assert w.length == 2.
    assert [p.groove_angle_deg for p in w.points] == [90, 90, 66]
    assert w.settings == dict(zip(KINDS, ["自定义", DEFAULT, DEFAULT, DEFAULT]))
    assert project.names(KINDS[0]) == [DEFAULT, "自定义"]
    assert all(p.direction == (1., 0., 0.) for p in w.points)


@pytest.mark.parametrize("row", ["bad", "A,0,1,0,0,0,0,90,,,,", "A,nan,1,0,1,0,0,90,,,,",
                                  "A,0,1,0,1,0,0,90,,,,", "A,0,1,0,1,0,0,190,,,,"])
def test_errors(row, tmp_path):
    file = tmp_path/"bad.csv"
    file.write_text(",".join(HEADER)+"\n"+row, encoding="utf-8")
    with pytest.raises(WeldError, match="ERR_INVALID_CSV"):
        read_csv(file, Project())
