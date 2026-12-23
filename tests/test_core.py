import json
from zipfile import ZipFile

import pytest

from weldstudio.core.models import KINDS, WeldError, WeldProcess, Project, DEFAULT, IDENTITY
from weldstudio.core.project_io import save_project, load_project
from weldstudio.core.schema import check_matrix


@pytest.mark.parametrize("empty", [True, False])
def test_roundtrip(tmp_path, demo, empty):
    project = Project() if empty else demo
    project.name = "测试工程，带中文"
    for kind in KINDS:
        project.settings.append(WeldProcess("custom", kind, 24., 173., weave=True))
        for w in project.welds:
            w.settings[kind] = "custom"
    file = tmp_path/"一号.weldproj"
    save_project(project, file)
    with ZipFile(file) as z:
        assert {"project.json", "settings.json", "welds.json", "cell.json"} <= set(z.namelist())
        assert z.testzip() is None
        assert sum(n.startswith("parts/") for n in z.namelist()) == len(project.parts)
    assert load_project(file) == project


@pytest.mark.parametrize("which,code", [
    ("json", "ERR_CORRUPT_JSON"), ("missing", "ERR_MISSING_PART"),
    ("damaged", "ERR_CORRUPT_PART"), ("matrix", "ERR_INVALID_MATRIX"),
    ("extra", "ERR_PACKAGE"), ("unknown_field", "ERR_SCHEMA"), ("units", "ERR_SCHEMA"),
    ("duplicate_key", "ERR_CORRUPT_JSON"), ("nan", "ERR_CORRUPT_JSON"), ("zip", "ERR_PACKAGE"),
    ("binding", "ERR_SCHEMA"), ("traversal", "ERR_SCHEMA")])
def test_bad_project(tmp_path, demo, which, code):
    file = tmp_path/"bad.weldproj"
    save_project(demo, file)
    with ZipFile(file) as z:
        files = {k: z.read(k) for k in z.namelist()}
    manifest = json.loads(files["project.json"])
    part = manifest["parts"][0]
    if which == "json":
        files["settings.json"] = b"{"
    elif which == "duplicate_key":
        files["cell.json"] = b'{"a":1,"a":2}'
    elif which == "nan":
        files["cell.json"] = b'{"length_mm":NaN}'
    elif which == "missing":
        del files[part["file"]]
    elif which == "damaged":
        files[part["file"]] = b"x"
    elif which == "matrix":
        part["matrix"][0] = -1
    elif which == "units":
        manifest["units"] = "m"
    elif which == "unknown_field":
        manifest["unused"] = True
    elif which == "extra":
        files["../x"] = b""
    elif which == "binding":
        welds = json.loads(files["welds.json"])
        welds[0]["settings"][KINDS[0]] = "unknown"
        files["welds.json"] = json.dumps(welds)
    elif which == "traversal":
        part["file"] = "../x"
    files["project.json"] = json.dumps(manifest)
    with ZipFile(file, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    if which == "zip":
        file.write_bytes(b"not a zip")
    with pytest.raises(WeldError, match=code):
        load_project(file)
    assert not (tmp_path.parent/"x").exists()


def test_atomic_save_failure(tmp_path, demo):
    path = tmp_path/"test.weldproj"
    save_project(demo, path)
    data = path.read_bytes()
    demo.welds[0].points[0].xyz = (float("inf"), 1., 0.)
    with pytest.raises(WeldError):
        save_project(demo, path)
    assert path.read_bytes() == data


@pytest.mark.parametrize("bad", [(), (1,)*16, (-1, *IDENTITY[1:]), (*IDENTITY[:-1], 0)])
def test_rigid_matrix(bad):
    with pytest.raises(WeldError, match="ERR_INVALID_MATRIX"):
        check_matrix(bad)


def test_setting_references(demo):
    custom = WeldProcess("fast")
    demo.settings.append(custom)
    w = demo.welds[0]
    w.settings[custom.kind] = custom.name
    demo.change_setting(custom, "slow")
    assert w.settings[custom.kind] == "slow"
    demo.change_setting(custom)
    assert w.settings[custom.kind] == DEFAULT
    with pytest.raises(WeldError):
        demo.change_setting(demo.settings[0])
