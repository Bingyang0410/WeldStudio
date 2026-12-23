"""Verify the offline snapshot without importing vendor code or using any source paths."""
from hashlib import file_digest
import json
from pathlib import Path, PureWindowsPath
import stat
from zipfile import ZipFile, ZipInfo

import numpy as np
import pytest

from weldstudio.cad.importer import import_assembly, import_part, read_geometry
from weldstudio.core.models import Project, WeldError
from weldstudio.core.project_io import load_project, save_project
from weldstudio.robot.robot_lib import (
    DEFAULT_ROBOT_LIB_DIR, default_layout_assets, discover_robot_templates, iaii_cas_root,
    inspect_hemz_archive, list_brand_scripts, list_cad_samples, list_rl_assets,
    resolve_robot_lib_dir, robot_lib_config_path,
)


ROOT = iaii_cas_root()
SAMPLES = ["Test01.igs", "Test02.igs", "Test03.stp", "Test04.igs"]


def test_inventory_matches_all_payloads(iaii_assets):
    assert "IAII-CAS" in (ROOT/"README.md").read_text(encoding="utf-8")
    manifest = json.loads((ROOT/"manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"] == "IAII-CAS"
    records = manifest["files"]
    # Only the second snapshot has its own manifest and independent inventory test.
    paths = {p.relative_to(ROOT).as_posix(): p for p in ROOT.rglob("*")
             if p.is_file() and p not in (ROOT/"README.md", ROOT/"manifest.json")
             and not p.is_relative_to(ROOT/"components")}
    assert len(records) == len(paths) == 158
    assert {r["path"] for r in records} == paths.keys()
    for r in records:
        path = paths[r["path"]]
        assert path.stat().st_size == r["size_bytes"]
        with path.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == r["sha256"], path
        assert r["category"] == path.relative_to(ROOT).parts[0]
        source = PureWindowsPath(r["source_path"])
        folder = PureWindowsPath(manifest["categories"][r["category"]]["source_dir"])
        assert source.is_absolute() and source.is_relative_to(folder)
        if "archive_member" in r:
            assert r["category"] == "layouts" and source.name == "DefaultLayout.hemz"
            assert r["archive_member"] == path.name and path.parent.name == "unpacked"
        else:
            assert source.name == path.name

    def check_totals(summary, entries):
        size = sum(r["size_bytes"] for r in entries)
        assert summary["file_count"] == len(entries)
        assert summary["size_bytes"] == size
        assert summary["size_mb"] == pytest.approx(size / 1_000_000)

    summary = manifest["summary"]
    check_totals(summary, records)
    check_totals(summary["originals"], [r for r in records if "archive_member" not in r])
    check_totals(summary["unpacked"], [r for r in records if "archive_member" in r])
    assert set(manifest["categories"]) == {"robot_scripts", "layouts", "rl_data", "cad_samples"}
    for name, group in manifest["categories"].items():
        check_totals(group, [r for r in records if r["category"] == name])


def test_brand_index_is_only_paths(iaii_assets):
    brands = list_brand_scripts()
    assert {"KUKAScript", "ABBScript", "FANUCScript", "YASKAWAScript", "URScript"} <= brands.keys()
    assert len(brands) == 64 and all(brands.values())
    scripts = {p for paths in brands.values() for p in paths}
    assert len(scripts) == 141
    assert scripts == set((ROOT/"robot_scripts").rglob("*.py"))
    assert len(brands["KUKAScript"]) == 15
    assert any(p.name == "KUKAPlan.py" for p in brands["KUKAScript"])


def test_rl_index_includes_nested_models_and_data(iaii_assets):
    assets = list_rl_assets()
    assert {p.name for p in assets} == {
        "rl_model.bin", "imitation_model.bin", "segment_rl_model.bin",
        "demonstration_dataset.bin", "segment_bc_dataset.bin", "bump_config.txt",
        "bump_feedback.csv", "c_anchor.txt",
    }
    assert all(p.stat().st_size > 0 for p in assets)


def test_default_layout_crc_and_unpacked_bytes(iaii_assets):
    layout = default_layout_assets()
    names = inspect_hemz_archive(layout["archive"])
    assert set(names) == {"DefaultLayout.hemz", "picture.bmp"}
    with ZipFile(layout["archive"]) as archive:
        assert archive.testzip() is None
        for key in ("body", "picture"):
            path = layout[key]
            assert path.parent == layout["archive"].parent/"unpacked"
            assert archive.getinfo(path.name).file_size == path.stat().st_size > 0
            with archive.open(path.name) as member, path.open("rb") as actual:
                assert file_digest(member, "sha256").digest() == file_digest(actual, "sha256").digest()


@pytest.mark.parametrize("members", [
    ("../escape",), ("a/../escape",), (r"a\..\escape",), ("C:/escape",), ("/escape",),
    ("x:stream",), ("CON.txt",), ("trailing./x",), ("A", "a"), ("a", "A/file"), ("a/file", "a"),
])
def test_hemz_rejects_ambiguous_paths(tmp_path, members):
    path = tmp_path/"bad.hemz"
    with ZipFile(path, "w") as archive:
        for name in members:
            archive.writestr(name, b"data")
    with pytest.raises(WeldError):
        inspect_hemz_archive(path)


def test_hemz_rejects_links_and_non_zip(tmp_path):
    path = tmp_path/"link.hemz"
    link = ZipInfo("link")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(path, "w") as archive:
        archive.writestr(link, b"../outside")
    with pytest.raises(WeldError, match="ERR_PACKAGE"):
        inspect_hemz_archive(path)
    path.write_bytes(b"not a zip")
    with pytest.raises(WeldError, match="ERR_PACKAGE"):
        inspect_hemz_archive(path)


def test_robotlib_resolution_and_discovery(monkeypatch, tmp_path):
    monkeypatch.delenv("WELDSTUDIO_ROBOT_LIB_DIR", raising=False)
    assert resolve_robot_lib_dir() == DEFAULT_ROBOT_LIB_DIR == Path(
        r"C:\Users\Public\Documents\TrustRobot\CAMData\RobotLib")
    missing = tmp_path/"missing"
    monkeypatch.setenv("WELDSTUDIO_ROBOT_LIB_DIR", str(missing))
    assert resolve_robot_lib_dir() == missing and discover_robot_templates() == []
    assert not missing.exists()
    root = tmp_path/"RobotLib"
    templates = root/"Template"
    (templates/"nested").mkdir(parents=True)
    config = root/"RobotLib.cfg"
    config.write_text("brand=demo", encoding="utf-8")
    for name in ("Z.hemz", "a.HEMZ", "nested/other.hemz", "readme.txt"):
        (templates/name).write_bytes(b"opaque")
    assert resolve_robot_lib_dir(root) == root
    assert robot_lib_config_path(root) == config
    assert discover_robot_templates(root) == [templates/"a.HEMZ", templates/"Z.hemz"]
    monkeypatch.setenv("WELDSTUDIO_ROBOT_LIB_DIR", str(root))
    assert discover_robot_templates() == discover_robot_templates(root)
    assert config.read_text(encoding="utf-8") == "brand=demo"


def assert_valid_mesh(geometry):
    mesh = geometry.mesh
    assert not mesh.is_empty and len(mesh.vertices) > 0
    assert np.isfinite(mesh.vertices).all() and np.isfinite(mesh.triangles).all()
    assert 0 <= mesh.faces.min() <= mesh.faces.max() < len(mesh.vertices)
    assert len(mesh.faces) == len(geometry.face_ids) > 0
    assert mesh.area > 0 and geometry.shape is not None


@pytest.mark.parametrize("name", SAMPLES)
def test_real_cad_samples(name, iaii_assets):
    paths = list_cad_samples()
    assert [p.name for p in paths] == SAMPLES
    path = next(p for p in paths if p.name == name)
    part, geometry = import_part(path)
    assert part.format == path.suffix[1:] and part.data == path.read_bytes()
    assert_valid_mesh(geometry)
    if part.format == "stp":
        parts, geometries, root = import_assembly(path)
        assert root.name and parts
        for item in parts:
            assert_valid_mesh(geometries[item.id])


@pytest.mark.parametrize("suffix", ["igs", "IGES"])
def test_iges_roundtrip_preserves_payload(suffix, tmp_path, iaii_assets):
    path = tmp_path/f"样例.{suffix}"
    path.write_bytes((ROOT/"cad_samples"/"Test04.igs").read_bytes())
    part, _ = import_part(path)
    target = tmp_path/"test.weldproj"
    save_project(Project(parts=[part]), target)
    restored, = load_project(target).parts
    assert restored == part and part.format == suffix.lower()
    assert_valid_mesh(read_geometry(restored))


def test_bad_iges(tmp_path):
    path = tmp_path/"bad.iges"
    path.write_bytes(b"not an IGES file")
    with pytest.raises(WeldError, match="ERR_CAD"):
        import_part(path)
