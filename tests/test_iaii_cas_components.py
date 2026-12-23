"""Check the repository snapshot only. No installed libraries or inner payloads are read."""
from collections import Counter
from hashlib import file_digest
import json
from pathlib import PureWindowsPath
import stat
import subprocess
from zipfile import ZIP_DEFLATED, ZipExtFile, ZipFile, ZipInfo

import pytest

from weldstudio.core.models import WeldError
from weldstudio.robot.robot_lib import (
    DEFAULT_COMPONENT_LIB_DIR, discover_robot_templates, iaii_cas_root,
    inspect_component_archive, list_component_robot_hemz, list_machine_components,
    list_robot_components, read_archive_thumbnail, resolve_component_lib_dir,
)


ROOT = iaii_cas_root()/"components"
TRUNCATED = "Robot/KUKA/KR120_R3500_press.hecz"
BRANDS = {"ABB": 70, "Comau": 14, "Denso": 9, "Epson": 12, "Fanuc": 40,
          "HIWIN": 1, "Kawasaki": 3, "KUKA": 14}
PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def manifest(iaii_assets):
    return json.loads((ROOT/"manifest.json").read_text(encoding="utf-8"))


def test_all_originals_and_manifest(manifest):
    readme = (ROOT/"README.md").read_text(encoding="utf-8")
    assert TRUNCATED in readme and "archive_valid=false" in readme
    source = PureWindowsPath(r"E:\Welding Software\Components\Components")
    assert manifest["source_dir"] == str(source)
    files = manifest["files"]
    disk = {p.relative_to(ROOT).as_posix(): p for p in ROOT.rglob("*")
            if p.is_file() and p not in {ROOT/"README.md", ROOT/"manifest.json"}}
    assert len(files) == len(disk) == 217
    assert {r["path"] for r in files} == disk.keys()
    for r in files:
        path = disk[r["path"]]
        assert not path.is_symlink()
        assert r["source_path"] == str(source/r["path"])
        assert r["category"] == path.relative_to(ROOT).parts[0]
        assert r["brand"] == path.parent.name
        assert r["extension"] == path.suffix
        assert path.stat().st_size == r["size_bytes"] > 0
        with path.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == r["sha256"], path

    summary = manifest["summary"]
    assert summary["file_count"] == len(files)
    assert summary["size_bytes"] == sum(f["size_bytes"] for f in files) == 415_489_920
    assert summary["size_mb"] == summary["size_bytes"]/1_000_000
    assert summary["size_mib"] == summary["size_bytes"]/2**20
    for key, expected in [("category", {"Machine": 54, "Robot": 163}),
                          ("brand", dict(BRANDS, Machine=54)),
                          ("extension", {".hecz": 214, ".hemz": 3})]:
        assert summary["by_"+key] == Counter(f[key] for f in files) == expected


def test_all_valid_archives_and_original_thumbnail_signatures(manifest, monkeypatch):
    # Enforce that no code reads an inner object or metadata, even in memory.
    original_read = ZipExtFile.read

    def guarded_read(self, *args, **kwargs):
        assert self.name == "picture.bmp"
        return original_read(self, *args, **kwargs)

    monkeypatch.setattr(ZipExtFile, "read", guarded_read)
    formats = Counter()
    for r in manifest["files"]:
        if r["path"] == TRUNCATED:
            continue  # Independently verified as a mandatory rejection below.
        path = ROOT/r["path"]
        assert r["archive_valid"] is True
        names = inspect_component_archive(path)
        assert r["members"] == names and names.count("picture.bmp") == 1
        assert r["has_picture_bmp"] is True
        data = read_archive_thumbnail(path)
        with ZipFile(path) as archive:
            assert names == archive.namelist()
            assert data == archive.read("picture.bmp")
        fmt, header = ("png", PNG) if path.suffix == ".hecz" else ("bmp", b"BM")
        assert r["thumbnail_format"] == fmt and data.startswith(header)
        formats[fmt] += 1
    summary = manifest["summary"]
    assert formats == summary["thumbnail_formats"] == {"png": 213, "bmp": 3}
    assert sum(formats.values()) == summary["valid_archives"] == summary["with_picture_bmp"] == 216


def test_truncated_original_is_preserved_and_rejected(manifest):
    invalid, = [r for r in manifest["files"] if r["archive_valid"] is False]
    assert manifest["summary"]["invalid_archives"] == 1
    assert invalid["path"] == TRUNCATED and invalid["archive_error"] == "ERR_PACKAGE"
    assert invalid["sha256"] == "c1cc544e190835b9ec290973080bc0e75cfc7058184f6cfbc3650446a1fa863c"
    assert invalid["size_bytes"] == 4_979_688
    assert invalid["first_member_end_offset"] - invalid["size_bytes"] == invalid["minimum_missing_bytes"] == 863_179
    assert invalid["members"] == [] and invalid["has_picture_bmp"] is None
    assert invalid["thumbnail_format"] is None
    for check in (inspect_component_archive, read_archive_thumbnail):
        with pytest.raises(WeldError, match="ERR_PACKAGE"):
            check(ROOT/TRUNCATED)


def test_component_discovery_and_optional_robotlib_mapping(monkeypatch, tmp_path, iaii_assets):
    monkeypatch.delenv("WELDSTUDIO_COMPONENT_DIR", raising=False)
    assert resolve_component_lib_dir() == DEFAULT_COMPONENT_LIB_DIR == ROOT
    machines, robots = list_machine_components(), list_robot_components()
    assert len(machines) == 54 and all(p.parent == ROOT/"Machine" for p in machines)
    assert {brand: len(paths) for brand, paths in robots.items()} == BRANDS
    assert all(p.parent == ROOT/"Robot"/brand for brand, paths in robots.items() for p in paths)
    assert ROOT/TRUNCATED in robots["KUKA"]
    templates = list_component_robot_hemz()
    assert templates == [p for p in robots["Fanuc"] if p.suffix == ".hemz"]
    assert len(templates) == 3
    assert len(list_component_robot_hemz(ROOT)) == 3
    local = tmp_path/"Template"/"local.hemz"
    local.parent.mkdir()
    local.write_bytes(b"opaque")
    assert discover_robot_templates(tmp_path) == [local]
    assert discover_robot_templates(tmp_path, include_components=True) == [local, *templates]
    assert list(local.parent.iterdir()) == [local]


def test_component_path_override_and_depth(monkeypatch, tmp_path):
    monkeypatch.setenv("WELDSTUDIO_COMPONENT_DIR", "")
    assert resolve_component_lib_dir() == ROOT
    root = tmp_path/"vendor"
    monkeypatch.setenv("WELDSTUDIO_COMPONENT_DIR", str(root))
    assert resolve_component_lib_dir() == root and resolve_component_lib_dir(ROOT) == ROOT
    assert list_robot_components() == {} and list_machine_components() == []
    assert list_component_robot_hemz() == [] and not root.exists()
    for name in ["Machine/test.HEMZ", "Robot/X/test.HECZ", "Robot/X/template.HEMZ",
                 "Robot/X/nested/ignore.hecz", "Robot/ignore.hemz", "Machine/test.txt"]:
        path = root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"opaque")
    assert list_machine_components() == [root/"Machine/test.HEMZ"]
    assert list_robot_components() == {"X": [root/"Robot/X/template.HEMZ", root/"Robot/X/test.HECZ"]}
    assert list_component_robot_hemz() == [root/"Robot/X/template.HEMZ"]


@pytest.mark.parametrize("invalid", [b"", b"GIF89a", b"\x89PNG", b"\x89PNG\r\n\x1aX", b"XX"])
def test_reject_unrecognized_thumbnail_headers(tmp_path, invalid):
    path = tmp_path/"bad.hecz"
    with ZipFile(path, "w") as z:
        z.writestr("picture.bmp", invalid)
    with pytest.raises(WeldError, match="ERR_PACKAGE"):
        read_archive_thumbnail(path)


def test_bounded_thumbnail_and_missing_member(tmp_path, monkeypatch):
    path = tmp_path/"test.hemz"
    with ZipFile(path, "w") as z:
        z.writestr("nested/picture.bmp", b"BM")
    assert read_archive_thumbnail(path) is None
    data = b"BM" + bytes(8192)
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        z.writestr("picture.bmp", data)
    assert read_archive_thumbnail(path, max_bytes=len(data)) == data
    monkeypatch.setattr(ZipExtFile, "read", lambda *args: pytest.fail("oversized member was read"))
    with pytest.raises(WeldError, match="ERR_PACKAGE"):
        read_archive_thumbnail(path, max_bytes=len(data)-1)


@pytest.mark.parametrize("unsafe", ["../bad", r"..\bad", "/abs", "D:/file", "nul.txt",
                                    "file:stream", "PICTURE.BMP", "link"])
def test_check_entire_archive_before_reading_thumbnail(tmp_path, unsafe, monkeypatch):
    path = tmp_path/"bad.hecz"
    entry = ZipInfo(unsafe)
    if unsafe == "link":
        entry.create_system = 3
        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(path, "w") as archive:
        archive.writestr("picture.bmp", b"BM")
        archive.writestr(entry, b"data")
    monkeypatch.setattr(ZipExtFile, "read", lambda *args: pytest.fail("unvalidated member was read"))
    for check in (inspect_component_archive, read_archive_thumbnail):
        with pytest.raises(WeldError):
            check(path)
    assert list(tmp_path.iterdir()) == [path]


def test_third_party_assets_are_gitignored_and_binary_marked():
    repo = ROOT.parents[3]
    root = iaii_cas_root()
    prefix = root.relative_to(repo).as_posix()
    assert prefix == "assets/third_party/iaii_cas"
    # Git can test paths that do not exist in a source-only checkout.
    paths = {root/"cad_samples/Test04.igs", root/"robot_scripts/KUKAScript/KUKAPlan.py",
             root/"rl_data/rl_model.bin", root/"layouts/DefaultLayout/DefaultLayout.hemz",
             ROOT/"Machine/FlipTable.hecz", ROOT/TRUNCATED}
    if root.exists():
        assert sum(p.is_file() for p in ROOT.rglob("*")) == 219  # 217 containers + two metadata files
        paths.update(p for p in root.rglob("*") if p.is_file())

    def stdin(files):
        return b"".join(p.relative_to(repo).as_posix().encode()+b"\0" for p in sorted(files))

    assert not subprocess.check_output(["git", "ls-files", "-z", "--", prefix], cwd=repo)
    data = (prefix+"/\0"+prefix+"/components/\0").encode()+stdin(paths)
    ignored = subprocess.run(["git", "check-ignore", "--no-index", "-z", "--stdin"],
                             input=data, cwd=repo, capture_output=True)
    assert ignored.returncode == 0 and ignored.stdout == data, (ignored.stdout, ignored.stderr)
    binary = paths - {root/"README.md", root/"manifest.json"}
    attrs = subprocess.check_output(["git", "check-attr", "-z", "--stdin", "binary", "text"],
                                    input=stdin(binary), cwd=repo)
    expected = b"".join(p.relative_to(repo).as_posix().encode()+b"\0"+pair for p in sorted(binary)
                        for pair in (b"binary\0set\0", b"text\0unset\0"))
    assert attrs == expected
