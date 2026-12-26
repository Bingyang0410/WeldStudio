"""Read-only discovery. Vendor scripts, models and HEMZ payloads are opaque data."""
from contextlib import contextmanager
from io import BytesIO
import os
from pathlib import Path, PureWindowsPath
import stat
import sys
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from weldstudio.core.assets import asset_path
from weldstudio.core.models import WeldError


DEFAULT_ROBOT_LIB_DIR = Path(r"C:\Users\Public\Documents\TrustRobot\CAMData\RobotLib")


def resolve_robot_lib_dir(root=None) -> Path:
    """Explicit path > nonempty environment override > TrustRobot convention."""
    if root is None:
        root = os.environ.get("WELDSTUDIO_ROBOT_LIB_DIR") or DEFAULT_ROBOT_LIB_DIR
    return Path(root).expanduser()


def robot_lib_config_path(root=None) -> Path:
    return resolve_robot_lib_dir(root)/"RobotLib.cfg"


def _files(folder, suffixes=None, *, recursive=False):
    if not folder.is_dir():
        return []
    paths = folder.rglob("*") if recursive else folder.iterdir()
    return sorted((p for p in paths if not p.is_symlink() and p.is_file()
                   and (suffixes is None or p.suffix.lower() in suffixes)),
                  key=lambda p: p.as_posix().casefold())


def discover_robot_templates(root=None, *, include_components=False) -> list[Path]:
    """Optionally append component references. The root argument only overrides RobotLib."""
    templates = _files(resolve_robot_lib_dir(root)/"Template", {".hemz"})
    if include_components:
        templates.extend(list_component_robot_hemz())
    return templates


def iaii_cas_root() -> Path:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        external = exe_dir/"assets"/"third_party"/"iaii_cas"
        if external.is_dir():
            return external
        return Path(getattr(sys, "_MEIPASS", exe_dir))/"assets"/"third_party"/"iaii_cas"
    return Path(__file__).resolve().parents[3]/"assets"/"third_party"/"iaii_cas"


DEFAULT_COMPONENT_LIB_DIR = iaii_cas_root()/"components"
_COMPONENT_SUFFIXES = {".hecz", ".hemz"}


def resolve_component_lib_dir(root=None) -> Path:
    if root is None:
        root = os.environ.get("WELDSTUDIO_COMPONENT_DIR") or DEFAULT_COMPONENT_LIB_DIR
    return Path(root).expanduser()


def list_machine_components(root=None) -> list[Path]:
    return _files(resolve_component_lib_dir(root)/"Machine", _COMPONENT_SUFFIXES)


def list_robot_components(root=None) -> dict[str, list[Path]]:
    """List container paths by brand. Discovery does not certify ZIP validity."""
    folder = resolve_component_lib_dir(root)/"Robot"
    if not folder.is_dir():
        return {}
    return {brand.name: _files(brand, _COMPONENT_SUFFIXES)
            for brand in sorted(folder.iterdir()) if not brand.is_symlink() and brand.is_dir()}


def list_component_robot_hemz(root=None) -> list[Path]:
    return [path for paths in list_robot_components(root).values()
            for path in paths if path.suffix.lower() == ".hemz"]


def list_brand_scripts() -> dict[str, list[Path]]:
    """Map original brand directory names (e.g. KUKAScript) to script paths."""
    folder = iaii_cas_root()/"robot_scripts"
    if not folder.is_dir():
        return {}
    return {d.name: _files(d, {".py"}, recursive=True)
            for d in sorted(folder.iterdir()) if not d.is_symlink() and d.is_dir()}


def default_layout_assets() -> dict[str, Path]:
    folder = iaii_cas_root()/"layouts"/"DefaultLayout"
    return {"archive": folder/"DefaultLayout.hemz",
            "body": folder/"unpacked"/"DefaultLayout.hemz",
            "picture": folder/"unpacked"/"picture.bmp"}


def list_rl_assets() -> list[Path]:
    return _files(iaii_cas_root()/"rl_data", recursive=True)


def list_cad_samples() -> list[Path]:
    return _files(iaii_cas_root()/"cad_samples", {".igs", ".iges", ".stp", ".step"})


@contextmanager
def _checked_archive(path):
    """Validate all headers before any optional read, keeping the same file handle."""
    files, directories, seen, names = set(), set(), set(), []
    try:
        with (BytesIO(path) if isinstance(path, bytes) else Path(path).open("rb")) as source:
            if source.read(4) != b"PK\x03\x04":
                raise BadZipFile("缺少 ZIP 文件头")
            with ZipFile(source) as archive:
                for entry in archive.infolist():
                    name = entry.filename
                    member = name.removesuffix("/")
                    # Validate raw components before normalization, including Windows ADS.
                    asset_path("assets/" + member)
                    kind = stat.S_IFMT(entry.external_attr >> 16)
                    expected = stat.S_IFDIR if entry.is_dir() else stat.S_IFREG
                    if (name != entry.orig_filename or kind not in (0, expected)
                            or entry.external_attr & stat.FILE_ATTRIBUTE_REPARSE_POINT
                            or any(PureWindowsPath(s).is_reserved() for s in member.split("/"))):
                        raise BadZipFile(f"不安全的 ZIP 条目 {name!r}")
                    key = member.casefold()
                    parents = {p.as_posix() for p in PureWindowsPath(key).parents}
                    if key in seen or parents & files or (not entry.is_dir() and key in directories):
                        raise BadZipFile(f"ZIP 路径冲突 {name!r}")
                    seen.add(key)
                    directories.update(parents)
                    if not entry.is_dir():
                        files.add(key)
                    with archive.open(entry):
                        pass  # zipfile checks the local name against the central directory.
                    names.append(name)
                if not files:
                    raise BadZipFile("ZIP 无文件")
                yield archive, names
    except (BadZipFile, RuntimeError, EOFError, UnicodeError, ZlibError) as exc:
        kind = "ZIP" if isinstance(path, bytes) else (
            "HECZ" if Path(path).suffix.lower() == ".hecz" else "HEMZ")
        raise WeldError("ERR_PACKAGE", f"{kind} · {exc}") from exc


def inspect_hemz_archive(path) -> list[str]:
    """Validate ZIP names and local headers only. No extraction, CRC or payload decoding."""
    with _checked_archive(path) as (_, names):
        return names


inspect_component_archive = inspect_hemz_archive


def read_archive_thumbnail(path, *, max_bytes=16*1024*1024) -> bytes | None:
    """Return the original BMP or PNG bytes of root picture.bmp without image decoding."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise WeldError("ERR_PACKAGE", "max_bytes 必须为正整数")
    with _checked_archive(path) as (archive, names):
        name = next((n for n in names if n.casefold() == "picture.bmp"), None)
        if name is None:
            return None
        entry = archive.getinfo(name)
        if entry.file_size > max_bytes:
            raise WeldError("ERR_PACKAGE", "picture.bmp 超过大小上限")
        with archive.open(entry) as stream:
            data = stream.read(entry.file_size + 1)
        if len(data) != entry.file_size or not data.startswith((b"BM", b"\x89PNG\r\n\x1a\n")):
            raise WeldError("ERR_PACKAGE", "picture.bmp 文件头或长度无效")
        return data
