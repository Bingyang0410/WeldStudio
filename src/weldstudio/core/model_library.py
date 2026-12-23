"""Local clean-room 3D CAD model library storage with metadata and thumbnails."""
from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil

import numpy as np

from weldstudio.cad.importer import import_part
from weldstudio.core.models import WeldError, uid
from weldstudio.robot.robot_lib import read_archive_thumbnail

CATEGORIES = (
    ("robot", "机器人"),
    ("torch", "焊枪"),
    ("base", "底座"),
    ("workbench", "工作台"),
    ("fixture", "夹具"),
    ("workpiece", "工件"),
)
CATEGORY_LABELS = dict(CATEGORIES)
SUPPORTED_FORMATS = frozenset({"step", "stp", "igs", "iges", "stl", "hecz", "hemz"})


@dataclass(frozen=True)
class LibraryItem:
    id: str
    name: str
    category: str
    format: str
    source_filename: str
    size_bytes: int
    sha256: str
    dims_mm: tuple[float, float, float]
    bounds_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
    solids: int
    faces: int
    edges: int
    triangles: int
    skipped_faces: int = 0
    notes: str = ""
    created_at: str = ""
    has_thumbnail: bool = False

    @property
    def category_label(self) -> str:
        return CATEGORY_LABELS.get(self.category, self.category)


def resolve_model_lib_dir(root=None) -> Path:
    """Explicit path > environment override > per-user LocalAppData directory."""
    if root is not None:
        return Path(root).expanduser()
    env = os.environ.get("WELDSTUDIO_MODEL_LIB_DIR")
    if env:
        return Path(env).expanduser()
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "WeldStudio" / "model_library"


def _item_dir(item_id: str, root=None) -> Path:
    if not item_id or "/" in item_id or "\\" in item_id or ".." in item_id:
        raise WeldError("ERR_LIBRARY", f"无效模型库条目 ID: {item_id!r}")
    return resolve_model_lib_dir(root) / item_id


def library_item_file(item: LibraryItem, root=None) -> Path:
    return _item_dir(item.id, root) / f"model.{item.format}"


def _render_thumbnail(mesh) -> bytes | None:
    try:
        import pyvista as pv
        from PIL import Image
    except Exception:
        return None
    plotter = None
    try:
        cells = np.column_stack([np.full(len(mesh.faces), 3), mesh.faces])
        data = pv.PolyData(np.asarray(mesh.vertices, dtype=float), cells)
        plotter = pv.Plotter(off_screen=True, window_size=(360, 260))
        plotter.set_background("#d8e4f0", top="#f5f8fc")
        plotter.add_mesh(data, color="#8ea6be", ambient=0.38, diffuse=0.68, specular=0.18)
        plotter.camera_position = "iso"
        plotter.reset_camera()
        img = plotter.screenshot(return_img=True)
        if img is None:
            return None
        buf = BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None
    finally:
        if plotter is not None:
            try:
                plotter.close()
            except Exception:
                pass


def add_library_item(
    file_path,
    *,
    name: str | None = None,
    category: str = "workpiece",
    notes: str = "",
    root=None,
    generate_thumbnail: bool = True,
) -> LibraryItem:
    """Validate and copy a CAD model into the local library with metadata & thumbnail."""
    source = Path(file_path)
    if not source.is_file():
        raise WeldError("ERR_LIBRARY", f"模型文件不存在: {source}")
    fmt = source.suffix.lower().lstrip(".")
    if fmt not in SUPPORTED_FORMATS:
        raise WeldError("ERR_LIBRARY", f"暂不支持入库格式 .{fmt}（仅支持 STEP/STP/IGES/IGS/STL/HECZ/HEMZ）")
    if category not in CATEGORY_LABELS:
        raise WeldError("ERR_LIBRARY", f"未知分类: {category}")

    part, geo = import_part(source)
    bounds = geo.mesh.bounds
    lo = tuple(round(float(v), 3) for v in bounds[0])
    hi = tuple(round(float(v), 3) for v in bounds[1])
    dims = tuple(round(float(hi[i] - lo[i]), 3) for i in range(3))

    item_id = uid()
    thumb = None
    if generate_thumbnail:
        if fmt in {"hecz", "hemz"}:
            thumb = read_archive_thumbnail(part.data)
        if thumb is None:
            thumb = _render_thumbnail(geo.mesh)
    item = LibraryItem(
        id=item_id,
        name=(name or source.stem).strip() or source.stem,
        category=category,
        format=fmt,
        source_filename=source.name,
        size_bytes=len(part.data),
        sha256=sha256(part.data).hexdigest(),
        dims_mm=dims,
        bounds_mm=(lo, hi),
        solids=len(geo.solids),
        faces=len(geo.faces),
        edges=len(geo.edges),
        triangles=len(geo.mesh.faces),
        skipped_faces=geo.skipped_faces,
        notes=notes.strip(),
        created_at=datetime.now().isoformat(timespec="seconds"),
        has_thumbnail=thumb is not None,
    )

    folder = _item_dir(item_id, root)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        (folder / f"model.{fmt}").write_bytes(part.data)
        if thumb is not None:
            (folder / ("thumbnail.bmp" if thumb.startswith(b"BM") else "thumbnail.png")).write_bytes(thumb)
        (folder / "meta.json").write_text(
            json.dumps(asdict(item), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return item


def _load_item(folder: Path) -> LibraryItem | None:
    meta_path = folder / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        fmt = str(raw["format"]).lower()
        if fmt not in SUPPORTED_FORMATS or not (folder / f"model.{fmt}").is_file():
            return None
        bounds = raw["bounds_mm"]
        return LibraryItem(
            id=str(raw["id"]),
            name=str(raw["name"]),
            category=str(raw.get("category", "workpiece")),
            format=fmt,
            source_filename=str(raw.get("source_filename", f"model.{fmt}")),
            size_bytes=int(raw.get("size_bytes", 0)),
            sha256=str(raw.get("sha256", "")),
            dims_mm=tuple(float(v) for v in raw["dims_mm"]),
            bounds_mm=(tuple(float(v) for v in bounds[0]), tuple(float(v) for v in bounds[1])),
            solids=int(raw.get("solids", 0)),
            faces=int(raw.get("faces", 0)),
            edges=int(raw.get("edges", 0)),
            triangles=int(raw.get("triangles", 0)),
            skipped_faces=int(raw.get("skipped_faces", 0)),
            notes=str(raw.get("notes", "")),
            created_at=str(raw.get("created_at", "")),
            has_thumbnail=any((folder / f"thumbnail.{ext}").is_file() for ext in ("png", "bmp")),
        )
    except Exception:
        return None


def list_library_items(root=None, *, category: str | None = None) -> list[LibraryItem]:
    base = resolve_model_lib_dir(root)
    if not base.is_dir():
        return []
    items = []
    for entry in sorted(base.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and not entry.is_symlink():
            item = _load_item(entry)
            if item is not None and (category is None or item.category == category):
                items.append(item)
    items.sort(key=lambda x: (x.created_at, x.name.casefold()), reverse=True)
    return items


def read_library_thumbnail(item_id: str, root=None) -> bytes | None:
    folder = _item_dir(item_id, root)
    for ext in ("png", "bmp"):
        path = folder / f"thumbnail.{ext}"
        if path.is_file():
            return path.read_bytes()
    return None


def delete_library_item(item_id: str, root=None) -> bool:
    folder = _item_dir(item_id, root)
    if not folder.is_dir():
        return False
    shutil.rmtree(folder)
    return True
