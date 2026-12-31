"""Run paths are derived from IDs, never taken directly from untrusted manifests."""
from pathlib import Path
import re
import stat

from .contracts import require_run_id


DEFAULT_BASE = Path("outputs/daq_runs")
_RESERVED = re.compile(r"(?i)(?:con|prn|aux|nul|clock\$|conin\$|conout\$|com[1-9¹²³]|lpt[1-9¹²³])(?:\..*)?")


def checked(path):
    path = Path(path)
    if ".." in path.parts or path.anchor and not path.is_absolute():
        raise ValueError("拒绝越界路径")
    if str(path).startswith(("\\\\", "//")):
        raise ValueError("仅支持本地目录")
    path = path.absolute()
    for p in (*reversed(path.parents), path):
        if p.name and (_RESERVED.fullmatch(p.name) or p.name.endswith((" ", ".")) or ":" in p.name):
            raise ValueError("保留文件名或无效路径")
        try:
            st = p.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or stat.S_ISREG(st.st_mode) and st.st_nlink > 1):
            raise ValueError("拒绝符号链接、目录联接或硬链接")
    return path


def run_path(base, run_id):
    return checked(Path(base if base is not None else DEFAULT_BASE)/require_run_id(run_id))
