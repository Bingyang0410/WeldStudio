"""WeldStudio offline workbench."""
import sys
from pathlib import Path


def resource_root() -> Path:
    """Resolve bundled data root in both source checkouts and PyInstaller builds."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parents[2]


EXAMPLES = resource_root() / "examples"
