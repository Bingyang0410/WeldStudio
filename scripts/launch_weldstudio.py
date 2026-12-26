"""Standalone entry point for PyInstaller-frozen WeldStudio.exe."""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from weldstudio.__main__ import main
    sys.exit(main())
