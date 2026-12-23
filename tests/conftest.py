import pytest

from weldstudio import EXAMPLES
from weldstudio.core.project_io import load_project
from weldstudio.cad.importer import read_geometry


@pytest.fixture
def demo():
    return load_project(EXAMPLES/"demo_project.weldproj")


@pytest.fixture
def scene(demo):
    return {p.id: read_geometry(p) for p in demo.parts}
