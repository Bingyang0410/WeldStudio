import pytest

from weldstudio import EXAMPLES
from weldstudio.core.project_io import load_project
from weldstudio.cad.importer import read_geometry
from weldstudio.robot.robot_lib import iaii_cas_root


@pytest.fixture(scope="session")
def iaii_assets():
    """Only a source-only checkout may omit the entire offline snapshot."""
    root = iaii_cas_root()
    if not root.exists():
        pytest.skip("本机未提供离线资产 assets/third_party/iaii_cas/")
    # A partial snapshot must still run the inventory and integrity checks.
    return root


@pytest.fixture
def demo():
    return load_project(EXAMPLES/"demo_project.weldproj")


@pytest.fixture
def scene(demo):
    return {p.id: read_geometry(p) for p in demo.parts}
