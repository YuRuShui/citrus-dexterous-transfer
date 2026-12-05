"""Local input locations for the standalone paper code."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
OBSERVER_MODEL_DIR = ROOT / "observer"
OBSERVER_WORKDIR = Path(os.environ.get("CITRUS_OBSERVER_WORKDIR", "observer-work")).resolve()
FORMAL_SEEDS = tuple(range(10, 20))


@contextmanager
def scene_path(mesh_dir: Path | None = None):
    """Supply the original MJCF with a caller-provided mesh directory."""
    configured = mesh_dir or os.environ.get("CITRUS_MESH_DIR")
    if configured is None:
        raise ValueError("Set CITRUS_MESH_DIR or pass --mesh-dir (see THIRD_PARTY_NOTICES.md)")
    directory = Path(configured).resolve()
    robot_xml = directory.parent / "robot_system.xml"
    with TemporaryDirectory(prefix="citrus-scene-") as temporary:
        path = Path(temporary)
        for name in ("scene.xml", "tabletop_task.xml"):
            (path / name).symlink_to(ROOT / name)
        (path / robot_xml.name).symlink_to(robot_xml)
        (path / "assets").symlink_to(directory, target_is_directory=True)
        yield path / "scene.xml"
