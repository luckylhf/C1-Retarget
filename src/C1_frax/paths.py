import os
import hashlib
from .robot_profile import ASSET_DIRECTORY
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get("C1_FRAX_ASSETS", ROOT / ASSET_DIRECTORY)).expanduser().resolve()


def is_runtime_asset(relative):
    path = Path(relative)
    return path.as_posix() not in {"README.md", "LICENSE"} and not any(
        part == ".DS_Store" or part.startswith("._") for part in path.parts
    )


def asset_fingerprints(root=None, *, digest=None):
    root = ASSETS if root is None else Path(root)
    if digest is None:
        def digest(path):
            with path.open('rb') as stream:
                return hashlib.file_digest(stream, 'sha256').hexdigest()
    return {
        path.relative_to(root).as_posix(): digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and is_runtime_asset(path.relative_to(root))
    }
