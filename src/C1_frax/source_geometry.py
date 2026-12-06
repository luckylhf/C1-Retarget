"""Resolve user-supplied reference surfaces and identify the bytes in use."""
from pathlib import Path
import json
import os

from .input_errors import MotionInputError


REFERENCE = Path(__file__).parent / 'v8' / 'reference'
SURFACES = {'lafan': 'lafan1_surfaces.json', 'soma': 'soma_surfaces.json'}


def surface_path(source):
    override = os.environ.get('C1_FRAX_SOURCE_GEOMETRY')
    directory = Path(override).expanduser() if override else REFERENCE
    return directory / SURFACES[source]


def load_surface(source):
    path = surface_path(source)
    try:
        surface = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise MotionInputError(
            f'{source} reference geometry could not be read from {path}. '
            f'Set C1_FRAX_SOURCE_GEOMETRY to the directory containing {path.name}.'
        ) from error
    required = ('bones', 'semantic_bones', 'feet') if source == 'lafan' else ('bones', 'semantic_bones')
    missing = [key for key in required if not isinstance(surface, dict) or not isinstance(surface.get(key), dict)]
    if missing:
        raise MotionInputError(f'{source} C1 reference geometry at {path} misses valid {", ".join(missing)}')
    return surface
