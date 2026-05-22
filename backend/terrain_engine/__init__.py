"""
AAA terrain generation engine v3.0.

Core modules:
  - noise: Perlin, simplex, FBM, domain warping, tileable noise
  - flow: Flow direction, accumulation (fully vectorized), river masks
  - erosion: Thermal + hydraulic erosion, river carving, fast modes
  - biome: Biome classification (8 types), material masks, terrain modulation
  - terrain_features: Reusable terrain feature utilities (masks, stamps, erosion)
  - terrain_pipeline: Stage-based orchestrator with 30+ distinct presets

Each preset has unique macro silhouette, geological logic, specialized
generation pipeline, and distinct erosion behavior. All modules use float32,
are deterministic with seed-based generation, and require no scipy
dependency (uses OpenCV for blur operations).
"""

from . import noise
from . import flow
from . import erosion
from . import biome
from . import terrain_features
from .terrain_pipeline import TerrainGenerator, TERRAIN_PRESETS

# Legacy compatibility
from . import noise_advanced as noise_advanced

__version__ = "3.0.0"
__all__ = [
    "noise",
    "flow",
    "erosion",
    "biome",
    "terrain_features",
    "TerrainGenerator",
    "TERRAIN_PRESETS",
]
