"""
biome.py — Biome classification and terrain modulation.

Classifies terrain into biomes based on:
  - Height (elevation)
  - Slope (steepness)
  - Moisture (precipitation proxy)

Biomes: Snow, Tundra, Rock, Grassland, Forest, Desert, Sand, Swamp
Each biome modifies terrain differently for natural variety.

Also generates material masks for: snow, rock, grass, sand, water, desert.

All OpenCV-based smoothing (no scipy dependency).
"""

import numpy as np
from enum import IntEnum
from typing import Dict, Tuple


class BiomeType(IntEnum):
    WATER = -1
    SNOW = 0
    TUNDRA = 1
    ROCK = 2
    GRASSLAND = 3
    FOREST = 4
    DESERT = 5
    SAND = 6
    SWAMP = 7


BIOME_NAMES = {
    BiomeType.SNOW: "Snow",
    BiomeType.TUNDRA: "Tundra",
    BiomeType.ROCK: "Rock",
    BiomeType.GRASSLAND: "Grassland",
    BiomeType.FOREST: "Forest",
    BiomeType.DESERT: "Desert",
    BiomeType.SAND: "Sand",
    BiomeType.SWAMP: "Swamp",
}


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur using OpenCV (scipy-free)."""
    if sigma <= 0:
        return arr
    import cv2
    k = max(3, int(sigma * 4) | 1)
    return cv2.GaussianBlur(arr.astype(np.float32), (k, k), sigma)


# ============================================================================
# BIOME CLASSIFICATION
# ============================================================================

def classify_biomes(heightmap: np.ndarray,
                    slope: np.ndarray,
                    moisture: np.ndarray,
                    sea_level: float = 0.3,
                    dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Classify each pixel into a biome based on height, slope, moisture.

    Rules (ordered by priority):
      - Water: height < sea_level
      - Snow: height >= 0.7
      - Tundra: height >= 0.55, moderate moisture
      - Rock: slope >= 0.35, height >= 0.45
      - Sand: near water (height < sea_level + 0.12), flat
      - Swamp: flat, high moisture, low elevation
      - Desert: moisture < 0.25, height < 0.6
      - Forest: moisture >= 0.45, moderate elevation
      - Grassland: everything else above water
    """
    h, w = heightmap.shape
    hm = heightmap.astype(np.float32)
    sl = slope.astype(np.float32)
    ms = moisture.astype(np.float32)

    biome = np.full((h, w), -2, dtype=np.int32)

    # Water
    mask_water = hm < sea_level
    biome = np.where(mask_water, BiomeType.WATER, biome)

    above_water = hm >= sea_level

    # Snow (high altitude)
    mask_snow = above_water & (hm >= 0.70)
    biome = np.where(mask_snow, BiomeType.SNOW, biome)

    # Tundra (high altitude, moderate moisture)
    mask_tundra = above_water & (hm >= 0.55) & (hm < 0.70) & (ms >= 0.3)
    biome = np.where(mask_tundra, BiomeType.TUNDRA, biome)

    # Rock (steep slopes)
    mask_rock = above_water & (sl >= 0.35) & (hm >= 0.45)
    biome = np.where(mask_rock, BiomeType.ROCK, biome)

    # Sand (near water)
    mask_sand = above_water & (hm < sea_level + 0.12) & (sl < 0.15) & (biome < 0)
    biome = np.where(mask_sand, BiomeType.SAND, biome)

    # Swamp (flat, wet, low)
    mask_swamp = above_water & (ms >= 0.6) & (sl < 0.1) & (hm < sea_level + 0.25) & (biome < 0)
    biome = np.where(mask_swamp, BiomeType.SWAMP, biome)

    # Desert (dry)
    mask_desert = above_water & (ms < 0.25) & (hm < 0.6) & (biome < 0)
    biome = np.where(mask_desert, BiomeType.DESERT, biome)

    # Forest (moist, moderate)
    mask_forest = above_water & (ms >= 0.45) & (hm < 0.55) & (biome < 0)
    biome = np.where(mask_forest, BiomeType.FOREST, biome)

    # Grassland (default)
    mask_grass = above_water & (biome < 0)
    biome = np.where(mask_grass, BiomeType.GRASSLAND, biome)

    return biome.astype(dtype)


def biome_blend_smooth(biome_map: np.ndarray,
                       blend_radius: int = 3,
                       dtype: np.dtype = np.float32) -> np.ndarray:
    """Smooth biome boundaries with Gaussian blur per biome."""
    import cv2
    result = np.zeros_like(biome_map, dtype=dtype)
    for b_id in set(int(x) for x in np.unique(biome_map)):
        mask = (biome_map == b_id).astype(np.float32)
        if blend_radius > 0:
            k = blend_radius * 2 + 1
            smoothed = cv2.GaussianBlur(mask, (k, k), blend_radius)
        else:
            smoothed = mask
        result += smoothed * b_id
    return result.astype(dtype)


# ============================================================================
# BIOME-BASED TERRAIN MODULATION
# ============================================================================

def modulate_by_biome(heightmap: np.ndarray,
                      biome_map: np.ndarray,
                      modulation_strength: float = 0.3,
                      dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Modify terrain based on biome:
      - Snow: slight increase, smooth
      - Tundra: small bumps
      - Rock: add jagged detail
      - Grassland: gentle rolling
      - Forest: add micro-variation
      - Desert: smooth dunes
      - Sand: beach ripple pattern
      - Swamp: very flat
    """
    hm = heightmap.astype(np.float32)
    mod = hm.copy()
    h, w = hm.shape

    y = np.arange(h, dtype=np.float32).reshape(-1, 1) / h
    x = np.arange(w, dtype=np.float32).reshape(1, -1) / w
    xx, yy = np.meshgrid(x, y)

    for b_id, mult in [(BiomeType.SNOW, 0.03),
                       (BiomeType.TUNDRA, 0.02),
                       (BiomeType.ROCK, 0.06),
                       (BiomeType.FOREST, 0.04),
                       (BiomeType.SAND, 0.03),
                       (BiomeType.DESERT, -0.02)]:
        mask = (biome_map == b_id).astype(np.float32)
        if mask.sum() == 0:
            continue
        if b_id == BiomeType.ROCK:
            rng = np.random.default_rng(42)
            mod += mask * mult * modulation_strength * rng.normal(0, 1, hm.shape)
        elif b_id == BiomeType.SAND:
            mod += mask * np.sin(xx * 10.0 + yy * 8.0) * mult * modulation_strength
        elif b_id == BiomeType.DESERT:
            mod += mask * np.sin(xx * 6.0) * np.cos(yy * 5.0) * 0.02 * modulation_strength
        else:
            mod += mask * mult * modulation_strength

    return np.clip(mod, 0.0, 1.0).astype(dtype)


# ============================================================================
# MATERIAL MASKS
# ============================================================================

def generate_material_masks(heightmap: np.ndarray,
                            slope: np.ndarray,
                            biome_map: np.ndarray,
                            sea_level: float = 0.3,
                            dtype: np.dtype = np.float32) -> Dict[str, np.ndarray]:
    """
    Generate per-pixel material strength masks for texturing.
    Each mask is [0, 1] representing material influence.

    Materials: snow, rock, grass, sand, water, desert, tundra, forest, swamp
    """
    hm = heightmap.astype(np.float32)
    sl = slope.astype(np.float32)
    bm = biome_map.astype(np.float32)

    masks = {}

    # Snow: biome == SNOW, gentle slopes
    masks['snow'] = np.where(
        (bm == BiomeType.SNOW) & (sl < 0.3), 1.0, 0.0
    ).astype(dtype)

    # Rock: steep slopes or ROCK biome
    masks['rock'] = np.where(
        (sl > 0.35) | (bm == BiomeType.ROCK), 1.0, 0.0
    ).astype(dtype)

    # Grass: GRASSLAND or FOREST, gentle slopes, mid elevation
    masks['grass'] = np.where(
        ((bm == BiomeType.GRASSLAND) | (bm == BiomeType.FOREST)) &
        (sl < 0.25) & (hm > sea_level) & (hm < 0.65), 1.0, 0.0
    ).astype(dtype)

    # Sand: SAND biome or near water
    masks['sand'] = np.where(
        (bm == BiomeType.SAND) | (hm < sea_level + 0.08), 1.0, 0.0
    ).astype(dtype)

    # Water: below sea level
    masks['water'] = np.where(hm < sea_level, 1.0, 0.0).astype(dtype)

    # Desert: DESERT biome
    masks['desert'] = np.where(
        (bm == BiomeType.DESERT) & (sl < 0.2), 1.0, 0.0
    ).astype(dtype)

    # Tundra
    masks['tundra'] = np.where(
        bm == BiomeType.TUNDRA, 1.0, 0.0
    ).astype(dtype)

    # Forest
    masks['forest'] = np.where(
        (bm == BiomeType.FOREST) & (sl < 0.25), 1.0, 0.0
    ).astype(dtype)

    # Normalize so all masks sum to at most 1 per pixel
    total = np.zeros_like(hm)
    for m in masks.values():
        total += m
    total = np.maximum(total, 1.0)
    for k in masks:
        masks[k] = (masks[k] / total).astype(dtype)

    return masks


def smooth_material_transitions(masks: Dict[str, np.ndarray],
                                smoothing_radius: int = 2) -> Dict[str, np.ndarray]:
    """Smooth material mask edges for natural transitions."""
    smoothed = {}
    for material, mask in masks.items():
        smoothed[material] = _gaussian_blur(mask, smoothing_radius)

    # Renormalize
    total = np.zeros_like(list(smoothed.values())[0])
    for m in smoothed.values():
        total += m
    total = np.maximum(total, 1e-6)
    for k in smoothed:
        smoothed[k] = (smoothed[k] / total).astype(np.float32)

    return smoothed


# ============================================================================
# BIOME STATISTICS
# ============================================================================

def biome_distribution(biome_map: np.ndarray) -> Dict[str, float]:
    """Percentage of each biome in the terrain (including Water).
    Rounds fractional values from blending to nearest biome ID."""
    total = biome_map.size
    rounded = np.round(biome_map).astype(np.int32)
    dist = {}
    for b_id in BiomeType:
        count = int(np.sum(rounded == b_id))
        if count > 0:
            name = BIOME_NAMES.get(b_id, "Water" if b_id == BiomeType.WATER else f"Unknown({b_id})")
            dist[name] = (count / total) * 100.0
    return dist


def biome_at_position(biome_map: np.ndarray, x: int, y: int) -> str:
    """Biome name at a specific pixel position."""
    b_id = int(biome_map[y, x])
    return BIOME_NAMES.get(b_id, "Water") if b_id == -1 else BIOME_NAMES.get(b_id, "Unknown")
