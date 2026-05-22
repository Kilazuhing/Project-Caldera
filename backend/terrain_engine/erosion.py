"""
erosion.py — Physically-based terrain erosion simulation.

Implements:
  - Thermal erosion: angle-of-repose slope diffusion (convolution-based)
  - Hydraulic erosion: water flow, sediment transport, deposition
  - River carving: flow-guided channel excavation with width variation
  - Fast approximation modes for real-time generation
  - Combined erosion pipeline

All operations are vectorized NumPy. No Python pixel loops.
Uses OpenCV for Gaussian blur (scipy-free).
"""

import numpy as np
from typing import Optional


# ============================================================================
# THERMAL EROSION
# ============================================================================

def thermal_erosion(heightmap: np.ndarray,
                    angle_of_repose: float = 45.0,
                    iterations: int = 5,
                    strength: float = 1.0,
                    dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Gravity-driven slope diffusion. Material moves downhill until
    slope is below the angle of repose.
    Uses convolution-based neighbor averaging for stability.
    """
    hm = np.nan_to_num(heightmap.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    tan_angle = np.tan(np.radians(angle_of_repose))
    dt = strength * 0.1

    for _ in range(iterations):
        # Compute slope to all 8 neighbors
        total_movement = np.zeros_like(hm)
        for dy, dx, dist in [(-1, -1, 1.414), (-1, 0, 1.0), (-1, 1, 1.414),
                             (0, -1, 1.0),                 (0, 1, 1.0),
                             (1, -1, 1.414), (1, 0, 1.0), (1, 1, 1.414)]:
            neighbor = np.roll(np.roll(hm, dy, axis=0), dx, axis=1)
            diff = hm - neighbor
            max_diff = dist * tan_angle
            excess = np.maximum(diff - max_diff, 0.0)
            total_movement += excess * dt / 8.0

        hm -= total_movement

    return hm.astype(dtype)


def thermal_erosion_fast(heightmap: np.ndarray,
                         angle_of_repose: float = 45.0,
                         strength: float = 0.1,
                         iterations: int = 3,
                         dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Fast thermal erosion using Laplacian diffusion.
    ~3x faster than full 8-direction version.
    Good for real-time preview.
    """
    hm = np.nan_to_num(heightmap.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    tan_angle = np.tan(np.radians(angle_of_repose))

    for _ in range(iterations):
        d_x = np.roll(hm, 1, axis=1) + np.roll(hm, -1, axis=1) - 2.0 * hm
        d_y = np.roll(hm, 1, axis=0) + np.roll(hm, -1, axis=0) - 2.0 * hm
        laplacian = (d_x + d_y) * 0.25
        adjustment = np.maximum(np.abs(laplacian) - tan_angle * 0.5, 0.0)
        hm -= adjustment * strength * 0.5

    return hm.astype(dtype)


# ============================================================================
# HYDRAULIC EROSION (sediment transport model)
# ============================================================================

def hydraulic_erosion(heightmap: np.ndarray,
                      flow_accumulation: np.ndarray,
                      slope: np.ndarray,
                      erosion_rate: float = 0.02,
                      deposition_rate: float = 0.02,
                      iterations: int = 5,
                      water_level: float = 0.05,
                      dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Hydraulic erosion with sediment capacity model.

    For each pixel:
      - Water depth derives from flow accumulation
      - Sediment capacity = water_depth × slope × erosion_rate
      - Erode when capacity is high (remove material)
      - Deposit when capacity is low (add material back)

    This is a simplified but physically-inspired model that produces
    realistic river valleys, canyons, and alluvial fans.
    """
    hm = np.nan_to_num(heightmap.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    acc = np.nan_to_num(flow_accumulation.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    slp = np.nan_to_num(slope.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # Normalize accumulation to [0, 1]
    acc_max = acc.max()
    if acc_max > 0:
        acc_norm = acc / acc_max
    else:
        acc_norm = acc

    # Sediment buffer
    sediment = np.zeros_like(hm)

    for iteration in range(iterations):
        # Water depth combines base flow + accumulation
        water_depth = water_level + acc_norm * (1.0 - water_level)

        # Sediment capacity: more water + steeper slope = more erosion
        capacity = water_depth * slp * erosion_rate

        # Erode: remove material where capacity > sediment
        to_erode = np.maximum(capacity - sediment, 0.0) * 0.1
        hm -= to_erode
        sediment += to_erode

        # Deposit: add material where sediment > capacity
        to_deposit = np.maximum(sediment - capacity, 0.0) * deposition_rate * 0.1
        hm += to_deposit
        sediment -= to_deposit

        # Smooth sediment transport: diffuse small amounts
        # (represents water carrying sediment downstream)
        sediment = (sediment +
                    np.roll(sediment, 1, axis=0) * 0.1 +
                    np.roll(sediment, -1, axis=0) * 0.1 +
                    np.roll(sediment, 1, axis=1) * 0.1 +
                    np.roll(sediment, -1, axis=1) * 0.1) / 1.4

    return hm.astype(dtype)


def hydraulic_erosion_fast(heightmap: np.ndarray,
                           erosion_strength: float = 0.05,
                           iterations: int = 3,
                           dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Fast hydraulic erosion without explicit flow simulation.
    Uses valley detection and smoothing.
    Good for real-time applications.
    """
    hm = np.nan_to_num(heightmap.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    for _ in range(iterations):
        # Detect local valleys
        min_n = np.minimum(
            np.minimum(np.roll(hm, 1, axis=0), np.roll(hm, -1, axis=0)),
            np.minimum(np.roll(hm, 1, axis=1), np.roll(hm, -1, axis=1))
        )
        valley = np.maximum(min_n - hm + 0.05, 0.0)

        # Average of cardinal neighbors
        avg = (np.roll(hm, 1, axis=0) + np.roll(hm, -1, axis=0) +
               np.roll(hm, 1, axis=1) + np.roll(hm, -1, axis=1)) / 4.0

        # Smooth valleys
        hm = hm * (1.0 - valley * erosion_strength) + \
             avg * (valley * erosion_strength)

    return hm.astype(dtype)


# ============================================================================
# RIVER CARVING
# ============================================================================

def carve_rivers(heightmap: np.ndarray,
                 river_mask: np.ndarray,
                 carve_depth: float = 0.15,
                 width_variation: float = 0.5,
                 smoothing: int = 3,
                 dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Carve river channels with natural width variation.
    Uses noise-based width modulation for organic channels.
    """
    hm = np.nan_to_num(heightmap.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    river = np.nan_to_num(river_mask.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # Add width variation using Perlin-like modulation
    h, w = hm.shape
    y = np.arange(h, dtype=np.float32).reshape(-1, 1) / h * 20.0
    x = np.arange(w, dtype=np.float32).reshape(1, -1) / w * 20.0
    width_mod = 0.5 + 0.5 * np.sin(x * 3.0 + y * 2.5)
    width_mod = width_mod * width_variation + (1.0 - width_variation)

    # Apply width modulation to river mask
    carving = river * carve_depth * width_mod

    # Smooth channel edges
    if smoothing > 0:
        import cv2
        k = smoothing * 2 + 1
        carving = cv2.GaussianBlur(carving, (k, k), smoothing)

    hm -= carving
    return hm.astype(dtype)


# ============================================================================
# COMBINED EROSION PIPELINE
# ============================================================================

def erosion_pipeline(heightmap: np.ndarray,
                     flow_x: np.ndarray,
                     flow_y: np.ndarray,
                     flow_accumulation: np.ndarray,
                     thermal_strength: float = 0.2,
                     hydraulic_strength: float = 0.2,
                     river_carve: float = 0.1,
                     fast_mode: bool = False,
                     iterations: int = 5,
                     dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Complete erosion pipeline:
      1. Thermal (slope diffusion)
      2. Hydraulic (water carving, sediment transport)
      3. River carving (flow-guided channel excavation)

    All steps are optional controlled by their strength parameters.
    """
    hm = np.nan_to_num(heightmap.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    hm = np.clip(hm, 0.0, 1.0)
    flow_acc = np.nan_to_num(flow_accumulation.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0) if flow_accumulation is not None else None

    # 1. Thermal erosion
    if thermal_strength > 0:
        if fast_mode:
            hm = thermal_erosion_fast(hm, strength=thermal_strength,
                                      iterations=max(1, iterations // 2))
        else:
            hm = thermal_erosion(hm, strength=thermal_strength,
                                 iterations=iterations)

    # 2. Hydraulic erosion
    if hydraulic_strength > 0 and flow_acc is not None:
        from . import flow as _flow
        slp = _flow.slope_map(hm)
        if fast_mode:
            hm = hydraulic_erosion_fast(hm, erosion_strength=hydraulic_strength,
                                        iterations=max(1, iterations // 2))
        else:
            hm = hydraulic_erosion(hm, flow_acc, slp,
                                   erosion_rate=hydraulic_strength,
                                   deposition_rate=hydraulic_strength * 0.5,
                                   iterations=iterations)

    # 3. River carving
    if river_carve > 0 and flow_acc is not None:
        if flow_acc.max() > flow_acc.min():
            threshold_val = np.percentile(flow_acc, 95)
            river_mask = (flow_acc > threshold_val).astype(np.float32)
            import cv2
            river_mask = cv2.GaussianBlur(river_mask, (5, 5), 2.0)
            hm = carve_rivers(hm, river_mask, carve_depth=river_carve * 0.15)

    return np.clip(hm, 0.0, 1.0).astype(dtype)


# ============================================================================
# ANALYSIS
# ============================================================================

def erosion_difference(original: np.ndarray, eroded: np.ndarray) -> np.ndarray:
    """Map of material removed by erosion."""
    return np.clip(original - eroded, 0.0, 1.0).astype(np.float32)


def deposition_map(original: np.ndarray, eroded: np.ndarray) -> np.ndarray:
    """Map of material deposited."""
    return np.clip(eroded - original, 0.0, 1.0).astype(np.float32)
