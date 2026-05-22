"""
Advanced noise functions for AAA terrain generation.

Includes:
- Enhanced FBM with multiple modes (standard, ridged, warped)
- Tileable Perlin noise (correct gradient wrapping)
- Multi-stage domain warping with decorrelated fields
- Noise composition (add, multiply, blend)
- Performance optimizations for large grids

All fully vectorized with NumPy. Deterministic with seed-based RNG.
"""

import numpy as np
from typing import Tuple, Optional, Literal
import warnings


# ============================================================================
# CONSTANTS & HELPERS
# ============================================================================

# Cache for permutation tables to avoid rebuilding per call
_perm_cache = {}

def _build_perm(seed: int, size: int = 256) -> np.ndarray:
    """Build deterministic permutation table. Uses cache for efficiency."""
    if seed in _perm_cache:
        return _perm_cache[seed]
    
    rng = np.random.default_rng(seed)
    p = np.arange(size, dtype=np.int32)
    rng.shuffle(p)
    perm = np.concatenate([p, p])  # doubled for wrapping
    _perm_cache[seed] = perm
    return perm


def _fade(t: np.ndarray) -> np.ndarray:
    """Smoothstep interpolation (6t^5 - 15t^4 + 10t^3)."""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Linear interpolation."""
    return a + t * (b - a)


def _grad2d(hash_val: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """2D gradient vector from hash. Maps to 8 unit directions."""
    h = hash_val & 7
    u = np.where(h < 4, x, y)
    v = np.where(h < 4, y, x)
    return np.where(h & 1, -u, u) + np.where(h & 2, -v, v)


def _hash2d(x: np.ndarray, y: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Hash 2D integer coordinates. Wraps correctly."""
    return perm[perm[(x.astype(np.int32) & 255)] + (y.astype(np.int32) & 255)]


# ============================================================================
# COORDINATE GRID GENERATION (Precomputed for efficiency)
# ============================================================================

def _make_coordinate_grid(width: int, height: int, 
                         scale: float = 1.0,
                         offset_x: float = 0.0, 
                         offset_y: float = 0.0,
                         dtype: np.dtype = np.float32) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precompute coordinate grids for efficient noise evaluation.
    Returns (x_grid, y_grid) as float32.
    """
    xs = np.linspace(offset_x, offset_x + scale, width, endpoint=False, dtype=dtype)
    ys = np.linspace(offset_y, offset_y + scale, height, endpoint=False, dtype=dtype)
    xg, yg = np.meshgrid(xs, ys)
    return xg, yg


# ============================================================================
# PERLIN NOISE (Classical)
# ============================================================================

def perlin(x: np.ndarray, y: np.ndarray, seed: int = 0, dtype: np.dtype = np.float32) -> np.ndarray:
    """
    True gradient-based 2D Perlin noise.
    Values approximately in [-1, 1].
    """
    perm = _build_perm(seed)
    
    x = x.astype(dtype)
    y = y.astype(dtype)
    
    # Grid cell coordinates
    xi = np.floor(x).astype(np.int32)
    yi = np.floor(y).astype(np.int32)
    
    # Fractional parts
    xf = x - np.floor(x)
    yf = y - np.floor(y)
    
    # Smooth interpolation weights
    u = _fade(xf)
    v = _fade(yf)
    
    # Hash the 4 corner grid points
    aa = _hash2d(xi,     yi,     perm)
    ba = _hash2d(xi + 1, yi,     perm)
    ab = _hash2d(xi,     yi + 1, perm)
    bb = _hash2d(xi + 1, yi + 1, perm)
    
    # Compute gradients and dot products
    g00 = _grad2d(aa, xf,     yf)
    g10 = _grad2d(ba, xf - 1.0, yf)
    g01 = _grad2d(ab, xf,     yf - 1.0)
    g11 = _grad2d(bb, xf - 1.0, yf - 1.0)
    
    # Bilinear interpolation
    x0 = _lerp(g00, g10, u)
    x1 = _lerp(g01, g11, u)
    return _lerp(x0, x1, v).astype(dtype)


# ============================================================================
# TILEABLE PERLIN (Wraps correctly at boundaries)
# ============================================================================

def perlin_tileable(x: np.ndarray, y: np.ndarray, 
                   tile_size: int = 256,
                   seed: int = 0, 
                   dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Perlin noise that tiles seamlessly at boundaries.
    tile_size should be power of 2 for best results.
    """
    x = x.astype(dtype)
    y = y.astype(dtype)
    
    # Wrap coordinates to [0, tile_size)
    x = np.fmod(x * tile_size, tile_size)
    y = np.fmod(y * tile_size, tile_size)
    
    perm = _build_perm(seed)
    
    xi = np.floor(x).astype(np.int32) & (tile_size - 1)
    yi = np.floor(y).astype(np.int32) & (tile_size - 1)
    
    xf = x - np.floor(x)
    yf = y - np.floor(y)
    
    u = _fade(xf)
    v = _fade(yf)
    
    # Wrap gradient lookups
    xi_next = (xi + 1) & (tile_size - 1)
    yi_next = (yi + 1) & (tile_size - 1)
    
    aa = _hash2d(xi,      yi,      perm)
    ba = _hash2d(xi_next, yi,      perm)
    ab = _hash2d(xi,      yi_next, perm)
    bb = _hash2d(xi_next, yi_next, perm)
    
    g00 = _grad2d(aa, xf,     yf)
    g10 = _grad2d(ba, xf - 1.0, yf)
    g01 = _grad2d(ab, xf,     yf - 1.0)
    g11 = _grad2d(bb, xf - 1.0, yf - 1.0)
    
    x0 = _lerp(g00, g10, u)
    x1 = _lerp(g01, g11, u)
    return _lerp(x0, x1, v).astype(dtype)


# ============================================================================
# RIDGED MULTIFRACTAL
# ============================================================================

def ridged_multifractal(x: np.ndarray, y: np.ndarray,
                       octaves: int = 8,
                       lacunarity: float = 2.0,
                       persistence: float = 0.5,
                       seed: int = 0,
                       dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Ridged multifractal noise: creates sharp ridges.
    Formula: |noise| applied at each octave, weighted cascade.
    """
    x = x.astype(dtype)
    y = y.astype(dtype)
    
    amplitude = 1.0
    frequency = 1.0
    result = np.zeros_like(x)
    weight = 1.0
    weight_max = 0.0
    
    for i in range(octaves):
        octave_seed = seed + i
        
        # Scaled coordinates
        px = x * frequency
        py = y * frequency
        
        # Perlin noise
        n = perlin(px, py, octave_seed, dtype)
        
        # Ridge: absolute value, then invert
        n = 1.0 - np.abs(n)
        
        # Weight: higher ridges influence more
        n = n * weight
        result = result + n * amplitude
        
        # Update weight for next octave
        weight = np.clip(n * 2.0, 0.0, 1.0)
        
        # Update for next octave
        amplitude *= persistence
        frequency *= lacunarity
        weight_max += amplitude
    
    # Normalize
    if weight_max > 0:
        result = result / weight_max
    
    return np.clip(result, 0.0, 1.0).astype(dtype)


# ============================================================================
# FRACTIONAL BROWNIAN MOTION (FBM) — Enhanced
# ============================================================================

def fbm(x: np.ndarray, y: np.ndarray,
        octaves: int = 8,
        lacunarity: float = 2.0,
        persistence: float = 0.5,
        seed: int = 0,
        tileable: bool = False,
        tile_size: int = 256,
        dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Fractional Brownian Motion: sum of Perlin octaves.
    
    Args:
        x, y: Coordinate arrays
        octaves: Number of noise octaves
        lacunarity: Frequency multiplier per octave (typically 2.0)
        persistence: Amplitude multiplier per octave (typically 0.5)
        seed: Random seed
        tileable: If True, use tileable Perlin
        tile_size: Size of tile if tileable=True
        dtype: Output dtype (float32 recommended)
    
    Returns:
        FBM result in approximately [-1, 1], normalized to [0, 1]
    """
    x = x.astype(dtype)
    y = y.astype(dtype)
    
    amplitude = 1.0
    frequency = 1.0
    result = np.zeros_like(x)
    amplitude_sum = 0.0
    
    for i in range(octaves):
        octave_seed = seed + i
        
        px = x * frequency
        py = y * frequency
        
        if tileable:
            n = perlin_tileable(px, py, tile_size, octave_seed, dtype)
            # Scale from [0, 1] to [-1, 1]
            n = n * 2.0 - 1.0
        else:
            n = perlin(px, py, octave_seed, dtype)
        
        result = result + n * amplitude
        amplitude_sum += amplitude
        
        amplitude *= persistence
        frequency *= lacunarity
    
    # Normalize to [0, 1]
    result = result / amplitude_sum
    result = (result + 1.0) / 2.0
    
    return np.clip(result, 0.0, 1.0).astype(dtype)


# ============================================================================
# DOMAIN WARPING (Multi-stage with decorrelation)
# ============================================================================

def domain_warp(x: np.ndarray, y: np.ndarray,
                warp_strength: float = 0.5,
                octaves: int = 4,
                lacunarity: float = 2.0,
                persistence: float = 0.5,
                seed: int = 0,
                stages: int = 2,
                dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Domain warping: distort coordinates before noise evaluation.
    Multi-stage with decorrelated warp fields for natural-looking features.
    
    Args:
        x, y: Coordinate arrays
        warp_strength: Magnitude of coordinate distortion
        octaves: FBM octaves for warp field
        lacunarity, persistence: FBM parameters
        seed: Random seed
        stages: Number of warp stages (1-3 recommended)
        dtype: Output dtype
    
    Returns:
        Warped noise values in [0, 1]
    """
    x = x.astype(dtype)
    y = y.astype(dtype)
    
    px = x
    py = y
    
    for stage in range(stages):
        # Generate decorrelated warp fields using different seeds
        seed_x = seed + stage * 1000
        seed_y = seed + stage * 2000
        
        # Warp field (FBM)
        warp_x = fbm(px * 0.5, py * 0.5, octaves, lacunarity, persistence, 
                    seed_x, dtype=dtype)
        warp_y = fbm(px * 0.5, py * 0.5, octaves, lacunarity, persistence, 
                    seed_y, dtype=dtype)
        
        # Apply warping
        strength = warp_strength / (stage + 1)  # Diminish strength per stage
        px = px + (warp_x - 0.5) * 2.0 * strength
        py = py + (warp_y - 0.5) * 2.0 * strength
    
    # Final noise evaluation with warped coordinates
    result = fbm(px, py, octaves, lacunarity, persistence, seed, dtype=dtype)
    
    return result.astype(dtype)


# ============================================================================
# NOISE COMPOSITION (Combining multiple noise functions)
# ============================================================================

def noise_add(noise1: np.ndarray, noise2: np.ndarray, 
              weight1: float = 0.5, weight2: float = 0.5,
              dtype: np.dtype = np.float32) -> np.ndarray:
    """Weighted sum of two noise fields."""
    result = noise1 * weight1 + noise2 * weight2
    total = weight1 + weight2
    if total > 0:
        result = result / total
    return np.clip(result, 0.0, 1.0).astype(dtype)


def noise_multiply(noise1: np.ndarray, noise2: np.ndarray,
                  dtype: np.dtype = np.float32) -> np.ndarray:
    """Multiply two noise fields."""
    return (noise1 * noise2).astype(dtype)


def noise_overlay(base: np.ndarray, overlay: np.ndarray,
                 blend_strength: float = 0.5,
                 dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Overlay blend: combines base and overlay nonlinearly.
    Preserves detail while allowing influence.
    """
    # Overlay blend formula
    mask = overlay > 0.5
    result = np.where(
        mask,
        1.0 - 2.0 * (1.0 - base) * (1.0 - overlay),
        2.0 * base * overlay
    )
    
    # Blend with original
    result = base * (1.0 - blend_strength) + result * blend_strength
    return np.clip(result, 0.0, 1.0).astype(dtype)


# ============================================================================
# CONTINENT MASK (Low-frequency, sea level separation)
# ============================================================================

def continent_mask(x: np.ndarray, y: np.ndarray,
                  seed: int = 0,
                  octaves: int = 5,
                  sea_level: float = 0.4,
                  falloff: float = 0.1,
                  dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Generate continent mask using low-frequency FBM.
    
    Args:
        x, y: Coordinate arrays
        seed: Random seed
        octaves: FBM octaves (fewer for larger continents)
        sea_level: Height threshold for land (0-1)
        falloff: Soft transition zone width
        dtype: Output dtype
    
    Returns:
        Mask where 1=land, 0=ocean, with smooth transition
    """
    # Low-frequency noise for continent shapes
    continent = fbm(x, y, octaves, 2.0, 0.5, seed, dtype=dtype)
    
    # Apply threshold with falloff
    lower = sea_level - falloff / 2.0
    upper = sea_level + falloff / 2.0
    
    # Smooth step between lower and upper
    mask = np.clip((continent - lower) / (upper - lower), 0.0, 1.0)
    
    return mask.astype(dtype)


# ============================================================================
# MOISTURE MAP (Secondary noise for biome determination)
# ============================================================================

def moisture_map(x: np.ndarray, y: np.ndarray,
                seed: int = 0,
                octaves: int = 6,
                dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Generate moisture map for biome classification.
    Uses FBM with different seed than terrain.
    """
    return fbm(x, y, octaves, 2.0, 0.5, seed, dtype=dtype)


# ============================================================================
# BACKWARD COMPATIBILITY WRAPPERS
# ============================================================================

def fbm_noise_2d(width: int, height: int,
                octaves: int = 8,
                lacunarity: float = 2.0,
                persistence: float = 0.5,
                scale: float = 1.0,
                seed: int = 0,
                offset_x: float = 0.0,
                offset_y: float = 0.0) -> np.ndarray:
    """Legacy wrapper. Returns values in [0, 1]."""
    x, y = _make_coordinate_grid(width, height, scale, offset_x, offset_y)
    return fbm(x, y, octaves, lacunarity, persistence, seed)


def ridged_multifractal_2d(width: int, height: int,
                          octaves: int = 8,
                          lacunarity: float = 2.0,
                          persistence: float = 0.5,
                          scale: float = 1.0,
                          seed: int = 0,
                          offset_x: float = 0.0,
                          offset_y: float = 0.0) -> np.ndarray:
    """Legacy wrapper for ridged multifractal."""
    x, y = _make_coordinate_grid(width, height, scale, offset_x, offset_y)
    return ridged_multifractal(x, y, octaves, lacunarity, persistence, seed)


def domain_warp_2d(width: int, height: int,
                  warp_strength: float = 0.5,
                  scale: float = 1.0,
                  octaves: int = 5,
                  seed: int = 0,
                  stages: int = 2,
                  offset_x: float = 0.0,
                  offset_y: float = 0.0) -> np.ndarray:
    """Legacy wrapper for domain warping."""
    x, y = _make_coordinate_grid(width, height, scale, offset_x, offset_y)
    return domain_warp(x, y, warp_strength, octaves, 2.0, 0.5, seed, stages)
