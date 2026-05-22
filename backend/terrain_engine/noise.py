"""
noise.py — Core noise functions for AAA terrain generation.

Provides:
  - Perlin noise (gradient-based, 8-direction)
  - 2D Simplex noise (triangular lattice, no directional bias)
  - Tileable Perlin (wrapped coordinates for seamless tiling)
  - FBM (fractal Brownian motion)
  - Ridged multifractal
  - Multi-stage domain warping with decorrelated fields
  - Continent mask, moisture map
  - Micro-detail noise layer
  - Noise composition (add, multiply, overlay blend)
  - Legacy-compatible wrappers

All functions are fully vectorized with NumPy, deterministic
with seed-based permutation tables, and use float32 throughout.
"""

import numpy as np
import threading
from typing import Tuple, Optional

_perm_cache = {}
_perm_cache_lock = threading.Lock()
_perm_cache_max = 128
_GRAD2D = np.array([
    [1,0],[-1,0],[0,1],[0,-1],
    [1,1],[-1,1],[1,-1],[-1,-1]
], dtype=np.float32)


def _build_perm(seed: int, size: int = 256) -> np.ndarray:
    """Build deterministic permutation table with caching (thread-safe)."""
    with _perm_cache_lock:
        if seed in _perm_cache:
            return _perm_cache[seed]
        rng = np.random.default_rng(seed)
        p = np.arange(size, dtype=np.int32)
        rng.shuffle(p)
        perm = np.concatenate([p, p])
        if len(_perm_cache) >= _perm_cache_max:
            oldest = next(iter(_perm_cache))
            del _perm_cache[oldest]
        _perm_cache[seed] = perm
        return perm


def _fade(t: np.ndarray) -> np.ndarray:
    """6t^5 - 15t^4 + 10t^3 smoothstep."""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a + t * (b - a)


def _grad2d(hash_val: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h = hash_val & 7
    gx = np.where(h & 1, -_GRAD2D[h, 0], _GRAD2D[h, 0])
    gy = np.where(h & 1, -_GRAD2D[h, 1], _GRAD2D[h, 1])
    return gx * x + gy * y


def _hash2d(x: np.ndarray, y: np.ndarray, perm: np.ndarray) -> np.ndarray:
    return perm[perm[(x.astype(np.int32) & 255)] + (y.astype(np.int32) & 255)]


def _make_coordinate_grid(width: int, height: int,
                           scale: float = 1.0,
                           offset_x: float = 0.0,
                           offset_y: float = 0.0,
                           dtype: np.dtype = np.float32) -> Tuple[np.ndarray, np.ndarray]:
    """Create coordinate grid. endpoint=True ensures adjacent chunks
    share exact boundary coordinates for seamless noise."""
    xs = np.linspace(offset_x, offset_x + scale, width, endpoint=True, dtype=dtype)
    ys = np.linspace(offset_y, offset_y + scale, height, endpoint=True, dtype=dtype)
    return np.meshgrid(xs, ys)


# ============================================================================
# PERLIN NOISE
# ============================================================================

def perlin(x: np.ndarray, y: np.ndarray, seed: int = 0,
           dtype: np.dtype = np.float32) -> np.ndarray:
    perm = _build_perm(seed)
    x, y = x.astype(dtype), y.astype(dtype)
    xi, yi = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    xf, yf = x - np.floor(x), y - np.floor(y)
    u, v = _fade(xf), _fade(yf)
    aa = _hash2d(xi, yi, perm)
    ba = _hash2d(xi + 1, yi, perm)
    ab = _hash2d(xi, yi + 1, perm)
    bb = _hash2d(xi + 1, yi + 1, perm)
    return _lerp(
        _lerp(_grad2d(aa, xf, yf), _grad2d(ba, xf - 1.0, yf), u),
        _lerp(_grad2d(ab, xf, yf - 1.0), _grad2d(bb, xf - 1.0, yf - 1.0), u),
        v
    ).astype(dtype)


# ============================================================================
# 2D SIMPLEX NOISE (triangular lattice, no directional bias)
# ============================================================================

def simplex(x: np.ndarray, y: np.ndarray, seed: int = 0,
            dtype: np.dtype = np.float32) -> np.ndarray:
    """
    2D Simplex noise. Uses triangular lattice to eliminate Perlin's
    45/90-degree directional bias. Slightly slower but higher quality.
    """
    F2 = 0.5 * (np.sqrt(3.0) - 1.0)
    G2 = (3.0 - np.sqrt(3.0)) / 6.0
    G2_2 = G2 * 2.0
    G2_12 = G2 + 1.0 / 6.0

    perm = _build_perm(seed)
    x, y = x.astype(dtype), y.astype(dtype)
    s = (x + y) * F2
    xs, ys = x + s, y + s
    xi, yi = np.floor(xs).astype(np.int32), np.floor(ys).astype(np.int32)

    xf0, yf0 = xs - xi, ys - yi
    i1 = (xf0 > yf0).astype(np.int32)
    j1 = 1 - i1

    xf1, yf1 = xf0 - i1 + G2, yf0 - j1 + G2
    xf2, yf2 = xf0 - 1.0 + G2_2, yf0 - 1.0 + G2_2

    xi_mask = xi & 255
    yi_mask = yi & 255

    h0 = perm[perm[xi_mask] + yi_mask]
    h1 = perm[perm[xi_mask + i1] + yi_mask + j1]
    h2 = perm[perm[xi_mask + 1] + yi_mask + 1]

    # Contribution gradients
    t0 = np.maximum(0.5 - xf0 * xf0 - yf0 * yf0, 0.0)
    c0 = (t0 * t0 * t0 * t0) * _simplex_grad(h0, xf0, yf0)

    t1 = np.maximum(0.5 - xf1 * xf1 - yf1 * yf1, 0.0)
    c1 = (t1 * t1 * t1 * t1) * _simplex_grad(h1, xf1, yf1)

    t2 = np.maximum(0.5 - xf2 * xf2 - yf2 * yf2, 0.0)
    c2 = (t2 * t2 * t2 * t2) * _simplex_grad(h2, xf2, yf2)

    result = (c0 + c1 + c2) * 70.0  # Scale to approximate [-1, 1]
    return np.clip(result, -1.0, 1.0).astype(dtype)


_SSG = np.array([[1,0],[-1,0],[0,1],[0,-1],
                 [1,1],[-1,1],[1,-1],[-1,-1]], dtype=np.float32)

def _simplex_grad(hash_val: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    h = hash_val & 7
    return _SSG[h, 0] * dx + _SSG[h, 1] * dy


# ============================================================================
# TILEABLE PERLIN NOISE
# ============================================================================

def perlin_tileable(x: np.ndarray, y: np.ndarray,
                    tile_size: int = 256,
                    seed: int = 0,
                    dtype: np.dtype = np.float32) -> np.ndarray:
    x, y = x.astype(dtype), y.astype(dtype)
    x = np.fmod(x * tile_size, tile_size)
    y = np.fmod(y * tile_size, tile_size)
    perm = _build_perm(seed)
    xi = np.floor(x).astype(np.int32) & (tile_size - 1)
    yi = np.floor(y).astype(np.int32) & (tile_size - 1)
    xf, yf = x - np.floor(x), y - np.floor(y)
    u, v = _fade(xf), _fade(yf)
    xi_n, yi_n = (xi + 1) & (tile_size - 1), (yi + 1) & (tile_size - 1)
    aa = _hash2d(xi, yi, perm)
    ba = _hash2d(xi_n, yi, perm)
    ab = _hash2d(xi, yi_n, perm)
    bb = _hash2d(xi_n, yi_n, perm)
    return _lerp(
        _lerp(_grad2d(aa, xf, yf), _grad2d(ba, xf - 1.0, yf), u),
        _lerp(_grad2d(ab, xf, yf - 1.0), _grad2d(bb, xf - 1.0, yf - 1.0), u),
        v
    ).astype(dtype)


# ============================================================================
# RIDGED MULTIFRACTAL
# ============================================================================

def ridged_multifractal(x: np.ndarray, y: np.ndarray,
                        octaves: int = 8,
                        lacunarity: float = 2.0,
                        persistence: float = 0.5,
                        seed: int = 0,
                        dtype: np.dtype = np.float32) -> np.ndarray:
    x, y = x.astype(dtype), y.astype(dtype)
    result = np.zeros_like(x)
    amp, freq, weight, norm = 1.0, 1.0, 1.0, 0.0
    for i in range(octaves):
        n = perlin(x * freq, y * freq, seed + i, dtype)
        n = 1.0 - np.abs(n)
        n *= weight
        result += n * amp
        weight = np.clip(n * 2.0, 0.0, 1.0)
        norm += amp
        amp *= persistence
        freq *= lacunarity
    return np.clip(result / norm, 0.0, 1.0).astype(dtype) if norm > 0 else result.astype(dtype)


# ============================================================================
# FRACTIONAL BROWNIAN MOTION
# ============================================================================

def fbm(x: np.ndarray, y: np.ndarray,
        octaves: int = 8,
        lacunarity: float = 2.0,
        persistence: float = 0.5,
        seed: int = 0,
        tileable: bool = False,
        tile_size: int = 256,
        dtype: np.dtype = np.float32) -> np.ndarray:
    x, y = x.astype(dtype), y.astype(dtype)
    amp, freq, result, norm = 1.0, 1.0, np.zeros_like(x), 0.0
    for i in range(octaves):
        px, py = x * freq, y * freq
        if tileable:
            n = perlin_tileable(px, py, tile_size, seed + i, dtype) * 2.0 - 1.0
        else:
            n = perlin(px, py, seed + i, dtype)
        result += n * amp
        norm += amp
        amp *= persistence
        freq *= lacunarity
    result = result / norm
    return np.clip((result + 1.0) / 2.0, 0.0, 1.0).astype(dtype)


# ============================================================================
# DOMAIN WARPING (multi-stage with decorrelated fields)
# ============================================================================

def domain_warp(x: np.ndarray, y: np.ndarray,
                warp_strength: float = 0.5,
                octaves: int = 4,
                lacunarity: float = 2.0,
                persistence: float = 0.5,
                seed: int = 0,
                stages: int = 2,
                dtype: np.dtype = np.float32) -> np.ndarray:
    x, y = x.astype(dtype), y.astype(dtype)
    px, py = x, y
    for stage in range(stages):
        sx = seed + stage * 1000 + 1
        sy = seed + stage * 2000 + 2
        strength = warp_strength / (stage + 1)
        wx = fbm(px * 0.5, py * 0.5, octaves, lacunarity, persistence, sx, dtype=dtype)
        wy = fbm(px * 0.5, py * 0.5, octaves, lacunarity, persistence, sy, dtype=dtype)
        px = px + (wx - 0.5) * 2.0 * strength
        py = py + (wy - 0.5) * 2.0 * strength
    return fbm(px, py, octaves, lacunarity, persistence, seed, dtype=dtype)


# ============================================================================
# CONTINENT MASK
# ============================================================================

def continent_mask(x: np.ndarray, y: np.ndarray,
                   seed: int = 0,
                   octaves: int = 5,
                   sea_level: float = 0.4,
                   falloff: float = 0.1,
                   dtype: np.dtype = np.float32) -> np.ndarray:
    continent = fbm(x, y, octaves, 2.0, 0.5, seed, dtype=dtype)
    lower = sea_level - falloff / 2.0
    upper = sea_level + falloff / 2.0
    return np.clip((continent - lower) / (upper - lower), 0.0, 1.0).astype(dtype)


# ============================================================================
# MOISTURE MAP
# ============================================================================

def moisture_map(x: np.ndarray, y: np.ndarray,
                 seed: int = 0,
                 octaves: int = 6,
                 dtype: np.dtype = np.float32) -> np.ndarray:
    return fbm(x, y, octaves, 2.0, 0.5, seed, dtype=dtype)


# ============================================================================
# MICRO-DETAIL NOISE LAYER
# ============================================================================

def micro_detail(x: np.ndarray, y: np.ndarray,
                 seed: int = 0,
                 strength: float = 0.05,
                 detail_octaves: int = 3,
                 dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Generate high-frequency micro-detail noise for surface texture.
    Added on top of base terrain for natural surface variation.
    """
    detail = fbm(x * 8.0, y * 8.0, detail_octaves, 2.0, 0.5, seed + 9999, dtype=dtype)
    detail = (detail - 0.5) * 2.0 * strength
    return detail.astype(dtype)


# ============================================================================
# NOISE COMPOSITION
# ============================================================================

def noise_add(n1: np.ndarray, n2: np.ndarray,
              w1: float = 0.5, w2: float = 0.5,
              dtype: np.dtype = np.float32) -> np.ndarray:
    t = w1 + w2
    return np.clip((n1 * w1 + n2 * w2) / t, 0.0, 1.0).astype(dtype) if t > 0 else np.clip(n1 * 0.5 + n2 * 0.5, 0.0, 1.0).astype(dtype)


def noise_multiply(n1: np.ndarray, n2: np.ndarray,
                   dtype: np.dtype = np.float32) -> np.ndarray:
    return np.clip(n1 * n2, 0.0, 1.0).astype(dtype)


def noise_overlay(base: np.ndarray, overlay: np.ndarray,
                  blend_strength: float = 0.5,
                  dtype: np.dtype = np.float32) -> np.ndarray:
    mask = overlay > 0.5
    result = np.where(mask,
                      1.0 - 2.0 * (1.0 - base) * (1.0 - overlay),
                      2.0 * base * overlay)
    return np.clip(base * (1.0 - blend_strength) + result * blend_strength, 0.0, 1.0).astype(dtype)


# ============================================================================
# LEGACY WRAPPERS (backward compatible)
# ============================================================================

def fbm_noise_2d(width: int, height: int,
                 octaves: int = 8,
                 lacunarity: float = 2.0,
                 persistence: float = 0.5,
                 scale: float = 1.0,
                 seed: int = 0,
                 offset_x: float = 0.0,
                 offset_y: float = 0.0) -> np.ndarray:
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
    x, y = _make_coordinate_grid(width, height, scale, offset_x, offset_y)
    return domain_warp(x, y, warp_strength, octaves, 2.0, 0.5, seed, stages)
