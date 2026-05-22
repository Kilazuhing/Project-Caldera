"""
Base mathematical terrain functions.
All return NumPy float32 arrays of shape (height, width).
Values are generally in [0, 1] unless noted.
"""

import numpy as np
from terrain_engine.noise import (
    perlin_noise_2d, fbm_noise_2d, ridged_noise_2d,
    voronoi_noise_2d, gaussian_peak_2d, gradient_slope_2d,
    sine_wave_2d, radial_distance_2d, value_noise_2d,
    domain_warp_noise_2d,
)


# ---------------------------------------------------------------------------
# Normalisation helper
# ---------------------------------------------------------------------------

def normalize(arr: np.ndarray) -> np.ndarray:
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-9:
        return np.zeros_like(arr)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


# ---------------------------------------------------------------------------
# Perlin wrappers — normalised to [0,1]
# ---------------------------------------------------------------------------

def base_perlin(w, h, scale=4.0, seed=0, **kw) -> np.ndarray:
    raw = perlin_noise_2d(w, h, scale=scale, seed=seed)
    return normalize(raw)


def base_fbm(w, h, scale=4.0, octaves=6, persistence=0.5, lacunarity=2.0, seed=0, **kw) -> np.ndarray:
    raw = fbm_noise_2d(w, h, octaves=octaves, lacunarity=lacunarity,
                       persistence=persistence, scale=scale, seed=seed)
    return normalize(raw)


def base_ridged(w, h, scale=4.0, octaves=6, seed=0, sharpness=1.0, **kw) -> np.ndarray:
    return ridged_noise_2d(w, h, octaves=octaves, scale=scale, seed=seed, sharpness=sharpness)


def base_voronoi(w, h, num_points=40, seed=0, invert=False, **kw) -> np.ndarray:
    return voronoi_noise_2d(w, h, num_points=num_points, seed=seed, invert=invert)


def base_value_noise(w, h, scale=4.0, seed=0, **kw) -> np.ndarray:
    return value_noise_2d(w, h, scale=scale, seed=seed)


def base_gaussian_peak(w, h, cx=0.5, cy=0.5, sx=0.25, sy=0.25, seed=0, **kw) -> np.ndarray:
    return gaussian_peak_2d(w, h, cx=cx, cy=cy, sigma_x=sx, sigma_y=sy)


def base_gaussian_valley(w, h, cx=0.5, cy=0.5, sx=0.25, sy=0.25, seed=0, **kw) -> np.ndarray:
    return gaussian_peak_2d(w, h, cx=cx, cy=cy, sigma_x=sx, sigma_y=sy, invert=True)


def base_gradient(w, h, angle=0.0, seed=0, **kw) -> np.ndarray:
    return gradient_slope_2d(w, h, angle=angle)


def base_sine(w, h, freq_x=2.0, freq_y=2.0, phase=0.0, angle=0.0, seed=0, **kw) -> np.ndarray:
    raw = sine_wave_2d(w, h, frequency_x=freq_x, frequency_y=freq_y, phase=phase, angle=angle)
    return normalize(raw)


def base_radial(w, h, cx=0.5, cy=0.5, power=1.0, invert=False, seed=0, **kw) -> np.ndarray:
    return radial_distance_2d(w, h, cx=cx, cy=cy, power=power, invert=invert)


def base_domain_warp(w, h, scale=4.0, warp_strength=0.5, octaves=5, seed=0, **kw) -> np.ndarray:
    raw = domain_warp_noise_2d(w, h, warp_strength=warp_strength, scale=scale, octaves=octaves, seed=seed)
    return normalize(raw)
