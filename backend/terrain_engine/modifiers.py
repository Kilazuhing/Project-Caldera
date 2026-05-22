"""
Terrain modifier functions.
All accept and return float32 NumPy arrays of shape (H, W), values in [0, 1]
unless noted.
"""

import numpy as np
import cv2


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def normalize(arr: np.ndarray) -> np.ndarray:
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-9:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


# ---------------------------------------------------------------------------
# Smoothing / Blurring
# ---------------------------------------------------------------------------

def gaussian_blur(arr: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """
    Gaussian blur via OpenCV. sigma controls spread in pixels.
    """
    ksize = int(sigma * 6) | 1  # ensure odd
    ksize = max(3, ksize)
    return cv2.GaussianBlur(arr.astype(np.float32), (ksize, ksize), sigma)


def box_blur(arr: np.ndarray, radius: int = 3) -> np.ndarray:
    ksize = max(3, radius * 2 + 1)
    return cv2.blur(arr.astype(np.float32), (ksize, ksize))


# ---------------------------------------------------------------------------
# Sharpening
# ---------------------------------------------------------------------------

def sharpen(arr: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    Unsharp masking: amplify high-frequency detail.
    """
    blurred = gaussian_blur(arr, sigma=2.0)
    detail = arr - blurred
    return np.clip(arr + strength * detail, 0, 1).astype(np.float32)


def laplacian_sharpen(arr: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """
    Laplacian-based sharpening.
    """
    lap = cv2.Laplacian(arr.astype(np.float32), cv2.CV_32F, ksize=3)
    return np.clip(arr - strength * lap, 0, 1).astype(np.float32)


# ---------------------------------------------------------------------------
# Clamping & Range
# ---------------------------------------------------------------------------

def clamp(arr: np.ndarray, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    return np.clip(arr, lo, hi).astype(np.float32)


def remap(arr: np.ndarray, src_lo: float = 0.0, src_hi: float = 1.0,
          dst_lo: float = 0.0, dst_hi: float = 1.0) -> np.ndarray:
    t = np.clip((arr - src_lo) / (src_hi - src_lo + 1e-9), 0, 1)
    return (dst_lo + t * (dst_hi - dst_lo)).astype(np.float32)


# ---------------------------------------------------------------------------
# Terracing (Quantisation)
# ---------------------------------------------------------------------------

def terrace(arr: np.ndarray, levels: int = 8, blend: float = 0.3) -> np.ndarray:
    """
    Quantise heights into discrete terraces with optional smooth blending.
    """
    quantised = np.floor(arr * levels) / levels
    frac = (arr * levels) - np.floor(arr * levels)
    smooth = np.where(frac < blend, frac / blend * (1 / levels), 1 / levels)
    return np.clip(quantised + smooth, 0, 1).astype(np.float32)


def hard_terrace(arr: np.ndarray, levels: int = 8) -> np.ndarray:
    return (np.floor(arr * levels) / levels).astype(np.float32)


# ---------------------------------------------------------------------------
# Erosion-Style Modifiers
# ---------------------------------------------------------------------------

def thermal_erosion(arr: np.ndarray, iterations: int = 10, talus: float = 0.05) -> np.ndarray:
    """
    Simplified thermal erosion: material slides downhill if slope > talus angle.
    """
    h = arr.astype(np.float32).copy()
    for _ in range(iterations):
        # Compare each cell to its 4 neighbors
        padded = np.pad(h, 1, mode='edge')
        neighbors = np.stack([
            padded[:-2, 1:-1],  # up
            padded[2:,  1:-1],  # down
            padded[1:-1, :-2],  # left
            padded[1:-1, 2:],   # right
        ], axis=0)
        diffs = h[np.newaxis] - neighbors
        # Only erode where difference exceeds talus
        erode = np.maximum(diffs - talus, 0)
        total_erode = erode.sum(axis=0)
        h -= total_erode * 0.05
        h = np.clip(h, 0, 1)
    return h


def hydraulic_erosion_fast(arr: np.ndarray, iterations: int = 5,
                           rain: float = 0.01, erosion_rate: float = 0.3) -> np.ndarray:
    """
    Simplified hydraulic erosion approximation.
    """
    h = arr.astype(np.float32).copy()
    w = np.zeros_like(h)  # water layer
    s = np.zeros_like(h)  # sediment

    for _ in range(iterations):
        w += rain
        pad_h = np.pad(h + w, 1, mode='edge')
        neighbors = np.stack([
            pad_h[:-2, 1:-1],
            pad_h[2:,  1:-1],
            pad_h[1:-1, :-2],
            pad_h[1:-1, 2:],
        ])
        total_surface = h + w
        lowest_neighbor = neighbors.min(axis=0)
        flow = np.maximum(total_surface - lowest_neighbor, 0) * 0.25

        # erode
        dissolved = erosion_rate * flow
        h -= dissolved
        s += dissolved

        # deposit
        deposit = s * 0.1
        h += deposit
        s -= deposit

        h = np.clip(h, 0, 1)

    return h


# ---------------------------------------------------------------------------
# Power / Curve
# ---------------------------------------------------------------------------

def power_curve(arr: np.ndarray, exponent: float = 2.0) -> np.ndarray:
    """
    Apply power curve — steepens or flattens terrain.
    exponent > 1: steepens peaks, flattens valleys.
    exponent < 1: flattens peaks, steepens valleys.
    """
    return np.power(np.clip(arr, 0, 1), exponent).astype(np.float32)


def invert(arr: np.ndarray) -> np.ndarray:
    return (1.0 - arr).astype(np.float32)


# ---------------------------------------------------------------------------
# Mask & Composition
# ---------------------------------------------------------------------------

def add_blend(a: np.ndarray, b: np.ndarray, weight: float = 0.5) -> np.ndarray:
    return np.clip(a + b * weight, 0, 1).astype(np.float32)


def multiply_blend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).astype(np.float32)


def mask_blend(base: np.ndarray, overlay: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    mask = 0: keep base; mask = 1: use overlay.
    """
    return (base * (1 - mask) + overlay * mask).astype(np.float32)


def screen_blend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (1.0 - (1.0 - a) * (1.0 - b)).astype(np.float32)


# ---------------------------------------------------------------------------
# Domain Warp (modifier version)
# ---------------------------------------------------------------------------

def apply_domain_warp(arr: np.ndarray, warp_x: np.ndarray,
                      warp_y: np.ndarray, strength: float = 0.05) -> np.ndarray:
    """
    Shift sample coordinates by (warp_x, warp_y) * strength.
    Approximated by additive blending.
    """
    shifted = np.clip(arr + (warp_x - 0.5) * strength + (warp_y - 0.5) * strength, 0, 1)
    return shifted.astype(np.float32)


# ---------------------------------------------------------------------------
# Slope / Curvature
# ---------------------------------------------------------------------------

def slope_map(arr: np.ndarray) -> np.ndarray:
    """
    Returns normalised slope magnitude (gradient magnitude).
    """
    gy, gx = np.gradient(arr.astype(np.float32))
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return normalize(mag)


def curvature_map(arr: np.ndarray) -> np.ndarray:
    """
    Laplacian-based curvature, normalized.
    """
    lap = cv2.Laplacian(arr.astype(np.float32), cv2.CV_32F)
    return normalize(np.abs(lap))


# ---------------------------------------------------------------------------
# Ridge Extraction
# ---------------------------------------------------------------------------

def extract_ridges(arr: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Emphasise ridge lines using curvature.
    """
    curv = curvature_map(arr)
    ridges = arr * np.where(curv > threshold, curv, 0)
    return normalize(ridges)


# ---------------------------------------------------------------------------
# Distort / Warp
# ---------------------------------------------------------------------------

def radial_distort(arr: np.ndarray, strength: float = 0.1) -> np.ndarray:
    """
    Lens-like radial distortion.
    """
    h, w = arr.shape
    cx, cy = w / 2, h / 2
    xs = np.arange(w, dtype=np.float32) - cx
    ys = np.arange(h, dtype=np.float32) - cy
    xg, yg = np.meshgrid(xs, ys)
    r = np.sqrt(xg**2 + yg**2)
    factor = 1 + strength * (r / r.max()) ** 2
    src_x = np.clip((xg * factor + cx), 0, w - 1).astype(np.float32)
    src_y = np.clip((yg * factor + cy), 0, h - 1).astype(np.float32)
    return cv2.remap(arr.astype(np.float32), src_x, src_y, cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# Step / Threshold
# ---------------------------------------------------------------------------

def step(arr: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (arr > threshold).astype(np.float32)


def soft_step(arr: np.ndarray, threshold: float = 0.5, width: float = 0.1) -> np.ndarray:
    return np.clip((arr - threshold + width / 2) / width, 0, 1).astype(np.float32)


# ---------------------------------------------------------------------------
# Noise Addition
# ---------------------------------------------------------------------------

def add_detail_noise(arr: np.ndarray, strength: float = 0.05, seed: int = 0) -> np.ndarray:
    """
    Add fine-grain perlin noise on top of existing heightmap.
    """
    from terrain_engine.noise import perlin_noise_2d
    h, w = arr.shape
    noise = perlin_noise_2d(w, h, scale=16.0, seed=seed)
    noise = (noise + 1) / 2  # to [0,1]
    return np.clip(arr + (noise - 0.5) * strength, 0, 1).astype(np.float32)
