"""
blender.py — mask-based terrain region blending.

final = (1 - blurred_mask) * original + blurred_mask * generated

Supports seamless edge blending so edits integrate naturally.
"""

import numpy as np
import cv2


def _ensure_float32(arr: np.ndarray) -> np.ndarray:
    return arr.astype(np.float32)


def _normalize_to_01(arr: np.ndarray) -> np.ndarray:
    safe = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    mn, mx = safe.min(), safe.max()
    if mx - mn < 1e-9:
        return np.zeros_like(safe, dtype=np.float32)
    return ((safe - mn) / (mx - mn)).astype(np.float32)


def _cosine_feather(mask: np.ndarray, feather_radius: float) -> np.ndarray:
    """
    Apply cosine feathering to a mask for smoother transitions.
    Uses Gaussian blur followed by cosine remapping for a natural
    S-curve falloff that avoids the sharp N-edge of pure Gaussian.
    """
    if feather_radius <= 0:
        return mask
    ksize = int(feather_radius * 6) | 1
    ksize = max(3, min(ksize, 201))
    blurred = cv2.GaussianBlur(mask, (ksize, ksize), feather_radius)
    # Cosine remap: smooth S-curve that reaches 0/1 asymptotically
    t = np.clip(blurred, 0.0, 1.0)
    return (1.0 - np.cos(t * np.pi)) * 0.5


def blend_with_mask(
    original: np.ndarray,
    generated: np.ndarray,
    mask: np.ndarray,
    feather_radius: float = 20.0,
    strength: float = 1.0,
) -> np.ndarray:
    """
    Blend original and generated terrain using a painted mask.
    Uses cosine feathering for natural S-curve transitions that avoid
    the visible ring artifacts of pure Gaussian blur.

    Parameters
    ----------
    original  : float32 (H, W) in [0, 1] — the base heightmap
    generated : float32 (H, W) in [0, 1] — the new terrain patch
    mask      : float32 (H, W) in [0, 1] — white=modify, black=preserve
    feather_radius : Gaussian sigma for mask softening (pixels)
    strength  : overall blend intensity

    Returns
    -------
    float32 (H, W) in [0, 1]
    """
    orig = _ensure_float32(original)
    gen  = _ensure_float32(generated)
    msk  = _ensure_float32(mask)

    orig = np.clip(orig, 0, 1)
    gen  = np.clip(gen,  0, 1)
    msk  = np.clip(msk,  0, 1)

    # Cosine-feathered mask for smooth S-curve transitions
    feathered = _cosine_feather(msk, feather_radius)
    feathered = np.clip(feathered * strength, 0, 1)

    result = (1.0 - feathered) * orig + feathered * gen

    return np.clip(result, 0, 1).astype(np.float32)


def height_match_generated(
    original: np.ndarray,
    generated: np.ndarray,
    mask: np.ndarray,
    match_boundary: bool = True,
) -> np.ndarray:
    """
    Rescale and shift the generated patch to better match the height
    statistics of the original terrain inside the masked region.

    This prevents jarring height discontinuities at mask boundaries.
    """
    orig = _ensure_float32(original)
    gen  = _ensure_float32(generated)
    msk  = _ensure_float32(mask)

    binary_mask = msk > 0.5

    if binary_mask.sum() < 4:
        return gen

    # Statistics in the mask region of the original
    orig_vals = orig[binary_mask]
    orig_mean = float(orig_vals.mean())
    orig_std  = float(orig_vals.std()) + 1e-6

    gen_vals  = gen[binary_mask]
    gen_mean  = float(gen_vals.mean())
    gen_std   = float(gen_vals.std()) + 1e-6

    # Rescale generated to match original's range in the region
    scaled = (gen - gen_mean) / gen_std * orig_std + orig_mean

    if match_boundary:
        # Blend boundary: keep original height at edges, scale inside
        boundary_width = max(1, int(msk.shape[0] * 0.05))
        ksize = boundary_width * 2 + 1
        boundary_alpha = cv2.GaussianBlur(msk, (ksize, ksize), boundary_width * 0.5)
        boundary_alpha = np.clip(boundary_alpha, 0, 1)
        scaled = orig * (1 - boundary_alpha) + scaled * boundary_alpha

    return np.clip(scaled, 0, 1).astype(np.float32)


def apply_region_edit(
    original_img: np.ndarray,
    generated_raw: np.ndarray,
    mask_raw: np.ndarray,
    feather_radius: float = 25.0,
    strength: float = 1.0,
    height_match: bool = True,
) -> np.ndarray:
    """
    Full pipeline:
    1. Normalize inputs to [0,1]
    2. Optionally height-match the generated patch to original
    3. Blend using feathered mask

    Parameters
    ----------
    original_img  : uint8 or float grayscale image (H, W)
    generated_raw : float32 (H, W) generated terrain [0,1]
    mask_raw      : uint8 or float (H, W) brush mask [0,255] or [0,1]
    feather_radius: feathering in pixels
    strength      : how strongly to apply the edit [0,1]
    height_match  : whether to scale generated heights to match original

    Returns
    -------
    float32 (H, W) in [0,1] — blended result
    """
    # Normalize original
    if original_img.dtype == np.uint8:
        original = original_img.astype(np.float32) / 255.0
    else:
        original = _normalize_to_01(original_img)

    # Normalize mask
    if mask_raw.dtype == np.uint8:
        mask = mask_raw.astype(np.float32) / 255.0
    else:
        mask = np.clip(mask_raw, 0, 1).astype(np.float32)

    generated = np.clip(generated_raw, 0, 1).astype(np.float32)

    # Resize generated and mask if needed to match original
    H, W = original.shape[:2]
    if generated.shape[:2] != (H, W):
        generated = cv2.resize(generated, (W, H), interpolation=cv2.INTER_LINEAR)
    if mask.shape[:2] != (H, W):
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_LINEAR)

    # Height matching
    if height_match:
        generated = height_match_generated(original, generated, mask)

    # Blend
    result = blend_with_mask(original, generated, mask, feather_radius, strength)

    return result


def array_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Convert float32 [0,1] heightmap to uint8 [0,255] grayscale.
    Sanitizes NaN/Inf values by replacing them with 0."""
    safe = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return (np.clip(safe, 0, 1) * 255).astype(np.uint8)


def uint8_to_float(arr: np.ndarray) -> np.ndarray:
    """Convert uint8 [0,255] to float32 [0,1]."""
    return arr.astype(np.float32) / 255.0
