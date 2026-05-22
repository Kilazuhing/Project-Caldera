"""
editor.py — Terrain editing workflow backend.

Manages the editor state machine:
  1. LOAD: user uploads a PNG heightmap → stored as original_hm (float32)
  2. SELECT: user creates/edit selection mask → stored as edit_mask (float32)
  3. GENERATE: procedural generation in masked region
  4. BLEND: seamless blending with feathering
  5. EXPORT: export final terrain as PNG

Supports undo/redo via history stack.
Analysis passes for slope, flow, ridge direction.
"""

import logging
import numpy as np
import cv2
import uuid
from typing import Dict, Tuple, Optional
from dataclasses import dataclass, field

from terrain_engine.terrain_pipeline import TerrainGenerator, TERRAIN_PRESETS
from terrain_engine import noise
from blender import apply_region_edit, array_to_uint8, _normalize_to_01, blend_with_mask
from utils import (
    decode_base64_image, encode_to_base64_png,
    encode_to_png_bytes, generate_shaded_preview,
)

logger = logging.getLogger(__name__)


@dataclass
class EditorState:
    original_hm: Optional[np.ndarray] = None      # float32 [0,1] original
    working_hm: Optional[np.ndarray] = None        # float32 [0,1] current state
    edit_mask: Optional[np.ndarray] = None          # float32 [0,1] selection mask
    preview_hm: Optional[np.ndarray] = None         # float32 [0,1] uncommitted stamp preview
    stamp_offset: float = 0.0                      # height offset applied to preview
    stamp_scale: float = 1.0                       # height scale applied to preview
    stamp_seed: int = 42                           # current preview seed
    seed: int = 42
    terrain_type: str = "mountains"
    feather_radius: float = 25.0
    strength: float = 1.0
    height_match: bool = True
    history: list = field(default_factory=list)     # undo stack
    history_pos: int = -1


# Singleton editor state
_state = EditorState()


def _push_history():
    """Save current working_hm to undo stack."""
    if _state.working_hm is None:
        return
    # Truncate any redo entries
    _state.history = _state.history[:_state.history_pos + 1]
    _state.history.append(_state.working_hm.copy())
    _state.history_pos += 1
    # Keep max 20 entries
    if len(_state.history) > 20:
        _state.history.pop(0)
        _state.history_pos -= 1


def load_heightmap(b64_string: str) -> Dict:
    """Load a PNG heightmap into the editor with validation."""
    hm = decode_base64_image(b64_string)
    
    # Validate decoded terrain
    if hm.size < 64:
        raise ValueError(f"Heightmap too small: {hm.size} pixels")
    if np.any(np.isnan(hm)):
        raise ValueError("Heightmap contains NaN values")
    if np.any(np.isinf(hm)):
        raise ValueError("Heightmap contains infinite values")
    if hm.max() == hm.min():
        logger.warning(f"Editor: loaded flat heightmap (min=max={hm.min():.4f})")
    
    _state.original_hm = hm.copy()
    _state.working_hm = hm.copy()
    _state.edit_mask = None
    _state.history = [_state.working_hm.copy()]
    _state.history_pos = 0
    logger.info(f"Editor: loaded {hm.shape[1]}x{hm.shape[0]} heightmap "
                f"range=[{float(hm.min()):.4f},{float(hm.max()):.4f}] "
                f"dtype={hm.dtype}")
    
    # Return heightmap back so frontend can preview without re-decoding
    from utils import encode_to_base64_png
    from blender import array_to_uint8
    return {
        "width": hm.shape[1],
        "height": hm.shape[0],
        "min": float(hm.min()),
        "max": float(hm.max()),
        "heightmap_b64": encode_to_base64_png(array_to_uint8(hm)),
        "size_bytes": hm.nbytes,
    }


def get_state() -> Dict:
    """Get current editor state as base64 PNGs."""
    if _state.working_hm is None:
        return {"loaded": False}
    return {
        "loaded": True,
        "width": _state.working_hm.shape[1],
        "height": _state.working_hm.shape[0],
        "heightmap_b64": encode_to_base64_png(array_to_uint8(_state.working_hm)),
        "edit_mask_b64": encode_to_base64_png(array_to_uint8(_state.edit_mask)) if _state.edit_mask is not None else None,
        "terrain_type": _state.terrain_type,
        "seed": _state.seed,
        "feather_radius": _state.feather_radius,
        "strength": _state.strength,
        "undo_available": _state.history_pos > 0,
        "redo_available": _state.history_pos < len(_state.history) - 1,
    }


def create_selection(mask_b64: str) -> Dict:
    """Set or update the selection mask with validation."""
    mask = decode_base64_image(mask_b64)
    if mask.size < 64:
        raise ValueError(f"Mask too small: {mask.size} pixels")
    if _state.working_hm is not None and mask.shape != _state.working_hm.shape:
        mask = cv2.resize(mask, (_state.working_hm.shape[1], _state.working_hm.shape[0]))
    _state.edit_mask = np.clip(mask, 0.0, 1.0)
    coverage = float((_state.edit_mask > 0.5).mean() * 100)
    logger.info(f"Editor: selection updated ({coverage:.1f}% coverage, "
                f"{mask.shape[1]}x{mask.shape[0]})")
    return {
        "coverage_pct": coverage,
        "width": _state.edit_mask.shape[1],
        "height": _state.edit_mask.shape[0],
    }


def _analyze_terrain(hm: np.ndarray) -> Dict:
    """Analyze terrain properties for context-aware generation."""
    gy, gx = np.gradient(hm)
    slope = np.sqrt(gx**2 + gy**2)
    flow_dir_x = np.zeros_like(hm)
    flow_dir_y = np.zeros_like(hm)
    for dy, dx in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
        shifted = np.roll(np.roll(hm, dy, axis=0), dx, axis=1)
        mask = (hm - shifted) > 0
        flow_dir_x = np.where(mask, float(dx), flow_dir_x)
        flow_dir_y = np.where(mask, float(dy), flow_dir_y)
    hxx = np.zeros_like(hm)
    hyy = np.zeros_like(hm)
    hxx[1:-1, 1:-1] = hm[1:-1, 2:] - 2 * hm[1:-1, 1:-1] + hm[1:-1, :-2]
    hyy[1:-1, 1:-1] = hm[2:, 1:-1] - 2 * hm[1:-1, 1:-1] + hm[:-2, 1:-1]
    curvature = (hxx * hyy) / ((1 + gx**2 + gy**2) ** 2 + 1e-8)
    return {
        "slope_min": float(slope.min()),
        "slope_max": float(slope.max()),
        "slope_mean": float(slope.mean()),
        "curvature_min": float(curvature.min()),
        "curvature_max": float(curvature.max()),
    }


def generate_edit(terrain_type: Optional[str] = None,
                  seed: Optional[int] = None,
                  strength: Optional[float] = None,
                  feather_radius: Optional[float] = None,
                  height_match: Optional[bool] = None,
                  scale: Optional[float] = None,
                  water_level: Optional[float] = None) -> Dict:
    """Generate terrain in the masked region and blend seamlessly."""
    if _state.working_hm is None or _state.edit_mask is None:
        raise ValueError("No heightmap loaded or no selection made")

    if terrain_type is not None:
        _state.terrain_type = terrain_type
    if seed is not None:
        _state.seed = seed
    if strength is not None:
        _state.strength = strength
    if feather_radius is not None:
        _state.feather_radius = feather_radius
    if height_match is not None:
        _state.height_match = height_match

    h, w = _state.working_hm.shape

    # Original terrain for reference
    original = _state.working_hm.copy()
    mask = _state.edit_mask.copy()

    # Analyze original terrain for context
    analysis = _analyze_terrain(original)

    # Generate new terrain at full resolution
    gen = TerrainGenerator(seed=_state.seed, width=w, height=h)
    result = gen.generate(
        terrain_type=_state.terrain_type,
        sea_level=water_level,
        verbose=False,
    )
    generated = result['heightmap']

    # Height-match generated terrain to original context
    if _state.height_match:
        generated = _height_match_context(original, generated, mask, analysis)

    # Blend with feathering
    blended = apply_region_edit(
        original, generated, mask,
        feather_radius=int(_state.feather_radius),
        strength=_state.strength,
        height_match=False,  # already matched above
    )

    # Push history
    _push_history()

    # Update working heightmap
    _state.working_hm = blended.copy()

    b64 = encode_to_base64_png(array_to_uint8(blended))
    return {
        "heightmap_b64": b64,
        "analysis": analysis,
        "generation_time_ms": result['metrics'].get('total_time', 0) * 1000,
    }


def generate_preview(terrain_type: Optional[str] = None,
                     seed: Optional[int] = None) -> Dict:
    """Generate a heightmap preview in the masked region WITHOUT committing.
    User can regenerate multiple times, adjust height, then confirm."""
    if _state.working_hm is None or _state.edit_mask is None:
        raise ValueError("No heightmap loaded or no selection made")

    if terrain_type is not None:
        _state.terrain_type = terrain_type
    if seed is not None:
        _state.stamp_seed = seed

    h, w = _state.working_hm.shape
    mask = _state.edit_mask.copy()

    gen = TerrainGenerator(seed=_state.stamp_seed, width=w, height=h)
    result = gen.generate(terrain_type=_state.terrain_type, verbose=False)
    generated = result['heightmap']

    # Add high-frequency detail so small selections don't look like a gradient
    hf_strength = 0.12
    xg, yg = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    detail = noise.fbm(xg * 12, yg * 12, 3, 2.0, 0.5, _state.stamp_seed + 9999)
    generated = np.clip(generated + (detail - 0.5) * hf_strength * 2, 0.0, 1.0)

    # Local contrast stretch within the masked region only — guarantees the
    # small selected patch uses the full [0,1] range regardless of where the
    # full-size terrain generation placed that region.
    mask_region = mask > 0.5
    if mask_region.any():
        patch = generated[mask_region].copy()
        pmin, pmax = patch.min(), patch.max()
        if pmax - pmin > 0.001:
            patch = (patch - pmin) / (pmax - pmin)
            generated[mask_region] = patch

    # Store raw preview (pre-adjustment)
    _state.preview_hm = generated.copy()
    _state.stamp_offset = 0.0
    _state.stamp_scale = 1.0

    preview_b64 = _render_preview(generated, mask, original=_state.working_hm)
    return {
        "preview_b64": preview_b64,
        "seed": _state.stamp_seed,
        "stamp_height_mean": float(generated[mask > 0.5].mean()) if mask.max() > 0 else 0.0,
        "generation_time_ms": result['metrics'].get('total_time', 0) * 1000,
    }


def adjust_preview(height_offset: float = 0.0,
                   height_scale: float = 1.0) -> Dict:
    """Adjust the uncommitted stamp preview height offset/scale."""
    if _state.preview_hm is None:
        raise ValueError("No preview to adjust. Generate a preview first.")
    if _state.edit_mask is None:
        raise ValueError("No selection mask")

    _state.stamp_offset = height_offset
    _state.stamp_scale = height_scale

    preview_b64 = _render_preview(_state.preview_hm, _state.edit_mask,
                                  original=_state.working_hm)
    return {"preview_b64": preview_b64}


def confirm_stamp() -> Dict:
    """Confirm the preview stamp and apply directly into working heightmap (no blend)."""
    if _state.preview_hm is None:
        raise ValueError("No preview to confirm. Generate a preview first.")
    if _state.edit_mask is None:
        raise ValueError("No selection mask")

    mask = _state.edit_mask.copy()
    original = _state.working_hm.copy()

    adjusted = _state.preview_hm.copy()
    if _state.stamp_scale != 1.0 or _state.stamp_offset != 0.0:
        mask_region = mask > 0.5
        if mask_region.any():
            adjusted = (adjusted - adjusted.mean()) * _state.stamp_scale + _state.stamp_offset
            adjusted = np.clip(adjusted, 0.0, 1.0)

    result = original.copy()
    result[mask > 0.5] = adjusted[mask > 0.5]

    _push_history()
    _state.working_hm = result.copy()
    _state.preview_hm = None

    return {
        "heightmap_b64": encode_to_base64_png(array_to_uint8(result)),
    }


def _render_preview(generated: np.ndarray, mask: np.ndarray,
                    original: Optional[np.ndarray] = None) -> str:
    """Render a composite preview: original terrain with the generated stamp
    overlaid on the masked region, plus a subtle cyan tint in the stamp area.
    Returns plain base64 PNG."""
    import cv2
    if original is None:
        base = generated.copy()
    else:
        base = original.copy()
        base[mask > 0.5] = generated[mask > 0.5]

    base_u8 = array_to_uint8(base)
    mask_u8 = array_to_uint8(mask.astype(np.float32))

    base_color = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2BGR)
    mask_3ch = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0

    tint = np.zeros_like(base_color, dtype=np.uint8)
    tint[:, :, 0] = 30
    tint[:, :, 1] = 20

    preview = (base_color.astype(np.float32) * (1.0 - mask_3ch * 0.3) +
               (base_color.astype(np.float32) + tint.astype(np.float32)) * mask_3ch * 0.3)
    preview = np.clip(preview, 0, 255).astype(np.uint8)

    _, buf = cv2.imencode('.png', preview)
    import base64
    return base64.b64encode(buf).decode('utf-8')


def _height_match_context(original: np.ndarray, generated: np.ndarray,
                          mask: np.ndarray, analysis: Dict) -> np.ndarray:
    """Match generated terrain statistics to original's context."""
    binary_mask = mask > 0.5
    if binary_mask.sum() < 4:
        return generated

    orig_vals = original[binary_mask]
    orig_mean = float(orig_vals.mean())
    orig_std = float(orig_vals.std()) + 1e-6
    gen_vals = generated[binary_mask]
    gen_mean = float(gen_vals.mean())
    gen_std = float(gen_vals.std()) + 1e-6

    # Match mean and std
    matched = (generated - gen_mean) / gen_std * orig_std + orig_mean

    # Edge-preserving blend near mask boundary
    boundary_width = max(2, int(mask.shape[0] * 0.03))
    ksize = boundary_width * 2 + 1
    boundary_alpha = cv2.GaussianBlur(mask, (ksize, ksize), boundary_width * 0.5)
    boundary_alpha = np.clip(boundary_alpha, 0, 1)

    result = original * (1 - boundary_alpha) + matched * boundary_alpha
    return np.clip(result, 0, 1).astype(np.float32)


def apply_blend(feather_radius: float = 25.0) -> Dict:
    """Re-apply blending with new feather radius."""
    if _state.working_hm is None or _state.edit_mask is None:
        raise ValueError("No terrain loaded")

    original = _state.history[_state.history_pos] if _state.history else _state.original_hm
    if original is None:
        raise ValueError("No history available")

    mask = _state.edit_mask.copy()
    _state.feather_radius = feather_radius

    # Regenerate in-mask with original seed
    gen = TerrainGenerator(seed=_state.seed, width=original.shape[1], height=original.shape[0])
    result = gen.generate(terrain_type=_state.terrain_type, verbose=False)
    generated = result['heightmap']

    if _state.height_match:
        generated = _height_match_context(original, generated, mask, _analyze_terrain(original))

    blended = apply_region_edit(
        original, generated, mask,
        feather_radius=int(feather_radius),
        strength=_state.strength,
        height_match=False,
    )

    _push_history()
    _state.working_hm = blended.copy()
    return {"heightmap_b64": encode_to_base64_png(array_to_uint8(blended))}


def undo() -> Dict:
    """Undo last edit."""
    if _state.history_pos > 0:
        _state.history_pos -= 1
        _state.working_hm = _state.history[_state.history_pos].copy()
    return get_state()


def redo() -> Dict:
    """Redo last undone edit."""
    if _state.history_pos < len(_state.history) - 1:
        _state.history_pos += 1
        _state.working_hm = _state.history[_state.history_pos].copy()
    return get_state()


def export_result() -> Dict:
    """Export final terrain as PNG."""
    if _state.working_hm is None:
        raise ValueError("No terrain to export")
    b64 = encode_to_base64_png(array_to_uint8(_state.working_hm))
    return {
        "heightmap_b64": b64,
        "width": _state.working_hm.shape[1],
        "height": _state.working_hm.shape[0],
    }


def export_mask() -> Dict:
    """Export edit mask as PNG."""
    if _state.edit_mask is None:
        raise ValueError("No mask to export")
    b64 = encode_to_base64_png(array_to_uint8(_state.edit_mask))
    return {"mask_b64": b64}


def reset_editor() -> Dict:
    """Reset editor to empty state."""
    _state.original_hm = None
    _state.working_hm = None
    _state.edit_mask = None
    _state.history = []
    _state.history_pos = -1
    logger.info("Editor: reset")
    return {"status": "reset"}
