"""utils.py — shared helper utilities with PNG validation."""

import numpy as np
import cv2
import base64
import io
from PIL import Image


def decode_base64_image(b64_string: str) -> np.ndarray:
    """
    Decode a base64-encoded PNG into a grayscale float32 numpy array.
    Validates dimensions, content, and handles RGB→gray conversion.
    
    Returns float32 array normalized to [0, 1].
    Raises ValueError on invalid input.
    """
    if not b64_string or not isinstance(b64_string, str):
        raise ValueError("Empty or invalid base64 string")
    
    # Strip data URL prefix
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    
    # Validate base64
    b64_string = b64_string.strip()
    if len(b64_string) < 100:
        raise ValueError(f"Base64 data too short ({len(b64_string)} bytes)")
    
    try:
        img_bytes = base64.b64decode(b64_string)
    except Exception as e:
        raise ValueError(f"Base64 decode failed: {e}")
    
    if len(img_bytes) < 100:
        raise ValueError(f"Image data too small ({len(img_bytes)} bytes)")
    
    # Decode with OpenCV (supports PNG, JPEG, etc.)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_UNCHANGED)
    
    if img is None:
        raise ValueError("Could not decode image - corrupt or unsupported format")
    
    if img.ndim not in (2, 3):
        raise ValueError(f"Unexpected image dimensions: {img.ndim}")
    
    # Convert RGB/RGBA to grayscale
    if img.ndim == 3:
        if img.shape[2] >= 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img = img.reshape(img.shape[0], img.shape[1])
    
    # Validate dimensions
    h, w = img.shape
    if h < 8 or w < 8:
        raise ValueError(f"Image too small: {w}x{h} (min 8x8)")
    if h > 4096 or w > 4096:
        raise ValueError(f"Image too large: {w}x{h} (max 4096x4096)")
    
    # Convert to float32
    if img.dtype == np.uint16:
        img_f = img.astype(np.float32) / 65535.0
    elif img.dtype == np.uint8:
        img_f = img.astype(np.float32) / 255.0
    else:
        img_f = img.astype(np.float32)
        # Normalize if not in [0,1]
        mn, mx = img_f.min(), img_f.max()
        if mx > 1.0 or mn < 0.0:
            if mx - mn > 1e-8:
                img_f = (img_f - mn) / (mx - mn)
    
    # Final NaN/Inf guard
    img_f = np.nan_to_num(img_f, nan=0.0, posinf=1.0, neginf=0.0)
    img_f = np.clip(img_f, 0.0, 1.0)
    
    return img_f


def _sanitize_for_png(arr: np.ndarray) -> np.ndarray:
    """Convert array to uint8 with NaN/Inf sanitization for PNG encoding."""
    if arr.dtype == np.uint8:
        return arr
    safe = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    safe = np.clip(safe, 0.0, 1.0)
    return (safe * 255).astype(np.uint8)


def encode_to_base64_png(arr: np.ndarray) -> str:
    """Encode a uint8 or float32 array to base64 PNG string. NaN/Inf-safe."""
    safe = _sanitize_for_png(arr)
    success, buffer = cv2.imencode(".png", safe)
    if not success:
        raise RuntimeError("Failed to encode image to PNG.")
    return "data:image/png;base64," + base64.b64encode(buffer).decode("utf-8")


def encode_to_png_bytes(arr: np.ndarray) -> bytes:
    """Encode array to PNG bytes for download. NaN/Inf-safe."""
    safe = _sanitize_for_png(arr)
    success, buffer = cv2.imencode(".png", safe)
    if not success:
        raise RuntimeError("Failed to encode image to PNG.")
    return buffer.tobytes()


def apply_hillshade(heightmap: np.ndarray, azimuth: float = 315.0,
                    altitude: float = 45.0, z_factor: float = 2.0) -> np.ndarray:
    """
    Generate a hillshade from a heightmap. Returns uint8 grayscale.
    """
    h = np.nan_to_num(heightmap.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    if h.max() > 1.0:
        h = h / 255.0

    azimuth_rad = np.radians(360.0 - azimuth + 90)
    altitude_rad = np.radians(altitude)

    gy, gx = np.gradient(h * z_factor)

    slope = np.arctan(np.sqrt(gx**2 + gy**2))
    aspect = np.arctan2(-gy, gx)

    shade = (
        np.cos(altitude_rad) * np.cos(slope) +
        np.sin(altitude_rad) * np.sin(slope) * np.cos(azimuth_rad - aspect)
    )

    shade = np.clip(shade, 0, 1)
    return (shade * 255).astype(np.uint8)


def generate_shaded_preview(heightmap: np.ndarray) -> str:
    """
    Composite heightmap + hillshade into a colourised preview.
    Returns base64 PNG.
    """
    safe = np.nan_to_num(heightmap.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    if safe.dtype != np.uint8:
        h8 = (np.clip(safe, 0, 1) * 255).astype(np.uint8)
    else:
        h8 = safe

    shade = apply_hillshade(h8.astype(np.float32) / 255.0)

    H, W = h8.shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)

    stops = [
        (0,   (10,  30,  80)),
        (60,  (30,  80, 160)),
        (100, (180, 170, 110)),
        (115, (80,  140,  60)),
        (160, (120, 90,   50)),
        (210, (130, 120, 120)),
        (240, (240, 245, 255)),
        (255, (255, 255, 255)),
    ]

    for i in range(len(stops) - 1):
        lo_v, lo_c = stops[i]
        hi_v, hi_c = stops[i + 1]
        band = (h8 >= lo_v) & (h8 < hi_v)
        if not band.any():
            continue
        t = (h8[band].astype(np.float32) - lo_v) / max(hi_v - lo_v, 1)
        for c in range(3):
            rgb[band, c] = np.clip(lo_c[c] + t * (hi_c[c] - lo_c[c]), 0, 255).astype(np.uint8)

    shade_rgb = np.stack([shade, shade, shade], axis=-1).astype(np.float32) / 255.0
    rgb_f = rgb.astype(np.float32) / 255.0
    blended = (rgb_f * 0.55 + shade_rgb * 0.45)
    blended = (np.clip(blended, 0, 1) * 255).astype(np.uint8)

    blended_bgr = blended[:, :, ::-1]
    success, buf = cv2.imencode(".png", blended_bgr)
    if not success:
        raise RuntimeError("Preview encoding failed.")
    return "data:image/png;base64," + base64.b64encode(buf).decode()
