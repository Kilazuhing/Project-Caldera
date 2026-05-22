"""
main.py — FastAPI backend for AAA Procedural Terrain Engine.
"""

import logging
import traceback
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from typing import Optional, Dict
import numpy as np
import uuid

from terrain_engine.terrain_pipeline import TerrainGenerator, TERRAIN_PRESETS
from blender import apply_region_edit, array_to_uint8
from utils import (
    decode_base64_image, encode_to_base64_png,
    encode_to_png_bytes, generate_shaded_preview,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="AAA Terrain Engine", version="3.0.0",
              description="Production-grade procedural terrain generation")

app.add_middleware(CORSMiddleware,
                   allow_origins=["*"],
                   allow_methods=["*"],
                   allow_headers=["*"])

_download_store: Dict[str, bytes] = {}
_max_tokens = 200


# ============================================================================
# MODELS
# ============================================================================

class GenerateRequest(BaseModel):
    terrain_type: str = Field("mountain_world")
    width: int = Field(512, ge=64, le=2048)
    height: int = Field(512, ge=64, le=2048)
    seed: int = Field(42, ge=0)
    scale: float = Field(1.0, ge=0.1, le=10.0)
    preview_shaded: bool = Field(True)
    use_erosion: bool = Field(True)
    use_rivers: bool = Field(True)
    use_biomes: bool = Field(True)
    return_materials: bool = Field(False)
    water_level: Optional[float] = Field(None, ge=0.0, le=1.0)

class GenerateChunkRequest(BaseModel):
    chunk_x: int = Field(0)
    chunk_y: int = Field(0)
    chunk_size: int = Field(256, ge=64, le=512)
    seed: int = Field(42, ge=0)
    terrain_type: str = Field("mountain_world")
    preview_shaded: bool = Field(True)
    water_level: Optional[float] = Field(None, ge=0.0, le=1.0)
    halo: int = Field(2, ge=0, le=8)

class GenerateTileRequest(BaseModel):
    """Generate a large continuous heightmap tile covering multiple chunks."""
    tile_x: int = Field(0)
    tile_y: int = Field(0)
    tile_size: int = Field(2048, ge=512, le=4096)
    chunks_per_tile: int = Field(8, ge=2, le=16)
    seed: int = Field(42, ge=0)
    terrain_type: str = Field("mountains")
    water_level: Optional[float] = Field(None, ge=0.0, le=1.0)

class EditRequest(BaseModel):
    original_image: str
    mask_image: str
    terrain_type: str = Field("mountain_world")
    seed: int = Field(42, ge=0)
    strength: float = Field(1.0, ge=0.0, le=1.0)
    scale: float = Field(1.0, ge=0.1, le=5.0)
    feather_radius: float = Field(25.0, ge=0.0, le=100.0)
    height_match: bool = Field(True)
    preview_shaded: bool = Field(True)

class PreviewRequest(BaseModel):
    heightmap_image: str


# ============================================================================
# HELPERS
# ============================================================================

def _cleanup():
    if len(_download_store) > _max_tokens:
        keys = list(_download_store.keys())[:-_max_tokens]
        for k in keys:
            del _download_store[k]

def _normalize(arr: np.ndarray) -> np.ndarray:
    safe = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    mn, mx = safe.min(), safe.max()
    if mx - mn < 1e-8:
        return np.ones_like(safe, dtype=np.float32) * 0.5
    return ((safe - mn) / (mx - mn)).astype(np.float32)

def _validate_terrain_type(t: str):
    if t not in TERRAIN_PRESETS:
        options = ', '.join(sorted(TERRAIN_PRESETS.keys()))
        raise HTTPException(400, f"Unknown terrain '{t}'. Options: {options}")


# ============================================================================
# ROUTES
# ============================================================================

@app.get("/health")
def health():
    return {"status": "healthy", "version": "3.0.0", "presets": len(TERRAIN_PRESETS)}

@app.get("/terrains")
def list_terrains():
    return {
        "terrains": [{"id": k, "label": v.get('label', k.replace("_", " ").title()),
                      "palette": v.get('color_palette', 'default'),
                      "sea_level": v.get('sea_level', 0.3)}
                     for k, v in sorted(TERRAIN_PRESETS.items())],
        "count": len(TERRAIN_PRESETS),
    }

@app.post("/generate")
def generate_endpoint(req: GenerateRequest):
    _validate_terrain_type(req.terrain_type)
    logger.info(f"Generate terrain: {req.terrain_type} {req.width}x{req.height} seed={req.seed}")
    try:
        gen = TerrainGenerator(seed=req.seed, width=req.width, height=req.height)
        result = gen.generate(
            terrain_type=req.terrain_type,
            use_erosion=req.use_erosion,
            use_rivers=req.use_rivers,
            use_biomes=req.use_biomes,
            scale=req.scale,
            sea_level=req.water_level,
            verbose=False,
        )
        hm = result['heightmap']
        hm_u8 = array_to_uint8(hm)
        b64 = encode_to_base64_png(hm_u8)

        preview = None
        if req.preview_shaded:
            try:
                preview = generate_shaded_preview(hm_u8)
            except Exception as e:
                logger.warning(f"Preview generation failed: {e}")

        token = str(uuid.uuid4())
        _download_store[token] = encode_to_png_bytes(hm_u8)
        _cleanup()

        resp = {
            "heightmap_b64": b64,
            "preview_b64": preview,
            "download_token": token,
            "width": req.width,
            "height": req.height,
            "terrain_type": req.terrain_type,
            "seed": req.seed,
            "metrics": result['metrics'],
        }
        if req.return_materials and result['material_masks']:
            masks = {}
            for mat, mask in result['material_masks'].items():
                masks[mat] = encode_to_base64_png(array_to_uint8(mask))
            resp['material_masks'] = masks
        logger.info(f"Generate OK: {req.width}x{req.height} in {result['metrics'].get('total_time', 0)*1000:.0f}ms")
        return resp
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Generate failed: {traceback.format_exc()}")
        raise HTTPException(500, f"Generation failed: {str(e)}")

@app.post("/generate_chunk")
def generate_chunk_endpoint(req: GenerateChunkRequest):
    _validate_terrain_type(req.terrain_type)
    halo = max(0, req.halo)
    inner = req.chunk_size
    outer = inner + 2 * halo
    world_offset_x = float(req.chunk_x * req.chunk_size - halo)
    world_offset_y = float(req.chunk_y * req.chunk_size - halo)
    logger.info(f"Chunk ({req.chunk_x},{req.chunk_y}) size={inner} halo={halo}")
    try:
        gen = TerrainGenerator(
            seed=req.seed, width=outer, height=outer,
            world_offset_x=world_offset_x, world_offset_y=world_offset_y,
            halo=halo,
        )
        result = gen.generate(
            terrain_type=req.terrain_type,
            sea_level=req.water_level,
            verbose=False,
        )
        hm_outer = result['heightmap']
        hm_inner = hm_outer[halo:halo + inner, halo:halo + inner]
        hm_u8 = array_to_uint8(hm_inner)
        b64 = encode_to_base64_png(hm_u8)

        preview = None
        if req.preview_shaded:
            try:
                preview = generate_shaded_preview(hm_u8)
            except Exception as e:
                logger.warning(f"Chunk preview failed: {e}")

        token = str(uuid.uuid4())
        _download_store[token] = encode_to_png_bytes(hm_u8)
        _cleanup()

        color_palette = result['metrics'].get('color_palette', 'default')
        effective_sea_level = result['metrics'].get('sea_level', 0.3)

        def _strip_b64(arr):
            return encode_to_base64_png(array_to_uint8(arr))

        total_ms = result['metrics'].get('total_time', 0) * 1000
        logger.info(f"Chunk ({req.chunk_x},{req.chunk_y}) OK in {total_ms:.0f}ms")

        return {
            "heightmap_b64": b64,
            "preview_b64": preview,
            "download_token": token,
            "chunk_x": req.chunk_x,
            "chunk_y": req.chunk_y,
            "chunk_size": inner,
            "halo": halo,
            "seed": req.seed,
            "water_level": effective_sea_level,
            "color_palette": color_palette,
            "border_top": _strip_b64(hm_inner[0, :]),
            "border_bottom": _strip_b64(hm_inner[-1, :]),
            "border_left": _strip_b64(hm_inner[:, 0]),
            "border_right": _strip_b64(hm_inner[:, -1]),
            "metrics": result['metrics'],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chunk ({req.chunk_x},{req.chunk_y}) failed: {traceback.format_exc()}")
        raise HTTPException(500, f"Chunk failed: {str(e)}")

@app.post("/generate_tile")
def generate_tile_endpoint(req: GenerateTileRequest):
    """
    Generate a SINGLE large continuous heightmap tile covering chunks_per_tile x chunks_per_tile chunks.
    This tile is designed to be used as a global displacementMap texture on the frontend.
    Each chunk then samples from this single texture using world-space UVs,
    eliminating ALL seams and tiling artifacts.
    """
    _validate_terrain_type(req.terrain_type)
    chunk_size = req.tile_size // req.chunks_per_tile
    outer_size = req.tile_size
    # World offset for the entire tile (centered at tile_x, tile_y)
    world_offset_x = float(req.tile_x * req.tile_size)
    world_offset_y = float(req.tile_y * req.tile_size)

    logger.info(f"Tile ({req.tile_x},{req.tile_y}) size={req.tile_size} chunks={req.chunks_per_tile}x{req.chunks_per_tile}")

    try:
        gen = TerrainGenerator(
            seed=req.seed, width=outer_size, height=outer_size,
            world_offset_x=world_offset_x, world_offset_y=world_offset_y,
        )
        result = gen.generate(
            terrain_type=req.terrain_type,
            sea_level=req.water_level,
            verbose=False,
        )
        hm = result['heightmap']  # (tile_size, tile_size) float32
        hm_u8 = array_to_uint8(hm)
        b64 = encode_to_base64_png(hm_u8)

        # Also return as raw float32 for better precision
        import base64 as _b64
        raw_bytes = hm.astype(np.float32).tobytes()
        raw_b64 = _b64.b64encode(raw_bytes).decode("utf-8")

        logger.info(f"Tile OK: {req.tile_size}x{req.tile_size} in {result['metrics'].get('total_time', 0)*1000:.0f}ms")

        return {
            "heightmap_b64": b64,
            "raw_float_b64": raw_b64,
            "tile_x": req.tile_x,
            "tile_y": req.tile_y,
            "tile_size": req.tile_size,
            "chunks_per_tile": req.chunks_per_tile,
            "chunk_size": chunk_size,
            "seed": req.seed,
            "water_level": result['metrics'].get('sea_level', 0.3),
            "color_palette": result['metrics'].get('color_palette', 'default'),
            "metrics": result['metrics'],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Tile failed: {traceback.format_exc()}")
        raise HTTPException(500, f"Tile generation failed: {str(e)}")

@app.post("/edit")
def edit_endpoint(req: EditRequest):
    _validate_terrain_type(req.terrain_type)
    try:
        original = decode_base64_image(req.original_image)
        mask_img = decode_base64_image(req.mask_image)
    except Exception as e:
        logger.error(f"Edit image decode failed: {traceback.format_exc()}")
        raise HTTPException(400, f"Image decode failed: {str(e)}")

    if original.shape != mask_img.shape:
        raise HTTPException(400, "Image/mask dimensions must match")

    try:
        h, w = original.shape
        gen = TerrainGenerator(seed=req.seed, width=w, height=h)
        result = gen.generate(terrain_type=req.terrain_type, scale=req.scale, verbose=False)
        generated = result['heightmap']

        original_n = _normalize(original.astype(np.float32) / 255.0)
        generated_n = _normalize(generated)
        mask_n = _normalize(mask_img.astype(np.float32) / 255.0)

        blended = apply_region_edit(
            original_n, generated_n, mask_n,
            feather_radius=int(req.feather_radius),
            strength=req.strength,
            height_match=req.height_match,
        )

        blended_u8 = array_to_uint8(blended)
        b64 = encode_to_base64_png(blended_u8)

        preview = None
        if req.preview_shaded:
            try:
                preview = generate_shaded_preview(blended_u8)
            except Exception as e:
                logger.warning(f"Edit preview failed: {e}")

        token = str(uuid.uuid4())
        _download_store[token] = encode_to_png_bytes(blended_u8)
        _cleanup()

        return {
            "heightmap_b64": b64,
            "preview_b64": preview,
            "download_token": token,
            "width": w,
            "height": h,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Edit failed: {traceback.format_exc()}")
        raise HTTPException(500, f"Edit failed: {str(e)}")

@app.post("/preview")
def preview_endpoint(req: PreviewRequest):
    try:
        img = decode_base64_image(req.heightmap_image)
        return {"preview_b64": generate_shaded_preview(img)}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Preview failed: {traceback.format_exc()}")
        raise HTTPException(500, f"Preview failed: {str(e)}")

@app.get("/download/{token}")
def download_endpoint(token: str):
    if token not in _download_store:
        raise HTTPException(404, "Token not found or expired")
    return Response(content=_download_store[token], media_type="image/png")

@app.get("/metrics/{token}")
def metrics_endpoint(token: str):
    return {"note": "Metrics stored in generate response"}


# ============================================================================
# EDITOR ENDPOINTS
# ============================================================================

class EditorLoadRequest(BaseModel):
    heightmap_b64: str

class EditorSelectionRequest(BaseModel):
    mask_b64: str

class EditorGenerateRequest(BaseModel):
    terrain_type: Optional[str] = Field(None)
    seed: Optional[int] = Field(None, ge=0)
    strength: Optional[float] = Field(None, ge=0.0, le=1.0)
    feather_radius: Optional[float] = Field(None, ge=0.0, le=100.0)
    height_match: Optional[bool] = Field(None)
    scale: Optional[float] = Field(None, ge=0.1, le=10.0)
    water_level: Optional[float] = Field(None, ge=0.0, le=1.0)

class EditorBlendRequest(BaseModel):
    feather_radius: float = Field(25.0, ge=0.0, le=100.0)

@app.post("/editor/load")
def editor_load(req: EditorLoadRequest):
    try:
        from editor import load_heightmap
        return load_heightmap(req.heightmap_b64)
    except Exception as e:
        logger.error(f"Editor load failed: {traceback.format_exc()}")
        raise HTTPException(400, f"Load failed: {str(e)}")

@app.post("/editor/load_raw")
def editor_load_raw(req: EditorLoadRequest):
    try:
        from utils import decode_base64_image
        import base64 as _b64
        hm = decode_base64_image(req.heightmap_b64)
        h, w = hm.shape
        if np.any(np.isnan(hm)) or np.any(np.isinf(hm)):
            raise ValueError("Heightmap contains NaN/Inf")
        if h < 8 or w < 8:
            raise ValueError(f"Image too small: {w}x{h}")
        if h > 4096 or w > 4096:
            raise ValueError(f"Image too large: {w}x{h}")
        raw_bytes = hm.astype(np.float32).tobytes()
        raw_b64 = _b64.b64encode(raw_bytes).decode("utf-8")
        logger.info(f"Raw load: {w}x{h} min={hm.min():.4f} max={hm.max():.4f}")
        return {
            "width": w,
            "height": h,
            "min": float(hm.min()),
            "max": float(hm.max()),
            "raw_float_b64": raw_b64,
            "note": "Raw pixel data only — no pipeline processing applied",
        }
    except Exception as e:
        logger.error(f"Raw load failed: {traceback.format_exc()}")
        raise HTTPException(400, f"Raw load failed: {str(e)}")

@app.get("/editor/state")
def editor_state():
    try:
        from editor import get_state
        return get_state()
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/editor/select")
def editor_select(req: EditorSelectionRequest):
    try:
        from editor import create_selection
        return create_selection(req.mask_b64)
    except Exception as e:
        logger.error(f"Editor select failed: {traceback.format_exc()}")
        raise HTTPException(400, f"Selection failed: {str(e)}")

@app.post("/editor/generate")
def editor_generate(req: EditorGenerateRequest):
    try:
        from editor import generate_edit
        return generate_edit(
            terrain_type=req.terrain_type,
            seed=req.seed,
            strength=req.strength,
            feather_radius=req.feather_radius,
            height_match=req.height_match,
            scale=req.scale,
            water_level=req.water_level,
        )
    except Exception as e:
        logger.error(f"Editor generate failed: {traceback.format_exc()}")
        raise HTTPException(500, f"Generation failed: {str(e)}")

@app.post("/editor/preview_generate")
def editor_preview_generate(req: EditorGenerateRequest):
    """Generate a stamp preview in the selection WITHOUT committing.
    User can regenerate multiple times to preview different outcomes."""
    try:
        from editor import generate_preview
        return generate_preview(
            terrain_type=req.terrain_type,
            seed=req.seed,
        )
    except Exception as e:
        logger.error(f"Editor preview generate failed: {traceback.format_exc()}")
        raise HTTPException(500, f"Preview failed: {str(e)}")

class EditorAdjustRequest(BaseModel):
    height_offset: float = Field(0.0, ge=-1.0, le=1.0)
    height_scale: float = Field(1.0, ge=0.1, le=5.0)

@app.post("/editor/preview_adjust")
def editor_preview_adjust(req: EditorAdjustRequest):
    """Adjust height offset/scale of the uncommitted stamp preview."""
    try:
        from editor import adjust_preview
        return adjust_preview(
            height_offset=req.height_offset,
            height_scale=req.height_scale,
        )
    except Exception as e:
        logger.error(f"Editor preview adjust failed: {traceback.format_exc()}")
        raise HTTPException(500, f"Adjust failed: {str(e)}")

@app.post("/editor/confirm_stamp")
def editor_confirm_stamp():
    """Confirm the stamp preview and apply it (no blend)."""
    try:
        from editor import confirm_stamp
        return confirm_stamp()
    except Exception as e:
        logger.error(f"Editor confirm stamp failed: {traceback.format_exc()}")
        raise HTTPException(500, f"Confirm failed: {str(e)}")

@app.post("/editor/blend")
def editor_blend(req: EditorBlendRequest):
    try:
        from editor import apply_blend
        return apply_blend(feather_radius=req.feather_radius)
    except Exception as e:
        logger.error(f"Editor blend failed: {traceback.format_exc()}")
        raise HTTPException(500, f"Blend failed: {str(e)}")

@app.post("/editor/undo")
def editor_undo():
    try:
        from editor import undo
        return undo()
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/editor/redo")
def editor_redo():
    try:
        from editor import redo
        return redo()
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/editor/export")
def editor_export():
    try:
        from editor import export_result
        return export_result()
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/editor/export_mask")
def editor_export_mask():
    try:
        from editor import export_mask
        return export_mask()
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/editor/reset")
def editor_reset():
    try:
        from editor import reset_editor
        return reset_editor()
    except Exception as e:
        raise HTTPException(500, str(e))


@app.on_event("startup")
async def startup():
    logger.info(f"AAA Terrain Engine v3.0.0 — {len(TERRAIN_PRESETS)} presets loaded")
