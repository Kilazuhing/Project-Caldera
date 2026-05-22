"""
terrain_pipeline.py — Modular stage-based geological terrain synthesis.

Architecture:
  Each preset configures a pipeline of TerrainStages executed in order.
  Stages are independently tunable and composable.

  Pipeline flow:
    ContinentMask → TectonicUplift → RidgeSystem → MultiScaleNoise →
    DomainWarp → HeightRemap → HydraulicErosion → ThermalErosion →
    RiverSystem → BiomeSystem → MaterialGen

  Multi-scale synthesis separates continental, regional, local, and
  micro-detail frequencies so terrain has coherent geological structure
  rather than same-size noise everywhere.
"""

import logging
import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Callable

from terrain_engine import noise
from terrain_engine import flow as _flow
from terrain_engine import erosion as _erosion
from terrain_engine import biome as _biome

logger = logging.getLogger(__name__)


def _validate_array(arr, name, stage="", expected_shape=None, expected_range=(0.0, 1.0)):
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"[{stage}] {name}: expected numpy array, got {type(arr)}")
    if np.any(np.isnan(arr)):
        raise ValueError(f"[{stage}] {name}: contains NaN")
    if np.any(np.isinf(arr)):
        raise ValueError(f"[{stage}] {name}: contains Inf")
    if expected_shape and arr.shape != expected_shape:
        raise ValueError(f"[{stage}] {name}: shape {arr.shape} != {expected_shape}")
    lo, hi = expected_range
    actual_min, actual_max = float(arr.min()), float(arr.max())
    if actual_min < lo - 0.01 or actual_max > hi + 0.01:
        logger.debug(f"[{stage}] {name}: range [{actual_min:.4f}, {actual_max:.4f}]")


# ============================================================================
# PIPELINE CONTEXT — shared state passed through stages
# ============================================================================

class PipelineContext:
    """Mutable context shuttled through pipeline stages.
    When using a halo (border), width/height include the halo but
    _inner_w/_inner_h hold the logical chunk size. World-coordinate
    noise mapping always uses the inner size so that pixel positions
    match exactly across chunk boundaries regardless of halo."""

    def __init__(self, seed: int, width: int, height: int, dtype,
                 world_offset_x: float, world_offset_y: float,
                 sea_level: float, config: dict,
                 inner_w: Optional[int] = None,
                 inner_h: Optional[int] = None):
        self.seed = seed
        self.width = width          # outer width (including halo)
        self.height = height
        self._inner_w = inner_w if inner_w else width   # logical chunk size
        self._inner_h = inner_h if inner_h else height
        self.dtype = dtype
        self.world_offset_x = world_offset_x
        self.world_offset_y = world_offset_y
        self.sea_level = sea_level
        self.config = config

        self.heightmap: Optional[np.ndarray] = None
        self.flow_x: Optional[np.ndarray] = None
        self.flow_y: Optional[np.ndarray] = None
        self.flow_acc: Optional[np.ndarray] = None
        self.slope: Optional[np.ndarray] = None
        self.moisture: Optional[np.ndarray] = None
        self.continent_mask: Optional[np.ndarray] = None
        self.uplift_mask: Optional[np.ndarray] = None
        self.erosion_mask: Optional[np.ndarray] = None
        self.biome_map: Optional[np.ndarray] = None
        self.material_masks: Optional[Dict] = None
        self.timings: Dict[str, float] = {}
        self.coord_cache: Dict = {}
        self.coord_cache_max = 12

    def make_world_grid(self, frequency: float) -> Tuple[np.ndarray, np.ndarray]:
        """Create coordinate grid at given world frequency.
        Uses _inner_w/_inner_h for coordinate mapping so pixel positions
        match exactly between chunk boundaries. The grid spans the full
        outer (width x height) area but each pixel maps to the same
        world position as it would in a non-halo chunk."""
        key = ('world', frequency, self.width, self.height, self._inner_w)
        if key in self.coord_cache:
            return self.coord_cache[key]
        w, h = self.width, self.height
        iw, ih = self._inner_w, self._inner_h
        # Map world_offset to noise coordinates using INNER size
        off_x = self.world_offset_x * frequency / max(iw, 1)
        off_y = self.world_offset_y * frequency / max(ih, 1)
        # The total noise range for the outer grid is frequency * (outer/inner)
        # so that pixel spacing matches the inner grid
        noise_range_x = frequency * w / iw
        noise_range_y = frequency * h / ih
        xs = np.linspace(off_x, off_x + noise_range_x, w, endpoint=True, dtype=self.dtype)
        ys = np.linspace(off_y, off_y + noise_range_y, h, endpoint=True, dtype=self.dtype)
        grid = np.meshgrid(xs, ys)
        if len(self.coord_cache) >= self.coord_cache_max:
            oldest = next(iter(self.coord_cache))
            del self.coord_cache[oldest]
        self.coord_cache[key] = grid
        return grid


# ============================================================================
# PIPELINE STAGE BASE
# ============================================================================

class TerrainStage:
    """Base class for pipeline stages."""
    name = "stage"

    def process(self, ctx: PipelineContext) -> PipelineContext:
        t0 = time.time()
        ctx = self._process(ctx)
        ctx.timings[self.name] = time.time() - t0
        logger.debug(f"  {self.name}: {ctx.timings[self.name]*1000:.1f}ms")
        return ctx

    def _process(self, ctx: PipelineContext) -> PipelineContext:
        raise NotImplementedError


# ============================================================================
# STAGE 1: CONTINENT MASK
# ============================================================================

class ContinentMaskStage(TerrainStage):
    name = "Continent"

    def _process(self, ctx: PipelineContext) -> PipelineContext:
        x, y = ctx.make_world_grid(0.15)
        continent = noise.continent_mask(x, y, ctx.seed,
                                         octaves=4, sea_level=0.45,
                                         falloff=0.15, dtype=ctx.dtype)
        ctx.continent_mask = continent
        return ctx


# ============================================================================
# STAGE 2: TECTONIC UPLIFT
# ============================================================================

class TectonicUpliftStage(TerrainStage):
    name = "Uplift"

    def _process(self, ctx: PipelineContext) -> PipelineContext:
        x, y = ctx.make_world_grid(0.3)
        # Multiple uplift zones from different seeds
        uplift = np.zeros((ctx.height, ctx.width), dtype=ctx.dtype)
        rng = np.random.default_rng(ctx.seed + 100)
        num_zones = rng.integers(3, 6)
        for i in range(num_zones):
            zone_seed = ctx.seed + 200 + i
            z = noise.ridged_multifractal(x, y, 4, 2.0, 0.5, zone_seed, dtype=ctx.dtype)
            strength = rng.uniform(0.3, 1.0)
            uplift = np.maximum(uplift, z * strength)
        # Apply continent mask so uplift only occurs on land
        if ctx.continent_mask is not None:
            uplift = uplift * ctx.continent_mask
        ctx.uplift_mask = np.clip(uplift, 0.0, 1.0)
        return ctx


# ============================================================================
# STAGE 3: RIDGE SYSTEM
# ============================================================================

class RidgeSystemStage(TerrainStage):
    name = "Ridges"

    def _process(self, ctx: PipelineContext) -> PipelineContext:
        x, y = ctx.make_world_grid(0.6)
        ridges = noise.ridged_multifractal(x, y, 5, 2.2, 0.55, ctx.seed + 300, dtype=ctx.dtype)
        # Modulate by uplift so ridges are stronger in uplift zones
        if ctx.uplift_mask is not None:
            ridges = ridges * (ctx.uplift_mask * 0.8 + 0.2)
        ctx.ridge_mask = np.clip(ridges, 0.0, 1.0)
        return ctx


# ============================================================================
# STAGE 4: MULTI-SCALE NOISE SYNTHESIS
# ============================================================================

class MultiScaleNoiseStage(TerrainStage):
    name = "MultiScale"

    def _process(self, ctx: PipelineContext) -> PipelineContext:
        cfg = ctx.config

        # Continental scale — broad landforms
        x, y = ctx.make_world_grid(0.2)
        continental = noise.fbm(x, y, 3, 2.0, 0.5, ctx.seed, dtype=ctx.dtype)

        # Regional scale — mountain ranges, major valleys
        x, y = ctx.make_world_grid(1.0)
        regional = noise.fbm(x, y, 5, 2.0, 0.55, ctx.seed + 1000, dtype=ctx.dtype)

        # Local scale — hills, slopes
        x, y = ctx.make_world_grid(3.0)
        local = noise.fbm(x, y, 6, 2.0, 0.5, ctx.seed + 2000, dtype=ctx.dtype)

        # Ridged component at regional scale for mountain definition
        x, y = ctx.make_world_grid(1.5)
        ridged_comp = noise.ridged_multifractal(x, y, 4, 2.2, 0.6, ctx.seed + 3000, dtype=ctx.dtype)

        # Blend based on preset configuration
        weights = cfg.get('noise_weights', {'continental': 0.3, 'regional': 0.3,
                                             'local': 0.2, 'ridged': 0.2})

        heightmap = (continental * weights.get('continental', 0.3) +
                     regional * weights.get('regional', 0.3) +
                     local * weights.get('local', 0.2) +
                     ridged_comp * weights.get('ridged', 0.2))

        # Apply uplift mask (tectonic influence)
        if ctx.uplift_mask is not None:
            uplift_strength = cfg.get('uplift_strength', 0.4)
            heightmap = heightmap * (1.0 - uplift_strength) + \
                        heightmap * ctx.uplift_mask * uplift_strength

        # Apply ridge mask for sharper topography
        if ctx.ridge_mask is not None:
            ridge_strength = cfg.get('ridge_strength', 0.3)
            heightmap = np.clip(heightmap + heightmap * ctx.ridge_mask * ridge_strength, 0.0, 1.0)

        # Continent mask for land/ocean separation
        if ctx.continent_mask is not None and cfg.get('use_continent_mask', True):
            sea_level = ctx.sea_level
            ocean_floor = np.ones_like(heightmap) * max(sea_level - 0.2, 0.0)
            heightmap = heightmap * ctx.continent_mask + ocean_floor * (1.0 - ctx.continent_mask)

        # Micro-detail
        if cfg.get('use_micro_detail', True):
            x, y = ctx.make_world_grid(8.0)
            detail = noise.micro_detail(x, y, ctx.seed + 4000, strength=0.03)
            heightmap = np.clip(heightmap + detail, 0.0, 1.0)

        ctx.heightmap = np.clip(heightmap, 0.0, 1.0)
        return ctx


# ============================================================================
# STAGE 5: ADVANCED DOMAIN WARPING
# ============================================================================

class DomainWarpStage(TerrainStage):
    name = "DomainWarp"

    def _process(self, ctx: PipelineContext) -> PipelineContext:
        if not ctx.config.get('use_warping', True):
            return ctx

        hm = ctx.heightmap
        strength = ctx.config.get('warp_strength', 0.4)
        stages = ctx.config.get('warp_stages', 2)

        x, y = ctx.make_world_grid(0.8)

        for stage in range(stages):
            sx = ctx.seed + 5000 + stage * 100
            sy = ctx.seed + 6000 + stage * 100
            s = strength / (stage + 1)

            wx = noise.fbm(x * 0.5, y * 0.5, 4, 2.0, 0.5, sx, dtype=ctx.dtype)
            wy = noise.fbm(x * 0.5, y * 0.5, 4, 2.0, 0.5, sy, dtype=ctx.dtype)

            # Flow-aligned warping: warp follows gradient of uplift mask
            if ctx.uplift_mask is not None:
                gy, gx = np.gradient(ctx.uplift_mask)
                g_mag = np.sqrt(gx**2 + gy**2) + 1e-8
                wx = wx + (gx / g_mag) * s * 0.3
                wy = wy + (gy / g_mag) * s * 0.3

            px = x + (wx - 0.5) * 2.0 * s
            py = y + (wy - 0.5) * 2.0 * s

            # Sample warped height via bilinear interpolation
            def warp_sample(field, px, py):
                h, w = field.shape
                # Map px, py from [0,1] x [0,1] to pixel space
                # First, normalize px, py to [0, max_coord]
                # px, py are in noise-space; field is in pixel space
                # We need to sample field at positions corresponding to px, py
                # Since both are in the same grid, we can use array indexing
                pi = np.clip((py / (py.max() - py.min() + 1e-8) * (h - 1)).astype(np.int32), 0, h-1)
                pj = np.clip((px / (px.max() - px.min() + 1e-8) * (w - 1)).astype(np.int32), 0, w-1)
                return field[pi, pj]

            warped = warp_sample(hm, px, py)
            hm = np.clip(hm * 0.5 + warped * 0.5, 0.0, 1.0)

        ctx.heightmap = hm
        return ctx


# ============================================================================
# STAGE 6: HEIGHT REMAPPING
# ============================================================================

class HeightRemapStage(TerrainStage):
    name = "HeightRemap"

    def _process(self, ctx: PipelineContext) -> PipelineContext:
        hm = ctx.heightmap
        cfg = ctx.config

        # Power curve — peak sharpening / valley softening
        power = cfg.get('power_curve', 1.0)
        if power != 1.0:
            hm = np.clip(hm ** power, 0.0, 1.0)

        # Terrace — layered elevation bands
        terrace_levels = cfg.get('terrace_levels', 0)
        terrace_blend = cfg.get('terrace_blend', 0.5)
        if terrace_levels > 0:
            quantized = np.round(hm * terrace_levels) / terrace_levels
            hm = np.clip(hm * (1.0 - terrace_blend) + quantized * terrace_blend, 0.0, 1.0)

        # Plateau — flatten high areas
        plateau_threshold = cfg.get('plateau_threshold', 1.0)
        plateau_strength = cfg.get('plateau_strength', 0.0)
        if plateau_threshold < 1.0 and plateau_strength > 0:
            plateau_mask = np.clip((hm - plateau_threshold) * 10, 0.0, 1.0)
            flat = np.ones_like(hm) * plateau_threshold
            hm = np.clip(hm * (1.0 - plateau_mask * plateau_strength) +
                        flat * plateau_mask * plateau_strength, 0.0, 1.0)

        # Basin — flatten low areas
        basin_threshold = cfg.get('basin_threshold', 0.0)
        basin_strength = cfg.get('basin_strength', 0.0)
        if basin_threshold > 0 and basin_strength > 0:
            basin_mask = np.clip((basin_threshold - hm) * 10, 0.0, 1.0)
            flat = np.ones_like(hm) * basin_threshold
            hm = np.clip(hm * (1.0 - basin_mask * basin_strength) +
                        flat * basin_mask * basin_strength, 0.0, 1.0)

        # Slope remap — steeper in some areas
        slope_bias = cfg.get('slope_bias', 0.0)
        if slope_bias != 0:
            gy, gx = np.gradient(hm)
            slope = np.sqrt(gx**2 + gy**2)
            hm = np.clip(hm + slope * slope_bias, 0.0, 1.0)

        ctx.heightmap = np.clip(hm, 0.0, 1.0)
        return ctx


# ============================================================================
# STAGE 7: HYDRAULIC EROSION (with sediment transport)
# ============================================================================

class HydraulicErosionStage(TerrainStage):
    name = "Hydraulic"
    _erosion_config_cache = {}

    def _process(self, ctx: PipelineContext) -> PipelineContext:
        cfg = ctx.config
        strength = cfg.get('hydraulic_strength', 0.0)
        iterations = cfg.get('erosion_iterations', 3)
        if strength <= 0 or iterations <= 0:
            return ctx

        hm = ctx.heightmap
        acc = self._compute_flow(hm)

        # Erosion mask: steeper slopes erode more
        gy, gx = np.gradient(hm)
        slope = np.sqrt(gx**2 + gy**2)
        erosion_mask = np.clip(slope * 3.0, 0.0, 1.0)

        # Modulate by continent if available
        if ctx.continent_mask is not None:
            erosion_mask = erosion_mask * ctx.continent_mask

        # Run erosion cycles
        for _ in range(iterations):
            acc_prev = self._compute_flow(hm)
            acc_norm = acc_prev / (acc_prev.max() + 1e-8)
            water = acc_norm * strength * erosion_mask

            # Capacity: more water + steeper slope = more erosion
            slp = self._compute_slope(hm)
            capacity = water * slp * 2.0

            # Erode
            hm = hm - capacity * 0.05
            # Deposit in low areas
            low = np.clip(1.0 - hm * 3.0, 0.0, 1.0)
            hm = hm + capacity * low * 0.02

            hm = np.clip(hm, 0.0, 1.0)

        ctx.heightmap = hm
        return ctx

    def _compute_flow(self, hm):
        fx, fy = _flow.compute_flow_direction(hm)
        return _flow.compute_flow_accumulation(hm, fx, fy, self.cfg_dtype())

    def _compute_slope(self, hm):
        gy, gx = np.gradient(hm.astype(np.float64))
        return np.sqrt(gx**2 + gy**2).astype(np.float32)

    def cfg_dtype(self):
        return np.float32


# ============================================================================
# STAGE 8: THERMAL EROSION (slope diffusion)
# ============================================================================

class ThermalErosionStage(TerrainStage):
    name = "Thermal"

    def _process(self, ctx: PipelineContext) -> PipelineContext:
        cfg = ctx.config
        strength = cfg.get('thermal_strength', 0.0)
        iterations = cfg.get('erosion_iterations', 2)
        if strength <= 0 or iterations <= 0:
            return ctx
        hm = ctx.heightmap
        hm = _erosion.thermal_erosion_fast(hm, strength=strength, iterations=iterations)
        ctx.heightmap = np.clip(hm, 0.0, 1.0)
        return ctx


# ============================================================================
# STAGE 9: RIVER SYSTEM
# ============================================================================

class RiverSystemStage(TerrainStage):
    name = "Rivers"

    def _process(self, ctx: PipelineContext) -> PipelineContext:
        cfg = ctx.config
        strength = cfg.get('river_carve', 0.0)
        if strength <= 0:
            return ctx

        hm = ctx.heightmap
        fx, fy = _flow.compute_flow_direction(hm)
        acc = _flow.compute_flow_accumulation(hm, fx, fy, ctx.dtype)

        # River mask from flow accumulation
        acc_norm = acc / (acc.max() + 1e-8)
        river_mask = np.clip((acc_norm - 0.7) * 3.0, 0.0, 1.0)

        # River widening downstream
        h, w = hm.shape
        y_vals = np.linspace(0, 1, h, dtype=ctx.dtype).reshape(-1, 1)
        downstream = np.ones((h, w), dtype=ctx.dtype) + y_vals * 2.0
        river_width = river_mask * downstream

        # Carve rivers
        carve = river_width * strength * 0.15
        hm = np.clip(hm - carve, 0.0, 1.0)

        # Add small lakes in low basins
        if cfg.get('use_lakes', False):
            low_flat = (hm < ctx.sea_level + 0.05) & (acc_norm > 0.3)
            lake_mask = low_flat.astype(ctx.dtype)
            hm = np.clip(hm + lake_mask * 0.02, 0.0, 1.0)

        ctx.heightmap = hm
        ctx.flow_x = fx
        ctx.flow_y = fy
        ctx.flow_acc = acc
        return ctx


# ============================================================================
# STAGE 10: BIOME SYSTEM
# ============================================================================

class BiomeSystemStage(TerrainStage):
    name = "BiomeSys"

    def _process(self, ctx: PipelineContext) -> PipelineContext:
        cfg = ctx.config
        if not cfg.get('use_biomes', True):
            return ctx

        hm = ctx.heightmap
        slp = _flow.slope_map(hm, ctx.dtype)

        # Moisture map (humidity)
        x, y = ctx.make_world_grid(0.5)
        ms = noise.moisture_map(x, y, ctx.seed + 1000, dtype=ctx.dtype)

        # Temperature (decreases with elevation)
        temp = np.clip(1.0 - hm * 1.5, 0.0, 1.0)

        # Rain shadow effect: leeward side of ridges has lower humidity
        if ctx.uplift_mask is not None:
            # Wind direction influence (simplified: from negative x)
            gy, gx = np.gradient(ctx.uplift_mask)
            wind_shadow = np.clip(gy * 0.5 + 0.5, 0.0, 1.0)
            ms = ms * (0.5 + wind_shadow * 0.5)

        # Classify biomes
        bm = _biome.classify_biomes(hm, slp, ms, ctx.sea_level, ctx.dtype)
        bm = _biome.biome_blend_smooth(bm, blend_radius=3)
        dist = _biome.biome_distribution(bm)

        ctx.biome_map = bm
        ctx.moisture = ms
        ctx.slope = slp

        # Material masks
        material_masks = _biome.generate_material_masks(hm, slp, bm, ctx.sea_level, ctx.dtype)
        ctx.material_masks = _biome.smooth_material_transitions(material_masks, smoothing_radius=2)

        # Store biome dist for metrics
        ctx.biome_dist = dist
        return ctx


# ============================================================================
# TERRAIN GENERATOR — orchestrates pipeline stages
# ============================================================================

class TerrainGenerator:
    """
    Geological terrain synthesis engine.

    Each preset defines a pipeline of stages and their parameters.
    Stages execute in order, each building on the previous.

    When halo > 0, the generator produces a (width x height) grid where
    the outer `halo` pixels on each side sample neighbor world coordinates,
    allowing erosion/river flow to cross chunk boundaries naturally. The
    caller should crop the result to `[halo:-halo, halo:-halo]`.
    """

    def __init__(self, seed: int = 0, width: int = 512, height: int = 512,
                 world_offset_x: float = 0.0, world_offset_y: float = 0.0,
                 halo: int = 0):
        self.seed = seed
        self.width = width
        self.height = height
        self.dtype = np.float32
        self.world_offset_x = world_offset_x
        self.world_offset_y = world_offset_y
        self.halo = halo

    def build_pipeline(self, config: dict) -> List[TerrainStage]:
        """Build stage list from preset config."""
        stages = []
        mode = config.get('generation_mode', 'standard')

        if mode == 'standard':
            if config.get('use_continent_mask', True):
                stages.append(ContinentMaskStage())
            stages.append(TectonicUpliftStage())
            stages.append(RidgeSystemStage())
            stages.append(MultiScaleNoiseStage())
            stages.append(DomainWarpStage())
            stages.append(HeightRemapStage())
            if config.get('hydraulic_strength', 0) > 0:
                stages.append(HydraulicErosionStage())
            if config.get('thermal_strength', 0) > 0:
                stages.append(ThermalErosionStage())
            if config.get('river_carve', 0) > 0:
                stages.append(RiverSystemStage())
            if config.get('use_biomes', True):
                stages.append(BiomeSystemStage())
        else:
            # Specialized modes (volcano, craters, etc.) still use the new pipeline
            stages.append(ContinentMaskStage() if config.get('use_continent_mask', True) else None)
            stages = [s for s in stages if s is not None]
            stages.append(MultiScaleNoiseStage())
            if config.get('hydraulic_strength', 0) > 0:
                stages.append(HydraulicErosionStage())
            if config.get('thermal_strength', 0) > 0:
                stages.append(ThermalErosionStage())
            if config.get('river_carve', 0) > 0:
                stages.append(RiverSystemStage())

        return stages

    def generate(self,
                 terrain_type: str = "mountains",
                 use_erosion: bool = True,
                 use_rivers: bool = True,
                 use_biomes: bool = True,
                 sea_level: Optional[float] = None,
                 scale: Optional[float] = None,
                 verbose: bool = False) -> Dict:
        """Generate terrain by executing preset's pipeline stages."""
        logger.info(f"Generate {terrain_type} {self.width}x{self.height} seed={self.seed}")

        config = TERRAIN_PRESETS.get(terrain_type, TERRAIN_PRESETS['mountains']).copy()
        if scale is not None:
            config['scale'] = scale
        if sea_level is not None:
            config['sea_level'] = sea_level

        effective_sea_level = config.get('sea_level', 0.3)
        use_rivers = use_rivers and config.get('use_rivers', True)

        # Handle specialized generation modes
        gen_mode = config.get('generation_mode', 'standard')
        if gen_mode != 'standard':
            return self._generate_specialized(config, gen_mode, effective_sea_level, use_rivers)

        # Build and execute pipeline
        inner_w = self.width - 2 * self.halo if self.halo > 0 else self.width
        inner_h = self.height - 2 * self.halo if self.halo > 0 else self.height
        ctx = PipelineContext(
            seed=self.seed, width=self.width, height=self.height,
            dtype=self.dtype,
            world_offset_x=self.world_offset_x,
            world_offset_y=self.world_offset_y,
            sea_level=effective_sea_level,
            config=config,
            inner_w=inner_w, inner_h=inner_h,
        )
        ctx.heightmap = np.zeros((self.height, self.width), dtype=self.dtype)

        stages = self.build_pipeline(config)

        for stage in stages:
            if stage is None:
                continue
            ctx = stage.process(ctx)

        if ctx.heightmap is None:
            ctx.heightmap = np.zeros((self.height, self.width), dtype=self.dtype)

        # Final sanitization
        hm = np.clip(np.nan_to_num(ctx.heightmap, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

        # Contrast stretch to fill full [0, 1] range — fixes presets that
        # produce narrow-band noise (e.g. mountains: ~0.55–0.74)
        hm_min, hm_max = hm.min(), hm.max()
        if hm_max - hm_min > 0.001:
            hm = (hm - hm_min) / (hm_max - hm_min)

        total_time = sum(ctx.timings.values())
        logger.info(f"Done: {total_time*1000:.1f}ms")

        biome_dist = getattr(ctx, 'biome_dist', {})

        return {
            'heightmap': hm.astype(self.dtype),
            'biome_map': ctx.biome_map,
            'material_masks': ctx.material_masks,
            'flow_accumulation': ctx.flow_acc,
            'flow_x': ctx.flow_x,
            'flow_y': ctx.flow_y,
            'metrics': {
                'width': self.width,
                'height': self.height,
                'seed': self.seed,
                'terrain_type': terrain_type,
                'biome_distribution': biome_dist,
                'timings': ctx.timings,
                'total_time': total_time,
                'sea_level': effective_sea_level,
                'color_palette': config.get('color_palette', 'default'),
            }
        }

    def _generate_specialized(self, config, gen_mode, sea_level, use_rivers):
        """Generate with specialized generation function."""
        from terrain_engine.modifiers import normalize, clamp
        import terrain_engine.terrain_features as _tf
        self._feat = _tf
        h, w = self.height, self.width

        if gen_mode == 'volcano':
            terrain = self._gen_volcano(config)
        elif gen_mode == 'craters':
            terrain = self._gen_crater_field(config)
        elif gen_mode == 'mesa':
            terrain = self._gen_mesa(config)
        elif gen_mode == 'ice_spikes':
            terrain = self._gen_ice_spikes(config)
        elif gen_mode == 'fjords':
            terrain = self._gen_frozen_fjords(config)
        elif gen_mode == 'coral':
            terrain = self._gen_coral(config)
        elif gen_mode == 'lava':
            terrain = self._gen_lava_fields(config)
        elif gen_mode == 'alien':
            terrain = self._gen_alien(config)
        elif gen_mode == 'deadlands':
            terrain = self._gen_deadlands(config)
        elif gen_mode == 'badlands':
            terrain = self._gen_badlands(config)
        elif gen_mode == 'desert_dunes':
            terrain = self._gen_desert_dunes(config)
        elif gen_mode == 'canyons':
            terrain = self._gen_canyons(config)
        elif gen_mode == 'archipelago':
            terrain = self._gen_archipelago(config)
        elif gen_mode == 'glacier':
            terrain = self._gen_glacier(config)
        elif gen_mode == 'moon':
            terrain = self._gen_moon_surface(config)
        elif gen_mode == 'cyber':
            terrain = self._gen_cyber_terrain(config)
        elif gen_mode == 'warped':
            terrain = self._gen_warped_terrain(config)
        elif gen_mode == 'strata':
            terrain = self._gen_layered_strata(config)
        elif gen_mode == 'fractured':
            terrain = self._gen_fractured(config)
        else:
            terrain = np.zeros((h, w), dtype=self.dtype)

        terrain = np.clip(terrain, 0.0, 1.0)

        # Run flow and rivers for specialized modes that support it
        flow_acc = None
        flow_x = flow_y = None
        if use_rivers and config.get('river_carve', 0) > 0:
            fx, fy = _flow.compute_flow_direction(terrain)
            acc = _flow.compute_flow_accumulation(terrain, fx, fy, self.dtype)
            threshold = np.percentile(acc, 95) if acc.max() > acc.min() else 0
            river_mask = (acc > threshold).astype(np.float32)
            import cv2
            river_mask = cv2.GaussianBlur(river_mask, (5, 5), 2.0)
            terrain = _erosion.carve_rivers(terrain, river_mask, carve_depth=config['river_carve'] * 0.15)
            flow_acc = acc
            flow_x = fx
            flow_y = fy

        return {
            'heightmap': terrain.astype(self.dtype),
            'biome_map': None,
            'material_masks': None,
            'flow_accumulation': flow_acc,
            'flow_x': flow_x,
            'flow_y': flow_y,
            'metrics': {
                'width': w, 'height': h,
                'seed': self.seed,
                'terrain_type': gen_mode,
                'biome_distribution': {},
                'timings': {},
                'total_time': 0,
                'sea_level': sea_level,
                'color_palette': config.get('color_palette', 'default'),
            }
        }

    def _make_specialized_grid(self):
        yv = np.linspace(0, 1, self.height, dtype=self.dtype)
        xv = np.linspace(0, 1, self.width, dtype=self.dtype)
        return np.meshgrid(xv, yv)

    def _fbm_fast(self, freq, octaves, seed, x, y):
        return noise.fbm(x * freq, y * freq, octaves, 2.0, 0.5, seed, dtype=self.dtype)

    def _ridged_fast(self, freq, octaves, seed, x, y, sharpness=1.0):
        result = noise.ridged_multifractal(x * freq, y * freq, octaves, 2.0, 0.5, seed, dtype=self.dtype)
        if sharpness != 1.0:
            result = np.clip(result ** sharpness, 0.0, 1.0)
        return result

    # ========================================================================
    # PRESET GENERATORS — each builds a visually distinct geological identity
    # ========================================================================

    def _gen_volcano(self, cfg):
        """Cone volcano with central crater, radiating lava channels, ash slopes."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        rng = np.random.default_rng(self.seed)
        cone = tf.radial_cone_mask(self.width, self.height, steepness=2.5)
        base = self._fbm_fast(0.8, 4, self.seed, xx, yy) * 0.15
        terrain = cone * 0.85 + base
        bowl, rim = tf.crater_bowl_mask(self.width, self.height, radius=0.12, depth=0.5)
        terrain = terrain - bowl + rim * 0.4
        ridge = self._ridged_fast(2.5, 4, self.seed + 5, xx, yy)
        crater_ring_mask = tf.gaussian_dome(self.width, self.height, sigma_x=0.18, sigma_y=0.18)
        crater_ring_mask = np.clip(crater_ring_mask - tf.gaussian_dome(self.width, self.height, sigma_x=0.1, sigma_y=0.1), 0.0, 1.0)
        terrain = np.clip(terrain + ridge * crater_ring_mask * 0.3, 0.0, 1.0)
        for i in range(rng.integers(4, 8)):
            angle = rng.uniform(0, 2 * np.pi)
            length = rng.uniform(0.3, 0.6)
            width = rng.uniform(0.03, 0.06)
            start_dist = rng.uniform(0.05, 0.15)
            sx = 0.5 + np.cos(angle) * start_dist
            sy = 0.5 + np.sin(angle) * start_dist
            terrain = tf.stamp_lava_channel(terrain, sx, sy, angle, length, width, depth=0.12, seed=self.seed + i * 10)
        terrain = tf.lava_flow_erosion(terrain, iterations=2, strength=0.1)
        slope = tf.slope_map(terrain)
        ash_mask = np.clip((cone - 0.4) * 2.0, 0.0, 1.0) * (1.0 - slope)
        terrain = terrain + ash_mask * 0.04
        detail = self._fbm_fast(8.0, 3, self.seed + 10, xx, yy) * 0.04
        terrain = np.clip(terrain + detail, 0.0, 1.0)
        terrain = tf.sharpen(terrain, 0.3)
        return tf.normalize(terrain)

    def _gen_canyons(self, cfg):
        """Deep directional cuts with layered stratigraphy walls and flat plateaus."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        h_plateau = np.full((self.height, self.width), 0.8, dtype=self.dtype)
        fbm_base = self._fbm_fast(1.5, 5, self.seed, xx, yy) * 0.15
        h_plateau = np.clip(h_plateau - fbm_base * 0.3, 0.0, 1.0)
        canyon_mask = tf.canyon_network_mask(self.width, self.height, num_canyons=4, seed=self.seed, depth_falloff=0.5)
        canyon_carve = canyon_mask * 0.65
        terrain = np.clip(h_plateau - canyon_carve, 0.0, 1.0)
        terrain = tf.terrace_erosion(terrain, levels=14, strength=0.4)
        wall_slope = tf.slope_map(terrain)
        wall_detail = self._fbm_fast(6.0, 4, self.seed + 3, xx, yy)
        terrain = np.clip(terrain + wall_detail * wall_slope * 0.06, 0.0, 1.0)
        river_floor = np.clip(canyon_mask - 0.6, 0.0, 1.0)
        river_blur = tf.gaussian_blur(river_floor, sigma=3.0)
        terrain = np.clip(terrain - river_blur * 0.08, 0.0, 1.0)
        top_mask = tf.soft_step(terrain, 0.7, 0.1)
        top_detail = self._fbm_fast(5.0, 3, self.seed + 5, xx, yy) * 0.04
        terrain = np.clip(terrain + top_detail * top_mask, 0.0, 1.0)
        terrain = tf.thermal_erosion(terrain, iterations=4)
        return tf.normalize(terrain)

    def _gen_mesa(self, cfg):
        """Flat-topped isolated plateaus with steep cliffs and quantization."""
        tf = self._feat
        rng = np.random.default_rng(self.seed)
        terrain = np.zeros((self.height, self.width), dtype=self.dtype)
        num_mesas = rng.integers(5, 10)
        for i in range(num_mesas):
            cx = rng.uniform(0.05, 0.95)
            cy = rng.uniform(0.05, 0.95)
            size = rng.uniform(0.04, 0.15)
            height_val = rng.uniform(0.4, 0.8)
            terrain = tf.stamp_mesa(terrain, cx, cy, size, height_val, seed=self.seed + i)
        base_plain = self._fbm_fast(3.0, 4, self.seed + 100, *self._make_specialized_grid()) * 0.12
        terrain = np.maximum(terrain, base_plain)
        terrain = tf.height_quantize(terrain, levels=7, blend=0.6)
        slope = tf.slope_map(terrain)
        cliff_detail = self._ridged_fast(5.0, 4, self.seed + 2, *self._make_specialized_grid())
        terrain = np.clip(terrain + cliff_detail * slope * 0.08, 0.0, 1.0)
        strata = tf.terrace_erosion(terrain, levels=16, strength=0.3)
        terrain = np.clip(terrain * 0.6 + strata * 0.4, 0.0, 1.0)
        top_mask = tf.soft_step(terrain, 0.55, 0.06)
        top_smooth = tf.gaussian_blur(terrain, sigma=2.0)
        terrain = np.where(top_mask > 0.5, top_smooth * 0.5 + terrain * 0.5, terrain)
        terrain = tf.sharpen(terrain, 0.4)
        return tf.normalize(terrain)

    def _gen_archipelago(self, cfg):
        """Multiple islands with shallow seas, reef structures, beach transitions."""
        tf = self._feat
        rng = np.random.default_rng(self.seed)
        island_mask = tf.island_cluster_mask(self.width, self.height, num_islands=rng.integers(10, 20), seed=self.seed)
        xx, yy = self._make_specialized_grid()
        fbm = self._fbm_fast(2.0, 5, self.seed + 1, xx, yy) * 0.3
        terrain = island_mask * 0.6 + fbm
        terrain = np.clip(terrain, 0.0, 1.0)
        terrain = tf.soft_step(terrain, 0.35, 0.12)
        ridge = self._ridged_fast(3.0, 5, self.seed + 2, xx, yy)
        center_mask = tf.radial_cone_mask(self.width, self.height, steepness=1.0)
        center_mask = tf.soft_step(center_mask, 0.5, 0.2)
        terrain = np.clip(terrain + ridge * center_mask * 0.3, 0.0, 1.0)
        beach_mask = tf.soft_step(terrain, 0.38, 0.04) * (1.0 - tf.soft_step(terrain, 0.5, 0.04))
        beach_smooth = tf.gaussian_blur(terrain, sigma=6.0)
        terrain = np.where(beach_mask > 0.3, terrain * 0.3 + beach_smooth * 0.7, terrain)
        for i in range(rng.integers(5, 10)):
            cx = rng.uniform(0.1, 0.9)
            cy = rng.uniform(0.1, 0.9)
            reef = tf.gaussian_dome(self.width, self.height, cx=cx, cy=cy, sigma_x=0.03, sigma_y=0.03)
            terrain = np.clip(terrain + reef * 0.08, 0.0, 1.0)
        terrain = tf.gaussian_blur(terrain, sigma=1.0)
        return tf.normalize(terrain)

    def _gen_desert_dunes(self, cfg):
        """Dune fields with wind-aligned crescent shapes, dry basins, oasis."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        rng = np.random.default_rng(self.seed)
        wind_angle = rng.uniform(0, np.pi)
        primary = np.sin(xx * 8 * np.cos(wind_angle) + yy * 4 * np.sin(wind_angle)) * 0.5 + 0.5
        secondary = np.sin(xx * 3 * np.cos(wind_angle + 0.5) - yy * 6 * np.sin(wind_angle + 0.5)) * 0.5 + 0.5
        dune_field = primary * 0.6 + secondary * 0.4
        height_var = self._fbm_fast(0.8, 4, self.seed, xx, yy)
        dune_field = dune_field * (0.4 + height_var * 0.6)
        dune_field = tf.power_curve(dune_field, 1.5)
        base = self._fbm_fast(0.5, 3, self.seed + 1, xx, yy) * 0.2
        terrain = base + dune_field * 0.8
        terrain = tf.wind_erosion(terrain, direction=wind_angle, strength=0.2, iterations=3)
        crests = tf.soft_step(terrain, 0.7, 0.05)
        crest_sharp = tf.sharpen(crests, 0.8)
        terrain = np.clip(terrain + crest_sharp * 0.06, 0.0, 1.0)
        ripples = np.sin(xx * 30 + yy * 15) * 0.5 + 0.5
        low_mask = 1.0 - tf.soft_step(terrain, 0.3, 0.15)
        terrain = np.clip(terrain + ripples * low_mask * 0.03, 0.0, 1.0)
        for i in range(rng.integers(1, 4)):
            cx = rng.uniform(0.15, 0.85)
            cy = rng.uniform(0.15, 0.85)
            oasis = tf.gaussian_dome(self.width, self.height, cx=cx, cy=cy, sigma_x=0.04, sigma_y=0.04, invert=True)
            terrain = np.clip(terrain - oasis * 0.15, 0.0, 1.0)
        terrain = tf.gaussian_blur(terrain, sigma=1.5)
        return tf.normalize(terrain)

    def _gen_glacier(self, cfg):
        """U-shaped valleys, smooth ice-carved terrain, crevasses, scraping."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        rng = np.random.default_rng(self.seed)
        terrain = self._fbm_fast(1.5, 6, self.seed, xx, yy)
        terrain = tf.power_curve(terrain, 1.3)
        flow_dir = rng.uniform(0, 2 * np.pi)
        terrain = tf.glacier_carving(terrain, direction=flow_dir, strength=0.25, iterations=5)
        for i in range(rng.integers(8, 15)):
            cx = rng.uniform(0.1, 0.9)
            cy = rng.uniform(0.1, 0.9)
            clen = rng.uniform(0.05, 0.2)
            terrain = tf.stamp_crevasse(terrain, cx, cy, clen, depth=rng.uniform(0.08, 0.2), seed=self.seed + i * 10)
        ridge = self._ridged_fast(3.0, 5, self.seed + 2, xx, yy)
        high_mask = tf.soft_step(terrain, 0.6, 0.15)
        terrain = np.clip(terrain + ridge * high_mask * 0.15, 0.0, 1.0)
        valley_mask = 1.0 - tf.soft_step(terrain, 0.4, 0.2)
        valley_smooth = tf.gaussian_blur(terrain, sigma=5.0)
        terrain = np.where(valley_mask > 0.3, terrain * 0.4 + valley_smooth * 0.6, terrain)
        detail = self._fbm_fast(10.0, 3, self.seed + 5, xx, yy) * 0.04
        terrain = np.clip(terrain + detail, 0.0, 1.0)
        terrain = tf.sharpen(terrain, 0.3)
        return tf.normalize(terrain)

    def _gen_badlands(self, cfg):
        """Layered erosion with sharp ridges, sediment bands, dry washes."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        terrain = self._fbm_fast(2.0, 6, self.seed, xx, yy)
        terrain = tf.power_curve(terrain, 1.6)
        terrain = tf.terrace_erosion(terrain, levels=18, strength=0.4)
        ridge = self._ridged_fast(4.0, 5, self.seed + 1, xx, yy, sharpness=2.0)
        terrain = np.clip(terrain + ridge * 0.15, 0.0, 1.0)
        terrain = tf.thermal_erosion(terrain, iterations=8)
        slope = tf.slope_map(terrain)
        micro = self._fbm_fast(12.0, 3, self.seed + 3, xx, yy)
        terrain = np.clip(terrain + micro * slope * 0.08, 0.0, 1.0)
        hoodoo = self._fbm_fast(5.0, 4, self.seed + 4, xx, yy)
        high_mask = tf.soft_step(terrain, 0.6, 0.12)
        terrain = np.clip(terrain + hoodoo * high_mask * 0.1, 0.0, 1.0)
        gully = self._ridged_fast(8.0, 3, self.seed + 5, xx, yy, sharpness=3.0)
        terrain = np.clip(terrain + gully * slope * 0.06, 0.0, 1.0)
        terrain = tf.sharpen(terrain, 0.5)
        terrain = tf.thermal_erosion(terrain, iterations=4)
        return tf.normalize(terrain)

    def _gen_crater_field(self, cfg):
        """Multiple overlapping meteor impacts with ejecta blankets."""
        tf = self._feat
        rng = np.random.default_rng(self.seed)
        terrain = self._fbm_fast(1.5, 3, self.seed, *self._make_specialized_grid()) * 0.15 + 0.3
        num_craters = rng.integers(12, 25)
        for i in range(num_craters):
            cx = rng.uniform(0.02, 0.98)
            cy = rng.uniform(0.02, 0.98)
            radius = rng.uniform(0.02, 0.15)
            depth = rng.uniform(0.15, 0.4)
            rim_h = depth * rng.uniform(0.15, 0.35)
            terrain = tf.stamp_crater(terrain, cx, cy, radius, depth, rim_h, seed=self.seed + i * 10)
            if rng.random() < 0.3:
                for j in range(rng.integers(1, 4)):
                    ej_angle = rng.uniform(0, 2 * np.pi)
                    ej_dist = radius * rng.uniform(0.2, 0.6)
                    ej_cx = cx + np.cos(ej_angle) * ej_dist
                    ej_cy = cy + np.sin(ej_angle) * ej_dist
                    ej_r = rng.uniform(0.01, 0.04)
                    ej_d = rng.uniform(0.03, 0.08)
                    terrain = tf.stamp_crater(terrain, ej_cx, ej_cy, ej_r, ej_d, ej_d * 0.2, seed=self.seed + i * 10 + j)
        terrain = tf.thermal_erosion(terrain, iterations=3)
        detail = self._fbm_fast(8.0, 3, self.seed + 50, *self._make_specialized_grid()) * 0.04
        terrain = np.clip(terrain + detail, 0.0, 1.0)
        return tf.normalize(terrain)

    def _gen_alien(self, cfg):
        """Impossible geometry: domain warping, strange spikes, Voronoi distortions."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        px, py = xx.copy(), yy.copy()
        for stage in range(5):
            wx = self._fbm_fast(0.4, 3, self.seed + 5000 + stage * 100, px, py)
            wy = self._fbm_fast(0.4, 3, self.seed + 6000 + stage * 100, px, py)
            s = 0.8 / (stage + 1)
            px = px + (wx - 0.5) * s * 1.5
            py = py + (wy - 0.5) * s * 1.5
        terrain = self._fbm_fast(1.5, 5, self.seed, px, py)
        terrain = tf.power_curve(terrain, 0.6)
        terrain = tf.voronoi_domain_warp(terrain, num_cells=30, strength=0.4, seed=self.seed + 100)
        spikes = np.abs(np.sin(px * 25 + py * 20)) * np.abs(np.cos(px * 18 - py * 22))
        spike_mask = np.clip(spikes * 2.0 - 1.0, 0.0, 1.0)
        terrain = np.clip(terrain + spike_mask * 0.35, 0.0, 1.0)
        for stage in range(3):
            px2 = px * 1.5 + self._fbm_fast(0.3, 2, self.seed + 7000 + stage, px, py) * 0.3
            py2 = py * 1.5 + self._fbm_fast(0.3, 2, self.seed + 8000 + stage, px, py) * 0.3
            warp_layer = self._fbm_fast(2.0, 4, self.seed + 9000 + stage, px2, py2)
            terrain = np.clip(terrain + warp_layer * 0.1, 0.0, 1.0)
        terrain = tf.sharpen(terrain, 0.6)
        return tf.normalize(terrain)

    def _gen_ice_spikes(self, cfg):
        """Tall needle-like ice shard formations with vertical amplification."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        terrain = self._ridged_fast(2.5, 6, self.seed, xx, yy)
        terrain = tf.power_curve(terrain, 2.0)
        amp_mask = tf.soft_step(terrain, 0.5, 0.1)
        terrain = terrain * (1.0 + amp_mask * 3.0)
        detail_ridge = self._ridged_fast(5.0, 4, self.seed + 1, xx, yy, sharpness=2.0)
        detail_ridge = tf.power_curve(detail_ridge, 1.5)
        terrain = np.clip(terrain + detail_ridge * amp_mask * 0.3, 0.0, 1.0)
        for i in range(20):
            cx = np.random.default_rng(self.seed + i * 100).uniform(0.05, 0.95)
            cy = np.random.default_rng(self.seed + i * 100 + 50).uniform(0.05, 0.95)
            spike = tf.gaussian_dome(self.width, self.height, cx=cx, cy=cy, sigma_x=0.008, sigma_y=0.008)
            spike_height = np.random.default_rng(self.seed + i * 200).uniform(0.3, 0.7)
            terrain = np.maximum(terrain, spike * spike_height)
        terrain = tf.sharpen(terrain, 0.7)
        return tf.normalize(terrain)

    def _gen_lava_fields(self, cfg):
        """Hardened lava rivers, basalt cracks, cooled flow patterns with Voronoi crack masks."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        rng = np.random.default_rng(self.seed)
        terrain = self._fbm_fast(1.5, 5, self.seed, xx, yy)
        terrain = tf.power_curve(terrain, 1.6)
        cracks = np.abs(np.sin(xx * 20 + yy * 15)) * np.abs(np.cos(xx * 12 - yy * 18))
        crack_mask = np.clip(cracks * 3.0 - 1.5, 0.0, 1.0)
        terrain = np.clip(terrain + crack_mask * 0.1, 0.0, 1.0)
        for i in range(rng.integers(3, 6)):
            sx = rng.uniform(0.1, 0.9)
            sy = rng.uniform(0.1, 0.9)
            angle = rng.uniform(0, 2 * np.pi)
            length = rng.uniform(0.2, 0.5)
            width = rng.uniform(0.02, 0.05)
            terrain = tf.stamp_lava_channel(terrain, sx, sy, angle, length, width, depth=0.08, seed=self.seed + i * 10)
        terrain = tf.lava_flow_erosion(terrain, iterations=2, strength=0.12)
        vor_cracks = tf.voronoi_domain_warp(np.zeros((self.height, self.width), dtype=self.dtype), num_cells=15, strength=1.0, seed=self.seed + 100)
        crack_lines = tf.soft_step(vor_cracks, 0.5, 0.02)
        terrain = np.clip(terrain - crack_lines * 0.06, 0.0, 1.0)
        heat = self._fbm_fast(3.0, 3, self.seed + 200, xx, yy)
        terrain = np.clip(terrain + heat * 0.08, 0.0, 1.0)
        return tf.normalize(terrain)

    def _gen_frozen_fjords(self, cfg):
        """Narrow sea cuts, towering cliffs, glacier-carved waterways."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        rng = np.random.default_rng(self.seed)
        terrain = self._ridged_fast(1.5, 6, self.seed, xx, yy)
        terrain = tf.power_curve(terrain, 1.8)
        num_fjords = rng.integers(3, 6)
        for i in range(num_fjords):
            angle = rng.uniform(-0.3, 0.3) + np.pi / 2
            cx = rng.uniform(0.2, 0.8)
            depth = rng.uniform(0.3, 0.5)
            width = rng.uniform(0.02, 0.05)
            terrain = tf.directional_carve(terrain, angle=angle, depth=depth, width=width)
        for i in range(rng.integers(8, 15)):
            cx = rng.uniform(0.1, 0.9)
            cy = rng.uniform(0.1, 0.9)
            clen = rng.uniform(0.05, 0.15)
            terrain = tf.stamp_crevasse(terrain, cx, cy, clen, depth=rng.uniform(0.1, 0.25), seed=self.seed + i * 10)
        terrain = tf.glacier_carving(terrain, direction=np.pi / 2, strength=0.15, iterations=3)
        cliff_mask = tf.sigmoid_slope(terrain, 0.4, 8.0)
        cliff_detail = self._ridged_fast(4.0, 4, self.seed + 2, xx, yy)
        terrain = np.clip(terrain + cliff_detail * cliff_mask * 0.1, 0.0, 1.0)
        snow_cap = tf.soft_step(terrain, 0.75, 0.05)
        snow_smooth = tf.gaussian_blur(terrain, sigma=3.0)
        terrain = np.where(snow_cap > 0.3, terrain * 0.5 + snow_smooth * 0.5, terrain)
        return tf.normalize(terrain)

    def _gen_moon_surface(self, cfg):
        """Crater-dominated terrain with dusty plains and impact layering."""
        tf = self._feat
        rng = np.random.default_rng(self.seed)
        terrain = self._fbm_fast(0.5, 2, self.seed, *self._make_specialized_grid()) * 0.05 + 0.2
        num_craters = rng.integers(20, 40)
        for i in range(num_craters):
            cx = rng.uniform(0.01, 0.99)
            cy = rng.uniform(0.01, 0.99)
            radius = rng.uniform(0.01, 0.12)
            depth = rng.uniform(0.05, 0.3)
            rim_h = depth * rng.uniform(0.1, 0.3)
            terrain = tf.stamp_crater(terrain, cx, cy, radius, depth, rim_h, seed=self.seed + i * 10)
        terrain = tf.thermal_erosion(terrain, iterations=2)
        dust = self._fbm_fast(6.0, 3, self.seed + 50, *self._make_specialized_grid()) * 0.03
        terrain = np.clip(terrain + dust, 0.0, 1.0)
        for i in range(rng.integers(3, 6)):
            cx = rng.uniform(0.1, 0.9)
            cy = rng.uniform(0.1, 0.9)
            ray = tf.gaussian_dome(self.width, self.height, cx=cx, cy=cy, sigma_x=0.1, sigma_y=0.005)
            ray_angle = rng.uniform(0, np.pi)
            xx2, yy2 = self._make_specialized_grid()
            ray2 = np.exp(-((xx2 - cx)**2 * 50 + (yy2 - cy)**2 * 500)) * 0.05
            terrain = np.clip(terrain + ray2, 0.0, 1.0)
        return tf.normalize(terrain)

    def _gen_cyber_terrain(self, cfg):
        """Artificial terrain: grid cliffs, geometric cuts, hex patterns, quantized heights."""
        tf = self._feat
        rng = np.random.default_rng(self.seed)
        terrain = np.zeros((self.height, self.width), dtype=self.dtype)
        cell_size = rng.uniform(0.03, 0.08)
        grid_cols = int(1.0 / cell_size)
        grid_rows = int(1.0 / (cell_size * 0.866))
        for row in range(grid_rows):
            for col in range(grid_cols):
                h_offset = rng.uniform(0.1, 0.8)
                terrain = tf.stamp_hex_cell(terrain, col, row, cell_size, h_offset, seed=self.seed + row * grid_cols + col)
        terrain = tf.height_quantize(terrain, levels=8, blend=0.7)
        xx, yy = self._make_specialized_grid()
        steps = np.sin(xx * 20) * np.cos(yy * 20) * 0.5 + 0.5
        terrain = np.clip(terrain + steps * 0.08, 0.0, 1.0)
        wall_mask = tf.slope_map(terrain)
        wall_mask = tf.soft_step(wall_mask, 0.2, 0.1)
        wall_detail = np.abs(np.sin(xx * 30 + yy * 25)) * 0.5 + 0.5
        terrain = np.clip(terrain + wall_detail * wall_mask * 0.05, 0.0, 1.0)
        flat_mask = 1.0 - wall_mask
        terrain = tf.height_quantize(terrain, levels=12, blend=0.8)
        terrain = tf.laplacian_sharpen(terrain, 0.3)
        return tf.normalize(terrain)

    def _gen_coral(self, cfg):
        """Reef structures with branching coral, shallow lagoons, atoll rings."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        rng = np.random.default_rng(self.seed)
        terrain = self._fbm_fast(2.0, 4, self.seed, xx, yy) * 0.2 + 0.05
        radial = tf.gaussian_dome(self.width, self.height, sigma_x=0.35, sigma_y=0.35)
        terrain = np.clip(terrain + radial * 0.15, 0.0, 1.0)
        for i in range(rng.integers(20, 35)):
            cx = rng.uniform(0.1, 0.9)
            cy = rng.uniform(0.1, 0.9)
            patch = tf.gaussian_dome(self.width, self.height, cx=cx, cy=cy, sigma_x=0.015, sigma_y=0.015)
            terrain = np.clip(terrain + patch * rng.uniform(0.05, 0.15), 0.0, 1.0)
        reef_pattern = np.sin(xx * 15 + yy * 12) * np.cos(xx * 10 - yy * 8) * 0.5 + 0.5
        reef_mask = tf.soft_step(radial, 0.5, 0.2) * (1.0 - tf.soft_step(radial, 0.8, 0.1))
        terrain = np.clip(terrain + reef_pattern * reef_mask * 0.06, 0.0, 1.0)
        atoll_rim = tf.soft_step(radial, 0.65, 0.05) - tf.soft_step(radial, 0.75, 0.05)
        terrain = np.clip(terrain + atoll_rim * 0.1, 0.0, 1.0)
        terrain = tf.gaussian_blur(terrain, sigma=0.8)
        return tf.normalize(terrain)

    def _gen_deadlands(self, cfg):
        """Cracked, barren wasteland with fissures and dry scars."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        terrain = self._fbm_fast(1.5, 5, self.seed, xx, yy)
        terrain = tf.power_curve(terrain, 1.4)
        cracks = np.abs(np.sin(xx * 15 + yy * 12))**0.4
        terrain = np.clip(terrain - cracks * 0.12, 0.0, 1.0)
        ridge = self._ridged_fast(3.0, 4, self.seed + 1, xx, yy)
        terrain = np.clip(terrain + ridge * 0.06, 0.0, 1.0)
        vor_cracks = tf.voronoi_domain_warp(np.zeros((self.height, self.width), dtype=self.dtype), num_cells=20, strength=1.0, seed=self.seed + 50)
        fissure_mask = tf.soft_step(vor_cracks, 0.6, 0.02)
        terrain = np.clip(terrain - fissure_mask * 0.1, 0.0, 1.0)
        terrain = tf.thermal_erosion(terrain, iterations=5)
        return tf.normalize(terrain)

    def _gen_warped_terrain(self, cfg):
        """Multi-stage domain warping for organic, flowing terrain."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        px, py = xx.copy(), yy.copy()
        for stage in range(4):
            wx = self._fbm_fast(0.5, 3, self.seed + 100 + stage * 100, px, py)
            wy = self._fbm_fast(0.5, 3, self.seed + 200 + stage * 100, px, py)
            s = 0.6 / (stage + 1)
            px = px + (wx - 0.5) * s * 2.0
            py = py + (wy - 0.5) * s * 2.0
        terrain = self._fbm_fast(2.0, 5, self.seed, px, py)
        terrain = tf.power_curve(terrain, 1.3)
        ridge = self._ridged_fast(3.0, 4, self.seed + 5, px, py)
        terrain = np.clip(terrain + ridge * 0.15, 0.0, 1.0)
        sine_field = np.sin(px * 6 + py * 4) * 0.5 + 0.5
        terrain = np.clip(terrain + sine_field * 0.06, 0.0, 1.0)
        micro = self._fbm_fast(10.0, 3, self.seed + 10, px, py) * 0.04
        terrain = np.clip(terrain + micro, 0.0, 1.0)
        return tf.normalize(terrain)

    def _gen_layered_strata(self, cfg):
        """Hard-terraced layered sedimentary terrain with faults and folds."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        terrain = self._fbm_fast(2.0, 5, self.seed, xx, yy)
        terrain = tf.height_quantize(terrain, levels=20, blend=0.3)
        warp = self._fbm_fast(0.8, 3, self.seed + 1, xx, yy)
        terrain = np.clip(terrain + warp * 0.06, 0.0, 1.0)
        terrain = tf.gaussian_blur(terrain, sigma=0.8)
        terrain = tf.height_quantize(terrain, levels=30, blend=0.2)
        tilt = np.linspace(0, 0.15, self.height, dtype=self.dtype).reshape(-1, 1)
        terrain = np.clip(terrain + tilt, 0.0, 1.0)
        fault = self._ridged_fast(1.5, 3, self.seed + 2, xx, yy)
        fault_line = tf.soft_step(fault, 0.5, 0.02)
        terrain = np.clip(terrain + fault_line * 0.08, 0.0, 1.0)
        ridge = self._ridged_fast(3.0, 4, self.seed + 3, xx, yy)
        terrain = np.clip(terrain + ridge * 0.08, 0.0, 1.0)
        terrain = tf.thermal_erosion(terrain, iterations=3)
        return tf.normalize(terrain)

    def _gen_fractured(self, cfg):
        """Sharp fault-block terrain with angular displacement."""
        tf = self._feat
        xx, yy = self._make_specialized_grid()
        rng = np.random.default_rng(self.seed)
        terrain = self._fbm_fast(2.0, 5, self.seed, xx, yy)
        fault_map = np.zeros((self.height, self.width), dtype=self.dtype)
        for i in range(8):
            f_angle = rng.uniform(0, np.pi)
            offset = rng.uniform(0.3, 0.7)
            grad = xx * np.cos(f_angle) + yy * np.sin(f_angle)
            fault_line = tf.soft_step(grad, offset, 0.01)
            f_dir = rng.choice([-1, 1]) * rng.uniform(0.08, 0.2)
            fault_map += fault_line * f_dir
        terrain = np.clip(terrain + fault_map, 0.0, 1.0)
        ridge = self._ridged_fast(4.0, 4, self.seed + 1, xx, yy)
        terrain = np.clip(terrain + ridge * 0.12, 0.0, 1.0)
        terrain = tf.laplacian_sharpen(terrain, 0.3)
        terrain = tf.power_curve(terrain, 1.3)
        terrain = tf.thermal_erosion(terrain, iterations=4)
        return tf.normalize(terrain)


# ============================================================================
# 30+ TERRAIN PRESETS — each defines pipeline parameters
# ============================================================================

TERRAIN_PRESETS = {
    'mountains': {
        'label': 'Mountains', 'color_palette': 'mountain',
        'sea_level': 0.3, 'use_continent_mask': True,
        'noise_weights': {'continental': 0.25, 'regional': 0.30, 'local': 0.25, 'ridged': 0.20},
        'uplift_strength': 0.5, 'ridge_strength': 0.4,
        'use_warping': True, 'warp_strength': 0.4, 'warp_stages': 2,
        'power_curve': 1.2, 'hydraulic_strength': 0.2, 'thermal_strength': 0.2,
        'river_carve': 0.12, 'erosion_iterations': 4,
        'use_biomes': True, 'use_micro_detail': True,
    },
    'plains': {
        'label': 'Plains', 'color_palette': 'grassland',
        'sea_level': 0.25, 'use_continent_mask': False,
        'noise_weights': {'continental': 0.1, 'regional': 0.4, 'local': 0.4, 'ridged': 0.1},
        'uplift_strength': 0.1, 'ridge_strength': 0.0,
        'use_warping': False, 'power_curve': 0.9,
        'hydraulic_strength': 0.0, 'thermal_strength': 0.0,
        'river_carve': 0.05, 'erosion_iterations': 1,
        'use_biomes': True, 'use_micro_detail': False,
    },
    'desert': {
        'label': 'Desert', 'color_palette': 'desert',
        'sea_level': 0.15, 'generation_mode': 'desert_dunes',
        'use_biomes': True, 'use_micro_detail': False,
    },
    'canyons': {
        'label': 'Canyons', 'color_palette': 'canyon',
        'sea_level': 0.2, 'generation_mode': 'canyons',
        'use_biomes': False,
    },
    'volcano': {
        'label': 'Volcano', 'color_palette': 'lava',
        'sea_level': 0.2, 'generation_mode': 'volcano',
    },
    'islands': {
        'label': 'Islands', 'color_palette': 'tropical',
        'sea_level': 0.45, 'use_continent_mask': True,
        'noise_weights': {'continental': 0.4, 'regional': 0.3, 'local': 0.2, 'ridged': 0.1},
        'uplift_strength': 0.3, 'ridge_strength': 0.2,
        'use_warping': True, 'warp_strength': 0.3, 'warp_stages': 2,
        'power_curve': 1.1, 'hydraulic_strength': 0.15, 'thermal_strength': 0.15,
        'river_carve': 0.1, 'erosion_iterations': 3,
        'use_biomes': True, 'use_micro_detail': True,
    },
    'archipelago': {
        'label': 'Archipelago', 'color_palette': 'tropical',
        'sea_level': 0.5, 'generation_mode': 'archipelago',
        'use_biomes': False,
    },
    'snow_world': {
        'label': 'Snow World', 'color_palette': 'snow',
        'sea_level': 0.2, 'use_continent_mask': True,
        'noise_weights': {'continental': 0.2, 'regional': 0.3, 'local': 0.25, 'ridged': 0.25},
        'uplift_strength': 0.5, 'ridge_strength': 0.4,
        'use_warping': True, 'warp_strength': 0.3, 'warp_stages': 2,
        'power_curve': 1.3, 'hydraulic_strength': 0.15, 'thermal_strength': 0.25,
        'river_carve': 0.1, 'erosion_iterations': 4,
        'use_biomes': True, 'use_micro_detail': True,
    },
    'badlands': {
        'label': 'Badlands', 'color_palette': 'badlands',
        'sea_level': 0.15, 'generation_mode': 'badlands',
    },
    'swamp': {
        'label': 'Swamp', 'color_palette': 'swamp',
        'sea_level': 0.4, 'use_continent_mask': False,
        'noise_weights': {'continental': 0.1, 'regional': 0.3, 'local': 0.5, 'ridged': 0.1},
        'uplift_strength': 0.05, 'ridge_strength': 0.0,
        'use_warping': False, 'power_curve': 0.7,
        'hydraulic_strength': 0.0, 'thermal_strength': 0.0,
        'river_carve': 0.3, 'erosion_iterations': 1,
        'use_biomes': True, 'use_micro_detail': False, 'use_lakes': True,
    },
    'fjords': {
        'label': 'Frozen Fjords', 'color_palette': 'snow',
        'sea_level': 0.35, 'generation_mode': 'fjords',
    },
    'jungle': {
        'label': 'Jungle', 'color_palette': 'jungle',
        'sea_level': 0.3, 'use_continent_mask': False,
        'noise_weights': {'continental': 0.15, 'regional': 0.35, 'local': 0.35, 'ridged': 0.15},
        'uplift_strength': 0.3, 'ridge_strength': 0.2,
        'use_warping': True, 'warp_strength': 0.5, 'warp_stages': 2,
        'power_curve': 1.0, 'hydraulic_strength': 0.35, 'thermal_strength': 0.2,
        'river_carve': 0.2, 'erosion_iterations': 5,
        'use_biomes': True, 'use_micro_detail': True,
    },
    'alien': {
        'label': 'Alien Planet', 'color_palette': 'alien',
        'sea_level': 0.15, 'generation_mode': 'alien',
    },
    'mesa': {
        'label': 'Mesa', 'color_palette': 'badlands',
        'sea_level': 0.15, 'generation_mode': 'mesa',
    },
    'craters': {
        'label': 'Crater Field', 'color_palette': 'moon',
        'sea_level': 0.1, 'generation_mode': 'craters',
    },
    'lava_world': {
        'label': 'Lava Fields', 'color_palette': 'lava',
        'sea_level': 0.2, 'generation_mode': 'lava',
    },
    'ice_spikes': {
        'label': 'Ice Spikes', 'color_palette': 'snow',
        'sea_level': 0.1, 'generation_mode': 'ice_spikes',
    },
    'rolling_hills': {
        'label': 'Rolling Hills', 'color_palette': 'grassland',
        'sea_level': 0.25, 'use_continent_mask': False,
        'noise_weights': {'continental': 0.15, 'regional': 0.35, 'local': 0.4, 'ridged': 0.1},
        'uplift_strength': 0.1, 'ridge_strength': 0.05,
        'use_warping': False, 'power_curve': 0.85,
        'hydraulic_strength': 0.05, 'thermal_strength': 0.05,
        'river_carve': 0.05, 'erosion_iterations': 2,
        'use_biomes': True, 'use_micro_detail': False,
    },
    'highlands': {
        'label': 'Highlands', 'color_palette': 'mountain',
        'sea_level': 0.2, 'use_continent_mask': True,
        'noise_weights': {'continental': 0.3, 'regional': 0.3, 'local': 0.2, 'ridged': 0.2},
        'uplift_strength': 0.6, 'ridge_strength': 0.3,
        'use_warping': True, 'warp_strength': 0.4, 'warp_stages': 2,
        'power_curve': 1.2, 'hydraulic_strength': 0.25, 'thermal_strength': 0.25,
        'river_carve': 0.15, 'erosion_iterations': 4,
        'use_biomes': True, 'use_micro_detail': True,
    },
    'fantasy': {
        'label': 'Fantasy World', 'color_palette': 'fantasy',
        'sea_level': 0.25, 'use_continent_mask': False,
        'noise_weights': {'continental': 0.2, 'regional': 0.3, 'local': 0.3, 'ridged': 0.2},
        'uplift_strength': 0.4, 'ridge_strength': 0.3,
        'use_warping': True, 'warp_strength': 0.8, 'warp_stages': 3,
        'power_curve': 1.4, 'hydraulic_strength': 0.15, 'thermal_strength': 0.1,
        'river_carve': 0.08, 'erosion_iterations': 3,
        'use_biomes': True, 'use_micro_detail': True,
    },
    'coral': {
        'label': 'Coral Reef', 'color_palette': 'coral',
        'sea_level': 0.5, 'generation_mode': 'coral',
    },
    'deadlands': {
        'label': 'Deadlands', 'color_palette': 'deadlands',
        'sea_level': 0.1, 'generation_mode': 'deadlands',
    },
    'river_valleys': {
        'label': 'River Valleys', 'color_palette': 'grassland',
        'sea_level': 0.25, 'use_continent_mask': False,
        'noise_weights': {'continental': 0.2, 'regional': 0.3, 'local': 0.3, 'ridged': 0.2},
        'uplift_strength': 0.3, 'ridge_strength': 0.2,
        'use_warping': True, 'warp_strength': 0.3, 'warp_stages': 2,
        'power_curve': 1.0, 'hydraulic_strength': 0.4, 'thermal_strength': 0.1,
        'river_carve': 0.35, 'erosion_iterations': 5,
        'use_biomes': True, 'use_micro_detail': True,
    },
    'glacier': {
        'label': 'Glacier', 'color_palette': 'snow',
        'sea_level': 0.2, 'generation_mode': 'glacier',
    },
    'moon': {
        'label': 'Moon Surface', 'color_palette': 'moon',
        'sea_level': 0.05, 'generation_mode': 'moon',
    },
    'cyber': {
        'label': 'Cyber Terrain', 'color_palette': 'alien',
        'sea_level': 0.1, 'generation_mode': 'cyber',
    },
    'warped': {
        'label': 'Warped Terrain', 'color_palette': 'fantasy',
        'sea_level': 0.2, 'generation_mode': 'warped',
    },
    'strata': {
        'label': 'Layered Strata', 'color_palette': 'canyon',
        'sea_level': 0.15, 'generation_mode': 'strata',
    },
    'fractured': {
        'label': 'Fractured Terrain', 'color_palette': 'badlands',
        'sea_level': 0.15, 'generation_mode': 'fractured',
    },
}


def normalize_heightmap(heightmap: np.ndarray) -> np.ndarray:
    mn, mx = heightmap.min(), heightmap.max()
    if mx - mn < 1e-8:
        return np.ones_like(heightmap, dtype=np.float32) * 0.5
    return ((heightmap - mn) / (mx - mn)).astype(np.float32)
