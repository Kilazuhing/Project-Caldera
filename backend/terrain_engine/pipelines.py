"""
40 complete terrain generation pipelines.
Each is a function that takes (width, height, seed, strength, scale, **params)
and returns a float32 NumPy array of shape (height, width) with values in [0,1].

Every pipeline is composed of 10-15 distinct mathematical operations.
"""

import numpy as np
from terrain_engine.base_functions import (
    normalize, base_perlin, base_fbm, base_ridged, base_voronoi,
    base_value_noise, base_gaussian_peak, base_gaussian_valley,
    base_gradient, base_sine, base_radial, base_domain_warp,
)
from terrain_engine.noise import (
    perlin_noise_2d, fbm_noise_2d, ridged_noise_2d,
    voronoi_noise_2d, gaussian_peak_2d, gradient_slope_2d,
    sine_wave_2d, radial_distance_2d, domain_warp_noise_2d,
    value_noise_2d,
)
from terrain_engine.modifiers import (
    normalize, gaussian_blur, sharpen, clamp, terrace, hard_terrace,
    power_curve, invert, add_blend, multiply_blend, mask_blend,
    slope_map, thermal_erosion, add_detail_noise, soft_step,
    laplacian_sharpen, screen_blend, radial_distort, step,
    hydraulic_erosion_fast, box_blur, apply_domain_warp,
)


# =============================================================================
# 1. VOLCANO
# =============================================================================
def terrain_volcano(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Radial base: island shape (high in center)
    radial = radial_distance_2d(width, height, cx=0.5, cy=0.5, invert=True)
    # 2. Power curve to sharpen the cone
    cone = power_curve(radial, 2.5 * scale)
    # 3. fBm noise for surface roughness
    rough = base_fbm(width, height, scale=6.0, octaves=5, seed=seed)
    # 4. Blend roughness onto cone
    h = add_blend(cone, rough, weight=0.15)
    # 5. Gaussian blur crater region (center dip)
    center_mask = gaussian_peak_2d(width, height, cx=0.5, cy=0.5, sigma_x=0.12, sigma_y=0.12)
    # 6. Depress center to create caldera
    h = h - center_mask * 0.4
    # 7. Clamp to valid range
    h = clamp(h)
    # 8. Add rim detail with ridged noise
    ridge = base_ridged(width, height, scale=3.0 * scale, seed=seed + 1)
    rim_mask = gaussian_peak_2d(width, height, cx=0.5, cy=0.5, sigma_x=0.18, sigma_y=0.18)
    rim_mask -= gaussian_peak_2d(width, height, cx=0.5, cy=0.5, sigma_x=0.1, sigma_y=0.1)
    rim_mask = clamp(rim_mask)
    # 9. Apply rim ridges
    h = add_blend(h, ridge * rim_mask, weight=0.3)
    # 10. Add lava flow channels (Voronoi)
    vor = voronoi_noise_2d(width, height, num_points=20, seed=seed + 2)
    # 11. Channels on slopes only
    h = add_blend(h, vor * (1 - radial) * 0.12, weight=1.0)
    # 12. Smooth slightly
    h = gaussian_blur(h, sigma=1.0)
    # 13. Sharpen peaks
    h = sharpen(h, 0.5)
    # 14. Normalize
    h = normalize(h)
    # 15. Scale by strength
    return clamp(h * strength)


# =============================================================================
# 2. CRATER
# =============================================================================
def terrain_crater(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    rng = np.random.default_rng(seed)
    # 1. Flat base
    h = np.full((height, width), 0.4, dtype=np.float32)
    # 2. Add gentle fBm base terrain
    fbm_base = base_fbm(width, height, scale=5.0 * scale, octaves=4, seed=seed)
    h = add_blend(h, fbm_base, 0.15)
    # 3. Radial distance from center
    radial = radial_distance_2d(width, height, cx=0.5, cy=0.5, power=1.0)
    # 4. Create bowl (crater interior) — subtract gaussian
    bowl = gaussian_peak_2d(width, height, cx=0.5, cy=0.5, sigma_x=0.2 * scale, sigma_y=0.2 * scale)
    h = h - bowl * 0.55
    # 5. Create raised rim
    rim = gaussian_peak_2d(width, height, cx=0.5, cy=0.5, sigma_x=0.26 * scale, sigma_y=0.26 * scale)
    rim -= gaussian_peak_2d(width, height, cx=0.5, cy=0.5, sigma_x=0.18 * scale, sigma_y=0.18 * scale)
    rim = clamp(rim)
    h = add_blend(h, rim, 0.6)
    # 6. Ridged noise for crater wall texture
    ridge = base_ridged(width, height, scale=8.0, seed=seed + 3)
    h = add_blend(h, ridge * rim * 0.5, 0.4)
    # 7. Small secondary craters
    for i in range(3):
        cx = rng.uniform(0.25, 0.75)
        cy = rng.uniform(0.25, 0.75)
        s = rng.uniform(0.04, 0.1)
        small_bowl = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=s, sigma_y=s) * 0.25
        h -= small_bowl
    # 8. Clamp
    h = clamp(h)
    # 9. Detail noise on floor
    detail = base_fbm(width, height, scale=12.0, octaves=3, seed=seed + 7)
    floor_mask = gaussian_peak_2d(width, height, cx=0.5, cy=0.5, sigma_x=0.15, sigma_y=0.15)
    h = add_blend(h, detail * floor_mask, 0.08)
    # 10. Thermal erosion on walls
    h = thermal_erosion(h, iterations=5, talus=0.04)
    # 11. Smooth walls
    h = gaussian_blur(h, sigma=1.5)
    # 12. Sharpen rim edge
    h = sharpen(h, 0.4)
    # 13. Add scattered rocks (voronoi)
    rocks = voronoi_noise_2d(width, height, num_points=50, seed=seed + 9, invert=True)
    h = add_blend(h, rocks * 0.07, 1.0)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength scale
    return clamp(h * strength)


# =============================================================================
# 3. CANYON
# =============================================================================
def terrain_canyon(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. High flat plateau base
    h = np.full((height, width), 0.85, dtype=np.float32)
    # 2. fBm to break up the plateau
    fbm_surf = base_fbm(width, height, scale=4.0 * scale, octaves=5, seed=seed)
    h = add_blend(h, fbm_surf, 0.1)
    # 3. Vertical sine wave canyon cuts
    xs = np.linspace(0, 2 * np.pi * 2, width, endpoint=False)
    ys = np.linspace(0, 1, height, endpoint=False)
    xg, yg = np.meshgrid(xs, ys)
    canyon_mask = np.abs(np.sin(xg * scale)) ** 0.3
    # 4. Invert mask for canyon floor
    canyon_depth = 1.0 - canyon_mask
    # 5. Carve canyon into plateau
    h = h - canyon_depth * 0.7
    h = clamp(h)
    # 6. Add Perlin warping to canyon walls
    warp = base_perlin(width, height, scale=3.0, seed=seed + 1)
    h = add_blend(h, warp * canyon_mask * 0.1, 1.0)
    # 7. Layered strata effect (terracing on walls)
    h = terrace(h, levels=12, blend=0.4)
    # 8. Fine erosion noise on walls
    erosion_noise = base_fbm(width, height, scale=10.0, octaves=4, seed=seed + 2)
    wall_mask = clamp(canyon_mask - 0.3)
    h = add_blend(h, erosion_noise * wall_mask, 0.1)
    # 9. River bed at bottom
    floor_mask = clamp(canyon_depth - 0.6)
    river = gaussian_blur(floor_mask, sigma=3.0)
    h = h - river * 0.05
    h = clamp(h)
    # 10. Thermal erosion
    h = thermal_erosion(h, iterations=5)
    # 11. Additional detail on plateau top
    detail = base_perlin(width, height, scale=8.0, seed=seed + 5)
    top_mask = soft_step(h, threshold=0.75, width=0.1)
    h = add_blend(h, detail * top_mask, 0.06)
    # 12. Smooth
    h = gaussian_blur(h, sigma=0.8)
    # 13. Sharpen
    h = laplacian_sharpen(h, strength=0.2)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 4. MOUNTAINS
# =============================================================================
def terrain_mountains(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. fBm base — large features
    h = base_fbm(width, height, scale=5.0 * scale, octaves=7, persistence=0.55, seed=seed)
    # 2. Power curve to sharpen peaks
    h = power_curve(h, 1.8)
    # 3. Ridged noise layer for sharp ridgelines
    ridge = base_ridged(width, height, scale=4.0 * scale, octaves=6, seed=seed + 1)
    # 4. Blend ridged noise at high elevations
    high_mask = soft_step(h, threshold=0.5, width=0.2)
    h = mask_blend(h, screen_blend(h, ridge), high_mask)
    # 5. Domain warp for natural meandering
    warp_x = base_fbm(width, height, scale=2.0, octaves=3, seed=seed + 2)
    warp_y = base_fbm(width, height, scale=2.0, octaves=3, seed=seed + 3)
    h = apply_domain_warp(h, warp_x, warp_y, strength=0.08)
    # 6. Add finer detail octaves
    detail = base_fbm(width, height, scale=12.0 * scale, octaves=4, persistence=0.4, seed=seed + 4)
    h = add_blend(h, detail, 0.12)
    # 7. Snow line flattening (terrace at top)
    snow_line = soft_step(h, threshold=0.82, width=0.05)
    flat_top = gaussian_blur(h, sigma=4.0)
    h = mask_blend(h, flat_top, snow_line * 0.4)
    # 8. Valley smoothing at low elevations
    valley_mask = 1.0 - soft_step(h, threshold=0.35, width=0.15)
    valley_smooth = gaussian_blur(h, sigma=5.0)
    h = mask_blend(h, valley_smooth, valley_mask * 0.6)
    # 9. Thermal erosion
    h = thermal_erosion(h, iterations=8)
    # 10. Micro detail noise
    micro = base_perlin(width, height, scale=20.0, seed=seed + 8)
    h = add_blend(h, micro, 0.05)
    # 11. Voronoi rocks at high elevation
    rocks = voronoi_noise_2d(width, height, num_points=80, seed=seed + 9, invert=True)
    h = add_blend(h, rocks * high_mask * 0.06, 1.0)
    # 12. Slight blur for final coherence
    h = gaussian_blur(h, sigma=0.8)
    # 13. Sharpen to recover lost detail
    h = sharpen(h, 0.6)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 5. HILLS
# =============================================================================
def terrain_hills(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Low-frequency fBm for broad rolling shape
    h = base_fbm(width, height, scale=3.0 * scale, octaves=4, persistence=0.6, seed=seed)
    # 2. Gentle power curve — soften peaks
    h = power_curve(h, 0.8)
    # 3. Add medium-scale bumps
    bumps = base_value_noise(width, height, scale=5.0 * scale, seed=seed + 1)
    h = add_blend(h, bumps, 0.25)
    # 4. Voronoi for rounded hill tops
    vor = voronoi_noise_2d(width, height, num_points=15, seed=seed + 2, invert=True)
    h = add_blend(h, vor * 0.3, 1.0)
    # 5. Smooth heavily for soft hills
    h = gaussian_blur(h, sigma=4.0)
    # 6. Fine Perlin detail
    detail = base_perlin(width, height, scale=9.0, seed=seed + 3)
    h = add_blend(h, detail, 0.1)
    # 7. Slight terrace for meadow-like flats
    h = terrace(h, levels=20, blend=0.7)
    # 8. Smooth after terracing
    h = gaussian_blur(h, sigma=2.0)
    # 9. Valley floor lowering
    valley = base_fbm(width, height, scale=2.0, octaves=3, seed=seed + 5)
    low_mask = 1.0 - soft_step(h, threshold=0.4, width=0.2)
    h = h - valley * low_mask * 0.08
    # 10. Domain warp — gentle organic warping
    h = base_domain_warp(width, height, scale=4.0, warp_strength=0.2, seed=seed + 6)
    h2 = base_fbm(width, height, scale=3.0 * scale, octaves=4, seed=seed)
    h = mask_blend(h2, h, 0.3)
    # 11. Light thermal erosion
    h = thermal_erosion(h, iterations=3)
    # 12. Clamp
    h = clamp(h)
    # 13. Final smooth
    h = gaussian_blur(h, sigma=2.0)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 6. DUNES
# =============================================================================
def terrain_dunes(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Base sine wave field for primary dune orientation
    primary = sine_wave_2d(width, height, frequency_x=3.0 * scale, frequency_y=0.5,
                           phase=0.0, angle=0.3)
    h = normalize(primary)
    # 2. Secondary perpendicular dunes
    secondary = sine_wave_2d(width, height, frequency_x=1.5, frequency_y=2.0 * scale,
                              phase=1.2, angle=-0.3)
    h = add_blend(h, normalize(secondary), 0.35)
    # 3. Low-freq fBm for dune height variation
    height_var = base_fbm(width, height, scale=2.5, octaves=4, seed=seed)
    h = multiply_blend(h, 0.5 + height_var * 0.5)
    # 4. Asymmetric slope: sharp on leeward side
    h = power_curve(h, 1.4)
    # 5. Voronoi for inter-dune corridors
    vor = voronoi_noise_2d(width, height, num_points=30, seed=seed + 2)
    h = add_blend(h, vor * 0.15, 1.0)
    # 6. Domain warp for natural bending
    warp = base_perlin(width, height, scale=2.0, seed=seed + 3)
    h = add_blend(h, warp * 0.1, 1.0)
    # 7. Gaussian blur — dunes are smooth
    h = gaussian_blur(h, sigma=3.0)
    # 8. Emphasise sharp crest lines
    crests = clamp(h - 0.7) * 3.0
    crests = sharpen(clamp(crests), 0.8)
    h = add_blend(h, crests, 0.15)
    # 9. Fine ripple texture (high-freq sine)
    ripples = sine_wave_2d(width, height, frequency_x=20.0 * scale, frequency_y=10.0,
                            phase=0.0, angle=0.1)
    h = add_blend(h, normalize(ripples), 0.04)
    # 10. Low areas (interdune flats) smooth out
    flat_mask = 1.0 - soft_step(h, threshold=0.35, width=0.2)
    flat_smooth = gaussian_blur(h, sigma=8.0)
    h = mask_blend(h, flat_smooth, flat_mask * 0.7)
    # 11. Slight thermal erosion
    h = thermal_erosion(h, iterations=2)
    # 12. Clamp
    h = clamp(h)
    # 13. Final gaussian
    h = gaussian_blur(h, sigma=1.5)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 7. CLIFFS
# =============================================================================
def terrain_cliffs(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Gradient base: high on one side, low on other
    grad = gradient_slope_2d(width, height, angle=np.pi / 4, low=0.0, high=1.0)
    # 2. Apply sigmoid to create sharp cliff edge
    steep = 1.0 / (1.0 + np.exp(-20 * (grad - 0.5)))
    steep = steep.astype(np.float32)
    # 3. fBm to break up cliff edge horizontally
    warp = base_fbm(width, height, scale=4.0 * scale, octaves=5, seed=seed)
    steep = np.roll(steep, (warp * 20 - 10).astype(np.int32), axis=0)
    # 4. Plateau top texture
    plateau = base_fbm(width, height, scale=6.0, octaves=4, persistence=0.5, seed=seed + 1)
    top_mask = soft_step(steep, threshold=0.7, width=0.15)
    h = steep + plateau * top_mask * 0.12
    # 5. Cliff face texture (ridged)
    cliff_face = base_ridged(width, height, scale=8.0 * scale, octaves=5, seed=seed + 2)
    face_mask = soft_step(steep, threshold=0.3, width=0.4)
    face_mask = face_mask * (1.0 - top_mask)
    h = add_blend(h, cliff_face * face_mask, 0.2)
    # 6. Terrace strata on cliff
    h_terraced = hard_terrace(h, levels=8)
    h = mask_blend(h, h_terraced, face_mask * 0.6)
    # 7. Talus slope at base
    talus_noise = base_fbm(width, height, scale=5.0, octaves=3, seed=seed + 4)
    talus_mask = 1.0 - soft_step(steep, threshold=0.25, width=0.2)
    h = add_blend(h, talus_noise * talus_mask, 0.1)
    # 8. Horizontal crack lines (sine waves)
    cracks = np.abs(np.sin(np.linspace(0, np.pi * 8, height)[:, np.newaxis] * scale))
    cracks = cracks.astype(np.float32)
    h = add_blend(h, cracks * face_mask * 0.05, 1.0)
    # 9. Overhang simulation with domain warp
    over_warp = base_perlin(width, height, scale=6.0, seed=seed + 6)
    h = add_blend(h, over_warp * face_mask * 0.08, 1.0)
    # 10. Smooth talus
    talus_h = gaussian_blur(h * talus_mask, sigma=3.0)
    h = mask_blend(h, talus_h / (talus_mask + 1e-6), talus_mask * 0.4)
    # 11. Thermal erosion
    h = thermal_erosion(h, iterations=5, talus=0.06)
    # 12. Clamp
    h = clamp(h)
    # 13. Sharpen cliff edge
    h = sharpen(h, 0.5)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 8. PLATEAU
# =============================================================================
def terrain_plateau(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Flat high base
    h = np.full((height, width), 0.8, dtype=np.float32)
    # 2. Radial mask: plateau shape (flat top, steep sides)
    radial = radial_distance_2d(width, height, cx=0.5, cy=0.5, power=2.0, invert=True)
    radial = soft_step(radial, threshold=0.5, width=0.3)
    h = h * radial + (1 - radial) * 0.1
    # 3. fBm on top surface
    top_noise = base_fbm(width, height, scale=5.0 * scale, octaves=5, seed=seed)
    top_mask = soft_step(radial, threshold=0.7, width=0.15)
    h = add_blend(h, top_noise * top_mask * 0.1, 1.0)
    # 4. Erosion channels down the sides
    channels = base_ridged(width, height, scale=6.0 * scale, octaves=4, seed=seed + 1)
    side_mask = radial * (1.0 - top_mask)
    h = add_blend(h, channels * side_mask, 0.15)
    # 5. Strata on cliff sides
    strata = hard_terrace(h, levels=10)
    h = mask_blend(h, strata, side_mask * 0.7)
    # 6. Domain warp for irregular outline
    warp = base_perlin(width, height, scale=2.0, seed=seed + 3)
    h = add_blend(h, warp * 0.04, 1.0)
    # 7. Voronoi texture on top
    vor = voronoi_noise_2d(width, height, num_points=60, seed=seed + 4, invert=True)
    h = add_blend(h, vor * top_mask * 0.06, 1.0)
    # 8. Low plain base texture
    plain = base_fbm(width, height, scale=4.0, octaves=4, seed=seed + 5)
    low_mask = 1.0 - radial
    h = add_blend(h, plain * low_mask * 0.1, 1.0)
    # 9. Thermal erosion
    h = thermal_erosion(h, iterations=6, talus=0.05)
    # 10. Hydraulic erosion approximation
    h = hydraulic_erosion_fast(h, iterations=3)
    # 11. Smooth top
    top_blurred = gaussian_blur(h, sigma=2.0)
    h = mask_blend(h, top_blurred, top_mask * 0.5)
    # 12. Clamp
    h = clamp(h)
    # 13. Sharpen
    h = sharpen(h, 0.4)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 9. RIDGED MOUNTAINS
# =============================================================================
def terrain_ridged_mountains(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Primary ridged noise — sharp peaks
    h = base_ridged(width, height, scale=5.0 * scale, octaves=7, seed=seed, sharpness=1.5)
    # 2. Second ridged layer at angle
    ridge2 = ridged_noise_2d(width, height, octaves=5, scale=3.0 * scale, seed=seed + 1, sharpness=1.2)
    # 3. Blend with offset
    h = screen_blend(h, ridge2 * 0.6)
    # 4. fBm base for substrate variation
    fbm_base = base_fbm(width, height, scale=4.0, octaves=4, seed=seed + 2)
    h = multiply_blend(h, 0.6 + fbm_base * 0.4)
    # 5. Power curve to sharpen ridges further
    h = power_curve(h, 1.3)
    # 6. Domain warp for natural serpentine quality
    warp_x = base_fbm(width, height, scale=2.0, octaves=3, seed=seed + 3)
    warp_y = base_fbm(width, height, scale=2.0, octaves=3, seed=seed + 4)
    h = apply_domain_warp(h, warp_x, warp_y, 0.12)
    # 7. Valley erosion (smooth low areas)
    valley_mask = 1.0 - soft_step(h, threshold=0.4, width=0.2)
    valley_smooth = gaussian_blur(h, sigma=6.0)
    h = mask_blend(h, valley_smooth, valley_mask * 0.5)
    # 8. Snow cap effect (flatten highest points)
    snow_mask = soft_step(h, threshold=0.88, width=0.05)
    snow_flat = gaussian_blur(h, sigma=4.0)
    h = mask_blend(h, snow_flat, snow_mask * 0.6)
    # 9. Thermal erosion
    h = thermal_erosion(h, iterations=6)
    # 10. Extra ridge detail
    ridge_detail = base_ridged(width, height, scale=12.0, octaves=3, seed=seed + 8)
    high_mask = soft_step(h, threshold=0.6, width=0.2)
    h = add_blend(h, ridge_detail * high_mask, 0.08)
    # 11. Slope-dependent roughness
    slope = slope_map(h)
    fine_noise = base_perlin(width, height, scale=18.0, seed=seed + 9)
    h = add_blend(h, fine_noise * slope, 0.06)
    # 12. Smooth
    h = gaussian_blur(h, sigma=0.8)
    # 13. Sharpen ridges
    h = sharpen(h, 0.7)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 10. RIVER VALLEY
# =============================================================================
def terrain_river_valley(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Mountain flanks on sides
    h = base_fbm(width, height, scale=4.0 * scale, octaves=6, seed=seed)
    h = power_curve(h, 1.5)
    # 2. Gradient valley (low in center)
    xs = np.linspace(-1, 1, width, endpoint=False)
    ys = np.linspace(0, 1, height, endpoint=False)
    xg, yg = np.meshgrid(xs, ys)
    valley_profile = xg ** 2  # parabola — high on sides, low in center
    valley_profile = normalize(valley_profile.astype(np.float32))
    # 3. Apply valley shape
    h = h * 0.6 + valley_profile * 0.4
    # 4. Meander river channel with sine + noise
    river_x = np.sin(np.linspace(0, np.pi * 3 * scale, height) + seed * 0.01)
    river_x = (river_x * 0.25 + 0.5) * width
    # 5. Carve river as narrow gaussian channel
    xx = np.arange(width, dtype=np.float32)
    river_map = np.zeros((height, width), dtype=np.float32)
    for row in range(height):
        dist = np.abs(xx - river_x[row])
        river_map[row] = np.exp(-(dist**2) / (2 * (width * 0.03 * scale) ** 2))
    # 6. Depress river channel
    h = h - river_map * 0.5
    h = clamp(h)
    # 7. Floodplain — smooth near river
    flood_plain = gaussian_blur(river_map, sigma=20.0)
    flood_smooth = gaussian_blur(h, sigma=10.0)
    h = mask_blend(h, flood_smooth, flood_plain * 0.7)
    # 8. Alluvial deposits (slight height)
    alluvial = base_fbm(width, height, scale=6.0, octaves=3, seed=seed + 2)
    h = add_blend(h, alluvial * flood_plain * 0.05, 1.0)
    # 9. Mountain texture on high ground
    ridge = base_ridged(width, height, scale=7.0, octaves=4, seed=seed + 3)
    high_mask = soft_step(valley_profile, threshold=0.6, width=0.2)
    h = add_blend(h, ridge * high_mask, 0.12)
    # 10. Thermal erosion
    h = thermal_erosion(h, iterations=8)
    # 11. Hydraulic erosion
    h = hydraulic_erosion_fast(h, iterations=4)
    # 12. Re-smooth river
    h_smooth = gaussian_blur(h, sigma=2.0)
    h = mask_blend(h, h_smooth, river_map * 0.8)
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 11. BASIN
# =============================================================================
def terrain_basin(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Radial base — high around edge, low in center (bowl)
    radial = radial_distance_2d(width, height, cx=0.5, cy=0.5, power=1.5)
    h = radial * 0.8 + 0.1
    # 2. fBm rim variation
    rim_noise = base_fbm(width, height, scale=5.0 * scale, octaves=5, seed=seed)
    edge_mask = soft_step(radial, threshold=0.7, width=0.2)
    h = add_blend(h, rim_noise * edge_mask, 0.2)
    # 3. Floor deposit texture
    floor_noise = base_fbm(width, height, scale=8.0, octaves=4, seed=seed + 1)
    floor_mask = 1.0 - soft_step(radial, threshold=0.35, width=0.2)
    h = add_blend(h, floor_noise * floor_mask * 0.08, 1.0)
    # 4. Lake bed if deep (smooth flat)
    lake_mask = 1.0 - soft_step(radial, threshold=0.2, width=0.1)
    lake_flat = gaussian_blur(h, sigma=8.0)
    h = mask_blend(h, lake_flat, lake_mask * 0.8)
    # 5. Sediment rings (terracing)
    h_ring = terrace(h, levels=8, blend=0.5)
    h = mask_blend(h, h_ring, floor_mask * 0.4)
    # 6. Stream channels flowing inward
    stream = base_ridged(width, height, scale=4.0 * scale, octaves=4, seed=seed + 2)
    slope_mask = soft_step(radial, threshold=0.4, width=0.3)
    h = add_blend(h, stream * slope_mask, 0.07)
    # 7. Domain warp
    warp = base_domain_warp(width, height, scale=3.0, warp_strength=0.3, seed=seed + 3)
    h = add_blend(h, warp * 0.05, 1.0)
    # 8. Rim ridges
    ridge = base_ridged(width, height, scale=6.0, octaves=5, seed=seed + 4)
    h = add_blend(h, ridge * edge_mask, 0.15)
    # 9. Thermal erosion
    h = thermal_erosion(h, iterations=6)
    # 10. Hydraulic erosion
    h = hydraulic_erosion_fast(h, iterations=3)
    # 11. Smooth basin floor
    h_floor_smooth = gaussian_blur(h, sigma=4.0)
    h = mask_blend(h, h_floor_smooth, floor_mask * 0.6)
    # 12. Fine detail
    fine = base_perlin(width, height, scale=14.0, seed=seed + 7)
    h = add_blend(h, fine, 0.05)
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 12. ROCKY TERRAIN
# =============================================================================
def terrain_rocky(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Voronoi base — rock cell structure
    vor = voronoi_noise_2d(width, height, num_points=60, seed=seed, invert=True)
    h = vor
    # 2. Second voronoi at different scale — nested rocks
    vor2 = voronoi_noise_2d(width, height, num_points=120, seed=seed + 1, invert=True)
    h = screen_blend(h, vor2 * 0.6)
    # 3. fBm overlay — broad height variation
    fbm = base_fbm(width, height, scale=5.0 * scale, octaves=5, seed=seed + 2)
    h = multiply_blend(h, 0.4 + fbm * 0.6)
    # 4. Power curve — sharpen rock faces
    h = power_curve(h, 2.0)
    # 5. Ridged noise for crack lines
    cracks = base_ridged(width, height, scale=10.0 * scale, octaves=4, seed=seed + 3)
    h = add_blend(h, cracks * 0.3, 1.0)
    # 6. Thermal erosion — rocks break apart naturally
    h = thermal_erosion(h, iterations=10, talus=0.04)
    # 7. Slope-based roughness
    slope = slope_map(h)
    micro = base_fbm(width, height, scale=20.0, octaves=3, seed=seed + 5)
    h = add_blend(h, micro * slope, 0.1)
    # 8. Domain warp for fractured look
    warp = base_domain_warp(width, height, scale=6.0, warp_strength=0.3, seed=seed + 6)
    h = add_blend(h, warp * 0.15, 1.0)
    # 9. Clamp
    h = clamp(h)
    # 10. Sharpen rock edges
    h = laplacian_sharpen(h, 0.3)
    # 11. Another voronoi for boulder texture
    boulders = voronoi_noise_2d(width, height, num_points=200, seed=seed + 8, metric="chebyshev", invert=True)
    h = add_blend(h, boulders * 0.07, 1.0)
    # 12. Slight blur for cohesion
    h = gaussian_blur(h, sigma=0.6)
    # 13. Sharpen again
    h = sharpen(h, 0.5)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 13. WARPED TERRAIN
# =============================================================================
def terrain_warped(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Base fBm
    h = base_fbm(width, height, scale=4.0 * scale, octaves=5, seed=seed)
    # 2. First warp pass (q warp)
    qx = base_fbm(width, height, scale=3.0, octaves=4, seed=seed + 100)
    qy = base_fbm(width, height, scale=3.0, octaves=4, seed=seed + 200)
    h = apply_domain_warp(h, qx, qy, strength=0.5)
    # 3. Second warp pass (r warp — warp of warp)
    rx = base_fbm(width, height, scale=3.0, octaves=4, seed=seed + 300)
    ry = base_fbm(width, height, scale=3.0, octaves=4, seed=seed + 400)
    h = apply_domain_warp(h, rx, ry, strength=0.5)
    # 4. Third deeper warp
    h2 = domain_warp_noise_2d(width, height, warp_strength=1.5 * scale, scale=3.0, seed=seed + 500)
    h2 = normalize(h2)
    h = mask_blend(h, h2, 0.4)
    # 5. Ridged on top
    ridge = base_ridged(width, height, scale=5.0 * scale, octaves=4, seed=seed + 5)
    h = add_blend(h, ridge, 0.2)
    # 6. Power curve
    h = power_curve(h, 1.5)
    # 7. Voronoi overlay for cell-like distortions
    vor = voronoi_noise_2d(width, height, num_points=40, seed=seed + 6, metric="manhattan")
    h = add_blend(h, vor * 0.12, 1.0)
    # 8. Sine pattern blended
    sine_field = base_sine(width, height, freq_x=4.0 * scale, freq_y=4.0, angle=0.5, seed=seed)
    h = add_blend(h, sine_field, 0.08)
    # 9. Radial distort
    h = radial_distort(h, strength=0.1 * scale)
    # 10. Thermal erosion
    h = thermal_erosion(h, iterations=4)
    # 11. Slight smooth
    h = gaussian_blur(h, sigma=1.0)
    # 12. Sharpen
    h = sharpen(h, 0.5)
    # 13. Fine noise
    micro = base_perlin(width, height, scale=16.0, seed=seed + 9)
    h = add_blend(h, micro, 0.05)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 14. LAYERED STRATA
# =============================================================================
def terrain_layered_strata(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Base fBm for overall shape
    h = base_fbm(width, height, scale=4.0 * scale, octaves=5, seed=seed)
    # 2. Hard terrace — many layers
    h = hard_terrace(h, levels=16)
    # 3. Perlin warp on strata edges
    edge_warp = base_perlin(width, height, scale=5.0, seed=seed + 1)
    h = add_blend(h, edge_warp * 0.06, 1.0)
    # 4. Smooth slightly to anti-alias steps
    h = gaussian_blur(h, sigma=1.0)
    # 5. Second hard terrace pass for sub-layers
    h_sub = hard_terrace(h, levels=32)
    h = mask_blend(h, h_sub, 0.3)
    # 6. Tilting gradient — geology tilt
    tilt = gradient_slope_2d(width, height, angle=0.4)
    h = add_blend(h, tilt, 0.08)
    # 7. Cross-cutting faults (sharp gradient breaks)
    fault = base_perlin(width, height, scale=2.0, seed=seed + 3)
    fault = soft_step(fault, threshold=0.5, width=0.02)
    h = add_blend(h, fault * 0.1, 1.0)
    # 8. Ridged noise for folded strata
    ridge = base_ridged(width, height, scale=6.0 * scale, octaves=4, seed=seed + 4)
    h = add_blend(h, ridge, 0.1)
    # 9. Domain warp — fold geometry
    warp = base_domain_warp(width, height, scale=3.0, warp_strength=0.4, seed=seed + 5)
    h = add_blend(h, warp * 0.15, 1.0)
    # 10. Erosion along strata
    h = thermal_erosion(h, iterations=5)
    # 11. Hydraulic erosion
    h = hydraulic_erosion_fast(h, iterations=3)
    # 12. Strata edge sharpening
    h = laplacian_sharpen(h, 0.2)
    # 13. Fine detail noise
    fine = base_fbm(width, height, scale=12.0, octaves=3, seed=seed + 8)
    h = add_blend(h, fine, 0.06)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 15. TERRACED FIELDS
# =============================================================================
def terrain_terraced_fields(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Hillside gradient base
    h = gradient_slope_2d(width, height, angle=0.3, low=0.0, high=1.0)
    # 2. fBm variation to break regularity
    fbm = base_fbm(width, height, scale=3.0 * scale, octaves=4, seed=seed)
    h = add_blend(h, fbm, 0.2)
    # 3. Smooth terrace levels
    h = terrace(h, levels=10, blend=0.5)
    # 4. More smoothing
    h = gaussian_blur(h, sigma=2.0)
    # 5. Repeat terrace for sharp edges
    h = terrace(h, levels=10, blend=0.2)
    # 6. Domain warp — irregular terrace outlines
    warp_x = base_fbm(width, height, scale=2.0, octaves=3, seed=seed + 1)
    warp_y = base_fbm(width, height, scale=2.0, octaves=3, seed=seed + 2)
    h = apply_domain_warp(h, warp_x, warp_y, strength=0.08)
    # 7. Smooth terrace tops
    top_flat = gaussian_blur(h, sigma=4.0)
    # Mask: near-flat regions
    slope_mag = slope_map(h)
    flat_mask = 1.0 - soft_step(slope_mag, threshold=0.1, width=0.1)
    h = mask_blend(h, top_flat, flat_mask * 0.5)
    # 8. Wall roughness
    wall_mask = soft_step(slope_mag, threshold=0.1, width=0.1)
    fine = base_perlin(width, height, scale=12.0, seed=seed + 3)
    h = add_blend(h, fine * wall_mask, 0.08)
    # 9. Voronoi for paddy variations
    vor = voronoi_noise_2d(width, height, num_points=30, seed=seed + 4, invert=True)
    h = add_blend(h, vor * flat_mask * 0.04, 1.0)
    # 10. Irrigation channels (slight depressions on terrace edges)
    h = h - slope_map(h) * 0.03
    # 11. Thermal erosion
    h = thermal_erosion(h, iterations=4)
    # 12. Slight blur for organic feel
    h = gaussian_blur(h, sigma=1.0)
    # 13. Normalize after erosion
    h = normalize(h)
    # 14. Ramp fine-tune
    h = clamp(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 16. ISLAND
# =============================================================================
def terrain_island(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Radial base: land in center (invert radial)
    radial = radial_distance_2d(width, height, cx=0.5, cy=0.5, power=1.5, invert=True)
    # 2. fBm modulation for irregular coastline
    coast_noise = base_fbm(width, height, scale=4.0 * scale, octaves=5, seed=seed)
    h = radial + coast_noise * 0.3
    h = clamp(h)
    # 3. Soft threshold: ocean vs land
    land_mask = soft_step(h, threshold=0.45, width=0.1)
    h = h * land_mask
    # 4. Mountain spine
    ridge = base_ridged(width, height, scale=5.0 * scale, octaves=6, seed=seed + 1)
    center_mask = radial_distance_2d(width, height, cx=0.5, cy=0.5, power=1.0, invert=True)
    center_mask = soft_step(center_mask, threshold=0.6, width=0.2)
    h = add_blend(h, ridge * center_mask, 0.4)
    # 5. Beach flats near coast
    beach_mask = soft_step(h, threshold=0.48, width=0.06) * (1.0 - soft_step(h, threshold=0.55, width=0.04))
    beach_flat = gaussian_blur(h, sigma=8.0)
    h = mask_blend(h, beach_flat, beach_mask * 0.8)
    # 6. Coral/rock around coast (Voronoi)
    vor = voronoi_noise_2d(width, height, num_points=50, seed=seed + 2, invert=True)
    coast_rocks = beach_mask * vor
    h = add_blend(h, coast_rocks, 0.05)
    # 7. Forest hills (smooth fBm mid elevation)
    mid_mask = soft_step(h, threshold=0.55, width=0.1) * (1.0 - soft_step(h, threshold=0.75, width=0.1))
    hill_noise = base_fbm(width, height, scale=7.0, octaves=4, seed=seed + 3)
    h = add_blend(h, hill_noise * mid_mask, 0.12)
    # 8. Thermal erosion
    h = thermal_erosion(h, iterations=6)
    # 9. Ocean floor (negative areas stay 0)
    h = clamp(h)
    # 10. Hydraulic erosion
    h = hydraulic_erosion_fast(h, iterations=3)
    # 11. Fine volcanic texture
    fine = base_perlin(width, height, scale=15.0, seed=seed + 6)
    h = add_blend(h, fine * land_mask, 0.05)
    # 12. Smooth ocean boundary
    ocean_smooth = gaussian_blur(h * (1 - land_mask), sigma=4.0)
    h = h + ocean_smooth * 0.05
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 17. COASTLINE
# =============================================================================
def terrain_coastline(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Gradient: ocean on left, land on right
    grad = gradient_slope_2d(width, height, angle=0.0, low=0.0, high=1.0)
    # 2. fBm warp of coast boundary
    coast_warp = base_fbm(width, height, scale=3.0 * scale, octaves=5, seed=seed)
    h = grad + coast_warp * 0.3
    # 3. Apply soft threshold: ocean floor vs. land
    ocean_mask = 1.0 - soft_step(h, threshold=0.5, width=0.15)
    land_mask = soft_step(h, threshold=0.5, width=0.15)
    # 4. Ocean floor features (sub-sea ridges)
    ocean_ridge = base_fbm(width, height, scale=6.0, octaves=4, seed=seed + 1)
    h_ocean = ocean_mask * (h * 0.3 + ocean_ridge * 0.1)
    # 5. Beach shelf
    beach_mask = soft_step(h, threshold=0.48, width=0.08) * land_mask
    beach_flat = gaussian_blur(h, sigma=10.0)
    h_land = mask_blend(h, beach_flat, beach_mask * 0.9)
    # 6. Inland hills
    inland_fbm = base_fbm(width, height, scale=5.0 * scale, octaves=6, seed=seed + 2)
    inland_ridge = base_ridged(width, height, scale=4.0, octaves=4, seed=seed + 3)
    inland_mask = soft_step(h, threshold=0.6, width=0.2)
    h_land = add_blend(h_land, inland_fbm * inland_mask, 0.25)
    h_land = add_blend(h_land, inland_ridge * inland_mask, 0.1)
    # 7. Combine ocean and land
    h = h_ocean + h_land * land_mask
    # 8. Coastal cliffs (sharp edge variations)
    cliff_noise = base_ridged(width, height, scale=8.0 * scale, octaves=3, seed=seed + 5)
    coast_edge = soft_step(h, threshold=0.52, width=0.05) * (1.0 - soft_step(h, threshold=0.6, width=0.04))
    h = add_blend(h, cliff_noise * coast_edge, 0.15)
    # 9. Wave-eroded bays (Voronoi depressions at coast)
    bays = voronoi_noise_2d(width, height, num_points=15, seed=seed + 6)
    h = add_blend(h, bays * coast_edge * (-0.1), 1.0)
    # 10. Thermal erosion
    h = thermal_erosion(h, iterations=5)
    # 11. Hydraulic erosion
    h = hydraulic_erosion_fast(h, iterations=3)
    # 12. River deltas at coast
    delta_noise = base_fbm(width, height, scale=9.0, octaves=3, seed=seed + 7)
    h = add_blend(h, delta_noise * beach_mask, 0.04)
    # 13. Smooth ocean
    h_smooth = gaussian_blur(h, sigma=3.0)
    h = mask_blend(h, h_smooth, ocean_mask * 0.7)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 18. EROSION STYLE
# =============================================================================
def terrain_erosion_style(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Initial high fBm terrain
    h = base_fbm(width, height, scale=5.0 * scale, octaves=7, persistence=0.6, seed=seed)
    h = power_curve(h, 1.5)
    # 2. Multiple thermal erosion passes
    h = thermal_erosion(h, iterations=20, talus=0.03)
    # 3. Hydraulic erosion passes
    h = hydraulic_erosion_fast(h, iterations=10, rain=0.02)
    # 4. Slope map for erosion mask
    slope = slope_map(h)
    # 5. More erosion on steep slopes
    steep_mask = soft_step(slope, threshold=0.3, width=0.15)
    h2 = thermal_erosion(h, iterations=10, talus=0.02)
    h = mask_blend(h, h2, steep_mask * 0.6)
    # 6. Alluvial fan deposition at base of slopes
    low_mask = 1.0 - soft_step(h, threshold=0.3, width=0.15)
    deposit = gaussian_blur(slope * steep_mask, sigma=8.0)
    h = add_blend(h, deposit * low_mask, 0.08)
    # 7. Fine drainage patterns
    drain = base_ridged(width, height, scale=10.0 * scale, octaves=4, seed=seed + 2, sharpness=2.0)
    h = add_blend(h, drain * slope, 0.06)
    # 8. Smooth valleys
    valley_mask = low_mask
    valley_smooth = gaussian_blur(h, sigma=5.0)
    h = mask_blend(h, valley_smooth, valley_mask * 0.5)
    # 9. Hanging valleys on upper slopes
    mid_mask = soft_step(h, threshold=0.5, width=0.2) * (1.0 - soft_step(h, threshold=0.7, width=0.1))
    h = add_blend(h, gaussian_blur(h, sigma=2.0) * mid_mask, 0.3)
    # 10. Micro surface texture
    micro = base_perlin(width, height, scale=20.0, seed=seed + 5)
    h = add_blend(h, micro, 0.04)
    # 11. Final thermal erosion
    h = thermal_erosion(h, iterations=5)
    # 12. Sharpen
    h = sharpen(h, 0.3)
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 19. NOISE PLAINS
# =============================================================================
def terrain_noise_plains(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Low-amp fBm — flat rolling plains
    h = base_fbm(width, height, scale=6.0 * scale, octaves=5, persistence=0.45, seed=seed)
    # 2. Compress height range (flatten)
    h = remap_fn(h, 0.0, 1.0, 0.3, 0.7)
    # 3. Low frequency undulation
    undulation = base_fbm(width, height, scale=2.0, octaves=3, seed=seed + 1)
    h = add_blend(h, undulation, 0.15)
    # 4. Value noise for grass variation
    grass = value_noise_2d(width, height, scale=8.0 * scale, seed=seed + 2)
    h = add_blend(h, grass * 0.08, 1.0)
    # 5. Voronoi for scattered mounds
    vor = voronoi_noise_2d(width, height, num_points=20, seed=seed + 3, invert=True)
    h = add_blend(h, vor * 0.12, 1.0)
    # 6. Smooth heavily
    h = gaussian_blur(h, sigma=5.0)
    # 7. Add fine perlin noise back
    fine = base_perlin(width, height, scale=15.0, seed=seed + 4)
    h = add_blend(h, fine, 0.06)
    # 8. Sine gently undulating across landscape
    wave = sine_wave_2d(width, height, frequency_x=1.5 * scale, frequency_y=1.0, angle=0.3)
    h = add_blend(h, normalize(wave) * 0.06, 1.0)
    # 9. Slight domain warp for organic feel
    warp = base_domain_warp(width, height, scale=4.0, warp_strength=0.15, seed=seed + 6)
    h = add_blend(h, warp * 0.08, 1.0)
    # 10. Light thermal erosion
    h = thermal_erosion(h, iterations=2, talus=0.02)
    # 11. Re-smooth
    h = gaussian_blur(h, sigma=2.0)
    # 12. Depression ponds (inverse gaussian at random spots)
    rng = np.random.default_rng(seed)
    for _ in range(3):
        cx = rng.uniform(0.2, 0.8)
        cy = rng.uniform(0.2, 0.8)
        pond = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=0.06, sigma_y=0.06) * 0.08
        h -= pond
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


def remap_fn(arr, src_lo, src_hi, dst_lo, dst_hi):
    t = np.clip((arr - src_lo) / (src_hi - src_lo + 1e-9), 0, 1)
    return (dst_lo + t * (dst_hi - dst_lo)).astype(np.float32)


# =============================================================================
# 20. FRACTURED TERRAIN
# =============================================================================
def terrain_fractured(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Base fBm
    h = base_fbm(width, height, scale=4.0 * scale, octaves=6, seed=seed)
    # 2. Apply many hard faults
    rng = np.random.default_rng(seed)
    fault_map = np.zeros((height, width), dtype=np.float32)
    for i in range(8):
        angle = rng.uniform(0, np.pi)
        offset = rng.uniform(0.3, 0.7)
        grad = gradient_slope_2d(width, height, angle=angle)
        fault_line = soft_step(grad, threshold=offset, width=0.01)
        fault_dir = rng.choice([-1, 1]) * rng.uniform(0.05, 0.15)
        fault_map += fault_line * fault_dir
    h = add_blend(h, fault_map, 1.0)
    h = clamp(h)
    # 3. Ridged noise for fracture texture
    ridge = base_ridged(width, height, scale=8.0 * scale, octaves=5, seed=seed + 1)
    h = add_blend(h, ridge, 0.2)
    # 4. Voronoi polygon blocks
    vor = voronoi_noise_2d(width, height, num_points=30, seed=seed + 2, metric="manhattan")
    h = multiply_blend(h, 0.7 + vor * 0.3)
    # 5. Sharp edges
    h = laplacian_sharpen(h, 0.4)
    # 6. Power curve
    h = power_curve(h, 1.4)
    # 7. Domain warp
    h2 = base_domain_warp(width, height, scale=5.0 * scale, warp_strength=0.4, seed=seed + 3)
    h = add_blend(h, h2 * 0.2, 1.0)
    # 8. Thermal erosion
    h = thermal_erosion(h, iterations=6)
    # 9. Hydraulic erosion
    h = hydraulic_erosion_fast(h, iterations=3)
    # 10. Fine fBm
    fine = base_fbm(width, height, scale=14.0, octaves=3, seed=seed + 6)
    h = add_blend(h, fine, 0.06)
    # 11. Slope-based shading (visual)
    slope = slope_map(h)
    h = multiply_blend(h, 0.9 + slope * 0.1)
    # 12. Clamp
    h = clamp(h)
    # 13. Sharpen
    h = sharpen(h, 0.5)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 21. MESA
# =============================================================================
def terrain_mesa(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Flat top raised mesa
    h = base_fbm(width, height, scale=3.0 * scale, octaves=4, seed=seed)
    h = power_curve(h, 0.6)  # compress dynamics
    # 2. Radial mask — isolate multiple mesa blocks
    vor = voronoi_noise_2d(width, height, num_points=5, seed=seed + 1, invert=True)
    vor_mask = soft_step(vor, threshold=0.6, width=0.1)
    h = multiply_blend(h, vor_mask * 0.7 + 0.3)
    # 3. Hard terrace for flat tops
    h = hard_terrace(h, levels=4)
    # 4. Add strata on sides
    strata = hard_terrace(h, levels=20)
    side_mask = slope_map(h)
    h = mask_blend(h, strata, side_mask * 0.7)
    # 5. fBm on plateau
    top_noise = base_fbm(width, height, scale=8.0, octaves=4, seed=seed + 2)
    top_mask = soft_step(h, threshold=0.55, width=0.08)
    h = add_blend(h, top_noise * top_mask * 0.07, 1.0)
    # 6. Wind erosion (gentle domain warp)
    warp = base_perlin(width, height, scale=4.0, seed=seed + 3)
    h = add_blend(h, warp * side_mask * 0.06, 1.0)
    # 7. Low plain
    plain = base_fbm(width, height, scale=5.0, octaves=3, seed=seed + 4)
    low_mask = 1.0 - soft_step(h, threshold=0.35, width=0.15)
    h = add_blend(h, plain * low_mask * 0.08, 1.0)
    # 8. Thermal erosion
    h = thermal_erosion(h, iterations=8, talus=0.05)
    # 9. Hydraulic channels
    h = hydraulic_erosion_fast(h, iterations=3)
    # 10. Micro detail
    micro = base_perlin(width, height, scale=18.0, seed=seed + 7)
    h = add_blend(h, micro, 0.04)
    # 11. Smooth top
    top_smooth = gaussian_blur(h, sigma=2.0)
    h = mask_blend(h, top_smooth, top_mask * 0.5)
    # 12. Clamp
    h = clamp(h)
    # 13. Sharpen edges
    h = laplacian_sharpen(h, 0.25)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 22. BADLANDS
# =============================================================================
def terrain_badlands(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Highly textured fBm base
    h = base_fbm(width, height, scale=6.0 * scale, octaves=7, persistence=0.65, seed=seed)
    # 2. Power curve to emphasize details
    h = power_curve(h, 1.8)
    # 3. Many terracing levels
    h = terrace(h, levels=20, blend=0.2)
    # 4. Ridged erosion channels
    ridge = base_ridged(width, height, scale=12.0 * scale, octaves=5, seed=seed + 1, sharpness=2.0)
    h = add_blend(h, ridge, 0.2)
    # 5. Multiple thermal erosion passes
    h = thermal_erosion(h, iterations=15, talus=0.02)
    # 6. Hydraulic erosion
    h = hydraulic_erosion_fast(h, iterations=5)
    # 7. Slope-driven detail
    slope = slope_map(h)
    micro = base_fbm(width, height, scale=20.0, octaves=3, seed=seed + 3)
    h = add_blend(h, micro * slope, 0.1)
    # 8. Voronoi for hoodoos (rock pillars)
    vor = voronoi_noise_2d(width, height, num_points=100, seed=seed + 4, invert=True)
    high_mask = soft_step(h, threshold=0.65, width=0.1)
    h = add_blend(h, vor * high_mask * 0.12, 1.0)
    # 9. Domain warp
    h2 = base_domain_warp(width, height, scale=7.0, warp_strength=0.3, seed=seed + 5)
    h = add_blend(h, h2 * 0.1, 1.0)
    # 10. More thermal erosion
    h = thermal_erosion(h, iterations=8)
    # 11. Sharpen
    h = laplacian_sharpen(h, 0.3)
    # 12. Fine gully texture
    gully = base_ridged(width, height, scale=30.0, octaves=3, seed=seed + 7, sharpness=3.0)
    h = add_blend(h, gully * slope * 0.05, 1.0)
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 23. TUNDRA
# =============================================================================
def terrain_tundra(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Very flat base
    h = base_fbm(width, height, scale=3.0 * scale, octaves=4, persistence=0.4, seed=seed)
    h = remap_fn(h, 0.0, 1.0, 0.3, 0.6)
    # 2. Permafrost polygon network (Voronoi)
    vor = voronoi_noise_2d(width, height, num_points=40, seed=seed + 1)
    h = add_blend(h, vor * 0.08, 1.0)
    # 3. Polygon center depressions
    vor_inv = 1.0 - vor
    center_depress = gaussian_blur(vor_inv, sigma=5.0)
    h = h - center_depress * 0.04
    # 4. Ice wedge cracks
    crack_pattern = voronoi_noise_2d(width, height, num_points=40, seed=seed + 1, metric="chebyshev")
    cracks = 1.0 - soft_step(crack_pattern, threshold=0.85, width=0.08)
    h = h - cracks * 0.03
    # 5. Slight slope variations
    slope_noise = base_fbm(width, height, scale=2.0, octaves=3, seed=seed + 2)
    h = add_blend(h, slope_noise * 0.06, 1.0)
    # 6. Thaw lakes (smooth depressions)
    rng = np.random.default_rng(seed)
    for _ in range(5):
        cx, cy = rng.uniform(0.1, 0.9, size=2)
        sx, sy = rng.uniform(0.04, 0.1, size=2)
        lake = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=sx, sigma_y=sy) * 0.1
        h = h - lake
    h = clamp(h)
    # 7. Pingos (ice mounds)
    for _ in range(4):
        cx, cy = rng.uniform(0.15, 0.85, size=2)
        pingo = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=0.03, sigma_y=0.03) * 0.06
        h = add_blend(h, pingo, 1.0)
    # 8. Smooth
    h = gaussian_blur(h, sigma=2.0)
    # 9. Fine Perlin detail
    fine = base_perlin(width, height, scale=16.0, seed=seed + 5)
    h = add_blend(h, fine, 0.04)
    # 10. Gentle domain warp
    h = add_blend(h, base_domain_warp(width, height, scale=3.0, warp_strength=0.1, seed=seed + 6), 0.05)
    # 11. Light erosion
    h = thermal_erosion(h, iterations=3)
    # 12. Clamp
    h = clamp(h)
    # 13. Smooth
    h = gaussian_blur(h, sigma=1.5)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 24. DELTA
# =============================================================================
def terrain_delta(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Sea-level base (nearly flat, slightly below)
    h = np.full((height, width), 0.35, dtype=np.float32)
    # 2. River source gradient from top
    xs = np.linspace(0, 1, width, endpoint=False)
    ys = np.linspace(0, 1, height, endpoint=False)
    xg, yg = np.meshgrid(xs, ys)
    source_grad = 1.0 - yg.astype(np.float32)
    h = add_blend(h, source_grad * 0.2, 1.0)
    # 3. Branching channels (Voronoi-based)
    vor = voronoi_noise_2d(width, height, num_points=25, seed=seed, invert=False)
    channels = 1.0 - soft_step(vor, threshold=0.85, width=0.08)
    h = h - channels * 0.2 * (1.0 - yg.astype(np.float32) * 0.5)
    # 4. fBm mudflat texture
    mud = base_fbm(width, height, scale=6.0 * scale, octaves=4, seed=seed + 1)
    h = add_blend(h, mud * 0.08, 1.0)
    # 5. Levees along channels (slight ridges beside channels)
    levees = gaussian_blur(channels, sigma=4.0)
    h = add_blend(h, levees * 0.06, 1.0)
    # 6. Sea intrusion (lower at coast = south)
    sea = yg.astype(np.float32)
    coast_depress = soft_step(sea, threshold=0.7, width=0.2) * 0.15
    h = h - coast_depress
    h = clamp(h)
    # 7. Crevasse splays (lateral overflows)
    splays = base_perlin(width, height, scale=8.0, seed=seed + 3)
    h = add_blend(h, splays * channels * 0.05, 1.0)
    # 8. Mangrove bumps at coast (voronoi clusters)
    mangrove = voronoi_noise_2d(width, height, num_points=60, seed=seed + 4, invert=True)
    coast_mask = soft_step(sea, threshold=0.65, width=0.1)
    h = add_blend(h, mangrove * coast_mask * 0.04, 1.0)
    # 9. Hydraulic erosion
    h = hydraulic_erosion_fast(h, iterations=5)
    # 10. Smooth channels
    channel_smooth = gaussian_blur(h, sigma=3.0)
    h = mask_blend(h, channel_smooth, channels * 0.7)
    # 11. Fine silt detail
    silt = base_perlin(width, height, scale=18.0, seed=seed + 7)
    h = add_blend(h, silt, 0.03)
    # 12. Clamp
    h = clamp(h)
    # 13. Slight blur
    h = gaussian_blur(h, sigma=1.0)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 25. GLACIER
# =============================================================================
def terrain_glacier(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. High mountain base
    h = base_fbm(width, height, scale=4.0 * scale, octaves=6, seed=seed)
    h = power_curve(h, 2.0)
    # 2. U-shaped valley carving (glacial trough)
    xs = np.linspace(-1, 1, width, endpoint=False)
    ys = np.linspace(0, 1, height, endpoint=False)
    xg, yg = np.meshgrid(xs, ys)
    trough = np.clip(1 - xg**2 * 4.0 * scale, 0, 1).astype(np.float32)
    # 3. Carve valley into mountain
    h = h * (1 - trough * 0.5) + trough * 0.1
    # 4. Smooth glacial floor
    floor_smooth = gaussian_blur(h * trough, sigma=8.0)
    h = mask_blend(h, floor_smooth / (trough + 1e-6), trough * 0.6)
    # 5. Moraines (ridges of debris)
    moraine_x = np.abs(xg) - 0.45 * scale
    moraine = np.exp(-(moraine_x**2) / 0.005).astype(np.float32)
    moraine_noise = base_perlin(width, height, scale=10.0, seed=seed + 1)
    h = add_blend(h, moraine * (0.5 + moraine_noise * 0.3) * 0.12, 1.0)
    # 6. Crevasse pattern
    crevasse = base_ridged(width, height, scale=15.0 * scale, octaves=4, seed=seed + 2, sharpness=2.0)
    ice_mask = soft_step(h, threshold=0.7, width=0.15)
    h = add_blend(h, crevasse * ice_mask * 0.06, 1.0)
    # 7. Striation lines (flow lines)
    striae = sine_wave_2d(width, height, frequency_x=0.5, frequency_y=12.0 * scale, phase=0.0)
    h = add_blend(h, normalize(striae) * trough * 0.03, 1.0)
    # 8. Cirque at valley head (horseshoe bowl)
    head_mask = (yg < 0.2).astype(np.float32)
    cirque = radial_distance_2d(width, height, cx=0.5, cy=0.05, invert=True, power=0.8)
    h = add_blend(h, cirque * head_mask * 0.2, 1.0)
    # 9. Drumlins on floor
    drum = voronoi_noise_2d(width, height, num_points=15, seed=seed + 5, invert=True)
    h = add_blend(h, drum * trough * 0.04, 1.0)
    # 10. Thermal erosion on exposed rock
    h = thermal_erosion(h, iterations=5)
    # 11. Smooth ice
    h_smooth = gaussian_blur(h, sigma=3.0)
    h = mask_blend(h, h_smooth, ice_mask * 0.6)
    # 12. Fine surface texture
    micro = base_perlin(width, height, scale=20.0, seed=seed + 7)
    h = add_blend(h, micro, 0.04)
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 26. SWAMP / WETLAND
# =============================================================================
def terrain_swamp(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Very flat, low base
    h = np.full((height, width), 0.3, dtype=np.float32)
    # 2. Very low amplitude fBm
    fbm = base_fbm(width, height, scale=5.0 * scale, octaves=4, persistence=0.5, seed=seed)
    h = add_blend(h, fbm * 0.12, 1.0)
    # 3. Clumps of land (Voronoi high points)
    vor = voronoi_noise_2d(width, height, num_points=35, seed=seed + 1, invert=True)
    land_clumps = soft_step(vor, threshold=0.6, width=0.2)
    h = add_blend(h, land_clumps * 0.1, 1.0)
    # 4. Water channels (low Voronoi corridors)
    vor2 = voronoi_noise_2d(width, height, num_points=20, seed=seed + 2)
    water = 1.0 - soft_step(vor2, threshold=0.88, width=0.05)
    h = h - water * 0.12
    h = clamp(h)
    # 5. Smooth flat areas
    h = gaussian_blur(h, sigma=4.0)
    # 6. Peat mounds (small gaussians)
    rng = np.random.default_rng(seed)
    for _ in range(10):
        cx, cy = rng.uniform(0.1, 0.9, size=2)
        peat = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=0.05, sigma_y=0.05) * 0.06
        h = add_blend(h, peat, 1.0)
    # 7. Cattail/reed micro texture
    fine = base_perlin(width, height, scale=20.0, seed=seed + 4)
    land_mask = soft_step(h, threshold=0.31, width=0.03)
    h = add_blend(h, fine * land_mask * 0.03, 1.0)
    # 8. Gentle slope off to one side
    grad = gradient_slope_2d(width, height, angle=0.5, low=0.0, high=0.05)
    h = add_blend(h, grad, 1.0)
    # 9. Depression pools
    for _ in range(6):
        cx, cy = rng.uniform(0.1, 0.9, size=2)
        pool = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=0.07, sigma_y=0.05) * 0.05
        h = h - pool
    h = clamp(h)
    # 10. More smoothing
    h = gaussian_blur(h, sigma=2.0)
    # 11. Slight domain warp
    warp = base_domain_warp(width, height, scale=4.0, warp_strength=0.1, seed=seed + 7)
    h = add_blend(h, warp * 0.03, 1.0)
    # 12. Clamp
    h = clamp(h)
    # 13. More smooth
    h = gaussian_blur(h, sigma=1.5)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 27. DESERT ROCKY
# =============================================================================
def terrain_desert_rocky(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Stony flat base
    vor = voronoi_noise_2d(width, height, num_points=80, seed=seed, invert=True, metric="chebyshev")
    h = vor * 0.3 + 0.3
    # 2. fBm height variation
    fbm = base_fbm(width, height, scale=5.0 * scale, octaves=5, seed=seed + 1)
    h = add_blend(h, fbm, 0.3)
    # 3. Ridged noise for wind-carved features
    ridge = base_ridged(width, height, scale=7.0 * scale, octaves=4, seed=seed + 2)
    h = add_blend(h, ridge, 0.15)
    # 4. Power curve
    h = power_curve(h, 1.6)
    # 5. Domain warp
    h2 = base_domain_warp(width, height, scale=5.0, warp_strength=0.3, seed=seed + 3)
    h = add_blend(h, h2, 0.15)
    # 6. Yardang formations (elongated ridges) — directional sine
    yardang = sine_wave_2d(width, height, frequency_x=8.0 * scale, frequency_y=0.5, angle=0.15)
    h = add_blend(h, normalize(yardang) * 0.08, 1.0)
    # 7. Thermal erosion
    h = thermal_erosion(h, iterations=10, talus=0.04)
    # 8. Fine grain texture
    grain = base_perlin(width, height, scale=25.0, seed=seed + 5)
    h = add_blend(h, grain, 0.04)
    # 9. Scattered boulders
    boulders = voronoi_noise_2d(width, height, num_points=150, seed=seed + 6, invert=True)
    h = add_blend(h, boulders * 0.06, 1.0)
    # 10. Eroded flats
    flat_mask = 1.0 - soft_step(h, threshold=0.5, width=0.2)
    flat = gaussian_blur(h, sigma=6.0)
    h = mask_blend(h, flat, flat_mask * 0.4)
    # 11. Laplacian sharpen
    h = laplacian_sharpen(h, 0.25)
    # 12. Clamp
    h = clamp(h)
    # 13. Smooth
    h = gaussian_blur(h, sigma=0.7)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 28. JUNGLE TERRAIN
# =============================================================================
def terrain_jungle(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Dense hilly fBm base
    h = base_fbm(width, height, scale=5.0 * scale, octaves=7, persistence=0.6, seed=seed)
    h = power_curve(h, 0.9)  # keep rounded peaks
    # 2. Dense voronoi mounds
    vor = voronoi_noise_2d(width, height, num_points=40, seed=seed + 1, invert=True)
    h = add_blend(h, vor * 0.2, 1.0)
    # 3. Domain warp — tropical randomness
    h2 = base_domain_warp(width, height, scale=4.0 * scale, warp_strength=0.6, seed=seed + 2)
    h = add_blend(h, normalize(h2), 0.25)
    # 4. Smooth heavily — lush vegetation appearance
    h = gaussian_blur(h, sigma=3.0)
    # 5. River valleys
    river = base_ridged(width, height, scale=3.0 * scale, octaves=4, seed=seed + 3, sharpness=0.5)
    h = h - river * 0.1
    h = clamp(h)
    # 6. Thermal erosion (water-weathered)
    h = thermal_erosion(h, iterations=5)
    # 7. Hydraulic erosion (heavy rain)
    h = hydraulic_erosion_fast(h, iterations=6, rain=0.03)
    # 8. Smooth again
    h = gaussian_blur(h, sigma=2.0)
    # 9. Ridge variation
    ridge = base_ridged(width, height, scale=8.0, octaves=4, seed=seed + 5)
    mid_mask = soft_step(h, threshold=0.5, width=0.2)
    h = add_blend(h, ridge * mid_mask, 0.08)
    # 10. Small karst towers (sharp peaks)
    karst = voronoi_noise_2d(width, height, num_points=25, seed=seed + 6, invert=True)
    karst = power_curve(karst, 3.0)
    h = add_blend(h, karst * 0.12, 1.0)
    # 11. Fine canopy texture
    micro = base_perlin(width, height, scale=20.0, seed=seed + 7)
    h = add_blend(h, micro, 0.04)
    # 12. Clamp
    h = clamp(h)
    # 13. Final smooth
    h = gaussian_blur(h, sigma=1.0)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 29. ARCTIC PEAKS
# =============================================================================
def terrain_arctic_peaks(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Ridged mountainous base
    h = base_ridged(width, height, scale=5.0 * scale, octaves=7, seed=seed, sharpness=1.8)
    # 2. fBm variation
    fbm = base_fbm(width, height, scale=4.0, octaves=5, seed=seed + 1)
    h = multiply_blend(h, 0.5 + fbm * 0.5)
    # 3. Power curve — very sharp peaks
    h = power_curve(h, 2.0)
    # 4. Glacial smoothing in valleys
    valley_mask = 1.0 - soft_step(h, threshold=0.4, width=0.2)
    valley_smooth = gaussian_blur(h, sigma=8.0)
    h = mask_blend(h, valley_smooth, valley_mask * 0.7)
    # 5. Snow cap flattening (topmost 10%)
    snow_mask = soft_step(h, threshold=0.9, width=0.04)
    snow_flat = gaussian_blur(h, sigma=5.0)
    h = mask_blend(h, snow_flat, snow_mask * 0.8)
    # 6. Crevasse lines
    crevasse = base_ridged(width, height, scale=20.0, octaves=3, seed=seed + 2, sharpness=3.0)
    ice_zones = soft_step(h, threshold=0.7, width=0.1)
    h = add_blend(h, crevasse * ice_zones * 0.05, 1.0)
    # 7. Ice fall (seracs) texture
    seracs = voronoi_noise_2d(width, height, num_points=50, seed=seed + 3, invert=True)
    h = add_blend(h, seracs * ice_zones * 0.04, 1.0)
    # 8. Thermal erosion
    h = thermal_erosion(h, iterations=8)
    # 9. Wind erosion (directional domain warp)
    wind_x = base_fbm(width, height, scale=2.0, octaves=3, seed=seed + 5)
    h = apply_domain_warp(h, wind_x, wind_x, strength=0.05)
    # 10. Boulder fields at base
    boulders = voronoi_noise_2d(width, height, num_points=200, seed=seed + 6, invert=True)
    base_mask = 1.0 - soft_step(h, threshold=0.35, width=0.1)
    h = add_blend(h, boulders * base_mask * 0.06, 1.0)
    # 11. Micro detail
    micro = base_perlin(width, height, scale=18.0, seed=seed + 7)
    h = add_blend(h, micro, 0.04)
    # 12. Sharpen peaks
    h = sharpen(h, 0.6)
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 30. CALDERA
# =============================================================================
def terrain_caldera(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Volcanic mountain cone
    radial = radial_distance_2d(width, height, cx=0.5, cy=0.5, invert=True, power=1.5)
    h = power_curve(radial, 2.0)
    # 2. Large caldera depression (wide bowl)
    caldera = gaussian_peak_2d(width, height, cx=0.5, cy=0.5, sigma_x=0.22, sigma_y=0.22)
    h = h - caldera * 0.7
    # 3. Inner lake flat
    inner_floor = gaussian_peak_2d(width, height, cx=0.5, cy=0.5, sigma_x=0.12, sigma_y=0.12)
    floor_flat = gaussian_blur(h, sigma=10.0)
    h = mask_blend(h, floor_flat, inner_floor * 0.9)
    # 4. Caldera rim ridges
    rim = gaussian_peak_2d(width, height, cx=0.5, cy=0.5, sigma_x=0.24, sigma_y=0.24)
    rim -= inner_floor
    rim = clamp(rim)
    ridge_detail = base_ridged(width, height, scale=5.0 * scale, octaves=5, seed=seed + 1)
    h = add_blend(h, ridge_detail * rim, 0.25)
    # 5. fBm outer volcano flanks
    flank_noise = base_fbm(width, height, scale=6.0, octaves=5, seed=seed + 2)
    flank_mask = radial_distance_2d(width, height, cx=0.5, cy=0.5, invert=False)
    flank_mask = soft_step(flank_mask, threshold=0.4, width=0.2)
    h = add_blend(h, flank_noise * flank_mask * 0.1, 1.0)
    # 6. Lava flow channels
    flow = voronoi_noise_2d(width, height, num_points=20, seed=seed + 3)
    outer_mask = soft_step(radial, threshold=0.4, width=0.3)
    h = add_blend(h, (1 - flow) * outer_mask * 0.06, 1.0)
    # 7. Thermal erosion
    h = thermal_erosion(h, iterations=6)
    # 8. Fumarole pits on floor
    rng = np.random.default_rng(seed)
    for _ in range(5):
        cx = rng.uniform(0.4, 0.6)
        cy = rng.uniform(0.4, 0.6)
        pit = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=0.015, sigma_y=0.015) * 0.05
        h -= pit
    h = clamp(h)
    # 9. Fine ash texture
    ash = base_fbm(width, height, scale=15.0, octaves=3, seed=seed + 6)
    h = add_blend(h, ash * inner_floor, 0.06)
    # 10. Smooth inner floor
    h_floor = gaussian_blur(h, sigma=3.0)
    h = mask_blend(h, h_floor, inner_floor * 0.7)
    # 11. Sharpen rim
    h = laplacian_sharpen(h, 0.3)
    # 12. Clamp
    h = clamp(h)
    # 13. Final detail noise
    h = add_detail_noise(h, strength=0.04, seed=seed + 9)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 31. FLOATING ISLANDS (ARCHIPELAGO)
# =============================================================================
def terrain_archipelago(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Voronoi for scattered land masses
    vor = voronoi_noise_2d(width, height, num_points=12, seed=seed, invert=True)
    h = soft_step(vor, threshold=0.55, width=0.2)
    # 2. fBm height variation per island
    fbm = base_fbm(width, height, scale=4.0 * scale, octaves=5, seed=seed + 1)
    h = multiply_blend(h, 0.3 + fbm * 0.7)
    # 3. Power curve for peaked islands
    h = power_curve(h, 1.5)
    # 4. Ridge mountains on larger islands
    ridge = base_ridged(width, height, scale=6.0 * scale, octaves=5, seed=seed + 2)
    high_mask = soft_step(h, threshold=0.4, width=0.2)
    h = add_blend(h, ridge * high_mask, 0.25)
    # 5. Beach shelves
    beach = soft_step(h, threshold=0.1, width=0.08) * (1.0 - soft_step(h, threshold=0.2, width=0.06))
    beach_flat = gaussian_blur(h, sigma=6.0)
    h = mask_blend(h, beach_flat, beach * 0.8)
    # 6. Thermal erosion per island
    h = thermal_erosion(h, iterations=6)
    # 7. Hydraulic
    h = hydraulic_erosion_fast(h, iterations=3)
    # 8. Ocean floor texture
    ocean_mask = 1.0 - soft_step(h, threshold=0.1, width=0.05)
    ocean_noise = base_fbm(width, height, scale=6.0, octaves=3, seed=seed + 5)
    h = add_blend(h, ocean_noise * ocean_mask * 0.05, 1.0)
    # 9. Fine island detail
    micro = base_perlin(width, height, scale=14.0, seed=seed + 6)
    land_mask = soft_step(h, threshold=0.12, width=0.05)
    h = add_blend(h, micro * land_mask * 0.06, 1.0)
    # 10. Domain warp for natural coastlines
    warp = base_domain_warp(width, height, scale=3.0, warp_strength=0.2, seed=seed + 7)
    h = add_blend(h, warp * 0.05, 1.0)
    # 11. Smooth ocean
    ocean_smooth = gaussian_blur(h, sigma=2.0)
    h = mask_blend(h, ocean_smooth, ocean_mask * 0.6)
    # 12. Clamp
    h = clamp(h)
    # 13. Sharpen peaks
    h = sharpen(h, 0.4)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 32. FOLD MOUNTAINS (ANTICLINES)
# =============================================================================
def terrain_fold_mountains(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Parallel sine waves — folded rock structure
    h = normalize(sine_wave_2d(width, height, frequency_x=4.0 * scale, frequency_y=0.5, angle=0.2))
    # 2. Second sine — interference pattern
    h2 = normalize(sine_wave_2d(width, height, frequency_x=3.0 * scale, frequency_y=0.3, angle=0.15, phase=0.8))
    h = screen_blend(h, h2 * 0.6)
    # 3. Amplitude modulation — fold intensity varies
    amp_mod = base_fbm(width, height, scale=2.0, octaves=3, seed=seed)
    h = multiply_blend(h, 0.4 + amp_mod * 0.6)
    # 4. fBm overlay for non-uniform uplift
    fbm = base_fbm(width, height, scale=5.0 * scale, octaves=5, seed=seed + 1)
    h = add_blend(h, fbm, 0.25)
    # 5. Ridged detail on anticlinal peaks
    ridge = base_ridged(width, height, scale=8.0, octaves=4, seed=seed + 2)
    peak_mask = soft_step(h, threshold=0.6, width=0.2)
    h = add_blend(h, ridge * peak_mask, 0.15)
    # 6. Synclinal valleys (smooth troughs)
    valley_mask = 1.0 - soft_step(h, threshold=0.3, width=0.15)
    valley_smooth = gaussian_blur(h, sigma=8.0)
    h = mask_blend(h, valley_smooth, valley_mask * 0.6)
    # 7. Strata on exposed limbs
    strata = hard_terrace(h, levels=12)
    slope = slope_map(h)
    h = mask_blend(h, strata, slope * 0.5)
    # 8. Thermal erosion
    h = thermal_erosion(h, iterations=8)
    # 9. Hydraulic erosion
    h = hydraulic_erosion_fast(h, iterations=4)
    # 10. Cross-cutting joints (fine ridged)
    joints = base_ridged(width, height, scale=15.0, octaves=3, seed=seed + 5, sharpness=2.0)
    h = add_blend(h, joints * slope * 0.04, 1.0)
    # 11. Domain warp — plunging folds
    warp = base_domain_warp(width, height, scale=3.0, warp_strength=0.35 * scale, seed=seed + 6)
    h = add_blend(h, normalize(warp), 0.15)
    # 12. Fine detail
    fine = base_perlin(width, height, scale=16.0, seed=seed + 8)
    h = add_blend(h, fine, 0.04)
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 33. ATOLL
# =============================================================================
def terrain_atoll(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Ring structure: high ring around low center (lagoon)
    radial = radial_distance_2d(width, height, cx=0.5, cy=0.5, power=1.0)
    ring = np.exp(-((radial - 0.35 * scale) ** 2) / (2 * 0.1 ** 2)).astype(np.float32)
    h = ring
    # 2. fBm variation on ring
    fbm = base_fbm(width, height, scale=5.0 * scale, octaves=5, seed=seed)
    h = multiply_blend(h, 0.5 + fbm * 0.5)
    # 3. Break ring with gaps (passes)
    gaps = voronoi_noise_2d(width, height, num_points=8, seed=seed + 1)
    ring_mask = soft_step(ring, threshold=0.3, width=0.2)
    gap_mask = soft_step(gaps, threshold=0.5, width=0.2)
    h = h * (1 - ring_mask * gap_mask * 0.8)
    # 4. Coral reef texture
    coral = voronoi_noise_2d(width, height, num_points=60, seed=seed + 2, invert=True)
    h = add_blend(h, coral * ring_mask * 0.12, 1.0)
    # 5. Lagoon floor
    center_mask = 1.0 - soft_step(radial, threshold=0.28, width=0.1)
    lagoon_floor = base_fbm(width, height, scale=6.0, octaves=3, seed=seed + 3)
    h = add_blend(h, lagoon_floor * center_mask * 0.04, 1.0)
    # 6. Ocean outer shelf
    outer_mask = soft_step(radial, threshold=0.5, width=0.15)
    ocean_floor = base_fbm(width, height, scale=4.0, octaves=3, seed=seed + 4)
    h = add_blend(h, ocean_floor * outer_mask * 0.04, 1.0)
    # 7. Beach on both sides of ring
    inner_beach = np.exp(-((radial - 0.28) ** 2) / (2 * 0.05 ** 2)).astype(np.float32)
    outer_beach = np.exp(-((radial - 0.42) ** 2) / (2 * 0.05 ** 2)).astype(np.float32)
    beach = (inner_beach + outer_beach) * 0.05
    h = add_blend(h, beach, 1.0)
    # 8. Thermal erosion
    h = thermal_erosion(h, iterations=3)
    # 9. Smooth
    h = gaussian_blur(h, sigma=2.0)
    # 10. Fine wave ripples in lagoon
    ripple = sine_wave_2d(width, height, frequency_x=8.0, frequency_y=8.0, angle=0.4)
    h = add_blend(h, normalize(ripple) * center_mask * 0.02, 1.0)
    # 11. Warp ring shape
    warp = base_perlin(width, height, scale=3.0, seed=seed + 7)
    h = add_blend(h, warp * ring_mask * 0.04, 1.0)
    # 12. Clamp
    h = clamp(h)
    # 13. Sharpen
    h = sharpen(h, 0.4)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 34. SINKHOLES / KARST
# =============================================================================
def terrain_karst(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Gentle hilly base
    h = base_fbm(width, height, scale=4.0 * scale, octaves=5, seed=seed)
    h = power_curve(h, 0.8)
    # 2. Sinkhole depressions (many random craters)
    rng = np.random.default_rng(seed)
    sinkhole_map = np.zeros((height, width), dtype=np.float32)
    for _ in range(25):
        cx, cy = rng.uniform(0.05, 0.95, size=2)
        r = rng.uniform(0.02, 0.08 * scale)
        depth = rng.uniform(0.05, 0.2)
        pit = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=r, sigma_y=r) * depth
        sinkhole_map += pit
    h = h - sinkhole_map
    h = clamp(h)
    # 3. Poljes (large flat enclosed depressions)
    for _ in range(3):
        cx, cy = rng.uniform(0.2, 0.8, size=2)
        sx, sy = rng.uniform(0.08, 0.15, size=2)
        polje = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=sx, sigma_y=sy) * 0.2
        h -= polje
        # Flatten polje floor
        flat_mask = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=sx * 0.8, sigma_y=sy * 0.8)
        flat_floor = gaussian_blur(h, sigma=10.0)
        h = mask_blend(h, flat_floor, flat_mask * 0.7)
    h = clamp(h)
    # 4. Underground cave collapse (ridged depressions)
    cave = base_ridged(width, height, scale=8.0 * scale, octaves=4, seed=seed + 1)
    h = h - cave * 0.05
    h = clamp(h)
    # 5. Limestone pavement (terracing)
    h = terrace(h, levels=12, blend=0.4)
    # 6. Smooth depressions
    h = gaussian_blur(h, sigma=1.5)
    # 7. Rocky surface
    rocks = voronoi_noise_2d(width, height, num_points=80, seed=seed + 4, invert=True)
    h = add_blend(h, rocks * 0.05, 1.0)
    # 8. Thermal erosion
    h = thermal_erosion(h, iterations=5)
    # 9. Fine detail
    fine = base_perlin(width, height, scale=16.0, seed=seed + 5)
    h = add_blend(h, fine, 0.05)
    # 10. Dolines (small sinks) — fine scale
    for _ in range(10):
        cx, cy = rng.uniform(0.05, 0.95, size=2)
        doline = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=0.015, sigma_y=0.015) * 0.04
        h -= doline
    h = clamp(h)
    # 11. Domain warp
    h = add_blend(h, base_domain_warp(width, height, scale=4.0, warp_strength=0.15, seed=seed + 7), 0.08)
    # 12. Clamp
    h = clamp(h)
    # 13. Smooth
    h = gaussian_blur(h, sigma=0.8)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 35. MOONSCAPE (CRATERED PLAINS)
# =============================================================================
def terrain_moonscape(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Ancient battered terrain base
    h = base_fbm(width, height, scale=3.0 * scale, octaves=5, persistence=0.4, seed=seed)
    h = power_curve(h, 0.7)
    # 2. Large ancient craters
    rng = np.random.default_rng(seed)
    for _ in range(10):
        cx, cy = rng.uniform(0.05, 0.95, size=2)
        r = rng.uniform(0.06, 0.18 * scale)
        depth = rng.uniform(0.08, 0.25)
        # bowl
        bowl = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=r, sigma_y=r) * depth
        h -= bowl
        # rim
        rim_r = r * 1.3
        rim = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=rim_r, sigma_y=rim_r) * depth * 0.4
        rim -= gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=r * 0.9, sigma_y=r * 0.9) * depth * 0.4
        h += clamp(rim)
    h = clamp(h)
    # 3. Medium craters
    for _ in range(20):
        cx, cy = rng.uniform(0.03, 0.97, size=2)
        r = rng.uniform(0.02, 0.07 * scale)
        depth = rng.uniform(0.04, 0.12)
        bowl = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=r, sigma_y=r) * depth
        h -= bowl
        rim_r = r * 1.4
        rim = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=rim_r, sigma_y=rim_r) * depth * 0.3
        rim -= gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=r, sigma_y=r) * depth * 0.3
        h += clamp(rim)
    h = clamp(h)
    # 4. Small craters
    for _ in range(30):
        cx, cy = rng.uniform(0.01, 0.99, size=2)
        r = rng.uniform(0.008, 0.025)
        depth = rng.uniform(0.02, 0.06)
        bowl = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=r, sigma_y=r) * depth
        h -= bowl
    h = clamp(h)
    # 5. Regolith texture
    regolith = base_fbm(width, height, scale=15.0, octaves=4, persistence=0.5, seed=seed + 5)
    h = add_blend(h, regolith * 0.06, 1.0)
    # 6. Smooth (ancient erosion is very slow on moon — but existing)
    h = gaussian_blur(h, sigma=1.5)
    # 7. Ejecta blankets
    vor = voronoi_noise_2d(width, height, num_points=10, seed=seed + 6, invert=True)
    h = add_blend(h, vor * 0.06, 1.0)
    # 8. Rilles (linear features)
    rille = sine_wave_2d(width, height, frequency_x=0.5, frequency_y=8.0, angle=0.6 * scale)
    rille_mask = 1.0 - soft_step(normalize(rille), threshold=0.95, width=0.03)
    h -= rille_mask * 0.03
    h = clamp(h)
    # 9. Fine grain texture
    fine = base_perlin(width, height, scale=25.0, seed=seed + 8)
    h = add_blend(h, fine, 0.03)
    # 10. Clamp
    h = clamp(h)
    # 11. Smooth final
    h = gaussian_blur(h, sigma=0.8)
    # 12. Sharpen craters
    h = laplacian_sharpen(h, 0.2)
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 36. CAVE SYSTEM (TOP-DOWN)
# =============================================================================
def terrain_cave_system(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Dense voronoi base
    vor = voronoi_noise_2d(width, height, num_points=30, seed=seed, invert=False)
    h = vor
    # 2. Threshold into cave / rock walls
    h = soft_step(h, threshold=0.5, width=0.15)
    # 3. fBm to break up regularity
    fbm = base_fbm(width, height, scale=5.0 * scale, octaves=5, seed=seed + 1)
    h = multiply_blend(h, 0.5 + fbm * 0.5)
    # 4. Domain warp for organic cave shapes
    h2 = base_domain_warp(width, height, scale=4.0 * scale, warp_strength=0.8, seed=seed + 2)
    h = add_blend(h, normalize(h2), 0.3)
    # 5. Second voronoi for sub-chambers
    vor2 = voronoi_noise_2d(width, height, num_points=60, seed=seed + 3, invert=False)
    chambers = soft_step(vor2, threshold=0.6, width=0.1)
    h = screen_blend(h, chambers * 0.4)
    # 6. Power curve — make walls dark, floors light
    h = power_curve(h, 0.6)
    # 7. Stalactite texture on ceiling (high areas)
    stalactite = voronoi_noise_2d(width, height, num_points=80, seed=seed + 4, invert=True)
    wall_mask = soft_step(h, threshold=0.6, width=0.1)
    h = add_blend(h, stalactite * wall_mask * 0.1, 1.0)
    # 8. Drip pools (depressions in floor)
    pool = voronoi_noise_2d(width, height, num_points=20, seed=seed + 5, invert=True)
    floor_mask = 1.0 - soft_step(h, threshold=0.4, width=0.1)
    h = h - pool * floor_mask * 0.05
    h = clamp(h)
    # 9. Fine speleothem detail
    speleothem = base_perlin(width, height, scale=18.0, seed=seed + 6)
    h = add_blend(h, speleothem * wall_mask * 0.05, 1.0)
    # 10. Smooth cave floor
    floor_smooth = gaussian_blur(h, sigma=3.0)
    h = mask_blend(h, floor_smooth, floor_mask * 0.5)
    # 11. Collapse features
    collapse = voronoi_noise_2d(width, height, num_points=8, seed=seed + 7, invert=True)
    h = add_blend(h, collapse * 0.06, 1.0)
    # 12. Clamp
    h = clamp(h)
    # 13. Sharpen
    h = sharpen(h, 0.4)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 37. VOLCANIC FIELD
# =============================================================================
def terrain_volcanic_field(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Low relief base
    h = base_fbm(width, height, scale=4.0 * scale, octaves=5, seed=seed)
    h = power_curve(h, 0.8)
    h = remap_fn(h, 0, 1, 0.2, 0.6)
    # 2. Multiple mini-volcanoes
    rng = np.random.default_rng(seed)
    for _ in range(12):
        cx, cy = rng.uniform(0.05, 0.95, size=2)
        base_r = rng.uniform(0.04, 0.12 * scale)
        height_v = rng.uniform(0.1, 0.35)
        cone = radial_distance_2d(width, height, cx=cx, cy=cy, power=1.5, invert=True)
        cone = clamp(remap_fn(cone, 0.5, 1.0, 0.0, 1.0))
        cone_shaped = power_curve(cone, 2.0) * height_v
        # Caldera
        caldera = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=base_r * 0.35, sigma_y=base_r * 0.35)
        cone_shaped -= caldera * height_v * 0.4
        h = add_blend(h, clamp(cone_shaped), 1.0)
    h = clamp(h)
    # 3. Lava flow channels
    flow = base_ridged(width, height, scale=6.0 * scale, octaves=4, seed=seed + 1, sharpness=0.8)
    h = add_blend(h, flow * 0.08, 1.0)
    # 4. Thermal erosion
    h = thermal_erosion(h, iterations=5)
    # 5. Scoria texture
    scoria = voronoi_noise_2d(width, height, num_points=200, seed=seed + 3, invert=True)
    h = add_blend(h, scoria * 0.05, 1.0)
    # 6. Lava tube collapse pits
    for _ in range(8):
        cx, cy = rng.uniform(0.1, 0.9, size=2)
        pit = gaussian_peak_2d(width, height, cx=cx, cy=cy, sigma_x=0.02, sigma_y=0.02) * 0.06
        h -= pit
    h = clamp(h)
    # 7. Domain warp
    h2 = base_domain_warp(width, height, scale=5.0, warp_strength=0.2, seed=seed + 5)
    h = add_blend(h, h2 * 0.06, 1.0)
    # 8. Fine ash deposit
    ash = base_fbm(width, height, scale=12.0, octaves=3, seed=seed + 6)
    h = add_blend(h, ash * 0.04, 1.0)
    # 9. Smooth lava fields
    low_mask = 1.0 - soft_step(h, threshold=0.45, width=0.15)
    flat_lava = gaussian_blur(h, sigma=5.0)
    h = mask_blend(h, flat_lava, low_mask * 0.4)
    # 10. Sharpen cones
    h = sharpen(h, 0.4)
    # 11. Clamp
    h = clamp(h)
    # 12. Fine detail
    fine = base_perlin(width, height, scale=20.0, seed=seed + 8)
    h = add_blend(h, fine, 0.03)
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 38. RIFT VALLEY
# =============================================================================
def terrain_rift_valley(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Plateau base (high)
    h = np.full((height, width), 0.75, dtype=np.float32)
    # 2. fBm surface variation
    fbm = base_fbm(width, height, scale=4.0 * scale, octaves=5, seed=seed)
    h = add_blend(h, fbm, 0.12)
    # 3. Central rift depression (wide graben)
    xs = np.linspace(-1, 1, width, endpoint=False)
    ys = np.linspace(0, 1, height, endpoint=False)
    xg, yg = np.meshgrid(xs, ys)
    graben = np.exp(-(xg**2) / (2 * (0.3 * scale) ** 2)).astype(np.float32)
    h = h - graben * 0.5
    # 4. Fault scarps (sharp edges of graben)
    left_scarp = soft_step(xg.astype(np.float32) + 0.3 * scale, threshold=0.0, width=0.04)
    right_scarp = 1.0 - soft_step(xg.astype(np.float32) - 0.3 * scale, threshold=0.0, width=0.04)
    scarp_mask = left_scarp * right_scarp
    # 5. Rift floor sedimentation
    floor_flat = gaussian_blur(h, sigma=8.0)
    floor_mask = graben * 0.7
    h = mask_blend(h, floor_flat, floor_mask)
    # 6. Scarp fault texturing
    scarp_edge = clamp(np.abs(xg.astype(np.float32)) - 0.25 * scale)
    scarp_edge = 1.0 - soft_step(scarp_edge, threshold=0.04, width=0.04)
    ridge = base_ridged(width, height, scale=7.0, octaves=4, seed=seed + 1)
    h = add_blend(h, ridge * scarp_edge, 0.15)
    # 7. Horst (elevated blocks)
    horst_mask = 1.0 - graben
    horst_noise = base_fbm(width, height, scale=6.0, octaves=4, seed=seed + 2)
    h = add_blend(h, horst_noise * horst_mask * 0.1, 1.0)
    # 8. Lake on rift floor
    lake_area = graben * soft_step(1.0 - np.abs(yg.astype(np.float32) - 0.5) * 2, threshold=0.5, width=0.3)
    lake_flat = gaussian_blur(h, sigma=15.0)
    h = mask_blend(h, lake_flat, lake_area * 0.6)
    # 9. Volcanic activity on rift
    volcanic = base_fbm(width, height, scale=8.0, octaves=3, seed=seed + 3)
    h = add_blend(h, volcanic * floor_mask * 0.07, 1.0)
    # 10. Thermal erosion
    h = thermal_erosion(h, iterations=6)
    # 11. Hydraulic erosion
    h = hydraulic_erosion_fast(h, iterations=3)
    # 12. Fine texture
    fine = base_perlin(width, height, scale=16.0, seed=seed + 7)
    h = add_blend(h, fine, 0.04)
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 39. CHAOTIC TERRAIN
# =============================================================================
def terrain_chaotic(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Multiple fBm at different scales — all blended
    h1 = base_fbm(width, height, scale=2.0, octaves=8, persistence=0.7, seed=seed)
    h2 = base_fbm(width, height, scale=8.0 * scale, octaves=6, persistence=0.5, seed=seed + 1)
    h3 = base_fbm(width, height, scale=16.0 * scale, octaves=4, persistence=0.4, seed=seed + 2)
    h = h1 * 0.4 + h2 * 0.35 + h3 * 0.25
    # 2. Triple domain warp
    for i in range(3):
        wx = base_fbm(width, height, scale=3.0, octaves=3, seed=seed + 100 + i * 10)
        wy = base_fbm(width, height, scale=3.0, octaves=3, seed=seed + 200 + i * 10)
        h = apply_domain_warp(h, wx, wy, strength=0.4)
    # 3. Power curve
    h = power_curve(normalize(h), 1.6)
    # 4. Ridged chaos overlay
    ridge = base_ridged(width, height, scale=10.0 * scale, octaves=6, seed=seed + 5, sharpness=1.8)
    h = screen_blend(h, ridge * 0.5)
    # 5. Voronoi fracturing
    vor = voronoi_noise_2d(width, height, num_points=50, seed=seed + 6, metric="manhattan")
    h = multiply_blend(h, 0.6 + vor * 0.4)
    # 6. Sine interference
    sine1 = normalize(sine_wave_2d(width, height, frequency_x=7.0 * scale, frequency_y=5.0, angle=0.7))
    sine2 = normalize(sine_wave_2d(width, height, frequency_x=4.0 * scale, frequency_y=8.0, angle=-0.3))
    h = add_blend(h, multiply_blend(sine1, sine2) * 0.1, 1.0)
    # 7. Thermal erosion
    h = thermal_erosion(h, iterations=6)
    # 8. Hydraulic erosion
    h = hydraulic_erosion_fast(h, iterations=3)
    # 9. Slope-based roughness
    slope = slope_map(h)
    micro = base_fbm(width, height, scale=22.0, octaves=3, seed=seed + 8)
    h = add_blend(h, micro * slope, 0.08)
    # 10. Laplacian sharpen
    h = laplacian_sharpen(h, 0.3)
    # 11. Radial distort
    h = radial_distort(h, strength=0.05)
    # 12. Fine noise
    fine = base_perlin(width, height, scale=30.0, seed=seed + 9)
    h = add_blend(h, fine, 0.04)
    # 13. Clamp
    h = clamp(h)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# 40. CRYSTAL LANDSCAPE
# =============================================================================
def terrain_crystal(width, height, seed=0, strength=1.0, scale=1.0, **kw):
    # 1. Chebyshev Voronoi for faceted crystal geometry
    vor_c = voronoi_noise_2d(width, height, num_points=40, seed=seed, metric="chebyshev", invert=True)
    h = vor_c
    # 2. Manhattan Voronoi — crystal edges
    vor_m = voronoi_noise_2d(width, height, num_points=40, seed=seed, metric="manhattan", invert=True)
    h = multiply_blend(h, 0.4 + vor_m * 0.6)
    # 3. Power curve — sharp facets
    h = power_curve(h, 2.5)
    # 4. fBm height variation — different crystal heights
    fbm = base_fbm(width, height, scale=4.0 * scale, octaves=4, seed=seed + 1)
    h = multiply_blend(h, 0.3 + fbm * 0.7)
    # 5. Ridged noise for crystal edges
    ridge = base_ridged(width, height, scale=8.0 * scale, octaves=4, seed=seed + 2, sharpness=2.5)
    h = screen_blend(h, ridge * 0.4)
    # 6. Second voronoi at smaller scale
    vor_small = voronoi_noise_2d(width, height, num_points=120, seed=seed + 3, metric="chebyshev", invert=True)
    high_mask = soft_step(h, threshold=0.5, width=0.2)
    h = add_blend(h, vor_small * high_mask * 0.15, 1.0)
    # 7. Sine interference pattern (internal crystal structure)
    sine_x = normalize(sine_wave_2d(width, height, frequency_x=12.0 * scale, frequency_y=0.5, angle=0.0))
    sine_y = normalize(sine_wave_2d(width, height, frequency_x=0.5, frequency_y=12.0 * scale, angle=np.pi/4))
    crystal_pattern = multiply_blend(sine_x, sine_y)
    h = add_blend(h, crystal_pattern * 0.08, 1.0)
    # 8. Domain warp (slight crystal distortion)
    warp_x = base_fbm(width, height, scale=3.0, octaves=3, seed=seed + 5)
    warp_y = base_fbm(width, height, scale=3.0, octaves=3, seed=seed + 6)
    h = apply_domain_warp(h, warp_x, warp_y, strength=0.06)
    # 9. Sharpen facets
    h = laplacian_sharpen(h, 0.5)
    # 10. Slope-based glint effect
    slope = slope_map(h)
    glint = ridge * slope
    h = add_blend(h, glint * 0.06, 1.0)
    # 11. Base floor (crystal bed)
    floor_mask = 1.0 - soft_step(h, threshold=0.2, width=0.1)
    h = h * (1 - floor_mask * 0.3)
    # 12. Clamp
    h = clamp(h)
    # 13. Final sharpen
    h = sharpen(h, 0.5)
    # 14. Normalize
    h = normalize(h)
    # 15. Strength
    return clamp(h * strength)


# =============================================================================
# REGISTRY
# =============================================================================

TERRAIN_REGISTRY = {
    "volcano":          terrain_volcano,
    "crater":           terrain_crater,
    "canyon":           terrain_canyon,
    "mountains":        terrain_mountains,
    "hills":            terrain_hills,
    "dunes":            terrain_dunes,
    "cliffs":           terrain_cliffs,
    "plateau":          terrain_plateau,
    "ridged_mountains": terrain_ridged_mountains,
    "river_valley":     terrain_river_valley,
    "basin":            terrain_basin,
    "rocky":            terrain_rocky,
    "warped":           terrain_warped,
    "layered_strata":   terrain_layered_strata,
    "terraced_fields":  terrain_terraced_fields,
    "island":           terrain_island,
    "coastline":        terrain_coastline,
    "erosion_style":    terrain_erosion_style,
    "noise_plains":     terrain_noise_plains,
    "fractured":        terrain_fractured,
    "mesa":             terrain_mesa,
    "badlands":         terrain_badlands,
    "tundra":           terrain_tundra,
    "delta":            terrain_delta,
    "glacier":          terrain_glacier,
    "swamp":            terrain_swamp,
    "desert_rocky":     terrain_desert_rocky,
    "jungle":           terrain_jungle,
    "arctic_peaks":     terrain_arctic_peaks,
    "caldera":          terrain_caldera,
    "archipelago":      terrain_archipelago,
    "fold_mountains":   terrain_fold_mountains,
    "atoll":            terrain_atoll,
    "karst":            terrain_karst,
    "moonscape":        terrain_moonscape,
    "cave_system":      terrain_cave_system,
    "volcanic_field":   terrain_volcanic_field,
    "rift_valley":      terrain_rift_valley,
    "chaotic":          terrain_chaotic,
    "crystal":          terrain_crystal,
}


def generate_terrain(
    terrain_type: str,
    width: int,
    height: int,
    seed: int = 0,
    strength: float = 1.0,
    scale: float = 1.0,
    **kwargs,
) -> np.ndarray:
    """
    Main entry point: generate a terrain of given type.
    Returns float32 array (H, W) in [0, 1].
    """
    if terrain_type not in TERRAIN_REGISTRY:
        raise ValueError(f"Unknown terrain type '{terrain_type}'. "
                         f"Available: {list(TERRAIN_REGISTRY.keys())}")
    fn = TERRAIN_REGISTRY[terrain_type]
    return fn(width=width, height=height, seed=seed, strength=strength, scale=scale, **kwargs)
