"""
terrain_features.py — Reusable terrain feature utilities for distinct preset generation.

Provides specialized masks, stamps, erosion models, shape functions, and biome
utilities that each preset uses to build visually unique terrain. Every preset
composes these building blocks into a unique macro-silhouette.

All functions accept and return float32 NumPy arrays, values in [0,1] unless noted.
"""

import numpy as np
import cv2
from typing import Optional, List, Tuple


# ============================================================================
# MACRO MASKS — large-scale shape primitives
# ============================================================================

def radial_cone_mask(w: int, h: int, cx: float = 0.5, cy: float = 0.5,
                     steepness: float = 2.0, invert: bool = False) -> np.ndarray:
    """Radial distance raised to power — creates cone/island silhouettes."""
    xx, yy = np.meshgrid(np.linspace(0, 1, w, dtype=np.float32),
                         np.linspace(0, 1, h, dtype=np.float32))
    dist = np.sqrt((xx - cx)**2 + (yy - cy)**2) * 1.8
    mask = np.clip(1.0 - dist, 0.0, 1.0) ** steepness
    if invert:
        mask = 1.0 - mask
    return mask.astype(np.float32)


def crater_bowl_mask(w: int, h: int, cx: float = 0.5, cy: float = 0.5,
                     radius: float = 0.2, depth: float = 0.4) -> np.ndarray:
    """Subtractive bowl with raised rim for crater depressions."""
    xx, yy = np.meshgrid(np.linspace(0, 1, w, dtype=np.float32),
                         np.linspace(0, 1, h, dtype=np.float32))
    dist = np.sqrt((xx - cx)**2 + (yy - cy)**2) / max(radius, 0.01)
    bowl = np.clip(1.0 - dist, 0.0, 1.0) ** 2.0 * depth
    rim = np.clip(1.0 - np.abs(dist - 1.0) * 4.0, 0.0, 1.0) * depth * 0.35
    return bowl.astype(np.float32), rim.astype(np.float32)


def gaussian_dome(w: int, h: int, cx: float = 0.5, cy: float = 0.5,
                  sigma_x: float = 0.2, sigma_y: float = 0.2,
                  invert: bool = False) -> np.ndarray:
    """Gaussian peak/depression for localized features."""
    xx, yy = np.meshgrid(np.linspace(0, 1, w, dtype=np.float32),
                         np.linspace(0, 1, h, dtype=np.float32))
    dome = np.exp(-((xx - cx)**2 / (2 * sigma_x**2) + (yy - cy)**2 / (2 * sigma_y**2)))
    if invert:
        dome = 1.0 - dome
    return dome.astype(np.float32)


def ridge_spline_mask(w: int, h: int, points: List[Tuple[float, float]],
                      width: float = 0.05, seed: int = 0) -> np.ndarray:
    """Create ridge line from control points with variable width."""
    xx, yy = np.meshgrid(np.linspace(0, 1, w, dtype=np.float32),
                         np.linspace(0, 1, h, dtype=np.float32))
    mask = np.zeros((h, w), dtype=np.float32)
    for i in range(len(points) - 1):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        dx, dy = x2 - x1, y2 - y1
        length = np.sqrt(dx**2 + dy**2) + 1e-8
        dx, dy = dx / length, dy / length
        t = np.clip((xx - x1) * dx + (yy - y1) * dy, 0.0, length)
        closest_x = x1 + t * dx
        closest_y = y1 + t * dy
        dist = np.sqrt((xx - closest_x)**2 + (yy - closest_y)**2)
        local_width = width * (0.5 + 0.5 * np.sin(t * 5.0 + i * 2.0 + seed * 0.1))
        mask = np.maximum(mask, np.exp(-(dist**2) / (2 * local_width**2)))
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def canyon_network_mask(w: int, h: int, num_canyons: int = 4,
                        seed: int = 0, depth_falloff: float = 0.6) -> np.ndarray:
    """Procedural canyon network with branching tributaries."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(num_canyons):
        start_x = rng.uniform(0.1, 0.9)
        start_y = rng.uniform(0.1, 0.9)
        angle = rng.uniform(-np.pi, np.pi)
        length = rng.uniform(0.3, 0.8)
        segments = rng.integers(6, 15)
        px, py = start_x, start_y
        for seg in range(segments):
            seg_len = length / segments
            angle += rng.uniform(-0.4, 0.4)
            nx = px + np.cos(angle) * seg_len
            ny = py + np.sin(angle) * seg_len
            frac = seg / segments
            seg_width = 0.015 * (1.0 - frac * 0.7)
            seg_mask = ridge_spline_mask(w, h, [(px, py), (nx, ny)],
                                         width=seg_width, seed=seed + seg)
            mask = np.maximum(mask, seg_mask * (1.0 - frac * depth_falloff))
            px, py = nx, ny
            if rng.random() < 0.3 and seg > 2:
                branch_angle = angle + rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.2)
                bl = rng.uniform(0.1, 0.3)
                for bs in range(2):
                    ba = branch_angle + rng.uniform(-0.3, 0.3)
                    bx = px + np.cos(ba) * bl * (bs + 1) / 3
                    by = py + np.sin(ba) * bl * (bs + 1) / 3
                    bm = ridge_spline_mask(w, h, [(px, py), (bx, by)],
                                           width=seg_width * 0.5, seed=seed + bs + seg * 10)
                    mask = np.maximum(mask, bm * (1.0 - frac * depth_falloff))
    return mask.astype(np.float32)


def island_cluster_mask(w: int, h: int, num_islands: int = 8,
                        seed: int = 0, min_radius: float = 0.05,
                        max_radius: float = 0.2) -> np.ndarray:
    """Generate multiple island shapes with clustering."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((h, w), dtype=np.float32)
    cx_v = rng.uniform(0.1, 0.9, num_islands)
    cy_v = rng.uniform(0.1, 0.9, num_islands)
    r_v = rng.uniform(min_radius, max_radius, num_islands)
    for i in range(num_islands):
        island = radial_cone_mask(w, h, cx=cx_v[i], cy=cy_v[i],
                                  steepness=rng.uniform(1.0, 3.0))
        island = np.clip((island - (1.0 - r_v[i] * 5.0)) * 2.0, 0.0, 1.0)
        mask = np.maximum(mask, island)
    return mask.astype(np.float32)


# ============================================================================
# FEATURE STAMPS — discrete terrain features
# ============================================================================

def stamp_crater(h: np.ndarray, cx: float, cy: float, radius: float,
                 depth: float = 0.3, rim_height: float = 0.1,
                 seed: int = 0) -> np.ndarray:
    """Stamp a single crater onto heightmap. Returns modified heightmap."""
    h_c, w_c = h.shape
    xx, yy = np.meshgrid(np.linspace(0, 1, w_c, dtype=np.float32),
                         np.linspace(0, 1, h_c, dtype=np.float32))
    dist = np.sqrt((xx - cx)**2 + (yy - cy)**2) / max(radius, 0.01)
    bowl = np.clip(1.0 - dist, 0.0, 1.0) ** 2.0 * depth
    rim = np.clip(1.0 - np.abs(dist - 1.0) * 4.0, 0.0, 1.0) * rim_height
    return np.clip(h - bowl + rim, 0.0, 1.0).astype(np.float32)


def stamp_lava_channel(h: np.ndarray, start_x: float, start_y: float,
                       direction: float, length: float, width: float,
                       depth: float = 0.15, seed: int = 0) -> np.ndarray:
    """Carve a lava flow channel with levees on sides."""
    h_c, w_c = h.shape
    xx, yy = np.meshgrid(np.linspace(0, 1, w_c, dtype=np.float32),
                         np.linspace(0, 1, h_c, dtype=np.float32))
    rng = np.random.default_rng(seed)
    num_pts = rng.integers(8, 15)
    pts_x = np.linspace(0, length, num_pts)
    pts_y = np.sin(pts_x * rng.uniform(3.0, 8.0) + rng.uniform(0, np.pi)) * width * 0.3
    world_x = start_x + pts_x * np.cos(direction) - pts_y * np.sin(direction)
    world_y = start_y + pts_x * np.sin(direction) + pts_y * np.cos(direction)
    channel = ridge_spline_mask(w_c, h_c,
                                list(zip(world_x.tolist(), world_y.tolist())),
                                width=width * 0.5, seed=seed)
    levee = ridge_spline_mask(w_c, h_c,
                              list(zip(world_x.tolist(), world_y.tolist())),
                              width=width, seed=seed + 100) - channel
    levee = np.clip(levee, 0.0, 1.0)
    h = h - channel * depth
    h = h + levee * depth * 0.3
    return np.clip(h, 0.0, 1.0).astype(np.float32)


def stamp_mesa(h: np.ndarray, cx: float, cy: float, size: float,
               height_val: float = 0.6, seed: int = 0) -> np.ndarray:
    """Stamp a flat-topped mesa with steep cliff edges."""
    h_c, w_c = h.shape
    xx, yy = np.meshgrid(np.linspace(0, 1, w_c, dtype=np.float32),
                         np.linspace(0, 1, h_c, dtype=np.float32))
    dist = np.sqrt((xx - cx)**2 + (yy - cy)**2) / max(size, 0.01)
    base = np.clip(1.0 - dist, 0.0, 1.0)
    signature = np.clip((base - 0.3) / 0.7, 0.0, 1.0)
    rng = np.random.default_rng(seed)
    for i in range(3):
        ox = rng.uniform(-0.3, 0.3) * size
        oy = rng.uniform(-0.3, 0.3) * size
        d2 = np.sqrt((xx - cx - ox)**2 + (yy - cy - oy)**2) / (size * 0.8)
        sig2 = np.clip((np.clip(1.0 - d2, 0.0, 1.0) - 0.3) / 0.7, 0.0, 1.0)
        signature = np.maximum(signature, sig2)
    return np.maximum(h, signature * height_val).astype(np.float32)


def stamp_crevasse(h: np.ndarray, cx: float, cy: float, length: float,
                   depth: float = 0.2, seed: int = 0) -> np.ndarray:
    """Stamp a narrow crevasse or fissure."""
    h_c, w_c = h.shape
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, np.pi)
    end_x = cx + np.cos(angle) * length
    end_y = cy + np.sin(angle) * length
    crack = ridge_spline_mask(w_c, h_c, [(cx, cy), (end_x, end_y)],
                              width=0.008, seed=seed)
    return np.clip(h - crack * depth, 0.0, 1.0).astype(np.float32)


def stamp_hex_cell(h: np.ndarray, grid_col: int, grid_row: int,
                   cell_size: float, height_offset: float,
                   seed: int = 0) -> np.ndarray:
    """Stamp a single hex cell for cyber terrain."""
    h_c, w_c = h.shape
    cx = (grid_col + 0.5) * cell_size + (grid_row % 2) * cell_size * 0.5
    cy = (grid_row + 0.5) * cell_size * 0.866
    xx, yy = np.meshgrid(np.linspace(0, 1, w_c, dtype=np.float32),
                         np.linspace(0, 1, h_c, dtype=np.float32))
    dx = xx - cx
    dy = yy - cy
    qx = dx * 2.0 / 3.0
    qy = -dx / 3.0 + dy * np.sqrt(3) / 3.0
    dist = np.sqrt(qx**2 + qy**2) / (cell_size * 0.45)
    hex_mask = np.clip(1.0 - dist, 0.0, 1.0)
    return np.maximum(h, hex_mask * height_offset).astype(np.float32)


# ============================================================================
# SHAPING FUNCTIONS — height transformation
# ============================================================================

def height_quantize(h: np.ndarray, levels: int = 8,
                    blend: float = 0.5) -> np.ndarray:
    """Quantize heights into discrete steps with blending."""
    quantized = np.round(h * levels) / levels
    return (h * (1.0 - blend) + quantized * blend).astype(np.float32)


def sigmoid_slope(h: np.ndarray, center: float = 0.5,
                  steepness: float = 10.0) -> np.ndarray:
    """Sigmoid function for sharp cliff edges."""
    return np.clip(1.0 / (1.0 + np.exp(-steepness * (h - center))), 0.0, 1.0).astype(np.float32)


def plateau_top(h: np.ndarray, threshold: float = 0.6,
                flatness: float = 0.8) -> np.ndarray:
    """Flatten terrain above threshold for plateau effect."""
    above = h > threshold
    flat = np.ones_like(h) * threshold
    return np.where(above, h * (1.0 - flatness) + flat * flatness, h).astype(np.float32)


def dome_warp(h: np.ndarray, strength: float = 0.1) -> np.ndarray:
    """Apply gentle dome-shaped vertical warp (center uplift)."""
    h_c, w_c = h.shape
    xx, yy = np.meshgrid(np.linspace(-1, 1, w_c, dtype=np.float32),
                         np.linspace(-1, 1, h_c, dtype=np.float32))
    dome = np.exp(-(xx**2 + yy**2) * 1.5)
    return (h + dome * strength).astype(np.float32)


# ============================================================================
# SPECIALIZED EROSION MODELS
# ============================================================================

def wind_erosion(h: np.ndarray, direction: float = 0.0,
                 strength: float = 0.3, iterations: int = 5) -> np.ndarray:
    """Wind erosion — scours windward slopes, deposits on leeward."""
    h_e = h.copy()
    dx = np.cos(direction)
    dy = np.sin(direction)
    for _ in range(iterations):
        shifted = np.roll(np.roll(h_e, int(dy * 2), axis=0), int(dx * 2), axis=1)
        diff = h_e - shifted
        scour = np.maximum(diff * strength * 0.1, 0.0)
        h_e = h_e - scour
        deposit = gaussian_blur(scour, sigma=3.0) * 0.5
        h_e = h_e + deposit
        h_e = np.clip(h_e, 0.0, 1.0)
    return h_e.astype(np.float32)


def glacier_carving(h: np.ndarray, direction: float = 0.0,
                    strength: float = 0.2, iterations: int = 4) -> np.ndarray:
    """Glacier carving — creates U-shaped valleys with smooth walls."""
    h_g = h.copy()
    dx = np.cos(direction)
    dy = np.sin(direction)
    for _ in range(iterations):
        shifted = np.roll(np.roll(h_g, int(dy * 3), axis=0), int(dx * 3), axis=1)
        valley_floor = np.minimum(h_g, shifted)
        h_g = valley_floor * strength + h_g * (1.0 - strength)
        h_g = gaussian_blur(h_g, sigma=1.5)
        h_g = np.clip(h_g, 0.0, 1.0)
    return h_g.astype(np.float32)


def lava_flow_erosion(h: np.ndarray, iterations: int = 3,
                      strength: float = 0.15) -> np.ndarray:
    """Lava flow — directional channel deepening with levee building."""
    h_l = h.copy()
    for _ in range(iterations):
        gy, gx = np.gradient(h_l)
        direction = np.arctan2(-gy, -gx)
        flow = np.sqrt(gx**2 + gy**2)
        channel_mask = gaussian_blur(flow, sigma=4.0)
        channel_mask = np.clip(channel_mask / (channel_mask.max() + 1e-8), 0.0, 1.0)
        h_l = h_l - channel_mask * strength * 0.05
        levee = gaussian_blur(channel_mask, sigma=6.0) - channel_mask
        h_l = h_l + np.clip(levee * 0.03, 0.0, 0.03)
        h_l = np.clip(h_l, 0.0, 1.0)
    return h_l.astype(np.float32)


def directional_carve(h: np.ndarray, angle: float = 0.0,
                      depth: float = 0.2, width: float = 0.1) -> np.ndarray:
    """Carve directional channels (for fjords, canyons)."""
    h_c, w_c = h.shape
    xx, yy = np.meshgrid(np.linspace(0, 1, w_c, dtype=np.float32),
                         np.linspace(0, 1, h_c, dtype=np.float32))
    proj = xx * np.cos(angle) + yy * np.sin(angle)
    channel = np.exp(-((proj - 0.5)**2) / (2 * width**2))
    return np.clip(h - channel * depth, 0.0, 1.0).astype(np.float32)


def terrace_erosion(h: np.ndarray, levels: int = 10,
                    strength: float = 0.5) -> np.ndarray:
    """Terrace/flatten height bands for canyon wall stratigraphy."""
    quantized = np.round(h * levels) / levels
    slope = np.abs(h - quantized)
    mask = np.clip(slope * levels * 2.0, 0.0, 1.0)
    return (h * (1.0 - mask * strength) + quantized * mask * strength).astype(np.float32)


# ============================================================================
# DOMAIN DISTORTIONS — non-linear coordinate warps
# ============================================================================

def voronoi_domain_warp(h: np.ndarray, num_cells: int = 20,
                        strength: float = 0.3, seed: int = 0) -> np.ndarray:
    """Voronoi-based domain warp for alien/organic distortions."""
    h_c, w_c = h.shape
    rng = np.random.default_rng(seed)
    cells_x = rng.uniform(0, 1, num_cells)
    cells_y = rng.uniform(0, 1, num_cells)
    xx, yy = np.meshgrid(np.linspace(0, 1, w_c, dtype=np.float32),
                         np.linspace(0, 1, h_c, dtype=np.float32))
    min_dist = np.ones((h_c, w_c), dtype=np.float32) * 1e10
    for i in range(num_cells):
        dist = np.sqrt((xx - cells_x[i])**2 + (yy - cells_y[i])**2)
        min_dist = np.minimum(min_dist, dist)
    warp = np.sin(min_dist * 20.0) * strength
    return np.clip(h + warp, 0.0, 1.0).astype(np.float32)


def domain_warp_sample(arr: np.ndarray, warp_x: np.ndarray,
                       warp_y: np.ndarray, strength: float = 0.1) -> np.ndarray:
    """Sample array with warped coordinates (bilinear-like)."""
    h, w = arr.shape
    y_idx = np.clip((warp_y * (h - 1)).astype(np.int32), 0, h - 1)
    x_idx = np.clip((warp_x * (w - 1)).astype(np.int32), 0, w - 1)
    warp_field = arr[y_idx, x_idx]
    return (arr * (1.0 - strength) + warp_field * strength).astype(np.float32)


# ============================================================================
# BIOME-SPECIFIC MASKS
# ============================================================================

def volcanic_biome_mask(h: np.ndarray, slope: np.ndarray,
                        seed: int = 0) -> np.ndarray:
    """Biome mask for volcanic terrain: ash near top, lava flows, vegetated base."""
    h_n = h.copy()
    masks = {}
    masks['ash'] = np.clip((h_n - 0.5) / 0.3, 0.0, 1.0).astype(np.float32)
    masks['lava'] = np.clip(slope * 3.0 * np.clip((h_n - 0.3) / 0.4, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    masks['volcanic_rock'] = np.clip(np.clip((h_n - 0.2) / 0.4, 0.0, 1.0) - masks['ash'] - masks['lava'], 0.0, 1.0).astype(np.float32)
    masks['grassland'] = np.clip(1.0 - h_n * 1.5, 0.0, 1.0).astype(np.float32)
    return masks


def canyon_biome_mask(h: np.ndarray, slope: np.ndarray,
                      seed: int = 0) -> np.ndarray:
    """Biome mask for canyons: rock walls, sand floor, plateau grass."""
    masks = {}
    masks['rock'] = np.clip(slope * 3.0, 0.0, 1.0).astype(np.float32)
    masks['sand'] = np.clip((1.0 - slope * 2.0) * np.clip((0.4 - h) * 3.0, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    masks['grass'] = np.clip((h - 0.4) * 2.0 * np.clip(1.0 - slope * 3.0, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    masks['water'] = np.clip((0.2 - h) * 3.0, 0.0, 1.0).astype(np.float32)
    return masks


def desert_biome_mask(h: np.ndarray, slope: np.ndarray,
                      seed: int = 0) -> np.ndarray:
    """Biome mask for desert: dune sand, dry flats, oasis."""
    masks = {}
    masks['dune_sand'] = np.clip(slope * 5.0 * np.clip(h * 2.0, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    masks['dry_flat'] = np.clip(1.0 - slope * 4.0 - h * 1.5, 0.0, 1.0).astype(np.float32)
    masks['oasis'] = np.zeros((h.shape), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for _ in range(rng.integers(1, 4)):
        cx = rng.uniform(0.1, 0.9)
        cy = rng.uniform(0.1, 0.9)
        oasis = gaussian_dome(h.shape[1], h.shape[0], cx=cx, cy=cy,
                              sigma_x=0.04, sigma_y=0.04, invert=True)
        masks['oasis'] = np.maximum(masks['oasis'], oasis)
    return masks


def glacial_biome_mask(h: np.ndarray, slope: np.ndarray,
                       seed: int = 0) -> np.ndarray:
    """Biome mask for glacial terrain: ice, snow, rock, moraine."""
    masks = {}
    masks['ice'] = np.clip((h - 0.3) / 0.5, 0.0, 1.0).astype(np.float32)
    masks['snow'] = np.clip((h - 0.7) / 0.2 - masks['ice'], 0.0, 1.0).astype(np.float32)
    masks['rock'] = np.clip(slope * 4.0 * (1.0 - masks['ice']), 0.0, 1.0).astype(np.float32)
    masks['moraine'] = np.clip((1.0 - h * 3.0) * np.clip(slope * 2.0, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    masks['tundra'] = np.clip(1.0 - masks['ice'] - masks['rock'] - masks['moraine'] - masks['snow'], 0.0, 1.0).astype(np.float32)
    return masks


def badlands_biome_mask(h: np.ndarray, slope: np.ndarray,
                        seed: int = 0) -> np.ndarray:
    """Biome mask for badlands: layered sedimentary rock, dry washes."""
    masks = {}
    layer = np.clip((h * 8.0).astype(np.int32) / 8.0, 0.0, 1.0)
    masks['sediment'] = np.clip(slope * 3.0, 0.0, 1.0).astype(np.float32)
    masks['dry_crust'] = np.clip((1.0 - slope * 3.0) * np.clip((0.5 - h) * 2.0, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    masks['wash'] = np.clip(np.clip(slope * 5.0, 0.0, 1.0) * np.clip((0.3 - h) * 4.0, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    return masks


# ============================================================================
# NOISE / FEATURE HELPERS
# ============================================================================

def gaussian_blur(arr: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    if sigma <= 0:
        return arr
    ksize = max(3, int(sigma * 6) | 1)
    return cv2.GaussianBlur(arr.astype(np.float32), (ksize, ksize), sigma)


def sharpen(arr: np.ndarray, strength: float = 1.0) -> np.ndarray:
    blurred = gaussian_blur(arr, sigma=2.0)
    detail = arr - blurred
    return np.clip(arr + strength * detail, 0.0, 1.0).astype(np.float32)


def laplacian_sharpen(arr: np.ndarray, strength: float = 0.5) -> np.ndarray:
    lap = cv2.Laplacian(arr.astype(np.float32), cv2.CV_32F, ksize=3)
    return np.clip(arr - strength * lap, 0.0, 1.0).astype(np.float32)


def thermal_erosion(arr: np.ndarray, iterations: int = 5, talus: float = 0.05) -> np.ndarray:
    h = arr.astype(np.float32).copy()
    for _ in range(iterations):
        padded = np.pad(h, 1, mode='edge')
        neighbors = np.stack([
            padded[:-2, 1:-1],
            padded[2:,  1:-1],
            padded[1:-1, :-2],
            padded[1:-1, 2:],
        ], axis=0)
        diffs = h[np.newaxis] - neighbors
        erode = np.maximum(diffs - talus, 0)
        total_erode = erode.sum(axis=0)
        h -= total_erode * 0.05
        h = np.clip(h, 0, 1)
    return h


def normalize(arr: np.ndarray) -> np.ndarray:
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-9:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


def clamp(arr: np.ndarray, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    return np.clip(arr, lo, hi).astype(np.float32)


def soft_step(arr: np.ndarray, threshold: float = 0.5,
              width: float = 0.1) -> np.ndarray:
    return np.clip((arr - threshold + width / 2) / width, 0.0, 1.0).astype(np.float32)


def power_curve(arr: np.ndarray, exp: float = 2.0) -> np.ndarray:
    return np.clip(arr, 0.0, 1.0) ** exp


def slope_map(arr: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(arr.astype(np.float32))
    mag = np.sqrt(gx**2 + gy**2)
    return normalize(mag)
