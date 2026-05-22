# Enhanced Noise Module API

## Overview

The enhanced `noise.py` module provides professional-grade procedural noise generation with five core algorithms, all fully vectorized with NumPy and deterministic with seed control.

## Core Functions

### 1. `perlin(x, y, seed=0)`
True gradient-based Perlin noise using 8-direction gradients.

**Parameters:**
- `x, y` (np.ndarray): Coordinate arrays (same shape)
- `seed` (int): Random seed for determinism

**Returns:**
- np.ndarray: Noise values in range [-1, 1]

**Example:**
```python
import numpy as np
from terrain_engine.noise import perlin

x = np.linspace(0, 4, 64)
y = np.linspace(0, 4, 64)
xg, yg = np.meshgrid(x, y)

noise_field = perlin(xg, yg, seed=42)
```

---

### 2. `simplex(x, y, seed=0)`
2D Simplex noise (OpenSimplex variant) using triangular lattice.

**Parameters:**
- `x, y` (np.ndarray): Coordinate arrays
- `seed` (int): Random seed

**Returns:**
- np.ndarray: Noise values in range [-1, 1]

**Advantages over Perlin:**
- No directional bias
- More uniform distribution
- Smoother appearance

**Example:**
```python
simplex_field = simplex(xg, yg, seed=42)
```

---

### 3. `worley(x, y, seed=0, metric="euclidean", num_cells=128)`
Cellular/Worley noise based on distance to nearest feature point.

**Parameters:**
- `x, y` (np.ndarray): Coordinate arrays
- `seed` (int): Random seed
- `metric` (str): Distance metric ("euclidean", "manhattan", "chebyshev")
- `num_cells` (int): Number of feature points

**Returns:**
- np.ndarray: Normalized distance to nearest cell [0, 1]

**Example:**
```python
# Create cellular/cracked earth pattern
cellular = worley(xg, yg, seed=42, metric="euclidean", num_cells=64)

# Create maze-like pattern with Chebyshev
maze = worley(xg, yg, seed=42, metric="chebyshev", num_cells=32)
```

---

### 4. `fbm(x, y, octaves=6, persistence=0.5, lacunarity=2.0, seed=0, noise_fn=None)`
Fractal Brownian Motion: stack multiple noise octaves for complex terrain.

**Parameters:**
- `x, y` (np.ndarray): Coordinate arrays
- `octaves` (int): Number of noise layers (more = more detail)
- `persistence` (float): Amplitude decay per octave (0-1)
  - 0.5 = classic FBM
  - Lower = smoother
  - Higher = more turbulent
- `lacunarity` (float): Frequency multiplier per octave (usually 2.0)
- `seed` (int): Base random seed
- `noise_fn` (callable): Noise function to use (perlin, simplex, worley)

**Returns:**
- np.ndarray: Layered noise in range [-1, 1]

**Examples:**
```python
# Classic FBM with Perlin
terrain = fbm(xg, yg, octaves=6, persistence=0.5, seed=42)

# Detailed Simplex FBM
detailed = fbm(xg, yg, octaves=8, persistence=0.55, 
               lacunarity=2.2, seed=42, noise_fn=simplex)

# Smooth terrain
smooth = fbm(xg, yg, octaves=3, persistence=0.4, seed=42)

# Turbulent terrain
turbulent = fbm(xg, yg, octaves=10, persistence=0.7, seed=42)

# Cellular terrain
cellular_terrain = fbm(xg, yg, octaves=4, persistence=0.5,
                       seed=42, noise_fn=worley)
```

**Parameter Guide:**
- Increase `octaves` for finer detail (more computation)
- Lower `persistence` smooths the result
- Higher `lacunarity` adds sharper variations
- Different `noise_fn` creates different aesthetics

---

### 5. `domain_warp(x, y, warp_strength=0.5, warp_octaves=4, seed=0, noise_fn=None, base_noise_fn=None)`
Domain warping: distort coordinates using one noise field, sample another at warped coords.

**Parameters:**
- `x, y` (np.ndarray): Coordinate arrays
- `warp_strength` (float): Amplitude of coordinate distortion
  - 0.0 = no warping
  - 0.5 = moderate distortion
  - 1.0+ = strong distortion
- `warp_octaves` (int): Octaves for the warp field FBM
- `seed` (int): Random seed
- `noise_fn` (callable): Noise for warping field (default: perlin)
- `base_noise_fn` (callable): Noise to sample at warped coords (default: perlin)

**Returns:**
- np.ndarray: Domain-warped noise [-1, 1]

**Creates:**
- Organic, twisted textures
- Realistic terrain with "flow"
- Natural-looking distortions

**Examples:**
```python
# Subtle warping
subtle = domain_warp(xg, yg, warp_strength=0.3, seed=42)

# Dramatic warping
dramatic = domain_warp(xg, yg, warp_strength=1.2, warp_octaves=6, seed=42)

# Warped Simplex
warped_simplex = domain_warp(xg, yg, warp_strength=0.6, seed=42,
                             noise_fn=perlin, base_noise_fn=simplex)

# Flow field
flow = domain_warp(xg, yg, warp_strength=0.8, warp_octaves=3, seed=42)
```

---

## Legacy Wrappers (Backward Compatible)

These functions maintain the original API with `width, height` parameters:

```python
# Grid-based versions
perlin_noise_2d(width, height, scale=1.0, seed=0, offset_x=0.0, offset_y=0.0)
fbm_noise_2d(width, height, octaves=6, lacunarity=2.0, persistence=0.5, 
             scale=1.0, seed=0, offset_x=0.0, offset_y=0.0, use_perlin=True)
domain_warp_noise_2d(width, height, warp_strength=0.5, scale=1.0, 
                     octaves=5, seed=0)
voronoi_noise_2d(width, height, num_points=32, seed=0, metric="euclidean", 
                 invert=False)
```

---

## Utility Functions

```python
sine_wave_2d(width, height, frequency_x=1.0, frequency_y=1.0, 
             phase=0.0, angle=0.0) -> np.ndarray

gaussian_peak_2d(width, height, cx=0.5, cy=0.5, sigma_x=0.2, 
                 sigma_y=0.2, amplitude=1.0, invert=False) -> np.ndarray

gradient_slope_2d(width, height, angle=0.0, low=0.0, high=1.0) -> np.ndarray

radial_distance_2d(width, height, cx=0.5, cy=0.5, power=1.0, 
                   invert=False) -> np.ndarray

ridged_noise_2d(width, height, octaves=6, lacunarity=2.0, 
                persistence=0.5, scale=1.0, seed=0, sharpness=1.0) -> np.ndarray
```

---

## Advanced Usage

### Combining Multiple Noise Functions

```python
# Blend Perlin and Simplex
perlin_layer = fbm(xg, yg, octaves=5, seed=100, noise_fn=perlin)
simplex_layer = fbm(xg, yg, octaves=5, seed=200, noise_fn=simplex)
blended = 0.6 * perlin_layer + 0.4 * simplex_layer
```

### Creating Complex Terrain

```python
# Multi-scale terrain
base = fbm(xg, yg, octaves=4, persistence=0.5, seed=42)
detail = fbm(xg, yg, octaves=6, persistence=0.5, seed=43)
terrain = 0.7 * base + 0.3 * detail

# Warped terrain with features
fbm_base = fbm(xg, yg, octaves=5, persistence=0.6, seed=42)
warped = domain_warp(xg, yg, warp_strength=0.4, seed=100)
composite = 0.8 * fbm_base + 0.2 * warped
```

### Organic Noise from Multiple Sources

```python
# Perlin base + Simplex detail + Worley features
base = fbm(xg, yg, octaves=4, seed=1, noise_fn=perlin)
detail = fbm(xg, yg, octaves=6, seed=2, noise_fn=simplex)
features = worley(xg/8, yg/8, seed=3, num_cells=32)

result = 0.5 * base + 0.3 * detail + 0.2 * features
```

---

## Determinism and Reproducibility

All functions are fully deterministic with seed control:

```python
# Same seed = same result
result1 = perlin(xg, yg, seed=42)
result2 = perlin(xg, yg, seed=42)
assert np.allclose(result1, result2)  # True

# Different seed = different result
result3 = perlin(xg, yg, seed=43)
assert not np.allclose(result1, result3)  # True
```

Seed derivation for FBM:
```
octave_0: seed + 0*1337
octave_1: seed + 1*1337
octave_2: seed + 2*1337
...
```

---

## Performance Characteristics

All functions are fully vectorized with NumPy:

| Function | 256×256 | 512×512 | 1024×1024 |
|----------|---------|---------|-----------|
| perlin | ~25ms | ~161ms | ~650ms |
| simplex | ~45ms | ~297ms | ~1200ms |
| worley (64 cells) | ~2s | ~16s | ~65s |
| fbm (4 octaves) | ~100ms | ~650ms | ~2.6s |
| domain_warp | ~150ms | ~1.0s | ~4.0s |

*Times approximate on modern CPU; no GPU acceleration*

---

## Key Features

✅ **Fully Vectorized** - No Python loops over pixels  
✅ **Deterministic** - Seed-based reproducibility  
✅ **Modular** - Mix and match noise functions  
✅ **Backward Compatible** - All legacy functions preserved  
✅ **Well-Tested** - Comprehensive test suite included  
✅ **Clean API** - Intuitive coordinate-based interface  
✅ **Production-Ready** - Handles edge cases and ranges  

---

## Common Patterns

### Heightmap Generation
```python
x = np.linspace(0, 10, 512)
y = np.linspace(0, 10, 512)
xg, yg = np.meshgrid(x, y)

# Method 1: Pure FBM
heightmap = fbm(xg, yg, octaves=8, persistence=0.5, seed=42)

# Method 2: Warped FBM (more organic)
heightmap = domain_warp(xg, yg, warp_strength=0.5, 
                        warp_octaves=4, seed=42)

# Normalize to [0, 1]
heightmap = (heightmap + 1) / 2
```

### Biome/Feature Generation
```python
# Moisture layer
moisture = fbm(xg, yg, octaves=5, persistence=0.6, seed=100)

# Temperature layer
temperature = domain_warp(xg, yg, warp_strength=0.4, seed=200)

# Feature probability
features = worley(xg/20, yg/20, seed=300, num_cells=16)

# Combine
biome = 0.4*moisture + 0.3*temperature + 0.3*features
```

### Texture Generation
```python
# Base texture
base = fbm(xg*2, yg*2, octaves=4, seed=42, noise_fn=simplex)

# Warped texture
warped = domain_warp(xg*2, yg*2, warp_strength=0.6, seed=100)

# Combined
texture = np.clip(0.7*base + 0.3*warped, 0, 1)
```

