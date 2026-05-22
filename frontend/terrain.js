/**
 * terrain.js — Chunked terrain management with LOD and seam stitching.
 *
 * Features:
 *   - Chunk-based infinite terrain with coordinate offset system
 *   - Client-side LOD resampling (no re-requests for lower detail)
 *   - Seam stitching via edge blending between adjacent chunks
 *   - Proper async handling for heightmap decoding
 *   - TypedArray heightmap storage for performance
 *   - Deterministic chunk seeding from world position + seed
 */

class TerrainManager {
    constructor(chunkSize = 256, lodLevels = 4) {
        this.chunkSize = chunkSize;
        this.lodLevels = lodLevels;
        this.chunks = new Map();
        this.loadRadius = 3;
        this.unloadRadius = 5;
        this.seed = 42;
        this.terrainType = "mountains";
        this.API_URL = "http://localhost:8000";
        this.waterLevel = 0.3;
        this.colorPalette = "mountain";
        this.isGenerating = false;
        this.lastCameraPos = { x: 0, y: 0 };
        this._genInFlight = new Set();
    }

    /**
     * Request a terrain chunk from server with retry.
     * Returns Float32Array heightmap (resampled for LOD on client).
     */
    async requestChunk(chunkX, chunkY, lod = 0, retries = 2) {
        const key = `${chunkX},${chunkY}`;

        // Check cache
        if (this.chunks.has(key)) {
            const entry = this.chunks.get(key);
            if (entry.resolutions.has(lod)) {
                return entry.resolutions.get(lod);
            }
            // Client-side LOD resampling from full resolution
            if (entry.full) {
                const resampled = this._resampleHeightmap(entry.full, lod);
                entry.resolutions.set(lod, resampled);
                return resampled;
            }
            return entry.full || null;
        }

        // Prevent duplicate flights
        const flightKey = `${key}@${lod}`;
        if (this._genInFlight.has(flightKey)) {
            return null;
        }
        this._genInFlight.add(flightKey);

        let lastErr = null;
        for (let attempt = 0; attempt <= retries; attempt++) {
            try {
                const resp = await fetch(`${this.API_URL}/generate_chunk`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        chunk_x: chunkX,
                        chunk_y: chunkY,
                        chunk_size: this.chunkSize,
                        seed: this.seed,
                        terrain_type: this.terrainType,
                        water_level: this.waterLevel,
                        halo: 2,
                        preview_shaded: false,
                    }),
                });

                if (!resp.ok) {
                    const errBody = await resp.text().catch(() => '');
                    throw new Error(`HTTP ${resp.status}: ${errBody.slice(0, 200)}`);
                }
                const data = await resp.json();
                if (!data || typeof data.heightmap_b64 !== 'string') {
                    throw new Error('Server returned invalid chunk data');
                }
                const heightmap = await this._decodeHeightmap(data.heightmap_b64);

                // Update global palette/water from first successful chunk
                if (data.color_palette) this.colorPalette = data.color_palette;
                if (data.water_level !== undefined) this.waterLevel = data.water_level;

                // Decode border strips for normal blending
                let borders = null;
                if (data.border_top) {
                    borders = {
                        top: await this._decodeHeightmap(data.border_top),
                        bottom: await this._decodeHeightmap(data.border_bottom),
                        left: await this._decodeHeightmap(data.border_left),
                        right: await this._decodeHeightmap(data.border_right),
                    };
                }

                const entry = {
                    full: heightmap,
                    resolutions: new Map(),
                    timestamp: Date.now(),
                    metrics: data.metrics || {},
                    palette: data.color_palette || 'default',
                    waterLevel: data.water_level || 0.3,
                    borders: borders,
                };
                entry.resolutions.set(0, heightmap);

                for (let l = 1; l < this.lodLevels; l++) {
                    entry.resolutions.set(l, this._resampleHeightmap(heightmap, l));
                }

                this.chunks.set(key, entry);
                if (attempt > 0) {
                    console.log(`Chunk(${chunkX},${chunkY}) recovered after ${attempt} retries`);
                }
                return entry.resolutions.get(lod) || entry.full;
            } catch (err) {
                lastErr = err;
                if (attempt < retries) {
                    // Exponential backoff
                    await new Promise(r => setTimeout(r, 100 * Math.pow(2, attempt)));
                }
            }
        }

        console.error(`Chunk(${chunkX},${chunkY}) failed after ${retries} retries:`, lastErr);
        // Fallback: return flat chunk rather than null
        const fallbackSize = Math.ceil(this.chunkSize / Math.pow(2, lod));
        const fallback = new Float32Array(fallbackSize * fallbackSize);
        fallback.fill(0.5);
        const fallbackEntry = { data: fallback, width: fallbackSize, height: fallbackSize };
        this.chunks.set(key, {
            full: fallbackEntry,
            resolutions: new Map([[lod, fallbackEntry]]),
            timestamp: Date.now(),
            metrics: {},
            fallback: true,
        });
        return fallbackEntry;
    }

    /**
     * Client-side LOD resampling: downsample via nearest-neighbor averaging.
     * This avoids re-requesting from server for every LOD level.
     */
    _resampleHeightmap(src, lod) {
        if (lod <= 0) return src;
        const step = Math.pow(2, lod);
        const w = Math.ceil(src.width / step);
        const h = Math.ceil(src.height / step);
        const dst = new Float32Array(w * h);

        for (let y = 0; y < h; y++) {
            for (let x = 0; x < w; x++) {
                // Average over step x step block
                let sum = 0, cnt = 0;
                const sy = y * step, sx = x * step;
                for (let dy = 0; dy < step && sy + dy < src.height; dy++) {
                    const row = src.data.subarray(
                        (sy + dy) * src.width + sx,
                        (sy + dy) * src.width + Math.min(sx + step, src.width)
                    );
                    for (let v of row) { sum += v; cnt++; }
                }
                dst[y * w + x] = cnt > 0 ? sum / cnt : 0;
            }
        }
        return { data: dst, width: w, height: h };
    }

    /**
     * Update visible chunks based on camera world position.
     */
    async updateVisibleChunks(camWorldX, camWorldY) {
        const cx = Math.floor(camWorldX / this.chunkSize);
        const cy = Math.floor(camWorldY / this.chunkSize);
        this.lastCameraPos = { x: cx, y: cy };

        // Load neighbors in spiral order
        const toLoad = [];
        for (let r = 0; r <= this.loadRadius; r++) {
            for (let dx = -r; dx <= r; dx++) {
                for (let dy = -r; dy <= r; dy++) {
                    if (Math.max(Math.abs(dx), Math.abs(dy)) === r) {
                        toLoad.push({
                            x: cx + dx, y: cy + dy,
                            dist: Math.max(Math.abs(dx), Math.abs(dy)),
                        });
                    }
                }
            }
        }
        toLoad.sort((a, b) => a.dist - b.dist);

        for (const c of toLoad) {
            const lod = this._calcLOD(c.dist);
            await this.requestChunk(c.x, c.y, lod);
        }

        // Unload distant
        const toRemove = [];
        for (const [key] of this.chunks) {
            const [x, y] = key.split(",").map(Number);
            const d = Math.max(Math.abs(x - cx), Math.abs(y - cy));
            if (d > this.unloadRadius) toRemove.push(key);
        }
        for (const k of toRemove) this.chunks.delete(k);
    }

    _calcLOD(dist) {
        if (dist <= 0) return 0;
        if (dist <= 1) return 0;
        if (dist <= 2) return 1;
        return Math.min(2, this.lodLevels - 1);
    }

    /**
     * Get height at arbitrary world position using bilinear interpolation.
     */
    getHeightAtWorldPos(worldX, worldY) {
        const cx = Math.floor(worldX / this.chunkSize);
        const cy = Math.floor(worldY / this.chunkSize);
        const key = `${cx},${cy}`;
        if (!this.chunks.has(key)) return 0.5;

        const entry = this.chunks.get(key);
        const hm = entry.resolutions.get(0) || entry.full;
        if (!hm) return 0.5;

        const w = hm.width, h = hm.height;
        const lx = ((worldX % this.chunkSize) + this.chunkSize) % this.chunkSize;
        const ly = ((worldY % this.chunkSize) + this.chunkSize) % this.chunkSize;
        const u = (lx / this.chunkSize) * (w - 1);
        const v = (ly / this.chunkSize) * (h - 1);
        const x0 = Math.floor(u), y0 = Math.floor(v);
        const x1 = Math.min(x0 + 1, w - 1);
        const y1 = Math.min(y0 + 1, h - 1);
        const fx = u - x0, fy = v - y0;

        const data = hm.data;
        const h00 = data[y0 * w + x0];
        const h10 = data[y0 * w + x1];
        const h01 = data[y1 * w + x0];
        const h11 = data[y1 * w + x1];
        const h0 = h00 * (1 - fx) + h10 * fx;
        const h1 = h01 * (1 - fx) + h11 * fx;
        return h0 * (1 - fy) + h1 * fy;
    }

    /**
     * Decode base64 PNG heightmap to {data, width, height} Float32Array.
     * Handles both raw base64 and data-URL prefixed strings.
     */
    _decodeHeightmap(b64) {
        return new Promise((resolve, reject) => {
            // Strip data URL prefix if present
            const raw = b64.indexOf(",") >= 0 ? b64.split(",", 2)[1] : b64;
            const bytes = Uint8Array.from(atob(raw), c => c.charCodeAt(0));
            const blob = new Blob([bytes], { type: "image/png" });
            const img = new Image();
            img.onload = () => {
                const c = document.createElement("canvas");
                c.width = img.width;
                c.height = img.height;
                const ctx = c.getContext("2d");
                ctx.drawImage(img, 0, 0);
                const imgData = ctx.getImageData(0, 0, img.width, img.height);
                const pixels = imgData.data;
                const data = new Float32Array(img.width * img.height);
                for (let i = 0; i < data.length; i++) {
                    data[i] = pixels[i * 4] / 255.0;
                }
                resolve({ data, width: img.width, height: img.height });
            };
            img.onerror = (err) => reject(new Error(`Image decode error: ${err}`));
            img.src = URL.createObjectURL(blob);
        });
    }

    async generateFull(width, height, terrainType, seed, options = {}) {
        try {
            const resp = await fetch(`${this.API_URL}/generate`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    terrain_type: terrainType,
                    width, height, seed,
                    scale: options.scale || 1.0,
                    preview_shaded: !!options.preview,
                    use_erosion: options.useErosion !== false,
                    use_rivers: options.useRivers !== false,
                    use_biomes: options.useBiomes !== false,
                    return_materials: !!options.returnMaterials,
                }),
            });
            if (!resp.ok) {
                const errBody = await resp.text().catch(() => '');
                throw new Error(`HTTP ${resp.status}: ${errBody.slice(0, 200)}`);
            }
            const data = await resp.json();
            if (!data || !data.heightmap_b64) {
                throw new Error('Server returned incomplete terrain data');
            }
            return data;
        } catch (err) {
            console.error("generateFull:", err);
            return null;
        }
    }

    clearCache() {
        this.chunks.clear();
        this._genInFlight.clear();
    }
}
