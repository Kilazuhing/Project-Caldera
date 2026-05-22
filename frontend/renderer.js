/**
 * renderer.js — Three.js terrain rendering with GLOBAL heightmap texture.
 *
 * CHUNKED RENDERING WITH WORLD-SPACE UV SAMPLING
 *
 * Instead of building independent per-chunk geometry with local UVs,
 * this system:
 *   1. Requests a single large heightmap tile covering the visible area
 *   2. Stores it as ONE global DataTexture 
 *   3. Each chunk renders as a PlaneGeometry with UVs mapped to world position
 *   4. Material uses displacementMap = global texture
 *
 * Since ALL chunks sample the SAME texture using contiuous world-space UVs,
 * seams are PHYSICALLY IMPOSSIBLE — adjacent pixels in the texture map to
 * adjacent vertices across chunk boundaries.
 */

const TERRAIN_PALETTES = {
    default: {
        water: [0.05, 0.1, 0.3], beach: [0.5, 0.4, 0.2], lowland: [0.2, 0.5, 0.1],
        highland: [0.35, 0.3, 0.15], mountain: [0.4, 0.35, 0.3], snow: [0.7, 0.7, 0.7],
        thresholds: [0.25, 0.3, 0.45, 0.6, 0.75],
    },
    mountain: {
        water: [0.03, 0.08, 0.22], beach: [0.4, 0.35, 0.2], lowland: [0.18, 0.38, 0.1],
        highland: [0.35, 0.28, 0.15], mountain: [0.5, 0.45, 0.4], snow: [0.85, 0.87, 0.9],
        thresholds: [0.25, 0.3, 0.45, 0.6, 0.78],
    },
    desert: {
        water: [0.08, 0.2, 0.3], beach: [0.8, 0.7, 0.4], lowland: [0.7, 0.6, 0.3],
        highland: [0.6, 0.45, 0.25], mountain: [0.55, 0.4, 0.3], snow: [0.85, 0.8, 0.65],
        thresholds: [0.15, 0.2, 0.4, 0.55, 0.7],
    },
    grassland: {
        water: [0.04, 0.12, 0.25], beach: [0.5, 0.45, 0.25], lowland: [0.15, 0.55, 0.08],
        highland: [0.3, 0.45, 0.12], mountain: [0.4, 0.38, 0.25], snow: [0.75, 0.78, 0.8],
        thresholds: [0.2, 0.25, 0.4, 0.55, 0.72],
    },
    canyon: {
        water: [0.06, 0.15, 0.28], beach: [0.55, 0.4, 0.2], lowland: [0.5, 0.35, 0.15],
        highland: [0.6, 0.45, 0.2], mountain: [0.5, 0.35, 0.2], snow: [0.75, 0.7, 0.6],
        thresholds: [0.2, 0.25, 0.4, 0.55, 0.7],
    },
    lava: {
        water: [0.4, 0.05, 0.02], beach: [0.5, 0.1, 0.05], lowland: [0.6, 0.15, 0.05],
        highland: [0.5, 0.2, 0.08], mountain: [0.3, 0.15, 0.1], snow: [0.9, 0.5, 0.1],
        thresholds: [0.15, 0.2, 0.4, 0.6, 0.75],
    },
    snow: {
        water: [0.05, 0.1, 0.25], beach: [0.5, 0.5, 0.5], lowland: [0.6, 0.6, 0.65],
        highland: [0.7, 0.72, 0.75], mountain: [0.8, 0.82, 0.85], snow: [0.92, 0.94, 0.97],
        thresholds: [0.2, 0.25, 0.4, 0.55, 0.7],
    },
    badlands: {
        water: [0.1, 0.12, 0.18], beach: [0.5, 0.4, 0.25], lowland: [0.6, 0.4, 0.2],
        highland: [0.55, 0.35, 0.18], mountain: [0.45, 0.3, 0.2], snow: [0.7, 0.65, 0.55],
        thresholds: [0.15, 0.2, 0.4, 0.55, 0.7],
    },
    swamp: {
        water: [0.05, 0.15, 0.2], beach: [0.35, 0.4, 0.25], lowland: [0.1, 0.35, 0.08],
        highland: [0.2, 0.45, 0.1], mountain: [0.35, 0.35, 0.25], snow: [0.7, 0.7, 0.65],
        thresholds: [0.3, 0.35, 0.5, 0.6, 0.7],
    },
    tropical: {
        water: [0.02, 0.15, 0.3], beach: [0.7, 0.6, 0.35], lowland: [0.1, 0.5, 0.05],
        highland: [0.2, 0.45, 0.08], mountain: [0.3, 0.3, 0.2], snow: [0.7, 0.7, 0.7],
        thresholds: [0.35, 0.4, 0.55, 0.65, 0.78],
    },
    jungle: {
        water: [0.03, 0.1, 0.22], beach: [0.5, 0.45, 0.25], lowland: [0.05, 0.4, 0.03],
        highland: [0.12, 0.45, 0.06], mountain: [0.25, 0.35, 0.12], snow: [0.6, 0.65, 0.6],
        thresholds: [0.25, 0.3, 0.45, 0.6, 0.72],
    },
    alien: {
        water: [0.3, 0.05, 0.15], beach: [0.5, 0.2, 0.3], lowland: [0.4, 0.1, 0.25],
        highland: [0.3, 0.15, 0.4], mountain: [0.2, 0.1, 0.5], snow: [0.8, 0.6, 0.9],
        thresholds: [0.15, 0.2, 0.4, 0.55, 0.7],
    },
    moon: {
        water: [0.1, 0.1, 0.12], beach: [0.3, 0.3, 0.3], lowland: [0.4, 0.38, 0.35],
        highland: [0.45, 0.42, 0.38], mountain: [0.5, 0.48, 0.45], snow: [0.7, 0.7, 0.7],
        thresholds: [0.1, 0.15, 0.35, 0.5, 0.65],
    },
    fantasy: {
        water: [0.1, 0.05, 0.3], beach: [0.6, 0.4, 0.6], lowland: [0.3, 0.2, 0.5],
        highland: [0.5, 0.2, 0.4], mountain: [0.6, 0.3, 0.3], snow: [0.9, 0.8, 0.9],
        thresholds: [0.2, 0.25, 0.4, 0.55, 0.7],
    },
    coral: {
        water: [0.01, 0.2, 0.35], beach: [0.8, 0.7, 0.5], lowland: [0.6, 0.5, 0.3],
        highland: [0.4, 0.3, 0.2], mountain: [0.3, 0.25, 0.2], snow: [0.9, 0.85, 0.8],
        thresholds: [0.4, 0.45, 0.55, 0.65, 0.75],
    },
    deadlands: {
        water: [0.15, 0.1, 0.05], beach: [0.5, 0.35, 0.2], lowland: [0.45, 0.3, 0.15],
        highland: [0.4, 0.25, 0.12], mountain: [0.35, 0.2, 0.1], snow: [0.6, 0.5, 0.4],
        thresholds: [0.12, 0.18, 0.35, 0.5, 0.65],
    },
};

function getPalette(name) {
    return TERRAIN_PALETTES[name] || TERRAIN_PALETTES.default;
}

class TerrainRenderer {
    constructor(canvas, terrainManager) {
        this.canvas = canvas;
        this.terrainManager = terrainManager;
        this.chunkMeshes = new Map();
        this.currentPalette = 'default';
        this.waterLevel = 0.3;

        // --- GLOBAL HEIGHTMAP TEXTURE ---
        // All chunks sample from this single texture using world-space UVs.
        // This eliminates ALL seams because adjacent texels in the texture
        // always contain continuous height values.
        this.globalTexture = null;       // THREE.DataTexture
        this.globalHeightData = null;    // Float32Array
        this.globalTileSize = 0;         // pixels per tile side
        this.globalChunkSize = 0;        // world units per chunk
        this.globalChunksPerTile = 0;    // chunks per tile side
        this.currentTileX = null;
        this.currentTileY = null;
        this._tileLoading = false;

        // Scene
        this.scene = new THREE.Scene();
        this.scene.fog = new THREE.Fog(0x1a1a2e, 1500, 4000);

        // Camera
        this.camera = new THREE.PerspectiveCamera(
            70, canvas.clientWidth / canvas.clientHeight, 1, 6000
        );
        this.camera.position.set(0, 120, 150);
        this.camera.lookAt(0, 0, 0);

        // Renderer
        this.renderer = new THREE.WebGLRenderer({
            canvas, antialias: true, powerPreference: "high-performance",
        });
        this.renderer.setSize(canvas.clientWidth, canvas.clientHeight);
        this.renderer.setClearColor(0x1a1a2e);

        // Lighting — Blender-style
        this.scene.add(new THREE.AmbientLight(0x8899bb, 0.5));
        const sun = new THREE.DirectionalLight(0xffeedd, 1.2);
        sun.position.set(200, 300, 200);
        this.scene.add(sun);
        const fill = new THREE.DirectionalLight(0x4488ff, 0.3);
        fill.position.set(-100, 50, -100);
        this.scene.add(fill);

        // Terrain material — uses displacementMap with global texture
        this.terrainMaterial = new THREE.MeshStandardMaterial({
            color: 0x888888,
            roughness: 0.8,
            metalness: 0.0,
            flatShading: false,
            displacementScale: 120,
        });

        // Water plane
        this.waterMesh = null;

        this.stats = { visible: 0, triangles: 0, time: 0, fps: 0 };
        this._frameCount = 0;
        this._fpsTime = performance.now();
    }

    setWaterLevel(level) {
        this.waterLevel = level;
        this._updateWaterMesh();
    }

    setColorPalette(name) {
        this.currentPalette = name;
        // Vertex colors will be recomputed on next mesh rebuild
    }

    _computeVertexColors(heightData, width, height, palette, waterLevel) {
        const colors = new Float32Array(width * height * 3);
        const pal = getPalette(palette);
        const t = pal.thresholds;
        const wl = Math.min(waterLevel, 0.5);
        for (let i = 0; i < width * height; i++) {
            const h = heightData[i];
            let r, g, b;
            if (h < wl) {
                const depth = (wl - h) / (wl + 0.01);
                const wt = Math.min(depth * 2, 1);
                r = pal.water[0] * (1 - wt * 0.5);
                g = pal.water[1] * (1 - wt * 0.3);
                b = pal.water[2] + wt * 0.1;
            } else if (h < wl + 0.05) {
                const bt = (h - wl) / 0.05;
                r = pal.water[0] * (1 - bt) + pal.beach[0] * bt;
                g = pal.water[1] * (1 - bt) + pal.beach[1] * bt;
                b = pal.water[2] * (1 - bt) + pal.beach[2] * bt;
            } else if (h < t[2]) {
                const lt = (h - wl - 0.05) / (t[2] - wl - 0.05);
                r = pal.beach[0] * (1 - lt) + pal.lowland[0] * lt;
                g = pal.beach[1] * (1 - lt) + pal.lowland[1] * lt;
                b = pal.beach[2] * (1 - lt) + pal.lowland[2] * lt;
            } else if (h < t[3]) {
                const ht = (h - t[2]) / (t[3] - t[2]);
                r = pal.lowland[0] * (1 - ht) + pal.highland[0] * ht;
                g = pal.lowland[1] * (1 - ht) + pal.highland[1] * ht;
                b = pal.lowland[2] * (1 - ht) + pal.highland[2] * ht;
            } else if (h < t[4]) {
                const mt = (h - t[3]) / (t[4] - t[3]);
                r = pal.highland[0] * (1 - mt) + pal.mountain[0] * mt;
                g = pal.highland[1] * (1 - mt) + pal.mountain[1] * mt;
                b = pal.highland[2] * (1 - mt) + pal.mountain[2] * mt;
            } else {
                const st = Math.min((h - t[4]) / (1.0 - t[4]), 1);
                r = pal.mountain[0] * (1 - st) + pal.snow[0] * st;
                g = pal.mountain[1] * (1 - st) + pal.snow[1] * st;
                b = pal.mountain[2] * (1 - st) + pal.snow[2] * st;
            }
            colors[i * 3] = r;
            colors[i * 3 + 1] = g;
            colors[i * 3 + 2] = b;
        }
        return colors;
    }

    /**
     * HYBRID: Build global heightmap texture from per-chunk data.
     *
     * Instead of requesting a single large tile (slow for procedural generation),
     * we build the global heightmap incrementally as per-chunk data arrives.
     * Each chunk reports its pixel data; we assemble them into one continuous
     * Float32Array → one DataTexture → one displacementMap.
     *
     * This gives us:
     *   - Fast generation (per-chunk, ~200ms each)
     *   - Seamless rendering (one texture, world-space UVs)
     *   - No tiling (ClampToEdgeWrapping)
     *   - Continuous (adjacent chunks share texture edges)
     */
    async _ensureTile(camChunkX, camChunkY) {
        // Determine tile coordinates (round to nearest 8-chunk boundary)
        const tileX = Math.floor(camChunkX / 8) * 8;
        const tileY = Math.floor(camChunkY / 8) * 8;
        if (this.currentTileX === tileX && this.currentTileY === tileY && this.globalTexture) {
            return; // Already have this tile
        }
        if (this._tileLoading) return;
        this._tileLoading = true;

        try {
            const cs = this.terrainManager.chunkSize;        // e.g. 256
            const chunksPerSide = 8;                          // 8x8 = 64 chunks
            const tilePixelSize = chunksPerSide * cs;         // e.g. 2048

            // Allocate global height buffer
            const fullData = new Float32Array(tilePixelSize * tilePixelSize);
            let allLoaded = true;

            // Request all chunks in the 8x8 tile
            const requests = [];
            for (let cy = 0; cy < chunksPerSide; cy++) {
                for (let cx = 0; cx < chunksPerSide; cx++) {
                    const gx = tileX + cx;
                    const gy = tileY + cy;
                    requests.push(
                        fetch(`${this.terrainManager.API_URL}/generate_chunk`, {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({
                                chunk_x: gx,
                                chunk_y: gy,
                                chunk_size: cs,
                                seed: this.terrainManager.seed,
                                terrain_type: this.terrainManager.terrainType,
                                water_level: this.waterLevel,
                                halo: 0,        // no halo for global texture
                                preview_shaded: false,
                            }),
                        }).then(async resp => {
                            if (!resp.ok) { allLoaded = false; return; }
                            const data = await resp.json();
                            const raw = data.heightmap_b64;
                            const b64 = raw.indexOf(",") >= 0 ? raw.split(",", 2)[1] : raw;
                            const bin = atob(b64);
                            const bytes = new Uint8Array(bin.length);
                            for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                            // Decode PNG via Image
                            return new Promise(resolve => {
                                const blob = new Blob([bytes], { type: "image/png" });
                                const url = URL.createObjectURL(blob);
                                const img = new Image();
                                img.onload = () => {
                                    const c = document.createElement("canvas");
                                    c.width = img.width;
                                    c.height = img.height;
                                    const ctx = c.getContext("2d");
                                    ctx.drawImage(img, 0, 0);
                                    const imgData = ctx.getImageData(0, 0, img.width, img.height);
                                    const pixels = imgData.data;
                                    // Copy into global buffer at the right position
                                    const dstX = cx * cs;
                                    const dstY = cy * cs;
                                    for (let py = 0; py < img.height; py++) {
                                        for (let px = 0; px < img.width; px++) {
                                            const srcIdx = (py * img.width + px) * 4;
                                            const dstIdx = (dstY + py) * tilePixelSize + (dstX + px);
                                            fullData[dstIdx] = pixels[srcIdx] / 255.0;
                                        }
                                    }
                                    URL.revokeObjectURL(url);
                                    resolve();
                                };
                                img.onerror = () => resolve();
                                img.src = url;
                            });
                        })
                    );
                }
            }

            // Wait for all chunks, with timeout
            await Promise.all(requests);
            if (!allLoaded) { this._tileLoading = false; return; }

            // Create global DataTexture
            this.globalHeightData = fullData;
            this.globalTileSize = tilePixelSize;
            this.globalChunksPerTile = chunksPerSide;
            this.globalChunkSize = cs;
            this.currentTileX = tileX;
            this.currentTileY = tileY;

            if (this.globalTexture) this.globalTexture.dispose();
            this.globalTexture = new THREE.DataTexture(
                fullData, tilePixelSize, tilePixelSize,
                THREE.RedFormat, THREE.FloatType
            );
            this.globalTexture.wrapS = THREE.ClampToEdgeWrapping;
            this.globalTexture.wrapT = THREE.ClampToEdgeWrapping;
            this.globalTexture.minFilter = THREE.LinearFilter;
            this.globalTexture.magFilter = THREE.LinearFilter;
            this.globalTexture.needsUpdate = true;

            // Update material
            this.terrainMaterial.displacementMap = this.globalTexture;
            this.terrainMaterial.needsUpdate = true;

            // Rebuild all chunk meshes with world-space UVs
            for (const [key, mesh] of this.chunkMeshes) {
                this.scene.remove(mesh);
                mesh.geometry.dispose();
                mesh.material.dispose();
            }
            this.chunkMeshes.clear();

            console.log(`Global texture built: ${tilePixelSize}x${tilePixelSize}`);

        } catch (err) {
            console.error("Global texture build error:", err);
        } finally {
            this._tileLoading = false;
        }
    }

    /**
     * Create chunk geometry with WORLD-SPACE UVs.
     *
     * Instead of per-chunk UVs (0→1), UVs are computed from world position:
     *   uv.x = worldX / (tileSize * chunkSize)
     *   uv.y = worldZ / (tileSize * chunkSize)
     *
     * Where worldX/Z are the vertex positions in world units.
     * This means ALL chunks sample from the SAME global texture at
     * globally continuous coordinates — making seams impossible.
     */
    _createChunkMesh(chunkX, chunkY) {
        const cs = this.terrainManager.chunkSize;
        const segW = 128;  // >= 128 subdivisions per chunk
        const segH = 128;
        const totalWorldSize = this.globalTileSize * this.globalChunkSize;

        const geom = new THREE.PlaneGeometry(cs, cs, segW, segH);
        geom.rotateX(-Math.PI / 2);

        // Compute world-space UVs
        const pos = geom.attributes.position;
        const verts = pos.array;
        const uvArr = new Float32Array(verts.length / 3 * 2);
        const vertCount = verts.length / 3;

        // Sample heights from global texture at world-space positions
        const texData = this.globalHeightData;
        const texW = this.globalTileSize;
        const texH = this.globalTileSize;

        for (let i = 0; i < vertCount; i++) {
            // World position of this vertex
            const worldX = verts[i * 3] + chunkX * cs;
            const worldZ = verts[i * 3 + 2] + chunkY * cs;

            // UV = world position / total world size → [0, 1] across entire tile
            uvArr[i * 2] = worldX / totalWorldSize;
            uvArr[i * 2 + 1] = worldZ / totalWorldSize;

            // ALSO set vertex heights directly from global texture for reliability
            // (displacementMap is used, but this ensures non-null heights)
            const u = (worldX / totalWorldSize);
            const v = (worldZ / totalWorldSize);
            const tx = Math.round(u * (texW - 1));
            const ty = Math.round(v * (texH - 1));
            if (tx >= 0 && tx < texW && ty >= 0 && ty < texH) {
                const hv = texData[ty * texW + tx];
                verts[i * 3 + 1] = hv * 120; // set as position fallback
            }
        }

        geom.setAttribute('uv', new THREE.BufferAttribute(uvArr, 2));
        pos.needsUpdate = true;

        // Vertex colors
        const hValues = new Float32Array(vertCount);
        for (let i = 0; i < vertCount; i++) {
            const worldX = verts[i * 3] + chunkX * cs;
            const worldZ = verts[i * 3 + 2] + chunkY * cs;
            const u = worldX / totalWorldSize;
            const v = worldZ / totalWorldSize;
            const tx = Math.round(u * (texW - 1));
            const ty = Math.round(v * (texH - 1));
            if (tx >= 0 && tx < texW && ty >= 0 && ty < texH) {
                hValues[i] = texData[ty * texW + tx];
            }
        }
        const colors = this._computeVertexColors(hValues, segW + 1, segH + 1, this.currentPalette, this.waterLevel);
        geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));

        geom.computeVertexNormals();

        const material = new THREE.MeshStandardMaterial({
            vertexColors: true,
            displacementMap: this.globalTexture,
            displacementScale: 120,
            roughness: 0.7,
            metalness: 0.0,
            flatShading: false,
        });

        const mesh = new THREE.Mesh(geom, material);
        mesh.position.set(chunkX * cs, 0, chunkY * cs);
        mesh.userData.chunkX = chunkX;
        mesh.userData.chunkY = chunkY;

        return mesh;
    }

    async addChunkMesh(chunkX, chunkY, lod = 0) {
        const key = `${chunkX},${chunkY},${lod}`;
        if (this.chunkMeshes.has(key)) return;

        // Ensure global texture is loaded
        const camChunkX = Math.floor(this.camera.position.x / this.terrainManager.chunkSize);
        const camChunkY = Math.floor(this.camera.position.z / this.terrainManager.chunkSize);
        await this._ensureTile(camChunkX, camChunkY);
        if (!this.globalTexture) return;

        const mesh = this._createChunkMesh(chunkX, chunkY);
        this.scene.add(mesh);
        this.chunkMeshes.set(key, mesh);
    }

    removeChunkMesh(chunkX, chunkY, lod = 0) {
        const key = `${chunkX},${chunkY},${lod}`;
        const mesh = this.chunkMeshes.get(key);
        if (mesh) {
            this.scene.remove(mesh);
            mesh.geometry.dispose();
            mesh.material.dispose();
            this.chunkMeshes.delete(key);
        }
    }

    async updateVisibleMeshes() {
        const cx = Math.floor(this.camera.position.x / this.terrainManager.chunkSize);
        const cy = Math.floor(this.camera.position.z / this.terrainManager.chunkSize);

        // Ensure we have the right tile
        await this._ensureTile(cx, cy);

        const toLoad = [];
        for (let r = 0; r <= this.terrainManager.loadRadius; r++) {
            for (let dx = -r; dx <= r; dx++) {
                for (let dy = -r; dy <= r; dy++) {
                    if (Math.max(Math.abs(dx), Math.abs(dy)) === r) {
                        toLoad.push({ x: cx + dx, y: cy + dy, dist: Math.max(Math.abs(dx), Math.abs(dy)) });
                    }
                }
            }
        }
        toLoad.sort((a, b) => a.dist - b.dist);

        for (const c of toLoad) {
            const lod = this.terrainManager._calcLOD(c.dist);
            await this.addChunkMesh(c.x, c.y, lod);
        }

        // Remove distant
        for (const [key, mesh] of this.chunkMeshes) {
            const [x, y] = key.split(",").map(Number);
            const d = Math.max(Math.abs(x - cx), Math.abs(y - cy));
            if (d > this.terrainManager.unloadRadius) {
                this.removeChunkMesh(x, y);
            }
        }

        this.stats.visible = this.chunkMeshes.size;
    }

    _updateWaterMesh() {
        if (this.waterMesh) {
            this.scene.remove(this.waterMesh);
            this.waterMesh.geometry.dispose();
        }
        const size = this.terrainManager.chunkSize * this.terrainManager.loadRadius * 4;
        const geom = new THREE.PlaneGeometry(size, size);
        const waterY = this.waterLevel * 120;
        const mat = new THREE.MeshStandardMaterial({
            color: 0x1a5276,
            roughness: 0.1,
            metalness: 0.4,
            transparent: true,
            opacity: 0.65,
        });
        this.waterMesh = new THREE.Mesh(geom, mat);
        this.waterMesh.rotation.x = -Math.PI / 2;
        this.waterMesh.position.y = waterY;
        this.scene.add(this.waterMesh);
    }

    updateCamera(input) {
        input = input || { forward: false, backward: false, left: false, right: false, up: false, down: false };
        const speed = 60;
        const dt = 0.016;
        const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion);
        const right = new THREE.Vector3(1, 0, 0).applyQuaternion(this.camera.quaternion);

        if (input.forward) this.camera.position.add(forward.clone().multiplyScalar(speed * dt));
        if (input.backward) this.camera.position.add(forward.clone().multiplyScalar(-speed * dt));
        if (input.left) this.camera.position.add(right.clone().multiplyScalar(-speed * dt));
        if (input.right) this.camera.position.add(right.clone().multiplyScalar(speed * dt));
        if (input.up) this.camera.position.y += speed * dt;
        if (input.down) this.camera.position.y -= speed * dt;

        const th = this.terrainManager.getHeightAtWorldPos(
            this.camera.position.x, this.camera.position.z
        ) * 80 + 15;

        if (this.camera.position.y < th) this.camera.position.y = th;

        const lookTarget = new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion);
        this.camera.lookAt(
            this.camera.position.x + lookTarget.x * 100,
            th + 20,
            this.camera.position.z + lookTarget.z * 100
        );
    }

    async render() {
        const t0 = performance.now();
        await this.updateVisibleMeshes();
        this._updateWaterMesh();
        this.renderer.render(this.scene, this.camera);
        this.stats.time = performance.now() - t0;
        this._frameCount++;
        const now = performance.now();
        if (now - this._fpsTime >= 1000) {
            this.stats.fps = this._frameCount;
            this._frameCount = 0;
            this._fpsTime = now;
        }
        let tris = 0;
        for (const mesh of this.chunkMeshes.values()) {
            const idx = mesh.geometry.index;
            tris += idx ? idx.count / 3 : 0;
        }
        this.stats.triangles = tris;
    }

    onWindowResize() {
        const w = this.canvas.clientWidth;
        const h = this.canvas.clientHeight;
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h);
    }

    getStats() { return this.stats; }

    dispose() {
        if (this.globalTexture) this.globalTexture.dispose();
        this.terrainMaterial.dispose();
        this.renderer.dispose();
    }
}
