/**
 * editor.js — Terrain stamp editor frontend.
 *
 * Workflow:
 *   1. Load heightmap → local THREE.Texture displacement
 *   2. Paint selection mask
 *   3. Generate Preview → backend returns tinted overlay (uncommitted)
 *   4. Regenerate / Adjust height offset/scale
 *   5. Confirm Stamp → blends with boundary feathering
 */

class TerrainEditor {
    constructor(terrainManager, renderer) {
        this.terrainManager = terrainManager;
        this.renderer = renderer;
        this.API_URL = terrainManager.API_URL || "http://localhost:8000";
        this._loadedTexture = null;
        this._loadedImage = null;
        this._heightScale = 1.0;
        this._heightOffset = 0.0;
        this._verticalExaggeration = 120;
        this.brushMode = "rect";
        this.brushSize = 30;
        this.seed = 42;
        this.strength = 1.0;
        this.featherRadius = 25;
        this.waterLevel = 0.3;
        this.terrainType = "mountains";

        // Canvas overlay for mask painting
        this._maskCanvas = null;
        this._maskCtx = null;
        this._isPainting = false;
        this._maskData = null; // ImageData cache

        // Preview state
        this._previewB64 = null;
        this._hasPreview = false;
    }

    /**
     * Load a heightmap image as a THREE.Texture for displacement.
     */
    loadHeightmap(file) {
        return new Promise((resolve, reject) => {
            if (!file || !file.type.match(/(png|jpeg|jpg|bmp|tiff|webp)/i)) {
                reject(new Error("Please select a supported image (PNG, JPEG, BMP, TIFF, WEBP)"));
                return;
            }

            const reader = new FileReader();
            reader.onload = (event) => {
                const img = new Image();
                img.onload = () => {
                    const loader = new THREE.TextureLoader();
                    const texture = loader.load(event.target.result);
                    texture.wrapS = THREE.ClampToEdgeWrapping;
                    texture.wrapT = THREE.ClampToEdgeWrapping;
                    texture.minFilter = THREE.LinearFilter;
                    texture.magFilter = THREE.LinearFilter;

                    this._loadedTexture = texture;
                    this._loadedImage = img;
                    this._loadedImageData = event.target.result;

                    // Destroy old editor mesh
                    const editorMesh = this.renderer.scene.children.find(
                        c => c.userData && c.userData.isEditorMesh
                    );
                    if (editorMesh) {
                        this.renderer.scene.remove(editorMesh);
                        editorMesh.geometry.dispose();
                        editorMesh.material.dispose();
                    }

                    // Rebuild mesh with the new texture
                    this._buildEditorMesh();

                    // Create mask canvas overlay
                    this._createMaskCanvas(img.width, img.height);

                    resolve({ width: img.width, height: img.height });
                };
                img.onerror = () => reject(new Error("Failed to decode image"));
                img.src = event.target.result;
            };
            reader.onerror = () => reject(new Error("Failed to read file"));
            reader.readAsDataURL(file);
        });
    }

    _buildEditorMesh() {
        if (!this._loadedTexture) return;
        const w = this._loadedImage.width;
        const h = this._loadedImage.height;
        const geo = new THREE.PlaneGeometry(w * 0.5, h * 0.5, w - 1, h - 1);
        const mat = new THREE.MeshStandardMaterial({
            map: this.renderer._genColorMap ? null : undefined,
            displacementMap: this._loadedTexture,
            displacementScale: this._heightScale * this._verticalExaggeration,
            color: 0xcccccc,
            roughness: 0.7,
            metalness: 0.1,
            wireframe: false,
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.rotation.x = -Math.PI / 2;
        mesh.userData.isEditorMesh = true;
        this.renderer.scene.add(mesh);
        this._editorMesh = mesh;
    }

    _createMaskCanvas(imgW, imgH) {
        // Remove old mask canvas
        document.getElementById("mask-canvas")?.remove();

        const canvas = document.createElement("canvas");
        canvas.id = "mask-canvas";
        canvas.width = imgW;
        canvas.height = imgH;

        // Position overlay on the 3D viewport
        const container = document.getElementById("canvas-container") || document.body;
        const rect = container.getBoundingClientRect();
        canvas.style.position = "absolute";
        canvas.style.top = rect.top + "px";
        canvas.style.left = rect.left + "px";
        canvas.style.width = rect.width + "px";
        canvas.style.height = rect.height + "px";
        canvas.style.pointerEvents = "auto";
        canvas.style.opacity = "0.4";
        canvas.style.cursor = "crosshair";
        canvas.style.zIndex = "10";
        container.appendChild(canvas);

        const ctx = canvas.getContext("2d");
        ctx.fillStyle = "black";
        ctx.fillRect(0, 0, imgW, imgH);
        this._maskCanvas = canvas;
        this._maskCtx = ctx;
        this._maskData = null;

        // Mouse handlers
        canvas.addEventListener("mousedown", (e) => {
            this._isPainting = true;
            this._paintAt(e);
        });
        canvas.addEventListener("mousemove", (e) => {
            if (this._isPainting) this._paintAt(e);
        });
        canvas.addEventListener("mouseup", () => { this._isPainting = false; });
        canvas.addEventListener("mouseleave", () => { this._isPainting = false; });

        // Resize handler
        const resize = () => {
            const r = container.getBoundingClientRect();
            canvas.style.top = r.top + "px";
            canvas.style.left = r.left + "px";
            canvas.style.width = r.width + "px";
            canvas.style.height = r.height + "px";
        };
        window.addEventListener("resize", resize);
    }

    _paintAt(e) {
        if (!this._maskCanvas || !this._maskCtx) return;
        const rect = this._maskCanvas.getBoundingClientRect();
        const scaleX = this._maskCanvas.width / rect.width;
        const scaleY = this._maskCanvas.height / rect.height;
        const x = (e.clientX - rect.left) * scaleX;
        const y = (e.clientY - rect.top) * scaleY;
        const ctx = this._maskCtx;

        if (this.brushMode === "rect") {
            ctx.fillStyle = "white";
            ctx.fillRect(x - this.brushSize / 2, y - this.brushSize / 2, this.brushSize, this.brushSize);
        } else if (this.brushMode === "circle") {
            ctx.beginPath();
            ctx.arc(x, y, this.brushSize / 2, 0, Math.PI * 2);
            ctx.fillStyle = "white";
            ctx.fill();
        } else {
            ctx.beginPath();
            ctx.arc(x, y, this.brushSize / 2, 0, Math.PI * 2);
            ctx.fillStyle = "white";
            ctx.fill();
        }
    }

    async sendMask() {
        if (!this._maskCanvas) throw new Error("No mask canvas");
        const b64 = this._maskCanvas.toDataURL("image/png").split(",")[1];
        const resp = await fetch(`${this.API_URL}/editor/select`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ mask_b64: b64 }),
        });
        if (!resp.ok) {
            const err = await resp.text().catch(() => "Unknown error");
            throw new Error(`Mask send failed: ${err.slice(0, 200)}`);
        }
        return resp.json();
    }

    clearSelection() {
        if (!this._maskCanvas || !this._maskCtx) return;
        this._maskCtx.fillStyle = "black";
        this._maskCtx.fillRect(0, 0, this._maskCanvas.width, this._maskCanvas.height);
        this._hasPreview = false;
        this._previewB64 = null;
    }

    setHeightScale(scale) {
        this._heightScale = scale;
        if (this._editorMesh && this._editorMesh.material) {
            this._editorMesh.material.displacementScale = scale * this._verticalExaggeration;
            this._editorMesh.material.needsUpdate = true;
        }
    }

    setHeightOffset(offset) {
        this._heightOffset = offset;
    }

    setVerticalExaggeration(val) {
        this._verticalExaggeration = val;
        if (this._editorMesh && this._editorMesh.material) {
            this._editorMesh.material.displacementScale = this._heightScale * val;
            this._editorMesh.material.needsUpdate = true;
        }
    }

    /**
     * Generate a stamp preview (uncommitted overlay).
     */
    async generatePreview(terrainType, seed) {
        await this.sendMask();

        const resp = await fetch(`${this.API_URL}/editor/preview_generate`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                terrain_type: terrainType,
                seed: seed,
            }),
        });
        if (!resp.ok) {
            const err = await resp.text().catch(() => "Unknown error");
            throw new Error(`Preview generate failed: ${err.slice(0, 200)}`);
        }
        const data = await resp.json();
        this._previewB64 = data.preview_b64;
        this._hasPreview = true;
        this._renderPreviewOverlay(data.preview_b64);
        return data;
    }

    /**
     * Adjust the uncommitted preview height offset/scale.
     */
    async adjustPreview(heightOffset, heightScale) {
        if (!this._hasPreview) return;

        const resp = await fetch(`${this.API_URL}/editor/preview_adjust`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                height_offset: heightOffset,
                height_scale: heightScale,
            }),
        });
        if (!resp.ok) return;
        const data = await resp.json();
        if (data.preview_b64) {
            this._renderPreviewOverlay(data.preview_b64);
        }
    }

    /**
     * Confirm the stamp and blend into the heightmap.
     */
    async confirmStamp(featherRadius) {
        if (!this._hasPreview) throw new Error("No preview to confirm");

        const resp = await fetch(`${this.API_URL}/editor/confirm_stamp`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                feather_radius: featherRadius,
            }),
        });
        if (!resp.ok) {
            const err = await resp.text().catch(() => "Unknown error");
            throw new Error(`Confirm failed: ${err.slice(0, 200)}`);
        }
        const data = await resp.json();

        // Reload the heightmap texture with the blended result
        if (data.heightmap_b64) {
            this._loadedImageData = "data:image/png;base64," + data.heightmap_b64;
            const loader = new THREE.TextureLoader();
            const texture = loader.load(this._loadedImageData);
            texture.wrapS = THREE.ClampToEdgeWrapping;
            texture.wrapT = THREE.ClampToEdgeWrapping;
            texture.minFilter = THREE.LinearFilter;
            texture.magFilter = THREE.LinearFilter;
            this._loadedTexture = texture;

            if (this._editorMesh) {
                this._editorMesh.material.displacementMap = texture;
                this._editorMesh.material.needsUpdate = true;
                this._editorMesh.geometry.attributes.position.needsUpdate = true;
            }
        }

        this._hasPreview = false;
        this._previewB64 = null;
        this._clearPreviewOverlay();
        return data;
    }

    _renderPreviewOverlay(b64) {
        // Show the preview as a colored overlay on the mask canvas
        const img = new Image();
        img.onload = () => {
            if (this._maskCtx) {
                this._maskCtx.drawImage(img, 0, 0, this._maskCanvas.width, this._maskCanvas.height);
                this._maskCanvas.style.opacity = "0.6";
            }
        };
        img.src = "data:image/png;base64," + b64;
    }

    _clearPreviewOverlay() {
        if (this._maskCtx && this._maskCanvas) {
            this._maskCtx.fillStyle = "black";
            this._maskCtx.fillRect(0, 0, this._maskCanvas.width, this._maskCanvas.height);
            this._maskCanvas.style.opacity = "0.4";
        }
    }

    async undo() {
        const resp = await fetch(`${this.API_URL}/editor/undo`, { method: "POST" });
        if (!resp.ok) throw new Error("Undo failed");
        const data = await resp.json();
        if (data.heightmap_b64) {
            this._reloadTexture(data.heightmap_b64);
        }
        this._hasPreview = false;
        this._clearPreviewOverlay();
        return data;
    }

    async redo() {
        const resp = await fetch(`${this.API_URL}/editor/redo`, { method: "POST" });
        if (!resp.ok) throw new Error("Redo failed");
        const data = await resp.json();
        if (data.heightmap_b64) {
            this._reloadTexture(data.heightmap_b64);
        }
        return data;
    }

    _reloadTexture(b64) {
        this._loadedImageData = "data:image/png;base64," + b64;
        const loader = new THREE.TextureLoader();
        const texture = loader.load(this._loadedImageData);
        texture.wrapS = THREE.ClampToEdgeWrapping;
        texture.wrapT = THREE.ClampToEdgeWrapping;
        texture.minFilter = THREE.LinearFilter;
        texture.magFilter = THREE.LinearFilter;
        this._loadedTexture = texture;
        if (this._editorMesh) {
            this._editorMesh.material.displacementMap = texture;
            this._editorMesh.material.needsUpdate = true;
        }
    }

    exportResult() {
        if (!this._loadedImageData) return;
        const a = document.createElement("a");
        a.href = this._loadedImageData;
        a.download = "terrain_edit.png";
        a.click();
    }
}

// Make THREE available globally (loaded via script tag)
