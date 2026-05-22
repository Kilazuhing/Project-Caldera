/**
 * ui.js — User interface with explore/edit mode toggle and editor controls.
 */

class TerrainUI {
    constructor(terrainManager, renderer, editor) {
        this.terrainManager = terrainManager;
        this.renderer = renderer;
        this.editor = editor;
        this.editorMode = false;
        this.terrains = [];
        this.input = { forward: false, backward: false, left: false, right: false, up: false, down: false };
        this.setupUI();
    }

    async setupUI() {
        const container = document.getElementById("ui-container");
        if (!container) return;
        await this._loadTerrains();
        this._createModeToggle(container);
        this._createExplorePanel(container);
        this._createEditorPanel(container);
        this._createStatsDisplay(container);
        this._setupInput();

        // Start in explore mode
        this._showExplore(true);
        this._showEditor(false);
    }

    async _loadTerrains() {
        try {
            const resp = await fetch(`${this.terrainManager.API_URL}/terrains`);
            if (resp.ok) {
                this.terrains = (await resp.json()).terrains;
            }
        } catch (e) {
            console.warn("Could not load terrains");
        }
    }

    _makeSection(container, title) {
        const s = document.createElement("div");
        s.className = "ui-section";
        s.innerHTML = `<h3>${title}</h3>`;
        container.appendChild(s);
        return s;
    }

    // ====================================================================
    // MODE TOGGLE
    // ====================================================================

    _createModeToggle(container) {
        const section = document.createElement("div");
        section.className = "ui-section";
        section.style.display = "flex";
        section.style.gap = "8px";

        const exploreBtn = document.createElement("button");
        exploreBtn.id = "mode-explore";
        exploreBtn.textContent = "Explore";
        exploreBtn.style.flex = "1";
        exploreBtn.style.background = "linear-gradient(135deg, #00d4ff, #0099cc)";

        const editBtn = document.createElement("button");
        editBtn.id = "mode-edit";
        editBtn.textContent = "Edit";
        editBtn.style.flex = "1";
        editBtn.style.background = "linear-gradient(135deg, #ff8800, #cc6600)";

        section.appendChild(exploreBtn);
        section.appendChild(editBtn);
        container.appendChild(section);

        exploreBtn.addEventListener("click", () => {
            this.editorMode = false;
            this._showExplore(true);
            this._showEditor(false);
            exploreBtn.style.background = "linear-gradient(135deg, #00d4ff, #0099cc)";
            editBtn.style.background = "linear-gradient(135deg, #666, #444)";
            document.getElementById("mask-canvas")?.remove();
            // Clean up editor mesh
            const em = this.renderer.scene.children.find(c => c.userData && c.userData.isEditorMesh);
            if (em) {
                this.renderer.scene.remove(em);
                em.geometry.dispose();
                em.material.dispose();
            }
        });

        editBtn.addEventListener("click", () => {
            this.editorMode = true;
            this._showExplore(false);
            this._showEditor(true);
            editBtn.style.background = "linear-gradient(135deg, #ff8800, #cc6600)";
            exploreBtn.style.background = "linear-gradient(135deg, #666, #444)";
            document.getElementById("mask-canvas")?.remove();
            // Clear explore mode chunks from scene
            for (const [key, mesh] of this.renderer.chunkMeshes) {
                this.renderer.scene.remove(mesh);
            }
            this.renderer.chunkMeshes.clear();
            this.renderer.geometryCache.forEach(g => g.dispose());
            this.renderer.geometryCache.clear();
        });
    }

    _showExplore(show) {
        const el = document.getElementById("explore-panel");
        if (el) el.style.display = show ? "" : "none";
        const info = document.getElementById("info");
        if (info) info.style.display = show ? "" : "none";
    }

    _showEditor(show) {
        const el = document.getElementById("editor-panel");
        if (el) el.style.display = show ? "" : "none";
    }

    // ====================================================================
    // EXPLORE MODE PANEL
    // ====================================================================

    _createExplorePanel(container) {
        const panel = document.createElement("div");
        panel.id = "explore-panel";

        this._createTerrainSelector(panel);
        this._createGenerationControls(panel);

        container.appendChild(panel);
    }

    _createTerrainSelector(container) {
        const section = this._makeSection(container, "Terrain Type");
        const select = document.createElement("select");
        select.id = "terrain-type";

        const fallback = [
            { id: "mountains", label: "Mountains", sea_level: 0.3 },
            { id: "plains", label: "Plains", sea_level: 0.25 },
            { id: "desert", label: "Desert", sea_level: 0.15 },
            { id: "canyons", label: "Canyons", sea_level: 0.2 },
            { id: "volcano", label: "Volcano", sea_level: 0.2 },
            { id: "islands", label: "Islands", sea_level: 0.45 },
            { id: "archipelago", label: "Archipelago", sea_level: 0.5 },
            { id: "snow_world", label: "Snow World", sea_level: 0.2 },
            { id: "badlands", label: "Badlands", sea_level: 0.15 },
            { id: "swamp", label: "Swamp", sea_level: 0.4 },
            { id: "fjords", label: "Fjords", sea_level: 0.35 },
            { id: "jungle", label: "Jungle", sea_level: 0.3 },
            { id: "alien", label: "Alien", sea_level: 0.15 },
            { id: "mesa", label: "Mesa", sea_level: 0.15 },
            { id: "craters", label: "Craters", sea_level: 0.1 },
            { id: "lava_world", label: "Lava World", sea_level: 0.2 },
            { id: "ice_spikes", label: "Ice Spikes", sea_level: 0.1 },
            { id: "rolling_hills", label: "Rolling Hills", sea_level: 0.25 },
            { id: "highlands", label: "Highlands", sea_level: 0.2 },
            { id: "fantasy", label: "Fantasy", sea_level: 0.25 },
            { id: "coral", label: "Coral Reef", sea_level: 0.5 },
            { id: "deadlands", label: "Deadlands", sea_level: 0.1 },
            { id: "river_valleys", label: "River Valleys", sea_level: 0.25 },
        ];
        const terrains = this.terrains.length > 0 ? this.terrains : fallback;
        for (const t of terrains) {
            const opt = document.createElement("option");
            opt.value = t.id;
            opt.textContent = t.label;
            select.appendChild(opt);
        }
        section.appendChild(select);

        const makeCheck = (id, label, checked = true) => {
            const l = document.createElement("label");
            const cb = document.createElement("input");
            cb.type = "checkbox";
            cb.id = id;
            cb.checked = checked;
            l.appendChild(cb);
            l.appendChild(document.createTextNode(` ${label}`));
            section.appendChild(l);
            return cb;
        };
        makeCheck("use-erosion", "Erosion", true);
        makeCheck("use-rivers", "Rivers", true);
        makeCheck("use-biomes", "Biomes", true);

        select.addEventListener("change", () => {
            this.terrainManager.terrainType = select.value;
            this.terrainManager.clearCache();
        });
    }

    _createGenerationControls(container) {
        const section = this._makeSection(container, "Generation");
        const seedInput = document.createElement("input");
        seedInput.type = "number";
        seedInput.id = "seed";
        seedInput.value = "42";
        seedInput.min = "0";
        seedInput.style.width = "80px";
        const scDiv = document.createElement("label");
        scDiv.innerHTML = `Seed: `;
        scDiv.appendChild(seedInput);
        section.appendChild(scDiv);

        seedInput.addEventListener("change", () => {
            this.terrainManager.seed = parseInt(seedInput.value);
        });

        const genBtn = document.createElement("button");
        genBtn.id = "generate-button";
        genBtn.textContent = "Generate Chunk";
        section.appendChild(genBtn);

        const clearBtn = document.createElement("button");
        clearBtn.id = "clear-cache-button";
        clearBtn.textContent = "Clear Cache";
        section.appendChild(clearBtn);

        const resetBtn = document.createElement("button");
        resetBtn.id = "reset-camera-button";
        resetBtn.textContent = "Reset Camera";
        section.appendChild(resetBtn);

        genBtn.addEventListener("click", () => {
            this.terrainManager.seed = parseInt(seedInput.value);
            this.terrainManager.clearCache();
        });
        clearBtn.addEventListener("click", () => this.terrainManager.clearCache());
        resetBtn.addEventListener("click", () => {
            this.renderer.camera.position.set(0, 120, 150);
            this.renderer.camera.lookAt(0, 0, 0);
        });
    }

    // ====================================================================
    // EDITOR MODE PANEL
    // ====================================================================

    _createEditorPanel(container) {
        const panel = document.createElement("div");
        panel.id = "editor-panel";

        // File upload
        const uploadSection = this._makeSection(panel, "1. Load Heightmap");
        const fileInput = document.createElement("input");
        fileInput.type = "file";
        fileInput.accept = "image/png,image/jpeg,image/bmp,image/tiff,image/webp";
        fileInput.style.cssText = "color:#c8d8e8;font-size:11px;width:100%";
        uploadSection.appendChild(fileInput);

        fileInput.addEventListener("change", async (e) => {
            if (e.target.files.length > 0) {
                try {
                    const result = await this.editor.loadHeightmap(e.target.files[0]);
                    alert(`Loaded ${result.width}x${result.height} heightmap (client-side, no backend)`);
                } catch (err) {
                    alert(`Load failed: ${err.message}`);
                }
            }
        });

        // Selection tools
        const selSection = this._makeSection(panel, "2. Select Region");
        const modeDiv = document.createElement("div");
        modeDiv.style.display = "flex";
        modeDiv.style.gap = "4px";
        ["rect", "circle", "paint"].forEach(mode => {
            const btn = document.createElement("button");
            btn.textContent = mode;
            btn.style.flex = "1";
            btn.style.fontSize = "10px";
            btn.style.padding = "4px";
            btn.style.background = "linear-gradient(135deg, #555, #333)";
            btn.addEventListener("click", () => {
                this.editor.brushMode = mode;
                [btn.parentNode.children].forEach(b => b.style.background = "linear-gradient(135deg, #555, #333)");
                btn.style.background = "linear-gradient(135deg, #ff8800, #cc6600)";
            });
            modeDiv.appendChild(btn);
        });
        selSection.appendChild(modeDiv);

        const brushLabel = document.createElement("label");
        brushLabel.innerHTML = `Brush: <span id="brush-size-val">30</span>`;
        const brushSlider = document.createElement("input");
        brushSlider.type = "range";
        brushSlider.min = "5";
        brushSlider.max = "100";
        brushSlider.value = "30";
        brushSlider.style.width = "100%";
        brushSlider.addEventListener("input", () => {
            this.editor.brushSize = parseInt(brushSlider.value);
            document.getElementById("brush-size-val").textContent = brushSlider.value;
        });
        selSection.appendChild(brushLabel);
        selSection.appendChild(brushSlider);

        const clearSelBtn = document.createElement("button");
        clearSelBtn.textContent = "Clear Selection";
        clearSelBtn.style.background = "linear-gradient(135deg, #666, #444)";
        clearSelBtn.addEventListener("click", () => this.editor.clearSelection());
        selSection.appendChild(clearSelBtn);

        // ============================================================
        // STAMP PREVIEW WORKFLOW (replaces old direct generate)
        // ============================================================

        // Preset selector
        const genSection = this._makeSection(panel, "3. Stamp Preview");

        const presetSelect = document.createElement("select");
        presetSelect.id = "editor-preset";
        const pnames = ["mountains","plains","desert","canyons","volcano","islands",
                        "archipelago","snow_world","badlands","swamp","fjords","jungle",
                        "alien","mesa","craters","lava_world","ice_spikes","rolling_hills",
                        "highlands","fantasy","coral","deadlands","river_valleys",
                        "glacier","moon","cyber","warped","strata","fractured"];
        for (const p of pnames) {
            const opt = document.createElement("option");
            opt.value = p;
            opt.textContent = p.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
            presetSelect.appendChild(opt);
        }
        genSection.appendChild(Object.assign(document.createElement("label"), { innerHTML: `Preset: ` })).appendChild(presetSelect);

        const _slider = (parent, id, label, min, max, step, val, onChange) => {
            const span = Object.assign(document.createElement("span"), { id: `${id}-val`, textContent: val });
            const slider = document.createElement("input");
            slider.type = "range"; slider.id = id; slider.min = min; slider.max = max; slider.step = step; slider.value = val; slider.style.width = "100%";
            const lbl = document.createElement("label");
            lbl.innerHTML = `${label}: `;
            lbl.appendChild(slider);
            lbl.appendChild(document.createTextNode(" "));
            lbl.appendChild(span);
            parent.appendChild(lbl);
            slider.addEventListener("input", () => { span.textContent = slider.value; if (onChange) onChange(parseFloat(slider.value)); });
            return slider;
        };

        // Feather radius slider (used for final confirm)
        const featherSlider = _slider(genSection, "stamp-feather", "Feather", 0, 100, 1, 25, (v) => { this.editor.featherRadius = v; });

        // Seed + Strength
        const seedSlider = _slider(genSection, "stamp-seed", "Seed", 0, 9999, 1, 42, (v) => { this.editor.seed = v; });
        const strSlider = _slider(genSection, "stamp-strength", "Strength", 0, 1, 0.05, 1.0, (v) => { this.editor.strength = v; });

        // Preview generate + regenerate buttons
        const previewRow = document.createElement("div");
        previewRow.style.display = "flex";
        previewRow.style.gap = "4px";

        const previewBtn = document.createElement("button");
        previewBtn.id = "preview-gen-btn";
        previewBtn.textContent = "Generate Preview";
        previewBtn.style.flex = "2";
        previewBtn.style.background = "linear-gradient(135deg, #ff8800, #cc6600)";
        previewRow.appendChild(previewBtn);

        const regenBtn = document.createElement("button");
        regenBtn.id = "preview-regen-btn";
        regenBtn.textContent = "↻ Regen";
        regenBtn.style.flex = "1";
        regenBtn.style.background = "linear-gradient(135deg, #888, #666)";
        regenBtn.disabled = true;
        previewRow.appendChild(regenBtn);

        genSection.appendChild(previewRow);

        // Preview stamp height controls (real-time client-side adjust)
        const previewHeightSection = this._makeSection(panel, "Preview Adjust");
        const stampOffSlider = _slider(previewHeightSection, "stamp-offset", "Offset", -0.3, 0.3, 0.01, 0.0);
        const stampScaleSlider = _slider(previewHeightSection, "stamp-scale", "Scale", 0.1, 3.0, 0.1, 1.0);

        // Status indicator
        const statusDiv = document.createElement("div");
        statusDiv.id = "stamp-status";
        statusDiv.textContent = "No preview";
        statusDiv.style.cssText = "font-size:11px;color:#aaa;margin:4px 0";
        genSection.appendChild(statusDiv);

        // Confirm / Cancel buttons
        const confirmRow = document.createElement("div");
        confirmRow.style.display = "flex";
        confirmRow.style.gap = "4px";

        const confirmBtn = document.createElement("button");
        confirmBtn.id = "stamp-confirm-btn";
        confirmBtn.textContent = "✓ Confirm Stamp";
        confirmBtn.style.flex = "2";
        confirmBtn.style.background = "linear-gradient(135deg, #00cc66, #009944)";
        confirmBtn.disabled = true;
        confirmRow.appendChild(confirmBtn);

        const cancelBtn = document.createElement("button");
        cancelBtn.id = "stamp-cancel-btn";
        cancelBtn.textContent = "✕ Cancel";
        cancelBtn.style.flex = "1";
        cancelBtn.style.background = "linear-gradient(135deg, #cc4444, #882222)";
        cancelBtn.disabled = true;
        confirmRow.appendChild(cancelBtn);

        genSection.appendChild(confirmRow);

        // Event handlers for stamp workflow
        const updateConfirmButtons = (hasPreview) => {
            regenBtn.disabled = !hasPreview;
            confirmBtn.disabled = !hasPreview;
            cancelBtn.disabled = !hasPreview;
            previewBtn.textContent = hasPreview ? "Regenerate & Preview" : "Generate Preview";
            statusDiv.textContent = hasPreview ? "Preview active — adjust above, then confirm" : "No preview — paint selection & generate";
        };

        previewBtn.addEventListener("click", async () => {
            previewBtn.textContent = "Generating...";
            previewBtn.disabled = true;
            try {
                this.editor.terrainType = presetSelect.value;
                this.editor.seed = parseInt(seedSlider.value);
                this.editor.featherRadius = parseFloat(featherSlider.value);
                this.editor.strength = parseFloat(strSlider.value);
                // Send mask first
                await this.editor.sendMask();
                const data = await this.editor.generatePreview(
                    presetSelect.value,
                    parseInt(seedSlider.value)
                );
                statusDiv.textContent = `Preview ready (seed ${data.seed}, ${Math.round(data.generation_time_ms)}ms)`;
                updateConfirmButtons(true);
            } catch (err) {
                alert(`Preview failed: ${err.message}`);
                statusDiv.textContent = `Error: ${err.message.slice(0,60)}`;
            }
            previewBtn.textContent = "Generate Preview";
            previewBtn.disabled = false;
        });

        regenBtn.addEventListener("click", async () => {
            regenBtn.disabled = true;
            try {
                // Cycle seed forward
                const newSeed = parseInt(seedSlider.value) + 1;
                seedSlider.value = newSeed;
                document.getElementById("stamp-seed-val").textContent = newSeed;
                this.editor.seed = newSeed;
                await this.editor.sendMask();
                const data = await this.editor.generatePreview(
                    presetSelect.value, newSeed
                );
                statusDiv.textContent = `Regenerated (seed ${data.seed}, ${Math.round(data.generation_time_ms)}ms)`;
            } catch (err) {
                alert(`Regen failed: ${err.message}`);
            }
            regenBtn.disabled = false;
        });

        // Height adjust — debounced preview adjust
        let adjustTimer = null;
        const scheduleAdjust = () => {
            if (adjustTimer) clearTimeout(adjustTimer);
            adjustTimer = setTimeout(async () => {
                if (!this.editor._hasPreview) return;
                try {
                    await this.editor.adjustPreview(
                        parseFloat(stampOffSlider.value),
                        parseFloat(stampScaleSlider.value)
                    );
                } catch (e) {
                    // silent
                }
            }, 150);
        };
        stampOffSlider.addEventListener("input", scheduleAdjust);
        stampScaleSlider.addEventListener("input", scheduleAdjust);

        confirmBtn.addEventListener("click", async () => {
            confirmBtn.textContent = "Blending...";
            confirmBtn.disabled = true;
            try {
                const data = await this.editor.confirmStamp(
                    parseFloat(featherSlider.value)
                );
                statusDiv.textContent = `Stamp confirmed (feather: ${data.feather_radius})`;
                updateConfirmButtons(false);
                // Reset sliders
                stampOffSlider.value = "0"; document.getElementById("stamp-offset-val").textContent = "0";
                stampScaleSlider.value = "1"; document.getElementById("stamp-scale-val").textContent = "1";
            } catch (err) {
                alert(`Confirm failed: ${err.message}`);
                statusDiv.textContent = `Error: ${err.message.slice(0,60)}`;
            }
            confirmBtn.textContent = "✓ Confirm Stamp";
            confirmBtn.disabled = false;
        });

        cancelBtn.addEventListener("click", () => {
            this.editor._clearPreviewOverlay();
            this.editor._hasPreview = false;
            this.editor._previewB64 = null;
            stampOffSlider.value = "0"; document.getElementById("stamp-offset-val").textContent = "0";
            stampScaleSlider.value = "1"; document.getElementById("stamp-scale-val").textContent = "1";
            updateConfirmButtons(false);
            statusDiv.textContent = "Cancelled — paint selection & generate";
        });

        // Height controls (for the whole mesh)
        const heightSection = this._makeSection(panel, "Height Controls");
        const _hslider = (parent, id, label, min, max, step, val, onChange) => {
            const span = Object.assign(document.createElement("span"), { id: `${id}-val`, textContent: val });
            const slider = document.createElement("input");
            slider.type = "range"; slider.id = id; slider.min = min; slider.max = max; slider.step = step; slider.value = val; slider.style.width = "100%";
            const lbl = document.createElement("label");
            lbl.innerHTML = `${label}: `;
            lbl.appendChild(slider);
            lbl.appendChild(document.createTextNode(" "));
            lbl.appendChild(span);
            parent.appendChild(lbl);
            slider.addEventListener("input", () => { span.textContent = slider.value; if (onChange) onChange(parseFloat(slider.value)); });
            return slider;
        };
        _hslider(heightSection, "editor-hscale", "Height Scale", 0.1, 5.0, 0.1, 1.0, (v) => { this.editor.setHeightScale(v); });
        _hslider(heightSection, "editor-hoffset", "Height Offset", -0.5, 0.5, 0.01, 0.0, (v) => { this.editor.setHeightOffset(v); });
        _hslider(heightSection, "editor-hexag", "Exaggeration", 20, 300, 5, 120, (v) => { this.editor.setVerticalExaggeration(v); });

        // Undo / Redo / Export
        const actionSection = this._makeSection(panel, "4. Actions");
        const row = document.createElement("div");
        row.style.display = "flex";
        row.style.gap = "4px";

        const undoBtn = document.createElement("button");
        undoBtn.textContent = "Undo";
        undoBtn.style.flex = "1";
        undoBtn.style.background = "linear-gradient(135deg, #666, #444)";
        undoBtn.addEventListener("click", async () => {
            try {
                const data = await this.editor.undo();
                statusDiv.textContent = "Undone";
            } catch (err) {
                alert(`Undo failed: ${err.message}`);
            }
        });
        row.appendChild(undoBtn);

        const redoBtn = document.createElement("button");
        redoBtn.textContent = "Redo";
        redoBtn.style.flex = "1";
        redoBtn.style.background = "linear-gradient(135deg, #666, #444)";
        redoBtn.addEventListener("click", async () => {
            try {
                const data = await this.editor.redo();
                statusDiv.textContent = "Redone";
            } catch (err) {
                alert(`Redo failed: ${err.message}`);
            }
        });
        row.appendChild(redoBtn);
        actionSection.appendChild(row);

        const exportBtn = document.createElement("button");
        exportBtn.textContent = "Export PNG";
        exportBtn.style.background = "linear-gradient(135deg, #00d4ff, #0099cc)";
        exportBtn.addEventListener("click", () => this.editor.exportResult());
        actionSection.appendChild(exportBtn);

        container.appendChild(panel);
    }

    // ====================================================================
    // STATS
    // ====================================================================

    _createStatsDisplay(container) {
        const section = this._makeSection(container, "Performance");
        section.id = "stats";
        section.innerHTML = `
            <p>FPS: <span id="fps">0</span></p>
            <p>Chunks: <span id="chunk-count">0</span></p>
            <p>Triangles: <span id="tri-count">0</span></p>
            <p>Render: <span id="render-time">0</span>ms</p>
            <p>Camera: <span id="camera-pos">0, 0, 0</span></p>
        `;
        setInterval(() => this._updateStats(), 250);
    }

    _updateStats() {
        const stats = this.renderer.getStats();
        if (!stats) return;
        const el = id => document.getElementById(id);
        el("fps").textContent = stats.fps || 0;
        el("chunk-count").textContent = stats.visible || 0;
        el("tri-count").textContent = Math.round(stats.triangles || 0);
        el("render-time").textContent = Math.round(stats.time || 0);
        const p = this.renderer.camera.position;
        if (el("camera-pos")) el("camera-pos").textContent = `${Math.round(p.x)}, ${Math.round(p.y)}, ${Math.round(p.z)}`;
    }

    _setupInput() {
        this.input = { forward: false, backward: false, left: false, right: false, up: false, down: false };
        document.addEventListener("keydown", (e) => {
            switch (e.key.toUpperCase()) {
                case "W": this.input.forward = true; break;
                case "S": this.input.backward = true; break;
                case "A": this.input.left = true; break;
                case "D": this.input.right = true; break;
                case " ": this.input.up = true; e.preventDefault(); break;
                case "SHIFT": this.input.down = true; break;
            }
        });
        document.addEventListener("keyup", (e) => {
            switch (e.key.toUpperCase()) {
                case "W": this.input.forward = false; break;
                case "S": this.input.backward = false; break;
                case "A": this.input.left = false; break;
                case "D": this.input.right = false; break;
                case " ": this.input.up = false; break;
                case "SHIFT": this.input.down = false; break;
            }
        });
    }

    getInput() { return this.input; }
}
