/**
 * Captures Panel & Annotation Studio.
 * - Captures stills (PNG) and live recordings (WebM/MP4 via MediaRecorder) into a thumbnail gallery
 * - Multi-select batch download (or optional auto-download)
 * - Interactive annotation studio on photos OR paused video frames:
 *   Pen, Line/Plumb, Correction Arrow, 3-Click Angle Protractor (Cobb/CVA), Circle, Text Note, Undo, Clear, Save PNG
 */
import type { PostureMetrics, PostureSkeleton3D } from "../engine/types";

export interface CapturedItem {
  id: string;
  kind: "photo" | "video";
  createdAt: Date;
  filename: string;
  blob: Blob;
  url: string;
  thumbUrl: string;
  source?: string;
  metrics?: PostureMetrics | null;
  pose?: PostureSkeleton3D;
  score: number | null;
  facing: string;
  summary: string;
  durationSec?: number;
  selected: boolean;
}

type DrawTool = "pen" | "line" | "arrow" | "angle" | "circle" | "text";

interface DrawShape {
  tool: DrawTool;
  color: string;
  width: number;
  pts: Array<[number, number]>;
  text?: string;
}

export class ClinicalCapturesStudio {
  private items: CapturedItem[] = [];
  private backdrop: HTMLDialogElement;
  private gridEl: HTMLElement;
  private emptyEl: HTMLElement;
  private countSummaryEl: HTMLElement;
  private btnDownloadSel: HTMLButtonElement;
  private btnSelectAll: HTMLButtonElement;

  // Lightbox / Annotation Studio elements
  private viewerView: HTMLElement;
  private galleryView: HTMLElement;
  private viewerTitle: HTMLElement;
  private photoStage: HTMLElement;
  private videoStage: HTMLElement;
  private videoPlayer: HTMLVideoElement;
  private annotCanvas: HTMLCanvasElement;
  private annotCtx: CanvasRenderingContext2D;
  private toolHintEl: HTMLElement;

  // Drawing state
  private activeItem: CapturedItem | null = null;
  private baseImage: HTMLImageElement | null = null;
  private activeTool: DrawTool = "arrow";
  private activeColor = "#f97316";
  private strokeWidth = 4;
  private shapes: DrawShape[] = [];
  private draftShape: DrawShape | null = null;
  private angleClicks: Array<[number, number]> = [];
  private isDrawing = false;

  // Recording state
  private mediaRecorder: MediaRecorder | null = null;
  private recChunks: Blob[] = [];
  private recStartMs = 0;
  private recTimerId: number | null = null;
  private recPosterUrl = "";
  private recSnapshotMetrics: PostureMetrics | null = null;

  private onCountChange: (count: number) => void;
  private onRecStateChange: (recording: boolean, elapsedSec: number) => void;

  constructor(opts: {
    onCountChange: (count: number) => void;
    onRecStateChange: (recording: boolean, elapsedSec: number) => void;
  }) {
    this.onCountChange = opts.onCountChange;
    this.onRecStateChange = opts.onRecStateChange;

    this.backdrop = document.createElement("dialog");
    this.backdrop.className = "modal-backdrop";
    this.backdrop.id = "captures-modal";
    this.backdrop.innerHTML = `
      <div class="modal-card captures-card" role="dialog" aria-modal="true" aria-label="Captures and Annotation Studio">
        <!-- Gallery View -->
        <div id="cap-gallery-view" class="cap-view">
          <div class="sheet-head">
            <div>
              <h2>Captures</h2>
              <div class="diag-sub" id="cap-count-summary">0 items · Select stills or videos to annotate &amp; download</div>
            </div>
            <button class="icon-btn" id="btn-close-cap" aria-label="Close captures">✕</button>
          </div>

          <div class="cap-toolbar">
            <button class="ghost-btn sm" id="btn-cap-select-all">Select All</button>
            <button class="primary-btn sm" id="btn-cap-download-sel" disabled>Download Selected (0)</button>
          </div>

          <div class="cap-empty" id="cap-empty">
            <svg viewBox="0 0 24 24" width="38" height="38" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="12" cy="12" r="3"/><path d="M8 5l1.5-2h5L16 5"/></svg>
            <p>No snapshots or video recordings yet.</p>
            <span>Start a demo, video or camera session, then choose Capture or Record.</span>
          </div>

          <div class="cap-grid" id="cap-grid"></div>
        </div>

        <!-- Lightbox & Annotation Studio View -->
        <div id="cap-viewer-view" class="cap-view hidden">
          <div class="sheet-head">
            <div class="cap-viewer-head-left">
              <button class="ghost-btn sm" id="btn-cap-back">← Gallery</button>
              <span class="cap-viewer-title" id="cap-viewer-title">Snapshot</span>
            </div>
            <button class="icon-btn" id="btn-close-cap-2" aria-label="Close">✕</button>
          </div>

          <!-- Photo Annotation Stage -->
          <div id="cap-photo-stage" class="annot-stage hidden">
            <div class="annot-tools">
              <button class="tool-btn active" data-tool="arrow" title="Draw Correction Arrow">↗ Arrow</button>
              <button class="tool-btn" data-tool="angle" title="3-Point Angle Measurement">∠ Angle</button>
              <button class="tool-btn" data-tool="line" title="Plumb / Reference Line">╱ Line</button>
              <button class="tool-btn" data-tool="pen" title="Freehand Pen">✎ Pen</button>
              <button class="tool-btn" data-tool="circle" title="Highlight Area">◯ Circle</button>
              <button class="tool-btn" data-tool="text" title="Add Note">T Note</button>
            </div>
            <div class="annot-subbar">
              <div class="color-swatches">
                <button class="swatch active" data-color="#f97316" style="background:#f97316" aria-label="Orange"></button>
                <button class="swatch" data-color="#38bdf8" style="background:#38bdf8" aria-label="Cyan"></button>
                <button class="swatch" data-color="#10b981" style="background:#10b981" aria-label="Green"></button>
                <button class="swatch" data-color="#ef4444" style="background:#ef4444" aria-label="Red"></button>
                <button class="swatch" data-color="#f8fafc" style="background:#f8fafc" aria-label="White"></button>
              </div>
              <div class="annot-actions">
                <button class="ghost-btn sm" id="btn-annot-undo">Undo</button>
                <button class="ghost-btn sm" id="btn-annot-clear">Clear</button>
                <button class="primary-btn sm" id="btn-annot-save">Save &amp; Download PNG</button>
              </div>
            </div>
            <div class="annot-hint" id="annot-hint">Drag to draw an arrow on the image.</div>
            <div class="annot-canvas-wrap">
              <canvas id="annot-canvas"></canvas>
            </div>
          </div>

          <!-- Video Playback Stage -->
          <div id="cap-video-stage" class="video-stage hidden">
            <video id="cap-video-player" controls playsinline></video>
            <div class="video-controls-bar">
              <div class="speed-group">
                <span>Speed:</span>
                <button class="speed-btn" data-rate="0.25">0.25×</button>
                <button class="speed-btn" data-rate="0.5">0.5×</button>
                <button class="speed-btn active" data-rate="1">1×</button>
              </div>
              <div class="video-action-group">
                <button class="ghost-btn sm" id="btn-video-freeze">Freeze &amp; Annotate Frame</button>
                <button class="primary-btn sm" id="btn-video-dl">Download Video</button>
              </div>
            </div>
          </div>
        </div>
      </div>
    `;
    document.body.appendChild(this.backdrop);

    this.galleryView = this.backdrop.querySelector("#cap-gallery-view")!;
    this.viewerView = this.backdrop.querySelector("#cap-viewer-view")!;
    this.gridEl = this.backdrop.querySelector("#cap-grid")!;
    this.emptyEl = this.backdrop.querySelector("#cap-empty")!;
    this.countSummaryEl = this.backdrop.querySelector("#cap-count-summary")!;
    this.btnDownloadSel = this.backdrop.querySelector("#btn-cap-download-sel") as HTMLButtonElement;
    this.btnSelectAll = this.backdrop.querySelector("#btn-cap-select-all") as HTMLButtonElement;
    this.viewerTitle = this.backdrop.querySelector("#cap-viewer-title")!;
    this.photoStage = this.backdrop.querySelector("#cap-photo-stage")!;
    this.videoStage = this.backdrop.querySelector("#cap-video-stage")!;
    this.videoPlayer = this.backdrop.querySelector("#cap-video-player") as HTMLVideoElement;
    this.annotCanvas = this.backdrop.querySelector("#annot-canvas") as HTMLCanvasElement;
    this.annotCtx = this.annotCanvas.getContext("2d")!;
    this.toolHintEl = this.backdrop.querySelector("#annot-hint")!;

    this.bindEvents();
    this.backdrop.onclose = () => this.videoPlayer.pause();
  }

  get isRecording(): boolean {
    return this.mediaRecorder !== null && this.mediaRecorder.state === "recording";
  }

  get count(): number {
    return this.items.length;
  }

  get photos() {
    return this.items.filter((item) => item.kind === "photo" && item.metrics);
  }
  open(): void {
    this.showGalleryView();
    this.renderGallery();
    this.backdrop.showModal();
  }

  close(): void {
    this.videoPlayer.pause();
    this.backdrop.close();
  }

  addPhotoFromCanvas(
    reportCanvas: HTMLCanvasElement,
    metrics: PostureMetrics | null,
    autoDownload = false,
    source = "Snapshot",
    pose?: PostureSkeleton3D,
    orientation?: string,
  ): Promise<void> {
    return new Promise((resolve, reject) =>
      reportCanvas.toBlob((blob) => {
        if (!blob) {
          reject(new Error("Could not save this image"));
          return;
        }
        const url = URL.createObjectURL(blob);
        const ts = new Date();
        const stamp = ts.toISOString().slice(0, 19).replace(/[:T]/g, "-");
        const item: CapturedItem = {
          id: `photo-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          kind: "photo",
          source,
          metrics,
          pose,
          createdAt: ts,
          filename: `posture-photo-${stamp}.png`,
          blob,
          url,
          thumbUrl: url,
          score: metrics?.valid ? metrics.postureScore : null,
          facing: orientation ?? "Snapshot",
          summary: metrics?.valid ? metrics.primaryCue : "Capture",
          selected: true,
        };
        this.items.unshift(item);
        this.onCountChange(this.items.length);
        this.renderGallery();
        if (autoDownload) this.downloadBlob(blob, item.filename);
        resolve();
      }, "image/png"),
    );
  }

  toggleRecording(
    sourceCanvas: HTMLCanvasElement,
    metrics: PostureMetrics | null,
    autoDownload = false,
    source = "Video",
    orientation = "Video",
  ): boolean {
    if (this.isRecording) {
      if (this.mediaRecorder?.state === "recording") this.mediaRecorder.stop();
      return false;
    }

    if (typeof MediaRecorder === "undefined" || !sourceCanvas.captureStream) {
      alert("Video recording is not supported in this browser. Try Chrome, Edge, Firefox, or Safari 15+.");
      return false;
    }

    const mimeCandidates = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
    const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? "";

    try {
      const stream = sourceCanvas.captureStream(30);
      this.recChunks = [];
      this.recStartMs = performance.now();
      this.recSnapshotMetrics = metrics;
      this.recPosterUrl = sourceCanvas.toDataURL("image/jpeg", 0.72);

      this.mediaRecorder = mimeType
        ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 4_500_000 })
        : new MediaRecorder(stream);

      this.mediaRecorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) this.recChunks.push(ev.data);
      };

      this.mediaRecorder.onstop = () => {
        if (this.recTimerId !== null) {
          clearInterval(this.recTimerId);
          this.recTimerId = null;
        }
        const durationSec = Math.max(1, Math.round((performance.now() - this.recStartMs) / 1000));
        const finalMime = this.mediaRecorder?.mimeType || mimeType || "video/webm";
        const ext = finalMime.includes("mp4") ? "mp4" : "webm";
        const blob = new Blob(this.recChunks, { type: finalMime });
        const url = URL.createObjectURL(blob);
        const ts = new Date();
        const stamp = ts.toISOString().slice(0, 19).replace(/[:T]/g, "-");
        const m = this.recSnapshotMetrics;
        const item: CapturedItem = {
          id: `video-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          kind: "video",
          source,
          createdAt: ts,
          filename: `posture-video-${stamp}.${ext}`,
          blob,
          url,
          thumbUrl: this.recPosterUrl,
          score: m?.valid ? m.postureScore : null,
          facing: orientation,
          summary: m?.valid ? m.primaryCue : "Recorded session",
          durationSec,
          selected: true,
        };
        this.items.unshift(item);
        this.mediaRecorder = null;
        this.onRecStateChange(false, 0);
        this.onCountChange(this.items.length);
        this.renderGallery();
        if (autoDownload) this.downloadBlob(blob, item.filename);
      };

      this.mediaRecorder.start(250);
      this.onRecStateChange(true, 0);
      this.recTimerId = window.setInterval(() => {
        const sec = Math.floor((performance.now() - this.recStartMs) / 1000);
        this.onRecStateChange(true, sec);
      }, 500);
      return true;
    } catch (err) {
      alert(`Could not start video recording: ${err instanceof Error ? err.message : String(err)}`);
      return false;
    }
  }

  private bindEvents(): void {
    this.backdrop.querySelector("#btn-close-cap")!.addEventListener("click", () => this.close());
    this.backdrop.querySelector("#btn-close-cap-2")!.addEventListener("click", () => this.close());

    this.backdrop.querySelector("#btn-cap-back")!.addEventListener("click", () => {
      this.videoPlayer.pause();
      this.showGalleryView();
    });

    this.btnSelectAll.addEventListener("click", () => {
      const allSelected = this.items.length > 0 && this.items.every((it) => it.selected);
      this.items.forEach((it) => (it.selected = !allSelected));
      this.renderGallery();
    });

    this.btnDownloadSel.addEventListener("click", () => {
      const chosen = this.items.filter((it) => it.selected);
      chosen.forEach((it, idx) => {
        setTimeout(() => this.downloadBlob(it.blob, it.filename), idx * 180);
      });
    });

    // Annotation toolbar
    const hints: Record<DrawTool, string> = {
      arrow: "Drag to draw an arrow.",
      angle: "Tap 3 points (Point A → Vertex → Point B) to measure an angle in degrees.",
      line: "Drag to draw a straight plumb or reference line.",
      pen: "Draw freehand directly on the image.",
      circle: "Drag outward from center to highlight an anatomical area.",
      text: "Tap anywhere on the image to place a note.",
    };

    this.backdrop.querySelectorAll<HTMLButtonElement>(".tool-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.activeTool = (btn.dataset.tool as DrawTool) ?? "arrow";
        this.angleClicks = [];
        this.backdrop.querySelectorAll(".tool-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.toolHintEl.textContent = hints[this.activeTool];
        this.redrawAnnotations();
      });
    });

    this.backdrop.querySelectorAll<HTMLButtonElement>(".swatch").forEach((sw) => {
      sw.addEventListener("click", () => {
        this.activeColor = sw.dataset.color ?? "#f97316";
        this.backdrop.querySelectorAll(".swatch").forEach((s) => s.classList.remove("active"));
        sw.classList.add("active");
      });
    });

    this.backdrop.querySelector("#btn-annot-undo")!.addEventListener("click", () => {
      if (this.angleClicks.length > 0) this.angleClicks.pop();
      else this.shapes.pop();
      this.redrawAnnotations();
    });

    this.backdrop.querySelector("#btn-annot-clear")!.addEventListener("click", () => {
      this.shapes = [];
      this.angleClicks = [];
      this.redrawAnnotations();
    });

    this.backdrop.querySelector("#btn-annot-save")!.addEventListener("click", () => {
      if (!this.activeItem) return;
      this.redrawAnnotations();
      this.annotCanvas.toBlob((blob) => {
        if (!blob || !this.activeItem) return;
        const url = URL.createObjectURL(blob);
        this.activeItem.blob = blob;
        this.activeItem.url = url;
        this.activeItem.thumbUrl = url;
        const dlName = this.activeItem.filename.replace(/\.png$/i, "-annotated.png");
        this.downloadBlob(blob, dlName);
        this.renderGallery();
      }, "image/png");
    });

    // Video speed & freeze frame
    this.backdrop.querySelectorAll<HTMLButtonElement>(".speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rate = Number(btn.dataset.rate) || 1;
        this.videoPlayer.playbackRate = rate;
        this.backdrop.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
    });

    this.backdrop.querySelector("#btn-video-dl")!.addEventListener("click", () => {
      if (this.activeItem) this.downloadBlob(this.activeItem.blob, this.activeItem.filename);
    });

    this.backdrop.querySelector("#btn-video-freeze")!.addEventListener("click", () => {
      if (!this.videoPlayer.videoWidth || !this.videoPlayer.videoHeight) return;
      this.videoPlayer.pause();
      const c = document.createElement("canvas");
      c.width = this.videoPlayer.videoWidth;
      c.height = this.videoPlayer.videoHeight;
      const ctx = c.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(this.videoPlayer, 0, 0, c.width, c.height);
      c.toBlob((blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
        const frameItem: CapturedItem = {
          id: `frame-${Date.now()}`,
          kind: "photo",
          createdAt: new Date(),
          filename: `posture-frame-${stamp}.png`,
          blob,
          url,
          thumbUrl: url,
          score: this.activeItem?.score ?? null,
          facing: "Video Frame",
          summary: `Captured at ${this.videoPlayer.currentTime.toFixed(1)}s`,
          selected: true,
        };
        this.items.unshift(frameItem);
        this.onCountChange(this.items.length);
        this.renderGallery();
        this.openItemInViewer(frameItem);
      }, "image/png");
    });

    // Pointer drawing on annotation canvas
    const getPos = (ev: PointerEvent): [number, number] => {
      const rect = this.annotCanvas.getBoundingClientRect();
      const sx = this.annotCanvas.width / Math.max(rect.width, 1);
      const sy = this.annotCanvas.height / Math.max(rect.height, 1);
      return [(ev.clientX - rect.left) * sx, (ev.clientY - rect.top) * sy];
    };

    this.annotCanvas.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      const p = getPos(ev);

      if (this.activeTool === "text") {
        const note = window.prompt("Enter a note:");
        if (note && note.trim()) {
          this.shapes.push({
            tool: "text",
            color: this.activeColor,
            width: this.strokeWidth,
            pts: [p],
            text: note.trim(),
          });
          this.redrawAnnotations();
        }
        return;
      }

      if (this.activeTool === "angle") {
        this.angleClicks.push(p);
        if (this.angleClicks.length === 3) {
          this.shapes.push({
            tool: "angle",
            color: this.activeColor,
            width: this.strokeWidth,
            pts: [...this.angleClicks],
          });
          this.angleClicks = [];
        }
        this.redrawAnnotations();
        return;
      }

      this.isDrawing = true;
      this.annotCanvas.setPointerCapture(ev.pointerId);
      this.draftShape = {
        tool: this.activeTool,
        color: this.activeColor,
        width: this.strokeWidth,
        pts: [p, p],
      };
      this.redrawAnnotations();
    });

    this.annotCanvas.addEventListener("pointermove", (ev) => {
      if (!this.isDrawing || !this.draftShape) return;
      const p = getPos(ev);
      if (this.draftShape.tool === "pen") {
        this.draftShape.pts.push(p);
      } else {
        this.draftShape.pts[1] = p;
      }
      this.redrawAnnotations();
    });

    const finishDraw = (): void => {
      if (!this.isDrawing || !this.draftShape) return;
      this.isDrawing = false;
      this.shapes.push(this.draftShape);
      this.draftShape = null;
      this.redrawAnnotations();
    };
    this.annotCanvas.addEventListener("pointerup", finishDraw);
    this.annotCanvas.addEventListener("pointercancel", finishDraw);
  }

  private showGalleryView(): void {
    this.galleryView.classList.remove("hidden");
    this.viewerView.classList.add("hidden");
    this.renderGallery();
  }

  private renderGallery(): void {
    const selCount = this.items.filter((i) => i.selected).length;
    this.countSummaryEl.textContent = `${this.items.length} item${this.items.length === 1 ? "" : "s"} · Kept in this tab until reload. Download to keep.`;
    this.btnDownloadSel.textContent = `Download Selected (${selCount})`;
    this.btnDownloadSel.disabled = selCount === 0;
    this.btnSelectAll.textContent =
      this.items.length > 0 && selCount === this.items.length ? "Deselect All" : "Select All";

    this.emptyEl.classList.toggle("hidden", this.items.length > 0);
    this.gridEl.innerHTML = "";

    for (const item of this.items) {
      const card = document.createElement("div");
      card.className = `cap-thumb-card ${item.selected ? "selected" : ""}`;
      const timeStr = item.createdAt.toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
      const kindBadge = item.kind === "video" ? `VIDEO · ${item.durationSec ?? 1}s` : "PHOTO";
      card.innerHTML = `
        <div class="cap-thumb-media">
          <img src="${item.thumbUrl}" alt="${item.filename}" />
          <span class="cap-kind-pill ${item.kind}">${kindBadge} · ${item.source ?? "Capture"}</span>

          <label class="cap-check-wrap" title="Select for download">
            <input type="checkbox" aria-label="Select capture" ${item.selected ? "checked" : ""} />
          </label>
        </div>
        <div class="cap-thumb-meta">
          <div class="cap-thumb-title">${item.createdAt.toLocaleDateString()} · ${timeStr} · ${item.facing}</div>
          <div class="cap-thumb-actions">
            <button class="cap-mini-btn open-btn">${item.kind === "photo" ? "Annotate" : "Play / Freeze"}</button>
            <button class="cap-mini-btn dl-btn" title="Download" aria-label="Download capture">↓</button>
            <button class="cap-mini-btn del-btn" title="Delete" aria-label="Delete capture">✕</button>
          </div>
        </div>
      `;

      const chk = card.querySelector("input[type=checkbox]") as HTMLInputElement;
      chk.addEventListener("change", (ev) => {
        ev.stopPropagation();
        item.selected = chk.checked;
        this.renderGallery();
      });
      card.querySelector(".cap-check-wrap")!.addEventListener("click", (ev) => ev.stopPropagation());
      card.querySelector(".cap-thumb-media")!.addEventListener("click", () => this.openItemInViewer(item));
      card.querySelector(".open-btn")!.addEventListener("click", () => this.openItemInViewer(item));
      card
        .querySelector(".dl-btn")!
        .addEventListener("click", () => this.downloadBlob(item.blob, item.filename));
      card.querySelector(".del-btn")!.addEventListener("click", () => {
        URL.revokeObjectURL(item.url);
        this.items = this.items.filter((x) => x.id !== item.id);
        this.onCountChange(this.items.length);
        this.renderGallery();
      });

      this.gridEl.appendChild(card);
    }
  }

  private openItemInViewer(item: CapturedItem): void {
    this.activeItem = item;
    this.galleryView.classList.add("hidden");
    this.viewerView.classList.remove("hidden");
    this.viewerTitle.textContent = `${item.kind === "photo" ? "Annotate Photo" : "Review Video"} · ${item.facing}`;

    if (item.kind === "photo") {
      this.videoStage.classList.add("hidden");
      this.photoStage.classList.remove("hidden");
      this.shapes = [];
      this.angleClicks = [];
      this.draftShape = null;

      const img = new Image();
      img.onload = () => {
        this.baseImage = img;
        this.annotCanvas.width = img.naturalWidth;
        this.annotCanvas.height = img.naturalHeight;
        this.redrawAnnotations();
      };
      img.src = item.url;
    } else {
      this.photoStage.classList.add("hidden");
      this.videoStage.classList.remove("hidden");
      this.videoPlayer.src = item.url;
      this.videoPlayer.playbackRate = 1;
      this.backdrop.querySelectorAll(".speed-btn").forEach((b) => {
        b.classList.toggle("active", (b as HTMLElement).dataset.rate === "1");
      });
    }
  }

  private redrawAnnotations(): void {
    const ctx = this.annotCtx;
    const W = this.annotCanvas.width;
    const H = this.annotCanvas.height;
    ctx.clearRect(0, 0, W, H);
    if (this.baseImage) {
      ctx.drawImage(this.baseImage, 0, 0, W, H);
    }

    const scaleFactor = Math.max(W, H) / 720;
    const allShapes = this.draftShape ? [...this.shapes, this.draftShape] : this.shapes;

    for (const s of allShapes) {
      this.drawShape(ctx, s, scaleFactor);
    }

    // In-progress 3-click angle points
    if (this.angleClicks.length > 0) {
      ctx.save();
      ctx.strokeStyle = this.activeColor;
      ctx.fillStyle = this.activeColor;
      ctx.lineWidth = 3 * scaleFactor;
      for (const [px, py] of this.angleClicks) {
        ctx.beginPath();
        ctx.arc(px, py, 6 * scaleFactor, 0, Math.PI * 2);
        ctx.fill();
      }
      if (this.angleClicks.length === 2) {
        ctx.beginPath();
        ctx.moveTo(this.angleClicks[0][0], this.angleClicks[0][1]);
        ctx.lineTo(this.angleClicks[1][0], this.angleClicks[1][1]);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  private drawShape(ctx: CanvasRenderingContext2D, s: DrawShape, scaleFactor: number): void {
    ctx.save();
    const lw = s.width * scaleFactor;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    if (s.tool === "pen" && s.pts.length >= 2) {
      ctx.strokeStyle = "rgba(5,10,20,0.7)";
      ctx.lineWidth = lw + 3 * scaleFactor;
      ctx.beginPath();
      s.pts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      ctx.stroke();

      ctx.strokeStyle = s.color;
      ctx.lineWidth = lw;
      ctx.stroke();
    } else if (s.tool === "line" && s.pts.length >= 2) {
      const [a, b] = s.pts;
      ctx.strokeStyle = "rgba(5,10,20,0.7)";
      ctx.lineWidth = lw + 3 * scaleFactor;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = lw;
      ctx.stroke();
    } else if (s.tool === "arrow" && s.pts.length >= 2) {
      const [a, b] = s.pts;
      const ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
      const head = Math.max(18 * scaleFactor, lw * 4);
      const sx = b[0] - Math.cos(ang) * (head * 0.65);
      const sy = b[1] - Math.sin(ang) * (head * 0.65);

      ctx.strokeStyle = "rgba(5,10,20,0.8)";
      ctx.lineWidth = lw + 4 * scaleFactor;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(sx, sy);
      ctx.stroke();

      ctx.strokeStyle = s.color;
      ctx.lineWidth = lw * 1.25;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(sx, sy);
      ctx.stroke();

      ctx.fillStyle = s.color;
      ctx.strokeStyle = "rgba(5,10,20,0.85)";
      ctx.lineWidth = 2 * scaleFactor;
      ctx.beginPath();
      ctx.moveTo(b[0], b[1]);
      ctx.lineTo(b[0] - Math.cos(ang - 0.45) * head, b[1] - Math.sin(ang - 0.45) * head);
      ctx.lineTo(b[0] - Math.cos(ang + 0.45) * head, b[1] - Math.sin(ang + 0.45) * head);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else if (s.tool === "circle" && s.pts.length >= 2) {
      const [a, b] = s.pts;
      const r = Math.hypot(b[0] - a[0], b[1] - a[1]);
      ctx.strokeStyle = s.color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.arc(a[0], a[1], r, 0, Math.PI * 2);
      ctx.stroke();
    } else if (s.tool === "angle" && s.pts.length === 3) {
      const [p1, v, p2] = s.pts;
      const v1x = p1[0] - v[0];
      const v1y = p1[1] - v[1];
      const v2x = p2[0] - v[0];
      const v2y = p2[1] - v[1];
      const d1 = Math.hypot(v1x, v1y);
      const d2 = Math.hypot(v2x, v2y);
      const cosA = Math.min(Math.max((v1x * v2x + v1y * v2y) / Math.max(d1 * d2, 1e-5), -1), 1);
      const deg = (Math.acos(cosA) * 180) / Math.PI;

      ctx.strokeStyle = "rgba(5,10,20,0.8)";
      ctx.lineWidth = lw + 3 * scaleFactor;
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(v[0], v[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.stroke();

      ctx.strokeStyle = s.color;
      ctx.lineWidth = lw;
      ctx.stroke();

      for (const [px, py] of [p1, v, p2]) {
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.arc(px, py, 5 * scaleFactor, 0, Math.PI * 2);
        ctx.fill();
      }

      const label = `${deg.toFixed(1)}°`;
      const fontSize = Math.round(16 * scaleFactor);
      ctx.font = `700 ${fontSize}px Inter, system-ui, sans-serif`;
      const tw = ctx.measureText(label).width;
      const bx = v[0] + 12 * scaleFactor;
      const by = v[1] - 12 * scaleFactor;
      ctx.fillStyle = "rgba(5,10,20,0.85)";
      ctx.fillRect(bx - 6, by - fontSize, tw + 12, fontSize + 8);
      ctx.fillStyle = s.color;
      ctx.fillText(label, bx, by);
    } else if (s.tool === "text" && s.pts.length >= 1 && s.text) {
      const [p] = s.pts;
      const fontSize = Math.round(16 * scaleFactor);
      ctx.font = `700 ${fontSize}px Inter, system-ui, sans-serif`;
      const tw = ctx.measureText(s.text).width;
      ctx.fillStyle = "rgba(5,10,20,0.82)";
      ctx.fillRect(p[0] - 8, p[1] - fontSize, tw + 16, fontSize + 10);
      ctx.fillStyle = s.color;
      ctx.fillText(s.text, p[0], p[1]);
    }

    ctx.restore();
  }

  private downloadBlob(blob: Blob, filename: string): void {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}
