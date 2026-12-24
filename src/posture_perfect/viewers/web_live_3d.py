"""Local FastAPI + WebSocket + Three.js interactive 3D & Live AR Overlay Workbench.

Works cleanly on Wayland/Linux without GUI library conflicts, allows 360-degree 3D orbit
inspection of all 24 vertebrae + ribs + pelvis + limbs, AND supports hot-swapping estimators live!
"""

import asyncio
import base64
import json
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

from posture_perfect.core.registry import list_plugins, register_viewer
from posture_perfect.core.types import PipelineOutput
from posture_perfect.viewers.base import Viewer
from posture_perfect.viewers.render_2d import draw_anatomical_ar_overlay

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Posture Perfect — Live 3D Spine & Skeleton Workbench</title>
<style>
  :root { --bg: #0b1120; --panel: #111c33; --border: #243554; --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: Inter, system-ui, sans-serif; }
  body { background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 18px; background: var(--panel); border-bottom: 1px solid var(--border); gap: 12px;
  }
  header h1 { font-size: 16px; font-weight: 700; letter-spacing: 0.3px; color: #f8fafc; }
  .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  select, button {
    background: #1e293b; color: var(--text); border: 1px solid #334155;
    padding: 6px 10px; border-radius: 6px; font-size: 13px; cursor: pointer;
  }
  button:hover, select:hover { border-color: var(--accent); }
  button.active { background: #0ea5e9; color: #082f49; font-weight: 600; border-color: #38bdf8; }
  button.rec-on { background: #ef4444; color: #fff; border-color: #f87171; font-weight: 700; animation: pulse 1.2s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.65; } }
  main { flex: 1; display: grid; grid-template-columns: 1.15fr 1fr; gap: 10px; padding: 10px; min-height: 0; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden; position: relative; display: flex; flex-direction: column;
  }
  .card-title {
    padding: 8px 12px; font-size: 12px; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.6px; color: var(--muted); border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center;
  }
  #video-wrap { flex: 1; display: flex; align-items: center; justify-content: center; background: #050811; min-height: 0; }
  #ar-img { max-width: 100%; max-height: 100%; object-fit: contain; }
  #three-wrap { flex: 1; position: relative; min-height: 0; }
  .cam-btns { position: absolute; top: 44px; right: 10px; display: flex; gap: 6px; z-index: 10; }
  footer {
    display: grid; grid-template-columns: repeat(7, 1fr); gap: 8px;
    padding: 8px 10px 10px; background: var(--bg);
  }
  .metric {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px;
  }
  .metric .label { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .metric .val { font-size: 19px; font-weight: 700; margin-top: 2px; color: #f8fafc; }
  .metric .sub { font-size: 11px; color: #64748b; }
  .status-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; background: #22c55e; margin-right: 6px; }
</style>
</head>
<body>
<header>
  <div><span class="status-dot" id="dot"></span><h1 style="display:inline">Posture Perfect — Live 3D Spine Workbench</h1></div>
  <div class="controls">
    <label style="font-size:12px;color:#94a3b8;">Estimator:</label>
    <select id="est-select"></select>
    <button id="btn-rot-ccw" title="Rotate camera 90° counter-clockwise">↺ 90°</button>
    <button id="btn-rot-cw" title="Rotate camera 90° clockwise">↻ 90°</button>
    <span id="rot-badge" style="font-size:12px;color:#cbd5e1;min-width:34px;text-align:center;">0°</span>
    <button id="btn-mirror" title="Mirror video horizontally">Mirror</button>
    <button id="btn-rec" title="Record clean raw video clip to recordings/">● Rec</button>
    <span id="rec-status" style="font-size:12px;color:#f87171;min-width:52px;"></span>
    <button id="btn-ribs" class="active">Ribs</button>
    <button id="btn-scap" class="active">Scapulae</button>
    <button id="btn-limbs" class="active">Limbs</button>
    <span id="fps-badge" style="font-size:12px;color:#38bdf8;font-weight:600;">-- FPS</span>
  </div>
</header>

<main>
  <div class="card">
    <div class="card-title"><span>Live Camera AR Overlay (3D Projected Skeleton)</span><span id="active-est">--</span></div>
    <div id="video-wrap"><img id="ar-img" alt="Live AR Stream" /></div>
  </div>
  <div class="card">
    <div class="card-title"><span>Interactive 3D Anatomical Spine & Skeleton (Drag to Orbit)</span><span id="facing-lbl">Yaw --°</span></div>
    <div class="cam-btns">
      <button onclick="setCam('front')">Front</button>
      <button onclick="setCam('side')">Side (Sagittal)</button>
      <button onclick="setCam('back')">Back</button>
      <button onclick="setCam('top')">Top</button>
    </div>
    <div id="three-wrap"></div>
  </div>
</main>

<footer>
  <div class="metric"><div class="label">Posture Score</div><div class="val" id="m-score">--</div><div class="sub">Composite 0–100</div></div>
  <div class="metric"><div class="label">CVA (Neck)</div><div class="val" id="m-cva">--</div><div class="sub">Target &gt; 50°</div></div>
  <div class="metric"><div class="label">Thoracic Kyphosis</div><div class="val" id="m-kyph">--</div><div class="sub">Neutral 20–40°</div></div>
  <div class="metric"><div class="label">Lumbar Lordosis</div><div class="val" id="m-lord">--</div><div class="sub">Neutral 40–60°</div></div>
  <div class="metric"><div class="label">SVA Plumb</div><div class="val" id="m-sva">--</div><div class="sub">Neutral &lt; 4 cm</div></div>
  <div class="metric"><div class="label">Shoulder Level</div><div class="val" id="m-sh">--</div><div class="sub">Target ±2°</div></div>
  <div class="metric"><div class="label">Active Flags</div><div class="val" id="m-flags" style="font-size:12px;line-height:1.25;">Neutral</div><div class="sub">Live Diagnostics</div></div>
</footer>

<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
  }
}
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const wrap = document.getElementById('three-wrap');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x070d1a);

const camera = new THREE.PerspectiveCamera(45, wrap.clientWidth / Math.max(wrap.clientHeight, 1), 0.05, 30);
camera.position.set(0.0, 0.2, 2.2);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(wrap.clientWidth, wrap.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
wrap.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 0, 0);

scene.add(new THREE.AmbientLight(0xbcd0e8, 0.9));
const dir1 = new THREE.DirectionalLight(0xffffff, 1.3);
dir1.position.set(2, 3, 2);
scene.add(dir1);
const dir2 = new THREE.DirectionalLight(0x38bdf8, 0.6);
dir2.position.set(-2, -1, -2);
scene.add(dir2);

const grid = new THREE.GridHelper(2.4, 16, 0x334155, 0x1e293b);
grid.position.y = -0.85;
scene.add(grid);

// Plumb line through origin
const plumbGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, -0.85, 0), new THREE.Vector3(0, 0.95, 0)]);
const plumbLine = new THREE.Line(plumbGeo, new THREE.LineBasicMaterial({ color: 0x22c55e, transparent: true, opacity: 0.45 }));
scene.add(plumbLine);

const skelGroup = new THREE.Group();
scene.add(skelGroup);

const showOpts = { ribs: true, scap: true, limbs: true };
for (const [id, key] of [['btn-ribs', 'ribs'], ['btn-scap', 'scap'], ['btn-limbs', 'limbs']]) {
  const el = document.getElementById(id);
  el.onclick = () => { showOpts[key] = !showOpts[key]; el.classList.toggle('active', showOpts[key]); };
}

window.setCam = (view) => {
  if (view === 'front') camera.position.set(0, 0.1, 2.0);
  else if (view === 'side') camera.position.set(2.0, 0.1, 0);
  else if (view === 'back') camera.position.set(0, 0.1, -2.0);
  else if (view === 'top') camera.position.set(0, 2.2, 0.01);
  controls.target.set(0, 0, 0);
  controls.update();
};

const REGION_HEX = {
  sacrum: 0xcbd5e1, lumbar: 0x38bdf8, thoracic: 0xa855f7, cervical: 0x22c55e,
  ribcage: 0xe2e8f0, shoulder: 0xfbbf24, pelvis: 0xe2e8f0, head: 0xf1f5f9, limb: 0xdbeafe
};

function toThree(p, root) {
  // OpenCV (+X right, +Y down, +Z forward) -> Three.js (+X right, +Y up, -Z forward)
  return new THREE.Vector3(p[0] - root[0], -(p[1] - root[1]), -(p[2] - root[2]));
}

function addCylinderBetween(parent, a, b, radius, colorHex) {
  const dir = new THREE.Vector3().subVectors(b, a);
  const len = dir.length();
  if (len < 1e-4) return;
  const geo = new THREE.CylinderGeometry(radius, radius * 0.92, len, 10);
  const mat = new THREE.MeshStandardMaterial({ color: colorHex, roughness: 0.35, metalness: 0.1 });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(a).addScaledVector(dir, 0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  parent.add(mesh);
}

function rebuildSkeleton(skel) {
  while (skelGroup.children.length > 0) {
    const obj = skelGroup.children.pop();
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) obj.material.dispose();
  }
  if (!skel || !skel.valid || !skel.vertebrae || skel.vertebrae.length === 0) return;

  // Center around T12/mid-torso so subject stays centered in 3D orbit view
  const root = skel.vertebrae[6] ? skel.vertebrae[6].pos : skel.vertebrae[0].pos;

  // 1. Vertebrae (individual 3D cylinders + spinous processes + spinal chord)
  const chordPts = [];
  for (const v of skel.vertebrae) {
    const pos = toThree(v.pos, root);
    chordPts.push(pos);
    const col = REGION_HEX[v.region] || 0xf8fafc;
    const h = Math.max(v.len * 0.72, 0.012);
    const geo = new THREE.CylinderGeometry(v.rad, v.rad * 1.05, h, 12);
    const mat = new THREE.MeshStandardMaterial({ color: col, roughness: 0.3, metalness: 0.15 });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.copy(pos);
    // Align cylinder Y axis with vertebral superior axis (col 1 of rot)
    const upCv = [v.rot[0][1], v.rot[1][1], v.rot[2][1]];
    const up3 = new THREE.Vector3(upCv[0], -upCv[1], -upCv[2]).normalize();
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), up3);
    skelGroup.add(mesh);

    // Spinous process protruding posteriorly (-fwd)
    const fwdCv = [v.rot[0][2], v.rot[1][2], v.rot[2][2]];
    const post3 = new THREE.Vector3(-fwdCv[0], fwdCv[1], fwdCv[2]).normalize();
    const spEnd = pos.clone().addScaledVector(post3, v.rad * 1.45);
    addCylinderBetween(skelGroup, pos, spEnd, v.rad * 0.25, 0xf8fafc);
  }
  skelGroup.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(chordPts),
    new THREE.LineBasicMaterial({ color: 0xf8fafc })
  ));

  // 2. Rib Cage
  if (showOpts.ribs && skel.ribs) {
    const ribMat = new THREE.LineBasicMaterial({ color: 0xcbd5e1, transparent: true, opacity: 0.75 });
    for (const curve of skel.ribs) {
      const pts = curve.map(p => toThree(p, root));
      skelGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), ribMat));
    }
  }

  // 3. Scapulae
  if (showOpts.scap && skel.scapulae) {
    for (const poly of Object.values(skel.scapulae)) {
      const pts = poly.map(p => toThree(p, root));
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      geo.setIndex([0, 1, 2]);
      geo.computeVertexNormals();
      const mat = new THREE.MeshStandardMaterial({ color: 0xfbbf24, side: THREE.DoubleSide, transparent: true, opacity: 0.55 });
      skelGroup.add(new THREE.Mesh(geo, mat));
    }
  }

  // 4. Pelvis Ring
  if (skel.pelvis_ring) {
    const pts = skel.pelvis_ring.map(p => toThree(p, root));
    skelGroup.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0xf1f5f9 })
    ));
  }

  // 5. Skull + Sternum + Clavicles + Limbs
  for (const [name, b] of Object.entries(skel.bones || {})) {
    if (b.region === 'limb' && !showOpts.limbs) continue;
    const p0 = toThree(b.pos, root);
    if (name === 'skull') {
      const geo = new THREE.SphereGeometry(b.rad, 16, 14);
      const mat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, wireframe: true, transparent: true, opacity: 0.5 });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.copy(p0);
      skelGroup.add(mesh);
    } else if (b.end) {
      addCylinderBetween(skelGroup, p0, toThree(b.end, root), Math.max(b.rad, 0.008), REGION_HEX[b.region] || 0xe2e8f0);
    }
  }
}

function updateMetrics(m, estName, totalMs) {
  document.getElementById('active-est').textContent = estName || '--';
  const fps = totalMs > 0 ? (1000 / totalMs).toFixed(1) : '--';
  document.getElementById('fps-badge').textContent = `${fps} FPS (${(totalMs||0).toFixed(1)} ms)`;
  if (!m || !m.valid) return;
  document.getElementById('m-score').textContent = m.posture_score != null ? `${m.posture_score}/100` : '--';
  document.getElementById('m-cva').textContent = m.cva_deg != null ? `${m.cva_deg}°` : '--';
  document.getElementById('m-kyph').textContent = m.thoracic_kyphosis_deg != null ? `${m.thoracic_kyphosis_deg}°` : '--';
  document.getElementById('m-lord').textContent = m.lumbar_lordosis_deg != null ? `${m.lumbar_lordosis_deg}°` : '--';
  document.getElementById('m-sva').textContent = m.sva_cm != null ? `${m.sva_cm > 0 ? '+' : ''}${m.sva_cm} cm` : '--';
  document.getElementById('m-sh').textContent = m.shoulder_obliquity_deg != null ? `${m.shoulder_obliquity_deg > 0 ? '+' : ''}${m.shoulder_obliquity_deg}°` : '--';
  document.getElementById('facing-lbl').textContent = m.facing_angle_deg != null ? `Yaw ${m.facing_angle_deg}°` : 'Yaw --°';
  document.getElementById('m-flags').textContent = (m.flags && m.flags.length) ? m.flags.join(' • ') : 'Aligned / Neutral';
}

// Populate estimator selector & wire rotation/mirror/record controls
let currentRot = 0;
let currentMirror = false;
let isRecording = false;

function syncRotUI() {
  document.getElementById('rot-badge').textContent = `${currentRot}°`;
  document.getElementById('btn-mirror').classList.toggle('active', currentMirror);
}

function syncRecUI(rec, secs, lastFile) {
  isRecording = !!rec;
  const btn = document.getElementById('btn-rec');
  const st = document.getElementById('rec-status');
  btn.classList.toggle('rec-on', isRecording);
  btn.textContent = isRecording ? '■ Stop' : '● Rec';
  if (isRecording) {
    st.style.color = '#f87171';
    st.textContent = `${(secs || 0).toFixed(1)}s`;
  } else if (lastFile) {
    st.style.color = '#4ade80';
    st.textContent = `Saved: ${lastFile.split('/').pop()}`;
  } else {
    st.textContent = '';
  }
}

document.getElementById('btn-rec').onclick = async () => {
  const res = await fetch('/api/record/toggle', { method: 'POST' }).then(r => r.json());
  syncRecUI(res.recording, 0, res.last_saved_path);
};

async function applyRotation(deg) {
  currentRot = ((deg % 360) + 360) % 360;
  syncRotUI();
  await fetch('/api/set_rotation', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ rotate_deg: currentRot })
  });
}

document.getElementById('btn-rot-cw').onclick = () => applyRotation(currentRot + 90);
document.getElementById('btn-rot-ccw').onclick = () => applyRotation(currentRot - 90);
document.getElementById('btn-mirror').onclick = async () => {
  currentMirror = !currentMirror;
  syncRotUI();
  await fetch('/api/set_mirror', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mirror: currentMirror })
  });
};

fetch('/api/state').then(r => r.json()).then(st => {
  currentRot = st.rotate_deg || 0;
  currentMirror = !!st.mirror;
  syncRotUI();
  syncRecUI(st.recording, st.record_seconds, st.last_saved_path);
  const sel = document.getElementById('est-select');
  for (const name of (st.estimators || [])) {
    const opt = document.createElement('option');
    opt.value = name; opt.textContent = name;
    if (st.active_estimator && st.active_estimator.startsWith(name)) opt.selected = true;
    sel.appendChild(opt);
  }
  sel.onchange = () => fetch('/api/swap_estimator', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: sel.value })
  });
});

// Connect WebSocket with automatic retry while server initializes
const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
function connectWS() {
  const ws = new WebSocket(`${wsProto}//${location.host}/ws`);
  ws.onopen = () => { document.getElementById('dot').style.background = '#22c55e'; };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.jpeg_b64) document.getElementById('ar-img').src = 'data:image/jpeg;base64,' + msg.jpeg_b64;
    rebuildSkeleton(msg.skeleton);
    updateMetrics(msg.metrics, msg.estimator, msg.total_ms);
    if (msg.recording) syncRecUI(true, msg.record_seconds, null);
  };
  ws.onclose = () => {
    document.getElementById('dot').style.background = '#f59e0b';
    setTimeout(connectWS, 1000);
  };
  ws.onerror = () => ws.close();
}
connectWS();

window.addEventListener('resize', () => {
  camera.aspect = wrap.clientWidth / Math.max(wrap.clientHeight, 1);
  camera.updateProjectionMatrix();
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
});

(function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
})();
</script>
</body>
</html>
"""


@register_viewer("web_live_3d")
class WebLive3DViewer(Viewer):
    """Serves a live FastAPI + WebSocket + Three.js 3D anatomical viewer on localhost."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        jpeg_quality: int = 78,
        on_swap_estimator: Callable[[str], None] | None = None,
        on_set_rotation: Callable[[int], None] | None = None,
        on_set_mirror: Callable[[bool], None] | None = None,
        initial_rotate_deg: int = 0,
        initial_mirror: bool = False,
        initial_estimator: str = "",
        recordings_dir: str = "recordings",
        start_server: bool = True,
    ) -> None:
        import uvicorn
        from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
        from fastapi.responses import HTMLResponse

        self.host = host
        self.port = port
        self.jpeg_quality = jpeg_quality
        self.on_swap_estimator = on_swap_estimator
        self.on_set_rotation = on_set_rotation
        self.on_set_mirror = on_set_mirror
        self.rotate_deg = int(initial_rotate_deg) % 360
        self.mirror = bool(initial_mirror)
        self.active_estimator = initial_estimator
        self.recordings_dir = Path(recordings_dir)
        self._latest_payload: str | None = None
        self._lock = threading.Lock()
        self._stop = False
        self._recording = False
        self._rec_writer: cv2.VideoWriter | None = None
        self._rec_path: Path | None = None
        self._rec_start_t: float = 0.0
        self._rec_frames: int = 0
        self._rec_size: tuple[int, int] | None = None
        self._last_saved_path: str | None = None

        app = FastAPI(title="Posture Perfect Live 3D Workbench")
        self.app = app

        @app.get("/", response_class=HTMLResponse)
        async def index() -> str:
            return _HTML_PAGE

        @app.get("/favicon.ico", include_in_schema=False)
        async def favicon() -> Response:
            return Response(status_code=204)

        @app.get("/api/plugins")
        async def get_plugins() -> dict[str, list[str]]:
            return list_plugins()

        @app.get("/api/state")
        async def get_state() -> dict[str, Any]:
            with self._lock:
                secs = (time.perf_counter() - self._rec_start_t) if self._recording else 0.0
                return {
                    "estimators": list_plugins()["estimators"],
                    "active_estimator": self.active_estimator,
                    "rotate_deg": self.rotate_deg,
                    "mirror": self.mirror,
                    "recording": self._recording,
                    "record_seconds": round(secs, 1),
                    "last_saved_path": self._last_saved_path,
                }

        @app.post("/api/record/toggle")
        async def toggle_record() -> dict[str, Any]:
            with self._lock:
                if not self._recording:
                    self.recordings_dir.mkdir(parents=True, exist_ok=True)
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    self._rec_path = self.recordings_dir / f"rec_{ts}.mp4"
                    self._rec_writer = None
                    self._rec_size = None
                    self._rec_frames = 0
                    self._rec_start_t = time.perf_counter()
                    self._recording = True
                    print(f"[Posture Perfect] Recording started -> {self._rec_path}")
                    return {
                        "recording": True,
                        "path": str(self._rec_path),
                        "last_saved_path": self._last_saved_path,
                    }
                saved = self._stop_recording_locked()
                return {
                    "recording": False,
                    "frames": self._rec_frames,
                    "last_saved_path": saved,
                }

        @app.post("/api/swap_estimator")
        async def swap_est(body: dict[str, Any]) -> dict[str, str]:
            name = str(body.get("name", ""))
            if self.on_swap_estimator and name:
                self.active_estimator = name
                self.on_swap_estimator(name)
                return {"status": "ok", "estimator": name}
            return {"status": "ignored"}

        @app.post("/api/set_rotation")
        async def set_rot(body: dict[str, Any]) -> dict[str, Any]:
            deg = int(body.get("rotate_deg", 0)) % 360
            self.rotate_deg = deg
            if self.on_set_rotation:
                self.on_set_rotation(deg)
                return {"status": "ok", "rotate_deg": deg}
            return {"status": "ignored", "rotate_deg": deg}

        @app.post("/api/set_mirror")
        async def set_mir(body: dict[str, Any]) -> dict[str, Any]:
            mir = bool(body.get("mirror", False))
            self.mirror = mir
            if self.on_set_mirror:
                self.on_set_mirror(mir)
                return {"status": "ok", "mirror": mir}
            return {"status": "ignored", "mirror": mir}

        @app.websocket("/ws")
        async def ws_stream(ws: WebSocket) -> None:
            await ws.accept()
            last_sent: str | None = None
            try:
                while not self._stop:
                    with self._lock:
                        payload = self._latest_payload
                    if payload is not None and payload is not last_sent:
                        await ws.send_text(payload)
                        last_sent = payload
                    await asyncio.sleep(0.015)
            except WebSocketDisconnect:
                return

        self._config = uvicorn.Config(app, host=host, port=port, log_level="warning")
        self._server = uvicorn.Server(self._config) if start_server else None
        self._thread = None
        if self._server is not None:
            self._thread = threading.Thread(target=self._server.run, daemon=True)
            self._thread.start()
            print(f"\n[Posture Perfect] Live 3D + AR Workbench running at: http://{host}:{port}\n")

    def _stop_recording_locked(self) -> str | None:
        self._recording = False
        saved: str | None = None
        if self._rec_writer is not None:
            self._rec_writer.release()
            self._rec_writer = None
        if self._rec_path is not None and self._rec_frames > 0:
            saved = str(self._rec_path)
            self._last_saved_path = saved
            print(f"[Posture Perfect] Recording saved ({self._rec_frames} frames) -> {saved}")
        self._rec_path = None
        self._rec_size = None
        return saved

    def show(self, output: PipelineOutput) -> bool:
        if self._stop:
            return False

        # Save clean raw (already rotated/mirrored) frame if recording is active
        with self._lock:
            is_rec = self._recording
            rec_secs = (time.perf_counter() - self._rec_start_t) if is_rec else 0.0
            if is_rec and self._rec_path is not None:
                raw_bgr = output.frame.image_bgr
                h, w = raw_bgr.shape[:2]
                if self._rec_writer is None:
                    self._rec_writer = cv2.VideoWriter(
                        str(self._rec_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h)
                    )
                    self._rec_size = (w, h)
                elif self._rec_size != (w, h):
                    # If user rotated mid-recording, resize gracefully to match writer dims
                    raw_bgr = cv2.resize(raw_bgr, self._rec_size)
                self._rec_writer.write(raw_bgr)
                self._rec_frames += 1

        vis = draw_anatomical_ar_overlay(
            output, show_ribs=True, show_scapulae=True, show_hud=False, show_vertebra_labels=True
        )
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        jpeg_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

        payload = json.dumps({
            "frame_idx": output.frame.frame_idx,
            "estimator": output.raw.estimator_name,
            "total_ms": round(output.timings_ms.get("total_ms", 0.0), 2),
            "jpeg_b64": jpeg_b64,
            "skeleton": output.skeleton.to_wire_dict(),
            "metrics": output.metrics.to_dict(),
            "recording": is_rec,
            "record_seconds": round(rec_secs, 1),
        })
        with self._lock:
            self._latest_payload = payload
        return True

    def close(self) -> None:
        self._stop = True
        with self._lock:
            if self._recording:
                self._stop_recording_locked()
        if self._server is not None:
            self._server.should_exit = True
