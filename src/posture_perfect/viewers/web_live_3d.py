"""Local FastAPI + WebSocket + Three.js interactive 3D Anatomical Spine & Live AR Workbench.

Features:
- Split-screen live AR camera overlay (with plumb line) + sculpted Three.js 3D anatomical skeleton
- Live hot-swapping between all registered estimators (nlf, fusion_nlf, nlf_smpl, spinepose, rtmw3d, fusion, mediapipe)
- In-browser Source Switcher (Live Camera or any .mp4 clip in recordings/) + Play/Pause/Step/Frame Scrubber
- Live 90/180/270 camera rotation, horizontal mirror, and clean raw MP4 Record/Stop
- Phase II Preview: Ideal Target Ghost Spine + 3D Corrective Vectors + Vertebral Deviation Heatmap + 3D Skin Cloud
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
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;
    padding: 8px 14px; background: var(--panel); border-bottom: 1px solid var(--border); gap: 8px;
  }
  header h1 { font-size: 15px; font-weight: 700; letter-spacing: 0.2px; color: #f8fafc; white-space: nowrap; }
  .controls { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  select, button {
    background: #1e293b; color: var(--text); border: 1px solid #334155;
    padding: 5px 9px; border-radius: 6px; font-size: 12px; cursor: pointer;
  }
  button:hover, select:hover { border-color: var(--accent); }
  button.active { background: #0ea5e9; color: #082f49; font-weight: 600; border-color: #38bdf8; }
  button.ghost-on { background: #10b981; color: #052e16; font-weight: 700; border-color: #34d399; }
  button.heat-on { background: #f59e0b; color: #451a03; font-weight: 700; border-color: #fbbf24; }
  button.rec-on { background: #ef4444; color: #fff; border-color: #f87171; font-weight: 700; animation: pulse 1.2s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.65; } }
  #playback-bar {
    display: none; align-items: center; gap: 10px; padding: 6px 14px;
    background: #0f172a; border-bottom: 1px solid var(--border); font-size: 12px;
  }
  #playback-bar.visible { display: flex; }
  #scrub { flex: 1; accent-color: #38bdf8; cursor: pointer; }
  main { flex: 1; display: grid; grid-template-columns: 1.05fr 1fr; gap: 10px; padding: 10px; min-height: 0; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden; position: relative; display: flex; flex-direction: column;
  }
  .card-title {
    padding: 7px 12px; font-size: 11px; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.6px; color: var(--muted); border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center;
  }
  #video-wrap { flex: 1; display: flex; align-items: center; justify-content: center; background: #050811; min-height: 0; }
  #ar-img { max-width: 100%; max-height: 100%; object-fit: contain; }
  #three-wrap { flex: 1; position: relative; min-height: 0; }
  .cam-btns { position: absolute; top: 38px; right: 10px; display: flex; gap: 5px; z-index: 10; }
  footer {
    display: grid; grid-template-columns: repeat(8, 1fr); gap: 8px;
    padding: 6px 10px 10px; background: var(--bg);
  }
  .metric {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 7px 9px;
  }
  .metric .label { font-size: 10px; color: var(--muted); text-transform: uppercase; }
  .metric .val { font-size: 18px; font-weight: 700; margin-top: 2px; color: #f8fafc; }
  .metric .sub { font-size: 10px; color: #64748b; }
  .status-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; background: #22c55e; margin-right: 6px; }
</style>
</head>
<body>
<header>
  <div><span class="status-dot" id="dot"></span><h1 style="display:inline">Posture Perfect — 3D Spine Workbench</h1></div>
  <div class="controls">
    <select id="src-select" title="Switch between live webcam and recorded clips"></select>
    <select id="est-select" title="Hot-swap 3D pose/skeleton estimator"></select>
    <button id="btn-rot-ccw" title="Rotate 90° CCW">↺ 90°</button>
    <button id="btn-rot-cw" title="Rotate 90° CW">↻ 90°</button>
    <span id="rot-badge" style="font-size:12px;color:#cbd5e1;min-width:28px;text-align:center;">0°</span>
    <button id="btn-mirror">Mirror</button>
    <button id="btn-rec" title="Record clean raw MP4 clip">● Rec</button>
    <span id="rec-status" style="font-size:11px;color:#f87171;"></span>
    <span style="color:#334155;">|</span>
    <button id="btn-ribs" class="active">Ribs</button>
    <button id="btn-scap" class="active">Scapulae</button>
    <button id="btn-limbs" class="active">Limbs</button>
    <button id="btn-ghost" title="Phase II Preview: Ideal neutral spine target + correction vectors">Target Ghost</button>
    <button id="btn-heat" title="Color vertebrae by live deviation from neutral alignment">Heatmap</button>
    <button id="btn-skin" class="active" title="Show 3D SMPL body surface cloud when using nlf_smpl">Skin</button>
    <span id="fps-badge" style="font-size:12px;color:#38bdf8;font-weight:600;margin-left:4px;">-- FPS</span>
  </div>
</header>

<div id="playback-bar">
  <button id="btn-step-back" title="Previous frame">⏮ -1</button>
  <button id="btn-play-pause">⏸ Pause</button>
  <button id="btn-step-fwd" title="Next frame">⏭ +1</button>
  <input id="scrub" type="range" min="0" max="100" value="0" />
  <span id="frame-lbl" style="color:#94a3b8;min-width:95px;text-align:right;">f=0 / 0</span>
</div>

<main>
  <div class="card">
    <div class="card-title"><span>Live AR Video Overlay (3D Projected Spine &amp; Plumb Line)</span><span id="active-est">--</span></div>
    <div id="video-wrap"><img id="ar-img" alt="Live AR Stream" /></div>
  </div>
  <div class="card">
    <div class="card-title"><span>Interactive 3D Anatomical Spine &amp; Skeleton (Drag to Orbit)</span><span id="facing-lbl">Yaw --°</span></div>
    <div class="cam-btns">
      <button onclick="setCam('front')">Front</button>
      <button onclick="setCam('side_r')">Side R</button>
      <button onclick="setCam('side_l')">Side L</button>
      <button onclick="setCam('back')">Back</button>
      <button onclick="setCam('top')">Top</button>
    </div>
    <div id="three-wrap"></div>
  </div>
</main>

<footer>
  <div class="metric"><div class="label">Posture Score</div><div class="val" id="m-score">--</div><div class="sub">Composite 0–100</div></div>
  <div class="metric"><div class="label">CVA (Neck)</div><div class="val" id="m-cva">--</div><div class="sub">Target &gt; 50°</div></div>
  <div class="metric"><div class="label">Kyphosis T4–12</div><div class="val" id="m-kyph">--</div><div class="sub">Neutral 20–40°</div></div>
  <div class="metric"><div class="label">Lordosis L1–S1</div><div class="val" id="m-lord">--</div><div class="sub">Neutral 40–60°</div></div>
  <div class="metric"><div class="label">SVA Plumb</div><div class="val" id="m-sva">--</div><div class="sub">Neutral &lt; 4 cm</div></div>
  <div class="metric"><div class="label">Pelvic Tilt</div><div class="val" id="m-pelv">--</div><div class="sub">Neutral 5–12°</div></div>
  <div class="metric"><div class="label">Shoulder Level</div><div class="val" id="m-sh">--</div><div class="sub">Target ±2°</div></div>
  <div class="metric"><div class="label">Active Flags</div><div class="val" id="m-flags" style="font-size:11px;line-height:1.25;">Neutral</div><div class="sub">Live Diagnostics</div></div>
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

const camera = new THREE.PerspectiveCamera(44, wrap.clientWidth / Math.max(wrap.clientHeight, 1), 0.05, 30);
camera.position.set(1.45, 0.15, 1.45);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(wrap.clientWidth, wrap.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
wrap.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 0, 0);

scene.add(new THREE.AmbientLight(0xcbe0f5, 0.85));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
keyLight.position.set(2.2, 3.0, 2.5);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.75);
rimLight.position.set(-2.5, 0.5, -2.2);
scene.add(rimLight);
const fillLight = new THREE.DirectionalLight(0xfef3c7, 0.35);
fillLight.position.set(0, -2.0, 1.5);
scene.add(fillLight);

const grid = new THREE.GridHelper(2.4, 16, 0x334155, 0x1e293b);
grid.position.y = -0.95;
scene.add(grid);

const skelGroup = new THREE.Group();
scene.add(skelGroup);

const showOpts = { ribs: true, scap: true, limbs: true, ghost: false, heat: false, skin: true };
for (const [id, key, cls] of [
  ['btn-ribs', 'ribs', 'active'],
  ['btn-scap', 'scap', 'active'],
  ['btn-limbs', 'limbs', 'active'],
  ['btn-ghost', 'ghost', 'ghost-on'],
  ['btn-heat', 'heat', 'heat-on'],
  ['btn-skin', 'skin', 'active'],
]) {
  const el = document.getElementById(id);
  el.onclick = () => { showOpts[key] = !showOpts[key]; el.classList.toggle(cls, showOpts[key]); };
}

window.setCam = (view) => {
  if (view === 'front') camera.position.set(0, 0.1, 2.15);
  else if (view === 'side_r') camera.position.set(2.15, 0.1, 0);
  else if (view === 'side_l') camera.position.set(-2.15, 0.1, 0);
  else if (view === 'back') camera.position.set(0, 0.1, -2.15);
  else if (view === 'top') camera.position.set(0, 2.35, 0.01);
  controls.target.set(0, 0, 0);
  controls.update();
};

const REGION_HEX = {
  sacrum: 0xdbeafe, lumbar: 0x38bdf8, thoracic: 0xa855f7, cervical: 0x22c55e,
  ribcage: 0xe2e8f0, shoulder: 0xfbbf24, pelvis: 0xe2e8f0, head: 0xf1f5f9, limb: 0xe2e8f0
};

// Physiological neutral sagittal S-curve offsets (m) for Ghost Target Spine preview
const NEUTRAL_S_OFFSET = [
  0.000,
  0.012, 0.022, 0.026, 0.020, 0.008,
  -0.006, -0.018, -0.028, -0.036, -0.042, -0.045, -0.044, -0.040, -0.033, -0.024, -0.014, -0.004,
  0.004, 0.010, 0.014, 0.016, 0.014, 0.008, 0.002
];

function toThree(p, root) {
  return new THREE.Vector3(p[0] - root[0], -(p[1] - root[1]), -(p[2] - root[2]));
}

function addBoneSegment(parent, a, b, radius, colorHex, opacity = 1.0) {
  const dir = new THREE.Vector3().subVectors(b, a);
  const len = dir.length();
  if (len < 1e-4) return;
  const geo = new THREE.CylinderGeometry(radius * 0.88, radius, len, 10);
  const mat = new THREE.MeshStandardMaterial({
    color: colorHex, roughness: 0.35, metalness: 0.12,
    transparent: opacity < 1.0, opacity
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(a).addScaledVector(dir, 0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  parent.add(mesh);
}

function addJointSphere(parent, p, radius, colorHex) {
  const geo = new THREE.SphereGeometry(radius, 10, 8);
  const mat = new THREE.MeshStandardMaterial({ color: colorHex, roughness: 0.3, metalness: 0.15 });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(p);
  parent.add(mesh);
}

function addTubeCurve(parent, pts, radius, colorHex, opacity = 0.88) {
  if (pts.length < 2) return;
  const curve = new THREE.CatmullRomCurve3(pts);
  const geo = new THREE.TubeGeometry(curve, Math.max(pts.length * 2, 10), radius, 6, false);
  const mat = new THREE.MeshStandardMaterial({
    color: colorHex, roughness: 0.4, metalness: 0.08,
    transparent: opacity < 1.0, opacity
  });
  parent.add(new THREE.Mesh(geo, mat));
}

function deviationColorHex(errMeters) {
  // 0..2cm = emerald, 2..6cm = amber, >8cm = red
  if (errMeters < 0.025) return 0x22c55e;
  if (errMeters < 0.065) return 0xf59e0b;
  return 0xef4444;
}

function rebuildSkeleton(skel) {
  while (skelGroup.children.length > 0) {
    const obj = skelGroup.children.pop();
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) obj.material.dispose();
  }
  if (!skel || !skel.valid || !skel.vertebrae || skel.vertebrae.length === 0) return;

  const root = skel.vertebrae[6] ? skel.vertebrae[6].pos : skel.vertebrae[0].pos;

  // Compute Ideal Neutral Target Spine anchored at S1 facing subject's horizontal yaw
  const s1Pos = toThree(skel.vertebrae[0].pos, root);
  const c1Pos = toThree(skel.vertebrae[skel.vertebrae.length - 1].pos, root);
  const spineHeight = Math.max(c1Pos.y - s1Pos.y, 0.42);
  const t6 = skel.vertebrae[Math.min(12, skel.vertebrae.length - 1)];
  const fwdCv = [t6.rot[0][2], t6.rot[1][2], t6.rot[2][2]];
  const horizFwd = new THREE.Vector3(fwdCv[0], 0, -fwdCv[2]);
  if (horizFwd.length() < 1e-4) horizFwd.set(0, 0, 1); else horizFwd.normalize();

  const ghostPts = [];
  for (let i = 0; i < skel.vertebrae.length; i++) {
    const frac = i / Math.max(skel.vertebrae.length - 1, 1);
    const sOff = NEUTRAL_S_OFFSET[i] || 0;
    const gp = new THREE.Vector3(
      s1Pos.x + horizFwd.x * sOff,
      s1Pos.y + frac * spineHeight,
      s1Pos.z + horizFwd.z * sOff
    );
    ghostPts.push(gp);
  }

  // Plumb line anchored cleanly at S1
  const plumbGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(s1Pos.x, -0.95, s1Pos.z),
    new THREE.Vector3(s1Pos.x, s1Pos.y + spineHeight + 0.22, s1Pos.z),
  ]);
  skelGroup.add(new THREE.Line(plumbGeo, new THREE.LineBasicMaterial({ color: 0x22c55e, transparent: true, opacity: 0.55 })));

  // 1. Sculpted 3D Vertebrae + Intervertebral Discs + Spinous & Transverse Processes
  const chordPts = [];
  for (let i = 0; i < skel.vertebrae.length; i++) {
    const v = skel.vertebrae[i];
    const pos = toThree(v.pos, root);
    chordPts.push(pos);

    const errM = ghostPts[i] ? pos.distanceTo(ghostPts[i]) : 0;
    const col = showOpts.heat ? deviationColorHex(errM) : (REGION_HEX[v.region] || 0xf8fafc);

    const h = Math.max(v.len * 0.62, 0.011);
    const upCv = [v.rot[0][1], v.rot[1][1], v.rot[2][1]];
    const up3 = new THREE.Vector3(upCv[0], -upCv[1], -upCv[2]).normalize();
    const rCv = [v.rot[0][0], v.rot[1][0], v.rot[2][0]];
    const r3 = new THREE.Vector3(rCv[0], -rCv[1], -rCv[2]).normalize();
    const fCv = [v.rot[0][2], v.rot[1][2], v.rot[2][2]];
    const post3 = new THREE.Vector3(-fCv[0], fCv[1], fCv[2]).normalize();

    // Vertebral body
    const vGeo = new THREE.CylinderGeometry(v.rad * 0.96, v.rad * 1.04, h, 14);
    const vMat = new THREE.MeshStandardMaterial({ color: col, roughness: 0.28, metalness: 0.16 });
    const vMesh = new THREE.Mesh(vGeo, vMat);
    vMesh.position.copy(pos);
    vMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), up3);
    skelGroup.add(vMesh);

    // Intervertebral disc spacer below vertebra
    if (i > 0) {
      const dGeo = new THREE.CylinderGeometry(v.rad * 0.92, v.rad * 0.92, h * 0.34, 12);
      const dMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.6, metalness: 0.05 });
      const dMesh = new THREE.Mesh(dGeo, dMat);
      dMesh.position.copy(pos).addScaledVector(up3, -h * 0.68);
      dMesh.quaternion.copy(vMesh.quaternion);
      skelGroup.add(dMesh);
    }

    // Spinous process (posterior ridge)
    const spEnd = pos.clone().addScaledVector(post3, v.rad * 1.55).addScaledVector(up3, -h * 0.2);
    addBoneSegment(skelGroup, pos, spEnd, v.rad * 0.22, 0xf1f5f9);

    // Left & Right Transverse processes
    const tpL = pos.clone().addScaledVector(r3, -v.rad * 1.45).addScaledVector(post3, v.rad * 0.35);
    const tpR = pos.clone().addScaledVector(r3,  v.rad * 1.45).addScaledVector(post3, v.rad * 0.35);
    addBoneSegment(skelGroup, tpL, tpR, v.rad * 0.18, 0xe2e8f0);
  }
  addTubeCurve(skelGroup, chordPts, 0.004, 0xf8fafc, 0.7);

  // 2. Phase II Preview: Ideal Neutral Ghost Spine + 3D Corrective Vector Arrows
  if (showOpts.ghost) {
    addTubeCurve(skelGroup, ghostPts, 0.011, 0x10b981, 0.38);
    for (const keyIdx of [3, 12, 18, 24]) {
      if (keyIdx >= skel.vertebrae.length) continue;
      const liveP = toThree(skel.vertebrae[keyIdx].pos, root);
      const tgtP = ghostPts[keyIdx];
      const delta = new THREE.Vector3().subVectors(tgtP, liveP);
      const dist = delta.length();
      if (dist > 0.025) {
        const arrow = new THREE.ArrowHelper(delta.normalize(), liveP, dist, 0xf97316, Math.min(dist * 0.35, 0.045), 0.024);
        skelGroup.add(arrow);
      }
    }
  }

  // 3. Smooth Curved 3D TubeGeometry Rib Cage (24 ribs!)
  if (showOpts.ribs && skel.ribs) {
    for (const curve of skel.ribs) {
      const pts = curve.map(p => toThree(p, root));
      addTubeCurve(skelGroup, pts, 0.0052, 0xdce6f2, 0.78);
    }
  }

  // 4. Sculpted Scapulae
  if (showOpts.scap && skel.scapulae) {
    for (const poly of Object.values(skel.scapulae)) {
      const pts = poly.map(p => toThree(p, root));
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      geo.setIndex([0, 1, 2]);
      geo.computeVertexNormals();
      const mat = new THREE.MeshStandardMaterial({ color: 0xfbbf24, side: THREE.DoubleSide, transparent: true, opacity: 0.62, roughness: 0.4 });
      skelGroup.add(new THREE.Mesh(geo, mat));
    }
  }

  // 5. 3D TubeGeometry Pelvis Ring
  if (skel.pelvis_ring) {
    const pts = skel.pelvis_ring.map(p => toThree(p, root));
    addTubeCurve(skelGroup, pts, 0.011, 0xe2e8f0, 0.88);
  }

  // 6. Skull, Sternum, Clavicles & Tapered Limbs with Condyle Joints
  for (const [name, b] of Object.entries(skel.bones || {})) {
    if (b.region === 'limb' && !showOpts.limbs) continue;
    const p0 = toThree(b.pos, root);
    if (name === 'skull') {
      const geo = new THREE.SphereGeometry(b.rad, 20, 16);
      const mat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, transparent: true, opacity: 0.24, roughness: 0.5 });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.copy(p0);
      mesh.scale.set(0.86, 1.08, 1.02);
      skelGroup.add(mesh);
      const wire = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.IcosahedronGeometry(b.rad * 0.96, 1)),
        new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.35 })
      );
      wire.position.copy(p0);
      wire.scale.set(0.86, 1.08, 1.02);
      skelGroup.add(wire);
    } else if (b.end) {
      const p1 = toThree(b.end, root);
      const rad = Math.max(b.rad, 0.0085);
      const col = REGION_HEX[b.region] || 0xe2e8f0;
      addBoneSegment(skelGroup, p0, p1, rad, col);
      addJointSphere(skelGroup, p0, rad * 1.28, 0xf8fafc);
      addJointSphere(skelGroup, p1, rad * 1.15, 0xf8fafc);
    }
  }

  // 7. Translucent 3D SMPL Skin Surface Cloud (when using nlf_smpl!)
  if (showOpts.skin && skel.body_surface && skel.body_surface.length > 0) {
    const posArr = new Float32Array(skel.body_surface.length * 3);
    for (let i = 0; i < skel.body_surface.length; i++) {
      const v = toThree(skel.body_surface[i], root);
      posArr[i * 3] = v.x;
      posArr[i * 3 + 1] = v.y;
      posArr[i * 3 + 2] = v.z;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
    const mat = new THREE.PointsMaterial({ color: 0x7dd3fc, size: 0.016, transparent: true, opacity: 0.35 });
    skelGroup.add(new THREE.Points(geo, mat));
  }
}

function updateMetrics(m, estName, totalMs) {
  document.getElementById('active-est').textContent = estName || '--';
  const fps = totalMs > 0 ? (1000 / totalMs).toFixed(1) : '--';
  document.getElementById('fps-badge').textContent = `${fps} FPS (${(totalMs||0).toFixed(1)} ms)`;
  if (!m || !m.valid) return;
  document.getElementById('m-score').textContent = m.posture_score != null ? `${m.posture_score}/100` : '--';
  document.getElementById('m-cva').textContent = m.cva_deg != null ? `${m.cva_deg}°` : '--';
  document.getElementById('m-kyph').textContent = m.thoracic_kyphosis_deg != null ? `${m.thoracic_kyphosis_deg > 0 ? '+' : ''}${m.thoracic_kyphosis_deg}°` : '--';
  document.getElementById('m-lord').textContent = m.lumbar_lordosis_deg != null ? `${m.lumbar_lordosis_deg > 0 ? '+' : ''}${m.lumbar_lordosis_deg}°` : '--';
  document.getElementById('m-sva').textContent = m.sva_cm != null ? `${m.sva_cm > 0 ? '+' : ''}${m.sva_cm} cm` : '--';
  document.getElementById('m-pelv').textContent = m.pelvic_tilt_deg != null ? `${m.pelvic_tilt_deg > 0 ? '+' : ''}${m.pelvic_tilt_deg}°` : '--';
  document.getElementById('m-sh').textContent = m.shoulder_obliquity_deg != null ? `${m.shoulder_obliquity_deg > 0 ? '+' : ''}${m.shoulder_obliquity_deg}°` : '--';
  document.getElementById('facing-lbl').textContent = m.facing_angle_deg != null ? `Yaw ${m.facing_angle_deg}°` : 'Yaw --°';
  document.getElementById('m-flags').textContent = (m.flags && m.flags.length) ? m.flags.join(' • ') : 'Aligned / Neutral';
}

// Controls state
let currentRot = 0;
let currentMirror = false;
let isRecording = false;
let isPaused = false;
let scrubbing = false;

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
    refreshState();
  } else {
    st.textContent = '';
  }
}

function syncPlaybackUI(pb) {
  const bar = document.getElementById('playback-bar');
  if (!pb || !pb.is_video) {
    bar.classList.remove('visible');
    return;
  }
  bar.classList.add('visible');
  isPaused = !!pb.paused;
  document.getElementById('btn-play-pause').textContent = isPaused ? '▶ Play' : '⏸ Pause';
  const scrub = document.getElementById('scrub');
  scrub.max = Math.max(0, (pb.total_frames || 1) - 1);
  if (!scrubbing) scrub.value = pb.frame_idx || 0;
  document.getElementById('frame-lbl').textContent = `f=${pb.frame_idx || 0} / ${pb.total_frames || 0}`;
}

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
document.getElementById('btn-rec').onclick = async () => {
  const res = await fetch('/api/record/toggle', { method: 'POST' }).then(r => r.json());
  syncRecUI(res.recording, 0, res.last_saved_path);
};

async function sendPlayback(payload) {
  await fetch('/api/playback', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
}
document.getElementById('btn-play-pause').onclick = () => sendPlayback({ action: isPaused ? 'play' : 'pause' });
document.getElementById('btn-step-back').onclick = () => sendPlayback({ action: 'step', delta: -1 });
document.getElementById('btn-step-fwd').onclick = () => sendPlayback({ action: 'step', delta: 1 });
const scrubEl = document.getElementById('scrub');
scrubEl.oninput = () => { scrubbing = true; sendPlayback({ action: 'seek', frame_idx: parseInt(scrubEl.value, 10) }); };
scrubEl.onchange = () => { scrubbing = false; };

function refreshState() {
  fetch('/api/state').then(r => r.json()).then(st => {
    currentRot = st.rotate_deg || 0;
    currentMirror = !!st.mirror;
    syncRotUI();
    syncRecUI(st.recording, st.record_seconds, null);

    const estSel = document.getElementById('est-select');
    estSel.innerHTML = '';
    for (const name of (st.estimators || [])) {
      const opt = document.createElement('option');
      opt.value = name; opt.textContent = name;
      if (st.active_estimator && (st.active_estimator === name || st.active_estimator.startsWith(name + ':'))) opt.selected = true;
      estSel.appendChild(opt);
    }
    estSel.onchange = () => fetch('/api/swap_estimator', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: estSel.value })
    });

    const srcSel = document.getElementById('src-select');
    srcSel.innerHTML = '';
    for (const s of (st.sources || [])) {
      const opt = document.createElement('option');
      opt.value = s.id; opt.textContent = s.label;
      if (st.active_source === s.id) opt.selected = true;
      srcSel.appendChild(opt);
    }
    srcSel.onchange = () => fetch('/api/select_source', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source_id: srcSel.value })
    });
  });
}
refreshState();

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
    syncPlaybackUI(msg.playback);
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
    """Serves the interactive FastAPI + WebSocket + Three.js 3D anatomical viewer on localhost."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        jpeg_quality: int = 80,
        on_swap_estimator: Callable[[str], None] | None = None,
        on_set_rotation: Callable[[int], None] | None = None,
        on_set_mirror: Callable[[bool], None] | None = None,
        on_select_source: Callable[[str], None] | None = None,
        on_playback: Callable[[dict[str, Any]], None] | None = None,
        initial_rotate_deg: int = 0,
        initial_mirror: bool = False,
        initial_estimator: str = "",
        initial_source: str = "webcam",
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
        self.on_select_source = on_select_source
        self.on_playback = on_playback
        self.rotate_deg = int(initial_rotate_deg) % 360
        self.mirror = bool(initial_mirror)
        self.active_estimator = initial_estimator
        self.active_source = initial_source
        self.recordings_dir = Path(recordings_dir)
        self.playback_info: dict[str, Any] = {"is_video": False}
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
            sources = [{"id": "webcam", "label": "📷 Live Webcam (/dev/video0)"}]
            if self.recordings_dir.exists():
                for p in sorted(self.recordings_dir.glob("*.mp4"), reverse=True):
                    sources.append({"id": f"video:{p}", "label": f"🎞 {p.name}"})
            with self._lock:
                secs = (time.perf_counter() - self._rec_start_t) if self._recording else 0.0
                return {
                    "estimators": list_plugins()["estimators"],
                    "active_estimator": self.active_estimator,
                    "sources": sources,
                    "active_source": self.active_source,
                    "rotate_deg": self.rotate_deg,
                    "mirror": self.mirror,
                    "recording": self._recording,
                    "record_seconds": round(secs, 1),
                    "last_saved_path": self._last_saved_path,
                }

        @app.post("/api/select_source")
        async def select_source(body: dict[str, Any]) -> dict[str, str]:
            sid = str(body.get("source_id", ""))
            if self.on_select_source and sid:
                self.active_source = sid
                self.on_select_source(sid)
                return {"status": "ok", "source_id": sid}
            return {"status": "ignored"}

        @app.post("/api/playback")
        async def playback_cmd(body: dict[str, Any]) -> dict[str, str]:
            if self.on_playback:
                self.on_playback(body)
                return {"status": "ok"}
            return {"status": "ignored"}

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
            "playback": self.playback_info,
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
