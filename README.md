# Posture Perfect

Real-time 3D anatomical skeleton & spine posture research workbench (Python-first for rapid experimentation, architected to port cleanly to WebGPU/Three.js).

> See [RESEARCH.md](RESEARCH.md) and `/research/` for our full Phase 0 survey of cutting-edge 3D skeleton, biomechanical spine, and browser inference methods.

## Architecture (Built for Composability & Research)

Every stage of the pipeline is an isolated, hot-swappable plugin registered via `posture_perfect.core.registry` and wired by YAML configs in `configs/` or CLI flags:

```text
FrameSource  ──►  PoseEstimator  ──►  PoseFilter  ──►  SkeletonSolver  ──►  PostureMetrics  ──►  Viewer
 (webcam,         (mediapipe,         (one_euro,       (spine_spline       (CVA, kyphosis,       (web_live_3d,
  video_file)      rtmw3d,             noop)            24-vertebra         lordosis, SVA,        opencv_ar,
                   spinepose,                           pelvis+ribs+        pelvic tilt,          headless_dump)
                   nlf, fusion, ...)                    scapulae rig)       coronal balance)
```

### Repository Structure
- `RESEARCH.md` & `research/` — Phase 0 SOTA literature survey, benchmarks, and 29 reference figures/diagrams.
- `configs/` — Declarative YAML presets to swap estimators, filters, solvers, and viewers without touching code.
- `src/posture_perfect/core/` — Typed data contracts (`Frame`, `RawEstimate`, `PostureSkeleton3D`, `PostureMetrics`), anatomical topology, plugin registry, and pipeline orchestrator.
- `src/posture_perfect/sources/` — Swappable camera & recorded video sources (V4L2/Logitech BRIO, MP4 replay).
- `src/posture_perfect/estimators/` — Isolated 3D pose, mesh, and spine model adapters (`mediapipe`, `rtmw3d`, `spinepose`, `nlf`, `fusion`).
- `src/posture_perfect/filters/` — Temporal stabilizers (`one_euro`, `noop`).
- `src/posture_perfect/solvers/` — Biomechanical posture skeleton solvers (`spine_spline`: 24 coupled vertebrae C1–C7 / T1–T12 / L1–L5 + sacrum/pelvis + thoracic cage + clavicles/scapulae + limbs).
- `src/posture_perfect/metrics/` — Clinical sagittal & coronal posture metrics (CVA, Thoracic Kyphosis, Lumbar Lordosis, SVA, Pelvic Tilt, Obliquity).
- `src/posture_perfect/viewers/` — Live interactive Three.js + video AR web viewer (`web_live_3d`), OpenCV AR overlay (`opencv_ar`), and automated headless benchmark dumper (`headless_dump`).
- `experiments/` — Scratchpad for A/B evaluations and exploratory scripts.
- `tests/` — Fast unit tests for geometry, spine solver, filters, and metrics.

## Quickstart

```bash
# Create Python 3.12 environment with uv
uv venv --python 3.12
uv pip install -e ".[mediapipe,onnx-gpu,spinepose,web,dev]"

# List available plugins
uv run pp list-plugins

# Probe connected webcams
uv run pp probe-camera

# Run live interactive 3D + AR overlay in your browser (http://localhost:8765)
uv run pp run --config configs/live_mediapipe.yaml
uv run pp run --config configs/live_spinepose.yaml
uv run pp run --config configs/live_rtmw3d.yaml
uv run pp run --config configs/live_fusion.yaml

# Record a repeatable test clip (e.g., sitting or standing 360° turn)
uv run pp record --seconds 8 --out recordings/test_turn.mp4

# Benchmark multiple estimators head-to-head on the exact same video clip
uv run pp benchmark recordings/test_turn.mp4 --estimators mediapipe,spinepose,rtmw3d,fusion
```
