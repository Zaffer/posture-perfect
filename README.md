# Posture Perfect

Real-time 3D anatomical skeleton & spine posture research workbench (Python-first on RTX GPU for rapid SOTA experimentation, architected to port cleanly to WebGPU/Three.js).

> **Technology demonstration and research project.** Non-commercial. Not a medical device, not clinically validated, and not for clinical, professional, or commercial use. Output is an unvalidated estimate. See the [Disclaimer](legal/DISCLAIMER.md), [Terms of Use](legal/TERMS.md), [Privacy Notice](legal/PRIVACY.md), and [Third-Party Notices](legal/THIRD-PARTY-NOTICES.md). Several of the models used are licensed for non-commercial research only.

> See [RESEARCH.md](RESEARCH.md) and `/research/` for our full Phase 0 survey of cutting-edge 3D skeleton, biomechanical spine, and browser inference methods, and [experiments/OVERNIGHT_BENCHMARK.md](experiments/OVERNIGHT_BENCHMARK.md) for quantitative head-to-head RTX 4090 results across all 7 estimators.

## Architecture (Built for Composability & Research)

Every stage of the pipeline is an isolated, hot-swappable plugin registered via `posture_perfect.core.registry` and wired by YAML configs in `configs/` or live in the browser UI:

```text
FrameSource  ──►  PoseEstimator  ──►  PoseFilter  ──►  SkeletonSolver  ──►  PostureMetrics  ──►  Viewer
 (webcam,         (nlf, fusion_nlf,   (one_euro,       (spine_spline       (CVA, kyphosis,       (web_live_3d,
  video_file       nlf_smpl,           noop)            24-vertebra         lordosis, SVA,        opencv_ar,
  w/ pause/seek)   spinepose, rtmw3d,                   ASIS/PSIS pelvis,   pelvic tilt,          headless_dump)
                   fusion, mediapipe)                   24 ribs, scapulae)  coronal balance)
```

### Registered Estimators (Hot-Swappable Live in Browser)
| Estimator | Tech / Backbone | Key Capabilities |
| :--- | :--- | :--- |
| **`nlf`** *(Recommended Default)* | NeurIPS '24 Neural Localizer Fields v0.3.2 (PyTorch CUDA) | ~55–60 FPS on RTX 4090; **87 BML-MoVi optical-mocap markers** (`lasis`/`rasis`/`lpsis`/`rpsis` pelvic tilt, `sternum`, `clavicle`, `backneck`, `upperback`, `scapulae`) + SMPL+head_30 joints in true metric 3D camera space |
| **`fusion_nlf`** | `nlf` + `spinepose` | ~30 FPS on RTX 4090; combines NLF's 3D pelvis/ribcage/depth with SpinePose's 9 explicit vertebral chain landmarks (best for lateral bend tracking) |
| **`nlf_smpl`** | NLF v0.3.2 Embedded SMPL Fitter | ~25 FPS on RTX 4090; outputs parametric SMPL 24 joints + live translucent **3D body surface cloud** wrapping the skeleton |
| **`nlf_skel`** | NLF + Official MPI **SKEL** (46-DOF OpenSim) | Fits official 46-DOF OpenSim SKEL (`weights/skel/skel_models_v1.1/`) to NLF's 3D body surface, exposing sliding scapulae, dual-bone forearm & real SKEL bone mesh |
| **`spinepose`** | DFKI SpinePose 2.1 (`SpineTrack-37`, ONNX CUDA) | ~45–50 FPS; 9 explicit vertebral keypoints (`hip -> spine_01..05 -> neck -> neck_02..03`) + 3D lifting |
| **`rtmw3d`** | OpenMMLab RTMW3D-X (133 whole-body 3D kpts, ONNX CUDA) | ~45–50 FPS; Apache 2.0 WebGPU-portable candidate with yaw-invariant torso depth |
| **`fusion`** | `rtmw3d` + `spinepose` | ~27 FPS; Apache/open ONNX hybrid combining 133 whole-body keypoints + 9 spine points |
| **`mediapipe`** | MediaPipe Pose Landmarker (33 3D landmarks) | ~28 FPS CPU; zero-GPU mobile fallback |

### Interactive 3D Workbench Features (`web_live_3d`)
- **In-browser Source Switcher:** Toggle seamlessly between **Live Webcam** and any recorded clip in `recordings/` without restarting.
- **Video Playback Scrubber:** Pause (`⏸`), step frame-by-frame (`⏮ -1 / ⏭ +1`), and scrub any recorded clip while orbiting the 3D skeleton and hot-swapping estimators on the frozen frame!
- **Camera Controls:** Live `↺ 90°` / `↻ 90°` portrait rotation (preserving exact lens focal length), horizontal `Mirror`, and `● Rec / ■ Stop` clean raw MP4 capture.
- **Sculpted 3D Anatomical Viewer:** Individual 3D vertebrae + intervertebral discs + spinous & transverse processes, curved `TubeGeometry` 24-rib cage & pelvic ring, Phase II **`Target Ghost`** neutral spine + 3D corrective arrows, live **`Heatmap`** deviation coloring, and **`Skin`** 3D surface cloud.

## Quickstart

```bash
# Setup Python 3.12 environment with uv
uv venv --python 3.12 .venv
uv pip install -e ".[mediapipe,onnx-gpu,spinepose,nlf,web,dev]"

# Launch the live interactive 3D workbench (open http://127.0.0.1:8765)
.venv/bin/pp run --config configs/live_nlf.yaml --rotate 90
# or NLF + SpinePose super-fusion:
.venv/bin/pp run --config configs/live_fusion_nlf.yaml --rotate 90
# or replay a recorded clip directly:
.venv/bin/pp run --video recordings/rec_20261224_003839.mp4 --estimator nlf

# Run full quantitative head-to-head benchmark across all 7 estimators
.venv/bin/python experiments/run_full_benchmark.py
```

## Static Mobile-Portrait Web Demo (`web/` -> `dist/`)

A 100% client-side, mobile-portrait-first web demo built with Vite + TypeScript + Three.js + GPU/WASM MediaPipe (`@mediapipe/tasks-vision`), outputting a static site to `dist/` and auto-deployed to GitHub Pages via `.github/workflows/deploy-pages.yml`:

```bash
cd web
bun install
bun test        # TypeScript biomechanical spine & metrics tests
bun run dev     # Live local dev server
bun run build   # Builds static bundle into ../dist/
```

### Posture studio

Choose **Try demo** to explore without a camera, **Use camera** for a live session, or **Open video** for a local clip. The [design brief](docs/design-brief.md) and [usability review](docs/usability-review.md) explain the interaction model.

Before your first camera or video session, enter standing height or choose **Estimate with camera**. Estimation needs a level camera, a measured lens height and a full-body view. Choose **Automatic**, **Female** or **Male** under **Skeleton reference**. You can skip setup, edit it later in **Settings → Skeleton fit**, or opt in to saving it in this browser. See [how skeleton fitting works](docs/skeleton-fit.md) for the reference models and limits of camera estimates.

Select a measurement to highlight it and open its interactive diagram. On phones, tap **All 8** to see the full list. **View** switches between the original projection, the orbiting model and a split display.

Use **Capture** to review a still, or set the timer for a hands-free capture. **Compare** shows the current pose next to a sample or a saved still in a shared 3D view. **Captures** holds photos and silent recordings in this tab until reload. Download anything you want to keep.

### Web overlays

**Skeleton** opens with a shaded anatomical reference. The app fits it to your entered height, tracked joints and estimated spinal curve. Use **3D** to orbit and zoom, **Fit full body** to include the feet, or hide the rib cage to inspect the spine.

**Wireframe** shows posture guides on their own. Choose **Both** to draw them over the skeleton. Each view remembers its layer choices for the session. Wireframe also works if the atlas fails to load.

- **Rotation** draws a T at each fitted level from C1 to S1. The crossbar follows the estimated left–right axis and the gold stem points toward the back. Orbit the view if a stem points directly away from you. **Twist** compares the horizontal directions of the shoulder and hip lines, so turning your whole body leaves it unchanged.
- **Tilt angles** compares the ears, shoulders and hips to level. L↑ and R↑ identify the higher side of the tracked body. These values come from the 3D landmarks and stay the same as you orbit.
- **Plumb Line** draws a vertical reference through the base of the spine. Hide it or turn on vertebral labels in the options panel.

**Heat** is independent of the overlay style. Green, amber and red indicate increasing deviation from the app’s reference. The spine uses horizontal displacement at each fitted level (2.5 and 6.5 cm cutoffs). The head uses ear tilt (3° and 6°), while the shoulders and hips use tilt across each joint pair (2° and 4°). Uncolored bones provide context. These thresholds control the visualization.

The camera estimates pose. The atlas supplies bone shapes, relative spacing, and details such as fingers and toes that move together with the hand or foot. A camera cannot measure bone geometry. AR shows each estimate with the corresponding analyzed frame, so the video updates at the selected analysis rate. With manual analysis, press **Analyze** to refresh the frame.

The bundled [BodyParts3D model and attribution](web/public/models/anatomy.txt) are distributed under CC BY-SA 2.1 Japan. To regenerate the asset from the [pinned OBJ archive](https://github.com/jixiangying/skeleton/archive/e79d99d37f0d8001aa5cfb3c251fcb81ad61cb46.zip), run the following from the repository root.

```sh
uv run --no-project --with numpy --with scipy --with fast-simplification==0.2.0 python scripts/build_anatomy.py /path/to/archive.zip
```
