# Posture Perfect — Phase 0 Research Report
### State-of-the-Art Real-Time 3D Anatomical Skeleton Extraction & Spine Reconstruction from Monocular Video

> **Project Vision:** Build a browser-based real-time 3D posture analysis and coaching web application (**Posture Perfect**).
> - **Phase 0 (This Document):** Deep technical, academic, open-source, commercial, and biomechanical investigation into extracting an ultra-precise, full-body 3D anatomical skeleton (literally all 206 bones, with special emphasis on the 24 movable vertebrae of the spine) from a live device camera.
> - **Phase I:** Real-time browser AR viewer overlaying an anatomically accurate 3D skeleton locked onto the user's live video stream as they move and rotate 360°.
> - **Phase II:** Real-time biomechanical posture evaluation and visual/spatial corrective guidance ("ghost neutral skeleton" + directional correction vectors).

---

## Executive Summary

Reconstructing **every bone in the human body—especially the articulated spine—in full 3D from a single live camera inside a web browser** sits at the exact frontier of 2024–2026 computer vision, biomechanics, and WebGPU engineering.

Our investigation across academic papers, open-source repositories, clinical instruments, commercial SDKs, and browser ML runtimes reveals **five decisive insights**:

1. **Standard Pose Estimators Are Insufficient for Posture:** Popular real-time trackers (COCO-17, MediaPipe BlazePose 33-landmark) output abstract stick-figure joints with **zero spinal vertebrae**, no pelvic tilt, no scapular sliding, no rib cage, and significant monocular depth error (50–80+ mm MPJPE). They cannot directly distinguish cervical lordosis, thoracic kyphosis, or lumbar lordosis.
2. **A Breakthrough Era of Biomechanical Skeleton Recovery Has Arrived (2023–2026):**
   - **OSSO** (CVPR 2022) & **SKEL** (SIGGRAPH Asia 2023) proved that internal anatomical bones can be jointly parameterized with external body shape using DXA medical scans and OpenSim biomechanics.
   - **HSMR** (CVPR 2025 Oral) and **SKEL-CF** (ECCV) directly regress the 46-DOF biomechanical SKEL skeleton from a single RGB image, cutting error on extreme poses down to **51.4 mm PA-MPJPE**.
   - **SIMSPINE** (CVPR 2026) and **SpinePose / SpineTrack** introduced the first large-scale vertebra-level 3D spine dataset (2.14M frames) and real-time 37-keypoint tracker featuring **9 explicit keypoints along the spine**.
   - **Meta's SAM 3D Body + Momentum Human Rig (MHR)** decoupled a 127-joint anatomical skeleton from soft tissue under a permissive **Apache 2.0** license—removing the major commercial licensing blocker of MPI's SMPL/SKEL family.
   - **CameraHMR** (3DV 2025) and **GVHMR** (SIGGRAPH Asia 2024) solved perspective focal-length alignment and gravity-grounded 360° world orientation, preventing the skeleton from tilting or drifting as the user turns around.
3. **No Neural Model Directly Outputs All 206 Individual Bones at 60 FPS—and It Shouldn't Have To:** The winning engineering paradigm is a **Hybrid Neural + Analytical Biomechanical Pipeline**:
   - **Neural Front-End** predicts real-time 3D whole-body/spine/SKEL/MHR kinematics + camera perspective (`WebGPU` local fast path or optional `WebRTC/WebSocket` GPU worker for clinical precision).
   - **Analytical Biomechanical Rig Solver (<2 ms in JS/WASM)** expands those sparse 3D spinal & skeletal parameters into **all 206 individual bones** using $C^2$ cubic spinal splines, Panjabi/Bruno intervertebral coupling weights (C1–C7, T1–T12, L1–L5, sacrum), costovertebral rib-cage anchoring (24 ribs + sternum), scapulothoracic ellipsoid sliding, and analytical swing-twist forearm pronation/supination.
4. **Licensing Is a Make-or-Break Architectural Constraint:** SMPL, SMPL-X, STAR, OSSO, and SKEL are restricted to **Non-Commercial Scientific Research** unless licensed commercially (e.g., via Meshcapade). Z-Anatomy / BodyParts3D 206-bone meshes are **CC BY-SA 4.0** (copyleft ShareAlike). By contrast, **Meta MHR**, **Naver Labs Anny**, **OpenSim**, **MediaPipe**, **ONNX Runtime Web**, and **Three.js** use permissive open licenses (Apache 2.0 / MIT). Planning our asset & model stack around licensing from Day 1 avoids painful rewrites.
5. **Clear Market Gap:** Clinical systems like **DIERS Formetric 4D** (rasterstereography) cost tens of thousands of dollars and require stationary hardware; enterprise MSK platforms (**Hinge Health**, **Sword Health**, **Kaia Health**) hide tracking behind closed clinical apps; consumer posture apps (**PostureScreen**, **APECS**) rely on static 2D snapshots. **No web app today delivers a live, 360°-rotatable, full 206-bone anatomical X-ray skeleton overlay with real-time spinal biomechanics in a browser.**

![Recommended Hybrid Real-Time 3D 206-Bone Pipeline](research/diagram_recommended_pipeline.png)
*Figure 1: Recommended Posture Perfect end-to-end hybrid architecture bridging live browser camera capture, tiered WebGPU/GPU inference, a real-time 206-bone biomechanical spine solver, and Phase I/II Three.js AR rendering.*

---

## Table of Contents

1. [The Core Scientific & Engineering Challenge](#1-the-core-scientific--engineering-challenge)
2. [Parametric Body & Biomechanical Skeleton Models (Skin vs. True Bones)](#2-parametric-body--biomechanical-skeleton-models-skin-vs-true-bones)
3. [SOTA Monocular 3D Pose, Mesh & Direct Skeleton Recovery (2022–2026)](#3-sota-monocular-3d-pose-mesh--direct-skeleton-recovery-20222026)
4. [Biomechanical 206-Bone & 24-Vertebra Spine Reconstruction (Analytic + Physics)](#4-biomechanical-206-bone--24-vertebra-spine-reconstruction-analytic--physics)
5. [Browser & Real-Time Web Engineering (WebGPU, ONNX Runtime Web, Three.js)](#5-browser--real-time-web-engineering-webgpu-onnx-runtime-web-threejs)
6. [Existing Solutions: Clinical Instruments, Commercial Apps & SDKs](#6-existing-solutions-clinical-instruments-commercial-apps--sdks)
7. [Phase II Preview: Clinical Posture Metrics & Real-Time Guidance](#7-phase-ii-preview-clinical-posture-metrics--real-time-guidance)
8. [Recommended Engineering Roadmap (Phase 0 -> Phase I -> Phase II)](#8-recommended-engineering-roadmap-phase-0---phase-i---phase-ii)
9. [Complete Bibliography & Reference Index](#9-complete-bibliography--reference-index)

---

## 1. The Core Scientific & Engineering Challenge

Extracting a high-precision 3D anatomical skeleton from a live monocular webcam video is an **ill-posed inverse problem** with six distinct technical hurdles:

| Challenge | Why It Breaks Naive Skeleton Overlays | State-of-the-Art Mitigation |
| :--- | :--- | :--- |
| **1. Monocular Depth & Scale Ambiguity** | A single 2D pixel maps to an infinite 3D ray; a tall person far away projects identically to a short person close up. | One-time height calibration + focal-length estimation (**CameraHMR / HumanFoV**) + fixed bone segment lengths. |
| **2. Invisible Internal Anatomy** | Vertebrae, pelvis, ribs, and scapulae lie beneath skin, fat, and clothing. Surface landmarks shift relative to underlying bone. | Medical-scan-trained statistical priors (**OSSO** DXA data, **SKEL** OpenSim alignment, **SIMSPINE** musculoskeletal priors). |
| **3. 360° Turning & Self-Occlusion** | Turning sideways (sagittal view—the most important view for posture!) hides the far shoulder, hip, and arm, causing depth flips and jitter. | Full-body parametric priors (**SKEL-CF**, **MHR**, **GVHMR**) + temporal filtering + Gravity-View coordinates. |
| **4. Camera Tilt vs. Body Lean** | If a laptop/phone camera is tilted up by 15°, camera-space models misclassify an upright person as leaning backward 15°. | **Gravity-View (GV)** coordinate estimation (**GVHMR**) + mobile `DeviceMotion` IMU gravity vector or floor-plane calibration. |
| **5. Anatomical Plausibility vs. Stick Figures** | Naive 3D joint regressors violate joint ROM limits, stretch bone lengths, and omit spine curvature, scapula sliding, and forearm radius/ulna twist. | Biomechanical kinematic trees (**SKEL** 46-DOF, **OpenSim** thoracolumbar limits) + analytical Swing-Twist IK (**HybrIK**). |
| **6. Real-Time Browser Budget (<33 ms/frame)** | Heavy diffusion/transformer HMR models run at 2–15 FPS on desktop GPUs and exceed browser download/VRAM budgets. | Tiered inference: **WebGPU ONNX** (`RTMW3D` / `SpinePose` / `MediaPipe`) locally at 30–60 FPS, plus optional **GPU streaming** for `SKEL-CF`/`MHR`. |

![Human Skeleton Anatomical Overview](research/anatomy_human_skeleton_front.png)
*Figure 2: Full human skeletal anatomy (206 bones: 80 axial, 126 appendicular). Achieving true posture fidelity requires moving beyond 17–33 stick-figure joints to accurate vertebral, thoracic, pelvic, and shoulder-girdle geometry. (Source: Wikimedia Commons, Mariana Ruiz Villarreal, Public Domain)*

![SOTA Tradeoff Landscape](research/chart_sota_tradeoffs.png)
*Figure 3: (A) Throughput (FPS) vs. biomechanical skeleton fidelity across 2022–2026 methods. (B) Comparison of modeled joints/bones and explicit spinal segments across representations—highlighting the gap our coupled 206-bone solver bridges.*

---

## 2. Parametric Body & Biomechanical Skeleton Models (Skin vs. True Bones)

To render literally every bone accurately inside a moving person, we must understand the evolution of 3D human body representations—from graphics-oriented skin meshes to medical-grade biomechanical skeletons.

### 2.1 SMPL, SMPL-X & STAR (The Legacy Standard)
- **SMPL** (Loper et al., SIGGRAPH Asia 2015) and **SMPL-X** (Pavlakos et al., CVPR 2019) represent the human surface mesh (6,890–10,475 vertices) driven by an internal 24-joint (or 55-joint with hands/face) kinematic tree via Linear Blend Skinning (LBS).
- **Why SMPL alone is NOT enough for Posture Perfect:**
  - SMPL joints are *mathematical skinning pivots*, not true anatomical joint centers.
  - The spine has only 3 abstract torso joints (`spine1`, `spine2`, `spine3`) + `neck`—no individual vertebrae, no rib-cage rigidity, no sliding scapulae, and single-bone forearms (producing "candy-wrapper" mesh collapse during pronation/supination).
  - **License:** Restricted to Non-Commercial Scientific Research by the Max Planck Society (commercial use requires paid licensing via Meshcapade).

### 2.2 OSSO — Obtaining Skeletal Shape from Outside (CVPR 2022, MPI)
- **Paper:** Keller et al., *"OSSO: Obtaining Skeletal Shape from Outside"*, CVPR 2022 ([GitHub: MarilynKeller/OSSO](https://github.com/MarilynKeller/OSSO), [Project Page](https://osso.is.tue.mpg.de/)).
- **Breakthrough:** Trained on **thousands of real medical Dual-energy X-ray Absorptiometry (DXA) scans** paired with 3D body surfaces (STAR), OSSO learned the true statistical relationship between outer body shape (BMI, torso width, limb proportions, sex) and internal bone geometry.
- **Limitation:** OSSO predicts accurate *static* 3D bone meshes inside a posed body, but lacks a real-time articulated kinematic rig for smooth video animation.

![OSSO Teaser](research/osso_2.png)
*Figure 4: OSSO (CVPR 2022) — predicting internal 3D anatomical skeletal geometry directly from external 3D body shape using DXA medical scan data.*

![OSSO Skeleton Results](research/osso.png)
*Figure 5: OSSO anatomical skeleton reconstructions nested inside diverse human body shapes.*

### 2.3 SKEL — From Skin to Skeleton (SIGGRAPH Asia 2023, MPI & Stanford)
- **Paper:** Keller et al., *"From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital Humans"*, SIGGRAPH Asia 2023 ([GitHub: MarilynKeller/SKEL](https://github.com/MarilynKeller/SKEL), [Project Page](https://skel.is.tue.mpg.de/)).
- **Breakthrough:** SKEL unifies SMPL's realistic skin surface with a true **OpenSim-derived biomechanical skeleton (BSM — Biomechanical Skeleton Model)** optimized across the entire AMASS motion-capture dataset.
- **Exact Kinematic Architecture:**
  - **24 anatomical bone bodies** parameterized by **46 biomechanical Degrees of Freedom (DOFs)** (compared to SMPL's unconstrained 72 axis-angle parameters, preventing impossible joint twisting).
  - **True Biomechanical Joints:**
    - **Spine:** Anatomically grounded `lumbar`, `thorax`, and `head` joints respecting spinal flexion/extension, lateral bending, and axial rotation coupling.
    - **Scapulothoracic Joint:** Shoulder blades (`scapulae`) glide realistically along an ellipsoidal surface hugging the rib cage rather than floating rigidly!
    - **Dual-Bone Forearm:** Separate `radius` and `ulna` bones modeling anatomical pronation/supination twist.
    - **True Knee, Ankle, and Subtalar Joints:** Hinge/anatomical axis rotations rather than unconstrained 3-DOF ball joints.
  - Outputs **both** a 6,890-vertex skin mesh AND a **62,166-vertex detailed anatomical skeleton mesh** jointly driven by the same shape ($\beta$) and pose ($q$) parameters!
- **License Note:** Like SMPL, MPI's SKEL model weights/meshes carry a **Non-Commercial Research License** by default (commercial deployment requires licensing from MPI / Meshcapade, OR using SKEL's mathematical principles with Apache 2.0 rigs/custom bone meshes).

![SKEL Interactive Web Viewer](research/skel.png)
*Figure 6: The official SKEL v3.0.2 Web Viewer displaying the 62,166-vertex anatomical skeleton (skull, cervical/thoracic/lumbar spine, ribcage, sternum, clavicles, scapulae, pelvis, limbs) nested inside translucent skin with interactive shape parameters.*

![SKEL Pose Demo](research/skel_2.png)
*Figure 7: SKEL biomechanical articulation showing anatomical joint constraints across dynamic poses.*

### 2.4 Meta Momentum Human Rig — MHR (2025, Apache 2.0!)
- **Repo & Paper:** Meta Reality Labs / Superintelligence Labs ([GitHub: facebookresearch/MHR](https://github.com/facebookresearch/MHR)).
- **Breakthrough:** Designed specifically to replace SMPL for modern real-time computer vision and graphics:
  - **Explicitly decouples the internal 127-joint skeleton from external surface shape & soft tissue** (eliminating SMPL's bone-skin coupling artifacts).
  - Features 204 total full-body pose parameters, FACS-aligned facial blendshapes, multiple LODs, and non-linear neural pose-corrective deformations.
  - **Commercial Game-Changer:** Released under the permissive **Apache 2.0 License**, making it 100% legal to train on, ship, and monetize in commercial web products!

![Meta Momentum Human Rig Teaser](research/mhr.jpg)
*Figure 8: Meta's Momentum Human Rig (MHR, Apache 2.0) — decoupling a high-articulation 127-joint skeleton from identity shape and soft-tissue deformation.*

![Meta MHR Visualization Notebook](research/mhr_2.png)
*Figure 9: MHR multi-identity and multi-pose visualization demonstrating clean skeletal structure and skin deformation across diverse human phenotypes.*

### 2.5 Naver Labs Anny (2025, Apache 2.0!)
- **Repo & Paper:** Naver Labs Europe ([GitHub: naver/anny](https://github.com/naver/anny)).
- **Breakthrough:** A completely **scan-free, Apache 2.0** parametric human body model calibrated to World Health Organization (WHO) anthropometric statistics spanning the entire human lifespan (infants to elderly).
- **Why It Matters for Posture Perfect:** Instead of opaque PCA $\beta$ coefficients, Anny is controlled by direct semantic parameters (**height, weight, age, sex**) that users actually know during onboarding calibration!

![Naver Labs Anny Teaser](research/anny.jpg)
*Figure 10: Naver Labs' Anny (Apache 2.0) — scan-free parametric human model spanning diverse ages, heights, and weights calibrated to WHO statistics.*

![Naver Labs Anny Interactive Demo](research/anny_2.jpg)
*Figure 11: Anny's intuitive semantic phenotype sliders (age, height, weight, proportions), ideal for quick user body calibration.*

### 2.6 OpenSim Thoracolumbar Spine & Rib Cage Model (Bruno et al., 2015)
- **Paper:** A. G. Bruno, M. L. Bouxsein, D. E. Anderson, *"Development and Validation of a Musculoskeletal Model of the Fully Articulated Thoracolumbar Spine and Rib Cage"*, *Journal of Biomechanical Engineering*, 2015 ([SimTK Project: spine_model](https://simtk.org/projects/spine_model)).
- **Anatomical Gold Standard:**
  - Models **every individual thoracic ($T_1$–$T_{12}$) and lumbar ($L_1$–$L_5$) vertebra** with 3 rotational DOFs per intervertebral joint.
  - Includes **24 individual ribs + sternum** structurally coupled to the thoracic spine, plus CT-validated paraspinal and abdominal musculature (erector spinae, multifidus, transversus abdominis, obliques).
  - Validated directly against *in vivo* intradiscal pressure (IDP), telemeterized vertebral body implant forces, and EMG.
- **Role in Posture Perfect:** Too heavy to run full muscle-force optimization at 60 FPS in a browser, **but** its exact intervertebral joint centers, coordinate frames, rib-cage attachments, and coupled rotational ratios provide the exact mathematical blueprint for our real-time 24-vertebra spine solver!

### 2.7 Full 206-Bone 3D Mesh Databases (Z-Anatomy & BodyParts3D)
- **BodyParts3D (DBCLS, Japan):** Anatomically accurate 3D meshes reconstructed from real human medical imaging (MRI/CT) covering all **206 bones** individually.
- **Z-Anatomy:** Open-source Blender/Unity reorganization of BodyParts3D following *Terminologia Anatomica* naming ([GitHub: Z-Anatomy/Models-of-human-anatomy](https://github.com/Z-Anatomy/Models-of-human-anatomy), [LluisV/Z-Anatomy](https://github.com/LluisV/Z-Anatomy)). Community web viewers export the bone layer to compressed `.glb` (glTF + Meshopt/Draco) for Three.js.
- **CRITICAL Licensing Warning:** Both BodyParts3D and Z-Anatomy use **CC BY-SA (Creative Commons Attribution-ShareAlike 4.0 / 2.1 JP)**. While commercial use is permitted, *ShareAlike* requires derivative works containing those meshes to be released under CC BY-SA with strict multi-layer attribution. For a proprietary commercial product, either:
  1. Keep the Z-Anatomy `.glb` asset package open under CC BY-SA as a cleanly separated data module (consult IP counsel), **or**
  2. License a commercial-safe 206-bone medical glTF skeleton (e.g., TurboSquid/Sketchfab/BioDigital/commissioned medical sculptor) rigged to our Apache-2.0 kinematic solver.

### 2.8 Body & Skeleton Representation Comparison Matrix

| Model / Asset | Year | Bones / Joints | Explicit Spine Segments | Anatomical Biomechanics | License | Commercial Safe? |
| :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| **SMPL / SMPL-X** | 2015–19 | 24 / 55 joints | 4 abstract torso joints | Low (unconstrained ball joints, no ribs/scapulae) | MPI Non-Commercial | No (Paid via Meshcapade) |
| **OSSO** | 2022 | Static bone meshes | Static vertebral mesh | High (DXA medical scan trained), not rigged | MPI Non-Commercial | No |
| **SKEL** | 2023 | 24 bone bodies (46 DOF) | Lumbar + Thorax + Head (62k bone verts) | **Very High** (OpenSim limits, sliding scapulae, radius/ulna) | MPI Non-Commercial | No (Paid license needed) |
| **Meta MHR** | 2025 | **127 joints** (204 params) | 6 spine/neck joints | High (decoupled skeleton & soft tissue) | **Apache 2.0** | **Yes (Free)** |
| **Naver Anny** | 2025 | Parametric rig | Standard torso chain | Moderate (WHO anthropometric phenotype scaling) | **Apache 2.0** | **Yes (Free)** |
| **OpenSim Thoracolumbar** | 2015–24 | T1–L5 + 24 ribs + limbs | **17 individual T1–L5** + Sacrum + Neck | **Clinical Gold Standard** (forces, discs, muscles) | OpenSim Apache 2.0 (check SimTK model terms) | Verify per-model |
| **Z-Anatomy / BodyParts3D** | 2009–25 | **All 206 bones** (meshes) | **All 24 vertebrae + sacrum + coccyx** | Static medical meshes (must be rigged) | **CC BY-SA 4.0** | Copyleft ShareAlike |

---

## 3. SOTA Monocular 3D Pose, Mesh & Direct Skeleton Recovery (2022–2026)

Below is our comprehensive survey of the most cutting-edge monocular 3D human extraction papers and open-source codebases, grouped by architectural paradigm.

### 3.1 Direct Biomechanical Skeleton Recovery from Monocular RGB *(Closest to Our Phase I Goal)*

#### 1. **HSMR — Reconstructing Humans with a Biomechanically Accurate Skeleton (CVPR 2025 Oral)**
- **Paper & Code:** H. Xia et al., CVPR 2025 Oral ([arXiv:2503.21751](https://arxiv.org/abs/2503.21751), [GitHub: IsshikiHugh/HSMR](https://github.com/IsshikiHugh/HSMR), [Project Page](https://isshikihugh.github.io/HSMR/)).
- **How It Works:** The first end-to-end Vision Transformer framework that directly regresses **SKEL's 46-DOF biomechanical pose, shape, and camera parameters** from a single RGB image—bypassing SMPL altogether. Uses a pseudo-ground-truth generation pipeline (`SKELify`) and iterative refinement loop.
- **Why It's Huge for Posture Perfect:** Directly eliminates anatomically impossible poses (hyperextended knees, broken shoulders, twisted spines) even under extreme viewpoints and dynamic athletic poses.
- **Benchmark:** ~104.5 mm MPJPE / 79.6 mm PA-MPJPE on MOYO (extreme yoga/postural poses).

![HSMR CVPR 2025 Oral Teaser](research/hsmr.png)
*Figure 12: HSMR (CVPR 2025 Oral) — single-image monocular reconstruction of a full biomechanical skeleton overlaid directly onto the human body, with side and top 3D views.*

#### 2. **SKEL-CF — Coarse-to-Fine Biomechanical Skeleton and Surface Mesh Recovery (ECCV)**
- **Paper & Code:** Intellindust AI Lab ([GitHub: Intellindust-AI-Lab/SKEL-CF](https://github.com/Intellindust-AI-Lab/SKEL-CF)).
- **How It Works:** Directly addresses HSMR's depth/scale ambiguities via a **coarse-to-fine encoder-decoder transformer** that progressively refines camera intrinsics and SKEL bone parameters layer-by-layer, trained on a newly aligned `4DHuman-SKEL` dataset.
- **Benchmark:** Slashes MOYO error from HSMR's 104.5 mm / 79.6 mm down to **85.0 mm MPJPE / 51.4 mm PA-MPJPE**—currently the **#1 published accuracy for single-image biomechanical skeleton recovery**.

![SKEL-CF Layer-by-Layer Refinement 1](research/skel_cf.gif)
*Figure 13: SKEL-CF coarse-to-fine decoder refinement showing progressive alignment of the internal anatomical skeleton to the monocular image.*

![SKEL-CF Layer-by-Layer Refinement 2](research/skel_cf_2.gif)
*Figure 14: SKEL-CF biomechanical refinement across complex multi-planar body orientations.*

#### 3. **BioPose — Biomechanically-Accurate 3D Pose Estimation from Monocular Videos (WACV 2025)**
- **Paper:** *"BioPose: Biomechanically-accurate 3D Pose Estimation from Monocular Videos"*, WACV 2025 ([arXiv:2501.07800](https://arxiv.org/abs/2501.07800)).
- **How It Works:** Combines a **Multi-Query Human Mesh Recovery (MQ-HMR)** backbone with a **Neural Inverse Kinematics (NeurIK)** module trained on biomechanical musculoskeletal datasets to enforce anatomically valid joint rotations across video frames.

---

### 3.2 Spine-Specific Computer Vision Models & Datasets *(Critical for Vertebral Precision)*

#### 4. **SIMSPINE (CVPR 2026) & SpinePose / SpineTrack (DFKI)**
- **Papers & Code:** M. S. U. Khan & D. Stricker (DFKI / TU Kaiserslautern):
  - *"SIMSPINE: A Biomechanics-Aware Simulation Framework for 3D Spine Motion Annotation and Benchmarking"*, CVPR 2026.
  - *"Towards Unconstrained 2D Pose Estimation of the Human Spine"*, CVPR Workshop (CVSports).
  - Open-source Python CLI & API: [GitHub: dfki-av/spinepose](https://github.com/dfki-av/spinepose) (`pip install spinepose`).
- **Breakthrough:** Solves computer vision's biggest blind spot—lack of vertebral ground truth—by coupling OpenSim musculoskeletal simulation with full-body motion capture to create **2.14 million frames** of vertebra-level 3D spinal annotations!
- **Skeleton Topology (`SpineTrack`):** Expands standard body keypoints to **37 keypoints**, explicitly adding **9 dedicated keypoints along the vertebral column** plus pelvic and foot landmarks, with real-time 2D tracking and 2D-to-3D lifting!
- **Direct Relevance to Posture Perfect:** Can be exported to ONNX and run at real-time speed—giving our browser pipeline *direct visual measurements along the spine* instead of guessing spinal curve solely from shoulders and hips!

![SpinePose Live Tracking Demo](research/spinepose.gif)
*Figure 15: SpinePose (`dfki-av/spinepose`) tracking the SpineTrack 37-keypoint topology including explicit spinal chain landmarks in unconstrained video.*

---

### 3.3 World-Grounded, Perspective-Accurate & Promptable 3D Mesh Recovery

#### 5. **SAM 3D Body (3DB) & Sapiens (Meta)**
- **Code:** [GitHub: facebookresearch/sam-3d-body](https://github.com/facebookresearch/sam-3d-body), [GitHub: facebookresearch/sapiens](https://github.com/facebookresearch/sapiens).
- **How They Work:**
  - **Sapiens:** Foundational 1K-resolution human-centric ViT family pretrained on **300M+ in-the-wild human images**, offering SOTA 308-keypoint 2D pose, dense body-part segmentation, monocular depth, and surface normals.
  - **SAM 3D Body:** Promptable single-image 3D HMR built natively on **Meta's Apache-2.0 MHR (127-joint decoupled skeleton)**—outputs production-ready GLB/PLY meshes, 3D keypoints, and camera parameters.

![SAM 3D Body Architecture](research/sam3d_body.png)
*Figure 16: Meta SAM 3D Body architecture — promptable single-image 3D human mesh & 127-joint MHR skeleton recovery.*

![Meta Sapiens High-Res Human Vision](research/sapiens.gif)
*Figure 17: Meta Sapiens foundational human models performing 1K-resolution 2D pose, body-part segmentation, depth, and surface normal estimation.*

#### 6. **GVHMR — World-Grounded Human Motion Recovery via Gravity-View Coordinates (SIGGRAPH Asia 2024)**
- **Code:** [GitHub: zju3dv/GVHMR](https://github.com/zju3dv/GVHMR).
- **Why It Matters for 360° Posture Checks:** Standard HMR predicts poses in *camera coordinates*—if the webcam tilts 10°, the user looks slumped by 10°. GVHMR introduces **Gravity-View (GV) coordinates** aligned with true vertical world gravity and camera viewing direction, eliminating long-horizon drift, body tilt, and foot sliding during full 360° rotations.

#### 7. **CameraHMR — Aligning People with Perspective (3DV 2025)**
- **Code:** [GitHub: pixelite1201/camerahmr](https://github.com/pixelite1201/camerahmr).
- **Why It Matters for AR Overlay Lock-In:** Prior models assumed a fixed default focal length (e.g., 5000px weak-perspective), causing the 3D skeleton overlay to misalign near webcam edges or at close distances (1–2 m). CameraHMR predicts per-image Field of View (`HumanFoV`) and fits dense surface keypoints with full perspective projection—achieving SOTA metric alignment between the 3D model and the 2D video pixels!

#### 8. **NLF — Neural Localizer Fields (NeurIPS 2024) + SMPLfitter**
- **Code:** I. Sárándi & G. Pons-Moll ([GitHub: isarandi/nlf](https://github.com/isarandi/nlf), [SMPLfitter](https://github.com/isarandi/smplfitter), [Project Page](https://istvansarandi.com/nlf/)).
- **Why It Matters:** Predicts a continuous 3D localization field over the canonical human body—meaning you can query *any arbitrary 3D anatomical point* (including dense surface landmarks along the back, sternum, and pelvis) in a single fast forward pass (~40 FPS on GPU), then fit any parametric skeleton/mesh in milliseconds via `SMPLfitter`.

#### 9. **4D-Humans (HMR 2.0), PromptHMR, Multi-HMR, WHAM & SMPLest-X**
- **4D-Humans (HMR 2.0)** ([GitHub: shubham-goel/4D-Humans](https://github.com/shubham-goel/4D-Humans)): ViT-based monocular HMR baseline that unlocked modern in-the-wild robustness.
- **WHAM** ([GitHub: yohanshin/WHAM](https://github.com/yohanshin/WHAM), CVPR 2024): Velocity- and contact-aware world-grounded video mesh recovery.
- **PromptHMR** ([GitHub: yufu-wang/PromptHMR](https://github.com/yufu-wang/PromptHMR), CVPR 2025): Full-image context + spatial/semantic prompts to survive severe occlusion.
- **Multi-HMR / Multi-HMR 2** ([GitHub: naver/multi-hmr](https://github.com/naver/multi-hmr)): Single-shot detector-free whole-body SMPL-X recovery without separate crop stages (ideal structural pattern for low-latency streaming).
- **SMPLest-X** ([GitHub: SMPLCap/SMPLest-X](https://github.com/SMPLCap/SMPLest-X)): Scaled whole-body expressive SMPL-X estimator supporting 30+ FPS GPU video pipelines.

![4D-Humans HMR 2.0 Teaser](research/4d_humans.png)
*Figure 18: 4D-Humans (HMR 2.0) — ViT-based monocular 3D human tracking and reconstruction.*

![PromptHMR Teaser](research/prompthmr.jpg)
*Figure 19: PromptHMR (CVPR 2025) — full-image context and promptable 3D whole-body recovery under heavy occlusion.*

![SMPLest-X Teaser](research/smplest_x.png)
*Figure 20: SMPLest-X — scaled whole-body (body, hands, face) 3D mesh recovery at interactive video frame rates.*

---

### 3.4 Hybrid Analytical-Neural Inverse Kinematics & Musculoskeletal Video Pipelines

#### 10. **HybrIK / HybrIK-X — Hybrid Analytical-Neural Inverse Kinematics (CVPR 2021 / TPAMI)**
- **Code:** [GitHub: Jeff-sjtu/HybrIK](https://github.com/Jeff-sjtu/HybrIK).
- **Core Math (Directly Reusable in Our Browser Engine!):** Instead of asking a neural network to regress noisy 3D rotation matrices directly, HybrIK decomposes every bone rotation into:
  $$R = R_{\text{swing}} \cdot R_{\text{twist}}$$
  - **Swing ($R_{\text{swing}}$):** Solved in **closed-form analytical geometry** directly from predicted 3D joint positions (exact alignment with bone vectors, zero drift, instant computation).
  - **Twist ($R_{\text{twist}}$):** Longitudinal roll around the bone axis predicted by a lightweight neural head (or biomechanical coupling prior).

![HybrIK Swing-Twist Architecture](research/hybrik.png)
*Figure 21: HybrIK's Swing-Twist analytical-neural inverse kinematics formulation — bridging 3D joint coordinates to anatomically accurate bone rotations.*

![HybrIK Motion Demo](research/hybrik_2.gif)
*Figure 22: HybrIK reconstructing temporally coherent 3D skeletal motion from monocular video.*

#### 11. **OpenCap & OpenCap Monocular (Stanford NMBL / University of Utah MOBL, 2023–2026)**
- **Code & Paper:** [GitHub: utahmobl/opencap-monocular](https://github.com/utahmobl/opencap-monocular) (`arXiv:2603.24733`), [OpenCap](https://www.opencap.ai/).
- **How It Works:** Converts a single smartphone video into full OpenSim 3D musculoskeletal kinematics and internal kinetics (joint moments, ground reaction forces) by coupling monocular HMR (e.g., WHAM) with anatomically constrained OpenSim optimization.
- **Role for Posture Perfect:** Offline (~1 min cloud processing), so not for live 60 FPS overlay—**but** serves as our **clinical validation gold standard** and potential "Deep Clinical Report" export feature!

![OpenCap Monocular Graphical Abstract](research/opencap_mono.png)
*Figure 23: OpenCap Monocular (2026) — turning a single smartphone video into clinically validated 3D musculoskeletal kinematics and joint loading metrics.*

#### 12. **Pose2Sim (PerfAnalytics)**
- **Code:** [GitHub: perfanalytics/pose2sim](https://github.com/perfanalytics/pose2sim).
- **How It Works:** Open-source multi-camera markerless triangulation + OpenSim scaling/IK pipeline achieving joint-angle accuracy within a few degrees of lab optical mocap (Vicon/Qualisys). Useful if Posture Perfect later supports an optional **2-camera Pro Clinical Mode** (e.g., laptop + phone synced over WebRTC!).

![Pose2Sim Multi-Camera OpenSim Workflow](research/pose2sim.jpg)
*Figure 24: Pose2Sim open-source markerless workflow from RGB cameras to calibrated 3D OpenSim skeletal kinematics.*

---

### 3.5 Master SOTA Comparison Table

| Method | Venue / Year | Output Representation | Spine Granularity | Key Accuracy Metric | Typical Speed | Browser WebGPU Ready? | Commercial License |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :---: |
| **SKEL-CF** | ECCV | **SKEL (46-DOF bones + skin)** | Lumbar + Thorax + Head + Scapulae + Ribs | **85.0 mm MPJPE / 51.4 mm PA** (MOYO) | ~15–20 FPS (GPU) | Server GPU / Future WebGPU | SKEL non-comm. |
| **HSMR** | CVPR '25 Oral | **SKEL (46-DOF bones + skin)** | Lumbar + Thorax + Head + Scapulae + Ribs | 104.5 mm MPJPE / 79.6 mm PA (MOYO) | ~20 FPS (GPU) | Server GPU | SKEL non-comm. |
| **BioPose (NeurIK)** | WACV '25 | Biomechanical IK Skeleton | Anatomical torso/pelvis IK | SOTA biomechanical joint angles | ~15–25 FPS (GPU) | Server GPU | Academic |
| **SIMSPINE / SpinePose** | CVPR '26 | **SpineTrack 37 kpts (2D/3D)** | **9 explicit spine keypoints** | Vertebra-level 3D spine benchmark | **30–60 FPS** (ONNX) | **YES (High Potential!)** | Open-source |
| **SAM 3D Body** | Meta '25 | **MHR (127-joint rig + mesh)** | 6 decoupled spine/neck joints | SOTA in-the-wild promptable 3D | ~10–15 FPS (GPU) | Server GPU | **Apache 2.0** |
| **NLF + SMPLfitter** | NeurIPS '24 | Continuous 3D field -> Rig | Query any dense back/spine point | Top 3DPW / EMDB nonparametric | **35–50 FPS** (GPU) | Distillable to WebGPU | Code MIT / SMPL NC |
| **GVHMR** | SIGGRAPH Asia '24 | World-grounded SMPL | 4 torso joints + true gravity | SOTA world trajectory / zero tilt | ~15–20 FPS (GPU) | Server GPU (windowed) | Code Apache / SMPL NC |
| **CameraHMR** | 3DV '25 | Perspective-aligned SMPL | 4 torso joints + HumanFoV | SOTA camera-space alignment | ~20–25 FPS (GPU) | Server GPU | Non-commercial |
| **HybrIK-X** | TPAMI | Analytical Swing-Twist SMPL-X | 4 torso joints + exact bone lengths | Strong bone-length fidelity | **30+ FPS** (GPU) | Math runs <1ms in JS! | Code MIT / SMPL NC |
| **RTMW3D-L / X** | OpenMMLab '24 | **133 whole-body 3D kpts** | None natively (shoulders/hips/head) | **~45 mm MPJPE** (Cocktail14) | **15–30 FPS WebGPU** | **YES (Proven in Browser)** | **Apache 2.0** |
| **MediaPipe BlazePose** | Google | 33 3D worldLandmarks | None natively | ~50–80+ mm (noisy Z-depth) | **30–60+ FPS WebGL** | **YES (5–25 MB instant)** | **Apache 2.0** |
| **OpenCap Monocular** | '26 | Full OpenSim Dynamics | OpenSim musculoskeletal model | Clinical gait/force validated | Offline (~1 min/clip) | Cloud batch only | Open-source |

---

## 4. Biomechanical 206-Bone & 24-Vertebra Spine Reconstruction (Analytic + Physics)

This is the **secret sauce** for Phase I. Even the absolute best neural networks (`SKEL-CF`, `MHR`, `SpinePose`) output between **9 spinal keypoints and 46–127 DOFs**—never 206 independent 6-DOF bone matrices directly. And that is actually **biomechanically desirable**: the human skeleton does *not* have $206 \times 6 = 1,236$ independent degrees of freedom! Bones are tightly coupled by ligaments, facet joints, the rib cage, and intervertebral discs.

### 4.1 Complete 206-Bone Anatomical Inventory & Driving Strategy

| Skeletal Region | Bone Count | Exact Bones Included | How Driven in Real Time (<2 ms in JS/WASM) |
| :--- | :---: | :--- | :--- |
| **Cranium & Face** | 29 | 8 cranial, 14 facial (incl. mandible), 6 auditory ossicles (internal), 1 hyoid | Skull rigid transform from C1/head pose; optional mandible jaw opening from face landmarks. |
| **Vertebral Column** | **26** | **7 Cervical (C1–C7), 12 Thoracic (T1–T12), 5 Lumbar (L1–L5), 1 Sacrum, 1 Coccyx** | **$C^2$ Cubic Hermite Spine Spline + Panjabi/Bruno Coupled Intervertebral Kinematics** (detailed below). |
| **Thoracic Cage** | **25** | **24 Ribs (12 pairs) + 1 Sternum (manubrium, body, xiphoid)** | Ribs 1–10 anchored posteriorly to T1–T10 costovertebral joints and anteriorly via costal cartilage spring-coupling to Sternum; Ribs 11–12 track T11–T12 directly. |
| **Pectoral Girdle** | **4** | 2 Clavicles + 2 Scapulae | **SKEL-inspired Scapulothoracic Ellipsoid Solver**: clavicles elevate/protract with glenohumeral elevation (~1:2 scapulohumeral rhythm above 30°); scapulae glide tangentially along the posterior thoracic rib-cage ellipsoid! |
| **Pelvic Girdle** | **2** | Left & Right Os Coxae (Ilium, Ischium, Pubis fused) | Rigidly anchored with Sacrum/Coccyx as the **Root Pelvis Frame** (anterior/posterior tilt, obliquity, axial rotation). |
| **Upper Limbs** | **60** | 2 Humeri, 2 Radii, 2 Ulnae, 16 Carpals, 10 Metacarpals, 28 Phalanges | Humeri via Analytical Swing-Twist IK; **Ulna handles elbow hinge flexion while Radius rotates axially around Ulna for pronation/supination** (0°–160°); 54 hand bones driven by RTMW3D/MediaPipe hand landmarks or neutral anatomical pose when occluded. |
| **Lower Limbs** | **60** | 2 Femora, 2 Patellae, 2 Tibiae, 2 Fibulae, 14 Tarsals, 10 Metatarsals, 28 Phalanges | Femur & Tibia via Swing-Twist IK with 1-DOF knee hinge clamp (0°–145°); Patella tracks femoral trochlear groove as function of knee flexion; Fibula rigidly coupled to Tibia; 52 foot bones driven by ankle/subtalar/toe landmarks + floor contact constraint. |
| **TOTAL** | **206** | **Every bone in the adult human body** | **Zero-drift GPU instanced/skinned transform buffer at 60+ FPS!** |

![Vertebral Column Anatomy](research/anatomy_vertebral_column.jpg)
*Figure 25: Anatomical regions of the vertebral column — Cervical (C1–C7), Thoracic (T1–T12), Lumbar (L1–L5), Sacrum, and Coccyx showing the physiological S-curve. (Source: OpenStax Anatomy & Physiology, CC BY 4.0)*

![Individual Vertebra Anatomy](research/anatomy_vertebra_structure.png)
*Figure 26: Structural anatomy of an individual vertebra (vertebral body, spinous process, transverse processes, superior/inferior articular facet joints that govern regional ROM). (Source: OpenStax, CC BY 4.0)*

![Pelvic Girdle and Sacrum](research/anatomy_pelvis_sacrum.jpg)
*Figure 27: Pelvis and Sacrum — the biomechanical foundation of spinal posture; pelvic tilt directly dictates sacral slope and compensatory lumbar lordosis. (Source: OpenStax, CC BY 4.0)*

### 4.2 Mathematical Formulation of the 24-Vertebra Coupled Spine Solver

Given sparse real-time 3D estimates from our neural front-end—specifically:
- **Pelvis / Sacrum ($S_1$) position & orientation** $(p_{\text{pelvis}}, R_{\text{pelvis}})$,
- **Optional SpinePose / SIMSPINE 9 intermediate spinal keypoints** along $L_5 \rightarrow T_{12} \rightarrow T_6 \rightarrow T_1 \rightarrow C_7$,
- **Thorax / Shoulder-girdle frame** $(p_{\text{thorax}}, R_{\text{thorax}})$,
- **Cranium / Head frame** $(p_{\text{head}}, R_{\text{head}})$:

We reconstruct all **24 movable vertebrae ($L_5 \dots L_1, T_{12} \dots T_1, C_7 \dots C_1$)** in three fast analytical steps:

1. **Regional Arc-Length & $C^2$ Centerline Curve Fitting:**
   - Vertebral body heights follow well-established anthropometric proportions (lumbar ~32%, thoracic ~46%, cervical ~22% of total $S_1 \rightarrow C_1$ length), scaled to the user's calibrated height.
   - When 9 spine keypoints are available (`SpinePose`/`SIMSPINE`), fit a **weighted smoothing cubic spline** through the measured spinal landmarks constrained by $S_1$ tangent (pelvic sacral slope) and $C_1$ tangent (skull base).
   - When only Pelvis + Thorax + Head are available (fast WebGPU fallback), evaluate a **physiologically-prioritized cubic Hermite spline** blending the neutral anatomical S-curve (lumbar lordosis ~45°, thoracic kyphosis ~30°, cervical lordosis ~25°) with the measured sagittal/coronal flexion vectors.
2. **Panjabi / White / Bruno Intervertebral Mobility Distribution:**
   - Rather than dividing flexion or twist uniformly across all 24 vertebrae (which looks robotic and violates anatomy!), each intervertebral joint $i \in [1..24]$ receives its exact physiological weight $w_{i, \text{axis}}$:
     - **Axial Twist (Yaw):** ~50% of cervical rotation concentrates at **C1–C2 (atlantoaxial joint)**; thoracic twist peaks across **T1–T8**; lumbar vertebrae (**L1–L5**) resist axial twist (≤2° per level due to sagittal facet geometry).
     - **Sagittal Flexion / Extension (Pitch):** Peaks in lower cervical (**C4–C6**) and lower lumbar (**L4–L5, L5–S1**); strongly stiffened across mid-thoracic (**T2–T9**) by the rib cage.
     - **Lateral Bending (Roll):** Distributed across cervical and thoracolumbar junctions with natural **axial-lateral coupling** (Lovett's law: side-bending induces slight coupled vertebral rotation).
3. **Hard Anatomical ROM Clamping & Rib-Cage Attachment:**
   - Every intervertebral quaternion is clamped within physiological OpenSim / Panjabi bounds, ensuring the rendered spine never kinks, shears, or self-intersects even if the webcam momentarily loses tracking.

![Biomechanical 24-Vertebra Spine Reconstruction & Posture Metrics](research/diagram_spine_kinematics_posture.png)
*Figure 28: (A) Sagittal 24-vertebra alignment showing physiological neutral S-curve vs. detected forward-head/hyperkyphotic posture and Phase II corrective vectors. (B) Segmental intervertebral ROM weights (Panjabi & White) driving realistic motion across C1–S1.*

### 4.3 Temporal Stabilization: Eliminating Jitter Without Lag
- **One-Euro Filter (Casiez et al., CHI 2012):** Adaptive first-order low-pass filter applied independently per biomechanical DOF (and via quaternion SLERP for 3D rotations).
  - *When standing still for a posture check:* Cutoff frequency drops low ($f_{c,\min} \approx 0.5\text{–}1.0\text{ Hz}$), producing rock-steady, medical-instrument-grade stability.
  - *When turning around 360°:* Cutoff frequency scales smoothly with angular velocity ($\beta$ slope), keeping the skeleton tightly glued to the live video with <1 frame of perceived lag!
- **Bone-Length Locking:** After the 5-second onboarding calibration, bone lengths are **frozen**, preventing the common monocular artifact where limbs visibly stretch and shrink as you step closer or turn sideways.

---

## 5. Browser & Real-Time Web Engineering (WebGPU, ONNX Runtime Web, Three.js)

Running a precision 3D skeleton overlay directly inside a web browser (`Chrome`, `Edge`, `Safari`, `Firefox` on laptops and smartphones) requires careful engineering of **inference runtimes**, **camera-to-3D alignment**, and **GPU rendering**.

### 5.1 Browser-Native Inference Runtimes (2025–2026 State of the Art)

| Runtime / Model | Payload Size | Execution Backend | Real-Time Browser FPS | Strengths & Limitations |
| :--- | :---: | :--- | :---: | :--- |
| **MediaPipe Pose Landmarker** (`@mediapipe/tasks-vision`) | 5–25 MB | WebGL / WebGPU / WASM | **30–60+ FPS** (Mobile & Desktop) | Instant startup, runs everywhere, outputs 33 `worldLandmarks` in meters; **weak Z-depth accuracy & no spine landmarks**. |
| **ONNX Runtime Web + RTMW3D-L/X** (`onnxruntime-web`) | ~3 MB det + ~150–369 MB pose (FP16 cached) | **WebGPU EP** (WASM fallback) | **15–30+ FPS** (Desktop WebGPU) | **133 whole-body 3D keypoints** (body + hands + feet + face), **~45 mm MPJPE**, Apache 2.0; heavy initial download (mitigate via Cache API / IndexedDB + FP16 quantization). |
| **ONNX Runtime Web + SpinePose-37** (Custom ONNX export) | ~15–40 MB (FP16) | **WebGPU EP** | **30–60 FPS** | Explicitly predicts **9 spine landmarks** along the vertebral column! Best bang-for-buck browser model to pair with 3D lifting / RTMW3D! |
| **WebRTC / WebSocket GPU Worker** (`SKEL-CF` / `HSMR` / `SAM 3D Body`) | 0 MB client model | Server RTX 4090 / L4 / A10G (TensorRT FP16) | **25–45 FPS** (~35–60 ms RTT) | Unlocks **direct 46-DOF SKEL or 127-joint MHR biomechanical mesh recovery** on any thin device (even an old iPhone!) at the cost of GPU server hosting. |

![MediaPipe Pose Landmarker 33 Keypoints](research/mediapipe_pose_landmarks.png)
*Figure 29: MediaPipe Pose Landmarker's 33-landmark topology — fast and ubiquitous for browser fallback, but visibly lacking any intermediate spine, pelvic-tilt, ribcage, or scapular landmarks.*

### 5.2 Key Browser Engineering Techniques for Sub-Pixel AR Alignment
1. **Zero-Copy WebGPU Pipeline (`Tensor.fromGpuBuffer`):** Capture webcam frames via `HTMLVideoElement` + `requestVideoFrameCallback()` -> upload once to a WebGPU texture -> feed directly into ONNX Runtime Web without copying pixels back to CPU RAM!
2. **Exact Perspective Camera Synchronization:**
   - A 3D skeleton will *slide off the user's body* whenever they step closer or move off-center unless Three.js's `PerspectiveCamera` matches the physical webcam's **vertical Field of View (FoV)** and **principal point**.
   - Use **CameraHMR / HumanFoV** estimation (or a 3-second calibration / `MediaTrackSettings` focal metadata) to lock the Three.js projection matrix to the exact live video lens!
3. **Synchronizing Video & Skeleton Frames (Zero Desync):**
   - If inference takes 25 ms while the `<video>` element displays the *latest* live frame, the skeleton visibly trails behind the user when they turn!
   - **Solution:** Buffer the video frame texture in a 1–2 frame ring buffer and render the exact video frame $t$ behind the Three.js skeleton computed for frame $t$ (using `OffscreenCanvas` / WebGPU texture copy). Latency stays imperceptible (~30 ms), while **visual alignment becomes 100% locked!**
4. **Rendering All 206 Bones at 60 FPS in Three.js:**
   - Compress the 206-bone `.glb` asset with **Meshopt + Draco** (~8–15 MB total, cached in IndexedDB).
   - Use a **single batched draw call / GPU `InstancedMesh` or SkinnedMesh bone-matrix uniform buffer** (updating 206 `mat4` matrices takes <0.1 ms per frame).
   - **Custom X-Ray / Bone Shaders:** Combine Fresnel rim-lighting, subtle subsurface bone shading, depth-aware occlusion (so ribs behind the spine subtly dim), and toggleable **anatomical X-ray layers** (e.g., *Full 206 Bones*, *Spine + Pelvis Focus*, *Translucent Ribcage*, *Split-Screen 360° Diagnostic Orbit*).

---

## 6. Existing Solutions: Clinical Instruments, Commercial Apps & SDKs

We surveyed the entire existing commercial, clinical, and open-source ecosystem to benchmark accuracy expectations and identify competitive whitespace.

### 6.1 Clinical & Research Gold Standards (Stationary / Specialized Hardware)
| Product | Technology | Dimensions & Spine Detail | Accuracy & Validation | Cost / Deployment |
| :--- | :--- | :--- | :--- | :--- |
| **DIERS Formetric 4D** | Light-grid **Rasterstereography** (back surface topography) | 3D spine reconstruction (kyphosis, lordosis, scoliosis rotation, pelvic obliquity) | **Clinical radiation-free gold standard** (sub-mm surface, ~2–4° vs X-ray) | \$30k–\$80k+ stationary clinic unit; requires bare back |
| **Spine3D (Sensor Medica)** | LiDAR / Infrared ToF surface topography | 3D spinal column & posture report | High clinical repeatability | Expensive clinic hardware |
| **Theia3D** | Multi-camera deep-learning markerless mocap | Full 3D biomechanical skeleton (6-DOF segments) | Approaching Vicon optical marker accuracy | Multi-camera lab setup (\$20k+) |
| **Kinetisense** | Single/depth-camera markerless clinical assessment | 3D posture, ROM, balance reports | Validated in chiropractic/PT clinics | Clinical subscription + iPad Pro/PC |
| **Vicon / OptiTrack / Qualisys** | Multi-camera IR reflective markers | Sub-millimeter marker tracking | **Absolute Gold Standard (<1 mm)** | \$50k–\$250k+ lab only |

### 6.2 Enterprise Digital MSK & Virtual Physical Therapy Platforms
- **Hinge Health (`TrueMotion®`):** Smartphone/tablet computer vision tracking joint angles and symmetry in real time during employer-sponsored PT sessions.
- **Sword Health (`Phoenix` AI):** Camera-driven real-time exercise form correction paired with clinical oversight.
- **Kaia Health (`Motion Coach`):** Clinically studied smartphone pose estimation providing live audiovisual coaching without wearables.
- *Limitation for our use case:* All three are **closed B2B enterprise healthcare apps** focused on guided rehab exercises—none provide an interactive, transparent, live 206-bone 3D anatomical skeleton overlay for general posture exploration.

### 6.3 Consumer Posture Apps, Wearables & Developer SDKs
| Tool | Category | Tech Approach | Limitations vs. Posture Perfect Vision |
| :--- | :--- | :--- | :--- |
| **PostureScreen Mobile / APECS** | Mobile Posture Apps | Static 2D front/side photo photogrammetry (ICC > 0.85–0.90) | **Static snapshots only**, manual landmark tweaking, no live 3D rotating skeleton. |
| **Kinovea** | Free Open-Source Desktop | 2D manual/semi-auto video annotation | Manual calibration, 2D planar only, not automated real-time 3D. |
| **Upright GO 2 / GO S** | Consumer Wearable | Upper-back adhesive IMU accelerometer/gyroscope | Haptic slouch alerts only; **zero visual skeleton**, single thoracic tilt point only. |
| **Move.ai / DeepMotion** | VFX / Mocap Platforms | Cloud AI markerless video-to-FBX/BVH | Offline/cloud batch animation focus, not live anatomical posture coaching. |
| **Sency / PoseTracker / QuickPose / Exer AI** | Fitness Developer SDKs | Lightweight real-time 2D/3D pose APIs | Stick-figure rep counting & fitness form; **no anatomical bone meshes or vertebral spine modeling**. |
| **Apple ARKit Body Tracking** | Native iOS SDK | 91-joint real-time 3D rig (incl. 7 spine joints!) | **Locked to native iOS** (Swift/ARKit), not available in web browsers. |

### 6.4 Competitive Whitespace Conclusion
There is a massive, wide-open niche right between **$50,000 clinical spine scanners** and **simplistic 2D stick-figure fitness apps**:
- **Zero-install web app** running on any laptop or phone camera,
- **True 3D 206-bone anatomical X-ray overlay** that rotates seamlessly as you turn 360°,
- **Biomechanical 24-vertebra spine accuracy** (C1–C7, T1–T12, L1–L5 + ribs + pelvis + scapulae),
- **Actionable Phase II live visual correction** showing *exactly* how to align your bones into neutral posture.

---

## 7. Phase II Preview: Clinical Posture Metrics & Real-Time Guidance

Because our Phase I engine reconstructs an anatomically grounded 3D spine, pelvis, ribcage, and head in world-gravity coordinates, **Phase II posture analysis falls directly out of the 3D bone geometry** using established physical therapy and orthopedic metrics:

| Clinical Posture Metric | Anatomical Measurement (from our 3D Skeleton) | Healthy Neutral Range | Common Deviation Detected | Phase II Live Visual Cue |
| :--- | :--- | :---: | :--- | :--- |
| **Craniovertebral Angle (CVA)** | Angle between horizontal line through **C7** and vector from **C7 -> Tragus/Ear (C1)** | **50° – 55°+** | **Forward Head Posture ("Tech Neck")** (< 48°) | Horizontal retraction arrow at occiput: *"Glide chin back 2.5 cm"* |
| **Thoracic Kyphosis Angle** | Sagittal curvature angle between **T4** superior and **T12** inferior endplates | **20° – 40°** | **Hyperkyphosis / Rounded Upper Back** (> 45°) | Sternum lift & scapular retraction vectors: *"Open chest, draw shoulder blades back"* |
| **Lumbar Lordosis Angle** | Sagittal curvature angle between **L1** superior and **S1** sacral endplate | **40° – 60°** | **Hyperlordosis (Swayback)** or **Flat Back** (< 30°) | Pelvic rotation arc around hip axis: *"Gently tuck pelvis 5°"* |
| **Sagittal Vertical Axis (SVA)** | Horizontal plumb-line offset from **C7** center to **S1** posterior-superior corner | **0 – 4 cm** | **Positive Sagittal Imbalance** (> 5 cm anterior) | Vertical green laser plumb line aligned over malleolus -> knee -> hip -> shoulder -> ear |
| **Anterior / Posterior Pelvic Tilt** | Angle between **ASIS** and **PSIS** landmarks of the pelvis relative to horizontal | **7° – 12° anterior** | **Excessive Anterior Tilt** (> 15°) or **Posterior Tuck** (< 5°) | Color-coded pelvis highlight + rotation arrow |
| **Coronal Balance & Obliquity** | Left-right height difference of **Acromia (shoulders)**, **Iliac Crests (hips)**, and lateral C7–S1 shift | **< 1.5° / < 1 cm** | **Uneven Shoulders / Pelvic Drop / Functional Scoliosis** | Dual horizontal level bars + lateral shift indicator |
| **Scapular Protraction / Winging** | Distance & angle of **Scapulae** medial borders on thoracic ellipsoid | Flush, retracted | **Rounded Shoulders / Internal Humeral Rotation** | Humeral external rotation + scapular glide arrows |

### Phase II Visual Magic: "The Ideal Target Ghost"
Instead of overwhelming users with raw clinical degrees alone, Phase II overlays a **translucent cyan/emerald "Ideal Target Skeleton"** anchored to the user's current foot/pelvis position right next to their live anatomical bones:
- **Red/Amber Vertebrae & Bones** = currently deviated beyond neutral threshold.
- **Animated 3D Corrective Vectors** = exact direction and distance to move (e.g., chin retraction, ribcage stack over pelvis).
- **Green Lock-In Glow + Audio Chime** = triggers the instant the user aligns their live bones inside the target neutral skeleton, building genuine proprioceptive muscle memory!

---

## 8. Recommended Engineering Roadmap (Phase 0 -> Phase I -> Phase II)

### Recommended Technical Stack

| Layer | Phase I MVP (100% Client Browser, Zero Server Cost) | Phase I Pro / High-Precision Upgrade (Hybrid GPU) |
| :--- | :--- | :--- |
| **Frontend Framework** | TypeScript + Vite + React (or Vanilla TS) | Same |
| **3D AR Rendering** | **Three.js** (WebGPU / WebGL2), custom X-ray bone shaders, `requestVideoFrameCallback` sync | Same + translucent skin depth-occlusion |
| **3D Pose & Spine Inference** | **Tier 1:** MediaPipe Pose Landmarker (instant fallback, 60 FPS)<br>**Tier 2:** **ONNX Runtime Web (WebGPU EP)** running **RTMW3D-L** (133 whole-body 3D kpts) + **SpinePose-37** (9 explicit spine kpts) | Optional **WebRTC / WebSocket GPU Worker** running **SAM 3D Body (MHR, Apache 2.0)** or **SKEL-CF** (commercial license if monetized) + **GVHMR** gravity grounding |
| **206-Bone Biomechanical Solver** | Custom TypeScript / Rust-WASM engine: Analytical Swing-Twist IK (**HybrIK** math) + $C^2$ 24-vertebra spine spline + Panjabi/Bruno coupling + Scapulothoracic ellipsoid + Radius/Ulna twist + **One-Euro Filter** | Same solver fed directly by MHR/SKEL parameters for sub-cm fidelity |
| **206-Bone 3D Mesh Asset** | Prototype: **Z-Anatomy / BodyParts3D** extracted 206-bone `.glb` (Meshopt/Draco compressed, CC BY-SA 4.0 attributed)<br>Commercial Production: Licensed/commissioned commercial-safe 206-bone `.glb` rigged identically | Same |

### Phased Execution Plan

1. **Phase 0 (Completed):** Exhaustive SOTA research, visual archive in `/research/`, and architectural blueprint (`RESEARCH.md`).
2. **Phase I-A — Core 3D Anatomical Viewer & 206-Bone Rig Prototype:**
   - Acquire/prepare a clean, properly hierarchical 206-bone `.glb` skeleton mesh with individual nodes for `C1`–`C7`, `T1`–`T12`, `L1`–`L5`, `Sacrum`, `Rib_L1..12`, `Rib_R1..12`, `Sternum`, `Scapula_L/R`, `Clavicle_L/R`, `Pelvis`, `Radius/Ulna`, etc.
   - Build the Three.js WebGPU/WebGL2 viewer with perspective-matched live webcam background, X-ray bone shaders, layer toggles (Full 206 Bones / Spine Focus / Ribcage Opacity), and split-screen 3D orbit diagnostic view.
   - Implement the **Biomechanical 24-Vertebra Coupled Spine & 206-Bone Solver** + **One-Euro Filter** in TypeScript.
3. **Phase I-B — High-Precision Real-Time Video Tracking Integration:**
   - Integrate **MediaPipe Pose Landmarker** (immediate 60 FPS baseline) and **ONNX Runtime Web (WebGPU)** running **RTMW3D + SpinePose-37** for true whole-body + 9-point vertebral column tracking directly in the browser.
   - Add a 10-second **Guided 360° Calibration Flow** (user height + slow front/side/back turn) to lock bone lengths, estimate camera FoV, and align world gravity.
   - Optionally add a toggleable **Local/Cloud Python GPU Backend** (`SAM 3D Body / MHR` or `SKEL-CF`) over WebSocket for ultra-precision side-by-side comparison and clinical benchmarking.
4. **Phase II — Real-Time Posture Assessment & Corrective Guidance:**
   - Compute live clinical metrics (CVA, Thoracic Kyphosis, Lumbar Lordosis, SVA, Pelvic Tilt, Coronal Balance).
   - Render the **Ideal Neutral Ghost Skeleton**, 3D directional correction arrows, vertebral strain heatmap, and real-time audio/visual alignment lock-in feedback.
   - Add session posture timelines, before/after 360° snapshots, and targeted mobility/strengthening cues.

---

## 9. Complete Bibliography & Reference Index

### Biomechanical Skeleton Models & Direct Skeleton Recovery
1. **SKEL:** M. Keller, K. Werling, S. Shin, S. Delp, S. Pujades, C. K. Liu, M. J. Black, *"From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital Humans"*, SIGGRAPH Asia 2023. [Project Page](https://skel.is.tue.mpg.de/) | [GitHub](https://github.com/MarilynKeller/SKEL)
2. **OSSO:** M. Keller, S. Zuffi, M. J. Black, S. Pujades, *"OSSO: Obtaining Skeletal Shape from Outside"*, CVPR 2022. [Project Page](https://osso.is.tue.mpg.de/) | [GitHub](https://github.com/MarilynKeller/OSSO)
3. **HSMR:** H. Xia et al., *"Reconstructing Humans with a Biomechanically Accurate Skeleton"*, CVPR 2025 (Oral). [arXiv:2503.21751](https://arxiv.org/abs/2503.21751) | [GitHub](https://github.com/IsshikiHugh/HSMR) | [Project Page](https://isshikihugh.github.io/HSMR/)
4. **SKEL-CF:** Intellindust AI Lab, *"SKEL-CF: Coarse-to-Fine Biomechanical Skeleton and Surface Mesh Recovery"*, ECCV. [GitHub](https://github.com/Intellindust-AI-Lab/SKEL-CF)
5. **BioPose / NeurIK:** *"BioPose: Biomechanically-accurate 3D Pose Estimation from Monocular Videos"*, WACV 2025. [arXiv:2501.07800](https://arxiv.org/abs/2501.07800)
6. **Meta MHR:** Meta Reality Labs, *"Momentum Human Rig (MHR)"* (Apache 2.0). [GitHub](https://github.com/facebookresearch/MHR)
7. **Naver Anny:** Naver Labs Europe, *"Anny: Scan-Free Parametric Human Model Across the Lifespan"* (Apache 2.0). [GitHub](https://github.com/naver/anny)

### Spine Biomechanics, Musculoskeletal Simulation & Spine Vision
8. **SIMSPINE:** M. S. U. Khan & D. Stricker, *"SIMSPINE: A Biomechanics-Aware Simulation Framework for 3D Spine Motion Annotation and Benchmarking"*, CVPR 2026. [DFKI SpinePose GitHub](https://github.com/dfki-av/spinepose)
9. **SpinePose / SpineTrack:** M. S. U. Khan & D. Stricker, *"Towards Unconstrained 2D Pose Estimation of the Human Spine"*, CVPR Workshop (CVSports). [GitHub](https://github.com/dfki-av/spinepose)
10. **OpenSim Thoracolumbar Spine Model:** A. G. Bruno, M. L. Bouxsein, D. E. Anderson, *"Development and Validation of a Musculoskeletal Model of the Fully Articulated Thoracolumbar Spine and Rib Cage"*, Journal of Biomechanical Engineering, 2015. [SimTK](https://simtk.org/projects/spine_model)
11. **Clinical Spine Kinematics Reference:** A. A. White & M. M. Panjabi, *Clinical Biomechanics of the Spine* (Standard segmental intervertebral ROM tables for C1–S1).
12. **OpenCap & OpenCap Monocular:** S. D. Uhlrich et al. (Stanford NMBL) & S. Gilon, E. Y. Miller, S. D. Uhlrich (Utah MOBL), *"OpenCap Monocular: 3D Human Kinematics and Musculoskeletal Dynamics from a Single Smartphone Video"*, 2026. [arXiv:2603.24733](https://arxiv.org/abs/2603.24733) | [GitHub](https://github.com/utahmobl/opencap-monocular) | [OpenCap](https://www.opencap.ai/)
13. **Pose2Sim:** D. Pagnon et al., *"Pose2Sim: An Open-Source Python Package for Multiview Markerless Kinematics"*, JOSS / Sensors. [GitHub](https://github.com/perfanalytics/pose2sim)

### Monocular 3D Human Mesh & Pose Recovery (2021–2026)
14. **SAM 3D Body:** Meta AI, *"SAM 3D Body: Promptable Single-Image 3D Human Mesh Recovery"*. [GitHub](https://github.com/facebookresearch/sam-3d-body)
15. **Sapiens:** R. Khirodkar et al. (Meta), *"Sapiens: Foundation for Human Vision Models"*, ECCV 2024. [GitHub](https://github.com/facebookresearch/sapiens)
16. **GVHMR:** Z. Shen et al., *"World-Grounded Human Motion Recovery via Gravity-View Coordinates"*, SIGGRAPH Asia 2024. [GitHub](https://github.com/zju3dv/GVHMR)
17. **CameraHMR:** P. Patel & M. J. Black, *"CameraHMR: Aligning People with Perspective"*, 3DV 2025. [GitHub](https://github.com/pixelite1201/camerahmr)
18. **NLF & SMPLfitter:** I. Sárándi & G. Pons-Moll, *"Neural Localizer Fields for Continuous 3D Human Pose and Shape Estimation"*, NeurIPS 2024. [Project Page](https://istvansarandi.com/nlf/) | [GitHub: nlf](https://github.com/isarandi/nlf) | [GitHub: smplfitter](https://github.com/isarandi/smplfitter)
19. **WHAM:** S. Shin et al., *"WHAM: Reconstructing World-grounded Humans with Accurate 3D Motion"*, CVPR 2024. [GitHub](https://github.com/yohanshin/WHAM)
20. **PromptHMR:** Y. Wang et al., *"PromptHMR: Promptable Human Mesh Recovery"*, CVPR 2025. [GitHub](https://github.com/yufu-wang/PromptHMR)
21. **Multi-HMR:** F. Baradel et al. (Naver Labs), *"Multi-HMR: Multi-Person Whole-Body Human Mesh Recovery in a Single Shot"*, ECCV 2024. [GitHub](https://github.com/naver/multi-hmr)
22. **4D-Humans (HMR 2.0):** S. Goel et al., *"Humans in 4D: Reconstructing and Tracking Humans with Transformers"*, ICCV 2023. [GitHub](https://github.com/shubham-goel/4D-Humans)
23. **SMPLest-X:** W. Yin et al., *"SMPLest-X: Ultimate Scaling for Expressive Human Pose and Shape Estimation"*. [GitHub](https://github.com/SMPLCap/SMPLest-X)
24. **HybrIK / HybrIK-X:** J. Li et al., *"HybrIK: A Hybrid Analytical-Neural Inverse Kinematics Solution for 3D Human Pose and Shape Estimation"*, CVPR 2021 / TPAMI. [GitHub](https://github.com/Jeff-sjtu/HybrIK)

### Browser Real-Time Inference, Signal Filtering & 206-Bone Anatomical Assets
25. **MediaPipe Pose Landmarker:** Google AI Edge (`@mediapipe/tasks-vision`). [Docs](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
26. **RTMPose & RTMW3D:** OpenMMLab MMPose (`RTMW3D-L` / `RTMW3D-X`). [GitHub: open-mmlab/mmpose](https://github.com/open-mmlab/mmpose)
27. **ONNX Runtime Web (WebGPU EP):** Microsoft. [Docs](https://onnxruntime.ai/docs/tutorials/web/)
28. **One-Euro Filter:** G. Casiez, N. Roussel, D. Vogel, *"1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems"*, CHI 2012.
29. **Z-Anatomy & BodyParts3D:** DBCLS (Japan) & Z-Anatomy Community (CC BY-SA 4.0). [GitHub: Z-Anatomy/Models-of-human-anatomy](https://github.com/Z-Anatomy/Models-of-human-anatomy) | [LluisV/Z-Anatomy](https://github.com/LluisV/Z-Anatomy)

### Commercial, Clinical & Open-Source Posture Ecosystem
30. **Clinical Instruments:** [DIERS Formetric 4D](https://diers.eu/), [Theia3D](https://www.theiamarkerless.ca/), [Kinetisense](https://www.kinetisense.com/), [Kinovea](https://www.kinovea.org/)
31. **Digital MSK & Consumer Apps:** [Hinge Health](https://www.hingehealth.com/), [Sword Health](https://swordhealth.com/), [Kaia Health](https://kaiahealth.com/), [PostureScreen (PostureCo)](https://www.postureanalysis.com/), [Upright GO](https://www.uprightpose.com/)
32. **Developer SDKs & Mocap:** [Move.ai](https://www.move.ai/), [DeepMotion](https://www.deepmotion.com/), [Sency](https://sency.ai/), [PoseTracker](https://www.posetracker.com/), [QuickPose](https://quickpose.ai/)
