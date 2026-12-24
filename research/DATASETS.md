# Posture Perfect — Ground-Truth Datasets Roadmap (Tuning, Validation & Clinical Benchmarking)

This document catalogs the ground-truth biomechanical, optical motion-capture, RGB-video, and clinical imaging datasets used (or planned) to tune, validate, and benchmark Posture Perfect's pose estimators and 3D spine solvers (`v1.0` → `v5.0+`).

---

## 1. Currently Active Local Datasets (On Disk — Gitignored)

### A. BioAMASS v1.0 (`weights/skel/bioamass_v1.0.zip` — 673 OpenSim `.mot` Sequences)
* **Source:** Max Planck Institute for Intelligent Systems ([SKEL / BioAMASS](https://skel.is.tue.mpg.de/), Keller et al. SIGGRAPH Asia 2023).
* **Subsets on disk:** `CMU`, `DFAUST`, `MPI_Limits` (673 `.mot` kinematic trials + per-subject `.osim` scaled OpenSim models).
* **Ground-truth signals (50 OpenSim columns):**
  * **Pelvis (6 DOF):** `pelvis_tilt`, `pelvis_list`, `pelvis_rotation`, `pelvis_tx/ty/tz`
  * **Lumbar spine (3 DOF):** `lumbar_bending`, `lumbar_extension`, `lumbar_twist`
  * **Thoracic spine (3 DOF):** `thorax_bending`, `thorax_extension`, `thorax_twist`
  * **Cervical / Head (3 DOF):** `head_bending`, `head_extension`, `head_twist`
  * **Scapulae L/R (6 DOF):** `scapula_abduction_l/r`, `scapula_elevation_l/r`, `scapula_upward_rot_l/r`
  * **Limbs (29 DOF):** Hips, knees, ankles, subtalar, MTP, shoulders, elbows, forearm pronation/supination (`pro_sup_l/r`), wrists.
* **How Posture Perfect uses it:**
  1. Drive official `skel_male.pkl` / `skel_female.pkl` with held-out BioAMASS subjects to evaluate analytical and neural solver accuracy in **true clinical degrees MAE (°)**.
  2. Train **`v5.0 BioSKEL-Net`** — a `< 2 MB` amortized OpenSim kinematic regressor that maps NLF's noisy 3D surface markers directly to 46-DOF OpenSim biomechanics & rigid bone lengths in `< 1 ms` in the browser.
  3. Extract physiological **Range-of-Motion (ROM) limits** from `MPI_Limits` to prevent anatomically impossible spine/neck predictions.

### B. Local Portrait Validation Clips (`recordings/*.mp4` — 1,171 Portrait Frames)
* **Hardware:** Logitech BRIO rotated portrait (`720×1280` @ 30 FPS).
* **Protocols covered:**
  * Clip 1 (`520f`): Frontal standing neutral, forward slouch, hip hinge, shoulder elevation.
  * Clip 2 (`421f`): Full 360° turnaround, sagittal slouch, sagittal neutral upright, thoracic back extension.
  * Clip 3 (`230f`): Dorsal back view neutral + left/right lateral bending (scoliosis proxy).
* **Use:** Real-world temporal jitter (`mm/frame`), bone-length consistency (`std mm`), 360° dorsal yaw stability, and visual AR overlay inspection.

---

## 2. Priority External Datasets for Next Validation & Tuning Phases

### Tier 1 — Direct Smartphone / RGB Video → OpenSim & 3D Spine Ground Truth
1. **OpenCap Datasets (`LabValidation`, `FieldStudy`, `Neuromuscular`)**
   * **What it contains:** Synchronized **iPhone RGB videos** paired with **optical motion capture markers** AND **OpenSim 3D musculoskeletal kinematics** (including clinical gait & neuromuscular impairment trials).
   * **Access:** Free download on [SimTK (`simtk.org/projects/opencap`)](https://simtk.org/projects/opencap) and [Zenodo](https://zenodo.org/).
   * **Clinical validation value:** Gold-standard end-to-end test of our **phone-camera → NLF/FusionNLF/BioSKEL → OpenSim angle** pipeline on unseen human subjects in real rooms!
2. **SIMSPINE (`dfki-av/simspine`)**
   * **What it contains:** 2.14 million frames extending Human3.6M multi-view RGB with biomechanics-aware OpenSim simulation providing **vertebra-level 3D spinal positions and inter-vertebral rotations**.
   * **Access:** Free on [Hugging Face (`dfki-av/simspine`)](https://huggingface.co/datasets/dfki-av/simspine) (CVPR 2025/2026).
   * **Clinical validation value:** Direct ground truth for multi-level thoracic kyphosis (`T4–T12`), lumbar lordosis (`L1–S1`), and inter-segmental vertebral alignment.
3. **BML-MoVi (BioMotionLab Motion & Video — York University, Canada)**
   * **What it contains:** 90 subjects performing 20 everyday movements with synchronized RGB video, **87 optical motion-capture markers** (the exact `bml_movi_87` marker set NLF-L predicts!), and SMPL body meshes.
   * **Access:** Free for non-commercial research via [Borealis / York University Dataverse](https://borealisdata.ca/).
   * **Clinical validation value:** Validates NLF-L's 87-marker prediction accuracy directly against physical Vicon/Qualisys optical markers placed on real skin (ASIS, PSIS, C7, sternum, scapulae).

### Tier 2 — Multi-View Exercise, Posture & Dynamic Bending
4. **Fit3D (`fit3d.imar.ro`)**
   * **What it contains:** 3M+ multi-view RGB frames of fitness & posture movements (deadlifts, squats, overhead presses, side bends, extensions) with VICON MoCap + SMPL-X/GHUM fits.
   * **Access:** Free registration for research at [fit3d.imar.ro](https://fit3d.imar.ro/).
   * **Clinical validation value:** Stress-testing extreme spinal flexion/extension, hip hinge, and self-occluded side profiles.
5. **RICH / BEDLAM / 3DPW**
   * **What it contains:** In-the-wild outdoor & indoor RGB video with 3D SMPL/SMPL-X body meshes and varying clothing/lighting.
   * **Clinical validation value:** Testing robustness under loose clothing (hoodies, sweaters, jackets) and non-clinical lighting.

### Tier 3 — Clinical Radiographic & Volumetric Spinal Pathology Benchmarks
6. **AASCE / SpineWeb (Automated Abnormal Spine Conditioned Examination)**
   * **What it contains:** Posterior-anterior clinical spine radiographs with expert-annotated vertebral landmarks and **Cobb angle** ground truth.
   * **Clinical validation value:** Calibrating coronal scoliosis severity flags & Cobb angle estimation formulas.
7. **VerSe (Large-Scale Vertebrae Segmentation Challenge) & SPIDER (Lumbar MRI)**
   * **What it contains:** Volumetric 3D CT (`VerSe`) and Lumbar MRI (`SPIDER`) with exact per-vertebra (`C1–S1`) 3D geometry & anatomical spacing.
   * **Clinical validation value:** Refining per-level vertebral dimensions (`VERTEBRA_ARC_FRACTIONS`, `VERTEBRA_RADII_M`) and anatomical bone meshes for the 3D clinical viewer.
8. **KU Leuven Robotic/Handheld Lumbar Spine Ultrasound + CT Dataset**
   * **What it contains:** Synchronized 3D external probe pose + ultrasound matched to CT-reconstructed 3D `L1–L5` vertebrae.
   * **Clinical validation value:** Validating external-surface-to-internal-lumbar-centerline offsets.

---

## 3. Benchmarking Protocol for Every Version (`v1.0` → `v5.0+`)

Every new engine or solver version is evaluated across 3 complementary axes before promotion:
1. **Anatomical Accuracy (BioAMASS held-out subjects / OpenCap):** MAE (°) on `pelvis_tilt`, `lumbar_extension`, `thorax_extension`, `head_extension`, `lumbar_bending`, `thorax_bending`, and `scapula_abduction/elevation`.
2. **Real-Video Stability (Local Portrait Clips):** 3D C7 jitter (`mm/frame`), bone-length consistency (`std mm`), 360° dorsal yaw error (`°`), and clinical discrimination between Neutral, Slouch, Back Extension, and Lateral Bend.
3. **Browser Runtime Efficiency (WebGPU FP16 & WASM SIMD):** Model footprint (`MB`), per-frame inference latency (`ms`), and sustained clinical update rate (`Hz`) on desktop & mobile GPUs.
