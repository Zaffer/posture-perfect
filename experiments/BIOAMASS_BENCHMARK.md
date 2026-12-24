# BioAMASS OpenSim Ground-Truth Benchmark & `v5.0 BioSKEL-Net` Report

*Trained & evaluated on NVIDIA RTX 4090 | Dataset: BioAMASS v1.0 (673 OpenSim `.mot` sequences, 38 subjects across CMU, DFAUST, MPI_Limits)*

## 1. Strict Unseen-Subject Split (Zero Leakage)
- **Training subjects (31):** 31,747 BioAMASS frames + 30,000 clinical standing posture augmentations (both male & female MPI SKEL models, randomized 360° camera yaw, randomized body shapes `betas`, realistic 10–22 mm NLF marker noise).
- **Held-out test subjects (7):** `CMU/01, CMU/09, CMU/107, CMU/115, CMU/124, DFAUST/50021, MPI_Limits/03100` (5,825 completely unseen frames).
- **Exported browser model:** `bioskel_46dof.onnx` (**2.24 MB** FP32 ONNX, `< 0.3 ms` inference on WebGPU or WASM CPU, ONNX parity `max diff = 4.77e-07`).

## 2. Held-Out Unseen-Subject Clinical Accuracy (MAE in Degrees)

| OpenSim Clinical DOF | Clean Markers MAE (°) | Realistic 18 mm NLF Noise MAE (°) |
| :--- | :---: | :---: |
| `pelvis_tilt` | **2.50°** | **3.19°** |
| `pelvis_list` | **2.18°** | **2.65°** |
| `lumbar_bending` | **3.64°** | **4.85°** |
| `lumbar_extension` | **2.39°** | **4.06°** |
| `lumbar_twist` | **4.28°** | **4.74°** |
| `thorax_bending` | **2.64°** | **3.80°** |
| `thorax_extension` | **2.03°** | **3.70°** |
| `thorax_twist` | **3.56°** | **4.74°** |
| `head_bending` | **3.16°** | **4.49°** |
| `head_extension` | **2.55°** | **5.33°** |
| `head_twist` | **2.79°** | **6.08°** |
| `scapula_abduction_r` | **4.02°** | **4.95°** |
| `scapula_elevation_r` | **1.91°** | **2.21°** |
| `scapula_upward_rot_r` | **11.48°** | **11.91°** |
| `scapula_abduction_l` | **6.16°** | **7.04°** |
| `scapula_elevation_l` | **2.07°** | **2.34°** |
| `scapula_upward_rot_l` | **9.61°** | **10.48°** |
| **Mean across all 17 clinical DOFs** | **3.94°** | **5.09°** |

## 3. Direct Improvement vs Analytical Baseline (`v3.0` → `v5.0`)

| Metric (Held-Out BioAMASS Subjects, 18 mm NLF Noise) | `v3.0` Analytical Baseline | `v5.0` BioSKEL-Net | Improvement |
| :--- | :---: | :---: | :---: |
| **Sagittal Pelvic Tilt (`pelvis_tilt`) MAE** | 6.20° *(clean: 3.70°)* | **3.19°** *(clean: 2.50°)* | **49% lower error** |
| **6-Level Axial Spine 3D Error (S1–C1)** | 73.8 mm | **9.9 mm** *(clean: 5.7 mm)* | **87% denoised** |

## 4. Next Dataset Tuning Milestones (See `research/DATASETS.md`)
- Validate end-to-end smartphone RGB → OpenSim angle MAE on **OpenCap (`LabValidation` / `FieldStudy`)**.
- Validate multi-vertebra sagittal & coronal curves on **SIMSPINE (`dfki-av/simspine`)** and **BML-MoVi**.
