# Third-Party Notices

**Posture Perfect — technology demonstration**

Last updated: 30 December 2026

Posture Perfect ("the Demo") is a non-commercial technology demonstration and research project. It is built on software, machine-learning models, and data made by other people. They are not affiliated with the Demo or its Operator and do not endorse it. Each item remains under its own licence. Where a licence below is stricter than the Demo's [Terms of Use](TERMS.md), the licence applies to that item.

**Several of these models are licensed for non-commercial research use only.** The Demo is published, and the model files are hosted, for that purpose only. You may not use the Demo, or these models through it, for any commercial purpose.

If you hold rights in any item listed here and have a concern about how it is used, please [open an issue](https://github.com/Zaffer/posture-perfect/issues).

## Software libraries

| Component | Used for | Licence | Source |
| :--- | :--- | :--- | :--- |
| three.js | 3D rendering | MIT | https://github.com/mrdoob/three.js |
| ONNX Runtime Web | Running models in the browser | MIT | https://github.com/microsoft/onnxruntime |
| MediaPipe Tasks Vision | Pose landmark detection | Apache-2.0 | https://github.com/google-ai-edge/mediapipe |

## Machine-learning models

### MediaPipe Pose Landmarker (Lite, Full, Heavy)

Used by the "v1.0" engines. © Google. Licensed under Apache-2.0. Loaded unmodified from Google's servers.
Source: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker

### SpinePose-L and SpinePose 3D lifter

Used by the "v2.0" and fusion engines. © DFKI (German Research Center for Artificial Intelligence), Augmented Vision group. Licensed under [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). **Not for commercial use.**

Changes made: the released ONNX models are used with their weights re-stored at half precision (FP16) to reduce download size. No retraining or fine-tuning.
Source: https://github.com/dfki-av/spinepose · https://huggingface.co/dfki-av/spinepose

> Khan, M. S. U., Krauß, S. and Stricker, D., "Towards Unconstrained 2D Pose Estimation of the Human Spine", CVPR Workshops 2025.
> Khan, M. S. U. and Stricker, D., "SIMSPINE: A Biomechanics-Aware Simulation Framework for 3D Spine Motion Annotation and Benchmarking", CVPR 2026.

### Neural Localizer Fields (NLF-L)

Used by the "v3.0" and later engines. © István Sárándi and Gerard Pons-Moll. The code is MIT-licensed. The trained models are released by the authors **for non-commercial research use**.

Changes made: the released NLF-L model was exported to ONNX with a fixed set of 117 query points, and its weights re-stored at half precision (FP16), for use in a browser. No retraining or fine-tuning.
Source: https://github.com/isarandi/nlf · https://istvansarandi.com/nlf

> Sárándi, I. and Pons-Moll, G., "Neural Localizer Fields for Continuous 3D Human Pose and Shape Estimation", NeurIPS 2024.

### BioSKEL-Net (46 degrees of freedom)

Used by the "v5.0" and "v5.1" engines. A small network trained for this project on the BioAMASS dataset, to estimate joint angles of the SKEL biomechanical model from 3D landmarks. BioAMASS, AMASS, and SKEL are © Max-Planck-Gesellschaft and are licensed for **non-commercial scientific research, education, and artistic projects only**. This network was trained, and is made available, for non-commercial research only. It contains no AMASS, BioAMASS, or SKEL data files.
Sources: https://skel.is.tue.mpg.de/ · https://amass.is.tue.mpg.de/

> Keller, M. et al., "From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital Humans" (SKEL), SIGGRAPH Asia 2023.
> Mahmood, N. et al., "AMASS: Archive of Motion Capture as Surface Shapes", ICCV 2019.

## 3D anatomy model

Where the Demo shows a shaded skeleton, it uses `anatomy.glb`, an adaptation of **BodyParts3D 4.0**, © The Database Center for Life Science, licensed under [Creative Commons Attribution-Share Alike 2.1 Japan](https://creativecommons.org/licenses/by-sa/2.1/jp/).

Changes made: mesh simplification, axis conversion, vertex shading, grouping for articulation, vertebral pivot points, and conversion to binary glTF. The adapted model is distributed under the same licence. Full details are in the `anatomy.txt` file served alongside it.
Source: https://dbarchive.biosciencedbc.jp/en/bodyparts3d/

### Optional Visible Human references

The skull, spine, ribs, sternum, shoulder girdle and pelvis in `references.glb` come from the [BoneHub Visible Human dataset](https://huggingface.co/datasets/BoneHub/visible-human-3d-models) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected, simplified, grouped and aligned the meshes to the shared skeleton rig, added vertex shading and converted them to binary glTF. See the [model credits](../web/public/models/anatomy.txt) for source files and details.

- Seyed Hamidreza Alavi and Malte Asseln (2026). [Visible-Human-3d-Models](https://doi.org/10.57967/hf/10464).
- Andreassen, Hume, Hamilton, Walker, Higinbotham and Shelburne (2023). [Three Dimensional Lower Extremity Musculoskeletal Geometry of the Visible Human Female and Male](https://doi.org/10.1038/s41597-022-01905-2). Scientific Data.

## Other references

The marker set queried from NLF follows the BML-MoVi optical motion-capture layout (BioMotionLab, York University). The spine and posture geometry draws on published anatomical reference values. No third-party data from these sources is distributed with the Demo.

## Trademarks

Names of third-party projects, companies, and products are used only to identify them. They belong to their respective owners.
