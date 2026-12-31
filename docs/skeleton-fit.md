# Fitting the skeleton

Start **Use camera** or **Open video** to set up a fit. The demo skips this step. Skipping setup uses 175 cm and Automatic for the session. Change the fit in **Settings → Skeleton fit**. The app accepts standing heights of 120–220 cm, including for seated sessions. Optional shoulder and pelvic widths are straight distances in centimetres. They guide the width of the chest and pelvis while the main joint anchors follow the tracked pose.

**Automatic** fits the original BodyParts3D skeleton to the tracked joints. The app never estimates sex. **Female** and **Male** each use the CT-derived anatomy of one [Visible Human subject](https://huggingface.co/datasets/BoneHub/visible-human-3d-models) for the skull, 24 vertebrae, sacrum, ribs, sternum, shoulder blades, collarbones and pelvis. All three options use the same arm, leg, hand and foot models. The camera estimates pose. The shapes shown are illustrations and can differ from the viewer’s bones.

**Remember fit on this device** stores the selected reference, height and optional widths in this browser. Clear them with **Settings → Forget saved fit**. On a shared device leave the box unchecked. Both optional references are packaged in one file so the request URL does not reveal which one you picked.

## Estimating height

1. With the session stopped, choose **Estimate with camera** during setup. Place the device upright on a stable support with the camera pointing horizontally. Avoid tilt, zoom and wide-angle distortion.
2. Measure vertically from the floor to the lens centre (40–160 cm). Enter that distance and start measuring.
3. Stand alone on the same floor facing the camera, barefoot, feet side by side, head uncovered. Keep your whole body visible and near the centre. Hold still.
4. Review the estimate. Select **Use** to copy it into the editable height field. If you know your height, enter it directly.

A [single image normally lacks absolute scale](https://openaccess.thecvf.com/content_ICCV_2019/papers/Bieler_Gravity_as_a_Reference_for_Estimating_a_Persons_Height_From_ICCV_2019_paper.pdf). Here, the known lens height supplies the scale. Assume a level pinhole camera with the horizon at the centre of the image. Let `top` and `floor` be normalized image rows increasing downwards from 0 to 1. If the crown and heels are at the same depth, both projected distances have the same scale factor. It cancels in the ratio

```
height = lensHeight × (floor − top) / (floor − 0.5)
```

MediaPipe supplies body landmarks and a temporary segmentation mask. The app looks for the crown above the nose and the floor near the heels. It rejects missing or low-confidence landmarks, cropped silhouettes and poses outside the standing checks. It uses the median of 12 consecutive estimates when the middle 10 span at most 3 cm. This checks repeatability only. Tilt, inaccurate lens measurements, hair, shoes, posture, cropping and mask errors can all bias a stable result. The app cannot establish the camera angle from the guide line.

## Regenerating the optional models

Use the [pinned Educational Atlas archive](https://github.com/BoneHub/Educational-Atlas/archive/c315569199186c94e72e4bc509cd0110eb3b78e6.zip) with the existing `web/public/models/anatomy.glb` in place. Run from the repository root.

```sh
uv run --no-project --with numpy --with scipy --with fast-simplification==0.2.0 python scripts/build_references.py /path/to/archive.zip
```

The converter groups the source meshes into 33 parts for each subject and registers them to the existing articulation points. It omits the additional L6 in the female dataset because the solver fits five lumbar levels. See [credits and licenses](../web/public/models/anatomy.txt).
