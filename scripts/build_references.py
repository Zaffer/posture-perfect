"""Fit the two BoneHub Visible Human references to the shared web skeleton rig.

Use the same dependencies as build_anatomy.py and the pinned Educational Atlas zip.
Only replace the head, axial skeleton and girdles. The scan elbows are incomplete.
"""

import json
import struct
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import fast_simplification
import numpy as np
from build_anatomy import LEVELS, build

MODELS = Path("web/public/models")
CREDIT = "Visible Human bones, Alavi & Asseln (2026), Andreassen et al. (2023), CC BY 4.0. See anatomy.txt."
STL = np.dtype([("normal", "<3f"), ("points", "<(3,3)f"), ("flags", "<u2")])


def rest_bounds():
    data = (MODELS / "anatomy.glb").read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + length])
    bounds = {}
    for node in gltf["nodes"]:
        prim = gltf["meshes"][node["mesh"]]["primitives"][0]
        a = gltf["accessors"][prim["attributes"]["POSITION"]]
        bounds[node["name"]] = np.array([a["min"], a["max"]])
    return bounds


def part_name(label):
    if label.startswith("VERTEBRA_"):
        level = label.split("_")[1]
        # One reference has an additional L6. Only map levels predicted by the solver.
        return level if level in LEVELS else None
    if label.startswith("HIP_"):
        return "pelvis"
    if label.startswith("RIB_"):
        return "ribs"
    if label.startswith("SKULL_"):
        return "skull"
    if label.startswith(("CLAVICLE_", "SCAPULA_")):
        return "_".join(reversed(label.lower().split("_")))
    return {"STERNUM": "sternum", "SACRUM": "S1"}.get(label)


def read_mesh(data, name):
    triangles = np.frombuffer(data, offset=84, dtype=STL)["points"].reshape(-1, 3)
    points, faces = np.unique(triangles, axis=0, return_inverse=True)
    # Convert LPS to the renderer's left, up, anterior basis.
    points = points[:, [0, 2, 1]] * [1, 1, -1]
    faces = faces.reshape(-1, 3).astype(np.int32)
    ratio = 0.25 if name == "skull" else 0.5
    return fast_simplification.simplify(points, faces, target_count=int(len(faces) * ratio))


def register(parts, name, bounds, scale):
    # Use a single transform for all constituent bones of a part (e.g. all 24 ribs).
    # Register its centre and longitudinal extent to the existing articulation.
    # Preserve transverse shape, with limits to keep joints near their sockets.
    cloud = np.vstack([p for _, p, _, _ in parts])
    lo, hi = np.percentile(cloud, [0.2, 99.8], axis=0)
    ratio = (bounds[1] - bounds[0]) / (hi - lo)
    factors = np.clip(scale, ratio * 0.93, ratio * 1.07)
    factors[1] = ratio[1]
    if name in LEVELS:
        # The original vertebral bounding boxes also include a disc.
        factors[1] = min(scale, ratio[1])
    for _, pts, _, _ in parts:
        pts[:] = (pts - (lo + hi) / 2) * factors + bounds.mean(0)


def main(path):
    bounds = rest_bounds()
    output = {}
    with ZipFile(path) as source:
        for folder, option in [("01_Male", "male"), ("02_Female", "female")]:
            groups = defaultdict(list)
            for filename in sorted(source.namelist()):
                if f"/Mesh/{folder}/" not in filename or not filename.endswith(".stl"):
                    continue
                label = Path(filename).stem
                name = part_name(label)
                if name:
                    points, faces = read_mesh(source.read(filename), name)
                    groups[name].append((label, points, faces, False))
            assert len(groups) == 33 and len(groups["ribs"]) == 24
            # Normalise the source torso length before applying the user's height.
            top = groups["C1"][0][1][:, 1].mean()
            bottom = groups["L5"][0][1][:, 1].mean()
            scale = (bounds["C1"][:, 1].mean() - bounds["L5"][:, 1].mean()) / (top - bottom)
            for name, parts in groups.items():
                register(parts, name, bounds[name], scale)
                output[f"{option}_{name}"] = parts
    (MODELS / "references.glb").write_bytes(build(output, {}, credit=CREDIT))


if __name__ == "__main__":
    main(sys.argv[1])
