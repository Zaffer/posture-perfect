"""Build the web atlas from the BodyParts3D 4.0 partof OBJ archive.

Run with numpy, scipy and fast-simplification==0.2.0. See web/public/models/anatomy.txt.
The rig uses the shared atlas frame (millimetres, +X subject left, +Y up, +Z anterior).
"""

import json
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import fast_simplification
import numpy as np
from scipy.spatial import cKDTree

LEVELS = (
    ["L5", "L4", "L3", "L2", "L1"]
    + [f"T{i}" for i in range(12, 0, -1)]
    + [f"C{i}" for i in range(7, 0, -1)]
)
VERTEBRAE = [
    3168,
    3165,
    3162,
    3159,
    3157,
    3156,
    3155,
    3154,
    3175,
    3174,
    3173,
    3171,
    3169,
    3166,
    3163,
    3160,
    3158,
    3172,
    3170,
    3167,
    3164,
    3161,
    3177,
    3176,
]
DISCS = [
    3217,
    3216,
    3215,
    3214,
    3212,
    3211,
    3210,
    3209,
    3208,
    3207,
    3206,
    3205,
    3204,
    3203,
    3224,
    3223,
    3222,
    3221,
    3220,
    3219,
    3218,
    3213,
    3202,
]


def group_for(number, name, points):
    if number in VERTEBRAE:
        return LEVELS[VERTEBRAE.index(number)]
    if number in DISCS:
        return LEVELS[DISCS.index(number)]
    if number == 3393:
        return "S1"
    if "hip bone" in name:
        return "pelvis"
    if number in (3153, 3178, 3290):
        return "sternum"
    if name.endswith((" rib", "costal cartilage")):
        return "ribs"
    side = "left_" if "left" in name else "right_"
    for bone in ("clavicle", "scapula", "humerus", "femur"):
        if bone in name:
            return side + bone
    if name.endswith(("radius", "ulna")):
        return side + "forearm"
    if name.endswith(("patella", "tibia", "fibula")):
        return side + "tibia"
    if points[:, 1].min() > 1400:
        return "skull"
    return side + ("hand" if points[:, 1].mean() > 500 else "foot")


def load_parts(archive):
    groups = defaultdict(list)
    centers = {}
    for path in sorted(archive.namelist()):
        match = re.search(r"/FJ(\d+)\.obj$", path)
        if not match or not 3152 <= (number := int(match[1])) <= 3395:
            continue
        obj = archive.read(path).decode()
        name = re.search(r"# English name : (.+)", obj)[1].lower()
        points = np.array([s.split()[1:] for s in obj.splitlines() if s.startswith("v ")], float)
        points = points[:, [0, 2, 1]] * [1, 1, -1]
        faces = np.array(
            [
                [int(v.split("/")[0]) - 1 for v in s.split()[1:]]
                for s in obj.splitlines()
                if s.startswith("f ")
            ],
            np.int32,
        )
        # OBJ duplicates positions along normal seams. Weld before simplification
        # so decimation cannot open cracks along those seams.
        points, remap = np.unique(points, axis=0, return_inverse=True)
        faces = remap.reshape(-1)[faces].astype(np.int32)
        group = group_for(number, name, points)
        if number in DISCS:
            centers[number] = (points.min(axis=0) + points.max(axis=0)) / 2
        # Preserve small bones and vertebral processes. Large, smooth surfaces need less detail.
        ratio = 0.18 if group in ("ribs", "skull") or "scapula" in group else 0.52
        if group.endswith(("forearm", "humerus", "tibia", "femur")):
            ratio = 1
        target = max(200, int(len(faces) * ratio))
        if target < len(faces):
            points, faces = fast_simplification.simplify(points, faces, target_count=target)
        cartilage = number in DISCS or "cartilage" in name
        groups[group].append((number, points, faces, cartilage))
    assert sum(map(len, groups.values())) == 238
    # Vertebral body centres from adjacent disc planes. C1 and C2 have no intervening disc.
    planes = [centers[i] for i in DISCS]
    pivots = {level: (a + b) / 2 for level, a, b in zip(LEVELS, planes, planes[1:])}
    pivots.update(S1=np.array([0, 895, 66]), C2=np.array([0, 1454, 75]), C1=np.array([0, 1472, 67]))
    return groups, pivots


def shade(points, faces):
    """Bake local occlusion from neighbouring surfaces for depth on small displays."""
    a, b, c = points[faces].transpose(1, 0, 2)
    normals = np.zeros_like(points)
    cross = np.cross(b - a, c - a)
    for indices in faces.T:
        np.add.at(normals, indices, cross)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    tree = cKDTree(points)
    ao = np.empty(len(points))
    for start in range(0, len(points), 2048):
        chunk = slice(start, start + 2048)
        dist, idx = tree.query(points[chunk], k=96)
        delta = points[idx] - points[chunk, None, :]
        cosine = np.einsum("ijk,ik->ij", delta, normals[chunk]) / (dist + 0.1)
        ao[chunk] = np.maximum(cosine - 0.03, 0).mean(axis=1)
    return np.clip(np.exp(-5 * ao), 0.16, 1)


def build(groups, pivots, *, credit=None):
    binary = bytearray()
    views, accessors, meshes, nodes = [], [], [], []

    def add(array, component, kind, **kwargs):
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": array.nbytes})
        binary.extend(array.tobytes())
        binary.extend(bytes(-len(binary) % 4))
        accessors.append(
            dict(
                bufferView=len(views) - 1,
                componentType=component,
                type=kind,
                count=len(array),
                **kwargs,
            )
        )
        return len(accessors) - 1

    for name, parts in groups.items():
        vertices, triangles, colors = [], [], []
        offset = 0
        for _, points, faces, cartilage in parts:
            vertices.append(points)
            triangles.append(faces + offset)
            colors.append(
                np.tile([100, 135, 162] if cartilage else [255, 255, 255], (len(points), 1))
            )
            offset += len(points)
        assert offset < 65536
        p = np.vstack(vertices).astype("<f4")
        f = np.vstack(triangles).astype("<u2")
        rgb = np.vstack(colors) * shade(p, f)[:, None]
        rgba = np.column_stack((rgb, np.full(len(p), 255)))
        attributes = {
            "POSITION": add(p, 5126, "VEC3", min=p.min(0).tolist(), max=p.max(0).tolist()),
            "COLOR_0": add(rgba.astype("uint8"), 5121, "VEC4", normalized=True),
        }
        primitive = {"attributes": attributes, "indices": add(f.flatten(), 5123, "SCALAR")}
        extras = {"parts": [part[0] for part in parts]}
        if name in pivots:
            extras["pivot"] = pivots[name].round(2).tolist()
        nodes.append({"name": name, "mesh": len(meshes), "extras": extras, "scale": [0.001] * 3})
        meshes.append({"primitives": [primitive]})
    asset = {
        "version": "2.0",
        "copyright": credit or "BodyParts3D, (c) The Database Center for Life Science "
        "licensed under CC Attribution-Share Alike 2.1 Japan. See anatomy.txt",
    }
    doc = {
        "asset": asset,
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON")
        + header
        + struct.pack("<I4s", len(binary), b"BIN\0")
        + binary
    )


if __name__ == "__main__":
    with ZipFile(sys.argv[1]) as source:
        model = build(*load_parts(source))
    Path("web/public/models/anatomy.glb").write_bytes(model)
