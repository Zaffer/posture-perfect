from __future__ import annotations

import asyncio
import json
import socket
import urllib.request

import numpy as np
import websockets

from posture_perfect.core.types import CameraIntrinsics, Frame, PipelineOutput, RawEstimate
from posture_perfect.metrics.clinical_posture import compute_posture_metrics
from posture_perfect.solvers.spine_spline_solver import SpineSplineSolver
from posture_perfect.viewers.web_live_3d import WebLive3DViewer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_web_live_3d_http_and_websocket_stream(tmp_path) -> None:
    port = _free_port()
    viewer = WebLive3DViewer(
        host="127.0.0.1", port=port, recordings_dir=str(tmp_path), start_server=True
    )
    try:
        intr = CameraIntrinsics.from_fov(640, 480)
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        frame = Frame(image_bgr=img, timestamp_s=0.0, frame_idx=1, intrinsics=intr)
        est = RawEstimate(
            estimator_name="synthetic",
            detected=True,
            joints_3d={
                "left_shoulder": np.array([0.2, -0.2, 1.8]),
                "right_shoulder": np.array([-0.2, -0.2, 1.8]),
                "left_ear": np.array([0.08, -0.4, 1.8]),
                "right_ear": np.array([-0.08, -0.4, 1.8]),
                "nose": np.array([0.0, -0.39, 1.7]),
            },
            joints_2d={
                "left_shoulder": np.array([400.0, 300.0]),
                "right_shoulder": np.array([240.0, 300.0]),
                "nose": np.array([320.0, 200.0]),
            },
            confidences={"left_shoulder": 0.9, "right_shoulder": 0.9, "nose": 0.9},
            is_camera_space=True,
        )
        skel = SpineSplineSolver().solve(est, intr)
        metrics = compute_posture_metrics(skel)
        out = PipelineOutput(
            frame=frame,
            raw=est,
            filtered=est,
            skeleton=skel,
            metrics=metrics,
            timings_ms={"total_ms": 16.0},
        )
        assert viewer.show(out)

        async def verify() -> None:
            # Wait for uvicorn server startup, then verify HTTP & WebSocket handshake
            for _ in range(30):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1.0) as resp:
                        assert resp.status == 200
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/favicon.ico", timeout=1.0) as resp:
                        assert resp.status == 204
                    async with websockets.connect(
                        f"ws://127.0.0.1:{port}/ws", origin=f"http://127.0.0.1:{port}"
                    ) as ws:
                        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                        assert msg["frame_idx"] == 1
                        assert msg["estimator"] == "synthetic"
                        assert len(msg["jpeg_b64"]) > 100
                        assert msg["skeleton"]["valid"] is True
                        assert len(msg["skeleton"]["vertebrae"]) == 25

                    # Test starting and stopping live clean MP4 recording via API
                    req_start = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/record/toggle", method="POST"
                    )
                    with urllib.request.urlopen(req_start, timeout=1.0) as resp:
                        r1 = json.loads(resp.read().decode())
                        assert r1["recording"] is True
                    for _ in range(5):
                        viewer.show(out)
                    req_stop = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/record/toggle", method="POST"
                    )
                    with urllib.request.urlopen(req_stop, timeout=1.0) as resp:
                        r2 = json.loads(resp.read().decode())
                        assert r2["recording"] is False
                        assert r2["frames"] == 5
                        saved = tmp_path / r2["last_saved_path"].split("/")[-1]
                        assert saved.exists() and saved.stat().st_size > 0
                    return
                except Exception:
                    await asyncio.sleep(0.1)
            raise AssertionError("Failed to connect to live WebLive3DViewer WebSocket")

        asyncio.run(verify())
    finally:
        viewer.close()
