"""Unified CLI for Posture Perfect composable research workbench."""

from __future__ import annotations

import queue
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from posture_perfect.core.pipeline import PosturePipeline, build_from_config, load_config
from posture_perfect.core.registry import (
    create_estimator,
    create_filter,
    create_solver,
    create_source,
    create_viewer,
    list_plugins,
)

app = typer.Typer(help="Posture Perfect — Composable 3D Anatomical Posture Research Workbench")
console = Console()


@app.command("list-plugins")
def cmd_list_plugins() -> None:
    """List all registered swappable sources, estimators, filters, solvers, and viewers."""
    plugins = list_plugins()
    table = Table(title="Registered Posture Perfect Plugins")
    table.add_column("Stage", style="cyan", no_wrap=True)
    table.add_column("Plugins", style="green")
    for stage, names in plugins.items():
        table.add_row(stage, ", ".join(names))
    console.print(table)


@app.command("probe-camera")
def cmd_probe_camera(max_index: int = 4) -> None:
    """Probe connected V4L2/OpenCV webcam devices and print active capture specs."""
    table = Table(title="Detected Camera Devices")
    table.add_column("Device", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Resolution")
    table.add_column("FPS")

    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            table.add_row(f"/dev/video{idx}", "[dim]unavailable[/dim]", "-", "-")
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ok, frame = cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            fps = cap.get(cv2.CAP_PROP_FPS)
            table.add_row(f"/dev/video{idx}", "[bold green]OK[/bold green]", f"{w}x{h}", f"{fps:.0f}")
        else:
            table.add_row(f"/dev/video{idx}", "[yellow]opened (no frame)[/yellow]", "-", "-")
        cap.release()
    console.print(table)


@app.command("record")
def cmd_record(
    out: Path = typer.Option(Path("recordings/clip.mp4"), help="Output MP4 path"),
    seconds: float = typer.Option(6.0, help="Recording duration in seconds"),
    device: int = typer.Option(0, help="Camera index"),
    width: int = typer.Option(1280, help="Capture width"),
    height: int = typer.Option(720, help="Capture height"),
    fps: int = typer.Option(30, help="Capture FPS"),
    rotate: int = typer.Option(0, help="Rotate video clockwise (0, 90, 180, 270)"),
) -> None:
    """Record a raw webcam clip for reproducible head-to-head estimator benchmarking."""
    out.parent.mkdir(parents=True, exist_ok=True)
    source = create_source(
        "webcam", device=device, width=width, height=height, fps=fps, rotate_deg=rotate
    )
    writer = None
    n_frames = 0
    t0 = time.perf_counter()
    try:
        with source:
            for frame in source.frames():
                if writer is None:
                    h, w = frame.image_bgr.shape[:2]
                    writer = cv2.VideoWriter(
                        str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h)
                    )
                writer.write(frame.image_bgr)
                n_frames += 1
                if time.perf_counter() - t0 >= seconds:
                    break
    finally:
        if writer is not None:
            writer.release()
    console.print(f"[green]Recorded {n_frames} frames ({seconds:.1f}s) -> {out}[/green]")


@app.command("run")
def cmd_run(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config preset"),
    source: Optional[str] = typer.Option(None, help="Override source plugin (webcam|video_file)"),
    video: Optional[Path] = typer.Option(None, help="Video/image path when using video_file"),
    estimator: Optional[str] = typer.Option(None, help="Override estimator plugin"),
    pose_filter: Optional[str] = typer.Option(None, "--filter", help="Override filter plugin"),
    solver: Optional[str] = typer.Option(None, help="Override solver plugin"),
    viewer: Optional[str] = typer.Option(None, help="Override viewer plugin"),
    max_frames: Optional[int] = typer.Option(None, help="Stop automatically after N frames"),
    out_dir: Optional[Path] = typer.Option(None, help="Output directory for headless_dump viewer"),
    rotate: Optional[int] = typer.Option(None, help="Rotate camera clockwise (0, 90, 180, 270)"),
    mirror: Optional[bool] = typer.Option(None, help="Mirror video horizontally"),
    port: int = typer.Option(8765, help="Port for web_live_3d viewer"),
) -> None:
    """Run the composable Posture Perfect pipeline live or on a recorded clip."""
    cfg = load_config(config) if config else {}
    if source:
        cfg.setdefault("source", {})["name"] = source
    if video:
        cfg.setdefault("source", {})["name"] = "video_file"
        cfg["source"]["path"] = str(video)
        # Loop video continuously when viewing interactively in web_live_3d unless max_frames is set
        if max_frames is None and cfg.get("viewer", {}).get("name", "web_live_3d") == "web_live_3d":
            cfg["source"].setdefault("loop", True)
    if max_frames is not None:
        cfg.setdefault("source", {})["max_frames"] = max_frames
    if rotate is not None:
        cfg.setdefault("source", {})["rotate_deg"] = int(rotate) % 360
    if mirror is not None:
        cfg.setdefault("source", {})["mirror"] = mirror
    if estimator:
        cfg["estimator"] = {"name": estimator}
    if pose_filter:
        cfg["filter"] = {"name": pose_filter}
    if solver:
        cfg["solver"] = {"name": solver}
    if viewer:
        cfg["viewer"] = {"name": viewer}
    if out_dir is not None and cfg.get("viewer", {}).get("name") == "headless_dump":
        cfg["viewer"]["out_dir"] = str(out_dir)
    if cfg.get("viewer", {}).get("name", "web_live_3d") == "web_live_3d":
        vcfg = cfg.setdefault("viewer", {"name": "web_live_3d"})
        vcfg.setdefault("name", "web_live_3d")
        vcfg["port"] = port
        vcfg["initial_rotate_deg"] = int(cfg.get("source", {}).get("rotate_deg", 0)) % 360
        vcfg["initial_mirror"] = bool(cfg.get("source", {}).get("mirror", False))
        vcfg["initial_estimator"] = str(cfg.get("estimator", {}).get("name", "mediapipe"))
        vcfg["initial_source"] = (
            f"video:{cfg['source']['path']}"
            if cfg.get("source", {}).get("name") == "video_file"
            else "webcam"
        )

    src, pipeline, vwr = build_from_config(cfg)
    swap_q: queue.Queue[str] = queue.Queue()
    rot_q: queue.Queue[int] = queue.Queue()
    mir_q: queue.Queue[bool] = queue.Queue()
    src_q: queue.Queue[str] = queue.Queue()
    pb_q: queue.Queue[dict] = queue.Queue()
    if hasattr(vwr, "on_swap_estimator"):
        vwr.on_swap_estimator = lambda name: swap_q.put(name)
    if hasattr(vwr, "on_set_rotation"):
        vwr.on_set_rotation = lambda deg: rot_q.put(deg)
    if hasattr(vwr, "on_set_mirror"):
        vwr.on_set_mirror = lambda m: mir_q.put(m)
    if hasattr(vwr, "on_select_source"):
        vwr.on_select_source = lambda sid: src_q.put(sid)
    if hasattr(vwr, "on_playback"):
        vwr.on_playback = lambda cmd: pb_q.put(cmd)

    console.print(
        f"[bold cyan]Running pipeline:[/bold cyan] "
        f"source={cfg.get('source', {}).get('name', 'webcam')} (rot={getattr(src, 'rotate_deg', 0)}°) -> "
        f"estimator={cfg.get('estimator', {}).get('name', 'mediapipe')} -> "
        f"filter={cfg.get('filter', {}).get('name', 'one_euro')} -> "
        f"solver={cfg.get('solver', {}).get('name', 'spine_spline')} -> "
        f"viewer={cfg.get('viewer', {}).get('name', 'web_live_3d')}"
    )

    try:
        while True:
            switched_source = False
            is_video_src = hasattr(src, "total_frames")
            with src:
                for frame in src.frames():
                    t_loop = time.perf_counter()

                    while not swap_q.empty():
                        new_est = swap_q.get_nowait()
                        try:
                            console.print(f"[yellow]Hot-swapping estimator -> {new_est}[/yellow]")
                            pipeline.swap_estimator(new_est)
                        except Exception as exc:
                            console.print(f"[red]Estimator swap failed ({new_est}): {exc}[/red]")

                    while not rot_q.empty():
                        new_deg = rot_q.get_nowait()
                        console.print(f"[yellow]Rotating camera feed -> {new_deg}°[/yellow]")
                        src.set_rotation(new_deg)
                        if hasattr(pipeline.pose_filter, "reset"):
                            pipeline.pose_filter.reset()

                    while not mir_q.empty():
                        new_mir = mir_q.get_nowait()
                        console.print(f"[yellow]Mirror camera feed -> {new_mir}[/yellow]")
                        src.set_mirror(new_mir)
                        if hasattr(pipeline.pose_filter, "reset"):
                            pipeline.pose_filter.reset()

                    while not pb_q.empty():
                        cmd = pb_q.get_nowait()
                        act = cmd.get("action")
                        if is_video_src:
                            if act == "pause":
                                src.set_paused(True)
                            elif act == "play":
                                src.set_paused(False)
                            elif act == "step":
                                src.step(int(cmd.get("delta", 1)))
                            elif act == "seek":
                                src.seek(int(cmd.get("frame_idx", 0)))

                    if not src_q.empty():
                        new_sid = src_q.get_nowait()
                        try:
                            if new_sid == "webcam":
                                console.print("[yellow]Switching source -> Live Webcam[/yellow]")
                                new_src = create_source(
                                    "webcam",
                                    rotate_deg=getattr(vwr, "rotate_deg", 0),
                                    mirror=getattr(vwr, "mirror", False),
                                )
                            elif new_sid.startswith("video:"):
                                vpath = new_sid[len("video:") :]
                                console.print(f"[yellow]Switching source -> {vpath}[/yellow]")
                                new_src = create_source("video_file", path=vpath, loop=True)
                            else:
                                new_src = None
                            if new_src is not None:
                                src = new_src
                                if hasattr(pipeline.pose_filter, "reset"):
                                    pipeline.pose_filter.reset()
                                switched_source = True
                                break
                        except Exception as exc:
                            console.print(f"[red]Source switch failed ({new_sid}): {exc}[/red]")

                    if hasattr(vwr, "playback_info"):
                        vwr.playback_info = (
                            {
                                "is_video": True,
                                "paused": bool(getattr(src, "paused", False)),
                                "frame_idx": int(getattr(src, "current_frame_idx", frame.frame_idx)),
                                "total_frames": int(getattr(src, "total_frames", 1)),
                            }
                            if is_video_src
                            else {"is_video": False}
                        )

                    output = pipeline.process_frame(frame)
                    if not vwr.show(output):
                        return
                    if is_video_src and bool(getattr(src, "loop", False)):
                        rem = 0.04 - (time.perf_counter() - t_loop)
                        if rem > 0.0:
                            time.sleep(rem)
            if not switched_source:
                break
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
    finally:
        pipeline.close()
        vwr.close()


@app.command("benchmark")
def cmd_benchmark(
    video: Path = typer.Argument(..., help="Video or image file to benchmark across estimators"),
    estimators: str = typer.Option("mediapipe,rtmw3d,spinepose", help="Comma-separated estimator names"),
    max_frames: int = typer.Option(90, help="Maximum frames to evaluate per estimator"),
    save_dir: Path = typer.Option(Path("outputs/benchmarks"), help="Directory for side-by-side snapshots"),
) -> None:
    """Head-to-head benchmark comparing multiple estimators on the exact same video frames."""
    est_names = [e.strip() for e in estimators.split(",") if e.strip()]
    table = Table(title=f"Head-to-Head Estimator Benchmark ({video.name})")
    table.add_column("Estimator", style="cyan")
    table.add_column("Detect %", justify="right")
    table.add_column("Mean Est (ms)", justify="right")
    table.add_column("Mean Total (ms)", justify="right")
    table.add_column("Eff. FPS", justify="right", style="green")
    table.add_column("Spine Kpts", justify="right")
    table.add_column("Mean CVA (°)", justify="right")
    table.add_column("Jitter 3D (mm)", justify="right")

    for name in est_names:
        try:
            est = create_estimator(name)
        except Exception as exc:
            table.add_row(name, "[red]ERR[/red]", "-", "-", "-", "-", "-", str(exc)[:32])
            continue

        flt = create_filter("one_euro")
        slv = create_solver("spine_spline")
        pipe = PosturePipeline(estimator=est, pose_filter=flt, solver=slv)
        src = create_source("video_file", path=video, max_frames=max_frames)
        vwr = create_viewer(
            "headless_dump",
            out_dir=str(save_dir / name),
            save_every_n=max(1, max_frames // 3),
            write_video=False,
        )

        est_ms_list, tot_ms_list, cva_list, spine_counts = [], [], [], []
        c7_positions = []
        detected = 0
        total = 0

        try:
            with src:
                for frame in src.frames():
                    out = pipe.process_frame(frame)
                    vwr.show(out)
                    total += 1
                    est_ms_list.append(out.timings_ms["estimate_ms"])
                    tot_ms_list.append(out.timings_ms["total_ms"])
                    if out.raw.detected:
                        detected += 1
                        spine_counts.append(len(out.raw.spine_2d) + len(out.raw.spine_3d))
                    if out.metrics.valid and out.metrics.cva_deg is not None:
                        cva_list.append(out.metrics.cva_deg)
                    if out.skeleton.valid and len(out.skeleton.vertebrae) >= 19:
                        c7_positions.append(out.skeleton.vertebrae[18].position_m.copy())
        finally:
            pipe.close()
            vwr.close()

        mean_est = float(np.mean(est_ms_list)) if est_ms_list else 0.0
        mean_tot = float(np.mean(tot_ms_list)) if tot_ms_list else 0.0
        eff_fps = 1000.0 / max(mean_tot, 0.1)
        det_pct = 100.0 * detected / max(total, 1)
        mean_cva = f"{float(np.mean(cva_list)):.1f}" if cva_list else "-"
        mean_sp = f"{float(np.mean(spine_counts)):.1f}" if spine_counts else "0"
        if len(c7_positions) >= 3:
            diffs = np.diff(np.asarray(c7_positions), axis=0)
            jitter_mm = float(np.mean(np.linalg.norm(diffs, axis=1))) * 1000.0
            jit_str = f"{jitter_mm:.2f}"
        else:
            jit_str = "-"

        table.add_row(
            name,
            f"{det_pct:.0f}%",
            f"{mean_est:.1f}",
            f"{mean_tot:.1f}",
            f"{eff_fps:.1f}",
            mean_sp,
            mean_cva,
            jit_str,
        )

    console.print(table)
    console.print(f"[dim]Annotated snapshots & telemetry saved under: {save_dir}[/dim]")


if __name__ == "__main__":
    app()
