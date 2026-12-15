"""Thin FFmpeg / ffprobe helpers. Frames move through pipes; nothing writes frame sequences to disk."""

from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from layered_engine.errors import UserError


def _tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise UserError(f"{name} not found on PATH — install FFmpeg")
    return path


def ffmpeg_version() -> str:
    out = subprocess.run([_tool("ffmpeg"), "-version"], capture_output=True, text=True, check=True).stdout
    return out.splitlines()[0] if out else "unknown"


def probe(path: str | Path) -> dict:
    """Video stream facts: fps (float + exact fraction), width, height, duration, frames, codec."""
    cmd = [_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_packets",
           "-show_entries", "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_read_packets,duration"
           ":format=duration", "-of", "json", str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise UserError(f"ffprobe failed on {path}: {res.stderr.strip()}")
    info = json.loads(res.stdout)
    if not info.get("streams"):
        raise UserError(f"no video stream in {path}")
    st = info["streams"][0]
    rate = st.get("avg_frame_rate") or st.get("r_frame_rate")
    if not rate or rate == "0/0":
        rate = st["r_frame_rate"]
    fps = Fraction(rate)
    duration = float(st.get("duration") or info.get("format", {}).get("duration") or 0.0)
    return {
        "codec": st.get("codec_name"),
        "width": int(st["width"]),
        "height": int(st["height"]),
        "fps": float(fps),
        "fps_fraction": f"{fps.numerator}/{fps.denominator}",
        "duration": duration,
        "frames": int(st.get("nb_read_packets") or 0),
    }


def run_ffmpeg(args: list[str]) -> None:
    res = subprocess.run([_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", *args],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise UserError(f"ffmpeg failed: {res.stderr.strip()[-800:]}")


VIDEO_FORMATS = ("mp4", "webm")


def _codec_args(fmt: str, crf: int | None) -> list[str]:
    if fmt == "mp4":
        return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(18 if crf is None else crf), "-pix_fmt", "yuv420p"]
    if fmt == "webm":      # VP9 on the CPU: realtime deadline keeps a chunk encode to minutes, not hours
        return ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(30 if crf is None else crf), "-deadline", "realtime",
                "-cpu-used", "8", "-row-mt", "1", "-pix_fmt", "yuv420p"]
    raise UserError(f"unknown video format {fmt!r}: choose {' or '.join(VIDEO_FORMATS)}")


class VideoWriter:
    """Pipe BGR uint8 frames into an H.264 MP4 (or a VP9 WebM with fmt="webm")."""

    def __init__(self, path: str | Path, width: int, height: int, fps: str | float, crf: int | None = None,
                 fmt: str = "mp4"):
        self.size = (width, height)
        self.proc = subprocess.Popen(
            [_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", *_codec_args(fmt, crf), str(path)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1::-1] != self.size:
            raise ValueError(f"frame size {frame.shape[1::-1]} != {self.size}")
        self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise UserError(f"ffmpeg encode failed: {err[-800:]}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def iter_frames(path: str | Path, gray: bool = False, start: int = 0, stop: int | None = None) -> Iterator[np.ndarray]:
    """Yield decoded frames (BGR or gray) sequentially from `start` to `stop` (exclusive)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise UserError(f"cannot open {path}")
    try:
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        idx = start
        while stop is None or idx < stop:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if gray else frame
            idx += 1
    finally:
        cap.release()


def extract_frame(path: str | Path, time_s: float) -> np.ndarray:
    """Decode one full-resolution frame at `time_s` (accurate seek) as BGR."""
    res = subprocess.run(
        [_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-ss", f"{max(time_s, 0):.6f}", "-i", str(path),
         "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True)
    if res.returncode != 0 or not res.stdout:
        raise UserError(f"could not extract frame at {time_s:.3f}s from {path}: {res.stderr.decode(errors='replace')[-400:]}")
    return cv2.imdecode(np.frombuffer(res.stdout, np.uint8), cv2.IMREAD_COLOR)


def thumbnails(path: str | Path, size: tuple[int, int] = (64, 36)) -> np.ndarray:
    """Decode every frame once, downscaled to `size` (w, h): array (N, h, w, 3) uint8.

    Cheap per-frame signal for flash filtering, hold detection and motion curves (~7 KB per frame).
    """
    frames = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in iter_frames(path)]
    if not frames:
        raise UserError(f"no frames decoded from {path}")
    return np.stack(frames)
