"""H.264 writing through ffmpeg."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..utils.logs import log


def find_ffmpeg(configured: str | None = None) -> str:
    if configured:
        if not (shutil.which(configured) or Path(configured).is_file()):
            raise FileNotFoundError(f"rendering.ffmpeg not found: {configured}")
        return configured
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        raise FileNotFoundError("ffmpeg not found; install it (apt-get install ffmpeg)") from None


def encoder_works(ffmpeg: str, encoder: str) -> bool:
    """A real short encode: ffmpeg may list NVENC although the GPU or driver cannot use it."""
    cmd = [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:r=10:d=0.5",
           "-c:v", encoder, "-pix_fmt", "yuv420p", "-f", "null", "-"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def choose_encoder(ffmpeg: str, requested: str) -> str:
    for enc in ["h264_nvenc", "libx264"] if requested == "auto" else [requested]:
        if encoder_works(ffmpeg, enc):
            return enc
        log.warning("video encoder %s is not usable here", enc)
    raise RuntimeError("no usable H.264 encoder found in ffmpeg")


class VideoWriter:
    """Pipes BGR frames to ffmpeg. The file appears under its final name only after a clean finish."""

    def __init__(self, path: Path, width: int, height: int, fps: float, ffmpeg: str, encoder: str,
                 quality: int, preset: str, audio_from: str | None = None):
        self.path, self.tmp = path, path.with_name(path.stem + ".part.mp4")
        path.parent.mkdir(parents=True, exist_ok=True)
        q = ["-rc", "vbr", "-cq", str(quality), "-b:v", "0"] if encoder == "h264_nvenc" else [
            "-crf", str(quality), "-preset", preset]
        cmd = [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", f"{fps:.8f}", "-i", "-"]
        if audio_from:
            cmd += ["-i", audio_from, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac"]
        # H.264 4:2:0 needs even dimensions; odd sizes get one extra row or column.
        cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", encoder, *q, "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(self.tmp)]
        self.err = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.err)
        self.frames = 0

    def _error(self) -> str:
        self.err.seek(0)
        return self.err.read().decode("utf-8", "replace")[-1500:]

    def write(self, frame: np.ndarray) -> None:
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).data)
        except OSError as e:
            self.proc.wait()
            raise RuntimeError(f"ffmpeg stopped while encoding: {self._error()}") from e
        self.frames += 1

    def close(self) -> None:
        self.proc.stdin.close()
        code = self.proc.wait()
        msg = self._error()
        self.err.close()
        if code:
            self.tmp.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg failed ({code}): {msg}")
        os.replace(self.tmp, self.path)

    def abort(self) -> None:
        self.proc.kill()
        self.proc.wait()
        self.err.close()
        self.tmp.unlink(missing_ok=True)
