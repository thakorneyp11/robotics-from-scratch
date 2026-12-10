"""Frames -> MP4 / GIF, plus the clip helpers that make loops not jump.

A "clip" is a list (or array) of RGB uint8 frames, all the same size. write_mp4 and
write_gif also take an iterator (e.g. a generator) and then stream: frames go to the encoder
one at a time, so a long film never has to sit in RAM (1280x720 RGB is 2.7 MB a frame).
"""

import itertools
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import imageio_ffmpeg
import mediapy
import numpy as np

from . import FFMPEG
from .theme import BG, rgb

Clip = Sequence[np.ndarray] | np.ndarray


def as_array(frames: Clip) -> np.ndarray:
    """(N, H, W, 3) uint8."""
    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"expected (N, H, W, 3) frames, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _even(arr: np.ndarray) -> np.ndarray:
    """H.264 with yuv420p needs even width and height: pad by one BG pixel if not."""
    _, h, w, _ = arr.shape
    ph, pw = h % 2, w % 2
    if not (ph or pw):
        return arr
    out = np.empty((arr.shape[0], h + ph, w + pw, 3), np.uint8)
    out[:] = rgb(BG)
    out[:, :h, :w] = arr
    return out


def _streamed(frames: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
    """Frame by frame: uint8, padded to even size."""
    for f in frames:
        f = np.asarray(f)
        if f.dtype != np.uint8:
            f = np.clip(f, 0, 255).astype(np.uint8)
        yield _even(f[None])[0]


def write_mp4(path: str | Path, frames: Clip | Iterator[np.ndarray], fps: float = 30,
              crf: int = 18) -> Path:  # fmt: skip
    """H.264 / yuv420p MP4 (plays everywhere, including X and GitHub). A list/array is
    encoded as one array; an iterator is streamed (see the module docstring)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(frames, Iterator):
        mediapy.write_video(path, _streamed(frames), fps=fps, codec="h264", crf=crf)
        return path
    arr = _even(as_array(frames))
    mediapy.write_video(path, arr, fps=fps, codec="h264", crf=crf)
    return path


def write_gif(
    path: str | Path,
    frames: Clip,
    fps: float = 30,
    gif_fps: float = 20,
    width: int = 720,
    colors: int = 256,
    dither: str = "bayer:bayer_scale=5",
) -> Path:
    """Palette-optimised looping GIF.

    ``fps`` is the clip's frame rate; ``gif_fps`` and ``width`` are the output's.
    Uses ffmpeg's two-pass palettegen/paletteuse so dark gradients don't band.
    ``colors`` and ``dither`` trade that for size: a busy film (many moving cameras over the
    grid floor) fits a smaller budget with ``colors=64, dither="none"``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(frames, Iterator):
        first, frames = _peek(frames)
        h, w = first.shape[:2]
    else:
        arr = as_array(frames)
        n, h, w, _ = arr.shape
    vf = (
        f"fps={gif_fps},scale={width}:-1:flags=lanczos,split[a][b];"
        f"[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
        f"[b][p]paletteuse=dither={dither}:diff_mode=rectangle"
    )
    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-vf", vf, "-loop", "0",
        str(path),
    ]  # fmt: skip
    if not isinstance(frames, Iterator):
        subprocess.run(cmd, input=arr.tobytes(), check=True)
        return path
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for f in frames:
            proc.stdin.write(np.ascontiguousarray(f, np.uint8).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    return path


def _peek(frames: Iterator[np.ndarray]) -> tuple[np.ndarray, Iterator[np.ndarray]]:
    first = next(frames)
    return first, itertools.chain([first], frames)


def write_png(path: str | Path, frame: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mediapy.write_image(path, frame)
    return path


def read_video(path: str | Path) -> np.ndarray:
    """(N, H, W, 3) uint8. Uses imageio-ffmpeg: mediapy's reader passes ``-vsync``,
    which ffmpeg 8+ removed."""
    gen = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    meta = next(gen)
    w, h = meta["size"]
    return np.stack([np.frombuffer(b, np.uint8).reshape(h, w, 3) for b in gen])


# ---------------------------------------------------------------- clip helpers


def hold(frame: np.ndarray, seconds: float, fps: float = 30) -> list[np.ndarray]:
    """Freeze one frame for ``seconds``."""
    return [frame] * max(1, round(seconds * fps))


def concat(*clips: Clip) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for c in clips:
        out.extend(list(c))
    return out


def blend(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """(1-t)*a + t*b, uint8."""
    return ((1.0 - t) * a.astype(np.float32) + t * b.astype(np.float32) + 0.5).astype(np.uint8)


def slowmo(frames: Clip, factor: float, interpolate: bool = True) -> list[np.ndarray]:
    """Stretch a clip by ``factor`` (2 = half speed).

    With ``interpolate`` the in-between frames are cross-blended, which reads as
    smooth slow motion for fast physics; otherwise frames are repeated.
    For truly clean slow motion, render more frames (higher fps) instead.
    """
    arr = list(frames)
    n = len(arr)
    if n == 0 or factor <= 0:
        raise ValueError("need a non-empty clip and factor > 0")
    m = max(1, round(n * factor))
    out = []
    for j in range(m):
        t = j * (n - 1) / max(1, m - 1)
        i0 = int(np.floor(t))
        i1 = min(i0 + 1, n - 1)
        frac = t - i0
        if not interpolate:
            out.append(arr[round(t)])
        elif frac < 1e-6 or i0 == i1:
            out.append(arr[i0])
        else:
            out.append(blend(arr[i0], arr[i1], frac))
    return out


def loop_crossfade(frames: Clip, n: int) -> list[np.ndarray]:
    """Make a seamless loop: the last ``n`` frames dissolve into the first ``n``.

    Output length is ``len(frames) - n``; the last output frame flows into the first.
    """
    arr = list(frames)
    if not 0 < n < len(arr) // 2:
        raise ValueError(f"crossfade length must be in (0, {len(arr) // 2}), got {n}")
    body = arr[n : len(arr) - n]
    # Weight reaches 1 on the last tail frame, which is then exactly arr[n - 1]; the
    # loop restarts at arr[n], so the seam is a single ordinary frame step.
    tail = [blend(arr[len(arr) - n + k], arr[k], (k + 1) / n) for k in range(n)]
    return body + tail


def fade(frames: Clip, n_in: int = 0, n_out: int = 0, color: str = BG) -> list[np.ndarray]:
    """Fade from/to a solid colour (the theme background by default)."""
    arr = list(frames)
    if not arr:
        return arr
    solid = np.empty_like(arr[0])
    solid[:] = rgb(color)
    for k in range(min(n_in, len(arr))):
        arr[k] = blend(solid, arr[k], (k + 1) / (n_in + 1))
    for k in range(min(n_out, len(arr))):
        idx = len(arr) - 1 - k
        arr[idx] = blend(solid, arr[idx], (k + 1) / (n_out + 1))
    return arr


def subsample(frames: Clip, every: int) -> list[np.ndarray]:
    return list(frames)[::every]
