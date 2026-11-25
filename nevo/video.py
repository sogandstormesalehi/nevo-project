"""Tensor conversion and mp4 I/O. Videos are float tensors (T, C, H, W) in [0, 1]."""
from __future__ import annotations

import io
from typing import Any

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def to_tchw(video: Any) -> torch.Tensor:
    """Convert a PIL image, a list of frames, an array or a tensor to (T, C, H, W) in [0, 1]."""
    if isinstance(video, Image.Image):
        video = [video]
    if isinstance(video, (list, tuple)):
        frames = [torch.from_numpy(np.array(f.convert("RGB") if isinstance(f, Image.Image) else f))
                  for f in video]
        t = torch.stack(frames)
    elif isinstance(video, np.ndarray):
        t = torch.from_numpy(video)
    elif torch.is_tensor(video):
        t = video.detach()
    else:
        raise TypeError(f"Unsupported video type {type(video)!r}")
    if t.ndim == 5 and t.shape[0] == 1:
        t = t[0]
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.ndim != 4:
        raise ValueError(f"Expected a 4-D video, got shape {tuple(t.shape)}")
    if t.shape[-1] == 3 and t.shape[1] != 3:
        t = t.permute(0, 3, 1, 2)
    is_uint8 = t.dtype == torch.uint8
    t = t.float()
    if is_uint8 or t.max() > 1.0:
        t = t / 255.0
    return t.contiguous()


def frame_indices(total: int, n: int) -> list[int]:
    """``n`` evenly spaced, monotonically non-decreasing frame indices into ``range(total)``."""
    if total == n:
        return list(range(total))
    return np.linspace(0, total - 1, n).round().astype(np.int64).tolist()


def prepare_batch(videos: list[Any], *, num_frames: int, size: int, antialias: bool = False) -> torch.Tensor:
    """Stack videos into (B, T, C, H, W): resample to ``num_frames`` and resize to ``size``."""
    out = []
    for v in videos:
        t = to_tchw(v)
        t = t[torch.as_tensor(frame_indices(t.shape[0], num_frames))]
        if tuple(t.shape[-2:]) != (size, size):
            t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False, antialias=antialias)
        out.append(t)
    return torch.stack(out).clamp(0, 1).contiguous()


def canonicalize(video: Any, *, size: int = 256, fps: int = 24, duration_s: float = 2.0,
                 crf: int = 18, preset: str = "medium") -> torch.Tensor:
    """Re-encode a clip at a fixed format (H.264, ``size``², ``fps``, ``crf``) in memory and decode it.

    Every candidate (image or video) is scored after this round-trip, so that differences
    in generator resolution, frame rate or encoding do not enter the score. A PIL image
    becomes a static clip.
    """
    n = max(1, round(fps * duration_s))
    if isinstance(video, Image.Image):
        t = to_tchw(video.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)).expand(n, -1, -1, -1)
    else:
        t = to_tchw(video)
        t = t[torch.as_tensor(frame_indices(t.shape[0], n))]
        if tuple(t.shape[-2:]) != (size, size):
            t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    t = t.clamp(0, 1)
    buf = io.BytesIO()
    save_video(t, buf, fps=fps, crf=crf, preset=preset, container_format="mp4")
    buf.seek(0)
    out = load_video(buf)
    return out[torch.as_tensor(frame_indices(out.shape[0], n))]


def load_video(path) -> torch.Tensor:
    with av.open(path if isinstance(path, io.IOBase) else str(path)) as c:
        frames = [torch.from_numpy(f.to_ndarray(format="rgb24")) for f in c.decode(video=0)]
    return torch.stack(frames).permute(0, 3, 1, 2).float().div(255.0).contiguous()


def save_video(video: torch.Tensor, path, fps: int = 24, crf: int = 10, preset: str = "slow",
               container_format: str | None = None) -> None:
    arr = (to_tchw(video).permute(0, 2, 3, 1).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
    h, w = arr.shape[1] // 2 * 2, arr.shape[2] // 2 * 2
    arr = np.ascontiguousarray(arr[:, :h, :w])
    target = path if isinstance(path, io.IOBase) else str(path)
    with av.open(target, mode="w", format=container_format) as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.options = {"crf": str(crf), "preset": preset}
        for frame in arr:
            c.mux(s.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        c.mux(s.encode(None))
