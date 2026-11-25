"""Brain-encoder reward: predicted mean response over the target ROI's voxels."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from .config import ScorerConfig
from .video import prepare_batch, to_tchw

DEFAULT_ENCODER = ScorerConfig.encoder
DEFAULT_REVISION = ScorerConfig.revision


def is_invalid_video(video: Any, *, brightness: float = 10 / 255, dark_frame_ratio: float = 0.5,
                     max_brightness: float = 20 / 255, spatial_std: float = 15 / 255) -> bool:
    """True for clips that are non-finite, (mostly) dark, or spatially flat (luma in [0, 1])."""
    v = to_tchw(video).float()
    if not torch.isfinite(v).all():
        return True
    grey = (0.299 * v[:, 0] + 0.587 * v[:, 1] + 0.114 * v[:, 2]).clamp(0, 1) if v.shape[1] >= 3 else v[:, 0]
    means, stds = grey.mean(dim=(1, 2)), grey.std(dim=(1, 2), unbiased=False)
    return bool(means.mean() < brightness or (means < brightness).float().mean() > dark_frame_ratio
                or means.max() < max_brightness or stds.mean() < spatial_std)


class EncoderScorer:
    """Wraps an image/video -> fMRI encoder exposing ``predict_fmri(videos)``.

    ``videos`` is (B, T, C, H, W) in [0, 1]; ``predict_fmri`` returns (B, n_voxels).
    The default encoder is the V-JEPA 2 fsaverage5 encoding model used in the paper, which
    normalizes its input internally. Clips are resampled to ``num_frames`` (default 24, i.e.
    12 fps over 2 s) and resized to ``size`` before being passed to it.
    """

    def __init__(self, encoder: Any = DEFAULT_ENCODER, *, device: str = "cuda",
                 revision: str | None = DEFAULT_REVISION, num_frames: int = 24, size: int = 224,
                 antialias: bool = False, batch_size: int = 16, filter_invalid: bool = False,
                 invalid_score: float = -10.0):
        if isinstance(encoder, str):
            from transformers import AutoModel
            encoder = AutoModel.from_pretrained(encoder, revision=revision, trust_remote_code=True)
        self.encoder = encoder.to(device).eval()
        self.device = device
        self.num_frames, self.size, self.antialias = num_frames, size, antialias
        self.batch_size = batch_size
        self.filter_invalid, self.invalid_score = filter_invalid, invalid_score

    @classmethod
    def from_config(cls, cfg: ScorerConfig, device: str = "cuda") -> "EncoderScorer":
        return cls(cfg.encoder, device=device, revision=cfg.revision, num_frames=cfg.num_frames,
                   size=cfg.size, antialias=cfg.antialias, batch_size=cfg.batch_size,
                   filter_invalid=cfg.filter_invalid, invalid_score=cfg.invalid_score)

    @torch.no_grad()
    def predict(self, videos: Sequence[Any]) -> torch.Tensor:
        """Predicted whole-cortex responses, (B, n_voxels) on CPU."""
        out = []
        for i in range(0, len(videos), self.batch_size):
            batch = prepare_batch(videos[i:i + self.batch_size], num_frames=self.num_frames,
                                  size=self.size, antialias=self.antialias)
            out.append(self.encoder.predict_fmri(batch.to(self.device)).float().cpu())
        return torch.cat(out)

    def score(self, videos: Sequence[Any], voxels: np.ndarray | Sequence[int]) -> list[float]:
        """Mean predicted response over ``voxels`` for each video."""
        idx = torch.as_tensor(np.asarray(voxels), dtype=torch.long)
        scores = self.predict(videos)[:, idx].mean(dim=1).tolist()
        if self.filter_invalid:
            scores = [self.invalid_score if is_invalid_video(v) else s for v, s in zip(videos, scores)]
        return scores
