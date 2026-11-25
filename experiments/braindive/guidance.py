"""Shared pieces of the BrainDiVE baseline.

BrainDiVE (Luo et al., 2023) steers a diffusion model with the gradient of the brain encoder's
ROI response. Here the guiding encoder is the same V-JEPA 2 model that guides NEvo, loaded from
the Hub at the pinned revision, with gradients flowing to its input. The
caller resamples clips to 36 frames at 224 px and applies ImageNet normalization once, so the
encoder's own normalization is switched off.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nevo.config import ScorerConfig  # noqa: E402
from nevo.pipeline import set_seed  # noqa: E402,F401  (re-exported for the runners)
from nevo.rois import roi_indices  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_guidance_encoder(device: str, model_id: str = ScorerConfig.encoder,
                          revision: str | None = ScorerConfig.revision) -> torch.nn.Module:
    """V-JEPA 2 encoder with frozen weights; returns ``f(videos) -> (B, 20484)``.

    ``videos`` is (B, T, 3, 224, 224), already ImageNet-normalized.
    """
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_id, revision=revision, trust_remote_code=True).to(device).eval()
    model.requires_grad_(False)
    return lambda videos: model(videos, normalize=False)


def roi_selector(roi: str, hemi: str, device: str) -> torch.Tensor:
    """Vertex indices of ``roi`` (``hemi`` = both / lh / rh), from nevo's bundled masks."""
    return torch.as_tensor(roi_indices(roi if hemi == "both" else f"{roi}_{hemi}"), device=device)


def shape_grad(raw: torch.Tensor, scale: float, mode: str) -> torch.Tensor:
    """Normalize the raw brain gradient, then scale it.

    ``rms`` divides by the sample standard deviation, so ``scale`` is a per-element latent step in
    units of latent std, independent of resolution and frame count. ``l2`` divides by the norm;
    ``none`` uses the raw gradient.
    """
    g = raw.float()
    if mode == "rms":
        g = g / g.std().clamp_min(1e-12)
    elif mode == "l2":
        g = g / g.norm().clamp_min(1e-12)
    elif mode != "none":
        raise ValueError(f"Unknown gradient mode {mode!r}")
    return (g * scale).to(raw.dtype)


class DenoiserProbe:
    """Records the arguments the pipeline passes to the denoiser, so the guidance can call it
    again on a grad-enabled copy of the latents. The gradient then includes the denoiser's
    Jacobian, as in BrainDiVE's original ``cond_fn``."""

    def __init__(self, module, hidden_key: str):
        self.module, self.hidden_key = module, hidden_key
        self.last, self.extra = {}, ()
        self._orig = module.forward

        def wrapper(*a, **kw):
            hidden, extra = (a[0], a[1:]) if a else (kw[hidden_key], ())
            self.last = {k: v for k, v in kw.items() if k != hidden_key}
            self.extra = extra
            return self._orig(hidden, *extra, **self.last)
        module.forward = wrapper

    def run(self, hidden):
        out = self._orig(hidden, *self.extra, **self.last)
        if isinstance(out, (tuple, list)):
            return out[0]
        return getattr(out, "sample", out)

    def restore(self) -> None:
        self.module.forward = self._orig


def scale_label(scale: float, grad_mode: str) -> str:
    return "unguided" if scale == 0 else f"{grad_mode}{scale:g}"


def write_result(out: Path, record: dict, steps_log: list[dict]) -> None:
    """Write a stimulus in the layout of scripts/run_nevo.py, so the NEvo analysis scripts
    (e.g. heldout_encoders/score_stimuli.py) read BrainDiVE stimuli unchanged."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(record, indent=2))
    (out / "steps_log.json").write_text(json.dumps(steps_log, indent=1))
    if steps_log:
        np.save(out / "brain_losses.npy", np.asarray([r["loss"] for r in steps_log], np.float32))
