#!/usr/bin/env python
"""BrainDiVE for images: gradient-guided Stable Diffusion 1.5 or FLUX.2-klein.

The image is scored as a static clip (36 repeated frames). The brain gradient passes through the
denoiser and is added to its prediction before every scheduler step. The prompt is empty.

    # selected comparison (gradient-based): SD 1.5, scale 0.2
    python experiments/braindive/run_image.py --rois FFA MT --seeds 400-431
    # generator sweeps for the transfer-rate table: right-hemisphere FFA, scale 0 = unguided
    python experiments/braindive/run_image.py --rois FFA --hemi rh --seeds 42-46 --run-name sweep \
        --scales 0 .05 .1 .2 .4 .8
    python experiments/braindive/run_image.py --generator flux --rois FFA --hemi rh --seeds 42-46 \
        --run-name sweep --scales 0 .05 .1 .2 .4 .8

| setting | SD 1.5 (default) | FLUX.2-klein-4B |
|---|---|---|
| checkpoint | runwayml/stable-diffusion-v1-5 @ 451f4fe, fp16 | black-forest-labs/FLUX.2-klein-4B, bf16 |
| sampler | 30 steps, DPM-Solver multistep, CFG 0 | 28 steps, CFG 1 |
| size | 512 x 512 | 512 x 512 |
| guidance | denoiser Jacobian, ``rms`` normalization, scale 0.2 | same |

Each stimulus is written as <out>/<run-name>/<generator>/<scale>/<ROI>/seed_<k>/{best_image.png,
result.json, steps_log.json}.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from guidance import (IMAGENET_MEAN, IMAGENET_STD, DenoiserProbe, load_guidance_encoder,  # noqa: E402
                      roi_selector, scale_label, set_seed, shape_grad, write_result)
from nevo.config import ScorerConfig  # noqa: E402
from nevo.pipeline import parse_seeds  # noqa: E402

GENERATORS = {
    "sd": dict(repo="runwayml/stable-diffusion-v1-5", revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
               steps=30, dtype=torch.float16, cfg=0.0),
    "flux": dict(repo="black-forest-labs/FLUX.2-klein-4B", revision="e7b7dc27f91deacad38e78976d1f2b499d76a294", steps=28,
                 dtype=torch.bfloat16, cfg=1.0),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rois", nargs="+", default=["FFA"])
    p.add_argument("--hemi", choices=["both", "lh", "rh"], default="both")
    p.add_argument("--seeds", nargs="+", default=["400"], help="integers or ranges like 400-431")
    p.add_argument("--scales", type=float, nargs="+", default=[0.2], help="0 = unguided control")
    p.add_argument("--generator", choices=list(GENERATORS), default="sd")
    p.add_argument("--repo-id", help="override the checkpoint (e.g. a local snapshot)")
    p.add_argument("--revision")
    p.add_argument("--steps", type=int)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--prompt", default="")
    p.add_argument("--grad-mode", choices=["rms", "l2", "none"], default="rms")
    p.add_argument("--encoder-frames", type=int, default=36)
    p.add_argument("--encoder", default=ScorerConfig.encoder)
    p.add_argument("--encoder-revision", default=ScorerConfig.revision)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=Path("results/braindive_image"))
    p.add_argument("--run-name", default="comparison")
    a = p.parse_args(argv)
    g = GENERATORS[a.generator]
    a.seeds = parse_seeds(a.seeds)
    a.repo_id = a.repo_id or g["repo"]
    a.revision = a.revision if a.revision is not None else (g["revision"] if a.repo_id == g["repo"] else None)
    a.steps = a.steps or g["steps"]
    if a.size % 8 or any(s < 0 for s in a.scales):
        p.error("--size must be a multiple of 8 and scales nonnegative")
    return a


class ImageObjective:
    """Image -> 224 px -> ``encoder_frames`` repeated frames -> ImageNet norm -> ROI mean."""

    def __init__(self, encoder, voxels, encoder_frames=36):
        self.encoder, self.voxels, self.encoder_frames = encoder, voxels, encoder_frames
        self.mean = torch.tensor(IMAGENET_MEAN, device=voxels.device).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=voxels.device).view(1, 1, 3, 1, 1)

    def loss(self, image01):                                    # (B, 3, H, W) in [0, 1]
        x = F.interpolate(image01, size=(224, 224), mode="bilinear", align_corners=False)
        x = x.unsqueeze(1).expand(-1, self.encoder_frames, -1, -1, -1)
        pred = self.encoder((x - self.mean) / self.std)
        return -pred.reshape(pred.shape[0], -1).index_select(1, self.voxels).mean()

    @torch.inference_mode()
    def score(self, image01) -> float:
        return float(-self.loss(image01))


class PreStepGuidance:
    """Wraps ``scheduler.step`` and adds the brain-gradient correction to the model output."""

    def __init__(self, pipe, objective, decode, kind, scale, mode, probe):
        self.pipe, self.objective, self.decode = pipe, objective, decode
        self.kind, self.scale, self.mode, self.probe = kind, scale, mode, probe
        self.log, self.step_i = [], 0
        self._orig = pipe.scheduler.step

        def step(model_output, timestep, sample, **kwargs):
            if self.scale != 0:
                model_output = model_output + self._delta(model_output, timestep, sample)
            self.step_i += 1
            return self._orig(model_output, timestep, sample, **kwargs)
        pipe.scheduler.step = step

    @torch.enable_grad()
    def _delta(self, model_output, timestep, sample):
        z = sample.detach().clone().requires_grad_(True)
        if self.kind == "flux":                                  # flow matching: x0 = z - sigma * v
            sch = self.pipe.scheduler
            i = min(self.step_i, len(sch.sigmas) - 1)
            sigma = max(float(sch.sigmas[i]), 1e-6)
            dt = float(sch.sigmas[min(i + 1, len(sch.sigmas) - 1)]) - sigma
            v = self.probe.run(z.to(self.pipe.transformer.dtype))[:, :z.shape[1]].float()
            x0 = z - sigma * v
        else:                                                    # epsilon prediction
            alpha = self.pipe.scheduler.alphas_cumprod.to(z.device)[int(timestep)]
            eps = self.probe.run(z.to(self.pipe.unet.dtype)).float()
            x0 = (z - (1 - alpha).sqrt() * eps) / alpha.sqrt()
            sigma = float(((1 - alpha) / alpha).sqrt())
        loss = self.objective.loss(self.decode(x0))
        raw = -torch.autograd.grad(loss, z)[0]
        g = shape_grad(raw, self.scale, self.mode)
        if not torch.isfinite(loss) or not torch.isfinite(g).all():
            raise FloatingPointError(f"Non-finite brain guidance at step {self.step_i}")
        self.log.append({"step": self.step_i, "sigma": sigma, "loss": float(loss.detach()),
                         "raw_grad_rms": float(raw.float().std())})
        if self.kind == "flux":
            return torch.zeros_like(model_output) if abs(dt) < 1e-6 else \
                ((sigma / dt) * g).detach().to(model_output.dtype)
        return (-((1 - alpha).sqrt()) * g).detach().to(model_output.dtype)

    def restore(self):
        self.pipe.scheduler.step = self._orig


def load_pipeline(a):
    from diffusers import DPMSolverMultistepScheduler, Flux2KleinPipeline, StableDiffusionPipeline

    g = GENERATORS[a.generator]
    if a.generator == "flux":
        pipe = Flux2KleinPipeline.from_pretrained(a.repo_id, revision=a.revision, torch_dtype=g["dtype"]).to(a.device)
        pipe.transformer.enable_gradient_checkpointing()
        h = 2 * (a.size // (pipe.vae_scale_factor * 2))
        dummy = torch.zeros(1, pipe.transformer.config.in_channels, h // 2, h // 2, device=a.device, dtype=g["dtype"])
        ids = pipe._prepare_latent_ids(dummy).to(a.device)

        def decode(lat):
            lat = pipe._unpack_latents_with_ids(lat, ids)
            mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
            std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1)
                             + pipe.vae.config.batch_norm_eps).to(lat.device, lat.dtype)
            img = pipe.vae.decode(pipe._unpatchify_latents(lat * std + mean).to(pipe.vae.dtype), return_dict=False)[0]
            return (img.float() / 2 + .5).clamp(0, 1)
        return pipe, decode, (pipe.transformer, "hidden_states")

    pipe = StableDiffusionPipeline.from_pretrained(a.repo_id, revision=a.revision, torch_dtype=g["dtype"],
                                                   safety_checker=None, requires_safety_checker=False).to(a.device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    if pipe.scheduler.config.prediction_type != "epsilon":
        raise ValueError("The SD guidance equations assume an epsilon-prediction checkpoint")

    def decode(lat):
        img = pipe.vae.decode((lat / pipe.vae.config.scaling_factor).to(pipe.vae.dtype), return_dict=False)[0]
        return (img.float() / 2 + .5).clamp(0, 1)
    return pipe, decode, (pipe.unet, "sample")


def main():
    a = parse_args()
    if str(a.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    root = a.out / a.run_name / a.generator
    dirs = {(roi, seed, s): root / scale_label(s, a.grad_mode) / roi / f"seed_{seed}"
            for roi in a.rois for seed in a.seeds for s in a.scales}
    clash = [d for d in dirs.values() if (d / "result.json").exists()]
    if clash:
        raise FileExistsError(f"{len(clash)} stimuli already exist, e.g. {clash[0]}; use a new --run-name")

    encoder = load_guidance_encoder(a.device, a.encoder, a.encoder_revision)
    pipe, decode, (denoiser, hidden_key) = load_pipeline(a)
    cfg = GENERATORS[a.generator]["cfg"]
    for roi in a.rois:
        voxels = roi_selector(roi, a.hemi, a.device)
        objective = ImageObjective(encoder, voxels, a.encoder_frames)
        for seed in a.seeds:
            for scale in a.scales:
                probe = DenoiserProbe(denoiser, hidden_key)
                guidance = PreStepGuidance(pipe, objective, decode, a.generator, scale, a.grad_mode, probe)
                try:
                    set_seed(seed)
                    gen = torch.Generator(device=a.device).manual_seed(seed)
                    image = pipe(a.prompt, guidance_scale=cfg, num_inference_steps=a.steps,
                                 height=a.size, width=a.size, generator=gen).images[0]
                finally:
                    guidance.restore()
                    probe.restore()
                if len(guidance.log) != (a.steps if scale else 0):
                    raise RuntimeError(f"Expected {a.steps if scale else 0} guided steps, got {len(guidance.log)}")
                out = dirs[(roi, seed, scale)]
                out.mkdir(parents=True, exist_ok=True)
                image.save(out / "best_image.png")
                x = torch.from_numpy(np.asarray(image).copy()).float().div(255).permute(2, 0, 1)[None].to(a.device)
                score = objective.score(x)
                write_result(out, dict(
                    roi=roi if a.hemi == "both" else f"{roi}_{a.hemi}", seed=seed, method="braindive",
                    modality="image", scale=scale, grad_mode=a.grad_mode, guidance_score=score,
                    n_voxels=int(voxels.numel()), generator=a.generator, model=a.repo_id,
                    model_revision=a.revision, steps=a.steps, size=a.size, cfg=cfg, prompt=a.prompt,
                    encoder=a.encoder, encoder_revision=a.encoder_revision, encoder_frames=a.encoder_frames,
                    n_guided_steps=len(guidance.log)), guidance.log)
                print(f"{roi} seed={seed} scale={scale:g}: guidance score {score:+.4f} -> {out}", flush=True)
                if str(a.device).startswith("cuda"):
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
