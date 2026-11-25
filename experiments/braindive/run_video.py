#!/usr/bin/env python
"""BrainDiVE adapted to text-to-video: gradient-guided LTX-Video.

At every denoising step the predicted clean video is decoded, scored by the V-JEPA 2 encoder, and
the gradient of the mean ROI response with respect to the latents (through the denoiser, VAE and
encoder) is added to the denoiser's prediction before the scheduler step. The prompt is empty, so
only the brain gradient shapes the content.

    # selected comparison (gradient-based): scale 0.4, both hemispheres
    python experiments/braindive/run_video.py --rois FFA --seeds 200-231
    python experiments/braindive/run_video.py --rois MT  --seeds 300-331
    # guidance sweep (transfer-rate table): right-hemisphere FFA, paired seeds, scale 0 = unguided
    python experiments/braindive/run_video.py --rois FFA --hemi rh --seeds 42-54 --run-name sweep \
        --scales 0 .05 .1 .2 .4 .8 1.6

| setting | value |
|---|---|
| generator | LTX-Video 0.9.8 13B distilled (Diffusers), bf16 |
| geometry | 512 x 512, 41 frames, 12 fps |
| denoising | 30 linspace steps, CFG 1 (the checkpoint is CFG-distilled) |
| guidance | denoiser Jacobian, gradient divided by its std (``rms``), scale 0.4 |
| encoder input | 36 frames, 224 x 224, ImageNet normalization (trilinear resample) |
| VAE decode | timestep 0.05, noise scale 0.025 |

Each stimulus is written as <out>/<run-name>/<scale>/<ROI>/seed_<k>/{best_video.mp4, result.json,
steps_log.json}, the layout of scripts/run_nevo.py. The guidance decode peaks at about 22 GiB.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from guidance import (IMAGENET_MEAN, IMAGENET_STD, DenoiserProbe, load_guidance_encoder,  # noqa: E402
                      roi_selector, scale_label, set_seed, shape_grad, write_result)
from nevo.config import ScorerConfig  # noqa: E402
from nevo.pipeline import parse_seeds  # noqa: E402
from nevo.video import save_video  # noqa: E402

REPO_ID = "Lightricks/LTX-Video-0.9.8-13B-distilled"
# Pinned for reproducibility.
REPO_REVISION = "7c64400e1861cc0d7b98d570a1926d5408ec60cd"
# The distilled checkpoint's own 8-step schedule (--schedule distilled8).
DISTILLED_SIGMAS = [1.0, 0.9937, 0.9875, 0.9812, 0.9750, 0.9094, 0.7250, 0.4219]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rois", nargs="+", default=["FFA"])
    p.add_argument("--hemi", choices=["both", "lh", "rh"], default="both")
    p.add_argument("--seeds", nargs="+", default=["200"], help="integers or ranges like 200-231")
    p.add_argument("--scales", type=float, nargs="+", default=[0.4], help="0 = unguided control")
    p.add_argument("--out", type=Path, default=Path("results/braindive_video"))
    p.add_argument("--run-name", default="comparison")
    p.add_argument("--device", default="cuda")
    p.add_argument("--torch-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    # generator
    p.add_argument("--repo-id", default=REPO_ID)
    p.add_argument("--revision", default=REPO_REVISION, help="checkpoint revision ('none' = latest)")
    p.add_argument("--schedule", choices=["distilled8", "linspace"], default="linspace")
    p.add_argument("--steps", type=int, default=30, help="linspace schedule only")
    p.add_argument("--cfg", type=float, default=1.0)
    p.add_argument("--decode-timestep", type=float, default=0.05)
    p.add_argument("--decode-noise-scale", type=float, default=0.025)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--num-frames", type=int, default=41, help="must be 8k+1")
    p.add_argument("--frame-rate", type=int, default=12)
    p.add_argument("--prompt", default="")
    p.add_argument("--negative-prompt", default="worst quality, inconsistent motion, blurry, jittery, distorted")
    # guidance
    p.add_argument("--grad-mode", choices=["rms", "l2", "none"], default="rms")
    p.add_argument("--grad-clamp", type=float, default=0.0, help="clamp the raw gradient; 0 = off")
    p.add_argument("--every", type=int, default=1, help="guide every n-th step")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=-1)
    p.add_argument("--no-jacobian", dest="jacobian", action="store_false",
                   help="treat the denoiser output as constant (gradient through VAE + encoder only)")
    p.add_argument("--encoder-frames", type=int, default=36)
    p.add_argument("--encoder", default=ScorerConfig.encoder)
    p.add_argument("--encoder-revision", default=ScorerConfig.revision)
    a = p.parse_args(argv)
    a.seeds = parse_seeds(a.seeds)
    if (a.num_frames - 1) % 8:
        p.error(f"--num-frames must be 8k+1, got {a.num_frames}")
    if a.jacobian and a.cfg != 1.0:
        p.error("Jacobian guidance requires --cfg 1.0")
    return a


class BrainGuidance:
    """Brain objective and gradient transform, called by ``BrainGuidedLTXPipeline``."""

    def __init__(self, *, pipe, encoder, voxels, latent_num_frames, latent_height, latent_width,
                 scale, grad_mode="rms", grad_clamp=0.0, every=1, start=0, stop=-1,
                 encoder_frames=36, decode_timestep=0.05, probe=None):
        self.pipe, self.encoder, self.voxels = pipe, encoder, voxels
        self.latent_shape = (latent_num_frames, latent_height, latent_width)
        self.scale, self.grad_mode, self.grad_clamp = float(scale), grad_mode, float(grad_clamp)
        self.every, self.start, self.stop = max(1, int(every)), int(start), int(stop)
        self.encoder_frames, self.decode_timestep = int(encoder_frames), float(decode_timestep)
        self.probe = probe
        self.mean = torch.tensor(IMAGENET_MEAN, device=voxels.device).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=voxels.device).view(1, 1, 3, 1, 1)
        self.records: list[dict] = []

    def should_run(self, step: int) -> bool:
        if self.scale == 0 or step < self.start or (self.stop >= 0 and step > self.stop):
            return False
        return step % self.every == 0

    def transform_grads(self, raw, *, step, timestep, sigma, loss, tag="brain"):
        g = raw.float()
        if self.grad_clamp > 0:
            g = g.clamp(-self.grad_clamp, self.grad_clamp)
        out = shape_grad(g, self.scale, self.grad_mode)
        if not torch.isfinite(out).all() or not torch.isfinite(torch.tensor(loss)):
            raise FloatingPointError(f"Non-finite brain guidance at step {step}")
        rec = dict(step=int(step), timestep=timestep, sigma=sigma, loss=loss,
                   raw_grad_norm=float(raw.float().norm()), raw_grad_rms=float(raw.float().std()),
                   latent_move_rms=sigma * float(out.float().std()))
        self.records.append(rec)
        print(f"[{tag}] step={step:3d} sigma={sigma:.4f} loss={loss:+.5f} "
              f"move_rms={rec['latent_move_rms']:.3e}", flush=True)
        return out.to(raw.dtype)

    def decode_latents_for_guidance(self, packed, generator=None):
        p = self.pipe
        lat = p._unpack_latents(packed, *self.latent_shape, p.transformer_spatial_patch_size,
                                p.transformer_temporal_patch_size)
        lat = p._denormalize_latents(lat, p.vae.latents_mean, p.vae.latents_std, p.vae.config.scaling_factor)
        ts = None
        if p.vae.config.timestep_conditioning:
            ts = torch.full((lat.shape[0],), self.decode_timestep, device=lat.device, dtype=lat.dtype)
        video = p.vae.decode(lat.to(p.vae.dtype), ts, return_dict=False)[0]
        return (video.float() / 2 + 0.5).clamp(0, 1)                      # (B, C, F, H, W)

    def preprocess(self, video_bcfhw):
        """One trilinear resample to (encoder_frames, 224, 224), then ImageNet normalization."""
        v = F.interpolate(video_bcfhw, size=(self.encoder_frames, 224, 224), mode="trilinear",
                          align_corners=False).permute(0, 2, 1, 3, 4)
        return (v - self.mean) / self.std

    def brain_loss(self, video_bcfhw):
        pred = self.encoder(self.preprocess(video_bcfhw))
        return -pred.reshape(pred.shape[0], -1).index_select(1, self.voxels).mean()

    @torch.inference_mode()
    def score(self, video_bcfhw) -> float:
        return float(-self.brain_loss(video_bcfhw))


def main() -> None:
    a = parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dirs = {(roi, seed, s): a.out / a.run_name / scale_label(s, a.grad_mode) / roi / f"seed_{seed}"
            for roi in a.rois for seed in a.seeds for s in a.scales}
    clash = [d for d in dirs.values() if (d / "result.json").exists()]
    if clash:
        raise FileExistsError(f"{len(clash)} stimuli already exist, e.g. {clash[0]}; use a new --run-name")

    encoder = load_guidance_encoder(a.device, a.encoder, a.encoder_revision)
    from ltx_pipeline import BrainGuidedLTXPipeline

    dtype = getattr(torch, a.torch_dtype)
    pipe = BrainGuidedLTXPipeline.from_pretrained(
        a.repo_id, revision=None if str(a.revision).lower() == "none" else a.revision, torch_dtype=dtype).to(a.device)
    probe = None
    if a.jacobian:
        pipe.transformer.enable_gradient_checkpointing()
        probe = DenoiserProbe(pipe.transformer, "hidden_states")
    # No VAE tiling: tiled decoding writes into tensors in place, which breaks the guidance graph.

    lat = ((a.num_frames - 1) // pipe.vae_temporal_compression_ratio + 1,
           a.height // pipe.vae_spatial_compression_ratio, a.width // pipe.vae_spatial_compression_ratio)
    sigmas = DISTILLED_SIGMAS if a.schedule == "distilled8" else None
    n_steps = len(DISTILLED_SIGMAS) if a.schedule == "distilled8" else a.steps

    for roi in a.rois:
        voxels = roi_selector(roi, a.hemi, a.device)
        for seed in a.seeds:
            for scale in a.scales:
                out = dirs[(roi, seed, scale)]
                guidance = BrainGuidance(
                    pipe=pipe, encoder=encoder, voxels=voxels, latent_num_frames=lat[0],
                    latent_height=lat[1], latent_width=lat[2], scale=scale, grad_mode=a.grad_mode,
                    grad_clamp=a.grad_clamp, every=a.every, start=a.start, stop=a.stop,
                    encoder_frames=a.encoder_frames, decode_timestep=a.decode_timestep, probe=probe)
                set_seed(seed)
                generator = torch.Generator(device=a.device).manual_seed(seed)
                video = pipe(prompt=a.prompt, negative_prompt=a.negative_prompt, height=a.height,
                             width=a.width, num_frames=a.num_frames, frame_rate=a.frame_rate,
                             num_inference_steps=n_steps, sigmas=sigmas, guidance_scale=a.cfg,
                             generator=generator, output_type="pt", decode_timestep=a.decode_timestep,
                             decode_noise_scale=a.decode_noise_scale, brain_guidance=guidance).frames[0]
                out.mkdir(parents=True, exist_ok=True)
                save_video(video, out / "best_video.mp4", fps=a.frame_rate)
                score = guidance.score(video.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous().to(a.device))
                record = dict(roi=roi if a.hemi == "both" else f"{roi}_{a.hemi}", seed=seed, method="braindive",
                              modality="video", scale=scale, grad_mode=a.grad_mode, jacobian=a.jacobian,
                              guidance_score=score, n_voxels=int(voxels.numel()), model=a.repo_id, model_revision=a.revision,
                              encoder=a.encoder, encoder_revision=a.encoder_revision,
                              schedule=a.schedule, steps=n_steps, cfg=a.cfg, height=a.height,
                              width=a.width, num_frames=a.num_frames, frame_rate=a.frame_rate,
                              encoder_frames=a.encoder_frames, decode_timestep=a.decode_timestep,
                              decode_noise_scale=a.decode_noise_scale, prompt=a.prompt,
                              n_guided_steps=len(guidance.records))
                write_result(out, record, guidance.records)
                print(f"{roi} seed={seed} scale={scale:g}: guidance score {score:+.4f} -> {out}", flush=True)
                del guidance
                if a.device == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
