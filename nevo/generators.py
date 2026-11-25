"""Text-to-image (Diffusers) and image-to-video (native LTX-Video 0.9.8 13B distilled) generators.

Every candidate in a run is generated from the same noise seed, so candidates
differ only in their prompt.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from PIL import Image

DATA_DIR = Path(__file__).parent / "data"

T2I_PRESETS: dict[str, dict[str, Any]] = {
    "stabilityai/sdxl-turbo": dict(num_inference_steps=1, guidance_scale=0.0, height=512, width=512),
    "black-forest-labs/FLUX.2-klein-4B": dict(num_inference_steps=4, guidance_scale=1.0, height=1024, width=1024),
}


def _generator(seed: int, device: str) -> torch.Generator:
    return torch.Generator(device="cuda" if str(device).startswith("cuda") else "cpu").manual_seed(int(seed))


class TextToImage:
    @classmethod
    def from_config(cls, cfg, device: str = "cuda") -> "TextToImage":
        """``cfg``: ``nevo.config.ImageConfig``."""
        return cls(cfg.model, device=device, batch_size=cfg.batch_size, **cfg.call_kwargs())

    def __init__(self, model_id: str = "stabilityai/sdxl-turbo", device: str = "cuda",
                 batch_size: int = 16, **call_kwargs):
        from diffusers import DiffusionPipeline

        dtype = torch.float32 if device == "cpu" else (torch.bfloat16 if "FLUX" in model_id else torch.float16)
        self.pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.model_id, self.device, self.batch_size = model_id, device, batch_size
        self.call_kwargs = {**T2I_PRESETS.get(model_id, {}), **call_kwargs}

    def to(self, device: str) -> "TextToImage":
        self.pipe.to(device)
        self.device = device
        return self

    @torch.no_grad()
    def __call__(self, prompts: list[str], seed: int) -> list[Image.Image]:
        images = []
        for i in range(0, len(prompts), self.batch_size):
            chunk = prompts[i:i + self.batch_size]
            gens = [_generator(seed, self.device) for _ in chunk]
            images += self.pipe(prompt=chunk, generator=gens, **self.call_kwargs).images
        return images


# ── LTX-Video ────────────────────────────────────────────────────────────────

def ltx_config() -> dict:
    return json.loads((DATA_DIR / "ltx_native_config.json").read_text())


@lru_cache(maxsize=1)
def _ltx_source(repo_dir: str | None):
    """Import the native LTX inference code (pinned Hugging Face Space revision)."""
    if repo_dir is None:
        from huggingface_hub import snapshot_download

        cfg = ltx_config()
        repo_dir = snapshot_download(cfg["source_repo"], repo_type="space", revision=cfg["source_revision"],
                                     allow_patterns=["inference.py", "ltx_video/**"])
    root = str(Path(repo_dir).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    spec = importlib.util.spec_from_file_location("_nevo_ltx_inference", Path(root) / "inference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ltx_checkpoint(filename: str, cfg: dict, models_dir: str | None) -> str:
    if models_dir and (Path(models_dir) / filename).is_file():
        return str(Path(models_dir) / filename)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(cfg["model_repo"], filename, revision=cfg["model_revision"])


class LTXImageToVideo:
    """Native multi-scale LTX-Video recipe (7 + 3 distilled steps, latent upsampling, CFG=1).

    ``NEVO_LTX_REPO_DIR`` / ``NEVO_LTX_MODELS_DIR`` may point at an existing local
    copy of the source / checkpoints; otherwise both are downloaded on first use.
    """

    @classmethod
    def from_config(cls, cfg, device: str = "cuda") -> "LTXImageToVideo":
        """``cfg``: ``nevo.config.VideoConfig``."""
        return cls(device, height=cfg.height, width=cfg.width, duration_s=cfg.duration_s, fps=cfg.fps,
                   image_cond_noise_scale=cfg.image_cond_noise_scale, negative_prompt=cfg.negative_prompt)

    def __init__(self, device: str = "cuda", *, height: int = 512, width: int = 512,
                 duration_s: float = 2.0, fps: int = 24, image_cond_noise_scale: float = 0.15,
                 negative_prompt: str = "worst quality, inconsistent motion, blurry, jittery, distorted"):
        self.negative_prompt = negative_prompt
        cfg = self.cfg = ltx_config()
        self.ltx = _ltx_source(os.environ.get("NEVO_LTX_REPO_DIR"))
        models_dir = os.environ.get("NEVO_LTX_MODELS_DIR")
        base = self.ltx.create_ltx_video_pipeline(
            ckpt_path=_ltx_checkpoint(cfg["checkpoint_path"], cfg, models_dir), precision=cfg["precision"],
            text_encoder_model_name_or_path=cfg["text_encoder_model_name_or_path"],
            sampler=cfg["sampler"], device=device, enhance_prompt=False)
        upsampler = self.ltx.create_latent_upsampler(
            _ltx_checkpoint(cfg["spatial_upscaler_model_path"], cfg, models_dir), device)
        self.pipe = self.ltx.LTXMultiScalePipeline(base, latent_upsampler=upsampler)
        self.device, self.height, self.width, self.fps = device, height, width, fps
        self.n_frames = max(1, round(duration_s * fps))              # returned frames (48 for 2 s)
        self.n_generated = math.ceil((self.n_frames - 1) / 8) * 8 + 1  # LTX needs 8k+1 (49)
        self.image_cond_noise_scale = image_cond_noise_scale
        self._cond_image, self._cond = None, None

    def to(self, device: str) -> "LTXImageToVideo":
        self.pipe.video_pipeline.to(device)
        self.pipe.latent_upsampler.to(device)
        self.device = device
        self._cond_image, self._cond = None, None      # cached conditioning lives on the old device
        return self

    def _conditioning(self, image: Image.Image, padding):
        if image is not self._cond_image:
            t = self.ltx.load_image_to_tensor_with_resize_and_crop(image, self.height, self.width)
            t = torch.nn.functional.pad(t, padding)
            self._cond_image, self._cond = image, [self.ltx.ConditioningItem(t.to(self.device), 0, 1.0)]
        return self._cond

    @torch.inference_mode()
    def __call__(self, image: Image.Image, prompt: str, seed: int) -> torch.Tensor:
        """Returns a (T, C, H, W) float video in [0, 1]."""
        cfg = self.cfg
        hp, wp = math.ceil(self.height / 32) * 32, math.ceil(self.width / 32) * 32
        padding = self.ltx.calculate_padding(self.height, self.width, hp, wp)
        torch.manual_seed(seed)  # the LTX decoder also draws from the global RNG
        out = self.pipe(
            prompt=prompt, negative_prompt=self.negative_prompt,
            prompt_attention_mask=None, negative_prompt_attention_mask=None,
            height=hp, width=wp, num_frames=self.n_generated, frame_rate=self.fps,
            generator=_generator(seed, self.device), output_type="pt", callback_on_step_end=None,
            conditioning_items=self._conditioning(image, padding), media_items=None,
            decode_timestep=cfg["decode_timestep"], decode_noise_scale=cfg["decode_noise_scale"],
            image_cond_noise_scale=self.image_cond_noise_scale, is_video=True,
            vae_per_channel_normalize=True, mixed_precision=False, offload_to_cpu=False,
            device=self.device, enhance_prompt=False,
            skip_layer_strategy=self.ltx.SkipLayerStrategy.AttentionValues,
            stochastic_sampling=cfg["stochastic_sampling"], downscale_factor=cfg["downscale_factor"],
            first_pass=cfg["first_pass"], second_pass=cfg["second_pass"],
        ).images
        left, right, top, bottom = padding
        frames = out[0, :, :self.n_frames, top:out.shape[3] - bottom, left:out.shape[4] - right]
        return frames.permute(1, 0, 2, 3).float().clamp(0, 1).cpu().contiguous()

