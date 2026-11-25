"""Held-out video -> fMRI encoders used only to *evaluate* NEvo stimuli.

Two backbones that never guided the search, each with a bagged-PLS readout fit on the
McMahon social-interaction fMRI data (variant ``pls_mcmahon_r16m32_s224f36``):

* ``s3d``          S3D-G pretrained on HowTo100M (Miech et al., 2020)
* ``internvideo2`` InternVideo2-1B stage-2 vision encoder (Wang et al., 2024)

Each encoder is a directory containing ``config.json``, the readout checkpoint
``<variant>.pth`` and the backbone weights. They are read from ``heldout_encoders/`` in the repository root
(where ``fetch_release.py`` installs them); set ``NEVO_HELDOUT_ENCODERS`` or pass ``root=`` to
use another folder that holds ``s3d/`` and ``internvideo2/``.

The returned model exposes the same ``predict_fmri(videos)`` contract as the guiding
V-JEPA 2 encoder, so it plugs into ``nevo.scoring.EncoderScorer`` unchanged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# Weights: the "Held-out encoders v1" release of this repository; install them with
# fetch_release.py (see experiments/README.md).
DEFAULT_HELDOUT_ENCODERS_ROOT = Path(__file__).resolve().parents[2] / "heldout_encoders"
HELDOUT_ENCODERS_ROOT = os.environ.get("NEVO_HELDOUT_ENCODERS", str(DEFAULT_HELDOUT_ENCODERS_ROOT))
DEFAULT_VARIANT = "pls_mcmahon_r16m32_s224f36"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _resample(videos: torch.Tensor, n: int) -> torch.Tensor:
    t = videos.shape[1]
    if t == n:
        return videos
    idx = torch.linspace(0, t - 1, n, device=videos.device).round().long()
    return videos[:, idx]


def _resize(videos: torch.Tensor, size: int, mode: str = "bilinear", antialias: bool = False) -> torch.Tensor:
    b, t, c, h, w = videos.shape
    if (h, w) == (size, size):
        return videos
    out = F.interpolate(videos.reshape(-1, c, h, w), size=(size, size), mode=mode,
                        align_corners=False, antialias=antialias)
    return out.reshape(b, t, c, size, size)


# ── backbones: (B, T, C, H, W) in [0, 1] -> list of pooled (B, C) layer features ─────────────

class S3DBackbone(nn.Module):
    """S3D-G; raw RGB input (HowTo100M weights were trained without normalization)."""

    def __init__(self, checkpoint: str, token_dict: str, image_size: int = 224, num_frames: int = 32):
        super().__init__()
        from third_party.s3dg import S3D

        self.net = S3D(dict_path=token_dict, num_classes=512, gating=True, space_to_depth=True)
        state = torch.load(checkpoint, map_location="cpu")
        state = {k.replace("module.", ""): v for k, v in state.get("state_dict", state).items()}
        self.net.load_state_dict(state, strict=False)
        self.image_size, self.num_frames = image_size, num_frames

    def forward(self, videos: torch.Tensor) -> dict[str, torch.Tensor]:
        x = _resize(_resample(videos.float(), self.num_frames), self.image_size)
        x = x.permute(0, 2, 1, 3, 4)                         # (B, C, T, H, W)
        n, feats = self.net, {}
        if n.space_to_depth:
            x = n._space_to_depth(x)
        x = n.conv1(x)
        if n.space_to_depth:
            x = x[:, :, 1:, 1:, 1:]
        x = n.conv_2c(n.conv_2b(n.maxpool_2a(x)))
        if n.gating:
            x = n.gating(x)
        for name in ["maxpool_3a", "mixed_3b", "mixed_3c", "maxpool_4a", "mixed_4b", "mixed_4c",
                     "mixed_4d", "mixed_4e", "mixed_4f", "maxpool_5a", "mixed_5b", "mixed_5c"]:
            x = getattr(n, name)(x)
            if name.startswith("mixed"):
                feats[name] = x.mean(dim=(2, 3, 4))           # global average -> (B, C)
        return feats


class InternVideo2Backbone(nn.Module):
    """InternVideo2-1B (f4 checkpoint: 4 frames at 224 px), ImageNet normalization."""

    N_FRAMES, N_BLOCKS = 4, 40

    def __init__(self, checkpoint: str, image_size: int = 224):
        super().__init__()
        from third_party.internvideo2.internvideo2 import PretrainInternVideo2

        self.net = PretrainInternVideo2(
            in_chans=3, img_size=224, patch_size=14, embed_dim=1408, depth=self.N_BLOCKS, num_heads=16,
            mlp_ratio=48 / 11, clip_embed_dim=768, attn_pool_num_heads=16, qkv_bias=False,
            drop_path_rate=0.0, init_values=0.1, qk_normalization=True, use_flash_attn=False,
            use_fused_rmsnorm=False, use_fused_mlp=False, fused_mlp_heuristic=1,
            layerscale_no_force_fp32=True, num_frames=self.N_FRAMES, tubelet_size=1,
            sep_pos_embed=False, sep_image_video_pos_embed=True, use_checkpoint=False,
            checkpoint_num=0, clip_teacher_embed_dim=3200, clip_teacher_final_dim=768,
            clip_norm_type="l2", clip_return_layer=6, clip_student_return_interval=1)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = state.get("module", state.get("model", state))
        vis = {k[len("vision_encoder."):]: v for k, v in state.items() if k.startswith("vision_encoder.")}
        missing, _ = self.net.load_state_dict(vis, strict=False)
        missing = [k for k in missing if not any(s in k for s in ("clip_decoder", "final_clip", "clip_projector", "clip_teacher"))]
        if missing:
            raise RuntimeError(f"InternVideo2 checkpoint is missing {len(missing)} parameters, e.g. {missing[:3]}")
        self.image_size = image_size
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1, 1))

    def forward(self, videos: torch.Tensor) -> dict[str, torch.Tensor]:
        x = _resize(_resample(videos.float(), self.N_FRAMES), self.image_size).permute(0, 2, 1, 3, 4)
        x = (x - self.mean) / self.std
        feats, hooks = {}, []

        def tap(i):
            def hook(_m, _inp, out):
                if isinstance(out, tuple):                    # fused add+norm: (x, residual)
                    out = out[0] if out[1] is None else out[0] + out[1]
                feats[f"L{i}"] = out.mean(dim=1)              # tokens -> (B, C)
            return hook

        for i, blk in enumerate(self.net.blocks):
            hooks.append(blk.register_forward_hook(tap(i)))
        try:
            self.net(x, mask=None, use_image=False, x_vis_only=True)
        finally:
            for h in hooks:
                h.remove()
        return feats


# ── bagged-PLS readout ───────────────────────────────────────────────────────────────────────

class BaggedPLSReadout(nn.Module):
    """Ensemble of rank-r PLS maps; each member predicts each vertex group from one layer."""

    KEYS = ("voxel_indices", "x_mean", "x_std", "x_rotations", "y_loadings", "y_std", "y_mean")

    def __init__(self, checkpoint: dict):
        super().__init__()
        if not checkpoint.get("decoder_format", "").startswith("bagged_pls"):
            raise ValueError(f"Unsupported readout {checkpoint.get('decoder_format')!r}")
        self.out_dim = int(checkpoint["out_dim"])
        self.feature_layers = [int(x) for x in checkpoint["feature_layers"]]
        self.members = checkpoint["members"]
        self._device = None

    def forward(self, pooled: list[torch.Tensor]) -> torch.Tensor:
        """``pooled[i]`` holds the features of layer ``feature_layers[i]``."""
        by_layer = dict(zip(self.feature_layers, pooled))
        dev = pooled[0].device
        if self._device != dev:
            self.members = [[{**it, **{k: it[k].to(dev) for k in self.KEYS if k in it}} for it in m]
                            for m in self.members]
            self._device = dev
        out = pooled[0].new_zeros(pooled[0].shape[0], self.out_dim)
        for member in self.members:
            for it in member:
                vox = it["voxel_indices"].long()
                if vox.numel():
                    x = (by_layer[int(it["layer"])] - it["x_mean"]) / it["x_std"]
                    out[:, vox] += (x @ it["x_rotations"] @ it["y_loadings"].T) * it["y_std"] + it["y_mean"]
        return out / len(self.members)


class HeldoutEncoder(nn.Module):
    """backbone -> pooled features of the readout's layers -> bagged PLS -> 20,484 vertices."""

    def __init__(self, backbone: nn.Module, readout: dict):
        super().__init__()
        self.backbone = backbone
        cfg = readout["extractor_config"]
        # layer names may be hook paths such as "taps.mixed_3c" or "taps.L12"
        self.layers = [name.split(".")[-1] for name in cfg["layer_names"]]
        self.decoder = BaggedPLSReadout(readout)
        self.num_frames, self.image_size = int(cfg["num_frames"]), int(cfg["image_size"])

    @torch.no_grad()
    def predict_fmri(self, videos: torch.Tensor) -> torch.Tensor:
        """``videos``: (B, T, C, H, W) in [0, 1] -> (B, 20484) predicted z-scored betas.

        Clips are first brought to the geometry the readout was fit at (frames, size).
        """
        videos = _resize(_resample(videos, self.num_frames), self.image_size, "bicubic", antialias=True).clamp(0, 1)
        feats = self.backbone(videos)
        missing = [n for n in self.layers if n not in feats]
        if missing:
            raise KeyError(f"Readout expects layers {missing} that the backbone does not expose")
        return self.decoder([feats[name] for name in self.layers])


def load_heldout_encoder(name: str, root: str | None = None, variant: str = DEFAULT_VARIANT) -> HeldoutEncoder:
    d = Path(root or HELDOUT_ENCODERS_ROOT) / name
    if not (d / "config.json").exists():
        raise FileNotFoundError(f"No held-out encoder at {d}. Set NEVO_HELDOUT_ENCODERS or pass root=.")
    cfg = json.loads((d / "config.json").read_text())
    spec = cfg["backbone"]
    readout = torch.load(d / cfg["variants"][variant]["checkpoint_filename"], map_location="cpu", weights_only=False)
    if spec["name"] == "s3d":
        backbone = S3DBackbone(str(d / spec["checkpoint_filename"]), str(d / spec["dict_filename"]),
                               int(spec.get("image_size", 224)), int(spec.get("num_frames", 32)))
    elif spec["name"] == "internvideo2":
        backbone = InternVideo2Backbone(str(d / spec["checkpoint_filename"]), int(spec.get("image_size", 224)))
    else:
        raise ValueError(f"Unknown backbone {spec['name']!r}")
    return HeldoutEncoder(backbone.eval(), readout).eval()
