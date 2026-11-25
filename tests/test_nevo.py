"""CPU tests with stub generators and encoder; no model weights are downloaded."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from nevo import Config, Evaluator, PromptSpace, available_rois, genetic_search, load_config, roi_indices, run_nevo  # noqa: E402
from nevo.pipeline import parse_seeds, set_seed  # noqa: E402
from nevo.rois import N_VOXELS, roi_mask, searchlight_counts  # noqa: E402
from nevo.scoring import EncoderScorer, is_invalid_video  # noqa: E402
from nevo.video import canonicalize, load_video, prepare_batch, save_video  # noqa: E402
from nevo.vocab import IMAGE_VOCAB, MOTION_VOCAB  # noqa: E402


# ── stubs ────────────────────────────────────────────────────────────────────
class StubEncoder(torch.nn.Module):
    """Voxel response = fixed random projection of mean colour and temporal change."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.w = torch.nn.Parameter(torch.randn(4, N_VOXELS, generator=g), requires_grad=False)

    def predict_fmri(self, v):                       # (B, T, C, H, W)
        feats = torch.cat([v.mean(dim=(1, 3, 4)), (v[:, 1:] - v[:, :-1]).abs().mean(dim=(1, 2, 3, 4))[:, None]], 1)
        return feats @ self.w


def prompt_color(prompt: str) -> tuple[int, int, int]:
    rng = random.Random(prompt)
    return rng.randrange(256), rng.randrange(256), rng.randrange(256)


class StubT2I:
    def __call__(self, prompts, seed):
        return [Image.new("RGB", (32, 32), prompt_color(p)) for p in prompts]


class StubI2V:
    fps = 8

    def __init__(self):
        self.prompts = []

    def __call__(self, image, prompt, seed):
        self.prompts.append(prompt)
        base = torch.from_numpy(np.asarray(image, np.float32) / 255).permute(2, 0, 1)
        speed = (sum(map(ord, prompt)) % 7) / 20
        return torch.stack([(base + speed * t).clamp(0, 1) for t in range(16)])


@pytest.fixture
def scorer():
    return EncoderScorer(StubEncoder(), device="cpu", num_frames=8, size=32)


def sum_objective(space):
    return lambda prompts: ([float(sum(len(x) for x in p.split(", "))) for p in prompts], prompts)


# ── ROIs ─────────────────────────────────────────────────────────────────────
def test_rois():
    assert {"FFA", "PPA", "EBA", "MT", "V3", "pSTS"} <= set(available_rois())
    assert roi_mask("FFA").shape == (N_VOXELS,)
    assert len(roi_indices("FFA")) == 52
    lh, rh = roi_mask("FFA_lh"), roi_mask("ffa_RH")
    assert not (lh & rh).any() and ((lh | rh) == roi_mask("FFA")).all()
    assert (roi_mask("FFA,PPA") == (roi_mask("FFA") | roi_mask("PPA"))).all()
    assert searchlight_counts() == {"both": 58, "lh": 28, "rh": 30}
    assert roi_mask("SL-3").any()
    with pytest.raises(KeyError):
        roi_mask("NOPE")
    with pytest.raises(ValueError):
        roi_mask("SL-999")


def test_roi_sizes_match_paper_masks():
    # identical to the masks used for the paper runs
    sizes = {"FFA": 52, "PPA": 89, "EBA": 174, "MT": 122, "V3": 241, "V3A": 83, "pSTS": 334, "aSTS": 175}
    assert {k: len(roi_indices(k)) for k in sizes} == sizes
    assert len(roi_indices("V3A_lh")) == 37 and not (roi_mask("V3A") & roi_mask("V3")).any()


# ── search space ─────────────────────────────────────────────────────────────
def test_space_constraints():
    full = PromptSpace.for_image("FFA", constrained=False)
    ffa = PromptSpace.for_image("FFA", constrained=True)
    assert all(full.active) and sum(ffa.active) < len(ffa)
    assert PromptSpace.for_image("FFA_lh", constrained=True).active == ffa.active
    assert all(PromptSpace.for_image("MT", constrained=True).active)   # no MT entry -> full space
    assert all(PromptSpace.for_image("SL-4", constrained=True).active)
    assert sum(PromptSpace.for_image("FFA").active) < len(ffa)         # constrained space is the default
    assert Config().search.constrained is True
    random.seed(0)
    for _ in range(50):
        g = ffa.random_genes()
        assert all(a or g[i] == ffa.empty[i] for i, a in enumerate(ffa.active))
        assert ", ," not in ffa.decode(g)
    assert len(PromptSpace.for_motion("MT")) == len(MOTION_VOCAB)
    assert len(full) == len(IMAGE_VOCAB)


# ── search ───────────────────────────────────────────────────────────────────
def test_genetic_budget_and_determinism():
    def run(seed):
        set_seed(seed)
        space = PromptSpace.for_image("pSTS")
        ev = Evaluator(space, sum_objective(space), 137)
        return genetic_search(ev)
    a, b = run(1), run(1)
    assert len(a.log) == 137 and len({e["prompt"] for e in a.log}) == 137
    assert a.best_prompt == b.best_prompt and a.history_best == b.history_best
    assert np.all(np.diff(a.history_best) >= 0)
    assert a.best_score == max(e["score"] for e in a.log)
    assert a.history_best[-1] > a.history_best[19]          # improves over the random initial population


def test_genetic_beats_random_on_toy_problem():
    from search_baselines.baselines import ALGORITHMS

    space = PromptSpace.for_image("FFA")
    finals = {k: [] for k in ["genetic", *ALGORITHMS]}
    for seed in range(5):
        for name in finals:
            set_seed(seed)
            ev = Evaluator(space, sum_objective(space), 200)
            res = genetic_search(ev) if name == "genetic" else ALGORITHMS[name](ev)
            assert len(res.log) == 200, name
            finals[name].append(res.best_score)
    assert np.mean(finals["genetic"]) > np.mean(finals["random"])


def test_evaluator_caches_and_respects_budget():
    calls = []
    space = PromptSpace.for_motion()
    ev = Evaluator(space, lambda ps: (calls.extend(ps) or [1.0] * len(ps), ps), 3)
    g = [space.random_genes() for _ in range(5)]
    ev([g[0], g[0], g[1]])
    ev(g)
    assert len(calls) == 3 == ev.n_evals and ev.remaining == 0


# ── video ────────────────────────────────────────────────────────────────────
def test_video_io_and_canonicalize(tmp_path):
    v = torch.rand(10, 3, 30, 40)
    save_video(v, tmp_path / "x.mp4", fps=8)
    back = load_video(tmp_path / "x.mp4")
    assert back.shape == (10, 3, 30, 40) and back.max() <= 1
    c = canonicalize(v, size=64, fps=8, duration_s=2)
    assert c.shape == (16, 3, 64, 64)
    still = canonicalize(Image.new("RGB", (40, 30), (200, 10, 10)), size=64, fps=8, duration_s=2)
    assert still.shape == (16, 3, 64, 64) and (still[0] - still[-1]).abs().max() < 0.02
    assert prepare_batch([v, still], num_frames=5, size=16).shape == (2, 5, 3, 16, 16)


# ── end to end ───────────────────────────────────────────────────────────────
def test_run_nevo_end_to_end(tmp_path, scorer):
    cfg = load_config(overrides=["search.image_evals=40", "search.video_evals=20", "search.population_size=8"])
    i2v = StubI2V()
    out = run_nevo("FFA", 3, t2i=StubT2I(), i2v=i2v, scorer=scorer, cfg=cfg, out_dir=tmp_path)
    for f in ["best_image.png", "best_video.mp4", "result.json", "image_history_best.npy", "video_log.json"]:
        assert (tmp_path / f).exists(), f
    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["image_score"] == out["image_score"] and saved["n_voxels"] == 52
    assert len(json.loads((tmp_path / "image_log.json").read_text())) == 40
    # the video model receives only the motion prompt; the image enters as the first frame
    motion = {PromptSpace.for_motion("FFA").decode(e["genes"]) for e in json.loads((tmp_path / "video_log.json").read_text())}
    assert set(i2v.prompts) == motion and out["video_prompt"] in motion


def test_parse_seeds():
    assert parse_seeds(["0-3", "7"]) == [0, 1, 2, 3, 7]


# ── experiments ──────────────────────────────────────────────────────────────
def test_heldout_s3d_loads_from_artifact_dir(tmp_path):
    sys.path.insert(0, str(ROOT / "experiments" / "heldout_encoders"))
    from encoders import load_heldout_encoder
    from third_party.s3dg import S3D

    d = tmp_path / "s3d"
    d.mkdir()
    np.save(d / "s3d_dict.npy", np.array(["a", "b"]))
    torch.save(S3D(dict_path=str(d / "s3d_dict.npy"), num_classes=512).state_dict(), d / "s3d.pth")
    V, r = N_VOXELS, 2
    item = dict(layer=5, voxel_indices=torch.arange(V), x_mean=torch.zeros(1024), x_std=torch.ones(1024),
                x_rotations=torch.randn(1024, r), y_loadings=torch.randn(V, r), y_std=torch.ones(V), y_mean=torch.zeros(V))
    torch.save(dict(decoder_format="bagged_pls_factorized", out_dim=V, feature_layers=[2, 5], members=[[item]],
                    extractor_config=dict(layer_names=["taps.mixed_3c", "taps.mixed_5c"], num_frames=8, image_size=64)),
               d / "readout.pth")
    (d / "config.json").write_text(json.dumps({
        "backbone": {"name": "s3d", "checkpoint_filename": "s3d.pth", "dict_filename": "s3d_dict.npy",
                     "image_size": 64, "num_frames": 8},
        "variants": {"v": {"checkpoint_filename": "readout.pth"}}}))
    enc = load_heldout_encoder("s3d", tmp_path, variant="v")
    out = enc.predict_fmri(torch.rand(2, 12, 3, 40, 40))
    assert out.shape == (2, N_VOXELS) and torch.isfinite(out).all()


def test_temporal_controls_and_holm():
    sys.path.insert(0, str(ROOT / "experiments" / "heldout_encoders"))
    from rescoring.temporal_controls import MANIPULATIONS, holm

    v = torch.arange(48.0).view(48, 1, 1, 1).expand(48, 3, 4, 4)
    held = MANIPULATIONS["first frame held"](v)
    assert held.shape == v.shape and (held == 0).all()
    slow = MANIPULATIONS["0.5x playback"](v)[:, 0, 0, 0]
    assert slow[0] == 0 and slow[-1] == 24 and (slow.diff() >= 0).all()
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


# ── config ───────────────────────────────────────────────────────────────────
def test_default_yaml_equals_builtin_defaults():
    assert load_config(ROOT / "configs" / "default.yaml").to_dict() == Config().to_dict()


def test_config_overrides(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("search:\n  image_evals: 10\nscorer:\n  revision: null\n")
    cfg = load_config(f, ["search.elite_frac=0.5", "video.height=256", "canonical.enabled=false",
                          "image.model=black-forest-labs/FLUX.2-klein-4B", "search.image_evals=12"])
    assert cfg.search.image_evals == 12 and cfg.search.elite_frac == 0.5      # --set beats the file
    assert cfg.scorer.revision is None and cfg.video.height == 256 and cfg.canonical.enabled is False
    assert cfg.image.model == "black-forest-labs/FLUX.2-klein-4B"
    assert isinstance(load_config(overrides=["search.elite_frac=1"]).search.elite_frac, float)
    with pytest.raises(KeyError):
        load_config(overrides=["search.nope=1"])
    with pytest.raises(TypeError):
        load_config(overrides=["canonical.enabled=3"])


def test_run_nevo_cli_shortcuts():
    sys.path.insert(0, str(ROOT / "scripts"))
    import argparse
    from run_nevo import add_config_args, config_from_args

    p = argparse.ArgumentParser()
    add_config_args(p)
    cfg = config_from_args(p.parse_args(["--unconstrained", "--video-size", "256", "--image-evals", "7",
                                         "--set", "search.image_evals=9"]))
    assert not cfg.search.constrained and (cfg.video.height, cfg.video.width) == (256, 256)
    assert cfg.search.image_evals == 9
    assert config_from_args(p.parse_args(["--constrained"])).search.constrained
    assert config_from_args(p.parse_args([])).search.constrained
    with pytest.raises(SystemExit):
        p.parse_args(["--constrained", "--unconstrained"])


# ── scoring ──────────────────────────────────────────────────────────────────
def test_invalid_video_filter():
    dark = torch.full((8, 3, 16, 16), 0.01)
    flat = torch.full((8, 3, 16, 16), 0.6)
    ok = torch.rand(8, 3, 16, 16)
    assert is_invalid_video(dark) and is_invalid_video(flat) and not is_invalid_video(ok)
    enc = StubEncoder()
    plain = EncoderScorer(enc, device="cpu", num_frames=4, size=16)
    filt = EncoderScorer(enc, device="cpu", num_frames=4, size=16, filter_invalid=True, invalid_score=-10.0)
    vox = roi_indices("FFA")
    assert plain.score([dark, ok], vox)[0] != -10.0
    s = filt.score([dark, ok], vox)
    assert s[0] == -10.0 and s[1] == plain.score([ok], vox)[0]


def test_zero_score_is_not_treated_as_unscored():
    # an individual scoring exactly 0.0 must rank above negatively scored ones
    space = PromptSpace.for_motion("MT")
    target = None

    def objective(prompts):
        nonlocal target
        target = target or prompts[0]
        return [0.0 if p == target else -1.0 - i for i, p in enumerate(prompts)], prompts

    set_seed(0)
    res = genetic_search(Evaluator(space, objective, 60), population_size=6)
    assert res.best_score == 0.0 and res.best_prompt == target
    # the 0.0 elite survives into later generations: its genes appear among children's parents
    later = [e for e in res.log[6:]]
    assert any(sum(a == b for a, b in zip(e["genes"], res.best_genes)) >= len(space) - 3 for e in later)


# ── BrainDiVE baseline ───────────────────────────────────────────────────────
def _braindive():
    sys.path.insert(0, str(ROOT / "experiments" / "braindive"))
    import guidance
    import run_image
    return guidance, run_image


def test_braindive_grad_normalization():
    guidance, _ = _braindive()
    raw = torch.randn(2, 4, 8, 8) * 1e-5
    g = guidance.shape_grad(raw, 0.4, "rms")
    assert g.float().std().item() == pytest.approx(0.4, rel=1e-4)                 # scale = per-element std
    assert guidance.shape_grad(raw, 2.0, "l2").float().norm().item() == pytest.approx(2.0, rel=1e-4)
    assert torch.equal(guidance.shape_grad(raw, 1.0, "none"), raw)
    with pytest.raises(ValueError):
        guidance.shape_grad(raw, 1.0, "bogus")
    assert guidance.scale_label(0, "rms") == "unguided" and guidance.scale_label(0.4, "rms") == "rms0.4"


def test_braindive_image_objective_has_input_gradient():
    _, run_image = _braindive()
    enc = StubEncoder()
    voxels = torch.as_tensor(roi_indices("FFA"))
    obj = run_image.ImageObjective(lambda v: enc.predict_fmri(v), voxels, encoder_frames=4)
    img = torch.rand(1, 3, 32, 32, requires_grad=True)
    obj.loss(img).backward()
    assert img.grad is not None and img.grad.abs().sum() > 0


def test_braindive_transfer_analysis(tmp_path, capsys):
    sys.path.insert(0, str(ROOT / "experiments" / "braindive"))
    import transfer

    def write(name, gain):
        stim = [{"roi": "FFA_rh", "seed": s, "scale": sc, "score": 0.1 * s + gain * sc}
                for s in range(4) for sc in (0, 0.2, 0.4)]
        (tmp_path / f"{name}.json").write_text(json.dumps({"encoder": name, "stimuli": stim}))
        return str(tmp_path / f"{name}.json")

    enc, d = transfer.paired_deltas(write("vjepa2", 1.0))
    assert enc == "vjepa2" and set(d) == {0.2, 0.4} and d[0.4][("FFA_rh", 2)] == pytest.approx(0.4)
    sys.argv = ["transfer.py", write("vjepa2", 1.0), write("s3d", 0.5)]
    transfer.main()
    assert "0.50 [0.50, 0.50]" in capsys.readouterr().out                         # half the gain transfers


def test_score_stimuli_reads_images_as_static_clips(tmp_path):
    sys.path.insert(0, str(ROOT / "experiments" / "heldout_encoders"))
    from score_stimuli import load_stimulus

    Image.new("RGB", (40, 30), (10, 200, 10)).save(tmp_path / "best_image.png")
    clip = canonicalize(load_stimulus(tmp_path), size=32, fps=8, duration_s=1)
    assert clip.shape == (8, 3, 32, 32) and (clip[0] - clip[-1]).abs().max() < 0.02
    with pytest.raises(FileNotFoundError):
        load_stimulus(tmp_path / "missing")
