# NEvo: Neural-Guided Evolutionary Video Synthesis

Code for *NEvo: Neural-Guided Evolutionary Video Synthesis for Dynamic Visual Selectivity*
(Tang, Salehi, Zhou, Zamir, Isik, Schrimpf; NeurIPS 2026).
[Paper](https://arxiv.org/abs/2607.02317) · [Project page](https://nevo-project.epfl.ch/)

NEvo searches a structured prompt space for short videos that maximize the response that a
video-to-fMRI encoding model predicts for a target brain region. The search is a genetic
algorithm in two stages:

1. **Image stage.** The algorithm evolves a scene prompt (subject, setting, lighting, …). Each
   prompt is rendered by SDXL-Turbo and scored as a still clip.
2. **Video stage.** The best image becomes the first frame, and the algorithm evolves a separate
   motion prompt (action, interaction, camera, …). LTX-Video animates the image conditioned on
   the motion prompt only, and each video is scored after re-encoding at a fixed format.

The score is the mean predicted response over the ROI's fsaverage5 vertices, as given by the
V-JEPA 2 encoding model [`epfl-neuroai/vjepa2-encoder-basic`](https://huggingface.co/epfl-neuroai/vjepa2-encoder-basic).

## Installation

```bash
git clone https://github.com/sogandstormesalehi/nevo-project.git nevo && cd nevo
conda create -n nevo python=3.11 -y && conda activate nevo
pip install -e .                    # core
pip install -e ".[experiments,test]"  # + extra experiments and tests
```

Model weights download from the Hugging Face Hub on first use. These are the encoder,
SDXL-Turbo, LTX-Video 0.9.8 13B distilled with its spatial upsampler, and the PixArt text
encoder. LTX's native inference code is fetched from a pinned revision of the
`Lightricks/ltx-video-distilled` Space (see `nevo/data/ltx_native_config.json`). To reuse
local copies, set `NEVO_LTX_REPO_DIR` (source) and/or `NEVO_LTX_MODELS_DIR` (`.safetensors`).
Use `HF_HOME` to choose the download cache. A run needs a GPU with at least 48 GB of memory
(measured peak: 41 GiB, in the video stage) and about 40 GB of CPU memory, where the idle
generator waits.

## Usage

```bash
python scripts/run_nevo.py --rois FFA PPA EBA MT V3A pSTS --seeds 0-31 --out-dir results/nevo
```

Each run writes `results/nevo/<ROI>/seed_<k>/`, which contains:

| file | content |
|---|---|
| `best_image.png`, `best_video.mp4` | best stimulus of each stage |
| `result.json` | prompts, scores and configuration |
| `{image,video}_log.json` | every evaluated prompt and its score |
| `{image,video}_history_best.npy` | best score so far after each evaluation |

Finished runs are skipped when the command is re-launched. One seed (one ROI, both stages) takes
about 14 minutes on an A100-80GB, about 80% of it in the video stage, plus about 1 minute of model
loading per process. A seed's result is deterministic: rerunning it reproduces every prompt and score.

**Settings.** Every setting lives in [`configs/default.yaml`](configs/default.yaml): the GA, both
generators, the scorer's input format and the re-encoding before scoring. Pass an edited copy
with `--config`, or change single keys with `--set section.key=value`:

```bash
python scripts/run_nevo.py --rois MT --config my_settings.yaml --set scorer.num_frames=48
```

The resolved settings are saved to `<out-dir>/config.yaml` and in every `result.json`; launching
into a folder that holds different settings is refused. Common keys also have shortcut flags:

| flag | config key | default | meaning |
|---|---|---|---|
| `--image-evals`, `--video-evals` | `search.image_evals`, `search.video_evals` | 400, 200 | evaluation budget per stage |
| `--population-size` | `search.population_size` | 20 | GA population *N* |
| `--elite-frac`, `--crossover-rate`, `--mutation-rate` | `search.*` | 0.3, 0.5, 0.2 | GA rates |
| `--constrained`, `--unconstrained` | `search.constrained` | constrained | search only the prompt categories relevant to the ROI (paper Figs. 3–4), or with `--unconstrained` all categories (the general space, paper Fig. 5) |
| `--t2i-model` | `image.model` | `stabilityai/sdxl-turbo` | any Diffusers text-to-image model |
| `--video-size` | `video.height`, `video.width` | 512 | LTX output resolution |
| `--no-canonicalize` | `canonical.enabled=false` | off | score raw generator output |

**Targets.** ROI tokens are `FFA`, `PPA`, `EBA`, `MT`, `V1`–`V4`, `V3A`, `LOC`, `RSC`, `pSTS`,
`aSTS`. Add `_lh` or `_rh` for one hemisphere. Searchlight patches are `SL-<n>` (58 patches),
or `SL-<n>_lh` (28) and `SL-<n>_rh` (30). Separate tokens with commas to take the union of their
vertices. The masks are on fsaverage5 and are bundled in `nevo/data`.

**From Python:**

```python
from nevo import load_config, run_nevo
from nevo.generators import TextToImage, LTXImageToVideo
from nevo.scoring import EncoderScorer

cfg = load_config("configs/default.yaml", ["search.image_evals=200"])
scorer = EncoderScorer.from_config(cfg.scorer)
t2i, i2v = TextToImage.from_config(cfg.image), LTXImageToVideo.from_config(cfg.video)
summary = run_nevo("MT", seed=0, t2i=t2i, i2v=i2v, scorer=scorer, cfg=cfg, out_dir="results/MT_0")
```

`nevo.search.genetic_search` takes an `Evaluator`, which is any `prompts -> scores` black box
with a budget. Other objectives, such as contrasting two ROIs, therefore only need a different
objective function (see `nevo/pipeline.py`).

## Repository layout

```
configs/default.yaml  all settings
nevo/            the method
  config.py      settings (dataclasses) and YAML / --set loading
  vocab.py       prompt categories (search space) and ROI-specific category subsets
  space.py       PromptSpace: genes <-> prompts
  search.py      Evaluator (budget, cache) and the genetic search
  scoring.py     encoder wrapper: mean predicted response over ROI vertices
  generators.py  text-to-image (Diffusers) and native LTX-Video image-to-video
  video.py       tensor conversion, fixed-format re-encoding, mp4 I/O
  rois.py        ROI / searchlight masks
  pipeline.py    the two-stage search
scripts/run_nevo.py
experiments/     additional analyses (see experiments/README.md)
tests/           CPU tests with stub models
```

## Tests

```bash
pytest
```

The tests use stub generators and a stub encoder, so they run on CPU in seconds and download
nothing.

## Citation

```bibtex
@inproceedings{tang2026nevo,
  title     = {NEvo: Neural-Guided Evolutionary Video Synthesis for Dynamic Visual Selectivity},
  author    = {Tang, Yingtian and Salehi, Sogand and Zhou, Ming and Zamir, Amir and Isik, Leyla and Schrimpf, Martin},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
