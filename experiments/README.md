# Additional experiments

Every experiment uses the `nevo` package unchanged. The runners write the same
`result.json` layout, and each analysis script reads one or more of those output folders.

## Commands

```bash
# Held-out encoders: percentile among 1,000 Moments in Time videos
# (install the weights into heldout_encoders/ first, see "Held-out encoders" below)
# Moments in Time (http://moments.csail.mit.edu/, access on request) unpacked to data/Moments_in_Time_Raw
python experiments/heldout_encoders/prepare_mit_reference.py --mit-root data/Moments_in_Time_Raw
for enc in vjepa2 s3d internvideo2; do
  python experiments/heldout_encoders/score_stimuli.py --encoder $enc --runs results/nevo \
      --mit results/mit_reference --out results/heldout/$enc.json
done
python experiments/heldout_encoders/percentile.py results/heldout/*.json

# BrainDiVE (gradient-based) comparison: 32 stimuli per ROI, scored like the NEvo videos
python experiments/braindive/run_video.py --rois FFA --seeds 200-231          # scale 0.4
python experiments/braindive/run_video.py --rois MT  --seeds 300-331
python experiments/braindive/run_image.py --rois FFA MT --seeds 400-431       # SD 1.5, scale 0.2
python experiments/run_image_search.py --rois FFA MT --seeds 0-31 --out-dir results/nevo_image
for enc in s3d internvideo2; do
  python experiments/heldout_encoders/score_stimuli.py --encoder $enc --rois FFA MT \
      --runs results/braindive_video/comparison --mit results/mit_reference --out results/heldout/braindive_video_$enc.json
  python experiments/heldout_encoders/score_stimuli.py --encoder $enc --rois FFA MT \
      --runs results/braindive_image/comparison --mit results/mit_reference --out results/heldout/braindive_image_$enc.json
  python experiments/heldout_encoders/score_stimuli.py --encoder $enc --rois FFA MT \
      --runs results/nevo_image --mit results/mit_reference --out results/heldout/nevo_image_$enc.json
done
python experiments/heldout_encoders/percentile.py results/heldout/*.json

# BrainDiVE guidance-scale sweep and transfer rate (right-hemisphere FFA, paired seeds, scale 0 = unguided)
python experiments/braindive/run_video.py --rois FFA --hemi rh --seeds 42-54 --run-name sweep \
    --scales 0 .05 .1 .2 .4 .8 1.6
for enc in vjepa2 s3d; do
  python experiments/heldout_encoders/score_stimuli.py --encoder $enc --rois FFA_rh \
      --runs results/braindive_video/sweep --out results/braindive_sweep/video_$enc.json
done
python experiments/braindive/transfer.py results/braindive_sweep/video_vjepa2.json results/braindive_sweep/video_s3d.json
# image sweeps: run_image.py [--generator flux] --rois FFA --hemi rh --seeds 42-46 --run-name sweep
#   --scales 0 .05 .1 .2 .4 .8, then score results/braindive_image/sweep/{sd,flux} the same way

# Search-algorithm comparison (image stage)
for algo in genetic random greedy hill_climbing; do
  python experiments/run_image_search.py --algorithm $algo --rois FFA PPA EBA MT V3 pSTS --seeds 0-20
done
python experiments/search_baselines/analyze.py results/image_search

# Constrained vs. unconstrained
python scripts/run_nevo.py --rois FFA EBA pSTS MT --seeds 0-24 --out-dir results/constrained
python scripts/run_nevo.py --rois FFA EBA pSTS MT --seeds 0-24 --out-dir results/unconstrained --unconstrained
python experiments/search_space/compare_spaces.py results/constrained results/unconstrained

# Generator swap and alternative space (image stage, 32 seeds per ROI)
python experiments/run_image_search.py --rois PPA FFA V3 EBA --seeds 0-31 --unconstrained
python experiments/run_image_search.py --rois PPA FFA V3 EBA --seeds 0-31 --unconstrained \
    --t2i-model black-forest-labs/FLUX.2-klein-4B
python experiments/run_image_search.py --rois PPA FFA V3 EBA --seeds 0-31 --unconstrained --vocab alt
python experiments/search_space/cross_condition_classifier.py \
    results/image_search/genetic__paper-unconstrained__sdxl-turbo__400evals \
    results/image_search/genetic__paper-unconstrained__flux.2-klein-4b__400evals

# Temporal manipulations, re-scored with a held-out encoder
python experiments/rescoring/temporal_controls.py results/nevo --rois MT FFA --encoder s3d

# Low-level edits (needs FFA and PPA runs)
python experiments/rescoring/lowlevel_edits.py results/nevo --target FFA --control PPA

# ROI response profiles across resolutions or generators
python scripts/run_nevo.py --rois pSTS PPA FFA V3 --seeds 0 1 --out-dir results/ltx256 --video-size 256
python experiments/rescoring/roi_profiles.py ltx512=results/nevo ltx256=results/ltx256
```

## Statistics

| Analysis | Method |
|---|---|
| Search-algorithm comparison | Pairs runs by ROI and seed. Reports a percentile-bootstrap CI over pairs and a Wilcoxon signed-rank p, Holm-corrected over the baselines (with `--per-roi`, over baselines × ROIs). "Budget" is the fraction of the GA's evaluations needed to reach the baseline's final best score. |
| Constrained vs. unconstrained | Mean final video score per space. Reports a bootstrap CI of the relative change (conditions resampled independently) and a Welch t-test p. |
| Held-out percentile | Percentile rank of the median NEvo score among the MiT clips. 95% CI from 10,000 bootstrap resamples, with NEvo seeds and MiT clips resampled independently. |
| Temporal controls | Percent change of the ROI response relative to the unmodified video. Paired t-tests, Holm-corrected over manipulations and ROIs. Spearman correlation between relative optical flow (Farneback) and relative response. |
| Classifier | Logistic regression on CLIP ViT-L/14 image embeddings. Trained on one condition and tested on the other. Chance is 1 / number of ROIs. |
| Transfer rate | Per guidance scale: mean over seeds of (score − score of the unguided stimulus with the same seed), for the held-out encoder divided by the same for V-JEPA 2. Percentile-bootstrap CI over seeds. |

## Held-out encoders

`heldout_encoders/encoders.py` loads S3D-G (HowTo100M) and InternVideo2-1B (stage 2). Each
backbone has a bagged-PLS readout to the fsaverage5 surface (variant `pls_mcmahon_r16m32_s224f36`),
fit on the McMahon et al. (2023) fMRI data. Neither encoder was used during the search. The
weights are read from `heldout_encoders/` at the top of the repository:

```
heldout_encoders/
  manifest.json
  s3d/           config.json  pls_mcmahon_r16m32_s224f36.pth  s3d_howto100m.pth  s3d_dict.npy
  internvideo2/  config.json  pls_mcmahon_r16m32_s224f36.pth  InternVideo2-stage2_1b-224p-f4.pt
```

Set `NEVO_HELDOUT_ENCODERS` (or pass `--encoder-root` / `--root`) to keep them elsewhere.

**Getting the weights.** Both encoders are published in the
[Held-out encoders v1](https://github.com/sogandstormesalehi/nevo-project/releases/tag/heldout-encoders-v1)
release of this repository (tag `heldout-encoders-v1`). It holds a `manifest.json` and each
encoder as a tar archive split into parts smaller than 2 GiB:

| asset | size |
|---|---|
| `manifest.json` | SHA-256 and size of every part and every extracted file |
| `s3d.tar.part000` | 0.2 GB |
| `internvideo2.tar.part000` … `part002` | 3.0 GB in total |

`fetch_release.py` joins the parts, checks every part and extracted file against the
manifest, and only then moves each encoder folder into place. From the repository root:

```bash
gh release download heldout-encoders-v1 --repo sogandstormesalehi/nevo-project --dir release
python experiments/heldout_encoders/fetch_release.py install --manifest release/manifest.json --assets release
python experiments/heldout_encoders/fetch_release.py verify --manifest release/manifest.json
```

Without the GitHub CLI, download the four assets from the release page into `release/`, or let
the script fetch them:

```bash
mkdir -p release && curl -L -o release/manifest.json \
    https://github.com/sogandstormesalehi/nevo-project/releases/download/heldout-encoders-v1/manifest.json
python experiments/heldout_encoders/fetch_release.py install --manifest release/manifest.json \
    --url https://github.com/sogandstormesalehi/nevo-project/releases/download/heldout-encoders-v1
```

Installation needs about 10 GB of free space at its peak (parts, a temporary joined archive
and the extracted files); `release/` can be deleted afterwards. Re-running `install` skips encoders
that are already present after checking their hashes, and a folder that holds a different
release is refused. Run `verify` to re-check an existing installation. NEvo's own V-JEPA 2
encoder is not part of the release; it downloads from the Hugging Face Hub.

## BrainDiVE

`braindive/` adapts BrainDiVE (Luo et al., 2023) to video. During denoising, the gradient of the
V-JEPA 2 ROI response flows through the encoder, VAE and denoiser into the latents (LTX-Video 0.9.8
13B distilled via Diffusers for video; SD 1.5 or FLUX.2-klein for images). The prompt is empty. The
method and its settings are documented at the top of `run_video.py` and `run_image.py`. The
guiding encoder has the same weights as NEvo's (pinned Hub revision);
it receives 36 ImageNet-normalized frames at 224 px. Stimuli are saved in the `run_nevo.py`
layout, so `score_stimuli.py` scores them exactly like NEvo outputs. The video runs need about
22 GiB of GPU memory.
