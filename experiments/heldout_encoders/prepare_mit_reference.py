#!/usr/bin/env python
"""Build the natural-video reference set: 1,000 Moments in Time clips in NEvo's video format.

Clips are sampled uniformly over classes from the MiT training split, and each one is
written in the same format as the scored NEvo videos: the first 2 s, centre-cropped to a
square, 256x256, 24 fps, H.264 CRF 18. This way a percentile difference cannot come from
aspect ratio, resolution or encoding.

    python experiments/heldout_encoders/prepare_mit_reference.py \
        --mit-root data/Moments_in_Time_Raw --out-dir results/mit_reference

Moments in Time: http://moments.csail.mit.edu (requires accepting its license).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import av
import numpy as np
from PIL import Image

DURATION_S, FPS, SIZE, CRF = 2.0, 24, 256, 18


def write_matched_clip(src: Path, dst: Path) -> bool:
    try:
        with av.open(str(src)) as c:
            rate = float(c.streams.video[0].average_rate or FPS)
            keep = round(rate * DURATION_S)
            frames = []
            for i, f in enumerate(c.decode(video=0)):
                if i >= keep:
                    break
                frames.append(f.to_ndarray(format="rgb24"))
    except Exception:  # noqa: BLE001  (corrupt or unreadable source clip)
        return False
    if len(frames) < 2:
        return False
    out_frames = []
    for i in np.linspace(0, len(frames) - 1, round(FPS * DURATION_S)).round().astype(int):
        a = frames[i]
        h, w = a.shape[:2]
        s = min(h, w)
        a = a[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        out_frames.append(np.asarray(Image.fromarray(a).resize((SIZE, SIZE), Image.BICUBIC)))
    with av.open(str(dst), mode="w", format="mp4") as out:
        st = out.add_stream("libx264", rate=FPS)
        st.width, st.height, st.pix_fmt = SIZE, SIZE, "yuv420p"
        st.options = {"crf": str(CRF), "preset": "medium"}
        for a in out_frames:
            out.mux(st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(a), format="rgb24")))
        out.mux(st.encode(None))
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mit-root", required=True, help="directory containing the MiT 'training' split")
    p.add_argument("--out-dir", default="results/mit_reference")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", default="training")
    a = p.parse_args()

    clips_dir = Path(a.out_dir) / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    classes = sorted(d for d in (Path(a.mit_root) / a.split).iterdir() if d.is_dir())
    rng = random.Random(a.seed)
    per_class = a.n // len(classes) + 2          # spare candidates for unreadable clips
    pool = []
    for cdir in classes:
        vids = sorted(cdir.glob("*.mp4"))
        pool += [(cdir.name, v) for v in rng.sample(vids, min(per_class, len(vids)))]
    rng.shuffle(pool)

    items, failed = [], 0
    for cls, src in pool:
        if len(items) == a.n:
            break
        dst = clips_dir / f"mit_{len(items):05d}.mp4"
        if write_matched_clip(src, dst):
            items.append({"class": cls, "source": str(src.relative_to(a.mit_root)), "clip": dst.name})
        else:
            failed += 1
    meta = dict(n=len(items), split=a.split, seed=a.seed, duration_s=DURATION_S, fps=FPS, size=SIZE,
                crf=CRF, failed=failed, items=items)
    (Path(a.out_dir) / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(items)} clips -> {clips_dir} ({failed} unreadable sources skipped)")


if __name__ == "__main__":
    main()
