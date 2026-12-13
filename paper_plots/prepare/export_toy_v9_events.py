"""One-time export: per-event toy v9 samples behind the toy conditional figures (needs torch + ml_pipeline).

Same events, seed and construction as ml_pipeline experiments/dgpo_toy/v9_paper_figures.py (200,000 events, seed
98001, one sample per event, models at policy step 15,000), but saves every sample instead of fixed histograms, so
the figures can be rebinned or re-ranged without the models:

    data/toy/v9/conditional-events.npz
      <model>_offset   float32 [N]  offset from the nearer solution along the line joining the two, in units of w
      <model>_side     int8    [N]  +1 = sample nearer the more probable solution (by h), -1 = the less probable one
      sep_over_w       float32 [N]  distance of each solution from the origin, d / w (same for every model)
      models: target, pretrained, classifier_only, truth_only, hybrid

Before writing it asserts that histogramming the saved arrays on the old 80 bins gives data/toy/v9/
conditional-width.npz exactly.

    cd ~/Ztautau/ml_pipeline
    PYTHONPATH=evenet_dgpo:. /opt/miniconda3/envs/MyEve/bin/python \\
        ~/EveNet-Align/paper_plots/prepare/export_toy_v9_events.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from experiments.dgpo_toy import mirror_s3 as m
from experiments.dgpo_toy import mirror_v5_eval as ev
from experiments.dgpo_toy.v9_paper_figures import MODELS, N, RUN, SEED

DATA = Path(__file__).resolve().parents[1] / "data" / "toy" / "v9"


def main():
    ev.TOY = "v9"
    toy = m.TOYS["v9"]
    g = m.gen(SEED)
    x = m.sample_conditions(N, g, "v9")
    z_true = m.sample_truth_given(x, g, "v9")
    noise = m.dev(torch.randn(N, 2, generator=g))
    mu, w, h = toy.centre(x), toy.width(x), toy.h(x)
    flip = torch.where(h >= 0.5, 1.0, -1.0)
    d = mu.norm(dim=-1)
    u = mu / d[:, None] * flip[:, None]

    frozen = np.load(DATA / "conditional-width.npz")
    edges = frozen["edges"]
    out = {"sep_over_w": (d / w).cpu().numpy().astype(np.float32), "n_events": np.array(N), "seed": np.array(SEED)}
    for key, _, ckpt, *_ in MODELS:
        if ckpt is None:
            z = z_true
        else:
            with torch.no_grad():
                z = m.sample_policy(ev.load(RUN / ckpt), x, noise, ev.CFG.ddim_steps)
        t = (z * u).sum(-1)
        side = torch.where(t >= 0, 1.0, -1.0)
        r = ((t - side * d) / w).cpu().numpy()
        side = side.cpu().numpy().astype(np.int8)
        r32 = r.astype(np.float32)
        for s, name in ((1, "more"), (-1, "less")):
            ref = frozen[f"{key}_{name}"]
            assert np.array_equal(np.histogram(r[side == s], edges)[0], ref), (key, name, "float64")
            assert np.array_equal(np.histogram(r32[side == s], edges)[0], ref), (key, name, "float32")
        out[f"{key}_offset"], out[f"{key}_side"] = r32, side
        print("sampled", key, "- histograms equal conditional-width.npz", flush=True)
    np.savez_compressed(DATA / "conditional-events.npz", **out)
    print("wrote", DATA / "conditional-events.npz")


if __name__ == "__main__":
    main()
