"""Angular offsets of the 625,055 held-out Z->tautau events: histograms and unbinned W1 to the MC target.

    ssh HOST python3 - RUN_EPOCH287 RUN_STEP7500 < prepare/export_tau_offsets.py > offsets.json   # reads predictions only
    python prepare/export_tau_offsets.py write offsets.json                                       # data/ztautau/offsets
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

MANIFEST = {"epoch287": "da08dd16f93f802660f8218e5c72cce1f5c0f397ed30046cb7a16c19ddd8863a",
            "step7500": "1b197b8f295773cae45cd52d6349b25eee2d98e49c76009a240b929e39ce578c"}
IDS = ["source_sample_index", "source_file_index", "source_event_index", "source_event_key"]
TARGET = [f"x_invisible:{a}:{b}" for a in (0, 1) for b in (0, 1)]
PRED = [f"evenet_invisible_{a}_{b}" for a in "ab" for b in ("theta", "phi")]
VALID = ["x_invisible_mask:0", "x_invisible_mask:1", "evenet_invisible_a_valid", "evenet_invisible_b_valid"]
NAMES = ["a_theta", "a_phi", "b_theta", "b_phi"]
EVENTS, SEED, BOOTSTRAP = 625055, 20261123, 20


def seam(x):
    """Wrap phi and move its seam to -pi/2, where there are no events."""
    x = x.astype(np.float64)
    for j in (1, 3):
        p = np.arctan2(np.sin(x[:, j]), np.cos(x[:, j]))
        x[:, j] = np.where(p < -np.pi / 2, p + 2 * np.pi, p)
    assert np.isfinite(x).all()
    return x


def read(runs):
    import pyarrow.parquet as pq
    arms = {}
    for (arm, digest), run in zip(MANIFEST.items(), runs):
        folder = Path(run) / "prediction" / arm
        assert hashlib.sha256((folder / "prediction_manifest.json").read_bytes()).hexdigest() == digest, arm
        t = [pq.read_table(f, columns=IDS + TARGET + PRED + VALID + ["event_weight"])
             for f in sorted(folder.glob("*__evenet_pred.parquet"))]
        get = lambda cols: np.concatenate([np.column_stack([x[c].to_numpy() for c in cols]) for x in t])
        ids = get(IDS)
        order = np.lexsort(ids.T[::-1])
        assert len(ids) == EVENTS and len(np.unique(ids, axis=0)) == EVENTS and get(VALID).all()
        assert len(np.unique(get(["event_weight"]))) == 1
        arms[arm] = ids[order], get(TARGET)[order], get(PRED)[order]
    (i, mc, a), (k, mc2, b) = arms.values()
    assert np.array_equal(i, k) and np.array_equal(mc, mc2)
    return mc, a, b


def w1(x, y):
    return np.abs(np.sort(x, axis=0) - np.sort(y, axis=0)).mean(0)


def compute(runs):
    mc, a, b = map(seam, read(runs))
    rng = np.random.default_rng(SEED)
    wa, wb, boot = w1(a, mc), w1(b, mc), []
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, EVENTS, EVENTS)
        boot.append(100 * (1 - w1(b[i], mc[i]) / w1(a[i], mc[i])))
    half = rng.permutation(EVENTS)[:EVENTS // 2 * 2].reshape(2, -1)
    edges, joint = np.linspace(-.2, .2, 81), np.linspace(-.15, .15, 61)
    hist = dict(edges_1d=edges.tolist(), edges_2d=joint.tolist())
    for arm, x in (("mc", mc), ("epoch287", a), ("step7500", b)):
        for j, name in enumerate(NAMES):
            hist[f"{arm}_{name}"] = np.histogram(x[:, j], edges)[0].tolist()
            hist[f"{arm}_{name}_outside"] = int(((x[:, j] < edges[0]) | (x[:, j] > edges[-1])).sum())
        for j, leg in enumerate("ab"):
            hist[f"{arm}_{leg}_joint"] = np.histogram2d(x[:, 2 * j], x[:, 2 * j + 1], [joint, joint])[0].astype(int).tolist()
    row = lambda v: dict(zip(NAMES, map(float, v)))
    metrics = dict(epoch287=row(wa), step7500=row(wb), reduction_pct=row(100 * (1 - wb / wa)),
                   reduction_pct_bootstrap_std=row(np.std(boot, axis=0, ddof=1)), mc_half_split=row(w1(mc[half[0]], mc[half[1]])),
                   settings=dict(events=EVENTS, unit="rad", bootstrap=BOOTSTRAP, seed=SEED, prediction_manifest_sha256=MANIFEST,
                                 phi_wrap="wrapped to (-pi, pi], then seam moved to -pi/2"))
    print(json.dumps(dict(histograms=hist, metrics=metrics)))


def write(path):
    import pandas as pd
    out = Path(__file__).resolve().parents[1] / "data/ztautau/offsets"
    d = json.loads(Path(path).read_text())
    m = d["metrics"]
    np.savez_compressed(out / "histograms.npz", **{k: np.array(v) for k, v in d["histograms"].items()})
    (out / "w1-metrics.json").write_text(json.dumps(m, indent=1) + "\n")
    pd.DataFrame([dict(leg=n[0], metric=n[2:], w1_pretrained_mrad=1e3 * m["epoch287"][n], w1_dgpo_mrad=1e3 * m["step7500"][n],
                       reduction_pct=m["reduction_pct"][n], reduction_bootstrap_std_pct=m["reduction_pct_bootstrap_std"][n],
                       mc_half_split_w1_mrad=1e3 * m["mc_half_split"][n]) for n in NAMES]).to_csv(out / "source-table.csv", index=False)


if __name__ == "__main__":
    write(sys.argv[2]) if sys.argv[1] == "write" else compute(sys.argv[1:3])
