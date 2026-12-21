"""Sorted-ID validation reader and the empirical six-coordinate FPD used by the split exporters."""
import json
import numpy as np
from scipy.linalg import sqrtm


def read_validation(folder, fields=("ids", "truth", "candidates")):
    """Same reader as ml_pipeline scripts/compare_ttbar_ablation_nu2flow.py::read_validation (sorted-ID order)."""
    complete = json.loads((folder / "CACHE_COMPLETE.json").read_text())
    parts = [n for n in complete["parts"] if n.startswith("cache/validation/")]
    assert parts and len(parts) == len(set(parts)), folder
    chunks = []
    for name in parts:
        meta = json.loads((folder / name / "part.json").read_text())
        assert meta["role"] == "validation"
        chunk = {k: np.load(folder / name / meta["fields"][k], allow_pickle=False) for k in fields}
        assert all(len(x) == meta["events"] for x in chunk.values())
        chunks.append(chunk)
    a = {k: np.concatenate([c[k] for c in chunks]) for k in fields}
    assert len(a["ids"]) == len(set(a["ids"].tolist()))
    o = np.argsort(a["ids"])
    return {k: v[o] for k, v in a.items()}


def cartesian(native):
    """(n, 2, 3) native (log1p pt/GeV, eta, phi) -> (n, 6) px, py, pz of both neutrinos in GeV."""
    pt = np.expm1(native[..., 0].astype(np.float64))
    eta, phi = native[..., 1].astype(np.float64), native[..., 2].astype(np.float64)
    return np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], -1).reshape(len(native), 6)


def frechet(a, b):
    m = a.mean(0) - b.mean(0)
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    return float(m @ m + np.trace(c1 + c2 - 2 * sqrtm(c1 @ c2).real))


def fpd(mc, model, idx=None):
    if idx is not None:
        mc, model = mc[idx], model[idx]
    mu, sd = mc.mean(0), mc.std(0, ddof=1)
    return frechet((mc - mu) / sd, (model - mu) / sd)
