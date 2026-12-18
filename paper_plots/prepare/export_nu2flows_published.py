"""Export the published nu2-Flows unfolded-uncertainty table (data/ttbar/nu2flows_published/).

Source: Raine, Leigh, Zoch, Golling, "nu2-Flows: Fast and improved neutrino reconstruction in multi-neutrino final
states with conditional normalizing flows", arXiv:2307.02405v3, Appendix A, Table V: relative uncertainty in each
bin of the unfolded double-differential distributions (m_tt x X, 4 x 4 bins, ordered first by m_tt), for each
neutrino reconstruction method, with respect to the uncertainty when using the true neutrinos (nu-Truth).
Unfolding: RooUnfold SVD, regularisation 7; bin edges from Table IV. ttbar dilepton only, correct jet-lepton
association, no background.

The values are parsed from the PDF text (pdftotext -layout) and compared with the copy hard-coded in
EveNet-private/downstreams/nu2flow/distributions.py::PAPER_RESULTS, which the EveNet nu2flow uncertainty plots use.
That copy has two Delta-phi(l+l-) rows shifted by one bin (nu-Weighting bins 11-15, nu2-Flows bins 10-13); the CSV
keeps the published table and the provenance lists the differences.

    python prepare/export_nu2flows_published.py --pdf .../2307.02405v3.pdf
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "data/ttbar/nu2flows_published"
SCRIPT = Path.home() / "EveNet-private/downstreams/nu2flow/distributions.py"
# Table V row order and Table IV bin edges
OBSERVABLES = ["y_tt", "pt_tt", "pt_t1", "dphi_ll"]
METHODS = ["nu-weighting", "ellipse", "nu2-flows", "nu2-flows-pythia8"]
SCRIPT_KEYS = {"nu-weighting": "nu-weighting", "ellipse": "Ellipse", "nu2-flows": "nu2-flows",
               "nu2-flows-pythia8": "nu2-flows-pythia8"}
INF = float("inf")
EDGES = {"m_tt": [0, 400, 500, 800, INF], "dphi_ll": [0.0, 0.25, 0.5, 0.75, 1.0], "pt_t1": [0, 75, 125, 175, INF],
         "pt_tt": [0, 70, 140, 200, INF], "y_tt": [-INF, -1.0, 0.0, 1.0, INF]}
UNITS = {"m_tt": "GeV", "dphi_ll": "rad/pi", "pt_t1": "GeV", "pt_tt": "GeV", "y_tt": ""}


def parse_table_v(pdf: Path):
    txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    assert "arXiv:2307.02405v3" in txt, "not arXiv:2307.02405v3"
    block = txt[txt.index("TABLE V:"):txt.index("TABLE VI:")]
    rows = []
    for line in block.splitlines():
        m = re.search(r"((?:\d\.\d\s+){15}\d\.\d)\s*$", line)
        if m:
            rows.append((line[:m.start()].strip(), [float(x) for x in m.group(1).split()]))
    assert len(rows) == 16, [r[0] for r in rows]
    # method names in the text layout: nu-Weighting, Ellipse, nu2-Flows, nu2-Flows (Pythia8), per observable
    for i, (name, _) in enumerate(rows):
        expect = ["Weighting", "Ellipse", "Flows", "Pythia8"][i % 4]
        assert expect in name and (expect != "Flows" or "Pythia8" not in name), (i, name)
    return {o: {METHODS[j]: rows[4 * i + j][1] for j in range(4)} for i, o in enumerate(OBSERVABLES)}


def parse_script():
    tree = ast.parse(SCRIPT.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "PAPER_RESULTS":
            return {k.value: {kk.value: [e.value for e in vv.elts] for kk, vv in zip(v.args[0].keys, v.args[0].values)}
                    for k, v in zip(node.value.keys, node.value.values)}
    raise RuntimeError("PAPER_RESULTS not found")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pdf", type=Path, required=True)
    a = p.parse_args()
    table = parse_table_v(a.pdf)
    script = parse_script()

    diffs = {}
    for o in OBSERVABLES:
        for m in METHODS:
            bad = [b for b in range(16) if script[o][SCRIPT_KEYS[m]][b] != table[o][m][b]]
            if bad:
                diffs[f"{o}/{m}"] = {"bins": bad, "published": [table[o][m][b] for b in bad],
                                     "evenet_script": [script[o][SCRIPT_KEYS[m]][b] for b in bad]}

    rows = []
    for o in OBSERVABLES:
        for m in METHODS:
            for b, v in enumerate(table[o][m]):
                i, j = divmod(b, 4)
                rows.append(dict(observable=o, method=m, bin=b, mtt_bin=i, x_bin=j,
                                 mtt_low=EDGES["m_tt"][i], mtt_high=EDGES["m_tt"][i + 1],
                                 x_low=EDGES[o][j], x_high=EDGES[o][j + 1],
                                 relative_uncertainty_to_nu_truth=v))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "table-v-relative-uncertainty.csv", index=False)
    prov = {
        "source": "J. A. Raine, M. Leigh, K. Zoch, T. Golling, nu2-Flows, arXiv:2307.02405v3 (15 Dec 2023), "
                  "Appendix A, Table V (values) and Table IV (bin edges)",
        "pdf": str(a.pdf), "pdf_sha256": hashlib.sha256(a.pdf.read_bytes()).hexdigest(),
        "quantity": "sigma_unfolded(method) / sigma_unfolded(nu-Truth) per bin; 1 = as precise as the true neutrinos",
        "unfolding": "RooUnfold SVD, regularisation factor 7; 4 m_tt x 4 X bins, ordered first by m_tt; ttbar "
                     "dilepton only, correct jet and lepton association, no background",
        "bin_edges": {k: [str(v) if abs(v) == INF else v for v in e] for k, e in EDGES.items()},
        "units": UNITS,
        "methods": {"nu-weighting": "nu-Weighting", "ellipse": "Ellipse method", "nu2-flows": "nu2-Flows",
                    "nu2-flows-pythia8": "nu2-Flows trained on the Pythia8 sample"},
        "evenet_script": str(SCRIPT),
        "evenet_script_differences": diffs,
        "note": "published precision is one decimal; the EveNet-private copy is not used for the values",
    }
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    print(f"{len(rows)} rows; EveNet script differs from Table V in {len(diffs)} rows: {list(diffs)}; wrote {OUT}")


if __name__ == "__main__":
    main()
