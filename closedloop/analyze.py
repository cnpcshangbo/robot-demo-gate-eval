"""Closed-loop tables from data/closedloop/runs/*.json: 150 matched rollouts per cell (3 training seeds x 50 start states)."""
import glob
import json
import sys

import numpy as np
from scipy.stats import binomtest

from demogate.adapter import ROOT

from . import SEEDS

B, SEED = 10000, 20261222
PRIMARY = [("D1_35|gate", "D1_35|naive"), ("D2_40|gate", "D2_40|naive"), ("D3_40|gate", "D3_40|naive"), ("D4b_20|gate", "D4b_20|naive"), ("D5|gate", "D5|naive"),
           ("D4a_40|gate_canary", "D4a_40|naive"), ("D5|gate", "D5|delete"), ("D5|gate", "D5|quantile")]


def wilson(k, n, z=1.959964):
    p = k / n
    c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def bootstrap(X, resample_seeds):
    """X (seeds, rollouts). resample_seeds: also draw the training seeds, the relevant interval for a new training run."""
    g, (s, n) = np.random.default_rng(SEED), X.shape
    i = g.integers(0, n, (B, s, n))
    k = g.integers(0, s, (B, s)) if resample_seeds else np.tile(np.arange(s), (B, 1))
    return [float(v) for v in np.percentile(X[k[:, :, None], i].mean((1, 2)), [2.5, 97.5])]


def compare(X, Y):
    """X - Y on the same start states and training seeds: exact McNemar test, sign-flip permutation, bootstrap intervals."""
    d = X - Y
    up, down, f = int((d > 0).sum()), int((d < 0).sum()), d.ravel()
    flips = np.random.default_rng(SEED).choice([-1, 1], (B, f.size))
    perm = (np.abs((flips * f).mean(1)) >= abs(f.mean()) - 1e-12).mean()
    return dict(difference=float(d.mean()), interval=bootstrap(d, False), interval_with_seeds=bootstrap(d, True), better=up, worse=down,
                p_mcnemar=float(binomtest(up, up + down).pvalue) if up + down else 1.0, p_permutation=float((perm * B + 1) / (B + 1)), per_seed=d.mean(1).tolist())


def holm(p):
    """Holm-adjusted p values of a dict of raw p values."""
    out, top = {}, 0.0
    for i, (k, x) in enumerate(sorted(p.items(), key=lambda x: x[1])):
        top = max(top, min(1.0, x * (len(p) - i)))
        out[k] = top
    return out


def analyze(folder=f"{ROOT}/data/closedloop/runs"):
    R = {}
    for path in sorted(glob.glob(f"{folder}/*.json")):
        with open(path) as f:
            d = json.load(f)
        R.setdefault("|".join(d["cell"]), {})[d["seed"]] = d
    X = {c: np.array([r[s]["success"] for s in SEEDS], float) for c, r in R.items()}
    out = dict(policies=sum(map(len, R.values())), rollouts=int(sum(x.size for x in X.values())), cells={}, pairs={})
    for c, r in R.items():
        m, k, n = [r[s] for s in SEEDS], int(X[c].sum()), X[c].size
        scale = np.array([np.array(x["norm"]["q"]) / np.array(x["oracle_norm_q"]) for x in m])
        out["cells"][c] = dict(successes=k, rollouts=n, success=k / n, wilson=wilson(k, n), interval_with_seeds=bootstrap(X[c], True), per_seed=X[c].mean(1).tolist(),
                               rows_kept=float(np.mean([x["start_rows"] / x["rows"] for x in m])), episodes_used=float(np.mean([x["episodes_used"] for x in m])),
                               scale_inflation=float(np.median(scale, 1).mean()), defects_kept={k: int(sum(x["bad_kept"][k] for x in m)) for k in m[0]["bad_kept"]})
    pairs = PRIMARY + [(c, "clean|oracle") for c in R if c != "clean|oracle"] + [("D4a_40|gate_canary", "D4a_40|gate")]
    pairs += [(f"{c.split('|')[0]}|gate", c) for c in R if not c.endswith("|gate") and f"{c.split('|')[0]}|gate" in R]
    for a, b in pairs:
        if f"{a} - {b}" not in out["pairs"]:
            out["pairs"][f"{a} - {b}"] = compare(X[a], X[b])
    out["primary_holm"] = holm({f"{a} - {b}": out["pairs"][f"{a} - {b}"]["p_mcnemar"] for a, b in PRIMARY})
    total = lambda c, f: int(sum(f(r["det"]) for r in R[c].values()))
    out["detection"] = {
        "D1_35 spiked rows": [total("D1_35|gate", lambda d: d["spike_hit"]), total("D1_35|gate", lambda d: sum(d["spike_rows"]))],
        "D2_40 frozen rows": [total("D2_40|gate", lambda d: d["freeze_hit"]), total("D2_40|gate", lambda d: sum(d["freeze_rows"]))],
        "D3_40 late episodes": [total("D3_40|gate", lambda d: sum(x and y > 0 for x, y in zip(d["lag"], d["true_lag"]))), total("D3_40|gate", lambda d: sum(y > 0 for y in d["true_lag"]))],
        "D4b_20 swapped episodes": [total("D4b_20|gate", lambda d: sum(x and y for x, y in zip(d["swap"], d["true_swap"]))), total("D4b_20|gate", lambda d: sum(d["true_swap"]))],
        "D4a_40 knocked camera, mount check": [total("D4a_40|gate_canary", lambda d: sum(x and y for x, y in zip(d["canary"], d["true_warp"]))), total("D4a_40|gate_canary", lambda d: sum(d["true_warp"]))]}
    return out


if __name__ == "__main__":
    O = analyze(*sys.argv[1:2])
    for c, x in sorted(O["cells"].items()):
        print(f"{c:22s} {100 * x['success']:5.1f}%  per seed", [round(100 * v) for v in x["per_seed"]])
    for k, p in O["primary_holm"].items():
        print(f"{k:42s} {100 * O['pairs'][k]['difference']:+5.1f} points, Holm p = {p:.2g}")
