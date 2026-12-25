"""Round 2 rule revision: per-rig values of the revised hold and camera-support rules, from calibration episodes only.

usage: python -m demogate.fit_hold [--from-raw]
Without --from-raw the values are recomputed from data/round2/cal_hold_evidence.csv.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from .adapter import ROOT, config, episode_rows, load_episode
from .fit_reference import references
from .gates import engine, runlen

RIGS = ("aloha", "droid", "fastumi_dual", "fastumi_single", "yam")


def evidence(r):
    """Largest trailing 0.5 s mean flow (p50, p75, p90) inside natural identical runs and inside injected 1 s holds that matter."""
    out = []
    for a in load_episode(r):
        E = engine(a["fps"])
        k, n, L = E.kin(a), len(a["p"]), int(a["fps"])
        c = np.vstack([np.zeros(3), np.cumsum(np.nan_to_num(a["fo"][:, :3]), 0)])
        g = np.random.default_rng([1, r.episode, ord(a["arm"][-1])])

        def peak(x, y):
            w = []
            for t in range(x + E.abort_n - 1, y):
                s = max(x, t + 1 - E.win)
                w.append((c[t + 1] - c[s]) / (t + 1 - s))
            return np.max(w, 0)
        h = runlen(k["same"])
        for t in np.flatnonzero((h >= E.abort_n) & np.r_[h[1:] == 0, True]):
            out.append((r.rig, "rest", *peak(t - h[t] + 1, t + 1)))
        for x in g.integers(2 * L, n - 2 * L, 12):
            deg = np.degrees((Rotation.from_quat(a["q"][x - 1]).inv() * Rotation.from_quat(a["q"][x:x + L])).magnitude().max())
            mm = np.linalg.norm(a["p"][x:x + L] - a["p"][x - 1], axis=1).max() * 1e3
            if mm >= 5 or deg >= 2:
                out.append((r.rig, "hold", *peak(x, x + L)))
    return out


def revised(X, P):
    Q = {}
    for r in RIGS:
        c = config(r)
        h, z = (X[(X.rig == r) & (X.kind == kind)].p90 for kind in ("hold", "rest"))
        flow = max(float(h.quantile(0.05)), 1.25 * float(z.quantile(0.95)) if len(z) else 0.0)
        Q[r] = dict(P[r], flow_med=[x if x is not None else P[r]["flow_mid_med"] for x in P[r]["flow_med"]],
                    hold_flow=round(flow, 3) if c.get("encoder_quantized") else 0.0, grip_idle_value=c.get("grip_idle_value"),
                    calibration_holds=len(h), calibration_rests=len(z))
    return Q


if __name__ == "__main__":
    path = f"{ROOT}/data/round2/cal_hold_evidence.csv"
    if "--from-raw" in sys.argv:
        R = episode_rows("round1/manifest.csv", "round1/streams.csv", "cal")
        rows = [x for r in R[R.rig.isin(RIGS)].itertuples() for x in evidence(r)]
        pd.DataFrame(rows, columns=["rig", "kind", "p50", "p75", "p90"]).to_csv(path, index=False)
    Q = revised(pd.read_csv(path), references())
    with open(f"{ROOT}/data/round2/rig_reference.json", "w") as f:
        json.dump(Q, f, indent=1)
    print({r: q["hold_flow"] for r, q in Q.items()})
