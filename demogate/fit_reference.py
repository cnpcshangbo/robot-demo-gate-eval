"""Label-free reference of each rig from its 10 calibration episodes.

usage: python -m demogate.fit_reference        writes data/round1/rig_reference.json
"""
import json

import numpy as np

from .adapter import ROOT, episode_rows, load_episode
from .gates import BANDS, CURV_FLOOR, CURV_SIGMAS, MIN_CORR, engine, lg


def fit(A):
    E = engine(A[0]["fps"])
    K = [E.kin(a) for a in A]
    cat = lambda f: np.concatenate([f(a, k) for a, k in zip(A, K)])
    v, w, f = cat(lambda a, k: k["v"]), cat(lambda a, k: k["w"]), cat(lambda a, k: a["fo"])
    smooth = cat(lambda a, k: np.fmax(k["curv"], np.r_[k["curv"][1:], np.nan])) < 0.005
    count = [int((smooth & (v > lo) & (v <= hi)).sum()) for lo, hi in BANDS]
    med = [float(np.nanmedian(f[smooth & (v > lo) & (v <= hi), 2])) if c >= 20 else None for c, (lo, hi) in zip(count, BANDS)]
    for b in (1, 2):
        med[b] = med[b] or med[b - 1]
    mid = smooth & (v > 0.3) & (v <= 0.6)
    mid_med = float(np.nanmedian(f[mid, 2])) if mid.sum() >= 20 else float(np.nanpercentile(f[:, 2], 90))
    f_rest = float(np.nanpercentile(f[(v < 0.02) & (w < 0.1), 2], 95))
    curv = cat(lambda a, k: k["curv"])
    m = np.nanmedian(curv)
    div, lags = [], []
    for a, k in zip(A, K):
        x = E.frozen_pose_flow(a, k)
        for s, e in E.blocks(len(x)):
            div.append(np.nanmax(x[s:e]))
            lags.append((a["arm"], *E.xcorr(lg(np.minimum(k["w"][s:e], 10)), lg(a["fo"][s:e, 2]))[:2]))
    lag0 = {}
    for arm in sorted({a["arm"] for a in A}):
        x = [l for r, c, l in lags if r == arm and c >= MIN_CORR]
        lag0[arm] = float(np.median(x)) if x else 0.0
    return dict(fps=A[0]["fps"], episodes=len({a["epid"] for a in A}), flow_med=med, flow_steps=count, flow_mid_med=mid_med,
                flow_mid_steps=int(mid.sum()), f_rest=f_rest, div_flow=max(f_rest, float(np.percentile(div, 95))),
                curv=float(max(CURV_FLOOR, m + CURV_SIGMAS * 1.4826 * np.nanmedian(np.abs(curv - m)))), lag0=lag0)


def references(name="round1/rig_reference.json"):
    with open(f"{ROOT}/data/{name}") as f:
        return json.load(f)


if __name__ == "__main__":
    P = {}
    for rig, m in episode_rows("round1/manifest.csv", "round1/streams.csv", "cal").groupby("rig"):
        P[rig] = fit([a for r in m.itertuples() for a in load_episode(r)])
        print(rig, P[rig])
    with open(f"{ROOT}/data/round1/rig_reference.json", "w") as f:
        json.dump(P, f, indent=1)
