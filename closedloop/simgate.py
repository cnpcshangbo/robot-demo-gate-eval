"""The round 2 (revised) gate on the simulated ALOHA rig.

Pose = forward kinematics of the 14 joint readings. The demonstrations have no wrist video, so the witness is the policy's own top
camera: flow of the image half in which the arm works. No simulator state and no defect label is read.
"""
import json

import numpy as np

from demogate.adapter import ROOT, config, forward_kinematics, step_actions
from demogate.gates import LAG_LIMIT_S, PAIR_MARGIN, agree, engine, lg, relative_step_rule

FPS = 50.0
REFERENCE = f"{ROOT}/data/closedloop/rig_reference_sim.json"


def arms(q, flow, episode):
    """q (T, 14) joint readings; flow (T, 2, 6) top-camera flow percentiles per image half."""
    c, n = config("aloha_sim"), len(q)
    out = []
    for j, (arm, g) in enumerate(c["arms"].items()):
        p, Q = forward_kinematics(c["fk"], q[:, g["joints"]])
        out.append(dict(rig="aloha_sim", arm=arm, fps=FPS, id=f"sim/{episode}/{arm}", epid=f"sim/{episode}", p=p, q=Q, ts=np.arange(n) / FPS,
                        act=step_actions(p, Q), grip=q[:, g["grip"]], fo=flow[:, j].astype(float), fx=flow[:, 1 - j].astype(float)))
    return out


def load_reference():
    with open(REFERENCE) as f:
        R = json.load(f)
    return dict(R, flow_med=[x if x is not None else R["flow_mid_med"] for x in R["flow_med"]])


def clock_and_pairing(E, K, flow):
    """Fixed-camera form of Gate 3. Clock: summed gripper speed of both arms against p99 flow of the whole picture (whole episode and both
    halves). Pairing: gripper speed of each arm against p99 flow of its own and of the other image half."""
    V = np.stack([np.nan_to_num(k["v"]) for k in K]) * 10
    s, f = V.sum(0), np.sqrt(np.nanmean(np.nan_to_num(flow[:, :, 3]) ** 2, 1))
    n = len(s)
    w = [E.xcorr(lg(s[u:v]), lg(f[u:v]))[:2] for u, v in ((0, n), (0, n // 2), (n // 2, n))]
    c = [[E.xcorr(lg(V[j]), lg(flow[:, i, 3].astype(float)))[0] for i in (0, 1)] for j in (0, 1)]
    return [x[1] for x in w], [x[0] for x in w], [c[0][0] - c[0][1], c[1][1] - c[1][0]]


def gate(q, flow, episode, R):
    """bad: pose rows to remove; lag, swap: whole-episode flags. Pairing is tested before anything that uses the camera."""
    E, A = engine(FPS, "v2"), arms(q, flow, episode)
    K = [E.kin(x) for x in A]
    lags, corrs, margins = clock_and_pairing(E, K, flow)
    lag = agree([x - R["clock_lag0"] for x in lags], corrs)
    swap = all(m <= -PAIR_MARGIN for m in margins)
    bad, rel = np.zeros(len(q), bool), np.zeros(len(q), bool)
    for x, k in zip(A, K):
        if swap:
            x["fo"] = x["fx"]
        bad |= E.score(x, k, R)["mask"]
        rel |= relative_step_rule(k)
    return dict(bad=bad, argus=rel, lag=bool(lag > LAG_LIMIT_S * FPS), swap=swap)
