"""Defect generators. They touch only the 50 training demonstrations; evaluation always uses clean physics and clean pictures.

Every draw is seeded by (defect, seed). Doses are nested: a higher dose contains the episodes of the lower one.
"""
import zlib

import cv2
import numpy as np

SPIKE_SIGMA, SPIKES_PER_EPISODE = 44.0, 6
KNOCK = dict(dx=0.15, dy=0.12, deg=6.5)         # shift as a fraction of width / height, rotation in degrees


def rng(*k):
    return np.random.default_rng(zlib.crc32(repr(k).encode()))


def affected(kind, seed, pct, E=50):
    return rng("order", kind, seed).permutation(E)[:int(np.floor(pct / 100 * E + 0.5))]


def spikes(q, a, ep, seed, sd):
    """D1: 6 events of 2-5 frames; the whole joint row (reading and command) jumps by 44 sigma x U(0.7, 1.3) with random signs and snaps back."""
    g, T = rng("spk", seed, ep), len(q)
    bad = np.zeros(T, bool)
    for x in np.sort(g.choice(np.arange(10, T - 20, 12), SPIKES_PER_EPISODE, replace=False)):
        L = int(g.integers(2, 6))
        o = SPIKE_SIGMA * sd * g.uniform(0.7, 1.3, 14) * g.choice([-1, 1], 14)
        q[x:x + L] += o
        a[x:x + L] += o
        bad[x:x + L] = True
    return bad


def freeze(q, a, ep, seed, n, sec):
    """D2: readings and commands hold their last value while the video runs on, then catch up. Onsets lie where the arm really moves."""
    g, T = rng("frz", seed, ep), len(q)
    travel = np.r_[0, np.cumsum(np.abs(np.diff(q, axis=0, prepend=q[:1])).sum(1))]
    bad, q0, a0 = np.zeros(T, bool), q.copy(), a.copy()
    for _ in range(n):
        L = int(g.integers(int(sec[0] * 50), int(sec[1] * 50) + 1))
        x = np.arange(10, T - L - 10)
        w = travel[x + L] - travel[x]
        free = np.array([not bad[max(0, i - 20):i + L + 20].any() for i in x])
        ok = x[free & (w >= np.median(w))]
        ok = ok if len(ok) else x[free]
        if not len(ok):
            continue
        s = int(g.choice(ok))
        q[s:s + L], a[s:s + L] = q0[s - 1], a0[s - 1]
        bad[s:s + L] = True
    return bad


def knock(I):
    """D4a: the pictures of a camera mount that was knocked. I: (T, H, W, 3)."""
    h, w = I.shape[1:3]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), KNOCK["deg"], 1.0)
    M[:, 2] += (KNOCK["dx"] * w, KNOCK["dy"] * h)
    return np.stack([cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for x in I])


def swap_arms(q, a):
    """D4b: left and right channels of readings and commands are exchanged against the picture."""
    i = np.r_[7:14, 0:7]
    q[:], a[:] = q[:, i], a[:, i]


def make(spec, q, a, seed, sd):
    """spec: list of (kind, percent of episodes, parameter). Returns q, a and the log. Late and knocked pictures are applied by the loader from the log."""
    q, a = q.copy(), a.copy()
    E, T = q.shape[:2]
    log = dict(spike=np.zeros((E, T), bool), freeze=np.zeros((E, T), bool), lag=np.zeros(E, int), warp=np.zeros(E, bool), swap=np.zeros(E, bool))
    for kind, pct, par in spec:         # swap comes last, so it exchanges whatever is in the channels
        for e in affected(kind, seed, pct):
            if kind == "freeze":
                log["freeze"][e] = freeze(q[e], a[e], e, seed, **par)
            elif kind == "spike":
                log["spike"][e] = spikes(q[e], a[e], e, seed, sd)
            elif kind == "lag":
                log["lag"][e] = par
            elif kind == "warp":
                log["warp"][e] = True
            elif kind == "swap":
                log["swap"][e] = True
                swap_arms(q[e], a[e])
    return q, a, log


TWO_FREEZES, ONE_FREEZE = dict(n=2, sec=(1.0, 2.0)), dict(n=1, sec=(1.5, 1.5))
CONDITIONS = {"clean": [], "D1_35": [("spike", 35, None)], "D2_40": [("freeze", 40, TWO_FREEZES)], "D3_40": [("lag", 40, 8)], "D4a_40": [("warp", 40, None)],
              "D4b_20": [("swap", 20, None)], "D5": [("freeze", 15, ONE_FREEZE), ("spike", 20, None), ("lag", 10, 6), ("swap", 10, None)]}
for p in (10, 25, 50):
    CONDITIONS |= {f"D1_{p}": [("spike", p, None)], f"D2_{p}": [("freeze", p, TWO_FREEZES)], f"D3_{p}": [("lag", p, 8)]}
