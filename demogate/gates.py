"""The three-gate engine.

Gate 1  dead channels (all-zero action or gripper) and clock faults.
Gate 2  causal per-frame checks on the pose stream, with own-wrist optical flow as the witness.
Gate 3  whole-episode checks: camera/pose lag, clock-rate skew, rest jitter, left/right camera swap.

Constants that stand for a time are given in seconds and rounded to whole frames, so one engine serves
every frame rate. All limits were fixed before the recordings in this repository were scored.
"""
import functools

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

V_TELEPORT = 3.0        # m/s, always an error for a hand-held or arm-mounted gripper
V_FAST = 1.5            # m/s
V_MIN = 0.6             # m/s, no speed-type flag below this
CURV_FLOOR = 0.020      # m, floor of the second-difference limit
CURV_SIGMAS = 5.0
EPS_LINEAR = 2e-6       # m, second difference of a linearly interpolated reading
WINDOW = 50             # training window, steps
WINDOW_BAD = 10         # masked rows allowed inside a window
SHARE_REJECT = 0.20
MIN_CORR = 0.30         # below this the camera/pose correlation is "not assessable"
PAIR_MARGIN = 0.30      # own camera against the other camera
LAG_LIMIT_S = 2.0857 / 30   # 69.5 ms
SKEW_LIMIT = 0.0270
JITTER_LIMIT_MM = 1.538
BANDS = [(0.6, 0.8), (0.8, 1.0), (1.0, 1e9)]   # m/s, speed bands of the camera-support check
SKEW_GRID = np.round(np.arange(-0.12, 0.1201, 0.005), 4)
CAUSES = ("TELE", "FAST", "INNOV", "NAN", "LIN", "HOLD", "DIVF", "CLK")


def runlen(b):
    """Length of the run of True values ending at each row."""
    c = np.cumsum(b)
    return c - np.maximum.accumulate(np.where(~b, c, 0))


def csum(x, k):
    """Trailing sum over the last k rows."""
    c = np.cumsum(np.r_[0, np.nan_to_num(x.astype(float))])
    i = np.arange(1, len(x) + 1)
    return c[i] - c[np.maximum(0, i - k)]


def lg(x):
    return np.log1p(np.maximum(np.nan_to_num(x), 0))


def wide(m):
    """A bad pose at t spoils actions t-1, t and t+1."""
    return m | np.r_[False, m[:-1]] | np.r_[m[1:], False]


def bad_targets(m):
    """Action t spans pose t-1 to t."""
    return m | np.r_[False, m[:-1]]


def windows(bad, limit=WINDOW_BAD, good_start=True):
    """For each start row: does the 50-step window hold at most `limit` bad rows?"""
    c = np.r_[0, np.cumsum(bad)]
    i = np.arange(len(bad) - WINDOW + 1)
    return (c[i + WINDOW] - c[i] <= limit) & (~bad[i] if good_start else True)


def events(b, gap=2):
    """[start, end) of runs of True values, merging gaps of up to `gap` rows."""
    i = np.flatnonzero(b)
    if not len(i):
        return []
    s = np.flatnonzero(np.r_[True, np.diff(i) > gap + 1])
    return [(int(i[x]), int(i[y - 1]) + 1) for x, y in zip(s, np.r_[s[1:], len(i)])]


def dead(x, start=0, end=None):
    return bool((np.asarray(x)[start:end] == 0).all())


def speed_rule(k, fps):
    """Baseline: flag every step faster than 0.6 m/s (20 mm per frame at 30 fps)."""
    return np.nan_to_num(k["step"] * 0.02 / (V_MIN / fps)) > 0.020


def relative_step_rule(k):
    """Baseline: step of at least max(30 mm, 5 x the episode's 95th percentile)."""
    return np.nan_to_num(k["step"]) >= max(0.03, 5 * np.nanpercentile(k["step"], 95))


def isolated_spikes(k):
    """Gate-independent spike: step >= 20 mm and >= 4 x the median of its ten neighbours."""
    s = np.nan_to_num(k["step"])
    w = np.lib.stride_tricks.sliding_window_view(np.pad(s, 5, mode="edge"), 11)
    return (s >= 0.020) & (s >= 4 * np.median(np.delete(w, 5, 1), 1))


def agree(values, corrs):
    """Magnitude shared by the whole block and both halves. 0 if signs differ, NaN if any part is not assessable."""
    v, c = np.asarray(values, float), np.asarray(corrs, float)
    if not np.isfinite(v).all() or not (c >= MIN_CORR).all():
        return np.nan
    return float(np.abs(v).min()) if (np.sign(v) == np.sign(v[0])).all() else 0.0


class Engine:
    """hold_rule: "v1" = round 1 (any identical run of 1/3 s is a hold);
    "motion" = the variant that also needs wrist motion above the rest level;
    "v2" = round 2 (on joint-encoder rigs an identical run needs wrist flow above the rig's hold_flow)."""

    def __init__(self, fps, hold_rule="v1"):
        rows = lambda sec: max(1, int(round(sec * fps)))
        self.fps, self.dt, self.hold_rule = float(fps), 1 / float(fps), hold_rule
        self.win, self.abort_n, self.block = rows(0.5), rows(1 / 3), rows(30)

    # ---------- kinematics ----------
    def kin(self, a):
        p, n = a["p"].astype(float), len(a["p"])
        step, curv = np.full(n, np.nan), np.full(n, np.nan)
        step[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1)
        curv[2:] = np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=1)
        q = a["q"].astype(float)
        bad = ~np.isfinite(q).all(1) | (np.linalg.norm(q, axis=1) < 0.5)
        r = Rotation.from_quat(np.where(bad[:, None], [0, 0, 0, 1.0], q))
        w = np.full((n, 3), np.nan)
        w[1:] = (r[:-1].inv() * r[1:]).as_rotvec() * self.fps
        w[1:][bad[1:] | bad[:-1]] = np.nan
        same = np.r_[False, (a["p"][1:] == a["p"][:-1]).all(1) & (a["q"][1:] == a["q"][:-1]).all(1)]
        return dict(step=step, v=step * self.fps, curv=curv, w=np.linalg.norm(w, axis=1),
                    nan=bad | ~np.isfinite(p).all(1), same=same)

    def blocks(self, n):
        return [(s, min(n, s + self.block)) for s in range(0, max(1, n - self.block // 3), self.block)]

    # ---------- camera/pose statistics ----------
    def xcorr(self, x, y, grid=(0.0,)):
        """Best (correlation, lag in frames, rate skew) of x[t] against y[(t + lag)(1 + skew)]."""
        L, n = self.win, len(x)
        t, best = np.arange(n), (-1, 0.0, 0.0)
        y = np.nan_to_num(y, nan=np.nanmedian(y))
        x = np.nan_to_num(x, nan=np.nanmedian(x))
        for s in grid:
            ys = np.interp(t * (1 + s), t, y) if s else y
            hi = int(min(n, n / (1 + s))) if s > 0 else n
            cs = np.empty(2 * L + 1)
            X = x[L:hi - L]
            X = (X - X.mean()) / (X.std() + 1e-9)
            for k in range(-L, L + 1):
                Y = ys[L + k:hi - L + k]
                cs[k + L] = (X * (Y - Y.mean())).mean() / (Y.std() + 1e-9)
            j, d = int(cs.argmax()), 0.0
            if 0 < j < 2 * L:
                den = cs[j - 1] - 2 * cs[j] + cs[j + 1]
                d = 0.5 * (cs[j - 1] - cs[j + 1]) / den if den else 0.0
            if cs[j] > best[0]:
                best = (float(cs[j]), j - L + d, float(s))
        return best

    def stats(self, a, k, s=0, e=None, skew=False):
        """Own and other camera correlation, lag, optional skew, rest jitter; whole span and both halves."""
        e = e or len(a["p"])
        sl, W, o = slice(s, e), self.win, {}
        x, f, fx = lg(np.minimum(k["w"][sl], 10)), lg(a["fo"][sl, 2]), lg(a["fx"][sl, 2])
        o["c_own"], o["lag"], _ = self.xcorr(x, f)
        o["c_oth"] = self.xcorr(x, fx)[0]
        if skew:
            o["c_skew"], _, o["skew"] = self.xcorr(x, f, SKEW_GRID)
        view = np.lib.stride_tricks.sliding_window_view
        r = view(a["p"][sl].astype(float), W, axis=0)[::5]
        v = np.nanmean(view(np.nan_to_num(k["v"][sl], nan=9), W)[::5], 1)
        t = np.arange(W) - (W - 1) / 2
        D = r - r.mean(2, keepdims=True)
        D = D - (D * t).sum(2, keepdims=True) / (t * t).sum() * t
        j, m = np.sqrt((D ** 2).sum(1).mean(1)) * 1000, v < 0.03
        o["jit"] = float(np.median(j[m])) if m.sum() >= 5 else np.nan
        o["cv95"] = float(np.nanpercentile(k["curv"][sl], 95) * 1000)
        mid = (s + e) // 2
        for h, (u, w) in enumerate(((s, mid), (mid, e)), 1):
            x, f = lg(np.minimum(k["w"][u:w], 10)), lg(a["fo"][u:w, 2])
            o[f"c_h{h}"], o[f"lag_h{h}"], _ = self.xcorr(x, f)
            if skew:
                o[f"cs_h{h}"], _, o[f"skew_h{h}"] = self.xcorr(x, f, SKEW_GRID)
        return {c: float(y) for c, y in o.items()}

    @staticmethod
    def lag_agree(st, lag0):
        return agree([st["lag"] - lag0, st["lag_h1"] - lag0, st["lag_h2"] - lag0], [st["c_own"], st["c_h1"], st["c_h2"]])

    @staticmethod
    def skew_agree(st):
        return agree([st["skew"], st["skew_h1"], st["skew_h2"]], [st["c_skew"], st["cs_h1"], st["cs_h2"]])

    def flags(self, st, lag0, skews):
        return dict(LAG=bool(self.lag_agree(st, lag0) > LAG_LIMIT_S * self.fps),
                    SKEW=bool(len(skews)) and bool(np.median(skews) > SKEW_LIMIT),
                    JITTER=bool(st["jit"] > JITTER_LIMIT_MM))

    # ---------- Gate 2 ----------
    def frozen_pose_flow(self, a, k):
        """Mean own-wrist median flow over the last 0.5 s, only where the pose moved < 5 mm and < 1 degree."""
        W = self.win
        o = np.where((csum(k["step"], W) < 0.005) & (np.degrees(csum(k["w"] * self.dt, W)) < 1.0),
                     csum(a["fo"][:, 2], W) / W, 0.0)
        o[:W] = 0
        return o

    def gate2(self, a, k, ref):
        """ref: per-rig reference (see fit_reference.py). F = rows to mask, cause = causal alarms at detection time."""
        n, W, N = len(a["p"]), self.win, self.abort_n
        v, curv, fo = np.nan_to_num(k["v"]), np.nan_to_num(k["curv"]), np.nan_to_num(a["fo"][:, 2])
        med = np.array([x if x is not None else np.inf for x in ref["flow_med"]])
        support = fo >= med[np.digitize(v, [0.8, 1.0])]         # the camera moved as it should at this speed
        F = dict(TELE=v > V_TELEPORT, FAST=(v > V_FAST) & (v <= V_TELEPORT) & ~support,
                 INNOV=(curv > ref["curv"]) & (v >= V_MIN) & (v <= V_FAST) & ~support, NAN=k["nan"],
                 LIN=np.zeros(n, bool), HOLD=np.zeros(n, bool))
        cause = {c: x.copy() for c, x in F.items()}
        lin = runlen((np.nan_to_num(k["curv"], nan=1) < EPS_LINEAR) & (np.nan_to_num(k["step"]) > 1e-5))
        on = lin >= 3
        cause["LIN"] = on
        for t in np.flatnonzero(on & ~np.r_[False, on[:-1]]):
            F["LIN"][max(0, t - 4):t + 1] = True
        F["LIN"] |= on
        h = runlen(k["same"])
        hh, cf, i = np.minimum(np.maximum(h, 1), W), np.cumsum(np.r_[0, fo]), np.arange(1, n + 1)
        run_flow = (cf[i] - cf[i - hh]) / hh
        moving, long_run = run_flow > ref["f_rest"], h >= N
        if self.hold_rule == "motion":
            long_run = long_run & moving
        elif self.hold_rule == "v2":
            long_run = long_run & ((run_flow > ref["hold_flow"]) | (ref["hold_flow"] <= 0))
        on = ((h >= 3) & moving) | long_run
        cause["HOLD"] = on
        for t in np.flatnonzero(on):
            F["HOLD"][max(0, t - min(h[t], W) + 1):t + 1] = True
        div = self.frozen_pose_flow(a, k) > ref["div_flow"]
        cause["DIVF"], F["DIVF"] = div, div.copy()
        for t in np.flatnonzero(div & ~np.r_[False, div[:-1]]):
            F["DIVF"][max(0, t - W + 1):t + 1] = True
        d = np.r_[self.dt, np.diff(a["ts"])]
        F["CLK"] = cause["CLK"] = (d <= 1e-6) | (d > 1.5 * self.dt)
        instant = np.any([cause[c] for c in ("TELE", "FAST", "INNOV", "NAN", "LIN", "CLK")], 0)
        abort = (csum(instant, W) >= N) | (cause["HOLD"] & (h >= N)) | (cause["LIN"] & (lin >= N - 1)) | div
        return dict(F=F, cause=cause, mask=np.any(list(F.values()), 0), alarm=np.any(list(cause.values()), 0), abort=abort)

    # ---------- Gate 3: exact mask of what Gate 2 raised, plus jump-and-return excursions ----------
    def final_mask(self, a, k, g):
        n, N = len(a["p"]), self.abort_n
        ex, p, c = np.zeros(n, bool), a["p"].astype(float), g["cause"]
        for x in (runlen(k["same"]), runlen(np.nan_to_num(k["curv"], nan=1) < EPS_LINEAR)):
            for t in np.flatnonzero((x >= 3) & ~np.r_[x[1:] > 0, False]):
                s = max(0, t - x[t] - 1)
                if g["mask"][s:t + 1].any() and (x[t] >= N or c["HOLD"][s:t + 1].any() or c["LIN"][s:t + 1].any()):
                    ex[s + 1:t + 1] = True
        j = np.flatnonzero(g["F"]["TELE"] | g["F"]["FAST"])
        for x, y in zip(j[:-1], j[1:]):
            if 1 < y - x <= int(3 * self.fps) and x > 0 and \
                    np.linalg.norm(p[y] - p[x - 1]) < 0.5 * np.linalg.norm(p[x:y] - p[x - 1], axis=1).max():
                ex[x:y + 1] = True
        far = np.linalg.norm(np.nan_to_num(p) - np.nanmedian(p, 0), axis=1) > 2.0
        return g["mask"] | ex | far, far

    def score(self, a, k, ref):
        g = self.gate2(a, k, ref)
        g["mask2"] = g["mask"]
        g["mask"], g["far"] = self.final_mask(a, k, g)
        return g

    def corroborated(self, g):
        """Rows that are invalid as such, or where two witness families agree within 0.5 s."""
        near = lambda b: np.convolve(b, np.ones(2 * self.win + 1), "same") > 0
        F = g["F"]
        invalid = F["NAN"] | F["HOLD"] | F["LIN"] | g["far"]
        return invalid | (near(F["TELE"] | F["FAST"] | F["INNOV"]) & near(F["DIVF"]))


def verdict(arms):
    """arms: dict(mask, corr, flags, dead_action, dead_grip, swapped) for each arm of one episode."""
    if any(x["dead_action"] or x["swapped"] or (x["mask"] & x["corr"]).mean() > SHARE_REJECT for x in arms):
        return "REJECT_RETRY"
    if any(any(x["flags"].values()) or x["dead_grip"] or x["mask"].mean() > 0.05 for x in arms):
        return "REVIEW_QUEUE"
    return "MASKED_PASS" if any(x["mask"].any() for x in arms) else "PASS"


@functools.lru_cache(None)
def engine(fps, hold_rule="v1"):
    return Engine(fps, hold_rule)


def cluster_bootstrap(num, den, cluster, B=10000, seed=20261222):
    """Ratio sum(num)/sum(den) with an episode-clustered 95% percentile interval: [ratio, low, high, num, den]."""
    d = pd.DataFrame(dict(n=np.asarray(num, float), d=np.asarray(den, float), c=np.asarray(cluster))).groupby("c").sum()
    d = d[d.d > 0]
    if not len(d):
        return [None, None, None, 0, 0]
    w = np.random.default_rng(seed).multinomial(len(d), np.ones(len(d)) / len(d), B)
    x, y = w @ d.n.values, w @ d.d.values
    r = x[y > 0] / y[y > 0]
    return [float(d.n.sum() / d.d.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)), int(d.n.sum()), int(d.d.sum())]
