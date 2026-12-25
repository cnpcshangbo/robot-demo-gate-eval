"""Round 1 tables from data/round1/*.csv. No raw data needed. Called by reproduce_tables.py."""
import json

import numpy as np
import pandas as pd

from demogate.adapter import ROOT
from demogate.gates import CAUSES, cluster_bootstrap

from .score_round1 import RULES, STEP_RULES
from .scoring import SEED

D = f"{ROOT}/data/round1"
FAULT_RULES = ("gate", "gate_motion_hold", "speed_rule", "relative_step")
FEATURES = ["corr_own", "lag_dev", "jitter_mm", "curv95_mm", "mask_share"]


def read(name):
    return pd.read_csv(f"{D}/{name}.csv", float_precision="round_trip")


def share(x, cluster):
    """Share of true values with an episode-clustered 95% interval."""
    return cluster_bootstrap(np.asarray(x, float), np.ones(len(x)), cluster) if len(x) else None


def groups(X):
    return {"A1": X[X.cohort == "A1"], "A2": X[X.cohort == "A2"]} | {r: X[X.rig == r] for r in sorted(X.rig.unique())}


def yields(arms):
    out = {}
    for g, a in groups(arms).items():
        out[g] = {}
        for x in RULES:
            n = a.rows.sum() - (0 if x == "unfiltered" else a[f"{x}.masked"].sum())
            std = [float(np.sqrt(max(0, a[f"{x}.sq_{c}"].sum() / n - (a[f"{x}.sum_{c}"].sum() / n) ** 2)) * 1000) for c in "xyz"] if n else None
            out[g][x] = dict(windows_kept=cluster_bootstrap(a[f"{x}.windows"], a.windows, a.episode), rows_masked=cluster_bootstrap(a[f"{x}.masked"], a.rows, a.episode),
                             spikes_left=[int(a[f"{x}.spikes_left"].sum()), int(a.spikes.sum())], over3_left=[int(a[f"{x}.over3_left"].sum()), int(a.over3.sum())],
                             action_std_mm=std)
    return out


def verdicts(arms):
    out = {}
    for g, a in groups(arms).items():
        e = a.groupby("episode", sort=False).agg(verdict=("verdict", "first"), v2=("verdict_motion_hold", "first"), swapped=("swapped", "max"), abort=("abort", "max"))
        eps = lambda c: int(a.episode[a[c] == 1].nunique())
        out[g] = dict(episodes=len(e), verdict=e.verdict.value_counts().to_dict(), verdict_motion_hold=e.v2.value_counts().to_dict(),
                      swapped=sorted(e.index[e.swapped == 1]), flags={x: eps(f"{x}_flag") for x in ("lag", "skew", "jitter")},
                      gripper_all_zero=eps("gripper_all_zero"), any_abort=share(e.abort, e.index))
    return out


def swap_test(arms):
    out = {}
    for g, a in groups(arms[arms.two_arm == 1]).items():
        if len(a):
            m = (a.corr_own - a.corr_other).groupby(a.episode).agg(["min", "max"])
            out[g] = dict(injected_found=share(m["min"] >= 0.30, m.index), natural_flags=share(m["max"] <= -0.30, m.index),
                          injected_found_without_natural=share((m["min"] >= 0.30)[m["max"] > -0.30], m.index[m["max"] > -0.30]))
    return out


def mixture(T, ref, mask):
    """Share of a flagged set whose image motion looks like that of an arbitrary frame, not like that of a smooth step equally fast."""
    nb = len(ref["all_frames"])
    p = lambda h: (np.array(h) + 0.5) / (sum(h) + 0.5 * nb)
    fr = [p(h) for h in ref["smooth_reference"]]
    for j in (1, 2):
        fr[j] = fr[j] if sum(ref["smooth_reference"][j]) >= 20 else fr[j - 1]
    if sum(ref["smooth_reference"][0]) < 20 or not mask.any():
        return None
    PP, v, b = np.linspace(0, 1, 201), T.v.values, T.motion_bin.values
    LL = np.log(np.outer(np.stack(fr)[np.digitize(v, [0.8, 1.0]), b], PP) + np.outer(p(ref["all_frames"])[b], 1 - PP))
    uc, ci = np.unique(T.episode.values, return_inverse=True)
    band = np.digitize(v, [0.8, 1.0, 1.5, 3.0])
    wt = np.random.default_rng(SEED).multinomial(len(uc), np.ones(len(uc)) / len(uc), 10000).astype(np.float32)
    pt, n, bs, nn = 0, 0, np.zeros(len(wt)), np.zeros(len(wt))
    for j in range(5):
        m = mask & (band == j)
        if m.any():
            Z = np.zeros((len(uc), len(PP)), np.float32)
            np.add.at(Z, ci[m], LL[m])
            q = wt @ np.bincount(ci[m], minlength=len(uc))
            pt += PP[Z.sum(0).argmax()] * m.sum()
            n += int(m.sum())
            bs += PP[(wt @ Z).argmax(1)] * q
            nn += q
    return [1 - pt / n, *map(float, np.percentile((1 - bs / np.maximum(nn, 1))[nn > 0], [2.5, 97.5])), n]


def speed_flags(name):
    with open(f"{D}/motion_reference_{name}.json") as f:
        refs = json.load(f)
    S, out = read(f"fast_steps_{name}"), {}
    for key, ref in refs.items():
        cohort, witness = key.split("|")
        T = S[(S.cohort == cohort) & (S.witness == witness)].reset_index(drop=True)
        out[key] = dict(fast_steps=len(T), genuine_fast_steps=int(T.genuine_fast.sum()), smooth_reference_steps=[sum(h) for h in ref["smooth_reference"]],
                        any_frame_low_motion=ref["frames_low_motion"] / ref["frames"])
        for x in STEP_RULES:
            f, u = T[T[x] == 1], T[T.genuine_fast == 1]
            out[key][x] = dict(flagged=len(f), episodes=int(f.episode.nunique()), low_motion=share(f.low_motion, f.episode),
                               mixture_precision=mixture(T, ref, (T[x] == 1).values), genuine_fast_flagged=share(u[x], u.episode))
    return out


def hold_alarms(name, arms):
    H, out = read(f"holds_{name}"), {}
    for g, a in groups(arms).items():
        h = H[H.episode.isin(a.episode)]
        out[g] = dict(events=len(h), wrist_moving=share(h.wrist_moving, h.episode), median_s=float(h.seconds.median()) if len(h) else None,
                      rows_masked_by={c: int(a[f"mask_{c}"].sum()) for c in CAUSES})
    return out


def auc(y, x):
    r, n1 = pd.Series(x).rank().values, y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cv_logistic(Z, y, g):
    """5-fold by episode, L2 logistic regression (C = 1) on standardised features."""
    fold = {c: i % 5 for i, c in enumerate(np.random.default_rng(SEED).permutation(np.unique(g)))}
    k, out = np.array([fold[c] for c in g]), np.zeros(len(y))
    for f in range(5):
        a = k != f
        if a.all():
            continue
        X = np.c_[(Z - Z[a].mean(0)) / (Z[a].std(0) + 1e-9), np.ones(len(Z))]
        w, reg = np.zeros(X.shape[1]), np.r_[np.ones(Z.shape[1]), 1e-6]
        for _ in range(30):
            p = 1 / (1 + np.exp(-np.clip(X[a] @ w, -30, 30)))
            w = w - np.linalg.solve((X[a] * (p * (1 - p))[:, None]).T @ X[a] + np.diag(reg), X[a].T @ (p - y[a]) + reg * w)
        out[~a] = X[~a] @ w
    return out


def auc_interval(y, score, g):
    u, gi = np.unique(g, return_inverse=True)
    W = np.random.default_rng(SEED).multinomial(len(u), np.ones(len(u)) / len(u), 10000).astype(np.float32)
    uq, inv = np.unique(score, return_inverse=True)
    M1, M0 = np.zeros((len(u), len(uq)), np.float32), np.zeros((len(u), len(uq)), np.float32)
    np.add.at(M1, (gi, inv), y)
    np.add.at(M0, (gi, inv), 1 - y)
    p1, p0 = W @ M1, W @ M0
    b = (p1 * (np.cumsum(p0, 1) - 0.5 * p0)).sum(1) / (p1.sum(1) * p0.sum(1))
    return [auc(y, score), *map(float, np.percentile(b, [2.5, 97.5]))]


def smallest_dose(curve, level):
    """Smallest dose from which recall stays at or above the level."""
    out = None
    for d in sorted(curve, reverse=True):
        if curve[d][0] is not None and curve[d][0] >= level:
            out = d
        else:
            break
    return out


def faults_table(X):
    K = X[X.fault == "clean"]
    out = dict(segments=len(K), episodes=int(K.episode.nunique()), no_segment=int((X.fault == "no_segment").sum()))
    sec = (K.rows / K.fps).sum()
    out["clean"] = dict(minutes=float(sec / 60), lag_flag=share(K.lag_flag, K.episode), lag_assessable=share(K.lag_agree.notna(), K.episode),
                        abort=share(K.abort, K.episode), abort_motion_hold=share(K.abort_motion_hold, K.episode))
    for x in FAULT_RULES:
        on = int(K[f"onsets.{x}"].sum())
        out["clean"][x] = dict(segments_with_alarm=share(K[f"any.{x}"], K.episode), onsets=on, seconds_per_alarm=float(sec / max(1, on)))
    for f in ("step", "burst", "hold"):
        out[f] = {}
        for x in FAULT_RULES:
            r = {d: share(y[f"found.{x}"], y.episode) for d, y in X[X.fault == f].groupby("dose")}
            out[f][x] = dict(found={f"{d:g}": q for d, q in r.items()}, smallest_dose_80=smallest_dose(r, 0.8), smallest_dose_90=smallest_dose(r, 0.9))
    h = X[(X.fault == "hold") & ((X.err_mm >= 5) | (X.err_deg >= 2))]
    out["hold"]["pose_error_at_least_5mm_or_2deg"] = {f"{d:g}": {x: share(y[f"found.{x}"], y.episode) for x in FAULT_RULES[:2]} for d, y in h.groupby("dose")}
    r = {d: share(y.lag_flag, y.episode) for d, y in X[X.fault == "lag"].groupby("dose")}
    out["lag"] = dict(found={f"{d:g}": q for d, q in r.items()}, smallest_dose_80=smallest_dose(r, 0.8))
    out["static_offset_auc"], K = {}, K.set_index("id")
    for f in ("he_t", "he_r", "tri_t", "tri_r"):
        for d, q in X[X.fault == f].groupby("dose"):
            k = K.loc[q.id]
            Z = np.r_[k[FEATURES].values, q[FEATURES].values].astype(float)
            Z = np.where(np.isfinite(Z), Z, np.nanmedian(Z, 0))
            y, g = np.r_[np.zeros(len(q)), np.ones(len(q))], np.r_[k.episode.values, q.episode.values]
            out["static_offset_auc"][f"{f}|{d:g}"] = auc_interval(y, cv_logistic(Z, y, g), g)
    return out


def analyze(pool):
    main, screen, F = read("arms_main"), read("arms_screen"), read("faults")
    ledger = {}
    for name in ("main", "screen"):
        L = read(f"ledger_{name}")
        L["episode"] = L.id.str.rsplit("/", n=1).str[0]
        ledger[name] = {f"{c}|{d}": dict(rows=len(x), episodes=int(x.episode.nunique())) for (c, d), x in L.groupby(["cohort", "defect"])}
    return dict(yields=yields(main), verdicts=verdicts(main), swap=swap_test(main), swap_screen=swap_test(screen), speed_flags=speed_flags("main"), speed_flags_screen=speed_flags("screen"),
                holds=hold_alarms("main", main), holds_screen=hold_alarms("screen", screen), faults=dict(zip(groups(F), pool.map(faults_table, groups(F).values(), chunksize=1))), ledger=ledger)
