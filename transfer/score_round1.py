"""Round 1 scoring. Needs the downloaded parquet files and the extracted optical flow (see run_from_raw.sh).

usage: python -m transfer.score_round1 main|screen|faults [workers]
Writes compact CSV files to data/round1/; transfer/analyze_round1.py turns them into the tables.
"""
import sys
import time
import warnings
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from demogate.adapter import config, episode_rows, flow_file, load_episode
from demogate.gates import (CAUSES, JITTER_LIMIT_MM, LAG_LIMIT_S, SKEW_LIMIT, V_MIN, V_TELEPORT, WINDOW, bad_targets, dead, engine,
                            events, isolated_spikes, relative_step_rule, runlen, speed_rule, verdict, wide, windows)

from .scoring import clean_segment, cut, hold, load_json, onsets, pose_error, rng, swapped, unit, write_csv

warnings.filterwarnings("ignore")
REF = load_json("round1/rig_reference.json")
# declared secondary variants: the second-difference limit scaled to the frame rate; empty flow bands filled from 0.3-0.6 m/s
REF_ACCEL = {r: dict(x, curv=max(0.020, x["curv"]) * (30 / x["fps"]) ** 2) for r, x in REF.items()}
REF_SUPPORT = {r: dict(x, flow_med=[y if y is not None else x["flow_mid_med"] for y in x["flow_med"]]) for r, x in REF.items()}
RULES = ("unfiltered", "delete_episode", "speed_rule", "relative_step", "gate", "gate_motion_hold", "gate_accel_scaled", "gate_support_fallback")
STEP_RULES = ("speed_rule", "relative_step", "gate", "gate_accel_scaled", "gate_support_fallback")


def score_arm(a):
    E, Eh = engine(a["fps"]), engine(a["fps"], "motion")
    k, n, ref = E.kin(a), len(a["p"]), REF[a["rig"]]
    g, gh = E.score(a, k, ref), Eh.score(a, k, ref)
    ga, gs = E.score(a, k, REF_ACCEL[a["rig"]]), E.score(a, k, REF_SUPPORT[a["rig"]])
    st = E.stats(a, k)
    skews = [E.skew_agree(E.stats(a, k, s, e, skew=True)) for s, e in E.blocks(n)]
    skews = [x for x in skews if x == x]
    lag0, two = ref["lag0"][a["arm"]], int(2 * a["fps"])
    mask = dict(unfiltered=np.zeros(n, bool), speed_rule=speed_rule(k, a["fps"]), relative_step=relative_step_rule(k), gate=g["mask"],
                gate_motion_hold=gh["mask"], gate_accel_scaled=ga["mask"], gate_support_fallback=gs["mask"])
    return dict(a=a, k=k, n=n, g=g, gh=gh, st=st, skews=skews, mask=mask, spike=isolated_spikes(k), flags=E.flags(st, lag0, skews),
                lag_net=st["lag"] - lag0, lag_agree=E.lag_agree(st, lag0), dead_action=dead(a["act"]), dead_grip=dead(a["grip"]),
                dead_action_2s=dead(a["act"], 0, two), dead_grip_2s=dead(a["grip"], 0, two),
                corr=E.corroborated(g), corr_h=Eh.corroborated(gh))


def score_episode(r):
    O = [score_arm(a) for a in load_episode(r)]
    E, sw = engine(r.fps), swapped([o["st"] for o in O])
    pack = lambda m, c: [dict(mask=o["mask"][m], corr=o[c], flags=o["flags"], dead_action=o["dead_action"], dead_grip=o["dead_grip"], swapped=sw) for o in O]
    v, vh = verdict(pack("gate", "corr")), verdict(pack("gate_motion_hold", "corr_h"))
    any_bad = any(o["mask"]["gate"].any() for o in O)
    arms, holds, ledger, steps = [], [], [], []
    for o in O:
        a, k, n, F, cause = o["a"], o["k"], o["n"], o["g"]["F"], o["g"]["cause"]
        speed = np.nan_to_num(k["v"])
        ref_win = windows(bad_targets(speed > V_TELEPORT), 0, False)
        row = dict(id=a["id"], episode=a["epid"], rig=a["rig"], cohort=a["cohort"], arm=a["arm"], two_arm=a["two_arm"], fps=a["fps"], rows=n,
                   windows=int(ref_win.sum()), spikes=int(o["spike"].sum()), over3=int((speed > V_TELEPORT).sum()), verdict=v, verdict_motion_hold=vh,
                   swapped=sw, corr_own=o["st"]["c_own"], corr_other=o["st"]["c_oth"], lag_agree=o["lag_agree"], lag_flag=o["flags"]["LAG"],
                   skew_flag=o["flags"]["SKEW"], jitter_flag=o["flags"]["JITTER"], gripper_all_zero=o["dead_grip"],
                   gripper_zero_2s=o["dead_grip_2s"], action_zero_2s=o["dead_action_2s"], abort=bool(o["g"]["abort"].any()),
                   abort_motion_hold=bool(o["gh"]["abort"].any()))
        for c in CAUSES:
            row[f"mask_{c}"], row[f"alarm_{c}"] = int(F[c].sum()), int(cause[c].sum())
        for x in RULES:
            t = np.full(n, any_bad) if x == "delete_episode" else o["mask"][x] if x == "unfiltered" else wide(o["mask"][x])
            w = windows(t)
            used = (np.convolve(w.astype(int), np.ones(WINDOW, int)) > 0) & ~t
            y = a["act"][~t]
            row |= {f"{x}.windows": int((w & ref_win).sum()), f"{x}.masked": int(t.sum()), f"{x}.spikes_left": int((used & o["spike"]).sum()),
                    f"{x}.over3_left": int((used & (speed > V_TELEPORT)).sum())}
            row |= {f"{x}.sum_{c}": float(y[:, j].sum()) for j, c in enumerate("xyz")} | {f"{x}.sq_{c}": float((y[:, j] ** 2).sum()) for j, c in enumerate("xyz")}
        arms.append(row)
        h, rest = runlen(k["same"]), REF[a["rig"]]["f_rest"]
        for s, e in events(cause["HOLD"], 0):
            s0 = max(1, s - int(h[s]) + 1)
            f = a["fo"][s0:e, 2]
            w = float(np.nanmean(f)) if np.isfinite(f).any() else 0.0
            holds.append(dict(episode=a["epid"], rig=a["rig"], cohort=a["cohort"], id=a["id"], first=s0, end=e, wrist_moving=w > rest, seconds=(e - s0) / a["fps"]))
        ledger += ledger_rows(o, r, E, sw)
        pose_only = F["HOLD"] | F["DIVF"] | F["LIN"]
        smooth = np.nan_to_num(np.fmax(k["curv"], np.r_[k["curv"][1:], np.nan]), nan=1) < 0.005
        d = dict(episode=a["epid"], rig=a["rig"], cohort=a["cohort"], id=a["id"], row=np.arange(n), v=k["v"], smooth=smooth, spike=o["spike"])
        d |= {x: o["mask"][x] & ~pose_only if x.startswith("gate") else o["mask"][x] for x in STEP_RULES}
        d |= dict(wrist=a["fo"][:, 4], scene=a["scene"] if a["scene"] is not None else np.nan)
        steps.append(pd.DataFrame(d))
    return arms, holds, ledger, pd.concat(steps)


def ledger_rows(o, r, E, sw):
    """Rule-based defect candidates of one arm (protocol, section 7)."""
    a, k, n, st, F, out = o["a"], o["k"], o["n"], o["st"], o["g"]["F"], []
    v, step, p, ref = np.nan_to_num(k["v"]), k["step"], a["p"], REF[a["rig"]]

    def add(kind, s, e, note):
        out.append(dict(cohort=a["cohort"], id=a["id"], defect=kind, first=int(s), last=int(e), seconds=round((e - s + 1) / a["fps"], 2), note=note))
    if sw:
        add("swapped L/R cameras", 0, n - 1, f"own {st['c_own']:.2f} other {st['c_oth']:.2f}")
    h = runlen(k["same"])
    for e in np.flatnonzero((h >= E.abort_n) & ~np.r_[h[1:] > 0, False]):
        s = e - h[e] + 1
        f = float(np.nanmean(a["fo"][s:e + 1, 2]))
        add("frozen pose while camera moves" if f > ref["f_rest"] else "identical pose readings, camera still", s, e,
            f"wrist flow {f:.2f} px, rest limit {ref['f_rest']:.2f}")
    flow = lambda cam: np.load(flow_file(r.rig, r.session, r.episode, cam))
    m = np.r_[np.nan, flow(config(a["rig"])["arms"][a["arm"]]["own"])["mad"]][:n]
    fz = runlen((np.r_[m, np.full(n - len(m), np.nan)] < 0.02) & (v > 0.1))
    for e in np.flatnonzero((fz >= 3) & ~np.r_[fz[1:] > 0, False]):
        add("frozen video while pose moves", e - fz[e] + 1, e, "image difference < 0.02 grey levels")
    if a["arm"] == "arm1":
        d = np.diff(a["ts"])
        b = np.flatnonzero((d <= 1e-6) | (d > 1.5 / a["fps"]))
        if len(b):
            add("timestamp duplicate, reversal or gap", b[0], b[-1] + 1, f"{len(b)} intervals")
        for c in r.cams.split("|"):
            z = flow(c)
            if z["decoded"] != z["expected"]:
                add("video/pose frame count mismatch", 0, n - 1, f"{c}: decoded {int(z['decoded'])}, expected {int(z['expected'])}")
    ms = 1000 / a["fps"]
    if o["flags"]["LAG"]:
        add("camera-pose lag", 0, n - 1, f"{o['lag_net'] * ms:.0f} ms from rig reference, agreed {o['lag_agree'] * ms:.0f} ms")
    if o["flags"]["SKEW"]:
        add("camera-pose clock rate difference", 0, n - 1, f"median agreed skew {np.median(o['skews']) * 100:.1f}%")
    if o["flags"]["JITTER"]:
        add("pose jitter at rest", 0, n - 1, f"{st['jit']:.2f} mm")
    if o["dead_grip"]:
        add("gripper channel all zero", 0, n - 1, "")
    j, used = np.flatnonzero(F["TELE"] | F["FAST"] | o["spike"]), np.zeros(n, bool)
    for x, y in zip(j[:-1], j[1:]):
        if 1 <= y - x <= 3 * a["fps"] and x > 0:
            far = np.linalg.norm(p[x:y] - p[x - 1], axis=1).max()
            if np.linalg.norm(p[y] - p[x - 1]) < 0.5 * far and far >= 0.02:
                add("tracking snap-back", x, y, f"excursion {far * 1000:.0f} mm")
                used[x:y + 1] = True
    for s, e in events(F["TELE"] | (o["spike"] & (v > V_MIN)), 2):
        if not used[s:e].any():
            add("pose jump without return", s, e - 1, f"largest step {np.nanmax(step[s:e]) * 1000:.0f} mm = {v[s:e].max():.1f} m/s")
    return out


# ---------- image-motion check of the speed-type flags ----------
RANK_EDGES = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .975, 1.0000001])
SPEED_BANDS = ((0.6, 0.8), (0.8, 1.0), (1.0, 1.5))


def motion_check(T, witness):
    """One cohort. Returns the steps above 0.6 m/s with their witness bin, and the reference histograms of the mixture estimate."""
    T = T[T.v.notna() & T[witness].notna()].reset_index(drop=True)
    if not len(T):
        return None
    s, v, nb = T[witness], T.v.values, len(RANK_EDGES) - 1
    bins = np.digitize(s.groupby(T.rig).rank(pct=True), RANK_EDGES) - 1
    hist = lambda m: np.bincount(bins[m], minlength=nb).tolist()
    smooth = T.smooth.values
    ref = [smooth & (v > lo) & (v <= hi) for lo, hi in SPEED_BANDS]
    mid = T[(T.v > 0.3) & (T.v <= 0.6) & T.smooth]
    mid = mid if len(mid) >= 20 else T[(T.v > 0.3) & (T.v <= 0.6)]
    q = mid.groupby("rig")[witness]
    low = (s < T.rig.map(q.quantile(0.1))).values
    genuine = (s >= T.rig.map(q.median())).values & (v > V_MIN) & (v <= V_TELEPORT) & ~T.spike.values
    fast = v > V_MIN
    keep = T.loc[fast, ["cohort", "episode", "id", "row", "v", *STEP_RULES]].assign(
        witness=witness, image_motion_px=s[fast], motion_bin=bins[fast], low_motion=low[fast], genuine_fast=genuine[fast])
    return keep, dict(frames=len(T), all_frames=hist(np.ones(len(T), bool)), smooth_reference=[hist(m) for m in ref],
                      frames_low_motion=int(low.sum()), mid_steps=len(mid))


# ---------- injected faults ----------
def evaluate(E, Eh, b, full=False, skew=False):
    k, ref = E.kin(b), REF[b["rig"]]
    g, gh = E.score(b, k, ref), Eh.score(b, k, ref)
    o = dict(alarm=dict(gate=g["alarm"], gate_motion_hold=gh["alarm"], speed_rule=np.nan_to_num(k["v"]) > V_MIN, relative_step=relative_step_rule(k)),
             mask=dict(gate=g["mask"], gate_motion_hold=gh["mask"]), abort=g["abort"], abort_h=gh["abort"], cause=g["cause"])
    if full:
        st, lag0 = E.stats(b, k, skew=skew), ref["lag0"][b["arm"]]
        lag, sk = E.lag_agree(st, lag0), E.skew_agree(st) if skew else np.nan
        o["row"] = dict(abort=bool(g["abort"].any()), abort_motion_hold=bool(gh["abort"].any()), mask_share=float(g["mask"].mean()), lag_agree=lag,
                        lag_flag=bool(lag > LAG_LIMIT_S * b["fps"]), skew_flag=bool(sk > SKEW_LIMIT), jitter_flag=bool(st["jit"] > JITTER_LIMIT_MM),
                        lag_dev=abs(st["lag"] - lag0), corr_own=st["c_own"], jitter_mm=st["jit"], curv95_mm=st["cv95"])
    return o


def inject(r):
    out = []
    for a in load_episode(r):
        E, Eh, name = engine(a["fps"]), engine(a["fps"], "motion"), a["id"]
        k = E.kin(a)
        base = dict(id=name, episode=a["epid"], rig=a["rig"], cohort=a["cohort"])
        z = clean_segment(E, a, k, isolated_spikes(k))
        if z is None:
            out.append(dict(base, fault="no_segment"))
            continue
        s, e = z
        b0, n = cut(a, s, e), e - s
        base |= dict(fps=a["fps"], rows=n)
        c0 = evaluate(E, Eh, b0, True, True)
        out.append(dict(base, fault="clean", dose=0.0, **c0["row"], **{f"any.{x}": bool(y.any()) for x, y in c0["alarm"].items()},
                        **{f"onsets.{x}": onsets(y) for x, y in c0["alarm"].items()}, causes="+".join(c for c in CAUSES if c0["cause"][c].any())))
        q0, lo, hi = Rotation.from_quat(b0["q"]), int(2 * a["fps"]), n - int(4 * a["fps"])

        def detect(b, x, y, fault, dose, **extra):
            """New alarms only: the unmodified copy must be silent on the same rows."""
            o, u, t = evaluate(E, Eh, b), slice(x, min(n, y + 3)), slice(x, y)
            cover = {f"rows_masked.{c}": float(wide(m)[t].mean()) for c, m in (*o["mask"].items(), *((c, o["alarm"][c]) for c in ("speed_rule", "relative_step")))}
            out.append(dict(base, fault=fault, dose=float(dose), start=x, length=y - x,
                            **{f"found.{c}": bool((m & ~c0["alarm"][c])[u].any()) for c, m in o["alarm"].items()},
                            already_alarmed=bool(c0["alarm"]["gate"][u].any()), **cover, **extra))

        for d in (10, 25, 50, 100):
            g = rng("step", d, name)
            x = int(g.integers(lo, hi))
            b = dict(b0, p=b0["p"].copy())
            b["p"][x:] += unit(g) * d * 1e-3
            detect(b, x, x + 1, "step", d)
            g = rng("burst", d, name)
            x = int(g.integers(lo, hi))
            b = dict(b0, p=b0["p"].copy())
            b["p"][x:x + 5] += np.stack([unit(g) for _ in range(5)]) * d * 1e-3
            detect(b, x, x + 5, "burst", d)
        for d in (0.15, 0.30, 1.0, 3.0):
            L, g = max(1, int(np.floor(d * a["fps"] + 0.5))), rng("hold", d, name)
            x = int(g.integers(lo, hi))
            y = min(n, x + L)
            b = hold(b0, x, y)
            detect(b, x, y, "hold", d, **pose_error(b, b0, x, y))
        for d in (1, 2, 4, 6):
            sign = 1 if e + d <= len(a["p"]) else -1
            j = np.clip(np.arange(s, e) + sign * d, 0, len(a["p"]) - 1)
            out.append(dict(base, fault="lag", dose=float(d), **evaluate(E, Eh, dict(b0, fo=a["fo"][j], fx=a["fx"][j]), True, True)["row"]))
        for fault, doses in (("he_t", (10, 25, 50, 100)), ("he_r", (1, 3, 5)), ("tri_t", (10, 25, 50, 100)), ("tri_r", (1, 3, 5))):
            for d in doses:     # constant offsets: hand-eye (he) and tripod (tri), translation in mm, rotation in degrees
                u, b = unit(rng(fault, d, name)), dict(b0)
                if fault == "he_t":
                    b["p"] = b0["p"] + q0.apply(u * d * 1e-3)
                elif fault == "he_r":
                    b["q"] = (q0 * Rotation.from_rotvec(u * np.radians(d))).as_quat()
                elif fault == "tri_t":
                    b["p"] = b0["p"] + u * d * 1e-3
                else:
                    Q = Rotation.from_rotvec(u * np.radians(d))
                    b["p"], b["q"] = Q.apply(b0["p"]), (Q * q0).as_quat()
                out.append(dict(base, fault=fault, dose=float(d), **evaluate(E, Eh, b, True)["row"]))
    return out


if __name__ == "__main__":
    what, workers = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
    files = ("round1/manifest_screen_scored.csv", "round1/streams_screen_scored.csv") if what == "screen" else ("round1/manifest.csv", "round1/streams.csv")
    R = [SimpleNamespace(**d) for d in episode_rows(*files).to_dict("records") if d["role"] != "cal"]
    R.sort(key=lambda r: -r.length)
    t = time.time()
    with Pool(workers) as p:
        X = p.map(inject if what == "faults" else score_episode, R, chunksize=1)
    if what == "faults":
        write_csv(sorted((y for x in X for y in x), key=lambda y: (y["id"], y["fault"], y.get("dose", 0))), "round1/faults.csv", digits=15)
    else:
        by_id = lambda i: sorted((y for x in X for y in x[i]), key=lambda y: y["id"])
        write_csv(by_id(0), f"round1/arms_{what}.csv")
        write_csv(by_id(1), f"round1/holds_{what}.csv")
        write_csv(by_id(2), f"round1/ledger_{what}.csv")
        T, keep, hists = pd.concat([x[3] for x in X]).sort_values(["id", "row"]), [], {}
        for cohort, Y in T.groupby("cohort"):
            for witness in ("scene", "wrist"):
                z = motion_check(Y, witness)
                if z:
                    keep.append(z[0])
                    hists[f"{cohort}|{witness}"] = z[1]
        write_csv(pd.concat(keep), f"round1/fast_steps_{what}.csv")
        import json
        from demogate.adapter import ROOT
        with open(f"{ROOT}/data/round1/motion_reference_{what}.json", "w") as f:
            json.dump(hists, f, indent=1)
    print(what, len(R), "episodes", round(time.time() - t), "s")
