"""Round 2 scoring: the original rules and the revised rules on the same 120 fresh episodes.

usage: python -m transfer.score_round2 [workers]        writes CSV files to data/round2/
"""
import sys
import time
import warnings
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import pandas as pd

from demogate.adapter import episode_rows, load_episode
from demogate.gates import V_MIN, V_TELEPORT, bad_targets, dead, engine, isolated_spikes, verdict, wide, windows

from .scoring import clean_segment, cut, hold, load_json, onsets, pose_error, rng, swapped, unit, write_csv

warnings.filterwarnings("ignore")
REF = dict(original=load_json("round1/rig_reference.json"), revised=load_json("round2/rig_reference.json"))
HOLD_RULE = dict(original="v1", revised="v2")
VERSIONS = tuple(REF)


def score_episode(r):
    A = load_episode(r)
    E = engine(r.fps)
    G = {v: engine(r.fps, HOLD_RULE[v]) for v in VERSIONS}
    K = [E.kin(a) for a in A]
    S = [E.stats(a, k) for a, k in zip(A, K)]
    natural, idle, n = swapped(S), REF["revised"][r.rig]["grip_idle_value"], len(A[0]["p"])
    arms, clean, faults, steps, packs = [], [], [], [], {v: [] for v in VERSIONS}
    for a, k, st in zip(A, K, S):
        base, ref = dict(id=a["id"], episode=a["epid"], rig=a["rig"], cohort=a["cohort"], fps=a["fps"]), {v: REF[v][a["rig"]] for v in VERSIONS}
        g = {v: G[v].score(a, k, ref[v]) for v in VERSIONS}
        sk = [E.skew_agree(E.stats(a, k, s, e, skew=True)) for s, e in E.blocks(n)]
        flags = E.flags(st, ref["original"]["lag0"][a["arm"]], [x for x in sk if x == x])
        is_dead = dead(a["grip"])
        is_idle = idle is not None and bool(np.all(np.abs(a["grip"] - idle) < 1e-9))
        dead_grip = dict(original=is_dead, revised=is_dead and not is_idle)
        spike, speed = isolated_spikes(k), np.nan_to_num(k["v"])
        w0 = windows(bad_targets(speed > V_TELEPORT), 0, False)
        travel = np.convolve(np.nan_to_num(k["step"]), np.ones(11), "same")     # path of the gripper within +-5 rows
        moving = travel > 0.005
        row = dict(base, rows=n, moving_rows=int(moving.sum()), moving_rows_repeated=int((moving & k["same"]).sum()), windows=int(w0.sum()), spikes=int(spike.sum()), gripper_all_zero=bool(np.all(np.abs(a["grip"]) < 1e-9)),
                   corr_own=st["c_own"], corr_other=st["c_oth"])
        d = pd.DataFrame(dict(base, row=np.arange(n), v=speed, wrist=a["fo"][:, 4], spike=spike,
                              smooth=np.nan_to_num(np.fmax(k["curv"], np.r_[k["curv"][1:], np.nan]), nan=1) < 0.005))
        for v in VERSIONS:
            c = g[v]["cause"]
            d[v] = c["TELE"] | c["FAST"] | c["INNOV"]
            row |= {f"{v}.windows": int((windows(wide(g[v]["mask"])) & w0).sum()), f"{v}.gripper_dead": bool(dead_grip[v]),
                    f"{v}.spikes_masked": int((spike & g[v]["mask"]).sum())}
            packs[v].append(dict(mask=g[v]["mask"], corr=G[v].corroborated(g[v]), flags=flags, dead_action=dead(a["act"]), dead_grip=dead_grip[v], swapped=natural))
        arms.append(row)
        steps.append(d)
        z = clean_segment(E, a, k, spike)
        if z is None:
            continue
        b0, m = cut(a, *z), z[1] - z[0]
        k0 = E.kin(b0)
        C = {v: G[v].gate2(b0, k0, ref[v]) for v in VERSIONS}
        clean.append(dict(base, rows=m, **{f"{v}.any": bool(C[v]["alarm"].any()) for v in VERSIONS}, **{f"{v}.abort": bool(C[v]["abort"].any()) for v in VERSIONS},
                          **{f"{v}.onsets": onsets(C[v]["alarm"]) for v in VERSIONS},
                          **{f"{v}.causes": "+".join(c for c, x in C[v]["cause"].items() if x.any()) for v in VERSIONS}))
        lo, hi = int(2 * a["fps"]), m - int(4 * a["fps"])

        def detect(b, x, y, fault, dose, **extra):
            kb, u = E.kin(b), slice(x, min(m, y + 3))
            faults.append(dict(base, fault=fault, dose=float(dose),
                               **{f"{v}.found": bool((G[v].gate2(b, kb, ref[v])["alarm"] & ~C[v]["alarm"])[u].any()) for v in VERSIONS}, **extra))
        for dose in (0.3, 1.0, 3.0):
            L = max(1, int(np.floor(dose * a["fps"] + 0.5)))
            for j in range(4):      # four seeded onsets per arm-episode
                x = int(rng("a2hold", dose, j, a["id"]).integers(lo, hi))
                y = min(m, x + L)
                b = hold(b0, x, y)
                detect(b, x, y, "hold", dose, **pose_error(b, b0, x, y))
        for dose in (25, 50, 100):
            q = rng("a2burst", dose, a["id"])
            x = int(q.integers(lo, hi))
            b = dict(b0, p=b0["p"].copy())
            b["p"][x:x + 5] += np.stack([unit(q) for _ in range(5)]) * dose * 1e-3
            detect(b, x, x + 5, "burst", dose)
    ep = dict(episode=A[0]["epid"], rig=r.rig, cohort=r.cohort, two_arm=len(A) == 2, swapped=natural, injected_swap_found=swapped(S, -1),
              **{f"verdict.{v}": verdict(packs[v]) for v in VERSIONS})
    return ep, arms, clean, faults, pd.concat(steps)


def fast_steps(T):
    """Steps above 0.6 m/s with the wrist-flow comparison against smooth 0.3-0.6 m/s steps of the same rig."""
    out = []
    for _, t in T.groupby("rig"):
        mid = t.wrist[t.smooth & (t.v > 0.3) & (t.v <= 0.6)]
        q10, q50 = (mid.quantile(0.1), mid.median()) if len(mid) >= 20 else (np.nan, np.nan)
        f = t[t.v > V_MIN]
        out.append(f[["cohort", "rig", "episode", "id", "row", "v", *VERSIONS]].assign(
            image_motion_px=f.wrist, low_motion=f.wrist < q10, genuine_fast=(f.v <= V_TELEPORT) & ~f.spike & (f.wrist >= q50)))
    return pd.concat(out)


if __name__ == "__main__":
    R = [SimpleNamespace(**d) for d in episode_rows("round2/manifest.csv", "round2/streams.csv").to_dict("records")]
    R.sort(key=lambda r: -r.length)
    t = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        X = sorted(p.map(score_episode, R, chunksize=1), key=lambda x: x[0]["episode"])
    write_csv([x[0] for x in X], "round2/episodes.csv")
    for i, name in ((1, "arms"), (2, "clean_segments"), (3, "faults")):
        write_csv([y for x in X for y in x[i]], f"round2/{name}.csv")
    write_csv(fast_steps(pd.concat([x[4] for x in X])), "round2/fast_steps.csv")
    print(len(R), "episodes", round(time.time() - t), "s")
