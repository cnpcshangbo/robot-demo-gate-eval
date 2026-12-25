"""Round 2 tables from data/round2/*.csv: original rules beside revised rules. Called by reproduce_tables.py."""
import pandas as pd

from demogate.adapter import ROOT
from demogate.gates import cluster_bootstrap

from .analyze_round1 import share

VERSIONS = ("original", "revised")


def analyze():
    X = {n: pd.read_csv(f"{ROOT}/data/round2/{n}.csv") for n in ("arms", "clean_segments", "faults", "fast_steps", "episodes")}
    A, out = X["arms"], {}
    pick = {"all": lambda d: d, "A1": lambda d: d[d.cohort == "A1"], "A2": lambda d: d[d.cohort == "A2"]}
    pick |= {r: (lambda d, r=r: d[d.rig == r]) for r in sorted(A.rig.unique())}
    for g, f in pick.items():
        a, c, e = f(A), f(X["clean_segments"]), f(X["episodes"])
        h, s = f(X["faults"]), f(X["fast_steps"])
        s = s[s.image_motion_px.notna()]
        sec = (c.rows / c.fps).sum()
        q = dict(episodes=len(e), arm_episodes=len(a), clean_segments=len(c), minutes=float(sec / 60))
        for v in VERSIONS:
            on, fl, u = int(c[f"{v}.onsets"].sum()), s[s[v] == 1], s[s.genuine_fast == 1]
            hold = h[(h.fault == "hold") & ((h.err_mm >= 5) | (h.err_deg >= 2))]
            q[v] = dict(windows_kept=cluster_bootstrap(a[f"{v}.windows"], a.windows, a.episode), clean_segments_with_alarm=share(c[f"{v}.any"], c.episode),
                        clean_segments_with_abort=share(c[f"{v}.abort"], c.episode), onsets=on, seconds_per_alarm=float(sec / max(1, on)),
                        causes=c[f"{v}.causes"].dropna().value_counts().to_dict(), verdict=e[f"verdict.{v}"].value_counts().to_dict(),
                        hold_found_pose_error_at_least_5mm_or_2deg={f"{d:g}": share(y[f"{v}.found"], y.episode) for d, y in hold.groupby("dose")},
                        burst_found={f"{d:g}": share(y[f"{v}.found"], y.episode) for d, y in h[h.fault == "burst"].groupby("dose")},
                        speed_flags=dict(flagged=len(fl), episodes=int(fl.episode.nunique()), low_motion=share(fl.low_motion, fl.episode),
                                         genuine_fast_steps=len(u), genuine_fast_flagged=share(u[v], u.episode)),
                        spikes_masked=[int(a[f"{v}.spikes_masked"].sum()), int(a.spikes.sum())], gripper_dead=sorted(a.id[a[f"{v}.gripper_dead"] == 1]))
        b = e[e.two_arm == 1]
        if len(b):
            k = b[b.swapped == 0]
            q["swap"] = dict(natural=sorted(b.episode[b.swapped == 1]), injected_found_all=share(b.injected_swap_found, b.episode),
                             injected_found_without_natural=share(k.injected_swap_found, k.episode))
        out[g] = q
    return out
