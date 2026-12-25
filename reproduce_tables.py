"""Rebuilds every table from the CSV and JSON files in data/. No raw recordings, GPU or network needed; about 15 s on 8 cores.

usage: python reproduce_tables.py [--out results] [--workers 8]
1. recomputes all tables, 2. compares them with every shipped file in results/, 3. checks that every headline number appears in README.md,
4. writes the tables to the output folder. Exit code 1 if anything differs or a shipped result file is missing.
"""
import argparse
import json
import math
import os
import re
import sys
from multiprocessing import Pool

import pandas as pd

from closedloop import analyze as closedloop
from demogate.adapter import ROOT, config_lines
from transfer import analyze_round1, analyze_round2
from transfer.scoring import load_json

RIGS = ("fastumi_dual", "fastumi_single", "droid", "sailor", "aloha", "yam")
DEFECT = {"clean": "Clean", "D1": "Spikes", "D2": "Frozen pose", "D3": "Late camera, 160 ms", "D4a": "Knocked camera", "D4b": "Swapped arms", "D5": "Mixed"}
ARM = dict(oracle="No filter", naive="No filter", quantile="Quantile scaling + clip", argus="Relative step mask", delete="Delete flagged episodes", gate="Gate mask",
           gate_canary="Gate mask + mount check")


def pct(x, digits=1):
    if x is None or x[0] is None:
        return "n/a"
    return f"{100 * x[0]:.{digits}f}% [{100 * x[1]:.{digits}f}, {100 * x[2]:.{digits}f}]"


def of(x):
    return "n/a" if x is None or x[0] is None else f"{pct(x)} ({x[3]:,} of {x[4]:,})"


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows]) + "\n"


def cell_name(c):
    d, arm = c.split("|")
    kind, dose = d.partition("_")[::2]
    return f"{DEFECT[kind]}{f', {dose}% of episodes' if dose else ''}", ARM[arm]


def swapped_episodes():
    """Every episode whose left and right wrist cameras fit the other arm's pose better."""
    out = []
    for test, path in (("round 1", "round1/arms_main"), ("screen", "round1/arms_screen"), ("round 2", "round2/arms")):
        A = pd.read_csv(f"{ROOT}/data/{path}.csv")
        A["margin"] = A.corr_other - A.corr_own
        for e, a in A.groupby("episode"):
            if len(a) == 2 and (a.margin >= 0.30).all():
                rig, task, number = e.split("/")
                a = a.sort_values("id")
                out.append(dict(test=test, repo="IPEC-COMMUNITY/FastUMI_100k_lerobot", folder="dual_arm", task=task, episode=int(number),
                                **{f"{arm}_corr_{w}_camera": round(x, 3) for arm, r in zip(("left", "right"), a.itertuples()) for w, x in (("own", r.corr_own), ("other", r.corr_other))},
                                gripper_channel_all_zero=bool((a.gripper_all_zero == 1).any())))
    return pd.DataFrame(out)


def stepped_readings():
    """Share of rows during motion whose pose repeats the previous row exactly, and speed flags of the revised rule, per robot-arm dataset."""
    A, F = pd.read_csv(f"{ROOT}/data/round2/arms.csv"), pd.read_csv(f"{ROOT}/data/round2/fast_steps.csv")
    A, F = A[A.cohort == "A2"], F[(F.cohort == "A2") & (F.revised == 1) & F.image_motion_px.notna()]
    A, F = A.assign(dataset=A.id.str.split("/").str[1]), F.assign(dataset=F.id.str.split("/").str[1])
    g = A.groupby("dataset")
    return {d: dict(episodes=int(a.episode.nunique()), moving_rows=int(a.moving_rows.sum()), repeated=int(a.moving_rows_repeated.sum()),
                    speed_flags=int((F.dataset == d).sum()), low_motion=int(F.low_motion[F.dataset == d].sum())) for d, a in g}


def rounded(x):
    if isinstance(x, (dict, list)):
        return {k: rounded(v) for k, v in x.items()} if isinstance(x, dict) else [rounded(v) for v in x]
    return float(f"{x:.9g}") if isinstance(x, float) else x


def compute(workers):
    with Pool(workers) as p:
        R = dict(round1=analyze_round1.analyze(p), round2=analyze_round2.analyze(), closedloop=closedloop.analyze())
    R["round2"]["stepped_readings"] = stepped_readings()
    return rounded(json.loads(json.dumps(R)))


def tables(R):
    r1, r2, c = R["round1"], R["round2"], R["closedloop"]
    out = ["# Tables\n\nWritten by `reproduce_tables.py`. Intervals are 95%, from 10,000 resamples of whole episodes unless stated otherwise.\n"]
    add = lambda title, text, *t: out.append("\n".join([f"## {title}\n", *([text + "\n"] if text else []), *[table(*x) for x in t]]))
    names = {"unfiltered": "No filter", "delete_episode": "Delete the whole episode if the gate flags a row", "speed_rule": "Speed rule, 0.6 m/s", "relative_step": "Relative step rule",
             "gate": "Gate mask", "gate_motion_hold": "Gate, hold rule needs wrist motion", "gate_accel_scaled": "Gate, second-difference limit scaled to fps", "gate_support_fallback": "Gate, camera-support fallback"}
    label = {"A1": "FastUMI handheld (120 episodes)", "A2": "Robot arms (94 episodes)"}
    add("1. Round 1: what is left for training", "Windows are 50 steps long and may hold at most 10 masked rows. Spikes are isolated steps of at least 20 mm.",
        (["Cohort", "Rule", "Clean windows kept", "Rows masked", "Spikes left", "Steps > 3 m/s left"],
         [[label[g], names[x], of(y["windows_kept"]), pct(y["rows_masked"], 2), "{} of {}".format(*y["spikes_left"]), "{} of {}".format(*y["over3_left"])]
          for g in ("A1", "A2") for x, y in r1["yields"][g].items()]))
    rows = []
    for t, S in (("main", r1["speed_flags"]), ("screen", r1["speed_flags_screen"])):
        for k, w in (("A1|wrist", "handheld, wrist camera (not independent)"), ("A2|scene", "robot arms, scene cameras")):
            rows += [[t, w, names[x], S[k][x]["flagged"], of(S[k][x]["low_motion"]), pct(S[k][x]["mixture_precision"], 0), of(S[k][x]["genuine_fast_flagged"])] for x in analyze_round1.STEP_RULES]
    add("2. Round 1: speed flags against image motion", "Low motion: the flagged step has less image motion than the 10th percentile of smooth 0.3-0.6 m/s steps. "
        "The screen contains only episodes with a step above 0.6 m/s.", (["Set", "Witness", "Rule", "Flagged steps", "Low image motion", "Mixture estimate of precision", "Genuine fast steps flagged"], rows))
    add("3. Round 1: alarms on clean segments", "Segments of 10-30 s without a step above 1.5 m/s.", (["Set", "Rule", "Segments with an alarm", "Seconds per alarm"],
        [[g, names[x], of(r1["faults"][g]["clean"][x]["segments_with_alarm"]), f"{r1['faults'][g]['clean'][x]['seconds_per_alarm']:.0f}"] for g in ("A1", "A2", *RIGS) for x in analyze_round1.FAULT_RULES]))
    rows = [[g, {"step": "Permanent step, mm", "burst": "5-frame burst, mm", "hold": "Hold, s"}[f], names[x], " / ".join(f"{d}: {100 * q[0]:.0f}%" for d, q in r1["faults"][g][f][x]["found"].items())]
            for g in ("A1", "A2") for f in ("step", "burst", "hold") for x in analyze_round1.FAULT_RULES]
    rows += [[g, "Late camera, frames", names["gate"], " / ".join(f"{d}: {100 * q[0]:.0f}%" for d, q in r1["faults"][g]["lag"]["found"].items())] for g in ("A1", "A2", *RIGS)]
    add("4. Round 1: injected faults found", "Only alarms that the unmodified copy does not raise.", (["Set", "Fault", "Rule", "Found, by dose"], rows))
    off = {"he_t": "Hand-eye, mm", "he_r": "Hand-eye, degrees", "tri_t": "Tripod, mm", "tri_r": "Tripod, degrees"}
    au = lambda g, k: "{:.3f} [{:.3f}, {:.3f}]".format(*r1["faults"][g]["static_offset_auc"][k])
    add("5. Round 1: constant calibration offsets", "AUC of a cross-validated classifier on everything the gate measures; 0.5 is chance.", (["Offset", "Size", "Handheld", "Robot arms", "ALOHA only"],
        [[off[k.split("|")[0]], k.split("|")[1], au("A1", k), au("A2", k), au("aloha", k)] for k in r1["faults"]["A1"]["static_offset_auc"]]))
    who = {"A1": "FastUMI (60 episodes)", "A2": "Robot arms (60 episodes)", "droid": "- DROID", "aloha": "- ALOHA", "yam": "- YAM"}
    add("6. Round 2: original and revised rules on the same 120 fresh episodes", "Holds count if the pose error reaches 5 mm or 2 degrees.",
        (["Set", "Rules", "Clean windows kept", "Clean segments with an alarm", "Seconds per alarm", "1 s holds found", "50 mm bursts found"],
         [[who[g], v, pct(q["windows_kept"]), of(q["clean_segments_with_alarm"]), f"{q['seconds_per_alarm']:.0f}", of(q["hold_found_pose_error_at_least_5mm_or_2deg"]["1"]), of(q["burst_found"]["50"])]
          for g in who for v in analyze_round2.VERSIONS for q in [r2[g][v]]]),
        (["Set", "Rules", "Speed flags", "Low image motion", "Genuine fast steps flagged"],
         [[who[g], v, q["flagged"], of(q["low_motion"]), of(q["genuine_fast_flagged"])] for g in ("A1", "A2") for v in analyze_round2.VERSIONS for q in [r2[g][v]["speed_flags"]]]),
        (["Robot-arm dataset", "Episodes", "Rows in motion that repeat the previous pose", "Speed flags, revised rules", "of these, low image motion"],
         [[d, x["episodes"], f"{100 * x['repeated'] / x['moving_rows']:.1f}% of {x['moving_rows']:,}", x["speed_flags"], x["low_motion"]] for d, x in r2["stepped_readings"].items()]))
    add("7. Swapped left and right wrist cameras", "Injected: the two cameras are exchanged on purpose. Episodes that are already swapped are repaired by that and count as misses in the first column.",
        (["Test", "Rig", "Injected swaps found", "Without already swapped episodes", "Flagged as recorded"],
         [["round 1", g, of(s["injected_found"]), of(s["injected_found_without_natural"]), "{3} of {4}".format(*s["natural_flags"])] for g in ("fastumi_dual", "yam", "aloha") for s in [r1["swap"][g]]]
         + [["round 2", g, of(s["injected_found_all"]), of(s["injected_found_without_natural"]), f"{len(s['natural'])} of {s['injected_found_all'][4]}"] for g in ("fastumi_dual", "yam", "aloha") for s in [r2[g]["swap"]]]))
    W = swapped_episodes()
    add("8. The swapped episodes", "Correlation of each arm's pose rotation speed with the optical flow of its own and of the other camera.", (list(W.columns)[0:1] + list(W.columns)[3:], W.drop(columns=["repo", "folder"]).values.tolist()))
    L = r1["ledger"]
    kinds = sorted({k for x in L.values() for k in x})
    add("9. Round 1: rule-based defect candidates", "Candidates, not confirmed defects. A1 handheld, A2 robot arms.", (["Cohort", "Candidate", "Main set, episodes", "Screen, episodes"],
        [[*k.split("|"), L["main"].get(k, {}).get("episodes", 0), L["screen"].get(k, {}).get("episodes", 0)] for k in kinds]))
    rows = [[*cell_name(k), f"{100 * x['success']:.1f}% ({x['successes']} of {x['rollouts']})", "[{:.0f}, {:.0f}]".format(*(100 * v for v in x["wilson"])), " / ".join(f"{100 * v:.0f}" for v in x["per_seed"]),
             f"{100 * x['rows_kept']:.0f}%", f"x{x['scale_inflation']:.2f}"] for k, x in sorted(c["cells"].items())]
    add("10. Closed loop: all 53 cells", "Three training seeds x 50 start states. Interval: Wilson. Scale: inflation of the state normalisation scale.",
        (["Defect", "Arm", "Success", "95%", "Per seed", "Rows used", "Scale"], rows))
    rows = []
    for k in c["primary_holm"]:
        x, (a, b) = c["pairs"][k], k.split(" - ")
        rows.append([cell_name(a)[0], f"{cell_name(a)[1]} minus {cell_name(b)[1].lower()}", f"{100 * x['difference']:+.1f}", "[{:.0f}, {:.0f}]".format(*(100 * v for v in x["interval"])),
                     "[{:.0f}, {:.0f}]".format(*(100 * v for v in x["interval_with_seeds"])), " / ".join(f"{100 * v:+.0f}" for v in x["per_seed"]), f"{x['p_mcnemar']:.2g}", f"{c['primary_holm'][k]:.2g}"])
    add("11. Closed loop: the eight primary comparisons", "Matched on seed and start state, exact McNemar test, Holm correction over the eight. The second interval also resamples the training seeds.",
        (["Defect", "Comparison", "Points", "95%, rollouts", "95%, rollouts and seeds", "Per seed", "p", "Holm p"], rows))
    add("12. Closed loop: what the detectors found", "Over the three corruption draws.", (["Defect", "Found"], [[k, "{:,} of {:,}".format(*v)] for k, v in c["detection"].items()]))
    return "\n".join(out)


def headline(R):
    """Every number of the README that is a result, formatted from the recomputed tables."""
    r1, r2, c = R["round1"], R["round2"], R["closedloop"]
    y, f, k, p, h = r1["yields"], r1["faults"], c["cells"], c["pairs"], c["primary_holm"]
    rng = lambda x: f"[{100 * x[1]:.1f}, {100 * x[2]:.1f}]"
    s1, s2 = r1["speed_flags"]["A1|wrist"]["gate"]["low_motion"], r2["A2"]["revised"]["speed_flags"]["low_motion"]
    al = lambda q: q["clean_segments_with_alarm"]
    auc = [v[0] for g in ("A1", "A2") for v in f[g]["static_offset_auc"].values()]
    best, W, st = max(f["aloha"]["static_offset_auc"].values()), swapped_episodes(), r2["stepped_readings"]
    fork, rest = st["aloha_fork_pick_up"], [x for d, x in st.items() if d.startswith("aloha") and d != "aloha_fork_pick_up"]
    pt = lambda a: f"{100 * k[a]['success']:.1f}%"
    fz, kn = "D2_40|gate - D2_40|naive", "D4a_40|gate_canary - D4a_40|naive"
    seeds = lambda q: ", ".join(f"{100 * v:+.0f}" for v in p[q]["per_seed"])
    lines = [config_lines(r) for r in RIGS]
    out = [f"{r1['verdicts']['A1']['episodes'] + r1['verdicts']['A2']['episodes']} episodes", f"{r2['all']['episodes']} fresh episodes", f"{min(lines)} to {max(lines)} lines"]
    for g in ("A1", "A2"):
        out += [f"{100 * y[g][x]['windows_kept'][0]:.1f}% {rng(y[g][x]['windows_kept'])}" for x in ("gate", "delete_episode", "speed_rule")]
        out += [of(f[g]["clean"]["gate"]["segments_with_alarm"])]
    out += [f"{100 * s1[0]:.1f}% [{100 * s1[1]:.0f}, {100 * s1[2]:.0f}] ({s1[3]} of {s1[4]})", of(s2), of(r1["speed_flags"]["A1|wrist"]["speed_rule"]["low_motion"])]
    out += [of(al(r2["A2"][v])) for v in ("original", "revised")] + [of(al(r2["aloha"]["revised"])), of(al(r2["yam"]["original"])), of(al(r2["yam"]["revised"]))]
    out += [of(r2["A2"]["revised"]["hold_found_pose_error_at_least_5mm_or_2deg"]["1"]), f"{min(auc):.3f} to {max(auc):.3f}", f"{best[0]:.2f}"]
    out += [f"{fork['speed_flags']} of the {s2[4]} flags", f"during motion, {100 * fork['repeated'] / fork['moving_rows']:.0f}% of its rows",
            f"against {100 * sum(x['repeated'] for x in rest) / sum(x['moving_rows'] for x in rest):.0f}% in the other four"]
    out += [of(r1["swap"]["fastumi_dual"]["injected_found"]), f"{len(W)} episodes"]
    out += [f"`{t}`" for t in W.task.unique()] + [str(e) for e in W.episode]
    out += [f"{c['policies']} policies", f"{c['rollouts']:,} rollouts", f"{len(k)} cells"]
    out += [pt(x) for x in ("clean|oracle", "D2_40|naive", "D2_40|gate", "D4a_40|naive", "D4a_40|gate_canary", "D1_35|naive", "D1_35|gate", "D3_40|naive", "D3_40|gate", "D4b_20|naive", "D4b_20|gate", "D5|naive", "D5|gate", "D5|delete")]
    out += [f"Holm p = {h[fz]:.3f}", f"Holm p = {h[kn]:.3f}", seeds(fz), seeds(kn)]
    out += ["[{:.0f}, {:.0f}]".format(*(100 * v for v in p[q][i])) for q in (fz, kn) for i in ("interval", "interval_with_seeds")]
    lag = lambda d: f"| {pt(f'D3_{d}|naive')} | {pt(f'D3_{d}|quantile')} | {pt(f'D3_{d}|gate')} |"
    both = lambda name, d, arm="gate": f"| {name} | {pt(d + '|naive')} | {pt(d + '|' + arm)} |"
    sc, ho = r1["speed_flags_screen"]["A1|wrist"], lambda q: q["hold_found_pose_error_at_least_5mm_or_2deg"]["1"]
    n1, n2 = (len(W[W.test == t]) for t in ("round 1", "round 2"))
    two1, two2 = r1["swap"]["fastumi_dual"]["natural_flags"][4], r2["fastumi_dual"]["swap"]["injected_found_all"][4]
    sp, au = y["A1"], f["A1"]["static_offset_auc"]
    cost = load_json("round1/cost.json")["rigs"].values()
    span = lambda key, d: "{:.{d}f} to {:.{d}f}".format(min(x[key] for x in cost), max(x[key] for x in cost), d=d)
    frozen = lambda d: f"| {pt(f'D2_{d}|naive')} | {pt(f'D2_{d}|quantile')} | {pt(f'D2_{d}|gate')} |"
    out += [f"| {d}% {x(d)}" for d in (10, 25, 40, 50) for x in (lag, frozen)]
    out += [f"gate's {pt('D1_35|gate')}: deleting flagged episodes gave {pt('D1_35|delete')} and the relative step rule {pt('D1_35|argus')}"]
    out += [f"| None | {pt('clean|oracle')} | {pt('clean|gate')} |", both("Joint spikes, 35% of episodes", "D1_35"), both("Frozen pose, 40%", "D2_40"), both("Camera 160 ms late, 40%", "D3_40"),
            both("Knocked camera, 40%, gate plus mount check", "D4a_40", "gate_canary"), both("Left and right arms swapped, 20%", "D4b_20"), both("Mixed", "D5")]
    out += [f"raises success from {pt('D2_40|naive')} to {pt('D2_40|gate')} (Holm p = {h[fz]:.3f})", f"success from {pt('D4a_40|naive')} to {pt('D4a_40|gate_canary')} (Holm p = {h[kn]:.3f})"]
    out += [f"clip, gives {pt('D5|quantile')}", f"(Holm p = {h['D5|gate - D5|delete']:.2f})", f"(Holm p = {h['D5|gate - D5|quantile']:.0f})"]
    out += [f"screen of fast episodes: {of(sc['gate']['low_motion'])}", f"Screen: {of(sc['speed_rule']['low_motion'])}", f"DROID is lowest with {of(ho(r2['droid']['revised']))}"]
    out += [f"Round 2: {of(r2['fastumi_dual']['swap']['injected_found_all'])}", "ALOHA: {} of {} and {} of {}".format(*r1["swap"]["aloha"]["injected_found"][3:], *r2["aloha"]["swap"]["injected_found_all"][3:])]
    out += [f"{n1 + n2} of {two1 + two2} randomly drawn two-hand episodes: {n1} of {two1} in round 1 and {n2} of {two2} in round 2", f"The other {len(W) - n1 - n2} come from", f"screen of {r1['swap_screen']['fastumi_dual']['natural_flags'][4]} two-hand episodes"]
    out += [f"leaves {sp['relative_step']['spikes_left'][0]} of {sp['relative_step']['spikes_left'][1]} isolated", f"the gate leaves {sp['gate']['spikes_left'][0]}."]
    out += [f"{au['he_t|100'][0]:.3f} on handheld data, {f['A2']['static_offset_auc']['he_t|100'][0]:.3f} on robot arms"]
    out += [f"took {span('cal_s', 1)} s", f"{span('gate_ms_per_frame', 2)} ms", f"{span('flow_ms_per_frame', 0)} ms", "Without it only 8 flags" if s2[4] - fork["speed_flags"] == 8 else "flags without the stepped dataset changed"]
    return out


def text_differences(new, old):
    """Compares two generated texts number by number. Only the calibration-offset table (section 5) may move, by at most 0.03."""
    number, out = re.compile(r"-?\d+(?:\.\d+)?"), []
    a, b = new.split("\n## "), old.split("\n## ")
    if len(a) != len(b):
        return ["different number of sections"]
    for x, y in zip(a, b):
        tol, u, v = 0.03 if x.startswith("5. ") else 0, number.findall(x), number.findall(y)
        if number.sub("#", x) != number.sub("#", y) or any(abs(float(p) - float(q)) > tol + 1e-9 for p, q in zip(u, v)):
            out.append(f"section '{x.splitlines()[0]}' differs")
    return out


def differences(a, b, path=""):
    """Paths at which two result trees differ by more than rounding noise."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in sorted(set(a) | set(b)) for x in (differences(a[k], b[k], f"{path}/{k}") if k in a and k in b else [f"{path}/{k} missing"])]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in differences(u, v, f"{path}/{i}")]
    number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    # AUCs near 0.5 rank values that differ only by rounding noise, so other library versions move them and their intervals a little
    tol = (5e-3 if path.endswith("/0") else 3e-2) if "static_offset_auc" in path else 1e-4 if "mixture_precision" in path else 1e-6
    same = math.isclose(a, b, rel_tol=tol, abs_tol=tol) if number(a) and number(b) else a == b
    return [] if same else [f"{path}: {a} != {b}"]


def leaves(x):
    return sum(map(leaves, x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list)) else 1


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default=f"{ROOT}/results")
    a.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = a.parse_args()
    R, failed = compute(a.workers), False
    for name, x in R.items():
        shipped = f"{ROOT}/results/{name}.json"
        if os.path.exists(shipped):
            with open(shipped) as f:
                d = differences(x, json.load(f))
            failed |= bool(d)
            print(f"{name}: {leaves(x):,} values recomputed, {len(d)} differ from results/{name}.json", *d[:10], sep="\n  " if d else "")
        else:
            failed = True
            print(f"results/{name}.json is missing")
    texts = {"TABLES.md": tables(R), "swapped_episodes.csv": swapped_episodes().to_csv(index=False)}
    for name, x in texts.items():
        d = ["missing"]
        if os.path.exists(f"{ROOT}/results/{name}"):
            with open(f"{ROOT}/results/{name}") as f:
                d = text_differences(x, f.read())
        failed |= bool(d)
        print(f"results/{name}:", "; ".join(d) or "identical")
    with open(f"{ROOT}/README.md") as f:
        readme = re.sub(r"\s+", " ", f.read())
    H = headline(R)
    missing = [x for x in H if not re.search(r"(?<![\d.])" + re.escape(x) + r"(?!\d)", readme)]
    failed |= bool(missing)
    print(f"README.md: {len(H) - len(missing)} of {len(H)} headline numbers match the data", *missing, sep="\n  missing: " if missing else "")
    os.makedirs(a.out, exist_ok=True)
    for name, x in R.items():
        with open(f"{a.out}/{name}.json", "w") as f:
            json.dump(x, f, indent=1)
            f.write("\n")
    for name, x in texts.items():
        with open(f"{a.out}/{name}", "w") as f:
            f.write(x)
    print("tables written to", os.path.relpath(a.out))
    sys.exit(failed)
