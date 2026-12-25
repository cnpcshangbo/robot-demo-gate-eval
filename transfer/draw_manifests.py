"""Seeded draw of the episodes from public metadata (episode index and length only). No pose or video value is read here.

usage: python -m transfer.draw_manifests round1|screen|round2 [output.csv]
Without an output file the draw is compared with the shipped manifest. The shipped manifests are what was scored.
"""
import json
import sys

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

from demogate.adapter import ROOT

from .scoring import SEED, load_json

FASTUMI = "IPEC-COMMUNITY/FastUMI_100k_lerobot"
# five tasks looked at in an earlier speed check: excluded everywhere
EXCLUDED = {"Fold_the_Suit", "Pack_Skincare_Products", "Clean_Desktop", "take_items_out_of_drawer", "wash_clothes"}
NO_VIDEO = "heat_food_in_microwave"         # no video files upstream; its three rows were replaced before scoring
KEY = ["repo", "prefix", "episode"]


def get(repo, path):
    return hf_hub_download(repo, path, repo_type="dataset", revision=load_json("sources.json")[repo]["revision"])


def tree(repo, path):
    return [x.path for x in HfApi().list_repo_tree(repo, path_in_repo=path, repo_type="dataset", recursive=path == "meta/episodes",
                                                    revision=load_json("sources.json")[repo]["revision"])]


def lengths(repo, prefix=""):
    """fps and {episode: number of rows}."""
    with open(get(repo, prefix + "meta/info.json")) as f:
        info = json.load(f)
    if info["codebase_version"] == "v3.0":
        d = pd.concat([pd.read_parquet(get(repo, f)) for f in tree(repo, "meta/episodes") if f.endswith(".parquet")])
        return info["fps"], {int(e): int(n) for e, n in zip(d.episode_index, d.length)}
    with open(get(repo, prefix + "meta/episodes.jsonl")) as f:
        rows = [json.loads(x) for x in f]
    return info["fps"], {int(x["episode_index"]): int(x["length"]) for x in rows}


def tasks(arms):
    return sorted({x.split("/")[1] for x in tree(FASTUMI, arms)} - EXCLUDED)


def round1():
    rng, out = np.random.default_rng(SEED), []

    def add(cohort, rig, repo, prefix, n_cal, n_test, session):
        fps, L = lengths(repo, prefix)
        ok = sorted(e for e, n in L.items() if n >= 10 * fps)       # eligible: at least 10 s
        for j, e in enumerate(sorted(rng.choice(ok, min(len(ok), n_cal + n_test), replace=False).tolist())):
            out.append(dict(cohort=cohort, rig=rig, repo=repo, prefix=prefix, episode=e, length=L[e], fps=fps, role="cal" if j < n_cal else "heldout", session=session))
    for arms in ("dual_arm", "single_arm"):
        n = 0
        for t in [str(x) for x in rng.permutation(tasks(arms))]:
            if n == 5:
                break
            try:
                lengths(FASTUMI, f"{arms}/{t}/")
            except EntryNotFoundError:      # task folder without metadata upstream
                continue
            add("A1", "fastumi_" + arms[:-4], FASTUMI, f"{arms}/{t}/", 2, 12, t)
            n += 1
    add("A2", "droid", "cadene/droid_1.0.1", "", 10, 30, "droid")
    add("A2", "sailor", "IPEC-COMMUNITY/austin_sailor_dataset_lerobot", "", 10, 20, "sailor")
    for t, c in (("towel", 4), ("candy", 3), ("battery", 3)):
        add("A2", "aloha", f"lerobot/aloha_static_{t}", "", c, 8, f"aloha_{t}")
    add("A2", "yam", "brandonyang/yam-vive-teleop", "", 10, 20, "yam")
    return pd.DataFrame(out)


def screen():
    """The 2,265 candidates of the fast-step screen; score_round1 reads the at most 150 per cohort that contain a step above 0.6 m/s."""
    M, g, out = pd.read_csv(f"{ROOT}/data/round1/manifest.csv", keep_default_na=False), np.random.default_rng(SEED + 1), []
    for (rig, repo, prefix, session), m in M.groupby(["rig", "repo", "prefix", "session"]):
        n = dict(droid=600, sailor=0, aloha=999, yam=999).get(rig, 150)
        if n:
            fps, L = lengths(repo, prefix)
            ok = sorted({e for e, k in L.items() if k >= 10 * fps} - set(m.episode))
            out += [dict(cohort=m.cohort.iloc[0], rig=rig, repo=repo, prefix=prefix, episode=e, length=L[e], fps=fps, role="screen", session=session)
                    for e in sorted(g.choice(ok, min(n, len(ok)), replace=False).tolist())]
    return pd.DataFrame(out)


def round2():
    """120 fresh episodes, disjoint from the round 1 manifest and from all screen candidates."""
    M = pd.read_csv(f"{ROOT}/data/round1/manifest.csv", keep_default_na=False)
    used = {tuple(x) for d in (M, screen()) for x in d[KEY].values.tolist()}
    rng, out = np.random.default_rng(20261223), []

    def add(cohort, rig, repo, prefix, fps, L, n, session):
        ok = sorted(e for e, k in L.items() if k >= 10 * fps and (repo, prefix, e) not in used)
        for e in sorted(rng.choice(ok, n, replace=False).tolist()):
            out.append(dict(cohort=cohort, rig=rig, repo=repo, prefix=prefix, episode=e, length=L[e], fps=fps, role="heldout", session=session))
    for arms in ("dual_arm", "single_arm"):
        old = sorted(set(M[M.rig == "fastumi_" + arms[:-4]].session))
        new = 0         # 5 round 1 tasks (new episodes) and 5 tasks never used before, 3 episodes each
        for t in old + [str(x) for x in rng.permutation(sorted(set(tasks(arms)) - set(old)))]:
            if new == 5:
                break
            fps, L = lengths(FASTUMI, f"{arms}/{t}/")
            if sum(k >= 10 * fps for k in L.values()) >= 20:
                add("A1", "fastumi_" + arms[:-4], FASTUMI, f"{arms}/{t}/", fps, L, 3, t)
                new += t not in old
    for cohort, rig, repo, n, session in [("A2", "droid", "cadene/droid_1.0.1", 20, "droid")] + [
            ("A2", "aloha", f"lerobot/aloha_static_{t}", 4, f"aloha_{t}") for t in ("coffee", "coffee_new", "tape", "thread_velcro", "fork_pick_up")] + [
            ("A2", "yam", "brandonyang/yam-ultrawide-teleop", 20, "yamuw")]:
        add(cohort, rig, repo, "", *lengths(repo), n, session)
    D = pd.DataFrame(out)
    old = set(M.session) | {NO_VIDEO}
    fresh, rng, extra = sorted(set(D[D.rig == "fastumi_single"].session) - old), np.random.default_rng([20261223, 1]), []
    for t in [str(x) for x in rng.permutation(fresh)][:3]:
        prefix = f"single_arm/{t}/"
        fps, L = lengths(FASTUMI, prefix)
        e = int(rng.choice(sorted(e for e, n in L.items() if n >= 10 * fps and e not in set(D[D.session == t].episode))))
        extra.append(dict(cohort="A1", rig="fastumi_single", repo=FASTUMI, prefix=prefix, episode=e, length=L[e], fps=fps, role="heldout", session=t))
    return pd.concat([D[D.session != NO_VIDEO], pd.DataFrame(extra)], ignore_index=True)


if __name__ == "__main__":
    which = sys.argv[1]
    D = dict(round1=round1, screen=screen, round2=round2)[which]()
    if len(sys.argv) > 2:
        D.to_csv(sys.argv[2], index=False)
    else:
        shipped = pd.read_csv(f"{ROOT}/data/" + dict(round1="round1/manifest.csv", screen="round1/manifest_screen.csv", round2="round2/manifest.csv")[which], keep_default_na=False)
        same = set(map(tuple, D[KEY + ["length", "role"]].values.tolist())) == set(map(tuple, shipped[KEY + ["length", "role"]].values.tolist()))
        print(which, len(D), "episodes, identical to the shipped manifest:", same)
        sys.exit(not same)
