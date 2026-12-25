"""Fetches exactly the public files the manifests name, at the pinned dataset revisions (data/sources.json).

usage: python -m transfer.download round1|screen|round2 [--rig RIG] [--limit EPISODES_PER_RIG] [--parquet-only]
Files go to $DEMOGATE_DATA/hub (default ./cache/hub). No account is needed. All files of the three sets together are about 14 GB.
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from demogate.adapter import ROOT, local

from .scoring import load_json

STREAMS = dict(round1="round1/streams.csv", screen="round1/streams_screen_scored.csv", round2="round2/streams.csv")


def fetch(repo, path, revision, tries=5):
    from huggingface_hub import hf_hub_download
    if os.path.exists(local(repo, path)):
        return
    for k in range(tries):
        try:
            hf_hub_download(repo, path, repo_type="dataset", revision=revision, local_dir=local(repo))
            return
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * 2 ** k)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("which", choices=STREAMS)
    a.add_argument("--rig")
    a.add_argument("--limit", type=int)
    a.add_argument("--parquet-only", action="store_true")
    a = a.parse_args()
    T, src = pd.read_csv(f"{ROOT}/data/{STREAMS[a.which]}", keep_default_na=False), load_json("sources.json")
    T = T if a.rig is None else T[T.rig == a.rig]
    if a.limit:
        T = T[T.groupby("rig").episode.transform(lambda x: pd.factorize(x)[0]) < a.limit]
    need = set(zip(T.repo, T.parquet)) | (set() if a.parquet_only else set(zip(T.repo, T.video)))
    print(len(need), "files")
    with ThreadPoolExecutor(6) as p:
        for i, f in enumerate([p.submit(fetch, r, x, src[r]["revision"]) for r, x in sorted(need)], 1):
            f.result()
            if i % 50 == 0 or i == len(need):
                print(i, "done", flush=True)
