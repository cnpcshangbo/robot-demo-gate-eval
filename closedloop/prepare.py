"""Downloads and prepares the simulated demonstrations. Needs ffmpeg, about 15 GB of disk and a few CPU minutes.

usage: python -m closedloop.prepare [workers]
"""
import glob
import json
import os
import subprocess
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from demogate.extract_flow import farneback, percentiles
from demogate.fit_reference import fit
from demogate.gates import engine

from . import CALIBRATION_TASK, DATA, TASK
from .defects import knock
from .mount_check import commission
from .simgate import FPS, REFERENCE, arms, clock_and_pairing

REVISION = dict(transfer_cube="6a43d500f101255823a9d2b9dc244eeb01a2cd31", insertion="cc571a3c661df81b566dbfde3d5c1e85fcdf7884")


def decode(task):
    """The 50 human demonstrations as uint8 pictures (240 x 320, area filter) and joint readings / commands."""
    from huggingface_hub import snapshot_download
    d = snapshot_download(f"lerobot/aloha_sim_{task}_human", repo_type="dataset", revision=REVISION[task], local_dir=f"{DATA}/aloha_sim_{task}_human")
    D = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(d + "/data/*/*.parquet"))]).sort_values("index")
    T = int(D.episode_index.value_counts().iloc[0])
    assert (D.episode_index.value_counts() == T).all() and D.episode_index.nunique() == 50
    raw = b"".join(subprocess.run(["ffmpeg", "-threads", "4", "-loglevel", "error", "-i", v, "-vf", "scale=320:240:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                  capture_output=True, check=True).stdout for v in sorted(glob.glob(d + "/videos/observation.images.top/*/*.mp4")))
    I = np.frombuffer(raw, np.uint8).reshape(-1, 240, 320, 3)
    assert len(I) == len(D), (len(I), len(D))
    np.save(f"{DATA}/{task}_img.npy", I.reshape(50, T, 240, 320, 3))
    np.savez(f"{DATA}/{task}_low.npz", q=np.stack(D["observation.state"]).reshape(50, T, 14), a=np.stack(D["action"]).reshape(50, T, 14))


def episode_flow(I):
    """(T, 2, 6): flow percentiles of the left and right image half; row t = step t-1 -> t."""
    cv2.setNumThreads(1)
    g, o = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in I], np.full((len(I), 2, 6), np.nan, np.float32)
    for t in range(1, len(I)):
        m = farneback(g[t - 1], g[t])
        o[t] = percentiles(m[:, :160]), percentiles(m[:, 160:])
    return o


def flow_job(x):
    task, e, knocked = x
    I = np.load(f"{DATA}/{task}_img.npy", mmap_mode="r")[e]
    I = knock(I) if knocked else np.asarray(I)
    return episode_flow(I), I if knocked else None


def calibrate(q, flow):
    """Rig reference from 10 clean demonstrations of the OTHER task; the evaluated task is never touched."""
    pick = sorted(np.random.default_rng(20261223).choice(50, 10, replace=False).tolist())
    A = [x for e in pick for x in arms(q[e], flow[e], e)]
    R, E, g, L, peaks = fit(A), engine(FPS), np.random.default_rng(1), 50, []
    for a in A:
        c = np.r_[0, np.cumsum(np.nan_to_num(a["fo"][:, 2]))]
        for x in g.integers(100, len(a["p"]) - 100, 12):
            mm = np.linalg.norm(a["p"][x:x + L] - a["p"][x - 1], axis=1).max() * 1e3
            deg = np.degrees((Rotation.from_quat(a["q"][x - 1]).inv() * Rotation.from_quat(a["q"][x:x + L])).magnitude().max())
            if mm >= 5 or deg >= 2:
                peaks.append(max((c[t + 1] - c[max(x, t + 1 - E.win)]) / (t + 1 - max(x, t + 1 - E.win)) for t in range(x + E.abort_n - 1, x + L)))
    lag0 = [clock_and_pairing(E, [E.kin(x) for x in arms(q[e], flow[e], e)], flow[e])[0][0] for e in pick]
    return dict(R, hold_flow=round(float(np.quantile(peaks, 0.05)), 3), calibration_episodes=pick, clock_lag0=float(np.median(lag0)))


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    for task in (TASK, CALIBRATION_TASK):
        decode(task)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as p:
        for task, knocked in ((TASK, False), (CALIBRATION_TASK, False), (TASK, True)):
            X = p.map(flow_job, [(task, e, knocked) for e in range(50)], chunksize=1)
            np.save(f"{DATA}/{task}_flow{'_knocked' if knocked else ''}.npy", np.stack([x[0] for x in X]))
    K = np.stack([x[1] for x in X])
    np.save(f"{DATA}/{TASK}_img_knocked.npy", K)
    np.savez(f"{DATA}/{TASK}_first.npz", clean=np.load(f"{DATA}/{TASK}_img.npy", mmap_mode="r")[:, 0], knocked=K[:, 0])
    R = calibrate(np.load(f"{DATA}/{CALIBRATION_TASK}_low.npz")["q"], np.load(f"{DATA}/{CALIBRATION_TASK}_flow.npy"))
    with open(REFERENCE, "w") as f:
        json.dump(R, f, indent=1)
    first = np.load(f"{DATA}/{CALIBRATION_TASK}_img.npy", mmap_mode="r")
    np.save(f"{DATA}/commission.npy", commission(np.stack([first[e, 0] for e in R["calibration_episodes"]])))
