"""Frame-to-frame Farneback optical flow of every camera stream, reduced to percentiles of its magnitude.

usage: python -m demogate.extract_flow round1|screen|round2 [workers]      (needs ffmpeg)
Streams whose video has not been downloaded are skipped and counted.
"""
import os
import subprocess
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from .adapter import CACHE, ROOT, flow_file, local

W, H = 320, 240


def percentiles(m):
    return np.r_[np.percentile(m, [50, 75, 90, 99, 99.9]), m.max()]


def farneback(a, b):
    f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 5, 21, 3, 7, 1.5, 0)
    return np.hypot(f[..., 0], f[..., 1])


def job(j):
    out, video, t0, n, fps = j
    if os.path.exists(out):
        return out, 0
    cv2.setNumThreads(1)
    p = subprocess.Popen(["ffmpeg", "-threads", "1", "-loglevel", "error", "-ss", f"{max(0, t0 - .25 / fps):.6f}", "-i", video,
                          "-frames:v", str(n), "-vf", f"scale={W}:{H}:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         stdout=subprocess.PIPE, bufsize=W * H * 64)
    pct, mad = np.full((n - 1, 6), np.nan, np.float32), np.full(n - 1, np.nan, np.float32)
    prev, i = None, 0
    while len(b := p.stdout.read(W * H)) == W * H:
        cur = np.frombuffer(b, np.uint8).reshape(H, W)
        if prev is not None and i - 1 < n - 1:
            pct[i - 1], mad[i - 1] = percentiles(farneback(prev, cur)), cv2.absdiff(prev, cur).mean()
        prev, i = cur, i + 1
    p.wait()
    np.savez(out, pct=pct, mad=mad, decoded=i, expected=n)
    return out, i - n


if __name__ == "__main__":
    name = dict(round1="round1/{}.csv", screen="round1/{}_screen_scored.csv", round2="round2/{}.csv")[sys.argv[1]]
    T, M = (pd.read_csv(f"{ROOT}/data/" + name.format(x), keep_default_na=False) for x in ("streams", "manifest"))
    T = T.merge(M[["repo", "prefix", "episode", "session", "fps"]], on=["repo", "prefix", "episode"], validate="m:1")
    os.makedirs(f"{CACHE}/flow", exist_ok=True)
    J = [(flow_file(r.rig, r.session, r.episode, r.cam), local(r.repo, r.video), r.t0, int(r.length), r.fps) for r in T.itertuples()]
    have = sorted((j for j in J if os.path.exists(j[1])), key=lambda j: -j[3])
    print(len(have), "streams,", len(J) - len(have), "without a video file")
    bad = 0
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p:
        for i, (o, d) in enumerate(p.imap_unordered(job, have), 1):
            bad += d != 0
            if d or i % 40 == 0 or i == len(have):
                print(f"{i}/{len(have)}", os.path.basename(o), "frame count off by", d, flush=True)
    print("done, streams with a wrong frame count:", bad)
