"""Shared helpers of the round 1 and round 2 scoring scripts."""
import json
import zlib

import numpy as np

from demogate.adapter import ROOT
from demogate.gates import PAIR_MARGIN, V_FAST

SEED = 20261222


def rng(*key):
    return np.random.default_rng([SEED, zlib.crc32(repr(key).encode())])


def unit(g):
    v = g.normal(size=3)
    return v / np.linalg.norm(v)


def onsets(b):
    return int((b & ~np.r_[False, b[:-1]]).sum())


def load_json(path):
    with open(f"{ROOT}/data/{path}") as f:
        return json.load(f)


def swapped(stats, sign=1):
    """Swap flag: on both arms the other wrist camera fits better than the own one by at least 0.30. sign=-1 exchanges the cameras."""
    return len(stats) == 2 and all(sign * (s["c_oth"] - s["c_own"]) >= PAIR_MARGIN for s in stats)


def clean_segment(E, a, k, spikes):
    """Clean cut of 10-30 s: no step above 1.5 m/s, no missing pose, no isolated spike. Identical runs do NOT exclude a segment."""
    bad = (np.nan_to_num(k["v"]) > V_FAST) | k["nan"] | spikes
    n, L, m = len(bad), int(30 * a["fps"]), int(10 * a["fps"])
    c = np.r_[0, np.cumsum(bad)]
    if n >= L:
        ok = [s for s in range(0, n - L + 1) if c[s + L] == c[s]]
        if ok:
            s = int(rng("seg", a["id"]).choice(ok))
            return s, s + L
    i = np.r_[-1, np.flatnonzero(bad), n]
    j = int(np.diff(i).argmax())
    s, e = int(i[j] + 1), int(i[j + 1])
    return (s, min(e, s + L)) if e - s >= m else None


def cut(a, s, e):
    n = len(a["p"])
    return {x: v[s:e].copy() if isinstance(v, np.ndarray) and len(v) == n else v for x, v in a.items()}


def pose_error(b, b0, x, y):
    """Largest position (mm) and rotation (deg) error of rows x..y-1 against the unmodified copy."""
    from scipy.spatial.transform import Rotation
    mm = np.linalg.norm(b["p"][x:y] - b0["p"][x:y], axis=1).max() * 1000
    deg = np.degrees((Rotation.from_quat(b["q"][x:y]).inv() * Rotation.from_quat(b0["q"][x:y])).magnitude().max())
    return dict(err_mm=float(mm), err_deg=float(deg))


def hold(b0, x, y):
    b = dict(b0, p=b0["p"].copy(), q=b0["q"].copy())
    b["p"][x:y], b["q"][x:y] = b0["p"][x - 1], b0["q"][x - 1]
    return b


def write_csv(rows, path, digits=10):
    """Booleans as 0/1, floats with 10 significant digits unless told otherwise."""
    import pandas as pd
    d = pd.DataFrame(rows)
    for c in d:
        if d[c].dropna().map(lambda x: isinstance(x, (bool, np.bool_))).all() and d[c].notna().any():
            d[c] = d[c].astype("Int64")
    d.to_csv(f"{ROOT}/data/{path}", index=False, float_format=f"%.{digits}g")
    print(path, len(d), "rows")
