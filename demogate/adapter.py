"""Reads one episode of a public dataset into the arrays the gates need. One small YAML file per rig.

DEMOGATE_DATA (default ./cache) is the folder that download.py and extract_flow.py write to.
"""
import functools
import os
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.abspath(os.environ.get("DEMOGATE_DATA", os.path.join(ROOT, "cache")))


def config(rig):
    with open(f"{ROOT}/configs/{rig}.yaml") as f:
        return yaml.safe_load(f)


def config_lines(rig):
    with open(f"{ROOT}/configs/{rig}.yaml") as f:
        return sum(bool(x.strip()) and not x.strip().startswith("#") for x in f)


def local(repo, path=""):
    return os.path.join(CACHE, "hub", repo.replace("/", "__"), path)


@functools.lru_cache(None)
def _model(xml):
    import mujoco
    r = ET.parse(f"{ROOT}/third_party/{xml}").getroot()
    for t in ("asset", "contact", "actuator", "equality", "tendon", "keyframe", "sensor"):
        for x in r.findall(t):
            r.remove(x)
    for b in list(r.iter()):
        for g in list(b):
            if (g.tag == "geom" and g.get("name") != "floor") or g.tag in ("light", "camera"):
                b.remove(g)
    for d in r.iter("default"):
        for g in list(d):
            if g.tag in ("position", "general", "motor"):
                d.remove(g)
    ET.SubElement(r.find("worldbody"), "geom", type="sphere", size="0.01")
    m = mujoco.MjModel.from_xml_string(ET.tostring(r, encoding="unicode"))
    return m, mujoco.MjData(m)


def forward_kinematics(c, J):
    import mujoco
    m, d = _model(c["xml"])
    adr = [m.joint(j).qposadr[0] for j in c["joints"]]
    s = m.site(c["site"]).id
    p, R = np.empty((len(J), 3)), np.empty((len(J), 3, 3))
    for i, q in enumerate(J):
        d.qpos[adr] = q
        mujoco.mj_kinematics(m, d)
        p[i], R[i] = d.site_xpos[s], d.site_xmat[s].reshape(3, 3)
    return p, Rotation.from_matrix(R).as_quat()


def flow_file(rig, session, episode, cam):
    return f"{CACHE}/flow/{rig}__{session}__{episode}__{cam}.npz"


def load_flow(path, n):
    """Row t = step t-1 -> t. Columns: p50, p75, p90, p99, p99.9, max of the flow magnitude, px at 320x240."""
    f = np.vstack([np.full((1, 6), np.nan), np.load(path)["pct"].astype(float)])
    return f[:n] if len(f) >= n else np.vstack([f, np.full((n - len(f), 6), np.nan)])


def step_actions(p, q):
    """Displacement of each step in the previous gripper frame, computed the same way for every rig."""
    a = np.zeros((len(p), 3))
    ok = np.linalg.norm(q, axis=1)[:, None] > 0.5
    R = Rotation.from_quat(np.where(ok, q, [0, 0, 0, 1.0])).as_matrix()
    a[1:] = np.einsum("nji,nj->ni", R[:-1], np.diff(p, axis=0))
    return a


def load_episode(r, with_flow=True):
    """r: a row of episode_rows(). Returns one dict per arm."""
    c = config(r.rig)
    d = pd.read_parquet(local(r.repo, r.parquet))
    d = d[d.episode_index == r.episode].sort_values("frame_index")
    X = np.stack(d[c["state"]]).astype(float)
    n = len(X)
    G = np.stack(d[c["grip_key"]]).reshape(n, -1) if "grip_key" in c else X
    F = {k: load_flow(flow_file(r.rig, r.session, r.episode, k), n) for k in r.cams.split("|")} if with_flow else {}
    scene = [F[k][:, 4] for k in F if k[0] == "s"]
    out = []
    for arm, g in c["arms"].items():
        if "joints" in g:
            p, q = forward_kinematics(c["fk"], X[:, g["joints"]])
        else:
            p = X[:, g["pos"]]
            q = X[:, g["quat_xyzw"]] if "quat_xyzw" in g else Rotation.from_euler("xyz", X[:, g["euler_xyz"]]).as_quat()
        out.append(dict(rig=r.rig, arm=arm, cohort=r.cohort, session=r.session, fps=float(r.fps),
                        epid=f"{r.rig}/{r.session}/{r.episode}", id=f"{r.rig}/{r.session}/{r.episode}/{arm}",
                        p=p, q=q, ts=d.timestamp.values.astype(float), act=step_actions(p, q), grip=G[:, g["grip"]],
                        fo=F.get(g["own"]), fx=F.get(g.get("other"), F.get(g["own"])), two_arm="other" in g,
                        scene=np.nanmax(np.stack(scene), 0) if scene else None))
    return out


def episode_rows(manifest, streams, role=None):
    M = pd.read_csv(f"{ROOT}/data/{manifest}", keep_default_na=False)
    T = pd.read_csv(f"{ROOT}/data/{streams}", keep_default_na=False).groupby(["repo", "prefix", "episode"]).agg(
        parquet=("parquet", "first"), cams=("cam", "|".join)).reset_index()
    M = M.merge(T, on=["repo", "prefix", "episode"], validate="1:1")
    return M if role is None else M[M.role == role]
