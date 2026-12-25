"""The 53 cells (defect condition x filtering arm). Each arm sees only the possibly corrupted corpus; what it removes comes from its own detector."""
import numpy as np

from demogate.gates import wide

from . import DATA, TASK, defects, mount_check
from .simgate import gate, load_reference

NORMALISATION = dict(oracle="meanstd", naive="meanstd", quantile="quantile", argus="meanstd", delete="meanstd", gate="meanstd", gate_canary="meanstd")
ANCHORS = ("D1_35", "D2_40", "D3_40", "D4a_40", "D4b_20", "D5")


def cells():
    c = [("clean", "oracle"), ("clean", "quantile"), ("clean", "gate")] + [(d, a) for d in ANCHORS for a in ("naive", "quantile", "gate")]
    c += [("D4a_40", "gate_canary")] + [(d, a) for d in ("D1_35", "D5") for a in ("argus", "delete")]
    return c + [(f"{k}_{p}", a) for k in ("D1", "D2", "D3") for p in (10, 25, 50) for a in ("naive", "quantile", "gate")]


def clean_data():
    z, first = np.load(f"{DATA}/{TASK}_low.npz"), np.load(f"{DATA}/{TASK}_first.npz")
    return dict(q=z["q"], a=z["a"], sd=z["q"].reshape(-1, 14).std(0), flow=np.load(f"{DATA}/{TASK}_flow.npy"), flow_knocked=np.load(f"{DATA}/{TASK}_flow_knocked.npy"),
                first=first["clean"], first_knocked=first["knocked"], commission=np.load(f"{DATA}/commission.npy"))


def corpus(condition, seed, clean):
    q, a, log = defects.make(defects.CONDITIONS[condition], clean["q"], clean["a"], seed, clean["sd"])
    flow = np.where(log["warp"][:, None, None, None], clean["flow_knocked"], clean["flow"])
    flow = np.stack([np.concatenate([np.zeros_like(f[:d]), f[:len(f) - d]]) if d else f for f, d in zip(flow, log["lag"])])
    return q, a, flow, log


def _gate(x):
    return gate(*x)


def detect(q, flow, log, clean, pool=None):
    R = load_reference()
    G = (pool.map if pool else map)(_gate, [(q[e], flow[e], e, R) for e in range(len(q))])
    first = [(clean["first_knocked"] if log["warp"][e] else clean["first"])[e] for e in range(len(q))]
    return list(G), [mount_check.moved(clean["commission"], x) for x in first]


def usable_rows(arm, G, mount_moved, E, T):
    """(E, T) rows an arm trains on: the same rows serve as start frames, as trusted targets and for the normalisation statistics."""
    ok = np.ones((E, T), bool)
    for e, g in enumerate(G):
        if arm == "argus":
            ok[e] = ~wide(g["argus"])
        elif arm in ("gate", "gate_canary"):
            ok[e] = False if g["lag"] or g["swap"] or (arm == "gate_canary" and mount_moved[e]) else ~wide(g["bad"])
        elif arm == "delete":
            ok[e] = not (g["lag"] or g["swap"] or g["bad"].any())
    return ok


def detection_log(G, mount_moved, log):
    """What the detectors found, beside what was injected."""
    W, R = np.stack([wide(g["bad"]) for g in G]), np.stack([wide(g["argus"]) for g in G])
    return dict(lag=[g["lag"] for g in G], swap=[g["swap"] for g in G], masked=W.sum(1).tolist(), argus=R.sum(1).tolist(), canary=mount_moved,
                true_lag=log["lag"].tolist(), true_swap=log["swap"].tolist(), true_warp=log["warp"].tolist(), spike_rows=log["spike"].sum(1).tolist(),
                freeze_rows=log["freeze"].sum(1).tolist(), spike_hit=int((log["spike"] & W).sum()), freeze_hit=int((log["freeze"] & W).sum()),
                argus_spike_hit=int((log["spike"] & R).sum()))


def kept_defects(log, ok):
    used = ok.any(1)
    return dict(spike=int((log["spike"] & ok).sum()), freeze=int((log["freeze"] & ok).sum()), lag_eps=int(((log["lag"] > 0) & used).sum()),
                swap_eps=int((log["swap"] & used).sum()), warp_eps=int((log["warp"] & used).sum()))
