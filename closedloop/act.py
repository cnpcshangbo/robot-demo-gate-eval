"""ACT (LeRobot 0.7 network, unmodified) with the demonstrations held in GPU memory, and batched closed-loop evaluation."""
import os
import subprocess
import time
from multiprocessing import shared_memory

import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACT

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
HP = dict(steps=4000, batch=16, lr=1e-4, lr_backbone=2e-5, weight_decay=1e-4, chunk=100, kl=10.0, ensemble=0.01, warmup=300)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIM_PYTHON = os.environ.get("SIM_PYTHON", "python")     # interpreter with gym_aloha, may be another environment


def build(chunk):
    c = ACTConfig(input_features={"observation.images.top": PolicyFeature(FeatureType.VISUAL, (3, 240, 320)), "observation.state": PolicyFeature(FeatureType.STATE, (14,))},
                  output_features={"action": PolicyFeature(FeatureType.ACTION, (14,))}, chunk_size=chunk, n_action_steps=chunk)
    return ACT(c).to("cuda")


def norm_stats(q, a, ok, kind):
    """Shift and scale of state and action from the usable rows. meanstd, or quantile [q01, q99] with a clip at 1.5."""
    out = dict(clip=None if kind == "meanstd" else 1.5)
    for k, x in (("q", q), ("a", a)):
        x = x[ok]
        if kind == "meanstd":
            shift, scale = x.mean(0), x.std(0)
        else:
            lo, hi = np.quantile(x, 0.01, 0), np.quantile(x, 0.99, 0)
            shift, scale = (lo + hi) / 2, (hi - lo) / 2
        out[k] = (shift.astype(np.float32), np.maximum(scale, 1e-2).astype(np.float32))
    return out


def normalise(x, s, clip):
    x = (x - s[0]) / s[1]
    return x if clip is None else x.clamp(-clip, clip)


def pictures(x):
    m, s = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x.permute(0, 3, 1, 2).float() / 255 - m) / s


class Demonstrations:
    """img: uint8 on the GPU, first the 50 clean episodes, then the same episodes seen by the knocked camera. ok: usable rows.
    lag: frames by which the picture of an episode is late. warp: episodes that use the knocked-camera pictures."""

    def __init__(self, img, q, a, ok, st, lag, warp):
        gpu = lambda x: torch.as_tensor(np.asarray(x), device="cuda")
        s = {k: tuple(map(gpu, st[k])) for k in ("q", "a")}
        self.img, self.T = img, q.shape[1]
        self.q, self.a = normalise(gpu(q).float(), s["q"], st["clip"]), normalise(gpu(a).float(), s["a"], st["clip"])
        self.ok, self.start = gpu(ok), torch.nonzero(gpu(ok))
        self.lag, self.offset = gpu(lag).long(), gpu(np.asarray(warp).astype(int) * len(q)).long()

    def batch(self, g, bs, H):
        e, t = self.start[torch.randint(len(self.start), (bs,), device="cuda", generator=g)].T
        h = t[:, None] + torch.arange(H, device="cuda")
        pad = h >= self.T
        h = h.clamp(max=self.T - 1)
        pad = pad | ~self.ok[e[:, None], h]                 # untrusted actions are left out of the loss like padding
        return self.img[e + self.offset[e], (t - self.lag[e]).clamp_min(0)], self.q[e, t], self.a[e[:, None], h], pad


class Trainer:
    """One compiled network per process; every run re-initialises all weights from a freshly built model with its own seed."""

    def __init__(self, hp=HP):
        torch.cuda.empty_cache()
        self.hp, self.net = hp, build(hp["chunk"]).train().to(memory_format=torch.channels_last)
        for x in self.net.modules():
            if isinstance(x, torch.nn.MultiheadAttention):  # same mathematics, faster kernel; the weights were discarded anyway
                x.forward = (lambda f: lambda *a, **k: f(*a, **{**k, "need_weights": False}))(x.forward)

        def loss(I, q, A, pad):
            y, (mu, logvar) = self.net({"observation.images": [pictures(I)], "observation.state": q, "action": A, "action_is_pad": pad})
            v = (~pad).unsqueeze(-1)
            l1 = ((y.float() - A).abs() * v).sum() / (v.sum() * 14).clamp_min(1)
            kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean().float()
            return l1 + hp["kl"] * kl, l1
        self.loss = torch.compile(loss)

    def run(self, data, seed):
        hp, m = self.hp, self.net
        torch.manual_seed(seed)
        np.random.seed(seed % 2 ** 31)
        m.load_state_dict(build(hp["chunk"]).state_dict())
        m.train()
        g = torch.Generator("cuda").manual_seed(seed)
        torch.manual_seed(seed)
        backbone = [p for n, p in m.named_parameters() if n.startswith("backbone") and p.requires_grad]
        other = [p for n, p in m.named_parameters() if not n.startswith("backbone") and p.requires_grad]
        opt = torch.optim.AdamW([dict(params=other, lr=hp["lr"]), dict(params=backbone, lr=hp["lr_backbone"])], weight_decay=hp["weight_decay"], fused=True)
        n = hp["steps"]
        cosine = lambda i: 0.5 * (1 + np.cos(np.pi * (i - n * 0.6) / (n * 0.4))) * 0.95 + 0.05
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / hp["warmup"]) * (1 if i < n * 0.6 else cosine(i)))
        t, l1 = time.time(), None
        for _ in range(n):
            b = data.batch(g, hp["batch"], hp["chunk"])
            with torch.autocast("cuda", torch.bfloat16):
                L, l1 = self.loss(*b)
            opt.zero_grad(set_to_none=True)
            L.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
            opt.step()
            sched.step()
        torch.cuda.synchronize()
        return {k: v.detach().clone() for k, v in m.state_dict().items()}, time.time() - t, float(l1)


class Simulators:
    """n environments in a few worker processes; pictures, states and actions go through shared memory."""

    def __init__(self, task, n=50, workers=4):
        k = n * 240 * 320 * 3
        self.n, self.mem = n, shared_memory.SharedMemory(create=True, size=k + n * 240)
        view = lambda shape, kind, at: np.ndarray(shape, kind, self.mem.buf, at)
        self.img, self.q, self.a = view((n, 240, 320, 3), np.uint8, 0), view((n, 14), np.float64, k), view((n, 14), np.float64, k + n * 112)
        self.reward, self.done = view((n,), np.float64, k + n * 224), view((n,), np.float64, k + n * 232)
        c, script = np.linspace(0, n, workers + 1).astype(int), os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_worker.py")
        self.p = [subprocess.Popen([SIM_PYTHON, "-W", "ignore", script, task, self.mem.name, str(u), str(v), str(n)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                  for u, v in zip(c[:-1], c[1:])]
        self._wait()

    def _wait(self):
        for p in self.p:
            assert p.stdout.readline(), "a simulation worker died"

    def command(self, x):
        for p in self.p:
            p.stdin.write(x + "\n")
            p.stdin.flush()
        self._wait()

    def close(self):
        for p in self.p:
            p.stdin.close()
            p.wait()
        self.img = self.q = self.a = self.reward = self.done = None
        self.mem.close()
        self.mem.unlink()


@torch.no_grad()
def evaluate(net, st, sim, seeds, hp=HP, horizon=400):
    """Highest reward and last step of each rollout, with temporal ensembling of the action chunks."""
    H, n = hp["chunk"], len(seeds)
    s = {k: tuple(torch.as_tensor(x).cuda() for x in st[k]) for k in ("q", "a")}
    sim.command("reset " + " ".join(map(str, seeds)))
    total, weight, end = torch.zeros(n, horizon + H, 14, device="cuda"), torch.zeros(horizon + H, device="cuda"), np.full(n, -1)
    for t in range(horizon):
        x, q = torch.as_tensor(sim.img.copy()).cuda(), normalise(torch.as_tensor(sim.q.copy()).cuda().float(), s["q"], st["clip"])
        with torch.autocast("cuda", torch.bfloat16):
            y = net({"observation.images": [pictures(x)], "observation.state": q})[0].float()
        k = np.exp(-hp["ensemble"] * t)
        total[:, t:t + H] += k * y
        weight[t:t + H] += k
        sim.a[:] = (total[:, t] / weight[t] * s["a"][1] + s["a"][0]).double().cpu().numpy()
        before = sim.done.copy()
        sim.command("step")
        end[(sim.done > 0) & (before == 0)] = t
        if (sim.done > 0).all():
            break
    return sim.reward.copy(), end
