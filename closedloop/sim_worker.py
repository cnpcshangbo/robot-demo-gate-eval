"""Steps a block of gym_aloha environments (gym_aloha 0.1.1, MuJoCo 2.3.7, unmodified physics). Started by act.Simulators.

stdin lines: 'reset s0 s1 ...' | 'step'. stdout: one line per command.
"""
import collections
import os
import sys
from multiprocessing import resource_tracker, shared_memory

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import gym_aloha.env as env  # noqa: E402
import gym_aloha.tasks.sim as sim  # noqa: E402


def observation(self, physics):
    """Same state as gym_aloha; only the 'top' picture is rendered because the other two are never used."""
    return collections.OrderedDict(qpos=self.get_qpos(physics), images=dict(top=physics.render(height=480, width=640, camera_id="top")))


sim.BimanualViperXTask.get_observation = observation
task, name, lo, hi, n = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
mem = shared_memory.SharedMemory(name=name)
resource_tracker.unregister(mem._name, "shared_memory")
k = n * 240 * 320 * 3
img = np.ndarray((n, 240, 320, 3), np.uint8, mem.buf, 0)
q, a = np.ndarray((n, 14), np.float64, mem.buf, k), np.ndarray((n, 14), np.float64, mem.buf, k + n * 112)
reward, done = np.ndarray((n,), np.float64, mem.buf, k + n * 224), np.ndarray((n,), np.float64, mem.buf, k + n * 232)
E = [env.AlohaEnv(task, obs_type="pixels_agent_pos") for _ in range(lo, hi)]


def put(i, o):
    x = o["pixels"]["top"].astype(np.uint16)
    img[i] = ((x[::2, ::2] + x[1::2, ::2] + x[::2, 1::2] + x[1::2, 1::2] + 2) // 4).astype(np.uint8)
    q[i] = o["agent_pos"]


print("ready", flush=True)
for line in sys.stdin:
    c = line.split()
    for j, i in enumerate(range(lo, hi)):
        if c[0] == "reset":
            o, _ = E[j].reset(seed=int(c[1 + i]))
            put(i, o)
            reward[i] = done[i] = 0
        elif not done[i]:
            try:
                o, r, end, _, _ = E[j].step(a[i].copy())
            except Exception as x:          # a physics blow-up counts as a failed rollout
                reward[i], done[i] = -1, 1
                sys.stderr.write(repr(x)[:200] + "\n")
                continue
            put(i, o)
            reward[i], done[i] = max(reward[i], r or 0), float(end)
    print("ok", flush=True)
