"""Trains and evaluates the 53 cells x 3 seeds = 159 policies. Resumable: a finished run is a JSON file.

usage: python -m closedloop.run_benchmark [output folder] [max_runs] [training steps]
One policy takes about 50 s of training and 25 s of evaluation on an RTX 5090. The original study ran both in parallel processes;
this version runs them one after the other. GPU training is not bit-reproducible, so single runs will differ from the shipped results.
"""
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from . import DATA, SEEDS, TASK
from .arms import NORMALISATION, cells, clean_data, corpus, detect, detection_log, kept_defects, usable_rows


def main(out, limit, steps):
    pool = get_context("fork").Pool(4)          # before the GPU is touched
    import torch

    from .act import HP, Demonstrations, Simulators, Trainer, build, evaluate, norm_stats
    os.makedirs(out, exist_ok=True)
    clean, hp = clean_data(), dict(HP, steps=steps)
    img = torch.cat([torch.as_tensor(np.load(f"{DATA}/{TASK}_img{x}.npy")).cuda() for x in ("", "_knocked")])
    trainer, sim, net, cache, done = Trainer(hp), Simulators(TASK), build(hp["chunk"]).eval(), {}, 0
    for i, s in enumerate(SEEDS):
        for condition, arm in cells():
            path = f"{out}/{condition}__{arm}__{s}.json"
            if os.path.exists(path) or done >= limit:
                continue
            if (condition, s) not in cache:
                q, a, flow, log = corpus(condition, s, clean)
                cache = {(condition, s): (q, a, log, *detect(q, flow, log, clean, pool))}
            q, a, log, G, moved = cache[(condition, s)]
            ok = usable_rows(arm, G, moved, *q.shape[:2])
            st = norm_stats(q, a, ok, NORMALISATION[arm])
            weights, train_s, l1 = trainer.run(Demonstrations(img, q, a, ok, st, log["lag"], log["warp"]), s)
            net.load_state_dict(weights)
            t = time.time()
            reward, end = evaluate(net, st, sim, [2_000_000 + 1000 * i + j for j in range(50)], hp)
            oracle = norm_stats(clean["q"], clean["a"], np.ones(ok.shape, bool), NORMALISATION[arm])
            with open(path, "w") as f:
                json.dump(dict(cell=[condition, arm], seed=s, train_s=round(train_s, 1), l1=l1, start_rows=int(ok.sum()), rows=int(ok.size), episodes_used=int(ok.any(1).sum()),
                               norm=dict(kind=NORMALISATION[arm], q=st["q"][1].tolist(), a=st["a"][1].tolist()), oracle_norm_q=oracle["q"][1].tolist(),
                               det=detection_log(G, moved, log), bad_kept=kept_defects(log, ok), eval_s=round(time.time() - t, 1), reward=reward.astype(int).tolist(),
                               success=(reward == 4).tolist(), end=end.tolist()), f)
            done += 1
            print(time.strftime("%H:%M:%S"), condition, arm, s, "success", float((reward == 4).mean()), flush=True)
    sim.close()
    pool.close()


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else f"{DATA}/runs", int(a[1]) if len(a) > 1 else 10 ** 6, int(a[2]) if len(a) > 2 else 4000)
