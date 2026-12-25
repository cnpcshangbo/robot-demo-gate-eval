"""Part 2: closed-loop effect of recording defects and of filtering them (one simulated ALOHA task, ACT policies)."""
import os

from demogate.adapter import CACHE

TASK, CALIBRATION_TASK = "transfer_cube", "insertion"
SEEDS = (20261222, 20261223, 20261224)
DATA = os.path.join(CACHE, "closedloop")        # prepared demonstrations, flow, checkpoints
