# robot-demo-gate-eval

Automatic quality checks for robot demonstration recordings, tested on data they weren't tuned on, and then tested again by training policies. This repository has the code, the per-episode results and one script that rebuilds every table.

The checks (called "gates" here) compare the recorded gripper pose with the wrist-camera video and mark rows that look wrong: jumps, frozen poses, late cameras, swapped left and right cameras. They need no labels. For a new rig you write 3 to 6 lines of configuration and give 10 calibration episodes.

## Results in short

**Part 1, transfer.** The rules were fixed first and then run on 334 episodes from five public sources (FastUMI-100K, DROID, Austin Sailor, ALOHA, YAM): 214 episodes in round 1, then 120 fresh episodes after one rule revision.

| Question | Gate | Simple baseline | Where it fails |
|---|---|---|---|
| How much clean handheld data survives? Share of clean 50-step windows, 120 FastUMI episodes | 99.3% [98.6, 99.8] | Deleting flagged episodes keeps 84.5% [76.9, 91.3]. A plain 0.6 m/s speed rule keeps 99.3% [98.9, 99.7], so this is a tie | On 94 robot-arm episodes the gate keeps 94.4% [91.9, 96.6]. Deletion keeps 41.3% [29.8, 53.8], the speed rule 100.0% [100.0, 100.0] |
| Are flagged fast steps suspicious? Share with too little image motion | Round 1, handheld: 65.0% [44, 83] (13 of 20). Larger screen of fast episodes: 45.2% [36.0, 55.2] (66 of 146) | Speed rule: 13.3% [6.4, 23.7] (17 of 128). Screen: 15.9% [10.8, 21.8] (111 of 698) | Round 2, robot arms, revised rules: 20.5% [7.1, 33.3] (9 of 44) |
| How often does it alarm on clean segments? | Round 1, handheld: 4.1% [1.2, 7.8] (7 of 172) | Speed rule: 11.0% [5.7, 17.0] (19 of 172) | Round 1, robot arms: 36.2% [27.0, 45.5] (50 of 138), against 2.2% for the speed rule |
| Does it notice swapped wrist cameras? Injected swaps found, FastUMI | Round 1: 81.7% [71.7, 91.7] (49 of 60). Round 2: 73.3% [56.7, 86.7] (22 of 30) | The speed rule can't see a swap | ALOHA: 0 of 24 and 1 of 20 |

**Part 2, closed loop.** 159 policies (ACT) were trained on 50 human demonstrations of one simulated task, with and without injected defects, and scored in 7,950 rollouts. Two of eight planned comparisons are significant, and they point in opposite directions:

- Frozen poses in 40% of the episodes: masking the frozen rows raises success from 34.7% to 46.7% (Holm p = 0.015). Clean data gives 57.3%, so it recovers about half of the loss. At 10% and 25% there was no gain.
- Knocked camera in 40% of the episodes: deleting those episodes *lowers* success from 58.7% to 44.7% (Holm p = 0.006).

The other six aren't significant. For late cameras the gate looked harmful at every dose above 10%, see Part 2 below. Several expectations written down in advance were not met; [`protocol/OUTCOMES.md`](protocol/OUTCOMES.md) lists all of them.

A clean window has no step above 3 m/s; it can still hold a subtler fault. Clean segments last 10 to 30 s and have no step above 1.5 m/s. Brackets are 95% intervals from 10,000 resamples of whole episodes. All tables are in [`results/TABLES.md`](results/TABLES.md).

## Rebuild the tables

```bash
git clone https://github.com/cnpcshangbo/robot-demo-gate-eval && cd robot-demo-gate-eval
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

It takes under a minute, needs no GPU and downloads no recordings. The script recomputes the tables from the CSV and JSON files in `data/`, writes them to `build/`, compares them with the shipped ones in `results/`, checks the headline numbers in this README and runs the unit tests. It exits with an error if anything differs. Values must agree to six digits, except the calibration-offset AUCs and one likelihood estimate, which move slightly with the library version.

## Part 1 in detail

### Test data

| Rig | Public dataset | fps | Round 1 | Round 2 |
|---|---|---|---|---|
| FastUMI handheld, two hands | `IPEC-COMMUNITY/FastUMI_100k_lerobot` | 20 | 60 | 30 |
| FastUMI handheld, one hand | same | 20 | 60 | 30 |
| DROID, Franka | `cadene/droid_1.0.1` | 15 | 30 | 20 |
| Austin Sailor, Franka | `IPEC-COMMUNITY/austin_sailor_dataset_lerobot` | 20 | 20 | none |
| ALOHA, two arms | `lerobot/aloha_static_*`, 3 tasks, then 5 others | 50 | 24 | 20 |
| YAM, two arms | `brandonyang/yam-vive-teleop`, then `yam-ultrawide-teleop` | 30 | 20 | 20 |

The second YAM set was recorded with a different, wider wrist lens, and round 2 still used the calibration from the first.

Episodes were drawn by a seeded generator from episode index and length. Each rig also has 10 calibration episodes, which are never scored. Round 2 shares no episode with round 1.

### What the gate checks

1. Gate 1: channels that are zero for the whole episode, and timestamp faults.
2. Gate 2, row by row using only past data: speed and second-difference limits with camera support, missing or interpolated poses, and poses that stand still while the camera moves.
3. Gate 3, per episode: delay and clock-rate difference between pose and video, jitter at rest, swapped wrist cameras.

Bad rows are masked, so the rest of the episode can still be used. The code is in [`demogate/gates.py`](demogate/gates.py).

Three limits of Gate 3 (delay 69.5 ms, clock rate 2.7%, rest jitter 1.538 mm) were set beforehand on data that isn't included here. They're constants in the code, and nothing here lets you re-derive them.

### Speed flags

The 65.0% in round 1 rests on 20 flagged steps. A separate screen of 150 handheld episodes, picked because they contain fast steps, gave 146 flags and a lower share, 45.2%. FastUMI has only gripper cameras, so the witness is a different statistic of the same video that the gate may read. It isn't an independent check, and it shows disagreement between pose and video, not pose accuracy. A simpler relative step rule was right more often here (8 of 9 flags), but it flags so little that it leaves 22 of 31 isolated position spikes in the training windows; the gate leaves 8.

The round 2 check on robot arms has the same weakness: it uses the wrist camera, which the revised gate also reads. Scene cameras, which the gate never reads, were the witness for the arms in round 1, but only 2 steps were flagged there.

In round 2, 36 of the 44 flags on robot arms come from a single ALOHA dataset, `aloha_static_fork_pick_up`. Its joint readings move in steps: during motion, 43% of its rows repeat the previous pose exactly, against 2% in the other four ALOHA sets. Without it only 8 flags are left, too few to say anything.

### Resting arms and the rule revision

Joint encoders repeat the same value when an arm rests, and the original rule took that for a frozen pose. After seeing round 1, the hold rule was changed to require wrist-camera motion on such rigs. The revised rules were then frozen and run on fresh episodes, next to the original ones:

| Round 2, clean segments with an alarm | Original rules | Revised rules |
|---|---|---|
| Robot arms together | 28.4% [19.8, 37.4] (27 of 95) | 14.7% [7.1, 23.4] (14 of 95) |
| YAM | 35.0% [22.5, 47.5] (14 of 40) | 2.5% [0.0, 7.5] (1 of 40) |
| ALOHA | 34.3% [17.1, 51.5] (12 of 35) | 34.3% [17.1, 51.5] (12 of 35) |

The revision is post hoc: round 1 suggested it. Round 2 is its only test, and it hasn't been validated on a third unseen cohort. The gain comes from YAM. ALOHA false alarms are an open problem. The price of the revision is that injected 1 s freezes with a pose error of at least 5 mm or 2 degrees are found in 95.4% [92.1, 98.0] (330 of 346) of cases instead of all of them. DROID is lowest with 86.2% [75.0, 95.0] (69 of 80).

### What the gate can't see

A constant calibration error leaves almost no trace in what the gate measures. We added fixed offsets of 10 to 100 mm and 1 to 5 degrees and asked a classifier to tell shifted from original episodes. Its AUC was 0.499 to 0.548 on the two cohorts, where 0.5 is a coin flip. An offset of the world frame changes nothing the gate reads. A hand-eye offset of 100 mm is slightly visible: 0.531 on handheld data, 0.548 on robot arms and 0.62 on ALOHA alone.

### Swapped cameras in FastUMI-100K

In 14 episodes of the public dataset, each arm's pose follows the *other* wrist camera. The recordings can't tell whether the videos or the poses were mislabelled. All 14 also have an all-zero gripper channel.

| Folder in `dual_arm/` | Episodes | Found in |
|---|---|---|
| `Arrange_Toothbrush_and_Toothpaste` | 3505, 3549, 3790 | round 1 |
| `Fold_the_Jeans` | 2617, 2643 | round 1 |
| `Dispose_of_Desktop_Debris` | 589 | round 2 |
| `Arrange_Toothbrush_and_Toothpaste` | 3702 | screen |
| `Fold_the_Jeans` | 2509, 2610, 2661, 2683, 2693, 2736, 2784 | screen |

That's 6 of 90 randomly drawn two-hand episodes: 5 of 60 in round 1 and 1 of 30 in round 2. The other 8 come from a separate screen of 112 two-hand episodes chosen because they contain fast steps, so don't read them as a rate. The correlations behind each case are in [`results/swapped_episodes.csv`](results/swapped_episodes.csv).

## Part 2 in detail

The task is `gym_aloha/AlohaTransferCube-v0`, with the 50 human demonstrations of `lerobot/aloha_sim_transfer_cube_human`. Defects were injected into the demonstrations only. Evaluation always uses clean physics and the original camera position. There are 53 cells (a defect and a way of handling it), each with 3 training seeds and 50 start states, which gives 150 rollouts per cell.

| Defect | No filter | Gate | Difference |
|---|---|---|---|
| None | 57.3% | 60.7% | same data, so the gap is training noise |
| Joint spikes, 35% of episodes | 46.7% | 46.7% | none |
| Frozen pose, 40% | 34.7% | 46.7% | significant |
| Camera 160 ms late, 40% | 54.7% | 48.7% | not significant |
| Knocked camera, 40%, gate plus mount check | 58.7% | 44.7% | significant, and worse |
| Left and right arms swapped, 20% | 41.3% | 54.0% | not significant after correction |
| Mixed | 39.3% | 52.7% | not significant after correction |

On the mixed defects, deleting every flagged episode gives 46.0%, and the difference from the gate isn't significant (Holm p = 0.44). A simple alternative that filters nothing, scaling the inputs by quantiles with a clip, gives 55.3%. The gate's 52.7% doesn't beat it (Holm p = 1).

For the joint spikes, two simpler ways did better than the gate's 46.7%: deleting flagged episodes gave 56.0% and the relative step rule 54.7%.

The frozen-pose gain shows up only at the higher doses:

| Frozen episodes | No filter | Quantile scaling | Gate |
|---|---|---|---|
| 10% | 56.0% | 54.0% | 53.3% |
| 25% | 46.7% | 46.7% | 46.7% |
| 40% | 34.7% | 40.7% | 46.7% |
| 50% | 32.7% | 35.3% | 46.7% |

Late cameras are the gate's worst case. It finds the late episodes and drops them whole, and that costs more than the delay does:

| Late episodes | No filter | Quantile scaling | Gate |
|---|---|---|---|
| 10% | 51.3% | 61.3% | 51.3% |
| 25% | 58.7% | 66.0% | 48.7% |
| 40% | 54.7% | 59.3% | 48.7% |
| 50% | 56.7% | 64.0% | 38.7% |

In both tables only gate against no filter at 40% was a planned comparison. Everything else in them is descriptive, as are the two spike results above.

How to read the two significant results:

- For the frozen pose, the three seeds changed by +20, -4, +20 points. The interval is [5, 19] for these three trained policies. It becomes [-3, 25] once the seeds are resampled too, so a new training run may show no gain.
- For the knocked camera, the seeds changed by -16, -12, -14 points, with intervals [-21, -7] and [-22, -6]. The mount check found every shifted episode, but dropping them removed 40% of the demonstrations. The camera was back in its original place at evaluation, so this doesn't show that a knocked camera is harmless.

GPU training isn't bit-reproducible. Two cells with identical training data differed by 12 points on one seed, so don't trust single-seed gaps of that size.

## Other limits

- Part 2 is one simulated task, one policy type, a short training budget (4,000 steps) and three seeds.
- The protocols in [`protocol/`](protocol) were written and frozen before scoring, but not filed with a public registry. The copies here were edited for release, as their first lines explain.
- 108 events were also reviewed on frame strips by an AI vision model (the "analyst" in the protocol), not by a human rater, and it wasn't blinded. Of 32 flagged handheld steps it called 17 clear faults, 3 genuine motion and 12 unclear. All counts are in `data/round1/visual_audit.csv`.
- None of the external datasets has an IMU, so checks that need one weren't tested.
- The defect lists in `data/round1/ledger_*.csv` are candidates from fixed rules, not confirmed faults.

## Cost of a new rig

Fitting took 0.2 to 6.6 s per rig, and the gates need 0.11 to 0.51 ms per frame on one CPU core (timed with the original, unpolished implementation). Optical flow is the slow part: 13 to 29 ms per frame. A two-arm config looks like this:

```yaml
state: observation.state
arms:
  arm1: {pos: [0, 1, 2], euler_xyz: [3, 4, 5], grip: 6, own: w1, other: w2}
  arm2: {pos: [7, 8, 9], euler_xyz: [10, 11, 12], grip: 13, own: w2, other: w1}
```

## Run it from the public recordings

No recordings are stored here. The scripts fetch exactly the files that were used, at pinned dataset revisions (`data/sources.json`), and no account is needed.

```bash
pip install -r requirements-raw.txt        # also needs ffmpeg
python -m transfer.download round1 --rig fastumi_dual --limit 2   # a small try-out
./run_from_raw.sh                          # Part 1: 14 GB, about 3 CPU hours; overwrites data/round1 and data/round2
python -m closedloop.prepare               # Part 2: 15 GB on disk, a few minutes
python -m closedloop.run_benchmark         # Part 2: about 4 hours on an RTX 5090
```

To fetch a source by hand:

```bash
hf download IPEC-COMMUNITY/FastUMI_100k_lerobot --repo-type dataset --revision 4cf7cca8fdc15d6f71ee0055553ce8a5e78aa9a0 --include "dual_arm/Fold_the_Jeans/*"
hf download lerobot/aloha_sim_transfer_cube_human --repo-type dataset --revision 6a43d500f101255823a9d2b9dc244eeb01a2cd31
```

`run_benchmark` needs LeRobot 0.7.0. Set `SIM_PYTHON` to a Python with `gym-aloha==0.1.1` and `mujoco==2.3.7`; it may be a separate environment. New runs go to `cache/closedloop/runs`, so they don't touch the shipped ones; once all 159 are done, `python -m closedloop.analyze cache/closedloop/runs` prints their success rates and tests.

## Folders

| Path | Content |
|---|---|
| `demogate/`, `configs/` | The gate, the dataset reader, calibration, optical flow, one config per rig |
| `transfer/` | Part 1: episode draw, download, scoring, tables |
| `closedloop/` | Part 2: defects, training, evaluation, tables |
| `data/` | Inputs of the tables, described in [`data/README.md`](data/README.md) |
| `results/` | Generated tables |
| `protocol/` | What was fixed before each test |
| `third_party/` | Two public robot models for forward kinematics |

## Licence and credits

The MIT licence covers this project's own contribution, that is the code and the measurements. It grants no rights in the recordings, which belong to their authors and keep their own terms. On Hugging Face, the DROID, Sailor and YAM sets and five of the ALOHA sets are tagged Apache-2.0; the other three ALOHA sets and the simulated demonstrations are tagged MIT. The FastUMI-100K copy has no licence tag, so check with its authors before you reuse it. `third_party/` has its own licence files.

The relative step rule used as a baseline is a re-implementation of a rule from [Argus](https://pantheon.inc/blog/argus) by Pantheon. The policy network is ACT from [LeRobot](https://github.com/huggingface/lerobot). This project isn't affiliated with any of the dataset authors.

Contact: Bo Shang, bshang@umd.edu. To cite, see [`CITATION.cff`](CITATION.cff).
