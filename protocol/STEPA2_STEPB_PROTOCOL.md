# Protocol of round 2 (Step A.2, fresh episodes for the revised rules) and of the closed-loop benchmark (Step B)

> **Edited copy for public release.** This text was written and frozen (file hashes stored locally) before the held-out data was scored.
> It was not filed with a public registry, and this repository has a single release commit, so the date cannot be checked from here.
> Edited for release: file paths and file names were adapted to this repository, and references to material that is not part of it were
> shortened. Episodes, limits, measures and expectations were not changed. Outcomes: see `OUTCOMES.md`. This copy is **not** byte-identical to the frozen file, and no
> hash of the original is claimed for it.

Names: "Step A" is round 1, "Step A.2" is round 2, "v1.5" the original rules, "v1.6" the revised rules, "canary" the mount check.

Frozen before any Step A.2 held-out episode was opened or scored and before any policy was trained on corrupted or remediated data. Hashes of this file, all code, rig files and manifests were stored, and held-out scoring and every Step B run stopped if one of them had changed.

## 0. What had been seen before this freeze
- All Step A results, including its held-out set. The four v1.6 changes were motivated by them. This is why Step A.2 uses new episodes.
- For Step A.2: metadata (episode index, length) and file existence only. Files were downloaded, none was opened. The scoring scripts were dry-run on Step A's calibration episodes.
- For Step B, transfer-cube task: clean demonstrations; nine clean-only training runs (below); joint statistics; optical flow of the clean pictures; pictures of the shifted camera and their flow were generated but not trained on, gated or viewed.
- For Step B, insertion task: defect generators, gate adapter, mount canary and row selection were developed and tested there with injected defects. No insertion policy is part of the results. An insertion pilot was started and stopped before giving a success rate.

# Part 1. Step A.2

## 1.1 Gate v1.6 = frozen v1.5 plus four changes
Everything not listed is the frozen v1.5 engine. Rig values: `data/round2/rig_reference.json`.
1. **V-HOLD with a rest-flow margin**, only on rigs marked `encoder_quantized: true` (droid, aloha, yam). An identical-pose run of 1/3 s or more is a HOLD only if the mean own-wrist flow (p90) over the trailing 0.5 s of the run exceeds `hold_flow`. Rule for the value: the larger of (a) the 5th percentile of this statistic over injected 1 s holds with at least 5 mm or 2 degrees of motion error and (b) 1.25 x the 95th percentile over natural identical runs, both on the 10 calibration episodes. Values: aloha 0.733, droid 2.504, yam 0.271 px. Only yam has natural identical runs in calibration, so (b) is untested on aloha and droid. FastUMI keeps the v1.5 rule.
2. **V-SUPPORT**: an empty flow band above 0.6 m/s uses the rig's median flow of smooth 0.3-0.6 m/s steps, scale 1.0. Because faster motion should give more flow, this is a lenient floor for support: it removes false flags and may miss a jump during fast camera motion.
3. **Swap-First**: the pairing check runs before the other gates. The statistic and its 0.30 margin are unchanged, so any change in recall comes only from the denominator. Injected-swap recall is reported on clean controls (episodes where the natural check does not fire); natural flags are listed separately and looked at. For transparency recall over all episodes is reported too.
4. **`grip_idle_value`** in the rig YAML (droid 0.0): a channel that never leaves its declared idle value is not called dead. Consequence: a truly stuck-at-zero DROID gripper would now be missed. FastUMI has no idle value, so all-zero channels are still flagged.

LIN alarms on ALOHA (straight-line readings) are known from calibration (5 of 20 segments) and are **not** fixed by v1.6.

## 1.2 Manifest (`data/round2/manifest.csv`, seed 20261223, episodes of at least 10 s, disjoint from the round 1 manifest and both screen lists)
60 FastUMI-100K (30 two-hand, 30 one-hand; about half from Step A's tasks, half from tasks never used), 20 DROID, 20 ALOHA static from five tasks not in Step A (coffee, coffee_new, tape, thread_velcro, fork_pick_up), 20 YAM.
Exceptions: (a) Step A had used all remaining long episodes of its three ALOHA tasks, hence new tasks; (b) it had also used all 80 episodes of the YAM set, so YAM comes from `yam-ultrawide-teleop`, same uploader and robot type but a **different wrist lens**. This makes the YAM test harder than a same-rig test, because the calibration flow values come from the other lens; (c) one one-hand task has no video files upstream; its 3 episodes were replaced by one more unseen episode from each of three other new tasks. Calibration values are the frozen Step A ones; nothing is refitted.

## 1.3 Measures, v1.5 beside v1.6 (`transfer/score_round2.py`, `transfer/analyze_round2.py`), 10,000 episode-cluster bootstrap, 95%
Clean 50-step window retention; share of clean segments (10-30 s) with an alarm and seconds per alarm onset (ARL_0); low-motion precision of speed flags above 0.6 m/s and false-positive rate on genuine fast steps; recall of injected 0.3/1/3 s holds (four onsets per arm-episode) restricted to at least 5 mm or 2 degrees of motion error; burst recall; swap recall; dead-gripper flags, judged by looking at the video.

## 1.4 Expectations
- C1 A2 clean-segment alarms: v1.6 lower than v1.5 and at most 20%.
- C2 1 s hold recall on moving segments: at least 85% on A2 with v1.6.
- C3 Retention with v1.6: at least 98% on A2 and 99% on A1.
- C4 A1 speed-flag precision of v1.6 at least that of v1.5, false positives on genuine fast steps at most 2%. With 60 episodes there may be fewer than 20 flags.
- C5 Swap recall on clean two-hand FastUMI at least 90%. ALOHA stays low.
- C6 No false dead-gripper flag on DROID; every all-zero FastUMI channel still flagged.

# Part 2. Step B

## 2.1 Task, policy, evaluation (locked)
- Primary and only task: `gym_aloha/AlohaTransferCube-v0`, 50 human demonstrations (`lerobot/aloha_sim_transfer_cube_human`, 400 steps, 50 Hz). Insertion is not run: it does not fit the GPU budget.
- Policy: ACT from LeRobot 0.7, unmodified network (ResNet18, chunk 100, KL weight 10), top camera at 240x320, joint state. 4,000 steps, batch 16, AdamW 1e-4 (backbone 2e-5), weight decay 1e-4, warm-up 300, cosine decay over the last 40%, bfloat16, temporal ensembling 0.01. Same for every arm. This is a **short** training budget compared with the published recipe.
- Clean pilots, success over 100 rollouts on states 1,000,000+ (never reused): batch 64: 3,000 steps 60%, 6,000 steps 66%; batch 16: 4,000 steps 65% and 68% (two seeds). 50 rollouts: 1,200 steps 30%; batch 32, 3,000 steps 44%. One 300-step timing run 1%, one batch-64 run stopped before evaluation, one 200-step smoke test of the runner 0%. Chosen: batch 16, 4,000 steps, about 42 s per run.
- Training seeds 20261222, 20261223, 20261224. The defect draw uses the same seed, so each training seed is also a new corruption draw. Each run is evaluated on 50 initial states, 2,000,000 + 1,000 x seed index + i, identical for all arms: 150 matched rollouts per cell. Success = reward 4 within 400 steps, clean physics and clean pictures.

## 2.2 Defects (`closedloop/defects.py`), in demonstrations only
Percentages are of the 50 episodes, rounded half up. Higher doses contain the lower ones (18 of 50 at 35%, 13 at 25%, 5 at 10%, 8 at 15%).
- **D1 spikes**: 6 events of 2-5 frames per affected episode; the whole joint row (reading and command) jumps by 44 clean standard deviations x U(0.7, 1.3), random sign, and snaps back. **The amplitude is set by the requested 4-10x inflation of the MEAN_STD scale, not by robot physics**; it stands for corrupt packets. Anchor 35%, curve 10/25/50%.
- **D2 silent freeze**: two holds of 1.0-2.0 s per affected episode, readings and commands repeat while the video runs, then a catch-up jump; onsets where the arm moves. Anchor 40%, curve 10/25/50%.
- **D3 camera lag**: pictures 8 frames (160 ms) late for the whole episode. Anchor 40%, curve 10/25/50%. The 4-frame dose is not trained; its detection on insertion was 32 of 40.
- **D4a knocked camera**: the same shift of 15% of the width and 12% of the height plus 6.5 degrees in 40% of episodes, edges replicated.
- **D4b swap**: left and right arm channels exchanged against the picture in 20%.
- **D5 cocktail**: independent draws of 20% spike episodes, 15% with one 1.5 s freeze, 10% with 6-frame lag, 10% swapped.

## 2.3 Arms
- **0** clean oracle, MEAN_STD. **1** naive, MEAN_STD. **2** QUANTILES [q01, q99] with clip at 1.5 (state, targets and evaluation input).
- **3a** Argus: steps above max(30 mm, 5 x episode p95) masked with neighbours. **3b** hard-delete: every episode in which the v1.6 gate raises anything is removed. Both on D1 and D5.
- **4** v1.6 gate: rows t-1, t, t+1 around a bad pose are removed from the L1 chunk loss (`action_is_pad`), from the start frames and from the normalisation statistics; longer freezes are quarantined the same way as a segment; episodes with a lag or swap flag are quarantined whole. MEAN_STD on the remaining rows.
- **4 + canary**, D4a only: Gate 1 registers the first picture of an episode to a commissioning picture; a shift above 5 mm on the table or 2 degrees quarantines the episode. The commissioning picture comes from the other task's demonstrations. A site that notices the knock and re-records would have the clean oracle by construction; that is not claimed as a result.
- Controls: clean data with arm 2 and clean data with arm 4. They are the zero-dose points of the curves.
- Masks come from the detectors, never from the defect log.

Sim adapter: no wrist video exists in these demonstrations, so the witness is the policy's own **top camera**. HOLD uses flow of the arm's image half; lag uses summed gripper speed against flow of the whole picture; pairing uses own against other half. Limits are the frozen ones (69.5 ms with half-agreement, 0.30 pairing margin). Skew is not tested. The rig profile is fitted on 10 clean insertion demonstrations.
Known from insertion: swap detection finds about 7 of 10, so arm 4 will keep some swapped episodes.

53 cells x 3 seeds = 159 runs, about 115 min of training on one RTX 5090; the planned budget was 75-110 min.

## 2.4 Analysis (`closedloop/analyze.py`)
Success with Wilson and 10,000-resample bootstrap 95% intervals. Differences on matched seed and state: exact McNemar, sign-flip permutation, bootstrap. The rollout interval treats the three trained policies as fixed; a second interval also resamples training seeds and is the honest one for "would this hold for a new training run". Three seeds are few.
Primary family, Holm-corrected at 0.05: arm 4 against arm 1 on D1, D2, D3, D4b, D5; arm 4 + canary against arm 1 on D4a; arm 4 against hard-delete on D5; arm 4 against quantiles on D5. All else is descriptive. Diagnostics: scale inflation, rows kept, bad rows kept, detection counts, wall time. No run is repeated or dropped; a crash is rerun with the same seed and reported.

## 2.5 Expectations
- H1 D1: naive falls clearly below the oracle; the gate returns to within 10 points of it.
- H2 D1: quantiles hold at low dose and fail at 50%, where more than 1% of rows lie beyond each quantile.
- H3 D2: naive and quantiles lose success, because neither changes the frozen rows; the gate recovers. The size is uncertain: a freeze barely moves the scale.
- H4 D3 and D4b: naive and quantiles lose; the gate recovers for lag, partly for swap.
- H5 D4a: arm 4 without a physical reference does not beat naive (it cannot see the shift); with the canary it does.
- H6 D5: gate beats naive; it beats hard-delete because it keeps more episodes. The second part is uncertain: hard-delete still keeps about half of the demonstrations.
- H7 Clean data: the gate costs nothing (within 10 points of the oracle).

A null result on any of these will be reported as such. Later additions will be marked post hoc.
