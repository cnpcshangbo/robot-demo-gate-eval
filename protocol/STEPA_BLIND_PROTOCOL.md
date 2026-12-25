# Protocol of round 1 (Step A): blind test of the frozen three-gate engine on external corpora

> **Edited copy for public release.** This text was written and frozen (file hashes stored locally) before the held-out data was scored.
> It was not filed with a public registry, and this repository has a single release commit, so the date cannot be checked from here.
> Edited for release: file paths and file names were adapted to this repository, and references to material that is not part of it were
> shortened. Episodes, limits, measures and expectations were not changed. Outcomes: see `OUTCOMES.md`. This copy is **not** byte-identical to the frozen file, and no
> hash of the original is claimed for it.

Seed 20261222. Frozen before any held-out episode was scored. The hashes of this file, of all code and of the manifests were stored, and every held-out run stopped if one of them had changed.

## 1. What had been seen before this freeze
- Dataset metadata and one header episode per dataset (units, rotation order, fps, camera names).
- The calibration episodes in full, including a dry run of every script on them. The expectations in section 8 were written after that dry run, so they are informed by calibration data and by nothing held out.
- An earlier check had measured speed statistics on five FastUMI-100K tasks (`Fold_the_Suit`, `Pack_Skincare_Products`, `Clean_Desktop`, `take_items_out_of_drawer`, `wash_clothes`; 514 of 8,246,039 steps flagged). Those five tasks are excluded from every manifest here.
- Held-out files of the main manifest were downloaded before the freeze but not opened by any script. The files of the precision screen (section 3) are downloaded after the freeze.

## 2. Cohorts and main manifests (`data/round1/manifest.csv`)
Eligible: at least 10 s long. Drawn with a seeded generator from episode index and length only. The 10 lowest-ranked drawn episodes per rig (2 per task for FastUMI) are calibration and are never evaluated.

| Cohort | Rig | Source | fps | Pose | Calibration | Held-out |
|---|---|---|---|---|---|---|
| A1 | fastumi_dual | FastUMI-100K, 5 unseen two-hand tasks | 20 | tracker, xyz + Euler, gripper frame relative to start | 10 | 60 |
| A1 | fastumi_single | FastUMI-100K, 5 unseen one-hand tasks | 20 | same | 10 | 60 |
| A2 | droid | DROID 1.0.1, Franka, several institutions | 15 | robot forward kinematics | 10 | 30 |
| A2 | sailor | Austin Sailor, Franka | 20 | robot forward kinematics | 10 | 20 |
| A2 | aloha | ALOHA static (towel, candy, battery) | 50 | joint encoders, public vx300s model | 10 | 24 |
| A2 | yam | bimanual YAM, independent uploader | 30 | joint encoders, public YAM model | 10 | 20 |

Totals: A1 120 held-out episodes over 10 tasks; A2 94 over 4 platforms and at least 3 organisations.

## 3. Precision screen (`data/round1/manifest_screen.csv`)
Calibration showed that steps above 0.6 m/s are very rare, so the main cohorts will hold few speed-type flags. A second seeded draw, disjoint from the main manifest, has 1,500 FastUMI episodes (150 per task) and 765 A2 episodes (DROID 600, ALOHA 115, YAM 50). Only the pose is read first. Episodes with at least one step above 0.6 m/s (a necessary condition of every speed-type flag) go forward, at most 150 per cohort by seeded draw; only these get video. The screen feeds Table A1 and the ledger. It is a selected sample: it is never used for retention, false-alarm rate per episode, or Table A4.

## 4. Frozen rules (no limit changed)
The rules were developed at 30 fps on data that is not included here. Only constants that stand for a duration are converted, as seconds x fps. At 30 fps the engine gives the same output, bit for bit, as the version used in development.

**Time constants (rounded to whole frames):** evidence window 0.5 s; abort count 1/3 s of bad steps inside the window; longest maskable gap 0.30 s; excursion 3 s; lag search +-0.5 s; block 30 s; Gate-1 opening check 2 s. Windows for training are 50 steps at the native rate.

**Gate 1:** action all zero, opening all zero in the first 2 s; timestamps repeated, reversed or more than 1.5 intervals apart; schema.
**Gate 2 (uses data up to the current step only):**
- TELE: speed > 3.0 m/s.
- FAST: 1.5 < speed <= 3.0 m/s without camera support. INNOV: 0.6 <= speed <= 1.5 m/s and second difference of position > max(20 mm, median + 5 x 1.4826 x MAD of the rig), without camera support. Below 0.6 m/s no speed-type flag is raised (noise-normalised); above it the witness check applies.
- Camera support: own-wrist flow p90 at least the calibration median flow of smooth steps in the same speed band (0.6-0.8, 0.8-1.0, > 1.0 m/s; at least 20 steps, else the next slower band; if no band has 20 steps there is **no support**, as in the frozen code).
- NAN: missing pose. LIN: 3 or more steps with second difference < 2e-6 m while moving.
- HOLD: 3 or more bit-identical poses with motion evidence (flow above the rig's rest level), or 1/3 s of identical poses regardless.
- DIVF: mean median-flow over 0.5 s above the rig limit while the pose moved < 5 mm and < 1 degree.
- Gyro and stall checks are off because these corpora have no IMU. This is a missing witness, not a sensor failure.
- Action mask: a bad pose at t masks actions t-1, t, t+1. A gap of at most 0.30 s is masked; 1/3 s of bad steps in 0.5 s is an abort.
**Gate 3 (whole episode):** lag and skew between pose rotation speed and own-wrist flow; the whole block and both halves must agree in sign, magnitude is the smallest of the three. Limits are 99.5th percentiles fixed beforehand on data that is not included here: lag 69.5 ms, skew 0.0270, rest jitter 1.538 mm. Correlation below 0.30 in any part means "not assessable", which is not a flag. L/R camera swap: on both arms the other wrist camera correlates better than the own one by at least 0.30.
**Verdict:** REJECT for dead action, swap, or corroborated mask share > 20%; REVIEW for a Gate-3 flag, dead opening or > 5% masked; otherwise MASKED_PASS or PASS.

**Per-rig label-free fit from the 10 calibration episodes:** flow bands, rest flow, DIVF limit, second-difference scale, lag origin (`data/round1/rig_reference.json`, frozen). On all six rigs no flow band reached 20 smooth steps above 0.6 m/s, so camera support is unavailable everywhere and every INNOV/FAST candidate will be flagged.

**Interpretation choice.** The 20 mm second-difference limit is kept literally at every fps. Physically it means a different acceleration at each rate.

**Secondary variants, declared now, reported beside and never instead of the frozen arm:**
- V-HOLD: a long identical run also needs motion evidence. Reason: encoder poses of a resting robot repeat exactly.
- V-ACCEL: the second-difference limit scaled by (30/fps) squared.
- V-SUPPORT: an empty flow band uses the rig's median flow at 0.3-0.6 m/s.

## 5. Arms
0 unfiltered; 1 delete an episode if the frozen mask has any frame; 2 speed rule 0.6 m/s (20 mm per step at 30 fps); 3 relative step rule from Pantheon's Argus, step >= max(30 mm, 5 x episode p95); 4 frozen three-gate mask. Arms 2-4 use the same three-row action mask. All intervals: 10,000 cluster-bootstrap resamples by episode, 95% percentile.

## 6. Tables
**A1 precision.** Speed-type flags on steps above 0.6 m/s, without HOLD/LIN/DIVF frames. Witness for A2: fixed scene cameras, which no gate reads. FastUMI has only gripper cameras, so its witness is p99.9 of the wrist flow; the gate can read p90 of the same video, therefore **A1 precision is not independent**. (With empty flow bands the gate never uses flow for speed-type flags, which removes most of that dependence; it will still be labelled.) Measures:
- low-motion precision: share of flagged steps whose image motion is below the 10th percentile of the rig's smooth steps at 0.3-0.6 m/s;
- mixture precision (`transfer/analyze_round1.py`, function `mixture`), only if there are at least 20 smooth reference steps above 0.6 m/s;
- false-positive rate on genuine fast steps: steps of 0.6-3 m/s, not isolated spikes, with image motion at least the median of the 0.3-0.6 m/s steps;
- a visual audit of at least 30 flagged events and 30 unflagged fast steps drawn by seed, judged by the same analyst from frame strips. This audit is not blinded.
- HOLD alarms: share with wrist flow above the rest level.

**A2 retention.** 50-step windows with at most 10 masked rows and a good first row, over windows free of steps above 3 m/s. Leaked spikes: unmasked rows inside accepted windows that are (a) isolated spikes, step >= 20 mm and >= 4 x the median of the ten neighbouring steps, or (b) above 3 m/s. The action is the step in the previous gripper frame, computed the same way for all rigs. Standard deviation before and after, millimetres.

**A4 fault injection.** One segment per arm-episode, 10-30 s, free of steps above 1.5 m/s, missing poses and isolated spikes. Identical runs do not exclude a segment, so the control rate contains them. A detection must be new against the unmodified copy.
- (i) step (permanent offset) and burst (5 frames of independent offsets), 10/25/50/100 mm; (ii) hold-last-value 0.15/0.30/1.0/3.0 s; (iii) camera stream shifted by 1/2/4/6 native frames; (iv) L/R wrist cameras exchanged, two-arm rigs; (v) hand-eye offset 10/25/50/100 mm and 1/3/5 degrees, and the same offsets as a tripod (world frame) error.
- Clean control: share of segments with any alarm and any abort, and seconds per alarm onset (ARL_0). MDF: smallest dose from which recall stays at or above 80% (90%).
- Static offsets: AUC of a 5-fold, episode-grouped logistic regression on own-camera correlation, lag deviation, rest jitter, second-difference p95 and mask share.

**A5.** Non-blank, non-comment lines of the shared core and of each adapter, calibration wall time, milliseconds per frame with and without optical flow.

## 7. Ledger rules (Table A3, `transfer/score_round1.py`, function `ledger_rows`)
Swap flag; identical pose for >= 1/3 s, split by whether the wrist camera moves; image difference < 0.02 grey levels for >= 3 frames at pose speed > 0.1 m/s; timestamp faults; video/pose count mismatch; lag, skew and jitter flags; all-zero gripper channel; snap-back (jump of >= 20 mm that returns to within half its size in 3 s); jump without return. LeRobot conversions write timestamps as index/fps, so a clean timestamp column is not evidence of a clean recorder clock. Entries are candidates until the strip has been looked at.

## 8. Expectations, to be marked met or not met
- E1 Retention of the frozen mask is at least 95% on A1 and 90% on A2.
- E2 On A1, segment false-alarm rate is at most 10%. On A2 it **exceeds** 10%, driven by HOLD on resting encoder robots (YAM first), and V-HOLD brings it below the frozen value.
- E3 Steps and bursts of 50 mm or more: recall at least 95% on both cohorts. 10 mm steps: recall below 20%.
- E4 Holds of 1 s or more: new-alarm recall at least 95% on both cohorts.
- E5 Lag of 4 frames: recall at least 90% on A1. On A2 below 80% overall because `sailor` (128-pixel wrist video) and `aloha` are often not assessable.
- E6 Camera swap: recall at least 90% on fastumi_dual, no false swap on clean episodes; aloha recall low.
- E7 Static offsets: AUC between 0.45 and 0.60 for every dose on both cohorts (nullspace holds).
- E8 Speed-type flags on A1 have low-motion precision above 80%.
- E9 Adapter of 0 lines (Tier 0, pose given) or 250-400 lines (Tier 1A, joint angles), all checks in under 3 s per episode.

Any analysis added after the freeze will be marked post hoc.
