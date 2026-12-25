# Expectations written in advance, and what happened

Numbers come from [`results/TABLES.md`](../results/TABLES.md) and `results/*.json`. The full wording of each expectation is in the two protocol files.

## Round 1

| | Expectation | Result | |
|---|---|---|---|
| E1 | Clean windows kept: at least 95% handheld, 90% robot arms | 99.3%, 94.4% | met |
| E2 | Clean-segment alarms: at most 10% handheld, above 10% on robot arms, lower if holds need wrist motion | 4.1%, 36.2%, 16.7% | met |
| E3 | Jumps and bursts of 50 mm or more found in at least 95%, 10 mm steps in less than 20% | lowest 97.8%; 0% | met |
| E4 | Holds of 1 s or more found in at least 95% | 100% | met |
| E5 | Camera 4 frames late: at least 90% handheld, below 80% robot arms | 95.3%, 56.5% | met |
| E6 | Injected camera swap found in at least 90% of two-hand FastUMI episodes, no false swap | 81.7%; five episodes flagged as recorded | **not met** |
| E7 | Constant offsets: AUC between 0.45 and 0.60 on both cohorts | 0.499 to 0.548 | met |
| E8 | Handheld speed flags: low image motion in more than 80% | 65.0%; 45.2% in the screen | **not met** |
| E9 | Adapter of 0 lines (pose given) or 250 to 400 lines (joint angles), under 3 s per episode | 3 to 4 and 5 config lines in round 1, so more than 0 and far fewer than 250; under 3 s only without optical flow | partly met |

## Round 2, revised rules

| | Expectation | Result | |
|---|---|---|---|
| C1 | Robot-arm alarms lower than before and at most 20% | 28.4% to 14.7% | met; ALOHA alone unchanged at 34.3% |
| C2 | 1 s holds with a real pose error found in at least 85% on robot arms | 95.4%; DROID 86.2% | met |
| C3 | Clean windows kept: at least 98% robot arms, 99% handheld | 99.2%, 99.7% | met |
| C4 | Handheld speed flags no less precise than before, at most 2% of genuine fast steps flagged | 42.9% to 60.0%; 0% | met, but on 7 and 5 flags only |
| C5 | Injected swap found in at least 90% of clean two-hand FastUMI episodes | 75.9% (22 of 29) | **not met** |
| C6 | No false dead-gripper flag on DROID, all-zero FastUMI channels still flagged | FastUMI part holds; no DROID episode had an all-zero channel | half untested |

## Closed loop

| | Hypothesis | Result | |
|---|---|---|---|
| H1 | Spikes: no filter clearly below clean, gate within 10 points of clean | both 10.7 points below clean | **not met** |
| H2 | Quantile scaling fails at 50% spikes | the scale is inflated 19 times, success is 50.0% against 45.3% without a filter | **not met** |
| H3 | Frozen poses: no filter and quantiles lose, the gate recovers | gate 12 points above no filter, still 10.7 below clean | partly met |
| H4 | Late camera and swapped arms: the gate recovers the loss | late camera: nothing to recover, gate 6 points lower; swapped arms: 12.7 points higher, Holm p = 0.076 | **not met** |
| H5 | Knocked camera: the gate alone does not help, with the mount check it does | first part holds; with the mount check 14 points worse, Holm p = 0.006 | **refuted** |
| H6 | Mixed defects: gate beats no filter and deletion | 13.3 and 6.7 points higher, Holm p = 0.076 and 0.44 | **not confirmed** |
| H7 | Clean data: the gate costs nothing | no row masked | met |
