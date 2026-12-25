# Data files

Everything here is a measurement made on public recordings, or the log of a simulated run. No pictures, videos or raw poses are included.

`A1` is the FastUMI handheld cohort, `A2` the robot-arm cohort. Ids read `rig/task or dataset/episode/arm`. `arm1` is the left arm on two-arm rigs. Flags are 0 or 1.

| File | One row per | Content |
|---|---|---|
| `sources.json` | dataset | Pinned revision, date and licence tag of each public dataset |
| `round1/manifest.csv` | episode | 60 calibration (`cal`) and 214 test (`heldout`) episodes |
| `round1/manifest_screen.csv` | episode | 2,265 candidates of the fast-step screen, of which only the pose was read first |
| `round1/manifest_screen_scored.csv` | episode | The 170 screened episodes with a step above 0.6 m/s that were scored (at most 150 per cohort) |
| `round1/screen_counts.csv` | task | How many candidates had fast steps |
| `*/streams*.csv` | camera stream | Upstream parquet and video file of each episode, and the start time in the video |
| `round1/rig_reference.json` | rig | Label-free reference from the 10 calibration episodes |
| `round1/arms_{main,screen}.csv` | arm of an episode | Verdict, flags, camera correlations, rows masked by each cause. For each rule: clean windows kept, rows masked, spikes left, sums for the action scale |
| `round1/fast_steps_{main,screen}.csv` | step above 0.6 m/s | Which rule flags it, and the image motion of the witness camera |
| `round1/motion_reference_{main,screen}.json` | cohort and camera | Histograms used by the mixture estimate of precision |
| `round1/holds_*.csv`, `round1/ledger_*.csv` | event | Hold alarms; rule-based defect candidates |
| `round1/faults.csv` | injected fault | What was injected (`fault`, `dose`) and which rule raised a new alarm (`found.*`) |
| `round1/visual_audit.csv` | group of events | Counts from looking at frame strips (see the limits in the main README) |
| `round1/cost.json` | rig | Calibration and run time |
| `round2/*.csv` | as in round 1 | `original.*` and `revised.*` columns hold the two rule versions on the same episodes |
| `round2/cal_hold_evidence.csv` | hold or rest in calibration data | Camera motion during injected holds and natural rests; sets the revised limits |
| `closedloop/runs/*.json` | trained policy | `cell` = [defect, arm], seed, 50 rewards and successes, rows used, detector output (`det`), normalisation scale |
| `closedloop/rig_reference_sim.json` | simulated rig | Reference from 10 clean demonstrations of a different task |

In the closed-loop files `naive` means no filter, `oracle` means clean demonstrations, `delete` drops every flagged episode, `argus` is the relative step rule and `gate_canary` is the gate plus the camera mount check.
