# Tables

Written by `reproduce_tables.py`. Intervals are 95%, from 10,000 resamples of whole episodes unless stated otherwise.

## 1. Round 1: what is left for training

Windows are 50 steps long and may hold at most 10 masked rows. Spikes are isolated steps of at least 20 mm.

| Cohort | Rule | Clean windows kept | Rows masked | Spikes left | Steps > 3 m/s left |
| --- | --- | --- | --- | --- | --- |
| FastUMI handheld (120 episodes) | No filter | 100.0% [100.0, 100.0] (53,591 of 53,591) | 0.00% [0.00, 0.00] | 31 of 31 | 5 of 5 |
| FastUMI handheld (120 episodes) | Delete the whole episode if the gate flags a row | 84.5% [76.9, 91.3] (45,285 of 53,591) | 15.75% [8.90, 23.45] | 7 of 31 | 0 of 5 |
| FastUMI handheld (120 episodes) | Speed rule, 0.6 m/s | 99.3% [98.9, 99.7] (53,235 of 53,591) | 0.39% [0.21, 0.58] | 10 of 31 | 0 of 5 |
| FastUMI handheld (120 episodes) | Relative step rule | 100.0% [100.0, 100.0] (53,582 of 53,591) | 0.04% [0.01, 0.08] | 22 of 31 | 0 of 5 |
| FastUMI handheld (120 episodes) | Gate mask | 99.3% [98.6, 99.8] (53,223 of 53,591) | 0.54% [0.15, 1.04] | 8 of 31 | 0 of 5 |
| FastUMI handheld (120 episodes) | Gate, hold rule needs wrist motion | 99.3% [98.6, 99.8] (53,223 of 53,591) | 0.54% [0.15, 1.04] | 8 of 31 | 0 of 5 |
| FastUMI handheld (120 episodes) | Gate, second-difference limit scaled to fps | 99.3% [98.7, 99.9] (53,233 of 53,591) | 0.52% [0.12, 1.02] | 13 of 31 | 0 of 5 |
| FastUMI handheld (120 episodes) | Gate, camera-support fallback | 99.3% [98.6, 99.8] (53,224 of 53,591) | 0.53% [0.14, 1.03] | 8 of 31 | 0 of 5 |
| Robot arms (94 episodes) | No filter | 100.0% [100.0, 100.0] (97,981 of 97,981) | 0.00% [0.00, 0.00] | 0 of 0 | 0 of 0 |
| Robot arms (94 episodes) | Delete the whole episode if the gate flags a row | 41.3% [29.8, 53.8] (40,442 of 97,981) | 58.07% [45.70, 69.43] | 0 of 0 | 0 of 0 |
| Robot arms (94 episodes) | Speed rule, 0.6 m/s | 100.0% [100.0, 100.0] (97,966 of 97,981) | 0.01% [0.00, 0.03] | 0 of 0 | 0 of 0 |
| Robot arms (94 episodes) | Relative step rule | 100.0% [100.0, 100.0] (97,981 of 97,981) | 0.00% [0.00, 0.00] | 0 of 0 | 0 of 0 |
| Robot arms (94 episodes) | Gate mask | 94.4% [91.9, 96.6] (92,477 of 97,981) | 2.95% [1.68, 4.41] | 0 of 0 | 0 of 0 |
| Robot arms (94 episodes) | Gate, hold rule needs wrist motion | 99.5% [99.2, 99.7] (97,476 of 97,981) | 0.26% [0.17, 0.37] | 0 of 0 | 0 of 0 |
| Robot arms (94 episodes) | Gate, second-difference limit scaled to fps | 94.4% [91.9, 96.7] (92,483 of 97,981) | 2.94% [1.67, 4.40] | 0 of 0 | 0 of 0 |
| Robot arms (94 episodes) | Gate, camera-support fallback | 94.4% [91.9, 96.7] (92,483 of 97,981) | 2.94% [1.67, 4.40] | 0 of 0 | 0 of 0 |

## 2. Round 1: speed flags against image motion

Low motion: the flagged step has less image motion than the 10th percentile of smooth 0.3-0.6 m/s steps. The screen contains only episodes with a step above 0.6 m/s.

| Set | Witness | Rule | Flagged steps | Low image motion | Mixture estimate of precision | Genuine fast steps flagged |
| --- | --- | --- | --- | --- | --- | --- |
| main | handheld, wrist camera (not independent) | Speed rule, 0.6 m/s | 128 | 13.3% [6.4, 23.7] (17 of 128) | 11% [4, 26] | 100.0% [100.0, 100.0] (85 of 85) |
| main | handheld, wrist camera (not independent) | Relative step rule | 9 | 88.9% [62.5, 100.0] (8 of 9) | 100% [100, 100] | 0.0% [0.0, 0.0] (0 of 85) |
| main | handheld, wrist camera (not independent) | Gate mask | 20 | 65.0% [44.4, 83.3] (13 of 20) | 86% [61, 100] | 2.4% [0.0, 6.7] (2 of 85) |
| main | handheld, wrist camera (not independent) | Gate, second-difference limit scaled to fps | 14 | 78.6% [57.1, 100.0] (11 of 14) | 92% [73, 100] | 0.0% [0.0, 0.0] (0 of 85) |
| main | handheld, wrist camera (not independent) | Gate, camera-support fallback | 17 | 76.5% [56.2, 93.8] (13 of 17) | 100% [100, 100] | 0.0% [0.0, 0.0] (0 of 85) |
| main | robot arms, scene cameras | Speed rule, 0.6 m/s | 5 | 0.0% [0.0, 0.0] (0 of 5) | n/a | 100.0% [100.0, 100.0] (3 of 3) |
| main | robot arms, scene cameras | Relative step rule | 0 | n/a | n/a | 0.0% [0.0, 0.0] (0 of 3) |
| main | robot arms, scene cameras | Gate mask | 2 | 0.0% [0.0, 0.0] (0 of 2) | n/a | 66.7% [0.0, 100.0] (2 of 3) |
| main | robot arms, scene cameras | Gate, second-difference limit scaled to fps | 0 | n/a | n/a | 0.0% [0.0, 0.0] (0 of 3) |
| main | robot arms, scene cameras | Gate, camera-support fallback | 0 | n/a | n/a | 0.0% [0.0, 0.0] (0 of 3) |
| screen | handheld, wrist camera (not independent) | Speed rule, 0.6 m/s | 698 | 15.9% [10.8, 21.8] (111 of 698) | 17% [9, 28] | 100.0% [100.0, 100.0] (429 of 429) |
| screen | handheld, wrist camera (not independent) | Relative step rule | 40 | 65.0% [48.8, 81.8] (26 of 40) | 88% [69, 99] | 0.7% [0.0, 1.7] (3 of 429) |
| screen | handheld, wrist camera (not independent) | Gate mask | 146 | 45.2% [36.0, 55.2] (66 of 146) | 73% [56, 88] | 7.2% [4.1, 11.3] (31 of 429) |
| screen | handheld, wrist camera (not independent) | Gate, second-difference limit scaled to fps | 113 | 48.7% [38.9, 59.1] (55 of 113) | 77% [61, 90] | 4.9% [2.4, 8.7] (21 of 429) |
| screen | handheld, wrist camera (not independent) | Gate, camera-support fallback | 108 | 61.1% [51.5, 70.9] (66 of 108) | 99% [90, 100] | 1.2% [0.0, 3.2] (5 of 429) |
| screen | robot arms, scene cameras | Speed rule, 0.6 m/s | 44 | 6.8% [0.0, 15.2] (3 of 44) | 0% [0, 0] | 100.0% [100.0, 100.0] (28 of 28) |
| screen | robot arms, scene cameras | Relative step rule | 0 | n/a | n/a | 0.0% [0.0, 0.0] (0 of 28) |
| screen | robot arms, scene cameras | Gate mask | 1 | 0.0% [0.0, 0.0] (0 of 1) | 0% [0, 0] | 0.0% [0.0, 0.0] (0 of 28) |
| screen | robot arms, scene cameras | Gate, second-difference limit scaled to fps | 1 | 0.0% [0.0, 0.0] (0 of 1) | 0% [0, 0] | 3.6% [0.0, 14.3] (1 of 28) |
| screen | robot arms, scene cameras | Gate, camera-support fallback | 0 | n/a | n/a | 0.0% [0.0, 0.0] (0 of 28) |

## 3. Round 1: alarms on clean segments

Segments of 10-30 s without a step above 1.5 m/s.

| Set | Rule | Segments with an alarm | Seconds per alarm |
| --- | --- | --- | --- |
| A1 | Gate mask | 4.1% [1.2, 7.8] (7 of 172) | 425 |
| A1 | Gate, hold rule needs wrist motion | 4.1% [1.2, 7.8] (7 of 172) | 425 |
| A1 | Speed rule, 0.6 m/s | 11.0% [5.7, 17.0] (19 of 172) | 68 |
| A1 | Relative step rule | 0.0% [0.0, 0.0] (0 of 172) | 2975 |
| A2 | Gate mask | 36.2% [27.0, 45.5] (50 of 138) | 23 |
| A2 | Gate, hold rule needs wrist motion | 16.7% [10.5, 23.5] (23 of 138) | 113 |
| A2 | Speed rule, 0.6 m/s | 2.2% [0.0, 4.9] (3 of 138) | 565 |
| A2 | Relative step rule | 0.0% [0.0, 0.0] (0 of 138) | 2823 |
| fastumi_dual | Gate mask | 5.1% [0.9, 10.2] (6 of 117) | 346 |
| fastumi_dual | Gate, hold rule needs wrist motion | 5.1% [0.9, 10.2] (6 of 117) | 346 |
| fastumi_dual | Speed rule, 0.6 m/s | 14.5% [7.1, 22.9] (17 of 117) | 51 |
| fastumi_dual | Relative step rule | 0.0% [0.0, 0.0] (0 of 117) | 2077 |
| fastumi_single | Gate mask | 1.8% [0.0, 5.5] (1 of 55) | 898 |
| fastumi_single | Gate, hold rule needs wrist motion | 1.8% [0.0, 5.5] (1 of 55) | 898 |
| fastumi_single | Speed rule, 0.6 m/s | 3.6% [0.0, 9.1] (2 of 55) | 299 |
| fastumi_single | Relative step rule | 0.0% [0.0, 0.0] (0 of 55) | 898 |
| droid | Gate mask | 3.3% [0.0, 10.0] (1 of 30) | 278 |
| droid | Gate, hold rule needs wrist motion | 3.3% [0.0, 10.0] (1 of 30) | 278 |
| droid | Speed rule, 0.6 m/s | 3.3% [0.0, 10.0] (1 of 30) | 278 |
| droid | Relative step rule | 0.0% [0.0, 0.0] (0 of 30) | 556 |
| sailor | Gate mask | 10.0% [0.0, 25.0] (2 of 20) | 292 |
| sailor | Gate, hold rule needs wrist motion | 10.0% [0.0, 25.0] (2 of 20) | 292 |
| sailor | Speed rule, 0.6 m/s | 0.0% [0.0, 0.0] (0 of 20) | 584 |
| sailor | Relative step rule | 0.0% [0.0, 0.0] (0 of 20) | 584 |
| aloha | Gate mask | 31.2% [18.8, 45.8] (15 of 48) | 36 |
| aloha | Gate, hold rule needs wrist motion | 31.2% [18.8, 45.8] (15 of 48) | 36 |
| aloha | Speed rule, 0.6 m/s | 4.2% [0.0, 10.4] (2 of 48) | 192 |
| aloha | Relative step rule | 0.0% [0.0, 0.0] (0 of 48) | 576 |
| yam | Gate mask | 80.0% [67.5, 92.5] (32 of 40) | 11 |
| yam | Gate, hold rule needs wrist motion | 12.5% [5.0, 22.5] (5 of 40) | 221 |
| yam | Speed rule, 0.6 m/s | 0.0% [0.0, 0.0] (0 of 40) | 1107 |
| yam | Relative step rule | 0.0% [0.0, 0.0] (0 of 40) | 1107 |

## 4. Round 1: injected faults found

Only alarms that the unmodified copy does not raise.

| Set | Fault | Rule | Found, by dose |
| --- | --- | --- | --- |
| A1 | Permanent step, mm | Gate mask | 10: 0% / 25: 10% / 50: 100% / 100: 100% |
| A1 | Permanent step, mm | Gate, hold rule needs wrist motion | 10: 0% / 25: 10% / 50: 100% / 100: 100% |
| A1 | Permanent step, mm | Speed rule, 0.6 m/s | 10: 1% / 25: 11% / 50: 100% / 100: 100% |
| A1 | Permanent step, mm | Relative step rule | 10: 0% / 25: 0% / 50: 6% / 100: 87% |
| A1 | 5-frame burst, mm | Gate mask | 10: 2% / 25: 98% / 50: 100% / 100: 100% |
| A1 | 5-frame burst, mm | Gate, hold rule needs wrist motion | 10: 2% / 25: 98% / 50: 100% / 100: 100% |
| A1 | 5-frame burst, mm | Speed rule, 0.6 m/s | 10: 3% / 25: 98% / 50: 100% / 100: 100% |
| A1 | 5-frame burst, mm | Relative step rule | 10: 0% / 25: 2% / 50: 63% / 100: 99% |
| A1 | Hold, s | Gate mask | 0.15: 83% / 0.3: 83% / 1: 100% / 3: 100% |
| A1 | Hold, s | Gate, hold rule needs wrist motion | 0.15: 83% / 0.3: 83% / 1: 95% / 3: 100% |
| A1 | Hold, s | Speed rule, 0.6 m/s | 0.15: 33% / 0.3: 53% / 1: 89% / 3: 99% |
| A1 | Hold, s | Relative step rule | 0.15: 1% / 0.3: 15% / 1: 63% / 3: 90% |
| A2 | Permanent step, mm | Gate mask | 10: 0% / 25: 64% / 50: 98% / 100: 99% |
| A2 | Permanent step, mm | Gate, hold rule needs wrist motion | 10: 0% / 25: 64% / 50: 100% / 100: 100% |
| A2 | Permanent step, mm | Speed rule, 0.6 m/s | 10: 0% / 25: 64% / 50: 100% / 100: 100% |
| A2 | Permanent step, mm | Relative step rule | 10: 0% / 25: 1% / 50: 78% / 100: 94% |
| A2 | 5-frame burst, mm | Gate mask | 10: 36% / 25: 98% / 50: 100% / 100: 100% |
| A2 | 5-frame burst, mm | Gate, hold rule needs wrist motion | 10: 36% / 25: 99% / 50: 100% / 100: 100% |
| A2 | 5-frame burst, mm | Speed rule, 0.6 m/s | 10: 39% / 25: 99% / 50: 100% / 100: 100% |
| A2 | 5-frame burst, mm | Relative step rule | 10: 0% / 25: 69% / 50: 91% / 100: 100% |
| A2 | Hold, s | Gate mask | 0.15: 28% / 0.3: 64% / 1: 100% / 3: 100% |
| A2 | Hold, s | Gate, hold rule needs wrist motion | 0.15: 28% / 0.3: 43% / 1: 63% / 3: 87% |
| A2 | Hold, s | Speed rule, 0.6 m/s | 0.15: 22% / 0.3: 34% / 1: 62% / 3: 88% |
| A2 | Hold, s | Relative step rule | 0.15: 7% / 0.3: 14% / 1: 52% / 3: 74% |
| A1 | Late camera, frames | Gate mask | 1: 1% / 2: 94% / 4: 95% / 6: 95% |
| A2 | Late camera, frames | Gate mask | 1: 6% / 2: 25% / 4: 57% / 6: 59% |
| fastumi_dual | Late camera, frames | Gate mask | 1: 2% / 2: 92% / 4: 93% / 6: 93% |
| fastumi_single | Late camera, frames | Gate mask | 1: 0% / 2: 98% / 4: 100% / 6: 100% |
| droid | Late camera, frames | Gate mask | 1: 13% / 2: 77% / 4: 87% / 6: 87% |
| sailor | Late camera, frames | Gate mask | 1: 0% / 2: 0% / 4: 0% / 6: 0% |
| aloha | Late camera, frames | Gate mask | 1: 6% / 2: 10% / 4: 33% / 6: 40% |
| yam | Late camera, frames | Gate mask | 1: 2% / 2: 18% / 4: 90% / 6: 90% |

## 5. Round 1: constant calibration offsets

AUC of a cross-validated classifier on everything the gate measures; 0.5 is chance.

| Offset | Size | Handheld | Robot arms | ALOHA only |
| --- | --- | --- | --- | --- |
| Hand-eye, mm | 10 | 0.503 [0.496, 0.510] | 0.519 [0.504, 0.540] | 0.521 [0.491, 0.556] |
| Hand-eye, mm | 25 | 0.507 [0.490, 0.525] | 0.512 [0.499, 0.527] | 0.538 [0.507, 0.576] |
| Hand-eye, mm | 50 | 0.511 [0.486, 0.539] | 0.513 [0.495, 0.532] | 0.502 [0.459, 0.542] |
| Hand-eye, mm | 100 | 0.531 [0.515, 0.547] | 0.548 [0.525, 0.574] | 0.621 [0.532, 0.710] |
| Hand-eye, degrees | 1 | 0.500 [0.499, 0.501] | 0.500 [0.498, 0.502] | 0.501 [0.494, 0.510] |
| Hand-eye, degrees | 3 | 0.500 [0.499, 0.501] | 0.500 [0.498, 0.502] | 0.502 [0.494, 0.512] |
| Hand-eye, degrees | 5 | 0.499 [0.498, 0.500] | 0.500 [0.498, 0.502] | 0.500 [0.491, 0.510] |
| Tripod, mm | 10 | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.501] | 0.499 [0.495, 0.500] |
| Tripod, mm | 25 | 0.500 [0.500, 0.501] | 0.500 [0.499, 0.501] | 0.500 [0.494, 0.504] |
| Tripod, mm | 50 | 0.500 [0.499, 0.500] | 0.500 [0.499, 0.502] | 0.500 [0.494, 0.506] |
| Tripod, mm | 100 | 0.500 [0.500, 0.501] | 0.500 [0.499, 0.502] | 0.500 [0.492, 0.507] |
| Tripod, degrees | 1 | 0.500 [0.499, 0.502] | 0.501 [0.499, 0.503] | 0.500 [0.492, 0.509] |
| Tripod, degrees | 3 | 0.500 [0.499, 0.502] | 0.500 [0.498, 0.502] | 0.501 [0.493, 0.511] |
| Tripod, degrees | 5 | 0.500 [0.499, 0.501] | 0.500 [0.499, 0.502] | 0.499 [0.489, 0.507] |

## 6. Round 2: original and revised rules on the same 120 fresh episodes

Holds count if the pose error reaches 5 mm or 2 degrees.

| Set | Rules | Clean windows kept | Clean segments with an alarm | Seconds per alarm | 1 s holds found | 50 mm bursts found |
| --- | --- | --- | --- | --- | --- | --- |
| FastUMI (60 episodes) | original | 99.7% [99.2, 100.0] | 1.1% [0.0, 3.5] (1 of 89) | 1578 | 100.0% [100.0, 100.0] (356 of 356) | 100.0% [100.0, 100.0] (89 of 89) |
| FastUMI (60 episodes) | revised | 99.7% [99.2, 100.0] | 1.1% [0.0, 3.5] (1 of 89) | 1578 | 100.0% [100.0, 100.0] (356 of 356) | 97.8% [94.2, 100.0] (87 of 89) |
| Robot arms (60 episodes) | original | 94.9% [92.6, 96.9] | 28.4% [19.8, 37.4] (27 of 95) | 28 | 100.0% [100.0, 100.0] (346 of 346) | 98.9% [96.7, 100.0] (94 of 95) |
| Robot arms (60 episodes) | revised | 99.2% [98.7, 99.6] | 14.7% [7.1, 23.4] (14 of 95) | 76 | 95.4% [92.1, 98.0] (330 of 346) | 100.0% [100.0, 100.0] (95 of 95) |
| - DROID | original | 99.0% [96.4, 100.0] | 5.0% [0.0, 15.0] (1 of 20) | 350 | 100.0% [100.0, 100.0] (80 of 80) | 100.0% [100.0, 100.0] (20 of 20) |
| - DROID | revised | 99.0% [96.4, 100.0] | 5.0% [0.0, 15.0] (1 of 20) | 350 | 86.2% [75.0, 95.0] (69 of 80) | 100.0% [100.0, 100.0] (20 of 20) |
| - ALOHA | original | 97.5% [96.2, 98.7] | 34.3% [17.1, 51.5] (12 of 35) | 24 | 100.0% [100.0, 100.0] (120 of 120) | 100.0% [100.0, 100.0] (35 of 35) |
| - ALOHA | revised | 98.1% [97.1, 99.0] | 34.3% [17.1, 51.5] (12 of 35) | 25 | 96.7% [93.7, 99.2] (116 of 120) | 100.0% [100.0, 100.0] (35 of 35) |
| - YAM | original | 92.9% [89.6, 96.0] | 35.0% [22.5, 47.5] (14 of 40) | 24 | 100.0% [100.0, 100.0] (146 of 146) | 97.5% [92.5, 100.0] (39 of 40) |
| - YAM | revised | 99.9% [99.7, 100.0] | 2.5% [0.0, 7.5] (1 of 40) | 1181 | 99.3% [97.9, 100.0] (145 of 146) | 100.0% [100.0, 100.0] (40 of 40) |

| Set | Rules | Speed flags | Low image motion | Genuine fast steps flagged |
| --- | --- | --- | --- | --- |
| FastUMI (60 episodes) | original | 7 | 42.9% [7.7, 100.0] (3 of 7) | 3.8% [0.0, 7.1] (1 of 26) |
| FastUMI (60 episodes) | revised | 5 | 60.0% [14.3, 100.0] (3 of 5) | 0.0% [0.0, 0.0] (0 of 26) |
| Robot arms (60 episodes) | original | 60 | 15.0% [5.0, 26.7] (9 of 60) | 2.9% [0.0, 11.8] (2 of 68) |
| Robot arms (60 episodes) | revised | 44 | 20.5% [7.1, 33.3] (9 of 44) | 1.5% [0.0, 5.9] (1 of 68) |

| Robot-arm dataset | Episodes | Rows in motion that repeat the previous pose | Speed flags, revised rules | of these, low image motion |
| --- | --- | --- | --- | --- |
| aloha_coffee | 4 | 2.5% of 6,902 | 0 | 0 |
| aloha_coffee_new | 4 | 2.5% of 9,378 | 0 | 0 |
| aloha_fork_pick_up | 4 | 43.0% of 3,413 | 36 | 7 |
| aloha_tape | 4 | 2.2% of 4,401 | 0 | 0 |
| aloha_thread_velcro | 4 | 2.2% of 4,410 | 0 | 0 |
| droid | 20 | 0.0% of 5,117 | 0 | 0 |
| yamuw | 20 | 0.2% of 49,911 | 8 | 2 |

## 7. Swapped left and right wrist cameras

Injected: the two cameras are exchanged on purpose. Episodes that are already swapped are repaired by that and count as misses in the first column.

| Test | Rig | Injected swaps found | Without already swapped episodes | Flagged as recorded |
| --- | --- | --- | --- | --- |
| round 1 | fastumi_dual | 81.7% [71.7, 91.7] (49 of 60) | 89.1% [80.0, 96.4] (49 of 55) | 5 of 60 |
| round 1 | yam | 95.0% [85.0, 100.0] (19 of 20) | 95.0% [85.0, 100.0] (19 of 20) | 0 of 20 |
| round 1 | aloha | 0.0% [0.0, 0.0] (0 of 24) | 0.0% [0.0, 0.0] (0 of 24) | 0 of 24 |
| round 2 | fastumi_dual | 73.3% [56.7, 86.7] (22 of 30) | 75.9% [58.6, 89.7] (22 of 29) | 1 of 30 |
| round 2 | yam | 100.0% [100.0, 100.0] (20 of 20) | 100.0% [100.0, 100.0] (20 of 20) | 0 of 20 |
| round 2 | aloha | 5.0% [0.0, 15.0] (1 of 20) | 5.0% [0.0, 15.0] (1 of 20) | 0 of 20 |

## 8. The swapped episodes

Correlation of each arm's pose rotation speed with the optical flow of its own and of the other camera.

| test | task | episode | left_corr_own_camera | left_corr_other_camera | right_corr_own_camera | right_corr_other_camera | gripper_channel_all_zero |
| --- | --- | --- | --- | --- | --- | --- | --- |
| round 1 | Arrange_Toothbrush_and_Toothpaste | 3505 | 0.067 | 0.769 | -0.022 | 0.843 | True |
| round 1 | Arrange_Toothbrush_and_Toothpaste | 3549 | 0.129 | 0.766 | 0.114 | 0.852 | True |
| round 1 | Arrange_Toothbrush_and_Toothpaste | 3790 | -0.019 | 0.775 | -0.042 | 0.763 | True |
| round 1 | Fold_the_Jeans | 2617 | 0.252 | 0.768 | 0.198 | 0.783 | True |
| round 1 | Fold_the_Jeans | 2643 | -0.116 | 0.512 | -0.074 | 0.517 | True |
| screen | Arrange_Toothbrush_and_Toothpaste | 3702 | 0.199 | 0.834 | 0.195 | 0.845 | True |
| screen | Fold_the_Jeans | 2509 | 0.098 | 0.718 | -0.05 | 0.757 | True |
| screen | Fold_the_Jeans | 2610 | 0.311 | 0.737 | 0.172 | 0.792 | True |
| screen | Fold_the_Jeans | 2661 | 0.119 | 0.829 | 0.056 | 0.85 | True |
| screen | Fold_the_Jeans | 2683 | 0.115 | 0.593 | 0.186 | 0.637 | True |
| screen | Fold_the_Jeans | 2693 | -0.221 | 0.562 | -0.316 | 0.526 | True |
| screen | Fold_the_Jeans | 2736 | 0.127 | 0.792 | 0.028 | 0.782 | True |
| screen | Fold_the_Jeans | 2784 | -0.31 | 0.271 | -0.29 | 0.391 | True |
| round 2 | Dispose_of_Desktop_Debris | 589 | -0.226 | 0.902 | -0.15 | 0.831 | True |

## 9. Round 1: rule-based defect candidates

Candidates, not confirmed defects. A1 handheld, A2 robot arms.

| Cohort | Candidate | Main set, episodes | Screen, episodes |
| --- | --- | --- | --- |
| A1 | camera-pose lag | 1 | 0 |
| A1 | frozen pose while camera moves | 5 | 11 |
| A1 | gripper channel all zero | 6 | 9 |
| A1 | identical pose readings, camera still | 1 | 1 |
| A1 | pose jump without return | 12 | 43 |
| A1 | swapped L/R cameras | 5 | 8 |
| A1 | tracking snap-back | 4 | 18 |
| A2 | camera-pose clock rate difference | 2 | 0 |
| A2 | camera-pose lag | 1 | 0 |
| A2 | gripper channel all zero | 3 | 0 |
| A2 | identical pose readings, camera still | 19 | 4 |
| A2 | pose jump without return | 0 | 1 |

## 10. Closed loop: all 53 cells

Three training seeds x 50 start states. Interval: Wilson. Scale: inflation of the state normalisation scale.

| Defect | Arm | Success | 95% | Per seed | Rows used | Scale |
| --- | --- | --- | --- | --- | --- | --- |
| Spikes, 10% of episodes | Gate mask | 52.0% (78 of 150) | [44, 60] | 62 / 48 / 46 | 97% | x1.00 |
| Spikes, 10% of episodes | No filter | 50.0% (75 of 150) | [42, 58] | 62 / 46 / 42 | 100% | x3.36 |
| Spikes, 10% of episodes | Quantile scaling + clip | 58.7% (88 of 150) | [51, 66] | 66 / 54 / 56 | 100% | x1.03 |
| Spikes, 25% of episodes | Gate mask | 49.3% (74 of 150) | [41, 57] | 60 / 46 / 42 | 94% | x1.00 |
| Spikes, 25% of episodes | No filter | 55.3% (83 of 150) | [47, 63] | 72 / 54 / 40 | 100% | x5.21 |
| Spikes, 25% of episodes | Quantile scaling + clip | 55.3% (83 of 150) | [47, 63] | 62 / 50 / 54 | 100% | x1.11 |
| Spikes, 35% of episodes | Relative step mask | 54.7% (82 of 150) | [47, 62] | 62 / 52 / 50 | 97% | x2.95 |
| Spikes, 35% of episodes | Delete flagged episodes | 56.0% (84 of 150) | [48, 64] | 62 / 38 / 68 | 64% | x1.00 |
| Spikes, 35% of episodes | Gate mask | 46.7% (70 of 150) | [39, 55] | 56 / 42 / 42 | 92% | x1.00 |
| Spikes, 35% of episodes | No filter | 46.7% (70 of 150) | [39, 55] | 58 / 46 / 36 | 100% | x6.17 |
| Spikes, 35% of episodes | Quantile scaling + clip | 46.7% (70 of 150) | [39, 55] | 54 / 42 / 44 | 100% | x1.34 |
| Spikes, 50% of episodes | Gate mask | 49.3% (74 of 150) | [41, 57] | 56 / 48 / 44 | 89% | x1.00 |
| Spikes, 50% of episodes | No filter | 45.3% (68 of 150) | [38, 53] | 48 / 46 / 42 | 100% | x7.21 |
| Spikes, 50% of episodes | Quantile scaling + clip | 50.0% (75 of 150) | [42, 58] | 58 / 52 / 40 | 100% | x19.35 |
| Frozen pose, 10% of episodes | Gate mask | 53.3% (80 of 150) | [45, 61] | 60 / 54 / 46 | 95% | x1.00 |
| Frozen pose, 10% of episodes | No filter | 56.0% (84 of 150) | [48, 64] | 62 / 52 / 54 | 100% | x1.00 |
| Frozen pose, 10% of episodes | Quantile scaling + clip | 54.0% (81 of 150) | [46, 62] | 60 / 54 / 48 | 100% | x1.00 |
| Frozen pose, 25% of episodes | Gate mask | 46.7% (70 of 150) | [39, 55] | 64 / 42 / 34 | 89% | x1.00 |
| Frozen pose, 25% of episodes | No filter | 46.7% (70 of 150) | [39, 55] | 58 / 50 / 32 | 100% | x1.01 |
| Frozen pose, 25% of episodes | Quantile scaling + clip | 46.7% (70 of 150) | [39, 55] | 56 / 48 / 36 | 100% | x1.00 |
| Frozen pose, 40% of episodes | Gate mask | 46.7% (70 of 150) | [39, 55] | 54 / 34 / 52 | 82% | x1.00 |
| Frozen pose, 40% of episodes | No filter | 34.7% (52 of 150) | [28, 43] | 34 / 38 / 32 | 100% | x1.01 |
| Frozen pose, 40% of episodes | Quantile scaling + clip | 40.7% (61 of 150) | [33, 49] | 48 / 40 / 34 | 100% | x1.00 |
| Frozen pose, 50% of episodes | Gate mask | 46.7% (70 of 150) | [39, 55] | 58 / 32 / 50 | 77% | x1.00 |
| Frozen pose, 50% of episodes | No filter | 32.7% (49 of 150) | [26, 41] | 36 / 36 / 26 | 100% | x1.01 |
| Frozen pose, 50% of episodes | Quantile scaling + clip | 35.3% (53 of 150) | [28, 43] | 40 / 32 / 34 | 100% | x1.00 |
| Late camera, 160 ms, 10% of episodes | Gate mask | 51.3% (77 of 150) | [43, 59] | 54 / 50 / 50 | 90% | x1.00 |
| Late camera, 160 ms, 10% of episodes | No filter | 51.3% (77 of 150) | [43, 59] | 58 / 38 / 58 | 100% | x1.00 |
| Late camera, 160 ms, 10% of episodes | Quantile scaling + clip | 61.3% (92 of 150) | [53, 69] | 82 / 50 / 52 | 100% | x1.00 |
| Late camera, 160 ms, 25% of episodes | Gate mask | 48.7% (73 of 150) | [41, 57] | 50 / 60 / 36 | 74% | x1.00 |
| Late camera, 160 ms, 25% of episodes | No filter | 58.7% (88 of 150) | [51, 66] | 72 / 48 / 56 | 100% | x1.00 |
| Late camera, 160 ms, 25% of episodes | Quantile scaling + clip | 66.0% (99 of 150) | [58, 73] | 80 / 60 / 58 | 100% | x1.00 |
| Late camera, 160 ms, 40% of episodes | Gate mask | 48.7% (73 of 150) | [41, 57] | 44 / 56 / 46 | 60% | x1.00 |
| Late camera, 160 ms, 40% of episodes | No filter | 54.7% (82 of 150) | [47, 62] | 56 / 46 / 62 | 100% | x1.00 |
| Late camera, 160 ms, 40% of episodes | Quantile scaling + clip | 59.3% (89 of 150) | [51, 67] | 74 / 54 / 50 | 100% | x1.00 |
| Late camera, 160 ms, 50% of episodes | Gate mask | 38.7% (58 of 150) | [31, 47] | 28 / 40 / 48 | 50% | x1.00 |
| Late camera, 160 ms, 50% of episodes | No filter | 56.7% (85 of 150) | [49, 64] | 64 / 54 / 52 | 100% | x1.00 |
| Late camera, 160 ms, 50% of episodes | Quantile scaling + clip | 64.0% (96 of 150) | [56, 71] | 72 / 60 / 60 | 100% | x1.00 |
| Knocked camera, 40% of episodes | Gate mask | 59.3% (89 of 150) | [51, 67] | 66 / 58 / 54 | 100% | x1.00 |
| Knocked camera, 40% of episodes | Gate mask + mount check | 44.7% (67 of 150) | [37, 53] | 50 / 46 / 38 | 60% | x1.00 |
| Knocked camera, 40% of episodes | No filter | 58.7% (88 of 150) | [51, 66] | 66 / 58 / 52 | 100% | x1.00 |
| Knocked camera, 40% of episodes | Quantile scaling + clip | 56.0% (84 of 150) | [48, 64] | 66 / 48 / 54 | 100% | x1.00 |
| Swapped arms, 20% of episodes | Gate mask | 54.0% (81 of 150) | [46, 62] | 56 / 50 / 56 | 81% | x1.00 |
| Swapped arms, 20% of episodes | No filter | 41.3% (62 of 150) | [34, 49] | 46 / 44 / 34 | 100% | x1.07 |
| Swapped arms, 20% of episodes | Quantile scaling + clip | 44.7% (67 of 150) | [37, 53] | 44 / 42 / 48 | 100% | x1.00 |
| Mixed | Relative step mask | 48.0% (72 of 150) | [40, 56] | 56 / 40 / 48 | 98% | x2.32 |
| Mixed | Delete flagged episodes | 46.0% (69 of 150) | [38, 54] | 40 / 44 / 54 | 53% | x1.00 |
| Mixed | Gate mask | 52.7% (79 of 150) | [45, 60] | 46 / 46 / 66 | 77% | x1.01 |
| Mixed | No filter | 39.3% (59 of 150) | [32, 47] | 52 / 34 / 32 | 100% | x4.68 |
| Mixed | Quantile scaling + clip | 55.3% (83 of 150) | [47, 63] | 64 / 52 / 50 | 100% | x1.10 |
| Clean | Gate mask | 60.7% (91 of 150) | [53, 68] | 74 / 50 / 58 | 100% | x1.00 |
| Clean | No filter | 57.3% (86 of 150) | [49, 65] | 62 / 52 / 58 | 100% | x1.00 |
| Clean | Quantile scaling + clip | 56.0% (84 of 150) | [48, 64] | 68 / 46 / 54 | 100% | x1.00 |

## 11. Closed loop: the eight primary comparisons

Matched on seed and start state, exact McNemar test, Holm correction over the eight. The second interval also resamples the training seeds.

| Defect | Comparison | Points | 95%, rollouts | 95%, rollouts and seeds | Per seed | p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Knocked camera, 40% of episodes | Gate mask + mount check minus no filter | -14.0 | [-21, -7] | [-22, -6] | -16 / -12 / -14 | 0.00075 | 0.006 |
| Frozen pose, 40% of episodes | Gate mask minus no filter | +12.0 | [5, 19] | [-3, 25] | +20 / -4 / +20 | 0.0021 | 0.015 |
| Swapped arms, 20% of episodes | Gate mask minus no filter | +12.7 | [3, 22] | [1, 25] | +10 / +6 / +22 | 0.013 | 0.076 |
| Mixed | Gate mask minus no filter | +13.3 | [4, 23] | [-7, 34] | -6 / +12 / +34 | 0.013 | 0.076 |
| Mixed | Gate mask minus delete flagged episodes | +6.7 | [-1, 14] | [-1, 15] | +6 / +2 / +12 | 0.11 | 0.44 |
| Late camera, 160 ms, 40% of episodes | Gate mask minus no filter | -6.0 | [-15, 3] | [-21, 11] | -12 / +10 / -16 | 0.28 | 0.84 |
| Mixed | Gate mask minus quantile scaling + clip | -2.7 | [-12, 7] | [-20, 16] | -18 / -6 / +16 | 0.68 | 1 |
| Spikes, 35% of episodes | Gate mask minus no filter | +0.0 | [-8, 8] | [-9, 9] | -2 / -4 / +6 | 1 | 1 |

## 12. Closed loop: what the detectors found

Over the three corruption draws.

| Defect | Found |
| --- | --- |
| D1_35 spiked rows | 1,110 of 1,110 |
| D2_40 frozen rows | 8,971 of 8,971 |
| D3_40 late episodes | 60 of 60 |
| D4b_20 swapped episodes | 29 of 30 |
| D4a_40 knocked camera, mount check | 60 of 60 |
