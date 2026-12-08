# Q7: open-loop gain on 93 snapshots of 47 demonstration episodes

gamma = share of the label change realised (pooled over snapshots); cosine = direction; control = the same edit in a random direction, same size; blank = images replaced by grey, plan kept; emb norm = mean norm of the plan embedding (route A); emb/q = that over the norm of the action-token states it is added to (measured for R2-12k only); MAE = mean absolute error of the demonstrated-plan output against the demonstrated chunk. Intervals: 95 %, episodes resampled.

| run | step | N | gamma real | cosine real | gamma control | real - control | gamma blank | cosine blank | emb norm | emb/q | MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| affo20_R1 | 4000 | 93 | 0.03 [0.02, 0.03] | 0.63 [0.56, 0.71] | 0.02 [0.02, 0.02] | 0.01 [0.00, 0.01] | 0.05 [0.04, 0.07] | 0.68 [0.60, 0.74] | 6.9 | - | 0.110 |
| affo20_R1 | 8000 | 93 | 0.04 [0.03, 0.04] | 0.65 [0.58, 0.73] | 0.03 [0.03, 0.03] | 0.01 [0.00, 0.01] | 0.06 [0.05, 0.08] | 0.69 [0.61, 0.76] | 9.2 | - | 0.102 |
| affo20_R1 | 12000 | 93 | 0.04 [0.03, 0.04] | 0.66 [0.58, 0.73] | 0.03 [0.03, 0.03] | 0.01 [0.00, 0.01] | 0.06 [0.05, 0.08] | 0.70 [0.62, 0.76] | 9.3 | - | 0.100 |
| affo20_R2 | 4000 | 93 | 0.33 [0.26, 0.38] | 0.72 [0.64, 0.78] | 0.23 [0.20, 0.26] | 0.09 [0.05, 0.13] | 0.33 [0.26, 0.39] | 0.69 [0.62, 0.75] | 31.5 | - | 0.115 |
| affo20_R2 | 8000 | 93 | 0.50 [0.39, 0.59] | 0.75 [0.69, 0.80] | 0.44 [0.37, 0.51] | 0.06 [0.02, 0.10] | 0.36 [0.29, 0.43] | 0.73 [0.65, 0.78] | 41.3 | - | 0.107 |
| affo20_R2 | 12000 | 93 | 0.56 [0.44, 0.67] | 0.75 [0.68, 0.80] | 0.51 [0.42, 0.59] | 0.05 [0.01, 0.09] | 0.37 [0.30, 0.43] | 0.73 [0.66, 0.78] | 42.4 | 0.014 | 0.106 |
| affo20_R3 | 4000 | 93 | 0.12 [0.09, 0.15] | 0.50 [0.41, 0.59] | 0.12 [0.08, 0.16] | -0.00 [-0.05, 0.05] | 0.09 [0.04, 0.14] | 0.19 [0.09, 0.32] | nan | - | 0.116 |
| affo20_R3 | 8000 | 93 | 0.31 [0.24, 0.38] | 0.66 [0.58, 0.73] | 0.28 [0.22, 0.34] | 0.03 [-0.06, 0.13] | 0.08 [0.00, 0.14] | 0.17 [0.00, 0.31] | nan | - | 0.108 |
| affo20_R3 | 12000 | 93 | 0.35 [0.27, 0.42] | 0.68 [0.59, 0.75] | 0.32 [0.26, 0.39] | 0.03 [-0.07, 0.13] | 0.12 [0.04, 0.19] | 0.26 [0.10, 0.40] | nan | - | 0.106 |

## Branch (thresholds fixed in advance: high >= 0.7, low < 0.3, flat = rise < 0.1 from the first to the last step)

- affo20_R1: gamma 0.03 at 4000 -> 0.04 at 12000: **low and flat**
- affo20_R2: gamma 0.33 at 4000 -> 0.56 at 12000: **in between**
- affo20_R3: gamma 0.12 at 4000 -> 0.35 at 12000: **in between**

## Per task, pooled gamma of the real edit / of the control (last checkpoint of each run)

- affo20_R1 12000: OpenCabinet 0.01 / 0.01 (n=20); OpenDrawer 0.06 / 0.04 (n=12); PickPlaceCounterToCabinet 0.02 / 0.02 (n=20); PickPlaceCounterToStove 0.02 / 0.03 (n=2); PickPlaceSinkToCounter 0.04 / 0.04 (n=20); TurnOffStove 0.04 / 0.03 (n=19)
- affo20_R2 12000: OpenCabinet 0.08 / 0.06 (n=20); OpenDrawer 0.49 / 0.40 (n=12); PickPlaceCounterToCabinet 0.36 / 0.43 (n=20); PickPlaceCounterToStove 0.20 / 0.24 (n=2); PickPlaceSinkToCounter 0.87 / 0.75 (n=20); TurnOffStove 0.40 / 0.29 (n=19)
- affo20_R3 12000: OpenCabinet 0.03 / 0.05 (n=20); OpenDrawer 0.54 / 0.12 (n=12); PickPlaceCounterToCabinet 0.29 / 0.33 (n=20); PickPlaceCounterToStove 0.51 / 0.42 (n=2); PickPlaceSinkToCounter 0.36 / 0.42 (n=20); TurnOffStove 0.29 / 0.23 (n=19)

## Split by the distance of the other target (near < 0.30 m), last checkpoint

- affo20_R1 12000: near n=61 gamma 0.02 [0.01, 0.02] cosine 0.49 [0.37, 0.59]; far n=32 gamma 0.05 [0.04, 0.05] cosine 0.74 [0.67, 0.81]
- affo20_R2 12000: near n=61 gamma 0.27 [0.20, 0.35] cosine 0.66 [0.56, 0.75]; far n=32 gamma 0.72 [0.59, 0.85] cosine 0.82 [0.76, 0.86]
- affo20_R3 12000: near n=61 gamma 0.21 [0.13, 0.31] cosine 0.48 [0.36, 0.62]; far n=32 gamma 0.43 [0.35, 0.51] cosine 0.77 [0.71, 0.82]
