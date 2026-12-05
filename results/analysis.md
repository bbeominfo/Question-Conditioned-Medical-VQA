# Analysis (test set)

## Message removal

Accuracy (%) of trained communication models when the message term is dropped at test time (H_i <- LayerNorm(H_i)).

| model | seeds | test overall | without messages | drop | open drop | closed drop |
|---|---|---|---|---|---|---|
| comm | 5 | 79.7 ± 0.7 | 77.7 ± 0.8 | 1.9 ± 0.7 | 3.3 ± 0.9 | 0.0 ± 1.8 |
| comm_qindep | 5 | 79.2 ± 1.0 | 79.0 ± 1.1 | 0.2 ± 0.3 | 0.1 ± 0.8 | 0.3 ± 0.5 |
| joint_attn | 5 | 79.4 ± 0.6 | 78.3 ± 0.7 | 1.1 ± 0.7 | 1.3 ± 0.6 | 0.8 ± 0.9 |
| comm_r2 | 5 | 79.7 ± 0.5 | 75.1 ± 1.4 | 4.6 ± 1.1 | 4.9 ± 0.6 | 4.0 ± 2.1 |
| comm_same_res | 5 | 78.9 ± 0.5 | 78.2 ± 0.9 | 0.7 ± 0.7 | 1.2 ± 0.6 | -0.0 ± 1.0 |

## Region masking

Test questions naming an annotated organ: n = 142 of 913. Accuracy (%) with no masking, with the named organ's box blanked in the image (re-encoded by the frozen DINOv2), and with a same-size box at a random place (mean of 3 draws).

| model | seeds | no mask | organ masked | random box masked | organ - random |
|---|---|---|---|---|---|
| concat | 5 | 56.9 ± 2.5 | 52.3 ± 3.0 | 56.0 ± 3.1 | -3.8 ± 2.2 |
| concat_matched | 5 | 58.6 ± 5.2 | 51.4 ± 5.0 | 59.0 ± 3.2 | -7.6 ± 2.6 |
| comm_qindep | 5 | 56.2 ± 3.8 | 52.4 ± 2.9 | 55.6 ± 3.4 | -3.2 ± 3.0 |
| joint_attn | 5 | 57.3 ± 2.7 | 54.1 ± 4.9 | 58.0 ± 2.4 | -3.9 ± 2.9 |
| comm | 5 | 59.3 ± 3.5 | 56.5 ± 1.3 | 59.4 ± 2.2 | -3.0 ± 2.4 |

## Corrected and introduced errors

**comm vs concat** (paired by seed; corrected = concat wrong and comm right, introduced = the reverse)

| seed | corrected | introduced | net | McNemar p |
|---|---|---|---|---|
| 0 | 54 | 41 | +13 | 0.218 |
| 1 | 61 | 52 | +9 | 0.452 |
| 2 | 49 | 52 | -3 | 0.842 |
| 3 | 52 | 56 | -4 | 0.773 |
| 4 | 58 | 52 | +6 | 0.634 |

Net corrected per category, summed over seeds (corrected / introduced):

| Abnormality | Color | Modality | Organ | Plane | Position | Quantity | Shape | Size | CLOSED | OPEN |
|---|---|---|---|---|---|---|---|---|---|---|
| 72 / 62 | 4 / 3 | 12 / 22 | 76 / 75 | 2 / 2 | 73 / 57 | 19 / 20 | 3 / 1 | 13 / 11 | 131 / 146 | 143 / 107 |

**comm vs concat_matched** (paired by seed; corrected = concat_matched wrong and comm right, introduced = the reverse)

| seed | corrected | introduced | net | McNemar p |
|---|---|---|---|---|
| 0 | 59 | 49 | +10 | 0.387 |
| 1 | 57 | 39 | +18 | 0.082 |
| 2 | 59 | 57 | +2 | 0.926 |
| 3 | 46 | 60 | -14 | 0.206 |
| 4 | 63 | 53 | +10 | 0.403 |

Net corrected per category, summed over seeds (corrected / introduced):

| Abnormality | Color | Modality | Organ | Plane | Position | Quantity | Shape | Size | CLOSED | OPEN |
|---|---|---|---|---|---|---|---|---|---|---|
| 78 / 73 | 2 / 3 | 11 / 20 | 80 / 72 | 3 / 3 | 75 / 52 | 19 / 23 | 5 / 4 | 11 / 8 | 133 / 141 | 151 / 117 |

**comm vs comm_qindep** (paired by seed; corrected = comm_qindep wrong and comm right, introduced = the reverse)

| seed | corrected | introduced | net | McNemar p |
|---|---|---|---|---|
| 0 | 64 | 47 | +17 | 0.128 |
| 1 | 63 | 38 | +25 | 0.017 |
| 2 | 45 | 52 | -7 | 0.543 |
| 3 | 54 | 58 | -4 | 0.777 |
| 4 | 45 | 52 | -7 | 0.543 |

Net corrected per category, summed over seeds (corrected / introduced):

| Abnormality | Color | Modality | Organ | Plane | Position | Quantity | Shape | Size | CLOSED | OPEN |
|---|---|---|---|---|---|---|---|---|---|---|
| 71 / 62 | 6 / 2 | 7 / 21 | 74 / 75 | 0 / 2 | 74 / 52 | 17 / 21 | 5 / 2 | 17 / 10 | 125 / 146 | 146 / 101 |

**comm vs joint_attn** (paired by seed; corrected = joint_attn wrong and comm right, introduced = the reverse)

| seed | corrected | introduced | net | McNemar p |
|---|---|---|---|---|
| 0 | 52 | 47 | +5 | 0.688 |
| 1 | 51 | 45 | +6 | 0.610 |
| 2 | 56 | 55 | +1 | 1.000 |
| 3 | 50 | 44 | +6 | 0.606 |
| 4 | 48 | 53 | -5 | 0.691 |

Net corrected per category, summed over seeds (corrected / introduced):

| Abnormality | Color | Modality | Organ | Plane | Position | Quantity | Shape | Size | CLOSED | OPEN |
|---|---|---|---|---|---|---|---|---|---|---|
| 79 / 59 | 3 / 1 | 8 / 14 | 64 / 79 | 2 / 3 | 65 / 50 | 15 / 24 | 1 / 1 | 20 / 13 | 121 / 135 | 136 / 109 |

## Attention maps

![attention](figures/attention_seed0.png)
