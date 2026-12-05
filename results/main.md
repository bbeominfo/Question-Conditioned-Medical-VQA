# main

Test accuracy (%), mean ± std over seeds. n = 913 (open 536, closed 377). Train time = median epoch time x epochs on the device the runs used (not comparable across devices; see results/cost.md for all models on one device).

| model | seeds | params | device | train time (min) | epochs | val overall | test overall | open | closed |
|---|---|---|---|---|---|---|---|---|---|
| concat_matched | 3 | 1,657,753 | xpu | 9.6 ± 0.2 | 40 ± 0 | 79.8 ± 0.3 | **79.0 ± 0.6** | 77.3 ± 0.6 | 81.3 ± 0.7 |
| comm_qindep | 3 | 1,658,265 | xpu | 11.3 ± 1.0 | 40 ± 0 | 80.0 ± 0.2 | **78.8 ± 1.3** | 77.3 ± 1.4 | 80.9 ± 1.6 |
| joint_attn | 3 | 1,658,265 | xpu | 20.5 ± 0.5 | 40 ± 0 | 80.0 ± 1.5 | **79.6 ± 0.4** | 77.5 ± 0.8 | 82.6 ± 0.2 |
| comm | 3 | 1,658,265 | xpu | 11.8 ± 0.9 | 40 ± 0 | 80.3 ± 0.6 | **80.1 ± 0.7** | 79.0 ± 0.7 | 81.5 ± 2.5 |

Test accuracy (%) by content type (n in header).

| model | Abnormality (150) | Color (34) | Modality (108) | Organ (253) | Plane (58) | Position (186) | Quantity (52) | Shape (7) | Size (65) |
|---|---|---|---|---|---|---|---|---|---|
| concat_matched | 66.0 ± 2.9 | 93.1 ± 1.7 | 95.4 ± 2.4 | 84.7 ± 1.3 | 99.4 ± 1.0 | 63.6 ± 1.1 | 73.7 ± 2.9 | 61.9 ± 21.8 | 83.6 ± 3.2 |
| comm_qindep | 64.0 ± 1.3 | 90.2 ± 1.7 | 96.0 ± 1.1 | 84.8 ± 1.6 | 99.4 ± 1.0 | 64.9 ± 2.0 | 74.4 ± 4.0 | 57.1 ± 0.0 | 82.1 ± 2.4 |
| joint_attn | 64.2 ± 0.4 | 91.2 ± 2.9 | 95.4 ± 0.9 | 87.1 ± 1.6 | 99.4 ± 1.0 | 65.4 ± 1.4 | 72.4 ± 4.4 | 71.4 ± 0.0 | 83.6 ± 3.9 |
| comm | 66.7 ± 5.3 | 92.2 ± 1.7 | 94.1 ± 1.1 | 85.8 ± 2.0 | 98.3 ± 0.0 | 67.4 ± 2.5 | 71.8 ± 4.4 | 71.4 ± 0.0 | 86.7 ± 3.9 |
