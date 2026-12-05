# ablations

Test accuracy (%), mean ± std over seeds. n = 913 (open 536, closed 377). Train time = median epoch time x epochs on the device the runs used (not comparable across devices; see results/cost.md for all models on one device).

| model | seeds | params | device | train time (min) | epochs | val overall | test overall | open | closed |
|---|---|---|---|---|---|---|---|---|---|
| comm_r2 | 3 | 1,658,265 | xpu | 16.6 ± 0.5 | 40 ± 0 | 80.3 ± 0.5 | **79.6 ± 0.3** | 77.7 ± 0.7 | 82.3 ± 0.3 |
| concat_same_res | 3 | 1,130,905 | xpu | 1.8 ± 0.0 | 40 ± 0 | 79.4 ± 0.5 | **79.6 ± 1.4** | 78.0 ± 0.5 | 82.0 ± 2.8 |
| comm_same_res | 3 | 1,658,265 | xpu | 4.0 ± 0.2 | 40 ± 0 | 79.8 ± 1.1 | **79.1 ± 0.7** | 78.0 ± 0.3 | 80.5 ± 1.3 |

Test accuracy (%) by content type (n in header).

| model | Abnormality (150) | Color (34) | Modality (108) | Organ (253) | Plane (58) | Position (186) | Quantity (52) | Shape (7) | Size (65) |
|---|---|---|---|---|---|---|---|---|---|
| comm_r2 | 64.4 ± 3.2 | 88.2 ± 2.9 | 95.4 ± 1.9 | 86.2 ± 0.8 | 98.3 ± 0.0 | 66.8 ± 1.2 | 73.7 ± 7.3 | 66.7 ± 8.2 | 84.6 ± 5.3 |
| concat_same_res | 62.4 ± 4.0 | 94.1 ± 0.0 | 95.4 ± 0.9 | 86.8 ± 0.6 | 97.7 ± 2.6 | 66.7 ± 2.3 | 75.0 ± 1.9 | 61.9 ± 8.2 | 84.1 ± 2.4 |
| comm_same_res | 65.1 ± 2.3 | 90.2 ± 1.7 | 95.1 ± 1.1 | 84.7 ± 0.5 | 98.9 ± 2.0 | 65.4 ± 2.2 | 74.4 ± 1.1 | 76.2 ± 8.2 | 82.6 ± 3.6 |
