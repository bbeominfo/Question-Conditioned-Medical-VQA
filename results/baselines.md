# baselines

Test accuracy (%), mean ± std over seeds. n = 913 (open 536, closed 377). Train time = median epoch time x epochs on the device the runs used (not comparable across devices; see results/cost.md for all models on one device).

| model | seeds | params | device | train time (min) | epochs | val overall | test overall | open | closed |
|---|---|---|---|---|---|---|---|---|---|
| question_only | 3 | 407,449 | cpu | 0.7 ± 0.0 | 40 ± 0 | 57.6 ± 0.2 | **56.0 ± 1.0** | 46.9 ± 0.9 | 69.1 ± 1.2 |
| global_only | 3 | 769,177 | cpu | 6.8 ± 2.5 | 40 ± 0 | 78.9 ± 1.0 | **78.9 ± 0.5** | 76.8 ± 0.7 | 81.8 ± 0.3 |
| local_only | 3 | 769,177 | cpu | 19.7 ± 3.7 | 40 ± 0 | 80.0 ± 0.2 | **79.2 ± 2.0** | 77.1 ± 1.8 | 82.1 ± 2.5 |
| concat | 3 | 1,130,905 | cpu | 36.2 ± 5.9 | 40 ± 0 | 80.0 ± 0.6 | **79.4 ± 0.2** | 77.5 ± 0.7 | 82.0 ± 0.5 |

Test accuracy (%) by content type (n in header).

| model | Abnormality (150) | Color (34) | Modality (108) | Organ (253) | Plane (58) | Position (186) | Quantity (52) | Shape (7) | Size (65) |
|---|---|---|---|---|---|---|---|---|---|
| question_only | 57.8 ± 0.4 | 86.3 ± 4.5 | 50.0 ± 1.9 | 59.6 ± 0.9 | 70.7 ± 0.0 | 42.1 ± 2.2 | 57.7 ± 0.0 | 76.2 ± 8.2 | 55.9 ± 2.4 |
| global_only | 64.9 ± 1.7 | 89.2 ± 1.7 | 96.0 ± 1.4 | 85.2 ± 1.2 | 100.0 ± 0.0 | 64.7 ± 1.4 | 72.4 ± 2.2 | 66.7 ± 8.2 | 80.5 ± 0.9 |
| local_only | 66.2 ± 4.5 | 92.2 ± 1.7 | 96.9 ± 2.3 | 85.0 ± 4.0 | 100.0 ± 0.0 | 66.1 ± 1.1 | 64.1 ± 1.1 | 71.4 ± 0.0 | 81.5 ± 4.1 |
| concat | 65.6 ± 0.8 | 91.2 ± 2.9 | 95.7 ± 1.1 | 85.5 ± 0.6 | 98.3 ± 1.7 | 65.6 ± 0.9 | 71.8 ± 1.1 | 66.7 ± 8.2 | 84.1 ± 0.9 |
