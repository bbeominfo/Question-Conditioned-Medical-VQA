Training cost on `cpu` (cpu), batch 64, measured back to back.

| model | params | forward GFLOPs / question | sec / epoch | x concat |
|---|---|---|---|---|
| question_only | 407,449 | 0.00 | 0.4 | 0.02 |
| global_only | 769,177 | 0.09 | 4.5 | 0.20 |
| local_only | 769,177 | 0.34 | 16.6 | 0.74 |
| concat | 1,130,905 | 0.42 | 22.5 | 1.00 |
| concat_matched | 1,657,753 | 1.09 | 61.9 | 2.75 |
| comm_qindep | 1,658,265 | 0.93 | 48.9 | 2.17 |
| comm_noq | 1,658,265 | 1.63 | 72.2 | 3.21 |
| joint_attn | 1,658,265 | 3.11 | 157.9 | 7.01 |
| comm | 1,658,265 | 1.63 | 81.6 | 3.62 |
| comm_r2 | 1,658,265 | 2.84 | 136.3 | 6.05 |
| comm_noq_r2 | 1,658,265 | 2.84 | 145.1 | 6.44 |
| concat_same_res | 1,130,905 | 0.17 | 9.2 | 0.41 |
| comm_same_res | 1,658,265 | 0.57 | 32.1 | 1.42 |
