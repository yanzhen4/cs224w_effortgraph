# L4：固定 380 / 100 实验

seed=0；Frozen 1,000 epochs；Two-Stage / Joint 50 epochs；使用最终 checkpoint。

| Router | Quality-first | Balanced | Cost-first |
|---|---:|---:|---:|
| frozen | 0.5913 | 0.1132 | -0.1527 |
| two_stage | 0.6651 | 0.0966 | -0.1359 |
| joint | 0.4219 | 0.0900 | -0.1092 |
