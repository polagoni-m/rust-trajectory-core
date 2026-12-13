### `plan_with_durations` (median, microseconds)

| waypoints | C++ (Eigen FullPivLU) | Rust (nalgebra FullPivLU) | Rust (nalgebra LU) | Rust full / C++ | Rust LU / C++ |
|---:|---:|---:|---:|---:|---:|
| 3 | 11.8 | 14.3 | 8.0 | 1.22 | 0.68 |
| 5 | 53.8 | 66.3 | 29.4 | 1.23 | 0.55 |
| 10 | 458.8 | 576.4 | 175.3 | 1.26 | 0.38 |
| 20 | 5683.0 | 5341.5 | 1392.5 | 0.94 | 0.25 |
| 40 | 40942.7 | 57658.8 | 18139.0 | 1.41 | 0.44 |

### `plan` (median, microseconds)

| waypoints | C++ (Eigen FullPivLU) | Rust (nalgebra FullPivLU) | Rust (nalgebra LU) | Rust full / C++ | Rust LU / C++ |
|---:|---:|---:|---:|---:|---:|
| 3 | 251.7 | 84.1 | 74.2 | 0.33 | 0.29 |
| 5 | 660.8 | 270.0 | 184.7 | 0.41 | 0.28 |
| 10 | 2011.4 | 1378.4 | 625.6 | 0.69 | 0.31 |
| 20 | 9209.4 | 9959.1 | 3066.6 | 1.08 | 0.33 |
| 40 | 74396.5 | 87560.2 | 28581.8 | 1.18 | 0.38 |
