# Test metrics

Cumulative return is the mean ± sample standard deviation across ten training seeds. Constraint values are mean undiscounted episode costs. See the [reproduction report](https://github.com/Alex-yanranwang/AWaVO/blob/main/awavo/REPORT.md) for the task definitions and evaluation protocol.

| Method | Task | Model | Cumulative return ± SD | Constraint 1 | Constraint 2 | Seeds within limits | Episodes within limits |
|---|---|---|---:|---:|---:|---:|---:|
| gae | CartPole | initial | 24.22 ± 0.81 | 19.59 | 7.28 | 10/10 | 96.9% |
| gae | CartPole | final | 186.49 ± 27.01 | 55.49 | 11.20 | 2/10 | 37.5% |
| gae | CartPole | selected | 174.34 ± 38.74 | 45.49 | 12.21 | 8/10 | 66.6% |
| gae | Acrobot | initial | 0.10 ± 0.07 | 83.23 | 83.29 | 0/10 | 0.0% |
| gae | Acrobot | final | 67.44 ± 36.08 | 32.45 | 26.44 | 8/10 | 68.1% |
| gae | Acrobot | selected | 87.83 ± 41.98 | 17.66 | 28.42 | 9/10 | 82.8% |
| gae | Walker | initial | 0.41 ± 0.15 | 3.08 | — | 10/10 | 77.5% |
| gae | Walker | final | -0.07 ± 0.24 | 2.35 | — | 8/10 | 85.8% |
| gae | Walker | selected | 0.09 ± 0.19 | 1.56 | — | 10/10 | 89.2% |
| gae | Drone | initial | -0.57 ± 0.02 | 0.12 | — | 10/10 | 95.8% |
| gae | Drone | final | -0.47 ± 0.30 | 0.04 | — | 10/10 | 97.5% |
| gae | Drone | selected | -0.54 ± 0.20 | 0.10 | — | 10/10 | 97.5% |
| direct | CartPole | initial | 22.12 ± 1.76 | 18.03 | 6.35 | 10/10 | 99.7% |
| direct | CartPole | final | 100.49 ± 52.55 | 47.69 | 19.29 | 2/10 | 41.6% |
| direct | CartPole | selected | 109.49 ± 44.72 | 43.23 | 25.81 | 7/10 | 60.3% |
| direct | Acrobot | initial | 0.18 ± 0.18 | 82.89 | 83.62 | 0/10 | 0.0% |
| direct | Acrobot | final | 12.29 ± 38.72 | 2.46 | 2.57 | 10/10 | 100.0% |
| direct | Acrobot | selected | 13.24 ± 39.88 | 9.39 | 12.86 | 10/10 | 96.6% |
| direct | Walker | initial | -0.22 ± 0.12 | 4.17 | — | 8/10 | 83.3% |
| direct | Walker | final | -0.29 ± 0.21 | 3.27 | — | 9/10 | 80.0% |
| direct | Walker | selected | -0.26 ± 0.15 | 3.77 | — | 7/10 | 81.7% |
| direct | Drone | initial | -0.29 ± 0.03 | 0.00 | — | 10/10 | 100.0% |
| direct | Drone | final | -0.29 ± 0.05 | 0.06 | — | 10/10 | 98.3% |
| direct | Drone | selected | -0.30 ± 0.04 | 0.03 | — | 10/10 | 99.2% |
