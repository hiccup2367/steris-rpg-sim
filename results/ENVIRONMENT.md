# Computing environment for the published results

All files in results/ were produced with:

| item | version |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.5.3 |
| SciPy | 1.18.1 |
| Numba | 0.68.1 |
| Matplotlib | 3.11.2 |
| OS | Linux 6.18.44-fc-v1252 |
| CPU cores used | 2 |

Every ensemble is seeded (seeds are set in the experiment scripts), so rerunning a script with the same library versions reproduces its numbers exactly. Gas runs executed in parallel are seeded per run, so the number of processes does not change the results.

