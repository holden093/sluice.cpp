# Measurement tools

Measurement tools: bench.py, sim_cache.py, memhog.py, bench_sustained.py and the power-sweep scripts. The numbers they produced are in [../results.md](../results.md); how to run benchmarks is [../runbook.md](../runbook.md) section 9; tests and mutations are [testing.md](testing.md).

## bench.py

`tools/bench.py`: benchmark experiments under the plan's measurement rules. Raw output goes to `build/bench/`.

## sim_cache.py, memhog.py, bench_sustained.py

`tools/sim_cache.py`: replays expert traces through eviction policies. `tools/memhog.py` and `tools/bench_sustained.py`: stress and sustained runs.

## Power sweep scripts (Y5s)

`tools/sycl/sweep_power.sh`, `sweep_restore.sh`, `sweep_cell.py`, `sweep_probe.py`, `sweep_summary.py`, `sweep_selftest.sh`, `sweep_times.json` (Y5s): the power-limit and cache sweep.

`sweep_power.sh` is root only through the user (`sudo`, started by the user); during the run it writes only the PL1/PL2 `power_limit_uw` files of the two RAPL zones; the originals (all constraints' power limits, time windows and `enabled`) are saved in a root-owned directory under `/var/lib/sluice-sweep` and the restore, on exit or by `sweep_restore.sh`, writes all of them back (PL4, time windows and enabled included).

Results: a timestamped directory under the script's results root (`--results DIR`, else `SWEEP_RESULTS`, else its default under the unpublished working-notes tree; the run prints it); recommended settings: `docs/runbook.md` section 11.
