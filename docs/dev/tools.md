# Measurement tools

Measurement tools: bench.py, regress.py, memwatch.py, sim_cache.py, memhog.py, bench_sustained.py and the power-sweep scripts. The numbers they produced are in [../results.md](../results.md); how to run benchmarks is [Benchmark](../runbook/tests.md#benchmark); tests and mutations are [testing.md](testing.md).

## bench.py

`tools/bench.py`: benchmark experiments under the plan's measurement rules. Raw output goes to `build/bench/`.

## regress.py

`tools/regress.py`: the quick speed-regression check (about 5 minutes). It reuses `bench.run_matrix` (alternation, load and temperature per run, AC stop, raw records in `build/bench/regress.jsonl`) for two settings of the sweep's cells (`tools/sycl/sweep_cell.py`: `-c 131072 -b 2048 --cache-mib 8192 --draft-max 0`, 128 generated tokens, warm): the 1,314-token prompt (warm 1442) and `build/igpu/real8k.ids` (warm 8320). Each run gives a prompt tok/s and a generation tok/s: four metrics, at least 3 alternated reps. The verdict per metric compares the median with the one in `tools/regress_ref.json` (written by `--write-ref`, with commit, settings, power limits, load, temperature, AC state and date): PASS, WARN (a drop between half the band and the band) or FAIL (a drop beyond the band). The band is the largest of the documented noise rule (15% prefill, 6% generation) and the relative range (max-min)/median of this run's reps and of the reference's reps. With `SLUICE_BASE=<binary>` every setting also runs with the base binary and the verdict is the paired comparison (the reference is only printed). It reads the effective PL1/PL2 (the lower RAPL zone) before and after every run; when they differ from the reference's by more than 1 W, or change during the run, a would-be FAIL is printed as WARN ("power limit differs ... not a regression verdict"; exit 0), and the readings are stored in each run record (`pl1_before_w`, ...). It refuses to start when the load average is above 2 (`--force` runs anyway and marks the verdicts, or a reference written with `--write-ref`, as loaded), and it says how to restore `real8k.ids` (not in git) when it is missing. Run it inside the model lock and a capped scope (the runbook (tests.md)). Exit 0, 1 when a metric FAILs, 2 when it did not start.

## memwatch.py

`tools/memwatch.py`: the MemAvailable watchdog for model runs. As a module (`memwatch.Watch(kill, min_gib)`), `tools/bench.py` `run_one` (so `regress.py` too) starts it for every run it launches: it samples `/proc/meminfo` every 0.5 s, calls `kill` (the run's process) when MemAvailable is below 3 GiB in two samples in a row, and the record gets `memavail_min_gib`; `BENCH_MEMWATCH=0` (or `regress.py --no-memwatch`) turns it off, `BENCH_MEMWATCH_GIB` sets the limit. As a command it sits beside a named scope: `memwatch.py NAME.scope LOG [--min-gib 3] [--container NAME]` kills the scope (`systemctl --user kill`, `podman kill` for a container) and appends one JSON line (lowest MemAvailable, fired) to LOG. Why it exists: the runbook (tests.md) (a llama.cpp GPU backend pinned memory outside the cgroup cap). `tests/test_regress.py` (ctest `regress`) checks it, and the verdict rule of `regress.py`, with synthetic numbers.

## sim_hot.py, ssd_read_sizes.py, ssd_replay.py (E5.6)

`tools/sim_hot.py [--mib 4096,8192,14336] [--read-rule] TRACE...`: replays routing traces recorded with markers (`SLUICE_TEST_TRACE_MARKS=1` and `SLUICE_TEST_TRACE_EXPERTS` or `--dump-experts`) through the cache's real policy and the E5.6 candidates (key decay, decayed-count eviction, a built-in hot list, merged reads) and prints hit rates, MiB read and the gate against today's policy; `tools/ssd_read_sizes.py MODEL` measures O_DIRECT throughput against read size; `tools/ssd_replay.py MODEL TRACE` replays the prefill misses of a trace against the file with sluice's three reads per expert and with merged runs. Test: `tests/test_sim_hot.py` (ctest `sim_hot`, no model).

`tools/make_hotlist.py OUT.hotlist TRACE...`: builds the hot list `profiles/<arch>.hotlist` (the preload of `--preload-hot`) from routing traces: per trace the counts per (layer, expert) scaled to 64, summed, scaled to 64 again. `tools/sim_hot.py` also replays the preload (`preload`, `preload+seed`, `preload50`) with today's real `take_slot` rule.

## sweep_mem.py (E5.7)

`tools/sweep_mem.py run SLUICE MODEL OUTDIR MODE DELAY` runs one `-i` session (test path, piped input) of eight fixed turns (1.5K, 1.4K, 9.5K tokens, five short mixed ones; `-c 16384 -n 128`, greedy). The long messages are cut from `docs/history/2026-11-epic/sweep-text.txt`, a fixed copy of the old single-file runbook, so a rerun sends the same text as the runs of the table in `docs/results.md` in a mode (`fixed4096|fixed8192|fixed12288|gov|gov16|cpu`) and writes `result.json`: ready time, each turn's prompt and generation rate, peak VmRSS and VmLck, lowest MemAvailable, load at start and during, the sha256 of the context ids (equal in every GPU mode) and `stderr.txt`; `table RESULT.json...` prints the markdown table. Run it like any model run (flock, a capped scope, `tools/memwatch.py`); load below 2 at the start is the caller's job (the evidence's `run_all.sh` waits for it). An explicit `--mem-target-gib` is capped to 75% of the scope's limit (with a warning).

## breakdown.py, thread_probe.py, psi_sampler.py (E5.8)

Three measurement tools. They only read: the `--stats` block and the timing switches of the program, `/proc` and `/sys`. Nothing needs root. The raw records of the E5.8 step are in `docs/roadmap/epic-evidence/E5/8/round-1/`, and the results are in [results](../results.md).

- `tools/breakdown.py run OUTDIR LABEL [ENV=VALUE ...] -- SLUICE ARGS...` runs the program and saves `LABEL.err` and `LABEL.json`: prompt and generation speed, hit rates, SSD reads, the stage table, the `SLUICE_GPU_PROFILE=1` table and the `SLUICE_GPU_TIMING=1` lines. `parse FILE.err` prints the same numbers from a saved log. `bytes MODEL.gguf` gives the MiB that one generated token reads per part, from the tensor sizes (2,427 MiB in total for the IQ4_XS file). `decode PROFILE_N.json PROFILE_1.json` gives the time per generated token and kind of step: the profile of a run with N generated tokens minus the profile of a run with one, divided by the difference of the generated tokens. Divide the bytes by the time to get GB/s for each part. The profile runs the steps one at a time.
- `tools/thread_probe.py run OUTDIR LABEL -- COMMAND...` runs a command (for example `taskset -c 0-3 build/sluice ... -t 4 --stats`) and samples every 0.5 s: the effective PL1, the GPU clock, the package temperature, the busy share of each CPU and the load. It cannot give watts, because `energy_uj` is readable by root only; the file says `"energy_uj": null`. `table` prints markdown rows.
- `tools/psi_sampler.py session SLUICE MODEL OUTDIR LABEL [ARGS...]` runs one scripted `-i` session (the test path, `SLUICE_TEST_REPL=1`: load, a first prompt, three turns, the idle release, a regrow) and reads `/proc/pressure/{memory,cpu,io}` every 0.2 s. It reports each phase: the stall time (total deltas) and the highest avg10. `table` prints markdown rows. Run it on a quiet machine and compare builds in alternation.
- `tools/bench.py context 3 32768 131072` runs only the listed context sizes (all five without the list).

## spec_pred.py (E5.9)

`tools/spec_pred.py [--mib 4096,8192,14336] [--layers] [--window-ms X] [--window-d-ms X] [--guess-ms X] [--l1-ms X] [--bw-gbs X] NAME=TRACE.experts:TRACE.pred:TRACE.post ...`: the offline study of speculative expert prefetch in generation. The three files of a trace come from one run on the CPU path: the expert dump with marks (`--dump-experts` or `SLUICE_TEST_TRACE_EXPERTS`, with `SLUICE_TEST_TRACE_MARKS=1`; `SLUICE_TEST_TRACE_WARM=1` also dumps the `--warm-tokens` decodes) and the two guess files of `SLUICE_TEST_ROUTE_PRED` and `SLUICE_TEST_ROUTE_PRED_POST`. It prints the precision and recall of the true top-8 for the guesses a, b, c and d (per layer with `--layers`), then replays the cache of `tools/sim_hot.py` with the guesses loaded into the coldest slots, and a time model for the gain (the window, the cost of the guess, a gate on the recent misses). The method and the numbers are in [results](../results.md); `docs/roadmap/epic-evidence/E5/9/round-1/record.sh` records the traces.

## spec_bench.cpp, router_dump.py (E5.9)

`tools/router_dump.py MODEL.gguf OUT.bin` writes the 40 router matrices (F32 2048 x 256) of the GGUF. `tools/sycl/spec_bench.cpp` (build: `icpx -fsycl -O3 -march=native -ffast-math tools/sycl/spec_bench.cpp -o build/spec_bench`; not part of the build of sluice) measures what a speculative expert guess would cost: `router ROUTER.bin` the guess on a CPU core (run it under `taskset -c 4-7` for an E-core), `flag` and `flag1` and `flagk` the delay of a flag in USM host memory between the GPU and a CPU thread (round trip, one direction, and one short kernel per store), and `poll SECONDS` a polling thread for the power check with `tools/thread_probe.py`. Results: [results](../results.md).

## sim_cache.py, memhog.py, bench_sustained.py

`tools/sim_cache.py`: replays expert traces through eviction policies. `tools/memhog.py` and `tools/bench_sustained.py`: stress and sustained runs. `tools/soak.py`: a long piped `-i` session (sets `SLUICE_TEST_REPL=1` itself) (hundreds of turns, `/reset`, `/preset`, `/think`, optional memhog and governor) that samples VmRSS, VmLck and the SYCL import counters per turn into a CSV and fails on a leak or a tok/s drift (rules and command: [Conversations](../runbook/running.md#conversations-turns-commands-editor); the counters need `SLUICE_TEST_MEM_TRACE`, which it sets).

## Power sweep scripts (Y5s)

`tools/sycl/sweep_power.sh`, `sweep_restore.sh`, `sweep_cell.py`, `sweep_probe.py`, `sweep_summary.py`, `sweep_selftest.sh`, `sweep_times.json` (Y5s): the power-limit and cache sweep.

`sweep_power.sh` is root only through the user (`sudo`, started by the user); during the run it writes only the PL1/PL2 `power_limit_uw` files of the two RAPL zones; the originals (all constraints' power limits, time windows and `enabled`) are saved in a root-owned directory under `/var/lib/sluice-sweep` and the restore, on exit or by `sweep_restore.sh`, writes all of them back (PL4, time windows and enabled included).

Results: a timestamped directory under the script's results root (`--results DIR`, else `SWEEP_RESULTS`, else its default under the unpublished working-notes tree; the run prints it); recommended settings: `docs/runbook/README.md` section 11.
