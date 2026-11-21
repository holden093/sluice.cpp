# Testing

What the tests guard, the test hooks and switches in the code, the reference tools, the ctest list, and how to run suites and mutations safely. The operator's step-by-step for running them is [../runbook.md](../runbook.md) section 8; measurement tooling itself is in [tools.md](tools.md); the harness switches of the kernel tests are also named in [sycl-kernels.md](sycl-kernels.md), [sycl-attention.md](sycl-attention.md) and [sycl-misc.md](sycl-misc.md).

## Test hooks and guards in the kernel and model tests

Multi-input kernels (`dot4_*`, `*_x8`) must match the single-input ones exactly: `tests/test_kernels.c` checks this.

`gpu_sycl_layer0_prefetch_first` (gpu_sycl_test.h) tells a test that layer 0's reads were queued before the CPU's first wait: they are queued after layer 0's part A is enqueued (record_a, gpu_sycl.cpp:578, then the pump :593; the pump `gpu_prefetch_pump` is defined at :384), not before it; moving the pump was not done (160 MB of reads against a 17-22 ms part A, the pump costs ~2.5 ms of GPU start), and T12 passes at HEAD and guards only against the pump moving after the first wait.

sycl_gpu T11 pins the exact slots of the three caches at 600-16384 MiB.

`tests/test_sycl_mem.cpp` (ctest `sycl_mem`, skips with 77 without a GPU).

The cumulative import counter `sy_total_imports` and test T15 guard the no-import rule of gpu-backend.md; the context-edge cases of the draft loop are in tests/test_cli.sh.

ctest `sycl_gpu` (tests/test_sycl_gpu.cpp) and `reference_gpu` (tests/verify_reference.sh detects a SYCL build) test gpu_sycl.cpp.

Tests: `profile` (parser and layers, no model), `sampler_penalty`, `presets` (CLI, model).

Hook `SLUICE_TEST_INTERRUPT_PREFILL=K[:last]`.

Test-only switches `SLUICE_TEST_INTERRUPT_AFTER` and `SLUICE_TEST_DUMP_HISTORY`, and (U1a) `SLUICE_TEST_CHAT_TRACE=FILE` (repl.c writes one line per chat callback: `token`, `think N`, `reply_end`, `message out|err TEXT`, `turn_end 0|1`, `new_conversation`; `tests/test_interactive.sh` section 12c checks the sequence for two turns, a turn dropped before its first token, one interrupted after it, and `/reset`/`/system`, which tests chat.c through its callbacks without a terminal) and `SLUICE_TEST_EXTRA_RESTORE=1` (registers a second terminal restore, for the pty case `ed_restore_two`; `ed_width` checks that a ZWJ sequence is one 2-cell cluster, `ed_width_cjk` that a ZWJ next to a non-emoji wide character changes nothing, `ed_width_vs_nl` that a variation selector before the joiner is transparent and the cluster state ends at a newline, and `SLUICE_TEST_EXTRA_RESTORE=oversize` that a restore string over the slot size is refused); tests `tests/test_interactive.sh` and `tests/pty_drive.py` (it has a small terminal emulator, `Screen`, to read what the editor drew).

## Reference tools

`tools/ref_dump.cpp` and `tools/ref_mtp.cpp`: run llama.cpp and dump results in the same format as `sluice --dump-*` and `--dump-mtp`.

`reference/`: llama.cpp checkout for tests and for reading the math. It is never linked into sluice.

To debug a divergence, use `tools/layer_diff.py` to find the first layer that differs, then compare that layer's tensors by the names in llama.cpp's `cb()` calls.

## The ctest list

The list, copied from [../runbook.md](../runbook.md) section 8 step 6; the
operator steps, the fast no-model run and the peak-RSS numbers stay there.
The counts assume `-DSLUICE_TEST_MODEL` is set (section 8 step 3): without
it a build registers only the no-model tests plus, in a SYCL build,
`cmake_config`, `gpu_present` and `sycl_mem`. The copied text carries fact
fixes checked against the CMakeLists.txt registration lines.

The model tests are `io_probe`, `reference` (CPU), `reference_gpu`, `rollback` (rollback, per-row output and state save/load), `prompt_cache`, `cli`, `tui` (`--tui` under a pseudo-terminal: tests/test_tui.sh runs the `tui_*` scenarios of tests/pty_drive.py, whose `Screen` shows what the user sees: layout, the alternate screen left on quit, Ctrl-D, Ctrl-C, SIGTERM, SIGHUP, SIGSEGV and die, resize, the input box, scrolling while a reply streams, a lone Escape (`tui_esc`), a key sequence that never completes, `ESC O`, `ESC` and Ctrl-C (`tui_never`, `tui_keyc0:*`, and `ed_keyc0:*` in the `interactive` test), a key sequence whose bytes arrive 30 and 45 ms apart (`tui_gap`) and a paste that crosses the end of a reply (`tui_paste_cross`), the `die()` message shown on the normal screen, a failed `/file` shown in the pane, Ctrl-C before and after the first token, and the same token ids as `-i` for two greedy turns (thinking off and on); U2: a reply fed from a file by the test hook `SLUICE_TEST_TUI_FEED` and the command `/feed` (runbook section 13: pieces, `\x01B`/`E`/`H`/`T`/`S` markers, `SLUICE_TEST_TUI_FEED_CHUNK`, `SLUICE_TEST_TUI_FEED_MS`) is drawn as markdown with the cells and attributes compared (`tui_md`, `tui_md_stream` for an unclosed fence), thinking blocks fold and unfold (`tui_think`), keys typed during a reply land in the box (`tui_typed`), chips and the `/paste` pop-up (`tui_chips`), the panels F1, Ctrl-P, `/stats`, `/settings`, Ctrl-R (`tui_panels`), the key help line (`tui_keyhelp`), the mouse wheel and clicks and mouse reporting switched off on the way out (`tui_mouse`), the bounded stderr capture (`tui_stderr`, marker `\x01S`; `tui_stderr:burst`, marker `\x01W`, a writer thread during the trim, the capture file read for NUL bytes, `SLUICE_TEST_TRIM_PAUSE_US`), the box after a stale half sequence (`tui_leak:ctrlc`, `:sigint`; `tui_never` reads the box before it clears it), the pane emptied by `/reset` and Ctrl-R y (`tui_reset:cmd`, `:ctrlr`), multi-byte characters fed one byte per token with the think-close tag next to an emoji (`tui_utf8`), and a measurement of the key poll gap (`tui_pollgap`, `SLUICE_TEST_POLL_LOG`); needs `python3`), `interactive` (`-i`, piped and under a pseudo-terminal; needs `python3`; `HEAD_SLUICE=<older binary>` with `HEAD_PROFILE_DIR=<its profiles dir>` adds the byte comparison of the one-shot runs with that binary, which must be the same kind of build (SYCL or CPU-only) as the one under test, because the CPU and GPU paths do not give identical bits; the test-only switches `SLUICE_TEST_INTERRUPT_AFTER=N`, which acts as Ctrl-C after N generated tokens of the first reply, `SLUICE_TEST_INTERRUPT_PREFILL=K[:last]`, which acts as Ctrl-C after the first batch (or with `:last` after the last batch) of the K-th turn tried, so the turn is dropped, and `SLUICE_TEST_DUMP_HISTORY=FILE`, which writes the token ids of the context when `-i` ends, are described in runbook section 13), `draft62`, `draft_limit`, `presets`, `install_profiles`, `sycl_kernels` and `sycl_gpu`. The suite has 25 tests in a SYCL build (`profile`, `sampler_penalty`, `presets` and `install_profiles` also run; the list that follows names the main ones): `names`, `tui_refuse` (`--tui` refuses without a terminal or with `TERM` unset, empty or `dumb`, before the model file is opened; no model needed), `cmake_config`, `gpu_present`, `expert_cache`, `sampler`, `governor`, `kernels`, `io_probe`, `reference`, `reference_gpu`, `rollback`, `prompt_cache`, `cli`, `interactive`, `tui`, `draft_limit` (`model_load` itself refuses `draft_max` above 62), `draft62` (`--draft-max` 63 is refused, `--draft-max` 62 reaches a 63-row verify and equals the no-draft output), `sycl_mem`, `sycl_kernels` and `sycl_gpu` (the last three need the SYCL build; `sycl_kernels` and `sycl_gpu` need the model). A CPU-only build (`-DSLUICE_SYCL=OFF`) has 20: the same without `cmake_config`, `gpu_present` (not registered), `sycl_mem`, `sycl_kernels` and `sycl_gpu`; its `reference_gpu` skips (exit 77).

## Mutation tooling and capped scopes

The mutation scripts (each named in its area's document: `tools/sycl/y3a_mutate.py`, `y3b_mutate.py`, `y5b_mutate.py`, `y5d_mutate.py`) run deliberate wrong-kernel builds and check the tests catch them. Run tests and mutations that start from inside another application in their own capped scope, one model test at a time — the rule with the exact `systemd-run` scope command stays in [../../AGENTS.md](../../AGENTS.md); the procedure is [../runbook.md](../runbook.md) section 8. A mutated build that removes a memory limit can otherwise lock tens of GiB (round 8: `--draft-max 1000` without its cap locked 30 GB and the kernel killed the application's scope).
