# Shared chat and terminal modules

`src/tui.{c,h}` and `src/repl.{c,h}` (along with `--tui`, `-i`, and `SLUICE_TEST_REPL`) have been removed. User-facing terminal chat and coding sessions live in `sluice-agent` and its plain-chat mode `sluice-cli` (`--chat`; [agent.md](agent.md)).

Two shared engine-layer modules remain:

| File | Holds | Terminal output |
|---|---|---|
| `src/term.c`, `term.h` | terminal state and restore (`term_restore`, the fatal-signal handler, `atexit`, the restore registry, `term_set_fatal_hook`), signals (`term_int`, `term_winch`, the self-pipe), stderr capture (`term_capture_stderr`, `term_stderr_trim`), raw mode and bracketed paste (`term_raw_enter`), key decoding (`term_key_decode`, `term_wait`, `term_queue`, `term_discard`, `term_unread`, `term_partial_len`, `term_pending`), geometry/formatting (`term_geometry`, `fmt_int`, `term_wr`), UTF-8/cell-width helpers (`term_u8dec`, `term_cell_width`, `term_clean`, `term_text_cells`), and the retained `term_idle_busy` no-op stub called by `src/chat.c` (the unused line-editor, paste/file history, and idle-callback APIs were removed). | yes |
| `src/chat.c`, `chat.h` | `chat_cfg`, `chat_render_prompt`, `chat_render_messages`, `chat_new`, `chat_free`, `chat_run_turn`, and `chat_last_usage` (shared with `bridge/engine_real.c` and parity tests `m2_chat_parity`, `m2_server_bin`). | none |

## Message rendering and turns

`chat_render_messages(settings, chat_conversation)` renders a whole conversation (system block, messages, tool list, thinking switch, forced-call opener, and prefill) using the profile's `chat.*` and `tool.*` pieces. `chat_render_prompt` calls the same helper. `tests/engine_real/test_chat_parity.c` drives two turns through `chat_new` and `chat_run_turn` and compares token IDs against `bridge/engine_real.c`.

## Fatal-signal hook and terminal restore

`term_restore()` restores raw mode, bracketed paste, and any registered restore slots (up to 4, each up to 96 bytes, async-signal-safe). `term_set_fatal_hook(fn)` lets `sluice-agent` / `sluice-cli` install an atomic async-signal-safe cleanup callback invoked after `term_restore()` and before re-raising fatal signals (`SIGTERM`, `SIGHUP`, `SIGSEGV`, `SIGABRT`, `SIGBUS`, `SIGFPE`, `SIGILL`), so an auto-started child `sluice-server` is terminated immediately while the process still exits with the original signal status.
