# Interactive mode

The interactive mode (`-i`) runs turns on one loaded model: `repl_run` and its commands, the status bar, signals and terminal restore, the built-in line editor, pastes and files. It is three modules (below), so that a second UI (the full-screen interface) can reuse the terminal and the turn logic. The one-shot CLI path it mirrors is [model.md](model.md); its test switches and the pty harness are listed in [testing.md](testing.md); the operator guide is [../runbook.md](../runbook.md) section 13.

## The three modules

| File | Holds | Terminal output |
|---|---|---|
| `src/term.c`, `term.h` | terminal state and restore (`term_restore`, the fatal-signal handler, `atexit`, the restore registry), signals (`term_int`, `term_winch`, the self-pipe), raw mode and bracketed paste (`term_raw_enter`, `term_raw_pause`, `ed_leave`), key decoding (`term_key_decode`, `term_wait`), the editor core (items, `paste_t` and labels, `/file` and `/paste` support, the typed-control rules `line_slash`, `line_fence`, `plain_bs`, `term_read_message`), `u8dec`/`u8enc`, the width function `cpw` | yes: it is the terminal |
| `src/chat.c`, `chat.h` | the turn logic: `chat_run_turn` (template pieces, prefill, `generate` with and without drafting, the state saved before every turn, the Ctrl-C drop/keep rule, context limits, the 90% warning), `chat_command` (`/help /quit /reset /stats /system /think /preset`), `chat_status_get`, MemAvailable and GPU readers | none: everything goes through `chat_ui` callbacks |
| `src/repl.c`, `repl.h` | the `-i` UI: the scrolling-region bar, the `chat_ui` callbacks that print a reply, `/paste` and `/file`, the prompt loop (`repl_run`) | yes |

Nothing is copied between them: a function lives in one file. repl.c and tui.c call term.c and chat.c; chat.c includes term.h only for `fmt_int`.

## The full-screen interface (U1b, U2, `--tui`)

`src/tui.c`, `tui.h` are the second UI on the same two modules (`tui_run` in place of `repl_run`; main.c's `--tui` sets `interactive` and `tui`, and `tui_refuse()` runs before the model file is opened). Its additions to the others, all unused by `-i`:

- term.c: `term_ui.draw` (the editor builds its rows as bytes, wraps written as `\r\n`, and hands them over with the cursor row and column instead of drawing; `ed_read` then writes nothing itself, not even the Enter newline), `term_ui.key` (a UI sees every key before the editor does and may take it), `TK_PGUP`, `TK_PGDN`, `TK_PASTE_END`, `term_pending`, `term_winsize`, `term_u8dec`, `term_cpw`. U2 adds the keys `TK_CTRL_T/P/R`, `TK_F1` (`ESC O P`, `ESC [ 11 ~`), `TK_CTRL_HOME/END` (`ESC [ 1 ; 5 H/F`; the line editor takes them as Home/End), `TK_MOUSE` (SGR report: button, column, row, release in `term_key`), `TK_ESC` (a lone Escape, delivered only by the editor's 50 ms timeout to the `term_ui.key` hook, which now also gets the `term_key`), `term_cell_width` (the editor's emoji-cluster width rule for a UI that wraps its own text), `term_message_display` (the last message with its pastes and files as labels, for the chips in the pane) and `term_stderr_trim` (the captured stderr is bounded: above 128 KiB the last 64 KiB are copied into a new memfd, which replaces fd 2 with `dup2`; the flags and offset of the shared open file description are never changed, so another thread's write cannot leave a hole of NUL bytes; the window is the time from the first `fstat` to the `dup2` (microseconds; `SLUICE_TEST_TRIM_PAUSE_US` holds it open in the tests): what other threads write to the old file in it is copied to the new file afterwards (out of order, every byte kept), and after that copy only a write that is already running on the old file at the second `fstat` can be lost (one line at most, not counted in the cut note); the replay says how many bytes were cut). The line editor ignores the new keys, so `-i` is unchanged.
- term.c, for a UI that polls keys itself: `term_queue`, `term_discard`, `term_unread` (the raw input queue), `term_ui.note` (the editor's messages, such as a failed `/file`, go to the UI instead of stderr) and `term_capture_stderr` (fd 2 becomes a memfd; `term_restore` writes it to the real stderr after the restore slots, using only async-signal-safe calls, so a `die()` message shows on the normal screen).
- chat.c: `chat_bar_fields`, the bar's fields; repl.c and tui.c both use it.

Layout, from the top: the conversation (rows `1..h`), the rule (row `h+1`), the input box (`ih` rows, at most a third of the window), the bar (last row). `h = rows - 2 - ih`. Every row is placed by an absolute cursor move and cleared first (`ESC[2K` before the text, never after it, because a full row leaves the cursor in the pending-wrap state), so the terminal never scrolls. A frame is one buffer and one `write` (`draw_frame`); frames are drawn at most every 30 ms while text streams, every 250 ms for the bar, at once for a key, a resize and the end of a turn. The conversation is a list of segments (`seg`: a note, the user's message, a reply, a thinking block), each with its text (stripped of control characters on the way in) and its own laid-out rows, rebuilt only when that segment's text or fold state or the width changed (`seg_layout`). A row is a string with its own SGR sequences (`F_BOLD`, `F_ITAL`, `F_INV`, `F_DIM`, `F_CYAN`), built from `cell`s by `flush_line`, which wraps by `term_cell_width` (a hard wrap at the cell; with `clip` the rest of the line is dropped, for code; a continuation row starts with `hang` blanks). `md_render` is the light markdown of a reply: it works line by line on the whole text of the segment each time (`in_fence` is local to one render, so a fence that is not closed yet is code and the text after a closing fence is markdown again), `inl` handles `` `code` ``, `**bold**` and `*italic*` and leaves a mark without a partner as plain text. `think_render` draws `▸ thinking · N tokens` (N counts `token` callbacks), the last line live while the block is open, and the whole text when `exp` is set; the closing tag from the profile (`chat.think_close`) is cut from the block's end. Ctrl-T (`think_toggle_all`) and a click on a header row (`srow.head`, `vis_seg` map the drawn rows to segments) change `exp`. The user's message is drawn from `term_message_display()`, so a paste is a cyan chip while the model gets the full text from `term_read_message`.

`ui_new_conversation` (`/reset`, `/system`, Ctrl-R y) frees every segment, so the pane starts empty (the chat module then prints its `new conversation` line) and the scroll position is reset.

Panels (`P`): a box over the first rows of the conversation (help, stats, settings, a paste, the preset picker, the reset confirmation). `ui_key` hands every key to `panel_key` while one is open (a bracketed paste excepted) and Esc comes through the editor's `TK_ESC` timeout. `/stats` and `/help` run `chat_command` with `capturing` set, so the chat module's message becomes the panel text; the preset names for the picker come from `profile_resolved_n_presets()` / `profile_resolved_preset_name()` (profile.c keeps the presets of the architecture profile it parsed last); a panel in a pane under 4 rows, or too narrow for the box (inner width under 8 cells), is replaced by a `terminal too small - Esc closes` line; Enter applies with `chat_command("/preset", NAME)`. 

Scrolling: `follow` is set until PgUp/Home, and cleared; then `top` (the first visible row) stays fixed while the conversation grows. PgDn to the end or End sets `follow` again. Sending a message sets it.

Keys during a reply: ISIG stays off for the whole session (`term_raw_enter` after the message is read), so Ctrl-C is the byte 0x03. `ui_status` (called by chat.c every prefill batch and every token) calls `poll_keys`: `term_wait(0)` and `term_key_decode` in a loop, scroll keys scroll, `TK_CTRL_C` sets `ctrlc`, which `ui_interrupted` reports, scroll keys, the wheel, a click on a thinking line and Ctrl-T act at once, and every other key's bytes go to `held`, to be put back in front of the queue when the turn ends (a bracketed paste goes there too; Home and End scroll only while `held` is empty). Partial key sequences, one rule for the editor and `poll_keys`: `term_key_decode` ends a pending CSI, SS3 or lone-ESC sequence at a C0 byte without consuming that byte (so Ctrl-C and a new ESC act at once; ESC CR stays Alt-Enter); a sequence incomplete for 50 ms without new bytes (`PARTIAL_MS` in `poll_keys`, `term_wait(50)` in `ed_read`; `partial_len` restarts the clock when the queue grows) is dropped whole, `term_partial_len` giving its length. This is an intended change to `-i` on a terminal (before: ESC + Ctrl-C and ESC O + Ctrl-C were swallowed as an Alt-key or SS3 final byte, and a stale `ESC [ 5` left `[5` as text). A bracketed paste is moved whole to `held` (its end mark may come in a later poll) and `release_held` puts it back in front of the queue when the turn ends, so the editor takes it as one literal paste. The Ctrl-C rule itself is chat.c's. SIGWINCH sets `term_winch`; `ui_status`, the editor loop and `draw_frame` read the size again (`sync_size`).

**The key poll gap.** The polls happen at the ticks of `chat.c` (every token, every prefill batch), so a key waits for the token or batch being computed; no thread reads keys independently, so the 50 ms rule for half sequences during a reply is counted in polls: a lone Escape followed quickly by `O` and `H` can still be read as `ESC O H` (Home) when a token takes longer than the gap between the bytes. Measured with `tui_pollgap` (`SLUICE_TEST_POLL_LOG`): 150 greedy tokens, p50 72 ms, p90 107 ms, p99 134 ms, max 136 ms, 19 of 150 over 100 ms; a prefill batch of a short prompt 300 ms. The stall is `model_decode`, not the UI. A separate reader thread (or a timer signal) would be needed to do better.

Restore: one `term_restore` slot holds `ESC[0m ESC[?25h ESC[?1006l ESC[?1000l ESC[?1049l` (`ESC[?1006l ESC[?1000l` only with the mouse on, the default; the matching `ESC[?1000h ESC[?1006h` is written after the alternate screen is entered); it is armed before `ESC[?1049h` is written and runs after raw mode and bracketed paste are off.

### chat_ui callbacks

`chat_new(cfg, &ui)` takes the UI's callbacks (`void *u` is passed back):

- `token(piece, n, hidden)`: the text of one generated token (`hidden`: it belongs to a hidden thinking block); `think(ev)`: `CHAT_THINK_BEGIN`, `_BEGIN_HIDDEN`, `_END` (a shown block closed), `_CUT` (the reply ended inside a shown block); `reply_end`: the line break after the reply and the assistant suffix.
- `message(kind, text)`: errors, notes, command output and the per-turn stats line; `CHAT_OUT` (stdout) or `CHAT_ERR` (stderr); the text carries its newline.
- `status`: a tick from every prefill batch and every token (the bar redraws at most 4 times a second); `chat_status_get` gives the values (context used, live or last tok/s, cache hit rate).
- `turn_end(dropped)`: a turn ran, completed or dropped; not called for a refused turn.
- `interrupted` / `interrupt_clear`: the interrupt query. `-i` answers with the SIGINT flag `term_int`; a UI that reads keys during a reply (the full-screen interface, ISIG off, Ctrl-C arrives as byte 0x03) answers from its own poll. The test hooks raise an interrupt inside chat.c (`int_local`), so they work with either.
- `new_conversation`: `/reset` or `/system` started one (the editor's paste numbering starts again).

## Turns and repl_run

`repl_run` is a loop of turns on the one loaded model: the first turn of a conversation renders system part + user turn, later turns only user turn + assistant prefix (profile keys `chat.*`, including `chat.system_prefix/suffix` and `chat.assistant_suffix`), the reply is generated by `generate` in chat.c (a copy of main.c's no-draft and draft loops that also stops on Ctrl-C and at `n_ctx` minus the suffix, and decodes an emitted last token so the context holds every emitted token), then the assistant suffix is decoded.

Nothing is re-read between turns; `/reset` is `model_reset`. Thinking stays in the context.

Commands: `/paste` and `/file` are handled in repl.c's `run_command` (they need the editor's objects); the rest is `chat_command`. `/preset` goes through the `set_preset` callback of main.c (`change_preset`, which re-runs `resolve_settings`).

## Status bar

The status bar is drawn by `repl.c`: DECSTBM region, one `write` per redraw from the generation loop; **the terminal is restored by `term_restore()`**, called from `bar_end()` (normal return), `atexit` (exit and `die()`) and `on_fatal()` (SIGTERM, SIGHUP, SIGSEGV, SIGABRT, SIGBUS, SIGFPE, SIGILL: restore, then re-raise); the bar's restore string is built at start and on SIGWINCH so the handler only calls `write`.

**The restore registry (term.c).** `term_restore()` first undoes raw mode and bracketed paste (`ed_leave`), then writes every armed slot in registration order and disarms it. A UI takes a slot with `term_restore_register()` (at most 4), sets its bytes with `term_restore_set(id, seq, len)` (at most 96 bytes, else it returns -1 and changes nothing; calling it again after a resize is safe while the slot is armed: the bytes go into a second buffer and one store switches to it) and arms it with `term_restore_arm(id)`. `-i` has one slot, the scroll-region reset and bar-line clear; the full-screen interface will register the alternate screen the same way. The table and the walk use only `write` and `tcsetattr`, so the fatal-signal handler may run them. Test: `SLUICE_TEST_EXTRA_RESTORE=1` registers a second slot (a window-title marker) before the bar's, and the pty case `ed_restore_two` checks both run on SIGTERM.

## Signals and terminal restore

Ctrl-C sets `term_int` and writes to a self-pipe that the prompt polls with stdin (any thread may take the signal; main.c also blocks SIGINT/SIGWINCH while the worker threads are created); `bar_draw` re-reads the window size every time (`bar_sync`). A pending Ctrl-C is read through the `interrupted` callback.

Every turn is preceded by `model_state_save` (chat.c); Ctrl-C before the first reply token does `model_state_load` and drops the turn (after it the partial reply is kept).

## Line editor (I1b, now in term.c)

**Line editor (term.c `ed_*`):** used only when `fancy && isatty(0)` (`use_editor`); piped input and `--status off`/`TERM=dumb` keep `read_line`.

Keys are decoded by `term_key_decode` into `term_key_kind` values (arrows, Home/End, Delete, Enter, newline, Ctrl-C as the byte 0x03, the paste start...); the editor loop only dispatches them, and the full-screen interface polls keys with the same decoder. The editor learns the window width and the resize hook from the UI (`term_set_ui`: `cols`, `winch`). Display width is `cpw` per code point with one cluster rule (`cp_width`): a zero-width joiner between two emoji (U+1F300-U+1FAFF; a variation selector in between is transparent) joins them, the second adds no cells (U+1F468 U+200D U+1F469 is one 2-cell cluster); a wide character that is not an emoji next to a joiner (`a` U+200D U+65E5) keeps its 2 cells, the cluster state restarts at a newline item and at a paste label; flags and skin-tone modifiers count by their code points.

Items (`ivec`: a code point or a `paste_t` index) are the buffer; labels of pastes/files are drawn from `paste_t.label`, `ed_expand` gives the model the full text; `ed_draw` redraws the whole input with relative cursor moves (`ed_walk` is the one layout walker; rows are cleared one by one, never with ESC[J, which would erase the bar line).

Raw mode (ICANON, ECHO, ICRNL off) and bracketed paste are switched on by the first `term_raw_enter` and stay on; `term_raw_pause` after each line turns ISIG back on for the reply; **`ed_leave()` (cooked termios, ESC[?2004l) is called first by `term_restore()`**, so it runs on `bar_end`, atexit/`die()` and `on_fatal` (only async-signal-safe calls).

Enter is CR, Ctrl-J/Alt-Enter (ESC CR) insert a newline, so pty tests send `\r`.

## Pastes and files

Pasted characters carry `item.pst` (a label is a paste object); the rule: pasted text is literal, the first character's mark decides commands (typed `/` first = command line read from the whole expanded text, so typed `/` + pasted `file PATH` is `/file PATH`; a first character pasted = never a command), and a trailing `\` and a `"""` line count only when typed (`line_slash`, `line_fence`, `plain_bs`; Up recall keeps the marks; piped input has no marks).

Paste text is sanitised in `ed_insert_paste` (no ESC reaches the terminal); `/file` is handled inside `ed_read` on Enter, `/paste N` in repl.c's `run_command` (via `term_paste_find`); numbering is `p_next`/`p_conv`, restarted by `term_paste_new_conversation` when chat.c reports a new conversation.
