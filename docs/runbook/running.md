# Runbook: Run sluice

## Run Qwen4 (qwen4exp)

Qwen4-35B-A3B runs on the GPU (the Unsloth UD-IQ4_XS file and antirez's file since Q4.9e, DASLab's IQ3_S and IQ3_XXS files since Q4.12k-b2) and on the CPU (`--cpu`, every supported file). On the GPU the context can be as long as `-c` allows: past 2,051 tokens the indexer's sparse selection and the list attention run on the device too (a 20,000-token prompt takes under one minute: 56 s in a fresh process (18 December 2026, before the own BF16 kernels became the default: [results](../results.md#qwen4-long-prompts-on-the-gpu-lp-b3)), about 49 to 51 s with a warm expert cache and the n-gram read-ahead (23 December 2026, one session, two runs; 57 to 58 s with `SLUICE_PLE_AHEAD=0`: [results](../results.md#qwen4-long-prompts-with-the-n-gram-read-ahead-23-december-2026-measured)); `SLUICE_GPU_SPARSE=0` turns that off and the GPU stops at 2,051 tokens: [at the GPU's limit](#at-the-gpus-limit)); Qwen4 drafts with its MTP head at depth 1 by default, on the GPU ([settings](settings.md#flags); `--draft-max 0` turns it off; with DASLab's IQ3 files stay at 1 or 2, above that the text can differ); the Q8_0 files are refused (their routed experts: use `--cpu`). The first speed figures are in [results](../results.md) (preliminary). For a long context, give `-c`, for example `sluice -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -c 20000 -p "..."` (`--cpu` does the same, slower); the second file (`-00002-of-00002.gguf`, the n-gram table) must be next to the first, unless you name another table file ([the n-gram table](#the-n-gram-table)). The context can be as long as `-c` allows: from 2,051 tokens on the sparse-attention indexer chooses the cells each attention layer reads (generation is no slower per token from 8K to 20K than at 2K: 2,051 cells at most, plus the indexer's 2.6 ms). The prompt takes about 33 tokens a second on the CPU, so 20,000 tokens take 10 minutes. The n-gram table is read from the SSD, 16 reads of 4 KiB for each token, and is not kept in memory. [docs/models/qwen4.md](../models/qwen4.md) has the status.

### The n-gram table

Qwen4 reads an n-gram table from the SSD, a few rows for each token. By default it is the model's second file (`-00002-of-00002.gguf`). `--ngram-table FILE` reads another table file instead. The second file is then not needed.

A model that is split in two files whose second file is only the n-gram table (Unsloth's files, and DASLab's GSQ-RCO files, which come without a second file) needs the table from `--ngram-table`: the table of any publisher of the same model does, as long as the file holds the tensor `per_layer_token_embd.weight` of rows of 128 values in BF16, Q8_0 or IQ4_NL with enough rows (a table is judged by that, not by its file name or its split numbers). If the second file is missing and no table is given, sluice says so and names the option.

antirez's one-file model has its table inside and needs nothing else; `--ngram-table` still replaces it.

Each model goes with its publisher's table ([supported files](../models/supported-files.md)). For the Unsloth model, Unsloth's BF16 table is recommended (38 GiB; its measured quality equals that of the 10.7 GiB part 2 within uncertainty):

```sh
sluice -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --cpu --ngram-table models/Qwen4-35B-A3B-engram-BF16-unsloth.gguf -p "..."
```

To keep that choice, put it in your own [config file](settings.md#the-config-file-settings-once), in the section of that model, with the full path:

```
[model NAME]
ngram_table = /full/path/models/Qwen4-35B-A3B-engram-BF16-unsloth.gguf
```

`NAME` is a name of the model as [per-model sections](settings.md#per-model-sections) describes it. A key at the top level also works: models without an n-gram table print a note and ignore it.

- sluice prints `sluice: n-gram table FILE` at the start when a separate table is used.
- A file that does not match the model is refused: `the n-gram table FILE does not match the model MODEL: ...`. sluice checks the tensor name, the number type (BF16, Q8_0 or IQ4_NL), the row width and the row count, and any other model setting that the table file carries. The published table files carry no hash settings, so a table of the right shape from another model family cannot be told apart.
- A named file that passes those checks but is none of the [supported tables](../models/supported-files.md#how-sluice-recognises-a-table) still runs, and sluice prints `sluice: warning: the n-gram table FILE is none of the supported tables`.
- A `--prompt-cache` file made with one table is refused with another (`made for another model file`).

## Use the prompt cache

1. Add `--prompt-cache FILE` to the runs that share a prompt prefix.

   ```sh
   build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf -f prompt.txt --chat --mem-target-gib 16 --prompt-cache cache.bin --stats
   ```

2. Expect the first run to write the file. The file holds checkpoints every 128 tokens within a budget of 1 GiB. In the test, the first run for a prompt of 1,252 tokens wrote 0.70 GiB.
3. A second run with the same prompt and a changed ending reuses the longest common prefix. It resumes from the last checkpoint before the first difference, so sluice can decode up to 127 unchanged tokens again.
4. sluice also keeps a file of expert-use counts next to the cache file (`cache.bin.counts`). It uses that file to choose the experts to preload with `--preload-mib N`. `--preload-mib` needs `--expert-counts FILE` or `--prompt-cache`.
5. If the run stops with `prompt cache <file> refused: <reason>. Delete it to start over`, delete the file and run again. The reasons that the code gives are:
   - file too short
   - not a complete prompt cache file
   - made by another sluice version
   - made for another model file
   - header is corrupt
   - state sizes do not match this model
   - file is truncated
   - token history is corrupt
   - cell checksums are corrupt
   - KV cell is corrupt
   - checkpoint is corrupt
6. If you replace the model file, or you rebuild with a changed sluice version, delete the cache file.
7. Do not combine `--prompt-cache` with `--warm-tokens` or `--bench-fill-context`. sluice refuses this.
8. If the run prints `warning: ignoring expert counts <file>: <reason>`, the counts file is stale. The run goes on without it and writes a new one.

## Conversations: turns, commands, editor

```sh
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tui -P chat -c 65536
```

`--tui` ([Full-screen use](running.md#full-screen-use---tui)) is the one interactive interface. It is a loop of turns in one process on one loaded model.

- It takes the usual model, sampling and memory flags (`-P`, `--temp`, `--think on|off`, `-c`, `--cache-mib`, `--mem-target-gib`, `--draft-max`, `-n`, `--stats`) and `--system TEXT` (the system prompt).
- You cannot combine it with `-p`, `-f`, `--tokens`, `--chat`, `--dump-*`, `--prompt-cache`, `--expert-counts`, `--preload-mib`, `--warm-tokens` or `--bench-fill-context`.
- Without `-n`, a reply ends at a stop token, at Ctrl-C, or when the context is full. With `-n N`, a reply ends at N tokens.
- For one answer, use `-p TEXT` or `-f FILE` (add `--chat` for the chat template).

`-i` is retired. `sluice -i` (or `--interactive`) prints `-i is not a user option any more ...` and exits with code 1 before it opens the model file. The old line interface stays in the program only as a test path. With the test-only switch `SLUICE_TEST_REPL=1`, `-i` runs as before (piped input, or a pseudo-terminal with the status bar and the line editor). These users need it: the scripted sessions of the tests `interactive`, `tools_model`, `config`, `presets` and `leaks`, `tools/soak.py`, and `tools/tools_reliability.py`. `tests/isolate_config.sh` sets it for every shell test. A later change will remove it.

The rest of this section describes the rules that `--tui` and that test path share. `--status on|off`, the status bar and the terminal line editor below belong to the test path only.

### Turns

- The first turn renders the system part (when `--system` or `/system` set one) and the user turn with the template of the profile.
- Every later turn appends only its own user turn and the assistant prefix to the existing context. The KV cache and the recurrent state carry over, and sluice never reads earlier turns again.
- After a reply, sluice adds the assistant suffix (`chat.assistant_suffix`, `<|im_end|>` and a newline) to the context, as the template requires. The next user turn then starts cleanly.
- sluice closes a reply that Ctrl-C stopped in the same way. Its partial text stays in the context.
- One line is one turn. A line that ends in `\` continues on the next line. A line of `"""` starts a block that the next `"""` line ends.
- Piped input works the same way. sluice prints no prompt when stdin is not a terminal. The prompt is `> `.

### The line editor, pastes and files

The prompt is a small built-in line editor (no readline) when all of these are true:

- stdin and stdout are terminals.
- `TERM` is not `dumb`.
- The status bar is on. (`--status off` turns the editor off too.)


- sluice switches on raw mode and bracketed paste at the first prompt, and they stay on to the end of the session. Keys that you type while a reply is generated wait, unechoed, in the input queue. sluice reads them at the next prompt.
- Only ISIG changes. It is off while you edit a line and on during a reply, so Ctrl-C during a reply is a real SIGINT.
- Piped input (stdin is not a terminal) has no editor, no raw mode and no escape sequence.

Everything below is for the terminal.

| Key | Effect |
|---|---|
| Enter | Send the line. See the rule for pasted text below the table. |
| Alt-Enter, Ctrl-J | Insert a newline in the message without sending (the continuation shows as `. `). |
| Left, Right, Ctrl-B, Ctrl-F | Move by one code point (a pasted block is one step). |
| Home, End, Ctrl-A, Ctrl-E | Move to the start or the end of the input. |
| Backspace, Delete, Ctrl-D | Delete before or under the cursor. Ctrl-D on an empty line leaves the session. |
| Ctrl-U | Clear the whole input. |
| Up, Down | Previous or next line sent in this session (in memory only, 200 lines, consecutive duplicates once). Down past the newest line returns to what you were typing. |
| Ctrl-C | While there is text: clears it. On an empty line: shows the hint. A second Ctrl-C within 3 s exits (as before). |

The rule for pasted text in Enter:

- A message whose first character is a typed `/` is a command line. sluice reads the command from the whole line, whatever the marks of the later characters. A typed `/` followed by a pasted `quit` is `/quit`. A typed `/` plus a pasted `file PATH`, or a typed `/fil` plus a pasted `e PATH`, is `/file PATH`.
- A message whose first character came from a paste, or that starts with a paste label or a file label, is never a command. A pasted `/* ... */`, `/reset`, `/quit`, `/system` or `/file PATH` goes to the model in full.
- A trailing `\` (it continues the message on the next line) and a line of `"""` (it starts or ends a block) count only when you type them. Pasted ones are literal text.
- A line that you recall with Up keeps these marks. Characters that you type into the middle of pasted text are typed. The pasted ones keep their mark.
- Piped input has no marks: a line that starts with `/` is a command.

More facts about the editor:

- Tab and other control keys are ignored.
- The text is UTF-8. The cursor and Backspace move by code point. The display width is 2 for East Asian wide characters and emoji ranges, 0 for combining marks and zero-width characters, and 1 otherwise. There is no full-width table and there are no grapheme clusters, so a flag or a family emoji counts by its code points.
- Long lines wrap at the window width and sluice draws them again on a resize. The redraw assumes that the terminal does not reflow old text. (An input that is taller than the scroll region is not redrawn correctly.)
- The message that you sent stays on the screen as you typed it, with the pastes collapsed.

Pastes:

- A bracketed paste (the terminal marks it with ESC[200~ and ESC[201~) of more than 200 characters or more than 3 lines shows as one cyan label, `[pasted #N · 4,096 chars · 83 lines]`. The model gets the full text in its place.
- Exactly 200 characters or exactly 3 lines stay inline text. 201 characters or 4 lines collapse. The count uses code points after the cleaning. The count of lines is the number of newlines plus one, and it does not count a final newline.
- Shorter pastes go in as normal text. Text before, between and after pastes works, and so do several pastes in one message.
- Backspace right after a label removes the whole paste.
- N counts the pastes of the conversation from 1. A removed paste keeps its number. `/reset` starts at 1 again. A line that you recall with Up keeps its old labels.
- sluice cleans the paste text. CRLF and CR become LF. It drops control characters other than newline and tab (this includes ESC, so no escape sequence from pasted text reaches the terminal), C1 controls and invalid UTF-8. The model gets the text without them.
- sluice cuts a paste at 4 MiB. The editor says so.
- `/paste N` prints paste N of this conversation in full. A recalled label from before a `/reset` still sends its full text, but `/paste` does not list it.

Files:

- `/file PATH` inserts a text file into the message that you are composing. The line must start with a typed `/`. The rest of `/file PATH` can be typed or pasted, short or long, and sluice reads the command from the text of the whole line. `~` expands.
- The file shows as `[file NAME · 12.3 KB]` (B below 1 KiB, KB with one decimal above) on a new input line, where typing goes on.
- The model gets the full text. It counts toward the context like a paste.
- The limit is 1 MiB (1,048,576 bytes). sluice refuses a larger file with a message. It also refuses files that are not regular files, files with NUL bytes or invalid UTF-8, and files that are unreadable or missing. It inserts nothing then.
- Files are not numbered, and `/paste` does not list them.
- In a piped session, `/paste` and `/file` print a plain message.

### Where raw mode is undone

`term_restore()` undoes raw mode, bracketed paste and the scroll region, and it clears the bar line. It runs on `/quit`, Ctrl-D, the second Ctrl-C, `exit()` or `die()`, and the fatal-signal handlers. The handlers restore and then raise the signal again. [interactive](../dev/interactive.md) lists the handlers and explains how the restore stays signal-safe. `kill -9` cannot be handled. After it, `stty sane` repairs the terminal.

### Thinking and the context

With thinking on, the `<think>...</think>` block of a reply stays in the context. If sluice dropped it, it must read the whole history again.

- This differs from the chat template of the GGUF file. By default, the template renders an earlier assistant turn without its think block. It keeps the blocks only with `preserve_thinking=true`.
- The context of sluice is close to the template with `preserve_thinking=true`. The template also trims whitespace around the reasoning, and sluice does not. With thinking off, the kept `<think>\n\n</think>\n\n` is the empty-reasoning form of the template.
- The thinking of earlier turns uses context. The model sees its own earlier thinking, so later replies can differ from what the default rendering gives.
- On a terminal, the thinking is dimmed. Otherwise it is between the lines `[thinking]` and `[/thinking]`. `/think hide` prints only `[thinking hidden]`. It changes the display, never the context.
- If you interrupt a reply inside its thinking, the partial thinking stays in the context. sluice closes the reply with the assistant suffix only and does not add a `</think>`. The context then holds an unclosed think block followed by `<|im_end|>`. The template has no such form for an earlier turn. sluice renders the next turn after it as usual.

### Commands

A command is a line that starts with `/`.

| Command | Effect |
|---|---|
| `/help` | The list of commands. |
| `/quit` | Leave. Ctrl-D at the prompt does the same. |
| `/reset` | New conversation. The context is cleared (the expert cache stays warm), and the system prompt stays. |
| `/preset NAME` | Sampling and thinking of that preset for the next turns. The effective values and their sources print on stderr, as with `-P`. Flags of the command line still win. Drafting (`--draft-max`) and the expert cache stay as loaded, and sluice says so when the values of the preset differ. An unknown name lists the presets, and the session goes on. |
| `/think on\|off` | Thinking for the next turns (the assistant prefix of the template). |
| `/think show\|hide` | Show or hide the thinking text on the screen. |
| `/effort LEVEL` | The reasoning effort level for the next turns, for a model that has levels (Qwen4); `/effort` alone shows the level and the choices. See [settings.md](settings.md). |
| `/system TEXT` | Set the system prompt and start a new conversation (no text clears it). |
| `/paste N` | Print paste N of this conversation in full. |
| `/file PATH` | Insert a text file into the message that you are typing (editor only). |
| `/stats` | Conversation tokens and turns, preset and thinking. Session prompt tokens and generated tokens. Last and average prefill and generation tok/s. Drafting. Expert cache size, hit rate and bytes read from NVMe. RSS, KV size, MemAvailable. GPU clock and throttle reasons. The `memory by kind` report (one line per kind, the sum lines against VmLck and VmRSS, the GPU imports). |

An unknown command prints one line, and nothing else happens. With `--stats`, each turn also prints one stderr line: `turn N: prompt P tokens (context A -> B) ..., generated G tokens ..., stop eos|length|interrupted|context full|gpu limit`.

### Ctrl-C

One rule covers it. sluice saves the state before every turn. This copies about 63 MiB, with a median of 2.76 ms per turn and 23 ms for the first save. Over 50 turns, RSS and VmLck did not grow.

- Before the first reply token, Ctrl-C drops the turn. This holds during the prefill (also its last batch), for a turn of one batch, and while sluice samples the first token. In this case, sluice restores the state, prints `turn dropped, nothing was added`, and returns to the prompt. The context is exactly as before the turn.
- After the first reply token, Ctrl-C stops the reply after the current token. sluice closes the turn with the assistant suffix, keeps the partial reply, and returns to the prompt.
- The pool, reader and allocator threads block SIGINT and SIGWINCH. The handlers also wake the prompt through a self-pipe, so the main thread always sees them.
- At the prompt, the first Ctrl-C prints `press Ctrl-C again or /quit to exit`. A second one within 3 seconds exits.

### Context

`-c N` sets the context at the start. The default is 32,768. The SYCL build reserves the whole KV (about 20 KB per token, so `-c 65536` is 1.25 GiB), and the start-up line names the context.

- Before a turn, sluice makes sure that the turn, the assistant suffix and a minimum reply of 16 tokens fit. If they do not fit, it says so, suggests `/reset` and inserts nothing.
- At 90%, the status bar shows `!ctx ... /reset` (and a line on stderr).
- A reply that reaches the limit stops with `context full at N tokens`. sluice never truncates anything silently.

#### At the GPU's limit

By default Qwen4 on the GPU has no such limit: with `-c` above 2,051 the sparse selection is on and the context can be as long as `-c`. Only with `SLUICE_GPU_SPARSE=0` does the GPU attend a context of at most 2,051 tokens, also when `-c` is larger. sluice then stops before the token that would pass it, and the program keeps running:

- A reply stops with `the reply stopped: the GPU attends at most 2051 tokens of context densely because SLUICE_GPU_SPARSE=0 turned the sparse selection off (unset it, or use --cpu). /reset starts a new conversation`. The text up to there stays in the conversation.
- A turn that no longer fits prints `this turn (N tokens) does not fit: the context holds M and the GPU attends at most 2051 tokens ...`. Nothing is added to the context.
- A one-shot run (`-p`, `-f`, `--tokens`) prints `generation stopped at 2051 tokens of context: ...` on stderr after the text, and ends with status 0.
- The context figures (the status bar, `ctx N%`, `context now N/C`) count against `-c`, not against that limit, so the 90% warning does not come before the reply stops at 2,051.
- Tool results are cut to fit `-c`, not that limit: results that pass 2,051 are not cut, and the turn that would send them is refused (`does not fit`).

Use `/reset` for a new conversation, or unset `SLUICE_GPU_SPARSE` (or use `--cpu`) for a long one.

### Status bar

On a terminal (stdout is a tty and `TERM` is not `dumb`), sluice reserves the last line with the scroll-region escape (DECSTBM) and redraws it in place. It is not in the scrollback.

The fields are listed below. When the window is narrow, sluice drops the rightmost field first.

- preset and thinking
- `ctx used/limit (%)`
- `gen` tok/s (live during a reply, otherwise the figure of the last reply)
- the hit rate of the expert cache
- `avail` (MemAvailable)
- `GPU` clock and throttle state. The values come from `/sys/class/drm/card1/device/tile0/gt0/freq0`, the files that the sweep scripts read. sluice leaves the field out when they are unreadable.

Other facts about the bar:

- sluice reads the window size at every redraw, so it recovers from a lost resize signal.
- A field that needs attention starts with `!` and is bold: ctx at 90% or more, GPU throttled (with the reason), and MemAvailable under 2 GiB.
- sluice redraws the bar about 4 times a second during a reply (from the generation loop, never from a thread), at every prompt, and on a window resize.
- sluice restores the terminal (raw mode and bracketed paste off, scroll region reset, bar line cleared) on `/quit`, Ctrl-D, the second Ctrl-C, `exit`, every error exit, and the fatal-signal handlers. The handlers restore and then raise the signal again ([interactive](../dev/interactive.md) lists them).
- `--status off`, a pipe or a file as stdout, and `TERM=dumb` all turn the bar off. `--status off` also turns off every other escape sequence. sluice then shows thinking with plain markers.

### Test switches

The `interactive` test uses these switches. Do not set them otherwise.

- `SLUICE_TEST_ASSERT_NO_IMPORT=1`: a decode dies when GPU regions were imported inside it (a regrow that nobody awaited before the prompt).
- `SLUICE_TEST_IDLE_LOG=1`: prints the idle release and the regrow with their times, and the report of the released state, on stderr. The clock of the regrow runs from its first start. The piece times split into `mmap`+`mlock` and import.
- `SLUICE_TEST_TRACE_EXPERTS=FILE` (with `SLUICE_TEST_TRACE_MARKS=1`): writes the routed expert ids of an `-i` session, for `tools/sim_hot.py`.
- `SLUICE_TEST_CGROUP_ROOT=DIR` with `SLUICE_TEST_CGROUP_REL=/a/b`: reads the cgroup limits from a fake tree.
- `SLUICE_TEST_READ_DELAY_MS=N`: every read of an expert part takes N ms longer (read once).
- `SLUICE_TEST_HOLD_PMU_MS=N` with `SLUICE_TEST_HOLD_PMU_AFTER=K`: the allocator that finishes the K-th piece holds the cache lock for N ms. An exit meanwhile must not hang.
- `SLUICE_TEST_DIE_AFTER_MS=N`: calls `die()` from a thread N ms after the load (interactive runs).
- `SLUICE_TEST_GOV_JITTER_MIB=N`: the reading of the process memory by the governor moves by up to N MiB from reading to reading.
- `SLUICE_TEST_GROW_HOLD=1`: leaves a cache that started small as it is until the first forward.
- `SLUICE_TEST_PIECE_DELAY_MS=N`: every cache piece takes N ms longer (a growth is still in flight when a message or an exit comes).
- `SLUICE_TEST_PIECE_HUGE=1`: asks the kernel for huge pages for the cache pieces again.
- `SLUICE_TEST_GOV_SCRIPT=FILE`: feeds the governor scripted readings (read once). The lines are `SECONDS MEM_AVAILABLE_MIB PSI_PERCENT`, with the seconds counted from the first reading.
- `SLUICE_TEST_ALLOCATORS=N`: sets the number of piece allocator threads for each cache (1 to 16, default 4). This is the measurement of the regrow scaling.
- `SLUICE_TEST_PREPOPULATE=1`: faults the pages of a piece in before its import (with `SLUICE_TEST_IDLE_LOG`: measurement only).
- `SLUICE_TEST_GOV_OUTSIDE_FILE=FILE`: the process memory outside the expert cache and the server's restore points is the number of bytes in FILE (read at every reading of the governor), in place of the RSS.
- `SLUICE_TEST_GOV_EXTRA_MIB=N`: adds N MiB to the reading of the process memory by the governor, at the regrow only. This simulates that another process took memory while sluice was idle. The room rule of the governor then gives the budget.
- `SLUICE_TEST_RELEASE_IN_DECODE=1`: calls the release inside a decode (it must die).
- `SLUICE_TEST_REPL=1`: lets the retired `-i` run ([Conversations](running.md#conversations-turns-commands-editor)). It is test only, and a later change will remove it. `tests/isolate_config.sh`, `tools/soak.py` and `tools/tools_reliability.py` set it. Without it, sluice refuses `-i` with a message and exit 1.
- `SLUICE_TEST_MEM_TRACE=1`: prints `mem N: imports total T live L` on stderr after each `turn N:` line. It needs `--stats` and the SYCL import counters (0 and 0 in a CPU-only build). `tools/soak.py` uses it.
- `SLUICE_TEST_INTERRUPT_AFTER=N`: acts as Ctrl-C after N generated tokens of the first reply that gets that far.
- `SLUICE_TEST_INTERRUPT_PREFILL=K`: acts as Ctrl-C after the first batch of the K-th turn tried (a turn of more than one batch). `K:last` acts after its last batch.
- `SLUICE_TEST_DUMP_HISTORY=FILE`: writes the token ids of the context, one per line, when the session ends.
- `SLUICE_TEST_CHAT_TRACE=FILE`: writes one line per chat callback (`token`, `think N`, `reply_end`, `message out|err TEXT`, `turn_end 0|1`, `new_conversation`).
- `SLUICE_TEST_EXTRA_RESTORE=1`: registers a second terminal restore (a window-title marker that sluice writes before the bar's). The value `oversize` makes the session stop with an error, because the restore string that it asks for is over the slot of 96 bytes.
- `SLUICE_TEST_TUI_FEED=FILE` (`--tui` only): adds the command `/feed`. It puts FILE into the conversation as a reply, piece by piece, through the same screen code as generated tokens and without the model. The markers in the file are:
  - byte 1 then `B` or `E` begins or ends a thinking block
  - `H` holds until Ctrl-C
  - `T` ends a piece (one token)
  - `S` writes 300 KB to stderr
  - `W` starts a thread that keeps writing lines to stderr
  - `M` starts a thread that writes 200 KB of filler and then 3000 numbered `MARKER` lines
- `SLUICE_TEST_TUI_FEED_CHUNK=N`: also cuts the pieces every N bytes. `SLUICE_TEST_TUI_FEED_MS=N` waits N ms after each piece (default 2).
- `SLUICE_TEST_TRIM_PAUSE_US=N`: waits N microseconds inside the stderr trim (`term_stderr_trim`), so that a racing writer is certain. (The marker byte 1 then `W` in the feed starts such a writer thread.)
- `SLUICE_TEST_POLL_LOG=FILE`: writes, for every tick of a reply, the milliseconds since the previous tick and whether a reply was live.
- `SLUICE_TEST_TOOLS_PAUSE_US=N` (tools): waits N microseconds between the scope check of a tool call and the opening of its files, so that `test_swap` in `tests/test_tools.c` can swap a symlink in that window.
- `SLUICE_TEST_SYCL_FAIL=KIND:WHERE[:N]` (the `sycl_fail` test): injects a GPU error at a kernel entry. It has no effect when unset, and sluice refuses a malformed value.
  - KIND is one of these: `oor` (OUT_OF_RESOURCES thrown by the entry), `lost` (DEVICE_LOST thrown by the entry), `async` (a failed host task, which the driver reports asynchronously at the next wait), or `escape` (an exception that no guard catches. It reaches the terminate backstop: one line `uncaught exception outside a guarded GPU entry`, exit 1).
  - WHERE is a kernel name (`sk_mm_experts`, `sk_attn`, `sk_route`, `gpu_create` for the creation of the backend, ...) or `#N`, the N-th kernel entry of the process.
  - The optional `:N` selects the N-th call of that kernel.
  - Example: `SLUICE_TEST_SYCL_FAIL=oor:sk_mm_experts:5`.

### Soak test (`tools/soak.py`)

The soak test is a long piped `-i` session that checks for leaks and drift. The tool sets `SLUICE_TEST_REPL=1` itself. Run it inside the model lock and a capped scope. A run of 500 turns takes about an hour, so give `timeout` 10800:

```sh
flock build/model-run.lock systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 timeout 10800 \
  python3 -I tools/soak.py --sluice build/sluice --model models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --csv soak.csv --turns 500 --reset-every 50 -- --cache-mib 4096 --draft-max 2
```

- Flags after `--` go to sluice (`--draft-max 0`, `--cpu`, `--mem-target-gib 14`).
- `--memhog 3` runs `tools/memhog.py 3 120` in a loop, in its own scope next to the session, so that the governor shrinks and grows. Use it with `--mem-target-gib`.
- The turns are short, about 1.3K tokens, and thinking is on (with `/think`). `/reset`, `/preset` and `/stats` come in between.
- The CSV has one row per turn: VmRSS, VmLck, VmHWM, imports and tok/s.
- The tool prints a summary and exits with code 1 when a rule fails. The rules are in `tools/soak_rules.py`, and `tests/test_regress.py` checks them without a model.

The rules:

- At each `/reset` after the second one, RSS and VmLck are within 16 MiB of the values at the second one (plus the KV pages of a higher context that sluice reached since). The first `/reset` cycle holds the one-time warm-up step: about 400 MiB of RSS, when the first long turns touch new pages. A run needs at least three `/reset` checkpoints, so a run of 20 turns uses `--reset-every 5`.
- The live imports equal the baseline.
- The total imports do not change after turn 2, because the fixed cache makes all its pieces at load.
- For each turn type and each band of 2,048 tokens of context (at least 6 turns), the tok/s of the last 10% is at least 75% of the tok/s of the first 10%. Speed falls with the context, so the check compares only like contexts.

With the governor, two exceptions apply. The rules compare RSS and VmLck net of the live imports (64 MiB each). The live imports only have to stay within 1 and the total, which can grow with every grow of the cache. The tok/s rule is skipped under `--memhog`.

`-i` does not print the exit line of the governor (`shrinks`, `grows`), so the summary does not report them. Other work on the machine moves tok/s, so the summary prints the load average.

### Leak check

`cmake -S . -B build-asan -DSLUICE_SYCL=OFF -DSLUICE_SANITIZE=address -DSLUICE_TEST_MODEL=...` builds a CPU-only sluice with AddressSanitizer and LeakSanitizer. Nothing is locked in that build ([testing](../dev/testing.md) explains this). `ctest -R leaks` or `tests/test_leaks.sh model build-asan` runs the `-i` sessions under it.

- gcc needs the `libasan` package for this. On a host without it, configure with `-DCMAKE_C_COMPILER=$ONEAPI_ROOT/compiler/latest/bin/icx`. The build then uses the runtime of icx.
- Never use this build for measurements.

## Full-screen use (`--tui`)

```sh
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tui -P chat -c 65536
```

`--tui` shows the conversation on the alternate screen of the terminal. The conversation is on top, the input box is under it, and the status bar is on the last line.

- It takes the flags of [Conversations](running.md#conversations-turns-commands-editor): `-P`, `--temp`, `--think`, `-c`, `--cache-mib`, `--draft-max`, `-n`, `--stats` and `--system`. `--status` has no effect.
- It has the same commands (`/help`, `/quit`, `/reset`, `/preset`, `/think`, `/system`, `/paste N`, `/file PATH`, `/stats`, see [Commands](running.md#commands)), plus `/settings`.
- `--tui-mouse on|off` (default on) switches the mouse wheel and the clicks on or off. With mouse reporting on, the text selection of the terminal needs Shift held.
- Replies, Ctrl-C, pastes and files follow the rules of [Conversations](running.md#conversations-turns-commands-editor). They give the same token ids as `-i` for the same conversation. What sluice draws never changes what the model gets.

Refusals:

- sluice refuses `-i` before it opens the model file, alone or with `--tui` ([Conversations](running.md#conversations-turns-commands-editor), exit 1). Only with the test switch does `-i --tui` give `error: -i and --tui are two different interfaces ...`.
- sluice refuses `--tui` with `-p`, `-f`, `--tokens` or `--chat` (`-p/-f/--tokens/--chat run once; --tui is interactive: use one or the other`).
- `--system`, `--tools`, `--tools-root` and `--tools-max-calls` without `--tui` say `needs --tui` or `need --tui`.
- `--status` without `-i` says `--status has no effect here: --tui ignores it and a one-shot run has no status bar`. (`-i` has the status bar.)
- `--tui` needs a terminal on stdin and stdout, and a `TERM` that is set and is not `dumb`. Otherwise sluice prints `the full-screen interface needs a terminal. For one answer use -p TEXT or -f FILE (add --chat for the chat template).` and exits with code 1 before it opens the model file.

File and paste chips in `--tui`:

- A `/file` chip is numbered like a paste, for example `[file #2 notes.txt · 1.5 KB]`. In `-i`, it stays `[file notes.txt · 1.5 KB]`, and the `/paste N` of `-i` lists pastes only.
- `/paste N` opens paste or file N in a panel with the title of the chip (`file #2 notes.txt`). A left click on its chip in a sent message of the conversation does the same. (If a line wrap cuts the chip, open it with the command.) Esc closes the panel.
- Text that comes from outside (file names, file text, paths in messages) is shown safely. Control characters, invalid UTF-8 and C1 characters appear as the replacement character (a white question mark in a black diamond, U+FFFD), never as terminal commands. A long title is cut to the panel.

### Layout

- The status bar is the last row (it has the fields of [Conversations](running.md#conversations-turns-commands-editor)).
- The input box is above it, one row at first. It grows with the lines of the message, up to half of the rows of the window. Then it scrolls to keep the cursor row visible.
- A rule (a line of `─`) separates the input box from the conversation, which fills the rest.
- The window must be at least 20 columns by 6 rows. Below that size, sluice shows `terminal too small` until you resize it.
- A resize redraws everything at once, also during a reply.
- While sluice generates a reply, the input box shows `generating - Ctrl-C stops the reply`.

### Keys

| Key | Effect |
|---|---|
| PgUp, PgDn | Scroll the conversation by a page. |
| Home, End | With an empty input box: jump to the start or the end of the conversation (End follows the reply again). With text in the box, they move the cursor as in [Conversations](running.md#conversations-turns-commands-editor). |
| Ctrl-Home, Ctrl-End | Always jump to the start or the end of the conversation, also with text in the box. |
| Mouse wheel | Scrolls the conversation (3 rows a notch), or the panel that is open. A left click on a `▸ thinking` line opens or closes that block. |
| F1 | Help: the keys and the commands, in a panel. |
| Ctrl-P | The preset picker. Up and Down select. Enter applies the preset like `/preset NAME`. Esc leaves it. `/preset` without a name opens it too. |
| Ctrl-T | Shows or hides the text of all thinking blocks. |
| Ctrl-R | Asks `y` or `n` and then resets the conversation like `/reset`. |
| Esc | Closes the open panel. |
| Enter, Alt-Enter, Ctrl-J, editing keys | As in [Conversations](running.md#conversations-turns-commands-editor). |
| Ctrl-C | Before the first reply token: the turn is dropped. After it: the partial reply is kept. Both as in [Conversations](running.md#conversations-turns-commands-editor). At an empty input box: the hint, and a second Ctrl-C within 3 s exits. |

### Scrolling and keys during a reply

- The conversation follows the reply as it streams, unless you scrolled up. Then the view stays where it is, and the rule starts with `-- scrolled, End follows `. Scrolling works while a reply streams.
- During a reply, the pane keys work at once. These are PgUp, PgDn, Ctrl-Home, Ctrl-End, the wheel, clicks, Ctrl-T, and Home and End while nothing was typed ahead.
- Every other typed key waits. It lands in the input box when the reply ends, as in `-i`. This includes Enter: a line that you typed ahead is sent then.
- sluice reads Ctrl-C as the byte 0x03. The session keeps ISIG off from the start to the end.
- A bracketed paste that starts during a reply is kept whole. sluice hands it to the input box as one literal paste when the reply ends.
- A message that you send is shown in bold after `> `. A long paste or a file in it is a cyan chip (`[pasted #1 · 4,096 chars · 12 lines]`, `[file name.txt · 1.2 KB]`). `/paste 1` shows the paste in a panel.

Partial key sequences follow one rule at the prompt of `-i`, at the prompt of `--tui`, and during a reply:

- A control byte (below 0x20: Ctrl-C, Escape, ...) never belongs to a pending `ESC [`, `ESC O` or lone `ESC` sequence. sluice drops the pending sequence, and the byte acts at once. Ctrl-C therefore stops a reply or clears the box on its first press. (`ESC` followed by Enter is still Alt-Enter. `ESC` plus a printable key is an Alt-key and sluice ignores it.)
- A sequence that is still incomplete 50 ms after its last byte (each new byte restarts the clock) is dropped whole and silently. Its bytes never become text.
- This changes `-i` on a terminal. Before, a half `ESC O`, a lone `ESC` and a half `ESC [` swallowed a following Ctrl-C and left text such as `[5` in the input. Piped `-i` input does not change.

sluice polls the keys at the ticks of the engine (every token and every prefill batch), so a key waits for the token that sluice computes. In a measured reply of 150 tokens, the gap between two polls was 72 ms at the median and 136 ms at most. A prefill batch of a short prompt took 300 ms (`tui_pollgap` in `tests/pty_drive.py`). The 50 ms rule for half sequences therefore counts polls, not time, during a reply.

### The conversation pane

sluice draws a reply as light markdown while it streams. The text that sluice keeps and sends to the model is untouched.

- Fenced code blocks have a frame (`┌─ lang`, `│ `, `└─`). sluice never reflows them, and it cuts a long line at the right edge. A fence that is not closed yet is drawn as code.
- Headings `#`, `##` and `###` are bold.
- Bullet lists and numbered lists have a hanging indent when they wrap.
- `**bold**`, `*italic*` and `` `code` `` (reverse video) are marked. A mark without its closing partner stays plain text.
- Wrapping uses the cell width (CJK and emoji clusters as in the input box).
- `/reset`, `/system` and Ctrl-R `y` empty the conversation pane (old messages, chips, thinking blocks) and show `new conversation`.
- A closed thinking block is one dim line, `▸ thinking · N tokens`. While it streams, its last line shows under it. Ctrl-T or a click opens it (`▾`).
- With the box empty, the rule under the conversation shows a one-line key help.
- Panels (F1, Ctrl-P, Ctrl-R, `/stats`, `/settings`, `/paste N`) open over the top of the conversation. They take every key until Esc (a bracketed paste still goes to the box), and they leave the conversation and the box as they were. Panels open when no reply is running.
- `/settings` lists the settings in force and the layer that each came from (the table that `-P` prints at the start).

### Where the screen is restored

sluice switches mouse reporting off, then leaves the alternate screen (and shows the cursor) after raw mode and bracketed paste are off. It does this on `/quit`, Ctrl-D, the second Ctrl-C, `exit` or `die`, SIGTERM, SIGHUP and the fatal signals (the handlers restore and then raise the signal again). The screen of the shell comes back as it was.

- sluice holds everything that it writes to stderr during the session (a `die()` message, a warning of the engine) in memory. It writes it to the real stderr after it leaves the alternate screen, so it shows on the normal screen.
- sluice keeps only the last 64 KiB. When it wrote more, the replay starts with `[sluice: N bytes of earlier error output were cut]`.
- Messages of the editor (a failed `/file`, the cut of a paste at 4 MiB) appear as lines in the conversation.

### Tests

`tui_refuse` (no model) and `tui` (model, pseudo-terminal) are described in [Run the tests](tests.md#run-the-tests). The test-only switch `SLUICE_TEST_DUMP_HISTORY=FILE` works as for `-i`. A path in a missing directory forces the `die()` that `tui_restore:die` checks.

## Tools (`--tui`)

The model can look at the project with four read-only tools: `list_dir(path)`, `read_file(path, start_line, max_lines)`, `find_files(pattern)` and `search(text, path)`. The `text` of `search` is a string or an extended regular expression. No tool writes a file, runs a command or reaches the network.

The call format is the format of the model itself. For Qwen3.6, it is the `<tool_call><function=NAME><parameter=P>` form of its chat template. It comes from the `tool.*` keys of the profile ([Presets and model profiles](settings.md#presets-and-model-profiles)). The first message of a conversation carries the tool list in the system turn (about 600 tokens, and `/reset` sends it again).

```sh
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tui -P coder -c 32768
build/sluice -m ... --tui --tools auto --tools-root ~/project
```

| Flag | Meaning |
|---|---|
| `--tools off` | No tools. sluice adds nothing to the prompt and nothing changes (byte for byte). The default of the test-only `-i`. |
| `--tools auto` | Calls inside the root run without asking. A hidden or secret file asks first. The default of `--tui`. |
| `--tools ask` | Every call asks first. |
| `--tools-root DIR` | The only directory that the tools read (default: the working directory). sluice resolves a path with `realpath` and checks it after that, so `..` and symlinks cannot lead out of the root. |
| `--tools-max-calls N` | Calls for each user turn (default 8). A call beyond the limit gets the result `error: tool call limit reached (N calls this turn); answer with what you have`. The model then continues and answers. If it keeps calling after that, you get a note three passes later and the turn stops. All results of one turn together are cut at 64 KiB. |

### What the tools never read

Nothing outside the root is readable, whatever you approve: an absolute path, `..`, or a symlink that points out.

- sluice judges a path first as written (joined to the root, with `..` resolved without a look at the disk) and then with `realpath`. A path that does not exist outside the root therefore gets the same refusal message as one that does. The message tells nothing about the outside.
- A sibling directory whose name starts with the name of the root is outside.
- `read_file` and `search` read regular files only. A FIFO, a socket or a device in the root is refused (and never blocks). `list_dir` shows it by name.
- sluice does not follow symlinks.
- sluice refuses binary files (a NUL byte or invalid UTF-8).

### What asks, even in `auto`

A call asks when its target (the `path` of the call) is hidden or secret.

- Hidden means that any part of the path starts with `.`.
- Secret means that a part of the path matches one of these names (upper and lower case alike, so `.ENV`, `ID_RSA` and `KEY.PEM` ask as secrets): `.env`, `.env.*`, `.envrc`, `*.pem`, `*.key`, `id_*`, `.netrc`, `.npmrc`, `.pypirc`, `*.p12`, `*.pfx`, `*.kdbx`, `*.keystore`, `*.jks`, `credentials`, `credentials.json`, `secrets.*`, `.htpasswd`, `.git-credentials`. A path is also secret when it is `.git/config`, or when a part is `.ssh`, `.gnupg`, `.aws`, `.kube` or `.docker`. The list is `secret_names` in `src/tools.c`.

What an approval opens:

- An approval opens that target and nothing below it that the rules close. sluice judges everything that a listing or a search meets again by its full path from the root. Entries with a name that starts with a dot are never listed or searched. A secret path (`.git/config`, a nested `.env` or `.ssh/key`, `sub/id_rsa`) is shown only when the call's own target was approved as secret.
- A yes in `--tools ask` to a call that asks only because every call asks opens nothing that `auto` keeps closed. An "always" answer for such a class (for example `search:any`) is no stronger.

Limits and cuts:

- Listings and searches say how many entries they left out.
- `find_files` and `search` do not walk into `build`, `build-*`, `node_modules`, `__pycache__`, `target`, `dist` and `venv`. If you ask for one of them by name, they search it.
- A result is cut at 32 KiB and at 400 lines (200 by default for `read_file`). Lines are cut at 400 bytes (a file with one huge line is read in a bounded buffer). The other limits are 300 directory entries, 200 found paths, 100 matches and 20,000 files walked.
- sluice notes the cut in the result, so that the model can ask for the next part.
- A result that does not fit the rest of the context is cut to what fits, with a note in the result and a note to you. If even a short cut does not fit, the turn ends with a message.

### Approval

- In `--tui`, the input box shows `allow this call? ... y yes, n no, a always for this kind`.
  - `y` runs the call.
  - `n` or Enter denies it. The model is told that the user did not allow it.
  - `a` runs the call and stops asking for the same tool and kind of path (for example `read_file` on secret files) for the session.
  - Ctrl-C denies the call and stops the reply.
- In `-i` on a terminal, sluice asks the same question on the line.
- With piped input, nobody can answer, so sluice denies the call.

### What you see

- In `--tui`: a dim line `▸ tool 1 · read_file path=src/term.c` for each call, and a chip `[result #1 · ran · 21 lines · 684 bytes]` under it. `/result N` shows the whole result in a panel.
- In `-i`: `[tool 1] read_file path=...` and `[tool 1] ran: 21 lines, 684 bytes`.
- The own call text of the model stays visible in its reply.
- You can run a tool yourself with `/tool NAME k=v ...`, for example `/tool read_file path=src/term.h start_line=1 max_lines=20`. The call goes through the same checks and approval. It shows the result and sends nothing to the model.

### The tool loop

- Ctrl-C during a tool loop stops it. sluice stops a reply that it generates as usual (the partial reply stays in the context). It does not run the calls of an interrupted reply, and the loop ends.
- Each pass of the loop is a turn of its own. The turn counts and the stats line include it.
- A pass that Ctrl-C drops before its first token leaves the call of the model without its results in the context.
- A call inside a markdown code block (a line that starts with three backticks opens one) is text, not a call.
- sluice answers a malformed call (an unknown tag, a missing parameter close, a name with odd characters, a reply that ends inside a call) with the result `error: malformed tool call: ...`. The model can try again.

### Tests

- `tools` tests the parser, the tool list and the scope rules (no model).
- `tools_model` runs piped `-i` with the prompt with tools off, approval without a terminal, the call limit, and one task.
- The scenarios `tui_tools:*` and `ed_tools:*` belong to `tui` and `interactive` ([Run the tests](tests.md#run-the-tests)).
- The [history](../history/2026-11-epic/results.md) lists the measured reliability of the model with the tools.
