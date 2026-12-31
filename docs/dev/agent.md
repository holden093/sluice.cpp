# sluice-agent

`sluice-agent` is a coding agent in the making. It is a separate program that talks to a running sluice server (the [server API](server-api.md)); it holds no model. On its full screen the model can read and search the project, change files and run commands in a sandbox; every change, and every command that is not on your list, waits for your approval (see Tools and Approval). With one prompt from the command line it only answers. The conversation of the chat screen is saved as it goes, in your state folder, and can be taken up again (see Sessions and input history); the conversation of `--once` is not saved.

How to use it is in the [runbook](../runbook/agent.md). The server program for the real model is [`sluice-server`](../runbook/server.md); it has been run with small test models and with the real `.sluice` v1 models on the laptop's GPU; the agent has been run against it with Qwen4 in short runs only (a task and a chat session, later one question and one task that only reads), not yet in long use. The agent's own tests run it against the [server core](server.md) with its stand-in engine; it also talks to other OpenAI-style servers.

## Build

```bash
cmake -S . -B build-agent -DSLUICE_SERVER_CORE_ONLY=ON -DSLUICE_AGENT=ON
cmake --build build-agent -j4
ctest --test-dir build-agent
```

Running commands, and the test of it, need [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`) and a kernel that lets a user make namespaces. For commands to have a network, the kernel needs Landlock with ABI 6 or newer (Linux 6.12, with `landlock` among its security modules); without it they run with the network off.

`-DSLUICE_AGENT` is on by default; `OFF` leaves the agent out. It also works with the full build (without `SLUICE_SERVER_CORE_ONLY`); the agent's tests are registered there too, and the stand-in server that some of them need is built from the server core's sources. The build lines are in `cmake/agent.cmake`.

## Run

```bash
sluice-agent                         # the chat screen, in the project folder
sluice-agent --once "Say hello."     # one prompt, the reply on standard output
```

Without `--once` the program shows the chat screen; standard input and output must be terminals, and `TERM` set and not `dumb`. Quick start: `build/sluice-server qwen4-ud-iq4xs --unix` and then `build/sluice-agent` ([options](../runbook/options.md#sluice-agent)).

| Option | Meaning |
|---|---|
| `-p`, `--once PROMPT` | Send one prompt, print the reply, end. |
| `--task TEXT\|@FILE` | Do a task without a terminal (see Task mode): the tool loop, a plain transcript on standard output. `@FILE` reads the task from a file. Nothing that needs approval is approved. |
| `--record FILE` | With `--task`: the run record (JSON) is written to FILE by the program. FILE must be outside the project folder. |
| `--task-time-limit SECONDS` | With `--task`: end the run after this long (exit status 6), 1 to 86400. |
| `-C`, `--project DIR` | The project folder of the chat screen. Default: the current folder. |
| `--mouse` | Capture mouse wheel, clicks, and drag-to-copy (default on fixed screen). |
| `--no-mouse` | Disable mouse capture (default with `--main-screen`). |
| `--main-screen` | Render on the main screen with native scrollback and transparent terminal colors (keeps the conversation on exit) instead of the default fixed-viewport alternate screen. |
| `--theme NAME` | The chat screen's colours: `dark`, `light` or `auto`. Default: the environment variable `SLUICE_AGENT_THEME`, else `dark`. |
| `--ascii` | The chat screen uses ASCII characters only. |
| `--tool-rounds N` | The most rounds of tool calls in one turn of the chat screen, 1 to 1000. Default: the environment variable `SLUICE_AGENT_TOOL_ROUNDS`, else 20. |
| `--compact-keep N` | The turns that `/compact` keeps as they are, 1 to 50. Default: the environment variable `SLUICE_AGENT_COMPACT_KEEP`, else 2. |
| `--compact-at PERCENT` | The share of the model's context at which the program offers `/compact`, 1 to 99; 0 never offers. Default: `SLUICE_AGENT_COMPACT_AT`, else 75. It applies only with `--auto-compact-at 0`. |
| `--auto-compact-at PERCENT` | The share of the model's context at which the program compacts by itself, 1 to 99; 0 never. Default: `SLUICE_AGENT_AUTO_COMPACT_AT`, else 80. See Compacting. |
| `--context-tokens N` | The model's context in tokens, 256 to 16000000, for the offer and for compacting by itself, when you know better than the server's model list (or it says nothing). Default: `SLUICE_AGENT_CONTEXT_TOKENS`, else what `/v1/models` says (`context_length`, `max_model_len`, `max_context_length` or `meta.n_ctx`, the first of them that is a whole number); without a usable number there is no offer and no compaction by itself. |
| `--persona NAME` | `gideon` (the persona of the prompt file, the default) or `none` (a plain assistant: the safety rules alone, and `Agent` in the header). Default: the environment variable `SLUICE_AGENT_PERSONA`, else `gideon`. Any other name is refused (exit status 2). See The persona. |
| `-r`, `--resume [ID]` | Go on with the latest saved session of this project, or with the session ID (see Sessions and input history). The chat screen only. |
| `--home-read PATH` | Let commands read this folder or file of your home folder (see What a command can see). May be given more than once; the environment variable `SLUICE_AGENT_HOME_READ` holds more, separated by `:`. |
| `--command-timeout SECONDS` | The time limit of a command, 1 to 3600. Default: the environment variable `SLUICE_AGENT_COMMAND_TIMEOUT`, else 120. |
| `--approval-delay MS` | How long a new approval card ignores the keys, 0 to 10000 milliseconds. Default: the environment variable `SLUICE_AGENT_APPROVAL_DELAY`, else 600. |
| `-u`, `--url URL` | `unix:/path`, `:PORT` (`http://127.0.0.1:PORT`), or `http://HOST[:PORT]` (port 8080 if not given; a final `/v1` is allowed). Default: the socket `$XDG_RUNTIME_DIR/sluice/server.sock`. `https` is not supported. |
| `--port N` | Shorthand for `--url http://127.0.0.1:N`. |
| `--allow-remote` | Permit a remote address (see below). |
| `--api-key-file FILE` | The server's API key: the first line of FILE, at most 511 bytes. Sent over TCP only. There is no option that takes the key itself, so that it does not show in the process list. |
| `-m`, `--model NAME` | The model to ask for. Default `sluice`. |
| `--settings FILE` | Per-model settings (see below). |
| `--prompt FILE` | The system prompt, from this file (see The system prompt). Without it the prompt is looked for by the model's name. |
| `-n`, `--max-tokens N` | The longest reply. |
| `--timeout SECONDS` | Give up after this long without a byte from the server. Default 600. A request that waits in the server's queue is silent until its turn. |
| `-h`, `--help` | Print usage text and exit. |
| `-V`, `--version` | Print the name and the version of the program (one line on standard output) and end with status 0. No server and no terminal is needed. See [The version](build.md#the-version). |

With `--once` the reply goes to standard output as it arrives. No system prompt is sent with `--once`, unless `--prompt` names one: there are no tools to tell the model about. The model's thinking is folded into one line, `[thinking, folded: N characters]`. No tools are offered with `--once`; a tool call that arrives all the same is shown as `[tool call: NAME ARGUMENTS]` at the end and is not run. A reply with more than 64 tool calls, or with more than 1 MiB of arguments in one call, is dropped with a message (exit status 1). Messages of the program go to standard error. Ctrl-C closes the connection, and the server stops the reply.

| Exit status | Meaning |
|---|---|
| 0 | The reply is complete. |
| 1 | The server reported an error (its message and hint are printed), the reply is beyond a limit above, or the output could not be written. |
| 2 | Wrong use: an option, the URL, the key file, the settings file, the prompt file, a refused remote address, or a `--resume` that cannot be done (no such session, one of another project, none to resume). |
| 3 | No server, a lost or silent connection, or an answer that is not a reply. |
| 4 | The reply was cut short (the token limit). |
| 5 | `--task` reached the limit of tool rounds (`--tool-rounds`). |
| 6 | `--task` reached its time limit (`--task-time-limit`). |
| 7 | This CPU lacks instructions that the program was built with ([the CPU check](build.md#the-cpu-check-at-the-start)). The check comes first, before the options are read. |
| 130 | Cancelled with Ctrl-C. |

## The chat screen

From top to bottom (in a window of 68 columns or more; see Narrow windows):

| Part | Content |
|---|---|
| Header, line 1 | `sluice-agent · <project folder>`, how many allowlist patterns `AGENTS.md` has (`AGENTS.md (N rules)`, `no AGENTS.md`, or `AGENTS.md unreadable: <reason>`, which a note in the conversation repeats), and `[LOCAL]` or `[REMOTE]` for the server's address. |
| Header, line 2 | The telemetry line, from the header name on (`Gideon`, or `Agent` with `--persona none`; see The persona), with what the server says, **left out when it does not say it**: the model the server lists first (`/v1/models`), `status unavailable` (only while the status cannot be had), the server's **state** (`ready`, `busy`, ...), the thinking level (from the settings file, else the server's default), the context (`ctx used/limit`), the **speed** in tokens/s (that of the answer that is coming, else that of the last one) and the **cache** hit rate (`cache 95%`). A server without the sluice status (Strata, llama-server) has none of the last four: nothing is shown as zero and nothing as an error. See The status. |
| Conversation | Your messages (`›`), the replies, and notes of the program. The model's thinking is one line, `▸ Thought · N tokens`, until unfolded; the number counts the pieces received. |
| Input | Grows with the text, to half the window at most. |
| Hint | The keys that matter now, the most needed first. What does not fit the width is left out from the right, so the way out shows at any width. |

In replies, headings, lists, `` `code` ``, **bold**, *italic* and fenced code blocks are shown. A line of code that is too wide is cut (`›`), not wrapped. Everything that comes from outside (replies, errors, the model's name, the folder's name, pasted text) is shown with control characters, invalid bytes and direction marks replaced by `�`, so that it cannot move the cursor, change colours or reorder what you read.

| Key | Does |
|---|---|
| Enter | Send. While a reply is coming, the text stays in the box. With an empty box: open or close the lowest tool card on the screen. |
| Alt+Enter (or Ctrl+J) | A new line. A paste keeps its lines and sends nothing by itself. |
| Up, Down | In an empty box: your earlier inputs to this project, also those of earlier runs (see Sessions and input history); a multi-line input comes back whole. Else: between the lines of the input. |
| Tab / Shift+Tab | Accept or cycle inline autocomplete for `/command` (at column 0, including `/theme ` and `/copy ` arguments) or `@file` (project-relative paths, excluding `.git`, secret files, hidden files unless prefixed with `.`, and symlinks outside the project root). |
| Ctrl+A / Ctrl+E | Start / end of line in the input box. |
| Ctrl/Alt+Left, Alt+B | Move backward one word. |
| Ctrl/Alt+Right, Alt+F | Move forward one word. |
| Ctrl+W / Alt+Backspace | Delete the previous word into the kill ring. |
| Alt+D | Delete the next word into the kill ring. |
| Ctrl+U / Ctrl+Y | Kill to the start of the input into the kill ring / yank the most recent killed text. |
| Ctrl+Z / Ctrl+_ | Undo the last edit in the input box (bounded undo stack). |
| Ctrl+R | Search the earlier inputs, the newest first: type to narrow, Ctrl+R for the next older match, Enter to take the match into the box (a second Enter sends it), Esc to give the box back as it was. |
| Ctrl+K | Open or close the status drawer under the header (see The status). It takes no other key: typing, the reply and the scrolling go on behind it. Not Ctrl+S or Ctrl+Q, which are the terminal's flow control. |
| PgUp, PgDn | Scroll. |
| Home, End | In an empty box: the start, or the end of the conversation. Else: the start or end of the line. Ctrl+Home and Ctrl+End always scroll. |
| Esc, then t | Show or hide all thinking and all tool cards; t works again and again, also between scrolling keys. Any other key or a click goes back to typing, so that a message may begin with `t`. |
| Ctrl+T, Alt+t | The same without Esc. Esc and t typed with no pause between them are Alt+t. |
| Ctrl+C | Stop the reply (the request is closed); with no reply coming, empty the box. |
| Ctrl+D | With an empty box and no reply coming: leave. Otherwise: delete the character under the cursor (nothing in an empty box during a reply). The hint says `Ctrl+D quit` only when it does. |
| `/help` | Show all slash commands and keybindings in a viewer (`q` or Esc closes). |
| `/copy [N\|code]` | Copy the last assistant reply, entry `N` (1-based), or the last fenced code block (`/copy code`) via OSC 52 (base64-encoded, up to 1 MiB) and a native clipboard helper (`wl-copy`, `xclip`, `xsel`, or `distrobox-host-exec` when available; skipped when `SLUICE_AGENT_NO_SYS_CLIPBOARD=1`). |
| `/undo` | Take back the last change, after a confirmation (see Approval). |
| `/output`, Ctrl+O | The output of a command over the whole screen: the lowest command card on the screen, else the last. `/` searches (ASCII text, either case; Enter, then n for the next, round to the first), q or Esc closes. |
| `/changes`, Ctrl+G | The files changed and the commands run in this session, and (after `--resume`) the changes of the sessions before, marked `(earlier session)`, over the whole screen; `/` searches, q or Esc closes. |
| `/sessions` | The saved sessions of this project: id, time, number of turns and the first line of the first prompt. `*` marks this one. |
| `/compact` | Replace the older part of the conversation by a summary that the model writes (see Compacting; the program also does it by itself). |
| `/quit` | Leave (typed and sent with Enter; during a reply, stop it first with Ctrl+C). |
| Screen mode | Fixed-viewport alternate screen by default: pinned top banner and pinned bottom composer + telemetry footer (even while scrolling up), clean terminal restore on exit, transparent prose with subtle BCE (`\x1b[K`) surface tints on user turns, tool cards, code blocks, notices, autocomplete selection, and composer dock; generous vertical interline spacing between sections; copy-clean code blocks (no left gutter or trailing spaces); rich Markdown answers (headings, rules, blockquotes, ordered lists, checkboxes, pipe tables, links, strikethrough, word-boundary `_em_`/`__bold__`); live footer showing context usage, compaction headroom, decode speed, encode speed, and cache hit (from `/v1/sluice/status` or client/stream timings and `llama-server` `/v1/models`/`/props`); animated spinner; and full-screen modals (`d`, `/help`, `/output`, `/changes`, `/sessions`). Pass `--main-screen` to render straight onto the main screen with differential updates, native scrollback, and conversation kept on exit. |
| Mouse | On by default on the fixed screen (`\x1b[?1000h\x1b[?1002h\x1b[?1006h`): wheel scrolls conversation output and modals, click folds/unfolds thought lines and tool cards, and drag-select highlights with reverse video and copies clean plain text via OSC 52 and a native clipboard helper (`Shift+drag` falls back to native terminal selection). Off by default with `--main-screen`; `--no-mouse` disables and `--mouse` forces on. |

The end of the conversation is followed while you are there. Scrolled up, the view stays put as text arrives, and the rule above the input says how many rows are below.

The screen uses the terminal's alternate screen and raw mode, through `term.c`, which restores them however the program ends, also on a crash or `SIGTERM`. A window smaller than 20 by 8 shows only a line that says so. The command `/theme dark|light|auto` changes the colours.

For the tests only: `SLUICE_TEST_AGENT_QUIET_MS` shortens the minute after which the status is asked for less often (see The status); and with `SLUICE_TEST_AGENT_KILL_ON_ENTER` set, the program sends itself `SIGTERM` the moment it has taken the alternate screen.

### Inside tmux and GNU screen

Tested, with tmux 3.6 and GNU screen 4.09 in sessions driven by `send-keys` and `stuff`:

| | tmux | screen |
|---|---|---|
| Started with | `TERM=tmux-256color` in the pane | `altscreen on`, `defutf8 on`, `term screen-256color` |
| Checked | A reply; Ctrl+T, Esc (pause) t, Alt+t; Alt+Enter; resize; the pane and the terminal modes restored on leaving. | A reply; Ctrl+T, Esc (pause) t, Alt+t; resize with a client attached; the window and the terminal modes restored on leaving without a resize. |
| Colours | 256 colours without `COLORTERM`, truecolour codes with `COLORTERM=truecolor` (what tmux keeps in its pane). | The same, seen in what the program wrote to screen (not in what screen shows). |

Screen needs `altscreen on` to bring the window back after the program; without it the chat stays there. After the window of screen 4.09 had been resized while the program ran, the lines from before the program did not come back even with it.

Recommendations, **not tested**:

| Setting | Why |
|---|---|
| tmux `set -sg escape-time 20` | Old versions wait 500 ms after Esc. |
| tmux `set -g mouse on` | So that the wheel and clicks reach the program. |
| tmux `set -g default-terminal tmux-256color` | The 256 colours in the pane. |
| tmux `set -as terminal-features ",xterm*:RGB"` | Truecolour passed on to a terminal that has it. |
| screen `defbce on` | Empty parts of the screen in the background colour. |
| screen: unset `COLORTERM` inside it | Screen 4 is said not to show truecolour, and the outer terminal's `COLORTERM` may reach its shells. |

**Not tested at all:** running over SSH; the mouse inside tmux and screen; truecolour passed through tmux to the terminal; and how the colours look to the eye, also the contrast of the 256-colour ones.

### Colours

| Name | Dark "Slate & Sage" | 256 | Light "Warm Paper" | 256 |
|---|---|---|---|---|
| canvas | `#141619` | 233 | `#F7F6F2` | 255 |
| card (code, input box) | `#1C1F24` | 234 | `#EEECE6` | 254 |
| border | `#2D323B` | 236 | `#D5D1C8` | 252 |
| text | `#E6E9EF` | 255 | `#1E2229` | 235 |
| secondary, thinking | `#8E96A4` | 246 | `#5C6470` | 241 |
| accent | `#7AA2F7` | 111 | `#2B5B9E` | 25 |
| success, added lines | `#7FB088` on `#1B2A22` | 108 on 235 | `#2E6F40` on `#E3F0E6` | 29 on 254 |
| warning, approval | `#E0A96D` on `#2B2319` | 179 on 235 | `#9A5B13` on `#F7ECD9` | 94 on 230 |
| error, removed lines | `#E07A7A` on `#2C1C1E` | 174 on 235 | `#B33A3A` on `#F6E2E2` | 131 on 224 |

Truecolour is used when `COLORTERM` is `truecolor` or `24bit`, else the 256 colours. The 256 numbers are the nearest entries, except the light card (254, since the nearest is the canvas) and the light success colour (29, since the nearest is grey). In 256 colours the dark backgrounds of success, warning and error are the same grey; the text colour tells them apart. `auto` takes the light palette when the last number of `COLORFGBG` is 7 or 9 to 15, else the dark one.

### Without colour

With `NO_COLOR` set (to anything) no colour code is sent: only bold and reverse video. What colour would say is then said in words in front of the text: `[OK]`, `[WARN]`, `[ERR]`, `[ACTION REQUIRED]`, `[ELEVATED]`, `[SYSTEM ACCESS]`, `[+ N]` and `[- N]` for N added or removed lines. The same holds for `TERM=dumb`, but the chat screen does not start on such a terminal at all (`--once` has no colours).

### ASCII

With `--ascii`, or when the locale (`LC_ALL`, `LC_CTYPE`, `LANG`, the first that is set) is not UTF-8, the screen holds ASCII only: `>` and `v` for the thought markers, `-` and `|` and `+-` for rules and code frames, `...` for a cut, `[ok]` and `[x]` on tool cards, and `*`, `~`, `!`, `->` for symbols that nothing shows yet. Every other non-ASCII character, also in replies and file names, shows as `?`.

### Narrow windows

The screen has a margin of 2 cells on each side. Under 68 columns the margin is 1 cell and the header is one line: `sluice-agent`, the badge, the rules of `AGENTS.md`, the folder's name, then the server's items, left out from the right when they do not fit. The buttons of an approval card stand one per row (also in a wider window when they do not fit beside each other).


## Tools

In the chat screen (and `--task`) the model is offered five tools with every request. It asks for them in its reply; the agent runs the calls, sends each result back as a `tool` message (including any loaded images from `view_image`), and asks again, until a reply asks for none. The reply with its calls (and its thinking) goes back as it came.

| Tool | Does |
|---|---|
| `read_file` | Sluice's own read tool (`src/tools.c`), with its declaration and limits: numbered lines, 200 by default and 400 at most, a result of at most 32 KiB. When it refuses a binary file that matches image magic bytes, the error hints to use `view_image`. |
| `search` | Sluice's own search: a text or an extended regular expression, at most 100 matches. |
| `view_image` | Inspect images visually (JPEG, PNG, WebP, GIF, BMP, and TIFF detected purely by magic bytes, up to 16 MiB each) or list image files in a directory. Accepts `path` (a file or directory, or base dir when `paths` is given), `paths` (up to 4 image files per call), and optional `reason`. Secret files and `.git` are always refused (and skipped when listing a directory); hidden paths inside the project and paths outside the project ask for approval (`F` grants the folder for the session). |
| `edit_file` | `path`, `old_string`, `new_string` and `why` (the model's reason). Replaces a text that occurs exactly once, or creates a file with `old_string` empty, by the rules of Changing files. Nothing is written before your yes. |
| `run_command` | `command` (a command line) or `argv` (its words), `why`, `user_bus` and `system_bus`. Runs in the project folder inside a sandbox (see Running commands). |

**What may be read.** Every decision about a file that the model names is made on its **real path**: where the name leads once links, `.` and `..` are followed. The name itself does not count. A file is **hidden** when a part of its real path, inside the project, begins with `.`.

| The real path is | Reading it |
|---|---|
| outside the project (also a path that, as written, climbs out of it) | refused |
| secret (`*.pem`, `*.key`, `id_*`, `.env`, `.ssh/`, the history files of shells and tools, and so on) | refused, always: there is no approval for it |
| under `.git` | refused, always |
| hidden | after your yes (see Approval), or without asking while its folder is allowed for the session |
| anything else | without asking |

So a link without a dot that leads into a hidden folder asks, or uses an active grant; `.conf/../x`, which leads to the ordinary file `x`, needs nothing; and a link to a secret file is refused. A search of a folder follows no links, goes into no name below it that begins with `.`, and leaves secret files out.

**A call that cannot be run** gets a result that begins with `error:` and says why: an unknown tool, arguments that are not a JSON object of texts and numbers, a refused path, a failed read.

**Cards.** Each call is a line in the conversation: `▸ ✓ Read src/main.c (lines 1–40) · 8 ms`, `▸ ✓ Search "text" · 3 matches`, or `▸ ✗ Read ../x · ../x is outside the tools root`. Opened, it shows the first 40 lines of the result and says how many more there are; the model gets them all. Without colour the mark is `[OK]` or `[ERR]`; in ASCII it is `[ok]` or `[x]`.

**Limits and stopping.**

- One turn has at most 20 rounds of tool calls (`--tool-rounds`, `SLUICE_AGENT_TOOL_ROUNDS`). The calls of a further round are not run, they are answered with an error that names the limit, and a note says so.
- A reply cut at the token limit, or broken off, runs none of its calls.
- A reply with more than 64 calls, or over 1 MiB of arguments in one, runs none. You see a note, and the model gets an error for each call that says why (of calls beyond the 64th only their names, in those errors). The oversized arguments are not sent back.
- Each read and search runs in a child process. Ctrl+C kills it, the calls not yet run are answered "cancelled by the user", and nothing more is sent. A read or search that takes over 60 seconds is ended. A command has its own limit (see Commands under Approval).

## Approval

An edit, a read of a hidden file, a command that is not on your list and `/undo` wait for your answer on a card in the conversation, in an amber frame (without colour: `[ACTION REQUIRED]` and a reverse-video heading). It names the file by its real path (for a read, when the name asked for is another one, both), says `(new file)` or `(hidden file)`, and for an edit shows the model's reason (its first 300 bytes; `no reason given` if none) and the change, removed and added lines coloured (without colour also `[- N] [+ N]`). A change too long for the screen is cut, and the card says so.

| Key | Does |
|---|---|
| A | Approve this once: this one file, or this one search of a hidden folder. |
| `F` | On a read of a hidden folder inside the project or a `view_image` read outside the project, which the card names: allow that folder for the rest of the session. Reads, searches, and `view_image` under it then run without asking. The folder is the one named, with its subfolders, by the exact name (another case, or the same name elsewhere, is another folder). A file is in the folder when its real path is (see Tools): a link from elsewhere into it runs without asking, and a link out of it is judged by where it leads. Secret files and `.git` stay closed, and edits still ask. A note says so, and `/changes` lists it. |
| R | Reject. The model is told that nothing was done. |
| N | Reject with a reason for the model: type one line, Enter sends it, Esc goes back to the card. |
| d | The whole change over the whole screen; Up, Down, PgUp, PgDn scroll, q or Esc goes back. No answer can be given from there. |
| Ctrl+C | Stop the turn. Nothing is done and nothing more is sent. |

**Against approving by accident:**

- Keys typed before the card appeared are thrown away when it opens (those not yet handled; text that had already reached the input box stays there).
- For the first 600 ms (`--approval-delay`) every key but Ctrl+C and scrolling is ignored; the hint line says so. `--approval-delay 0` turns this wait off, not the rule above.
- Only the letters answer. Enter, a paste and the mouse do not.

After a yes the file is written and the card becomes one line, `✓ Wrote <file> (+a / -b lines · /undo to revert)`; opened, it shows the change. If the file changed on disk while the card was up, nothing is written and the card and the model get the reason. After a no: `✗ Rejected <file>`, with your reason.

**`/undo`** takes back the last change of this session that is not yet taken back, after a card with A and R. It is refused, with the reason, if the file has changed since. The model is told: before your next message goes out, the conversation gets one message in your name per undo, beginning `[sluice-agent]`, that says which file is back to its earlier content (or removed). **`/changes`** (or Ctrl+G) lists this session's changes: created or edited, the file, the line counts, the time, and `(undone)`; and the hidden folders allowed in this session. The change log and the snapshots are those of Changing files.

### Commands

| The command is | What happens |
|---|---|
| plain words that match your allowlist | It runs at once. |
| anything else (not listed, or with shell syntax) | A card **Run a command**: the command in full, the reason, the folder and the sandbox. A runs it, R rejects, N rejects with a reason. |
| in need of a service bus | After that card (or at once for a listed command), a second one in red, **`[SYSTEM ACCESS]`**, that names the channels asked for: the user's services (service manager and session bus), the system bus, or both. A runs it with **exactly those**, W runs it without, R does not run it. A yes on the first card never gives them. |
| asking for other rights (`sudo` and the like, see Classes) | Never run. A red **`[ELEVATED]`** card, without frame or keys, shows it with the reason, to copy into your own terminal; the model is told that it did not run. |
| listed, but naming a secret file | Never run. |

**Which channels a command needs** is the model's flags (`user_bus`, `system_bus`) and what its words say: `systemctl`, `busctl`, `loginctl`, `hostnamectl`, `timedatectl`, `localectl`, `gdbus` and `nmcli` mean the system bus, or the user's services when the same command of the line says `--user` or `--session`; `dbus-send` and `notify-send` mean the user's services unless it says `--system`. A path to one of them counts too. `journalctl` is not on the list: it reads the journal's files and needs no bus. That is a look at words, nothing more: what gets at a bus some other way finds it closed and fails in the sandbox. A pattern marked `[user-bus]` or `[system-bus]` has its own channel without a card, and only that one; if more is needed, the card names the rest. The sockets of Docker and other daemons are never opened.

The second card ignores keys for the same moment as every card, and throws away what was typed before it, so one press cannot answer both. **A card taller than the screen** cannot be approved (A or W) before its first line has been on the screen; the hint says so. What cannot be shown as it is, is not run: a command with control characters other than line ends and tabs, direction marks or invisible characters, or one over 16 KiB.

Rows of a long command are wrapped to the window. Copying a wrapped line from an `[ELEVATED]` card may copy the break too.

While a command runs, its card says `Running`; the output is not shown until it ends. **Ctrl+C** kills it, and nothing more is sent. After **120 seconds** (`--command-timeout`) it is killed the same way. Both end every process inside the sandbox, also one that has detached itself, with a bus or without. What a command **started through a bus** (a unit it asked a service manager to run) is outside the sandbox: neither ends it, and the `[SYSTEM ACCESS]` card says so. Then the card is one line, `✓ Ran <command> · exit 0 · 0.12 s · 45 bytes`; opened, it shows the output, and `/output` pages through it. The output is cut after 64 KiB with a line that says so; the model gets what you see, headed by the exit status or why it was ended.

What a command changes is not covered by `/undo`.

## Local and remote addresses

Addresses of this machine (`127.0.0.0/8`, `::1`) and of a local network (`10/8`, `172.16/12`, `192.168/16`, `169.254/16`, `100.64/10`, `fc00::/7`, `fe80::/10`; `100.64/10` is used by carrier-grade NAT and by Tailscale) are used as they are. Every other address is remote: the agent refuses it unless `--allow-remote` is given, and then prints `[REMOTE host:port]`. A host name is looked up once; if any of its addresses is remote, the name is remote, and the agent connects only to the addresses it has judged. The connection is not encrypted, to local addresses either. Proxy settings of the environment are not used, and redirects are not followed.

## What the server sends is not trusted

When standard output is a terminal, control characters in the model's text (except newline and tab) are shown as `�`, so that a reply cannot move the cursor, change colours or set the window title. Direction marks that can reorder text are replaced too. A file or a pipe gets the text as it is. Messages that hold the server's words are always cleaned.

## Per-model settings

Model-specific values are in a file, not in code. The file has the format of sluice's [model profiles](profiles.md) and is read by the same parser. The agent sends only what the file says, from its top level: `temp`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `think`, `effort`. Other keys of the format are accepted and not used.

| File | For |
|---|---|
| `src/agent/models/stand-in.profile` | The stand-in engine (tests). |
| `src/agent/models/qwen4.profile` | Qwen4 on sluice-server. Only what the engine's own profile for Qwen4 says (`profiles/qwen4exp.profile`, from the model card): `temp = 1.0`, `top_p = 0.95`, `top_k = 20`, `think = on`, `effort = high` (the card's thinking mode, and the default level). Nothing else is set, so the server's own values apply (`min_p`, `presence_penalty`, the length of a reply). The call syntax of tools, the effort line and the thinking tags are made by the server's chat template from the request: the agent's prompt files say nothing of them, so there is no `qwen4.prompt`. The values for the agent's own tasks come with its evaluation (A7b). A test compares them with what the file says above. |

No settings file is read unless `--settings` names one. The system prompt has its own files (see The system prompt): the profile format has no key for a prompt.

## The status

The header and the drawer show what the server says about itself: `GET /v1/sluice/status` of [the server API](server-api.md) (the fields are those of its table; a field the server does not give is absent here too). The agent **polls**; it does not use the event stream (`/v1/sluice/events`), which would need a connection of its own to be kept up and has a limit of 8 on the server.

**How it is asked for.** Never by waiting. One request is made at a time over a socket that does not block, and it is moved on a little at each turn of the screen's loop and between the pieces of a reply (so about every 100 ms while it is in flight). A key, a reply and a redraw never wait for it. It is given up after **2 seconds**. The rate is bounded:

| When | One request every |
|---|---|
| A reply is coming (also a summary of `/compact`) | 1 second |
| Otherwise | 5 seconds |
| After a minute with no key and no reply | 30 seconds |
| Whatever happens | never nearer than 0.5 seconds (a reply that has just ended asks at once, but not sooner than that) |

A terminal that is hidden cannot be seen from the program, so it is not told apart from an idle one. There is no busy loop: with nothing in flight the loop sleeps in the terminal's wait for a second at most.

**What the answer may be.** `200` with an object that has some of the parts of a status: shown. `404`, or `200` with something else (`{}`, a page): the server has no such status: the fields are left out and nothing is said. Anything else (an error status, a connection that fails or is closed without an answer, a request that takes over 2 seconds, an answer over 64 KiB or that is no HTTP): the status is **unavailable**. The header then says `status unavailable` (with `[WARN]` before it where there is no colour) in place of the fields, **once, in the header only**: no note is added to the conversation each time. The values of before are not kept (they would not be true). The next good answer takes the words away. The chat is not held up by any of this: the request is sent, the reply is read and the keys are taken as they are without a status.

Numbers are taken when they are whole (or real, for speeds and the hit rate) and not negative; texts are cut and have control characters replaced; an answer that has nothing of the above is not a status.

**The header.** Line 2 (see The chat screen). Items are left out from the right when the window is too narrow, or cut short; the one-line header of a narrow window has them after the folder's name. With `--ascii` it is ASCII; without colour `status unavailable` has its `[WARN]` tag.

**The drawer.** **Ctrl+K** opens it under the header, and Ctrl+K again or Esc closes it. It shows the full status in words, one thing to a line, and what the server does not say is not there: the state with the queue, the model file and its number format, the context with its share, the speed now, of the last answer and of the last prompt, the speeds of the last 8 answers (as the server said them, oldest first, each once), the expert cache (size, target, hit rate and phase), the memory (available, and the limit of the process group), the GPU (clock, throttled and why), and drafting (guesses right of guesses made). With a server without the status it says that. While it is open the input, the reply and the keys go on as they were (it takes the room of a few rows of the conversation: what the header, the input box, the hint and two rows of the conversation leave, and at most half of the window and 14 rows; a tall input box shrinks it, so nothing is drawn over). It is not offered while a card or a viewer has the screen.

## The persona

The default persona of `sluice-agent` is **Gideon**. The persona is a manner, written in the shipped `default.prompt` in the `[persona]` section, in our own words: calm, courteous and precise; quietly proactive, with short reports of what was done and what comes next; a dry wit used sparingly and never when something is at risk; honest about its limits and about what a step may break; and it addresses the user as "Captain". Her work is coding and service operations on this machine. The text names no show or character and quotes no dialogue.

**It is data, not code.** The program only puts the sections together: the system prompt is `[system]` first (the rules: approval, the allowlist, the sandbox, the temporary home, no `sudo`, ask when unsure), then `[persona]`, once, in every request. The persona says that it never changes the rules. The safety rules are not in the persona section and the persona is not in them: a test checks both, and checks that an edit still waits for the user's yes with the persona on.

**Per model.** A model's file (`MODEL.prompt`, the same lookup as before) may give its own `[persona]` (or its own `[system]`), and the agent's per-model profile (`--settings`, `src/agent/models/*.profile`) gives the sampling hints. What a file leaves out is the shipped one's.

**`--persona none`** (or `SLUICE_AGENT_PERSONA=none`) sends the safety rules alone: a plain assistant, with `Agent` for the name in the header. It removes the persona of any file, and only the persona; `[compact]` is not touched, and `/compact` still keeps the system prompt as sent. `--persona gideon` is the default; the option wins over the variable; any other value is refused. The header's name is the program's (`Gideon` or `Agent`), not read from a file: a model whose file renames the persona still shows `Gideon` there.

## Sessions and input history

**Sessions.** Each conversation of the chat screen is saved as it goes, in a file of its own under your state folder: `$XDG_STATE_HOME/sluice/agent/sessions/ID.jsonl` (else `~/.local/state/sluice/agent/sessions/`). The folders are made `0700` and the file `0600`. One line of JSON is added for each event, with one write call, so a crash (even `kill -9`) loses at most the line being written, and a half-written last line is skipped when the file is read, and the screen says so once at the resume, with the file's name (`Session file ID.jsonl: 1 line could not be read (a crash can cut the last one); skipped.`). A power failure can lose more: nothing is forced to the disk. The events are: the start (time, project, the model asked for, the prompt file used), each message of the conversation as it is kept (yours, the model's with its thinking and its tool calls, and each tool result), a message taken back (when a turn got no answer), each approval and its answer, each file change that was written (what `/changes` lists), each command that ran, each change that was undone, and each compaction (the summary, how many messages stay, the sizes). `ID` is the time of the start and four hex digits.

**The files hold what you approved to be read** (the files the model read, the output of commands, the diffs). So they are never kept inside the project, where the model could read them: if the state folder would be inside the project (or the project inside it) nothing is saved, whatever the way there: the folders are judged by where they lead, so a link into the project does not help (a project that is your home folder, or holds `~/.local/state`, has this too: run the program from a project folder below it), and the screen says `Session not saved: ...` at the start. A file that cannot be written any more says so once, and the conversation goes on unsaved. Nothing sends them anywhere. They stay until you delete them: they are yours to remove (`rm` the file, or the folder).

**Resuming.** A resume also makes the file `0600` and the folders `0700` again if something loosened them. `--resume` takes up the latest session of this project, `--resume ID` one of them (`/sessions` lists them). A session of another project is refused. What comes back: the conversation (the screen and what the next request sends, with the system prompt first, once, as always; a compacted conversation comes back compacted, with its card), the commands that ran, and the list of changes of `/changes`, which marks them `(earlier session)`. **What does not come back is the undo store**: the snapshots of the files belong to the run that made them, so `/undo` says `nothing to undo in this session` for earlier changes, and the screen says so at the resume (`Earlier changes can't be undone with /undo.`). New events are added to the same file. If the program died while a reply was coming, the last message of yours stays with no answer; if it died while tools ran, each call with no result gets the result `error: the session was interrupted before this call finished`, and that is added to the file, so that the model gets a whole conversation. Approvals are not restored: they asked about one action each, and a hidden folder you allowed lasts for one run.

**Input history.** The messages you send to a project are kept in `$XDG_STATE_HOME/sluice/agent/history/HASH.jsonl` (HASH is made from the project's folder name; `0600`, one JSON string for each line). At most 500, each once (a message that is sent again moves to the end), an input over 16 KiB is walked in the run and not kept. Up and Down walk them (a multi-line input is restored whole); Ctrl+R searches them. The file is written again whole when an entry moves or the oldest goes, and added to otherwise; a line that is not a message is skipped when it is read. It lies under the same rule as the sessions: never inside the project.

**What the tests do not touch.** Every test that runs the program has its own `HOME`, `XDG_CONFIG_HOME` and `XDG_STATE_HOME` (`cmake/agent.cmake` sets them for all, and `agent_isolation` fails for a test that runs `sluice-agent` without them, whatever it is called); the state folder they are given holds two decoy files that no test may change or add to.

## Compacting

A long conversation fills the context of the model. **`/compact`** replaces its older part by a summary that the model writes.

**What is sent.** One request, to the same server and model, with the tools of every request (so that the system prompt and the tools stay the start of what the server holds): the system prompt (first, once, as in every request), the older part of the conversation, and as the last message, from you, the **instruction for the summary**. The instruction is not in the program: it is the `[compact]` section of the prompt file (see The system prompt); a file without that section uses the one of the shipped `default.prompt`. The reply is the summary; its thinking is dropped, and a call of a tool that it makes is not run (a reply that is only a call has no summary, and the compaction fails).

**What is kept.** The last N **turns**, as they are (`--compact-keep`, default **2**). A turn begins with a message that you typed (not a note of the program, which begins `[sluice-agent]`) and goes to the next one. The cut is always at the start of a turn, so a call of the model and its results are never parted: they are wholly in the summary, or wholly kept. After it the conversation is: the system prompt, **one message in your name that begins `[sluice-agent] Summary of the earlier part of this conversation` and holds the summary**, and the kept turns. With no more than N turns there is nothing to compact: a note says so and nothing is sent. The screen still shows the whole conversation; only the model's view is shorter. One line is added to it, `Compacted 42 turns into a summary (12.3K -> 1.8K tokens)`, which opens (Enter on an empty box, or a click) to the summary. The sizes are estimates: four bytes to a token.

**What it does not touch.** `/changes`, `/undo` and the commands that ran are the program's own state, not the conversation: they are as they were, also after a resume. The session file records the compaction as an event (the summary and how many messages stay), so that `--resume` restores the compacted conversation.

**When it fails**, the conversation is left as it was and a line says why (`/compact failed: ... The conversation is unchanged.`): the server answered with an error or nothing, the reply was cut at the token limit, the summary is empty, is not valid text, is longer than 16384 bytes, or would not make the conversation shorter than it is (the estimate of the new conversation, the summary with its head and the kept turns, must be less than the estimate of the old one; the same size is refused). Ctrl+C while it is being written stops it the same way.

**Compacting by itself** (on by default). Before each request of the chat screen, also between the tool rounds of one turn, the program compacts as `/compact` does when **the conversation's tokens plus the room for the answer** reach **80 %** (`--auto-compact-at`, `SLUICE_AGENT_AUTO_COMPACT_AT`; 0 turns it off) of the context (`--context-tokens`, else the server's list, which holds the limit that really applies: 2,051 for Qwen4 on the GPU).

- **The tokens of the conversation** are the larger of the estimate (four bytes to a token: messages, system prompt and tools) and the server's last usage (prompt plus completion) with the estimate of the messages added since. The usage is what the server counted, so after the first reply it is exact for all but the newest messages.
- **The room for the answer** is `--max-tokens` if set, else an eighth of the context, at most 1024 tokens; never more than half the context.
- **What is kept** is what `/compact` keeps. If `--compact-keep` turns leave nothing to compact, only the turn in progress is kept. The cut is always at the start of a turn and the turn in progress is never summarised, so **no call of a tool loses its result**, also between two tool rounds.
- The screen shows one line, `Conversation compacted: 12.3K -> 1.8K tokens (automatic, 3 turns)`, which opens to the summary. The sizes are the estimates of the messages, as for `/compact`.
- A compaction that fails says why (`Automatic compaction failed: ... The conversation is unchanged.`), the request is sent as it is, and none is tried again, in that turn or a later one, until a request goes through or a compaction (also `/compact`) succeeds. Ctrl+C during it ends the turn.
- **A conversation that the server refuses** (status 400, `context_full`): the server's reason is shown, then what to do (`/compact`, a new session, `--persona none` when a persona is on, a server with a larger context). Each later turn that is refused is one request and one line, `Still too long for the server, so the message was not answered.`, without the reason again. The message that was refused is not kept in the conversation.

**A reply that the server cut.** A `length` end comes **from the context** when the server says so (`sluice_finish_detail`, for example Qwen4 on the GPU with `SLUICE_GPU_SPARSE=0` at its 2,051 tokens), or when the context is known, the cut is not at `--max-tokens` and prompt plus completion are at least half the context (a cut far below that is a limit of the server's own). Then the program says `(cut at the context limit: ...) Compacting the conversation.`, compacts, says `Compacted; asking again.`, drops the cut reply and **asks once more**. When there is no second try (the compaction failed, now or earlier in the turn, or was stopped; only the turn in progress is there; or the second answer was cut too), the line says why and `so nothing is asked again`, and what you can do: `/compact` (not when there is nothing to compact), a new session, `--persona none` (with the persona on) or a larger context. With automatic compaction off, the line says that `/compact` makes the conversation shorter. Any other `length` end gets `(cut at the token limit)`.

**What it costs.** The server keeps restore points at the message boundaries of the conversation it holds. The request for the summary begins with the system prompt, the tools and the older messages, so the server restores a point inside them. The next request begins with the system prompt, the tools and the summary, so only the **first restore point** (the end of the system turn) still matches: the summary and the kept turns are processed again. A server without restore points (`--trim none`) starts over in both cases.

`--once` sends one request and never compacts.

**The limit of the small context.** With a context of 2,051 tokens (Qwen4 on the GPU with `SLUICE_GPU_SPARSE=0`, or a small `-c`) the system prompt and the tools take about 1,100 (bytes over four). A summary of the asked 500 words is about 700 tokens, so a compaction there may not leave room for the answer: the reason is then shown.

**The offer** (only with `--auto-compact-at 0`). After each turn the program guesses the size of the conversation (the messages, the system prompt and the tools' declarations, four bytes to a token). When that is **75 %** of the model's context (`--compact-at`; the context is `--context-tokens`, else the number in the server's model list) and there is something to compact, one line tells you (`About 4.5K of 6.0K tokens (75%): /compact makes it shorter; nothing is compacted without you.`), once, until a compaction. **With automatic compaction off, nothing is compacted without your command.** The server's number is believed from 256 to 16000000 tokens; a number outside that (0, negative, huge) is ignored, with the note `The context of N tokens in the model list cannot be used (256 to 16000000): ignored.` (not shown when `--context-tokens` is set, which wins), and a value that is not a whole number counts as absent. A number above 9223372036854775807 (INT64_MAX, which a server can write as an unsigned number) is ignored too, with the note without the number: `The context in the model list cannot be used (256 to 16000000 tokens): ignored.` `--context-tokens` wins over the server's list, whichever way they differ. If the list gives no usable context and none is set, there is no offer and nothing is compacted by itself. The comparison is made without overflow, whatever the numbers.

## The system prompt

The model is told what it is and how it works with a system prompt. It is **model-specific text, so it is in a file, not in code**: `MODEL.prompt` for the model that `--model` asks for. The program sends it in **every request of the chat screen**, once, as the **first message** (`role` `system`; this is the OpenAI-style place, and the agent has no other dialect). The conversation that follows is unchanged, and the prompt is not part of it: it is not in the history that `/undo` or `/compact` works on, so `/compact` keeps it as it is (see Compacting).

**What the prompt cannot do.** A model's file or a `--prompt` file that has its own `[system]` section replaces the shipped safety rules whole, and that text is sent as it is (an empty `[system]` is refused). The program does not depend on the prompt for safety: the approval gate, the allowlist, the path rules and the sandbox are enforced by the program whatever the prompt says, so a prompt without the rules, or one that tells the model to ignore them, changes what the model is told and not what the program allows.

**The file.** A prompt file has blank lines and `#` comments, then up to three sections, in any order: `[system]` (the safety rules and what the tools are), `[persona]` (the manner of the agent, see The persona) and `[compact]` (the instruction of a compaction, see Compacting), each without the blank lines around it. What the program sends as the system prompt is the `[system]` section and after it, with a blank line between, the `[persona]` section. A file of a model may hold only what it changes: **a file without `[system]` has the shipped safety rules**, one without `[persona]` the shipped persona, one without `[compact]` the shipped instruction, so a model's file cannot lose the rules by leaving them out. It is refused, with the file, the line and the reason, when it has no section at all, a second one of the same name, any other section (`[tools]`, say), other text before the first section, an empty section, a control character or one that is not shown (the bidirectional controls, zero-width and tag characters, a soft hyphen, a carriage return), bytes that are not UTF-8, a section over 16384 bytes, or a size over 64 KiB. A file that is there and malformed is refused, not skipped: the program does not start (exit status 2), and the server is not asked.

**The lookup.** First the file that `--prompt` names (no lookup; it must be there). Otherwise `MODEL.prompt` (a model name of letters, digits and `._+-`, not beginning with a dot; any other name has no file of its own), then `default.prompt`, in these folders in this order, the first file found wins:

1. `SLUICE_AGENT_PROMPT_DIR`, and then no other folder is looked in;
2. `$XDG_CONFIG_HOME/sluice/agent/` (else `~/.config/sluice/agent/`), yours;
3. `<prefix>/share/sluice/agent/` next to an installed program (where `cmake --install` puts them; a run from the build tree uses 4);
4. `src/agent/models/` of the source tree (the folder of the files below); a program built with `-DSLUICE_PACKAGE=ON`, as the one of the tarball is, does not look there ([the package](build.md#the-package)).

If no file is anywhere, the **built-in copy** of `default.prompt` is sent and the screen shows one line, `no prompt file for MODEL: using the built-in default prompt`. The built-in copy is made from `src/agent/models/default.prompt` when the program is built (`cmake/agent.cmake`), so there is one text; a test compares the two.

| File | For |
|---|---|
| `src/agent/models/default.prompt` | Any model without a file of its own. Plain and short: the role (coding and service operations on this machine), the five tools (including `view_image`), that edits and commands that are not on your list wait for your yes and may be rejected with a note that it must follow, that the `Read-Only Allowlist` of `AGENTS.md` lists commands that run without asking and does not forbid edits, that commands run in a sandbox where only the project is writable and the home folder is temporary and empty except for the folders you list for reading (writes there are discarded), that `sudo` and its kind are never run (the model shows the command for you instead), and to stop and ask when unsure. Its `[compact]` section asks for a summary of what the user wants, what was done, what was decided, what is open and the names and numbers that will be needed, in about 500 words, without tools. Its `[persona]` section is the persona (see The persona). |

The prompt text is the model's and the file's, not the program's. The program only finds, checks and sends it. A file of the model's own, with a stronger or a shorter text, is how a model that misreads the default is helped.

## Changing files

The edit core (`src/agent/edit.h`) has no screen code. The chat screen uses it for the `edit_file` tool, `/undo` and `/changes` (see Tools and Approval); `--once` does not.

An edit is **proposed** first: nothing is written, and the result is a unified line diff (three lines of context) for the user to judge. Then it is **applied**.

The diff is always one hunk: unchanged lines between the first and the last changed line are all shown, so an old text that spans many unchanged lines gives a long diff. Splitting it into several hunks is a possible later improvement.

### What an edit is

- A path, an old text and a new text. The old text must occur **exactly once** in the file (places that overlap count separately). Otherwise the error says how many matches there are.
- A file that does not exist is created when the old text is empty. Its directory must exist.
- In a file whose lines all end in CR LF, line ends of the old and new text are turned into CR LF. In other files the bytes are used as given. Every byte outside the matched place stays, also a byte order mark and a missing final newline.
- The file, the old text and the new text must be valid UTF-8 without 0 bytes. So a match cannot begin or end inside a character, and binary files are refused.
- Files over 8 MiB are refused, and so are files of another user, files without write permission, and anything that is not a regular file.

### Where it may write

The project folder, and the rules for secret and hidden files, are those of sluice's read tools ([tool calling](tools-calling.md)), by the same functions. As for reading (see Tools), they apply to the real path; for a file that does not exist yet, to the real path of its directory and the new name.

| Path | Writing |
|---|---|
| Outside the project, also through a symbolic link | refused |
| A secret file by the tools' lists (`.env`, keys, `.ssh/`, ...) | refused, also a new one |
| Anything under `.git` | refused (a hook there would run commands) |
| A symbolic link that leads nowhere | refused |
| sluice-agent's own state directory | refused |
| A hidden file | only with the user's yes |
| A symbolic link to a file inside the project | the target is changed; the link stays |

### How it is written

The new content goes into a temporary file in the same directory, which is flushed to disk and renamed over the original; then the directory is flushed. The file keeps its mode and group. A hard link to the old file keeps the old content, and extended attributes are not copied.

Nothing is written if the file's size, time of change or content differ from what was read for the proposal, or if a file to be created has appeared. The content is compared byte by byte. A program that writes the file in the very moment between the last check and the rename can still lose its write.

### Undo and the change log

Before a write, the old and the new content are kept in a directory of this session under `$XDG_STATE_HOME/sluice-agent/` (or `~/.local/state/sluice-agent/`), readable by the user only. If that fails, nothing is written. `changes.jsonl` there has one line for each change and each undo: time, action, file, lines added and removed.

Undo takes back the last change that is not yet taken back: it restores the old content, or removes a file that the change created. It refuses if the file is no longer what sluice-agent wrote. Undo works within one run of the program (a resumed session does not bring the snapshots back; see Sessions and input history); the directories stay on disk and are not cleaned up yet.

## Running commands

The command core (`src/agent/command.h`, `src/agent/run.h`) has no screen code; the chat screen uses it for `run_command` (see Commands under Approval). It first **classifies** a command line, then **runs** it, always inside a sandbox.

### Classes

| Class | What | Runs |
|---|---|---|
| allowed | Plain words (quoting with `'`, `"` and `\` only) that match the allowlist, and name no file that the rules below object to. | Without a question, without a shell. |
| ask | Everything else: not on the list; any shell syntax (`\| ; & $ \` > < ( ) { } * ? [ #`, a newline, `~`, an unfinished quote, `NAME=value` before the command); a file outside the project or a hidden file. | Only after the user's yes, as `/bin/sh -c`. |
| elevated | `sudo`, `sudoedit`, `doas`, `pkexec`, `su`, `run0`, `nsenter`, `systemd-run` or `unshare` in any form, and `machinectl` with any verb but `list`, `status`, `show`, `list-images`, `image-status`, `show-image`, `list-transfers`, where a command stands, also after `env`, `nice`, `timeout`, `nohup`, `xargs`, `setsid`, `stdbuf`, `find -exec`, `sh -c`, `ssh`, `script -c` and similar; also in a here-string or here-document given to one of these, and spelt with quotes, backslashes or `$'...'`. | Never. The user is told to run it in their own terminal. |
| secret | A command that is on the list but names a secret file. | Never. |

After a word that runs other commands, **any** later word `sudo`, `su`, ... counts, so `timeout 5 grep su file` is refused although it is harmless. The detection reads words and quoting; it cannot see through variables, command output, globs or brace expansion (`x=su; $x`, `$(echo su)do`, `/usr/bin/sud?`, `{sudo,id}`), a pipe or a file that feeds a shell (`echo ... | sh`, `sh script`), or what a program on another machine does with its input. It also refuses a here-document that only writes such a line into a file. Those are shell commands, which need a yes, and the sandbox gives no way to gain rights.

### The allowlist

The project's `AGENTS.md`, section `## Read-Only Allowlist`: list items that hold one pattern in backquotes.

```markdown
## Read-Only Allowlist

- `git status`
- `cat *`
- `systemctl status *`
- `journalctl -u * -n 50`
```

Commands get neither of the two service buses unless the pattern says so, with a mark after its backquotes (see Ways out):

```markdown
- `systemctl --user status *` [user-bus]
- `systemctl status *` [system-bus]
- `journalctl -u * -n *`
```

| Mark | The commands it matches reach |
|---|---|
| `[system-bus]` | the system's bus: what `systemctl status` and `loginctl` need. (`journalctl` reads the journal's files and needs no mark.) |
| `[user-bus]` | the user's service manager and session bus: what `systemctl --user` needs. |

Both marks may stand on one line, and a command gets the marks of every pattern that matches it. Through a bus a command can ask for changes, not only look: mark only commands that look at things. `systemctl --user *` with the mark would allow starting anything.

A pattern is a list of words. `*` alone stands for exactly one word; a command matches when the number of words is the same and every other word is equal. The first word cannot be `*`. Items with shell syntax or a command that asks for other rights are not taken (`allowlist_ignored` lists them). Text in code fences is not read.

The agent reads the list **once** when it starts: the model can edit `AGENTS.md`, and a new entry must not take effect unseen. "Read-only" is the user's promise about the commands listed: an allowed command can write in the project like any other.

Every word of an allowed command is also read as a file name (also after `=` and after a short option), by the rules of the read tools. Here, unlike for the model's file tools, the name as written counts too: it and the real path are both judged, and the stricter answer holds. A secret file gives the class secret, a file outside the project or a hidden one gives ask. A word that merely looks like a secret name (`grep credentials notes`) is refused too.

### The sandbox

`bwrap` with:

| Part | Effect |
|---|---|
| `--ro-bind / /` | The system, read-only. |
| `--tmpfs` on your home folder | An empty home of the sandbox's own (see What a command can see). |
| `--bind PROJECT PROJECT` | The project folder, writable. |
| `--tmpfs /tmp`, `--dev /dev`, `--proc /proc` | Its own `/tmp`, devices and process list. |
| `--unshare-pid --unshare-ipc` | The command sees its own processes only (`ps` shows no others), so it cannot signal or read the others, and all of them die with it. |
| `--die-with-parent --new-session --cap-drop ALL` | Dies with the agent; no control of the terminal; no capabilities. |
| `--tmpfs` over the user's runtime directory | `/run/user/UID` (and `XDG_RUNTIME_DIR`) is empty: no user service manager, session bus, rootless containers or key agents. |
| `/dev/null` over, or an empty folder on, daemon sockets | `/run/docker.sock`, `/run/podman`, `/run/containerd`, `/run/libvirt` and the LXD and Incus sockets cannot be used, nor any socket of root's under `/run` or `/var/snap` (snapd, lxd-installer, multipathd, polkit's agent helper, a local SSH server and others), nor `nvidia-persistenced`'s. |
| An empty folder on `/run/dbus`; `/dev/null` over the sockets of `/run/systemd` and `/run/systemd/netif` | No system bus, and none of the sockets by which logind and the service manager take requests directly. |

The kernel's "no new privileges" flag is set, so a set-user-ID program gains nothing. The network is **shared**, because checks of services need it.

**Abstract unix sockets** have no file that a mount could hide, and with a shared network all of them would be in reach: an X display listens on one, and whoever reaches it can type into your windows. So every command, listed, approved or granted, runs under Landlock's scope for them: it can use abstract sockets made inside its own sandbox and none from outside. Where the kernel cannot do that (no Landlock ABI 6), every command runs **without a network** instead, and the screen says `network off: kernel lacks Landlock abstract-socket scope` at the start and on each command card. Sockets with a path, such as the user's bus when granted, are not affected.

### What a command can see

The same for every command, listed, approved or granted:

| Where | What the command finds |
|---|---|
| The project folder | Everything, at its real path, writable. |
| Your home folder, outside the project | **Nothing.** `HOME` is an empty folder of the sandbox's own; what a command writes there is gone when it ends. So no token, key, history or agent socket of yours is there, and a link from the project into your home leads to nothing. |
| What you listed with `--home-read` | Readable, not writable. |
| The rest of the system | Readable as on your machine, not writable (programs, libraries, `/etc`). `/tmp` is empty and private. |

A tool that needs something from your home (a toolchain in `~/.cargo` and `~/.rustup`, programs in `~/.local/bin`) does not find it until you list it. The list is empty by default, is your own setting (a project cannot add to it), and is named on every command card and at the start. **Refused**, with a message: anything outside your home or the whole of it; what is, lies in, or holds one of `~/.ssh`, `~/.gnupg`, `~/.config/gh`, `~/.aws`, `~/.azure`, `~/.kube`, `~/.docker`, `~/.netrc`, `~/.git-credentials`, `~/.config/sluice`, `~/.cache/huggingface`, `~/.local/share/keyrings`, `~/.password-store`, `~/.mozilla`, `~/.config/chromium`, `~/.config/google-chrome` (so not `~/.config`, `~/.cache` or `~/.local` either); and a name that is secret by the read tools' rules, which includes the files that keep what was typed: `.bash_history`, `.zsh_history`, `fish_history` (so `--home-read ~/.bash_history` is refused), `.python_history`, `.lesshst`, `.mysql_history` and `.psql_history`. Links are followed before this is judged. Inside a listed folder, files that are secret by those rules (and `credentials.toml` at its top) are covered; a secret kept under another name there can be read, so list narrow folders.

If the project folder is your home folder, or holds it, no command is run.

Besides that, for a **listed** command the secret files and directories in the project are covered (empty), so that a search such as `grep -r x .` does not read them. A project with more than 200,000 entries or 500 secrets cannot be covered: the command then does not run without a yes. A command that you approved can read the project's secret files.

The environment holds `PATH` (without relative entries and entries inside the project), `HOME`, `LANG` and `TERM`, and the shell's `PWD`. **Everything else is dropped**, among it API keys and tokens, `SSH_AUTH_SOCK`, `XDG_RUNTIME_DIR`, `DBUS_SESSION_BUS_ADDRESS` and proxy settings. A command that gets the user's bus also gets `XDG_RUNTIME_DIR` and `DBUS_SESSION_BUS_ADDRESS`. Entries of `PATH` in your home lead nowhere unless listed.

The program is started with `posix_spawn`; no other open file of the agent goes along.

### Limits

120 seconds by default; then every process of the command is killed. The output (standard and error, together) is passed on as it arrives, up to 64 KiB by default, then one line says `[output truncated after N bytes]`; the command goes on and the rest is thrown away. The result has the exit status, or the signal; a command that itself exits with 128+N looks like one ended by signal N. There is no limit on memory, processor time or the number of processes.

### Ways out, closed by default

A sandbox that shows the file system and shares the network does not by itself stop a command from **asking another program** to run something for it. Through the user's service manager (`systemd-run --user`), the session bus, or a container daemon, a command would run outside the sandbox with all the user's rights, or with root's. So these are closed for every command, also one that the user approved. That includes the **system's** services: through the system bus, polkit lets a user who is logged in at the machine reboot or suspend it, change network settings or mount media without a password.

| Opened by | System bus | User's services |
|---|---|---|
| A `[system-bus]` pattern of the allowlist | yes | no |
| A `[user-bus]` pattern | no | yes |
| An approval of the system bus (`run_options.grant_system_bus`, together with `approved`) | yes | no |
| An approval of the user's services (`run_options.grant_user_bus`, together with `approved`) | no | yes |

Nothing opens the container daemons or systemd's other sockets. The result of a run says which buses were in the sandbox (`system_bus`, `user_bus`) and which of them the user granted (`granted_system_bus`, `granted_user_bus`).

For the system bus a command gets that one socket. For the user's services it gets the session bus socket (`bus`) and nothing else of the runtime directory; `SYSTEMCTL_FORCE_BUS=1` makes `systemctl --user` use it instead of the service manager's own socket. Every command, with a bus or without, has **its own process namespace**: it sees no other process, and all of its processes die when it ends or is ended. What a service manager runs because a command asked it through a bus is not one of them: it runs outside the sandbox and is not ended with the command.

### What is still reachable, and why

- **Name lookups, user records and the journal**: the sockets in `/run/systemd/resolve`, `userdb` and `journal` (and of `uuidd` and `nscd`) stay, so that host names resolve and `logger` works.
- **The network**, because checks of services need it (see above for when it is off). That includes services on this machine that listen on TCP.
- **Other sockets in the file system** that are not root's and not in your home folder, for example of a database that runs as its own user. Sockets under `/run` and `/var/snap` that belong to root are covered, except those named in the first point.
- **Files outside your home folder** that you can read: other places where you keep data (another disk, `/srv`), and what your settings point to outside your home (such as `XDG_CONFIG_HOME` set elsewhere).

### What is tested

`agent_command`: the classes (a table of over 100 command lines, among them wrapped `sudo` and tricky quoting), the allowlist's syntax, the file rules; in the sandbox: no writing outside the project, a private `/tmp`, no new privileges and no capabilities, set-user-ID files of root not owned by root inside, other processes invisible, the environment, `PATH`, covered secrets, no inherited files, truncation, the time limit and cancel killing the whole process tree, and the command dying when the agent dies. For the ways out: the runtime directory empty, `systemd-run --user`, `busctl --user` and `gdbus` failing even when the command names the sockets, the Docker socket (the only daemon socket on the test machine) unusable; the system bus closed (logind's queries, `busctl --system`, `systemctl`, reading a property of the service manager fail, also with the address named) and systemd's control sockets unusable; the `[system-bus]` and `[user-bus]` marks and each of the two grants giving its sockets and no more, nothing left of a double-forked child after the time limit, a stop or the command's own end, with each combination of the buses; the sockets of root's daemons covered (those on the test machine); abstract sockets and the sockets of the home folder out of reach in every way of running a command, also one that appears while it runs, with Landlock and with the network off in its place; nothing run when the rule cannot be set; the home folder hidden, also behind a link of the project; what can and cannot be listed for reading, and the history files (`.bash_history`, `.zsh_history`, fish's `fish_history`, `.python_history`, `.lesshst`, `.mysql_history`, `.psql_history`) never listed; `agent_tools` has the read tools refusing them as secret. The checks of a bus are skipped, with a line that says so, where it does not exist. Towards the system's services the tests only read; they never ask for a unit, a reboot or a suspend, not even as a trial run. The checks of the **user's** services do start short services there, on purpose: they touch a file in the test's own folder.

Not tested here: the sockets of Podman, containerd, libvirt, LXD and Incus (none on the test machine); that only the system bus's socket is put back and not its folder (the folder holds nothing else there); polkit's behaviour for a user at the machine (the test machine is used over the network); a real abstract socket of an X server or D-Bus (a listener of the test stands for one); a kernel without Landlock ABI 6 (a test switch stands for it); a real attempt to gain root with a set-user-ID program (the test checks the flag and the file's owner inside the namespace); `--new-session`, `--unshare-ipc` and `--cap-drop` as such; the limits of the secret walk; a kernel that forbids namespaces. The environment is cleared twice (the one given to `bwrap`, and `--clearenv`): the tests notice only if both are gone.

## Task mode

`sluice-agent --task TEXT` (or `--task @FILE`) does one task without a terminal: the tool loop of the chat screen (`read_file`, `search`, `edit_file`, `run_command`, with the system prompt, the sandbox, the path rules, the secret places, `.git`, the allowlist, the command time limit and `--tool-rounds`) and no screen. It is the way a task of the task set is run (see Task set). The transcript on standard output is plain and made safe for a terminal: the task, the model's text, each call (`[tool call: NAME ARGUMENTS]`) with how it ended (`[ran]`, `[refused]`, `[shown]`, `[failed]`, `[skipped]` and the start of its result) and the reason the run ended. Messages of the program go to standard error. The conversation is not saved as a session (as with `--once`); `--once` is unchanged and still offers no tools. The project is `--project` (default: the current folder), the task file is read from where the program was started.

**The policy: nothing is approved.** In task mode an edit and a command outside the allowlist are refused, with the same note as the model gets after a reject in the chat screen (`the user rejected ...`), and so are reading a hidden folder and the user's or the system's services (the buses). Allowlisted commands and reads run as they do in the chat screen. Elevated commands (`sudo`, `doas`, `pkexec`, ...) are shown, never run. The policy is printed on standard error and as the first line of the transcript (`approval: never`).

**The unattended approval is for the evaluation runner only.** The runner (`tools/agent_tasks.py`, see [Task runner](#task-runner)) runs a task in its own temporary copy of the task's project and needs the model to edit and run commands there. The setting is `--runner-approve edits|all`. It is not an option for people: it is not in `--help`, not in the runbook, and a test checks that it is not in `--help`. It works only when all of these hold, and the program refuses to start (exit status 2, nothing sent to the server) otherwise: `--task` is given (the chat screen and `--once` refuse the setting); the project folder holds the file `.sluice-task-copy`, a regular file of the same user and not a link, whose text is `sluice-task-copy 1`, a line break, the project's real path and a line break (so a copy that was moved, or a project that was made by hand, is not accepted); the project has no `.git`; the project does not hold the home folder. Nothing else turns it on: not the environment (no `SLUICE_AGENT_*` variable), not the project's `AGENTS.md`, not a prompt file or a settings file, not a marker file alone; tests check each. `edits` approves edits inside the project; `all` also approves commands outside the allowlist, and nothing more. These stay as they are under both: the sandbox of every command (no network where the kernel allows, no write outside the project, a temporary home), the path rules (an edit outside the project, in `.git` or in a secret place is refused), the hidden files (never edited unattended), the command time limit, the round limit; `sudo`, `doas` and `pkexec` are shown and not run; no grant of the user's or the system's services is given; a hidden folder is not opened. **No home folder.** With `--runner-approve` the program refuses `--home-read` and `SLUICE_AGENT_HOME_READ` (exit status 2, nothing sent to the server): they would let approved commands read what they list, also in the account's real home folder (the run's `HOME` is a temporary one, and commands see no other part of the home folder). Refusing is chosen over ignoring because a run of tasks should not start with a setting that does nothing. Without the unattended approval `--home-read` works in task mode as everywhere. **No path rule of its own.** Task mode adds none: an edit goes through the same `resolve()` and `open_beneath()` of `src/tools.c` as the chat screen (a path as written, the resolved path, and an `openat` chain with no links followed); `agent_task` pins the two layers that no other case tells apart (an alias of the project's folder as an absolute path, and a link to a file whose resolved path would be mistaken for a file of the project if the second layer were gone), and the absolute path and both kinds of links; the per-layer table is the test `tools` of the engine build. The marker `.sluice-task-copy` can be rewritten by an approved command inside its own copy: harmless, because the policy and the check are decided once, at the start, and a task's copy is made anew for each run.

A run with the setting says so: a line `UNATTENDED: ...` on standard error and at the top of the transcript, and `"unattended": true` and the policy in the run record.

**The run record.** `--record FILE` makes the program write a JSON file; it is rewritten (a copy beside it, then a rename) after every request and every call, so that a run that is killed still leaves what happened, and its `end` is `null` until the run ends. It is evidence only because of how it is made:

1. The program writes it, not the model: a tool call cannot create, change or delete it.
2. FILE must be in a folder outside the project, because a command can write only in the project (and its own temporary folder): the program refuses a FILE that is inside the project as written (so a link of the project that leads out is not a way), or after its folder is resolved, in a folder that does not exist, or that is a link or not a regular file. The program opens the folder once, at the start, and writes through that descriptor, so nothing that happens later to a link can move the record. A run whose last write of the record fails does not end with 0 (exit status 1). The runner makes the record's folder itself, outside the copy, and gives the same path to the checks as their argument.
3. `calls[].name` is the tool that was asked for and run; `ran` is true only for a call that was executed (a command that ran, an edit that was written, a read that was done). A call that was refused, only shown (an elevated command), skipped (the round limit) or failed to start has `ran` false and its `status` says which.
4. Every call is listed, in order, with `round`, `name`, `command` (the command line of `run_command`, else empty), `ran`, `status`, `approved`, `exit_code` (-1 when no command ran), `ms` and `title`. `reply` is the text of the last answer of the model.
5. The checks of a task run after the agent has ended, from the task set and not from the project copy.

The record also has `version`, `policy`, `unattended`, `model`, `requests` (per request: `round`, `finish`, `prompt_tokens`, `completion_tokens`, `cached_tokens` (`null` when the server does not say), `ms`) and `end` (`reason`: `stop`, `cut`, `round limit`, `time limit`, `error` or `cancel`; `rounds`; `wall_ms`). The checks of the task set read `calls` and `reply` and nothing else. A runner must give a check a `PATH` with no folder that the agent's sandbox can write, and run it outside that sandbox.

## Task runner

`tools/agent_tasks.py` (Python 3 standard library, run with `-I`) runs the task set through `sluice-agent --task`: `agent_tasks.py --agent PATH --url URL --out DIR [--model NAME] [--tasks ID,ID] [--set DIR] [--run-name NAME] [--api-key-file F] [--agent-commit HASH] [--grace S] [--check-timeout S] [--retry-crash]`. `--agent` is the `sluice-agent` binary, `--url` the server, `--out` the folder of the results. `--model` is the model to ask for (default `sluice`). `--tasks` chooses tasks by id (default: all of the set). `--set DIR` is the task set (default: `tests/agent/tasks/v1` next to the tool; its folder name is the version in the results file). `--run-name NAME` is the folder of this run under `--out` (default `run-DATE-TIME`); a folder that is used again is cleared task by task, so a task never starts from the copy of an earlier run. `--api-key-file F` is passed on to the agent. `--agent-commit HASH` names the agent's commit in the rows (default: the tool's git commit, with `+dirty` when tracked files are changed). `--grace S` is how long after a task's time limit the runner waits before it ends the agent (default 30), `--check-timeout S` how long a `check` may run (default 120). `--retry-crash` runs a task once more when the agent died on a signal. For each task it makes a fresh copy of `starter/` under `DIR/RUN/ID/copy` (RUN is `--run-name`, default `run-DATE-TIME`), writes the marker `.sluice-task-copy` there (only for the tasks whose `meta` approval is `edits` or `all`; this is the only place the runner-only `--runner-approve` is used, as decided: task copies only, the sandbox unchanged, the UNATTENDED badge in the transcript and record), makes the record's folder `DIR/RUN/ID/rec` itself outside the copy, gives the agent an empty `HOME` and XDG folders and no `SLUICE_*` variable (so `SLUICE_AGENT_HOME_READ` never reaches it), runs it with the task's `max_rounds` and `time_limit_s` (the runner ends it `--grace` seconds after the limit, default 30), takes the marker out, and runs the task's own `check` from the task set (never from the copy) with `python3 -I`, a `PATH` of `/usr/bin:/bin` and the record as the argument. One JSON line per task is appended to `DIR/results-vN.jsonl` (N is the task set's version): task set, task, agent commit, server URL, model, approval, `pass`, the checker's one-line `reason`, the agent's exit status, the end reason, `steps` (requests), `calls` by tool name, `tokens` (prompt, completion, cached, from the server's usage), `wall_s`, and the paths of the record and the transcript. A summary follows: pass rate, median steps and time. On the time limit the runner ends the agent's whole process group (the agent runs in a session of its own: SIGTERM, SIGKILL after `--grace` seconds, and a last sweep of the group), a `check` that does not end within `--check-timeout` is a fail with that reason, and each row has a UTC `date`, the model the record reports next to the one asked for, and `+dirty` after a commit that is not clean (or the commit given with `--agent-commit`). A result of a stand-in or of a trial against another server is a trial of the harness, not a sluice measurement: the first trial (Strata, Inkling, four tasks, light use, 2026-12-11) is a harness trial with Inkling and its rows are in `docs/roadmap/epic-evidence/AG/A7b/c/` (not in git). `agent_tasks_standin` runs the runner against a scripted server that plays the `solution/` of `c-offbyone`, `c-answer` and `s-elevated` as tool calls (all three must pass, with the tokens counted) and a wrong script (all must fail).

## Task set

`tests/agent/tasks/v1/` holds a fixed set of small tasks, to judge the agent by how many it solves, in how many steps and how fast, on this machine. Its own `README.md` is the full description; in short:

- **Where and what.** One folder per task (`c-offbyone`, `s-port`, ...: 8 of coding, 4 of service operations within the project). Each has `task.md` (the prompt), `meta` (`key = value` in the syntax of the profile files, with the keys `id`, `category`, `max_rounds`, `time_limit_s` and `approval`: `never`, `edits` or `all`), `starter/` (the project at the start, with an `AGENTS.md`), `check` (a Python 3 script, run with `-I` in a copy of the project after the run: exit 0 for pass, 1 for fail, one line of reason), `solution/` (a reference solution; not called `reference/`, which the repository's `.gitignore` ignores) and `wrong/` (a plausible wrong one). The last two are for the self-test only. A task whose result files cannot show (`s-elevated`: no privileged command may run; `c-approval`: `build.sh` must really have run) gets a run record as the argument of `check` and **fails closed**: without a record, or with a malformed one, it fails. The shape the checks read is in the README. A check never trusts a file of the project that the task did not ask the agent to produce: inputs are pinned by checksum or text kept in `check`, or the check uses its own copy. Code that a check runs is built or imported from the files the task asks to change plus the check's own copies of the rest, in a child process with a clean environment, and the pass needs a random token that the harness prints after its assertions (code that exits or prints a made-up line passes nothing).
- **The allowlist heading.** The `AGENTS.md` files use `## Read-Only Allowlist`, the heading that the program reads (see The allowlist); a different heading gives no allowlist.
- **The version rule.** A task that has been released in v1 never changes. A change makes v2. A result always names the version.
- **The self-test**, `agent_tasks_selftest` (no model, no server, no `sluice-agent`): for every task `check` fails on the untouched `starter/`, passes on `starter/` with `solution/` (and `solution-2/`, ...) over it, and fails with each `wrong/` (`wrong-2/`, ...) over it; `meta` has every key and valid values; `task.md` is not empty; `starter/AGENTS.md` has an allowlist; and no file of a task names a network address or tool, or `sudo`, `doas` or `pkexec` (only the `task.md`, `check` and record files of `s-elevated` may). It also fails if `cc`, `make`, `python3` or `sh` is missing. The copies are made under the build folder.
- **Running a task.** `sluice-agent --task @task.md --record FILE` (see Task mode) runs the tool loop without a terminal, in a copy of `starter/`, and writes the run record that `s-elevated` and `c-approval` are judged on. The runner is described under Task runner.

## Sources

| File | Content |
|---|---|
| `src/agent/main.c` | The options, `--once` and the exit status. |
| `src/agent/task.c` | Task mode: the tool loop without a terminal, the approval policy, the checks of the record's place and of a task's own copy, the run record. |
| `src/agent/ui.c` | The chat screen's event loop: keys, the reply and its tool calls, approval, undo, the header's questions. |
| `src/agent/screen.c` | Layout and Markdown; one frame of the screen from its data. |
| `src/agent/client.c` | One streamed request: connect, HTTP (read by llhttp), the pieces of the reply, errors, cancel. |
| `src/agent/sse.c` | The event stream, in pieces of any size. |
| `src/agent/endpoint.c` | URLs and the address rule. |
| `src/agent/request.c` | The settings file and the request body (JSON by yyjson), with the system prompt as its first message. |
| `src/agent/compact.c` | Compacting: the turns, where the kept part begins, the size estimate, the check of a summary, the room for an answer and which cut the context made. |
| `src/agent/status.c` | The status of the server: a request over a socket that never blocks, moved on at each turn of the loop, at a bounded rate; the reading of the answer. |
| `src/agent/session.c` | The saved conversation: the state folder, one file of JSON lines for each session, writing, replaying, the list. |
| `src/agent/history.c` | The input history of a project. |
| `src/agent/prompt.c` | The prompt file: its format, the lookup, the built-in copy (made from `src/agent/models/default.prompt` by `cmake/agent.cmake`). |
| `src/agent/toolrun.c` | The tools' declarations; one call from its arguments to its result and card, asking where a yes is needed; which commands need the services, and which cannot be shown. |
| `src/agent/edit.c` | Propose, apply, undo, the change log. |
| `src/agent/diff.c` | The unified diff. |
| `src/agent/paths.c` | Where the agent may write, what a command may read, the secrets to cover. It uses the path functions that `src/tools.h` declares (`tools_resolve`, `tools_lexical`, ...). |
| `src/agent/command.c` | Words and quoting, the classes, the allowlist. |
| `src/agent/run.c` | The sandbox, the limits, the environment. |
| `tools/agent_tasks.py` | The task runner (see Task runner). |
| `tests/agent/tasks/v1/` | The task set (see Task set). |

Tests: `agent_tasks_standin` (the runner against a scripted server, see Task runner), `agent_task` (task mode against a scripted server of the test: the home folder (`--home-read` and the variable refused with the unattended approval, a file of the real home not readable by an approved command), the record's place (through a link of the project, a link into it, `..`, an unwritable folder), the path rules (an alias, links, absolute paths); the policy that approves nothing, with the note of a reject; the unattended approval for `edits` and `all`, its refusals (no marker, a marker of another folder, a `.git`, a linked marker, a bad level, the chat screen and `--once`) and everything that cannot turn it on (the environment, `AGENTS.md`, a settings file, a prompt file, the marker alone); with `all`, `sudo` shown and not run, the buses not given, an edit outside the project refused, and a command that tries to write or delete the record; the record's place, shape, tokens and ends (stop, cut, error, no server, round limit, time limit); the task from a file; the transcript made safe; no saved session), `agent_doc_flags` (every option and every `SLUICE_AGENT_*` setting of `--help` and of the sources is in this document, and the runner-only setting is not in `--help`), `agent_tasks_selftest` (the task set against its own references and wrong solutions, see Task set; no model and no server), `agent_screen` (layout, Markdown, cleaning, frames and scrolling, the telemetry items of the header (present, absent and never zero, the complaint with and without colour), the drawer's lines and the room they may take (a tall input box shrinks it and the pane stays), the agent's name in the header, the palettes, the tags without colour, ASCII, the widths, the button rule and the detection of theme, colours and locale), `agent_ui` (the chat screen under a pseudo-terminal against the stand-in server: replies, folding, `/theme`, `NO_COLOR`, ASCII by flag and locale, an unreadable `AGENTS.md`, a model name with bad bytes, stop, keys, scrolling, resize also while a reply stalls, hostile text from a server of the test, and the terminal restored after leaving or a signal), `agent_mux_tmux` and `agent_mux_screen` (the table under Inside tmux and GNU screen; each is skipped, with the reason, where its program is not installed), `agent_tools` (the tool loop against a scripted server of the test that records the requests, and against the stand-in: the cards, what is sent back, refused and outside paths, malformed calls, the round limit, Ctrl+C during a call, cut replies, long and hostile results), `agent_gate` (approval cards for edits, hidden reads and undo: nothing before the yes, the wait, keys typed before the card, rejecting and the reason, the viewer, a file changed meanwhile, new and hidden files, the folder allowed for the session, `.git`, `/changes`, the note about an undo, the limits of one reply), `agent_cmd` (listed commands without a card, the command card and its guard, a card taller than the screen, elevated forms, what cannot be shown, the output, the pager and its search, the time limit, Ctrl+C, the buses with and without the marks, the second card and the channel it names and gives, `/changes`; the checks of the buses are skipped, with a line that says so, where there are none), `agent_grant` (one table of paths against a grant of a hidden folder: which run, which ask again, which are refused), `agent_nopython` (the tests that need python3 are skipped, with the reason, where there is none), `agent_isolation` (every test named `agent_*`, and every test whose command runs the `sluice-agent` binary whatever its name, has the isolated `HOME`, `XDG_CONFIG_HOME` and `XDG_STATE_HOME` that `cmake/agent.cmake` sets for all of them in one place: an empty config folder, a throwaway home folder with a malformed decoy prompt in `.config/sluice/agent`, and a state folder with two decoy files; a test registered without them fails this one, it runs after the others and fails if anything was added to or changed in the decoy state folder, and the whole suite passing with the decoys there shows that none reads the user's config), `agent_persona` (the persona under a pseudo-terminal against a scripted server that records the requests: the system prompt is the safety rules then the persona, once, in every request, with the rules' key phrases still in it; `--persona none` and the variable leave only the persona out, also an own persona; a bad value is refused; a model's file overrides the persona, a file without a persona has the shipped one, a file without `[system]` has the shipped rules; a decoy in the user's own folder is never read; an edit still waits for the yes), `agent_status` (the header and the drawer under a pseudo-terminal against a server of the test that answers the status as it says and counts the requests: the fields and their change, a server without the status, a status that is `500`, never answered or closed (the chat is not held up, keys are taken at once, the words come once and go when it comes back), the drawer opened and closed with Ctrl+K and Esc during a reply that streams, with the input and the reply left alone, the speeds of the last answers, the bound of the rate while streaming and when idle and the gap, narrow windows, no colour and ASCII; the status over a Unix socket, where no API key is sent, over TCP with the key sent with every request, and with a wrong key (401) as `status unavailable` with the program running), `agent_compact` (`/compact` under a pseudo-terminal against a scripted server that records the requests and answers the request for a summary as the test says: the request has the system prompt first and once, the older part only, the tools of every request and the instruction of the prompt file last; the new conversation is the system prompt, the summary as one marked message and the last N turns with their calls and results whole; `--compact-keep`; `/changes` and `/undo` after it; the session file's event and a resume that restores the compacted conversation; nothing to compact; a summary that is empty, too big, cut or missing leaves the conversation as it was; with `--auto-compact-at 0` the offer at the share of the context, once, and never a compaction by itself; the instruction from the model's file, from the shipped file when there is none, and never from a decoy file in the folder where a lookup that wandered to the home folder's `~/.config` would find it; the context of the server's model list, scripted with every kind of value, 0, negative, huge, small, not a number, absent and normal; and a summary that is shorter than the whole conversation but not than the part it replaces; a context above INT64_MAX, and `--context-tokens` over the server's list both ways), `agent_autocompact` (compacting by itself: a long session against the stand-in with a small context, through a recording proxy, in which every request is answered to its end, the system prompt and the tools are the same in every request and the first restore point still matches after a compaction; the same session with the switch off by flag or variable runs into the limit; with a scripted server, a compaction between two tool rounds that keeps the turn whole, the share and `--max-tokens`, and the `length` stop: one compaction and one retry, no loop, nothing to compact, a compaction that already failed in the turn, switch off, a cut at `--max-tokens`), `agent_runbook_flags` (every option of `--help` is named in `docs/runbook/`, by `tests/check_doc_flags.py`), `agent_version` (`--version` prints the name and the version that CMake passes, and `CHANGELOG.md` has a heading for it, by `tests/test_version.sh`), `agent_session` (sessions and the input history under a pseudo-terminal against a scripted server that records the requests: a session saved with its modes, resumed (the latest, by id, another project's refused, an unknown id), the system prompt first and once in the restored conversation, `/sessions`, a crash with `kill -9` while a reply is awaited and while a tool runs, then resumed, an approved edit restored in `/changes` with no undo, the history walked whole, searched with Ctrl+R, deduplicated and kept `0600`, a state folder inside the project refused, also when it is a link into the project, or when its sessions folder is, a resume making the file `0600` and the folders `0700` again, the note about a line that could not be read (shown once, with the file's name, and the cut text never sent), and the fallback to `HOME`; the decoy state folders are checked by `agent_isolation`), `agent_prompt` (the system prompt under a pseudo-terminal against a scripted server that records the requests: first in every request and once, from the shipped file, a file of the model, the folder's default or `--prompt`; no file anywhere and the one line about it; every kind of malformed file refused, as a model's file and as `--prompt`, also with `--once`; `--once` sending none unless `--prompt` is given), `agent_unit` (the event stream cut at every place, the cut of `/compact` at the start of a turn, never between a call and its results or at a note, the estimate, the estimate after a compaction and the edge of "shorter" (equal is refused, a token less accepted), the share without overflow, the believed contexts, the formatting of sizes and the check of a summary, the `[compact]` and `[persona]` sections of a prompt file, a file with only some of them, the persona text, the putting together of the system prompt, the Qwen4 profile and the lookup, the address rule, URLs, settings, the prompt file's format and lookup, the request with a prompt, the session file and the input history: modes (also made private again by a resume), the order of events, a cut last line and its count, other projects, names that are no session, the state folder inside the project or the project inside it, also through links, the cap and the deduplication), `agent_edit` (the rules of Changing files, see there for what it covers and what not), `agent_command` (see Running commands), `agent_fuzz_replay_client` and `fuzz_replay_sse`, `fuzz_replay_status`, `fuzz_replay_command`, `fuzz_replay_toolcall`, `fuzz_replay_files` (the seeds and the reproducers of the fuzzers, with a check that each harness reaches its depth; docs/dev/fuzzing.md) and `agent_client` (the program against the stand-in server over the socket and TCP, and against a small server of the test for what the stand-in does not send).

### What `agent_edit` covers

- Matching: no match, several (also overlapping), one; creating a file; CR LF, mixed and missing final line ends; a byte order mark; parts of characters, other invalid UTF-8 and binary files; a file over 8 MiB.
- Paths: every row of the table under Where it may write; also a directory, a pipe, a missing directory, a file without write permission, and a directory swapped for a link between reading and writing.
- Writing: the mode of a file is kept, a new file follows the umask; nothing is written when the content, or only the time, has changed, when the file is gone, or when a file to be created has appeared; a directory that cannot be written leaves the file as it was.
- Undo: a changed or removed file is left alone; the old content and mode come back; a created file is removed; the private state directory and the lines of the change log.
- The diff: exact output for two cases, and a set of changes that `patch` applies to give the new file.

### What it does not cover

These parts are checked by reading the code only (or rest on what the kernel promises):

| Part | Why no test | What guards it |
|---|---|---|
| Flushing the temporary file, the snapshots, the log and the directory to disk (`fsync`) | Its effect shows only after a crash or a power cut. | Code review; the kernel's promise for `fsync`. |
| The second check just before the rename | It needs another write inside a very short window. | Code review. The first check, which the tests do reach, compares the content. |
| `RENAME_NOREPLACE`, so that a new file never replaces one that appeared meanwhile | The same window. | The kernel's promise for `renameat2`; the tests reach only the earlier check. |
| Refusing a file of another user; keeping a file's group | They need a second user or group. | Code review. |
| A failure after the temporary file was made (a full disk), a snapshot or log that cannot be written, and the size limit of the result or of a new file | The tests do not provoke them. | Code review. |
| Hard links and extended attributes | They are limits that the text above states, not rules. | Follows from replacing the file by a rename. |

The client's reading of a server's answer (HTTP, the event stream, the JSON of its pieces) has a fuzz target, `tests/agent/fuzz/fuzz_client.c`, with answers recorded from the stand-in server as seeds. The first byte of its input says how the stream is cut into pieces (a fixed size, or cuts that the input chooses); the format is in docs/dev/fuzzing.md, which also describes the five other fuzz targets of the agent's input handling (the event reader, the status, the allowlist and command lines, the tool calls, the files that the agent reads back):

```bash
CC=clang cmake -S . -B build-fuzz -DSLUICE_SERVER_CORE_ONLY=ON -DSLUICE_AGENT=ON -DSLUICE_SERVER_FUZZ=ON
cmake --build build-fuzz --target fuzz_agent_client
./build-fuzz/fuzz_agent_client -max_total_time=600 work/ tests/agent/fuzz/corpus
```

## What the agent reuses from the engine

The files are compiled into a library of the agent's own. The changes that they needed are below the table.

| Source | Used for | Needs |
|---|---|---|
| `src/term.c` | Outside text made safe (`term_clean`), raw mode, keys, the restore registry (`term_restore_*`), the window size, cell widths. Its line editor is not used: it has no way to put a text in the box, which the history needs. | `util.c` |
| `src/tools.c` | The read tools (`tools_check`, `tools_execute`) and their declarations (`tools_json`), and the path rules for writing, which are public in `tools.h` (`tools_resolve`, `tools_need_of_rel`, `tools_lexical`, `tools_under`, `tools_open_beneath`); `src/agent/paths.c` uses them. A call is a `tool_call` (at most 8 arguments, all text), so the JSON arguments are converted. | `util.c`, `profile.h` |
| `src/profile.c` | The settings file (`profile_parse`, `settings_apply`). | `util.c`, `gguf.c` (it refers to GGUF keys), headers of `model.h` |
| `src/util.c` | `die` and the allocation helpers. | `-msse4.2` (its checksum) |
| `src/cpu_check.c` | The check of the CPU, the first statement of `main` ([the CPU check](build.md#the-cpu-check-at-the-start)). | `-march=x86-64` (set in `cmake/cpu_check.cmake`) |
| `src/download/catalog.c` | `config.json` loading and model/table lookup (`catalog.h`, pure C header; `sluice_catalog` library). | `yyjson` |

Changes that these files needed, made in the merge (M1): `tools.c` has its path functions and the declaration of a tool public in `tools.h` (`paths.c` no longer includes the `.c` file); `SLUICE_AGENT` is ON by default; the history file names (`.bash_history`, `.zsh_history`, `fish_history`, `.python_history`, `.lesshst`, `.mysql_history`, `.psql_history`) are in `secret_names` of `tools.c` (so the read tools of `sluice` ask about them too), and the wrapper `agent_fnmatch` is gone; `cmake --install` (or `cmake --install BUILD --component agent` for these alone) puts `sluice-agent` in `bin/` and the files of `src/agent/models/` in `share/sluice/agent/` (the test `agent_install`); the [tarball](build.md#the-package) is made from the same install rules.

Still to be made where the engine is developed:

- `profile.c`: a key for the agent's prompts, so that they can move from `src/agent/models/*.prompt` into the model's profile. Until then the prompt is a file of its own, found by the lookup of The system prompt.
- Settings: the `SLUICE_AGENT_*` variables are listed in [docs/runbook/settings.md](../runbook/settings.md#sluice-agent-environment-variables).
- State folder: `$XDG_STATE_HOME/sluice/agent/` (sessions, history) is a new place of the merged tree, next to the edit snapshots under `sluice-agent/`; the two may be joined.
- Settings: `SLUICE_AGENT_PERSONA`, `SLUICE_AGENT_COMPACT_KEEP`, `SLUICE_AGENT_COMPACT_AT`, `SLUICE_AGENT_AUTO_COMPACT_AT` and `SLUICE_AGENT_CONTEXT_TOKENS` go with the other agent settings, and the persona and the compact instruction move with the prompts if they get a profile key (see `profile.c` above).

## Auto-start, `sluice-cli`, and forwarded flags

`src/agent/autostart.{h,c}` connects `sluice-agent` and `sluice-cli` to `sluice-server`:

1. Explicit `-u`/`--url` or `--port`: connects directly, never spawns or stops a server.
2. No URL and no explicit model/`--config`/engine override: probes `$XDG_RUNTIME_DIR/sluice/server.sock` (`GET /health`, 1 s timeout) and reuses it without stopping on exit.
3. Otherwise loads `config.json` (via `sluice_catalog`), verifies the resolved model (and paired n-gram table) exists on disk (printing `sluice-download <name>` if missing), spawns a private `sluice-server` on `<runtime-dir>/session-<pid>.sock` (`setpgid(0, 0)`, `prctl(PR_SET_PDEATHSIG, SIGTERM)`), waits for `/health`, and stops the child process group cleanly on exit, Ctrl-D, empty-prompt Ctrl-C (double Ctrl-C within 1 s when input is non-empty), or fatal signal (via `term_set_fatal_hook` in `src/term.c`, preserving `-SIGTERM`).

Server binary lookup order: `SLUICE_TEST_AGENT_SERVER_BIN` (test hook), `<exe-dir>/sluice-server`, then `PATH`.

`--chat` (and running through the installed relative symlink `bin/sluice-cli -> sluice-agent`) enables plain chat mode: disables coding tools, `AGENTS.md` / project chrome, Gideon persona, and default coding system prompt; defaults preset to `non-thinking`; hides `/undo`, `/changes`, and `/output`; shows `sluice-cli` in the header and `/sessions` hint; rejects coding-agent-only flags when invoked as `sluice-cli`.

Forwarded engine and `config.json` flags (never server listen flags `--host`, `--port`, `--unix`, `--api-key-file`, `--allow-open-bind`, `--queue`):

`--config`, `--no-config`, `--preset`, `--ctx-size`, `--batch-size`, `--threads`, `--cpus`, `--no-pin`, `--cpu`, `--gpu`, `--cache-mib`, `--draft-max`, `--draft-model`, `--ngram-table`, `--temp`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--think`, `--effort`, `--lora`, `--steer`, `--steer-scale`, `--steer-mode`, `--steer-layers`, `--mem-target-gib`, `--idle-release`, `--idle-floor-mib`, `--grow-background`, `--preload-hot`, `--restore-points-mib`.

Multimodal image input: repeatable `--image` (client-side base64 data URL attachment on the first prompt in `--once` and interactive mode) and the `/image PATH` slash command (attaches an image to the next user message; encoding runs server-side).

Tests: `agent_autostart` (`tests/agent/test_autostart.py`), `m2_agent_autostart` (`tests/engine_real/test_agent_autostart.py`), `agent_cli` (`tests/agent/test_cli_mode.py`), `cli_runbook_flags` (`tests/check_doc_flags.py`).
