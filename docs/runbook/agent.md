# Runbook: the agent

`sluice-agent` is a coding agent on the terminal. It holds no model: it talks to a running [`sluice-server`](server.md). The model can read and search your project, change files and run commands in a sandbox; every change, and every command that is not on your list, waits for your yes. It is new: apart from small test models and a stand-in engine, it has had only short runs with a real model on the GPU (antirez's Qwen4 file: first a task with a command and a chat session, later one question and one task that only reads). At the 2,051-token limit that Qwen4 on the GPU had then (it has none by default since the long-prompt step), compacting the conversation failed in the first of them ([Long answers on the GPU](server.md#long-answers-on-the-gpu)). The details are on [the agent's page](../dev/agent.md).

## Start it

1. Build it with the rest (`cmake --build build`; `-DSLUICE_AGENT=OFF` leaves it out). The program is `build/sluice-agent`. The commands that it runs need [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`).
2. Start the server ([The server](server.md#start-it)), for example on a Unix socket, which the agent uses without any option. The folder must be yours with mode 0700:

       mkdir -p -m 700 "$XDG_RUNTIME_DIR/sluice"
       build/sluice-server --model /path/to/model.gguf --unix "$XDG_RUNTIME_DIR/sluice/server.sock"

3. In another terminal, start the agent in your project:

       build/sluice-agent --project /path/to/project

For a server that listens on TCP (its default is `127.0.0.1` port 8080), give the address: `build/sluice-agent --url http://127.0.0.1:8080`. Leave with `/quit` or Ctrl+D on an empty box.

One question without the screen, the reply on the standard output: `build/sluice-agent --once "Say hello."`. It offers no tools.

## The options

`sluice-agent --help` prints this list. An option wins over its environment variable ([Settings](settings.md#sluice-agent-environment-variables)).

| Option | What it does |
|---|---|
| `--project DIR` | The project folder (default: the current one). |
| `--url URL` | `unix:/path` or `http://HOST[:PORT]` (default: the socket `$XDG_RUNTIME_DIR/sluice/server.sock`). |
| `--allow-remote` | Permit an address outside this machine and the local network. The connection is not encrypted. |
| `--api-key-file FILE` | The server's API key, from the first line of FILE (TCP only). |
| `--model NAME` | The model to ask for (default `sluice`). |
| `--once PROMPT` | Send one prompt, print the reply, end. |
| `--task TEXT` or `--task @FILE` | Do a task without a terminal: the tool loop, a plain transcript on the standard output. Nothing that needs approval is approved, so edits and commands outside the allowlist are refused ([task mode](../dev/agent.md#task-mode)). Exit status 5: the limit of tool rounds; 6: the time limit. |
| `--record FILE` | With `--task`: write the run record (JSON) to FILE, a place outside the project. |
| `--task-time-limit S` | With `--task`: end the run after S seconds. |
| `--resume [ID]` | Go on with the latest saved session of this project, or with the session ID. |
| `--persona NAME` | `gideon` (the default) or `none`, see [Without the persona](#without-the-persona). |
| `--prompt FILE` | The system prompt, from this file. |
| `--settings FILE` | Sampling settings for the model, in the format of a profile. |
| `--max-tokens N` | The longest reply. |
| `--context-tokens N` | The context in tokens, when the server does not say it or you know better. |
| `--compact-keep N` | The turns that a compaction keeps as they are (default 2). |
| `--auto-compact-at PERCENT` | Compact by itself at this share of the context (default 80; 0: never). |
| `--compact-at PERCENT` | Offer `/compact` at this share (default 75; 0: never). Only with `--auto-compact-at 0`. |
| `--tool-rounds N` | The most rounds of tool calls in one turn (default 20). |
| `--command-timeout S` | The time limit of a command (default 120 seconds). |
| `--home-read PATH` | Let commands read this part of your home folder (repeatable). |
| `--approval-delay MS` | How long a new approval card ignores the keys (default 600). |
| `--timeout SECONDS` | Give up after this long without a byte from the server (default 600). |
| `--theme NAME` | `dark`, `light` or `auto`. |
| `--ascii` | ASCII characters only. |
| `--no-mouse` | Do not take the mouse, so that the terminal selects text as usual. |
| `--version` | Print the name and the version of the program and exit. |

## Approvals

An edit, a read of a hidden file, a command that is not on your list and `/undo` show a card. Only letters answer it: `A` approve once, `R` reject, `N` reject with a reason for the model, `d` see the whole change, `F` (hidden folder) allow that folder for this run. Ctrl+C stops the turn. Commands that need root are never run; the agent shows them for you to copy. A project can list commands that run without asking in the section `Read-Only Allowlist` of its `AGENTS.md` ([the allowlist](../dev/agent.md#the-allowlist)). `/changes` lists what was changed, `/undo` takes the last change back. The whole of it: [Approval](../dev/agent.md#approval).

## Long conversations

A conversation fills the model's context. The agent takes the context from the server (the server's `-c`; 2,051 tokens only for Qwen4 on the GPU with `SLUICE_GPU_SPARSE=0`, see [long answers on the GPU](server.md#long-answers-on-the-gpu)).

- **By itself** (on by default): before a request that would reach 80 % of the context, counted with room for the answer, the older turns are replaced by a summary that the model writes. A line says `Conversation compacted: N -> M tokens`.
- **By hand:** type `/compact`.
- **Settings:** `--auto-compact-at PERCENT` or `SLUICE_AGENT_AUTO_COMPACT_AT` (0 turns it off), `--compact-keep N` or `SLUICE_AGENT_COMPACT_KEEP`.
- **If the server cuts an answer at the context limit,** the agent compacts and asks once more. If that cannot help, a line says that nothing is asked again and what you can do: `/compact`, a new session, `--persona none`, or a server with a larger context.
- **If the server refuses the conversation as too long,** the agent shows the server's reason once with the same list of what you can do, and does not try to compact again. A later message that is refused gives one line, `Still too long for the server, so the message was not answered.`
- With a context of 2,051 tokens the system prompt and the tools take about half of it, so long work does not fit there. Qwen4 on the GPU has no such limit by default any more (`-c 8192` or more); only `SLUICE_GPU_SPARSE=0` brings it back.

More: [Compacting](../dev/agent.md#compacting).

## Without the persona

The agent has a default persona, Gideon. `--persona none`, or `SLUICE_AGENT_PERSONA=none`, leaves it out: a plain assistant with the header `Agent`. The safety rules, the four tools and the approvals are the same. It also makes the system prompt shorter.

## Where things are written

The agent writes no log file. Its messages are on the screen; what it writes to the error output while the screen is up is shown after you leave. The server's log is the server's error output (`2> server.log` keeps it).

| What | Where |
|---|---|
| Saved sessions (messages, approvals, changes, commands, compactions) | `$XDG_STATE_HOME/sluice/agent/sessions/`, else `~/.local/state/sluice/agent/sessions/` |
| Your earlier inputs | `$XDG_STATE_HOME/sluice/agent/history/` |
| The old and new content of changed files, for `/undo` | `$XDG_STATE_HOME/sluice-agent/` |

The session files hold what the model read and what commands printed. Remove them when you no longer want them.
