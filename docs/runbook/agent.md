# Runbook: the agent

`sluice-agent` is a terminal coding agent that connects to a running [`sluice-server`](server.md) (or another OpenAI-compatible server). It reads and searches your project, edits files, and runs commands inside a `bwrap` sandbox. Every edit and every command outside your allowlist waits for your approval. For internals, see [Agent developer notes](../dev/agent.md). For every flag and alias, see [All command-line options](options.md#sluice-agent).

## Quick start

```sh
build/sluice-download qwen4-xe2-q4-d8
build/sluice-server qwen4-xe2-q4-d8 --unix
build/sluice-agent
```

`sluice-agent` connects to `$XDG_RUNTIME_DIR/sluice/server.sock` by default. For a TCP server on `127.0.0.1:8080`, use `-u :8080` or `--port 8080`. Common shortcuts:

- One prompt without the full screen (no tools): `build/sluice-agent -p "Say hello."`
- Another project folder: `build/sluice-agent -C /path/to/project` (do not point `-C` / `--project` at your home folder)
- Resume the latest session: `build/sluice-agent -r`

Leave the chat screen with `/quit` or Ctrl-D on an empty input box. Commands require [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`).

## Screen, copy, paste, and editing

- The default fixed alternate screen pins the top banner and bottom input bar (context usage, tokens until compaction, decode speed, and encode speed). Exiting restores a clean terminal.
- Pass `--main-screen` to render on the main screen with native scrollback and keep the conversation on exit.
- On the fixed screen, the mouse wheel scrolls, clicking folds or unfolds thought lines and tool cards, and dragging copies plain text via OSC 52. Hold `Shift` to select natively, or pass `--no-mouse`.
- `/copy` copies the last reply, `/copy code` copies the last fenced code block, and `/copy N` copies entry `N`.
- `/help` lists all slash commands and editing keys.
- Type `/` at the start of input for command completion, or `@` for project file completion (`.git`, secret files, and external links are excluded).
- Bracketed paste preserves tabs and line breaks and never runs pasted commands or approvals.
- Standard editing keys work: `Ctrl+A`/`Ctrl+E`, `Ctrl`/`Alt+Left`/`Right`, `Alt+B`/`Alt+F`, `Ctrl+W`, `Alt+Backspace`, `Alt+D`, `Ctrl+U`, `Ctrl+Y`, and `Ctrl+Z`/`Ctrl+_`.

## Approvals

Edits, hidden-file reads, commands outside the allowlist, and `/undo` show an approval card. Press `A` to approve once, `R` to reject, `N` to reject with a reason, `d` to view the full change, or `F` to allow a hidden folder for the session. `Ctrl+C` stops the turn. Commands that need root never run; the agent prints them for you to copy. You can list read-only commands in the `Read-Only Allowlist` section of your project's `AGENTS.md` ([Approval](../dev/agent.md#approval)).

## Long conversations

The agent reads the context limit from the server (`-c`). Before a request reaches 80 % of the context, it compacts older turns into a summary (`--auto-compact-at PERCENT` or `SLUICE_AGENT_AUTO_COMPACT_AT`, `0` turns it off; `--compact-keep N` sets kept turns). You can also run `/compact` by hand. If the server cuts an answer at the limit, the agent compacts and retries once. See [Compacting](../dev/agent.md#compacting).

## Persona

The default persona is Gideon. Pass `--persona none` (or set `SLUICE_AGENT_PERSONA=none`) for a plain assistant with header `Agent` and a shorter system prompt. Safety rules, tools, and approvals stay unchanged.

## Where data is stored

The agent writes no log file. Error output prints after the screen exits.

| What | Where |
|---|---|
| Saved sessions | `$XDG_STATE_HOME/sluice/agent/sessions/`, else `~/.local/state/sluice/agent/sessions/` |
| Input history | `$XDG_STATE_HOME/sluice/agent/history/` |
| Undo backups | `$XDG_STATE_HOME/sluice-agent/` |
