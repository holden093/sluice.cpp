# Runbook: the agent and `sluice-cli`

`sluice-agent` is a terminal coding agent that talks to [`sluice-server`](server.md) (or another OpenAI-compatible server). It reads and searches your project, edits files, and runs commands inside a `bwrap` sandbox. Every edit and every command outside your allowlist waits for your approval. For internals, see [Agent developer notes](../dev/agent.md). For every flag and alias, see [All command-line options](options.md#sluice-agent).

`sluice-cli` (a symlink to `sluice-agent`, equivalent to `sluice-agent --chat`) is the plain chat client: same screen, Markdown rendering, and server auto-start, with no coding tools, no persona, no default system prompt, and the `non-thinking` preset by default. See [All command-line options](options.md#sluice-cli).

## Quick start

```sh
build/sluice-download qwen4-xe2-q4-d8
build/sluice-agent    # coding agent (auto-starts sluice-server if needed)
build/sluice-cli      # plain chat (auto-starts sluice-server if needed)
```

How `sluice-agent` and `sluice-cli` pick a server:

1. **Explicit `-u`/`--url` or `--port`:** connects directly and never spawns or stops a server.
2. **Running default socket:** if `$XDG_RUNTIME_DIR/sluice/server.sock` responds healthy to `/health` (and you did not pass explicit model, `--config`, or engine flags), connects to it and leaves it running on exit.
3. **Transparent auto-start:** otherwise loads `config.json`, validates the model file is on disk (printing `sluice-download <name>` if missing), spawns a private `sluice-server` on a session Unix socket with forwarded engine/config flags, waits for `/health`, and stops the server cleanly when you exit.

Common shortcuts:

- One prompt without the full screen (no tools): `build/sluice-cli -p "Say hello."` or `build/sluice-agent -p "Say hello."`
- Connect to a TCP server on `127.0.0.1:8080`: `build/sluice-agent -u :8080` or `build/sluice-agent --port 8080`
- Another project folder: `build/sluice-agent -C /path/to/project` (do not point `-C` / `--project` at your home folder)
- Resume the latest session: `build/sluice-agent -r` (or `build/sluice-cli -r`)
- Override model settings for the auto-started server: `build/sluice-cli qwen4-xe2-q3l-d8 --cache-mib 12288 --effort low`
- Attach an image (JPEG, PNG, WebP, GIF, BMP, or TIFF, detected by file content) to the first prompt when the server runs with `--mmproj`: `build/sluice-cli --image photo.jpg -p "Describe this image."` (repeatable; not accepted with `--task`)

Leave the chat screen with `/quit`, Ctrl-D on an empty input box, or Ctrl-C on an empty prompt. When text is typed in the input box, the first Ctrl-C clears it and shows `Press Ctrl-C again to exit`; a second Ctrl-C within 1 second exits. While a reply is streaming, Ctrl-C cancels the active reply and returns to the prompt. Commands in `sluice-agent` require [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`).

## Screen, copy, paste, and editing

- The default fixed alternate screen pins the top banner and bottom input bar (context usage, tokens until compaction, decode speed, and encode speed). Exiting restores a clean terminal.
- Pass `--main-screen` to render on the main screen with native scrollback and keep the conversation on exit.
- On the fixed screen, the mouse wheel scrolls, clicking folds or unfolds thought lines and tool cards, and dragging copies plain text via OSC 52. Hold `Shift` to select natively, or pass `--no-mouse`.
- `/copy` copies the last reply, `/copy code` copies the last fenced code block, and `/copy N` copies entry `N`.
- `/help` lists all slash commands and editing keys.
- `/image PATH` attaches an image file (up to 16 MiB) to your next message when connected to a server started with `--mmproj`. Session logs store only the image label, not raw image data.
- In agent mode, the `view_image` tool lets the model inspect images (up to 4 per call) or list images in a directory detected by magic bytes; files outside the project or in hidden folders ask for approval first (press `F` to allow that folder for the session), while secret files and `.git` are always refused.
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
