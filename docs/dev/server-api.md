# The sluice server API

`sluice-server` implements the core contract below ([how to run it](../runbook/server.md)); items marked **proposed** are not implemented yet.

What exists: the [server core](../../src/server/README.md) and the program that joins it to [the real engine](server.md#the-real-engine). It has the transport, `POST /v1/chat/completions`, `GET /health`, `GET /v1/models`, the two status endpoints, `GET /metrics`, the queue, the API key, and the [Anthropic API](#anthropic-api): `POST /v1/messages`, token counting and the model list. It does not have `/v1/completions` or `/v1/sluice/cancel`.

## Purpose and scope

This page is the contract between two programs:

- `sluice-server` keeps one model loaded and answers requests over HTTP. HTTP is the protocol of the web.
- `sluice-agent` is a coding agent. It sends requests to the server and runs the tools that the model asks for. The server runs no tools.

`sluice-server` is a separate program. `sluice` stays as it is. The project name, the `SLUICE_*` settings and `~/.config/sluice` do not change.

The server listens on `127.0.0.1:8080` by default. You can change the host and the port with `--host` and `--port`. `127.0.0.1` is the loopback address: only programs on the same machine can reach it. Another address must be given explicitly.

### API key

An API key is a secret that a client sends with each request, as `Authorization: Bearer KEY` or as `x-api-key: KEY`. There is none by default. The server will read it from a file (`--api-key-file`), never from the command line.

With a key set, every request on TCP needs it, except `GET /health`, `HEAD /health`, and (when the embedded web console is enabled) `GET`/`HEAD` `/` and safe `/web/*` asset paths so the console shell can show its API-key prompt. A request without it, or with a wrong one, gets status 401. Every 401 answer has the header `WWW-Authenticate: Bearer`. The Unix socket does not ask for the key: file permissions already decide who can use it.

### Listening on another address

An address that is not loopback lets other machines reach the server. The server prints one warning at start. It refuses to start on such an address without an API key, unless the setting `allow_open_bind` is on. The traffic is not encrypted.

### Unix socket

The server also listens on a Unix socket: a file that programs on the same machine connect to. Its path is `$XDG_RUNTIME_DIR/sluice/server.sock`. Only your user can use it (directory mode 0700, socket mode 0600). It speaks the same HTTP.

### Host names and request targets

On TCP, the `Host` header must name `localhost`, `127.0.0.1` or `[::1]`, with the listening port or no port, or a name in the setting `allowed_hosts`. This stops web pages from reaching the server through your browser. Another name gets status 421. The Unix socket does not check the name.

The request target must be a path, such as `/health`. A full URL (`GET http://localhost/health`) gets status 400.

### Requests from web pages

A web page can send some requests to a server on your machine without asking first. Two rules on TCP stop this:

- A `POST` must have the header `Content-Type: application/json`. A `charset` can follow. Another value, or none, gets status 415. With this header, a browser first asks the server for permission (a CORS preflight). The server never gives it: it sends no `Access-Control-Allow` headers.
- If a request has an `Origin` header, it must be `http://localhost`, `http://127.0.0.1` or `http://[::1]`, with any port or none, or an `http` origin of a name in `allowed_hosts`. Anything else gets status 403. Programs that are not browsers send no `Origin`.

The Unix socket has neither rule.

## One model, one conversation

The server holds one model and one conversation slot. A slot is the memory of one conversation. The server runs one generation at a time.

A request that arrives while the server is busy waits in a queue. The queue holds 4 requests by default (`--queue N`). When the queue is full, the server answers with status 429, error type `busy`, and a `Retry-After` header (the number of seconds to wait). With `--queue 0`, every request that arrives while the server is busy gets this answer. A request is tokenized as soon as it is accepted, beside the running turn, and its turn starts when the slot is free and its tokens are here: a request that is slow to tokenize (a very long prompt) does not hold up a short one behind it, which may therefore run before it. The queue counts the requests that are still tokenized. The tokenizations of clients that have left stay bounded: the server answers 429 when more than the queue, the running request and 8 are in flight. Requests of one connection are always answered in order, whatever their sizes (the server reads the next one when the answer has been sent): only requests of different connections can overtake each other.

### Limits of a prompt

The prompt is also limited, per request, so that one huge request cannot use the memory of the machine or the time of the tokenizer (about 50 bytes of memory for every byte of prompt text while it is tokenized: 200 MB for the default 4 MiB; the HTTP body cap is 32 MiB to accommodate base64-encoded images).

| Limit | Default | Checked | Refused with |
|---|---|---|---|
| The text of the prompt (messages, thinking, tool calls, tools, prefill), `max_prompt_bytes` | 4 MiB | when the request has been read, before anything is tokenized, also for `count_tokens` | 413 `too_large` (Anthropic API: `request_too_large`) |
| The tokens of the prompt, `max_prompt_tokens` | off: the context limit of the model (on the GPU the smaller of `-c` and the GPU's reach, `context.limit`) | after the tokenization, also for `count_tokens` | with a limit given: 413 `too_large`; without: 400 `context_full` (the same error as a prompt that does not fit), before the engine starts a turn |

The defaults are made so that a normal agent session is never refused: a context of 262,144 tokens holds about 1 MiB of text, and the byte limit is four times that (the HTTP body limit is 32 MiB to accommodate base64-encoded images); the token limit that applies without a setting is the context itself, which the model cannot read beyond anyway. The sluice-server program (E7) takes the two limits as options and as the config keys `max_prompt_bytes` and `max_prompt_tokens` (0 for the default); the test program of the core takes `--max-prompt-bytes` and `--max-prompt-tokens`. The refusal leaves the slot, the queue and the running turn as they were. The `message` says the size and the limit.

### Prompt reuse

A client sends the whole conversation with every request. The engine turns the messages, the tools and the thinking level into tokens (the word pieces that the model reads) with the chat template (the model's format for a conversation). The server keeps the **slot**: the tokens that the model's state holds after the last request, that is its prompt and the tokens of its answer. A new request is compared with it **on tokens**, not on JSON, and only the tokens that the slot does not hold are computed. The answer is the same whether the prompt is reused or not. Only the time differs.

**What a hit needs.** The same *state*: the same model, template, number format of the cache and adapter set (the engine puts these into a state key), and the same thinking setting (`enable_thinking` and `reasoning_effort`). A request with another state is a miss: nothing is reused, and the whole prompt is computed. Then the request's tokens must start with the slot's tokens, as far as they are to be reused: a change in an earlier message, in a tool definition or in the white space changes the tokens from there on, and the reuse stops there. **What does not matter:** the sampling settings (`temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `seed`), `max_tokens`, `stop` and `stream`.

**What a client sees depends on what the engine can do with its state.** It always reuses what is shared, up to the last token (one token is always computed, so that there are logits for the next one):

| The engine can | A request that extends the slot | A request that differs from the slot at some token |
|---|---|---|
| only extend its state (`none`) | all of the slot is reused | the whole prompt is computed |
| cut its state back to any length (`any`) | all of the slot is reused | the state is cut back to the last token that the two share, and the rest is computed |
| go back only to saved points (`points`) | all of the slot is reused | the state goes back to the last saved point at or before the last shared token, and the rest is computed. With none, the whole prompt is computed |

A prompt that is **identical** to the one before is a request that differs at its last token: with `any`, all but the last token is reused, with `points` the last point (the start of the answer), with `none` nothing. The real Qwen engines are expected to be `points`, with a point at the start of each message: the recurrent state of a DeltaNet layer cannot be cut back to a token, only restored from a snapshot. A request that continues a conversation (the same messages, then new ones) is therefore reused whole by every engine, and one that changes an earlier message is reused up to the message before it. Where a request is cut in the middle of a message, a `points` engine goes back to the start of that message.

To get reuse, send earlier assistant messages back exactly as you received them: `content`, `reasoning_content` and `tool_calls` with the same `id` values. The engine renders the previous answer from the messages, and if its template renders it differently from the tokens that it generated (for example a template that drops the thinking of earlier turns), the prompts differ at that message and the reuse stops there. This is an open question for the Qwen templates; the stand-in's word `stub:render_differs` tests it.

**Text with and without reuse.** Reuse does not promise the text that a fresh start would give. A batched computation and a token-by-token one can differ in the last bits (from 64 tokens a batch nothing is promised for any file), so a reused conversation can continue with slightly different, equally valid text ([what was measured](sycl-kernels.md#batch-size-and-bits-measured-at-m12)).

**One slot.** Every request replaces what the slot holds, also one that was cancelled or that failed: the slot holds what the engine really computed, so a retry of a request that was cancelled in the middle of its prompt reuses the part that was done. Two clients that send different conversations in turn therefore find each other's slot: only what the conversations share is reused (the start of the template, a shared system prompt), never the rest. Use one slot for one conversation, or start several servers.

**Usage.** `prompt_tokens` is the whole prompt. `cached_tokens` is the number that the engine says it reused (`prompt_tokens_details.cached_tokens`; in the Messages API `cache_read_input_tokens`, with `input_tokens` the rest). The server takes it from the engine, never from its own plan: an engine that cannot do what the server asked starts over and reports 0. `GET /v1/messages/count_tokens` gives `prompt_tokens` for a request, and `input_tokens + cache_read_input_tokens` of the answer is the same number. `context.used` of the status is the length of the slot while the server is idle.

**The real engine's choices** (engine.h has the exact text). Its state capability is `points` on the CPU and on the GPU: it goes back only to a restore point, on either device. The key ends in `dev=cpu` or `dev=gpu`, the device that the loaded model decodes on (`dev=cpu` when the GPU was asked for and there is none). The two devices do not compute bit-equal states, so a state or a restore point made on one is never resumed on the other. Its state key holds the model file's identity (with the n-gram table), a hash of the resolved template pieces, the KV number format, the device and the adapter set: a flip of the thinking setting, the effort, the system prompt, the tools or the prefill is in the tokens, a flip of a sampling number is in neither. Its restore points are one at every turn end of the prompt and at its end (the start of the answer), within a byte budget (the config key `restore_points_mib`, default 512 MiB, 8 points of the real Qwen4 at the default context of 32768 and 7 at 1,048,576, computed, not measured; a model's point has one size, so the budget holds a whole number of points): when the budget is full it keeps the first point (the end of the system prompt and the tools, so that a new session of the same client reuses it) and drops the oldest of the others. Without the memory governor the points come out of the expert cache's configured size; with it they are part of the process memory that it keeps at its target, and under pressure it takes points back once the cache is at its smallest (the oldest after the first go first). A budget that does not hold one point means no points: every turn then runs from the start, with `cached_tokens` 0. The stand-in drops the oldest of all and counts points, not bytes; the contract allows both, because a point that is gone only makes a resume start over.

## POST /v1/chat/completions

This endpoint follows the OpenAI chat API. The server ignores request fields that it does not know. An optional field with the value `null` is the same as no field. A value of the wrong type or outside its range gets status 400.

### Request

| Field | Meaning |
|---|---|
| `messages` | Required. A list of at least one message with the role `system`, `user`, `assistant` or `tool`. `content` is a string, or a list of parts of type `text` (joined in order) and `image_url` (`{"url": "data:image/<fmt>;base64,<data>"}`, up to 16 MiB decoded; HTTP body cap 32 MiB; supported on `user` and `tool` messages). Supported formats (detected by magic bytes): `image/jpeg`, `image/png`, `image/webp`, `image/gif`, `image/bmp`, and `image/tiff` (also accepts `image/x-tiff` and `application/octet-stream` when magic bytes match). Remote `http://`/`https://` image URLs are refused with HTTP 400. An assistant message can leave out `content` if it has `tool_calls` or `reasoning_content`. An assistant message that asked for tools has `tool_calls`, each with an `id`, `type: "function"` (may be left out) and `function` with a `name` and an `arguments` string. A `tool` message holds a tool result and has a `tool_call_id`, which must be the `id` of a call in an earlier assistant message. |
| `tools` | The functions that the model can ask for, in the OpenAI form: `type: "function"` and a `function` object with a `name`, and optionally a `description` (a string) and `parameters` (a JSON Schema object). Each name can appear once. |
| `tool_choice` | `"auto"` (default): the model decides. `"none"`: no call, and the model does not see the tools. `"required"`: at least one call; it needs a non-empty `tools`. `{"type": "function", "function": {"name": "NAME"}}`: a call of that function, which must be in `tools`. See Forced calls. |
| `stream` | `true` sends the answer in pieces as it is made. Default `false`. |
| `stream_options.include_usage` | `true` adds a last chunk with the usage block and an empty `choices`. Every earlier chunk then has `"usage": null`. Without it, no chunk has `usage`. |
| `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty` | Sampling settings: how the server picks the next token. `temperature: 0` always picks the most likely one. Ranges: `temperature` 0 or more; `top_p` and `min_p` 0 to 1; `top_k` a whole number, 0 or more; `presence_penalty` -2 to 2. |
| `steer_scale` | Optional activation steering strength override for this request (`-100` to `100`). Non-zero values require the server to be started with `--steer` (otherwise HTTP 400 `invalid_request_error`). `0` disables steering for this request and is allowed without `--steer`. Included in the state key so prefix reuse never crosses different scales or vectors. |
| `seed` | A number that makes random sampling repeatable. |
| `max_tokens`, `max_completion_tokens` | The largest number of tokens in the answer, 1 or more. With both, `max_completion_tokens` counts. The server also has its own limit. |
| `stop` | A string or a list of strings. Generation stops before the first one that appears. |
| `reasoning_effort` | The thinking level. See below. |
| `enable_thinking` | `false` turns thinking off. Also read from `chat_template_kwargs`. |
| `model` | Any name is accepted. `sluice:NAME` picks the preset NAME (a named set of settings from the model profile). A `preset` field does the same and counts before `model`. A preset that does not exist, named in either way, gets status 400. See Model names. |

Values in the request override the preset. The preset overrides the server's own settings. A missing value takes the server default. The model profile is the data file that holds the model's chat format and defaults. The Qwen4 profile has `temperature` 1.0, `top_k` 20, `top_p` 0.95, `min_p` 0 and `presence_penalty` 0.

### Model names

There is one model, so a `model` name such as `gpt-4o` or `claude-...` is served by it, with the default settings, on both APIs. A name that begins with `sluice:` is different: it asks for a preset. `sluice:NAME` picks the preset NAME. If there is no such preset, the request gets status 400, and the message lists the presets (`invalid_request`, or `invalid_request_error` on the Anthropic API, also for token counting). Otherwise a mistyped name would run with other settings, and nobody would notice. An unknown `preset` field gets the same answer.

The answers of `/v1/chat/completions` name what was used, as `GET /v1/models` lists it: `sluice` or `sluice:NAME`. The answers of `/v1/messages` repeat the name that the request sent, as Anthropic's API does. There is no setting for further names (aliases) yet.

### Thinking

Many models write their reasoning before the answer. This is thinking.

`reasoning_effort` sets how much the model thinks. The levels come from the model profile. For Qwen4 they are `xhigh`, `high`, `low` and `off`, and the profile default is `high`. The value `none` means the same as `off`. An omitted field uses the server default. A model without levels accepts the field and ignores it. A value that is not a level of the profile is also ignored.

The server returns thinking text in `reasoning_content`, apart from `content`. It sends the same text in a field named `reasoning` for other clients. Read `reasoning_content`.

### Tool calls

The model writes a tool call in its own text format. The profile describes that format. The server parses it and returns OpenAI `tool_calls`. Each call has an `id`, `type: "function"`, and `function` with `name` and `arguments`. `arguments` is a string that holds a JSON object.

The model writes every argument as plain text. The real engine keeps it as a string when the tool's schema says `string`, or gives no `type`. For another `type` it takes the JSON that the text spells, if that is a value of the type, and else keeps the text as a string. The client must check the arguments before it runs anything.

### Forced calls

For `"required"` and a named function, the engine adapter must force the call. It starts the model's answer with the opening text of a tool call in the model's format, taken from the model profile, and for a named function also with its name. The model then writes the rest. The adapter for the real model does this ([the real engine](server.md#the-real-engine)), and so does the stand-in engine. A forced call is never part of the thinking: the real engine closes the thinking block before the opening text, so such an answer has no thinking even when thinking is on.

The client runs the tools. It sends the next request with the assistant message and one `tool` message for each call.

### Streamed answer

With `stream: true`, the server uses Server-Sent Events (SSE): one long HTTP answer made of lines that start with `data: `. Each line holds one chunk of JSON. The last line is `data: [DONE]`.

A chunk carries a `delta`, which is the new part only. The first delta is `{"role": "assistant", "content": ""}`. Later deltas hold `reasoning_content`, `content` or `tool_calls`. The last one before the end is empty and has the `finish_reason`.

One chunk with thinking (shown over several lines here; on the wire it is one line):

```json
{"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1796515200, "model": "sluice:planner",
 "choices": [{"index": 0, "delta": {"reasoning_content": "The user wants", "reasoning": "The user wants"}, "finish_reason": null}]}
```

One chunk with a tool call:

```json
{"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1796515200, "model": "sluice:planner",
 "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
   "function": {"name": "read_file", "arguments": "{\"path\": \"src/main.c\"}"}}]}, "finish_reason": null}]}
```

`index` numbers the calls of one answer. The first delta of a call has `id`, `type` and `name`. Later deltas of the same call can hold more `arguments` text. Join the pieces in order. The server can also send a whole call in one delta, so a client must accept both.

The stream starts when the first part of the answer exists. An error before that is a normal error answer with its status. If an error happens after the stream starts, the server sends one `data:` line with the error object and ends the stream, without `data: [DONE]`. The server also sends comment lines (they start with `:`) when a stream is silent. A client must skip them.

### The text of an answer

An answer is always valid UTF-8 (the real engine): a sequence of the model's bytes that is not UTF-8, and a NUL byte, arrive as U+FFFD. With `stop`, text that may be the start of a stop string is held back until the text after it decides, so no part of a stop string is ever sent.

### Finish reasons

| `finish_reason` | Meaning |
|---|---|
| `stop` | The model ended its turn, or a `stop` string appeared. |
| `tool_calls` | The answer holds tool calls. Run them and send the results. |
| `length` | The answer reached `max_tokens`, the context limit or the GPU's attention limit (see `sluice_finish_detail`). |
| `cancelled` | **Proposed.** The client used the cancel endpoint. |

An answer without `stream` is one `chat.completion` object with `choices[0].message` and `finish_reason`.

**`sluice_finish_detail`** (a sluice field) is present only when a `length` end came from neither `max_tokens` nor the context limit: today, Qwen4 on the GPU with `SLUICE_GPU_SPARSE=0`, at the 2,051 tokens of context that its dense attention reaches ([running](../runbook/server.md#long-answers-on-the-gpu)). It is a sentence for people; do not parse it. It is in `choices[0]` beside `finish_reason`: in the body, and in a stream in the chunk that carries the `finish_reason`. The turn is consistent: the usage counts what was generated, and the conversation holds it.

### Usage

The usage block is in the body, or in the last chunk when `include_usage` is `true`:

```json
{"prompt_tokens": 4120, "completion_tokens": 85, "total_tokens": 4205, "prompt_tokens_details": {"cached_tokens": 4000}}
```

`cached_tokens` is the part of the prompt that the engine reused (see Prompt reuse).

## Cancel

When the client closes the connection, or only its sending side, generation stops within one token and the slot becomes free. A queued request leaves the queue the same way. A prompt that is still being computed stops after the batch (group of tokens) in progress.

**Proposed:** `POST /v1/sluice/cancel` with the body `{"id": "chatcmpl-1"}` stops that request and keeps the connection open. The stream ends with `finish_reason: "cancelled"`. The answer is `{"api_version": 1, "cancelled": true}`, or `false` when no running or queued request has that `id`. A client that only closes the connection needs no endpoint.

## Anthropic API

`POST /v1/messages` follows the [Messages API](https://platform.claude.com/docs/en/api/messages/create) of Anthropic, so that a program made for it can use sluice: for Claude Code, set `ANTHROPIC_BASE_URL` to the server's address. Claude Code and Anthropic's SDKs have not been tried against it.

The server translates the request and uses the same engine, slot, queue, cancel and limits as for `/v1/chat/completions`.

The shapes below follow Anthropic's pages on [streaming](https://platform.claude.com/docs/en/build-with-claude/streaming), [errors](https://platform.claude.com/docs/en/api/errors), [versions](https://platform.claude.com/docs/en/api/versioning) and the [move to version 2026-10-21](https://platform.claude.com/docs/en/api/migration-2026-10-21), on [tool results](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) and [extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking), as read on 2026-12-08.

### Headers

- `anthropic-version` is accepted. No value changes what the server does, and a request without it is served. Each different value is written once to the server's log (not to the status endpoint).
- The API key: `x-api-key` or `Authorization: Bearer`. One right key is enough. The Unix socket needs none.
- `anthropic-beta` is accepted and not read.
- The browser rules (`Content-Type: application/json`, `Origin`) and the `Host` rule apply.

### Request

| Field | Meaning |
|---|---|
| `model` | Required, 1 to 256 bytes. The answer repeats it. Any name is served, except `sluice:NAME` of a preset that does not exist (see Model names). |
| `max_tokens` | Required (not for token counting), 1 or more. (Anthropic also allows 0, which sluice does not.) A value larger than what the context still holds is cut to that: the answer then ends with `max_tokens`, and `usage` shows what was really used. A prompt that does not fit at all gets status 400. |
| `messages` | Required. Roles `user`, `assistant` or `system`. `content` is a string or a list of blocks, see below. A last message from the assistant is the beginning of the answer (assistant prefix). Two messages of one role in a row are passed on as two. |
| `system` | A string or a list of `text` blocks. Several blocks are joined with a blank line. |
| `stream` | `true` for a stream. |
| `stop_sequences` | A list of non-empty strings. |
| `temperature`, `top_p`, `top_k` | `temperature` and `top_p` 0 to 1, `top_k` 0 or more. They go to the engine with every `anthropic-version`, also 2026-10-21, which removed them from Anthropic's API. |
| `thinking` | See Thinking below. |
| `tools` | Each has a `name`, an `input_schema` (a JSON Schema object) and optionally a `description`. Each name can appear once. An entry with a `type` other than `custom` is one of Anthropic's own tools (such as `web_search_...`, `code_execution_...`, `bash_...`, `text_editor_...` or `computer_...`): sluice leaves it out, writes its type once to the log, and serves the request with the other tools. |
| `tool_choice` | `{"type": "auto"}` (default), `"any"` (at least one call, needs tools), `"tool"` with a `name` (that tool), or `"none"` (no call, and the model does not see the tools). `disable_parallel_tool_use: true` asks for at most one call. A `tool` choice that names a left-out tool, or `any` when every tool was left out, is treated as `auto`, and this is logged once. |
| `output_config` | Accepted. No part of it is honoured yet: neither `effort` nor `format`, so a requested output format is not applied. |
| `metadata`, `cache_control`, `container`, `diagnostics`, `inference_geo`, `service_tier`, `speed` | Accepted and not used. |

### What is ignored and what is refused

sluice is more lenient than Anthropic's server, so that Claude Code and the SDKs keep working when they send something new. It ignores unknown request fields (with or without `anthropic-beta`), unknown headers and versions, and the unused fields in the table. Each unknown field name is written to the server's log once while the server runs: only printable characters, at most 63, and at most 64 names. It refuses a request that is not valid JSON, a known field of the wrong type or out of range, and a missing required field. It also refuses what it cannot do and must not silently leave out, because the answer would then be wrong: unsupported content such as `document` blocks (the message names the block type), remote image URLs, image payloads when the server was started without `--mmproj` (HTTP 400), and `max_tokens` 0.

### Content blocks in the history

| Role | Block | Meaning |
|---|---|---|
| any | `text` | Several text blocks of one message are joined with a blank line. |
| `assistant` | `tool_use` | An earlier call: `id`, `name`, `input` (an object). |
| `assistant` | `thinking` | Earlier thinking. Its `signature` is not read or checked. `redacted_thinking` is accepted and dropped. |
| `user` | `image` | A base64-encoded image: `source: {"type": "base64", "media_type": "image/<fmt>", "data": "..."}` (`jpeg`, `png`, `webp`, `gif`, `bmp`, or `tiff`, detected by magic bytes; up to 16 MiB decoded; HTTP body cap 32 MiB). Position relative to `text` blocks is preserved. |
| `user` | `tool_result` | The result of a call: `tool_use_id` (the `id` of an earlier `tool_use`), `content` (a string, a list of `text` and base64 `image` blocks, or nothing) and `is_error`. |

The engine gets the results of a user message first, one turn each, then the text of that message. Anthropic asks clients to put results first and directly after the calls; sluice does not check this.

### Assistant prefix (Anthropic calls it prefill)

When the last message is from the assistant, the model continues it. The answer holds only the new part. There is no thinking before an answer that was begun this way. A last assistant message with `tool_use` blocks gets status 400.

(Elsewhere in sluice's documents, "prefill" means reading the prompt. That is not meant here.)

### Thinking

| `thinking` | The model | In the answer |
|---|---|---|
| not given | does not think, whatever the server's default is | no `thinking` blocks |
| `{"type": "enabled", "budget_tokens": N}` | thinks at level `low` (N under 4096), `high` (under 16384) or `xhigh` | `thinking` blocks |
| `{"type": "adaptive"}` | thinks at the server's default level | `thinking` blocks |
| `{"type": "disabled"}`, `"between_tools"` or another type | does not think | no `thinking` blocks |

This is Anthropic's meaning of the field. On `/v1/chat/completions` a request that says nothing gets the server's default, as described above.

`budget_tokens` only picks the level: it is not a limit on the number of tokens, and any value of 1 or more is accepted. `display` is not used: the thinking is sent as it is.

The `signature` of a thinking block is a mark made by sluice, such as `sluice-unsigned-...`. It is not Anthropic's signature, and it proves nothing. Do not send a history with these blocks to Anthropic.

### Answer

```json
{"id": "msg_6934a1000000000001", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
 "content": [{"type": "text", "text": "Hello!"}], "stop_reason": "end_turn", "stop_sequence": null,
 "usage": {"input_tokens": 12, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 6}}
```

- `content` is a list of `thinking`, `text` and `tool_use` blocks, in the order the model wrote them. It is empty when the model wrote nothing that is shown.
- A `tool_use` block has `id` (`toolu_...`), `name` and `input` (an object). If the model wrote an input that is no JSON object, an answer without a stream gets status 500; a streamed one passes the text on as it is. A call cut off by `max_tokens` has the input `{}`.
- `stop_reason` is `end_turn`, `max_tokens`, `tool_use` or `stop_sequence`. For `stop_sequence`, the field `stop_sequence` holds the string that matched. An answer that stopped at the GPU's attention limit has `max_tokens` and `sluice_finish_detail` beside `stop_reason`: in the body, and in a stream in the `delta` of `message_delta` ([finish reasons](#finish-reasons)).
- `cache_read_input_tokens` is the part of the prompt that was reused. `input_tokens` is the rest, so the two add up to the whole prompt. `cache_creation_input_tokens` is always 0.
- Every answer has a `request-id` header.

### Streamed answer

The events are those of Anthropic, each with an `event:` line and a `data:` line: `message_start`; for each block `content_block_start`, its `content_block_delta` events and `content_block_stop`; then `message_delta` and `message_stop`. One `ping` follows the first `content_block_start`. The deltas are `text_delta`, `thinking_delta` and then one `signature_delta`, or `input_json_delta` (pieces of the input; the first is empty). There is no `data: [DONE]`. An answer without content has no block and no `ping`. `message_start` has the input numbers of `usage`; `message_delta` has all of them, with the final `output_tokens`. The server also sends comment lines when a stream is silent.

A failure after the stream began is an `error` event, and the stream ends without `message_stop`.

### POST /v1/messages/count_tokens

The body is that of `/v1/messages`; `max_tokens` is not needed. The answer is the size of the prompt that this request would make, with its system text, history, tools and thinking setting:

```json
{"input_tokens": 2095}
```

It follows [Anthropic's page](https://platform.claude.com/docs/en/api/messages/count_tokens). The engine renders and splits the text, and generates nothing. So counting takes no slot and no place in the queue: it is answered while another request is generating, also when the queue is full. The engine does this work on its own side, so it does not hold up the server: other connections are served and a running stream goes on. At most 8 requests can wait to be counted; the next one gets status 429. A request whose client has left still counts as one of them until the engine is done with it. While the model loads, the answer is status 529. The key, the browser rules and the leniency above apply.

### GET /v1/models

With an `anthropic-version` header, the list has Anthropic's shape ([its page](https://platform.claude.com/docs/en/api/models/list)):

```json
{"data": [{"type": "model", "id": "sluice", "display_name": "sluice: qwen4-35b-a3b-gsq-v2-q3.sluice",
   "created_at": "2026-12-04T09:00:00Z", "max_input_tokens": 32768}],
 "first_id": "sluice", "last_id": "sluice", "has_more": false}
```

The ids are those of the OpenAI list. `created_at` is when the server started. `max_input_tokens` is the context limit (the status's `context.limit`). All entries come in one page: `limit`, `before_id` and `after_id` are not used. Errors for such a request have Anthropic's shape. `GET /v1/models/ID` does not exist.

### Errors

```json
{"type": "error", "error": {"type": "not_found_error", "message": "..."}, "request_id": "req_6934a1000000000002"}
```

Every error for a path under `/v1/messages`, and for `GET /v1/models` with `anthropic-version`, has this shape, also those that other endpoints would send in the sluice shape.

| Status | `type` |
|---|---|
| 400, 405, 408, 415, 421, 431 | `invalid_request_error` |
| 401 | `authentication_error` |
| 403 | `permission_error` |
| 404 | `not_found_error` |
| 413 | `request_too_large` |
| 429 (with `Retry-After`) | `rate_limit_error` |
| 500 | `api_error` |
| 529 (the model is not loaded yet) | `overloaded_error` |

## GET /health

`/health` needs no API key.

| State of the server | Status | Body |
|---|---|---|
| Starting or loading the model | 503 | the error object with type `loading` |
| Ready | 200 | `{"status":"ok","state":"ready"}` |
| Busy | 200 | `{"status":"ok","state":"busy"}` |
| Ready, with the expert cache released | 200 | `{"status":"ok","state":"ready"}` |

The server listens before it loads the model, so that `/health` and the status endpoints answer during the load. They also answer during a generation.

## GET /v1/models

The list holds the model and one entry for each preset. A request with an `anthropic-version` header gets Anthropic's shape instead (see Anthropic API).

```json
{"object": "list", "data": [
  {"id": "sluice", "object": "model", "created": 1796515200, "owned_by": "sluice",
   "meta": {"file": "qwen4-35b-a3b-gsq-v2-q3.sluice", "quantization": "XE2_Q3", "sha256": null, "n_ctx": 32768}},
  {"id": "sluice:planner", "object": "model", "created": 1796515200, "owned_by": "sluice"}]}
```

- `created`: when the server started, in seconds since 1970 (not the date of the model file). The same for every entry.
- `owned_by`: always `sluice`.
- `file`: the name of the model file (the first file of a split model).
- `quantization`: the compressed number format of the weights.
- `sha256`: the checksum of the file, or `null` when the server does not know it. The server does not read the whole file only to compute it.
- `n_ctx`: the context limit, in tokens (the status's `context.limit`: on the GPU it can be smaller than `-c`). The context is all the text that the model can see at once. `sluice-agent` reads it once, at its start, for the point at which it offers `/compact`.

## Embedded web console

`sluice-server` embeds a zero-dependency web console (HTML, CSS, JavaScript, and SIL OFL 1.1 Geist / Geist Mono variable fonts compiled directly into the binary — no external CDN or runtime web assets on disk). It is enabled by default and can be disabled with `--no-web` or `"web": false` under `server` in `config.json`.

| Path | Method | Content-Type |
|---|---|---|
| `/` | `GET`, `HEAD` | `text/html; charset=utf-8` |
| `/web/app.css` | `GET`, `HEAD` | `text/css; charset=utf-8` |
| `/web/md.js` | `GET`, `HEAD` | `application/javascript; charset=utf-8` |
| `/web/app.js` | `GET`, `HEAD` | `application/javascript; charset=utf-8` |
| `/web/fonts/geist-latin-wght.woff2` | `GET`, `HEAD` | `font/woff2` |
| `/web/fonts/geist-mono-latin-wght.woff2` | `GET`, `HEAD` | `font/woff2` |
| `/web/fonts/OFL.txt` | `GET`, `HEAD` | `text/plain; charset=utf-8` |

Every web console response carries:

- `Content-Security-Policy: default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:`
- `X-Content-Type-Options: nosniff`
- `Cache-Control: no-cache`

Requests with `..`, `\`, `%`, or unknown `/web/*` names return status 404. Other methods return status 405 (`Allow: GET, HEAD`). `Host` (421) and `Origin` (403) checks still run before serving static assets.

When an API key is configured, `GET`/`HEAD` `/` and safe `/web/*` assets bypass auth so the browser can load the console shell and prompt for the key (stored in `sessionStorage` and sent as `Authorization: Bearer KEY` on API calls). All API endpoints (`/v1/sluice/status`, `/v1/sluice/events`, `/v1/sluice/experts`, `/v1/sluice/experts/stream`, `/metrics`, `/v1/chat/completions`, `/v1/messages`, `/v1/models`) continue to require the key. With `--no-web` or `server.web: false`, `/` and `/web/*` are no longer exempt from auth and return 404.

## Other endpoints

- `POST /v1/completions`: completes a plain text prompt, without the chat template. For tools that need it.
- `GET /metrics`: counters in the Prometheus text format (a common format for monitoring). See below.

## GET /metrics

The same rules as for the other endpoints apply: the browser rules and the API key. The answer is `text/plain; version=0.0.4`.

| Name | Type | Meaning |
|---|---|---|
| `sluice_requests_total{endpoint,code}` | counter | Requests answered. `endpoint` is one of the paths on this page, or `other`. `code` is the HTTP status. A request refused before its path was read counts as `other`. A request whose client left before the answer is not counted. A stream counts when it starts. |
| `sluice_queue_length` | gauge | Requests waiting. |
| `sluice_active_streams{kind}` | gauge | Open streams: `chat` (a streamed answer), `events` (status streams), and `experts` (expert map streams). |
| `sluice_generated_tokens_total` | counter | Tokens generated. |
| `sluice_prompt_tokens_total` | counter | Prompt tokens. |
| `sluice_cached_tokens_total` | counter | Prompt tokens that were reused. |
| `sluice_engine_state{state}` | gauge | 1 for the present state (`starting`, `loading`, `ready`, `busy`, `cache_released`), 0 for the others. |
| `sluice_expert_cache_size_bytes` | gauge | Current resident size of the expert cache, in bytes. |
| `sluice_expert_cache_target_bytes` | gauge | Target size of the expert cache (governor budget or fixed size), in bytes. |
| `sluice_expert_cache_hit_rate` | gauge | Expert cache hit ratio, from `0` to `1` (`expert_cache.hit_rate / 100`). |
| `sluice_expert_cache_hits_total` | counter | Cumulative expert cache hits. |
| `sluice_expert_cache_misses_total` | counter | Cumulative expert cache misses. |
| `sluice_expert_cache_nvme_read_bytes_total` | counter | Cumulative bytes read from NVMe into the expert cache (demand reads plus prefetch reads). |
| `sluice_decode_tokens_per_second` | gauge | Live decode throughput while generating, else the last answer's decode throughput, in tokens per second. |
| `sluice_prompt_tokens_per_second` | gauge | Last prompt processing throughput, in tokens per second. |
| `sluice_draft_offered_total` | counter | Cumulative draft tokens offered. Emitted only when drafting is enabled (`draft_max > 0`). |
| `sluice_draft_accepted_total` | counter | Cumulative draft tokens accepted. Emitted only when drafting is enabled (`draft_max > 0`). |
| `sluice_context_used_tokens` | gauge | Tokens in the conversation slot (matches `context.used`). |
| `sluice_context_limit_tokens` | gauge | Usable context limit, in tokens. |
| `sluice_memory_available_bytes` | gauge | System memory available (`MemAvailable`), in bytes. |
| `sluice_governor_shrinks_total` | counter | Cumulative memory governor shrink steps. |
| `sluice_governor_grows_total` | counter | Cumulative memory governor grow steps. |
| `sluice_gpu_clock_mhz` | gauge | Integrated GPU clock frequency, in MHz (from Intel `xe` DRM sysfs). |
| `sluice_gpu_throttled` | gauge | `1` if the GPU is throttled, `0` otherwise (from Intel `xe` DRM sysfs). |
| `sluice_queue_length_peak` | gauge | Monotonic high-water mark of `sluice_queue_length` since server start. Always emitted. |
| `sluice_context_used_tokens_peak` | gauge | Monotonic high-water mark of `sluice_context_used_tokens` since server start. |
| `sluice_expert_cache_size_bytes_peak` | gauge | Monotonic high-water mark of `sluice_expert_cache_size_bytes` since server start. |

The token counters grow when a request ends. A request that ends with an error adds nothing. Any metric whose underlying value is unavailable (negative or non-finite) is omitted completely (no `# HELP`, `# TYPE`, or sample line), rather than emitted as zero. The three `*_peak` gauges only increase over the lifetime of the server process.

Note the unit difference for expert cache hit rate: `GET /v1/sluice/status` reports `expert_cache.hit_rate` as a percentage (`0–100`), whereas `GET /metrics` reports `sluice_expert_cache_hit_rate` as a ratio (`0–1`).

The values come from the engine. The real engine gives the model file, the context, the speeds, the expert cache, the governor and the restore points, the thinking levels, drafting, and (on GPU runs, when Intel `xe` DRM sysfs is readable) GPU clock and throttle fields. The program writes the speeds of each request that it began to process to its error output ([the speed of each request](../runbook/server.md#the-speed-of-each-request)).

## sluice extensions

These endpoints are under `/v1/sluice/`. Other OpenAI-style servers do not have them. Every answer has `api_version` (now 1). The number rises when a field changes meaning or goes away. A new field does not raise it, so a client must ignore fields that it does not know.

- `GET /v1/sluice/status` returns one JSON object: the state now.
- `GET /v1/sluice/events` is an SSE stream of the same object. The server sends it once at connect, then when it changes, at most 4 times a second. At most 8 such streams can be open. The next one gets status 429.
- `GET /v1/sluice/experts` (also `HEAD`) returns one JSON snapshot of the model's routed expert residency and lookup deltas since the previous snapshot.
- `GET /v1/sluice/experts/stream` is an SSE stream of the same expert snapshot object, broadcast at most 4 times a second (shared snapshot: all subscribers receive the same serialized JSON). At most 8 such streams can be open; the next one gets status 429 (`busy`).

Both expert endpoints require the API key when one is set (TCP), and obey the same browser rules as the other endpoints.

### Active-expert telemetry lifecycle

Expert routing counters in the engine stay **off by default** (zero hot-path overhead when nobody watches them). Requesting `GET /v1/sluice/experts` or opening `GET /v1/sluice/experts/stream` automatically turns telemetry on. When no expert stream is open and no poll arrives for 10 seconds, the server automatically turns telemetry back off.

When one or more subscribers are connected to `/v1/sluice/experts/stream`, `GET /v1/sluice/experts` reuses the latest shared snapshot if it is less than 250 ms old so polling does not double-reset the delta counters.

### Expert snapshot fields

When the engine has routed experts (and is ready):

| Field | Meaning |
|---|---|
| `api_version` | Version of this object (`1`). |
| `available` | `true` when expert telemetry is available, `false` otherwise. |
| `n_layers`, `n_experts` | Model dimensions (routed experts per layer). |
| `slots_used`, `slots_total` | Resident cache slots used and total slot capacity. |
| `ram_experts`, `nvme_experts`, `prefetched_experts`, `pinned_experts` | Counts of experts in each tier (`ram + nvme + prefetched + pinned == n_layers * n_experts`). |
| `routed_total`, `misses_total` | Sums of `routed` and `misses` over all `n_layers * n_experts` entries since the previous snapshot. |
| `tier` | String of length `n_layers * n_experts` in layer-major order. Each character encodes the tier: `'0'` = RAM, `'1'` = NVMe, `'2'` = prefetched, `'3'` = pinned. |
| `routed` | Array of `n_layers * n_experts` lookup counts since the previous snapshot (delta reset on read). |
| `misses` | Array of `n_layers * n_experts` NVMe miss counts since the previous snapshot (delta reset on read). |

When the engine has no routed experts or is still loading:

```json
{"api_version": 1, "available": false, "n_layers": 0, "n_experts": 0}
```

### Status fields

The **expert cache** is the memory that holds the most used parts of the model (the experts). The rest stays on the SSD. The server can give this memory back when it is idle, and fill it again later. These are the phases `released` and `growing`.

"Today" means that sluice already has the value, for example in the status bar or in `/stats`, or that the server gives it. "E7" means that E7 adds it. A field that has no value is absent. `sluice-server` sends today: `api_version`, `state`, `model.file`, `context`, `speed` (`generation_live` while an answer is being generated, `generation_last` and `prompt_last` once a phase has completed), `expert_cache` (size, target, hit rate, phase, events), `restore_points`, `governor` and `memory.available_bytes` (with the governor), `gpu` (on GPU runs when Intel `xe` DRM sysfs is readable, rate-limited to at most 2 Hz; omitted on CPU-only runs or when unreadable), `thinking`, `drafting` and `queue.waiting`; it does not yet send `model.quantization` or `memory.cgroup_limit_bytes`.

| Field | Unit | Meaning | When |
|---|---|---|---|
| `api_version` | number | Version of this object. | Today (server) |
| `state` | text | `starting` (process up, load not begun), `loading`, `ready`, `busy`, or `cache_released` (ready, but the next request first fills the cache again). | Today (server) |
| `model.file` | text | Model file name. | Today |
| `model.quantization` | text | Number format of the weights. | E7 |
| `context.used` | tokens | Tokens in the conversation slot: the last prompt and its answer (see Prompt reuse). While a request runs, the engine's own count. | Today |
| `context.limit` | tokens | The context that a conversation can really use: the configured context, or less where the GPU cannot attend that far (Qwen4 on the GPU with `SLUICE_GPU_SPARSE=0`: 2,051 tokens; by default the sparse path is on and the limit is the configured context). Size a conversation by this number. | Today |
| `context.configured` | tokens | The context that the server was started with (`-c`). Larger than `context.limit` only when the GPU sets the limit. | Today (server) |
| `speed.generation_live` | tokens/s | Speed of the answer in progress. Only while one is made. | Today |
| `speed.generation_last` | tokens/s | Speed of the last answer. | Today |
| `speed.prompt_last` | tokens/s | Speed of the last prompt. | Today |
| `expert_cache.size_bytes` | bytes | Memory of the cache now. | Today |
| `expert_cache.target_bytes` | bytes | The size that the cache aims for: the governor's budget, else the fixed size. | Today (server) |
| `expert_cache.hit_rate` | percent | Share of expert uses found in memory. Absent before the first use. | Today |
| `expert_cache.phase` | text | `steady`, `growing` or `released`. | Today |
| `expert_cache.events` | list | Recent changes: `time` (seconds since 1970), `kind` (`grow`, `shrink`, `release` or `drop-points`), `size_bytes` after the change (for `drop-points`, what the restore points still hold). | Today (server) |
| `governor.target_bytes`, `governor.min_cache_bytes` | bytes | The memory governor's target for the process and the smallest expert cache it goes to. The whole `governor` object is absent without a governor. | Today (server) |
| `governor.shrinks`, `governor.grows`, `governor.restore_points_dropped` | numbers | Steps down under pressure, steps up, and restore points taken back, since the server started. | Today (server) |
| `restore_points.count`, `restore_points.bytes` | points, bytes | The restore points of the slot and the heap they hold now. Absent for the stand-in. | Today (real engine) |
| `restore_points.budget_bytes`, `restore_points.point_bytes` | bytes | The budget in force (`restore_points_mib`, or less when the cache is already at its smallest) and the size of one point. | Today (real engine) |
| `memory.available_bytes` | bytes | `MemAvailable`: memory that Linux can still give out. | Today |
| `memory.cgroup_limit_bytes` | bytes | The memory limit of the process group (cgroup). Absent without a limit. | Today inside the program (the memory governor reads it); E7 reports it |
| `gpu.clock_mhz` | MHz | Clock of the integrated GPU (read from Intel `xe` DRM sysfs, rate-limited to at most 2 Hz). It has no memory of its own. Omitted on CPU-only runs or when not readable. | Today |
| `gpu.throttled` | true/false | The GPU is slowed down, for example by heat or power (Intel `xe` DRM sysfs, rate-limited to at most 2 Hz). Omitted on CPU-only runs or when not readable. | Today |
| `gpu.throttle_reasons` | text | The reasons that the driver reports (`"none"` when not throttled, or comma-separated active reasons). Omitted on CPU-only runs or when not readable. | Today |
| `thinking.default` | text | The level for a request without `reasoning_effort`. Absent for a model without levels. | Today |
| `thinking.levels` | list | The levels that the model has. | Today |
| `drafting.max` | tokens | Drafting is on: a small part of the model guesses up to this many tokens ahead. The whole `drafting` object is absent when drafting is off. | Today |
| `drafting.drafted`, `drafting.accepted` | tokens | Guesses made and guesses that were right, since the server started. | Today |
| `queue.waiting` | requests | Requests in the queue. | Today (server) |

Example:

```json
{"api_version": 1, "state": "busy",
 "model": {"file": "qwen4-35b-a3b-gsq-v2-q3.sluice", "quantization": "XE2_Q3"},
 "context": {"used": 4205, "limit": 32768, "configured": 32768},
 "speed": {"generation_live": 11.4, "generation_last": 10.9, "prompt_last": 35.1},
 "expert_cache": {"size_bytes": 8589934592, "target_bytes": 8589934592, "hit_rate": 95.2, "phase": "steady",
   "events": [{"time": 1796515100, "kind": "grow", "size_bytes": 8589934592}]},
 "memory": {"available_bytes": 7516192768},
 "gpu": {"clock_mhz": 1850, "throttled": false, "throttle_reasons": "none"},
 "thinking": {"default": "high", "levels": ["xhigh", "high", "low", "off"]},
 "queue": {"waiting": 0}}
```

The numbers in the examples are made up.

**What sluice-agent reads.** It asks `GET /v1/sluice/status` (as HTTP/1.0, so that the answer is not chunked), at most twice a second and normally every 1 to 30 seconds (see [the agent](agent.md), The status), and does not use `/v1/sluice/events`. It reads `state`, `model`, `context`, `speed`, `expert_cache`, `memory`, `gpu`, `thinking`, `drafting` and `queue` as the table gives them, takes a part that is absent as not there, and takes an answer with none of these parts, or status 404, as "this server has no status". Any other failure it calls "status unavailable" in its header. A server that does not know a field is not worse off: it leaves it out, and nothing is made up.

## Errors

This section is for the other requests: those of the Anthropic API have their own shape (see there). Every error has this shape. It is OpenAI's error object with one more field, `hint`.

```json
{"error": {"type": "context_full", "message": "The conversation is longer than the model can read: it holds at most 4096 tokens; this request has 4200 tokens.",
           "hint": "Start a new conversation or shorten the history."}}
```

`message` says what happened. `hint` says what to do. Both are plain English. A client must use `type` in code, not the text, and must ignore other fields.

| Status | `type` | Cause |
|---|---|---|
| 400 | `invalid_request` | Bad JSON, a missing field or a value that is not allowed. |
| 400 | `context_full` | The prompt and `max_tokens` do not fit the context. The message names the limit and the request's size in tokens (on the GPU also the context that was asked for). |
| 401 | `authentication` | On TCP, the API key is missing or wrong. |
| 403 | `invalid_request` | On TCP, the `Origin` header names a web page that the server does not take requests from. |
| 404 | `not_found` | No such endpoint. |
| 405 | `method_not_allowed` | The endpoint does not take this HTTP method. The `Allow` header lists the methods. |
| 408 | `invalid_request` | The request took too long to arrive (limit: 30 s). |
| 413 | `too_large` | The request body is larger than the limit (32 MiB), or the prompt is larger than `max_prompt_bytes` (before it is tokenized) or `max_prompt_tokens` (see Limits of a prompt). |
| 415 | `invalid_request` | On TCP, a `POST` without `Content-Type: application/json`. |
| 421 | `invalid_request` | On TCP, the `Host` header names a host that the server does not answer for. |
| 429 | `busy` | The queue is full (the requests that are still tokenized count), too many tokenizations of clients that left are in flight, there are too many connections (limit: 32), too many status streams, or too many requests waiting to be counted. See `Retry-After`. |
| 431 | `too_large` | The request line and headers are larger than the limit (16 KiB, or more than 64 headers). |
| 500 | `server_error` | The server failed. Its log has the details. |
| 503 | `loading` | The model is not loaded yet. |

## Agent start-up

1. `sluice-agent` sends `GET /health`.
2. If nothing answers, it starts `sluice-server` itself.
3. It then asks `GET /v1/sluice/status` until `state` is `ready`, `busy` or `cache_released`. While the server starts, a refused connection or status 503 means "wait". The agent stops with a clear message if the server process ends or after a time limit.
4. If a server answers `/health` but has no `/v1/sluice/status` (status 404), it is not `sluice-server`. The agent uses it with the stand-in below.

## Running against llama-server today

`llama-server` is the HTTP server of the llama.cpp project. The agent can be built against it before E7. The agent needs a **stand-in**: code on the agent side that fills in what `llama-server` does not have. The facts in the middle column come from the README of `llama-server` in the llama.cpp version that sluice uses as its Qwen4 reference.

Start it with `--port 8080` (its own default port is 9931), `--jinja` (on by default; needed for tools), `--reasoning-format deepseek` (puts thinking in `reasoning_content`), `-np 1` (one slot), `-c N` (context size) and `--metrics`. Its default host is `127.0.0.1`.

| Endpoint or field | llama-server | Stand-in |
|---|---|---|
| `POST /v1/chat/completions`, with `stream` | Yes. | None. |
| `tools`, `tool_calls` | Yes, with `--jinja`. It may need a `--chat-template-file`. | Check that the Qwen4 template gives tool calls. |
| `reasoning_content` | Yes, with `--reasoning-format`. | None. |
| `reasoning_effort` | Yes. `none` turns thinking off. Other values go to the template. | Send `none`, not `off`. |
| `enable_thinking` | In `chat_template_kwargs`. | Send it there. |
| `usage`, `cached_tokens` | Yes. It also sends a `timings` object with speeds. | Take speeds from `timings`. |
| Prompt reuse | Yes (`cache_prompt`, default on). | None. Results with reuse are not always bit-for-bit the same. |
| A second request while busy | The README gives no queue limit or 429. | Send one request at a time. |
| Stop on a closed connection | The README does not say. | Close the connection, and test it. |
| `/v1/sluice/cancel` | No. | Close the connection. |
| `GET /health` | 503 while loading, then 200 `{"status": "ok"}`. No `state`. | 503 is `loading`, 200 is `ready`. The agent knows when it is `busy`. |
| `GET /v1/models` | One entry. `id` is the file path or `--alias`. `meta` has `size`, `n_embd` and other values. No preset entries. | File name from `id` or `GET /props` `model_path`. Quantization from the file name. `sha256` null. |
| `GET /props` | Model path, slot settings, chat template and its `reasoning_effort_levels`. | Source for `context.limit` (`default_generation_settings.n_ctx`) and `thinking.levels`. |
| `GET /slots` | On by default: state and values of each slot. | Optional source for `busy`. |
| `GET /metrics` | Yes, with `--metrics`. | Optional source for speeds. |
| Presets (`sluice:NAME`) | No. | Send the preset's sampling values in each request. |
| `GET /v1/sluice/status` and `events` | No. | Build the object with `api_version`, `state`, `model`, `context`, `speed` and `thinking`. Leave out `expert_cache`, `memory`, `gpu`, `drafting` and `queue`. Do not make up values. |
| Error shape | OpenAI shape with `code`, `message`, `type`. No `hint`. | Map by HTTP status to the types above and add a hint. |
| API key | `--api-key` or `--api-key-file`. | None. |

`llama-server` and `sluice` can give different answers to the same request. They are different programs, and the model file there may have another quantization. Use `llama-server` to build the agent. Judge the agent's quality on `sluice` with the chosen model file.

## Open questions

| Question | Recommendation |
|---|---|
| Does the server need encryption (TLS)? | No. Put a reverse proxy (a server in front) before it for remote use. |
| More than one conversation at a time? | Not in version 1. Later, saved conversations on disk can make switching fast without a second slot. |
| Does the chat template drop the thinking of earlier turns? If so, a new user turn cannot reuse all computed tokens. | E7 measures this with the Qwen4 template. The client sends `reasoning_content` back in every case, and the server decides what to render. |
| Should a bad `reasoning_effort` value be an error? | The current plan ignores it. Keep that, and let clients read `thinking.levels`. |
| How does the client learn the preset names? | From `GET /v1/models`. |
