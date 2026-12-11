# Recorded answers of a real server

Server: Strata, serving the model `inkling-2-mini-gsq-rco-iq3_s` at `http://127.0.0.1:8083` on the machine carl. Recorded on 2026-12-07 with `curl -i -N`, temperature 0. Each `.response` file holds the headers and the body as received. Each `.request.json` file holds the request that was sent to `/v1/chat/completions`; `models.response` is the answer to `GET /v1/models`.

These files show how another OpenAI-style server frames its answers. They are not a reference for the model's output. `server_fixtures` (`tests/server/test_fixtures.py`) compares the shapes of our answers with them.

## Differences from sluice

| Strata | sluice | Kept because |
|---|---|---|
| The first delta is `{"role": "assistant", "content": ""}`. | The same, since this comparison. | OpenAI's examples show it. |
| A tool call arrives in one delta. | The engine may send the arguments in pieces. | OpenAI clients join the pieces. The contract allows both. |
| Thinking is in `reasoning_content` only. | Also in `reasoning`. | The contract: other clients read that name. |
| Without `stream_options.include_usage`, the last chunk still has `usage`. | No `usage` unless asked. | OpenAI sends it only when asked. |
| `usage.completion_tokens_details.reasoning_tokens`. | Not sent. | The contract does not list it, and the engine interface does not count it. |
| A `timings` object. | Not sent. | Strata's own extension. |
| Comment lines `: keep-alive` after `data: [DONE]`. | The stream ends at `[DONE]`. | `[DONE]` is the end of an OpenAI stream. |
| HTTP/1.0, the connection closes. `X-Accel-Buffering: no`. | HTTP/1.1, chunked, the connection can stay open. | The contract. |
| `model` is the model's name. | `sluice` or `sluice:PRESET`. | The contract. |
| A model entry in `/v1/models` has sizes such as `context_length` beside `created`. | `created` (the server's start); the sizes are in `meta`. | The contract. |

With `include_usage`, OpenAI's documentation says that the earlier chunks also carry `"usage": null`. sluice does that; Strata leaves the field out.
