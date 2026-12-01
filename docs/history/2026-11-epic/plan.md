# Plan: 2026-11-epic

> History. This file keeps the closing sections: final deliverable, out of scope, questions, small issues as it was written (6 to 7 November 2026). The names of that time stay. For the plan that holds today, read [plan](../../plan.md).

## Final deliverable

When all phases are done:

1. Update `README.md` with final results and recommended settings.
2. In `docs/results.md`, give the same comparison as the Baseline tables, under the Measurement rules, and say plainly which of the four goals were met.

## Out of scope

The server or OpenAI API, chat template parsing, tool calls, repetition penalties, vision, the NPU, multiple sequences, and iGPU work other than Phase 10 and the user-approved GPU backend. The server is the natural next project, so keep `model.h` free of CLI assumptions.

## Questions for the user

The agent should use these defaults and record them in `docs/results.md`, and stop to ask only where marked.

| Question | Default | Ask first? |
|---|---|---|
| Lowest acceptable generation speed for choosing the context size | 8 tok/s, matching llama.cpp without MTP | No |
| Memory target | 16 GiB in total, which leaves the desktop room | No |
| Repacked model file (17 GiB more on disk) | Not created | Yes |
| Shader compiler for the iGPU trial, if none is available without installing system packages | Not installed | Yes |
| Any change to a decision listed under "Decisions already made" | Keep | Yes |

## Known small issues

Fix these when working in the code nearby.

- `ec_destroy` does not unmap the cache memory, and `load_ctx.dest` is unused beyond being written.
- `ec_acquire` allocates on every call, on the hot path.
- `vec_sigmoid` and `vec_softmax` are scalar, and routing's top-8 selection is a slow nested loop.
- `model_decode` allocates its layer buffers on every call.
- `rope_apply` recomputes `powf`, sine and cosine per head, and these can be computed once per position.
