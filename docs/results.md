# Results

Started 2026-11-06. Reference: llama.cpp commit `669204ee2b9004845b34f26466a91d003edc98aa`.

Model: `models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`.

Defaults from "Questions for the user" in `docs/plan.md`, used unless noted: speed floor 8 tok/s, memory target 16 GiB, no repacked model file, no shader compiler installed, decisions under "Decisions already made" kept.

## Phase 0: Baseline commit

Commit `15bb26e`. Clean build in a new directory:

```sh
cmake -S . -B build-clean -G Ninja && cmake --build build-clean
ctest --test-dir build-clean
tools/build_reference.sh build-clean
tests/verify_reference.sh models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf build-clean
```

`ctest`: 1 of 1 passed. Reference test: PASS.

| Metric | Engine | Noise floor |
|---|---|---|
| Routing match | 0.8594 | 0.8340 |
| Min layer cosine | 0.985978 | 0.986164 |
| Min logit cosine | 0.996071 | 0.995361 |
| Top token match, 17 steps | 1.0000 | 1.0000 |
