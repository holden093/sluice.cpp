# Reproducers

Each file in `gguf/`, `profile/` or `tokenizer/` is a small input that once broke its fuzz target. The tests `fuzz_replay_gguf`, `fuzz_replay_profile` and `fuzz_replay_tokenizer` run every file there, with the seed corpus. Nothing is here yet: the open findings of the first campaign are listed in the findings file of the step, and the fix step puts each reproducer here together with its fix, so that the replay stays green. See [docs/dev/fuzzing.md](../../../docs/dev/fuzzing.md).
