# Reproducers

Each file in `gguf/`, `profile/` or `tokenizer/` is a small input that once broke its fuzz target. The tests `fuzz_replay_gguf`, `fuzz_replay_profile` and `fuzz_replay_tokenizer` run every file there, with the seed corpus. The files named `f1a-NN-...` are the reproducers of the ten findings of the first campaign (NN is the number of the finding), put here by the fix step F1-fix-a together with each fix. See [docs/dev/fuzzing.md](../../../docs/dev/fuzzing.md).
