# Fuzzing

A fuzzer feeds a program with many generated inputs and watches for crashes. sluice reads files that nobody has checked: a model (GGUF), a profile or config file that a user edits, text for the tokenizer, an HTTP request, the answer of a server. Each of these readers has a fuzz target.

## The targets

| Target | What gets the input | Where |
|---|---|---|
| `fuzz_http` | The whole HTTP path of `sluice-server`, with a small engine inside the harness. | `tests/server/fuzz/`, [docs/dev/server.md](server.md#fuzzing) |
| `fuzz_request` | The two readers of a request body, OpenAI and Anthropic. | `tests/server/fuzz/`, [docs/dev/server.md](server.md#fuzzing) |
| `fuzz_agent_client` | The agent's reading of a server's answer: HTTP, the event stream and the JSON in it. | `tests/agent/fuzz/`, [docs/dev/agent.md](agent.md) |
| `fuzz_gguf` | A GGUF file. | `tests/fuzz/fuzz_gguf.c` |
| `fuzz_profile` | The text of a profile or of a config file. | `tests/fuzz/fuzz_profile.c` |
| `fuzz_tokenizer` | Text, for the tokenizer and for the two pre-tokenizers. | `tests/fuzz/fuzz_tokenizer.c` |

The first three are described where they live. This page describes the last three, the engine parsers, and what all targets have in common.

### `fuzz_gguf`

The input is a GGUF file. The harness gives it to `gguf_open` through a memory file (`memfd_create`, the path `/proc/self/fd/N`): the reader opens a path, and the file needs no flag that a memory file refuses. If the file opens, the harness reads every key (`gguf_find_kv`, `gguf_u32`, `gguf_f32`, `gguf_string`, `gguf_string_array` for the keys whose type allows it), looks up every tensor (`gguf_find_tensor`, `gguf_row_bytes`), calls `gguf_identity`, `profile_model_names`, `arch_from_gguf`, `settings_apply_gguf`, and then `tokenizer_create` with one `tokenizer_encode` and `tokenizer_decode`. At the end it closes the file.

Not covered: split models (`gguf_open_first` and the parts found by name: the memory file has no such name), n-gram tables (`gguf_open_with`), and loading a model (hyperparameters, the tensor checks of `model.c`): they do not link on a machine without AVX-VNNI-INT8.

### `fuzz_profile`

The first byte chooses the format: an even byte is a profile (`profile_parse`), an odd byte is a config file (`config_parse`). The rest is the text. A text that parses is used: every preset is looked up and applied (`settings_apply`, or `config_effective` and `settings_apply_cfg` for a config file), the effort functions run and `settings_print` writes to `/dev/null`. A parse that fails must say why. This target does not stop with `die()`: it keeps leak detection on.

Not covered: `profile_resolve` and `config_load`, which read files by name.

### `fuzz_tokenizer`

The input is text. Each input goes through the tokenizer and through both pre-tokenizers.

- `tokenizer_encode` must return ids that are in range.
- For valid UTF-8, decoding the ids and joining the pieces must give the input back, byte for byte. (Decode hides control tokens by default, so the harness makes them visible first, with `tokenizer_add_render`.)
- Each pre-tokenizer alone (`pretok_qwen35` and `pretok_qwen4`) must cut the text into non-empty words that cover it, in order, without a gap or an overlap. For `qwen4` the cover is the text in which each invalid byte has become U+FFFD (`EF BF BD`), as `src/pretok_qwen4.c` says.

The vocabulary is loaded once, on the first input:

- **Synthetic** (the default, used by the replay test): a GGUF image that the harness builds in a memory file. It has the 256 byte tokens, merges for 29 common words, the special tokens of the chat templates (`<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>` and others) and a token of type "unused". It is built twice, once for each architecture and its pre-tokenizer (`qwen35moe` with `qwen35`, `qwen4exp` with `qwen4`). Nothing binary is committed for it.
- **Real**: with `SLUICE_FUZZ_VOCAB=FILE` the tokenizer of that file is used instead. The file is a header-only GGUF (no tensors) of a real model. `tests/fuzz/extract_vocab.py MODEL.gguf OUT.gguf` makes one: it opens the model read-only, reads only the header (about 11 MB of a file of tens of GB) and copies `general.architecture` and every `tokenizer.*` key. Do not commit these files.

Not covered: `tokenizer_add_stop`, and the profile-driven `tokenizer_add_render_list`.

## How a refusal is handled

The engine parsers refuse a bad file with `die()`, which ends in `exit(1)` (`src/util.c`). For a user that is the right answer: a message and an end. For a fuzzer, `exit()` looks like a crash, and most inputs are refused.

The targets are linked with `-Wl,--wrap=exit`. The call of `die()` to `exit()` goes to `__wrap_exit()` in `tests/fuzz/support.c`. While an input runs inside `fz_call()`, it jumps back to `fz_call()`, which reports "refused". Otherwise it calls the real `exit()`. `src/util.c` is not changed.

A refusal loses the memory that was allocated before it. So `fuzz_gguf` and `fuzz_tokenizer` run with `ASAN_OPTIONS=detect_leaks=0`. (The replay tests of these two set it themselves in a sanitizer build.) `fuzz_profile` refuses with a NULL result and a message, and keeps leak detection on.

An allocation that is far too big for a small input is a finding of class `huge-alloc`, even though the program would stop with "out of memory": a count of 2^40 in a file of 24 bytes must be refused before the allocation.

## The architecture registry stand-in

`tokenizer_create()` calls `arch_from_gguf()`, and the real architecture descriptors point to the forward pass, which does not build without AVX-VNNI-INT8. The targets link `tests/fuzz/fuzz_arch.c` instead of `src/arch.c`. It has the same `arch_find`, `arch_list` and `arch_from_gguf`, over two descriptors with only the fields that the tokenizer and the pre-tokenizers read: `name`, `key_prefix` and `default_pretok`, with the values of `src/arch_qwen35moe.c` and `src/arch_qwen4exp.c` (the lines are in the comment of the file). No target links `quant.c`, `model*.c`, `arch_qwen*.c`, a kernel, `sycl/` or the `sluicecore` library; `nm` on the executables shows none of their symbols.

## Replay tests

Each target also builds as a replay program (`replay_gguf`, `replay_profile`, `replay_tokenizer`, with any compiler) that runs every file of its corpus and of `tests/fuzz/regress/<target>/` once. They are the tests `fuzz_replay_gguf`, `fuzz_replay_profile` and `fuzz_replay_tokenizer`, and they take seconds. The replay driver is `tests/server/fuzz/replay.c`, the same as for the other targets: its first argument is the corpus directory, which must hold at least one file (else it stops with "no inputs in ..."); the other arguments are directories of reproducers, which may be empty or absent. The test `fuzz_replay_empty` checks that each replay program refuses an empty corpus.

`tests/fuzz/regress/<target>/` holds the reproducers of fixed bugs. A finding that is still open is not put there (the replay would fail until the fix); the fix puts it there.

To run the replay tests with the checkers, configure with `-DSLUICE_SANITIZE=address,undefined`.

## Building and running the fuzzers

The fuzzers need clang with libFuzzer (on Ubuntu: `clang`, `libclang-rt-dev` and `llvm`) and `-DSLUICE_SERVER_FUZZ=ON`:

```sh
CC=clang cmake -S . -B build-fuzz -DSLUICE_SERVER_CORE_ONLY=ON -DSLUICE_SERVER_FUZZ=ON
cmake --build build-fuzz -j4 --target fuzz_gguf fuzz_profile fuzz_tokenizer
mkdir -p build-fuzz/found/gguf build-fuzz/found/profile build-fuzz/found/tokenizer
ASAN_OPTIONS=detect_leaks=0 build-fuzz/fuzz_gguf -max_total_time=1800 -max_len=16384 -rss_limit_mb=2048 -malloc_limit_mb=1024 -timeout=10 -dict=tests/fuzz/gguf.dict -artifact_prefix=build-fuzz/found/ build-fuzz/found/gguf tests/fuzz/corpus/gguf
build-fuzz/fuzz_profile -max_total_time=1800 -max_len=4096 -rss_limit_mb=2048 -malloc_limit_mb=1024 -timeout=10 -dict=tests/fuzz/profile.dict -artifact_prefix=build-fuzz/found/ build-fuzz/found/profile tests/fuzz/corpus/profile
ASAN_OPTIONS=detect_leaks=0 build-fuzz/fuzz_tokenizer -max_total_time=1800 -max_len=4096 -rss_limit_mb=2048 -malloc_limit_mb=1024 -timeout=10 -dict=tests/fuzz/tokenizer.dict -artifact_prefix=build-fuzz/found/ build-fuzz/found/tokenizer tests/fuzz/corpus/tokenizer
```

For the real vocabularies, set `SLUICE_FUZZ_VOCAB=FILE` in front of the `fuzz_tokenizer` command.

`-rss_limit_mb` and `-malloc_limit_mb` make a huge allocation visible as a crash. `-timeout=10` reports an input that takes more than ten seconds.

The ten findings of the first campaign are fixed (see Findings), so a campaign needs no option to get past them. `-DSLUICE_FUZZ_EXTRA=-fno-sanitize=alignment` is still accepted at configure time but is no longer needed: the engine copies the array of token types into an aligned array (finding 1), and the alignment check stays on. One option is still useful for `fuzz_gguf`:

- `-fork=1 -ignore_crashes=1 -ignore_timeouts=1 -ignore_ooms=1` for `fuzz_gguf`: a crash is saved as a file and the run goes on. A normal run ends at the first crash, and `fuzz_gguf` finds one in a second.

`-minimize_crash=1` turns any crash of `fuzz_gguf` into the smallest crash, which is the 24-byte header with a huge count. Write the reproducer of another crash by hand, from its cause.

## First campaign

On 2026-12-11, on one core of an Intel i5-13500, the three targets ran one after the other from their seed corpora:

| Run | Time | Inputs | Result |
|---|---|---|---|
| `fuzz_gguf` | 30 min | 8.1 million | 10 findings in all (the list is in the findings file of the step F1-a); 39 612 crash files, 39 192 of them from three findings |
| `fuzz_profile` | 30 min | 152 million | nothing |
| `fuzz_tokenizer`, synthetic vocabulary | 30 min | 1.2 million | nothing |
| `fuzz_tokenizer`, Qwen3.6 vocabulary | 15 min | 0.86 million | nothing |
| `fuzz_tokenizer`, Qwen4 vocabulary | 15 min | 0.44 million | nothing |

The ten findings are the reason for the options above. `fuzz_gguf` found seven: the GGUF reader trusts counts, sizes and types in the file before it has checked them (findings 1 to 7). Two more were found in the code next to them, while the reproducers were written (the tokenizer trusts the type and the size of two of its keys). The tenth is a run time that grows with the square of the length of one word: the fuzzer did not find it, because its inputs are short, and a probe with one long word did. All ten were fixed in the step F1-fix-a (see Findings); their inputs are in `tests/fuzz/regress/` with the names `f1a-NN-...`.

## Corpora

- `tests/fuzz/make_seeds.py` (Python 3, standard library only, no model needed) writes the seed corpora of the three targets into `tests/fuzz/corpus/`. They are committed, so that the replay tests need no Python. `gguf` has small files that reach each part of the reader and a synthetic vocabulary; `profile` has the files of `profiles/`, the examples of the runbook and the texts of the unit tests; `tokenizer` has the texts of `tests/data`, the pieces of the chat templates, the texts of the saved requests and answers of the server and agent corpora, and hand-written texts (scripts, emoji, combining marks, invalid UTF-8).
- The dictionaries are `tests/fuzz/gguf.dict`, `profile.dict` and `tokenizer.dict`.
- Rules: each committed file is at most 64 KiB, each corpus at most 2 MiB. Larger corpora, and everything made from a real model, stay outside the repository. Never commit a model file or a header-only vocabulary.
- After a campaign, make the corpus small again with `-merge=1`: `fuzz_gguf -merge=1 NEW tests/fuzz/corpus/gguf found/gguf`.

## Findings

A finding is a minimal input, its sanitizer report and the file and line of the cause. The class is one of `memory`, `ub`, `hang`, `huge-alloc` and `logic`. Fixes to the engine files are made in the engine lane, not on the fuzz branch; the fix adds the input to `tests/fuzz/regress/<target>/`. The ten findings of F1-a are fixed: the counts, sizes and types of a GGUF are checked before they are used (findings 2 to 6 and 9, in `gguf.c`), the tokenizer refuses a vocabulary that is not an array of strings, a token-type array that is not int32 or is shorter than the vocabulary, and copies the types (findings 1, 7 and 8), and the merge of one word takes O(m log m) time (finding 10). The replay `fuzz_replay_gguf` fails on an allocation of more than 256 MiB (`max_allocation_size_mb`), so that a count that is not refused fails the test; `fuzz_replay_tokenizer` has a time limit of 20 s. Two more tests guard the merge: `bpe_merge_diff` compares it with the scan that it replaced, token by token (on the real vocabularies when `SLUICE_FUZZ_VOCAB` names one, on synthetic ones otherwise, among them vocabularies whose merge results are not tokens, so that the byte fallback runs), and `bpe_merge_speed` fails if a word of 64 KiB takes more than 3 s (`tests/test_bpe_merge.c`). `gguf_refusals` (`tests/test_gguf_refusals.c`) opens every file of `tests/fuzz/regress/gguf/` and checks the message of its refusal, because the replay only sees a crash: a check that is taken out and replaced by a later one (the file is still refused, with another message) would pass the replay. When a regress input of the GGUF is added, add its line to the table of that test: the test fails for a file of the directory that has no line.
