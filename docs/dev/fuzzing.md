# Fuzzing

A fuzzer feeds a program with many generated inputs and watches for crashes. sluice reads files that nobody has checked: a model (GGUF), a profile or config file that a user edits, text for the tokenizer, an HTTP request, the answer of a server. Each of these readers has a fuzz target.

## The targets

| Target | What gets the input | Where |
|---|---|---|
| `fuzz_http` | The whole HTTP path of `sluice-server`, with a small engine inside the harness. | `tests/server/fuzz/`, [docs/dev/server.md](server.md#fuzzing) |
| `fuzz_request` | The two readers of a request body, OpenAI and Anthropic. | `tests/server/fuzz/`, [docs/dev/server.md](server.md#fuzzing) |
| `fuzz_agent_client` | The agent's reading of a server's answer: HTTP, the event stream and the JSON in it. The input can choose where the stream is cut. | `tests/agent/fuzz/fuzz_client.c`, [docs/dev/agent.md](agent.md) |
| `fuzz_sse` | The reassembly of an event stream that comes in pieces: the events must not depend on where the pieces end. | `tests/fuzz/fuzz_sse.c` |
| `fuzz_status` | The agent's reading of `GET /v1/sluice/status`: the JSON, and a whole HTTP answer as the poller holds it. | `tests/fuzz/fuzz_status.c` |
| `fuzz_command` | The `## Read-Only Allowlist` of an AGENTS.md, and the judging of command lines against it. | `tests/fuzz/fuzz_command.c` |
| `fuzz_toolcall` | The tool calls of the model: the name and the JSON arguments of `read_file`, `search`, `edit_file` and `run_command`. | `tests/fuzz/fuzz_toolcall.c` |
| `fuzz_files` | The files that the agent reads back: a saved session, the input history, a prompt file. | `tests/fuzz/fuzz_files.c` |
| `fuzz_gguf` | A GGUF file. | `tests/fuzz/fuzz_gguf.c` |
| `fuzz_profile` | The text of a profile or of a config file. | `tests/fuzz/fuzz_profile.c` |
| `fuzz_tokenizer` | Text, for the tokenizer and for the two pre-tokenizers. | `tests/fuzz/fuzz_tokenizer.c` |

The first three are described where they live (`fuzz_agent_client` also below). This page describes the other six of the agent's input handling (F1-b), the three engine parsers (F1-a) and what all targets have in common. The engine parsers need no agent (`-DSLUICE_SERVER_CORE_ONLY=ON` is enough); the agent targets need `-DSLUICE_AGENT=ON` too.

### `fuzz_gguf`

The input is a minimal GGUF file (in `.sluice` v1 builds, GGUF serves standalone `BF16` n-gram tables, `F32`/`BF16`/`F16` debug/oracle models, LoRA adapters, and control vectors; legacy quantized GGUF types are refused). The harness gives it to `gguf_open` through a memory file (`memfd_create`, the path `/proc/self/fd/N`): the reader opens a path, and the file needs no flag that a memory file refuses. If the file opens, the harness reads every key (`gguf_find_kv`, `gguf_u32`, `gguf_f32`, `gguf_string`, `gguf_string_array` for the keys whose type allows it), looks up every tensor (`gguf_find_tensor`, `gguf_row_bytes`), calls `gguf_identity`, `profile_model_names`, `arch_from_gguf`, `settings_apply_gguf`, and then `tokenizer_create` with one `tokenizer_encode` and `tokenizer_decode`. At the end it closes the file.

Not covered: split models (`gguf_open_first` and the parts found by name: the memory file has no such name), n-gram tables (`gguf_open_with`), and loading a model (hyperparameters, the tensor checks of `model.c`): they do not link on a machine without AVX-VNNI-INT8.

### `fuzz_profile`

The first byte chooses the format: an even byte is a profile (`profile_parse`), an odd byte is a config file (`config_parse`). The rest is the text. A text that parses is used: every preset is looked up and applied (`settings_apply`, or `config_effective` and `settings_apply_cfg` for a config file), the effort functions run and `settings_print` writes to `/dev/null`. A parse that fails must say why. This target does not stop with `die()`: it keeps leak detection on.

Not covered: `profile_resolve` and `config_load`, which read files by name.

### `fuzz_tokenizer`

The input is text. Each input goes through the tokenizer and through both pre-tokenizers.

- `tokenizer_encode` must return ids that are in range.
- For valid UTF-8, decoding the ids and joining the pieces must give the input back, byte for byte. (Decode hides control tokens by default, so the harness makes them visible first, with `tokenizer_add_render`.)
- Each pre-tokenizer alone (`pretok_qwen35`, `pretok_qwen4`, `pretok_tekken` and `pretok_tekken_num3`) must cut the text into non-empty words that cover it, in order, without a gap or an overlap. For `qwen4`, `tekken` and `tekken-num3` the cover is the text in which each invalid byte has become U+FFFD (`EF BF BD`), as `src/pretok_qwen4.c` and `src/pretok_tekken.c` say.

The vocabulary is loaded once, on the first input:

- **Synthetic** (the default, used by the replay test): a GGUF image that the harness builds in a memory file. It has the 256 byte tokens, merges for 29 common words, the special tokens of the chat templates (`<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>` and others) and a token of type "unused". It is built for `qwen4exp` with pre-tokenizer `qwen4` (the retired Qwen3.6 architecture descriptor was removed; `src/pretok_qwen35.c` remains as the splitter helper called by `src/pretok_qwen4.c`). Nothing binary is committed for it.
- **Real**: with `SLUICE_FUZZ_VOCAB=FILE` the tokenizer of that file is used instead. The file is a header-only GGUF (no tensors) of a real model. `tests/fuzz/extract_vocab.py MODEL.gguf OUT.gguf` makes one: it opens the model read-only, reads only the header (about 11 MB of a file of tens of GB) and copies `general.architecture` and every `tokenizer.*` key. Do not commit these files.

Not covered: `tokenizer_add_stop`, and the profile-driven `tokenizer_add_render_list`.

## The agent's input handling

The agent's inputs are what a server sends, what the model asks for and what is stored in files it reads back. The targets make no network connection, change no file of the project and run no command. Their files live in a work directory, `$SLUICE_FUZZ_WORK` or `./fuzz-work` (a project folder with a few files, and a state folder), which the harness makes.

### `fuzz_agent_client` and `fuzz_sse`

`fuzz_agent_client` (A4c) reads an HTTP answer, the event stream in it and the JSON of the events, with `client.c` compiled into the harness. The first byte of its input: bit 0 says whether the bytes are a whole HTTP answer or only the body of a `200` stream, and bits 1 to 7 give the size of the pieces in which the stream is fed (less one). The value 127 in bits 1 to 7 lets the input choose the cuts: the next byte is a count N, the N bytes after it are piece sizes (less one), used in turn over and over, and the stream follows.

`fuzz_sse` is the event reader alone (`sse.c`), which is fast. Its input is a count N, N piece sizes and the stream. It checks that the events are the same when the stream is fed in one piece and in the pieces of the input, and, for a stream without a zero byte, that they are the events of a reference reader written from the rules in `sse.h` (`sse.c` reads a line as a C string, so a zero byte is left out of that second check).

### `fuzz_status`

The first byte chooses: even, the rest is JSON for `status_parse`; odd, the rest is the bytes of a whole HTTP answer, given to the poller's own `finish()` as it holds them after reading the socket (with the zero byte that the reader puts after what it read). Every text of the result must be zero-ended inside its array and without control characters, and every number must be absent (negative) or sane.

### `fuzz_command`

The input is the text of an AGENTS.md, then a zero byte, then command lines, one per line. Without the zero byte the whole input is the AGENTS.md, and the lines are a fixed set. Each line is judged with the allowlist and without one (`command_classify`). Checks: a command that is allowed has words (ended by NULL), no reason why not, no `sudo`, `su`, `doas` or `pkexec` as its first word, and was allowed by an allowlist; a command that is not allowed has no words and a reason.

### `fuzz_toolcall`

The first byte chooses the kind of call (modulo 6: `read_file`, `search`, `edit_file`, `run_command`, a name that is no tool, and a structured edit). The rest is the text of the arguments, except for the structured edit: its second byte chooses the file to edit (one of the fixture's files, or, one past them, the path that the text names), and the text is the old text, a zero byte, the new text (the path first and another zero byte when the path is the text's). The harness writes the JSON itself, so the fuzzer works on the old and the new text (empty, with CR LF, spanning the whole file) and not on the JSON. The harness calls `tool_run` with a user who says no to every question, with no allowlist (so no command runs without a question), and an edit that stops at the proposal. `read_file` and `search` run, in a child process as in the agent, in the small project of the work directory.

The project has the files that the proposal's own checks look at: a file with CR LF endings and one with mixed endings, a file with a zero byte and files that are not UTF-8 (Latin-1, an encoded surrogate), a read-only file, one that nobody can read, an empty file, one without a final newline, a folder, a named pipe, a file over the 8 MiB limit (sparse), links, a secret, a hidden file, and the agent's own state folder inside the project (so that a path to its files is refused). Checks: a failed call has a result that begins with `error: `, every result is valid UTF-8, no file was written and no command ran.

What the edit's proposal (`edit_propose`) reaches, measured over the corpus (clang source coverage, `replay_toolcall`): 92.5% of the lines of the proposal's functions (`is_text`, `read_at`, `open_target`, `is_crlf`, `endings`, `one_replacement`, `fill`, `edit_propose`; 13 of 173 lines missed), against 84.4% before the fixture had these files and the structured edit (27 missed). Not reached from the input: a failed `read` of a file, and a file that grows while it is read (they need a failing disk or a race); out of memory (three lines); an old or new text that is not UTF-8 (the JSON reader of the tool refuses it first); a file of another user (the harness cannot make one without root); and "the result would be too large" (a file within a few bytes of the 8 MiB limit: each hit would read and compare 8 MiB, which makes the fuzzer five times slower). The rest of `edit.c`, applying and undoing a change (snapshots, the log, `write_proposal`, `unchanged`, `replace`, `take_back`), is not driven: every question is answered no, so no file is ever written. That part of `edit.c` is 0% covered; it has its own tests (`agent_edit`).

### `fuzz_files`

The first byte chooses the file (modulo 4): a session, an input history, a prompt file read for its sections `[system]` and `[compact]`, or for all three sections. The rest is the content. A session and a history are written into the state folder of the work directory, where the agent saves them, and read the way the agent reads them (list, latest, replay, reopen and add to; open, add, open again). The text `/fuzz/project` in a session is replaced by the path of the harness's project: a session of another project is refused, as it should be.

Not covered: the screen (`ui.c`, `screen.c`) and what it does with the events of a session, the poller's use of a socket, and the programs that a command starts.

## Reaching the depth of a harness

A replay that only runs the first lines of a harness passes for nothing. Each harness counts every input it is given (`fz_input`), says at its first input which stages the corpus must reach and what share of the inputs must get there (`fz_expect`, in parts per ten thousand, and at least one), and counts every time an input gets there (`fz_reach`). The replay tests set `SLUICE_FUZZ_REACH_CHECK=1`: when the program ends, it checks the counts and exits with 3, naming the stage, if one is short. A fuzzer run does not set the variable. So a harness that stops after the header of the GGUF, that never calls the tool, or that stops early on most inputs and goes deep on a few, fails its replay test even when nothing crashes.

The shares are set from the committed corpus: half of the share that the corpus measures for the stage (at most one per input, at least one in all; a few stages are counted once per command line or per vocabulary, not once per input, so their count can exceed the number of inputs and the cap of one per input means that a harness that stops early on half of its inputs still meets them: `command-ask`, `command-elevated`, `encoded` and `split-compared` of the tokenizer; the other stages of the same harnesses catch the early stop). `tests/fuzz/support.c` prints the measurement with `SLUICE_FUZZ_REACH_REPORT=1`; after the corpus of a target is changed (a merge after a campaign), run the replay with it and set the numbers again with `python3 tests/fuzz/set_shares.py BUILD_DIR` (it rewrites the numbers in the harness files from the replay programs of that build). The limits of the check: it counts, it does not tell which inputs get deep; a stage that the corpus reaches only once or twice (the rare refusals of an edit, `edit-refused-zero-byte`) still needs only that one hit; and the shares move with the corpus, so a merge that drops the inputs of a stage fails the test, which is the point.

## How a refusal is handled

The engine parsers refuse a bad file with `die()`, which ends in `exit(1)` (`src/util.c`). For a user that is the right answer: a message and an end. For a fuzzer, `exit()` looks like a crash, and most inputs are refused.

The targets are linked with `-Wl,--wrap=exit`. The call of `die()` to `exit()` goes to `__wrap_exit()` in `tests/fuzz/support.c`. While an input runs inside `fz_call()`, it jumps back to `fz_call()`, which reports "refused". Otherwise it calls the real `exit()`. `src/util.c` is not changed.

A refusal loses the memory that was allocated before it. So `fuzz_gguf` and `fuzz_tokenizer` run with `ASAN_OPTIONS=detect_leaks=0`. (The replay tests of these two set it themselves in a sanitizer build.) `fuzz_profile` refuses with a NULL result and a message, and keeps leak detection on.

An allocation that is far too big for a small input is a finding of class `huge-alloc`, even though the program would stop with "out of memory": a count of 2^40 in a file of 24 bytes must be refused before the allocation.

## The architecture registry stand-in

`tokenizer_create()` calls `arch_from_gguf()`, and the real architecture descriptors point to the forward pass, which does not build without AVX-VNNI-INT8. The targets link `tests/fuzz/fuzz_arch.c` instead of `src/arch.c`. It has the same `arch_find`, `arch_list` and `arch_from_gguf`, over the `qwen4exp` descriptor with only the fields that the tokenizer and the pre-tokenizers read: `name`, `key_prefix` and `default_pretok`, with the values of `src/arch_qwen4exp.c` (the lines are in the comment of the file). No target links `quant.c`, `model*.c`, `arch_qwen*.c`, a kernel, `sycl/` or the `sluicecore` library; `nm` on the executables shows none of their symbols.

## Replay tests

Each target also builds as a replay program (`replay_gguf`, `replay_profile`, `replay_tokenizer`, `replay_sse`, `replay_status`, `replay_command`, `replay_toolcall`, `replay_files`, and `replay_agent_client`, with any compiler) that runs every file of its corpus and of `tests/fuzz/regress/<target>/` once. They are the tests `fuzz_replay_gguf`, `fuzz_replay_profile`, `fuzz_replay_tokenizer`, `fuzz_replay_sse`, `fuzz_replay_status`, `fuzz_replay_command`, `fuzz_replay_toolcall`, `fuzz_replay_files` and `agent_fuzz_replay_client`, and they take seconds (`fuzz_replay_toolcall` and `fuzz_replay_files` write into their work directory under the build directory and take a little longer). The replay tests also set `SLUICE_FUZZ_REACH_CHECK=1` (see above). The replay driver is `tests/server/fuzz/replay.c`, the same as for the other targets: its first argument is the corpus directory, which must hold at least one file (else it stops with "no inputs in ..."); the other arguments are directories of reproducers, which may be empty or absent. The tests `fuzz_replay_empty` and `fuzz_replay_empty_agent` check that each replay program refuses an empty corpus.

`tests/fuzz/regress/<target>/` holds the reproducers of fixed bugs. A finding that is still open is not put there (the replay would fail until the fix); the fix puts it there.

To run the replay tests with the checkers, configure with `-DSLUICE_SANITIZE=address,undefined`.

A replay test of a finding that needs a build without the alignment check (finding 8 of F1-a is one: on the strict build its inputs stop at finding 1 first) must say so, or the finding it depends on must be fixed first. All ten findings of F1-a are fixed, so no replay needs it today.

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

The agent targets need `-DSLUICE_AGENT=ON` as well and are run in the same way (`fuzz_sse`, `fuzz_status`, `fuzz_command`, `fuzz_toolcall`, `fuzz_files`, `fuzz_agent_client`); `fuzz_agent_client` takes its corpus from `tests/agent/fuzz/corpus` and its dictionary from `tests/agent/fuzz/client.dict`. They keep leak detection on (the agent frees what it allocates). `SLUICE_FUZZ_WORK` names the work directory, which a run may use again. Run one fuzzer at a time per work directory.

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

## First campaign of the agent targets

On 2026-12-11, on one core of the same machine, the six agent targets ran one after the other from their seed corpora:

| Run | Time | Inputs | Result |
|---|---|---|---|
| `fuzz_sse` | 10 min, and 10 min again after the fix and a stronger reference | 50 million, 31 million | nothing in the first run; the second run, after the reference read a line as a C string, found nothing more |
| `fuzz_status` | 10 min | 70 million | nothing |
| `fuzz_files` | 20 min | 5.5 million | nothing |
| `fuzz_agent_client` | 20 min | 58 million | nothing |
| `fuzz_command` | 5.5 min, then 20 min after the fix | 2.3 million in the second run | one crash in the first run (an empty quoted word before a redirect), fixed; nothing after |
| `fuzz_toolcall` | 1 min, then 20 min after the fix, then 20 min again with the project and the structured edit of the review (round 2) | 11.5 million in the second run, 19.4 million in the third | the same crash, through `run_command`; nothing after |

Three problems of the agent were found and fixed on the branch, each with its input in `tests/fuzz/regress/` (the replay fails without the fix): `strspn(NULL)` for a command that begins with an empty quoted word and a redirect (`command.c`, a crash of the agent); a line of one zero byte that ended an event (`sse.c`); and `history_add` with an entry of the list as its argument (`history.c`, a use after free that no caller causes). The rest of the findings that the first campaign of the harnesses showed were bugs of the harnesses.

## Corpora

- `tests/fuzz/make_seeds.py` (Python 3, standard library only, no model needed) writes the seed corpora of the three targets into `tests/fuzz/corpus/`. They are committed, so that the replay tests need no Python. `gguf` has small files that reach each part of the reader and a synthetic vocabulary; `profile` has the files of `profiles/`, the examples of the runbook and the texts of the unit tests; `tokenizer` has the texts of `tests/data`, the pieces of the chat templates, the texts of the saved requests and answers of the server and agent corpora, and hand-written texts (scripts, emoji, combining marks, invalid UTF-8).
- The dictionaries are `tests/fuzz/gguf.dict`, `profile.dict` and `tokenizer.dict`.
- Rules: each committed file is at most 64 KiB, each corpus at most 2 MiB. Larger corpora, and everything made from a real model, stay outside the repository. Never commit a model file or a header-only vocabulary.
- After a campaign, make the corpus small again: `fuzz_gguf -merge=1 -set_cover_merge=1 NEW found/gguf`, with the seeds copied into `NEW` first (`-set_cover_merge=1` keeps a small set that covers what the runs covered; plain `-merge=1` keeps every file with a new feature and fills the limit quickly). If the result is over 2 MiB, offer only the files of the runs up to a smaller size.

## Seeds of the agent targets

`tests/fuzz/make_agent_seeds.py` (Python 3, standard library only) writes the seeds of the agent targets. It records, from the stand-in server (`test_api_main`, built by the core-only build with the agent), the streams that each `stub:` word makes and the answer to `GET /v1/sluice/status`; it takes the tool calls out of those streams; it reads the AGENTS.md files and the run records of the task set `tests/agent/tasks/v1/`; it reads the prompt files of `src/agent/models/`; and it takes the session and history files that `tests/agent/test_session.py` saved (give the state folders with `--state`). Run `python3 -I tests/fuzz/make_agent_seeds.py --server build/test_api_main --state DIR` from the repository root. The output is committed. (No code of the agent reads a run record: the records are sources of command lines.) The corpora of `fuzz_sse`, `fuzz_status`, `fuzz_command`, `fuzz_toolcall` and `fuzz_files` are in `tests/fuzz/corpus/`; the new seeds of `fuzz_agent_client` are in `tests/agent/fuzz/corpus/` with the names `f1b_*`.

## Findings

A finding is a minimal input, its sanitizer report and the file and line of the cause. The class is one of `memory`, `ub`, `hang`, `huge-alloc`, `leak` and `logic`. Fixes to the engine files are made in the engine lane, not on the fuzz branch; the fix adds the input to `tests/fuzz/regress/<target>/`. The ten findings of F1-a are fixed: the counts, sizes and types of a GGUF are checked before they are used (findings 2 to 6 and 9, in `gguf.c`), the tokenizer refuses a vocabulary that is not an array of strings, a token-type array that is not int32 or is shorter than the vocabulary, and copies the types (findings 1, 7 and 8), and the merge of one word takes O(m log m) time (finding 10). The replay `fuzz_replay_gguf` fails on an allocation of more than 256 MiB (`max_allocation_size_mb`), so that a count that is not refused fails the test; `fuzz_replay_tokenizer` has a time limit of 20 s. Two more tests guard the merge: `bpe_merge_diff` compares it with the scan that it replaced, token by token (on the real vocabularies when `SLUICE_FUZZ_VOCAB` names one, on synthetic ones otherwise, among them vocabularies whose merge results are not tokens, so that the byte fallback runs), and `bpe_merge_speed` fails if a word of 64 KiB takes more than 3 s (`tests/test_bpe_merge.c`). `gguf_refusals` (`tests/test_gguf_refusals.c`) opens every file of `tests/fuzz/regress/gguf/` and checks the message of its refusal, because the replay only sees a crash: a check that is taken out and replaced by a later one (the file is still refused, with another message) would pass the replay. When a regress input of the GGUF is added, add its line to the table of that test. Current entries include `legacy_q4k_refused`, which guards that the minimal GGUF reader refuses legacy quantized GGUF tensor types (`2..29`, `31..40`) with a message pointing to `.sluice` v1.
