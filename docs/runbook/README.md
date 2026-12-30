# Runbook

This is the guide for the person who sets up and runs sluice. It assumes that you know Linux and a shell, but not the code of sluice. Every command runs from the repository root. sluice writes its messages and statistics to stderr and the generated text to stdout.

Every error message in this guide begins with `error: ` and ends the run with exit code 1. There is one exception: on a CPU that has AVX but lacks another needed instruction set, `sluice-server`, `sluice-agent`, `sluice-cli`, and `sluice-download` print the message and end with exit code 7. Without AVX, `sluice-server` can end with an illegal instruction and no message ([Troubleshoot](troubleshooting.md#troubleshoot)). A run with a bad option prints the usage text and ends with exit code 2.

The guide does not depend on one model. Facts about a model are on its page in [models](../models/README.md). The words are in the [glossary](../glossary.md). A picture of the whole flow is in the [overview](../overview.md).

## Which page answers which question

| Question | Page |
|---|---|
| What does my machine need? How do I get the model and build the program? How do I start it the first time? | [Set up](setup.md) |
| How do I download and verify pinned model files? | [Download models](download.md) |
| How do I run plain chat (`sluice-cli`), a one-shot prompt, or the coding agent? | [Run](running.md) |
| How much memory does it use? How do I set the cache size, the governor, the idle release, the preload and the power limit? | [Memory and power](memory.md) |
| How do I serve the model over HTTP or Unix socket? | [The server](server.md) |
| How do I use the coding agent, auto-start, approve what it does, and keep a long conversation going? | [The agent](agent.md) |
| What are all the command-line flags for `sluice-server`, `sluice-agent`, `sluice-cli`, and `sluice-download`? | [All options](options.md) |
| How do I change the sampling, the presets, the profile, `config.json`, or an environment switch? | [Settings](settings.md) |
| How do I run the tests and the benchmarks? | [Tests and benchmarks](tests.md) |
| How do I set up and run Qwen4 with `sluice-server`, `sluice-cli`, and `sluice-agent`? | [Qwen4 server and agent](test.md) |
| It is slow, it was killed, the GPU is not found, or I have an error message. | [Troubleshooting](troubleshooting.md) |

## Where the old section numbers went

Earlier text and some messages of the program refer to the sections of the old single-file runbook by number. The table gives the new place.

| Old section | New place |
|---|---|
| 1 Check the prerequisites, 2 Get the model file, 3 Build, 4 First run | [setup.md](setup.md) |
| 5 Choose the memory settings, 11 Recommended settings (power cap and cache) | [memory.md](memory.md) |
| 6 Use the prompt cache, 13 Conversations, 14 Full-screen use, 15 Tools | [running.md](running.md) |
| 7 Environment switches, 12 Presets and model profiles, 16 The config file | [settings.md](settings.md) |
| 8 Run the tests, 9 Benchmark | [tests.md](tests.md) |
| 10 Troubleshoot | [troubleshooting.md](troubleshooting.md) |
