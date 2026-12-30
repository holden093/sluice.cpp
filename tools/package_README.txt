sluice @VERSION@: precompiled programs for a laptop with an Intel Lunar Lake CPU and GPU

This is a personal experiment: I started sluice to learn C and how large language models work, and AI coding agents wrote all of the code
under my direction ("vibe coded").

The project publishes no binary, because sluice-server contains code of Intel's compiler library (libirc). This tarball was
built with tools/package.sh from the source tree of sluice. Build your own the same way.

sluice runs Qwen4-35B-A3B on the laptop's built-in GPU.

  bin/sluice-server   keeps a model loaded and answers HTTP/Unix socket requests
  bin/sluice-agent    a coding agent (auto-starts sluice-server when needed)
  bin/sluice-cli      plain chat client (symlink to sluice-agent, no coding tools)
  bin/sluice-download downloads and verifies pinned model files

The programs find their files relative to bin/. Keep the folders bin/ and share/ together.
Default model and server settings live in share/sluice/config.json (override with ~/.config/sluice/config.json or --config).


What it needs

- Linux on x86-64.
- An Intel Lunar Lake CPU, with the AVX2, FMA, F16C and AVX-VNNI-INT8 instructions, and its GPU. The GPU code runs on no other GPU.
  On a CPU that has AVX but lacks one of the others, the programs print one line that names what is missing and exit with status 7.
  On a CPU without AVX, or where the system does not switch AVX on, sluice-server ends with an illegal instruction and no message.
- These packages, which are not in this tarball:
  - Intel's oneAPI 2026.2 runtime with UMF and TCM (TCM brings libhwloc), in /opt/intel/oneapi.
  - The Level Zero loader, version 1.34 or newer.
  - Intel's GPU driver 26.40 (1.18.40196 or newer).
  - For sluice-agent: bubblewrap (the program bwrap).
  How to install them: on Ubuntu 26.04, run "tools/setup.sh --route runtime". The script is in the source tree of sluice, and you can copy
  it alone to this laptop. By hand: docs/runbook/setup.md in the source tree.
  "ldd bin/sluice-server" shows "not found" beside a library that is missing.
- A model file. docs/models/supported-files.md in the source tree lists the files that work and where to download them.


First run, in this folder

  bin/sluice-cli
  bin/sluice-cli -p "Why is the sky blue?"

The coding agent (auto-starts a private server for the session):

  bin/sluice-agent --project <your project folder>

Or start the shared server directly from config.json:

  bin/sluice-server
  bin/sluice-agent --project <your project folder>


Licences

The licence of sluice and those of the code that it includes are in share/doc/sluice/. The links in CHANGELOG.md there point into the
source tree.
