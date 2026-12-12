# Runbook: the server

`sluice-server` keeps one model loaded and answers requests over HTTP, in the form of OpenAI's and Anthropic's APIs. What the requests and answers look like is on [the API page](../dev/server-api.md); how the program works is on [the server's page](../dev/server.md#the-real-engine). It is new: it has been run only with small test models on the CPU, not yet with a real model or the GPU.

## Start it

1. Build it with the rest: `cmake --build build`. The program is `build/sluice-server`. A build with `-DSLUICE_SERVER_CORE_ONLY=ON` does not make it.
2. Start it:

       build/sluice-server --model /path/to/model.gguf

   It loads the model, then writes `sluice-server: listening on 127.0.0.1 port 8080` on the error output and `listening 8080` on the standard output. Nothing is answered before the load is done.
3. Send it a request:

       curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "hello"}]}'

4. Stop it with Ctrl-C or `kill`.

## The options

The model and the settings are resolved as for `sluice`: the profile, the config file ([Settings](settings.md#the-config-file-settings-once)) and then the flags. `sluice-server --help` prints this list.

| Flag | What it does |
|---|---|
| `-m`, `--model FILE` | The model. Without it, the config file's `model`. |
| `--config FILE`, `--no-config` | Another config file, or none. |
| `-P`, `--preset NAME` | A preset of the model's profile, the default for requests that name none. |
| `-c N`, `-b N`, `-t N` | Context size in tokens (default 32768), prompt batch (default 2048), threads. |
| `--cpu`, `--gpu` | Where the model runs. Without either, the config key `device`, else the GPU where the build has one. |
| `--ngram-table FILE` | Qwen4 only: the n-gram table file. |
| `--cache-mib N` | The routed expert cache in MiB. The restore points come out of it. |
| `--draft-max N` | Drafting with the model's draft head (0: off). |
| `--restore-points-mib N` | MiB for the restore points (default 512, 0: none; [memory](memory.md#restore-points-of-the-server)). It wins over the config key `restore_points_mib`. |
| `--host ADDR`, `--port N` | Where to listen on TCP (default `127.0.0.1` and 8080; port 0 lets the system choose). |
| `--unix PATH` | A Unix socket. Given without `--host` and `--port`, there is no TCP listener. The directory must be yours with mode 0700. |
| `--api-key-file FILE` | The first line of the file is the key that TCP requests must send. |
| `--allow-open-bind` | Listen on an address beyond this machine without a key. Do not do this. |
| `--queue N` | Requests that may wait behind the running one (0 to 64, default 4). |
| `--max-prompt-bytes N`, `--max-prompt-tokens N` | The caps of one request's prompt ([limits](../dev/server-api.md)). |

The server does not take the sampling flags of `sluice` (`--temp` and so on): a request gives them, and what it leaves out comes from the profile, the config file and the preset.

## What is different from sluice

- There is no memory governor and no idle release in the server: the expert cache has a fixed size (`cache_mib` less the restore points). The governor comes to the server with step M2p-d.
- The server holds one conversation. A request that continues it reuses what was computed; another conversation starts over.

## Errors

A bad option or a model that cannot be opened writes `error: ` and a reason, and the program ends with exit code 1.
