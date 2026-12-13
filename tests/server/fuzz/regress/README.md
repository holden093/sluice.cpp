# Reproducers

Each file in `http/` or `request/` is a small input that once broke its fuzz target. The tests `server_fuzz_replay_http` and `server_fuzz_replay_request` run them all, with the seed corpus. See [docs/dev/server.md](../../../../docs/dev/server.md).
