# Vendored libraries

Three libraries are part of this repository: `yyjson` and `llhttp` for the server (`src/server/`), and `stb_image` for image decoding in `src/vision/`. The build never downloads or generates them. Checked on 2026-12-07 (`stb_image` added 2026-12-31).

## Notices

- **yyjson** 0.13.0, Copyright (c) 2020 YaoYuan, MIT License: [yyjson/LICENSE](yyjson/LICENSE).
- **llhttp** 9.5.0, Copyright Fedor Indutny, 2018, MIT License: [llhttp/LICENSE](llhttp/LICENSE) and [llhttp/LICENSE-MIT](llhttp/LICENSE-MIT).
- **stb_image** 2.34, Copyright (c) 2017 Sean Barrett, dual MIT / Public Domain (Unlicense): [stb/LICENSE](stb/LICENSE).

## Record

| | yyjson | llhttp | stb_image |
|---|---|---|---|
| Upstream | https://github.com/ibireme/yyjson | https://github.com/nodejs/llhttp | https://github.com/nothings/stb |
| Release (date) | 0.13.0 (2026-09-08) | 9.5.0 (2026-12-03) | v2.34 (2026-11-19) |
| Tag | `0.13.0` | `release/v9.5.0` (the generated C files) | vendored from `llama.cpp` `vendor/stb/stb_image.h` |
| Commit | `6447536015f3d600f3d65323b10976103b337ca7` | `ef74aca5c673d6f682214a63ec9f5d23aff977f4` | `reference/llama.cpp-qwen4-tie` |
| Archive | `/archive/refs/tags/0.13.0.tar.gz` | `/archive/refs/tags/release/v9.5.0.tar.gz` | single header |
| Archive SHA-256 | `34e0f62a2bc11ab20d601e8ca1cc2b2079503aa45119a19133d89d19b94a0fae` | `956d68fbe263eecd774aadc4e8880fdb380526f712745ab4ee1402d251a3b362` | `dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020` |
| Local patches | none | none | none |
| Build | `yyjson.c`, no options | `llhttp.c`, `api.c`, `http.c`; on x86-64 also `llhttp_sse42.c` with `-msse4.2` and `LLHTTP_SSE42_DISPATCH`, as upstream's CMakeLists.txt does | included from `src/vision/mmproj.c` with `STB_IMAGE_IMPLEMENTATION` and diagnostic pragmas |

Upstream's own build files, tests and fuzz targets are not copied.

Security advisories seen on 2026-12-07:

- yyjson: the project's GitHub advisories are GHSA-f4vc-345x-4mvm (versions up to 0.12.0, fixed in 0.13.0) and GHSA-q4m7-9pcm-fpxh (a double free by the caller, versions up to 0.8.0). Neither applies to 0.13.0.
- llhttp: the project's GitHub advisory list is empty. Its security fixes are announced with Node.js releases; the releases of June and July 2026 moved to 9.4.2 and 9.4.3. Issues 876 and 877 (August 2026) are in the area of the 9.5.0 changes.

## Files (SHA-256)

```
628168d68bb5a8a17e0bbefb3bd74e326e1edc20583d76f52f457c82c921867d  llhttp/LICENSE
ebca854e0134cd256d673627c20499f42577eb74bacf08b9f25b626a73c91277  llhttp/LICENSE-MIT
47ecc66bbd19aa6a50c16d4e3a1b3ece50a687a4bbc08defd719056a5e5f6d1a  llhttp/include/llhttp.h
5991f488c37fd8ac14a6601ec66cf314894c3ab17136bf1b4a334fd56ad8996c  llhttp/src/api.c
a1f2b23168f8e9b5bfa464c89027d3ca259fc649ae3d7e72bfff997d1aeb5d72  llhttp/src/http.c
a40d8546ea80981acab811bade686fbeaf2d595ffce158de81f965ddd189f36b  llhttp/src/llhttp.c
cfc14acf885060d2da48b9716ac946a021a13009a7c05fa3d61ac2d930e90d3d  llhttp/src/llhttp_sse42.c
3bfbd1f0845301b8231ef82b56d8a2285a066862ae7e30d379dbcdf0b8402cf2  llhttp/src/llhttp_sse42_rename.h
c6332e3ae364705906ce82eb41f758f9a9e39abf0a073377643a5c8973a7cf58  stb/LICENSE
dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020  stb/stb_image.h
45e384d3d52c73cba3a64d6e6c25d47cd738cd8a55c30629e3201046eda62947  yyjson/LICENSE
d2d58ef0a3b2267862dc363832c4f3185fd375aea933d5d3419d1a940d6ece2e  yyjson/yyjson.c
ef803cda5c06b8962face6dfa39c3284b3bcf3e73f4d7317664690cc779679ca  yyjson/yyjson.h
```

To check: `cd third_party && sed -n '/^```$/,/^```$/p' README.md | grep -v '^```' | sha256sum -c`
