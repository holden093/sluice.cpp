# Header files of the published Qwen4 files (test `q4_ple_headers`)

`test_q4_loader WORKDIR - HEADER_DIR` (ctest `q4_ple_headers`, `-DSLUICE_TEST_PLE_HEADERS=HEADER_DIR`) makes a sparse file of the real size from each header file below, in the work folder, and runs the loader's open and the descriptor's check on the pairs of a model file and an n-gram table file: no weights are read, nothing is loaded. The header files are the first bytes of the published files (never the weights; do not commit them). Make them with `head -c N FILE > NAME`:

| Header file | From | First N bytes | Size of the real file |
|---|---|---|---|
| `gsq-iq3xxs-part1.hdr` | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 11,010,000 (the header ends at 11,006,722) | 15,537,914,144 |
| `unsloth-q8kxl-part1.hdr` | `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | 11,010,000 (ends at 11,006,556) | 40,530,169,952 |
| `unsloth-iq4xs-part1.hdr` | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 11,010,000 (ends at 11,006,548) | 20,516,282,464 |
| `unsloth-iq4xs-part2.hdr` | `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` (the IQ4_NL table) | 4,096 (ends at 173) | 11,520,258,240 |
| `unsloth-engram-bf16.hdr` | `Qwen4-35B-A3B-engram-BF16-unsloth.gguf` (header says part 1 of 1) | 4,096 (ends at 173) | 40,960,917,696 |
| `daslab-ngram-bf16.hdr` | `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` of the DASLab repository (header says part 2 of 2) | 8,192 (ends at 173) | 40,960,917,696 |
| `daslab-ngram-q8_0.hdr` | `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` of the DASLab repository (part 2 of 2) | 8,192 (ends at 173) | 21,760,487,616 |

The two DASLab table headers can be fetched without the whole file: `curl -L -r 0-8191 -o daslab-ngram-q8_0.hdr https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (the pinned revision, [supported files](../docs/models/supported-files.md#download-pinned-revisions)).
The tables hold one tensor, `per_layer_token_embd.weight`, 128 x 160,003,584 values: BF16 (Unsloth's engram file and DASLab's BF16 table), Q8_0 (DASLab's second table, 136 bytes a row) or IQ4_NL (part 2 of Unsloth's UD-IQ4_XS).

## Real Q8_0 rows (`tests/data/ple_q8_0_rows.raw` and `.f32`, test `q4_loader`)

`.raw` is 544 bytes: rows 0, 1, 12345 and 160003583 of DASLab's `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (136 bytes each, read by HTTP range at offset 192 + row x 136; the data starts at 192 after the 173-byte header). `.f32` is their dequantisation (d = fp16 of the block, value = q x d, as float32), made with python's `struct`. The test decodes the rows with `quant_decode_row` and compares bit for bit.
