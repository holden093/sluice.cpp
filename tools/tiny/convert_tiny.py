#!/usr/bin/env python3
"""Converts the tiny Qwen4 checkpoint (q4tiny.py weights) to a GGUF file with llama.cpp's own converter (conversion/qwen4exp.py at the reference commit).

usage: convert_tiny.py LLAMA_CPP_DIR HF_DIR OUT.gguf f32|bf16|f16

One deviation from running convert_hf_to_gguf.py itself: the converter names the pre-tokenizer by the hash of what the *real* Qwen4 tokenizer makes of a test string
(get_vocab_base_pre); the tiny tokenizer (a few hundred merges trained on a small text) has another hash, so the pre-tokenizer name is set to the one the real file has
("qwen4"). Nothing else of the converter is changed; the token ids of the tests are given directly, so the vocabulary's merges do not matter to the checks."""
import os
import sys


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    llama, hf, out, outtype = sys.argv[1:]
    sys.path.insert(0, os.path.join(llama, "gguf-py"))
    sys.path.insert(0, llama)
    import convert_hf_to_gguf as conv  # noqa: E402
    from conversion.qwen4exp import Qwen4ExpTextModel  # noqa: E402
    Qwen4ExpTextModel.get_vocab_base_pre = lambda self, tokenizer: "qwen4"
    sys.argv = ["convert_hf_to_gguf.py", hf, "--outfile", out, "--outtype", outtype]
    conv.main()


if __name__ == "__main__":
    main()
