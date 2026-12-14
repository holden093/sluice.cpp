#!/bin/bash
# Generates the Qwen4 tiny test set (docs/dev/testing.md, "Qwen4 tiny"): the random-weight checkpoint, its GGUF files, the PyTorch oracle and llama.cpp's own run, into DIR.
# Usage: tools/tiny/make_tiny.sh DIR LLAMA_CPP_DIR [PYTHON]
#   DIR            the output directory (outside the repository; nothing in it is committed); the ctest `q4_tiny` takes it as -DSLUICE_TEST_TINY_QWEN4=DIR
#   LLAMA_CPP_DIR  a llama.cpp checkout at 74e7f44650e264c311e777cd894e24f9847dc050 with llama-quantize and llama-imatrix built (build/bin/)
#   PYTHON         a Python with torch (CPU), transformers 5.27.1, safetensors, tokenizers, numpy (default /home/kevin/tools/q4tiny-venv/bin/python)
# Environment: REF_DUMP=path of ref_dump_q4 and REF_MTP=path of ref_mtp_q4 (tools/build_reference.sh with REF_FLAVOR=qwen4; defaults build/ref_dump_q4, build/ref_mtp_q4 of this
# repository; the llama.cpp runs are skipped when REF_DUMP is missing, the MTP runs when REF_MTP is). The noise builds build/ref_dump_q4_{r,n} and build/ref_mtp_q4_{r,n}
# (llama.cpp with -DGGML_LLAMAFILE=OFF and -DGGML_CPU_REPACK=OFF) are used when present. Needs g++ (tools/idx_sets.cpp) and curl.
# It writes DIR/{src,hf,gguf,oracle,oracle-q4k,oracle-q8,oracle-iq,oracle-nl,ref-q4k,ref-q8,ref-iq,ref-nl,SHA256SUMS}; every step is deterministic (the seed is in q4tiny.py), so a rerun gives the same files.
set -eu
dir=$(mkdir -p "$1" && cd "$1" && pwd)
llama=$(cd "$2" && pwd)
py=${3:-/home/kevin/tools/q4tiny-venv/bin/python}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
ref_dump=${REF_DUMP:-$repo/build/ref_dump_q4}
rev=849378c8db0d4537b7c6731738147378729d8920
cd "$dir"
mkdir -p src

# 1. the corpus the tiny BPE vocabulary is trained on: two files of Qwen's pinned checkpoint repository (Apache 2.0)
declare -A sum=([LICENSE]=bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a [encoding_qwen4.py]=65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7)
for f in LICENSE encoding_qwen4.py; do
    [ -f "src/$f" ] || curl -sfL -o "src/$f" "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/$rev/$f"
    [ "$(sha256sum "src/$f" | cut -d' ' -f1)" = "${sum[$f]}" ] || { echo "src/$f: wrong checksum"; exit 1; }
done
cat src/LICENSE src/encoding_qwen4.py > src/corpus.txt

# 2. the checkpoint, the oracle, the GGUF files (BF16 and F32 dense; sluice loads only files whose routed experts are quantized: Q4_K and Q8_0 here)
[ -f hf/model.safetensors ] || "$py" -I "$here/q4tiny.py" weights hf --corpus src/corpus.txt
[ -f oracle/stats.txt ] || "$py" -I "$here/q4tiny.py" oracle oracle
mkdir -p gguf
[ -f gguf/tiny-bf16.gguf ] || "$py" -I "$here/convert_tiny.py" "$llama" hf gguf/tiny-bf16.gguf bf16
[ -f gguf/tiny-f32.gguf ] || "$py" -I "$here/convert_tiny.py" "$llama" hf gguf/tiny-f32.gguf f32
# antirez style: routed experts in one type, every other weight matrix BF16. Quantizing from the BF16 file with --pure: only the named types are used; the tensors the
# quantizer does not touch (norms, router, conv, the indexer's projections) keep the type they have.
quant() { # NAME EXPERT_TYPE
    [ -f "gguf/tiny-$1.gguf" ] || "$llama/build/bin/llama-quantize" --pure --tensor-type "ffn_(gate|up|down)_exps=$2" --tensor-type '(weight)$=bf16' gguf/tiny-bf16.gguf "gguf/tiny-$1.gguf" Q4_K 2> "gguf/quantize-$1.log"
}
quant q4k q4_k
quant q8 q8_0
# nl: the q4k recipe with an IQ4_NL token_embd (Unsloth's UD-Q4_K_XL and others have one); the first matching pattern wins, so token_embd stands before the catch-all
[ -f gguf/tiny-nl.gguf ] || "$llama/build/bin/llama-quantize" --pure --tensor-type '^token_embd=iq4_nl' --tensor-type "ffn_(gate|up|down)_exps=q4_k" --tensor-type '(weight)$=bf16' gguf/tiny-bf16.gguf gguf/tiny-nl.gguf Q4_K 2> gguf/quantize-nl.log
# the low-bit mix of the routed experts (what DASLab's IQ3_XXS build does, on the tiny model's 9 expert blocks: every type of tools/tiny/iq_mix.txt appears: IQ3_S, IQ3_XXS,
# IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M). The very low-bit types need an importance matrix: it is llama.cpp's own llama-imatrix on the tiny BF16 model over the text the tokenizer was
# trained on (20 chunks of 512 tokens); the MTP block is not run by llama-imatrix, so its experts take IQ3_S, which needs none. sluice does not load this file yet (its expert
# types are Q4_K, Q5_K, Q6_K, IQ4_XS and Q8_0): llama.cpp and the oracle run it, and the ctest checks sluice's refusal until the DASLab kernels land.
if [ ! -f gguf/tiny-iq.gguf ]; then
    [ -f gguf/imatrix.gguf ] || "$llama/build/bin/llama-imatrix" -m gguf/tiny-bf16.gguf -f src/corpus.txt -o gguf/imatrix.gguf --chunks 20 -c 512 -t 8 > gguf/imatrix.log 2>&1
    "$llama/build/bin/llama-quantize" --pure --imatrix gguf/imatrix.gguf --tensor-type-file "$here/iq_mix.txt" gguf/tiny-bf16.gguf gguf/tiny-iq.gguf Q4_K 2> gguf/quantize-iq.log
fi

# 3. the oracle holding the quantized experts' values (the comparison of a quantized file: what remains is the runtime's own arithmetic)
export LLAMA_GGUF_PY="$llama/gguf-py"
for v in q4k q8 iq nl; do
    [ -f "oracle-$v/stats.txt" ] || "$py" -I "$here/q4tiny.py" oracle "oracle-$v" --experts-from "gguf/tiny-$v.gguf"
done

# 4. llama.cpp's own run of the same files and tokens (the third opinion, and the noise of the comparison limits): logits, layers, experts, the head's draft logits (ref_mtp_q4)
# and, for the cases with a sparse selection, the picked blocks (the indexer's scores) compared with the oracle's (picks-CASE.txt: the share of identical sets and the mean overlap)
ref_mtp=${REF_MTP:-$repo/build/ref_mtp_q4}
if [ -x "$ref_dump" ]; then
    mkdir -p bin
    g++ -O2 -std=c++17 "$repo/tools/idx_sets.cpp" -o bin/idx_sets
    for v in q4k q8 iq nl; do
        mkdir -p "ref-$v"
        for c in $("$py" -I -c "import json;print(' '.join(c['name'] for c in json.load(open('oracle/meta.json'))['cases']))"); do
            ub=$("$py" -I -c "import json;print([c['ubatch'] for c in json.load(open('oracle/meta.json'))['cases'] if c['name']=='$c'][0])")
            n=$(wc -w < "oracle-$v/$c.gen.ids")
            [ -f "ref-$v/$c.logits" ] || REF_FORCE_TOKENS="oracle-$v/$c.gen.ids" "$ref_dump" "gguf/tiny-$v.gguf" "oracle-$v/$c.ids" "$n" "$ub" "ref-$v/$c" 2> "ref-$v/$c.log"
            if [ -x "$ref_mtp" ] && [ -f "oracle-$v/$c.mtp" ] && [ ! -f "ref-$v/$c.mtp" ]; then
                REF_FORCE_TOKENS="oracle-$v/$c.gen.ids" "$ref_mtp" "gguf/tiny-$v.gguf" "oracle-$v/$c.ids" "$n" "ref-$v/$c.mtp" 2> "ref-$v/$c.mtp.log"
            fi
            # the other kinds of noise of the reference: llama.cpp built without llamafile (r) and without its repacked CPU kernels (n), the builds of the oracle of the real files
            # (docs/dev/testing.md; GGML_LLAMAFILE=OFF and GGML_CPU_REPACK=OFF; their tools are build/ref_dump_q4_r, _n and build/ref_mtp_q4_r, _n); same files, same tokens
            for k in r n; do
                if [ -x "$repo/build/ref_dump_q4_$k" ] && [ ! -f "ref-$v/$c$k.logits" ]; then
                    REF_FORCE_TOKENS="oracle-$v/$c.gen.ids" "$repo/build/ref_dump_q4_$k" "gguf/tiny-$v.gguf" "oracle-$v/$c.ids" "$n" "$ub" "ref-$v/$c$k" 2> "ref-$v/$c$k.log"
                    rm -f "ref-$v/$c$k.tensors" "ref-$v/$c$k.tensors.idx"
                fi
                if [ -x "$repo/build/ref_mtp_q4_$k" ] && [ -f "oracle-$v/$c.mtp" ] && [ ! -f "ref-$v/$c$k.mtp" ]; then
                    REF_FORCE_TOKENS="oracle-$v/$c.gen.ids" "$repo/build/ref_mtp_q4_$k" "gguf/tiny-$v.gguf" "oracle-$v/$c.ids" "$n" "ref-$v/$c$k.mtp" 2> "ref-$v/$c$k.mtp.log"
                fi
            done
            if [ -s "oracle-$v/$c.sel" ] && [ ! -f "ref-$v/picks-$c.txt" ]; then
                : > "ref-$v/picks-$c.txt.part"
                for k in "" r n; do
                    bin=$ref_dump
                    [ -z "$k" ] || bin=$repo/build/ref_dump_q4_$k
                    [ -x "$bin" ] || continue
                    REF_FORCE_TOKENS="oracle-$v/$c.gen.ids" REF_DUMP_NAMES=indexer_score "$bin" "gguf/tiny-$v.gguf" "oracle-$v/$c.ids" "$n" "$ub" "ref-$v/$c-idx" 2> "ref-$v/$c-idx.log"
                    # llama.cpp as the reference, the oracle's picks as the compared source: the share of pairs with the same set and the mean overlap of llama.cpp with the oracle
                    bin/idx_sets "ref-$v/$c-idx" 8 4 "sluice:oracle-$v/$c.sel" | grep "^sluice:" | sed 's/.*same set \([0-9.]*\), mean overlap \([0-9.]*\),.*/\1 \2/' >> "ref-$v/picks-$c.txt.part"
                    rm -f "ref-$v/$c-idx".*
                done
                mv "ref-$v/picks-$c.txt.part" "ref-$v/picks-$c.txt"
            fi
        done
    done
fi

# 5. checksums of what the tests read
find hf gguf oracle oracle-q4k oracle-q8 oracle-iq oracle-nl ref-q4k ref-q8 ref-iq ref-nl -type f \( -name '*.gguf' -o -name '*.safetensors' -o -name '*.logits' -o -name '*.layers' -o -name '*.experts' -o -name '*.ids' -o -name '*.sel' -o -name '*.mtp' -o -name 'picks-*.txt' -o -name 'tokenizer.json' -o -name 'config.json' -o -name 'meta.json' \) 2>/dev/null | sort | xargs sha256sum > SHA256SUMS
echo "done: $dir ($(wc -l < SHA256SUMS) files listed in SHA256SUMS)"
