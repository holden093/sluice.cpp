#!/bin/bash
# Presets, profile layers, --think and the presence penalty on the real model. Usage: tests/test_presets.sh model.gguf [build dir]
# Most checks stop at --dump-tokens (before the model is loaded); the last ones decode a few tokens.
set -u
model=$1
build=${2:-build}
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
out=$build/presets
rm -rf "$out"
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
S="$build/sluice"
tok() { rm -f "$out/t.ids"; "$S" -m "$model" --dump-tokens "$out/t.ids" "$@" 2>"$out/t.err"; }
has() { grep -Eq -e "$1" "$out/t.err"; }

# -P coder: the documented values and where each comes from
tok -p hi -P coder
has '^  temp +0\.6 +<- .*profiles/qwen35moe\.profile \[preset coder\]$' && has '^  top_p +0\.95 +<- .*qwen35moe\.profile \[preset coder' && has '^  top_k +20 +<- .*qwen35moe\.profile \[preset coder' \
    && has '^  min_p +0 +<- .*qwen35moe\.profile \[preset coder' && has '^  presence_penalty +0 +<- .*qwen35moe\.profile \[preset coder' && has '^  draft_max +1 +<- .*qwen35moe\.profile \[preset coder' \
    && has '^  cache_mib +8192 +<- .*qwen35moe\.profile \[preset coder' && has '^  think +on +<- .*qwen35moe\.profile \[preset coder'
check "-P coder values and sources" $?
tok -p hi --preset planner
has '^  temp +1 +<- .*qwen35moe\.profile \[preset planner' && has '^  top_p +0\.95 +<-' && has '^  top_k +20 +<-' && has '^  presence_penalty +0 +<-' && has '^  draft_max +0 +<- .*qwen35moe\.profile \[preset planner' \
    && has '^  cache_mib +8192 +<-' && has '^  think +on +<-' && has '^  min_p +0 +<-'
check "--preset planner values" $?
tok -p hi -P chat
has '^  temp +0\.7 +<- .*qwen35moe\.profile \[preset chat' && has '^  top_p +0\.8 +<-' && has '^  top_k +20 +<-' && has '^  presence_penalty +1\.5 +<- .*qwen35moe\.profile \[preset chat' \
    && has '^  draft_max +0 +<-' && has '^  cache_mib +8192 +<-' && has '^  think +off +<- .*qwen35moe\.profile \[preset chat' && has '^  min_p +0 +<-'
check "-P chat values" $?

# explicit flags override the preset and are reported as flags
tok -p hi -P coder --temp 0.2 --draft-max 0 --cache-mib 4096 --top-p 0.5 --min-p 0.1 --presence-penalty 0.5 --think off --top-k 7
has '^  temp +0\.2 +<- flag --temp$' && has '^  draft_max +0 +<- flag --draft-max$' && has '^  cache_mib +4096 +<- flag --cache-mib$' && has '^  top_p +0\.5 +<- flag --top-p$' \
    && has '^  min_p +0\.1 +<- flag --min-p$' && has '^  presence_penalty +0\.5 +<- flag --presence-penalty$' && has '^  think +off +<- flag --think$' && has '^  top_k +7 +<- flag --top-k$'
check "explicit flags override a preset" $?
tok -p hi -P chat --think on --temp 0
has '^  think +on +<- flag --think$' && has '^  temp +0 +<- flag --temp$' && has '^  presence_penalty +1\.5 +<- .*qwen35moe\.profile \[preset chat'
check "a flag overrides one value and leaves the others" $?

# no preset: nothing is printed
tok -p hi
[ ! -s "$out/t.err" ]
check "no --preset prints no settings" $?

# unknown preset and a missing architecture profile are errors
tok -p hi -P nope
rc=$?
[ $rc -ne 0 ] && has "unknown preset 'nope'" && has 'available: coder, planner, chat'
check "unknown preset: error listing the presets" $?
mkdir -p "$out/empty"
SLUICE_PROFILE_DIR="$out/empty" tok -p hi
rc=$?
[ $rc -ne 0 ] && has "no profile for architecture 'qwen35moe'" && has "$out/empty"
check "missing architecture profile: error, no silent fallback" $?
SLUICE_PROFILE_DIR="$out/empty" tok -p hi -P coder
[ $? -ne 0 ] && has "no profile for architecture 'qwen35moe'"
check "missing architecture profile with a preset" $?

# --think off: the prompt tokens are those of the template's text
text_on=$'<|im_start|>user\nWrite a haiku.<|im_end|>\n<|im_start|>assistant\n<think>\n'
text_off=$'<|im_start|>user\nWrite a haiku.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
tok -p "$text_on"; cp "$out/t.ids" "$out/on.ids"
tok -p "$text_off"; cp "$out/t.ids" "$out/off.ids"
! cmp -s "$out/on.ids" "$out/off.ids"
check "the two template texts tokenize differently" $?
tok -p "Write a haiku." --chat; cmp "$out/t.ids" "$out/on.ids"
check "--chat (thinking on by default) = the template's thinking-on text" $?
tok -p "Write a haiku." --chat --think off; cmp "$out/t.ids" "$out/off.ids"
check "--chat --think off = the template's thinking-off text" $?
tok -p "Write a haiku." --chat -P chat; cmp "$out/t.ids" "$out/off.ids"
check "-P chat (thinking off) = the template's thinking-off text" $?
tok -p "Write a haiku." --chat -P chat --think on; cmp "$out/t.ids" "$out/on.ids"
check "--think on overrides the preset's off" $?
tok -p "Write a haiku." --chat --think maybe
[ $? -ne 0 ] && has "--think takes on or off"
check "--think rejects other values" $?

# layers with a per-model profile and a GGUF: copy the profile, add a per-model override for this model's basename
name=$(python3 -I - "$model" <<'PY'
import struct, sys
f = open(sys.argv[1], 'rb'); f.read(8); n_t, n_kv = struct.unpack('<QQ', f.read(16))
def rd(t):
    if t == 8: n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode()
    sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if t in sizes: return f.read(sizes[t])
    if t == 9:
        et, n = struct.unpack('<IQ', f.read(12))
        for _ in range(n): rd(et)
        return None
for _ in range(n_kv):
    n, = struct.unpack('<Q', f.read(8)); k = f.read(n).decode(); t, = struct.unpack('<I', f.read(4)); v = rd(t)
    if k == 'general.basename': print(v); break
PY
)
[ -n "$name" ]
check "GGUF basename found ($name)" $?
mkdir -p "$out/prof/qwen35moe"
cp "$repo/profiles/qwen35moe.profile" "$out/prof/"
printf '[preset bare]\ndraft_max = 0\n' >>"$out/prof/qwen35moe.profile"
printf 'top_k = 33\n[preset coder]\ntemp = 0.55\n' >"$out/prof/qwen35moe/$name.profile"
SLUICE_PROFILE_DIR="$out/prof" tok -p hi -P coder
has "^  temp +0\.55 +<- .*/qwen35moe/$name\.profile \[preset coder\]$" && has '^  top_k +20 +<- .*/qwen35moe\.profile \[preset coder\]$' \
    && has '^  top_p +0\.95 +<- .*/qwen35moe\.profile \[preset coder\]$'
check "per-model [preset coder] beats the architecture preset (temp) and a per-model plain top_k does not beat it (-P coder)" $?
SLUICE_PROFILE_DIR="$out/prof" tok -p hi -P bare
has "^  top_k +33 +<- .*/qwen35moe/$name\.profile \[default\]$" && has '^  temp +1 +<- gguf general\.sampling\.temp$'
check "per-model default beats the GGUF's top_k and the profile's" $?
rm "$out/prof/qwen35moe/$name.profile"
# The GGUF's recommended sampling sits between the architecture profile and a preset: a preset that sets no sampling value shows it.
cp "$repo/profiles/qwen35moe.profile" "$out/prof/qwen35moe.profile"
sed -i 's/^temp = 1.0$/temp = 0.9/; s/^top_k = 20$/top_k = 21/' "$out/prof/qwen35moe.profile"
printf '[preset bare]\ndraft_max = 0\n' >>"$out/prof/qwen35moe.profile"
SLUICE_PROFILE_DIR="$out/prof" tok -p hi -P bare
has '^  temp +1 +<- gguf general\.sampling\.temp$' && has '^  top_k +20 +<- gguf general\.sampling\.top_k$' && has '^  top_p +0\.95 +<- gguf general\.sampling\.top_p$' \
    && has '^  min_p +0 +<- .*/qwen35moe\.profile \[default\]$'
check "the GGUF's general.sampling.* beats the architecture profile's defaults" $?

# The architecture profile's top-level cache_mib (8192, as the three presets) is the default of a start without a preset or flag: a preset that sets no cache shows it
cp "$repo/profiles/qwen35moe.profile" "$out/prof/qwen35moe.profile"
printf '[preset bare]\ndraft_max = 0\n' >>"$out/prof/qwen35moe.profile"
SLUICE_PROFILE_DIR="$out/prof" tok -p hi -P bare
has '^  cache_mib +8192 +<- .*/qwen35moe\.profile \[default\]$'
check "the plain default cache_mib is 8192, from the architecture profile's top level" $?
sed -i '0,/^cache_mib = 8192$/{/^cache_mib = 8192$/d}' "$out/prof/qwen35moe.profile" # the first one is the top-level key
SLUICE_PROFILE_DIR="$out/prof" tok -p hi -P bare
has '^  cache_mib +6144 +<- built-in fallback$'
check "without the profile's cache_mib the built-in 6144 applies (the fallback is still there)" $?

# stop tokens come from the profile: a name the vocabulary lacks is fatal
cp "$repo/profiles/qwen35moe.profile" "$out/prof/qwen35moe.profile"
sed -i 's/^stop_tokens = .*/stop_tokens = <|no_such_token|>/' "$out/prof/qwen35moe.profile"
SLUICE_PROFILE_DIR="$out/prof" tok -p hi
[ $? -ne 0 ] && has "stop token '<\|no_such_token\|>'"
check "an unknown stop token name is an error" $?

# Presence penalty end to end (greedy, so the runs are exact): it changes the output, and drafting does not change it.
run=("$S" -m "$model" -p "Write the letter a forty times in a row." --chat --think off --temp 0 -n 40 --ignore-eos -c 2048 --cache-mib 4096)
"${run[@]}" >"$out/pp0.txt" 2>/dev/null; check "greedy run" $?
"${run[@]}" --presence-penalty 1.5 >"$out/pp1.txt" 2>/dev/null; check "greedy run with a presence penalty" $?
"${run[@]}" --presence-penalty 1.5 --draft-max 1 >"$out/pp1d.txt" 2>"$out/pp1d.err"; check "greedy run with a presence penalty and --draft-max 1" $?
[ -s "$out/pp0.txt" ] && [ -s "$out/pp1.txt" ] && ! cmp -s "$out/pp0.txt" "$out/pp1.txt"
check "the presence penalty changes the greedy output" $?
[ -s "$out/pp1.txt" ] && cmp "$out/pp1.txt" "$out/pp1d.txt"
check "presence penalty: --draft-max 1 gives the --draft-max 0 output" $?
"${run[@]}" --presence-penalty 0 >"$out/pp00.txt" 2>/dev/null
[ -s "$out/pp0.txt" ] && cmp "$out/pp0.txt" "$out/pp00.txt"
check "a presence penalty of 0 changes nothing" $?
# The chat preset (sampled, presence 1.5) with drafting: deterministic for a seed, and it generates what it was asked to.
chat=("$S" -m "$model" -p "Say hello in two short sentences." --chat -P chat --seed 5 -n 40 --ignore-eos -c 2048 --cache-mib 4096 --draft-max 1 --stats)
"${chat[@]}" >"$out/c1.txt" 2>"$out/c1.err"; rc=$?
"${chat[@]}" >"$out/c2.txt" 2>/dev/null
[ $rc -eq 0 ] && cmp "$out/c1.txt" "$out/c2.txt" && grep -Eq '^generation +40 tokens' "$out/c1.err" && grep -Eq '^draft +[0-9]+ drafted' "$out/c1.err"
check "chat preset with --draft-max 1: deterministic, 40 tokens, drafts made" $?

rm -rf "$out"
exit $fail
