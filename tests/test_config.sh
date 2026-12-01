#!/bin/bash
# The config file (docs/runbook/settings.md) on the real model. Usage: tests/test_config.sh model.gguf [build dir]
# Most checks stop at --dump-tokens or at the context check (before the model weights are loaded); the last ones decode a few tokens, one is a piped -i session that starts
# without -m. The unit test (ctest profile) covers the parser and every error message.
set -u
model=$1
build=${2:-build}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
. "$here/isolate_config.sh"
out=$build/config
rm -rf "$out"
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
S="$build/sluice"
has() { grep -Eq -e "$1" "$out/t.err"; }
# tok CONFIGARGS...: --dump-tokens run (no -m unless given); stderr in t.err, exit code in rc
tok() { rm -f "$out/t.ids"; "$S" --dump-tokens "$out/t.ids" "$@" 2>"$out/t.err"; rc=$?; }

# the model's identity, as the per-model profile and [model NAME] sections use it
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

# a profile directory with one more preset that sets only draft_max, and a per-model profile with a plain top_k
mkdir -p "$out/prof/qwen35moe"
cp "$repo/profiles/qwen35moe.profile" "$out/prof/"
printf '[preset bare]\ndraft_max = 0\n' >>"$out/prof/qwen35moe.profile"
printf 'top_k = 33\n' >"$out/prof/qwen35moe/$name.profile"
export SLUICE_PROFILE_DIR="$out/prof"

C=$out/c.conf
cat >"$C" <<EOF
# test config
model = $model
preset = bare
temp = 0.33
top_k = 9
cache_mib = 5000
ctx = 8
[model $name]
temp = 0.44
[model Some-Other-Model]
temp = 0.01
top_k = 1
EOF

# 1. no -m, no -P: the model and the preset come from the file; the startup line names it; per-model section applies; the config beats the per-model profile's plain top_k
tok --config "$C" -p hi
[ $rc -eq 0 ] && [ -s "$out/t.ids" ] && has "^sluice: config $C\$" && has '^sluice: preset bare, effective settings'
check "model and preset from the config file, the file named on stderr" $?
has "^  temp +0\.44 +<- config $C:9\$" && has "^  top_k +9 +<- config $C:5\$" && has "^  cache_mib +5000 +<- config $C:6\$" && has '^  draft_max +0 +<- .*qwen35moe\.profile \[preset bare\]$'
check "[model NAME] beats the top level; config beats the per-model profile; the preset beats the config where it sets a key" $?
! has 'temp +0\.01'
check "a [model OTHER] section is not applied" $?
"$S" -m "$model" -p hi --dump-tokens "$out/ref.ids" 2>/dev/null; cmp -s "$out/ref.ids" "$out/t.ids"
check "the config's model gives the tokens of the same -m run" $?

# 2. a chosen preset beats the config; -P beats the config's preset
tok --config "$C" -p hi -P coder
has '^  temp +0\.6 +<- .*qwen35moe\.profile \[preset coder\]$' && has '^  top_k +20 +<- .*\[preset coder\]$' && ! has 'bare'
check "-P coder replaces the config's preset and its values beat the config" $?

# 3. flags beat the config, and say so
tok --config "$C" -p hi --temp 0.2 --top-k 7 --cache-mib 4096 -m "$model"
has '^  temp +0\.2 +<- flag --temp$' && has '^  top_k +7 +<- flag --top-k$' && has '^  cache_mib +4096 +<- flag --cache-mib$' && has "^  draft_max +0 +<- .*\[preset bare\]"
check "flags beat the config" $?

# 4. --no-config: the file is not read (a broken file does not matter, -m is needed)
printf 'bogus = 1\n' >"$out/bad.conf"
tok --no-config -m "$model" -p hi -P bare
[ $rc -eq 0 ] && ! has '^sluice: config' && ! has '<- config ' && has '^  temp +1 '
check "--no-config ignores the default file's values" $?
mkdir -p "$out/xdg/sluice"
cp "$C" "$out/xdg/sluice/config"
XDG_CONFIG_HOME="$out/xdg" tok -p hi
[ $rc -eq 0 ] && has "^sluice: config $out/xdg/sluice/config\$"
check "\$XDG_CONFIG_HOME/sluice/config is the default file" $?
XDG_CONFIG_HOME="$out/xdg" tok --no-config -p hi
[ $rc -ne 0 ] && ! has 'sluice: config'
check "--no-config with the default file present: not used (no model, so the usage error)" $?
HOME="$out/home" XDG_CONFIG_HOME= tok -m "$model" -p hi
[ $rc -eq 0 ] && ! has '^sluice: config'
check "a missing default file is silent" $?
mkdir -p "$out/home/.config/sluice"
cp "$C" "$out/home/.config/sluice/config"
HOME="$out/home" XDG_CONFIG_HOME= tok -p hi
[ $rc -eq 0 ] && has "^sluice: config $out/home/.config/sluice/config\$"
check "without XDG_CONFIG_HOME the default is ~/.config/sluice/config" $?
tok --config "$out/none.conf" -m "$model" -p hi
[ $rc -ne 0 ] && has 'cannot read config file .*none\.conf'
check "a missing --config FILE is an error" $?
tok --config "$C" --no-config -m "$model" -p hi
[ $rc -ne 0 ] && has 'exclude each other'
check "--config with --no-config is an error" $?

# 5. a broken config stops before the model is opened (the model path does not exist and its error never appears)
for case in "typo|tmep = 1|2: unknown key 'tmep'" "per-run|tokens = 5|2: 'tokens' is a per-run option; give it on the command line" "duplicate|temp = 1\ntemp = 2|3: duplicate key 'temp'" \
            "value|device = tpu|2: device: 'tpu' must be one of gpu\|cpu" "section|[bogus]|2: unknown section '\[bogus\]'" "tools_root|tools_root = /|2: 'tools_root' is a per-run option"; do
    IFS='|' read -r label body want <<<"$case"
    printf '# first line\n%b\n' "$body" >"$out/e.conf"
    "$S" -m /nonexistent.gguf --config "$out/e.conf" -p hi --dump-tokens "$out/e.ids" 2>"$out/e.err"
    rc=$?
    [ $rc -ne 0 ] && grep -Eq -- "$out/e\.conf:$want" "$out/e.err" && ! grep -qi 'nonexistent' "$out/e.err"
    check "config error ($label): FILE:LINE message, stops before the model opens" $?
done

# 6. -c beats the config's ctx (8): the prompt does not fit 8 cells; with -c 4096 it runs
text="one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
"$S" --config "$C" -p "$text" -n 1 2>"$out/ctx8.err" >/dev/null
rc=$?
[ $rc -ne 0 ] && grep -Eq 'exceeds context 8$' "$out/ctx8.err"
check "the config's ctx applies (context 8 is too small for the prompt)" $?
"$S" --config "$C" -p "$text" -n 1 -c 4096 --cache-mib 4096 2>"$out/ctx4096.err" >"$out/ctx4096.out"
rc=$?
[ $rc -eq 0 ] && [ -s "$out/ctx4096.out" ]
check "-c 4096 beats the config's ctx 8" $?

# 7. -i without -m: model, cache and context from the config; /preset keeps the config values of the keys it does not set (bare sets only draft_max)
cat >"$out/i.conf" <<EOF
model = $model
cache_mib = 4096
ctx = 4096
temp = 0.33
top_p = 0.5
think = off
EOF
printf '/preset bare\n/preset coder\n' | "$S" --config "$out/i.conf" -i -n 2 >"$out/i.out" 2>"$out/i.err"
rc=$?
[ $rc -eq 0 ] && grep -q "^sluice: config $out/i.conf\$" "$out/i.err" && grep -q 'preset bare for the next turns' "$out/i.out"
check "-i starts without -m from the config file" $?
# the first table is /preset bare: temp, top_p, think from the config; draft_max from the preset
awk '/effective settings/ {n++} n==1' "$out/i.err" >"$out/i1.err"
awk '/effective settings/ {n++} n==2' "$out/i.err" >"$out/i2.err"
grep -Eq "^  temp +0\.33 +<- config $out/i\.conf:4\$" "$out/i1.err" && grep -Eq "^  top_p +0\.5 +<- config $out/i\.conf:5\$" "$out/i1.err" && grep -Eq "^  think +off +<- config $out/i\.conf:6\$" "$out/i1.err" \
    && grep -Eq '^  draft_max +0 +<- .*\[preset bare\]$' "$out/i1.err" && grep -Eq "^  cache_mib +4096 +<- config $out/i\.conf:2\$" "$out/i1.err"
check "/preset bare keeps the config's values for the keys the preset does not set" $?
grep -Eq '^  temp +0\.6 +<- .*\[preset coder\]$' "$out/i2.err" && grep -Eq "^  think +on +<- .*\[preset coder\]$" "$out/i2.err"
check "/preset coder: the preset beats the config where it sets a key" $?

# 8. the config's own `preset` is a default below the config's values (the reviewer's example: preset = coder, cache_mib and a [model] temp are not shadowed)
cat >"$out/p.conf" <<EOF
model = $model
preset = coder
cache_mib = 5000
top_k = 9
[model $name]
temp = 0.5
EOF
tok --config "$out/p.conf" -p hi
has "^  temp +0\.5 +<- config $out/p\.conf:6\$" && has "^  cache_mib +5000 +<- config $out/p\.conf:3\$" && has "^  top_k +9 +<- config $out/p\.conf:4\$" \
    && has '^  top_p +0\.95 +<- .*qwen35moe\.profile \[preset coder\]$' && has '^  draft_max +1 +<- .*\[preset coder\]$'
check "the config's own values beat the preset it names; the preset fills the keys the config leaves" $?
tok --config "$out/p.conf" -p hi -P coder
has '^  temp +0\.6 +<- .*\[preset coder\]$' && has '^  cache_mib +8192 +<- .*\[preset coder\]$' && has '^  top_k +20 +<- .*\[preset coder\]$'
check "-P coder (chosen at run time) beats the config's values" $?
tok --config "$out/p.conf" -p hi -P bare
has "^  temp +0\.5 +<- config" && has '^  draft_max +0 +<- .*\[preset bare\]$' && has '^  top_p +0\.95 +<- .*\[preset coder\]$'
check "-P bare over the config's coder: bare sets draft_max, the config its own keys, coder the rest" $?
printf 'preset = nope\n' >"$out/np.conf"
tok --config "$out/np.conf" -m "$model" -p hi
[ $rc -ne 0 ] && has "config $out/np\.conf:1: unknown preset 'nope'"
check "an unknown preset in the config is an error naming the file and line" $?

# 9. a config with a preset and /preset: the chosen preset sits above the config, the config above the named one
cat >"$out/ip.conf" <<EOF
model = $model
preset = bare
temp = 0.33
cache_mib = 4096
ctx = 4096
EOF
printf '/preset coder\n/preset bare\n' | "$S" --config "$out/ip.conf" -i -n 2 >"$out/ip.out" 2>"$out/ip.err"
for k in 1 2 3; do awk -v k=$k '/effective settings/ {n++} n==k' "$out/ip.err" >"$out/ip$k.err"; done
grep -Eq "^  temp +0\.33 +<- config $out/ip\.conf:3\$" "$out/ip1.err" && grep -Eq '^  draft_max +0 +<- .*\[preset bare\]$' "$out/ip1.err" \
    && grep -Eq '^  temp +0\.6 +<- .*\[preset coder\]$' "$out/ip2.err" && grep -Eq "^  temp +0\.33 +<- config $out/ip\.conf:3\$" "$out/ip3.err"
check "-i: the config's preset at start, /preset coder above the config, /preset bare keeps the config's temp" $?

# 10. tools (--tui) and tools_i (-i) are different keys; /tool shows the mode of a piped -i session without a model turn
root=$repo
cat >"$out/base.conf" <<EOF
model = $model
cache_mib = 4096
ctx = 4096
EOF
itool() { # NAME CONFIGLINES [flags]: piped -i, one /tool call; stdout in NAME.out, stderr in NAME.err
    local name=$1 lines=$2
    shift 2
    { cat "$out/base.conf"; printf '%b' "$lines"; } >"$out/$name.conf"
    printf '/tool read_file path=docs/runbook/README.md max_lines=3\n' | "$S" --config "$out/$name.conf" -i -n 2 --tools-root "$root" "$@" >"$out/$name.out" 2>"$out/$name.err"
}
itool tools_only 'tools = ask\n'
grep -q "unknown command '/tool'" "$out/tools_only.err"
check "-i: the config's tools (the --tui key) does not turn tools on in -i" $?
itool tools_i_ask 'tools_i = ask\ntools = auto\n'
grep -q "not allowed without a terminal" "$out/tools_i_ask.out" && ! grep -q '^\[tool 1\] ran' "$out/tools_i_ask.out"
check "-i: tools_i = ask asks (no terminal: denied)" $?
itool tools_i_auto 'tools_i = auto\ntools = ask\n'
grep -q '^\[tool 1\] ran' "$out/tools_i_auto.out"
check "-i: tools_i = auto runs the call, whatever tools says" $?
itool tools_flag 'tools_i = ask\n' --tools auto
grep -q '^\[tool 1\] ran' "$out/tools_flag.out"
check "-i: --tools auto beats the config's tools_i = ask" $?
itool tools_flag_off 'tools_i = auto\n' --tools off
grep -q "unknown command '/tool'" "$out/tools_flag_off.err"
check "-i: --tools off beats the config's tools_i = auto" $?

# 11. ctx, batch, threads, device and mem_target_gib from the config, observed in --stats (the line "settings" and the governor line); each flag wins
cat >"$out/m.conf" <<EOF
model = $model
cache_mib = 4096
ctx = 2048
batch = 512
threads = 3
device = cpu
mem_target_gib = 12
EOF
# No cgroup limit applies to the two runs that set --mem-target-gib or read it from the config: a fake cgroup tree without limit files (an explicit target above 75% of the scope's limit is lowered),
# so the test does not depend on the size of the scope it runs in. The variables are set for these two commands only.
nocg="$out/nocg"
mkdir -p "$nocg"
SLUICE_TEST_CGROUP_ROOT="$nocg" SLUICE_TEST_CGROUP_REL="" "$S" --config "$out/m.conf" -p hi -n 1 --temp 0 --stats >/dev/null 2>"$out/m.err"
grep -q '^settings    context 2048, batch 512, threads 3, cpu$' "$out/m.err" && grep -q '^governor    target 12\.0 GiB' "$out/m.err"
check "ctx, batch, threads, device and mem_target_gib come from the config" $?
SLUICE_TEST_CGROUP_ROOT="$nocg" SLUICE_TEST_CGROUP_REL="" "$S" --config "$out/m.conf" -p hi -n 1 --temp 0 --stats -c 1024 -b 256 -t 2 --gpu --mem-target-gib 14 >/dev/null 2>"$out/m2.err"
grep -q '^settings    context 1024, batch 256, threads 2, gpu$' "$out/m2.err" && grep -q '^governor    target 14\.0 GiB' "$out/m2.err"
check "-c, -b, -t, --gpu and --mem-target-gib beat the config" $?

# 12. tools_max_calls from the config: one call runs, the next is refused, the model answers; --tools-max-calls 3 beats it
cat >"$out/mc.conf" <<EOF
model = $model
preset = coder
temp = 0
ctx = 16384
cache_mib = 4096
tools_i = auto
tools_max_calls = 1
EOF
task2='Find the file that defines the function term_restore with the search tool, then read its first 3 lines with read_file and quote the first line.'
printf '%s\n' "$task2" | "$S" --config "$out/mc.conf" -i --tools-root "$root" >"$out/mc.out" 2>"$out/mc.err"
[ "$(grep -c '^\[tool [0-9]*\] ran' "$out/mc.out")" -eq 1 ] && grep -q '^\[tool [0-9]*\] refused' "$out/mc.out"
check "tools_max_calls = 1 in the config: one call runs, the next is refused" $?
printf '%s\n' "$task2" | "$S" --config "$out/mc.conf" -i --tools-root "$root" --tools-max-calls 3 >"$out/mc3.out" 2>"$out/mc3.err"
[ "$(grep -c '^\[tool [0-9]*\] ran' "$out/mc3.out")" -ge 2 ] && ! grep -q '^\[tool [0-9]*\] refused' "$out/mc3.out"
check "--tools-max-calls 3 beats the config's tools_max_calls = 1" $?

rm -rf "$out"
exit $fail
