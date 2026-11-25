#!/bin/bash
# Y5a A/B: warm 1,314-token prompt, alternating engines. Usage: y5a_ab.sh OUTDIR REPS LABEL=ENGINE[:ENV=VAL,...] ...
# Prints one line per run: label, tok/s, prompt s, load average 1 min, GPU act_freq, throttle reasons.
set -u
out=$1; reps=$2; shift 2
cd "$(dirname "$0")/../.."
export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib
M=models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
ids=${IDS:-build/long.ids}; warm=${WARM:-1314}; cache=${CACHE:-8192}; extra=${EXTRA:-}
mkdir -p "$out"
fd=$(ls -d /sys/class/drm/card*/device/tile0/gt0/freq0 2>/dev/null | head -1)
for ((r = 0; r < reps; r++)); do
  for spec in "$@"; do
    label=${spec%%=*}; rest=${spec#*=}; eng=${rest%%:*}; envs=""
    [ "$rest" != "$eng" ] && envs=${rest#*:}
    f="$out/$label-$r"
    ( [ -n "$envs" ] && export ${envs//,/ }; XDG_CONFIG_HOME=/nonexistent-sluice-config SLUICE_GPU_TIMING=1 $eng -m $M --tokens $ids -n 16 --temp 0 -c 131072 -b 2048 --cache-mib $cache --stats --ignore-eos --warm-tokens $warm $extra > $f.out 2> $f.err )
    act=$(cat $fd/act_freq 2>/dev/null); thr=$(cat $fd/throttle/reasons 2>/dev/null | tr '\n' ' ')
    echo "$label r$r $(grep -E '^prompt  ' $f.err | head -1 | sed 's/prompt *//') load $(cut -d' ' -f1 /proc/loadavg) act_freq_after=$act throttle=$thr"
  done
done
