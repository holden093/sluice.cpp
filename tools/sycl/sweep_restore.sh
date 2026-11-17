#!/bin/bash
# Restores the RAPL powercap values saved by sweep_power.sh. Run by sweep_power.sh at its end (from its root-owned copy), or by the user after a crash:
#   sudo tools/sycl/sweep_restore.sh [FILE]      FILE defaults to the newest /var/lib/sluice-sweep/*.state/original-limits.txt
#   tools/sycl/sweep_restore.sh --check FILE     validates FILE and the live zones exactly as a restore would, writes nothing
# Safety (it runs as root). FILE, its directory and the directory above must be root-owned, not symlinks, not group/world-writable (the directory is
# 0700). FILE holds '#ZONE <zone> <resolved dir> <name>' lines for intel-rapl:0 and intel-rapl-mmio:0, then '<class path> <decimal integer>' lines,
# then '#END <number of lines before it>'. The class zone directories are symlinks into /sys/devices: each is resolved once and must equal the
# resolved directory recorded at save time, lie under /sys/devices and still have the recorded 'name'. A line is accepted only if its path is
# /sys/class/powercap/<zone>/<leaf> with <leaf> one of constraint_N_power_limit_uw, constraint_N_time_window_us, enabled, and the write goes to
# <resolved dir>/<leaf>, which must be a regular file and not a symlink. Everything is validated before the first write; anything else is refused
# (exit 2, message). Writes are printed and read back. INT, TERM, HUP and QUIT are ignored from the start. Restoring twice is harmless.
# Test mode (self-test only, ignored for root): SWEEP_RESTORE_TEST_UID=<uid that counts as "root"> SWEEP_POWERCAP_ROOT=<fake class dir>
# SWEEP_DEVICES_ROOT=<fake devices dir> [SWEEP_STATE_BASE=<dir>] [SWEEP_RESTORE_TEST_DELAY=<s between writes>].
trap '' INT TERM HUP QUIT
export LC_ALL=C
set -euo pipefail
PC=/sys/class/powercap; DEV=/sys/devices; EXPUID=0; BASE=/var/lib/sluice-sweep; DELAY=0; TESTMODE=0
if [ -n "${SWEEP_RESTORE_TEST_UID:-}" ] && [ "$(id -u)" != 0 ]; then
  TESTMODE=1; EXPUID=$SWEEP_RESTORE_TEST_UID; PC=${SWEEP_POWERCAP_ROOT:?}; DEV=${SWEEP_DEVICES_ROOT:?}; BASE=${SWEEP_STATE_BASE:-$BASE}
  DELAY=${SWEEP_RESTORE_TEST_DELAY:-0}
  echo "sweep_restore: TEST MODE (fake class dir $PC, devices $DEV, owner uid $EXPUID counts as root)"
fi
die() { echo "sweep_restore: REFUSED: $*" >&2; exit 2; }
CHECK=0
if [ "${1:-}" = "--check" ]; then CHECK=1; shift; fi
if [ $TESTMODE = 0 ] && [ $CHECK = 0 ] && [ "$(id -u)" != 0 ]; then die "must run as root: sudo $0"; fi
f=${1:-}
if [ -z "$f" ]; then f=$(ls -1dt "$BASE"/*.state/original-limits.txt 2>/dev/null | head -1 || true); fi
[ -n "$f" ] || die "no saved limits file (give it as argument)"
owned() {  # path kind(d|f) strict
  local p=$1 kind=$2 strict=$3 st u m t
  [ ! -L "$p" ] || die "$p is a symlink"
  [ -e "$p" ] || die "$p does not exist"
  st=$(stat -c '%u %a %F' "$p"); u=${st%% *}; m=${st#* }; t=${m#* }; m=${m%% *}
  [ "$u" = "$EXPUID" ] || die "$p is not owned by root (uid $u)"
  [ $(( 8#$m & 8#022 )) = 0 ] || die "$p is group/world-writable (mode $m)"
  [ "$strict" = 0 ] || [ $(( 8#$m & 8#077 )) = 0 ] || die "$p is accessible to group/other (mode $m, want 0700)"
  if [ "$kind" = d ]; then [ "$t" = directory ] || die "$p is not a directory"
  else [ "$t" = "regular file" ] || [ "$t" = "regular empty file" ] || die "$p is not a regular file"; fi
}
d=$(dirname -- "$f")
owned "$f" f 0; owned "$d" d 1; owned "$(dirname -- "$d")" d 0
mapfile -t LINES < "$f"
[ "${#LINES[@]}" -ge 4 ] || die "$f is empty or truncated (${#LINES[@]} lines)"
last=${LINES[$(( ${#LINES[@]} - 1 ))]}
[[ $last =~ ^#END\ ([0-9]+)$ ]] || die "$f has no '#END <n>' trailer (truncated?)"
n=${BASH_REMATCH[1]}
[ "$n" = $(( ${#LINES[@]} - 1 )) ] || die "$f: trailer says $n lines, file has $(( ${#LINES[@]} - 1 ))"
devreal=$(realpath -e -- "$DEV") || die "$DEV does not exist"
declare -A ZRES=() ZNAME=() VAL=() TARGET=()
LEAF='^(constraint_[0-9]_(power_limit_uw|time_window_us)|enabled)$'
for ((i = 0; i < n; i++)); do
  line=${LINES[i]}
  if [[ $line == '#ZONE '* ]]; then
    [[ $line =~ ^#ZONE\ (intel-rapl:0|intel-rapl-mmio:0)\ (/[A-Za-z0-9_./:@+-]+)\ ([a-z0-9-]+)$ ]] || die "line $((i + 1)) is not a valid #ZONE line: $line"
    z=${BASH_REMATCH[1]}; r=${BASH_REMATCH[2]}
    [ -z "${ZRES[$z]+x}" ] || die "line $((i + 1)): zone $z twice"
    case "$r/" in */../*|*/./*) die "line $((i + 1)): zone path with . or ..: $r";; esac
    [[ $r == "$devreal"/* ]] || die "line $((i + 1)): zone directory $r is not under $devreal"
    ZRES[$z]=$r; ZNAME[$z]=${BASH_REMATCH[3]}
    continue
  fi
  [[ $line =~ ^([^\ ]+)\ ([0-9]{1,20})$ ]] || die "line $((i + 1)) is not '<path> <decimal integer>': $line"
  path=${BASH_REMATCH[1]}; val=${BASH_REMATCH[2]}
  [[ $path == "$PC"/* ]] || die "line $((i + 1)): path outside $PC: $path"
  rel=${path#"$PC"/}; zone=${rel%%/*}; leaf=${rel#*/}
  [ -n "${ZRES[$zone]+x}" ] || die "line $((i + 1)): path not on the whitelist (zone '$zone' not declared by a #ZONE line before it): $path"
  [[ $leaf =~ $LEAF ]] || die "line $((i + 1)): path not on the whitelist: $path"
  [ -z "${VAL[$path]+x}" ] || die "line $((i + 1)): duplicate path $path"
  VAL[$path]=$val; TARGET[$path]=${ZRES[$zone]}/$leaf
done
for z in intel-rapl:0 intel-rapl-mmio:0; do
  [ -n "${ZRES[$z]+x}" ] || die "no #ZONE line for $z"
  for c in 0 1; do [ -n "${VAL[$PC/$z/constraint_${c}_power_limit_uw]+x}" ] || die "no PL$((c + 1)) (constraint_${c}_power_limit_uw) for $z in $f"; done
done
# the live zones: resolve each class directory once, compare with the recorded one, check the name, then check every target leaf
for z in "${!ZRES[@]}"; do
  cur=$(realpath -e -- "$PC/$z" 2>/dev/null) || die "zone $PC/$z does not exist"
  [ "$cur" = "${ZRES[$z]}" ] || die "zone $z resolves to $cur, not to the recorded ${ZRES[$z]}"
  [[ $cur == "$devreal"/* ]] || die "zone $z resolves outside $devreal: $cur"
  [ "$(cat -- "$cur/name" 2>/dev/null || echo ?)" = "${ZNAME[$z]}" ] || die "zone $z has name '$(cat -- "$cur/name" 2>/dev/null)', recorded '${ZNAME[$z]}'"
done
for p in "${!TARGET[@]}"; do
  t=${TARGET[$p]}
  [ ! -L "$t" ] || die "$t is a symlink"
  [ -f "$t" ] || die "$t is not a regular file"
done
if [ $CHECK = 1 ]; then echo "sweep_restore: $f is valid ($(( ${#VAL[@]} )) values, zones: ${ZRES[intel-rapl:0]} ${ZRES[intel-rapl-mmio:0]})"; exit 0; fi
echo "sweep_restore: restoring ${#VAL[@]} values from $f"
sorted=()
for p in "${!VAL[@]}"; do case $p in *constraint_1_*) sorted=("$p" "${sorted[@]}");; *) sorted+=("$p");; esac; done
for pass in 1 2; do
  for p in "${sorted[@]}"; do
    t=${TARGET[$p]}
    now=$(cat -- "$t" 2>/dev/null || echo "?")
    if [ "$pass" = 2 ] && [ "$now" = "${VAL[$p]}" ]; then continue; fi
    echo "write $t <- ${VAL[$p]} (was $now)"
    printf '%s' "${VAL[$p]}" > "$t" 2>/dev/null || echo "  write refused by the kernel (pass $pass)"
    if [ "$DELAY" != 0 ]; then sleep "$DELAY"; fi
  done
done
bad=0
for p in "${sorted[@]}"; do
  now=$(cat -- "${TARGET[$p]}" 2>/dev/null || echo "?")
  if [ "$now" = "${VAL[$p]}" ]; then echo "ok       ${TARGET[$p]} = $now"; else echo "MISMATCH ${TARGET[$p]} wanted ${VAL[$p]} has $now"; bad=1; fi
done
exit $bad
