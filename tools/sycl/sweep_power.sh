#!/bin/bash
# Y5s: power-limit and cache sweep. Run by the user:
#   sudo tools/sycl/sweep_power.sh [--dry-run] [--quick] [--reps N] [--cells "long gen1314 ..."] [--results DIR]
#        [--rest-block-c C] [--rest-cell-c C] [--rest-block-cap-s S] [--rest-cell-cap-s S]
# sudo resets the environment: pass variables as  sudo VAR=value tools/sycl/sweep_power.sh ...  (the options above replace the old SWEEP_* variables;
# SWEEP_RESULTS, SWEEP_REST_BLOCK_C, SWEEP_REST_CELL_C, SWEEP_REST_BLOCK_CAP_S and SWEEP_REST_CELL_CAP_S still set the defaults of the options).
# --quick: a ~3-5 minute smoke test: ONE limit change to a mild 25/30 W, cache 8192, the cell 'long' once (override with --cells), a 10 s probe, restore.
# --dry-run: prints every action, in the order a real run does them, including the restore; no powercap write, no engine; works without root.
# Root part. Stage 1 checks root/charger/directories, creates <ts>.state (0700, under /var/lib/sluice-sweep, which must be a real root-owned 0700
# directory) and <ts>.pub (0755, under /var/lib/sluice-sweep-pub), copies THIS script and sweep_restore.sh into the .state directory, prints their
# sha256 and re-executes the copy; root runs only those root-owned copies from then on, so editing the repository files during the run changes nothing.
# Stage 2 saves the values found at start (fsynced, re-read, validated by the restore's own --check) and only then writes powercap files:
# power_limit_uw of constraint_0 (PL1) and constraint_1 (PL2) of intel-rapl:0 and intel-rapl-mmio:0, each read back at once; a refused write or a
# read-back mismatch aborts (exit 5) and restores. Changes seen later before a cell (thermald/tuned/firmware) are logged, re-applied once and, if
# they happen again in the same limit block, abort (exit 6) with a restore. It reads energy_uj. Root writes nothing into your directories: the
# results directory is created and written by helpers run as $SUDO_USER, who also copies the .pub files in at the end.
set -euo pipefail
ORIG_ARGS=("$@")
SELF=$(realpath -- "$0")
if [ -n "${SWEEP_FROM_COPY:-}" ]; then repo=$SWEEP_REPO; else repo=$(cd "$(dirname "$0")/../.." && pwd); fi
cd "$repo"
umask 022
DRY=0; QUICK=0; REPS=2; CELLS=; RESULTS=${SWEEP_RESULTS:-}
REST_BLOCK_C=${SWEEP_REST_BLOCK_C:-50}; REST_CELL_C=${SWEEP_REST_CELL_C:-62}
REST_BLOCK_CAP=${SWEEP_REST_BLOCK_CAP_S:-}; REST_CELL_CAP=${SWEEP_REST_CELL_CAP_S:-90}
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1;; --quick) QUICK=1;; --reps) REPS=$2; shift;; --cells) CELLS=$2; shift;; --results) RESULTS=$2; shift;;
    --rest-block-c) REST_BLOCK_C=$2; shift;; --rest-cell-c) REST_CELL_C=$2; shift;;
    --rest-block-cap-s) REST_BLOCK_CAP=$2; shift;; --rest-cell-cap-s) REST_CELL_CAP=$2; shift;;
    *) echo "usage: $0 [--dry-run] [--quick] [--reps N] [--cells \"...\"] [--results DIR] [--rest-block-c C] [--rest-cell-c C] [--rest-block-cap-s S] [--rest-cell-cap-s S]" >&2; exit 2;;
  esac
  shift
done
PCROOT=/sys/class/powercap; BASE=/var/lib/sluice-sweep; PUBBASE=/var/lib/sluice-sweep-pub
AC=/sys/class/power_supply/ADP1/online; PKG_T=/sys/class/thermal/thermal_zone10/temp; TEST=0; ROOTUID=0
if [ -n "${SWEEP_TEST_MODE:-}" ]; then
  [ "$(id -u)" != 0 ] || { echo "SWEEP_TEST_MODE is refused for root" >&2; exit 2; }
  TEST=1; ROOTUID=$(id -u); PCROOT=${SWEEP_POWERCAP_ROOT:?}; BASE=${SWEEP_STATE_BASE:?}; PUBBASE=${SWEEP_PUB_BASE:?}; AC=${SWEEP_AC_FILE:?}; PKG_T=${SWEEP_TEMP_FILE:?}
  export SWEEP_RESTORE_TEST_UID=$ROOTUID SWEEP_POWERCAP_ROOT=$PCROOT SWEEP_STATE_BASE=$BASE SWEEP_DEVICES_ROOT=${SWEEP_DEVICES_ROOT:?}
  echo "*** TEST MODE: fake tree $PCROOT, no engine ***"
fi
Z=("$PCROOT/intel-rapl:0" "$PCROOT/intel-rapl-mmio:0")
if [ "$QUICK" = 1 ]; then
  LIMITS="25/30"; CACHES="8192"; REPS=1; PROBE_OFF_S=10; PROBED=0; BLOCK_REST_EST=60
  : "${CELLS:=long}"; : "${REST_BLOCK_CAP:=120}"
else
  LIMITS="35/37 25/30 20/25 15/20 10/15"; CACHES="4096 8192 10240 gov"; PROBE_OFF_S=30; PROBED=1; BLOCK_REST_EST=150
  : "${CELLS:=long longcold real8k gen1314 gen8k code}"; : "${REST_BLOCK_CAP:=300}"
fi
U=${SUDO_USER:-$(id -un)}
if [ "$DRY" = 1 ] || [ "$TEST" = 1 ]; then UR=(); else UR=(sudo -u "$U" -H); fi   # how to run something as the user

# ---- stage 1 (root, first run): checks, root-owned dirs, root-owned copies, re-exec of the copy
if [ -z "${SWEEP_FROM_COPY:-}" ]; then
  TS=$(date +%Y%m%d-%H%M%S)
  STATE=$BASE/$TS.state; PUB=$PUBBASE/$TS.pub
  if [ "$DRY" = 0 ]; then
    if [ "$TEST" = 0 ]; then
      [ "$(id -u)" = 0 ] || { echo "run as root: sudo $0 ..." >&2; exit 2; }
      [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ] || { echo "SUDO_USER is not set: start it with sudo from your own login, not from a root shell" >&2; exit 2; }
    fi
    [ "$(cat $AC)" = 1 ] || { echo "on battery (ADP1/online != 1): connect the charger" >&2; exit 2; }
    chk_dir() {  # path max_mode_mask_description: real directory, owned by root, no group/other write (BASE: no access at all)
      local p=$1 strict=$2 st u m
      [ ! -L "$p" ] || { echo "REFUSED: $p is a symlink" >&2; exit 2; }
      [ -d "$p" ] || { echo "REFUSED: $p is not a directory" >&2; exit 2; }
      st=$(stat -c '%u %a' "$p"); u=${st% *}; m=${st#* }
      [ "$u" = "$ROOTUID" ] || { echo "REFUSED: $p is not owned by root (uid $u)" >&2; exit 2; }
      [ $(( 8#$m & 8#022 )) = 0 ] || { echo "REFUSED: $p is group/world-writable (mode $m)" >&2; exit 2; }
      [ "$strict" = 0 ] || [ $(( 8#$m & 8#077 )) = 0 ] || { echo "REFUSED: $p must be mode 0700 (is $m)" >&2; exit 2; }
    }
    if [ ! -e "$BASE" ]; then mkdir -m 0700 "$BASE"; fi
    if [ ! -e "$PUBBASE" ]; then mkdir -m 0755 "$PUBBASE"; fi
    chk_dir "$BASE" 1; chk_dir "$PUBBASE" 0
    mkdir -m 0700 "$STATE"; mkdir -m 0755 "$PUB"
    install -m 0700 "$repo/tools/sycl/sweep_restore.sh" "$STATE/sweep_restore.sh"
    install -m 0700 "$SELF" "$STATE/sweep_power.sh"
    echo "root-owned copies in $STATE:"; sha256sum "$STATE/sweep_power.sh" "$STATE/sweep_restore.sh"
    exec env SWEEP_FROM_COPY=1 SWEEP_REPO="$repo" SWEEP_TS="$TS" bash "$STATE/sweep_power.sh" "${ORIG_ARGS[@]}"
  fi
else
  TS=$SWEEP_TS; STATE=$BASE/$TS.state; PUB=$PUBBASE/$TS.pub
fi
# ---- stage 2 (the root-owned copy)
RESTORE=$STATE/sweep_restore.sh
[ "$DRY" = 1 ] && RESTORE=$repo/tools/sycl/sweep_restore.sh
RES=${RESULTS:-$repo/docs/roadmap/sycl-evidence/sweep/$TS}
LOG=$PUB/sweep.log
log() { local m; m="$(date +%H:%M:%S) $*"; echo "$m"; if [ "$DRY" = 0 ]; then echo "$m" >> "$LOG"; fi; }
temp_c() { echo $(( $(cat $PKG_T 2>/dev/null || echo 0) / 1000 )); }
SAMP_PID=; CPID=; RESTORED=0; SAVED=0

restore_all() {
  trap '' INT TERM HUP QUIT
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] restore (also on error, Ctrl-C, SIGTERM, SIGHUP, SIGQUIT): $RESTORE $STATE/original-limits.txt   (signals ignored while it runs; prints each write and ok/MISMATCH)"
    echo "[dry-run] sudo -u $U -H python3 -I tools/sycl/sweep_cell.py collect $PUB $RES"
    return 0
  fi
  if [ "$RESTORED" = 1 ]; then return 0; fi
  RESTORED=1
  local rc=0
  if [ -n "$SAMP_PID" ]; then kill "$SAMP_PID" 2>/dev/null || true; fi
  if [ "$SAVED" = 1 ]; then
    log "restoring the values found at start from $STATE/original-limits.txt"
    if ! "$RESTORE" "$STATE/original-limits.txt" 2>&1 | tee -a "$LOG"; then rc=4; fi
    if [ $rc != 0 ]; then echo "RESTORE FAILED OR INCOMPLETE: run  sudo $repo/tools/sycl/sweep_restore.sh $STATE/original-limits.txt" >&2; fi
  fi
  if [ -d "$PUB" ] && [ -d "$RES" ]; then "${UR[@]}" python3 -I "$repo/tools/sycl/sweep_cell.py" collect "$PUB" "$RES" || echo "could not copy $PUB into $RES; copy it by hand" >&2; fi
  return $rc
}
on_exit() { local c=$?; restore_all || c=$?; trap - EXIT; exit $c; }
on_signal() {
  trap '' INT TERM HUP QUIT
  log "signal received: stopping the sweep (the limits are restored first)"
  if [ -n "$CPID" ]; then kill "$CPID" 2>/dev/null || true; fi
  exit 130
}
trap on_exit EXIT
trap on_signal INT TERM HUP QUIT

show_limits() { local z; for z in "${Z[@]}"; do echo "    $(basename "$z"): PL1 $(cat "$z/constraint_0_power_limit_uw") PL2 $(cat "$z/constraint_1_power_limit_uw") PL4 $(cat "$z/constraint_2_power_limit_uw" 2>/dev/null || echo -)"; done; }
declare -A EXP=()
snapshot_expected() { local z c; for z in "${Z[@]}"; do for c in 0 1; do EXP["$z/constraint_${c}_power_limit_uw"]=$(cat "$z/constraint_${c}_power_limit_uw"); done; done; }
write_pl() {  # path value ; returns non-zero if the kernel refused or the read-back differs
  if [ "$DRY" = 1 ]; then echo "[dry-run] echo $2 > $1   (then read back; abort + restore if refused or different)"; return 0; fi
  if [ "$TEST" = 1 ] && [ "$2" = "${SWEEP_TEST_REFUSE_UW:-x}" ]; then log "(test) simulated EINVAL for $2"; return 1; fi
  if ! { [ "$TEST" = 1 ] && [ "$2" = "${SWEEP_TEST_IGNORE_UW:-x}" ]; }; then printf '%s' "$2" > "$1" 2>/dev/null || { log "WRITE REFUSED by the kernel: $1 <- $2"; return 1; }; fi
  local got; got=$(cat "$1")
  [ "$got" = "$2" ] || { log "READ-BACK MISMATCH right after the write: $1 wanted $2 has $got"; return 1; }
}
abort_write() { log "ABORT: could not set the limit ($1); restoring the values found at start"; exit 5; }
set_limits() {  # pl1_w pl2_w ; PL1 <= PL2 at every step
  local z p1=$(( $1 * 1000000 )) p2=$(( $2 * 1000000 )) cur
  for z in "${Z[@]}"; do
    cur=$(cat "$z/constraint_1_power_limit_uw")
    if [ "$p2" -lt "$cur" ]; then
      write_pl "$z/constraint_0_power_limit_uw" $p1 || abort_write "$z PL1 $p1"; write_pl "$z/constraint_1_power_limit_uw" $p2 || abort_write "$z PL2 $p2"
    else
      write_pl "$z/constraint_1_power_limit_uw" $p2 || abort_write "$z PL2 $p2"; write_pl "$z/constraint_0_power_limit_uw" $p1 || abort_write "$z PL1 $p1"
    fi
    EXP["$z/constraint_0_power_limit_uw"]=$p1; EXP["$z/constraint_1_power_limit_uw"]=$p2
  done
}
CHANGES=0
verify_limits() {  # mode: set (re-apply once, abort on a second change in the block) | watch (log only)
  if [ "$DRY" = 1 ]; then echo "[dry-run] verify the limits equal what was set; a change by thermald/tuned/firmware is logged, re-applied once, a second one in the block aborts + restores ($1 mode)"; return 0; fi
  local p cur changed=0
  for p in "${!EXP[@]}"; do
    cur=$(cat "$p")
    if [ "$cur" != "${EXP[$p]}" ]; then
      log "LIMIT CHANGED WITHOUT THIS SCRIPT: $p expected ${EXP[$p]} now $cur"
      changed=1
      if [ "$1" = watch ]; then EXP[$p]=$cur; fi
    fi
  done
  if [ $changed = 1 ] && [ "$1" = set ]; then
    CHANGES=$((CHANGES + 1))
    if [ $CHANGES -gt 1 ]; then log "ABORT: the limits were changed by something else a second time in this block; restoring"; exit 6; fi
    log "re-applying $PL1/$PL2 W (once)"; set_limits "$PL1" "$PL2"
  fi
  return 0
}
check_ac() {
  if [ "$DRY" = 1 ]; then return 0; fi
  local waited=0
  while [ "$(cat $AC)" != 1 ]; do
    if [ $waited = 0 ]; then log "charger is out: pausing (limits stay as set; they are restored at the end)"; fi
    if [ $waited -ge 600 ]; then log "no charger after 600 s: stopping"; exit 3; fi
    sleep 10; waited=$((waited + 10))
  done
  if [ $waited -gt 0 ]; then log "charger back after ${waited} s"; fi
}
rest_until() {  # temp_c cap_s
  if [ "$DRY" = 1 ]; then echo "[dry-run] rest until package <= $1 C or $2 s"; return 0; fi
  local t=0
  while [ "$(temp_c)" -gt "$1" ] && [ $t -lt "$2" ]; do sleep 5; t=$((t + 5)); done
  log "rest ${t} s, package $(temp_c) C (target $1)"
}
run_py() {  # a helper as the user, in the background so a signal can kill the exact PID; its output goes to RES/cells.out, opened by the user
  if [ "$DRY" = 1 ]; then echo "[dry-run] sudo -u $U -H python3 -I $*"; return 0; fi
  if [ "$TEST" = 1 ]; then sleep "${SWEEP_TEST_CELL_S:-30}" & else
    "${UR[@]}" bash -c 'out=$1; shift; exec python3 -I "$@" >> "$out" 2>&1' _ "$RES/cells.out" "$@" &
  fi
  CPID=$!
  local rc=0; wait $CPID || rc=$?
  CPID=
  return $rc
}

save_original() {
  local f=$STATE/original-limits.txt z c v l n=0 lines=() res nm
  for z in "${Z[@]}"; do
    res=$(realpath -e -- "$z"); nm=$(cat "$z/name")
    lines+=("#ZONE $(basename "$z") $res $nm")
  done
  for z in "${Z[@]}"; do
    for c in "$z"/constraint_[0-9]_power_limit_uw "$z"/constraint_[0-9]_time_window_us "$z"/enabled; do
      [ -e "$c" ] || continue
      v=$(cat "$c" 2>/dev/null) || continue          # unreadable (ENODATA) values are not saved and never written
      [[ $v =~ ^[0-9]+$ ]] || continue
      lines+=("$c $v")
    done
  done
  n=${#lines[@]}
  ( umask 077; printf '%s\n' "${lines[@]}" "#END $n" > "$f" )
  chmod 600 "$f"
  sync "$f" "$STATE"
  "$RESTORE" --check "$f"                              # the restore's own validation, on the live zones, before any write
  for l in "${lines[@]}"; do
    case $l in '#ZONE'*) continue;; esac
    [ "$(cat "${l% *}")" = "${l#* }" ] || { echo "value of ${l% *} changed while saving; not starting" >&2; return 1; }
  done
  cp "$f" "$PUB/original-limits.txt"
  SAVED=1
  log "saved $n lines (zones resolved, fsynced, re-read, validated by --check) to $f:"
  sed 's/^/    /' "$f" | tee -a "$LOG"
}

NL=$(echo $LIMITS | wc -w); NC=$(echo $CACHES | wc -w)
CELLS_CSV=$(echo $CELLS | tr ' ' ',')
if [ "$DRY" = 0 ] && [ "$TEST" = 0 ] || [ "$TEST" = 1 ]; then "${UR[@]}" mkdir -p "$RES"; fi   # created by the user, sweep/ parent included
PL1=; PL2=
EST=$("${UR[@]}" python3 -I tools/sycl/sweep_cell.py estimate tools/sycl/sweep_times.json "$NL" "$NC" "$REPS" "$CELLS_CSV" "$BLOCK_REST_EST" "$PROBE_OFF_S" "$PROBED")
log "sweep_power.sh PID $$ (stop it with Ctrl-C or: kill $$ ; the limits are restored first)"
if [ -n "${SWEEP_FROM_COPY:-}" ]; then log "running from the root-owned copy; sha256: $(sha256sum "$STATE/sweep_power.sh" "$STATE/sweep_restore.sh" | tr '\n' ' ')"; fi
log "limits: $LIMITS ; caches: $CACHES ; cells: $CELLS ; reps $REPS ; results $RES ; root files $STATE and $PUB"
log "estimated duration: $EST (estimate from single runs at the current limits; the real run may be shorter or longer)"
log "limits found at start:"; if [ "$DRY" = 1 ]; then show_limits; else show_limits | tee -a "$LOG"; fi
snapshot_expected
if [ "$DRY" = 0 ]; then
  save_original
  printf '#wrap %s %s\n' "$(cat "${Z[0]}/max_energy_range_uj")" "$(cat "${Z[1]}/max_energy_range_uj")" > "$PUB/energy.log"
  ( while :; do printf '%s %s %s\n' "$(date +%s.%N)" "$(cat "${Z[0]}/energy_uj")" "$(cat "${Z[1]}/energy_uj")"; sleep 0.25; done ) >> "$PUB/energy.log" &
  SAMP_PID=$!
  log "energy sampler PID $SAMP_PID (reads energy_uj only) -> $PUB/energy.log"
else
  echo "[dry-run] stage 1: check root/charger, $BASE (real dir, root, 0700) and $PUBBASE; create $STATE (0700) and $PUB (0755); copy sweep_power.sh and sweep_restore.sh into $STATE, print sha256, re-exec the copy"
  echo "[dry-run] stage 2: save the zones (resolved dir + name) and values to $STATE/original-limits.txt, fsync, re-read, '$RESTORE --check' on it; start the energy_uj reader (root, read-only)"
fi

for lim in $LIMITS; do
  check_ac
  CHANGES=0
  if [ "$lim" = current ]; then
    LABEL=current; log "=== limit: current (not changed) ==="
  else
    PL1=${lim%/*}; PL2=${lim#*/}; LABEL=$PL1-$PL2; log "=== limit PL1/PL2 $PL1/$PL2 W (both zones) ==="
    set_limits "$PL1" "$PL2"
    if [ "$DRY" = 1 ]; then echo "[dry-run] sleep 5"; else sleep 5; fi
    verify_limits set
  fi
  if [ "$DRY" = 0 ]; then show_limits | tee -a "$LOG"; fi
  rest_until $REST_BLOCK_C $REST_BLOCK_CAP
  run_py tools/sycl/sweep_cell.py probe-off "$RES" "$LABEL" --seconds $PROBE_OFF_S || log "probe-off FAILED rc=$?"
  for cache in $CACHES; do
    log "--- limit $LABEL cache $cache ---"
    for rep in $(seq 1 $REPS); do
      for cell in $CELLS; do
        check_ac; if [ -n "$PL1" ]; then verify_limits set; else verify_limits watch; fi
        rest_until $REST_CELL_C $REST_CELL_CAP
        log "cell $cell cache $cache rep $rep package $(temp_c) C"
        run_py tools/sycl/sweep_cell.py run "$RES" "$LABEL" "$cache" "$cell" --rep $rep --energy-log "$PUB/energy.log" || log "cell $cell FAILED rc=$?"
      done
    done
    if [ "$PROBED" = 1 ]; then
      for cell in gen1314 long; do   # probes alongside the engine
        case " $CELLS " in *" $cell "*) ;; *) continue;; esac
        check_ac; if [ -n "$PL1" ]; then verify_limits set; else verify_limits watch; fi
        rest_until $REST_CELL_C $REST_CELL_CAP
        log "cell $cell cache $cache with probes"
        run_py tools/sycl/sweep_cell.py run "$RES" "$LABEL" "$cache" "$cell" --rep 1 --probe --energy-log "$PUB/energy.log" || log "probe cell $cell FAILED rc=$?"
      done
    fi
  done
done
log "sweep finished; summary: python3 -I tools/sycl/sweep_summary.py $RES"
