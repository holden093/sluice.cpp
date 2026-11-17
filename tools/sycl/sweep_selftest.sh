#!/bin/bash
# Self-test of the sweep's root-side safety, no root, no sudo, never /sys: builds fake powercap trees under build/sweep-selftest/ that mirror the real
# layout (class dir whose zone entries are symlinks into a devices dir) and feeds sweep_restore.sh (test mode) bad and good inputs; then the abort,
# signal and rewrite behaviour of sweep_power.sh on a fake tree. Exit 0 only if every case behaves as expected.
repo=$(cd "$(dirname "$0")/../.." && pwd)
T=$repo/build/sweep-selftest
rm -rf "$T"; mkdir -p "$T"
ME=$(id -u); fails=0
export SWEEP_RESTORE_TEST_UID=$ME
R=$repo/tools/sycl/sweep_restore.sh
ZA=virtual/powercap/intel-rapl/intel-rapl:0; ZB=virtual/powercap/intel-rapl-mmio/intel-rapl-mmio:0
mk_tree() {  # dir : class/ (symlinked zones) + devices/ ; values 35/37 W (msr) and 20/37 W (mmio)
  local d=$1 z
  rm -rf "$d"; mkdir -p "$d/class" "$d/devices/$ZA" "$d/devices/$ZB"
  ln -s "../devices/$ZA" "$d/class/intel-rapl:0"; ln -s "../devices/$ZB" "$d/class/intel-rapl-mmio:0"
  for z in "$d/devices/$ZA" "$d/devices/$ZB"; do
    echo package-0 > "$z/name"
    echo 35000000 > "$z/constraint_0_power_limit_uw"; echo 37000000 > "$z/constraint_1_power_limit_uw"
    echo 28000000 > "$z/constraint_0_time_window_us"; echo 976 > "$z/constraint_1_time_window_us"; echo 1 > "$z/enabled"
    echo 1000 > "$z/energy_uj"; echo 262143328850 > "$z/max_energy_range_uj"
  done
  echo 20000000 > "$d/devices/$ZB/constraint_0_power_limit_uw"
}
use_tree() { export SWEEP_POWERCAP_ROOT=$1/class SWEEP_DEVICES_ROOT=$1/devices; }
fix_end() { local n; n=$(( $(wc -l < "$1") - 1 )); sed -i '$d' "$1"; echo "#END $n" >> "$1"; }
good_file() {  # tree statedir : a valid saved file for the tree (2 #ZONE lines, then entries)
  local d=$1 s=$2 z c l=()
  mkdir -p "$s"; chmod 700 "$s"
  l+=("#ZONE intel-rapl:0 $(realpath "$d/class/intel-rapl:0") $(cat "$d/class/intel-rapl:0/name")" "#ZONE intel-rapl-mmio:0 $(realpath "$d/class/intel-rapl-mmio:0") $(cat "$d/class/intel-rapl-mmio:0/name")")
  for z in intel-rapl:0 intel-rapl-mmio:0; do for c in constraint_0_power_limit_uw constraint_1_power_limit_uw constraint_0_time_window_us enabled; do l+=("$d/class/$z/$c $(cat "$d/class/$z/$c")"); done; done
  ( printf '%s\n' "${l[@]}" "#END ${#l[@]}" ) > "$s/original-limits.txt"; chmod 600 "$s/original-limits.txt"
}
state_of() { echo "$T/state-$1"; }
expect_refused() {  # name, expected reason (grep pattern), then the command
  local name=$1 why=$2; shift 2
  local out rc
  out=$("$@" 2>&1); rc=$?
  if [ $rc = 2 ] && grep -q "REFUSED.*$why" <<<"$out"; then echo "PASS refused: $name -> $(grep -m1 REFUSED <<<"$out" | sed "s#$T/##g" | cut -c1-170)"
  else echo "FAIL $name: rc=$rc"; echo "$out" | head -5; fails=$((fails + 1)); fi
}
snap() { find "$1/devices" -type f -print0 | sort -z | xargs -0 cat | sha256sum | cut -c1-16; }

echo "== refusals (every one must leave the fake tree and the canary untouched)"
mk_tree "$T/pc"; use_tree "$T/pc"
echo canary > "$T/canary"
before=$(snap "$T/pc"); cbefore=$(cat "$T/canary")
S=$(state_of 1); good_file "$T/pc" "$S"; sed -i "3i $T/canary 1" "$S/original-limits.txt"; fix_end "$S/original-limits.txt"
expect_refused "arbitrary path (canary)" "path outside" "$R" "$S/original-limits.txt"
S=$(state_of 2); good_file "$T/pc" "$S"; sed -i "3i $T/pc/class/intel-rapl:0/energy_uj 5" "$S/original-limits.txt"; fix_end "$S/original-limits.txt"
expect_refused "non-whitelisted leaf (energy_uj)" "not on the whitelist" "$R" "$S/original-limits.txt"
S=$(state_of 3); good_file "$T/pc" "$S"; sed -i "3i $T/pc/class/intel-rapl:0/../../canary 1" "$S/original-limits.txt"; fix_end "$S/original-limits.txt"
expect_refused "path traversal" "not on the whitelist" "$R" "$S/original-limits.txt"
S=$(state_of 4); mkdir -p "$S"; chmod 700 "$S"; : > "$S/original-limits.txt"; chmod 600 "$S/original-limits.txt"
expect_refused "empty file" "empty or truncated" "$R" "$S/original-limits.txt"
S=$(state_of 5); good_file "$T/pc" "$S"; sed -i '$d' "$S/original-limits.txt"
expect_refused "truncated (no #END)" "no '#END" "$R" "$S/original-limits.txt"
S=$(state_of 6); good_file "$T/pc" "$S"; sed -i '4d' "$S/original-limits.txt"
expect_refused "entry missing (trailer count)" "trailer says" "$R" "$S/original-limits.txt"
S=$(state_of 7); good_file "$T/pc" "$S"; sed -i '3s/ [0-9]*$/ PWNED/' "$S/original-limits.txt"
expect_refused "non-numeric value" "decimal integer" "$R" "$S/original-limits.txt"
S=$(state_of 8); good_file "$T/pc" "$S"; sed -i '3s/ [0-9]*$/ -5/' "$S/original-limits.txt"
expect_refused "negative value" "decimal integer" "$R" "$S/original-limits.txt"
S=$(state_of 9); good_file "$T/pc" "$S"; sed -i '/intel-rapl-mmio:0\/constraint_1_power_limit_uw/d' "$S/original-limits.txt"; fix_end "$S/original-limits.txt"
expect_refused "PL2 of a zone missing" "no PL2" "$R" "$S/original-limits.txt"
S=$(state_of 10); good_file "$T/pc" "$S"; mv "$S/original-limits.txt" "$S/real"; ln -s real "$S/original-limits.txt"
expect_refused "state file is a symlink" "is a symlink" "$R" "$S/original-limits.txt"
S=$(state_of 11); good_file "$T/pc" "$S.real"; ln -s "$S.real" "$S"
expect_refused "state directory is a symlink" "is a symlink" "$R" "$S/original-limits.txt"
S=$(state_of 12); good_file "$T/pc" "$S"; chmod 666 "$S/original-limits.txt"
expect_refused "state file is world-writable" "group/world-writable" "$R" "$S/original-limits.txt"
S=$(state_of 13); good_file "$T/pc" "$S"; chmod 777 "$S"
expect_refused "state directory is world-writable" "group/world-writable" "$R" "$S/original-limits.txt"
S=$(state_of 14); good_file "$T/pc" "$S"; chmod 755 "$S"
expect_refused "state directory readable by others (not 0700)" "want 0700" "$R" "$S/original-limits.txt"
S=$(state_of 15); good_file "$T/pc" "$S"
expect_refused "state file owned by a non-root user" "not owned by root" env SWEEP_RESTORE_TEST_UID=$((ME + 1)) "$R" "$S/original-limits.txt"
S=$(state_of 16); good_file "$T/pc" "$S"; sed -i '3p' "$S/original-limits.txt"; fix_end "$S/original-limits.txt"
expect_refused "duplicate path" "duplicate path" "$R" "$S/original-limits.txt"
S=$(state_of 17); good_file "$T/pc" "$S"; sed -i '1s|^\(#ZONE intel-rapl:0\) [^ ]* |\1 /etc/powercap |' "$S/original-limits.txt"
expect_refused "recorded zone directory outside the devices dir" "not under" "$R" "$S/original-limits.txt"
S=$(state_of 18); good_file "$T/pc" "$S"; sed -i '1,2d' "$S/original-limits.txt"; fix_end "$S/original-limits.txt"
expect_refused "no #ZONE lines" "whitelist" "$R" "$S/original-limits.txt"
expect_refused "non-root without test mode" "must run as root" env -u SWEEP_RESTORE_TEST_UID "$R" "$(state_of 1)/original-limits.txt"
# zone symlinks and leaves in the live tree (the values are changed first: nothing may be written back by a refused restore)
S=$(state_of 19); good_file "$T/pc" "$S"
mk_tree "$T/pcz"; use_tree "$T/pcz"; S=$(state_of 20); good_file "$T/pcz" "$S"
echo 10000000 > "$T/pcz/devices/$ZA/constraint_0_power_limit_uw"
mkdir -p "$T/pcz/devices/virtual/powercap/other/intel-rapl:0"; echo package-0 > "$T/pcz/devices/virtual/powercap/other/intel-rapl:0/name"; zb=$(snap "$T/pcz")
rm "$T/pcz/class/intel-rapl:0"; ln -s "../devices/virtual/powercap/other/intel-rapl:0" "$T/pcz/class/intel-rapl:0"
expect_refused "zone symlink pointed to another directory under devices" "resolves to" "$R" "$S/original-limits.txt"
rm "$T/pcz/class/intel-rapl:0"; mkdir -p "$T/outside"; echo package-0 > "$T/outside/name"; ln -s "$T/outside" "$T/pcz/class/intel-rapl:0"
expect_refused "zone symlink pointed outside devices" "resolves to" "$R" "$S/original-limits.txt"
rm "$T/pcz/class/intel-rapl:0"; ln -s "../devices/$ZA" "$T/pcz/class/intel-rapl:0"; echo evil > "$T/pcz/devices/$ZA/name"
expect_refused "zone name changed" "has name" "$R" "$S/original-limits.txt"
echo package-0 > "$T/pcz/devices/$ZA/name"; rm "$T/pcz/devices/$ZA/constraint_0_time_window_us"; ln -s "$T/canary" "$T/pcz/devices/$ZA/constraint_0_time_window_us"
expect_refused "leaf is a symlink (to the canary)" "is a symlink" "$R" "$S/original-limits.txt"
rm "$T/pcz/devices/$ZA/constraint_0_time_window_us"; echo 28000000 > "$T/pcz/devices/$ZA/constraint_0_time_window_us"
[ "$(snap "$T/pcz")" = "$zb" ] && [ "$(cat "$T/canary")" = "$cbefore" ] && echo "PASS nothing was written by any refused restore (tree and canary unchanged)" || { echo "FAIL a refused restore wrote something"; fails=$((fails + 1)); }
[ "$(snap "$T/pc")" = "$before" ] && [ "$(cat "$T/canary")" = "$cbefore" ] && echo "PASS first tree and canary unchanged after all refusals" || { echo "FAIL tree or canary changed"; fails=$((fails + 1)); }

echo "== valid file on the real layout (class symlinks -> devices) applied; --check does not write"
mk_tree "$T/pc3"; use_tree "$T/pc3"; S=$(state_of 21); good_file "$T/pc3" "$S"
for z in $ZA $ZB; do echo 10000000 > "$T/pc3/devices/$z/constraint_0_power_limit_uw"; echo 15000000 > "$T/pc3/devices/$z/constraint_1_power_limit_uw"; echo 0 > "$T/pc3/devices/$z/enabled"; done
out=$("$R" --check "$S/original-limits.txt" 2>&1); rc=$?; echo "$out" | sed "s#$T/##g" | sed 's/^/    /'
[ $rc = 0 ] && [ "$(cat "$T/pc3/devices/$ZA/constraint_0_power_limit_uw")" = 10000000 ] && echo "PASS --check ok and wrote nothing" || { echo "FAIL --check rc=$rc"; fails=$((fails + 1)); }
out=$("$R" "$S/original-limits.txt" 2>&1); rc=$?
echo "$out" | sed "s#$T/##g" | head -9 | sed 's/^/    /'
if [ $rc = 0 ] && [ "$(cat "$T/pc3/devices/$ZA/constraint_0_power_limit_uw")" = 35000000 ] && [ "$(cat "$T/pc3/devices/$ZB/constraint_0_power_limit_uw")" = 20000000 ] && [ "$(cat "$T/pc3/devices/$ZA/constraint_1_power_limit_uw")" = 37000000 ] && [ "$(cat "$T/pc3/devices/$ZB/enabled")" = 1 ]; then echo "PASS valid file applied through the zone symlinks (35/37 and 20/37, enabled 1), rc=0"; else echo "FAIL valid restore rc=$rc"; fails=$((fails + 1)); fi
"$R" "$S/original-limits.txt" >/dev/null 2>&1 && echo "PASS restoring twice is harmless (rc=0)" || { echo "FAIL second restore"; fails=$((fails + 1)); }

echo "== signals during a restore (INT, INT, TERM, HUP, QUIT sent to the exact PID while it writes slowly)"
mk_tree "$T/pc4"; use_tree "$T/pc4"; S=$(state_of 22); good_file "$T/pc4" "$S"
for z in $ZA $ZB; do echo 10000000 > "$T/pc4/devices/$z/constraint_0_power_limit_uw"; echo 15000000 > "$T/pc4/devices/$z/constraint_1_power_limit_uw"; done
python3 -I - "$R" "$S/original-limits.txt" "$T/pc4" "$ZA" "$ZB" <<'PY' || fails=$((fails + 1))
import os, signal, subprocess, sys, time
r, f, pc, za, zb = sys.argv[1:6]
env = dict(os.environ, SWEEP_POWERCAP_ROOT=pc + "/class", SWEEP_DEVICES_ROOT=pc + "/devices", SWEEP_RESTORE_TEST_DELAY="0.4")
p = subprocess.Popen([r, f], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
time.sleep(1.0)
for s in (signal.SIGINT, signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
    p.send_signal(s); time.sleep(0.2)
out = p.communicate()[0]
v = lambda z, c: open("%s/devices/%s/constraint_%d_power_limit_uw" % (pc, z, c)).read().strip()
ok = p.returncode == 0 and v(za, 0) == "35000000" and v(zb, 0) == "20000000" and v(za, 1) == "37000000"
print(("PASS" if ok else "FAIL") + ": restore survived 5 signals, rc=%s, PL1 msr %s mmio %s" % (p.returncode, v(za, 0), v(zb, 0)))
sys.exit(0 if ok else 1)
PY

# ---- sweep_power.sh on a fake tree. Common driver: runs it with the test hooks, returns exit code and output, polls the log.
cat > "$T/drive.py" <<'PY'
import glob, os, signal, subprocess, sys, time
repo, T, name, mode = sys.argv[1:5]
ZA, ZB = "virtual/powercap/intel-rapl/intel-rapl:0", "virtual/powercap/intel-rapl-mmio/intel-rapl-mmio:0"
pc = T + "/" + name
base, pub = T + "/base-" + name, T + "/pub-" + name
os.makedirs(base, mode=0o700, exist_ok=True); os.makedirs(pub, mode=0o755, exist_ok=True); os.chmod(base, 0o700)
open(T + "/ac", "w").write("1\n"); open(T + "/temp", "w").write("40000\n")
env = dict(os.environ, SWEEP_TEST_MODE="1", SWEEP_POWERCAP_ROOT=pc + "/class", SWEEP_DEVICES_ROOT=pc + "/devices", SWEEP_STATE_BASE=base, SWEEP_PUB_BASE=pub,
           SWEEP_AC_FILE=T + "/ac", SWEEP_TEMP_FILE=T + "/temp", SWEEP_TEST_CELL_S="3", SWEEP_RESTORE_TEST_DELAY="0.3")
args = ["--cells", "long longcold real8k", "--reps", "1", "--results", T + "/res-" + name, "--rest-block-cap-s", "1"]
if mode == "refuse": env["SWEEP_TEST_REFUSE_UW"] = "25000000"; args = ["--cells", "long", "--reps", "1", "--results", T + "/res-" + name]
if mode == "ignore": env["SWEEP_TEST_IGNORE_UW"] = "25000000"; args = ["--cells", "long", "--reps", "1", "--results", T + "/res-" + name]
if mode in ("badbase_link", "badbase_mode", "badbase_perm"):
    shutil_base = base
    os.rmdir(base)
    if mode == "badbase_link": os.symlink(pub, base)
    else: os.makedirs(base); os.chmod(base, 0o755 if mode == "badbase_mode" else 0o777)
if mode == "dry": args = ["--dry-run", "--quick"]
p = subprocess.Popen([repo + "/tools/sycl/sweep_power.sh"] + args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
def v(z, c): return open("%s/devices/%s/constraint_%d_power_limit_uw" % (pc, z, c)).read().strip()
def logtext():
    return "".join(open(f).read() for f in glob.glob(pub + "/*.pub/sweep.log"))
def wait_for(s, t=60):
    t0 = time.time()
    while time.time() - t0 < t and s not in logtext() and p.poll() is None: time.sleep(0.1)
    return s in logtext()
if mode == "int":
    wait_for("cell long cache 4096"); changed = v(ZB, 0)
    p.send_signal(signal.SIGINT); time.sleep(0.4)
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT): p.send_signal(s); time.sleep(0.15)
if mode == "rewrite":
    wait_for("cell long cache 4096"); open("%s/devices/%s/constraint_0_power_limit_uw" % (pc, ZB), "w").write("12000000")
    wait_for("re-applying"); wait_for("cell longcold cache 4096"); open("%s/devices/%s/constraint_0_power_limit_uw" % (pc, ZB), "w").write("12000000")
out = p.communicate()[0]
rc = p.returncode
log = logtext()
rest = lambda: (v(ZA, 0), v(ZB, 0), v(ZA, 1), v(ZB, 1))
res = {"rc": rc, "limits_after": rest(), "log": log, "out": out}
import json; print(json.dumps(res))
PY
drive() {  # name mode -> JSON on stdout
  mk_tree "$T/$1"; python3 -I "$T/drive.py" "$repo" "$T" "$1" "$2"
}
jget() { python3 -I -c "import json,sys;d=json.loads(sys.stdin.read());print(eval(sys.argv[1]))" "$1"; }
ORIG="['35000000', '20000000', '37000000', '37000000']"
check() {  # name pass-condition-description cond
  if [ "$3" = 1 ]; then echo "PASS $1: $2"; else echo "FAIL $1: $2"; fails=$((fails + 1)); fi
}
echo "== sweep_power.sh on the fake tree"
J=$(drive pw1 int)
check "INT during a cell + 4 more signals during the restore" "exit 130, limits back to 35/37 and 20/37, root-owned copy used" "$(jget "int(d['rc']==130 and str(d['limits_after'])==\"$ORIG\" and 'running from the root-owned copy' in d['log'] and 'sha256' in d['out'])" <<<"$J")"
echo "$J" | jget "d['out'][:1500]" | sed 's/^/    /' | grep -E "sha256|PID|saved|restor|ok  " | head -8 | sed "s#$T/##g" | cut -c1-200
J=$(drive pw2 refuse)
check "kernel refuses the 25 W write (EINVAL)" "exit 5, ABORT logged, limits restored" "$(jget "int(d['rc']==5 and 'ABORT: could not set the limit' in d['log'] and str(d['limits_after'])==\"$ORIG\" and 'LIMIT CHANGED' not in d['log'])" <<<"$J")"
J=$(drive pw3 ignore)
check "write silently ignored (read-back differs)" "exit 5, READ-BACK MISMATCH logged, limits restored" "$(jget "int(d['rc']==5 and 'READ-BACK MISMATCH' in d['log'] and str(d['limits_after'])==\"$ORIG\" and 'LIMIT CHANGED' not in d['log'])" <<<"$J")"
J=$(drive pw4 rewrite)
check "something rewrites the limit twice in one block" "first change logged and re-applied once, second aborts (exit 6), limits restored" "$(jget "int(d['rc']==6 and d['log'].count('LIMIT CHANGED WITHOUT THIS SCRIPT')==2 and 're-applying 35/37 W (once)' in d['log'] and 'ABORT: the limits were changed' in d['log'] and str(d['limits_after'])==\"$ORIG\")" <<<"$J")"
for m in badbase_link badbase_mode badbase_perm; do
  J=$(drive pw5$m $m)
  check "state base dir ($m)" "refused before any write, limits untouched" "$(jget "int(d['rc']==2 and 'REFUSED' in d['out'] and str(d['limits_after'])==\"$ORIG\")" <<<"$J")"
done
J=$(drive pw6 dry)
check "dry run (--quick)" "prints the restore step and the write order, writes nothing" "$(jget "int(d['rc']==0 and '[dry-run] restore' in d['out'] and 'echo 30000000 >' in d['out'] and str(d['limits_after'])==\"$ORIG\")" <<<"$J")"

echo "== collect skips a root-only file instead of failing"
mkdir -p "$T/pubc" "$T/resc"; echo a > "$T/pubc/sweep.log"; echo b > "$T/pubc/original-limits.txt"; chmod 000 "$T/pubc/original-limits.txt"
out=$(python3 -I "$repo/tools/sycl/sweep_cell.py" collect "$T/pubc" "$T/resc" 2>&1); rc=$?
chmod 600 "$T/pubc/original-limits.txt"
if [ $rc = 0 ] && grep -q "skipped original-limits.txt" <<<"$out" && [ -f "$T/resc/root-sweep.log" ] && [ ! -e "$T/resc/root-original-limits.txt" ] && ! grep -q Traceback <<<"$out"; then echo "PASS collect: unreadable file skipped with a note, the rest copied, rc=0"; else echo "FAIL collect rc=$rc: $out"; fails=$((fails + 1)); fi

echo "== energy unwrap (several wraps inside one run)"
python3 -I - "$repo" <<'PY' || fails=$((fails + 1))
import importlib.util, sys, os, tempfile
spec = importlib.util.spec_from_file_location("sc", sys.argv[1] + "/tools/sycl/sweep_cell.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
W = 1_000_000_000
rows = ["#wrap %d %d" % (W, W)]
for i in range(0, 1201):    # 0.25 s steps, 400 W
    rows.append("%.2f %d %d" % (1000.0 + i * 0.25, (i * 100_000_000) % W, (i * 50_000_000) % W))
d = tempfile.mkdtemp(dir=os.path.join(sys.argv[1], "build")); p = os.path.join(d, "e.log"); open(p, "w").write("\n".join(rows) + "\n")
r = m.read_energy_log(p); j = m.joules(r, 1010.0, 1250.0)
ok = abs(j[0] - 96000) < 1e-6 and abs(j[1] - 48000) < 1e-6 and m.joules(r, 900.0, 1010.0) == [None, None]
print(("PASS" if ok else "FAIL") + ": unwrapped joules %s (expected [96000, 48000]); window outside the log -> None" % j)
sys.exit(0 if ok else 1)
PY
echo
if [ $fails = 0 ]; then echo "SELFTEST OK"; else echo "SELFTEST FAILED: $fails"; fi
exit $fails
