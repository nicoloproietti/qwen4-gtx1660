#!/bin/bash
# A/B on the uncensored model: MTP, cache-ram, tail-skip. Waits for 5 idle minutes, aborts on user activity,
# always restarts the rustingstrata service (router.conf is never touched).
RS=/srv/llm/rustingstrata
export STRATA_NVRTC=$RS/nvrtc/libnvrtc.so LD_LIBRARY_PATH=$RS/nvrtc STRATA_KV_HOST=all
M=$RS/model-unc/Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ2_S-00001-of-00002.gguf
OUT=$RS/ab-unc.out; : > $OUT
log() { echo "[$(date +%T)] $*" | tee -a $OUT; }
PID=
restore() {
  [ -n "$PID" ] && { kill $PID 2>/dev/null; sleep 4; kill -9 $PID 2>/dev/null; }
  systemctl --user start rustingstrata
  for i in $(seq 1 90); do curl -s -m2 127.0.0.1:8090/metrics | grep -q "^strata_up 1" && break; sleep 2; done
  log "SERVICE BACK: $(systemctl --user is-active rustingstrata)"; log "DONE"
}
# 1) wait for 5 idle minutes: no busy/waiting and no new request line in the engine log
idle=0
while [ $idle -lt 300 ]; do
  m=$(curl -s -m3 127.0.0.1:8090/metrics)
  b=$(echo "$m" | awk '/^strata_busy /{print $2}'); w=$(echo "$m" | awk '/^strata_waiting /{print $2}')
  r=$(journalctl --user -u rustingstrata --since "-20s" --no-pager | grep -cE "request [0-9]+:|decode:|prefill:")
  if [ "${b:-1}" = 0 ] && [ "${w:-1}" = 0 ] && [ "$r" = 0 ]; then idle=$((idle+10)); else idle=0; fi
  sleep 10
done
log "idle 5 min, starting"
trap restore EXIT
START=$(date "+%Y-%m-%d %H:%M:%S")
user_active() { [ "$(journalctl --user -u hibernate-proxy --since "$START" --no-pager | grep -c "\[hp\]")" != 0 ]; }
systemctl --user stop rustingstrata; sleep 4
fill() {  # park 6 distinct ~12k-token conversations (prefill only)
  python3 - <<'PY'
import json, urllib.request
src = open("/srv/llm/strata/hibernate_proxy.py").read()
for i in range(6):
    p = f"Sessione {i}: " + (f"[{i}] " + src)[:42000] + "\nRiassumi in una riga."
    b = json.dumps({"model": "x", "messages": [{"role": "user", "content": p}], "max_tokens": 1, "temperature": 0}).encode()
    urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8095/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=600).read()
PY
}
bench() {  # label fill(0/1) flags...
  local label=$1 dofill=$2; shift 2
  user_active && { log "USER ACTIVE, abort"; exit 0; }
  $RS/bin/rustingstrata serve --model $M --gpu --ctx 131072 --kv q4 --chunk 2048 "$@" --addr 127.0.0.1:8095 --no-webui > $RS/serve-$label.log 2>&1 &
  PID=$!
  for i in $(seq 1 200); do grep -q "^\[.*\] loaded " $RS/serve-$label.log && break; kill -0 $PID 2>/dev/null || break; sleep 2; done
  log "=== $label ($*)"; grep -E "GPU memory|settings" $RS/serve-$label.log | head -2 | cut -c12-230 | tee -a $OUT
  BENCH_URL=http://127.0.0.1:8095/v1/chat/completions timeout 900 python3 /tmp/pfbench_rs.py "$label" 2>&1 | cut -c1-200 | tee -a $OUT
  [ "$dofill" = 1 ] && { fill && log "filled 6 parked conversations"; }
  f0=$(cut -d" " -f12 /proc/$PID/stat); s0=$(awk '/SwapFree/{print $2}' /proc/meminfo)
  BENCH_BASE=http://127.0.0.1:8095 timeout 1500 python3 /tmp/bench_rs.py "$label" 2 2>/dev/null | python3 -c "
import sys,json
for l in sys.stdin:
    r=json.loads(l); print(r['task'], r['run'], 'gen', r['gen_n'], 'tps', r['gen_tps'], 'wall', r['wall_s'])" | tee -a $OUT
  log "majflt during decode bench: $(( $(cut -d" " -f12 /proc/$PID/stat) - f0 )), swap used delta MB: $(( (s0 - $(awk '/SwapFree/{print $2}' /proc/meminfo))/1024 )), MemAvailable MB: $(( $(awk '/MemAvailable/{print $2}' /proc/meminfo)/1024 ))"
  grep -E "done:" $RS/serve-$label.log | sed -E 's/.*-> //' | cut -c1-160 | tail -6 | tee -a $OUT
  kill $PID; sleep 5; kill -9 $PID 2>/dev/null; PID=
}
bench unc-mtp1-c6144 1 --mtp 1 --cache-ram 6144
bench unc-mtp0-c6144 0 --mtp 0 --cache-ram 6144
bench unc-mtp1-c2048 1 --mtp 1 --cache-ram 2048
bench unc-mtp1-c6144-ts6 0 --mtp 1 --cache-ram 6144 --tail-skip 6
