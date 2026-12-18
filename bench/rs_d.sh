#!/bin/bash
# Decode levers on RustingStrata (stock Qwen4, KV in host RAM). Always restarts Strata.
RS=/srv/llm/rustingstrata
export STRATA_NVRTC=$RS/nvrtc/libnvrtc.so LD_LIBRARY_PATH=$RS/nvrtc STRATA_KV_HOST=all
M=$RS/model/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
COMMON="--ctx 131072 --kv q4"
PID=
cleanup() {
  [ -n "$PID" ] && { kill $PID 2>/dev/null; sleep 3; kill -9 $PID 2>/dev/null; }
  systemctl --user start strata-qwen4
  for i in $(seq 1 60); do curl -s -m2 127.0.0.1:8090/v1/status | grep -q '"loaded": true' && break; sleep 2; done
  echo "STRATA BACK: $(systemctl --user is-active strata-qwen4)"
}
trap cleanup EXIT
systemctl --user stop strata-qwen4; sleep 3
bench() {  # label, extra serve flags...
  local label=$1; shift
  $RS/bin/rustingstrata serve --model $M --gpu $COMMON "$@" --addr 127.0.0.1:8095 --no-webui > $RS/serve-$label.log 2>&1 &
  PID=$!
  for i in $(seq 1 200); do grep -q "^\[.*\] loaded " $RS/serve-$label.log && break; kill -0 $PID 2>/dev/null || break; sleep 2; done
  echo "=== $label"; grep -E "GPU memory|settings" $RS/serve-$label.log | head -3 | cut -c12-250
  BENCH_URL=http://127.0.0.1:8095/v1/chat/completions timeout 900 python3 /tmp/pfbench_rs.py "$label" | cut -c1-200 || echo "PFBENCH FAILED"
  BENCH_BASE=http://127.0.0.1:8095 timeout 1500 python3 /tmp/bench_rs.py "$label" 2 >/dev/null 2>&1 || echo "BENCH FAILED"
  grep -E "done:" $RS/serve-$label.log | sed -E 's/.*-> //' | cut -c1-150
  kill $PID; sleep 5; kill -9 $PID 2>/dev/null; PID=
}
bench rs-c2048 --chunk 2048
bench rs-c2048-fast --chunk 2048 --fast-cpu
bench rs-c2048-fast-ts6 --chunk 2048 --fast-cpu --tail-skip 6
