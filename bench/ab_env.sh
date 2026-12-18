#!/bin/bash
# A/B of Strata env flags (Turing prefill). Always restores the good profile at the end.
P=/srv/llm/strata/qwen4-iq2s-mtp.json
GOOD=/srv/llm/strata/qwen4-iq2s-mtp.json.bak-20261218-preenv
cp -p "$P" "$GOOD"
wait_ready() {
  for i in $(seq 1 60); do
    curl -s -m2 127.0.0.1:8090/v1/status | grep -q '"loaded": true' && return 0
    sleep 2
  done
  echo "NOT READY"; journalctl --user -u strata-qwen4 -n 8 --no-pager; return 1
}
restore() {
  cp -p "$GOOD" "$P"
  systemctl --user restart strata-qwen4
  wait_ready && echo "RESTORED good profile"
}
trap restore EXIT

run_cfg() {  # label KEY=VAL ...
  local label=$1; shift
  local f='.'
  for kv in "$@"; do f="$f | .env[\"${kv%%=*}\"] = \"${kv#*=}\""; done
  jq "$f" "$GOOD" > "$P"
  systemctl --user restart strata-qwen4
  if ! wait_ready; then echo "{\"cfg\": \"$label\", \"error\": \"not ready\"}"; return; fi
  sleep 3
  timeout 600 python3 /tmp/pfbench.py "$label" || echo "{\"cfg\": \"$label\", \"error\": \"bench failed\"}"
}

run_cfg base
run_cfg sm75 STRATA_PF_FUSED_SM75=1
run_cfg sm75iq STRATA_PF_FUSED_SM75=1 STRATA_PF_FUSED_SM75_IQ=1
run_cfg iq2s STRATA_PF_FUSED_IQ2S=1
run_cfg fused_all STRATA_PF_FUSED=1 STRATA_PF_FUSED_SM75=1 STRATA_PF_FUSED_SM75_IQ=1 STRATA_PF_FUSED_IQ2S=1
run_cfg exp8 STRATA_EXP_MODE=8
