#!/bin/bash
# A/B of Strata draft options. Always restores the good profile at the end.
P=/srv/llm/strata/qwen4-iq2s-mtp.json
GOOD=/srv/llm/strata/qwen4-iq2s-mtp.json.bak-20261217-prelookup
restore() {
  cp -p "$GOOD" "$P"
  systemctl --user restart strata-qwen4
  wait_ready
  echo "RESTORED good profile"
}
wait_ready() {
  for i in $(seq 1 90); do
    curl -s -m2 127.0.0.1:8090/v1/status | grep -q '"loaded": true' && return 0
    sleep 2
  done
  echo "NOT READY"; journalctl --user -u strata-qwen4 -n 15 --no-pager; return 1
}
trap restore EXIT

run_cfg() {  # label, extra args...
  local label=$1; shift
  jq --argjson extra "$(printf '%s\n' "$@" | jq -R . | jq -s .)" '.args += $extra' "$GOOD" > "$P"
  systemctl --user restart strata-qwen4
  if ! wait_ready; then echo "SKIP $label"; return; fi
  sleep 3
  systemctl --user is-active strata-qwen4
  python3 /tmp/bench.py "$label" 2
}

run_cfg chain4 --lookup-chain 4
run_cfg longctx8k --spec-long-ctx 8192
run_cfg lmax16 --lookup-max-t 16
