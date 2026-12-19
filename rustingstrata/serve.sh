#!/bin/bash
# RustingStrata serving Qwen4-35B-A3B (GSQ-RCO IQ2_S) on a GTX 1660 SUPER 6 GB + 16 GB RAM.
# Router: the request "model" picks qwen4-35b-a3b or qwen4-35b-a3b-uncensored (one loaded at a time).
RS=/srv/llm/rustingstrata
export STRATA_NVRTC=$RS/nvrtc/libnvrtc.so LD_LIBRARY_PATH=$RS/nvrtc
export STRATA_KV_HOST=all          # KV cache in host RAM: more VRAM for experts
export STRATA_ADAPT_EVERY=4 STRATA_ADAPT_SWAPS=16  # faster expert-cache adaptation: +3% decode avg, +7% on cold runs (A/B 2026-12-19)
exec $RS/bin/rustingstrata serve --router $RS/router.conf \
  --default-model qwen4-35b-a3b-uncensored \
  --allowed-hosts AISERVER_IP,aiserver \
  --addr 0.0.0.0:8090 --no-webui
