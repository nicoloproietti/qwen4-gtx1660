#!/bin/bash
# RustingStrata serving Qwen4-35B-A3B (GSQ-RCO IQ2_S) on a GTX 1660 SUPER 6 GB + 16 GB RAM.
RS=/srv/llm/rustingstrata
export STRATA_NVRTC=$RS/nvrtc/libnvrtc.so LD_LIBRARY_PATH=$RS/nvrtc
export STRATA_KV_HOST=all          # KV cache in host RAM: more VRAM for experts
exec $RS/bin/rustingstrata serve \
  --model $RS/model/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  --gpu --ctx 131072 --kv q4 --chunk 2048 \
  --alias qwen4-35b-a3b --addr 0.0.0.0:8090 --no-webui
