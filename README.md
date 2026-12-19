# Qwen4-35B-A3B on a GTX 1660 SUPER

**Running a 35B mixture-of-experts model as a coding-agent backend on a 6 GB GPU and 16 GB of RAM.**

> 🇮🇹 [Versione italiana](README.it.md)

This repository collects the configuration, scripts and measurements behind a home LLM server
that runs **Qwen4-35B-A3B** (MoE, ~3B active parameters, GSQ-RCO IQ2_S GGUF) for
[opencode](https://opencode.ai) and Open WebUI. Every number below was measured on this
machine, and the scripts that produced them are in [`bench/`](bench/).

## Highlights

- **6× faster prompt processing** by switching engine: GTX 16-series cards have no tensor cores,
  and engines that use tensor-core `mma` instructions on them crawl through prefill.
  [RustingStrata](https://github.com/RustingStudio/RustingStrata) has a CUDA-core path for these
  cards and reads prompts at ~550 tok/s instead of 89.
- **~50-55 tok/s generation** with 128k context, after moving the KV cache to host RAM, halving
  the prefill chunk so that more experts fit in VRAM, and skipping low-weight experts that miss VRAM.
- **Hibernation proxy** (Strata): saves the live conversation to disk and restores it, so switching
  sessions or restarting the engine does not mean re-reading 30-100k tokens.
- **Prewarm** (Strata): after an engine restart, the first new opencode session starts in 9 s instead of 67 s.
- **Conversations survive restarts**: RustingStrata's `--prompt-cache` writes the recent conversation
  states to disk and takes them back after an engine restart.
- **Two models from one server**: the stock and the uncensored Qwen4 behind a router, selected by
  the `model` field of each request.

## Results

| Engine | Prefill (4k-token prompt) | Decode, prose | Decode, file rewrite | Rewrite a function with ~6k tokens of context (wall time) |
|---|---:|---:|---:|---:|
| Strata, engine 0.1.83 ([profile](strata/qwen4-iq2s-mtp.json)) | 89 tok/s | 54 tok/s | 73 tok/s | 81 s |
| **RustingStrata 1.8.6** ([`serve.sh`](rustingstrata/serve.sh)) | **~550 tok/s** | 53 tok/s | 50 tok/s | **~17 s** |

For an agent that sends a 5-7k-token system prompt, reads files and command output on every turn,
prefill speed dominates. In short chats the two engines are roughly even.

## How it compares

Other published results for Qwen4-35B-A3B at ~2-bit on machines in the same class (≤ 8 GB of VRAM
or 16 GB of unified memory). The sources use different contexts and settings, so treat the numbers
as positions, not exact comparisons.

| Machine | Quant | Prefill | Decode | Source / notes |
|---|---|---:|---:|---|
| Mac mini M4, 16 GB, llama.cpp | UD-IQ2_XXS | 335 | ~31 | [benchmark matrix](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/blob/main/README.en.md) |
| GTX 1660 SUPER, RustingStrata | UD-IQ2_XXS | ~315 | 38-44 (~54 with MTP) | [RustingStrata docs](https://github.com/RustingStudio/RustingStrata); 32 GB RAM, GPU locked at 1300 MHz |
| **GTX 1660 SUPER, this repo** | **GSQ-RCO IQ2_S** | **~550** | **~50** (54-73 on Strata) | **16 GB RAM** |
| RTX 4060 8 GB, Strata | GSQ-RCO IQ2_S | 510-570 | unclear | [llm-bench.io](https://llm-bench.io/models/qwen4-35b-a3b-gsq-rco-iq2-s), 64k context |
| RTX 3070 Ti 8 GB, Strata 0.2.29 | GSQ-RCO IQ2_S | ~1500 | 74.9 (MTP) | [DEV article](https://dev.to/8gblab/qwen4-35b-a3b-hits-7486-toks-on-8gb-vram-the-gsq-rco-iq2s-recipe-with-the-two-config-files-21i3); 32 GB RAM, 8k context |

This is the fastest GTX 1660 SUPER result found, with half the RAM of the other one. 8 GB RTX cards
are still ahead: they have tensor cores and two more gigabytes for experts.

## Hardware

| Component | Details |
|---|---|
| GPU | NVIDIA GTX 1660 SUPER, 6 GB (Turing TU116, **no tensor cores**), PCIe 3.0 x16 |
| CPU | Intel Core i5-10400 (6 cores / 12 threads) |
| RAM | 2 × 8 GB DDR4-3200 |
| OS | Debian 13, headless, reached over Tailscale |

## Architecture

```
┌────────────┐       ┌──────────────────────┐       ┌──────────────────────────────┐
│  opencode  │──────▶│  hibernation proxy   │──────▶│  engine on :8090             │
│  (laptop)  │       │  :8091               │       │  RustingStrata (router) or   │
└────────────┘       │  save/restore + warm │       │  Strata                      │
                     │  (Strata only)       │       └──────────────────────────────┘
                     └──────────────────────┘                    ▲
┌────────────┐                                                   │
│ Open WebUI │───────────────────────────────────────────────────┘
└────────────┘
```

## Repository layout

```
.
├── rustingstrata/   serve.sh, router.conf, systemd unit, calibration result
├── strata/          Strata profile and systemd unit (previous engine, kept as a fallback)
├── proxy/           hibernation proxy (Python, stdlib only) and its unit
├── opencode/        opencode config and a model-fallback plugin for opencode 2.x
├── bench/           prefill/decode benchmarks and A/B scripts
└── system/          GPU power limit unit, sysctl
```

## Quick start (RustingStrata)

The model is the same GGUF Strata uses; no new download is needed. No root access is required.

1. **Install the binary** from the
   [releases](https://github.com/RustingStudio/RustingStrata/releases) (`rustingstrata-linux-x86_64`).
2. **Get NVRTC without the CUDA toolkit**: download the `nvidia-cuda-nvrtc` wheel from PyPI, extract
   `libnvrtc.so.13` and `libnvrtc-builtins.so.*`, add a `libnvrtc.so` symlink, and point
   `STRATA_NVRTC` / `LD_LIBRARY_PATH` at it (see [`serve.sh`](rustingstrata/serve.sh)).
3. **Name the shards**: the second part of the GGUF is the 41 GB n-gram table
   (`Qwen4-35B-A3B-ngram-BF16.gguf`). RustingStrata looks for `...-00002-of-00002.gguf`, so create a
   folder with two symlinks using those names.
4. **Calibrate once** (about 10 minutes per model; the result goes to
   `~/.cache/rusting_strata/strata-<gguf name>.json`, and
   [`calibration-qwen4-iq2s.json`](rustingstrata/calibration-qwen4-iq2s.json) is this machine's):
   ```bash
   rustingstrata calibrate --model model/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf --ctx 131072 --kv q4
   ```
5. **Run it** as a user service, started at boot (adjust the paths in `serve.sh` and `router.conf`):
   ```bash
   cp rustingstrata/rustingstrata.service ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now rustingstrata
   loginctl enable-linger "$USER"          # start user services without a login (needs sudo)
   ```
   Strata stays installed as a fallback: `systemctl --user start strata-qwen4` stops RustingStrata
   (the units conflict) and takes port 8090; `systemctl --user start rustingstrata` switches back.

## Tuning notes

### RustingStrata

128k context, q4 KV cache; decode measured on a warm model.

| Configuration | Prose | File rewrite | Long context | Prefill |
|---|---:|---:|---:|---:|
| calibrated (chunk 4096, MTP 1) | 47 | 45 | 44 | ~580 |
| **+ `--chunk 2048`** (current) | **53** | **50** | **50** | ~550 |
| + `--fast-cpu` | 54 | 50 | 49 | ~520 |
| + `--tail-skip 6` (approximate, now on) | 57 | 55 | 56 | ~525 |
| KV cache in VRAM instead of host RAM | 41 | 44 | 38 | ~580 |
| `--spec-type ngram-mod` (turns MTP off) | 36 | 43 | — | ~600 |

- **Decode is bound by expert placement.** Experts that do not fit in VRAM run on the CPU, so
  anything that frees VRAM helps: `STRATA_KV_HOST=all` moves the KV cache to host RAM, and
  `--chunk 2048` halves the prefill buffer (1142 → 611 MB), raising the experts on the GPU from
  1787 to 2378 (+13% decode, −5% prefill).
- **Do not force `--vram-margin`.** Once given, it becomes a hard floor, and long prompts fail with
  "out of memory" (HTTP 500). 128 failed on a 6.9k-token prompt, and so did 320 combined with
  `--spec-type ngram-mod`, which needs extra VRAM.
- `tail-skip = 6` (on, for both models) skips the two lowest-ranked experts of a token when they are
  not in VRAM. It is about +8% faster on the stock model and +12% on the uncensored one, but
  approximate: the output differs slightly from the full model, and the quality cost was not
  measured. Remove the line from `router.conf` to run every expert.
- The uncensored (abliterated) variant (`Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`,
  derived from `OpenUncensored/Qwen4-35B-A3B-Uncensored`) calibrates to `mtp 0` at `--chunk 4096`
  ([`calibration-qwen4-uncensored-iq2s.json`](rustingstrata/calibration-qwen4-uncensored-iq2s.json)).
  That choice is wrong at `--chunk 2048`: the original MTP head still matches the modified weights
  (99% of drafts accepted on rewrites, 67-69% on prose, 86-92% with long context), so `router.conf`
  forces `mtp = 1` for this model. Decode in tok/s, two runs each, `--chunk 2048`:

  | Uncensored | File rewrite | Prose | Long context | Prefill 4k |
  |---|---|---|---|---|
  | `mtp = 1` | 43.7 / **47.0** | 42.1 / **49.4** | 36.9 / **46.8** | 522-558 |
  | `mtp = 0` (calibrated) | 37.2 / 39.9 | 40.2 / 46.3 | 40.7 / 42.0 | 529-581 |
  | **`mtp = 1` + `tail-skip = 6`** (active) | 49.0 / **52.5** | 48.1 / **52.9** | 47.4 / **54.6** | 492-557 |

  `spec-type = ngram-mod` (turns MTP off) was slower: 42.6 / 35.8 / 34.5, with GPU experts down to 1,463.
- `cache-ram = 6144` (up from the 4096 MB default) keeps more conversation checkpoints in host RAM
  for opencode branches and edits. With six parked ~12k-token conversations there was no swap use,
  available RAM stayed above 12 GB, and decode matched `cache-ram = 2048`.
  `prompt-cache = /srv/llm/rustingstrata/prompt-cache/` saves the last conversation and the 4 most
  recent parked ones to disk (~360 MB a model), so they survive an engine restart.
  `slot-save-path = /srv/llm/strata/sessions` enables `/slots` disk persistence, and
  `--allowed-hosts AISERVER_IP,aiserver` in `serve.sh` allows direct Tailscale/LAN access to `:8090`
  without HTTP 403 `bad Host header` errors.

### Strata

The engine used before RustingStrata, now kept as a fallback. What helped:

| Change | Effect |
|---|---|
| `--spec 2` with MTP | ~41 → ~49 tok/s decode compared with `--spec 4` (measured on Windows, engine 0.1.77) |
| `--prompt-cache-every 2048` + `--prompt-cache-spread` | returning to a parked conversation: 70 s → 24 s |
| `--conversation-cache-min-free-mib 768` | the default (2560) prevented parking on a 16 GB machine |
| `STRATA_RAM_KEEP_GIB=4` | available RAM 1.5 → 2.6-3.8 GB at no speed cost |
| `slot_save_path` | conversation save/restore to disk, used by the proxy |

What made no measurable difference: `--spec 3`, `--spec-min-p` 0.2/0.5/0.65, `--mtp-q4 proj`,
`--prefill 4096/auto/1024`, `--kv int8` (slower), `STRATA_PREFILL_MMQ`, `STRATA_SELECT_SIMT`,
`STRATA_PREFILL_CPU_SHARE=0`, `--lookup-chain 4`, `--spec-long-ctx 4096`, `--lookup-max-t 16`,
`STRATA_PF_FUSED*` (SM75, SM75_IQ, IQ2S), and raising the GPU power limit from 125 to 135 W.
`STRATA_EXP_MODE=8` gave +12% decode in a single run and is still unconfirmed.

Never remove `--mtp`/`--spec` or set `--spec 1` on the live service: the engine exits with code 2
and systemd restarts it in a loop.

**Why Strata is slow at prefill here:** during prefill the GPU reports 100% utilization but draws
~65 W (versus ~110 W while decoding) with 4% memory-controller load. The card is underused: the
limit is the tensor-core code path running on hardware without tensor cores, not the hardware itself.

## Hibernation proxy

[`proxy/hibernate_proxy.py`](proxy/hibernate_proxy.py) sits between opencode and the engine on port
8091 and uses only the Python standard library.

- **Hibernate**: saves the live conversation with `POST /slots/0?action=save` after 20 s idle or
  before another conversation replaces it, and restores it only when a request continues it exactly.
  Restoring ~5k tokens takes 0.16 s.
- **Prewarm**: keeps the last opencode prefix (tools + system message) and, when the engine comes up
  fresh, has it read that prefix alone. A real request cancels the prewarm immediately.
- **System prompt injection**: prepends the `system_prompt` set in the opencode model options.

It relies on Strata's `GET /v1/status`. With RustingStrata it only forwards requests: RustingStrata's
own `prompt-cache` (in `router.conf`) now keeps recent conversations on disk across restarts instead.

## opencode setup

- [`opencode/opencode.json`](opencode/opencode.json): the `local` agent runs on the server, reads
  files and logs itself and compacts locally. Web searches go to a `reader` subagent on a free cloud
  model, which has no access to local files. Session titles are disabled.
- [`opencode/model-fallback.js`](opencode/model-fallback.js): a plugin for opencode 2.x that, on a
  429, moves the subagent to the next model in
  [`model-fallback.json`](opencode/model-fallback.json). It never switches the local agent.

Replace `AISERVER_IP` with your server's address (in `opencode/opencode.json` and `rustingstrata/serve.sh`). The provider lists the two Qwen4 models served by
`router.conf`. `strata/strata-qwen4.service` and `rustingstrata.service` mention two other Strata
units (Inkling, uncensored) that are not part of this repo.

## Benchmarks

| Script | What it measures |
|---|---|
| `pfbench.py`, `pfbench_rs.py` | two fresh ~4k-token prompts (prefill) plus a short answer with a correctness check (decode) |
| `bench.py`, `bench_rs.py` | rewriting a short file, free prose, and rewriting a function with ~6-7k tokens of context; temperature 0, two runs each |
| `ab.sh`, `ab_env.sh`, `rs_d.sh`, `ab_unc.sh` | A/B runs that change one option, restart the engine, benchmark, and always restore the known-good configuration. `ab_unc.sh` waits for five idle minutes first and stops if a user request arrives. |

## System

- [`system/gpu-powerlimit.service`](system/gpu-powerlimit.service): sets a 135 W power limit. It
  gave no measurable gain, because the card draws ~110 W anyway.
- [`system/99-llm.conf`](system/99-llm.conf): `vm.swappiness=10`.
- If the machine used to run Windows, its hardware clock may be in local time: enable
  `systemd-timesyncd` (`timedatectl set-ntp true`).

## What would actually help

With 6 GB of VRAM, decode is limited by the experts that do not fit. A GPU with more VRAM *and*
tensor cores is the biggest jump: Strata's release notes report a 16 GB-RAM PC with an RTX 3060
12 GB reading ~1500 tok/s and writing ~76 tok/s.

## Acknowledgements

- [RustingStrata](https://github.com/RustingStudio/RustingStrata), and its
  [PR #134](https://github.com/RustingStudio/RustingStrata/pull/134), the CUDA-core FMA path for GTX 16 cards.
- [Strata](https://github.com/Niko1221/Strata), the engine this setup started on.
- [opencode](https://opencode.ai) and [SearXNG](https://github.com/searxng/searxng).

## License

[MIT](LICENSE). The models, Strata and RustingStrata have their own licenses.
