# Qwen4-35B-A3B su una GTX 1660 SUPER (6 GB) + 16 GB di RAM

> 🇬🇧 [English version](README.md)

Appunti, configurazioni e script per far girare **Qwen4-35B-A3B** (MoE, ~3B parametri attivi,
quantizzazione GSQ-RCO IQ2_S) su un PC fisso modesto, usato come server per **opencode** e Open WebUI.
Tutto è misurato su questa macchina: i numeri sono reali e i test sono nella cartella `bench/`.

## Hardware

| | |
|---|---|
| GPU | GTX 1660 SUPER 6 GB (Turing TU116, **senza tensor core**), PCIe 3.0 x16 |
| CPU | Intel i5-10400 (6 core) |
| RAM | 2×8 GB DDR4-3200 |
| OS | Debian 13, server headless, raggiunto via Tailscale |

## Schema

```
opencode (portatile) ──> motore :8090 (RustingStrata con router e salvataggio su disco; Strata di riserva)
Open WebUI ───────────> motore :8090
```

## Risultato principale: il motore conta più di ogni parametro

Le GTX 16xx dichiarano compute capability 7.5 come le RTX 20xx, ma non hanno tensor core.
I motori che usano le istruzioni `mma` dei tensor core su queste schede vanno molto piano nella
**lettura del prompt** (prefill). RustingStrata ha un percorso dedicato (CUDA-core FMA, PR #134)
che si attiva da solo sulle GTX 16.

| Motore | Lettura prompt (4k token) | Scrittura testo | Scrittura riscrittura file | Riscrittura di una funzione con ~6k token di contesto, tempo totale |
|---|---|---|---|---|
| Strata, motore 0.1.83 (profilo in `strata/`) | 89 t/s | 54 t/s | 73 t/s | 81 s |
| RustingStrata 1.8.6 (`--chunk 2048`) | **~550 t/s** | 53 t/s | 50 t/s | **~17 s** |

- Con Strata la GPU risulta "occupata al 100%" in lettura, ma assorbe ~65 W (contro ~110 W in
  scrittura) con la memoria al 4%: la scheda è sottoutilizzata, il limite è il software.
- Per opencode (prompt di sistema da 5-7k token, file, output dei comandi) RustingStrata è
  nettamente meglio. Nelle chat brevi i due sono quasi alla pari.

## Confronto con altre macchine

Altri risultati pubblicati per Qwen4-35B-A3B a ~2 bit su macchine della stessa fascia (≤ 8 GB di
VRAM o 16 GB di memoria unificata). Le fonti usano contesti e impostazioni diversi: i numeri
indicano la posizione relativa, non un confronto esatto.

| Macchina | Quantizzazione | Lettura | Scrittura | Fonte / note |
|---|---|---:|---:|---|
| Mac mini M4, 16 GB, llama.cpp | UD-IQ2_XXS | 335 | ~31 | [tabella di benchmark](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/blob/main/README.en.md) |
| GTX 1660 SUPER, RustingStrata | UD-IQ2_XXS | ~315 | 38-44 (~54 con MTP) | [documentazione RustingStrata](https://github.com/RustingStudio/RustingStrata); 32 GB di RAM, GPU bloccata a 1300 MHz |
| **GTX 1660 SUPER, questa repo** | **GSQ-RCO IQ2_S** | **~550** | **~50** (54-73 con Strata) | **16 GB di RAM** |
| RTX 4060 8 GB, Strata | GSQ-RCO IQ2_S | 510-570 | non chiaro | [llm-bench.io](https://llm-bench.io/models/qwen4-35b-a3b-gsq-rco-iq2-s), contesto 64k |
| RTX 3070 Ti 8 GB, Strata 0.2.29 | GSQ-RCO IQ2_S | ~1500 | 74,9 (MTP) | [articolo DEV](https://dev.to/8gblab/qwen4-35b-a3b-hits-7486-toks-on-8gb-vram-the-gsq-rco-iq2s-recipe-with-the-two-config-files-21i3); 32 GB di RAM, contesto 8k |

È il risultato più veloce trovato per una GTX 1660 SUPER, con metà della RAM dell'altro. Le RTX da
8 GB restano avanti: hanno i tensor core e due gigabyte in più per gli esperti.

## Strata (`strata/`)

Il motore usato prima di RustingStrata, ora tenuto come riserva. Profilo `qwen4-iq2s-mtp.json`,
servizio utente `strata-qwen4.service`.

Cosa ha funzionato:
- `--spec 2` con MTP: ~41 → ~49 t/s rispetto a `--spec 4` (misurato su Windows, motore 0.1.77).
- `--prompt-cache-every 2048` + `--prompt-cache-spread`: ritorno a una conversazione parcheggiata 70 s → 24 s.
- `--conversation-cache-min-free-mib 768` (il default 2560 bloccava il parcheggio con 16 GB di RAM).
- `STRATA_RAM_KEEP_GIB=4`: RAM disponibile 1,5 → 2,6-3,8 GB senza perdita di velocità.
- `slot_save_path`: salvataggio/ripristino delle conversazioni su disco (`/slots`).

Cosa **non** ha cambiato niente (entro il rumore): `--spec 3`, `--spec-min-p` 0.2/0.5/0.65,
`--mtp-q4 proj`, `--prefill 4096/auto/1024`, `--kv int8` (peggio), `STRATA_PREFILL_MMQ`,
`STRATA_SELECT_SIMT`, `STRATA_PREFILL_CPU_SHARE=0`, `--lookup-chain 4`, `--spec-long-ctx 4096`,
`--lookup-max-t 16`, `STRATA_PF_FUSED*` (SM75, SM75_IQ, IQ2S), limite di potenza 125 → 135 W.
Da confermare: `STRATA_EXP_MODE=8` (+12% in scrittura su una sola prova).

Da non fare mai: togliere `--mtp`/`--spec` o mettere `--spec 1` (il motore esce con codice 2 e
il servizio va in loop di riavvii).

## RustingStrata (`rustingstrata/`)

Carica lo stesso GGUF di Strata. Installazione senza sudo:

1. Binario: `rustingstrata-linux-x86_64` dalle release di GitHub (lo script ufficiale `install.sh`
   scarica solo quello).
2. NVRTC: non serve il CUDA toolkit, basta la wheel `nvidia-cuda-nvrtc` da PyPI; estrarre
   `libnvrtc.so.13` e `libnvrtc-builtins.so.*`, creare il link `libnvrtc.so` e passare
   `STRATA_NVRTC` / `LD_LIBRARY_PATH` (vedi `serve.sh`).
3. Il GGUF a due parti: la seconda è la tabella n-gram (`Qwen4-35B-A3B-ngram-BF16.gguf`, 41 GB).
   RustingStrata la cerca come `...-00002-of-00002.gguf`, quindi basta una cartella con due link
   simbolici con quei nomi.
4. `rustingstrata calibrate --model ... --ctx 131072 --kv q4` (circa 10 minuti). Il risultato va in
   `~/.cache/rusting_strata/strata-<nome del gguf>.json`; `calibration-qwen4-iq2s.json` è quello di
   questa macchina.
5. Servizio utente avviato al boot: `rustingstrata.service` (adattare i percorsi in `serve.sh` e
   `router.conf`), poi `systemctl --user enable --now rustingstrata` e `loginctl enable-linger`
   (serve sudo) per farlo partire anche senza login.

Prove fatte (contesto 128k, KV q4, scrittura misurata a modello caldo):

| Configurazione | Testo | Riscrittura file | Contesto lungo | Lettura |
|---|---|---|---|---|
| calibrata (chunk 4096, mtp 1) | 47 | 45 | 44 | ~580 |
| **+ `--chunk 2048`** (scelta attuale) | **53** | **50** | **50** | ~550 |
| + `--fast-cpu` | 54 | 50 | 49 | ~520 |
| + `--tail-skip 6` (approssimato, salta esperti poco importanti; ora attivo) | 57 | 55 | 56 | ~525 |
| KV in VRAM invece che in RAM | 41 | 44 | 38 | ~580 |
| `--spec-type ngram-mod` (spegne MTP) | 36 | 43 | — | ~600 |

- `STRATA_KV_HOST=all` (KV in RAM) lascia più VRAM agli esperti: è il collo di bottiglia della
  scrittura, perché gli esperti che non stanno in VRAM vengono calcolati sulla CPU.
- `--chunk 2048` dimezza il buffer di lettura (1142 → 611 MB) e porta gli esperti in VRAM da 1787
  a 2378: +13% in scrittura, -5% in lettura.
- **Mai** forzare `--vram-margin`: diventa un limite rigido e i prompt lunghi falliscono con
  "out of memory" (HTTP 500). 128 è fallito su un prompt da 6,9k token, e anche 320 insieme a
  `--spec-type ngram-mod`, che occupa VRAM in più.
- `STRATA_ADAPT_EVERY=4 STRATA_ADAPT_SWAPS=16` (in `serve.sh`) fa ricontrollare al motore quali
  esperti tenere in VRAM ogni 4 passi invece che ogni 16. Scrittura media 51,4 t/s contro 50,0 (sei
  richieste per prova, modello uncensored) e 50,8 contro ~47,4 sulla prima richiesta dopo l'avvio.
  Ogni 8 passi con 32 o 64 spostamenti sta a metà (50,3, 51,1).
- **Provato senza guadagno:** le altre variabili del motore (`STRATA_RPW_*`, `STRATA_GEMV_BLOCK`,
  `STRATA_MOE_PREFETCH`, `STRATA_HA_NO_STAGE`…), `--chunk dynamic` (lascia solo 1.372 esperti in GPU:
  40-45 t/s) e quattro modifiche ai kernel CUDA compilate dal sorgente. La migliore toglie l'1,6% del
  tempo per passo: troppo poco per lasciare il binario ufficiale. Chi compila dal sorgente usi
  `RUSTFLAGS="-C target-cpu=x86-64-v3"` come la release: `target-cpu=native` del repo è più lento del 22%
  sull'i5-10400. Il limite resta lo stesso: il 70-80% degli esperti sta in RAM e gira sulla CPU.
- La versione uncensored (abliterated, `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`,
  derivata da `OpenUncensored/Qwen4-35B-A3B-Uncensored`): la calibrazione a `--chunk 4096` sceglie
  `mtp 0` (`calibration-qwen4-uncensored-iq2s.json`). Con `--chunk 2048` è la scelta sbagliata: la testa
  MTP originale va ancora d'accordo con i pesi modificati (99% di bozze accettate nelle riscritture,
  67-69% nel testo, 86-92% con contesto lungo), quindi `router.conf` forza `mtp = 1` per questo modello.
  Scrittura in t/s, due ripetizioni, `--chunk 2048`:

  | Uncensored | Riscrittura file | Testo | Contesto lungo | Lettura 4k |
  |---|---|---|---|---|
  | `mtp = 1` | 43,7 / **47,0** | 42,1 / **49,4** | 36,9 / **46,8** | 522-558 |
  | `mtp = 0` (calibrazione) | 37,2 / 39,9 | 40,2 / 46,3 | 40,7 / 42,0 | 529-581 |
  | **`mtp = 1` + `tail-skip = 6`** (attivo) | 49,0 / **52,5** | 48,1 / **52,9** | 47,4 / **54,6** | 492-557 |

  `spec-type = ngram-mod` (spegne MTP) è più lento: 42,6 / 35,8 / 34,5, e scende a 1.463 esperti in GPU.
  `tail-skip = 6` è attivo per entrambi i modelli: salta i due esperti meno importanti di un token
  quando non sono in VRAM. +12% qui, +8% sul modello normale, ma è approssimato: il testo cambia un
  poco rispetto al modello completo e il costo in qualità non è misurato. Per calcolare tutti gli
  esperti basta togliere la riga da `router.conf`.
- `cache-ram = 6144` (dal default 4096 MB) tiene più checkpoint di conversazione in RAM host. Con sei
  conversazioni da ~12k token parcheggiate lo swap non è stato usato, la RAM disponibile è rimasta sopra
  i 12 GB e la scrittura era uguale a `cache-ram = 2048`.
  `prompt-cache = /srv/llm/rustingstrata/prompt-cache/` salva su disco l'ultima conversazione e le 4
  più recenti parcheggiate (~360 MB per modello), che quindi sopravvivono a un riavvio del motore.
  `slot-save-path = /srv/llm/strata/sessions` abilita il salvataggio `/slots` su disco e
  `--allowed-hosts AISERVER_IP,aiserver` in `serve.sh` evita l'errore HTTP 403 `bad Host header`
  quando si raggiunge `:8090` direttamente via Tailscale/LAN.

Due modelli dallo stesso server: `serve.sh` usa `--router router.conf`. Il campo `model` della
richiesta sceglie `qwen4-35b-a3b` o `qwen4-35b-a3b-uncensored` (ne resta caricato uno alla volta;
il cambio richiede circa 6 s). I flag sopra la prima sezione valgono per tutti i modelli, e ogni
modello usa il proprio file di calibrazione.

RustingStrata è il motore definitivo; Strata resta installato come riserva (i due servizi sono in
conflitto, quindi avviarne uno ferma l'altro):

```
systemctl --user start strata-qwen4     # passa temporaneamente a Strata
systemctl --user start rustingstrata    # torna a RustingStrata
```

## opencode (`opencode/`)

- `opencode.json`: agente `local` sul server, che legge da solo file e log (con RustingStrata la
  lettura è veloce) e fa anche la compattazione. Solo le ricerche web vanno al subagente `reader`
  su un modello cloud gratuito, che non ha accesso ai file locali. Titoli disattivati.
- `model-fallback.js` + `model-fallback.json`: plugin per opencode 2.x che, in caso di errore 429,
  passa al modello successivo della catena (solo per i subagenti, mai per l'agente locale).

Sostituire `AISERVER_IP` con l'indirizzo del server (in `opencode/opencode.json` e `rustingstrata/serve.sh`). Il provider elenca i due Qwen4 serviti da
`router.conf`. `strata/strata-qwen4.service` e `rustingstrata.service` citano altri due servizi
Strata (Inkling, uncensored) che non fanno parte della repo.

## Sistema (`system/`)

- `gpu-powerlimit.service`: limite di potenza della GPU a 135 W (nessun guadagno misurabile, la
  scheda assorbe ~110 W).
- `99-llm.conf`: `vm.swappiness=10`.
- Orologio: il PC veniva da Windows, che salva l'ora locale nell'orologio interno; su Linux serve
  `systemd-timesyncd` attivo (`timedatectl set-ntp true`).

## Benchmark (`bench/`)

- `pfbench.py` / `pfbench_rs.py`: due prompt nuovi da ~4k token (lettura) + una risposta breve con
  controllo di correttezza (scrittura).
- `bench.py` / `bench_rs.py`: riscrittura di un file breve, testo libero, riscrittura di una funzione
  con ~6-7k token di contesto, a temperatura 0, due ripetizioni.
- `ab.sh`, `ab_env.sh`, `rs_d.sh`, `ab_unc.sh`: confronti A/B che modificano il profilo o le opzioni, riavviano
  il motore e rimettono sempre la configurazione buona alla fine. `ab_unc.sh` aspetta prima 5 minuti di inattività.

I benchmark di scrittura usano come testo di prova un file Python di ~550 righe sul server
(`/srv/llm/strata/hibernate_proxy.py`, un vecchio script lasciato lì); va bene qualsiasi file simile.

## Cosa aiuterebbe davvero

Con 6 GB di VRAM la scrittura è limitata dagli esperti che non ci stanno. Una GPU con più VRAM e
con i tensor core (per esempio una RTX 3060 12 GB usata) è il salto più grande: nelle note di
Strata un PC con 16 GB di RAM e una 3060 legge circa 1500 t/s e scrive circa 76 t/s.

## Licenza

[MIT](LICENSE). I modelli, Strata e RustingStrata hanno le proprie licenze.
