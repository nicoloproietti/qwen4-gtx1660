#!/usr/bin/env python3
"""Decode A/B bench for Strata draft options. Usage: bench.py LABEL [RUNS]"""
import json, sys, time, urllib.request

LABEL = sys.argv[1]
RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
import os
DIRECT = os.environ.get("BENCH_BASE", "http://127.0.0.1:8090")
PROXY = DIRECT

src = open("/srv/llm/strata/hibernate_proxy.py").read()
lines = src.splitlines()
short_code = "\n".join(lines[100:210])
extra = open("/home/USER/.local/share/strata/terminal/0.1.83/strata.py").read()[:30000]

TASKS = {
    "copy_short": (DIRECT, "Riscrivi TUTTO il codice seguente, identico, cambiando solo il nome della "
                   "funzione do_save in save_live (anche dove viene chiamata). Rispondi solo con il codice.\n\n"
                   "```python\n" + short_code + "\n```"),
    "prose": (DIRECT, "Spiega in circa 300 parole, in italiano, come funziona il controllo di congestione di TCP."),
    "copy_long": (PROXY, "Contesto: due file Python.\n\n# file A: strata.py (estratto)\n```python\n" + extra +
                  "\n```\n\n# file B: hibernate_proxy.py\n```python\n" + src +
                  "\n```\n\nRiscrivi per intero la funzione idle_saver del file B aggiungendo un log quando "
                  "il salvataggio viene saltato perche il lock e occupato. Rispondi solo con la funzione."),
}


def post(base, prompt):
    body = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": 3000, "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=900))
    return d, time.time() - t0


def status():
    return 0


out = []
for name, (base, prompt) in TASKS.items():
    for r in range(RUNS):
        before = status()
        d, wall = post(base, prompt)
        t = d.get("timings") or {}
        u = d.get("usage") or {}
        t.setdefault("predicted_n", u.get("completion_tokens"))
        if not t.get("predicted_per_second") and u.get("completion_tokens"):
            t["predicted_per_second"] = round(u["completion_tokens"] / wall, 1)
        txt = d["choices"][0]["message"].get("content") or ""
        rec = {"cfg": LABEL, "task": name, "run": r, "wall_s": round(wall, 1),
               "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
               "gen_n": t.get("predicted_n"), "gen_tps": t.get("predicted_per_second"),
               "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
               "out_hash": hash(txt) & 0xffff, "foreign": status() - before - 1}
        out.append(rec)
        print(json.dumps(rec), flush=True)
with open(f"/tmp/bench-{LABEL}.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
