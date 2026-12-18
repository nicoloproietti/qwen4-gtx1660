#!/usr/bin/env python3
"""Prefill + decode check for Strata env flags. Usage: pfbench.py LABEL"""
import json, random, sys, time, urllib.request

LABEL = sys.argv[1]
import os
URL = os.environ.get("BENCH_URL", "http://127.0.0.1:8090/v1/chat/completions")


def post(prompt, max_tokens):
    body = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": False}).encode()
    t0 = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}),
                                         timeout=900))
    return d, time.time() - t0


def words(seed, n):
    rnd = random.Random(seed)
    vocab = [''.join(rnd.choice('abcdefghilmnoprstuvz') for _ in range(rnd.randint(3, 9))) for _ in range(2000)]
    return ' '.join(rnd.choice(vocab) for _ in range(n))


res = {"cfg": LABEL}
# two fresh ~4k-token prompts (unique per label+run, so no cache hit)
pps = []
for r in range(2):
    d, wall = post("Rispondi con una parola. " + words(f"{LABEL}-{r}-{time.time()}", 1300), 1)
    t = d.get("timings") or {}
    n = t.get("prompt_n") or d["usage"]["prompt_tokens"]
    pps.append((n, t.get("prompt_per_second") or round(n / wall, 1)))
res["prefill"] = pps
# decode + sanity
d, wall = post("Qual e la capitale d'Italia? Poi elenca i numeri da 1 a 40 separati da virgola.", 600)
t = d.get("timings") or {"predicted_n": d["usage"]["completion_tokens"],
                         "predicted_per_second": round(d["usage"]["completion_tokens"] / wall, 1)}
txt = d["choices"][0]["message"].get("content") or ""
res["gen_tps"] = t["predicted_per_second"]
res["gen_n"] = t["predicted_n"]
res["sane"] = ("Roma" in txt) and ("39, 40" in txt or "39,40" in txt)
print(json.dumps(res), flush=True)
