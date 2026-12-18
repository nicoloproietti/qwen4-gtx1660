#!/usr/bin/env python3
"""Hibernation proxy for Strata (one slot, --parallel 1).

opencode -> :8091 (this) -> Strata :8090.

Strata keeps one live conversation (plus a few parked in RAM).  Switching session,
a restart or a new session means re-reading the whole prompt at ~85 t/s.  This proxy
saves the live conversation to disk (POST /slots/0?action=save) when it goes idle or
before another conversation replaces it, and restores the best saved one
(action=restore) before forwarding a request, so Strata reads only the new tail.

Key: per-message cumulative hashes of the request (tools + messages).  Only a saved
entry whose message list is a prefix of the request is restored (the longest one): a
session file holds no checkpoints inside, so a partial match would be read again in
full.  Partial matches are left to Strata's own RAM checkpoints.

Stdlib only.  One request at a time (global lock).
"""
import hashlib
import http.client
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_HOST = os.environ.get("HP_UPSTREAM_HOST", "127.0.0.1")
UPSTREAM_PORT = int(os.environ.get("HP_UPSTREAM_PORT", "8090"))
LISTEN_HOST = os.environ.get("HP_LISTEN_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("HP_LISTEN_PORT", "8091"))
SESSION_DIR = os.environ.get("HP_SESSION_DIR", "/srv/llm/strata/sessions")
CAP_BYTES = int(float(os.environ.get("HP_CAP_GB", "30")) * 1e9)
IDLE_SAVE_S = float(os.environ.get("HP_IDLE_SAVE_S", "20"))
MIN_SAVE_TOKENS = int(os.environ.get("HP_MIN_SAVE_TOKENS", "1024"))
BASES_PER_PREFIX = int(os.environ.get("HP_BASES_PER_PREFIX", "2"))
PREFIX = "hp-"
INDEX = os.path.join(SESSION_DIR, "hp-index.json")
UPSTREAM_TIMEOUT = 3600

LOCK = threading.Lock()          # one request / save / restore at a time
state_lock = threading.Lock()    # protects INDEX_DATA and LIVE


def log(*a):
    print("[hp]", *a, flush=True)


# ---------------------------------------------------------------- hashing
def canon(x) -> bytes:
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def prefix_hashes(req: dict) -> list[str]:
    """h[0] = tools (+ fields that change the rendered prompt); h[i] = h[i-1] + message i-1."""
    head = {k: req.get(k) for k in ("tools", "tool_choice", "chat_template_kwargs", "reasoning_effort",
                                    "parallel_tool_calls") if k in req}
    h = hashlib.sha256(b"head" + canon(head)).hexdigest()
    out = [h]
    for m in req.get("messages") or []:
        h = hashlib.sha256(h.encode() + canon(m)).hexdigest()
        out.append(h)
    return out


def common(a: list[str], b: list[str]) -> int:
    """Number of shared leading messages (0 = only the tools head matches, -1 = nothing)."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n - 1


# ---------------------------------------------------------------- index
def load_index() -> dict:
    try:
        with open(INDEX) as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {"entries": {}}
    ents = d.setdefault("entries", {})
    for name in list(ents):
        if not os.path.exists(os.path.join(SESSION_DIR, name)):
            del ents[name]
    known = set(ents)
    for name in os.listdir(SESSION_DIR):   # our own files the index lost
        if name.startswith(PREFIX) and name.endswith(".bin") and name not in known:
            try:
                os.remove(os.path.join(SESSION_DIR, name))
                log("removed orphan", name)
            except OSError:
                pass
    return d


def save_index():
    tmp = INDEX + ".tmp"
    with open(tmp, "w") as f:
        json.dump(INDEX_DATA, f)
    os.replace(tmp, INDEX)


INDEX_DATA = {"entries": {}}
# what Strata holds, as far as we know: {"hashes", "saved", "started", "requests", "first_turn", "done_at"}
LIVE = None


# ---------------------------------------------------------------- upstream helpers
def up_json(method, path, body=None, timeout=600):
    c = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=timeout)
    try:
        hdr = {}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            hdr["Content-Type"] = "application/json"
        c.request(method, path, body=data, headers=hdr)
        r = c.getresponse()
        raw = r.read()
        try:
            return r.status, json.loads(raw or b"null")
        except ValueError:
            return r.status, {"raw": raw[:300].decode("utf-8", "replace")}
    finally:
        c.close()


def strata_mark():
    """(started, requests, in_flight, model) or None when Strata does not answer."""
    try:
        st, d = up_json("GET", "/v1/status", timeout=15)
        if st != 200 or not isinstance(d, dict):
            return None
        a = d.get("activity") or {}
        return d.get("started"), a.get("requests"), a.get("in_flight", 0), d.get("model") or "qwen4-35b-a3b"
    except OSError:
        return None


def live_still_valid() -> bool:
    """Strata still holds LIVE: same process start, no request from anyone else since."""
    if LIVE is None:
        return False
    m = strata_mark()
    if m is None:
        return False
    started, reqs, in_flight, model = m
    return started == LIVE["started"] and reqs == LIVE["requests"] and model == LIVE.get("model") and not in_flight


# ---------------------------------------------------------------- save / restore
def do_save(base: bool) -> bool:
    """Save what Strata holds as LIVE.  Caller holds LOCK."""
    global LIVE
    if LIVE is None or LIVE["saved"]:
        return False
    if not live_still_valid():
        log("save skipped: Strata no longer holds our conversation")
        LIVE = None
        return False
    hashes = LIVE["hashes"]
    name = f"{PREFIX}{hashes[0][:10]}-{hashes[-1][:16]}.bin"
    t0 = time.time()
    st, d = up_json("POST", "/slots/0?action=save", {"filename": name})
    if st == 501:
        log(f"save unsupported on {LIVE.get('model')} (501); skipping disk save")
        LIVE["saved"] = True
        return False
    if st != 200:
        log(f"save refused ({st}): {json.dumps(d)[:300]}")
        return False
    after = strata_mark()
    if after is None or after[0] != LIVE["started"] or after[1] != LIVE["requests"]:
        log("save discarded: another request reached Strata meanwhile")
        _rm(name)
        LIVE = None
        return False
    tokens, nbytes = d.get("n_saved", 0), d.get("n_written", 0)
    if tokens < MIN_SAVE_TOKENS:
        _rm(name)
        LIVE["saved"] = True
        return False
    with state_lock:
        ents = INDEX_DATA["entries"]
        ents[name] = {"hashes": hashes, "tokens": tokens, "bytes": nbytes, "base": base,
                      "model": LIVE.get("model", "qwen4-35b-a3b"),
                      "created": time.time(), "used": time.time()}
        LIVE["saved"] = True
        prune(name)
        save_index()
    log(f"saved {name}: {tokens} tokens, {nbytes/1e6:.0f} MB, {len(hashes)-1} msgs, "
        f"{'base, ' if base else ''}{time.time()-t0:.2f} s")
    return True


def _rm(name):
    try:
        os.remove(os.path.join(SESSION_DIR, name))
    except OSError:
        pass


def prune(newest: str):
    """Drop entries the newest one makes useless, cap bases per prefix, then LRU to CAP_BYTES.  state_lock held."""
    ents = INDEX_DATA["entries"]
    new = ents[newest]
    new_model = new.get("model", "qwen4-35b-a3b")
    for name, e in list(ents.items()):
        if name == newest or e.get("base") or e.get("model", "qwen4-35b-a3b") != new_model:
            continue
        h = e["hashes"]
        # a non-base entry whose messages are a prefix of the newest entry's: the newest holds all of it
        if len(h) <= len(new["hashes"]) and new["hashes"][:len(h)] == h:
            del ents[name]
            _rm(name)
            log("pruned (subsumed)", name)
    bases = {}
    for name, e in ents.items():
        if e.get("base"):
            key = tuple(e["hashes"][:2])     # tools head + system message
            bases.setdefault(key, []).append((e["created"], name))
    for lst in bases.values():
        for _, name in sorted(lst, reverse=True)[BASES_PER_PREFIX:]:
            del ents[name]
            _rm(name)
            log("pruned (old base)", name)
    total = sum(e["bytes"] for e in ents.values())
    for name, e in sorted(ents.items(), key=lambda kv: kv[1]["used"]):
        if total <= CAP_BYTES:
            break
        if name == newest:
            continue
        total -= e["bytes"]
        del ents[name]
        _rm(name)
        log("pruned (disk cap)", name)


def best_entry(hashes, model: str):
    """(name, shared messages) of the longest saved entry for  that this request continues exactly.
    A session file holds only the final state (no checkpoints inside, the model is hybrid/recurrent): restoring
    one the request diverges from makes Strata read the whole prompt again (measured: reused 0 of 4636)."""
    best, best_cp = None, 0
    with state_lock:
        for name, e in INDEX_DATA["entries"].items():
            if e.get("model", "qwen4-35b-a3b") != model:
                continue
            h = e["hashes"]
            if len(h) < 3 or len(h) > len(hashes) or hashes[:len(h)] != h:
                continue
            if len(h) - 1 > best_cp:
                best, best_cp = name, len(h) - 1
    return best, best_cp


def prepare(hashes):
    """Before forwarding: make Strata hold the best possible prefix.  Caller holds LOCK."""
    global LIVE
    mark = strata_mark()
    cur_model = mark[3] if mark is not None else "qwen4-35b-a3b"
    if LIVE is not None and live_still_valid():
        live_cp = common(hashes, LIVE["hashes"])
        if live_cp == len(LIVE["hashes"]) - 1:
            return "live"                                    # pure continuation of what Strata holds
    else:
        if LIVE is not None:
            log("Strata restarted or was used directly: live conversation unknown")
        LIVE = None
        live_cp = -1
    name, cp = best_entry(hashes, cur_model)
    if name is None or cp <= live_cp:
        if LIVE is not None and not LIVE["saved"] and live_cp < len(LIVE["hashes"]) - 1:
            do_save(base=False)                              # hibernate the one we are leaving
        return "forward" if name is None else "live-prefix"
    if LIVE is not None and not LIVE["saved"]:
        do_save(base=False)                                  # hibernate before it is replaced
    t0 = time.time()
    st, d = up_json("POST", "/slots/0?action=restore", {"filename": name})
    if st != 200:
        log(f"restore of {name} refused ({st}): {json.dumps(d)[:300]}; forwarding as is")
        LIVE = None
        return "restore-refused"
    with state_lock:
        e = INDEX_DATA["entries"].get(name)
        if e:
            e["used"] = time.time()
            save_index()
    log(f"restored {name}: {d.get('n_restored')} tokens, {cp}/{len(hashes)-1} msgs shared, "
        f"{time.time()-t0:.2f} s")
    return "restored"


# ---------------------------------------------------------------- idle saver
def idle_saver():
    while True:
        time.sleep(2)
        lv = LIVE
        if lv is None or lv["saved"] or time.monotonic() - lv["done_at"] < IDLE_SAVE_S:
            continue
        if not LOCK.acquire(blocking=False):
            continue
        try:
            if LIVE is lv and not lv["saved"]:
                do_save(base=False)
        except Exception as e:  # noqa: BLE001
            log("idle save failed:", repr(e))
        finally:
            LOCK.release()


# ---------------------------------------------------------------- prewarm after a Strata restart
# After a restart Strata's RAM checkpoints are empty, so the first new opencode session reads its whole
# system prompt + tools (~7k tokens, ~90 s on the GTX 1660).  We keep the last opencode prefix
# (tools + system message) on disk and, when Strata comes up fresh (0 requests served), have it read
# that prefix alone.  A new session then resumes from Strata's last 2048-token checkpoint.
# A real request cancels the prewarm at once (closing the connection cancels Strata's request).
PREWARM_FILE = os.path.join(SESSION_DIR, "hp-prewarm.json")
PREWARM_POLL_S = float(os.environ.get("HP_PREWARM_POLL_S", "10"))
PREWARM_ON = os.environ.get("HP_PREWARM", "1") != "0"
PREWARM_CANCEL = threading.Event()
PREWARM_HASH = None


def remember_prefix(req: dict, hashes: list[str]) -> None:
    """Keep the prefix of an opencode-like request (tools + a system message) for the next prewarm."""
    global PREWARM_HASH
    msgs = req.get("messages") or []
    if not req.get("tools") or not msgs or not isinstance(msgs[0], dict) or msgs[0].get("role") != "system":
        return
    if len(hashes) < 2 or hashes[1] == PREWARM_HASH:
        return
    keep = {k: req[k] for k in ("model", "tools", "tool_choice", "chat_template_kwargs", "reasoning_effort",
                                "parallel_tool_calls") if k in req}
    keep["messages"] = [msgs[0]]
    try:
        tmp = PREWARM_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(keep, f, ensure_ascii=False)
        os.replace(tmp, PREWARM_FILE)
        PREWARM_HASH = hashes[1]
    except OSError as e:
        log("prewarm: cannot store prefix:", repr(e))


def do_prewarm() -> None:
    """Caller holds LOCK.  Returns early when a real request sets PREWARM_CANCEL."""
    global LIVE
    try:
        with open(PREWARM_FILE) as f:
            req = json.load(f)
    except (OSError, ValueError):
        return
    req["messages"] = req["messages"][:1] + [{"role": "user", "content": "ok"}]
    req.update({"max_tokens": 1, "stream": False})
    body = json.dumps(req, ensure_ascii=False).encode()
    conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=UPSTREAM_TIMEOUT)
    result = {}

    def run():
        try:
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            result["status"] = r.status
        except OSError as e:
            result["error"] = repr(e)

    t0 = time.time()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    while th.is_alive():
        if PREWARM_CANCEL.wait(0.5):
            try:
                if conn.sock is not None:
                    conn.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            th.join(10)
            conn.close()
            LIVE = None
            log(f"prewarm cancelled after {time.time()-t0:.1f} s: a real request arrived")
            return
    conn.close()
    LIVE = None
    lt = {}
    try:
        _, d = up_json("GET", "/v1/status", timeout=15)
        lt = (d or {}).get("last_timings") or {}
    except OSError:
        pass
    log(f"prewarm done: {result}; read {lt.get('prompt_n')} tokens (reused {lt.get('cache_n')}) "
        f"in {time.time()-t0:.1f} s")


def prewarmer():
    seen = None
    while True:
        time.sleep(PREWARM_POLL_S)
        m = strata_mark()
        if m is None:
            continue
        started, reqs, in_flight, _ = m
        if started == seen:
            continue
        if reqs or in_flight:          # someone already uses this Strata: nothing to do for this start
            seen = started
            continue
        if not os.path.exists(PREWARM_FILE) or not LOCK.acquire(blocking=False):
            continue
        try:
            if PREWARM_CANCEL.is_set():    # a real request is waiting for the lock: let it go first
                continue
            seen = started
            do_prewarm()
        except Exception as e:  # noqa: BLE001
            log("prewarm failed:", repr(e))
        finally:
            LOCK.release()


# ---------------------------------------------------------------- model-level system prompt
def apply_system_prompt(req: dict, text) -> None:
    """Put the client's `system_prompt` (opencode: the model's options) before everything else in the system message."""
    if not isinstance(text, str) or not text.strip():
        return
    text = text.strip()
    msgs = req.get("messages")
    if not isinstance(msgs, list):
        return
    if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
        c = msgs[0].get("content")
        if isinstance(c, str):
            msgs[0] = {**msgs[0], "content": text + "\n\n" + c}
        elif isinstance(c, list):
            msgs[0] = {**msgs[0], "content": [{"type": "text", "text": text + "\n\n"}] + c}
        else:
            msgs[0] = {**msgs[0], "content": text}
    else:
        msgs.insert(0, {"role": "system", "content": text})


# ---------------------------------------------------------------- HTTP
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "content-length", "host"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"     # body ends at close: no chunked re-encoding of the stream
    server_version = "hibernate-proxy"

    def log_message(self, fmt, *args):
        pass

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        self._relay("GET", self._body())

    def do_DELETE(self):
        self._relay("DELETE", self._body())

    def do_POST(self):
        body = self._body()
        path = self.path.split("?")[0]
        if path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            return self._relay("POST", body)
        try:
            req = json.loads(body)
            if "system_prompt" in req:       # opencode.json: provider model options.system_prompt
                apply_system_prompt(req, req.pop("system_prompt"))
                body = json.dumps(req, ensure_ascii=False).encode()
            hashes = prefix_hashes(req)
        except (ValueError, TypeError, AttributeError):
            return self._relay("POST", body)
        self._chat(body, req, hashes)

    def _chat(self, body, req, hashes):
        global LIVE
        PREWARM_CANCEL.set()           # a running prewarm gives way to this request
        with LOCK:
            PREWARM_CANCEL.clear()
            t0 = time.time()
            try:
                how = prepare(hashes)
            except Exception as e:  # noqa: BLE001
                log("prepare failed:", repr(e))
                LIVE, how = None, "error"
            ok, info = self._relay("POST", body)
            try:                       # the answer is complete: let the client go before saving
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            mark = strata_mark()
            if ok and mark is not None:
                LIVE = {"hashes": hashes, "saved": False, "started": mark[0], "requests": mark[1],
                        "model": mark[3], "done_at": time.monotonic()}
                remember_prefix(req, hashes)
            else:
                LIVE = None
            lt = {}
            try:
                st, d = up_json("GET", "/v1/status", timeout=15)
                lt = (d or {}).get("last_timings") or {}
            except OSError:
                pass
            log(f"chat {len(hashes)-1} msgs: {how}; {info}; {time.time()-t0:.1f} s; "
                f"reused {lt.get('cache_n')} read {lt.get('prompt_n')} in {(lt.get('prompt_ms') or 0)/1000:.1f} s, "
                f"gen {lt.get('predicted_n')} in {(lt.get('predicted_ms') or 0)/1000:.1f} s")

    def _relay(self, method, body):
        """Forward to Strata and stream the answer back.  -> (completed, info)"""
        up = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=UPSTREAM_TIMEOUT)
        hdr = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() != "origin"}
        hdr["Content-Length"] = str(len(body))
        try:
            up.request(method, self.path, body=body, headers=hdr)
            r = up.getresponse()
        except OSError as e:
            up.close()
            try:
                self.send_error(502, f"Strata unreachable: {e}")
            except OSError:
                pass
            return False, f"upstream error {e!r}"
        try:
            self.send_response(r.status, r.reason)
            for k, v in r.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
            return r.status == 200, f"HTTP {r.status}"
        except (BrokenPipeError, ConnectionResetError):
            return False, "client went away (cancelled)"
        finally:
            up.close()     # closing also cancels Strata's request when the client left


def main():
    global INDEX_DATA
    os.makedirs(SESSION_DIR, exist_ok=True)
    INDEX_DATA = load_index()
    n = len(INDEX_DATA["entries"])
    size = sum(e["bytes"] for e in INDEX_DATA["entries"].values())
    log(f"listening on {LISTEN_HOST}:{LISTEN_PORT} -> {UPSTREAM_HOST}:{UPSTREAM_PORT}; "
        f"{n} saved conversations, {size/1e9:.1f} GB (cap {CAP_BYTES/1e9:.0f} GB)")
    threading.Thread(target=idle_saver, daemon=True).start()
    if PREWARM_ON:
        threading.Thread(target=prewarmer, daemon=True).start()
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), Handler)
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
