// model-fallback for opencode 2.x (Promise plugin API, @opencode/plugin 2.6).
//
// When a model in the chain fails with a rate-limit / quota / overload error, the request is retried on the next
// model of the chain.  Models that are not in the chain (the local Qwen agent) are never switched.
//
//  - same provider (the free opencode models): the hook "experimental.model.resolve" serves the request with the
//    next model; the session keeps its own selection.
//  - another provider (the last step, aiserver/qwen): only in sub-sessions (the reader subagent), through
//    session.switchModel.  Never in a top-level session, so the local agent is never moved.
//  - a model that just failed is skipped for COOLDOWN_MS in every session.
//
// Chain: ~/.config/opencode/model-fallback.json  {"chain": ["provider/model", ...], "cooldown_minutes": 5}
// (or the file named by OPENCODE_FALLBACK_CONFIG).  Log: ~/.config/opencode/opencode-model-fallback.log
import { readFileSync, appendFileSync, statSync } from "node:fs"
import { homedir } from "node:os"
import { join } from "node:path"

const DIR = join(homedir(), ".config", "opencode")
const CONFIG = process.env.OPENCODE_FALLBACK_CONFIG || join(DIR, "model-fallback.json")
const LOG = join(DIR, "opencode-model-fallback.log")
const RETRIABLE = /rate.?limit|too many requests|quota|overloaded|capacity|temporarily unavailable|try again later|insufficient.*(credit|balance)/i
const MAX_ATTEMPTS = 8

function log(msg, data) {
  try {
    appendFileSync(LOG, `[${new Date().toISOString()}] [model-fallback-v2] ${msg}${data ? " " + JSON.stringify(data) : ""}\n`)
  } catch {}
}

let cached = { mtime: -1, value: { chain: [], cooldownMs: 300_000 } }
function loadConfig() {
  let mtime = 0
  try { mtime = statSync(CONFIG).mtimeMs } catch {}
  if (mtime === cached.mtime) return cached.value
  cached = { mtime, value: readConfig() }
  log("chain loaded", { file: CONFIG, chain: cached.value.chain.map(key) })
  return cached.value
}

function readConfig() {
  try {
    const c = JSON.parse(readFileSync(CONFIG, "utf8"))
    const chain = (c.chain || []).filter((s) => typeof s === "string" && s.includes("/")).map((s) => {
      const i = s.indexOf("/")
      return { providerID: s.slice(0, i), id: s.slice(i + 1) }
    })
    return { chain, cooldownMs: (c.cooldown_minutes ?? 5) * 60_000 }
  } catch (e) {
    log("no chain configured", { file: CONFIG, error: String(e) })
    return { chain: [], cooldownMs: 300_000 }
  }
}

const key = (m) => `${m.providerID}/${m.id}`

function retriable(err) {
  if (!err) return false
  if ([429, 503, 529].includes(err.status)) return true
  if (typeof err.status === "number" && err.status >= 500 && RETRIABLE.test(err.message || "")) return true
  return RETRIABLE.test(`${err.type || ""} ${err.message || ""}`)
}

export default {
  id: "local.model-fallback",
  async setup(ctx) {
    const cfg = () => loadConfig()
    const index = (m) => cfg().chain.findIndex((c) => key(c) === key(m))
    const cooldown = new Map()   // "provider/model" -> until (ms)
    const target = new Map()     // sessionID -> chain index this session must use (at least)
    const kinds = new Map()      // sessionID -> kind of its last request
    const parents = new Map()    // sessionID -> parentID | null
    const cooling = (i) => (cooldown.get(key(cfg().chain[i])) || 0) > Date.now()

    async function isSubSession(sessionID) {
      if (!parents.has(sessionID)) {
        try {
          const s = await ctx.session.get({ sessionID })
          parents.set(sessionID, s?.parentID ?? null)
        } catch (e) {
          log("session.get failed", { sessionID, error: String(e) })
          return false
        }
      }
      return parents.get(sessionID) != null
    }

    // first index >= from whose model is not cooling down and is reachable for this request
    function nextUsable(from, providerID) {
      const chain = cfg().chain
      for (let i = from; i < chain.length; i++) {
        if (cooling(i)) continue
        if (providerID && chain[i].providerID !== providerID) return -1
        return i
      }
      return -1
    }

    await ctx.session.hook("experimental.model.resolve", (input) => {
      kinds.set(input.sessionID, input.kind)
      const cur = index(input.model)
      if (cur < 0) return                                  // not a chain model (the local agent): never touched
      const want = Math.max(cur, target.get(input.sessionID) ?? cur)
      const i = nextUsable(want, input.model.providerID)   // the resolve hook stays within the provider
      if (i > cur) {
        const chain = cfg().chain
        log("serving request with fallback", { sessionID: input.sessionID, kind: input.kind, from: key(input.model), to: key(chain[i]) })
        input.model = { ...input.model, id: chain[i].id, providerID: chain[i].providerID }
      }
    })

    await ctx.session.hook("retry", async (input) => {
      const cur = index(input.model)
      if (cur < 0 || !retriable(input.error) || input.attempt > MAX_ATTEMPTS) return
      const { chain, cooldownMs } = cfg()
      cooldown.set(key(input.model), Date.now() + cooldownMs)
      const next = nextUsable(cur + 1)
      if (next < 0) {
        log("chain exhausted", { sessionID: input.sessionID, model: key(input.model), error: input.error?.message })
        return
      }
      const to = chain[next]
      if (to.providerID !== input.model.providerID) {
        // another provider: only a sub-session (reader) may switch its own model; never a compaction
        if (kinds.get(input.sessionID) !== "primary" || !(await isSubSession(input.sessionID))) {
          log("not switching provider here", { sessionID: input.sessionID, kind: kinds.get(input.sessionID), to: key(to) })
          return
        }
        try {
          await ctx.session.switchModel({ sessionID: input.sessionID, model: { id: to.id, providerID: to.providerID } })
        } catch (e) {
          log("switchModel failed", { sessionID: input.sessionID, to: key(to), error: String(e) })
          return
        }
      }
      target.set(input.sessionID, next)
      input.decision = { retry: true, delay: 1000 }
      log("fallback", { sessionID: input.sessionID, attempt: input.attempt, status: input.error?.status,
        error: (input.error?.message || "").slice(0, 160), from: key(input.model), to: key(to) })
    })

    log("plugin ready", { chain: cfg().chain.map(key) })
  },
}
