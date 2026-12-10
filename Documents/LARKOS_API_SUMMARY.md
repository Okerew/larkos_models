# `larkos_api.py` infrastructure

FastAPI wrapper around `modules/memory_service.get_service()`. Design
constraints (from module docstring):

- **Single worker only** - the C backend is a ctypes `.so` singleton and
  all calls serialise behind one lock (`svc.lock`), so extra workers would
  duplicate the model stack and fight over state files.
- **Sync handlers on purpose** - FastAPI runs them in its threadpool; the
  service lock does serialisation.
- **Lifespan startup** builds the full model stack (`get_service()`) and
  loads external tools, so callers don't eat load latency and a missing
  checkpoint crashes early.
- **Optional auth** - `X-LARKOS-API-KEY` middleware, active only when
  `LARKOS_API_KEY` is set.

## Tools exposed

Native OpenAI function schemas in `_NATIVE_TOOLS` (served via `GET /tools`
and `GET /tools/native`):

| Tool | Endpoint | Purpose |
|---|---|---|
| `larkos_memorize` | `POST /memorize` | store a fact/experience |
| `larkos_recall` | `POST /recall` | semantic (`embedding`) or `state` search, tier filter, `top_k` |
| `larkos_check_consistency` | `POST /check_consistency` | claim vs memory verdict |
| `larkos_infer` | `POST /infer` | forward pass, readout + fused-vector stats |
| `larkos_train` | `POST /train` | incremental training, keeps memories, backup |
| `larkos_memory_status` | `GET /memory/status` | tier counts, journal size, top entries |
| `larkos_memory_locate` | `POST /memory/hygiene/locate` | list slots by timestamp |
| `larkos_memory_reencode` | `POST /memory/hygiene/reencode` | rewrite slot vector, zero importance |
| `larkos_memory_remove` | `POST /memory/hygiene/remove` | delete all slots by timestamp |
| `larkos_wm_workspace` | `POST /wm/workspace` | allocated working memory (below) |
| `larkos_vision` | `POST /vision` | Level-0 vision organ: capture/search/forget/reindex/status |
| `larkos_organ` | `POST /organ` | subsystem organ read/act (below) |

`_USAGE` is the bundled instruction text (effectively the system/usage
prompt) telling any LLM how to map tools to endpoints, when to
memorize/recall/check, how to use WM, and to batch calls. External tools
can be registered at runtime via `POST /tools/register` /
`/tools/unregister` (persisted to `data/external_tools.json`, TTL via
`LARKOS_TOOLS_TTL`); names starting `larkos_` are reserved.

## Working memory interface

`WMRequest` -> `wm_workspace(op, **params)`. One opcode-dispatched tool
over C-side allocated working memory - a server-side scratchpad for exact
cross-turn state. Ops:

- `allocate` (kind `session`/`global`/`task`, optional query seed) ->
  `workspace_id`; capped at session + global + 2 task workspaces
- `retrieve` (workspace-local importance-weighted search)
- `write` (label + text/vector + importance)
- `transform` (lerp a slot toward a target, `alpha`)
- `link` (sparse relation `a`->`b`, type/weight)
- `simulate` (imagination system, writes `sim_N` slots)
- `validate` (self-reflection, flags confabulated slots)
- `commit` (persist importance >= 0.5 to long-term + journal; mode
  default/creative/maintenance)
- `discard`, `replay` (step-tagged history), `status`
- Deliberately **no read op** - use retrieve/replay instead of context
  dumping.

`GET /wm/status` reports the pool overview.

## Organ

`OrganRequest` -> `POST /organ` -> `svc.organ.dispatch(params)` under the
lock. Opcode surface over C subsystem organs.

- `sense` (infer + fused vector + emotional/affective state)
- `error` (prediction delta + `error_awareness`)
- `feel` (read affect; `action=trigger` is the **only owned organ write**,
  journaled write-ahead)
- `drive` (novelty/curiosity/achievement)
- `goals` (list/add)
- `identity` (state + reflection; `action=verify`)
- `meta` (metacognition, dynamic params, stability)
- `consolidation` (tier dynamics + journal tail, read-only)
- `journal` (organ ledger)

Every op lands in the memory journal before acting; `train`, `reencode`,
`memory_remove` are intentionally excluded.

## Self prompt (separate daemon, not in `larkos_api.py`)

`selfprompt_daemon.py` is a separate background process next to the
API/frontend. Each cycle it pops the highest-priority oldest follow-up
from `data/self_prompts.jsonl` and POSTs it to the frontend as an
autonomous session (`larkos_autonomous: true`). Rails:

- kill switch file `data/selfprompt_paused` checked every 5 s tick
- daily quota (`LARKOS_SELF_PROMPT_MAX_PER_DAY`, default 6)
- 24 h echo guard on prompt hashes + exponential backoff on failures
- optional quiet hours
- weekly audit prompt that recalls journal, runs `check_consistency`,
  memorizes drift, and reads `organ` meta/identity/feel - report-only.

It depends on `modules/selfprompt.py` (policy + queue/ledger helpers).
