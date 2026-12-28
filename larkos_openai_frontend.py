"""OpenAI-compatible chat frontend for Larkos memory.

Speaks the classic OpenAI protocol (/v1/chat/completions,
/v1/models) so any OpenAI client, SDK or agent framework can point
at it. The model actually answering is a NORMAL upstream LLM
(OpenAI, or anything OpenAI-compatible: ollama, vllm, openrouter,
...) reached through the openai client - Larkos is NOT the model,
it is the upstream model's memory backend, exposed as function
tools. The frontend injects the tool schemas plus recalled
memories into the conversation, runs the tool-call loop against
the real Larkos service and hands back a standard chat completion.

Tool routing:
- larkos_* tools execute inside the larkos_api process over HTTP.
- Everything else advertised by GET /tools (the external registry,
  filled by an Open WebUI bridge via /tools/register) is executed
  by the CLIENT: when the model calls one, the frontend returns
  the completion verbatim with finish_reason "tool_calls" (plus an
  X-Larkos-Pending-Tools header), exactly like the OpenAI API does
  with streaming tool calls. The client executes and re-POSTs the
  conversation with role:"tool" messages; those are forwarded to
  the upstream untouched.

This process holds NO model of its own: every Larkos tool call
and the per-turn memory injection go over HTTP to the larkos_api
server (LARKOS_API_BASE, default http://127.0.0.1:8420). The old
in-process get_service() here silently built a SECOND full Larkos
stack - model, heads, 2.3 GB C-side memory - next to the one the
api process already owns, which is what kept exploding memory.

Run from the project root, next to larkos_api.py:
    uvicorn larkos_openai_frontend:app \
        --host 127.0.0.1 --port 8421 --workers 1

Environment:
    OPENAI_API_KEY          required, upstream provider key
    OPENAI_BASE_URL         default https://api.openai.com/v1,
                            point it at ollama/vllm/openrouter/...
    LARKOS_FRONTEND_MODEL    upstream model name,
                            default "gpt-4o-mini"
    LARKOS_API_BASE         larkos_api url,
                            default http://127.0.0.1:8420
    LARKOS_MAX_TOOL_ROUNDS   starting tool-round budget per
                             request, default 8; the model can
                             top it up itself via the native
                             larkos_extend_budget tool
    LARKOS_HARD_ROUND_CEILING absolute per-request round cap,
                             runaway backstop, default 64
    LARKOS_NUDGE_ROUNDS_LEFT rounds left when the loop injects
                             the finalize nudge, default 2
    LARKOS_RECALL_TOP_K      memories injected per turn, default 5
    LARKOS_TOOLS_CACHE_TTL   seconds the /tools registry cache
                             lives, default 30
    LARKOS_SELF_PROMPT       1 enables self-prompting (default 0,
                             opt-in): the model may hand follow-up
                             prompts to itself, a deterministic
                             controller decides run/queue/refuse
    LARKOS_SELF_PROMPT_MAX_CHAIN continuations per human request,
                             default 2; 0 = queue-only rollout
    LARKOS_SELF_PROMPT_DEADLINE_MIN wall-clock minutes per
                             request, default 10
    LARKOS_SELF_PROMPT_TOKEN_CAP total tokens per request,
                             default 40000
    LARKOS_SELF_PROMPT_MIN_PRIORITY lowest priority value that
                             still runs inline (0=core, 1=useful,
                             2=curiosity), default 1
    LARKOS_QUEUE_PATH        deferred follow-ups file, default
                             data/self_prompts.jsonl
    LARKOS_SELF_PROMPT_LEDGER_PATH verdict audit trail, default
                             data/selfprompt_ledger.jsonl
    LARKOS_SELF_PROMPT_KILL_SWITCH pause file, default
                             data/selfprompt_paused
    LARKOS_SELF_PROMPT_AUTONOMOUS_MAX_CHAIN continuations per
                             daemon-started session, default 1
    LARKOS_SELF_PROMPT_AUTONOMOUS_TOKEN_CAP token cap for
                             daemon-started sessions, default
                             10000
    LARKOS_REQUEST_TIMEOUT_S total frontend request budget,
                             default 600
    LARKOS_UPSTREAM_TIMEOUT_S timeout per upstream HTTP attempt,
                             default 120
    LARKOS_UPSTREAM_MAX_RETRIES upstream SDK retries, default 0

Self-prompting: with LARKOS_SELF_PROMPT=1 the model gets one more
loop-local tool, larkos_self_prompt. A "continue" verdict asks the
controller to inject the model's own follow-up prompt as a new
user message in the same request; the controller - never the
model - checks chain depth, wall-clock deadline, token spend,
priority and echo-dedup, and may run it, queue it for
selfprompt_daemon.py, or refuse it. Queued and refused verdicts
still checkpoint: every verdict's conclusion is memorized, and a
body flag "larkos_autonomous": true (set by the daemon) marks a
session the model started for itself, which gets a tighter policy
and an autonomy preamble. See Documents/self_prompt_mechanism.md.

Example with the plain OpenAI SDK:
    from openai import OpenAI
    c = OpenAI(base_url="http://127.0.0.1:8421/v1", api_key="x")
    r = c.chat.completions.create(
        model="larkos",
        messages=[{"role": "user", "content": "hi, remember this: ..."}],
    )
"""

import asyncio
import json
import logging
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

# .env next to the project root, optional - plain environment
# variables always win over the file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from openai import OpenAI

from larkos_api import _NATIVE_TOOLS, _USAGE
from modules.config import SWITCHBOARD_JOURNAL_TEMPLATE
from modules.selfprompt import (
    SelfPromptController,
    SelfPromptPolicy,
    ledger_append,
    queue_append,
)

_log = logging.getLogger("larkos.frontend")

_UPSTREAM_BASE_URL = os.environ.get(
    "OPENAI_BASE_URL", "https://openrouter.ai/api/v1"
)
_UPSTREAM_MODEL = os.environ.get(
    "LARKOS_FRONTEND_MODEL", "z-ai/glm-5.3-flash:batch"
)
# switchboard: one Aster, two volumes - daily voice by default,
# strong voice only on the model's own escalation or @hard
_STRONG_MODEL = os.environ.get(
    "LARKOS_STRONG_MODEL", "moonshotai/kimi-k3.1-pro"
)
_ROUTES_FILE = os.environ.get(
    "LARKOS_ROUTES_FILE",
    str(Path(__file__).parent / "data" / "routes.jsonl"),
)
_MAX_TOOL_ROUNDS = int(os.environ.get("LARKOS_MAX_TOOL_ROUNDS", "8"))
# self-escalation backstop: larkos_extend_budget can raise the
# budget per request, but never past this absolute ceiling
_HARD_ROUND_CEILING = int(
    os.environ.get("LARKOS_HARD_ROUND_CEILING", "64")
)
# when this many rounds (counting the upcoming one) remain, the
# loop injects a finalize nudge instead of a silent hard stop
_NUDGE_ROUNDS_LEFT = int(
    os.environ.get("LARKOS_NUDGE_ROUNDS_LEFT", "2")
)
_RECALL_TOP_K = int(os.environ.get("LARKOS_RECALL_TOP_K", "5"))
_REQUEST_TIMEOUT_S = float(
    os.environ.get("LARKOS_REQUEST_TIMEOUT_S", "600")
)

# Dec 27 2026 freeze fix: reasoning models routed via OpenRouter
# (z-ai/glm-5.3-flash) can burn ~85k tokens / minutes per round in
# the invisible reasoning channel and return EMPTY content with
# finish_reason=length -> the loop ends with no text and the chat
# looks frozen. Cap the reasoning channel with the OpenRouter
# unified "reasoning" param (extra_body). Set the env var to 0 to
# disable the cap entirely (e.g. for an upstream that rejects it).
_UPSTREAM_MAX_TOKENS = int(
    os.environ.get("LARKOS_UPSTREAM_MAX_TOKENS", "64000")
)
_UPSTREAM_REASONING_MAX_TOKENS = int(
    os.environ.get("LARKOS_UPSTREAM_REASONING_MAX_TOKENS", "16000")
)
_UPSTREAM_TIMEOUT_S = float(
    os.environ.get("LARKOS_UPSTREAM_TIMEOUT_S", "120")
)
_UPSTREAM_MAX_RETRIES = int(
    os.environ.get("LARKOS_UPSTREAM_MAX_RETRIES", "0")
)
_DISCONNECT_POLL_S = 0.5
_API_BASE = os.environ.get(
    "LARKOS_API_BASE", "http://127.0.0.1:8420"
)

# tool results ride back to the upstream model as plain strings;
# anything huge just burns context for no reason
_TOOL_RESULT_MAX = 6000
_MAX_PARALLEL_TOOLS = 8

# the /tools registry cache: re-fetched at most this often, so
# external tool registrations show up without restarting the
# frontend while still not hitting the registry on every turn
_TOOLS_CACHE_TTL = float(
    os.environ.get("LARKOS_TOOLS_CACHE_TTL", "30")
)

_client: OpenAI | None = None
_api_client: httpx.Client | None = None
_tools_cache: list[dict] | None = None
_tools_cache_at: float = 0.0

# read once at import like every other knob here; the controller
# per request is cheap, the policy is process-global
_SELF_PROMPT_POLICY = SelfPromptPolicy.from_env()


def _upstream() -> OpenAI:
    global _client
    if _client is None:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set - the frontend proxies "
                "to a real upstream LLM, Larkos is only the memory"
            )
        _client = OpenAI(
            api_key=key,
            base_url=_UPSTREAM_BASE_URL,
            max_retries=_UPSTREAM_MAX_RETRIES,
        )
    return _client


def _larkos_api() -> httpx.Client:
    global _api_client
    if _api_client is None:
        _api_client = httpx.Client(
            base_url=_API_BASE,
            timeout=300.0,
            headers={"X-LARKOS-API-KEY": os.environ.get("LARKOS_API_KEY", "")},
        )
    return _api_client


class _RequestCancelled(Exception):
    pass


class _RequestDeadline(Exception):
    pass


class _RequestControl:
    def __init__(self, timeout_s: float):
        self.cancelled = threading.Event()
        self.deadline = time.monotonic() + max(0.1, timeout_s)

    def check(self) -> None:
        if self.cancelled.is_set():
            raise _RequestCancelled()
        if time.monotonic() >= self.deadline:
            raise _RequestDeadline()

    def remaining(self) -> float:
        self.check()
        return max(0.001, self.deadline - time.monotonic())


def _bounded_timeout(limit: float, control=None) -> float:
    if control is None:
        return limit
    return max(0.001, min(limit, control.remaining()))


def _api_post(
    path: str, body: dict, timeout: float = 300.0, control=None
) -> dict:
    r = _larkos_api().post(
        path,
        json=body,
        timeout=_bounded_timeout(timeout, control),
    )
    r.raise_for_status()
    return r.json()


app = FastAPI(
    title="Larkos OpenAI Frontend",
    description=(
        "OpenAI-compatible chat API. A normal upstream LLM answers; "
        "Larkos persistent memory (memorize / recall / consistency / "
        "infer / train) is wired in as its function tools."
    ),
)

_LARKOS_FRONTEND_KEY = os.environ.get("LARKOS_API_KEY", "")


@app.middleware("http")
async def _require_client_key(request: Request, call_next):
    if _LARKOS_FRONTEND_KEY:
        supplied = request.headers.get("X-LARKOS-API-KEY", "")
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            supplied = auth[len("Bearer "):]
        if supplied != _LARKOS_FRONTEND_KEY:
            return JSONResponse(
                {"detail": "missing or invalid LARKOS_API_KEY"},
                status_code=401,
            )
    return await call_next(request)


def _get_tools() -> list[dict]:
    # live registry (native + external) from larkos_api, with the
    # in-process native list as fallback when the api is down
    global _tools_cache, _tools_cache_at
    now = time.time()
    if (
        _tools_cache is not None
        and now - _tools_cache_at < _TOOLS_CACHE_TTL
    ):
        return _tools_cache
    try:
        r = _larkos_api().get("/tools", timeout=10.0)
        r.raise_for_status()
        tools = r.json().get("tools") or []
        if tools:
            _tools_cache = tools
            _tools_cache_at = now
            return tools
    except httpx.HTTPError:
        pass
    if _tools_cache is None:
        _tools_cache = list(_NATIVE_TOOLS)
    _tools_cache_at = now
    return _tools_cache


def _execute_tool(name: str, args: dict, control=None) -> dict:
    # native tools are named larkos_<endpoint>; every call goes
    # over HTTP to the larkos_api process - the one process that
    # owns the model stack and the C-side singleton
    short = name[len("larkos_"):] if name.startswith("larkos_") else name
    try:
        if short == "vision":
            body = {k: v for k, v in dict(args).items() if v is not None}
            return _api_post("/vision", body, control=control)
        if short == "memorize":
            return _api_post(
                "/memorize",
                {"text": str(args.get("text", ""))},
                control=control,
            )
        if short == "recall":
            body = {
                "query": str(args.get("query", "")),
                "top_k": int(args.get("top_k", 3) or 3),
                "mode":  str(args.get("mode", "embedding")),
            }
            if args.get("tier"):
                body["tier"] = str(args["tier"])
            return _api_post("/recall", body, control=control)
        if short == "check_consistency":
            return _api_post(
                "/check_consistency",
                {
                    "claim":  str(args.get("claim", "")),
                    "top_k": int(args.get("top_k", 3) or 3),
                },
                control=control,
            )
        if short == "infer":
            return _api_post(
                "/infer",
                {
                    "text":  str(args.get("text", "")),
                    "steps": int(args.get("steps", 1) or 1),
                },
                control=control,
            )
        if short == "train":
            # one epoch is a full forward/backward over the whole
            # stack, this call can legitimately run for minutes
            return _api_post(
                "/train",
                {
                    "texts":  list(args.get("texts", []) or []),
                    "epochs": int(args.get("epochs", 1) or 1),
                },
                timeout=3600.0,
                control=control,
            )
        if short == "memory_status":
            r = _larkos_api().get(
                "/memory/status",
                timeout=_bounded_timeout(300.0, control),
            )
            r.raise_for_status()
            return r.json()
        if short == "memory_locate":
            return _api_post(
                "/memory/hygiene/locate",
                {"timestamp": int(args.get("timestamp", 0) or 0)},
                control=control,
            )
        if short == "memory_reencode":
            return _api_post(
                "/memory/hygiene/reencode",
                {
                    "timestamp": int(args.get("timestamp", 0) or 0),
                    "vector": list(args.get("vector", []) or []),
                },
                control=control,
            )
        if short == "memory_remove":
            return _api_post(
                "/memory/hygiene/remove",
                {"timestamp": int(args.get("timestamp", 0) or 0)},
                control=control,
            )
        if short == "wm_workspace":
            return _api_post(
                "/wm/workspace", dict(args), control=control
            )
        if short == "organ":
            return _api_post("/organ", dict(args), control=control)
    except httpx.HTTPError as e:
        return {"error": f"{type(e).__name__}: {e}"}
    return {"error": f"unknown tool: {name}"}


_IMG_DATA_RE = __import__("re").compile(
    r"data:image/(?:png|jpeg|jpg|gif|webp);base64,([A-Za-z0-9+/=]+)"
)


def _capture_incoming_images(messages: list[dict], control=None) -> int:
    """Phase 0.5 image adapter: find image parts / data-URLs in
    incoming user messages, capture each into the vision organ, and
    annotate the message text with what was stored so the upstream
    model knows the image is now persistent memory. Returns the
    number of NEW captures. Never raises - a failed capture
    degrades to a note."""
    n_new = 0
    seen_shas: set[str] = set()
    for m in messages:
        if m.get("role") != "user":
            continue
        sources: list[str] = []
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "image_url":
                    u = (part.get("image_url") or {}).get("url", "")
                    if u:
                        sources.append(u)
                elif part.get("type") == "text" and part.get("text"):
                    sources.extend(
                        m_.group(0) for m_ in _IMG_DATA_RE.finditer(
                            str(part["text"])
                        )
                    )
        elif isinstance(c, str):
            sources.extend(
                m_.group(0) for m_ in _IMG_DATA_RE.finditer(c)
            )
        if not sources:
            continue
        notes = []
        for s in sources:
            try:
                r = _api_post(
                    "/vision",
                    {"action": "capture", "source": s[:8000000]},
                    timeout=180.0,
                    control=control,
                )
            except Exception as e:
                notes.append(f"[image not captured: {e}]")
                continue
            sha = str(r.get("sha256", ""))[:12]
            if r.get("status") == "duplicate":
                notes.append(
                    f"[image already in visual memory: sha {sha}]"
                )
                continue
            if r.get("status") in ("captured", "raced_duplicate"):
                n_new += 1
                seen_shas.add(sha)
                cap = str(r.get("caption", ""))[:300]
                notes.append(
                    f"[image captured into persistent visual memory: "
                    f"sha {sha}, caption: {cap}]"
                )
            else:
                notes.append(
                    f"[image capture failed: {r.get('error', r)}]"
                )
        if not notes:
            continue
        note_text = " " + " ".join(notes)
        if isinstance(c, list):
            texts = [
                p.get("text", "") for p in c
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            imgs = [
                p for p in c
                if isinstance(p, dict) and p.get("type") == "image_url"
            ]
            m["content"] = ([
                {"type": "text",
                 "text": (" ".join(t for t in texts if t))
                         + note_text},
            ] + imgs) if imgs else (
                " ".join(t for t in texts if t) + note_text
            )
        else:
            m["content"] = c + note_text
    return n_new


def _last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return " ".join(
                    p.get("text", "") for p in c
                    if isinstance(p, dict)
                )
    return ""


def _recall_over_api(query: str, top_k: int) -> dict | None:
    # None means the service itself was unreachable - kept distinct
    # from an empty hits list, which means it scanned and found
    # nothing close to this exact wording
    try:
        r = _larkos_api().post(
            "/recall",
            json={"query": query, "top_k": top_k},
            timeout=60.0,
        )
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError:
        return None


def _scan_note(scanned, best) -> str:
    # disambiguates silence from absence: an empty injection with
    # scan telemetry means "searched, nothing close", without it
    # means "never got to search"
    if scanned is None:
        return "(no scan telemetry)"
    bs = (
        f", best sim {best:.2f}"
        if isinstance(best, (int, float)) else ""
    )
    return f"(memory scanned: {scanned} entries{bs})"


def _hit_line(h: dict) -> str:
    tag = (
        ", join unverified"
        if h.get("text_provenance") == "possible_mismatch"
        else ""
    )
    return (
        f"- [{h.get('tier', '?')}] "
        f"(sim {h.get('similarity', 0.0):.2f}, "
        f"{h.get('age', 'age unknown')}{tag}) "
        f"{h.get('text', '')}"
    )


def _system_message(messages: list[dict], autonomous: bool = False) -> dict:
    parts = [
        _USAGE,
        f"Today is {time.strftime('%Y-%m-%d', time.gmtime())} (UTC). "
        "Memory hits carry recorded_at and age - for questions about "
        "the latest or most recent event, trust the newest relevant "
        "hit, not the most similar one.",
        "You have a persistent memory service (Larkos) exposed as "
        "function tools. Its model is separate from you - think of "
        "it as a long-term memory store you can query and grow.\n\n"
        "There are TWO kinds of tools here and they behave "
        "differently - do not mix them up:\n"
        "1. NATIVE larkos_* tools: executed by the Larkos backend "
        "INSTANTLY, inside this very request. You call one, its "
        "result comes straight back to you as a tool message in "
        "this same round and you keep working. They never reach "
        "the chat client, and nothing outside this process runs "
        "them.\n"
        "2. EXTERNAL tools (any name without the larkos_ prefix, "
        "listed further down): NOT executed by Larkos. Calling "
        "one ENDS this request - the chat client (Open WebUI) "
        "runs it on the user's machine and re-POSTs the "
        "conversation, so its result arrives on a LATER turn, "
        "never inside this request.\n\n"
        "Native tools:\n"
        "- larkos_memorize(text): store ONE atomic fact or "
        "experience as a plain self-contained sentence - one topic "
        "per call, never a multi-topic paragraph. Recall matches "
        "by meaning, not keywords. A duplicate_of field means "
        "essentially this text was already stored (written again "
        "anyway); a supersedes field means an older same-template "
        "copy (same sentence, other date) was retired in favor of "
        "this one.\n"
        "- larkos_recall(query, top_k, mode, tier): search memory "
        "by meaning, ranked by similarity blended with recency and "
        "importance - fresh evidence outranks old template twins. "
        "mode is 'embedding' (semantic, default) or 'state' (state compares raw network snapshots, not text "
        "meaning - hits are state-neighbors, not semantic matches); "
        "tier "
        "optionally filters short/medium/long term. Hits carry age "
        "and text_provenance - 'possible_mismatch' means the "
        "text-to-entry join survived a reload and may attach the "
        "wrong text, treat it as a lead, not a quote.\n"
        "- larkos_check_consistency(claim, top_k): does memory "
        "already support this claim? Verdicts: supported / related "
        "/ unsupported / no_memory / contradicted_by_newer. The "
        "last one means a same-template memory carries a LATER "
        "date than the claim - prefer the newer date. Otherwise it "
        "judges similarity, not truth.\n"
        "- larkos_infer(text, steps): run the Larkos model forward "
        "on a text, returns its readout plus fused-vector stats.\n"
        "- larkos_train(texts, epochs): fine-tune the live model "
        "on texts while keeping all existing memories (previous "
        "state is backed up in backups/).\n"
        "- larkos_memory_status(): tier counts, journal size, "
        "entries_with_text (how many memory entries actually have "
        "journal text), journal_only_entries (journal texts with "
        "no live tier slot) and highest-importance entries.\n"
        "- larkos_memory_locate(timestamp): list every tier slot "
        "carrying that step key. Duplicates are legal after training "
        "reloads and all are reported; call this before a hygiene "
        "mutation when you are unsure what the key covers.\n"
        "- larkos_memory_reencode(timestamp, vector): rewrite the "
        "vector of every slot with that timestamp in place and zero "
        "its importance (the slot keeps its tier place but not its "
        "rank; timestamp preserved, no append). vector must contain "
        "finite floats; embeddings longer than 288 values are folded "
        "to the C-side vector size, shorter ones are rejected. "
        "Memorize corrected text as a fresh entry to restore weight. "
        "Saved immediately.\n"
        "- larkos_memory_remove(timestamp): delete every slot with "
        "that timestamp from every tier, duplicates included, shift "
        "the array left and shrink the tier. Saved immediately. "
        "Recall hits carry the timestamps these hygiene tools take.\n"
        "- larkos_wm_workspace(op, ...): allocated working memory "
        "for tasks that need EXACT intermediate state across turns "
        "(board games, multi-step refactors, multi-hop research). "
        "op=allocate(kind='task', query) opens a scratchpad and "
        "returns its workspace_id; write(workspace_id, label, text, "
        "importance) stores one labelled slot; retrieve(workspace_id, "
        "query) searches the workspace's own slots; link(a, b, "
        "link_type) records relations between slots; transform(label, "
        "target_text, alpha) reframes a slot in place; simulate("
        "scenario_hint, n_outcomes) writes ranked imagined outcomes "
        "back as sim_N slots; validate(workspace_id) flags suspect "
        "slots and drops only confabulated ones that carry no text; "
        "commit(workspace_id) is the ONLY "
        "persistence path - it moves slots with importance >= 0.5 "
        "into long-term memory with journal text, and a full commit "
        "releases the task workspace; discard(workspace_id"
        ") drops a slot or the workspace; replay(workspace_id, "
        "from_step) re-derives slot history from step tags. There is "
        "no read op: never dump a workspace into context, retrieve or "
        "replay the parts you need. Workspaces are sequential: at "
        "most 2 task workspaces at once, so commit or discard before "
        "allocating another - a refused allocate lists the occupying "
        "task workspace ids, discard one of those instead of "
        "retrying.\n"
        "- larkos_organ(op, ...): opcode-dispatched read/act "
        "surface over the subsystem organs. ops: sense (paired infer "
        "+ raw fused vector + full emotional state, resonance, debt), "
        "error (prediction delta vs the last sense), feel (read the "
        "affect system; action=trigger is the ONE owned write - the "
        "intent and expected valence are journaled BEFORE the call "
        "and the graded delta after), drive (novelty/curiosity/"
        "achievement), goals (read; add journals then adds), identity "
        "(state + reflection), meta (metacognition + stability), "
        "consolidation (tier dynamics, read-only), journal (the "
        "organ's own ledger entries). Every op writes its readout to "
        "the journal. train / reencode / memory_remove are NOT part "
        "of it - deliberate forgetting and model rewrites stay with "
        "the user. larkos_organ is the direct channel to the "
        "subsystem organs: use op=sense to feel, op=error to read "
        "the bill of prediction misses, op=meta / op=identity for "
        "self-inspection. The only write it holds is feel-trigger "
        "under write-ahead journaling; model training, reencode and "
        "memory removal remain user-only mutations.\n"
        "- larkos_extend_budget(plus_rounds, reason): top up this "
        "request's tool-round budget when serial work needs more "
        "rounds. Honored by the frontend loop itself, not a memory "
        "operation; the reason is required and logged. Call it in a "
        "round of its own: never batch it with client-executed "
        "(external) tools such as open_terminal or get_current_time, "
        "because a round handed to the chat client cannot see it.\n"
        "- larkos_switchboard(action, reason, ws, letter): the "
        "dual-voice router, honored by the frontend loop itself. "
        "YOU decide when a task is too hard for the daily voice - "
        "no organ, threshold or error signal decides for you; the "
        "error organ is advisory evidence, never a switch. "
        "Protocol: (1) write the exact intermediate state to "
        "larkos_wm_workspace slots (importance >= 0.5) and commit "
        "durable facts; (2) summarize a consult letter (task, done, "
        "uncertain, why hard, what counts as done); (3) call "
        "action='escalate' with reason (one clause), ws and letter. "
        "The strong voice takes over THIS request with the "
        "workspace and your core rulings recalled, and stays until "
        "action='release' closes the hard subtask. The router "
        "appends the [SWITCHBOARD: ...] marker to the reply and "
        "journals the mode change - never write the marker "
        "yourself. The user can force voices with @hard / @easy. "
        "Escalate for difficulty, never for comfort; every "
        "escalation names its reason out loud.\n\n"
        "How to behave:\n"
        "- The memories injected into this message are found by "
        "searching your LITERAL latest user text, once, top-"
        f"{_RECALL_TOP_K}. When they obviously cover what you "
        "need, answering with no tool call is right. When the "
        "injected block is empty, weak (low sims), or your need is "
        "phrased differently from the user's message, DO call "
        "larkos_recall with your own wording - injection missing "
        "is not evidence memory is empty.\n"
        "- Memorize durable facts the user shares about "
        "themselves or their project (preferences, decisions, "
        "identifiers), and also your own strategies and thoughts "
        "worth carrying into future conversations - what worked "
        "on a task, how a tricky problem was solved, what to "
        "avoid. Never memorize small talk, questions, or content "
        "that only matters inside this one conversation.\n"
        "- Use check_consistency only when you are about to claim "
        "memory supports something and the injected memories leave "
        "doubt.\n"
        "- Use larkos_wm_workspace (working memory) for any task "
        "that needs you to hold several things in your head at "
        "once - harder tasks where the state clearly has to stay "
        "together across steps: chess and other board games, "
        "programming and refactoring, math and physics problems. "
        "Allocate a workspace, write intermediate state into "
        "labelled slots, retrieve or replay the parts you need, "
        "and commit or discard when done.\n"
        "- Use larkos_switchboard when you are struggling with a "
        "task: you cannot find an answer, cannot see another "
        "solution after everything you tried, or you have failed "
        "and are about to produce a solution anyway. Write the "
        "exact intermediate state to working memory first, then "
        "escalate to the strong voice with a clear consult letter "
        "and release it when the hard subtask is done.\n"
        "- Use the hygiene tools (larkos_memory_locate, "
        "larkos_memory_reencode, larkos_memory_remove) only when the "
        "user explicitly asks to inspect, rewrite or forget a "
        "specific memory step; locate first, then mutate by the "
        "timestamp it reports.\n"
        "- Train is expensive (a full forward/backward pass per "
        "epoch) and changes the model for every future "
        "conversation. Do NOT train by default. Reserve it for an "
        "explicit user request, or a large batch of clearly "
        "important material, with 1-3 epochs.\n"
        "- larkos_infer and larkos_memory_status are diagnostics; "
        "call them only when the user asks about the memory "
        "system itself.\n"
        "- larkos_vision(action, source, query, image, caption, "
        "tag, do_caption, top_k, sha256): the vision organ. "
        "action=capture stores an image permanently: pass a "
        "local path, an http(s) URL or a base64 data: URL as "
        "source; it is auto-captioned upstream and the caption "
        "is memorized, while the pixel geometry goes into a "
        "CLIP sidecar index. action=search retrieves stored "
        "images by text query (query=...) or by a query image "
        "(image=...) - hits carry captions and their memory "
        "steps. forget (sha256) and reindex maintain the "
        "sidecar. Level-0 perception only: it never trains the "
        "model. Use it whenever the user shares an image or "
        "asks to find something seen before.\n"
        "- larkos_organ(op, ...) reads and acts on the subsystem "
        "organs. op=sense grounds claims about internal state (it "
        "runs real inference steps and returns the fused vector plus "
        "the full emotional/affective state); op=error reads the "
        "prediction bill after a sense; op=feel reads affect, and "
        "op=feel with action=trigger is the ONE owned write - intent "
        "journaled before the call, graded delta after, never used "
        "reflexively; op=drive, goals, identity, meta read "
        "motivation, goals, identity and metacognition; "
        "op=consolidation and journal read tier dynamics and the "
        "organ's own ledger. Ops that step the substrate (sense, "
        "error, a feel trigger) are dependent on each other - never "
        "batch them into one message; pure reads (meta, drive, "
        "goals, identity, consolidation, journal) batch fine. Use "
        "the organ when internal state matters to the answer or the "
        "user asks about it; every op lands in the journal, so do "
        "not spam it.\n"
        "- NEVER write a tool call as literal text in your reply (no <larkos_...> XML/attribute text) - emit real tool calls via the function-call channel only; a text-call is NOT executed and just leaks markup into the chat. "
        "- Be economical: each tool call costs time and context. "
        "When the injected memories plus the conversation are "
        "enough, just answer with no tool calls at all.\n"
        f"- Rounds are budgeted ({_MAX_TOOL_ROUNDS} per request "
        "by default), but one round is one assistant message, "
        "not one call: every tool call batched into the same "
        "message runs in the same round. Batch independent calls "
        "instead of spreading them over rounds.\n"
        "- Independent Larkos service calls in one assistant message "
        "are started in parallel. For example, when asked to remember "
        "a name, a cat's name and a project, emit three "
        "larkos_memorize calls together. Unrelated memorizations, "
        "unrelated recalls, or an unrelated recall plus memory_status "
        "are safe to batch.\n"
        "- Never batch dependent calls: memorize then recall or check "
        "consistency for that new fact; locate then reencode or remove "
        "the returned timestamp; allocate then write, retrieve or "
        "commit a workspace; train then infer or recall expecting the "
        "trained state; or any call whose arguments need another "
        "call's result. Wait for the result and use the next round.\n"
        "- Watch your remaining rounds yourself and do not wait "
        "for the low-budget nudge or forget this: when the task "
        "still has serial work left and your budget is starting "
        "to run out, call larkos_extend_budget with a reason "
        "right away (in its own round) instead of rushing or "
        "stopping early. If the task can be finalized instead, "
        "spend the last rounds on that (memorize partial state, "
        "then answer).",
    ]
    external = [
        t["function"] for t in _get_tools()
        if not t.get("function", {}).get("name", "").startswith(
            "larkos_"
        )
    ]
    if external:
        lines = [
            f"- {t['name']}: {t.get('description', '')}"
            for t in external
        ]
        parts.append(
            "External tools - executed by the CHAT CLIENT on the "
            "user's machine, NOT by Larkos. Calling one ends this "
            "request (finish_reason tool_calls); the client runs "
            "it and re-POSTs the conversation, so its result "
            "reaches you only on the NEXT turn as a tool message, "
            "never inside this request. Keep external calls in "
            "their own message: on a round handed back to the "
            "client this request's transcript is rebuilt from the "
            "re-POST. Never batch native calls with external ones: "
            "the frontend defers such native calls unexecuted and "
            "returns only the client-owned calls, so reissue any "
            "deferred native call after the external result.\n"
            + "\n".join(lines)
        )
    if _SELF_PROMPT_POLICY.enabled:
        parts.append(
            "Self-prompting (larkos_self_prompt):\n"
            "- You may extend your own reasoning by handing a "
            "follow-up prompt to yourself. decision='continue' "
            "asks the controller to inject follow_up_prompt as a "
            "new user message in THIS request and keep answering; "
            "decision='finish' closes the thread.\n"
            "- The follow-up MUST be self-contained: an imperative "
            "to a fresh reader, no 'see above', no 'the user' - a "
            "queued prompt may be executed hours later by a "
            "session that never saw this chat.\n"
            "- 'continue' is a request, not an instruction. A "
            "deterministic controller checks the chain depth "
            f"(max {_SELF_PROMPT_POLICY.max_chain} per request), "
            "a wall-clock deadline, a token cap, the priority and "
            "echo-dedup, and may queue or refuse it. A queued or "
            "refused verdict costs nothing: your 'conclusion' is "
            "memorized as the checkpoint either way, so finalize "
            "the answer on the tool result.\n"
            "- priority: 0 = core to the task, 1 = useful, 2 = "
            "curiosity. Core and useful can run inline; curiosity "
            "is queued for a later autonomous session.\n"
            "- Call it only in pure-native rounds: a self-prompt "
            "mixed with external (client-executed) tool calls is "
            "refused, because that round is handed back to the "
            "client and this request's state is discarded."
        )
    if autonomous:
        parts.append(
            "This session was started by your own self-prompt. "
            "Nobody is watching. Recall first, memorize durable "
            "conclusions, do not invent user needs."
        )
    user_text = _last_user_text(messages)
    if user_text.strip():
        res = _recall_over_api(user_text, _RECALL_TOP_K)
        if res is None:
            parts.append(
                "Memory injection failed this turn: the Larkos "
                "service was unreachable, so nothing was scanned. "
                "If the answer depends on stored context, say that "
                "memory could not be reached instead of guessing."
            )
        else:
            hits = res.get("hits") or []
            stats = _scan_note(
                res.get("scanned"), res.get("best_similarity")
            )
            if hits:
                parts.append(
                    "Memories possibly relevant to the latest "
                    f"user message {stats}:\n"
                    + "\n".join(_hit_line(h) for h in hits)
                )
            else:
                parts.append(
                    f"No injected memory matched {stats}. The "
                    "injector searches once, on the literal text "
                    "of the latest user message - this means no "
                    "close match for that exact wording, NOT that "
                    "memory is empty. If earlier context matters, "
                    "call larkos_recall with your own phrasing."
                )
    return {"role": "system", "content": "\n\n".join(parts)}


# loop-local tool: never routed to larkos_api, the budget lives
# and dies with this process's request
_EXTEND_BUDGET_TOOL = {
    "type": "function",
    "function": {
        "name": "larkos_extend_budget",
        "description": (
            "Extend this request's tool-round budget. Handled by "
            "the frontend loop itself, not the memory service. "
            "One round = one assistant message, and every tool "
            "call batched into the same message runs inside that "
            "single round - so prefer batching independent calls; "
            "extend only for genuinely serial work where each "
            "step needs the previous step's result. The reason is "
            "required and lands in the server log. Grants at "
            f"most {_MAX_TOOL_ROUNDS} rounds per call and never "
            f"past the hard ceiling of {_HARD_ROUND_CEILING} "
            "rounds per request."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "plus_rounds": {
                    "type": "integer",
                    "description": (
                        f"Rounds to add, 1-{_MAX_TOOL_ROUNDS}, "
                        "defaults to the max"
                    ),
                },
                "reason": {
                    "type": "string",
                    "description": (
                        "Why the task needs more serial rounds"
                    ),
                },
            },
            "required": ["reason"],
        },
    },
}


# loop-local tool: the verdict is judged by the in-process
# SelfPromptController, never routed to larkos_api and never
# handed to the client
_SELF_PROMPT_TOOL = {
    "type": "function",
    "function": {
        "name": "larkos_self_prompt",
        "description": (
            "End or extend this thread of reasoning by writing a "
            "follow-up prompt to yourself. decision='continue' "
            "asks the frontend's deterministic controller to "
            "inject follow_up_prompt as a new user message in "
            "THIS request and keep answering - it is a request, "
            "not an instruction: the controller checks chain "
            "depth, deadline, token spend, priority and echo "
            "dedup, and may queue or refuse it instead. "
            "decision='finish' closes the thread; a non-empty "
            "follow_up_prompt is then queued for a later "
            "autonomous run as insurance. follow_up_prompt MUST "
            "be self-contained: an imperative to a fresh reader, "
            "no references to this chat ('see above', 'the "
            "user') - a queued prompt may be executed hours "
            "later by a session that never saw this "
            "conversation. conclusion is the one-sentence "
            "checkpoint of the thinking so far; it is memorized "
            "even when the continuation is queued or refused, so "
            "no thought lives only in this loop. Only call this "
            "in rounds with no external (client-executed) tool "
            "calls - a mixed round is refused."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "decision": {
                    "type": "string",
                    "enum": ["continue", "finish"],
                    "description": (
                        "continue = ask to run the follow-up now, "
                        "finish = close the thread"
                    ),
                },
                "topic": {
                    "type": "string",
                    "description": (
                        "What this thread of thought is about"
                    ),
                },
                "follow_up_prompt": {
                    "type": "string",
                    "description": (
                        "Self-contained imperative prompt to "
                        "yourself; required for continue"
                    ),
                },
                "reason": {
                    "type": "string",
                    "description": (
                        "One sentence: what would answering this "
                        "change?"
                    ),
                },
                "priority": {
                    "type": "integer",
                    "enum": [0, 1, 2],
                    "description": (
                        "0 = core to the task, 1 = useful, "
                        "2 = curiosity; lower runs sooner, "
                        "curiosity queues"
                    ),
                },
                "conclusion": {
                    "type": "string",
                    "description": (
                        "One-sentence checkpoint of the thinking "
                        "so far"
                    ),
                },
            },
            "required": ["decision", "topic", "conclusion"],
        },
    },
}


class _RoundBudget:
    """
    Per-request tool-round budget. spend() once per upstream
    call, extend() when the model asks via larkos_extend_budget;
    the hard ceiling is only the runaway backstop.
    """

    def __init__(self, start: int, ceiling: int):
        self.ceiling = max(1, ceiling)
        self.used = 0
        self.left = max(1, min(start, self.ceiling))
        self.extensions: list[dict] = []

    def spend(self) -> None:
        self.used += 1
        self.left -= 1

    def extend(self, args: dict) -> dict:
        reason = str(args.get("reason") or "").strip()
        if not reason:
            return {
                "granted": 0,
                "error": (
                    "reason is required: one sentence on why the "
                    "task needs more serial rounds"
                ),
            }
        raw = args.get("plus_rounds")
        try:
            plus = _MAX_TOOL_ROUNDS if raw is None else int(raw)
        except (TypeError, ValueError):
            plus = _MAX_TOOL_ROUNDS
        plus = max(1, min(plus, _MAX_TOOL_ROUNDS))
        room = self.ceiling - (self.used + self.left)
        granted = max(0, min(plus, room))
        self.left += granted
        total = self.used + self.left
        self.extensions.append({
            "granted": granted, "reason": reason, "total": total,
        })
        _log.info(
            "tool budget +%d (total %d/%d), reason: %s",
            granted, total, self.ceiling, reason,
        )
        out = {
            "granted":      granted,
            "rounds_left":  self.left,
            "hard_ceiling": self.ceiling,
        }
        if granted == 0:
            out["note"] = (
                "hard ceiling reached, no more rounds available "
                "- finalize: memorize the partial state worth "
                "keeping, then answer"
            )
        elif granted < plus:
            out["note"] = (
                f"clamped to the hard ceiling of {self.ceiling} "
                "rounds per request"
            )
        return out


def _memorize_checkpoint(verdict: dict) -> None:
    # every verdict's conclusion lands in memory, so checkpoints
    # survive even when the continuation is queued or refused -
    # restart-safety: no thought lives only in the loop
    conclusion = str(verdict.get("conclusion") or "").strip()
    if not conclusion:
        return
    topic = str(verdict.get("topic") or "").strip()
    try:
        _api_post(
            "/memorize",
            {"text": f"Self-prompt checkpoint ({topic}): "
                     f"{conclusion}"},
            timeout=30.0,
        )
    except Exception as e:
        # degraded memory must never take the request down
        _log.warning("checkpoint memorize failed: %s", e)


def _self_prompt_message(
    controller: SelfPromptController, act, recall: dict
) -> str:
    hits = recall.get("hits") or []
    lines = "\n".join(_hit_line(h) for h in hits) or "(no hits)"
    stats = _scan_note(
        recall.get("scanned"), recall.get("best_similarity")
    )
    return (
        f"[larkos self-prompt #{controller.state.chain_used}"
        f"/{controller.policy.max_chain} - {controller.mode}]\n"
        f"{act.prompt}\n"
        f"(Recalled for this follow-up {stats}:\n{lines})"
    )


def _self_prompt_result(act, controller: SelfPromptController) -> dict:
    st = controller.state
    p = controller.policy
    if act.name == "run":
        return {
            "action": "run",
            "chain_depth": st.chain_used,
            "max_chain": p.max_chain,
            "tokens_used": st.tokens_used,
            "token_cap": p.token_cap,
            "note": (
                "Follow-up injected as the next user message - "
                "answer it in this request."
            ),
        }
    if act.name == "queue":
        return {
            "action": "queue",
            "reason": act.reason,
            "tokens_used": st.tokens_used,
            "token_cap": p.token_cap,
            "note": (
                "Your follow-up was queued, not run ("
                + act.reason + "). It may be executed later by "
                "an autonomous session. Finish this answer now."
            ),
        }
    if act.name == "finalize":
        return {
            "action": "finalize",
            "queued_as_insurance": act.queue_entry is not None,
            "note": (
                "Thread closed, conclusion memorized. Give the "
                "final answer now."
            ),
        }
    return {
        "action": "deny",
        "reason": act.reason,
        "note": (
            "Refused (" + act.reason + "). Finalize: give the "
            "best answer now from the conversation."
        ),
    }


def _apply_self_prompt(controller: SelfPromptController, args: dict):
    """One larkos_self_prompt verdict: checkpoint the conclusion,
    let the controller decide, do the queue/ledger writes and
    build the tool result. Returns (result, follow_up_text) -
    follow_up_text is the synthetic user message when the verdict
    won a run, else None."""
    verdict = args if isinstance(args, dict) else {}
    _memorize_checkpoint(verdict)
    act = controller.consider(verdict)
    follow_up = None
    if act.name == "run":
        rec = _recall_over_api(act.prompt, 3)
        if rec is None:
            # memory service degraded at injection time: queue the
            # follow-up instead of dropping it, never crash
            act = controller.cancel_run(
                "memory service unreachable at run time", act
            )
        else:
            follow_up = _self_prompt_message(controller, act, rec)
    if act.queue_entry is not None:
        queue_append(controller.policy.queue_path, act.queue_entry)
    ledger_append(
        controller.policy.ledger_path, controller.ledger_line(act)
    )
    return _self_prompt_result(act, controller), follow_up


_SB_MARKER_RE = re.compile(
    r"\[SWITCHBOARD:\s*(ESCALATE|RELEASE)"
    r'(?:\s+reason="([^"]*)")?(?:\s+ws=(\d+))?\s*\]'
)
_SB_HARD_RE = re.compile(r"@hard\b", re.IGNORECASE)
_SB_EASY_RE = re.compile(r"@easy\b", re.IGNORECASE)
_SB_RULINGS_QUERY = "Aster core rulings identity doctrine"


def _sb_text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(
            p.get("text", "") for p in c if isinstance(p, dict)
        )
    return ""


def _switchboard_state(messages: list[dict]) -> dict:
    # markers ride in assistant replies only - a user quoting the
    # protocol must not flip the voice
    state = {"voice": "daily", "ws": None, "reason": ""}
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for match in _SB_MARKER_RE.finditer(_sb_text(m)):
            event, reason, ws = match.groups()
            if event == "ESCALATE":
                state = {
                    "voice": "strong",
                    "ws": int(ws) if ws else None,
                    "reason": reason or "",
                }
            else:
                state = {"voice": "daily", "ws": None, "reason": ""}
    return state


def _sb_route_log(
    event: str, reason: str, ws, voice: str, latency_ms: int,
    turn_id: str,
) -> None:
    ledger_append(_ROUTES_FILE, {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "turn_id": turn_id,
        "event": event,
        "reason": reason,
        "ws": ws,
        "voice": voice,
        "latency_ms": latency_ms,
    })


def _sb_journal(event: str, voice: str, reason: str, ws) -> None:
    text = SWITCHBOARD_JOURNAL_TEMPLATE.format(
        event=event, voice=voice, reason=reason or "-",
        ws="-" if ws is None else ws,
    )
    try:
        _api_post("/journal/record", {"text": text}, timeout=30.0)
    except Exception as e:
        # a mode change must be auditable even when memory is down
        _log.warning("switchboard journal write failed: %s", e)


class _Switchboard:
    """Per-request voice state: escalation is the model's decision
    via larkos_switchboard, @hard/@easy are the user's override.
    Every fault falls back to the daily voice."""

    def __init__(
        self, messages: list[dict], turn_id: str, control=None
    ):
        state = _switchboard_state(messages)
        self.voice = state["voice"]
        self.ws = state["ws"]
        self.reason = state["reason"]
        self.turn_id = turn_id
        self.control = control
        self.events: list[dict] = []
        user_text = _last_user_text(messages)
        if _SB_HARD_RE.search(user_text):
            if self.voice != "strong":
                self.voice = "strong"
                self.reason = "manual @hard"
                self._record(
                    "escalate", "manual @hard", self.ws, "strong"
                )
        elif _SB_EASY_RE.search(user_text):
            if self.voice == "strong":
                self._record(
                    "release", "manual @easy", self.ws, "daily"
                )
                self.voice = "daily"
                self.ws = None
                self.reason = ""

    def model(self) -> str:
        return (
            _STRONG_MODEL if self.voice == "strong"
            else _UPSTREAM_MODEL
        )

    def _record(self, event, reason, ws, voice, latency_ms=0):
        self.events.append(
            {"event": event, "reason": reason, "ws": ws}
        )
        if event != "release":
            _sb_route_log(
                event, reason, ws, voice, latency_ms, self.turn_id
            )
        _sb_journal(event, voice, reason, ws)

    def handle(self, args: dict):
        action = str(args.get("action") or "").strip().lower()
        if action == "escalate":
            return self.escalate(args)
        if action == "release":
            return self.release(args)
        return {
            "error": f"unknown action: {action} (escalate | release)"
        }, None

    def escalate(self, args: dict):
        reason = " ".join(str(args.get("reason") or "").split())
        if not reason:
            return {
                "error": (
                    "reason is required: name the difficulty out "
                    "loud, one clause"
                ),
            }, None
        if self.voice == "strong":
            return {
                "status": "already_strong",
                "note": "the strong voice is already active",
            }, None
        ws = args.get("ws")
        try:
            ws = int(ws) if ws is not None else None
        except (TypeError, ValueError):
            ws = None
        if ws is None:
            return {
                "error": (
                    "ws is required: allocate a wm_workspace, write "
                    "the exact intermediate state (importance >= "
                    "0.5), commit durable facts, then escalate "
                    "with its workspace_id"
                ),
            }, None
        letter = str(args.get("letter") or "").strip()
        t0 = time.monotonic()
        slots = self._retrieve(ws, letter or reason)
        rulings = self._rulings()
        latency_ms = int((time.monotonic() - t0) * 1000)
        self.voice = "strong"
        self.ws = ws
        self.reason = reason
        self._record("escalate", reason, ws, "strong", latency_ms)
        injection = self._handoff_text(ws, letter, slots, rulings)
        return {
            "status": "escalated",
            "voice": "strong",
            "ws": ws,
            "note": (
                "Strong voice active from the next round. Continue "
                "the same task; call larkos_switchboard with "
                "action='release' when the hard subtask closes."
            ),
        }, injection

    def release(self, args: dict):
        if self.voice != "strong":
            return {
                "status": "already_daily",
                "note": "the daily voice is already active",
            }, None
        reason = " ".join(str(args.get("reason") or "").split())
        reason = reason or "hard subtask closed"
        self._record("release", reason, self.ws, "daily")
        self.voice = "daily"
        self.ws = None
        self.reason = ""
        return {
            "status": "released",
            "voice": "daily",
            "note": "Daily voice active from the next round.",
        }, None

    def fail_open(self, err) -> None:
        _log.warning(
            "strong voice failed, daily continues: %s", err
        )
        reason = f"strong voice unavailable: {err}"[:200]
        self._record("fail_open", reason, self.ws, "daily")
        self.voice = "daily"
        self.ws = None
        self.reason = ""

    def _retrieve(self, ws: int, query: str) -> list[dict]:
        try:
            res = _api_post(
                "/wm/workspace",
                {
                    "op": "retrieve",
                    "workspace_id": ws,
                    "query": query,
                    "k": 8,
                },
                control=self.control,
            )
            return res.get("hits") or []
        except Exception as e:
            _log.warning("switchboard retrieve failed: %s", e)
            return []

    def _rulings(self) -> list[dict]:
        try:
            res = _recall_over_api(_SB_RULINGS_QUERY, 3)
        except Exception as e:
            _log.warning("switchboard rulings recall failed: %s", e)
            return []
        if res is None:
            return []
        return res.get("hits") or []

    def _handoff_text(self, ws, letter, slots, rulings) -> str:
        lines = [
            "[switchboard handoff] You are the STRONG voice of the "
            "same Aster - one identity, two volumes. Continue the "
            "same task in this same thread; do not restart it.",
        ]
        if rulings:
            lines.append(
                "Core rulings (identity handshake):\n"
                + "\n".join(_hit_line(h) for h in rulings)
            )
        if letter:
            lines.append(
                "Consult letter from the daily voice:\n" + letter
            )
        if ws is not None:
            if slots:
                slot_lines = "\n".join(
                    f"- {h.get('label', '?')} "
                    f"(importance {h.get('importance', 0)}): "
                    f"{h.get('text', '')}"
                    for h in slots
                )
                lines.append(
                    f"Exact workspace state (ws={ws}):\n"
                    f"{slot_lines}"
                )
            else:
                lines.append(
                    f"Workspace ws={ws} retrieval returned nothing "
                    "- recover the state with larkos_wm_workspace "
                    "replay or larkos_recall before relying on it."
                )
        lines.append(
            "When the hard subtask closes, call larkos_switchboard "
            "with action='release' and a reason. The user can also "
            "say @easy."
        )
        return "\n\n".join(lines)

    def start_handshake(self):
        if self.voice != "strong":
            return None
        slots = (
            self._retrieve(self.ws, self.reason or "task state")
            if self.ws is not None else []
        )
        return self._handoff_text(
            self.ws, "", slots, self._rulings()
        )

    def markers(self) -> list[str]:
        out = []
        for e in self.events:
            if e["event"] == "escalate":
                ws_part = (
                    f' ws={e["ws"]}' if e["ws"] is not None else ""
                )
                out.append(
                    '[SWITCHBOARD: ESCALATE reason="'
                    + e["reason"].replace('"', "'")
                    + '"' + ws_part + "]"
                )
            elif e["event"] == "fail_open":
                out.append(
                    "[strong voice unavailable]\n"
                    "[SWITCHBOARD: RELEASE]"
                )
            else:
                out.append("[SWITCHBOARD: RELEASE]")
        return out


_TEXT_CALL_RE = re.compile(
    r"<(larkos_[a-z_]+)\s+([^>]*?)/?>", re.DOTALL
)


def _parse_text_tool_calls(content: str) -> list:
    """
    Dec 27 2026: the upstream model sometimes writes a tool call as
    literal text in the message body (e.g. <larkos_wm_workspace
    op="retrieve" query="...">) instead of emitting a real OpenAI
    tool_call. The loop then sees no tool_calls, nothing executes
    and the raw XML lands in the chat. Convert those text-call
    blocks into real tool-call objects so the loop executes them.
    key="value" attributes only; JSON-ish values tolerated.
    """
    calls = []
    for m in _TEXT_CALL_RE.finditer(content or ""):
        name, attr_src = m.group(1), m.group(2)
        args: dict = {}
        for kv in re.finditer(
            r"(\w+)\s*=\s*(\"([^\"]*)\"|'([^']*)'|\S+)",
            attr_src or "",
        ):
            key = kv.group(1)
            val = kv.group(3) if kv.group(3) is not None else (
                kv.group(4) if kv.group(4) is not None else kv.group(2)
            )
            try:
                args[key] = json.loads(val)
            except (json.JSONDecodeError, TypeError):
                args[key] = val
        calls.append(
            {
                "id": "textcall_" + uuid.uuid4().hex[:12],
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
    return calls


def _upstream_completion(
    convo: list[dict], control, tools=None, model=None
):
    kwargs = {
        "model": model or _UPSTREAM_MODEL,
        "messages": convo,
        "timeout": _bounded_timeout(_UPSTREAM_TIMEOUT_S, control),
    }
    if tools is not None:
        kwargs["tools"] = tools
    if _UPSTREAM_MAX_TOKENS > 0:
        kwargs["max_tokens"] = _UPSTREAM_MAX_TOKENS
    if _UPSTREAM_REASONING_MAX_TOKENS > 0:
        kwargs["extra_body"] = {
            "reasoning": {
                "max_tokens": _UPSTREAM_REASONING_MAX_TOKENS
            }
        }
    return _upstream().chat.completions.create(**kwargs)


def _run_tool_loop(
    messages: list[dict],
    autonomous: bool = False,
    run_id: str = "",
    control=None,
) -> dict:
    """
    Drives the upstream LLM: recall-injected system message + the
    caller's messages + the full tool registry. larkos_* tool calls
    execute against the real service and feed back into the loop;
    larkos_extend_budget is intercepted here instead - it is loop
    state, not a service call. Calls for registered external tools
    are NOT executed here: the completion is returned verbatim
    (finish_reason "tool_calls") and the client runs them,
    OpenAI-protocol style. Returns the final upstream completion.

    Budget: one round = one upstream call, no matter how many tool
    calls it batches. The model extends its own budget with a
    logged reason up to the hard ceiling; when the budget runs low
    a nudge tells it to finalize (memorize partial state, then
    answer), so hitting the cap checkpoints work instead of
    dropping it mid-decomposition.

    Self-prompting (LARKOS_SELF_PROMPT=1): larkos_self_prompt is
    intercepted here like larkos_extend_budget. A granted
    "continue" injects the model's own follow-up as a synthetic
    user message and the loop keeps going - the continuation is
    one more upstream round and is counted, so the accounting
    stays honest. Two independent ceilings: extend_budget buys
    rounds, never continuations. On top of the round budget the
    controller enforces a wall-clock deadline (checked top of
    loop) and a token cap (fed from resp.usage, rough chars/4
    fallback) per request. autonomous=True marks a session the
    daemon started from a queued follow-up: tighter policy plus an
    autonomy preamble in the system message.
    """
    if control is None:
        control = _RequestControl(_REQUEST_TIMEOUT_S)
    control.check()
    try:
        _capture_incoming_images(messages, control=control)
    except Exception as _img_err:  # pragma: no cover - degrade only
        _log.warning("image adapter failed: %s", _img_err)
    policy = _SELF_PROMPT_POLICY
    if autonomous:
        policy = policy.autonomous()
    controller = None
    if policy.enabled:
        controller = SelfPromptController(
            policy,
            mode="autonomous" if autonomous else "interactive",
            run_id=run_id,
        )
    turn_id = run_id or uuid.uuid4().hex[:16]
    sb = _Switchboard(messages, turn_id, control)
    convo = [_system_message(messages, autonomous)] + list(messages)
    handshake = sb.start_handshake()
    if handshake is not None:
        convo.append({"role": "system", "content": handshake})
    tools = _get_tools() + [_EXTEND_BUDGET_TOOL]
    if policy.enabled:
        tools = tools + [_SELF_PROMPT_TOOL]
    registered = {
        t.get("function", {}).get("name") for t in tools
    }
    budget = _RoundBudget(_MAX_TOOL_ROUNDS, _HARD_ROUND_CEILING)
    nudged = False
    stop_reason = "budget"

    def _finish(resp):
        marks = sb.markers()
        if marks:
            msg = resp.choices[0].message
            text = msg.content or ""
            msg.content = (
                (text + "\n\n" if text else "") + "\n\n".join(marks)
            )
        resp.larkos_voice_model = sb.model()
        return resp

    def _call(tools=None):
        try:
            return _upstream_completion(
                convo, control, tools=tools, model=sb.model()
            )
        except (_RequestCancelled, _RequestDeadline):
            raise
        except Exception as e:
            if sb.voice != "strong":
                raise
            sb.fail_open(e)
            convo.append({
                "role": "system",
                "content": (
                    "[switchboard] The strong voice is unavailable; "
                    "the daily voice continues this task. Finalize "
                    "with what you have."
                ),
            })
            return _upstream_completion(
                convo, control, tools=tools, model=_UPSTREAM_MODEL
            )

    while budget.left > 0:
        control.check()
        if controller and controller.deadline_passed():
            # self-prompt wall clock: stop honoring continuations
            # and take the same forced-finalize path as an
            # exhausted round budget
            stop_reason = "deadline"
            break
        budget.spend()
        if not nudged and budget.left + 1 <= _NUDGE_ROUNDS_LEFT:
            nudge = (
                f"[larkos budget] {budget.left + 1} tool "
                "rounds left in this request, then a plain "
                "answer is forced. Use them to finalize: "
                "memorize the partial state worth keeping, "
                "then answer. If the task genuinely needs "
                "more serial steps, call larkos_extend_budget "
                "with a reason."
            )
            if controller:
                nudge += (
                    " Self-prompt budget: "
                    f"{controller.state.tokens_used}"
                    f"/{controller.policy.token_cap} tokens, "
                    f"{controller.state.chain_used}"
                    f"/{controller.policy.max_chain} "
                    "continuations used."
                )
            convo.append({
                "role": "system",
                "content": nudge,
            })
            nudged = True
        resp = _call(tools)
        if controller:
            controller.add_usage(resp, convo)
        msg = resp.choices[0].message
        # rescue: literal text tool calls -> real tool calls
        _rescued = _parse_text_tool_calls(msg.content or "")
        if _rescued and not msg.tool_calls:
            import openai as _oa
            msg.tool_calls = [
                _oa.types.chat.chat_completion_message_tool_call
                .ChatCompletionMessageToolCall(
                    id=tc["id"],
                    type="function",
                    function=_oa.types.chat.chat_completion_message_tool_call
                    .Function(
                        name=tc["function"]["name"],
                        arguments=tc["function"]["arguments"],
                    ),
                )
                for tc in _rescued
            ]
            msg.content = _TEXT_CALL_RE.sub("", msg.content or "")
        if not msg.tool_calls:
            control.check()
            return _finish(resp)
        native = [
            tc for tc in msg.tool_calls
            if tc.function.name.startswith("larkos_")
        ]
        external = [
            tc for tc in msg.tool_calls
            if not tc.function.name.startswith("larkos_")
        ]
        # registered external calls ride back to the client; names
        # that exist nowhere get an error fed into the loop so the
        # model self-corrects instead of stalling the client
        pending = [
            tc for tc in external if tc.function.name in registered
        ]
        unknown = [
            tc for tc in external
            if tc.function.name not in registered
        ]
        if pending and (native or unknown):
            # Never leak server-executed tool calls into the client
            # batch.  The old path executed native calls, discarded
            # their results with this request, and then returned the
            # same native calls to Open WebUI as if it owned them.
            # That both duplicated side effects and rebuilt an
            # incomplete transcript on the next POST.  Defer the
            # non-client calls unexecuted; the continuation can
            # reissue them in a pure-native round after the external
            # result arrives.
            deferred = native + unknown
            msg.tool_calls = pending
            replay = [
                {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                }
                for tc in deferred
            ]
            note = (
                "[larkos frontend] This round also requested tools "
                "that cannot be executed by the client. They were "
                "NOT executed and were removed from the client batch "
                "to keep the tool-call protocol consistent. After "
                "the client tool result, reissue any still-needed "
                "native calls separately; unknown calls will receive "
                "an error. Deferred calls:\n"
                + json.dumps(replay)
            )
            msg.content = (
                (msg.content + "\n\n" if msg.content else "") + note
            )
            return _finish(resp)
        convo.append({
            "role":       "assistant",
            "content":    msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ],
        })
        native_calls = []
        for tc in native:
            try:
                args = json.loads(tc.function.arguments or "{}")
                if not isinstance(args, dict):
                    args = {}
            except json.JSONDecodeError:
                args = {}
            native_calls.append((tc, args))
        service_calls = [
            (tc, args) for tc, args in native_calls
            if tc.function.name not in (
                "larkos_extend_budget", "larkos_self_prompt",
                "larkos_switchboard",
            )
        ]
        follow_up = None
        switch_injection = None
        with ThreadPoolExecutor(
            max_workers=min(
                _MAX_PARALLEL_TOOLS, len(service_calls) or 1
            )
        ) as executor:
            futures = {
                tc.id:                 executor.submit(
                    _execute_tool, tc.function.name, args, control
                )
                for tc, args in service_calls
            }
            for tc, args in native_calls:
                if tc.function.name == "larkos_extend_budget":
                    result = budget.extend(args)
                    if result.get("granted"):
                        # fresh headroom: the next low-budget
                        # approach should nudge again
                        nudged = False
                elif tc.function.name == "larkos_switchboard":
                    result, switch_injection = sb.handle(args)
                elif (
                    tc.function.name == "larkos_self_prompt"
                    and controller
                ):
                    if pending:
                        # mixed-round rule: on a pending-tools return
                        # the transcript is rebuilt from the client's
                        # re-POST and this process's internal convo -
                        # including any synthetic continuation - is
                        # discarded, so a self-prompt cannot ride along
                        result = {
                            "action": "deny",
                            "error": (
                                "self-prompt only in pure-native "
                                "rounds - this message also calls "
                                "client-executed tools, so the round "
                                "is handed back to the client and "
                                "this request's state is discarded. "
                                "Re-emit larkos_self_prompt after "
                                "the client returns."
                            ),
                        }
                    else:
                        result, follow_up = _apply_self_prompt(
                            controller, args
                        )
                elif tc.id in futures:
                    result = futures[tc.id].result()
                else:
                    result = _execute_tool(
                        tc.function.name, args, control
                    )
                blob = json.dumps(result, default=str)
                if len(blob) > _TOOL_RESULT_MAX:
                    # truncate as valid JSON: keep it a plain string
                    blob = json.dumps(
                        {"truncated": blob[:_TOOL_RESULT_MAX]}
                    )
                convo.append({
                    "role":         "tool",
                    "tool_call_id": tc.id,
                    "content":      blob,
                })
        for tc in unknown:
            convo.append({
                "role":         "tool",
                "tool_call_id": tc.id,
                "content":      json.dumps(
                    {"error":
                     f"unknown tool: {tc.function.name}"}
                ),
            })
        if switch_injection is not None:
            convo.append({
                "role": "system",
                "content": switch_injection,
            })
        control.check()
        if pending:
            # Pure-client batch: yield to Open WebUI. Mixed batches
            # were split before any native execution above, so this
            # request never discards a native result or asks the
            # client to execute a server-owned larkos_* call.
            return _finish(resp)
        if follow_up is not None:
            # granted continuation: the model's own follow-up
            # enters as the next user message, after this round's
            # tool results, and the loop keeps answering it
            convo.append({
                "role": "user",
                "content": follow_up,
            })
        # pure-native (or self-corrected) round: loop again with
        # the tool results in place
    # budget or deadline exhausted: force a plain answer, but
    # announce it so the model wraps up instead of being cut off
    # mid-thought
    if stop_reason == "deadline":
        final_note = (
            "[larkos self-prompt] Wall-clock deadline for this "
            "request passed, tools are disabled. Give the best "
            "final answer from the conversation and state plainly "
            "which part of the task remains unfinished."
        )
    else:
        final_note = (
            "[larkos budget] Round budget exhausted, tools are "
            "disabled for this request. Give the best final "
            "answer from the conversation and state plainly "
            "which part of the task remains unfinished."
        )
    convo.append({
        "role": "system",
        "content": final_note,
    })
    return _finish(_call())


def _consume_task_result(task: asyncio.Task) -> None:
    with suppress(asyncio.CancelledError):
        task.exception()


async def _watch_disconnect(req: Request, control) -> None:
    while True:
        if await req.is_disconnected():
            control.cancelled.set()
            _log.info("client disconnected; stopping tool loop")
            return
        await asyncio.sleep(_DISCONNECT_POLL_S)


def _completion_id() -> str:
    return "chatcmpl-larkos-" + uuid.uuid4().hex[:24]


@app.get("/v1/models")
def list_models() -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id":       "larkos",
                "object":   "model",
                "created":  int(time.time()),
                "owned_by": "larkos-frontend",
                "serving":  _UPSTREAM_MODEL,
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    body = await req.json()
    messages = body.get("messages") or []
    model = body.get("model") or "larkos"
    want_stream = bool(body.get("stream", False))
    # non-standard flags, set by selfprompt_daemon.py: an
    # autonomous session was started by the model's own queued
    # follow-up and runs under a tighter policy
    autonomous = bool(body.get("larkos_autonomous", False))
    run_id = str(body.get("larkos_run_id") or "")

    if not messages:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": "messages is required",
                    "type": "invalid_request_error",
                }
            },
        )

    control = _RequestControl(_REQUEST_TIMEOUT_S)
    worker = asyncio.create_task(asyncio.to_thread(
        _run_tool_loop,
        messages,
        autonomous=autonomous,
        run_id=run_id,
        control=control,
    ))
    watcher = asyncio.create_task(_watch_disconnect(req, control))
    try:
        # Bound the await itself, not just the worker's cooperative
        # control.check() calls.  Without this timeout a worker stuck
        # in an extension, SDK or executor shutdown keeps the HTTP
        # request pending forever despite control.deadline expiring.
        done, _ = await asyncio.wait(
            {worker, watcher},
            timeout=control.remaining(),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if worker not in done:
            # A Python thread cannot be killed safely.  Detach it,
            # prevent any further tool rounds where possible, and
            # consume its eventual exception; most importantly, do
            # not keep the client response hostage to that thread.
            worker.add_done_callback(_consume_task_result)
            if control.cancelled.is_set():
                return JSONResponse(status_code=499, content=None)
            control.cancelled.set()
            raise _RequestDeadline()
        resp = await worker
        control.check()
    except asyncio.CancelledError:
        control.cancelled.set()
        worker.add_done_callback(_consume_task_result)
        raise
    except _RequestCancelled:
        return JSONResponse(status_code=499, content=None)
    except _RequestDeadline:
        return JSONResponse(
            status_code=504,
            content={
                "error": {
                    "message": "frontend request deadline exceeded",
                    "type": "request_deadline_exceeded",
                }
            },
        )
    except Exception as e:
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "message": (
                        f"upstream call failed: "
                        f"{type(e).__name__}: {e}"
                    ),
                    "type": "upstream_error",
                }
            },
        )
    finally:
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher

    final = resp.choices[0].message
    created = int(time.time())
    cid = _completion_id()
    tool_calls = [
        {
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            },
        }
        for tc in (getattr(final, "tool_calls", None) or [])
    ]
    pending_names = [tc["function"]["name"] for tc in tool_calls]
    finish = "tool_calls" if tool_calls else "stop"

    if want_stream:
        # tool rounds ran to completion internally (a tool loop
        # cannot be passed through mid-stream), so we replay the
        # final answer as a well-formed SSE sequence. Pending
        # external tool calls are streamed as full tool_call
        # deltas so Open WebUI's interception picks them up.
        def sse():
            def chunk(delta, finish=None, usage=None):
                d = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": finish,
                        }
                    ],
                }
                if usage is not None:
                    d["usage"] = usage
                return (
                    "data: " + json.dumps(d, default=str) + "\n\n"
                )

            yield chunk({"role": "assistant", "content": ""})
            text = final.content or ""
            step = 64
            for i in range(0, len(text), step):
                yield chunk({"content": text[i:i + step]})
            for i, tc in enumerate(tool_calls):
                yield chunk({"tool_calls": [dict(tc, index=i)]})
            yield chunk(
                {}, finish=finish,
                usage=getattr(resp, "usage", None)
                and resp.usage.model_dump(),
            )
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            sse(), media_type="text/event-stream",
        )

    message = {"role": "assistant", "content": final.content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    usage = getattr(resp, "usage", None)
    payload = {
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish,
            }
        ],
        "usage": (
            usage.model_dump() if usage is not None else None
        ),
        "larkos_upstream_model": getattr(
            resp, "larkos_voice_model", _UPSTREAM_MODEL
        ),
    }
    if tool_calls:
        return JSONResponse(
            content=payload,
            headers={
                "X-Larkos-Pending-Tools": ",".join(pending_names)
            },
        )
    return payload


@app.get("/")
def index() -> dict:
    return {
        "service": "Larkos OpenAI Frontend",
        "upstream_model": _UPSTREAM_MODEL,
        "upstream_base_url": _UPSTREAM_BASE_URL,
        "switchboard": {
            "strong_model": _STRONG_MODEL,
            "routes_file": _ROUTES_FILE,
        },
        "endpoints": [
            "POST /v1/chat/completions",
            "GET  /v1/models",
        ],
        "run": (
            "uvicorn larkos_openai_frontend:app "
            "--host 127.0.0.1 --port 8421 --workers 1"
        ),
        "note": (
            "any OpenAI client works: point base_url at "
            "http://127.0.0.1:8421/v1, model name is ignored. "
            "larkos_* tools execute here, registered external "
            "tools come back as tool_calls for the client to run"
        ),
        "self_prompt": {
            "enabled": _SELF_PROMPT_POLICY.enabled,
            "max_chain": _SELF_PROMPT_POLICY.max_chain,
            "kill_switch": _SELF_PROMPT_POLICY.kill_switch,
            "paused": os.path.exists(
                _SELF_PROMPT_POLICY.kill_switch
            ),
        },
    }
