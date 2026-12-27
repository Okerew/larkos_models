"""FastAPI wrapper around modules/memory_service.py - the layer that
lets any LLM use Larkos as a persistent memory substrate.

Run from the project root (paths in the service are relative):
    uvicorn larkos_api:app --host 127.0.0.1 --port 8420 --workers 1

Exactly one worker: the C backend is a ctypes .so singleton and the
service serialises every call behind one lock, so extra workers would
each build their own copy of the model stack and fight over the same
state files. Handlers are sync on purpose - FastAPI runs them in its
threadpool and the service lock does the serialising.
"""

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from modules.memory_service import get_service
from modules.organ_state import OrganError


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the whole model stack at server start, not on the first
    # request, so callers never eat the load latency and we crash
    # early if the checkpoint is missing.
    get_service()
    _load_external_tools()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Larkos LLM Memory",
    description=(
        "Persistent hierarchical memory for any LLM: memorize, "
        "recall, consistency-check, infer and incremental train, "
        "backed by the real Larkos C-side memory tiers (short / "
        "medium / long term), the text journal and the actual "
        "training loop."
    ),
)

_API_KEY = os.environ.get("LARKOS_API_KEY", "")


@app.middleware("http")
async def _require_api_key(request: Request, call_next):
    if _API_KEY:
        supplied = request.headers.get("X-LARKOS-API-KEY", "")
        if supplied != _API_KEY:
            return JSONResponse(
                {"detail": "missing or invalid LARKOS_API_KEY"},
                status_code=401,
            )
    return await call_next(request)


class MemorizeRequest(BaseModel):
    text: str = Field(..., min_length=1)


class RecallRequest(BaseModel):
    query: str
    top_k: int = Field(3, ge=1, le=20)
    mode: str = Field(
        "embedding",
        description='"embedding" (semantic) or "state"',
    )
    tier: str | None = Field(
        None,
        description=(
            'optional tier filter: "short_term", "medium_term" '
            'or "long_term"'
        ),
    )


class ConsistencyRequest(BaseModel):
    claim: str
    top_k: int = Field(3, ge=1, le=20)


class InferRequest(BaseModel):
    text: str
    steps: int = Field(1, ge=1, le=10)


class TrainRequest(BaseModel):
    texts: list[str] = Field(
        ..., description="training texts, one is consumed per epoch "
        "until the sample pool fills"
    )
    epochs: int = Field(
        1, ge=1, description="keep this small (1-3), each epoch is "
        "a full forward/backward over the whole stack"
    )


class WMRequest(BaseModel):
    op: str = Field(
        ...,
        description="allocate | retrieve | write | link | transform "
                    "| simulate | validate | commit | discard "
                    "| replay | status",
    )
    workspace_id: int | None = None
    kind: str | None = Field(
        None, description='"session", "global" or "task" (allocate)'
    )
    query: str | None = None
    label: str | None = None
    labels: list[str] | None = None
    text: str | None = None
    vector: list[float] | None = None
    target_text: str | None = None
    target_vector: list[float] | None = None
    importance: float | None = Field(None, ge=0.0, le=1.0)
    alpha: float | None = Field(None, ge=0.0, le=1.0)
    k: int | None = Field(None, ge=1, le=64)
    a: str | None = None
    b: str | None = None
    link_type: str | None = None
    weight: float | None = None
    scenario_hint: str | None = None
    n_outcomes: int | None = Field(None, ge=1, le=10)
class OrganRequest(BaseModel):
    """One opcode-dispatched read/act surface over the C-side
    subsystem organs (emotions, affect, motivation, goals, identity,
    metacognition, consolidation). See the tool schema for per-op
    parameters; the organ enforces its own write-ahead contract."""

    op: str = Field(
        ...,
        description="sense | error | feel | drive | goals | identity "
                    "| meta | consolidation | journal",
    )
    # sense
    text: str | None = Field(
        None, description="driver sentence for sense/error steps"
    )
    steps: int | None = Field(None, ge=1, le=10)
    log: bool | None = Field(
        None, description="sense: promote the readout to a full "
        "experience entry (tiered memory) instead of a ledger line"
    )
    full: bool | None = Field(
        None, description="sense: include the full 1024-d fused_cog "
        "vector, not just stats"
    )
    # error
    # (uses text)
    # feel
    action: str | None = Field(
        None, description="feel: read (default) | trigger | verify "
        "(identity); goals: list (default) | add"
    )
    emotion_type: int | None = Field(
        None, ge=0, le=7, description="feel trigger: 0..7"
    )
    strength: float | None = Field(None, gt=0.0, le=1.0)
    # drive
    performance_delta: float | None = None
    novelty: float | None = None
    task_difficulty: float | None = None
    # goals
    description: str | None = None
    priority: float | None = Field(None, ge=0.0, le=1.0)
    # consolidation / journal
    limit: int | None = Field(None, ge=1, le=100)


def _organ_params(req: OrganRequest) -> dict:
    return {
        k: v
        for k, v in req.model_dump().items()
        if v is not None
    }


class HygieneTimestampRequest(BaseModel):
    timestamp: int


class HygieneLocateRequest(HygieneTimestampRequest):
    pass


class HygieneRequest(BaseModel):
    timestamp: int
    vector: list[float]


    mode: str | None = Field(
        None, description='"default", "creative" or "maintenance" '
        "(commit blend)"
    )
    from_step: int | None = Field(None, ge=0)
    limit: int | None = Field(None, ge=1, le=256)


@app.post("/memorize")
def memorize(req: MemorizeRequest) -> dict:
    return get_service().memorize(req.text)


@app.post("/recall")
def recall(req: RecallRequest) -> dict:
    res = get_service().recall_with_stats(
        req.query, top_k=req.top_k, mode=req.mode, tier=req.tier
    )
    return {"query": req.query, **res}


@app.post("/check_consistency")
def check_consistency(req: ConsistencyRequest) -> dict:
    return get_service().check_consistency(req.claim, top_k=req.top_k)


class DedupeRequest(BaseModel):
    dry_run: bool = False


@app.post("/memory/verify")
def memory_verify() -> dict:
    # re-embed journal texts and compare against slot vectors:
    # upgrades post-reload possible_mismatch joins it can prove
    return get_service().verify_joins()


@app.post("/admin/dedupe")
def admin_dedupe(req: DedupeRequest) -> dict:
    # collapse legacy same-template twins (same sentence, other
    # date) onto the newest copy; dry_run=true only reports
    return get_service().dedupe_templates(dry_run=req.dry_run)


@app.post("/memory/hygiene/locate")
def hygiene_locate(req: HygieneLocateRequest) -> dict:
    return get_service().hygiene_locate(req.timestamp)


@app.post("/memory/hygiene/reencode")
def hygiene_reencode(req: HygieneRequest) -> dict:
    return get_service().hygiene_reencode(req.timestamp, req.vector)


@app.post("/memory/hygiene/remove")
def hygiene_remove(req: HygieneTimestampRequest) -> dict:
    return get_service().hygiene_remove(req.timestamp)


@app.post("/infer")
def infer(req: InferRequest) -> dict:
    return get_service().infer(req.text, steps=req.steps)


@app.post("/train")
def train(req: TrainRequest) -> dict:
    return get_service().train(req.texts, epochs=req.epochs)


@app.get("/memory/status")
def memory_status() -> dict:
    res = get_service().memory_status()
    from modules.memory_journal import entry_count
    res["journal_entries"] = entry_count()
    return res


@app.post("/wm/workspace")
def wm_workspace(req: WMRequest) -> dict:
    params = req.model_dump(exclude_none=True)
    op = params.pop("op")
    return get_service().wm_workspace(op, **params)


@app.get("/wm/status")
def wm_status() -> dict:
    return get_service().wm_status()


class JournalRecordRequest(BaseModel):
    text: str = Field(..., min_length=1)


@app.post("/journal/record")
def journal_record(req: JournalRecordRequest) -> dict:
    # generic journal append for infrastructure beside the service
    # (switchboard mode changes); no routing logic lives here
    return get_service().journal_record(req.text)


class VisionRequest(BaseModel):
    """Vision organ: capture, search (text or image), forget,
    reindex, status. Level-0 perception only - frozen encoder plus
    the proven memorize path; never trains (see VISION_PLAN.md)."""

    action: str = Field(
        "capture",
        description="capture | search | forget | reindex | status",
    )
    source: str | None = Field(
        None,
        description="capture: image path, http(s)/data: URL, or a "
                    "base64 data: URL of the image itself",
    )
    query: str | None = Field(
        None, description="search: cross-modal text query (CLIP text "
                          "tower)"
    )
    image: str | None = Field(
        None, description="search: query image (path/URL/data URL) "
                          "for image-to-image search"
    )
    caption: str | None = Field(
        None, description="capture: explicit caption; omit to "
                          "auto-caption via the upstream vision "
                          "model"
    )
    tag: str | None = Field(None, description="optional tag/group")
    do_caption: bool = Field(
        True, description="capture: run the upstream captioner when "
                          "no caption is given"
    )
    top_k: int = Field(5, description="search: hits to return")
    sha256: str | None = Field(
        None, description="forget: hash of the image to drop"
    )
    directory: str | None = Field(
        None, description="alternate index directory (tests)"
    )


@app.post("/vision")
def vision(req: VisionRequest) -> dict:
    body = (req.model_dump() if hasattr(req, 'model_dump')
             else req.dict())
    return get_service().vision(body)


@app.post("/organ")
def organ(req: OrganRequest) -> dict:
    svc = get_service()
    with svc.lock:
        return svc.organ.dispatch(_organ_params(req))


_NATIVE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "larkos_vision",
            "description": (
                "Vision organ (Level-0 perception, never trains): "
                "capture an image into persistent memory - encodes "
                "it with a frozen CLIP-class model into a sidecar "
                "index, stores a stable local copy, auto-captions "
                "it via the upstream vision model, and memorizes "
                "the caption on the proven text path (C-side tiers "
                "+ journal). search: cross-modal retrieval by text "
                "query or by another image (image=...), hits carry "
                "captions and their memory steps. forget drops one "
                "sidecar row by sha256; reindex re-encodes all "
                "stored images after an encoder swap; status "
                "reports the index. Capture accepts a path, an "
                "http(s) URL, or a base64 data: URL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "capture (default) | search "
                            "| forget | reindex | status",
                    },
                    "source": {
                        "type": "string",
                        "description": "capture: image path, http(s) "
                            "URL, or data: URL (base64)",
                    },
                    "query": {
                        "type": "string",
                        "description": "search: text query for "
                            "cross-modal text->image search",
                    },
                    "image": {
                        "type": "string",
                        "description": "search: query image path/"
                            "URL/data: URL for image->image search",
                    },
                    "caption": {
                        "type": "string",
                        "description": "capture: explicit caption; "
                            "omit to auto-caption upstream",
                    },
                    "tag": {
                        "type": "string",
                        "description": "optional tag/group label "
                            "for capture, or search filter",
                    },
                    "do_caption": {
                        "type": "boolean",
                        "description": "capture: run the auto-"
                            "captioner when no caption given "
                            "(default true)",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "search: hits to return, "
                            "default 5",
                    },
                    "sha256": {
                        "type": "string",
                        "description": "forget: hash of the image "
                            "to drop from the sidecar index",
                    },
                    "directory": {
                        "type": "string",
                        "description": "alternate index directory "
                            "(rarely needed)",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "larkos_organ",
            "description": (
                "Direct read/act surface over the Larkos subsystem "
                "organs, opcode-dispatched. ops: sense (paired infer "
                "+ raw fused vector + full emotional/affective state "
                "- valence, resonance, emotional debt, attractors), "
                "error (prediction delta between the last two senses "
                "+ error_awareness), feel (read the affect system; "
                "trigger an emotion - the ONE owned write, journaled "
                "write-ahead and graded after), drive (novelty, "
                "curiosity, achievement - the intrinsic motivation "
                "organ), goals (read; add journals then adds), "
                "identity (identity state + generated reflection), "
                "meta (metacognition, dynamic params, network "
                "stability), consolidation (tier dynamics + journal "
                "tail, read-only), journal (the organ's own ledger "
                "entries). Every op lands in the memory journal "
                "before it acts. train, reencode and memory_remove "
                "are deliberately NOT here - they stay with the "
                "user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "description": "sense | error | feel | drive "
                            "| goals | identity | meta | "
                            "consolidation | journal",
                    },
                    "text": {
                        "type": "string",
                        "description": "driver sentence for sense / "
                            "error",
                    },
                    "steps": {
                        "type": "integer",
                        "description": "sense: forward steps, 1-10, "
                            "default 1",
                    },
                    "log": {
                        "type": "boolean",
                        "description": "sense: promote the readout "
                            "to a full tiered memory entry",
                    },
                    "full": {
                        "type": "boolean",
                        "description": "sense: include the full "
                            "1024-d fused_cog vector",
                    },
                    "action": {
                        "type": "string",
                        "description": "feel: read (default) or "
                            "trigger; identity: verify; goals: list "
                            "(default) or add",
                    },
                    "emotion_type": {
                        "type": "integer",
                        "description": "feel trigger: emotion index "
                            "0-7",
                    },
                    "strength": {
                        "type": "number",
                        "description": "feel trigger: 0-1",
                    },
                    "performance_delta": {
                        "type": "number",
                        "description": "drive update: performance "
                            "delta",
                    },
                    "novelty": {
                        "type": "number",
                        "description": "drive update: novelty",
                    },
                    "task_difficulty": {
                        "type": "number",
                        "description": "drive update: difficulty",
                    },
                    "description": {
                        "type": "string",
                        "description": "goals add: goal text",
                    },
                    "priority": {
                        "type": "number",
                        "description": "goals add: 0-1 priority",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "consolidation / journal: "
                            "entries to return",
                    },
                },
                "required": ["op"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "larkos_memorize",
            "description": (
                "Store a fact or experience in Larkos persistent "
                "memory. Write it as ONE plain self-contained "
                "sentence about ONE topic; recall matches by "
                "meaning, not keywords. If nearly the same text is "
                "already stored, the response includes duplicate_of "
                "(original step and similarity) - the new entry is "
                "written anyway, so prefer checking before "
                "memorizing the same fact twice. If a same-template "
                "copy with a different date exists, the response "
                "includes supersedes and the old entry stops "
                "surfacing in recall."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The fact to remember",
                    },
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "larkos_recall",
            "description": (
                "Search persistent memory for entries related to a "
                "query. Candidates are picked by cosine, then "
                "reranked by similarity + recency + importance, so "
                "fresh evidence outranks old template twins. "
                "Returns matches with similarity, composite score, "
                "tier (short/medium/long term), importance, age "
                "(wall-clock), text and text_provenance "
                "('journal' = text stored with the entry, "
                "'journal (verified)' = post-reload join confirmed "
                "by vector agreement, "
                "'possible_mismatch' = text/tier attached by an "
                "integer-key join that could be wrong after a "
                "memory reload, 'placeholder' = no text recorded). "
                "Also reports how many entries were scanned and the "
                "best similarity, so an empty hit list distinguishes "
                "'nothing stored' from 'search missed'. mode "
                "'state' matches raw network snapshots, not text "
                "meaning (state-neighbors, not semantic matches) - "
                "use 'embedding' for meaning."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look for",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Matches to return, default 3",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["embedding", "state"],
                        "description": (
                            "embedding = semantic (default), "
                            "state = C-side snapshot similarity"
                        ),
                    },
                    "tier": {
                        "type": "string",
                        "enum": [
                            "short_term", "medium_term", "long_term",
                        ],
                        "description": "Optional tier filter",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "larkos_check_consistency",
            "description": (
                "Check whether a claim is consistent with what "
                "Larkos already remembers. Verdicts: supported / "
                "related / unsupported / no_memory / "
                "contradicted_by_newer, plus supporting_hits / "
                "related_hits counts over the whole top_k, not just "
                "the best match. contradicted_by_newer means a "
                "same-template memory carries a LATER date than "
                "the claim (newer_hits attached) - prefer the newer "
                "date. Otherwise the tool judges similarity to "
                "stored memory, not truth."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "claim": {
                        "type": "string",
                        "description": "The claim to check",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Matches to inspect, default 3",
                    },
                },
                "required": ["claim"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "larkos_infer",
            "description": (
                "Run the Larkos model forward on a text and get its "
                "text readout plus fused-vector stats."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Driver sentence",
                    },
                    "steps": {
                        "type": "integer",
                        "description": "Forward steps, default 1",
                    },
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "larkos_train",
            "description": (
                "Incrementally train Larkos on the given texts, "
                "resuming from the current checkpoint while KEEPING "
                "all existing memories (journal is extended, not "
                "reset; a backup of the previous state lands in "
                "backups/). Keep epochs small (1-3): each epoch is "
                "a full forward/backward pass over the whole stack "
                "(GPT-2 + MiniLM + GAT) and can take a while."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "texts": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Training texts, a few short paragraphs; "
                            "one is consumed per epoch until the "
                            "sample pool fills"
                        ),
                    },
                    "epochs": {
                        "type": "integer",
                        "description": "Default 1, keep 1-3",
                    },
                },
                "required": ["texts"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "larkos_memory_status",
            "description": (
                "Report memory tier counts, journal size, how many "
                "memory entries actually have journal text "
                "(entries_with_text - a low number means the "
                "journal/memory pairing is broken), how many "
                "journal texts have no live tier slot "
                "(journal_only_entries) and the highest-importance "
                "entries with their texts. "
                "Served by GET /memory/status (no request body)."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "larkos_memory_locate",
            "description": (
                "List every memory slot carrying a timestamp key across "
                "the short/medium/long-term tiers. Duplicates are legal "
                "after training reloads and are all reported, never "
                "guessed around. Use it before reencode/remove to see "
                "which tiers and indices a step occupies. Each hit has "
                "tier, index and importance."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "timestamp": {
                        "type": "integer",
                        "description": (
                            "The step/timestamp key returned by recall"
                        ),
                    },
                },
                "required": ["timestamp"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "larkos_memory_reencode",
            "description": (
                "Reconsolidate every memory slot carrying a timestamp: "
                "rewrites its vector in place and zeroes importance "
                "first, so the slot keeps its place in the tier but "
                "never inherits the old rank. The timestamp is "
                "preserved, same-slot rewrite with no append. The "
                "vector must contain finite floats; embeddings longer "
                "than 288 values are folded to the C-side 288-value "
                "space, and shorter vectors are rejected before any "
                "write. To restore weight, memorize corrected text as "
                "a fresh entry. Durable immediately (memory.bin is "
                "saved)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "timestamp": {
                        "type": "integer",
                        "description": (
                            "The step/timestamp key to rewrite"
                        ),
                    },
                    "vector": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": (
                            "Replacement vector or text embedding; "
                            "finite floats, folded down to 288 values "
                            "when longer"
                        ),
                    },
                },
                "required": ["timestamp", "vector"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "larkos_memory_remove",
            "description": (
                "Delete every memory slot carrying a timestamp from "
                "every tier, including duplicates. Shifts each tier "
                "array left so no holes remain, zeroes the vacated "
                "tail slot and decrements the tier size; flat-array "
                "bookkeeping is untouched. Durable immediately "
                "(memory.bin is saved). Use locate first when unsure "
                "what the key covers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "timestamp": {
                        "type": "integer",
                        "description": (
                            "The step/timestamp key to delete"
                        ),
                    },
                },
                "required": ["timestamp"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "larkos_wm_workspace",
            "description": (
                "Allocated working memory: a server-side scratchpad "
                "for tasks that need EXACT intermediate state across "
                "turns (board games, multi-step refactors, multi-hop "
                "research). One tool, opcode-dispatched via 'op'. "
                "Workspaces are sequential single-focus: session + "
                "global + at most 2 task workspaces; allocate(kind="
                "'task') is refused past the cap (the error lists "
                "the occupying task workspace ids) - commit or "
                "discard first. There is NO read op on purpose: use "
                "retrieve "
                "(workspace-local importance-weighted search that "
                "returns labels/scores, not vector dumps) or replay "
                "(re-derive slot history from step tags) instead of "
                "context dumping. Ops: allocate(kind, query?) -> "
                "workspace_id; retrieve(workspace_id, query, k?); "
                "write(workspace_id, label, text?, vector?, "
                "importance?) insert/overwrite one slot; transform("
                "workspace_id, label, target_text?|target_vector?, "
                "alpha?) lerp a slot toward a target (reframe "
                "without full rewrite, default alpha 0.5); link("
                "workspace_id, a, b, link_type?, weight?) sparse "
                "relation between two slots; simulate(workspace_id, "
                "scenario_hint?, n_outcomes?) run the imagination "
                "system and write back ranked candidate outcomes as "
                "sim_N slots; validate(workspace_id) self-reflection "
                "over slots - flags low-coherence/low-consistency/"
                "confabulated slots and auto-dereferences confabulated "
                "ones only when they carry no text (text-backed slots "
                "have journal provenance and are kept); "
                "commit(workspace_id, labels?, text?, mode?) EXPLICIT "
                "persistence of slots with importance >= 0.5 into "
                "long-term memory + journal text (mode: default 0.30 "
                "/ creative 0.15 / maintenance 0.50 context blend); "
                "a full commit (no labels filter) releases a task "
                "workspace, a partial one keeps it; "
                "discard(workspace_id, label?) drop one slot or the "
                "whole workspace; replay(workspace_id, from_step?) "
                "step-tagged slot history; status() pool overview."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": [
                            "allocate", "retrieve", "write", "link",
                            "transform", "simulate", "validate",
                            "commit", "discard", "replay", "status",
                        ],
                        "description": "Operation to run",
                    },
                    "workspace_id": {
                        "type": "integer",
                        "description":
                            "Required by every op except allocate "
                            "and status",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["session", "global", "task"],
                        "description":
                            "allocate: workspace kind, default task",
                    },
                    "query": {
                        "type": "string",
                        "description":
                            "allocate: seeds the context vector; "
                            "retrieve: workspace-local search text",
                    },
                    "label": {
                        "type": "string",
                        "description":
                            "write/transform: slot name; discard: "
                            "drop just this slot",
                    },
                    "labels": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description":
                            "commit: restrict to these slots "
                            "(default: all above importance floor)",
                    },
                    "text": {
                        "type": "string",
                        "description":
                            "write: slot content (embedded in the "
                            "shared journal vector space); commit: "
                            "optional journal text override",
                    },
                    "vector": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description":
                            "write: raw slot vector instead of text",
                    },
                    "target_text": {
                        "type": "string",
                        "description":
                            "transform: text to lerp the slot toward",
                    },
                    "target_vector": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description":
                            "transform: raw target vector",
                    },
                    "importance": {
                        "type": "number",
                        "description":
                            "write: 0..1, default 0.6; commit needs "
                            ">= 0.5",
                    },
                    "alpha": {
                        "type": "number",
                        "description":
                            "transform: lerp factor 0..1, default 0.5",
                    },
                    "k": {
                        "type": "integer",
                        "description": "retrieve: hits, default 5",
                    },
                    "a": {
                        "type": "string",
                        "description": "link: first slot label",
                    },
                    "b": {
                        "type": "string",
                        "description": "link: second slot label",
                    },
                    "link_type": {
                        "type": "string",
                        "description":
                            "link: relation name, e.g. threatens, "
                            "supports, causes",
                    },
                    "weight": {
                        "type": "number",
                        "description": "link: 0..1, default 0.5",
                    },
                    "scenario_hint": {
                        "type": "string",
                        "description":
                            "simulate: what to imagine, e.g. 'black "
                            "pushes d5'",
                    },
                    "n_outcomes": {
                        "type": "integer",
                        "description":
                            "simulate: outcome slots to write, "
                            "default 3",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["default", "creative", "maintenance"],
                        "description":
                            "commit: consolidation blend 0.30 / "
                            "0.15 / 0.50",
                    },
                    "from_step": {
                        "type": "integer",
                        "description":
                            "replay: only snapshots at/after this step",
                    },
                },
                "required": ["op"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "larkos_switchboard",
            "description": (
                "Dual-voice router: hand a genuinely hard task to "
                "the strong voice, or release it back to the daily "
                "voice. Executed by the frontend loop itself, not "
                "the memory service. Escalation is YOUR decision - "
                "no organ, threshold or regex triggers it. Before "
                "escalating: write the exact intermediate state to "
                "larkos_wm_workspace slots (importance >= 0.5), "
                "commit durable facts, then call action='escalate' "
                "with a one-clause reason, the workspace_id and a "
                "short consult letter (task, done, uncertain, why "
                "hard, what counts as done). The strong voice "
                "continues THIS request with the workspace and "
                "core rulings recalled, and stays until "
                "action='release' closes the hard subtask. The "
                "router appends the [SWITCHBOARD: ...] marker to "
                "the reply and journals the mode change - never "
                "write the marker yourself. The user can force "
                "voices with @hard / @easy. Escalate for "
                "difficulty, never for comfort; unnamed escalations "
                "are refused."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["escalate", "release"],
                        "description":
                            "escalate = strong voice takes over, "
                            "release = back to the daily voice",
                    },
                    "reason": {
                        "type": "string",
                        "description":
                            "One clause naming the difficulty "
                            "(required for escalate) or what closed "
                            "the hard subtask (release)",
                    },
                    "ws": {
                        "type": "integer",
                        "description":
                            "escalate: workspace_id holding the "
                            "exact intermediate state",
                    },
                    "letter": {
                        "type": "string",
                        "description":
                            "escalate: consult letter - task, what "
                            "is done, what is uncertain, why it is "
                            "hard, what would count as done. "
                            "Exactness lives in the slots, brevity "
                            "here",
                    },
                },
                "required": ["action", "reason"],
            },
        },
    },
]

_USAGE = (
    "Larkos is a persistent memory service. Each tool maps to an "
    "endpoint on this server: larkos_memorize, larkos_recall, "
    "larkos_check_consistency, larkos_infer and larkos_train are "
    "POST /<tool_name_without_prefix> with a JSON body built from "
    "the schema above; larkos_memory_status is GET /memory/status; "
    "larkos_wm_workspace is POST /wm/workspace with {op, ...}; "
    "larkos_vision is POST /vision {action, ...} - capture "
    "an image into memory (auto-caption + CLIP sidecar "
    "index), search it by text or image, forget/reindex "
    "the sidecar; Level-0 only, never trains; "
    "larkos_organ is POST /organ with {op, ...} over the C "
    "subsystem organs (sense, error, feel, drive, goals, identity, "
    "meta, consolidation, journal; feel action=trigger is the only "
    "organ write and is journaled write-ahead); "
    "larkos_memory_locate, larkos_memory_reencode and "
    "larkos_memory_remove are POST /memory/hygiene/<op> and act on "
    "tier slots by timestamp (locate before mutating; reencode "
    "zeroes importance, remove deletes every duplicate); "
    "this schema list is GET /tools. Memorize durable facts and "
    "context as they come up, recall before answering anything that "
    "depends on earlier information, and check_consistency before "
    "asserting that memory already supports a claim. Use "
    "wm_workspace for exact intermediate state within a task "
    "(positions, step-by-step plans) and commit its slots when the "
    "verdict is durable. larkos_switchboard is run by the frontend "
    "router, not this server: escalate a genuinely hard task to the "
    "strong voice (exact state in wm_workspace first, reason and ws "
    "required) and release when the hard subtask closes. Use train "
    "sparingly: it fine-tunes the live model on your texts (1-3 "
    "epochs; a backup of the previous state is kept in backups/). "
    "Batch independent calls: every tool call issued in one "
    "assistant message executes within the same round, so group "
    "several memorizes or recalls into one message instead of "
    "spreading them over turns. "
    "The service is single-user and localhost-only."
)


# External tool registry: OpenAI function schemas handed in by
# clients (e.g. an Open WebUI bridge tool). The frontend merges
# these with the native tools when building its tools= payload.
# Routing is exclusive and string-based: anything named larkos_*
# executes inside the larkos_api process, everything else registered
# here is passed through verbatim to the calling client.
_EXTERNAL_TOOLS: dict[str, dict] = {}
_TOOLS_FILE = Path(__file__).parent / "data" / "external_tools.json"
# Registry drift guard: entries older than this many seconds stop
# being served (re-registration refreshes updated_at). 0 disables
# expiry.
_TOOL_TTL = float(os.environ.get("LARKOS_TOOLS_TTL", "0"))


class ToolSpec(BaseModel):
    description: str = ""
    parameters: dict = Field(default_factory=dict)


class ToolsRegisterRequest(BaseModel):
    name: str = Field(..., min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    spec: ToolSpec


class ToolsUnregisterRequest(BaseModel):
    name: str


def _load_external_tools() -> None:
    try:
        raw = json.loads(_TOOLS_FILE.read_text())
    except (OSError, ValueError):
        return
    if isinstance(raw, dict):
        _EXTERNAL_TOOLS.update(raw)


def _save_external_tools() -> None:
    try:
        _TOOLS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _TOOLS_FILE.write_text(
            json.dumps(_EXTERNAL_TOOLS, indent=2)
        )
    except OSError:
        pass


def _live_external_tools() -> list[dict]:
    if _TOOL_TTL <= 0:
        return list(_EXTERNAL_TOOLS.values())
    cutoff = time.time() - _TOOL_TTL
    return [
        e for e in _EXTERNAL_TOOLS.values()
        if e.get("updated_at", 0) >= cutoff
    ]


@app.post("/tools/register")
def tools_register(req: ToolsRegisterRequest) -> dict:
    if req.name.startswith("larkos_"):
        return {
            "ok": False,
            "error": "the larkos_ prefix is reserved for native tools",
        }
    entry = {
        "type": "function",
        "function": {
            "name": req.name,
            "description": req.spec.description,
            "parameters": req.spec.parameters,
        },
        "version": (
            _EXTERNAL_TOOLS.get(req.name, {}).get("version", 0) + 1
        ),
        "updated_at": time.time(),
    }
    _EXTERNAL_TOOLS[req.name] = entry
    _save_external_tools()
    return {"ok": True, "name": req.name, "version": entry["version"]}


@app.post("/tools/unregister")
def tools_unregister(req: ToolsUnregisterRequest) -> dict:
    removed = _EXTERNAL_TOOLS.pop(req.name, None)
    if removed is not None:
        _save_external_tools()
    return {"ok": removed is not None, "name": req.name}


@app.get("/tools")
def tools() -> dict:
    return {
        "tools": _NATIVE_TOOLS + _live_external_tools(),
        "usage": _USAGE,
    }


@app.get("/tools/native")
def tools_native() -> dict:
    return {"tools": _NATIVE_TOOLS, "usage": _USAGE}


@app.get("/")
def index() -> dict:
    return {
        "service": "Larkos LLM Memory",
        "endpoints": [
            "POST /memorize          {text}",
            "POST /recall            {query, top_k, mode, tier}",
            "POST /check_consistency  {claim, top_k}",
            "POST /infer              {text, steps}",
            "POST /train              {texts: [...], epochs}",
            "GET  /memory/status",
            "POST /memory/hygiene/locate    {timestamp}",
            "POST /memory/hygiene/reencode  {timestamp, vector}",
            "POST /memory/hygiene/remove    {timestamp}",
            "POST /wm/workspace       {op, ...} allocated working memory",
            "GET  /wm/status          workspace pool overview",
            "POST /journal/record     {text} journal-only append",
            "POST /organ             {op, ...} subsystem organ read/act surface",
            "POST /vision            {action, ...} vision organ: capture/search/forget/reindex/status",
            "GET  /tools              native + external tool schemas",
            "GET  /tools/native       native tool schemas only",
            "POST /tools/register     {name, spec} upsert external tool",
            "POST /tools/unregister   {name}",
            "GET  /docs               Swagger UI",
        ],
        "run": (
            "uvicorn larkos_api:app --host 127.0.0.1 "
            "--port 8420 --workers 1 (from the project root)"
        ),
    }
