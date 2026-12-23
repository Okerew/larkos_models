"""Text journal for memory entries.

Every C-side MemoryEntry carries the training step counter as its
timestamp, and at that step the training loop knows the driver text.
We persist {step: {text, embedding}} as JSON next to memory.bin, so
inference can answer "what was the system reading when this entry
formed?".

Retrieval has two modes because the planted-topic test rendered a
verdict: state similarity (cosine over the 288-dim entry vectors,
the novelty-probe math) LOST to the trivial MiniLM baseline - by the
time a driver text has gone through fusion and the noisy neuron
dynamics, the topic signal in the snapshot is too diluted. So the
default mode is embedding cosine over the journal (RAG semantics),
while the C side still decides what is worth keeping and how it
consolidates - Larkos provides the salience, the embedding provides
the semantics. State mode stays available for future experiments.
"""

import json
import math
import re
import time
from datetime import date, timedelta
from pathlib import Path
from modules.config import (
    JOURNAL_FILE, SUPPORT_SIM, RELATED_SIM, DUPLICATE_SIM,
    MEMORY_VECTOR_SIZE, RECENCY_TAU_DAYS, RECALL_W_SIM,
    RECALL_W_RECENCY, RECALL_W_IMPORTANCE, RECALL_RERANK_POOL,
    TEMPLATE_SIM, VERIFY_SIM,
)

import numpy as np

_entries: dict[int, dict] = {}
_emb_cache: dict[str, list] = {}
# steps written by record() in THIS process: their journal<->C-side
# pairing was witnessed live. Anything else is joined post-hoc by
# integer key across two files that may come from different runs
# (memory.bin restored without the journal, or vice versa), and the
# join cannot be verified from here - recall flags those hits as
# "possible_mismatch" instead of pretending they are clean.
_live_steps: set[int] = set()
# post-hoc joins that verify_joins() confirmed by vector agreement:
# re-embedded journal text matches the C-side slot vector, so the
# pairing is no longer a guess even though it was not witnessed live
_verified_steps: set[int] = set()

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_REL_DAYS_RE = re.compile(r"\b(\d+)\s+days?\s+ago\b", re.IGNORECASE)


def reset() -> None:
    _entries.clear()
    _emb_cache.clear()
    _live_steps.clear()
    _verified_steps.clear()


def encode_cached(text: str, encode_fn) -> list:
    # The training sample pool repeats the same handful of driver
    # texts every cycle, so encoding per epoch would be waste
    if text not in _emb_cache:
        emb = encode_fn(text)
        _emb_cache[text] = [
            round(float(x), 6) for x in np.asarray(emb).ravel()
        ]
    return _emb_cache[text]


def record(step: int, text: str, embedding=None) -> None:
    # wall-clock rides along with the training step so recall can
    # tell the model "recorded today" from "recorded weeks ago" -
    # step order alone is meaningless across runs and reloads
    _entries[int(step)] = {
        "text": text, "emb": embedding, "time": time.time(),
    }
    _live_steps.add(int(step))


def get(step: int) -> str | None:
    e = _entries.get(int(step))
    if e is None:
        return None
    return e["text"] if isinstance(e, dict) else e


def get_time(step: int) -> float | None:
    e = _entries.get(int(step))
    if isinstance(e, dict):
        t = e.get("time")
        return float(t) if t is not None else None
    return None


def age_str(step: int) -> str:
    t = get_time(step)
    if t is None:
        return "age unknown"
    s = max(0.0, time.time() - t)
    if s < 60.0:
        return "just now"
    if s < 3600.0:
        return f"{int(s // 60)}m ago"
    if s < 86400.0:
        return f"{int(s // 3600)}h ago"
    return f"{int(s // 86400)}d ago"


def _normalize_dates(text: str) -> str:
    # "Training run on 2026-11-14 ..." and "Training run on
    # 2026-12-22 ..." become the same template string, so duplicate
    # detection and recall dedupe see one fact, not five twins
    text = _ISO_DATE_RE.sub("<date>", text)
    return _REL_DAYS_RE.sub("<days ago>", text)


def _extract_dates(text: str, anchor: float | None = None) -> set:
    # ISO dates plus "N days ago" phrases. Relative phrases in a
    # stored memory are anchored to when it was written, in a fresh
    # claim to now - "3 days ago" meant something else in November
    out = set()
    for y, m, d in _ISO_DATE_RE.findall(text):
        try:
            out.add(date(int(y), int(m), int(d)))
        except ValueError:
            continue
    base = (
        date.fromtimestamp(anchor) if anchor is not None
        else date.today()
    )
    for n in _REL_DAYS_RE.findall(text):
        out.add(base - timedelta(days=int(n)))
    return out


def _fold_vector(emb) -> np.ndarray:
    # same truncate + renormalise fold the WM commit path uses, so
    # journal embeddings and C-side slot vectors live in one space
    v = np.asarray(emb, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    if n > 1e-8:
        v = v / n
    out = np.zeros(MEMORY_VECTOR_SIZE, dtype=np.float32)
    k = min(len(v), MEMORY_VECTOR_SIZE)
    out[:k] = v[:k]
    n2 = float(np.linalg.norm(out))
    if n2 > 1e-8:
        out = out / n2
    return out


def _composite_score(sim: float, t, imp: float) -> float:
    # no wall clock -> pure similarity, the pre-recency behaviour
    if t is None:
        return sim
    age_days = max(0.0, (time.time() - float(t)) / 86400.0)
    recency = math.exp(-age_days / max(RECENCY_TAU_DAYS, 1e-6))
    return (
        RECALL_W_SIM * sim
        + RECALL_W_RECENCY * recency
        + RECALL_W_IMPORTANCE * max(0.0, min(1.0, imp))
    )


def _provenance(step: int, has_text: bool, joined: bool) -> str:
    # "journal": text stored together with the entry, or the pairing
    #   was written live in this process
    # "journal (verified)": post-hoc join confirmed by vector
    #   agreement in verify_joins()
    # "possible_mismatch": text/tier attached by an integer-key join
    #   against file-loaded data - honest, but unverifiable here
    # "placeholder": no text exists for the entry at all
    if not has_text:
        return "placeholder"
    if int(step) in _verified_steps:
        return "journal (verified)"
    if joined and int(step) not in _live_steps:
        return "possible_mismatch"
    return "journal"


def entry_count() -> int:
    return len(_entries)


def entries_with_embeddings() -> list[tuple[int, dict]]:
    # public so tests / tools don't have to reach into _entries
    return [
        (step, e) for step, e in _entries.items()
        if isinstance(e, dict) and e.get("emb")
    ]


def next_timestamp(backend) -> int:
    """Step counter for runner-side writes. The runner's backend
    starts its counter at 0 while a loaded memory.bin can carry
    training-time timestamps, so writing without bumping would
    collide with existing journal keys and tier joins."""
    ts = [int(k) for k in _entries.keys()]
    ts.extend(t for _, t, _ in backend.get_entry_meta())
    return max(ts, default=-1) + 1


def save(path: str = JOURNAL_FILE) -> dict:
    with open(path, "w") as fh:
        json.dump({str(k): v for k, v in _entries.items()}, fh)
    return {"status": "saved", "file": path, "entries": len(_entries)}


def load(path: str = JOURNAL_FILE) -> dict:
    _entries.clear()
    # loaded entries were not witnessed being written next to their
    # C-side counterparts, so they start out non-live for provenance
    _live_steps.clear()
    _verified_steps.clear()
    if not Path(path).is_file():
        return {"status": "missing", "file": path, "entries": 0}
    with open(path) as fh:
        raw = json.load(fh)
    # values may be plain strings (pre-embedding journals) or dicts
    _entries.update({int(k): v for k, v in raw.items()})
    return {"status": "loaded", "file": path, "entries": len(_entries)}


def snapshot_live_steps() -> set[int]:
    # Copy of the steps recorded live in this process. load() clears
    # the witness set, so a caller about to reload (the service
    # rebuilding its runner after a train) snapshots first and calls
    # mark_live() after, so entries written moments ago are not
    # downgraded to possible_mismatch on the next recall.
    return set(_live_steps)


def mark_live(steps) -> None:
    # Re-union steps into the live-witness set (additive, never clears).
    _live_steps.update(int(s) for s in steps)


class Reminiscence:
    """The LLM-facing memory tool: memorize / recall / check.

    memorize(text) writes a real C-side memory entry (the same call
    training uses) plus the journal text + embedding, and persists
    both files so the memory survives the process. Writing the same
    fact twice creates two near-identical entries (recall's dedupe
    hides the pile-up), so the response carries a duplicate_of note
    when nearly the same text is already stored. A template twin
    (same sentence, different date) instead gets a supersedes note:
    the old journal entry is marked superseded and stops surfacing
    in recall, so the newest copy owns the fact.

    recall(query) finds related memories, embedding mode by default
    (state mode kept for experiments - it lost the relevance test).
    Embedding recall is retrieve-then-rerank: cosine picks a
    candidate pool over the whole journal, then a composite score
    (similarity + recency + importance) orders the pool, so the
    freshest evidence wins over an old but better-phrased twin.
    Every hit carries text_provenance (journal / journal (verified) /
    possible_mismatch / placeholder), recorded_at and a human-readable
    age, so the caller can tell a clean hit from a suspect post-reload
    join and place memories in time. recall_with_stats() additionally
    reports how many entries were scanned and the best similarity
    seen, which separates "nothing relevant exists" from "the search
    missed".

    check_consistency(claim) packages recall into a verdict:
    supported / related / unsupported / contradicted_by_newer.
    Embedding distance plays the novelty role here - unsupported
    means nothing like it was ever stored. The tool does NOT judge
    truth in general: a contradiction is semantically CLOSE to what
    it contradicts, so 'related' hits come back with their texts for
    the caller to judge agreement. The one exception is temporal:
    when the claim dates an event and a same-template memory carries
    a LATER date, the verdict is contradicted_by_newer with that
    memory attached - staleness is mechanically detectable.
    """

    def __init__(self, runner) -> None:
        self.runner = runner
        self._last_filter_hint = None

    def memorize(self, text: str) -> dict:
        backend = self.runner.backend
        # encode up front: the duplicate scan needs the embedding
        # before record() adds the new entry (else it matches itself)
        emb = encode_cached(
            text,
            lambda t: self.runner.model.embedder._st.encode(
                t, convert_to_numpy=True
            ),
        )
        dup = self._find_duplicate(emb, text)
        if dup is not None and dup.get("kind") == "exact" \
                and dup.get("similarity", 0) >= 0.995:
            return {
                "status": "duplicate_ignored",
                "duplicate_of": dup,
                "note": (
                    "identical text already stored at step "
                    f"{dup['step']}; no new entry written"
                ),
            }
        backend._step_counter = next_timestamp(backend)
        # step first so the substrate enters the post-experience
        # state, then write the entry exactly like training does
        self.runner.step(text_input=text)
        mem_step = backend.add_memory_step()
        record(mem_step["step"], text, emb)
        if dup is not None and dup["kind"] == "template":
            old = _entries.get(dup["step"])
            if isinstance(old, dict):
                old["superseded_by"] = mem_step["step"]
        journal_result = save()
        mem_result = backend.save_memory(
            getattr(self.runner, "_mem_path", "memory.bin")
        )
        tier, imp = self._ts_map().get(
            mem_step["step"], ("(unknown)", 0.0)
        )
        result = {
            "status":     "memorized",
            "step":       mem_step["step"],
            "tier":       tier,
            "importance": imp,
            "journal":    journal_result,
            "memory":     mem_result,
        }
        if dup is not None:
            if dup["kind"] == "exact":
                result["duplicate_of"] = dup
                result["note"] = (
                    f"nearly the same text is already stored at step "
                    f"{dup['step']} (sim {dup['similarity']:.2f}); "
                    f"a new entry was written anyway"
                )
            else:
                result["supersedes"] = dup
                result["note"] = (
                    f"same template already stored at step "
                    f"{dup['step']} (date-normalized sim "
                    f"{dup['similarity']:.2f}); that entry is now "
                    f"superseded by step {mem_step['step']} and "
                    f"stops surfacing in recall"
                )
        return result

    def _find_duplicate(self, emb, text: str | None = None) -> dict | None:
        v = np.asarray(emb, dtype=np.float32).ravel()
        vn = np.linalg.norm(v)
        best = None
        for step, e in _entries.items():
            if not isinstance(e, dict) or not e.get("emb"):
                continue
            if e.get("superseded_by") is not None:
                continue
            w = np.asarray(e["emb"], dtype=np.float32)
            denom = np.linalg.norm(w) * vn
            if denom < 1e-8:
                continue
            sim = float(v @ w / denom)
            if sim >= DUPLICATE_SIM and (
                best is None or sim > best[1]
            ):
                best = (step, sim)
        if best is not None:
            return {
                "kind":       "exact",
                "step":       best[0],
                "similarity": round(best[1], 4),
                "text":       get(best[0]),
            }
        if text is None:
            return None
        # template scan: dates normalized out, so "Training run on
        # 2026-11-14" and "Training run on 2026-12-22" collapse to
        # one fact instead of piling up as near-duplicate twins
        encode = lambda t: self.runner.model.embedder._st.encode(
            t, convert_to_numpy=True
        )
        q = np.asarray(
            encode_cached(_normalize_dates(text), encode),
            dtype=np.float32,
        )
        qn = np.linalg.norm(q)
        best = None
        for step, e in _entries.items():
            if not isinstance(e, dict) or not e.get("emb"):
                continue
            if e.get("superseded_by") is not None:
                continue
            w = np.asarray(
                encode_cached(_normalize_dates(e["text"]), encode),
                dtype=np.float32,
            )
            denom = np.linalg.norm(w) * qn
            if denom < 1e-8:
                continue
            sim = float(q @ w / denom)
            if sim >= TEMPLATE_SIM and (
                best is None or sim > best[1]
            ):
                best = (step, sim)
        if best is None:
            return None
        return {
            "kind":       "template",
            "step":       best[0],
            "similarity": round(best[1], 4),
            "text":       get(best[0]),
        }

    def dedupe_templates(self, dry_run: bool = False) -> dict:
        # one-time maintenance: legacy same-template twins (near-
        # identical sentence, different date) predate the supersedes
        # gate and still all compete in recall. Cluster entries by
        # date-normalized cosine >= TEMPLATE_SIM and retire every
        # cluster member except the newest by wall clock. C-side
        # slots are untouched (hygiene mutations stay user-owned);
        # recall simply stops surfacing the retired copies.
        encode = self.runner.model.embedder._st.encode
        items = []
        for step, e in entries_with_embeddings():
            norm = _normalize_dates(e["text"])
            v = np.asarray(
                encode_cached(
                    norm,
                    lambda t: encode(t, convert_to_numpy=True),
                ),
                dtype=np.float32,
            )
            items.append((step, get_time(step) or 0.0, v))
        retired = []
        dead = set()
        for i, (s1, t1, v1) in enumerate(items):
            if s1 in dead:
                continue
            for s2, t2, v2 in items[i + 1:]:
                if s2 in dead:
                    continue
                denom = np.linalg.norm(v1) * np.linalg.norm(v2)
                if denom < 1e-8:
                    continue
                if float(v1 @ v2 / denom) < TEMPLATE_SIM:
                    continue
                newest, oldest = (
                    (s1, s2) if (t1, s1) >= (t2, s2)
                    else (s2, s1)
                )
                dead.add(oldest)
                retired.append(
                    {"step": oldest, "superseded_by": newest}
                )
        if not dry_run and retired:
            for r in retired:
                e = _entries.get(r["step"])
                if isinstance(e, dict):
                    e["superseded_by"] = r["superseded_by"]
            save()
        return {
            "dry_run": dry_run,
            "count": len(retired),
            "retired": retired,
        }

    def check_consistency(self, claim: str, top_k: int = 3) -> dict:
        hits = self.recall(claim, top_k=top_k, mode="embedding")
        if not hits:
            return {"verdict": "no_memory", "support": 0.0, "hits": []}
        support = hits[0]["similarity"]
        if support >= SUPPORT_SIM:
            verdict = "supported"
        elif support >= RELATED_SIM:
            verdict = "related"
        else:
            verdict = "unsupported"
        # hits[0] alone only shows the single best match; the band
        # counts tell the caller how much of the neighborhood agrees
        result = {
            "verdict": verdict,
            "support": support,
            "supporting_hits": sum(
                1 for h in hits if h["similarity"] >= SUPPORT_SIM
            ),
            "related_hits": sum(
                1 for h in hits if h["similarity"] >= RELATED_SIM
            ),
            "hits": hits,
        }
        newer = self._newer_contradictions(claim, hits)
        if newer:
            result["verdict"] = "contradicted_by_newer"
            result["newer_hits"] = newer
        return result

    def _newer_contradictions(
        self, claim: str, hits: list[dict]
    ) -> list[dict]:
        # the one contradiction similarity alone cannot see: a claim
        # dating an event ("last train was 2026-11-14") against a
        # same-template memory stamped LATER. Dates are compared, not
        # embeddings - phrasing quality stops deciding which date wins
        claim_dates = _extract_dates(claim)
        if not claim_dates:
            return []
        newest_claim = max(claim_dates)
        encode = lambda t: self.runner.model.embedder._st.encode(
            t, convert_to_numpy=True
        )
        q = np.asarray(
            encode_cached(_normalize_dates(claim), encode),
            dtype=np.float32,
        ).ravel()
        qn = np.linalg.norm(q)
        out = []
        for h in hits:
            if h["similarity"] < RELATED_SIM:
                continue
            hit_dates = _extract_dates(
                h.get("text", ""), anchor=h.get("recorded_at")
            )
            if not hit_dates or max(hit_dates) <= newest_claim:
                continue
            w = np.asarray(
                encode_cached(
                    _normalize_dates(h.get("text", "")), encode
                ),
                dtype=np.float32,
            ).ravel()
            denom = np.linalg.norm(w) * qn
            if denom < 1e-8:
                continue
            template_sim = float(q @ w / denom)
            if template_sim >= RELATED_SIM:
                out.append({
                    **h,
                    "template_similarity": round(template_sim, 4),
                    "newer_date": max(hit_dates).isoformat(),
                })
        return out

    def _state_vector(self) -> np.ndarray:
        neurons = self.runner.backend.get_neurons()
        input_tensor = self.runner.backend.get_input_tensor()
        return (
            self.runner._build_default_weights(neurons, input_tensor)
            .detach().cpu().numpy().astype(np.float32)
        )

    def _ts_map(self) -> dict:
        return {
            ts: (level, imp)
            for level, ts, imp in
            self.runner.backend.get_entry_meta()
        }

    def verify_joins(self) -> dict:
        # repair the post-reload join: re-embed the journal text,
        # fold it into the C-side vector space and compare against
        # the slot vector. Agreement means the step key really does
        # pair this text with this entry, so possible_mismatch can
        # honestly upgrade to "journal (verified)". Slots whose
        # vector is a neural snapshot (training writes) will not
        # match an embedding and stay flagged - that is correct.
        encode = self.runner.model.embedder._st.encode
        slots: dict[int, list] = {}
        for _, ts, _, v in self.runner.backend.get_entry_views():
            slots.setdefault(int(ts), []).append(
                np.asarray(v, dtype=np.float32).ravel()
            )
        checked = 0
        verified = 0
        for step, e in _entries.items():
            if not isinstance(e, dict) or not e.get("text"):
                continue
            if step in _live_steps or step in _verified_steps:
                continue
            vectors = slots.get(step)
            if not vectors:
                continue
            checked += 1
            emb = encode_cached(
                e["text"],
                lambda t: encode(t, convert_to_numpy=True),
            )
            folded = _fold_vector(emb)
            fn = np.linalg.norm(folded)
            for v in vectors:
                denom = np.linalg.norm(v) * fn
                if denom < 1e-8:
                    continue
                if float(folded @ v / denom) >= VERIFY_SIM:
                    _verified_steps.add(step)
                    verified += 1
                    break
        return {"checked": checked, "verified": verified}

    def _recall_state(
        self, query: str, top_k: int
    ) -> tuple[list[dict], int, float | None]:
        self.runner.step(text_input=query)
        state = self._state_vector()

        cands = []
        for level, ts, imp, v in (
            self.runner.backend.get_entry_views()
        ):
            if v.shape != state.shape:
                continue
            norms = np.linalg.norm(v) * np.linalg.norm(state)
            if norms < 1e-8:
                continue
            cands.append({
                "similarity": float(v @ state / norms),
                "tier":       level,
                "importance": imp,
                "timestamp":  ts,
            })
        cands.sort(key=lambda c: -c["similarity"])
        best = cands[0]["similarity"] if cands else None

        out = []
        for c in cands[:top_k]:
            text = get(c["timestamp"])
            c["text"] = (
                text if text is not None
                else "(no text recorded for this entry)"
            )
            # the text here is attached by an integer-key join against
            # the journal - clean only if this process watched the
            # entry being written
            c["text_provenance"] = _provenance(
                c["timestamp"], text is not None, True
            )
            c["recorded_at"] = get_time(c["timestamp"])
            c["age"] = age_str(c["timestamp"])
            out.append(c)
        return out, len(cands), best

    def _recall_embedding(
        self, query: str, top_k: int, tier: str | None
    ) -> tuple[list[dict], int, float | None]:
        encode = self.runner.model.embedder._st.encode
        q = np.asarray(
            encode(query, convert_to_numpy=True), dtype=np.float32
        ).ravel()
        qn = np.linalg.norm(q)
        ts_map = self._ts_map()

        # stage 1: cheap cosine scan over the whole journal.
        # Superseded template twins never compete; journal-only
        # ghosts ("not in memory") are kept aside and only served
        # when nothing in the journal joins a live tier slot
        scanned = 0
        cands = []
        ghosts = []
        excluded = []
        for step, entry in _entries.items():
            if not isinstance(entry, dict) or not entry.get("emb"):
                continue
            if entry.get("superseded_by") is not None:
                continue
            scanned += 1
            v = np.asarray(entry["emb"], dtype=np.float32)
            denom = np.linalg.norm(v) * qn
            if denom < 1e-8:
                continue
            lvl, imp = ts_map.get(step, ("(not in memory)", 0.0))
            c = {
                "similarity": float(v @ q / denom),
                "tier":       lvl,
                "importance": imp,
                "timestamp":  step,
                "text":       entry["text"],
                # the text travels inside the journal record, but
                # tier/importance come from an integer-key join
                # against the C side - flag that join when it was
                # not witnessed live
                "text_provenance": _provenance(
                    step, True, step in ts_map
                ),
                "recorded_at": entry.get("time"),
                "age":         age_str(step),
            }
            if lvl == "(not in memory)":
                ghosts.append(c)
            elif tier is not None and lvl != tier:
                excluded.append(c)
            else:
                cands.append(c)
        if not cands:
            cands = ghosts
        cands.sort(key=lambda c: -c["similarity"])
        best = cands[0]["similarity"] if cands else None

        # stage 2: rerank the cosine pool by similarity + recency +
        # importance. Corpus growth only affects the cheap stage 1;
        # answer quality is decided here, where a fresh fact can
        # outrank an old but better-phrased template twin
        pool = cands[:RECALL_RERANK_POOL]
        for c in pool:
            c["score"] = round(
                _composite_score(
                    c["similarity"], c["recorded_at"], c["importance"]
                ),
                6,
            )
        pool.sort(key=lambda c: -c["score"])

        # tier-filter transparency: when a filtered recall would hide
        # a better or fresher match living in another tier, surface
        # it instead of silently returning only stale in-tier hits
        self._last_filter_hint = None
        if tier is not None and excluded:
            for c in excluded:
                c["score"] = round(
                    _composite_score(
                        c["similarity"], c["recorded_at"], c["importance"]
                    ),
                    6,
                )
            ex_best = max(excluded, key=lambda c: c["score"])
            if not pool or ex_best["score"] > pool[0]["score"] + 0.02:
                self._last_filter_hint = {
                    "timestamp": ex_best["timestamp"],
                    "tier":      ex_best["tier"],
                    "score":     ex_best["score"],
                    "age":       ex_best["age"],
                    "text":      ex_best["text"],
                    "note": (
                        "a higher-ranked matching memory lives in "
                        f"{ex_best['tier']} outside the requested "
                        "tier filter"
                    ),
                }

        # the sample pool repeats driver texts across epochs, so many
        # entries share one text with an identical embedding; keep
        # only the best-scoring copy per date-normalized text or
        # top_k returns the same fact k times
        out = []
        seen_texts = set()
        for c in pool:
            key = _normalize_dates(c["text"])
            if key in seen_texts:
                continue
            seen_texts.add(key)
            out.append(c)
            if len(out) >= top_k:
                break
        return out, scanned, best

    def recall_with_stats(
        self,
        query: str,
        top_k: int = 3,
        mode:  str = "embedding",
        tier:  str | None = None,
    ) -> dict:
        """recall() plus the scan telemetry: an empty hits list alone
        cannot distinguish "nothing relevant is stored" from "the
        query never reached the corpus", so callers also get the
        number of entries scanned and the best similarity seen."""
        if mode == "state":
            hits, scanned, best = self._recall_state(query, top_k)
        else:
            hits, scanned, best = self._recall_embedding(
                query, top_k, tier
            )
        result = {
            "hits":            hits,
            "scanned":         scanned,
            "best_similarity": (
                round(best, 6) if best is not None else None
            ),
        }
        if mode == "state":
            result["note"] = (
                "state mode compares raw C-side snapshot vectors, "
                "not text meaning - hits are state-neighbors, not "
                "semantic matches; verify with embedding mode "
                "before relying on them"
            )
        hint = getattr(self, "_last_filter_hint", None)
        if tier is not None and hint:
            result["filter_hint"] = hint
        return result

    def recall(
        self,
        query: str,
        top_k: int = 3,
        mode:  str = "embedding",
        tier:  str | None = None,
    ) -> list[dict]:
        return self.recall_with_stats(
            query, top_k=top_k, mode=mode, tier=tier
        )["hits"]
