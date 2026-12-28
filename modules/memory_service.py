"""Framework-agnostic service core for LLM memory use.

Owns ONE BackendState, ONE LarkosRunner and ONE Reminiscence behind
one lock - the C side is a ctypes .so singleton, so this service is
strictly a single-process, single-lock affair (localhost only).
The HTTP layer lives in larkos_api.py; anything else (scripts,
tests, other frameworks) can import this module directly.

All state-file paths are relative on purpose: TrainingLoop.run()
hardcodes "larkos_model.pt" / "memory.bin" as relative saves, so the
process has to run from the project root for the files to land next
to each other. Same contract as main.py.
"""

import gc
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import torch

from modules.backend_state import BackendState
from modules.runner import LarkosRunner
from modules.training import training_loop
from modules.memory_journal import Reminiscence
import modules.memory_journal as memory_journal
from modules.backend import hygiene  # noqa: F401 (backend_state delegates)
import modules.backend.imagination as imagination
from modules.organ_state import Organ
import modules.vision as vision

from modules.config import (
    MEMORY_VECTOR_SIZE,
    WM_ERR_ARGS,
    WM_ERR_NO_SPACE,
    WM_ERR_NOT_FOUND,
    WM_ERR_LOW_IMP,
    WM_TASK_CAP,
    WM_KIND_BY_NAME,
    WM_KIND_TASK,
    WM_LABEL_SIZE,
    WM_DEFAULT_ALPHA,
    WM_COMMIT_BLEND,
    WM_COMMIT_IMPORTANCE_FLOOR,
)

# The four files a train call overwrites, snapshotted to backups/
# before the loop runs so a bad incremental step is reversible by
# copying them back.
_STATE_FILES = (
    "larkos_model.pt",
    "memory.bin",
    "memory_imagination.bin",
    "memory_journal.json",
    "network_states.json",
)

_TIERS = ("short_term", "medium_term", "long_term")

_service: "LarkosService | None" = None
_service_lock = threading.Lock()


def get_service() -> "LarkosService":
    """Lazy singleton so the heavy model load happens exactly once
    per process, on first actual use instead of at import time."""
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = LarkosService()
    return _service


def _vector_stats(v: "np.ndarray") -> dict:
    if v.size == 0:
        return {"dim": 0, "min": 0.0, "max": 0.0,
                "mean": 0.0, "std": 0.0}
    return {
        "dim":  int(v.shape[-1]),
        "min":  round(float(v.min()), 6),
        "max":  round(float(v.max()), 6),
        "mean": round(float(v.mean()), 6),
        "std":  round(float(v.std()), 6),
    }


def _loss_summary(history: "list[float]") -> dict | None:
    # first/last/mean/delta of one loss curve. final_loss on its own
    # hides whether the call taught anything: delta < 0 means the loss
    # fell across the run, ~0 means it never moved.
    if not history:
        return None
    first = float(history[0])
    last  = float(history[-1])
    mean  = sum(history) / len(history)
    return {
        "n":     len(history),
        "first": round(first, 6),
        "last":  round(last, 6),
        "mean":  round(mean, 6),
        "delta": round(last - first, 6),
    }


class LarkosService:
    """
    Every method returns JSON-safe data (floats, ints, strings, no
    numpy / torch) so any web framework can serialise the responses
    directly. Everything that touches the C side runs under the one
    lock, including the read-looking calls - "state" recall and
    inference step the backend, so nothing is truly read-only.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.backend = BackendState()
        self.runner = LarkosRunner(self.backend)
        self.reminiscence = Reminiscence(self.runner)
        self.organ = Organ(self)
        # the runner just loaded memory.bin + journal from disk, so
        # every join is post-hoc until vector agreement proves it
        self.reminiscence.verify_joins()

    def hygiene_locate(self, timestamp: int) -> dict:
        with self.lock:
            return {"timestamp": int(timestamp),
                    "hits": self.backend.hygiene_locate(timestamp)}

    def hygiene_reencode(self, timestamp: int, vector) -> dict:
        with self.lock:
            v = np.asarray(vector, dtype=np.float32).ravel()
            if v.size > MEMORY_VECTOR_SIZE:
                vector = self._wm_vec288(v)
            res = self.backend.hygiene_reencode(timestamp, vector)
            if res.get("status") == "reencoded":
                self.backend.save_memory(
                    getattr(self.runner, "_mem_path", "memory.bin")
                )
            return res

    def hygiene_remove(self, timestamp: int) -> dict:
        with self.lock:
            res = self.backend.hygiene_remove(timestamp)
            if res.get("status") == "removed":
                self.backend.save_memory(
                    getattr(self.runner, "_mem_path", "memory.bin")
                )
            return res

    def memorize(self, text: str) -> dict:
        with self.lock:
            return self.reminiscence.memorize(text)

    def recall(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "embedding",
        tier: str | None = None,
    ) -> list[dict]:
        top_k = max(1, min(int(top_k), 20))
        with self.lock:
            return self.reminiscence.recall(
                query, top_k=top_k, mode=mode, tier=tier
            )

    def recall_with_stats(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "embedding",
        tier: str | None = None,
    ) -> dict:
        # hits plus {scanned, best_similarity} so callers can tell
        # "nothing relevant stored" from "the search never fired"
        top_k = max(1, min(int(top_k), 20))
        with self.lock:
            return self.reminiscence.recall_with_stats(
                query, top_k=top_k, mode=mode, tier=tier
            )

    def check_consistency(self, claim: str, top_k: int = 3) -> dict:
        top_k = max(1, min(int(top_k), 20))
        with self.lock:
            return self.reminiscence.check_consistency(
                claim, top_k=top_k
            )
    def verify_joins(self) -> dict:
        with self.lock:
            return self.reminiscence.verify_joins()

    def dedupe_templates(self, dry_run: bool = False) -> dict:
        with self.lock:
            return self.reminiscence.dedupe_templates(dry_run=dry_run)

    def journal_record(self, text: str) -> dict:
        # journal-only write: no C-side slot, the text still joins
        # recall as a ghost entry when nothing live matches
        text = str(text or "").strip()
        if not text:
            return {"status": "error", "error": "text required"}
        with self.lock:
            step = memory_journal.next_timestamp(self.backend)
            emb = self._wm_encode(text)
            memory_journal.record(step, text, emb)
            journal_result = memory_journal.save()
        return {
            "status": "recorded",
            "step": step,
            "journal": journal_result,
        }

    def infer(self, text: str, steps: int = 1) -> dict:
        steps = max(1, min(int(steps), 10))
        with self.lock:
            last = None
            for _ in range(steps):
                last = self.runner.step(text_input=text)
            fused = np.asarray(last["fused"], dtype=np.float32)
            fused_cog = np.asarray(
                last["fused_cog"], dtype=np.float32
            )
            return {
                "text_input":      last["text_input"],
                "text_output":     last["text_output"],
                "steps":           steps,
                "fused_stats":     _vector_stats(fused),
                "fused_cog_stats": _vector_stats(fused_cog),
            }

    def train(self, texts: list[str], epochs: int = 1) -> dict:
        epochs = max(1, int(epochs))
        usable = [t for t in texts if t and t.strip()]
        if not usable:
            return {
                "status": "rejected",
                "reason": "no non-empty texts to train on",
            }
        with self.lock:
            steps_before = {
                step for step, _ in
                memory_journal.entries_with_embeddings()
            }
            tier_counts_before = self._tier_counts()
            backup = self._backup_state()
            # Both the training keep_journal reload and _reload_runner's
            # rebuild call memory_journal.load(), which clears the
            # live-witness set. Snapshot around them so this process'
            # own entries (recorded before or during this call) are not
            # downgraded to possible_mismatch on the next recall.
            live_before = memory_journal.snapshot_live_steps()
            self._stop_model()
            loop = training_loop(
                self.backend,
                epochs=epochs,
                resume_from="larkos_model.pt",
                resume_memory_from="memory.bin",
                texts=usable,
                keep_journal=True,
            )
            # grab the steps training just recorded too, before the
            # reload wipes them; the union is re-marked after
            live_before |= memory_journal.snapshot_live_steps()
            served = self._reload_runner(use_ema=False)
            memory_journal.mark_live(live_before)
            steps_after = {
                step for step, _ in
                memory_journal.entries_with_embeddings()
            }
            final_loss = (
                round(loop.loss_history[-1], 6)
                if loop.loss_history else None
            )
            loss_summary = _loss_summary(loop.loss_history)
            refresh_summary = _loss_summary(loop.refresh_loss_history)
            organ_mirror = self.organ.mirror("train")
            return {
                "status":               "trained",
                "organ_mirror":         organ_mirror,
                "epochs":               epochs,
                "epochs_actually_done": len(loop.loss_history),
                "texts":                len(usable),
                "final_loss":           final_loss,
                "loss":                 loss_summary,
                "refresh_loss":         refresh_summary,
                "loss_delta": (
                    loss_summary["delta"] if loss_summary else None
                ),
                "served_weights":       served,
                "journal_before":       len(steps_before),
                "journal_after":        len(steps_after),
                "tier_counts_before":   tier_counts_before,
                "tier_counts":          self._tier_counts(),
                "backup":               backup,
            }

    def memory_status(self) -> dict:
        with self.lock:
            counts = self._tier_counts()
            # meta-only walk: the old full serialize_state here
            # marshalled ~30k dicts of 288 floats for a top-10 list
            metas = self.backend.get_entry_meta()
            ranked = sorted(metas, key=lambda lti: -lti[2])
            # joined count: how many C-side entries actually find
            # their text in the journal - the one number that makes
            # a broken journal<->memory pairing visible instead of
            # silently serving "(no text recorded)" everywhere
            joined = sum(
                1 for _, ts, _ in metas
                if memory_journal.get(ts) is not None
            )
            # the other direction of the same join: journal texts
            # whose step finds no tier slot. They are reported apart
            # so a journal growing past the live memory (ghosts) is
            # visible instead of silently inflating recall's corpus
            meta_steps = {ts for _, ts, _ in metas}
            journal_only = sum(
                1 for step, _ in
                memory_journal.entries_with_embeddings()
                if step not in meta_steps
            )
            top = []
            for level, ts, imp in ranked[:10]:
                text = memory_journal.get(ts)
                top.append({
                    "tier":       level,
                    "timestamp":  ts,
                    "importance": round(imp, 6),
                    "recorded_at": memory_journal.get_time(ts),
                    "text": (
                        text if text is not None
                        else "(no text recorded for this entry)"
                    ),
                })
            return {
                "tier_counts":     counts,
                "journal_entries": len(
                    memory_journal.entries_with_embeddings()
                ),
                "memory_entries":  len(metas),
                "entries_with_text": joined,
                "journal_only_entries": journal_only,
                "top_entries":    top,
            }

    # ---- vision organ (VISION_PLAN.md phases 0-2, added 2026-12)
    # Level-0 only: frozen encoder + sidecar index + the proven
    # memorize path. No training, no C-side changes, additive only.

    def vision(self, p: dict) -> dict:
        action = str(p.get("action") or "capture")
        directory = p.get("directory")
        if action == "status":
            return vision.status(directory)
        if action == "search":
            src = p.get("image") or None
            if src is None and not p.get("query"):
                return {
                    "error": "search needs query (text) or image"
                }
            return vision.recall(
                query=p.get("query"),
                image_source=src,
                top_k=int(p.get("top_k", 5) or 5),
                tag=p.get("tag"),
                directory=directory,
                journal_get=memory_journal.get,
            )
        if action == "forget":
            sha = str(p.get("sha256") or "")
            if not sha:
                return {"error": "forget needs sha256"}
            return vision.forget_image(sha, directory=directory)
        if action == "reindex":
            return vision.reindex(directory)
        # capture (default): memorize() takes the same non-reentrant
        # service lock itself, so it must run OUTSIDE our with-block
        src = p.get("source")
        if not src:
            return {"error": "capture needs source (path, URL or "
                             "data: URL)"}
        return vision.capture(
            self.memorize,
            src,
            caption=p.get("caption"),
            tag=p.get("tag"),
            do_caption=bool(p.get("do_caption", True)),
            directory=directory,
        )

    def _backup_state(self) -> dict:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        backup_dir = Path("backups") / stamp
        backup_dir.mkdir(parents=True, exist_ok=True)
        copied = []
        for name in _STATE_FILES:
            src = Path(name)
            if src.is_file():
                shutil.copy2(src, backup_dir / name)
                copied.append(name)
        return {"dir": str(backup_dir), "files": copied}

    def _stop_model(self) -> None:
        # training_loop builds its own full stack (GPT-2 + MiniLM +
        # GAT) on the same DEVICE, so we drop the inference-side
        # modules first or the two stacks together blow past memory.
        # The backend stays alive: the loop advances it in place.
        self.runner = None
        self.reminiscence = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _reload_runner(self, use_ema: bool = True) -> str:
        # training_loop just overwrote larkos_model.pt and pushed the
        # C-side memory forward; rebuild the runner on the SAME
        # backend so inference and the memory tools immediately see
        # the new weights instead of the pre-training snapshot.
        # use_ema=False serves the live trained weights: EMA_DECAY
        # 0.995 updates once per epoch, so after a short API train
        # call (1-3 epochs) the shadow has barely moved off the
        # pre-training weights and serving it would hide the training.
        self.runner = LarkosRunner(self.backend, use_ema=use_ema)
        self.reminiscence = Reminiscence(self.runner)
        self.reminiscence.verify_joins()
        return "ema" if use_ema else "live"

    def _tier_counts(self) -> dict:
        # sizes-only read: serialize_state truncates entry lists at
        # MAX_SERIALIZED_ENTRIES, so counting len(entries) would
        # under-report once a tier grows past the cap
        mem = self.backend.get_memory_stats()
        return {
            level: int(mem.get(level, {}).get("size", 0))
            for level in _TIERS
        }

    # --- WM runtime: allocated workspace environment ---
    # One tool, opcode-dispatched. Sequential single-focus design:
    # session + global + at most WM_TASK_CAP task workspaces, no
    # parallel buffer juggling, commit is always explicit.

    _WM_READONLY_OPS = frozenset({"status", "replay"})
    _WM_OPS = (
        "allocate", "retrieve", "write", "link", "transform",
        "simulate", "validate", "commit", "discard", "replay",
        "status",
    )

    def _wm_mem_path(self) -> str:
        return getattr(self.runner, "_mem_path", "memory.bin")

    def _wm_encode(self, text: str):
        return memory_journal.encode_cached(
            text,
            lambda t: self.runner.model.embedder._st.encode(
                t, convert_to_numpy=True
            ),
        )

    def _wm_vec288(self, emb) -> list:
        # Fold the MiniLM embedding into the C-side 288-dim memory
        # vector space (truncate + renormalise). Journal recall keeps
        # using full embeddings; slots only need the relative geometry.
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
        return out.tolist()

    def _wm_query_vec(self, text=None, vector=None):
        if vector is not None:
            return self._wm_vec288(vector)
        if text:
            return self._wm_vec288(self._wm_encode(str(text)))
        return None

    def _wm_err(self, rc: int, **extra) -> dict:
        msgs = {
            WM_ERR_ARGS: "bad arguments",
            WM_ERR_NO_SPACE: (
                "workspace pool full or task cap "
                f"({WM_TASK_CAP}) reached - commit or "
                "discard a task workspace first"
            ),
            WM_ERR_NOT_FOUND:
                "workspace or slot not found",
            WM_ERR_LOW_IMP: (
                "slot importance below commit floor "
                f"({WM_COMMIT_IMPORTANCE_FLOOR})"
            ),
        }
        return {
            "status": "error",
            "rc": int(rc),
            "error": msgs.get(rc, f"wm error {rc}"),
            **extra,
        }

    def _wm_need_id(self, p: dict):
        ws_id = p.get("workspace_id")
        if ws_id is None:
            return self._wm_err(
                WM_ERR_ARGS,
                error="workspace_id required for this op",
            )
        return int(ws_id)

    def wm_workspace(self, op: str, **params) -> dict:
        op = str(op or "").strip().lower()
        if op not in self._WM_OPS:
            return {
                "status": "error",
                "error": f"unknown op: {op}",
                "ops": list(self._WM_OPS),
            }
        handler = getattr(self, f"_wm_op_{op}")
        with self.lock:
            result = handler(params)
            if (
                op not in self._WM_READONLY_OPS
                and result.get("status") != "error"
            ):
                self.backend.wm_save_pool(self._wm_mem_path())
            return result

    def wm_status(self) -> dict:
        with self.lock:
            return self.backend.wm_status()

    def _wm_op_status(self, p: dict) -> dict:
        return {"status": "ok", **self.backend.wm_status()}

    def _wm_op_allocate(self, p: dict) -> dict:
        kind_name = str(p.get("kind") or "task").lower()
        kind = WM_KIND_BY_NAME.get(kind_name)
        if kind is None:
            return self._wm_err(
                WM_ERR_ARGS,
                error=f"bad kind: {kind_name} "
                      "(session | global | task)",
            )
        qv = self._wm_query_vec(p.get("query"))
        res = self.backend.wm_allocate(kind, qv)
        if res["rc"] < 0:
            extra = {}
            if res["rc"] == WM_ERR_NO_SPACE:
                # name the occupants so the caller discards a real
                # workspace instead of retrying allocate blind
                st = self.backend.wm_status()
                extra = {
                    "task_count": st.get("task_count", 0),
                    "task_cap": st.get("task_cap", WM_TASK_CAP),
                    "task_workspaces": [
                        w["workspace_id"]
                        for w in st.get("workspaces", [])
                        if w["kind"] == "task"
                    ],
                }
            return self._wm_err(res["rc"], **extra)
        return {
            "status": "allocated",
            "workspace_id": res["rc"],
            "kind": kind_name,
        }

    def _wm_op_retrieve(self, p: dict) -> dict:
        ws_id = self._wm_need_id(p)
        if isinstance(ws_id, dict):
            return ws_id
        qv = self._wm_query_vec(p.get("query"), p.get("vector"))
        if qv is None:
            return self._wm_err(
                WM_ERR_ARGS,
                error="query (text) required",
            )
        res = self.backend.wm_retrieve(
            ws_id, qv, int(p.get("k") or 5)
        )
        if res["rc"] < 0:
            return self._wm_err(res["rc"])
        return {
            "status": "ok",
            "workspace_id": ws_id,
            "hits": res["hits"],
        }

    def _wm_op_write(self, p: dict) -> dict:
        ws_id = self._wm_need_id(p)
        if isinstance(ws_id, dict):
            return ws_id
        label = str(p.get("label") or "").strip()
        if not label:
            return self._wm_err(
                WM_ERR_ARGS, error="label required"
            )
        vec = self._wm_query_vec(p.get("text"), p.get("vector"))
        if vec is None:
            return self._wm_err(
                WM_ERR_ARGS,
                error="text or vector required",
            )
        imp = p.get("importance")
        imp = 0.6 if imp is None else float(imp)
        imp = max(0.0, min(1.0, imp))
        res = self.backend.wm_write(
            ws_id, label, str(p.get("text") or label), vec, imp
        )
        if res["rc"] < 0:
            return self._wm_err(res["rc"])
        return {
            "status": "written",
            "workspace_id": ws_id,
            "label": label,
            "slot_index": res["rc"],
            "importance": imp,
        }

    def _wm_op_transform(self, p: dict) -> dict:
        ws_id = self._wm_need_id(p)
        if isinstance(ws_id, dict):
            return ws_id
        label = str(p.get("label") or "").strip()
        if not label:
            return self._wm_err(
                WM_ERR_ARGS, error="label required"
            )
        target = self._wm_query_vec(
            p.get("target_text"), p.get("target_vector")
        )
        if target is None:
            return self._wm_err(
                WM_ERR_ARGS,
                error="target_text or target_vector required",
            )
        alpha = p.get("alpha")
        alpha = (
            WM_DEFAULT_ALPHA
            if alpha is None else float(alpha)
        )
        res = self.backend.wm_transform(ws_id, label, target, alpha)
        if res["rc"] < 0:
            return self._wm_err(res["rc"])
        return {
            "status": "transformed",
            "workspace_id": ws_id,
            "label": label,
            "alpha": alpha,
        }

    def _wm_op_link(self, p: dict) -> dict:
        ws_id = self._wm_need_id(p)
        if isinstance(ws_id, dict):
            return ws_id
        a = str(p.get("a") or "").strip()
        b = str(p.get("b") or "").strip()
        if not a or not b:
            return self._wm_err(
                WM_ERR_ARGS,
                error="a and b (slot labels) required",
            )
        res = self.backend.wm_link(
            ws_id, a, b,
            str(p.get("link_type") or "related"),
            float(p.get("weight") or 0.5),
        )
        if res["rc"] < 0:
            return self._wm_err(res["rc"])
        return {
            "status": "linked",
            "workspace_id": ws_id,
            "a": a,
            "b": b,
        }

    def _wm_op_simulate(self, p: dict) -> dict:
        ws_id = self._wm_need_id(p)
        if isinstance(ws_id, dict):
            return ws_id
        if self.backend._wm_find(ws_id) is None:
            return self._wm_err(WM_ERR_NOT_FOUND)
        hint = str(p.get("scenario_hint") or "")
        n = max(1, min(
            int(p.get("n_outcomes") or 3),
            imagination.MAX_OUTCOMES_PER_SCENARIO,
        ))
        # drive the network with the hint first so the scenario is
        # built from the live post-hint state, then let the existing
        # imagination path rank candidates
        if hint:
            self.runner.step(text_input=hint)
        self.backend.activate_imagination_scenario(0.5, hint, 10)
        applied = self.backend.apply_imagination_to_decision()
        s = self.backend.imag_sys.contents
        sc = s.scenarios[s.current_scenario]
        nout = max(0, min(
            int(sc.num_outcomes),
            imagination.MAX_OUTCOMES_PER_SCENARIO,
        ))
        rank = sorted(
            range(nout),
            key=lambda i: -(
                sc.outcomes[i].plausibility
                * (0.5 + sc.outcomes[i].impact_score)
            ),
        )
        written = []
        for r, i in enumerate(rank[:n]):
            o = sc.outcomes[i]
            score = float(o.plausibility) * (
                0.5 + float(o.impact_score)
            )
            imp = max(0.0, min(1.0, score))
            label = f"sim_{r}"
            desc = o.description.decode(
                errors="replace"
            ).strip().rstrip("\x00")
            text = desc or hint or label
            res = self.backend.wm_write(
                ws_id, label, text, list(o.vector), imp
            )
            if res["rc"] >= 0:
                written.append({
                    "label": label,
                    "importance": round(imp, 6),
                    "plausibility": round(float(o.plausibility), 6),
                    "impact_score": round(float(o.impact_score), 6),
                    "text": text[:200],
                })
        return {
            "status": "simulated",
            "workspace_id": ws_id,
            "scenario_hint": hint[:200],
            "outcomes_written": written,
            "imagination_influence": applied.get("influence"),
        }

    def _wm_op_validate(self, p: dict) -> dict:
        ws_id = self._wm_need_id(p)
        if isinstance(ws_id, dict):
            return ws_id
        res = self.backend.wm_validate(ws_id)
        if res["rc"] < 0:
            return self._wm_err(res["rc"])
        results = res["results"]
        return {
            "status": "validated",
            "workspace_id": ws_id,
            "checked": len(results),
            "flagged": [
                r for r in results if r["flag"] != "ok"
            ],
            "dereferenced": [
                r["label"] for r in results
                if r["flag"] == "confabulated_dereferenced"
            ],
        }

    def _wm_op_commit(self, p: dict) -> dict:
        ws_id = self._wm_need_id(p)
        if isinstance(ws_id, dict):
            return ws_id
        mode = str(p.get("mode") or "default").lower()
        blend = WM_COMMIT_BLEND.get(mode)
        if blend is None:
            return self._wm_err(
                WM_ERR_ARGS,
                error=f"bad mode: {mode} (default | creative | "
                      "maintenance)",
            )
        slots = self.backend.wm_slots(ws_id)
        if not slots:
            return self._wm_err(
                WM_ERR_NOT_FOUND,
                error="workspace has no slots",
            )
        wanted = p.get("labels")
        if wanted:
            # storage truncates labels to WM_LABEL_SIZE - 1 bytes,
            # so match wanted labels in that same full stored form
            want = {
                str(x).encode()[:WM_LABEL_SIZE - 1]
                .decode(errors="replace")
                for x in wanted
            }
            slots = [s for s in slots if s["label"] in want]
        floor = WM_COMMIT_IMPORTANCE_FLOOR
        selected = [s for s in slots if s["importance"] >= floor]
        skipped = [
            s["label"] for s in slots if s["importance"] < floor
        ]
        if not selected:
            return self._wm_err(
                WM_ERR_LOW_IMP, skipped=skipped
            )
        text_override = p.get("text")
        step = memory_journal.next_timestamp(self.backend)
        committed = []
        for s in selected:
            # journal upsert rides with the entry so the step key
            # never produces a text_provenance: possible_mismatch
            # orphan join
            journal_text = str(
                text_override or s["text"] or s["label"]
            )
            emb = self._wm_encode(journal_text)
            res = self.backend.wm_commit_slot(
                ws_id, s["label"], step, blend
            )
            if res["rc"] < 0:
                skipped.append(s["label"])
                continue
            memory_journal.record(step, journal_text, emb)
            committed.append({
                "label": s["label"],
                "step": step,
                "importance": s["importance"],
                "text": journal_text[:200],
            })
            step += 1
        released = False
        ws = self.backend._wm_find(ws_id)
        if ws is not None and int(ws.kind) == WM_KIND_TASK:
            # a full commit (or one that empties the workspace) is
            # terminal for a task scratchpad - release the pool slot
            # so the next allocate does not hit the cap
            if not wanted or not self.backend.wm_slots(ws_id):
                self.backend.wm_destroy(ws_id)
                released = True
        journal_result = memory_journal.save()
        mem_result = self.backend.save_memory(self._wm_mem_path())
        return {
            "status": "committed",
            "workspace_id": ws_id,
            "mode": mode,
            "blend": blend,
            "committed": committed,
            "skipped": skipped,
            "workspace_released": released,
            "journal": journal_result,
            "memory": mem_result.get("status"),
        }

    def _wm_op_discard(self, p: dict) -> dict:
        ws_id = self._wm_need_id(p)
        if isinstance(ws_id, dict):
            return ws_id
        label = p.get("label")
        if label:
            res = self.backend.wm_discard_slot(ws_id, str(label))
            if res["rc"] < 0:
                return self._wm_err(res["rc"])
            reflected = False
            if res["importance"] >= 0.7:
                # dropping a high-importance slot is a surprise
                # event - fire one self-reflection pass over it
                self.backend.run_reflection()
                reflected = True
            return {
                "status": "slot_discarded",
                "workspace_id": ws_id,
                "label": str(label),
                "importance": res["importance"],
                "reflection_pass": reflected,
            }
        res = self.backend.wm_destroy(ws_id)
        if res["rc"] < 0:
            return self._wm_err(res["rc"])
        return {
            "status": "workspace_discarded",
            "workspace_id": ws_id,
        }

    def _wm_op_replay(self, p: dict) -> dict:
        ws_id = self._wm_need_id(p)
        if isinstance(ws_id, dict):
            return ws_id
        from_step = int(p.get("from_step") or 0)
        res = self.backend.wm_replay(
            ws_id, from_step, int(p.get("limit") or 64)
        )
        if res["rc"] < 0:
            return self._wm_err(res["rc"])
        return {
            "status": "ok",
            "workspace_id": ws_id,
            "from_step": from_step,
            "snapshots": res["snapshots"],
        }
