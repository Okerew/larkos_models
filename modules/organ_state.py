"""Organ - read surface over the Larkos subsystem organs.

Built from the step-705 implementation plan ("Larkos Subsystem Tool
Design"). The contract enforced here:

- Every op returns a readout over the C-side organs. The organ itself
  journals (write-ahead) before ANY act that changes organ state, and
  routine readouts also land in the journal so the organ leaves a
  trace in the ledger every time it is used.
- Journal writes are ledger-only by default: they land in
  memory_journal (the write-ahead log) WITHOUT writing a memory-tier
  entry, so routine reads never pollute the tiers. `sense` may
  promote its readout to a full experience entry with log=True.
- Exactly one owned write exists: `feel` with action="trigger"
  (triggerEmotion). It is refused unless its intent + expected
  valence were journaled first (WLL), and the graded delta is
  journaled after. A large negative delta fires the contract's one
  allowed action: a forced re-sense.
- train / reencode / memory_remove are NOT part of the organ. Goals
  and the motivation system are dormant in the current runtime (no
  boot instantiation, no training-loop calls); this organ initializes
  them lazily on first use and journals that initialization.
"""

from __future__ import annotations

import ctypes as _ct

import numpy as np

import modules.memory_journal as memory_journal
import modules.backend.emotional_affective as emotional
from modules.config import MAX_EMOTION_TYPES

_TAG = "[organ]"

class OrganError(ValueError):
    """Malformed organ request; becomes a JSON error response."""


# --- ctypes mirrors of the dormant C organs (include/nw.h) ---

class IntrinsicMotivation(_ct.Structure):
    _fields_ = [
        ("novelty_score", _ct.c_float),
        ("competence_score", _ct.c_float),
        ("autonomy_score", _ct.c_float),
        ("mastery_level", _ct.c_float),
        ("curiosity_drive", _ct.c_float),
        ("achievement_drive", _ct.c_float),
        ("exploration_rate", _ct.c_float),
    ]


class Goal(_ct.Structure):
    _fields_ = [
        ("description", _ct.c_char * 256),
        ("priority", _ct.c_float),
        ("progress", _ct.c_float),
        ("previous_progress", _ct.c_float),
        ("reward_value", _ct.c_float),
        ("achieved", _ct.c_bool),
        ("timestamp", _ct.c_long),  # time_t (linux x86-64)
        ("stability_counter", _ct.c_int),
    ]


class GoalSystem(_ct.Structure):
    _fields_ = [
        ("goals", _ct.POINTER(Goal)),
        ("num_goals", _ct.c_int),
        ("capacity", _ct.c_int),
        ("planning_horizon", _ct.c_float),
        ("discount_factor", _ct.c_float),
        ("min_learning_rate", _ct.c_float),
        ("max_learning_rate", _ct.c_float),
        ("base_learning_rate", _ct.c_float),
    ]


def _vstats(v: np.ndarray) -> dict:
    if v.size == 0:
        return {"size": 0}
    return {
        "size": int(v.size),
        "mean": round(float(v.mean()), 6),
        "std": round(float(v.std()), 6),
        "min": round(float(v.min()), 6),
        "max": round(float(v.max()), 6),
    }


def _r(x) -> float:
    return round(float(x), 6)


class Organ:
    """Held by LarkosService; every op runs under the service lock."""

    def __init__(self, service) -> None:
        self.service = service
        self._motivation = None   # lazily initialized C organ pointer
        self._goal_sys = None     # lazily initialized C organ pointer
        self.last_sense = None    # previous sense readout (fused kept)

    # ---------- journal (the ledger; write-ahead) ----------

    def _encode(self, text: str):
        runner = self.service.runner
        return memory_journal.encode_cached(
            text,
            lambda t: runner.model.embedder._st.encode(
                t, convert_to_numpy=True
            ),
        )

    def _journal(self, text: str) -> int:
        """Ledger-only journal write: no memory-tier entry, no model
        step. This is the write-ahead log every organ act must clear
        first; routine readouts land here too."""
        backend = self.service.backend
        ts = memory_journal.next_timestamp(backend)
        memory_journal.record(ts, text, self._encode(text))
        backend._step_counter = max(
            int(getattr(backend, "_step_counter", 0)), ts + 1
        )
        memory_journal.save()
        return ts

    def _journal_experience(self, text: str) -> dict:
        """Full experience write: step the substrate, add the memory
        tier entry, journal with the tier step. Mirrors
        Reminiscence.memorize so the readout becomes a real memory."""
        svc = self.service
        backend = svc.backend
        emb = self._encode(text)
        backend._step_counter = memory_journal.next_timestamp(backend)
        # step first so the substrate enters the post-experience
        # state, then write the entry exactly like memorize does
        svc.runner.step(text_input=text)
        mem_step = backend.add_memory_step()
        memory_journal.record(mem_step["step"], text, emb)
        memory_journal.save()
        backend.save_memory(
            getattr(svc.runner, "_mem_path", "memory.bin")
        )
        return {"step": mem_step["step"], "tiered": True}

    # ---------- ops ----------

    def op_sense(self, p: dict) -> dict:
        """Paired infer + raw fused vector + emotional/affective/
        metacognition readout. Runs the forward steps (state advances;
        that is what makes the readouts live)."""
        svc = self.service
        text = p.get("text")
        steps = int(p.get("steps") or 1)
        last = None
        for _ in range(steps):
            last = svc.runner.step(text_input=text)
        fused = np.asarray(last["fused"], dtype=np.float32)
        cog = np.asarray(last["fused_cog"], dtype=np.float32)
        backend = svc.backend
        self._ensure_bond()
        emo = backend.get_emotional_state()
        aff = backend.get_affective_state()
        readout = {
            "op": "sense",
            "text_input": last["text_input"],
            "text_output": last["text_output"],
            "steps": steps,
            "fused": [_r(x) for x in fused],
            "fused_stats": _vstats(fused),
            "fused_cog_stats": _vstats(cog),
            "emotional": emo,
            "affective": aff,
            "metacognition": backend.get_meta_state()["metacognition"],
        }
        bonds = aff.get("bonds") or []
        if bonds:
            readout["resonance"] = bonds[0].get(
                "emotional_resonance"
            )
            readout["debt"] = bonds[0].get("emotional_debt")
        if p.get("full"):
            readout["fused_cog"] = [_r(x) for x in cog]
        # snapshot neuron outputs: they become the targets for the
        # per-neuron prediction errors in the next op=error call
        self.last_sense = {
            "fused": fused,
            "outputs": [
                float(backend.neurons[i].output)
                for i in range(backend.MAX_NEURONS)
            ],
        }
        note = (
            f"{_TAG} sense: steps={steps} driver={str(text)[:80]!r} "
            f"fused mean={readout['fused_stats']['mean']:.4f} "
            f"std={readout['fused_stats']['std']:.4f} "
            f"regulation={emo.get('emotional_regulation')}"
        )
        if p.get("log"):
            readout["journal"] = self._journal_experience(note)
        else:
            readout["journal_step"] = self._journal(note)
        return readout

    def op_error(self, p: dict) -> dict:
        """Prediction-error readout: previous fused vector (predicted)
        vs current fused vector (received) after one more step, plus
        the metacognition error_awareness register and, when the
        build exposes it, per-neuron prediction errors."""
        svc = self.service
        if self.last_sense is None:
            raise OrganError(
                "run op=sense first so there is a previous fused "
                "vector to diff against"
            )
        last = None
        for _ in range(1):
            last = svc.runner.step(text_input=p.get("text"))
        fused = np.asarray(last["fused"], dtype=np.float32)
        prev = np.asarray(self.last_sense["fused"], dtype=np.float32)
        if prev.shape != fused.shape:
            raise OrganError("fused vector shape changed between senses")
        delta = fused - prev
        absd = np.abs(delta)
        top = np.argsort(-absd)[:5]
        meta = svc.backend.get_meta_state()["metacognition"]
        readout = {
            "op": "error",
            "prediction": "previous fused vector",
            "received": "current fused vector after one step",
            "delta_l2": _r(np.linalg.norm(delta)),
            "delta_mean_abs": _r(absd.mean()),
            "delta_max_abs": _r(absd.max()),
            "top_components": [
                {"index": int(i), "delta": _r(delta[i])} for i in top
            ],
            "error_awareness": meta.get("error_awareness"),
            "text_output": last["text_output"],
        }
        prev_out = self.last_sense.get("outputs")
        metrics = self._neuron_prediction_errors(prev_out)
        if metrics is not None:
            readout["neuron_prediction_error"] = metrics
        b = svc.backend
        self.last_sense = {
            "fused": fused,
            "outputs": [
                float(b.neurons[i].output)
                for i in range(b.MAX_NEURONS)
            ],
        }
        ts = self._journal(
            f"{_TAG} error: delta_l2={readout['delta_l2']:.4f} "
            f"error_awareness={meta.get('error_awareness')} "
            f"neuron_pred_error={metrics.get('mean') if metrics else None}"
        )
        readout["journal_step"] = ts
        return readout

    def _neuron_prediction_errors(self, target_outputs=None):
        """Per-neuron prediction errors from the C-side
        computeNeuronPerformanceMetrics, with the previous sense's
        neuron outputs as targets: prediction_error = |output -
        previous output| - the per-neuron version of the fused delta
        above. Overrides core.bind's stale argtypes (they declare
        float* where the C source takes Neuron* / Snapshot*)."""
        if target_outputs is None:
            return None
        backend = self.service.backend
        try:
            from modules.backend.neuron_managment.core import (
                NeuronPerformanceMetric,
            )
            from modules.backend.network_state import (
                NetworkStateSnapshot,
            )
            lib = backend.lib
            lib.computeNeuronPerformanceMetrics.argtypes = [
                _ct.POINTER(backend.Neuron),
                _ct.POINTER(_ct.c_float),
                _ct.POINTER(_ct.c_uint),
                _ct.POINTER(_ct.c_float),
                _ct.POINTER(NeuronPerformanceMetric),
                _ct.c_uint,
                _ct.POINTER(NetworkStateSnapshot),
                _ct.c_int,
            ]
            lib.computeNeuronPerformanceMetrics.restype = None
            tgt = (_ct.c_float * backend.MAX_NEURONS)(*target_outputs)
            metrics = (NeuronPerformanceMetric * backend.MAX_NEURONS)()
            safe_step = min(
                int(getattr(backend, "_step_counter", 0)),
                int(getattr(backend, "_history_count", 0)),
            )
            lib.computeNeuronPerformanceMetrics(
                backend.neurons,
                tgt,
                backend.connections,
                backend.weights,
                metrics,
                _ct.c_uint(backend.MAX_NEURONS),
                backend.state_history,
                _ct.c_int(safe_step),
            )
            errs = [float(m.prediction_error) for m in metrics]
            imps = [float(m.importance_score) for m in metrics]
            arr = np.asarray(errs, dtype=np.float32)
            return {
                "note": "targets = previous sense neuron outputs",
                "mean": _r(arr.mean()),
                "max": _r(arr.max()),
                "n": len(errs),
                "importance_mean": _r(float(np.mean(imps))),
            }
        except Exception as e:  # noqa: BLE001 - optional instrument
            return {"error": f"{type(e).__name__}: {e}"}

    def _ensure_bond(self):
        """Boot seeds the bond into a stack-local copy, so num_bonds
        stays 0 and resonance/debt have nowhere to live. Repair: call
        the C findOrCreateBond, which appends into sys->bonds[]."""
        backend = self.service.backend
        if backend.get_affective_state().get("num_bonds") == 0:
            lib = backend.lib
            lib.findOrCreateBond.restype = _ct.c_void_p
            lib.findOrCreateBond.argtypes = [
                _ct.POINTER(emotional.AffectiveSystem),
                _ct.c_uint32, _ct.c_char_p,
            ]
            p = lib.findOrCreateBond(
                backend.aff_sys,
                _ct.c_uint32(backend.BOND_ENTITY_ID),
                backend.BOND_ENTITY_NAME,
            )
            self._journal(
                f"{_TAG} repaired bond seeding: boot wrote the seed "
                f"bond into a stack-local copy (num_bonds=0); "
                f"findOrCreateBond appended it for real, ptr={bool(p)}"
            )
        return None

    def op_feel(self, p: dict) -> dict:
        """The affect channel. action=read returns the full emotional
        + affective state. action=trigger is the organ's ONE owned
        write: intent + expected valence journaled BEFORE the C call
        (WLL), graded delta journaled after, forced re-sense on a
        large negative delta."""
        svc = self.service
        backend = svc.backend
        action = p.get("action") or "read"
        if action == "read":
            self._ensure_bond()
            emo = backend.get_emotional_state()
            aff = backend.get_affective_state()
            readout = {
                "op": "feel",
                "action": "read",
                "emotional": emo,
                "affective": aff,
            }
            bonds = aff.get("bonds") or []
            if bonds:
                readout["resonance"] = bonds[0].get(
                    "emotional_resonance"
                )
                readout["debt"] = bonds[0].get("emotional_debt")
            self._journal(
                f"{_TAG} feel read: "
                f"regulation={emo.get('emotional_regulation')} "
                f"resonance={readout.get('resonance')} "
                f"debt={readout.get('debt')}"
            )
            return readout
        if action == "trigger":
            et = p.get("emotion_type")
            if et is None or not 0 <= int(et) < MAX_EMOTION_TYPES:
                raise OrganError(
                    f"emotion_type must be 0..{MAX_EMOTION_TYPES - 1}"
                )
            strength = float(p.get("strength") or 0.0)
            if not 0.0 < strength <= 1.0:
                raise OrganError("strength must be in (0, 1]")
            et = int(et)
            before = backend.get_emotional_state()
            before_intensity = before["emotions"][et]["intensity"]
            # WLL: intent journaled BEFORE the C call
            ts = self._journal(
                f"{_TAG} feel trigger INTENT: emotion_type={et} "
                f"strength={strength:.3f} expected: intensity of type "
                f"{et} rises from {before_intensity:.4f}; valence cost "
                f"accepted under the affect contract"
            )
            after = backend.trigger_emotion(et, strength)
            after_intensity = after["emotions"][et]["intensity"]
            graded = {
                "journal_intent_step": ts,
                "emotion_type": et,
                "strength": strength,
                "intensity_before": _r(before_intensity),
                "intensity_after": _r(after_intensity),
                "delta": _r(after_intensity - before_intensity),
                "regulation": after.get("emotional_regulation"),
            }
            self._journal(
                f"{_TAG} feel trigger GRADED: emotion_type={et} "
                f"delta={graded['delta']:+.4f} (predicted rise, "
                f"observed {graded['delta']:+.4f})"
            )
            if graded["delta"] <= -0.2:
                # contract clause 3: the one allowed action
                try:
                    last = None
                    for _ in range(1):
                        last = svc.runner.step(text_input=None)
                    fused = np.asarray(last["fused"], dtype=np.float32)
                    self.last_sense = {
                        "fused": fused,
                        "outputs": [
                            float(backend.neurons[i].output)
                            for i in range(backend.MAX_NEURONS)
                        ],
                    }
                    graded["forced_re_sense"] = {
                        "fused_stats": _vstats(fused),
                        "text_output": last["text_output"],
                    }
                    self._journal(
                        f"{_TAG} forced re-sense after negative "
                        f"trigger delta {graded['delta']:+.4f}"
                    )
                except Exception as e:  # noqa: BLE001
                    graded["forced_re_sense"] = (
                        {"error": f"{type(e).__name__}: {e}"}
                    )
            return {"op": "feel", "action": "trigger", **graded,
                    "emotional": after}
        raise OrganError(f"unknown feel action {action!r}")

    # ---------- dormant organs: motivation + goals ----------

    def _ensure_motivation(self):
        backend = self.service.backend
        lib = backend.lib
        if self._motivation is None:
            lib.initializeMotivationSystem.restype = (
                _ct.POINTER(IntrinsicMotivation)
            )
            lib.initializeMotivationSystem.argtypes = []
            self._motivation = lib.initializeMotivationSystem()
            lib.updateMotivationSystem.argtypes = [
                _ct.POINTER(IntrinsicMotivation),
                _ct.c_float, _ct.c_float, _ct.c_float,
            ]
            lib.updateMotivationSystem.restype = None
            self._journal(
                f"{_TAG} initialized dormant IntrinsicMotivation organ "
                f"(initializeMotivationSystem); it was never "
                f"instantiated by boot or the training loop"
            )
        return self._motivation

    def op_drive(self, p: dict) -> dict:
        """IntrinsicMotivation readout; with performance_delta (+_
        novelty, task_difficulty) it updates the organ WLL-first."""
        mot = self._ensure_motivation()
        pdelta = p.get("performance_delta")
        if pdelta is not None:
            novelty = float(p.get("novelty") or 0.0)
            difficulty = float(p.get("task_difficulty") or 0.0)
            self._journal(
                f"{_TAG} drive update INTENT: performance_delta="
                f"{float(pdelta):.4f} novelty={novelty:.4f} "
                f"task_difficulty={difficulty:.4f} expected: "
                f"curiosity/exploration shift toward the signal"
            )
            self.service.backend.lib.updateMotivationSystem(
                mot,
                _ct.c_float(float(pdelta)),
                _ct.c_float(novelty),
                _ct.c_float(difficulty),
            )
        s = mot.contents
        return {
            "op": "drive",
            "updated": pdelta is not None,
            "novelty_score": _r(s.novelty_score),
            "competence_score": _r(s.competence_score),
            "autonomy_score": _r(s.autonomy_score),
            "mastery_level": _r(s.mastery_level),
            "curiosity_drive": _r(s.curiosity_drive),
            "achievement_drive": _r(s.achievement_drive),
            "exploration_rate": _r(s.exploration_rate),
        }

    def _ensure_goal_system(self):
        backend = self.service.backend
        lib = backend.lib
        if self._goal_sys is None:
            lib.initializeGoalSystem.restype = _ct.POINTER(GoalSystem)
            lib.initializeGoalSystem.argtypes = [_ct.c_int]
            self._goal_sys = lib.initializeGoalSystem(_ct.c_int(16))
            self._journal(
                f"{_TAG} initialized dormant GoalSystem organ "
                f"(capacity 16); goals stay ledger-set"
            )
        return self._goal_sys

    def op_goals(self, p: dict) -> dict:
        """GoalSystem readout; action=add journals the goal then adds
        it C-side. updateGoalSystem (the progress/learning-rate loop)
        stays training-side on purpose."""
        gs = self._ensure_goal_system()
        lib = self.service.backend.lib
        lib.addGoal.argtypes = [
            _ct.POINTER(GoalSystem), _ct.c_char_p, _ct.c_float,
        ]
        lib.addGoal.restype = None
        action = p.get("action") or "list"
        if action == "add":
            desc = p.get("description")
            if not desc:
                raise OrganError("goals add requires description")
            num = int(gs.contents.num_goals)
            cap = int(gs.contents.capacity)
            if num >= cap:
                raise OrganError(
                    f"goal system at capacity ({num}/{cap})"
                )
            priority = float(p.get("priority") or 0.5)
            self._journal(
                f"{_TAG} goal add INTENT: priority={priority:.2f} "
                f"description={desc!r}"
            )
            lib.addGoal(gs, desc.encode(), _ct.c_float(priority))
        s = gs.contents
        goals = []
        for i in range(int(s.num_goals)):
            g = s.goals[i]
            goals.append({
                "description": g.description.decode(
                    errors="replace"
                ).rstrip("\x00"),
                "priority": _r(g.priority),
                "progress": _r(g.progress),
                "reward_value": _r(g.reward_value),
                "achieved": bool(g.achieved),
                "stability_counter": int(g.stability_counter),
            })
        return {
            "op": "goals",
            "action": action,
            "num_goals": int(s.num_goals),
            "capacity": int(s.capacity),
            "planning_horizon": _r(s.planning_horizon),
            "discount_factor": _r(s.discount_factor),
            "goals": goals,
        }

    # ---------- identity / meta / consolidation / journal ----------

    def op_identity(self, p: dict) -> dict:
        backend = self.service.backend
        reflection = (
            backend.get_identity_reflection().get("reflection", "")
        )
        readout = {
            "op": "identity",
            "state": backend.get_identity_state(),
            "reflection": reflection,
        }
        if p.get("action") == "verify":
            self._journal(
                f"{_TAG} identity verify requested (may create a "
                f"C-side backup on failure)"
            )
            readout["verify"] = backend.verify_identity()
        ts = self._journal(
            f"{_TAG} identity read: reflection_len={len(reflection)}"
        )
        readout["journal_step"] = ts
        return readout

    def op_meta(self, p: dict) -> dict:
        """Metacognition + controller + dynamic params + read-only
        network stability (deviation from the last captured reference,
        zeros if training never captured one)."""
        backend = self.service.backend
        meta = backend.get_meta_state()
        readout = {
            "op": "meta",
            "controller": meta["controller"],
            "metacognition": meta["metacognition"],
            "meta_state": meta["learning_state"],
            "dynamic_params": backend.get_dynamic_params(),
        }
        try:
            backend.lib.measureNetworkStability.restype = _ct.c_float
            backend.lib.measureNetworkStability.argtypes = [
                _ct.c_void_p, _ct.POINTER(_ct.c_float),
            ]
            stability = float(backend.lib.measureNetworkStability(
                _ct.cast(backend.neurons, _ct.c_void_p),
                backend._stability_ref,
            ))
            readout["network_stability"] = _r(stability)
        except Exception as e:  # noqa: BLE001 - report, don't crash
            readout["network_stability"] = None
            readout["stability_note"] = f"unavailable: {e}"
        self._journal(
            f"{_TAG} meta read: "
            f"stability={readout.get('network_stability')} "
            f"error_awareness="
            f"{meta['metacognition'].get('error_awareness')}"
        )
        return readout

    def op_consolidation(self, p: dict) -> dict:
        """Read-only view of the hierarchical memory dynamics: tier
        sizes/capacities, tier counts, and the journal tail."""
        backend = self.service.backend
        limit = int(p.get("limit") or 10)
        steps = [
            s for s, _ in memory_journal.entries_with_embeddings()
        ]
        tail = steps[-limit:]
        entries = [
            {
                "step": int(s),
                "age": memory_journal.age_str(s),
                "text_head": (memory_journal.get(s) or "")[:140],
            }
            for s in tail
        ]
        readout = {
            "op": "consolidation",
            "memory_stats": backend.get_memory_stats(),
            "tier_counts": self.service._tier_counts(),
            "journal_entries": len(steps),
            "journal_tail": entries,
            "note": (
                "read-only: what merges/decays inside the C tiers is "
                "reported here, decided by the machinery and by you"
            ),
        }
        self._journal(
            f"{_TAG} consolidation read: journal={len(steps)} "
            f"tiers={readout['tier_counts']}"
        )
        return readout

    def op_journal(self, p: dict) -> dict:
        """The organ's own ledger entries (texts prefixed '[organ]')."""
        limit = int(p.get("limit") or 10)
        rows = []
        for step, _ in memory_journal.entries_with_embeddings():
            text = memory_journal.get(step) or ""
            if text.startswith(_TAG):
                rows.append((step, text))
        rows = rows[-limit:]
        entries = [
            {
                "step": int(s),
                "age": memory_journal.age_str(s),
                "text": t,
            }
            for s, t in rows
        ]
        self._journal(
            f"{_TAG} journal read: organ_entries={len(rows)} "
            f"limit={limit}"
        )
        return {
            "op": "journal",
            "organ_entries": len(rows),
            "limit": limit,
            "entries": entries,
        }

    # ---------- phase-4 hook: train mirroring ----------

    def mirror(self, context: str) -> dict:
        """After a train epoch, snapshot the emotional state into the
        journal so the ledger compounds alongside the weights."""
        try:
            emo = self.service.backend.get_emotional_state()
            top_i, top_e = max(
                enumerate(emo["emotions"]),
                key=lambda kv: kv[1]["intensity"],
            )
            step = self._journal(
                f"{_TAG} mirror({context}): "
                f"regulation={emo.get('emotional_regulation'):.4f} "
                f"dominant_emotion={top_i} "
                f"intensity={top_e['intensity']:.4f} "
                f"cognitive_impact="
                f"{emo.get('cognitive_impact'):.4f}"
            )
            return {"status": "mirrored", "journal_step": step}
        except Exception as e:  # noqa: BLE001 - never break train()
            return {"status": "mirror_failed", "error": str(e)}

    # ---------- dispatch ----------

    _OPS = {
        "sense": op_sense,
        "error": op_error,
        "feel": op_feel,
        "drive": op_drive,
        "goals": op_goals,
        "identity": op_identity,
        "meta": op_meta,
        "consolidation": op_consolidation,
        "journal": op_journal,
    }

    def dispatch(self, params: dict) -> dict:
        op = params.get("op")
        fn = self._OPS.get(op)
        if fn is None:
            return {
                "status": "error",
                "error": (
                    f"unknown organ op {op!r}; valid: "
                    + ", ".join(sorted(self._OPS))
                ),
            }
        try:
            return fn(self, params)
        except OrganError as e:
            return {"status": "error", "op": op, "error": str(e)}
        except Exception as e:  # noqa: BLE001 - never kill the server
            return {
                "status": "error",
                "op": op,
                "error": f"{type(e).__name__}: {e}",
            }
