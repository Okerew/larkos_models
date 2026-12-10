"""Runs queued Larkos self-prompts in the background.

A separate process on purpose: a crash here must not touch the
frontend. Every cycle it pops the highest-priority oldest queued
follow-up from the queue file (data/self_prompts.jsonl by
default) and POSTs it to the frontend as an autonomous session
(larkos_autonomous: true), which answers it under a tighter
self-prompt policy and may defer at most one new follow-up of
its own - bounded growth.

Safety rails, all deterministic:
- the kill switch (data/selfprompt_paused) is checked every tick;
  touching the file pauses everything within seconds
- a daily quota counts daemon sessions in the ledger, so the
  wallet is protected by a counter, not by the model's judgment
- a follow-up whose hash ran in the last 24 h is never re-run
  (echo guard), and failed runs get an exponential backoff
- optional quiet hours so it thinks only when it costs nothing
- once a week it runs the audit prompt instead: read the journal,
  check own claims for consistency, memorize what drifted

Run from the project root, next to larkos_api.py:
    python selfprompt_daemon.py

Environment:
    LARKOS_FRONTEND_URL   frontend base url, default
                          http://127.0.0.1:8421
    LARKOS_API_KEY        sent as X-LARKOS-API-KEY to the frontend,
                          required when the frontend enforces it
    LARKOS_SELF_PROMPT_INTERVAL   hours between cycles, default 6
    LARKOS_SELF_PROMPT_MAX_PER_DAY  daemon sessions per rolling
                          24 h, default 6
    LARKOS_SELF_PROMPT_QUIET_HOURS  "HH-HH" idle window (e.g.
                          "8-22" = do not run during the day),
                          default empty = always allowed
    LARKOS_SELF_PROMPT_AUDIT_DAYS   weekly audit cadence in days,
                          default 7
    LARKOS_QUEUE_PATH / LARKOS_SELF_PROMPT_LEDGER_PATH /
    LARKOS_SELF_PROMPT_KILL_SWITCH  same as the frontend, see
                          modules/selfprompt.py
"""

import logging
import os
import time
import uuid
from pathlib import Path

import httpx

# .env next to this file, optional - plain environment variables
# win over the file, same rule as the frontend
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

from modules.selfprompt import (
    SelfPromptPolicy,
    ledger_append,
    ledger_daemon_runs,
    ledger_last_audit,
    ledger_recent_run_hashes,
    prompt_hash,
    queue_load,
    queue_pop,
    queue_save,
)

_log = logging.getLogger("larkos.selfprompt_daemon")

_FRONTEND_URL = os.environ.get(
    "LARKOS_FRONTEND_URL", "http://127.0.0.1:8421"
)
_API_KEY = os.environ.get("LARKOS_API_KEY", "")
_INTERVAL_H = float(
    os.environ.get("LARKOS_SELF_PROMPT_INTERVAL", "6")
)
_MAX_PER_DAY = int(
    os.environ.get("LARKOS_SELF_PROMPT_MAX_PER_DAY", "6")
)
_QUIET_HOURS = os.environ.get("LARKOS_SELF_PROMPT_QUIET_HOURS", "")
_AUDIT_DAYS = float(
    os.environ.get("LARKOS_SELF_PROMPT_AUDIT_DAYS", "7")
)
# the kill switch must be noticed within seconds, so the main
# loop ticks fast and only does work every interval
_TICK_S = 5.0
_BACKOFF_BASE_S = 3600.0

_AUDIT_PROMPT = (
    "Weekly self-audit: recall your own memory journal entries "
    "from the last week, run larkos_check_consistency on the "
    "claims you made, and write one larkos_memorize entry naming "
    "what drifted. Then, using larkos_organ: read op=meta and "
    "op=identity, and op=feel with action=read, and note in the "
    "same larkos_memorize entry anything that looks off "
    "(error_awareness, stability, emotional debt). Nothing gets "
    "deleted or rewritten - report only. Then finish."
)


def _in_quiet_hours(now: time.struct_time) -> bool:
    # "22-8" = idle from 22:00 to 08:00; wraps over midnight
    if not _QUIET_HOURS or "-" not in _QUIET_HOURS:
        return False
    try:
        a, b = _QUIET_HOURS.split("-", 1)
        start, end = int(a), int(b)
    except ValueError:
        return False
    h = now.tm_hour
    if start <= end:
        return start <= h < end
    return h >= start or h < end


def _post_session(prompt: str, run_id: str) -> tuple[dict | None, str]:
    body = {
        "model": "larkos",
        "larkos_autonomous": True,
        "larkos_run_id": run_id,
        "messages": [
            {
                "role": "user",
                "content": f"[autonomous session] {prompt}",
            }
        ],
    }
    try:
        r = httpx.post(
            _FRONTEND_URL + "/v1/chat/completions",
            json=body,
            headers={"X-LARKOS-API-KEY": _API_KEY},
            timeout=1800.0,
        )
        r.raise_for_status()
        return r.json(), ""
    except httpx.HTTPStatusError as e:
        code = e.response.status_code
        note = f"frontend rejected the session: HTTP {code}"
        if code in (401, 403):
            note += " (check LARKOS_API_KEY)"
        _log.warning("autonomous session failed: %s", note)
        return None, note
    except (httpx.HTTPError, ValueError) as e:
        _log.warning("autonomous session failed: %s", e)
        return None, f"frontend unreachable: {e}"


def _daemon_ledger_line(entry: dict, ok: bool, note: str) -> dict:
    return {
        "ts": time.time(),
        "mode": "autonomous",
        "decision": "continue",
        "topic": entry.get("topic", ""),
        "priority": entry.get("priority", 2),
        "action": "run" if ok else "deny",
        "deny_reason": note,
        "chain_depth": 0,
        "tokens_used": 0,
        "duration_s": 0.0,
        "prompt_hash": entry.get("prompt_hash", ""),
        "daemon": True,
    }


def run_cycle(policy: SelfPromptPolicy) -> None:
    now = time.time()
    if ledger_daemon_runs(policy.ledger_path) >= _MAX_PER_DAY:
        _log.info("daily quota reached (%d), skipping", _MAX_PER_DAY)
        return

    entries = queue_load(policy.queue_path)
    recent = ledger_recent_run_hashes(policy.ledger_path)

    if now - ledger_last_audit(policy.ledger_path) >= (
        _AUDIT_DAYS * 86400.0
    ):
        run_id = "audit-" + uuid.uuid4().hex[:8]
        _log.info("running weekly audit")
        resp, note = _post_session(_AUDIT_PROMPT, run_id)
        audit_entry = {
            "topic": "weekly_audit",
            "priority": 0,
            "prompt_hash": prompt_hash(_AUDIT_PROMPT),
        }
        line = _daemon_ledger_line(
            audit_entry, resp is not None,
            "" if resp is not None else note,
        )
        line["audit"] = True
        ledger_append(policy.ledger_path, line)
        if resp is None:
            return

    entry = queue_pop(entries, now, recent)
    if entry is None:
        _log.info("nothing runnable in the queue")
        return
    run_id = "run-" + uuid.uuid4().hex[:8]
    _log.info(
        "running queued self-prompt [p%s] %s",
        entry.get("priority"), entry.get("topic"),
    )
    resp, note = _post_session(entry.get("follow_up_prompt", ""), run_id)
    if resp is None:
        # never crash, never hot-loop: exponential backoff on the
        # entry itself, it stays queued for a later cycle
        entry["runs"] = int(entry.get("runs") or 0) + 1
        entry["next_not_before"] = now + _BACKOFF_BASE_S * (
            2 ** entry["runs"]
        )
        queue_save(policy.queue_path, entries)
        ledger_append(policy.ledger_path, _daemon_ledger_line(
            entry, False, f"frontend unreachable, backing off: {note}",
        ))
        return
    entry["state"] = "done"
    entry["done_ts"] = time.time()
    queue_save(policy.queue_path, entries)
    ledger_append(
        policy.ledger_path, _daemon_ledger_line(entry, True, "")
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    policy = SelfPromptPolicy.from_env()
    _log.info(
        "up: queue=%s interval=%.1fh quota=%d/day quiet=%s",
        policy.queue_path, _INTERVAL_H, _MAX_PER_DAY,
        _QUIET_HOURS or "none",
    )
    next_run = 0.0
    was_paused = False
    while True:
        now = time.time()
        paused = os.path.exists(policy.kill_switch)
        if paused != was_paused:
            _log.info(
                "kill switch %s",
                "present, paused" if paused else "removed, resuming",
            )
            was_paused = paused
        if (
            now >= next_run
            and not paused
            and not _in_quiet_hours(time.localtime(now))
        ):
            try:
                run_cycle(policy)
            except Exception as e:
                # the daemon must never die: log and keep ticking
                _log.exception("cycle failed: %s", e)
            next_run = now + _INTERVAL_H * 3600.0
        time.sleep(_TICK_S)


if __name__ == "__main__":
    main()
