"""
Problem 29 — Automatic Mind-Like Save & Recall Middleware (neuro_brain.automem)
--------------------------------------------------------------------------------
Sits transparently between a user and ANY AI platform so neither the user nor
the LLM has to manually call `remember()` or `recall()`:
  - before_turn(text) : Auto-Recall (~3 ms CPU). Injects verified memory ONLY
                        when confidence >= thresh; otherwise <ABSTAIN> (nothing injected).
  - after_turn(text)  : Auto-Save + live Benna-Fusi continual learning update.
  - process_turn(text): Recall first, then remember (exact human-mind order!).
  - Emits compact events to `~/.neuro/live_events.jsonl` (0600 private) for `neuro-ui`.
  - Also supports stdin JSON hook mode (`--hook-recall`, `--hook-save`) for agent hooks.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

from .brain import NeuroBrain
from .cortex import tokenize_clean

NEURO_HOME = os.path.expanduser("~/.neuro")
DEFAULT_STATE_PATH = os.path.join(NEURO_HOME, "auto_plastic_state.json")
DEFAULT_LOG_PATH = os.path.join(NEURO_HOME, "auto_memories.jsonl")
DEFAULT_EVENTS_PATH = os.path.join(NEURO_HOME, "live_events.jsonl")


def _ensure_private_dir(path: str):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, mode=0o700, exist_ok=True)


def _append_private_jsonl(path: str, obj: dict):
    _ensure_private_dir(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
    finally:
        os.close(fd)


class AutoMemoryMiddleware:
    """Automatic Save & Recall wrapper around the ONE unified NeuroBrain."""

    def __init__(
        self,
        brain: NeuroBrain = None,
        state_path: str = DEFAULT_STATE_PATH,
        log_path: str = DEFAULT_LOG_PATH,
        events_path: str = DEFAULT_EVENTS_PATH,
        thresh: float = 0.65,
        mode: str = "unified",
        emit_events: bool = True,
        persist: bool = True,
        min_surprise_mass: float = 1.6,
        dup_sim_thresh: float = 0.90,
    ):
        self.brain = brain if brain is not None else NeuroBrain(plastic_mode=True)
        self.state_path = state_path
        self.log_path = log_path
        self.events_path = events_path
        self.thresh = thresh
        self.mode = mode
        self.emit_events = emit_events
        self.persist = persist
        self.min_surprise_mass = min_surprise_mass
        self.dup_sim_thresh = dup_sim_thresh

        if self.persist:
            self.brain.load_plasticity(self.state_path)
            self._replay_saved_memories()

    def _replay_saved_memories(self):
        if not os.path.exists(self.log_path):
            return
        with open(self.log_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                # Reload into in-memory brain without re-incrementing persisted plasticity
                prev = self.brain.plastic_mode
                self.brain.plastic_mode = False
                self.brain.learn(
                    rec.get("text", ""),
                    speaker=rec.get("speaker", ""),
                    date_time=rec.get("date_time", ""),
                    conv_id=rec.get("conv_id", "default"),
                )
                self.brain.plastic_mode = prev

    def _emit(self, event_type: str, payload: dict):
        if not self.emit_events:
            return
        _append_private_jsonl(self.events_path, {
            "ts": round(time.time(), 3),
            "event": event_type,
            **payload,
        })

    def before_turn(self, user_text: str, conv_id: str = "default") -> dict:
        """Auto-Recall BEFORE the AI responds (zero manual tool call)."""
        t0 = time.perf_counter()
        best, top_p, conf, sig = self.brain.recall(
            user_text, conv_id=conv_id, top_k=5, thresh=self.thresh, mode=self.mode
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        abstained = best is None
        injected = "" if abstained else f"[Neuro Memory · conf={conf:.2f}] {best}"

        self._emit(
            "auto_abstain" if abstained else "auto_recall",
            {
                "conv_id": conv_id,
                "conf": round(conf, 4),
                "abstained": abstained,
                "latency_ms": ms,
                "matched": "" if abstained else best[:120],
            },
        )
        return {
            "recalled": best,
            "confidence": round(conf, 4),
            "abstained": abstained,
            "signals": {k: round(float(v), 4) for k, v in sig.items()},
            "injected_context": injected,
            "latency_ms": ms,
        }

    def importance_score(self, text: str, conv_id: str = "default") -> dict:
        """
        Autonomous zero-rule importance decision using ONLY NeuroBrain's own signals:
          1. Surprise mass from 150K-turn lifetime + live Benna-Fusi familiarity
             (common chit-chat like 'hi / ok / thanks' -> low mass -> skipped!)
          2. Novelty check via shared v5a neural meaning similarity
             (near-duplicate repeats -> skipped!)
        ZERO regexes, ZERO hardcoded stopword/greeting lists!
        """
        toks = set(tokenize_clean(text))
        if not toks:
            return {"save": False, "reason": "empty", "surprise_mass": 0.0, "max_dup_sim": 0.0}

        imps = [self.brain.word_importance(w) for w in toks]
        # Sum excess information density above low-information background
        surprise_mass = sum(max(0.0, imp - 0.35) for imp in imps)
        if surprise_mass < self.min_surprise_mass:
            return {
                "save": False,
                "reason": "low_surprise",
                "surprise_mass": round(surprise_mass, 3),
                "max_dup_sim": 0.0,
            }

        # Check semantic novelty against already-stored memories in this conversation
        max_dup = 0.0
        existing = self.brain._memories.get(conv_id, [])
        if existing:
            qv = self.brain.cortex.shared.encode(text)
            for mem in existing[-50:]:
                raw_m = mem["text"].split(": ", 1)[-1] if ": " in mem["text"] else mem["text"]
                mv = self.brain.cortex.shared.encode(raw_m)
                sim = float((qv @ mv))
                if sim > max_dup:
                    max_dup = sim
            if max_dup >= self.dup_sim_thresh:
                return {
                    "save": False,
                    "reason": "duplicate",
                    "surprise_mass": round(surprise_mass, 3),
                    "max_dup_sim": round(max_dup, 3),
                }

        return {
            "save": True,
            "reason": "important",
            "surprise_mass": round(surprise_mass, 3),
            "max_dup_sim": round(max_dup, 3),
        }

    def after_turn(
        self,
        text: str,
        speaker: str = "user",
        date_time: str = "",
        conv_id: str = "default",
    ) -> dict:
        """Autonomously decide whether a turn is important; save + learn ONLY if so."""
        t0 = time.perf_counter()
        clean = (text or "").strip()
        if not clean:
            return {"saved": False, "reason": "empty", "latency_ms": 0.0}
        # Questions trigger recall rather than overwriting factual memory with echoes.
        if clean.endswith("?"):
            return {"saved": False, "reason": "question", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

        dec = self.importance_score(clean, conv_id=conv_id)
        if not dec["save"]:
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self._emit("auto_skip", {"conv_id": conv_id, "reason": dec["reason"], "surprise": dec["surprise_mass"]})
            return {"saved": False, **dec, "latency_ms": ms}

        if not date_time:
            date_time = datetime.now().strftime("%Y-%m-%d %H:%M")

        saved = self.brain.learn(clean, speaker=speaker, date_time=date_time, conv_id=conv_id)
        if saved and self.persist:
            _append_private_jsonl(self.log_path, {
                "text": clean,
                "speaker": speaker,
                "date_time": date_time,
                "conv_id": conv_id,
            })
            self.brain.save_plasticity(self.state_path)

        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._emit("auto_save", {
            "conv_id": conv_id,
            "saved": saved,
            "speaker": speaker,
            "surprise": dec["surprise_mass"],
            "latency_ms": ms,
        })
        return {"saved": saved, "date_time": date_time, **dec, "latency_ms": ms}

    def process_turn(
        self,
        user_text: str,
        speaker: str = "user",
        date_time: str = "",
        conv_id: str = "default",
    ) -> dict:
        """Human-mind order: Auto-Recall context BEFORE saving the new utterance."""
        recall_res = self.before_turn(user_text, conv_id=conv_id)
        save_res = self.after_turn(user_text, speaker=speaker, date_time=date_time, conv_id=conv_id)
        return {"recall": recall_res, "save": save_res}


def main():
    ap = argparse.ArgumentParser(description="Neuro Auto-Memory Middleware (Problem 29)")
    ap.add_argument("--hook-recall", action="store_true", help="Read JSON {prompt} from stdin, emit injected context")
    ap.add_argument("--hook-save", action="store_true", help="Read JSON {prompt} from stdin, auto-save")
    ap.add_argument("--conv", default="default")
    ap.add_argument("--thresh", type=float, default=0.65)
    args = ap.parse_args()

    mw = AutoMemoryMiddleware(thresh=args.thresh)
    if args.hook_recall or args.hook_save:
        raw = sys.stdin.read().strip()
        data = json.loads(raw) if raw else {}
        text = str(data.get("prompt") or data.get("text") or "").strip()
        if args.hook_recall:
            res = mw.before_turn(text, conv_id=args.conv)
            print(json.dumps(res, ensure_ascii=False))
        else:
            res = mw.after_turn(text, conv_id=args.conv)
            print(json.dumps(res, ensure_ascii=False))
    else:
        print("Use --hook-recall or --hook-save with JSON on stdin.")


if __name__ == "__main__":
    main()
