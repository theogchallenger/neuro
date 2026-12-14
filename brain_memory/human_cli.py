"""Interactive Conversational & X-Ray CLI for HumanBrain (v3 MVP)."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Dict, Tuple

from .embedder import MiniLMEmbedder, _load_dotenv
from .human_brain import HumanBrain


def generate_answer(
    api_key: str,
    query: str,
    context: str,
    model: str = "gemini-flash-lite-latest",
    timeout: int = 30,
) -> Tuple[str, Dict[str, int]]:
    """Calls Gemini generateContent with recalled HumanBrain context."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    if HumanBrain._is_preference_query(query):
        pfc_rule = "Give personalized recommendations or advice tailored to the user's preferences, habits, and setup shown in the memories below.\n"
        abs_rule = ""
    elif HumanBrain._is_multi_session_query(query):
        pfc_rule = "First list each relevant session's item or number on its own line, then give the final total/count concisely.\n"
        abs_rule = "Ignore unrelated distractor sessions; only say you don't know if none of the sessions contain relevant items.\n"
    elif HumanBrain._is_temporal_query(query):
        pfc_rule = "Use the session [date] stamps and relative words (today, yesterday, last week) to compute exact dates or chronological order.\n"
        abs_rule = "Verify every specific entity, number, and relation in the question; if the exact requested fact is missing or mismatched, say you don't know.\n"
    else:
        pfc_rule = ""
        abs_rule = "Verify every specific entity, number, and relation in the question; if the exact requested fact is missing or mismatched, say you don't know.\n"
    prompt = (
        "You are a helpful assistant with persistent personal memory.\n"
        "Answer the user's question concisely using the recalled memories below.\n"
        f"{pfc_rule}{abs_rule}\n"
        f"Recalled Memories:\n{context}\n\n"
        f"User Question: {query}"
    )
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return f"[LLM HTTP {exc.code}] {body[:200]}", {}
    except urllib.error.URLError as exc:
        return f"[LLM Network Error] {exc.reason}", {}

    candidates = data.get("candidates", [])
    text = "(No response generated)"
    if candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        if parts:
            text = parts[0].get("text", text).strip()

    usage = data.get("usageMetadata", {})
    tokens = {
        "prompt": int(usage.get("promptTokenCount", 0)),
        "output": int(usage.get("candidatesTokenCount", 0)),
        "total": int(usage.get("totalTokenCount", 0)),
    }
    return text, tokens


def main() -> None:
    _load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY", "")
    try:
        embedder = MiniLMEmbedder()
    except RuntimeError as exc:
        print(f"[HumanBrain v3] {exc}")
        sys.exit(1)

    db_path = os.environ.get("HUMAN_BRAIN_DB", ".human_brain.db")
    brain = HumanBrain(embedder, db_path=db_path)
    total_branches = sum(len(n._active_branches()) for n in brain.neurons.values())
    print(
        f"HumanBrain v3 MVP ready (embedder=all-MiniLM-L6-v2, db={db_path}, "
        f"neurons={len(brain.neurons)}, memories={total_branches})."
    )
    print("Commands: /learn <tag>|<text> | /slot <slot>|<text> | /forget <text> | /inspect | /sleep | /reset <tag> | /help | /quit")

    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/help":
            print("Commands: /learn <tag>|<text> | /slot <slot>|<text> | /forget <text> | /inspect | /sleep | /reset <tag> | /quit")
            continue
        if line.startswith("/forget "):
            text = line[len("/forget ") :].strip()
            print(brain.learn(text, outcome=-1.0, force=True))
            continue
        if line.lower().startswith(("no, that's wrong", "no that's wrong", "wrong, ", "/wrong ")):
            correction = line.split(" ", 1)[1] if line.startswith("/wrong ") else line
            print(brain.correct_last_recall(correction_text=correction, context_tag="chat"))
            print("Assistant> Got it — corrected and reconsolidated.")
            continue
        if line == "/sleep":
            print(brain.sleep_all())
            continue
        if line.startswith("/reset"):
            tag = line.split(maxsplit=1)[1] if " " in line else "general"
            brain.lc_ne_network_reset(new_context_tag=tag)
            print(f"[LC-NE RESET] New context={tag}")
            continue
        if line == "/inspect":
            if not brain.neurons:
                print("  (empty brain)")
                continue
            for nid, n in brain.neurons.items():
                active = n._active_branches()
                print(
                    f"  Neuron={nid} kir2={n.kir2_state} thr={n.threshold} "
                    f"atp={round(n.atp, 2)} memories={len(active)}"
                )
                for b in active:
                    status = "SUPERSEDED" if b.superseded else ("LOCKED" if b.kibra_locked else "LABILE")
                    slot_str = f" slot={b.slot}" if b.slot else ""
                    print(
                        f"    - [{status}] b#{b.branch_id} seq={int(b.distance)}{slot_str}: "
                        f"{b.payload_text[:80]}"
                    )
            continue
        if line.startswith("/slot "):
            payload = line[len("/slot "):]
            if "|" not in payload:
                print("Usage: /slot <slot_name>|<fact text>")
                continue
            slot, text = payload.split("|", 1)
            print(brain.learn(text.strip(), context_tag="fact", slot=slot.strip()))
            continue
        if line.startswith("/learn "):
            payload = line[len("/learn "):]
            tag, text = (payload.split("|", 1) if "|" in payload else ("general", payload))
            print(brain.learn(text.strip(), context_tag=tag.strip()))
            continue

        mode = brain.classify_ach_mode(line)
        if mode == "ENCODING":
            learn_rep = brain.learn(line, context_tag="chat")
            print(
                f"[ACh:ENCODING] mode={learn_rep.get('mode')} "
                f"neuron={learn_rep.get('neuron_id')} superseded={learn_rep.get('superseded_count', 0)}"
            )
            print("Assistant> Got it — remembered.")
            continue

        res = brain.wake(line)
        print(
            f"[ACh:RETRIEVAL][X-RAY] reason={res.reason} fired={len(res.fired_neurons)} "
            f"neurons={res.neurons_scanned}/{len(brain.neurons)} sim_ops={res.similarity_ops} "
            f"fly_skipped={res.flyhash_skipped} cue_entities={res.query_entities}"
        )
        for c in res.conflicts:
            print(f"  [dCaAP CONFLICT] {c}")
        for f in res.fired_neurons:
            via = f" via={f.activated_entities}" if f.activated_entities else ""
            print(
                f"  -> FIRED {f.neuron_id} b#{f.matched_branch} score={f.drive}{via} | "
                f"{f.recalled_payload[:70]}"
            )

        if not res.fired_neurons:
            print("\nAssistant> I don't have any relevant memory about that yet.")
            print("[TOKENS] prompt=0 output=0 total=0 (zero-power abstention)")
            continue

        context = brain.build_context(res)
        if not api_key:
            print(f"\nAssistant> (Offline recall — no GEMINI_API_KEY)\n{context}")
            print("[TOKENS] prompt=0 output=0 total=0 (offline)")
            continue
        answer, tokens = generate_answer(api_key, line, context)
        if answer.startswith("[LLM HTTP 429]"):
            print(f"\nAssistant> (Gemini quota reached — offline recall)\n{context}")
            print("[TOKENS] prompt=0 output=0 total=0 (offline fallback)")
            continue
        print(f"\nAssistant> {answer}")
        if tokens:
            print(
                f"[TOKENS] prompt={tokens['prompt']} output={tokens['output']} "
                f"total={tokens['total']}"
            )


if __name__ == "__main__":
    main()
