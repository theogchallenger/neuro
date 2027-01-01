"""
Simulates external AI platforms (Claude, Cursor, Antigravity) calling local Neuro!
Watch http://127.0.0.1:8765 in your browser while this runs — every memory and
question lights up the neural graph and CA3/CA1 trace in REAL TIME via SSE!

Usage:
  python3 simulate_ai_agent.py
"""
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8765"


def post(path, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    print("Simulating external AI agents talking to local Neuro...")
    steps = [
        ("reset",  "/api/reset",  {"source": "antigravity", "confirm": True}),
        ("ingest", "/api/ingest", {"source": "claude",      "speaker": "Atul", "date_time": "1 Jan 2027", "text": "I am using Instinct AI for research purposes only"}),
        ("ingest", "/api/ingest", {"source": "cursor",      "speaker": "Atul", "date_time": "1 Jan 2027", "text": "I use AntiGravity for coding purposes only"}),
        ("ingest", "/api/ingest", {"source": "antigravity", "speaker": "Atul", "date_time": "1 Jan 2027", "text": "I use Muse AI for video purposes only"}),
        ("recall", "/api/recall", {"source": "claude",      "query": "What does Instinct AI do in my team?", "threshold": 0.65}),
        ("recall", "/api/recall", {"source": "cursor",      "query": "What does AntiGravity do in my team?", "threshold": 0.65}),
        ("recall", "/api/recall", {"source": "antigravity", "query": "What does Integrity do in my team?",   "threshold": 0.65}),
    ]
    for kind, path, payload in steps:
        res = post(path, payload)
        src = payload["source"].upper()
        if kind == "recall":
            print(f"  [{src:11s}] RECALL -> {res['verdict']:7s} | conf={res['confidence']:.3f} | {res['latency_ms']:.2f} ms | {payload['query']}")
        elif kind == "ingest":
            print(f"  [{src:11s}] INGEST -> Neuron #{res['packet']['id']} ({res['elapsed_ms']:.2f} ms) | {payload['text']}")
        else:
            print(f"  [{src:11s}] RESET  -> Blank slate ready")
        time.sleep(1.3)


if __name__ == "__main__":
    main()
