# Neuro 0.5.0 — Split CA3/CA1 Engine & Real-Time Graph

Portable, local CPU, zero-dependency implementation of Neuro's **Split CA3/CA1 biological memory engine** with a **full-screen live SSE neural graph**.

- **Zero regexes**
- **Zero hardcoded stopword/pronoun/verb/nickname lists**
- **Zero external NLP parsers**
- **Zero LLM tokens**
- **Zero pip installs** (pure Python stdlib)

## Quick Start

```bash
neuro-ui
# or from the repository root:
python3 -m brain_memory.v10.server
```

Open `http://127.0.0.1:8765` in your browser. It starts **completely blank-slate** (0 memories).

To watch external AI platforms (`claude`, `cursor`, `antigravity`) call Neuro live in real time:

```bash
python3 -m brain_memory.v10.simulate_ai_agent
```

- **Pure graph view:** blue dots = neurons (saved memories), purple dots = shared anchor hubs, green = `ACCEPT`, amber = `ABSTAIN`.
- **Click any node** to open its floating detail card (exact text, speaker, date/time, anchors). Click empty space or press `Esc` to close.
- **Drag any node** to rearrange the graph.
- All live events are logged locally to `~/.neuro/live_events.jsonl`.

## Run Tests

```bash
python3 -m unittest tests/test_neuro_v10.py -v
```

## Measured Numbers (`LoCoMo-10`, ALL 10 convs, `1,540` ans + `446` traps)

| System | `AUC` | `g@5` | `cont@5` | `cont@1` | `FA` | `abstain` | `answered_unans` | `leak` | `p50` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Signed `c2b3659` (`0.3.6`, 69 regexes) | — | — | `12.5%` | `10.8%` | `34.9%` | `61.4%` | `38.6%` *(17.0% plausW)* | `6.1%` | `19.52 ms` |
| **0.5.0 engine (`th=0.65`, zero rules)** | **`0.765`** | **`65.8%`** | **`17.1%`** | **`13.6%`** | **`44.4%`** | **`85.7%`** | **`14.3%`** | **`5.4%`** | **`1.47 ms`** |

*Known honest limit:* irregular verbs (`eat` vs `ate`) do not share a character prefix, so `eat`/`ate` synonymy is not yet solved without a future self-supervised context-link layer.

## Files

- `neuro_engine.py` — Split CA3/CA1 engine (`tokenize_clean`, `char_prefix_match_fast`, `NeuroEngine`)
- `neuro_lifetime_full.json` — word document-frequency counts only (`150,227` unique turns, `70,215` words, `1.0 MB`, no raw text)
- `server.py` — local HTTP + Server-Sent Events (`SSE`) server
- `index.html` — pure full-screen interactive neural graph with click-to-inspect card
- `simulate_ai_agent.py` — demo script simulating external AI platforms calling Neuro
- `test_neuro_v10.py` — unit tests
