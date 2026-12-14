<p align="center">
  <img src="./neuro_mascot.svg" width="96" alt="Neuro Mascot" />
</p>

<h1 align="center">NEURO</h1>

<p align="center">
  <strong>The Zero-Token Memory Layer for AI Agents.</strong><br/>
  0 LLM Tokens for Memory · 99.96% Fewer Prompt Tokens · MCP + Python SDK · CPU Only
</p>

<p align="center">
  <img src="https://img.shields.io/badge/memory%20tokens-0%20LLM%20tokens-10b981" alt="0 LLM Tokens" />
  <img src="https://img.shields.io/badge/python-3.9%2B-3b82f6" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/hardware-CPU%20only-8b5cf6" alt="CPU Only" />
  <img src="https://img.shields.io/badge/license-MIT-64748b" alt="MIT License" />
</p>

---

AI memory platforms like Mem0 burn LLM extraction calls and embedding tokens on every write. **Neuro** replaces the entire memory pipeline—saving, contradiction updates, multi-neuron recall, and unknown abstention—with a lightweight biophysical neuron engine running on your **CPU at 0 LLM tokens**.

Your LLM only spends tokens when it actually needs to reason over the woken memories.

---

## Live Token-Savings Benchmark (Real Gemini + Neuro MCP)

Measured with `gemini-flash-lite-latest` and `brain_memory.mcp_server` (`stdio` JSON-RPC) on CPU:

| Scale | **Gemini Full History** | **Neuro MCP + Gemini** | **Neuro CPU Recall** | **Tokens Saved** |
| :--- | :--- | :--- | :--- | :--- |
| **10 Lines (Known)** | `216` in / `39` out (**`255` total**) | `82` in / `34` out (**`116` total**) | `5/5` in **`0.88 ms`** (`0` tokens) | **`54.51%`** (`139` saved) |
| **10 Lines (Unknown)** | Full prompt call | **`0` total** (`LLM skipped`) | `abstained` in **`0.68 ms`** | **`100%`** |
| **10,000 Lines (Known)** | `298,029` in / `39` out (**`298,068` total**) | `82` in / `35` out (**`117` total**) | `5/5` in **`69.41 ms`** (`0` tokens) | **`99.96%`** (**`297,951` saved**) |
| **10,000 Lines (Unknown)** | Full prompt call | **`0` total** (`LLM skipped`) | `abstained` in **`47.26 ms`** | **`100%`** |

---

## 1-Command Install

```bash
pip install git+https://github.com/theogchallenger/neuro.git
neuro-verify
```

## Connect to Claude, Cursor, Antigravity, or Gemini CLI (MCP)

Add Neuro as a persistent local MCP server (`0` LLM tokens on `neuro_remember`, `neuro_recall`, `neuro_stats`):

```json
{
  "mcpServers": {
    "neuro": {
      "command": "neuro-mcp"
    }
  }
}
```

Or run directly from a cloned repo:

```json
{
  "mcpServers": {
    "neuro": {
      "command": "python3",
      "args": ["-m", "brain_memory.mcp_server"],
      "cwd": "/path/to/neuro"
    }
  }
}
```

## Python SDK Quickstart (3 Lines)

```python
from brain_memory.neuro_plugin import NeuroMemoryPlugin

neuro = NeuroMemoryPlugin()
neuro.observe("Project Orion uses Go. Database is ClickHouse. Lead is Kabir.")
res = neuro.wake("Summarize Project Orion")  # 0 LLM tokens, wakes all 3 neurons
print(res["answer"])
```

## Interactive Proof Playground (Local Web UI)

Want to test 500–100,000+ neurons, contradiction updates (`Delhi -> Jaipur`), and live Gemini token comparison in a browser?

```bash
git clone https://github.com/theogchallenger/neuro.git && cd neuro
pip install -e . && python3 neuro_sensory_demo.py
# Open http://127.0.0.1:8765
```

---

## Biophysical & Memory Benchmarks

| Benchmark | Result | Notes |
| :--- | :--- | :--- |
| **Allen Brain Atlas (`n=199` *Homo sapiens* L2/3)** | **`4 / 4` INSIDE** | `V_rest`, `Fast Trough`, `Up/Down Ratio`, `Adaptation Index` |
| **Single-Cell `XOR` / `(A&B)\|(C&D)`** | **`4/4` · `16/16`** | `0` hidden layers, `0` backprop |
| **Zero-Label `UCI Optdigits`** | **`83.2% (416/500)`** | `0` training labels (`VectorizedHumanCorticalPopulation`) |
| **`LongMemEval` (`500/500`, `246,738` turns)** | **`76.4% R@1` / `94.6% R@10`** | `0` LLMs, `0` Vector DBs (`92.3% R@1` on `knowledge-update`) |
| **`100,000`-Line Live HTTP Ingest** | **`~8s` on CPU** | Needle recall + `DG` unknown abstention |

## Repo Map

| Path | Role |
| :--- | :--- |
| `brain_memory/mcp_server.py` | Persistent `stdio` MCP server (`neuro-mcp`) |
| `brain_memory/neuro_plugin.py` | Python SDK (`observe`, `wake`, `stats`) |
| `brain_memory/verify.py` | 1-command CPU verification suite (`neuro-verify`) |
| `neuro_sensory_demo.py` | Interactive local playground & Gemini token comparator |
| `tests/` | Unit & integration tests |

## Honest Roadmap & Current Limitations
* **Zero-word-overlap paraphrases (v0.2):** Queries sharing zero words with stored facts (`"Honda Civic"` vs `"car"`) need lightweight semantic expansion (see GitHub Issues).
* **Not an essay-writing chatbot:** `Neuro` is a memory & pattern cortex; pair it with any LLM via MCP/SDK for full natural-language reasoning.
* **Sparse 100K+ cortical scaling (v0.2):** Dense vectorized cortex currently benchmarks at `1,024` neurons; sparse scaling is next.
