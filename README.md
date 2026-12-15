<p align="center">
  <img src="./assets/neuro_cover.png" width="100%" alt="Neuro — The Zero-Token Memory Layer for AI Agents" />
</p>

<p align="center">
  <a href="https://github.com/theogchallenger/neuro/actions/workflows/ci.yml"><img src="https://github.com/theogchallenger/neuro/actions/workflows/ci.yml/badge.svg" alt="Neuro CI" /></a>
  <img src="https://img.shields.io/badge/memory%20tokens-0%20LLM%20tokens-10b981" alt="0 LLM Tokens" />
  <img src="https://img.shields.io/badge/python-3.9%2B-3b82f6" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/hardware-CPU%20only-8b5cf6" alt="CPU Only" />
  <img src="https://img.shields.io/badge/license-MIT-64748b" alt="MIT License" />
</p>

**Neuro** is a zero-LLM-token **MCP memory server** for AI agents (Claude, Cursor, Antigravity, Gemini CLI). Unlike vector/LLM memory systems (such as Mem0) that burn extraction LLM calls and embedding tokens on every write, Neuro stores, updates contradictions, recalls across multiple neurons, and abstains on unknown queries **100% on CPU with 0 LLM tokens**.

Your LLM only spends tokens when it actually needs to reason over the woken memories.

---

## Architecture

```mermaid
flowchart LR
    Agent["Claude / Cursor / Antigravity / Gemini"] -->|neuro_remember / neuro_recall| MCP["Neuro MCP Server (0 LLM tokens · CPU)"]
    MCP -->|Wakes only matching neurons| Cortex["Biophysical Hippocampal Cortex"]
    Cortex -->|Unknown query: ABSTAIN| Skip["0 API Tokens Spent"]
    Cortex -->|Known query: woken facts only| LLM["Any Paid LLM (99.96% fewer tokens)"]
```

---

## Reproducible Token-Savings Benchmark

Run it yourself in 1 command (`benchmarks/token_benchmark.py`):

```bash
python3 benchmarks/token_benchmark.py            # Offline CPU benchmark (0 API keys)
python3 benchmarks/token_benchmark.py --gemini   # Live Gemini API token verification
```

Verified with `gemini-flash-lite-latest` and `brain_memory.mcp_server` (`stdio` JSON-RPC) on CPU:

| Scale | **Gemini Full History** | **Neuro MCP + Gemini** | **Neuro CPU Recall** | **Tokens Saved** |
| :--- | :--- | :--- | :--- | :--- |
| **10 Lines (Known)** | `216` in / `39` out (**`255` total**) | `82` in / `34` out (**`116` total**) | `5/5` in **`0.88 ms`** (`0` tokens) | **`54.51%`** (`139` saved) |
| **10 Lines (Unknown)** | Full prompt call | **`0` total** (`LLM skipped`) | `abstained` in **`0.68 ms`** | **`100%`** |
| **10,000 Lines (Known)** | `298,029` in / `39` out (**`298,068` total**) | `82` in / `35` out (**`117` total**) | `5/5` in **`69.41 ms`** (`0` tokens) | **`99.96%`** (**`297,951` saved**) |
| **10,000 Lines (Unknown)** | Full prompt call | **`0` total** (`LLM skipped`) | `abstained` in **`47.26 ms`** | **`100%`** |

---

## Quickstart

### For Non-Technical Users (1-Click / No Coding Needed)

**Option A — 1-Line Auto-Setup (Installs Neuro + Auto-connects Claude Desktop & Cursor):**
- **Mac / Linux** (open Terminal and paste):
  ```bash
  curl -fsSL https://raw.githubusercontent.com/theogchallenger/neuro/main/install.sh | bash
  ```
- **Windows** (open PowerShell and paste):
  ```powershell
  irm https://raw.githubusercontent.com/theogchallenger/neuro/main/install.ps1 | iex
  ```

**Option B — Download ZIP & Double-Click (Zero Terminal Commands):**
1. Click the green **`<> Code`** button above → **`Download ZIP`**, and unzip it.
2. Double-click **`Start_Neuro.command`** (Mac) or **`Start_Neuro.bat`** (Windows) — it opens Neuro directly in your browser.

**Option C — Ready-to-Use Prompts (Once Connected to Claude / Cursor / Antigravity):**
Just type in plain English — no commands needed:
- **Save anything:** `"Remember this in Neuro: My startup is called Neuro, our launch date is Jan 15, and our backup port is 9443."`
- **Ask later (even in a brand-new chat):** `"Use Neuro to recall everything you know about my startup."`
- **Check how many memories are saved:** `"Check Neuro stats."`

---

### For Developers

#### 1. Install & Verify (1 Command)

```bash
pip install git+https://github.com/theogchallenger/neuro.git
neuro-verify
```

### 2. Connect as an MCP Server (Claude, Cursor, Antigravity, Gemini CLI)

```json
{
  "mcpServers": {
    "neuro": {
      "command": "neuro-mcp"
    }
  }
}
```

<details>
<summary>Or run from a local clone without global install</summary>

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

</details>

### 3. Interactive Playground (Optional Local Web UI)

```bash
git clone https://github.com/theogchallenger/neuro.git && cd neuro
pip install -e . && python3 neuro_sensory_demo.py
# Open http://127.0.0.1:8765
```

---

## Core Biophysical & Memory Benchmarks

| Benchmark | Result | Notes |
| :--- | :--- | :--- |
| **Allen Brain Atlas (`n=199` *Homo sapiens* L2/3)** | **`4 / 4` INSIDE** | `V_rest`, `Fast Trough`, `Up/Down Ratio`, `Adaptation Index` |
| **Single-Cell `XOR` / `(A&B)\|(C&D)`** | **`4/4` · `16/16`** | `0` hidden layers, `0` backprop |
| **Zero-Label `UCI Optdigits`** | **`83.2% (416/500)`** | `0` training labels (`VectorizedHumanCorticalPopulation`) |
| **`LongMemEval` (`500/500`, `246,738` turns)** | **`76.4% R@1` / `94.6% R@10`** | `0` LLMs, `0` Vector DBs (`92.3% R@1` on `knowledge-update`) |
| **`100,000`-Line Live HTTP Ingest** | **`~8s` on CPU** | Needle recall + `DG` unknown abstention |

## Project Structure

```text
neuro/
├── assets/                     # Brand mascot & cover banner
├── benchmarks/
│   └── token_benchmark.py      # Reproducible 10 & 10k-line MCP token benchmark
├── brain_memory/
│   ├── mcp_server.py           # Persistent stdio MCP server (neuro-mcp)
│   ├── hippocampus.py          # Biophysical episodic cortex & CA3 links
│   ├── verify.py               # 1-command CPU verification suite (neuro-verify)
│   └── ...                     # Dendritic biophysics & cortical layers
├── tests/
│   ├── test_living_neuron.py   # Biophysical & dCaAP neuron tests
│   └── test_mcp_server.py      # MCP persistence & abstention tests
├── neuro_sensory_demo.py       # Interactive local Web UI & Gemini comparator
└── pyproject.toml              # Package & CLI scripts (neuro-verify, neuro-mcp)
```

## Honest Roadmap (`v0.2`)
* **Zero-word-overlap paraphrases ([#1](https://github.com/theogchallenger/neuro/issues/1)):** Matching `"Honda Civic"` ↔ `"car"` with 0 shared words on CPU without external embedding APIs.
* **Sparse 100K+ cortical scaling ([#2](https://github.com/theogchallenger/neuro/issues/2)):** Scaling beyond 1,024 dense vectorized neurons.
* **PyPI release ([#3](https://github.com/theogchallenger/neuro/issues/3)):** `pip install neuro-memory`.
