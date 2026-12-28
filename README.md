<p align="center">
  <img src="./assets/neuro_cover.png" width="100%" alt="Neuro — Local Memory for AI Agents" />
</p>

<p align="center">
  <a href="https://pypi.org/project/neuro-agent-memory/"><img src="https://img.shields.io/pypi/v/neuro-agent-memory?color=10b981&label=PyPI" alt="PyPI neuro-agent-memory" /></a>
  <a href="https://github.com/theogchallenger/neuro/actions/workflows/ci.yml"><img src="https://github.com/theogchallenger/neuro/actions/workflows/ci.yml/badge.svg" alt="Neuro CI" /></a>
  <img src="https://img.shields.io/badge/memory%20tokens-0%20LLM%20tokens-10b981" alt="0 LLM Tokens" />
  <img src="https://img.shields.io/badge/python-3.9%2B-3b82f6" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/hardware-CPU%20only-8b5cf6" alt="CPU Only" />
  <img src="https://img.shields.io/badge/license-Apache%202.0-64748b" alt="Apache 2.0 License" />
</p>

# Neuro — A Tiny Brain for Your AI (100% Local, 0 LLM Tokens)

**In plain English:** Normally, AI tools (Claude, Cursor, Antigravity) either **forget what you told them yesterday** or force you to **re-send huge chat histories** every time (slow + expensive).

**Neuro is a local memory notebook on your computer.** It runs on your CPU with **1 dependency (`numpy`)**, **no GPU**, **no API keys**, and **no embedding model to download**.

- **Finds only what matters:** Out of 10,000+ saved lines, Neuro picks just the **1–5 matching lines** in **`~2 ms`** instead of sending the whole history (`99.97%` smaller prompt).
- **Says "I don't know" for free:** If you ask something it has never seen, Neuro stops locally on your CPU in **`< 1 ms`** (`0` LLM tokens spent).
- **Remembers *Before* vs *Now*:** Tell it `"Atul lives in Delhi"` and later `"Atul now lives in Bangalore"`:
  - Ask `"Where does Atul live now?"` → **`Atul now lives in Bangalore.`**
  - Ask `"Where did Atul live before?"` → **`Atul lives in Delhi.`**
- **Built for scale (`SQLite WAL + FTS5`):** Measured at **1,000,000 rows**: recall **`0.84–48.3 ms`** (median `0.89 ms`), **`92.7 MB`** peak RSS while ingesting and **`64.2 MB`** while serving, `569 MB` on disk.

---

## How It Works

```mermaid
flowchart LR
    Agent["Claude / Cursor / Antigravity / Any MCP App"] -->|Save or Ask| MCP["Neuro MCP Server (Your CPU · 0 LLM Tokens)"]
    MCP -->|Unknown question| Skip["Stops locally ('I don't know' · 0 API tokens)"]
    MCP -->|Known fact| LLM["Sends only 1–5 matching lines to your AI"]
```

---

## Install in 30 Seconds

### Option 1: PyPI (Recommended)
```bash
pip install neuro-agent-memory
```
Or run without installing globally using `uv`:
```bash
uvx --from neuro-agent-memory neuro-mcp
```

### Option 2: 1-Line Installer (Auto-Configures Claude Desktop & Cursor)
- **Mac / Linux:**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/theogchallenger/neuro/main/install.sh | bash
  ```
- **Windows (PowerShell):**
  ```powershell
  irm https://raw.githubusercontent.com/theogchallenger/neuro/main/install.ps1 | iex
  ```

### Connect to Any AI App (MCP Config)
Add this to your AI app's MCP config file, then restart the app:

```json
{
  "mcpServers": {
    "neuro": {
      "command": "neuro-mcp"
    }
  }
}
```

> If you used `install.sh` / `install.ps1`, use `~/.neuro/venv/bin/neuro-mcp` (Mac/Linux) or `%USERPROFILE%\.neuro\venv\Scripts\neuro-mcp.exe` (Windows) as `"command"`.

### The Four Tools
| Tool | What it does |
| :--- | :--- |
| `neuro_remember` | Save facts, one per line. A contradicting single-valued fact supersedes the old one and reports what it replaced. |
| `neuro_recall` | Ask a question. Returns the matching facts, or `abstained: true` with an empty answer when it has nothing. |
| `neuro_stats` | Stored facts, active count, store path, storage engine. |
| `neuro_reset` | Wipe the store. Requires `confirm: true` and refuses otherwise. |

### Make Your AI Remember Automatically
Run once to add auto-memory rules for **Claude Code (`~/.claude/CLAUDE.md`)**, **Cursor (`~/.cursor/rules/neuro-memory.mdc`)**, and **Gemini/Antigravity (`~/.gemini/GEMINI.md`)**:
```bash
neuro-mcp --setup-rules
```

For **Claude Desktop** or other chat apps, paste this once into **Custom Instructions**:
```text
Automatically call `neuro_remember` whenever I share durable preferences, project details, decisions, or corrections — without waiting for me to ask. Automatically call `neuro_recall` before answering questions about past work or preferences.
```

### Verify Everything Works
```bash
neuro-verify
```

---

## Or Just Ask Your AI to Set It Up
Paste this prompt into **any** AI coding assistant:

```text
Install Neuro locally using `pip install neuro-agent-memory`, run `neuro-verify` to confirm it passes, run `neuro-mcp --setup-rules`, and add the `neuro-mcp` MCP server to my MCP configuration.
```

Once connected, talk to your AI normally:
- **Save:** `"Remember in Neuro: Project Orion team lead is Meera, server runs on port 9000."`
- **Update:** `"Update Neuro: Project Orion server now runs on port 9443."`
- **Recall:** `"What port did Project Orion run on before?"` / `"What port does it run on now?"`

---

## Reproducible Benchmarks (100% CPU, 0 API Keys)

Run the offline benchmarks yourself:
```bash
python3 benchmarks/token_benchmark.py         # Token & context reduction (10 & 10k lines)
python3 benchmarks/ablation_benchmark.py      # 30-case BM25 vs Neuro ablation (10k distractors)
python3 benchmarks/prompt_cache_benchmark.py  # 10-turn KV-cache prefix reuse simulation
```

### 1. Scale & Context Reduction (`token_benchmark.py`)

| Scale | **Recall (Known)** | **Abstain (Unknown)** | **Context Reduced** | **Memory / Tokens** |
| :--- | :--- | :--- | :--- | :--- |
| **10 Lines** | `5/5` in **`1.87 ms`** | `abstained` in **`1.19 ms`** | **`64.25%`** (`192` vs `537` chars) | `0` LLM tokens |
| **10,000 Lines** | `5/5` in **`3.18 ms`** | `abstained` in **`2.43 ms`** | **`99.97%`** (`192` vs `727,920` chars) | `0` LLM tokens |
| **1,000,000 Rows** *(SQLite WAL + FTS5)* | **`0.84–48.3 ms`** (median `0.89 ms`) | `abstained` in **`~0.9 ms`** | — | **`92.7 MB` peak RSS while ingesting, `64.2 MB` serving**, `0` LLM tokens |

Measured with `million_row_benchmark.py` (in the repository) on one CPU-only machine: 1 vCPU, 2 GB RAM, no GPU. 1,000,000 rows ingested in 205 s at about 4,850 rows/s. Your numbers will differ with your hardware; the script is there so you can run it on yours.

### 2. BM25 vs Neuro Ablation (`ablation_benchmark.py`, 30 Hard Cases + 10k Distractors)

| Metric | **Plain SQLite BM25 (top-5)** | **Neuro (`v0.3.0`)** |
| :--- | :--- | :--- |
| **Overall Accuracy (30 cases)** | `13/30` (`43.3%`) | **`27/30` (`90.0%`)** |
| **Contradictions & Temporal (`Before`/`Now`)** | `0/10` | **`10/10` (`100%`)** |
| **2-Hop Multi-Hop** | — | **`4/4` (`100%`)** |
| **Unknown Wrong-Recall (Hallucinations)** | `7/8` (`87.5%`) | **`0/8` (`0.0%`)** |
| **False-Abstain Rate (Valid Paraphrases)** | — | **`3/22` (`13.6%`)** |
| **Avg Recall Latency (`0` LLM tokens)** | `0.13 ms` | **`3.00 ms`** |

### 3. Multi-Turn Prompt-Cache Reuse (`prompt_cache_benchmark.py`)
- **System-prompt injection** (mutates prefix on updates): `29.8%` prefix cache hit rate.
- **Neuro MCP tool-response** (appended after static prefix): **`89.7%` prefix cache hit rate** (**3x higher** KV-cache reuse).

---

## Project Structure

```text
neuro/
├── assets/                     # Brand mascot & cover banner
├── benchmarks/
│   ├── token_benchmark.py      # Reproducible 10 & 10k-line MCP benchmark
│   ├── ablation_benchmark.py   # 30-case BM25 vs Neuro ablation (10k distractors)
│   └── prompt_cache_benchmark.py # 10-turn prefix KV-cache hit-rate simulation
├── brain_memory/
│   ├── mcp_server.py           # File-locked stdio MCP server (neuro-mcp)
│   ├── sqlite_store.py         # Bounded-RAM SQLite WAL + rare-token FTS5 store
│   ├── neocortex.py            # 1.5 MB quantized int8 pure-NumPy semantic bridge
│   ├── hippocampus.py          # Sparse episodic memory & dendritic scoring
│   └── verify.py               # 1-command CPU verification suite (neuro-verify)
├── tests/                      # 67 unit tests (MCP, SQLite WAL, temporal, neuron)
└── pyproject.toml              # PyPI package config (neuro-agent-memory)
```

---

## Honest Current Limits
- **Unseen OOV / distant paraphrases:** In our 30-case brutal ablation, `3/22` (`13.6%`) valid paraphrases abstained when key terms were absent from the `1.5 MB` 22k-word Neocortex table (e.g. `snapshot`, `shipping` vs `launch`).
- **Privacy-safe continual self-learning:** Deferred to a future release (tracked in [Issue #12](https://github.com/theogchallenger/neuro/issues/12)).
