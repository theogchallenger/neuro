<p align="center">
  <img src="./assets/neuro_cover.png" width="100%" alt="Neuro — Local Memory for AI Agents" />
</p>

<p align="center">
  <a href="https://github.com/theogchallenger/neuro/actions/workflows/ci.yml"><img src="https://github.com/theogchallenger/neuro/actions/workflows/ci.yml/badge.svg" alt="Neuro CI" /></a>
  <img src="https://img.shields.io/badge/memory%20tokens-0%20LLM%20tokens-10b981" alt="0 LLM Tokens" />
  <img src="https://img.shields.io/badge/python-3.9%2B-3b82f6" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/hardware-CPU%20only-8b5cf6" alt="CPU Only" />
  <img src="https://img.shields.io/badge/license-MIT-64748b" alt="MIT License" />
</p>

**Local memory for AI agents.** Stores and retrieves facts on your CPU with **0 LLM calls**, **1 dependency (`numpy`)**, and **no embedding model to download**.

- **Updates contradictions** for single-valued facts (e.g., changing team lead `Kabir → Meera` or city `Delhi → Jaipur` supersedes the old entry).
- **Skips unrelated & missing-attribute queries** locally on CPU before calling your LLM (entity + target-attribute gating).
- **File-locked persistence** (`fcntl.flock` + reload-before-save + `.corrupt` backup) so multiple MCP clients don't overwrite each other.

---

## Architecture

```mermaid
flowchart LR
    Agent["Claude / Cursor / Antigravity / Gemini"] -->|neuro_remember / neuro_recall| MCP["Neuro MCP Server (0 LLM tokens · CPU)"]
    MCP -->|Unknown or missing attribute: ABSTAIN| Skip["0 API Tokens Spent"]
    MCP -->|Known query: matching facts only| LLM["Your LLM (fewer prompt tokens vs full history)"]
```

---

## Reproducible Token-Savings Benchmark

Run it yourself (`benchmarks/token_benchmark.py`):

```bash
python3 benchmarks/token_benchmark.py            # Offline CPU benchmark (0 API keys)
python3 benchmarks/token_benchmark.py --gemini   # Live Gemini API token verification
```

Measured against **sending the full history** to `gemini-flash-lite-latest`:

| Scale | **Gemini (Full History)** | **Neuro MCP + Gemini** | **Neuro CPU Recall** | **Saved vs Full History** |
| :--- | :--- | :--- | :--- | :--- |
| **10 Lines (Known)** | `216` in / `39` out (**`255` total**) | `82` in / `34` out (**`116` total**) | `5/5` in **`~1 ms`** (`0` tokens) | **`54.51%`** (`139` saved) |
| **10 Lines (Unknown)** | Full prompt call | **`0` total** (`LLM skipped`) | `abstained` in **`~1 ms`** | **`100%`** |
| **10,000 Lines (Known)** | `298,029` in / `39` out (**`298,068` total**) | `82` in / `35` out (**`117` total**) | `5/5` in **`~60–125 ms`** (`0` tokens) | **`99.96%`** (**`297,951` saved**) |
| **10,000 Lines (Unknown)** | Full prompt call | **`0` total** (`LLM skipped`) | `abstained` in **`~50 ms`** | **`100%`** |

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

**Option C — Ready-to-Use Prompts (Once Connected):**
- **Save:** `"Remember this in Neuro: Project Orion team lead is Meera, launch date is Aug 10."`
- **Recall:** `"Use Neuro to recall everything about Project Orion."`
- **Stats:** `"Check Neuro stats."`

---

### For Developers

#### 1. Install & Verify (1 Command)

```bash
pip install git+https://github.com/theogchallenger/neuro.git
neuro-verify
```

#### 2. Connect as an MCP Server (Claude, Cursor, Antigravity, Gemini CLI)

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

#### 3. Interactive Playground (Optional Local Web UI)

```bash
git clone https://github.com/theogchallenger/neuro.git && cd neuro
pip install -e . && python3 neuro_sensory_demo.py
# Open http://127.0.0.1:8765
```

---

## Project Structure

```text
neuro/
├── assets/                     # Brand mascot & cover banner
├── benchmarks/
│   └── token_benchmark.py      # Reproducible 10 & 10k-line MCP token benchmark
├── brain_memory/
│   ├── mcp_server.py           # Persistent file-locked stdio MCP server (neuro-mcp)
│   ├── hippocampus.py          # Sparse episodic memory store & retrieval
│   ├── verify.py               # 1-command CPU verification suite (neuro-verify)
│   └── ...                     # Experimental neuron & cortical layer modules
├── tests/                      # Full unittest suite (MCP, neuron, brain)
├── neuro_sensory_demo.py       # Interactive local Web UI & Gemini comparator
└── pyproject.toml              # Package & CLI scripts (neuro-verify, neuro-mcp)
```

## Honest Current Limitations
* **Zero-word-overlap paraphrases ([#8](https://github.com/theogchallenger/neuro/issues/8)):** Queries sharing zero words with stored facts (e.g., `"Honda Civic"` vs `"What vehicle do I drive?"`) are missed today because matching relies on shared text patterns rather than dense embeddings.
* **Early-stage prototype:** Experimental neuron/cortical modules live under `brain_memory/`; `neuro-verify` and `tests/` cover what is reproducible in this repo.
