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

## Reproducible Offline Benchmark

Run it yourself (`benchmarks/token_benchmark.py`, 100% CPU-only, 0 API keys):

```bash
python3 benchmarks/token_benchmark.py
```

Previously measured against **sending the full history** to `gemini-flash-lite-latest`:

| Scale | **Gemini (Full History)** | **Neuro MCP + Gemini** | **Neuro CPU Recall** | **Saved vs Full History** |
| :--- | :--- | :--- | :--- | :--- |
| **10 Lines (Known)** | `216` in / `39` out (**`255` total**) | `82` in / `34` out (**`116` total**) | `5/5` in **`~1 ms`** (`0` tokens) | **`54.51%`** (`139` saved) |
| **10 Lines (Unknown)** | Full prompt call | **`0` total** (`LLM skipped`) | `abstained` in **`~1 ms`** | **`100%`** |
| **10,000 Lines (Known)** | `298,029` in / `39` out (**`298,068` total**) | `82` in / `35` out (**`117` total**) | `5/5` in **`~60–125 ms`** (`0` tokens) | **`99.96%`** (**`297,951` saved**) |
| **10,000 Lines (Unknown)** | Full prompt call | **`0` total** (`LLM skipped`) | `abstained` in **`~50 ms`** | **`100%`** |

---

## Installation (Universal — Any MCP Client)

### 1. Install
- **Mac / Linux:**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/theogchallenger/neuro/main/install.sh | bash
  ```
- **Windows (PowerShell):**
  ```powershell
  irm https://raw.githubusercontent.com/theogchallenger/neuro/main/install.ps1 | iex
  ```
- **Any Python 3.9+ environment:**
  ```bash
  pip install git+https://github.com/theogchallenger/neuro.git
  ```

### 2. Connect to Your AI / MCP Client
Add this to your AI app's MCP configuration file, then restart the app:

```json
{
  "mcpServers": {
    "neuro": {
      "command": "neuro-mcp"
    }
  }
}
```

> If you used the 1-line installer (`install.sh` / `install.ps1`), use `~/.neuro/venv/bin/neuro-mcp` (Mac/Linux) or `%USERPROFILE%\.neuro\venv\Scripts\neuro-mcp.exe` (Windows) as `"command"` (Claude Desktop and Cursor are configured automatically).

### 3. Enable Automatic Memory (No Need to Say "Save in Neuro")
The 1-line installer automatically adds auto-memory rules for **Claude Code (`~/.claude/CLAUDE.md`)**, **Cursor (`~/.cursor/rules/neuro-memory.mdc`)**, and **Gemini/Antigravity (`~/.gemini/GEMINI.md`)** (or run `neuro-mcp --setup-rules` anytime).

For **Claude Desktop** or any other chat app, paste this once into **Custom Instructions / System Prompt**:

```text
Automatically call `neuro_remember` whenever I share durable preferences, project details, decisions, or corrections — without waiting for me to ask. Automatically call `neuro_recall` before answering questions about past work or preferences.
```

### 4. Verify
```bash
neuro-verify
```

---

## Prompts for Any AI Agent

### Universal Auto-Setup Prompt
Paste this into **any** AI coding agent or assistant to have it install and wire Neuro for you:

```text
Install https://github.com/theogchallenger/neuro locally using `pip install git+https://github.com/theogchallenger/neuro.git`, run `neuro-verify` to confirm it passes, run `neuro-mcp --setup-rules`, and add the `neuro-mcp` MCP server to my MCP configuration.
```

### Everyday Memory Prompts
Once connected, use plain English in any AI chat:
- **Save:** `"Remember this in Neuro: Project Orion team lead is Meera, server runs on port 9000."`
- **Update:** `"Update Neuro: Project Orion server now runs on port 9443."`
- **Recall:** `"Recall from Neuro everything about Project Orion."`
- **Stats:** `"Check Neuro stats."`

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
└── pyproject.toml              # Package & CLI scripts (neuro-verify, neuro-mcp)
```

## Honest Current Limitations
* **Out-of-vocabulary paraphrases:** Common semantic categories (`vehicle`, `pet`, `database`, `language`, `city`, `drink`) match offline (`"Honda Civic"` ↔ `"vehicle"`), while arbitrary unseen synonyms still require shared words because Neuro uses no external embedding model.
* **Early-stage prototype:** Experimental neuron/cortical modules live under `brain_memory/`; `neuro-verify` and `tests/` cover what is reproducible in this repo.
