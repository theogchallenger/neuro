# Contributing to Neuro

We welcome contributions to make **Neuro** the fastest, most accurate zero-LLM-token memory layer for AI agents.

## Local Setup

```bash
git clone https://github.com/theogchallenger/neuro.git
cd neuro
pip install -e .
python3 -m brain_memory.verify
```

## Focus Areas (v0.2)
1. **Zero-word-overlap semantic recall** (e.g., `"Honda Civic"` ↔ `"car"`) without external embedding APIs.
2. **Sparse 100K+ cortical neuron scaling** on CPU.
3. **Additional MCP / Agent framework integrations** (LangGraph, CrewAI, AutoGen).

## Merging Without Push Access

If a PR branch cannot be rebased and pushed (for example, working from a machine
that only has the web UI), do not force anything. Bring the change onto a fresh
branch off `main`, resolve the conflict there, open a replacement PR with the same
net change, and close the original with a comment pointing at it. Squash-merge the
replacement. The history stays one commit per change and the original discussion
stays readable.

## Pull Request Checklist
- Keep memory operations **0 LLM tokens** and **CPU-only**.
- Run `python3 -m brain_memory.verify` before opening a PR.
- Include benchmark numbers in your PR description.
