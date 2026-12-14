"""Neuro MCP Server — Zero-LLM-Token Persistent Biophysical Memory over stdio (JSON-RPC 2.0).

Connects Neuro directly to Antigravity, Claude Desktop, Cursor, or Gemini CLI.
All memory writes, updates, and recalls run on local CPU with 0 LLM tokens.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from .neuro_plugin import NeuroMemoryPlugin


DEFAULT_STORE = Path(os.environ.get("NEURO_STORE_PATH", str(Path.home() / ".neuro" / "memory.json")))


class PersistentNeuroMCP:
    """Wraps NeuroMemoryPlugin with atomic local JSON persistence."""

    def __init__(self, store_path: Path = DEFAULT_STORE) -> None:
        self.store_path = store_path
        self.plugin = NeuroMemoryPlugin()
        self._load()

    def _load(self) -> None:
        if not self.store_path.exists():
            return
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            for item in data.get("episodes", []):
                text = str(item.get("text", "")).strip()
                session_id = str(item.get("session_id", "antigravity"))
                if text:
                    self.plugin.observe(text, session_id=session_id)
        except Exception:
            pass

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        episodes = [
            {
                "id": idx,
                "text": str(meta.get("text", "")),
                "session_id": str(meta.get("session_id", "antigravity")),
            }
            for idx, meta in enumerate(self.plugin.mem.episode_meta)
        ]
        tmp_path = self.store_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps({"episodes": episodes}, indent=2), encoding="utf-8")
        tmp_path.replace(self.store_path)

    def remember(self, text: str, session_id: str = "antigravity") -> Dict[str, Any]:
        added = self.plugin.observe(text, session_id=session_id)
        if added > 0:
            self._save()
        return {
            "added_neurons": added,
            "total_neurons": len(self.plugin.mem.episode_meta),
            "llm_tokens_used": 0,
            "store_path": str(self.store_path),
        }

    def recall(self, query: str, top_k: int = 12) -> Dict[str, Any]:
        res = self.plugin.wake(query, top_k=top_k)
        res["total_neurons"] = len(self.plugin.mem.episode_meta)
        res["llm_tokens_used"] = 0
        return res

    def stats(self) -> Dict[str, Any]:
        st = self.plugin.stats()
        st["store_path"] = str(self.store_path)
        st["llm_tokens_used"] = 0
        return st

    def reset(self) -> Dict[str, Any]:
        self.plugin = NeuroMemoryPlugin()
        if self.store_path.exists():
            self.store_path.unlink()
        return {"cleared": True, "total_neurons": 0, "store_path": str(self.store_path)}


TOOLS: List[Dict[str, Any]] = [
    {
        "name": "neuro_remember",
        "description": "Save facts, notes, or user context into Neuro's biophysical memory on CPU (0 LLM tokens, persisted locally).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Facts or notes to memorize (1 line or multiple lines)."},
                "session_id": {"type": "string", "description": "Optional source/session tag.", "default": "antigravity"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "neuro_recall",
        "description": "Wake relevant Neuro neurons for a query on CPU (0 LLM tokens). Returns synthesized multi-neuron answer or abstained=true if unknown.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Question or topic to recall from Neuro."},
                "top_k": {"type": "integer", "description": "Max candidate neurons to wake (default 12).", "default": 12},
            },
            "required": ["query"],
        },
    },
    {
        "name": "neuro_stats",
        "description": "Get total allocated Neuro neurons and local store path (0 LLM tokens).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "neuro_reset",
        "description": "Clear all saved Neuro memories from local storage.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _write_msg(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main() -> None:
    server = PersistentNeuroMCP()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        # Notifications have no id and expect no response
        if req_id is None:
            continue

        try:
            if method == "initialize":
                _write_msg({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "neuro-memory", "version": "0.1.0"},
                    },
                })
            elif method == "ping":
                _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {}})
            elif method == "tools/list":
                _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
            elif method == "tools/call":
                name = params.get("name", "")
                args = params.get("arguments") or {}
                if name == "neuro_remember":
                    out = server.remember(str(args.get("text", "")), str(args.get("session_id", "antigravity")))
                elif name == "neuro_recall":
                    out = server.recall(str(args.get("query", "")), int(args.get("top_k", 12)))
                elif name == "neuro_stats":
                    out = server.stats()
                elif name == "neuro_reset":
                    out = server.reset()
                else:
                    raise ValueError(f"Unknown tool: {name}")

                _write_msg({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                        "isError": False,
                    },
                })
            else:
                _write_msg({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                })
        except Exception as exc:
            _write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            })


if __name__ == "__main__":
    main()
