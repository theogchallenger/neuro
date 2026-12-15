#!/usr/bin/env bash
set -euo pipefail

echo "=== Installing Neuro (Zero-Token MCP Memory) ==="

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is required. Download it from https://www.python.org/downloads/ and re-run."
  exit 1
fi

NEURO_HOME="$HOME/.neuro"
VENV_DIR="$NEURO_HOME/venv"
mkdir -p "$NEURO_HOME"
chmod 700 "$NEURO_HOME"

if [ ! -d "$VENV_DIR" ]; then
  echo "[1/3] Creating isolated environment in $VENV_DIR..."
  python3 -m venv "$VENV_DIR"
fi

echo "[2/3] Installing Neuro..."
"$VENV_DIR/bin/pip" install --quiet --upgrade pip
"$VENV_DIR/bin/pip" install --quiet --upgrade "https://github.com/theogchallenger/neuro/archive/refs/heads/main.zip"

MCP_BIN="$VENV_DIR/bin/neuro-mcp"
echo "[3/3] Auto-connecting Claude Desktop & Cursor (if installed)..."

"$VENV_DIR/bin/python" - << PYEOF
import json, os
from pathlib import Path

mcp_bin = "$MCP_BIN"
targets = [
    ("Claude Desktop", Path.home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"),
    ("Claude Desktop (Linux)", Path.home() / ".config" / "Claude" / "claude_desktop_config.json"),
    ("Cursor", Path.home() / ".cursor" / "mcp.json"),
]

for name, cfg_path in targets:
    if not cfg_path.parent.exists() and not cfg_path.exists():
        continue
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8") or "{}")
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object")
        except Exception:
            import time
            bak = cfg_path.with_name(f"{cfg_path.name}.bak.{int(time.time())}")
            cfg_path.replace(bak)
            print(f"  Warning: unreadable {cfg_path} backed up to {bak}; skipping auto-edit.")
            continue
    servers = data.setdefault("mcpServers", {})
    servers["neuro"] = {"command": mcp_bin}
    cfg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"  Connected to {name}: {cfg_path}")
PYEOF

echo ""
echo "Installing auto-memory rules for detected AI agents..."
"$MCP_BIN" --setup-rules || true

echo ""
echo "Done! Neuro MCP is installed at: $MCP_BIN"
echo "Verify anytime by running: $VENV_DIR/bin/neuro-verify"
