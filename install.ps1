$ErrorActionPreference = "Stop"
Write-Host "=== Installing Neuro (Zero-Token MCP Memory) ==="

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "Python 3 is required. Download it from https://www.python.org/downloads/ and re-run."
    exit 1
}

$NeuroHome = Join-Path $HOME ".neuro"
$VenvDir = Join-Path $NeuroHome "venv"
New-Item -ItemType Directory -Force -Path $NeuroHome | Out-Null

if (-not (Test-Path $VenvDir)) {
    Write-Host "[1/3] Creating isolated environment..."
    python -m venv $VenvDir
}

$PipBin = Join-Path $VenvDir "Scripts\pip.exe"
$PyBin = Join-Path $VenvDir "Scripts\python.exe"
$McpBin = Join-Path $VenvDir "Scripts\neuro-mcp.exe"

Write-Host "[2/3] Installing Neuro..."
& $PipBin install --quiet --upgrade pip
& $PipBin install --quiet --upgrade "https://github.com/theogchallenger/neuro/archive/refs/heads/main.zip"

Write-Host "[3/3] Auto-connecting Claude Desktop & Cursor (if installed)..."
$PyScript = @"
import json
from pathlib import Path

mcp_bin = r"$McpBin"
targets = [
    ("Claude Desktop", Path.home() / "AppData" / "Roaming" / "Claude" / "claude_desktop_config.json"),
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
    data.setdefault("mcpServers", {})["neuro"] = {"command": mcp_bin}
    cfg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"  Connected to {name}: {cfg_path}")
"@
& $PyBin -c $PyScript

Write-Host ""
Write-Host "Installing auto-memory rules for detected AI agents..."
& $McpBin --setup-rules

Write-Host ""
Write-Host "Done! Neuro MCP is installed at: $McpBin"
