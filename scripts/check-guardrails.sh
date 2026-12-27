#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "[guardrails] Checking required files..."
required=(
  "LICENSE"
  "LICENSE-MIT"
  "LICENSE-APACHE"
  "README.md"
  "ARCHITECTURE.md"
  "AGENTS.md"
  "CONSTRAINTS.md"
  "Cargo.toml"
  ".github/workflows/ci.yml"
)
for f in "${required[@]}"; do
  if [[ ! -f "$f" ]]; then
    echo "FAIL: Missing required file: $f" >&2
    exit 1
  fi
done

echo "[guardrails] Checking 4-crate V1 workspace layout..."
crates=(
  "crates/audio-stt/Cargo.toml"
  "crates/hotkey-abort/Cargo.toml"
  "crates/context-router-mcp/Cargo.toml"
  "crates/hud-overlay/Cargo.toml"
)
for c in "${crates[@]}"; do
  if [[ ! -f "$c" ]]; then
    echo "FAIL: Missing required crate manifest: $c" >&2
    exit 1
  fi
done

echo "[guardrails] Checking for secrets, private URLs, or personal paths..."
leak_pattern='(gho_[A-Za-z0-9_]+|ghp_[A-Za-z0-9_]+|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|jmcbinc\.com|paperlove|/home/joelmayer|/Users/[A-Za-z0-9_]+|192\.168\.[0-9]+\.[0-9]+|10\.[0-9]+\.[0-9]+\.[0-9]+)'
if grep -rnE --exclude-dir=.git --exclude=.git --exclude-dir=target --exclude=check-guardrails.sh "$leak_pattern" .; then
  echo "FAIL: Potential secret, private URL, internal IP, or personal path detected above." >&2
  exit 1
fi

echo "[guardrails] Checking for lint/dead_code suppression creep..."
if grep -rnE '#!\[allow\((clippy::|dead_code)\)\]|#\[allow\((clippy::|dead_code)\)\]' src crates; then
  echo "FAIL: Suppression attribute detected in production source." >&2
  exit 1
fi

echo "[guardrails] Checking unsafe_code = forbid..."
if ! grep -q 'unsafe_code = "forbid"' Cargo.toml; then
  echo "FAIL: Cargo.toml must forbid unsafe_code." >&2
  exit 1
fi

echo "[guardrails] Checking rmcp 3.17.0 default-features = false pin (RUSTSEC-2026-0543)..."
if ! grep -qE 'rmcp\s*=\s*\{[^}]*version\s*=\s*"=?3\.17\.0"[^}]*default-features\s*=\s*false' Cargo.toml; then
  echo "FAIL: Cargo.toml must pin rmcp 3.17.0 with default-features = false." >&2
  exit 1
fi

echo "[guardrails] PASS: all checks succeeded."
