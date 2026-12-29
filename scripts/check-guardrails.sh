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

echo "[guardrails] Checking for lint/dead_code/expect suppression creep..."
if grep -rnE '#!?\[(allow\([^]]*(clippy::|dead_code)|expect\()' src crates; then
  echo "FAIL: Suppression attribute detected in production source." >&2
  exit 1
fi

echo "[guardrails] Checking unsafe_code = forbid, edition = 2024, rust-version = 1.88..."
if ! grep -qE '^[[:space:]]*unsafe_code[[:space:]]*=[[:space:]]*"forbid"' Cargo.toml; then
  echo "FAIL: Cargo.toml must forbid unsafe_code." >&2
  exit 1
fi
if ! grep -qE '^[[:space:]]*edition[[:space:]]*=[[:space:]]*"2024"' Cargo.toml; then
  echo "FAIL: Cargo.toml must pin edition = \"2024\"." >&2
  exit 1
fi
if ! grep -qE '^[[:space:]]*rust-version[[:space:]]*=[[:space:]]*"1\.88"' Cargo.toml; then
  echo "FAIL: Cargo.toml must pin rust-version = \"1.88\"." >&2
  exit 1
fi

echo "[guardrails] Checking rmcp 3.17.0 default-features = false pin (RUSTSEC-2026-0543)..."
if ! grep -qE 'rmcp\s*=\s*\{[^}]*version\s*=\s*"=?3\.17\.0"[^}]*default-features\s*=\s*false' Cargo.toml; then
  echo "FAIL: Cargo.toml must pin rmcp 3.17.0 with default-features = false." >&2
  exit 1
fi

echo "[guardrails] Checking baselines/trend_policy.json schema parity with TrendGateThresholds..."
python3 - <<'PY'
import json, re, sys

with open("src/bench_trend.rs", "r", encoding="utf-8") as f:
    src = f.read()
m = re.search(r"pub struct TrendGateThresholds\s*\{(.*?)\n\}", src, re.S)
if not m:
    print("FAIL: Could not locate pub struct TrendGateThresholds in src/bench_trend.rs", file=sys.stderr)
    sys.exit(1)
body = re.sub(r"/\*.*?\*/", "", m.group(1), flags=re.S)
body = re.sub(r"//.*", "", body)
struct_fields = set(re.findall(r"\bpub\s+([a-z0-9_]+)\s*:", body))

with open("baselines/trend_policy.json", "r", encoding="utf-8") as f:
    policy = json.load(f)
policy_keys = set(policy.keys())

missing = sorted(struct_fields - policy_keys)
extra = sorted(policy_keys - struct_fields)
if missing or extra:
    print(f"FAIL: baselines/trend_policy.json schema drift! missing={missing} extra={extra}", file=sys.stderr)
    sys.exit(1)
print(f"[guardrails] trend_policy.json schema parity OK ({len(policy_keys)} fields)")
PY

echo "[guardrails] PASS: all checks succeeded."
