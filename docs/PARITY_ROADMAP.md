# Computer Use Jarvis — Competitive Parity & Leapfrog Roadmap

**Goal:** Beat **OpenAI ChatGPT Desktop Skydive** (46.7% pass@1, 33.3% pass^3, 2.16s median action latency on [Realtime-Bench 1.5](https://realtimeagents.org/leaderboard/)) and the top open-source agents on the [Skydive Index](https://realtimeagents.org/skydive-index/) (165 tracked agents as of 2026-12-27) across **Realtime-Bench 1.5** (`RealtimeAgents/Realtime-Bench`) and **SkyBench** (`0xtigerclaw/skybench`).

---

## 1. Benchmark & Competitor Landscape (Baseline: 2026-12-27)

| Agent / System | Latency / Architecture | Key Strengths | Known Failure Modes / Gaps | Jarvis Leapfrog Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **ChatGPT Desktop Skydive** (Closed Leader) | **2.16s** median action latency; 46.7% pass@1, **33.3% pass^3** (5/15 consistent) | Strong multimodal grounding, end-to-end audio-vision loop | Premature actions before user finishes speaking, scope overreach, tutorial/modal distraction, inconsistent pass^3 | L1 `<50ms` local reflexes + L2 `<450ms` RIL streaming + pre-click focus-ownership & freshness gate + post-click verification for >55% pass^3 |
| **GPT-6.3-Astra** (Turn-Based) | **4.10s** median action latency; 42.2% pass@1, **13.3% pass^3** | Strong static reasoning on complex forms | Acts on stale frames, stalls on UI errors, high token burn | Semantic delta snapshots (`browser_snapshot(since="latest")`) + compound `batch` + stale-frame fencing |
| **ZeroDrag** (`GeekLuffy/ZeroDrag` v1.5.1) | Text-first UIA streaming (~0 image tokens on standard UI steps) | 108x faster UIA control ranking, local zero-LLM assertions, Dynamic Island 2.0 Mini pill, irreversible-action guards (Send/Pay/Buy/Delete/Transfer) | Separate UIA stack vs unified browser+desktop MCP daemon | Reuse `computer-use-mini` semantic DOM + desktop accessibility via `rmcp 3.17.0` + zero-LLM visible-control grounding + voice confirmation tokens |
| **Oxidive** (`nhtera/oxidive` v0.12.40) | 0.05s mid-task voice intake | Deduplicates already-answered requests, auto-dodges HUD bar before clicking beneath it, checks unnamed buttons by screen text, retries no-op clicks, payment double-press guard, CAPTCHA handoff, post-action verification, cross-screen memory | Heavier runtime surface | Port every reliability invariant into pure Rust (`verifier.rs`, `safety.rs`, `hud-overlay`) with strict idempotency & no-retry on non-idempotent actions |
| **OpenSky** (`saadkamal/opensky` v0.9.18) | Gemini Live realtime stream | 23/24 second-click accuracy, "stop" in 60+ languages, >20-step continuity, multi-monitor, noise-resistant listening | Cloud live-audio dependency & cost | Local `sherpa-onnx` Moonshine/Parakeet + Silero VAD + multilingual instant barge-in & double-Esc `AbortLatch` with visible stop receipt |
| **DeskDive** (`lymvista/DeskDive` v0.5.2) | Foreground agent shell + Wayland portal / WGC | Guarded multi-step MCP workflows, native vLLM/SGLang realtime WebSocket dialects | Higher local GPU footprint | Support standard OpenAI-compatible local L2 endpoints (`llama-swap`, `llama.cpp`, `ollama`, `vLLM`) alongside `computer-use-mini` `batch` |
| **BUA Dive / Kalino / Hover / Freefall / Dive Makeup / SeedDive** | Rust desktop agents & Wayland capture | Local STT, mid-task steering, per-click control-name verification, pre-share preview, tab identity checks, append-only KV-cache prefix, Set-of-Marks, local URL resolution | Fragmented across browser-only or OS-specific stacks | Unified Linux + Windows 11 pure-Rust thin client (`unsafe_code = "forbid"`) backed by `computer-use-mini` |

---

## 2. Target Metrics (Jarvis Phase 2 -> Phase 3)

- **Realtime-Bench 1.5:** `>= 60%` pass@1, `>= 53.3%` pass^3 (`>= 8/15` consistent), **`< 1.0s`** median action latency (`< 50ms` L1, `< 450ms` L2, `< 1.8s` L3 compound batch).
- **SkyBench (Linux & Windows/macOS forms):** `>= 90%` form accuracy, `< 10%` vision-token cost vs screenshot-loop baselines (standard UI steps use ~0 image tokens via semantic delta snapshots).
- **Safety & Reliability:** `0` unconfirmed Send/Pay/Buy/Delete/Transfer executions, `0` payment double-presses, `< 50ms` double-Esc / voice barge-in stop with auditable `StopReceipt` (`done` / `queued` / `uncertain`).

---

## 3. Phased Execution Plan

### Phase 1 — Pure-Rust V1 Foundation (Completed at `ac9e52a`)
- 4-crate workspace (`audio-stt`, `hotkey-abort`, `context-router-mcp`, `hud-overlay`), `unsafe_code = "forbid"`, zero lint suppressions, `scripts/check-guardrails.sh`, GitHub Actions CI (`ubuntu-latest`, `windows-latest`), 18/18 unit tests.

### Phase 2 — Live MCP, Fail-Closed Safety, Verification & Zero-LLM Reflexes
- **Slice 1 (Active — `/tmp/wt-jarvis-phase2-mcp`):**
  - Live `rmcp = { version = "3.17.0", default-features = false }` Streamable HTTP MCP client (`McpTransport` trait + `RmcpStreamableClient` + `fetch_delta_context` for `browser_tabs`, `desktop_observe`, `browser_snapshot(since="latest")`).
  - Pre-click freshness & foreground focus-ownership check + idempotency ledger (payment double-press protection) + post-click DOM/URL/window change verifier (`verifier.rs`).
  - Irreversible-action voice confirmation gates for **Send / Pay / Buy / Delete / Transfer** + unnamed-button screen-text inspection + single-use voice confirmation tokens (`safety.rs`).
  - Visible `StopReceipt` (`done` / `queued` / `uncertain`) in `hud-overlay` on double-Esc or voice barge-in.
- **Slice 2 — Zero-LLM Grounding & Local URL Resolution:**
  - Direct visible-control grounding (`"click Save"`, `"open Settings"`) matched locally against latest semantic snapshot with 0 LLM tokens.
  - Local URL resolution (`"go to github"`, `"open calendar"`) without calling a model.
  - Streaming early-action policy: allow reversible actions before full transcript ends while holding irreversible actions until final transcript + confirmation.
- **Slice 3 — Live Local STT + Multilingual Barge-In & Mid-Task Voice Steering:**
  - Wire PipeWire / WASAPI capture + `sherpa-onnx` (Moonshine Base EN INT8 / Parakeet v2 INT8 + Silero VAD) for `< 100ms` mid-task voice intake.
  - Multilingual `"stop"` / barge-in recognizer integrated with `AbortLatch` and `StopReceipt`.
  - Duplicate-request suppression when the current semantic snapshot already satisfies the request (Oxidive parity).
- **Slice 4 — Live L2 RIL Streaming Client & Adaptive Reasoning Budget:**
  - Connect `JARVIS_L2_ENDPOINT` (OpenAI-compatible SSE streaming for local `Qwen2.5-3B/7B`, `Mistral 5 Nano`, `vLLM`/`SGLang`) with append-only KV-cache prefix reuse.
  - Adaptive budget router: fast streaming L1/L2 on dynamic Play/Life tasks; careful L3 delta-verified `batch` on static Work/form tasks.

### Phase 3 — Native HUD, Privacy Shield & Benchmark Harness
- **Slice 5 — Native HUD Overlay & Auto-Dodge Pill:**
  - Compact Dynamic-Island-style floating pill (Linux Wayland/X11 + Windows 11) that automatically dodges target click coordinates before dispatch.
  - First-frame privacy preview + password/PII region masking + CAPTCHA handoff pause state.
- **Slice 6 — Realtime-Bench 1.5 & SkyBench Replay Harness:**
  - Deterministic trace replay + latency/pass@1/pass^3/token-cost telemetry exporter.
  - Regression gate in CI ensuring latency and pass^3 never regress.
