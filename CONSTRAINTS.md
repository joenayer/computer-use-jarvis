# Quality & Safety Constraints

These constraints are enforced by CI (`.github/workflows/ci.yml`) and `scripts/check-guardrails.sh`:

1. **Zero Unsafe:** `[workspace.lints.rust] unsafe_code = "forbid"`.
2. **Zero Suppressions Creep:** Do not introduce `#[allow(clippy::` or `#[allow(dead_code)]` in production library code (`crates/*/src/` or `src/`).
3. **Zero Leaks:** No hardcoded private URLs, tokens, API keys, RFC 1918 internal IPs, or personal home directory paths.
4. **Dual Licensing:** `LICENSE`, `LICENSE-MIT`, and `LICENSE-APACHE` must remain present and match `Cargo.toml` (`MIT OR Apache-2.0`).
5. **Fail-Closed Safety:** Every destructive command pattern in `context-router-mcp::safety` must have unit tests confirming rejection.
6. **Clean Formatting & Lints:** `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings` must exit 0.
7. **Real Tests:** Every workspace crate must carry real unit tests passing under `cargo test --workspace`.
