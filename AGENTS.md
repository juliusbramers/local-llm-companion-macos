# AGENTS.md

Lean repository rules for human and AI contributors working on `local-llm`.

## Scope & Principles
- **Standalone macOS Apple Silicon tool:** Keep `local-llm` 100% independent of any other repo or desktop app. Target `aarch64-apple-darwin` (M1+, macOS 26.4+ / 27+ focused).
- **Lean & explicit:** Prefer small, well-typed modules over speculative abstractions. Never silently fall back to `0.0.0.0`, Tailscale Funnel, or unverified `trust_remote_code`.
- **Single active API key:** Store only the SHA-256 digest (`0600` in `0700` dirs), compare in constant time, and never log secrets, prompts, or completions.

## Development & Quality Gate
Before committing or opening a PR, run the full local gate:
```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
- **Hermetic tests only:** Unit and integration tests MUST use temporary directories and mock HTTP/process servers. Never download real model weights, touch `~/Library/Application Support/local-llm`, modify `~/Library/LaunchAgents`, or mutate live `tailscale serve` config in automated tests.
- **No `unwrap()` in production paths:** Use typed errors (`thiserror`) and actionable user-facing messages.

## Git & GitHub Hygiene
- Keep commits small, focused, and imperative (e.g. `feat(gateway): stream SSE responses with idle timeout`).
- Commit `Cargo.lock` for reproducible binary builds; never commit secrets, `.env` files, or local model caches.
- Update `docs/DECISIONS.md`, `docs/ARCHITECTURE.md`, or `docs/MODELS.md` whenever behavior, runtime pins, or CLI commands change.
- Run `sh -n install.sh` whenever modifying the installer script.
