# Architectural Decision Log (ADR)

Every major technical choice for `local-llm` is recorded here with its rationale, alternatives considered, and verification date.

---

## ADR-001: Standalone Product & CLI Identity (`local-llm`)
- **Date:** 2026-12-20
- **Status:** Accepted
- **Decision:** Build `local-llm` as a completely independent, macOS-only Apple Silicon CLI and background service with zero coupling to any other personal repository or client app.
- **Rationale:** Keeping the harness pure-play makes it clean to install on any Mac via a one-liner and compatible with any OpenAI-standard client (Hermes Agent, OpenCode, Continue, Cline, OpenAI Python/Node SDKs, `curl`).

---

## ADR-002: Implementation Language — Rust (2024 Edition)
- **Date:** 2026-12-20
- **Status:** Accepted
- **Decision:** Implement the CLI, service supervisor, OpenAI API gateway, downloader, and updater as a single native `arm64` Rust binary (`crates/local-llm`, `local-llm-core`, `local-llm-macos`, `local-llm-service`).
- **Rationale:**
  - Single fast, low-memory native binary with zero runtime dependencies.
  - Strong async streaming ecosystem (`tokio` + `axum` + `reqwest`) for zero-buffering SSE pass-through and cancellation propagation.
  - Direct macOS integration via `objc2-metal`, `sysctl`, `host_statistics64`, and IOKit FFI without scraping brittle shell output.
  - Clean release distribution via GitHub Releases, `cargo-dist`, `install.sh`, and Homebrew.
- **Alternatives Considered:** Go (strong TUI & `tsnet`, rejected per user preference for Rust), Swift 6 (native Apple APIs, weaker CLI/TUI & HTTP proxy ecosystem), Python (slow startup, environment fragility).

---

## ADR-003: Inference Engine Stack — oMLX `v0.8.9` Primary + Adaptive Splash (`1.9.3` / `splash-m1 1.9.3-m1`)
- **Date:** 2026-12-31 (updated from 2026-12-20)
- **Status:** Accepted
- **Decision:**
  - Provision **oMLX `v0.8.9`** privately from its official notarized macOS 26/27 DMG (`oMLX-0.8.9-macos26-27.dmg`, commit `7053ba8ec993`, verified by SHA-256 and `codesign` Team ID `PSK5Q5T46L`).
  - Support **Splash** as a per-model/profile external engine managed by oMLX (`external_engine: "splash"` + explicit private `integrations.splash_path`):
    - **M3 / M4 / M5+:** Official `incoai/splash` (`v1.9.3`, commit `0f6074d4fb75`).
    - **M1 / M2:** Community Apple7/8 port `paperniuk/splash` (`v1.9.3-m1`, commit `1e1763b1e40f`), with explicit `--prefill-mode bounded --prefill-bound-ms 2000 --prefill-bound-scope buffer` injected by the wrapper unless overridden.
  - Updater strictly rejects `.dev`, `-dev`, `rc`, `alpha`, `beta`, `nightly`, and `canary` tags even when GitHub marks `prerelease: false` (protecting against `oMLX v0.8.10.dev1`).
- **Rationale:**
  - Extracting the notarized oMLX DMG privately provides precompiled custom Metal kernels (`mlx.metallib`) and bundled arm64 Python with **zero Xcode, zero local C++/nanobind builds, and zero global pollution** (never writes to `/Applications` or `~/.omlx`).
  - oMLX `0.8.7` (Dec 18, 2026) adds `oQh v2` trellis quantization, QSA `affine8` KV fix (#6015), Qwen 4 tool-call parser fixes (#6479/#6549), RAM + SSD prefix caching, and unified Splash supervision.
  - Letting oMLX supervise Splash avoids dual-supervisor conflicts while still allowing instant switching between native oMLX and Splash DFlash2 per profile.

---

## ADR-004: OS & Hardware Target — Apple Silicon M1+, macOS 26.4+ / 27+ Focused
- **Date:** 2026-12-20
- **Status:** Accepted
- **Decision:** Require Apple Silicon (`arm64`) and macOS 26+ (minimum **macOS 26.4+** for Splash; primary optimization and testing on **macOS 27+**). Never hardcode fixed RAM percentages or blindly mutate global `iogpu` sysctls.
- **Rationale:**
  - Queries live `MTLDevice.recommendedMaxWorkingSetSize` and `MTLDevice.supportsFamily` at runtime so recommendations adapt accurately across 16–128 GB and M1–M5+ Macs.
  - Avoids fragile global `iogpu.wired_limit_mb` overrides by default (which reset on reboot and can cause swap/thrashing on 32 GB Macs).
  - Automatically unlocks official Splash on M3+ (`Apple9+`) and Metal 4 / M5 features when supported by the pinned runtime.

---

## ADR-005: Process Isolation, Single Active API Key & Loopback Gateway
- **Date:** 2026-12-20
- **Status:** Accepted
- **Decision:**
  - Run oMLX strictly on `127.0.0.1:<engine_port>` with internal credentials.
  - Run our Rust Axum gateway in front of it, enforcing a **single active Bearer API key** (`sk-local-...`) stored only as a SHA-256 digest in `auth.json` (`0600` in a `0700` directory) and verified with constant-time `subtle::ConstantTimeEq`.
  - Allowlist only OpenAI inference routes (`/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/health`), keeping oMLX `/admin/*` completely unreachable remotely.
  - Hot-reload keys instantly over a private Unix domain socket (`run/control.sock`) with zero model reload.
- **Rationale:** One active API key keeps CLI and client management effortless while preserving defense-in-depth, zero secret leakage on disk, and instant key rotation if a key is ever exposed.

---

## ADR-006: Out-of-the-Box Tailscale Strategy — Serve HTTPS Default + Zero-Click Tailnet HTTP Option
- **Date:** 2026-12-20
- **Status:** Accepted
- **Decision:**
  - Check Tailscale availability automatically (checking App Store bundle with `TAILSCALE_BE_CLI=1`, Standalone `/usr/local/bin/tailscale`, and Homebrew). If absent or logged out, guide the user to install/sign in while keeping loopback serving functional.
  - **Default transport (`serve-https`):** Bind gateway to `127.0.0.1:8787` and configure `tailscale serve --bg --https=443 http://127.0.0.1:8787` (`https://<mac>.<tailnet>.ts.net/v1`). Stream consent URLs interactively if HTTPS certificates aren't yet enabled on the tailnet.
  - **Zero-Admin-Console transport (`tailnet-http`):** Bind gateway directly to `tailscale ip -4` on port `8787` (`http://100.x.y.z:8787/v1`). Works on any stock personal tailnet with **zero Tailscale Admin Console clicks**, still WireGuard-encrypted peer-to-peer.
  - Fail closed if Tailscale is unavailable; **never** fall back to `0.0.0.0` and **never** enable Tailscale Funnel.

---

## ADR-007: Pilot Model Focus & Built-in Model Profiles (32 GB M1 Max First)
- **Date:** 2026-12-20
- **Status:** Accepted
- **Decision:**
  - Focus the curated catalog on **Qwen 4** (`Qwen/Qwen4-35B-A3B` derivatives from `mlx-community`, `unsloth`, `Jundot`, and `lmstudio-community`, plus official `incoai/Qwen4-35B-A3B-DFlash2` draft) alongside trusted Qwen 3.6/3.5/3.8 fallbacks for smaller/zero-offload tiers.
  - Optimize the default 32 GB M1 Max pilot around **Qwen4-35B-A3B** with explicit PLE SSD offload, verified 8-bit KV cache, and saved **model profiles** (`qwen4-daily`, `qwen4-fast`, `qwen4-long`, `qwen36-safe`, plus user-saved custom profiles).
  - Flag checkpoints requiring `trust_remote_code` (such as Jundot `oQ3h`/`oQ4h`) explicitly and require user opt-in before enabling it.

---

## ADR-008: Service Lifecycle (`launchd` LaunchAgent + Sleep Prevention)
- **Date:** 2026-12-20
- **Status:** Accepted
- **Decision:** Run `local-llm serve` as a per-user `launchd` LaunchAgent (`~/Library/LaunchAgents/...`) with `ProcessType=Standard`, `KeepAlive`, `ThrottleInterval=30`, and RAII IOKit `PreventUserIdleSystemSleep` assertion (plus optional `caffeinate -i` guard) so the Mac stays awake while serving without requiring `sudo`.
- **Rationale:** User LaunchAgents run cleanly in the user's Aqua/Metal session, require no root privileges, and integrate smoothly with per-user file ownership and `launchctl bootstrap/bootout/kickstart`.

---

## ADR-009: Transactional, Non-Breaking Updates & Rollback
- **Date:** 2026-12-20
- **Status:** Accepted
- **Decision:** Isolate `local-llm` releases and `oMLX` / `Splash` runtimes into versioned directories outside `models/` and `config.toml`. Every update executes a journaled transaction (`discover → download → verify → stage → smoke-test → activate → commit`) and retains the prior working version for instant automatic or manual `local-llm rollback`.
## ADR-010: Proactive Memory Pressure Guard, 100% Expert Residency & Phase-Aware Streaming
- **Date:** 2026-12-31
- **Status:** Accepted
- **Decision:**
  - Keep 100% MoE expert residency across all built-in profiles (never default to 65–75% partial expert offload) and decouple SSD prefix caching (`ssd_prefix_cache`) from RAM hot cache (`hot_cache_mb = 0` valid).
  - Run a proactive macOS memory guard combining `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` and 5 s `SwapoutDeltaTracker` sampling: `Warning` pauses >32K prompts (`503` + `Retry-After: 15`); `Critical` or >256 MiB swapout growth across 2 consecutive intervals pauses all new inference (`503` + `Retry-After: 30`) until 3 consecutive healthy samples restore `Normal`.
  - Enforce two-phase SSE streaming timeouts (Phase A prefill deadline ignoring `: keepalive` comments; Phase B per-chunk decode idle timeout) plus bounded queue-wait timeout (`429` + `Retry-After`) and unauthenticated `/ready` readiness endpoint.
