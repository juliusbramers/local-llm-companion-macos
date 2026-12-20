# local-llm — Implementation Plan

> **Status:** Planning & Design (Rev 2 — Dec 20, 2026)  
> **Target Repository:** `juliusbramers/local-llm-companion-macos`  
> **CLI Binary:** `local-llm` (Rust, Apple Silicon `arm64`, macOS 26.4+ / 27+ optimized)

## 1. Product Vision

`local-llm` is a standalone, single-binary Rust CLI and macOS background service that turns any Apple Silicon Mac (M1 through M5+) into a high-performance, private OpenAI-compatible inference server inside your Tailscale network.

- **Pure-play & independent:** Zero dependency on external apps, global Python environments, Homebrew (for runtime), or Xcode.
- **Hardware-adaptive (M1 → M5+):** Automatically detects Apple Silicon chip generation, unified memory, and Metal working-set limits; optimizes for **32 GB M1 Max** as the pilot target while automatically unlocking newer capabilities (official `splash` on M3+, higher residency/context on 48–128 GB Macs, macOS 27 Metal features).
- **Qwen 4 first, any model supported:** Curated catalog focused on **Qwen 4** and trusted official/Unsloth/`mlx-community`/Jundot checkpoints, plus paste-any-Hugging-Face-URL/ID downloading and saved **model profiles** for one-command switching and restoration.
- **Near-zero-config Tailscale + single API key:** Exposes a clean OpenAI-compatible API guarded by a single rotatable Bearer API key, checking Tailscale availability automatically and supporting both Tailscale Serve HTTPS (default) and zero-admin-click Tailnet Direct HTTP.
- **Safe, non-breaking updates:** Versioned runtime isolation + transactional update/smoke-test/rollback for both `local-llm` and its managed `oMLX` / `Splash` runtimes.

---

## 2. Rust Workspace Layout

**Dev prerequisite (source builds only):** Install the stable Rust toolchain (`brew install rust` or `rustup`). End users install prebuilt `arm64` binaries via `install.sh` and never need Rust or Xcode.

```text
local-llm-companion-macos/
├── Cargo.toml                  # Workspace manifest (Rust 2024 edition)
├── Cargo.lock                  # Committed lockfile for reproducible builds
├── install.sh                  # One-line POSIX arm64 installer (no sudo/Xcode/Python)
├── docs/
│   ├── PLAN.md                 # This implementation plan
│   ├── DECISIONS.md            # Architectural Decision Records (ADRs)
│   ├── ARCHITECTURE.md         # System, gateway, macOS FFI, and update architecture
│   ├── MODELS.md               # Verified Qwen 4 catalog, 32 GB M1 Max tuning & profiles
│   └── TAILSCALE.md            # Out-of-the-box Tailscale setup & client integration
└── crates/
    ├── local-llm/              # Binary crate: CLI (`clap`), TUI (`cliclack`, `indicatif`), formatting
    ├── local-llm-core/         # Config (TOML), state/manifests (JSON), model catalog, profiles, atomic I/O
    ├── local-llm-macos/        # Metal (`objc2-metal`), `sysctl`, memory pressure, IOKit power assertion, `launchd`
    └── local-llm-service/      # Supervisor actor, Axum OpenAI gateway, Unix control socket, oMLX/Splash adapters, HF downloader, transactional updater
```

---

## 3. CLI Surface (`local-llm`)

### Setup & Diagnostics
- `local-llm init` — Interactive guided setup (detects hardware/Metal limits, recommends 32 GB M1 Max Qwen 4 profile or lets you pick/paste a model, provisions oMLX `0.8.7` + optional Splash/`splash-m1`, creates your API key, configures Tailscale, starts LaunchAgent, runs live smoke probe, prints ready-to-paste Base URL + Key + Model ID).
- `local-llm doctor [--json]` — Read-only hardware & health snapshot: chip, RAM, `MTLDevice.recommendedMaxWorkingSetSize`, macOS version/build, memory pressure & swapout delta, installed oMLX/Splash versions, Tailscale status, service liveness, and optional `--smoke` end-to-end inference probe.

### Service Lifecycle (`launchd` LaunchAgent)
- `local-llm start` / `stop` / `restart` / `status [--smoke]` / `logs [-f] [--engine|--gateway]`
- `local-llm service install` / `service uninstall` — Manages `~/Library/LaunchAgents/io.github.juliusbramers.local-llm.plist` (`ProcessType=Standard`, `KeepAlive`, IOKit `PreventUserIdleSystemSleep` assertion while active + optional `caffeinate -i` guard).
- `local-llm serve` — Internal foreground daemon invoked by `launchd` (runs supervisor + OpenAI gateway + Unix control socket).

### Models & Model Profiles
- `local-llm model list` — Shows installed models and curated hardware-rated catalog entries (Qwen 4 + trusted Unsloth/`mlx-community`/Jundot + fallbacks).
- `local-llm model pull [<alias> | <hf-repo-or-url>]` — Interactive picker if omitted, or paste any Hugging Face repo ID / URL (MLX or GGUF). Pre-checks RAM fit, detects Qwen 4 PLE tensors & `trust_remote_code`, downloads with resumable multi-file progress bars (`indicatif`), and fetches matching DFlash2 draft when Splash is selected.
- `local-llm model use <model> [--profile <name>]` — Drains active generation, updates selection, reloads engine, and verifies health.
- `local-llm model remove <model>`
- `local-llm config` (interactive editor) / `local-llm config show` / `local-llm config set [--context N] [--kv affine8|affine4|turboquant|int8|nvfp4|bf16] [--memory-guard safe|balanced|aggressive] [--engine omlx|splash] [--ple-offload auto|on|off] [--expert-residency 1-100] [--hot-cache-mb N] [--thinking auto|off] [--temperature F] [--top-p F] [--top-k N] [--presence-penalty F] [--max-tokens N]`
- `local-llm profile list` / `profile show <name>` / `profile use <name>` / `profile save <name>` / `profile reset <name>` / `profile delete <name>` — Save, restore, and switch between built-in defaults (`qwen4-daily`, `qwen4-fast`, `qwen4-long`, `qwen36-safe`) and custom user profiles.

### API Key & Tailscale
- `local-llm key show` — Shows key metadata (ID prefix, created timestamp, never raw secret after creation).
- `local-llm key rotate` (alias: `recreate`) — Generates a fresh `sk-local-...` single active key, displays it once, updates `auth.json` atomically (SHA-256 hash only), and immediately hot-reloads the running gateway over the Unix control socket with zero model reload.
- `local-llm tailscale status` — Checks Tailscale installation (App Store / Standalone / Homebrew), login state, IPv4, MagicDNS, HTTPS capability, and active Serve route; prompts clearly with install instructions if Tailscale is missing.
- `local-llm tailscale enable [--transport serve-https|tailnet-http] [--port 443|8787]` — Configures exposure (Serve HTTPS by default with guided browser consent URL if HTTPS isn't enabled on the tailnet yet, or direct `100.x.y.z` HTTP for zero Admin Console interaction).
- `local-llm tailscale disable`
- `local-llm client-config [--format openai|hermes|opencode|curl]` — Prints exact Base URL, model ID, and configuration snippet.

### Safe Updates & Rollback
- `local-llm update [--check] [--component all|cli|omlx|splash]` — Checks for compatible newer versions, downloads & verifies SHA-256 + `codesign`, stages into a new versioned directory, runs an isolated smoke test, and atomically switches the active pointer while keeping the previous version intact.
- `local-llm rollback [--component cli|omlx|splash]` — Instantly reverts to the previous verified version without touching downloaded model weights or user profiles.
- `local-llm uninstall [--keep-models|--purge-models|--dry-run|--yes]` — Stops the service, cleans up Tailscale Serve and the LaunchAgent, removes runtimes, API keys, logs, caches, and binary, and asks interactively whether to keep or delete downloaded models in `~/Library/Application Support/local-llm/models/`.

---

## 4. Phased Implementation Milestones

### Milestone 1 — Workspace Scaffold, Core State & Native macOS Probe
- Initialize Rust Cargo workspace (`local-llm`, `local-llm-core`, `local-llm-macos`, `local-llm-service`) and pinned toolchain (`rust-toolchain.toml`).
- Implement `local-llm-macos`:
  - `sysctl` (`hw.memsize`, `machdep.cpu.brand_string`, `kern.osproductversion`)
  - `objc2-metal` probe (`MTLCreateSystemDefaultDevice`, `hasUnifiedMemory`, `recommendedMaxWorkingSetSize`, `supportsFamily` for M1/M2 Apple7/8 vs M3+ Apple9+ detection)
  - `host_statistics64` memory/swapout telemetry
  - IOKit RAII power assertion (`IOPMAssertionCreateWithName` / `PreventUserIdleSystemSleep`)
- Implement `local-llm-core`: macOS directory layout (`~/Library/Application Support/local-llm`, `~/Library/Logs/local-llm`, `~/Library/Caches/local-llm`), atomic `0600` file writes (`tempfile`), `config.toml`, `profiles.json`, `models.json`, `auth.json`, and curated trusted model catalog.
- Deliver working `local-llm doctor` (hardware/OS/Metal/memory/Tailscale check) with unit tests.

### Milestone 2 — Runtime Provisioner & Resumable Hugging Face Downloader
- Implement versioned runtime manager for **oMLX `v0.8.7`** (`oMLX-0.8.7-macos26-27.dmg`): download, SHA-256 verify, `codesign` verify (`app.omlx` / Team ID `PSK5Q5T46L`), read-only `hdiutil` mount, `ditto` extraction into `runtimes/omlx/0.8.7/oMLX.app` (zero `/Applications` or `~/.omlx` writes).
- Implement hardware-adaptive Splash provisioner:
  - M3+ → official `incoai/splash` `1.9.0` (`splash-1.9.0-arm64-macos26.tar.gz`)
  - M1/M2 → `paperniuk/splash` `1.8.2-m1.1` (`splash-1.8.2-m1.1-arm64-macos26.tar.gz`)
  - Extracts privately into `runtimes/splash/<version>/` with generated wrapper script wired to oMLX's `integrations.splash_path`.
- Implement resumable Hugging Face downloader (`reqwest` + `indicatif`, `Range`/`206` resume, revision commit pinning, SHA-256/size verification, MLX Safetensors + multi-shard Unsloth GGUF support, automatic PLE tensor inspection, `trust_remote_code` warning & explicit opt-in, automatic `incoai/Qwen4-35B-A3B-DFlash2` draft pairing when Splash is chosen).
- Deliver `local-llm model list|pull|remove` and `local-llm profile list|show|save|use|reset|delete`.

### Milestone 3 — Supervisor Actor, OpenAI Gateway & Control Plane
- Implement oMLX v0.8.7 config generator (`settings.json` schema `"1.0"` + `model_settings.json` schema `4`, clean isolated env, internal loopback auth credentials, `integrations.splash_path`, `qwen4_ple_ssd_offload`, `moe_expert_offload_enabled`, `turboquant_kv_scheme`, `dflash_draft_model`).
- Implement single-owner Tokio supervisor actor managing the oMLX child process group, `/health` + generation smoke probe, graceful `SIGTERM` drain, and crash recovery.
- Implement Axum OpenAI gateway on `127.0.0.1:8787` (or Tailscale IPv4 in `tailnet-http` mode):
  - Single active Bearer API key verified via constant-time `subtle` SHA-256 digest comparison
  - Strict route allowlist (`/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/health`) — `/admin/*` and engine management never exposed
  - Transparent byte-level SSE streaming (`Body::from_stream`) with independent connect, header (30–60 min prefill), and chunk-idle timeouts, plus downstream-drop cancellation propagation
  - Qwen 4 `reasoning_effort` normalization (`off`/`low`/`high`/`xhigh` mapping) and bounded concurrency queue (`1` active + configurable waiter)
- Implement private Unix domain socket (`run/control.sock`) for live `status`, `key rotate` hot-reload, `model use` drain-and-switch, and `shutdown`.

### Milestone 4 — `launchd`, Tailscale Automation & Polished Interactive CLI
- Implement `local-llm service install|uninstall`, `start|stop|restart|status|logs` using `launchctl bootstrap/bootout/kickstart` against `gui/<uid>`.
- Implement Tailscale discovery (`TAILSCALE_BE_CLI=1` app bundle + CLI paths), `tailscale status --json` parsing, `tailscale serve --bg` setup with live consent-URL streaming, and `--transport tailnet-http` fallback.
- Build polished interactive flows (`cliclack`) for `local-llm init`, `local-llm model pull`, and `local-llm config`.

### Milestone 5 — Non-Breaking Updater, One-Line Installer & Live Hardware Verification
- Implement transactional `local-llm update` and `local-llm rollback` with activation journal (`discover → download → verify → stage → smoke-test → activate → commit`) and automatic rollback on failed smoke test.
- Write `install.sh` (one-line `curl -fsSL ... | sh` verifying arm64 + macOS 26.4+/27+, installing `local-llm`, optionally running `local-llm init` on `/dev/tty`).
- Add GitHub Actions CI (`cargo test`, `clippy`, arm64 release build, `cargo-dist` / checksums / Homebrew tap formula).
- Run live end-to-end verification on this Apple Silicon Mac (`oMLX 0.8.7` + Qwen 4 + `splash-m1` + Tailscale + streaming + tool calling + key rotation + update rollback).

---

## 5. Verification Strategy

1. **Unit & Contract Tests (CI, no GPU needed):** Config/profile validation, Qwen 4 PLE safetensors header parser, oMLX `v0.8.7` JSON schema emission, constant-time auth & live key rotation, SSE streaming pass-through & cancellation, Tailscale JSON parser, resumable downloader, and transactional update/rollback journal recovery using a mock HTTP engine.
2. **Real Apple Silicon Hardware Verification:**
   - Fresh `local-llm init` on macOS 27.2.1.
   - Measure cold prefill, warm prefix-cache reuse, decode tok/s, peak memory, and swapout deltas for `qwen4-daily` (native oMLX `0.8.7`), `qwen4-fast` (`splash-m1` + DFlash2), and `qwen36-safe`.
   - Verify streaming tool calls, `reasoning_effort` handling, and non-looping long reasoning.
   - Verify Tailscale reachability from a second device with valid key (`200`), invalid/rotated key (`401`), blocked `/admin` route (`404`), and negative LAN reachability check.
