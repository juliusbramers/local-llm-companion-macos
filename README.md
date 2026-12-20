# local-llm

A fast, standalone **macOS Apple Silicon** CLI and background service (built in **Rust**) for running local LLMs at peak performance and exposing a private, API-key-protected **OpenAI-compatible endpoint** across your **Tailscale** network.

## Highlights

- **Apple Silicon M1 → M5+ adaptive:** Automatically detects chip generation, unified memory, and Metal working-set size — tuned for **32 GB M1 Max** as the primary pilot while automatically upgrading to official **Splash (`1.9.0+`)** on M3+ and macOS 27 capabilities.
- **Built on oMLX `v0.8.7` + optional Splash DFlash2:** Privately provisions the notarized oMLX macOS 26/27 runtime (precompiled Metal kernels, zero Xcode, zero global Python) and adaptive Splash (`1.9.0` on M3+, `splash-m1 1.8.2-m1.1` on M1/M2).
- **Qwen 4 first, any model supported:** Curated trusted catalog (`Qwen`, `mlx-community`, `unsloth`, `Jundot`, `lmstudio-community`), paste-any-Hugging-Face-URL downloads, and saved **model profiles** (`local-llm profile`) for one-command switching and restoration.
- **Near-zero-config Tailscale + single API key:** Automatic Tailscale detection, Serve HTTPS (`https://<mac>.<tailnet>.ts.net/v1`) or zero-admin-click Tailnet Direct HTTP (`http://100.x.y.z:8787/v1`), and instant zero-reload key rotation (`local-llm key rotate`).
- **Non-breaking updates & rollback:** Versioned runtime isolation + journaled, smoke-tested updates (`local-llm update` / `local-llm rollback`).

## One-Line Install (macOS 26.4+ / 27+, Apple Silicon)

```sh
curl -fsSL https://raw.githubusercontent.com/juliusbramers/local-llm-companion-macos/main/install.sh | sh
```

Requires no `sudo`, Xcode, Homebrew, or Python. The installer downloads the verified `arm64` release binary and offers to launch the interactive `local-llm init` setup wizard.

## Common Commands

```sh
local-llm init                         # Interactive setup wizard (hardware, model, API key, Tailscale, service)
local-llm doctor [--smoke]             # Hardware, Metal, memory, Tailscale & optional live generation probe
local-llm start | stop | restart       # Manage the macOS LaunchAgent service (with sleep guard)
local-llm status [--smoke]             # Live service status, active model, queue & optional smoke check
local-llm logs -f                      # Follow gateway & engine logs

local-llm model list --all             # Installed models + curated Qwen 4 / Unsloth catalog
local-llm model pull [alias-or-hf-url] # Interactive picker or paste any Hugging Face URL / repo ID
local-llm model use <model>            # Switch active model cleanly

local-llm config                       # Interactive settings editor (context, KV, PLE offload, engine, sampling)
local-llm profile list | use | save    # Switch or save tuned profiles (qwen4-daily, qwen4-fast, qwen4-long, qwen36-safe)

local-llm key show | rotate            # Inspect key metadata or rotate the single active Bearer key live
local-llm tailscale status | enable    # Check or configure Serve HTTPS / --transport tailnet-http
local-llm client-config --format hermes # Print ready-to-paste Base URL & client config snippet

local-llm update [--check]             # Safe staged updates for CLI, oMLX, and Splash
local-llm rollback --component omlx    # Instant rollback to previous verified runtime
local-llm uninstall [--keep-models|--purge-models|--dry-run] # Cleanly remove app, service & optionally models
```

## Development Prerequisites

End users install prebuilt `arm64` binaries via `install.sh` (no Rust, Xcode, or Python required).

To build from source on Apple Silicon macOS:
- Stable Rust toolchain (`brew install rust` or `rustup`)
- Run the local verification gate before pushing:
  ```sh
  sh -n install.sh
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo test --workspace
  ```

## Documentation

- [AGENTS.md](AGENTS.md) — Lean contributor, testing, and GitHub hygiene rules
- [Implementation Plan](docs/PLAN.md) — Workspace layout, CLI surface, milestones, and verification plan
- [Architectural Decision Log](docs/DECISIONS.md) — ADRs covering Rust, oMLX + Splash, Tailscale, security, and updates
- [System Architecture](docs/ARCHITECTURE.md) — Topology, filesystem layout, OpenAI gateway contract, and runtime adapters
- [Models & 32 GB M1 Max Guide](docs/MODELS.md) — Verified Qwen 4 / Unsloth catalog, memory math, profiles, and expansion paths
- [Tailscale Networking Guide](docs/TAILSCALE.md) — Out-of-the-box Tailscale behavior, Serve HTTPS vs Tailnet HTTP, and client setup
