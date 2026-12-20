# System Architecture

## 1. High-Level Topology

```text
┌────────────────────────────────────────────────────────────────────┐
│ Remote Client on Tailnet (Hermes Agent, OpenCode, Continue, SDK)   │
└───────────────────────────────┬────────────────────────────────────┘
                                │ HTTPS (Serve) or WireGuard HTTP (tailnet-http)
                                │ Authorization: Bearer sk-local-...
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│ macOS Host (Apple Silicon M1–M5+, macOS 26.4+ / 27+)               │
│                                                                    │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ launchd User LaunchAgent (`local-llm serve`)                 │  │
│  │  • ProcessType=Standard, KeepAlive, IOKit idle-sleep guard   │  │
│  │                                                              │  │
│  │  ┌─────────────────────────┐  ┌───────────────────────────┐  │  │
│  │  │ Unix Control Socket     │  │ Axum OpenAI Gateway       │  │  │
│  │  │ run/control.sock (0600) │  │ 127.0.0.1:8787 (default)  │  │  │
│  │  │ • status / doctor       │  │ • Single Bearer key auth  │  │  │
│  │  │ • live key hot-reload   │  │ • Constant-time SHA-256   │  │  │
│  │  │ • drain & model switch  │  │ • Route allowlist only    │  │  │
│  │  │ • safe runtime update   │  │ • Zero-buffer SSE stream  │  │  │
│  │  └───────────┬─────────────┘  │ • Reasoning effort map    │  │  │
│  │              │                │ • Bounded concurrency (1) │  │  │
│  │              ▼                └─────────────┬─────────────┘  │  │
│  │  ┌──────────────────────────────────────────▼─────────────┐  │  │
│  │  │ Supervisor Actor (Tokio)                               │  │  │
│  │  │ • Owns child lifecycle, health/smoke probes, rollback  │  │  │
│  │  └──────────────────────────┬─────────────────────────────┘  │  │
│  └─────────────────────────────┼────────────────────────────────┘  │
│                                │ 127.0.0.1:8788 (internal sub-key) │
│                                ▼                                   │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ Private oMLX v0.8.7 (`runtimes/omlx/0.8.7/oMLX.app/...`)     │  │
│  │ • Headless, isolated HOME/TMPDIR, `--no-hf-cache`            │  │
│  │ • Native MLX + PLE SSD offload + expert residency + KV cache │  │
│  │                                                              │  │
│  │   └── Optional External Engine (`integrations.splash_path`)  │  │
│  │       • M3+: `runtimes/splash/1.9.0/bin/splash`              │  │
│  │       • M1/M2: `runtimes/splash/1.8.2-m1.1/bin/splash-m1`    │  │
│  │       • DFlash2 speculative decoding (`incoai/...-DFlash2`)  │  │
│  └──────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────┘
```

---

## 2. Filesystem Layout (macOS Standard Paths)

All directories are created with mode `0700`; sensitive state/auth files are atomically written via same-directory `tempfile` + `sync_all` + rename with mode `0600`.

```text
~/Library/Application Support/local-llm/
├── config.toml                   # User configuration (ports, transport, active model/profile)
├── auth.json                     # Single active API key SHA-256 digest + key ID + created_at (0600)
├── state.json                    # Runtime pointers, verified launch history, update journal
├── profiles.json                 # Saved built-in & user model profiles
├── models.json                   # Installed model registry (pinned HF revision, format, PLE info)
├── run/
│   └── control.sock              # Short-path Unix domain socket (<104 bytes)
├── active/                       # Per-file symlink view of the active model for oMLX `--model-dir`
├── models/                       # Downloaded weights & drafts (never deleted during runtime updates)
│   ├── store/<canonical-id>/
│   └── drafts/<draft-id>/
├── runtimes/                     # Independently versioned inference engines
│   ├── omlx/<version>/oMLX.app/  # Extracted notarized oMLX bundle (with precompiled mlx.metallib)
│   └── splash/<version>/         # Extracted Splash or splash-m1 archive + private launcher wrapper
├── engine-data/                  # Isolated oMLX `--base-path`, private HOME, TMPDIR, SSD KV cache
└── releases/<version>/           # Staged/previous `local-llm` binaries for rollback

~/Library/Logs/local-llm/
├── gateway.log                   # Sanitized request metadata (never prompts, responses, or keys)
└── engine.log                    # oMLX & Splash stdout/stderr

~/Library/Caches/local-llm/
└── downloads/                    # Resumable `.part` download files & manifests

~/Library/LaunchAgents/
└── io.github.juliusbramers.local-llm.plist
```

---

## 3. Rust Crate Responsibilities

| Crate | Core Crates Used | Responsibilities |
|---|---|---|
| `local-llm` | `clap` 4.6, `cliclack` 0.5, `indicatif` 0.18, `owo-colors` 4.3, `comfy-table` 8.0 | CLI commands, interactive `init` / `model pull` / `config` wizards, `--json` machine output, progress bars. |
| `local-llm-core` | `serde` 1.0, `toml` 1.2, `serde_json` 1.0, `tempfile` 3.27, `thiserror` | Schema-versioned config/state/profile/catalog types, atomic persistence, safetensors/GGUF inspection, Qwen 4 PLE detection. |
| `local-llm-macos` | `objc2-metal` 0.3, `libc`, `security-framework` 3.7 | `sysctl` chip/RAM probe, `MTLDevice` working-set & `supportsFamily` detection (`M1/M2` vs `M3+`), `host_statistics64` memory/swapout deltas, IOKit `PreventUserIdleSystemSleep` RAII assertion, `launchctl` plist management, `codesign` & `hdiutil` verification helpers. |
| `local-llm-service` | `tokio` 1.54, `axum` 0.8, `hyper` 1.13, `reqwest` 0.13, `subtle` 2.6, `sha2`, `tracing` | Supervisor actor, OpenAI reverse proxy gateway, Unix socket control server/client, oMLX `0.8.7` + Splash config/process adapters, resumable HF downloader, Tailscale manager, journaled updater & rollback engine. |

---

## 4. OpenAI Gateway Contract

### Exposed Endpoints
| Endpoint | Auth | Behavior |
|---|---|---|
| `GET /v1/models` | Bearer required | Returns the active model (and alias) with verified context/output metadata. |
| `POST /v1/chat/completions` | Bearer required | Streaming & non-streaming chat, tools, structured outputs, `stream_options.include_usage`. |
| `POST /v1/responses` | Bearer required | Direct pass-through to oMLX Responses API with preserved SSE event names. |
| `POST /v1/embeddings` | Bearer required | Pass-through when an embedding model is loaded. |
| `GET /health` | Local/minimal | Minimal gateway liveness (`{"status":"ok"}`); detailed diagnostics stay local on `control.sock`. |
| Everything else (`/admin/*`, etc.) | Bearer first (`401`), then `404` | Never forwarded upstream. |

### Streaming, Timeouts & Compatibility Guards
- **Zero application buffering:** `reqwest::Response::bytes_stream()` wrapped with an idle-timeout/cancellation adapter into `axum::body::Body::from_stream(...)`. Dropping the client connection cancels the upstream stream immediately.
- **Independent timeouts:** Short loopback connect timeout (5 s), configurable long response-header/prefill budget (default **30 minutes** for cold 64k–128k prompts), and per-chunk stream-idle timeout (default **5 minutes**). No short global total timeout.
- **Qwen 4 `reasoning_effort` normalization:** When Qwen 4 thinking is enabled (`auto`), normalizes OpenAI-style `reasoning_effort` to Qwen 4's strict template enum (`none`/`minimal`/`off` → `off`; `low` → `low`; `medium`/`high` → `high`; `xhigh`/`max`/`ultra` → `xhigh`) so clients sending `medium` do not receive HTTP 400 errors.
- **Concurrency admission:** Default `1` active generation + `1` queued waiter (configurable) to prevent OOM spikes on 32 GB unified memory; overflow returns HTTP `429` with `Retry-After`.
- **Single API key auth:** `Authorization: Bearer <token>` parsed per RFC 9110 (case-insensitive scheme), hashed with SHA-256, compared via `subtle::ConstantTimeEq`. On `local-llm key rotate`, the supervisor atomically swaps the in-memory digest and immediately invalidates the old key without restarting oMLX.

---

## 5. oMLX `v0.8.7` & Splash Integration Contract

### Pinned Runtime Manifest (Initial Release)
- **oMLX `v0.8.7`** (`70b48f6`): `oMLX-0.8.7-macos26-27.dmg` (`405,687,208` bytes, SHA-256 `61cf3c0fceaf49dd9e0c212b01eec222296379a932f7f8014a0f96d7fa3d6131`, `app.omlx` / Team ID `PSK5Q5T46L`).
- **Splash (M3+):** `incoai/splash` `1.9.0` (`splash-1.9.0-arm64-macos26.tar.gz`, `125,667,850` bytes, SHA-256 `96a41123b4618e9023dbea8360a407200884be4b99f16c18652344a395a8bfe3`).
- **Splash (M1/M2):** `paperniuk/splash` `1.8.2-m1.1` (`splash-1.8.2-m1.1-arm64-macos26.tar.gz`, `155,069,137` bytes, SHA-256 `702a040f9ca62fa7dfd66d01113c80a29f4306a4635b8d4543f91a93217c1580`).

### Exact Config Generation
- **`settings.json` (`version: "1.0"`):** Sets loopback host/port, internal auth (`api_key` + `sub_keys`), memory guard tier, cache limits, and `integrations.splash_path` pointing to our private Splash wrapper script (plus `splash_kv_format`, `splash_max_memory_gb`, `splash_ane_prefill`).
- **`model_settings.json` (`version: 4`):** Keyed by active model directory name; sets `max_context_window`, `max_tokens`, `is_pinned: true`, `qwen4_ple_ssd_offload`, `moe_expert_offload_enabled`, `moe_expert_offload_resident_fraction`, `turboquant_kv_enabled`/`scheme`/`bits`, `enable_thinking`, `reasoning_parser`, `external_engine` (`null` for native oMLX, `"splash"` for either Splash or `splash-m1`), and `dflash_draft_model` (local path to `incoai/Qwen4-35B-A3B-DFlash2`).
- **Clean environment:** Launches `omlx-cli serve --headless --base-path ... --model-dir ... --host 127.0.0.1 --port 8788 --no-hf-cache` with a sanitized environment so ambient `OMLX_*`/`HF_*` variables never hijack configuration.
- **Health verification:** Polls `GET /health` (waits through `503 loading` → `200 healthy`), verifies `/v1/models/status`, and runs a tiny 1-token authenticated generation smoke probe before opening client admission.

---

## 6. Transactional Update & Rollback Pipeline

```text
discover → download → verify (SHA-256 + codesign) → stage (new versioned dir)
         → drain active traffic → smoke-test candidate (real 1-token generation)
         → journal pending activation → atomic pointer swap → commit
         (on any failure: abort & immediately reload previous verified runtime)
```

- **Runtimes (`omlx`, `splash`):** Upgraded independently from `local-llm` and from each other; previous version stays on disk for instant `local-llm rollback --component omlx|splash`.
- **CLI Binary (`local-llm`):** Self-updates from GitHub Releases (when installed via `install.sh`) with SHA-256 verification and previous-binary retention, or delegates to `brew upgrade` when Homebrew-managed.
- **Models & Profiles:** Stored outside `runtimes/` and `releases/` so updates never re-download weights or lose user-tuned profiles.
