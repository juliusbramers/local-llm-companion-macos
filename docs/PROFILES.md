# local-llm Profile Card & Live M1 Max 32 GiB Benchmarks

> **Measured Hardware:** DevMac — Apple M1 Max (32 GiB unified RAM, 400 GB/s, Metal working set `24.96 GiB`, macOS 27.3.1)  
> **Runtimes Pre-Staged:** Private **oMLX `v0.8.9`** + **Splash-M1 `1.9.3-m1`** + **`DFlash2` draft**  
> **Endpoint (unchanged across all profile switches):** `https://julius-dev-mac.tail6e47a0.ts.net/v1`

---

## 1. Autonomous Switching & Quick-Switch Cheat Sheet (Pre-Staged on DevMac)

Both `qwen4-oq3h` and `qwen4-gguf-iq3-v35` (+ `DFlash2` draft) are downloaded and ready on DevMac.

- **Automatic client-driven switching:** `GET /v1/models` advertises every locally installed model (active model first). Whenever an OpenAI-compatible client (such as Hermes with **Discover models** enabled) sends a request for a different installed model, the `local-llm` gateway automatically drains, cleanly unloads the old engine, loads the requested model with its saved engine/KV/context/draft settings, persists `active_model`, and serves the request transparently (~14s to switch to oMLX `qwen4-oq3h`, ~38s to switch to Splash-M1 + `DFlash2` `qwen4-gguf-iq3-v35`).
- **Client-controlled reasoning:** Both `qwen4-daily` and `qwen4-fast` run with `thinking = auto`, so the client's `reasoning_effort` / Thinking toggle (`off`/`none`/`minimal` vs `low`/`medium`/`high`/`xhigh`) directly controls whether the model emits reasoning tokens.

You can also switch manually from the CLI in one command with zero code or Tailscale changes:

```sh
# General-purpose daily assistant (reasoning/thinking auto, 65K–114K ctx, best accuracy)
local-llm profile use qwen4-daily

# Fast speculative-decoding mode (Splash-M1 + DFlash2, 100–175 tok/s, 65K ctx, thinking auto)
local-llm profile use qwen4-fast

# Extended 114K context (32 GiB conservative long-context default)
local-llm profile use qwen4-long-32g

# Max 131K context ceiling (32 GiB validated ceiling, 0 MB RAM hot cache + SSD cache)
local-llm profile use qwen4-128k-32g
```

---

## 2. Live Measured Head-to-Head on DevMac (32 GiB M1 Max)

| Metric | `qwen4-daily` *(Active Default)* | `qwen4-fast` *(Speculative Speed)* | `qwen4-128k-32g` *(Max Context)* |
|---|---|---|---|
| **Model ID** | `qwen4-oq3h` | `qwen4-gguf-iq3-v35` | `qwen4-oq3h` |
| **Engine** | Native oMLX `0.8.9` | **Splash-M1 `1.9.3-m1` + `DFlash2`** | Native oMLX `0.8.9` |
| **Context Window** | `65,536` *(tuned to `114,688` on DevMac)* | `65,536` | **`131,072`** |
| **Thinking / Reasoning** | `auto` (`off`/`low`/`high`/`xhigh`) | `auto` (`off`/`low`/`high`/`xhigh`) | `off` |
| **Decode Speed (Normal)** | **~50–65 tok/s** | **~85–175 tok/s** | **49.7–52.9 tok/s** |
| **Decode Speed (Tool Calls / JSON)** | ~50–60 tok/s | **~135–449 tok/s** *(DFlash2 burst)* | ~50 tok/s |
| **Decode Speed at Long Context** | **50.46 tok/s** @ 100K | **102.53 tok/s** @ 52K | **49.69 tok/s** @ 116K |
| **Cold Prefill Speed** | ~660 tok/s | **~1,068 tok/s** *(1.6× faster)* | ~661 tok/s |
| **Warm TTFT (Prefix Cache)** | **0.46 s** (20-turn) / 2.89 s @ 100K | **0.11–0.46 s** (20-turn) / **0.34 s @ 52K** | **3.18 s** @ 116K |
| **Prefix-Cache Hit Rate (Suite D)** | **98.7%** | **99.3%** | **98%+** |
| **20-Turn Soak Total Time** | 56.86 s | **26.04 s** *(2.2× faster)* | — |
| **Swapout Delta (Cold / Warm)** | **0.0 / 0.0 MiB** | **0.0 / 0.0 MiB** | **0.0 / 0.0 MiB** |
| **Memory Pressure** | `Normal` | `Normal` | `Normal` |
| **Mid-Prefill Cancel Recovery** | 2.90–3.39 s | **0.28 s** | 3.39 s |
| **Suites A–C (Daily Assistant)** | **17/18 auto (18/18 functional)** | 16/18 auto (17/18 functional) | 16/18 auto |
| **Suite D (20-Turn Soak)** | **PASS (20/20, 0 loops)** | **PASS (20/20, 0 loops)** | — |
| **Suite E (Long-Context NIAH)** | **PASS (3/3 @ 100K)** | **PASS (3/3 @ 52K)** | **PASS (3/3 @ 116K)** |
| **Suite F (Ops & Security)** | **PASS (4/4)** | **PASS** | **PASS (4/4)** |
| **`trust_remote_code`** | Opt-in (`true`) | **None (`false`)** | Opt-in (`true`) |

### Trade-Off Summary: Which One Should You Pick?
- **Use `qwen4-daily` (current default on DevMac)** when you want **maximum accuracy**, **`reasoning_effort` support** (`low`/`high`/`xhigh` for tricky research or planning), and **114K context headroom** for long email/PDF/RAG threads.
- **Use `qwen4-fast`** when you want **instant, snappy interactive speed** (**2.2× faster** multi-turn tool sessions, **102 tok/s at 52K**, up to **449 tok/s** on structured JSON tool calls, **0.34 s warm TTFT**) and **zero `trust_remote_code`**, within a 65K context window.

---

## 3. Full Built-In Profile Catalog (All 8 Profiles)

| Profile | Target RAM | Model | Engine | Context | KV | Experts | Best For |
|---|---:|---|---|---:|---|---:|---|
| `qwen4-daily` | 32 GiB+ | `qwen4-oq3h` | oMLX `0.8.9` | `65,536` | `affine8` | `100%` | Everyday personal assistant (`thinking: auto`) |
| `qwen4-fast` | 32 GiB+ | `qwen4-gguf-iq3-v35` | Splash `1.9.3-m1` + `DFlash2` | `65,536` | `int8` | Engine | Maximum tok/s & tool-call speed (zero remote code) |
| `qwen4-long-32g` | 32 GiB | `qwen4-oq3h` | oMLX `0.8.9` | `114,688` | `affine8` | `100%` | Extended 114K RAG / inbox / document sessions |
| `qwen4-128k-32g` | 32 GiB | `qwen4-oq3h` | oMLX `0.8.9` | `131,072` | `affine8` | `100%` | Validated 131K upper ceiling on 32 GiB |
| `qwen36-safe` | 32 GiB | `qwen36-35b` | oMLX `0.8.9` | `65,536` | `affine8` | `100%` | Zero-PLE-offload everyday fallback |
| `muse-daily` | 24–32 GiB | `muse-glimmer-1.5-30b` | Splash `1.9.3-m1` | `65,536` | `int8` | Engine | Compact Apache-2.0 multimodal/assistant option |
| `qwen4-128k-64g` | 64 GiB+ | `qwen4-oq4h` | oMLX `0.8.9` | `131,072` | `affine8` | `100%` | Higher-precision 64 GiB daily 131K default |
| `mistral5-nano-64g` | 64 GiB+ | `mistral5-nano-oq3e` | oMLX `0.8.9` | `65,536` | native (`bf16`) | `100%` | 64 GiB Mistral 5 Nano Preview (95B/6.7B MoE) |
