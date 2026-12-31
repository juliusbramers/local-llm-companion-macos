# Models, Qwen 4 Optimization & 32 GB M1 Max Guide

> **Verified:** December 31, 2026  
> **Primary Hardware:** Apple M1 Max / M2 Max, 32 GB & 64 GB unified memory (400 GB/s bandwidth, Apple7/8 GPU), macOS 26.4+ / 27+
> **Primary Workload:** Daily personal-assistant agentic usage (browser automation & web research, email triage/drafting, calendar/scheduling, personal knowledge retrieval & 114K–131K RAG, multi-turn tool calling). Coding models are optional and never recommended as daily defaults.

---

## 1. Understanding Qwen 4 on a 32 GB Mac

`Qwen/Qwen4-35B-A3B` (released Dec 4, 2026, Apache 2.0) is **not** a normal 35B model on disk:
- **35B** backbone MoE weights (**~3B–3.8B active** per token, hybrid Gated DeltaNet + Qwen Sparse Attention, **1M native context**)
- **+ ~20B Per-Layer Embedding (PLE / n-gram) table (~11.9–12.8 GB quantized)**
- **+ ~2B Multi-Token Prediction (MTP) module** (omitted in `-text` conversions)

Because of the ~12 GB PLE table, a 4-bit download is **~31–35 GB on disk**, which exceeds a 32 GB Mac's unified memory if loaded naively. Running Qwen 4 cleanly on a **32 GB M1 Max** relies on two capabilities built into `local-llm`:

1. **PLE SSD Offload:** Keeps the ~12 GB n-gram lookup table streamed from Apple Silicon's fast NVMe SSD (`qwen4_ple_ssd_offload: true` in oMLX; automatic streaming in Splash), dropping resident weights to **~15.3–19.4 GB**.
2. **100% MoE Expert Residency & Decoupled SSD Prefix Cache:** Never defaults to 65–75% partial expert offload (which causes a 7–11 tok/s cliff and higher peak RAM). Instead, shrinks weights (`qwen4-oq3h` / `qwen4-3bit` / `qwen4-gguf-iq3-v35`), keeps 100% experts resident, uses `affine8` (oMLX `0.8.9`, ~1.84–1.87 GiB at 128K) or `int8` (Splash `1.9.3-m1`, ~1.35 GiB at 128K) KV cache, and decouples SSD prefix caching (`ssd_prefix_cache = true`) from RAM hot cache (`hot_cache_mb = 0` valid on 32 GB 128K). Note: TurboQuant KV is unsupported on Qwen 4 QSA in stock oMLX `0.8.9` and is rejected with an actionable error.

---

## 2. Curated Trusted Model Catalog

All curated entries come exclusively from official or trusted upstream publishers (`Qwen`, `mlx-community`, `unsloth`, `Jundot`, `lmstudio-community`, `incoai`). Users can also paste **any** Hugging Face repo ID or URL into `local-llm model pull`.

### A. Qwen 4 — Primary Focus

| Catalog Alias | Exact Hugging Face Repo | Publisher | Format | Disk | Resident (PLE Offload) | `trust_remote_code` | Best Fit |
|---|---|---|---|---:|---:|:---:|---|
| `qwen4-4bit` | `mlx-community/Qwen4-35B-A3B-4bit-text` | mlx-community | MLX 4-bit | 31.3 GB | ~19.4 GB | No | **32 GB pilot (oMLX w/ expert residency, or Splash-M1)**; 48 GB+ native |
| `qwen4-3bit` | `mlx-community/Qwen4-35B-A3B-3bit-text` | mlx-community | MLX 3-bit | 24.3 GB | ~15.3 GB | No | **32 GB lightest zero-remote-code Qwen 4**; 24–32 GB long context |
| `qwen4-oq3h` | `Jundot/Qwen4-35B-A3B-oQ3h-mtp` | Jundot (oMLX) | oQh v2 trellis | 30.96 GB | **~18.2 GB** | Yes (opt-in) | **32 GB M1/M2 Max daily personal-assistant leader** (100% experts, 114K–131K ctx; works in oMLX `0.8.9` & Splash `1.9.3-m1`) |
| `qwen4-gguf-iq3-v35` | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ3_XXS`) | Unsloth | Dynamic v3.5 GGUF | 28.8 GB | ~16.8 GB* | No | **32 GB Splash-M1 daily GGUF leader** (zero remote code, DFlash2 ready) |
| `qwen4-gguf-q4xl-v35` | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`) | Unsloth | Dynamic v3.5 GGUF | 36.6 GB | ~24.8 GB* | No | **64 GB Splash-M1 daily GGUF leader** (zero remote code, DFlash2 ready) |
| `qwen4-gguf-q4` | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`) | Unsloth | Dynamic v3.1 GGUF (2 shards) | 35.2 GB | ~23.7 GB* | No | **Best long-reasoning reliability with Splash / `splash-m1` + DFlash2** (0 vs 7 verbatim loops in Splash's 108-run test); tight on 32 GB, ideal 48 GB+ |
| `qwen4-gguf-iq4` | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`) | Unsloth | Dynamic v3.1 GGUF (2 shards) | 32.0 GB | ~20.5 GB* | No | **32 GB Splash-M1 GGUF candidate** (smaller than Q4_K_M, zero remote code) |
| `qwen4-gguf-q3` | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q3_K_XL`) | Unsloth | Dynamic v3.1 GGUF (2 shards) | 30.9 GB | ~19.4 GB* | No | **32 GB Splash-M1 long-context GGUF candidate** |
| `qwen4-6bit` | `mlx-community/Qwen4-35B-A3B-6bit-text` | mlx-community | MLX 6-bit | 45.1 GB | ~33 GB | No | 64 GB+ Macs |
| `qwen4-oq4h` | `Jundot/Qwen4-35B-A3B-oQ4h-mtp` | Jundot (oMLX) | oQh v2 trellis | 35.2 GB | ~22.4 GB | Yes (opt-in) | 48 GB+ Macs |
| `qwen4-8bit` | `mlx-community/Qwen4-35B-A3B-8bit` | mlx-community | MLX 8-bit | ~60 GB | ~48 GB | No | 96–128 GB Macs |

*\*Unsloth Dynamic v3.1 GGUF ships as 2 shards (backbone + 11.5 GB Engram/PLE shard); Splash streams the PLE/engram portion from SSD automatically.*

**Official DFlash2 Speculative Draft (paired automatically when using Splash):**
- `incoai/Qwen4-35B-A3B-DFlash2` (~790 MB, long-context fine-tune of `RadixArk/Qwen4-35B-A3B-Dflash2`).

### B. Mistral, Muse Glimmer & Trusted Fallbacks

| Catalog Alias | Exact Hugging Face Repo | Size | License | Best Fit |
|---|---|---:|---|---|
| `muse-glimmer-1.5-30b` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | 15.7 GB | Apache-2.0 | **32–64 GB fast multimodal & daily assistant** (Splash, zero remote code) |
| `mistral5-nano-oq3e` | `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp` | 49.98 GB (~43.4 GiB text) | Mistral 5 Ecosystem Open-Weight | **64 GB Mistral 5 Nano Preview** (95.2B/6.7B MoE, 1M native ctx, native oMLX `0.8.9`, reasoning `low`/`high`/`max`) |
| `mistral5-nano-iq3s` | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` (`IQ3_S`) | 39.97 GB | Mistral 5 Ecosystem Open-Weight | **64 GB Mistral 5 Nano Splash-M1 GGUF** (0.64 GiB 128K INT8 KV) |
| `mistral5-nano-iq3xxs` | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` (`IQ3_XXS`) | 37.01 GB | Mistral 5 Ecosystem Open-Weight | **64 GB Mistral 5 Nano long-context GGUF** |
| `ministral3-14b` | `mlx-community/Ministral-3-14B-Instruct-2512-4bit` | 8.46 GB | Apache-2.0 | **16–32 GB compact Mistral daily assistant** |
| `ministral3-8b` | `mlx-community/Ministral-3-8B-Instruct-2512-4bit` | 5.63 GB | Apache-2.0 | **16–24 GB lightweight Mistral daily assistant** |
| `qwen36-35b` | `mlx-community/Qwen3.6-35B-A3B-4bit-DWQ` | 20.7 GB | Apache-2.0 | **32 GB zero-offload everyday MoE** (no 12 GB PLE table; ~35–70 tok/s native) |
| `qwen38-27b` | `mlx-community/Qwen3.8-27B-4bit` | 16.1 GB | Apache-2.0 | 24–32 GB dense high-reasoning fallback |
| `qwen35-9b` | `mlx-community/Qwen3.5-9B-4bit` | 5.95 GB | Apache-2.0 | 16–24 GB fast everyday model |
| `qwen35-4b` | `mlx-community/Qwen3.5-4B-MLX-4bit` | 3.03 GB | Apache-2.0 | 16 GB ultra-light / smoke-test model |
| `devstral-small-2` | `mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit` | 15.1 GB | Apache-2.0 | *Optional coding model* (not a daily default) |
| `qwen3-coder-next` | `mlx-community/Qwen3-Coder-Next-4bit` | 44.8 GB | Apache-2.0 | *Optional 64 GB+ coding MoE* (not a daily default) |

---

## 3. Built-in Model Profiles (100% Expert Residency, 65K–131K Context)

Profiles are first-class in `local-llm` (`local-llm profile use <name>`, `profile save <name>`, `profile reset <name>`).

| Profile | Model | Engine | Context / Reserve | KV | Experts | Hot Cache + SSD | Guard | Thinking |
|---|---|---|---|---|---:|---|---|---|
| `qwen4-daily` | `qwen4-oq3h` | oMLX `0.8.9` | `65,536` / `8,192` | `affine8` | `100%` | 512 MB + SSD | `balanced` | `auto` |
| `qwen4-long-32g` | `qwen4-oq3h` | oMLX `0.8.9` | **`114,688`** / `8,192` | `affine8` | `100%` | 256 MB + SSD (`step 512`) | `safe` | `off` |
| `qwen4-128k-32g` | `qwen4-oq3h` | oMLX `0.8.9` | **`131,072`** / `8,192` | `affine8` | `100%` | **0 MB RAM + SSD** (`step 512`) | `safe` | `off` |
| `qwen4-128k-64g` | `qwen4-oq4h` | oMLX `0.8.9` | **`131,072`** / `8,192` | `affine8` | `100%` | 1024 MB + SSD | `balanced` | `auto` |
| `qwen4-fast` | `qwen4-gguf-iq3-v35` | Splash `1.9.3-m1` | `65,536` / `8,192` | `int8` | Engine | 512 MB + SSD + DFlash2 | `balanced` (22 GB) | `off` |
| `qwen36-safe` | `qwen36-35b` | oMLX `0.8.9` | `65,536` / `4,096` | `affine8` | `100%` | 512 MB + SSD | `safe` | `off` |
| `mistral5-nano-64g` | `mistral5-nano-oq3e` | oMLX `0.8.9` | `65,536` / `8,192` | native (`bf16`) | `100%` | 1024 MB + SSD | `balanced` | `auto` |
| `muse-daily` | `muse-glimmer-1.5-30b` | Splash `1.9.3-m1` | `65,536` / `8,192` | `int8` | Engine | 512 MB + SSD | `balanced` | `off` |

### Honest 32 GB M1 Max Performance Expectations
- **Native oMLX (`oQ3`-class + PLE SSD offload, verified Dec 6 M1 Max 32 GB report):** ~58–68 tok/s short decode, ~550 tok/s prompt prefill (~1 min cold for 32K, ~2 min cold for 64K), ~38–41 tok/s decode at ~96K context, ~3–17 s warm cached follow-ups.
- **Splash-M1 + DFlash2 (`1.8.2-m1.1`):** Published M1 Max 64 GB greedy short-code benchmarks reach ~132–137 tok/s (and M2 Max 32 GB reports ~75–96 tok/s median). Actual 32 GB M1 Max throughput depends on memory pressure, draft acceptance, and `--prefill-mode bounded` (2 s GPU command-buffer bound preventing macOS GPU watchdog timeouts). We will measure exact numbers on real hardware during Milestone 5.

---

## 4. Post-Setup Expansion Options

Once `local-llm` is installed and verified on a 32 GB M1 Max, you can expand in four clear directions using `local-llm profile` and `local-llm config`:

1. **Larger Context Windows (80K → 128K+):**
   - Switch to `qwen4-oq3h` or `qwen4-3bit` (saving ~4–7 GB resident RAM), keep `affine8` KV (or `nvfp4` under Splash for ~1.7× KV capacity), lower RAM prefix cache to `512–1024 MB`, and step up via `local-llm config set --context 81920` → `98304` → `131072`, validating with `local-llm doctor --smoke` and watching swapout delta.
2. **Higher Speed via Splash + DFlash2:**
   - Run `local-llm profile use qwen4-fast` to enable Splash (`splash-m1` on M1/M2, official `splash` on M3+) with the 790 MB `incoai/Qwen4-35B-A3B-DFlash2` draft model.
3. **Better Agentic / Hermes Fit:**
   - Start with `--thinking off` (or `--thinking auto` + client `reasoning_effort: low`) to avoid thinking-token exhaustion and loops.
   - Keep the system prompt and tool list stable across turns so oMLX's RAM/SSD prefix cache reuses ~95%+ of prompt tokens (turning 2-minute cold prefills into ~5-second follow-ups).
   - If using long multi-turn reasoning under Splash, test Unsloth `UD-IQ4_XS` / `UD-Q4_K_M` GGUF vs MLX 4-bit (Splash maintainers measured 0 vs 7 verbatim thinking loops on GGUF vs standard MLX 4-bit).
4. **Automatic Scaling on Newer / Larger Macs:**
   - **M3 / M4 / M5+:** `local-llm` detects `MTLDevice.supportsFamily(Apple9+)` and automatically provisions official `incoai/splash 1.9.0+` instead of `splash-m1`.
   - **48 GB Macs:** Keeps Qwen 4 4-bit (`qwen4-4bit` / `qwen4-oq4h`) at high/full residency with 96K–128K context comfortably.
   - **64–128 GB Macs:** Unlocks `qwen4-6bit` / `qwen4-8bit` or `qwen3-coder-next` (44.8 GB) with 128K–256K context and higher concurrency.
   - **16–24 GB Macs:** Automatically defaults `local-llm init` to `qwen35-9b` or `qwen38-27b` (keeping Qwen 4 clearly marked as tight/experimental).
