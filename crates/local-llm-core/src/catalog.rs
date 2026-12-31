use serde::{Deserialize, Serialize};

use crate::config::EngineKind;

/// Pinned, SHA-256-verified inference runtime artifact manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PinnedRuntime {
    pub component: &'static str,
    pub variant: &'static str,
    pub version: &'static str,
    pub commit: Option<&'static str>,
    pub filename: &'static str,
    pub url: &'static str,
    pub size_bytes: u64,
    pub sha256: &'static str,
    pub codesign_identifier: Option<&'static str>,
    pub codesign_team_id: Option<&'static str>,
}

/// Pinned oMLX v0.8.9 notarized macOS 26/27 DMG.
pub const OMLX_V0_8_9: PinnedRuntime = PinnedRuntime {
    component: "omlx",
    variant: "official",
    version: "0.8.9",
    commit: Some("7053ba8ec993"),
    filename: "oMLX-0.8.9-macos26-27.dmg",
    url: "https://github.com/jundot/omlx/releases/download/v0.8.9/oMLX-0.8.9-macos26-27.dmg",
    size_bytes: 405_651_272,
    sha256: "a8d48a76ebf0253cea0bbca61ebe8d3c39af0c19877b63ffca7676080a6264f9",
    codesign_identifier: Some("app.omlx"),
    codesign_team_id: Some("PSK5Q5T46L"),
};

/// Pinned official `incoai/splash` v1.9.3 for Apple M3+ (Apple9+ GPU family).
pub const SPLASH_OFFICIAL_V1_9_3: PinnedRuntime = PinnedRuntime {
    component: "splash",
    variant: "official",
    version: "1.9.3",
    commit: Some("0f6074d4fb75"),
    filename: "splash-1.9.3-arm64-macos26.tar.gz",
    url: "https://github.com/incoai/splash/releases/download/v1.9.3/splash-1.9.3-arm64-macos26.tar.gz",
    size_bytes: 130_530_151,
    sha256: "d6af21edb269290b286c270b1e5f9e866561f49c56eb65f7e15e3ed6d1b19756",
    codesign_identifier: None,
    codesign_team_id: None,
};

/// Pinned `paperniuk/splash` v1.9.3-m1 for Apple M1/M2 (Apple7/8 GPU family).
pub const SPLASH_M1_V1_9_3_M1: PinnedRuntime = PinnedRuntime {
    component: "splash",
    variant: "m1",
    version: "1.9.3-m1",
    commit: Some("1e1763b1e40f"),
    filename: "splash-1.9.3-m1-arm64-macos26.tar.gz",
    url: "https://github.com/paperniuk/splash/releases/download/v1.9.3-m1/splash-1.9.3-m1-arm64-macos26.tar.gz",
    size_bytes: 143_975_664,
    sha256: "4d994c86bee07d3c5ab2481515ad6cadb92d50bb63c21f5c4e3400c6a68b54e4",
    codesign_identifier: None,
    codesign_team_id: None,
};

/// Official DFlash2 speculative draft model for Qwen 4 under Splash.
pub const DFLASH2_QWEN4_DRAFT: &str = "incoai/Qwen4-35B-A3B-DFlash2";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelFormat {
    MlxSafetensors,
    Gguf,
}

impl ModelFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MlxSafetensors => "mlx-safetensors",
            Self::Gguf => "gguf",
        }
    }
}

/// Curated trusted model entry from `docs/MODELS.md`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CatalogEntry {
    pub alias: &'static str,
    pub repo_id: &'static str,
    pub publisher: &'static str,
    pub format: ModelFormat,
    pub subdir: Option<&'static str>,
    pub min_ram_gb: u64,
    pub recommended_ram_gb: u64,
    pub disk_gb: f32,
    pub resident_gb: f32,
    pub requires_ple_offload: bool,
    pub trust_remote_code: bool,
    pub default_engine: EngineKind,
    pub dflash2_draft: Option<&'static str>,
    pub license: &'static str,
    pub use_case: &'static str,
    pub summary: &'static str,
}

const CURATED_CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        alias: "qwen4-oq3h",
        repo_id: "Jundot/Qwen4-35B-A3B-oQ3h-mtp",
        publisher: "Jundot",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 32,
        recommended_ram_gb: 32,
        disk_gb: 30.96,
        resident_gb: 18.2,
        requires_ple_offload: true,
        trust_remote_code: true,
        default_engine: EngineKind::Omlx,
        dflash2_draft: Some(DFLASH2_QWEN4_DRAFT),
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "32 GB M1/M2 Max daily personal-assistant leader (100% experts, 114K-131K ctx, opt-in trust_remote_code)",
    },
    CatalogEntry {
        alias: "qwen4-3bit",
        repo_id: "mlx-community/Qwen4-35B-A3B-3bit-text",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 24,
        recommended_ram_gb: 32,
        disk_gb: 24.3,
        resident_gb: 15.3,
        requires_ple_offload: true,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: Some(DFLASH2_QWEN4_DRAFT),
        license: "Apache-2.0",
        use_case: "long-context",
        summary: "Lightest zero-remote-code Qwen 4 MLX 3-bit (~15.3 GB resident); ideal for 32 GB extended context",
    },
    CatalogEntry {
        alias: "qwen4-4bit",
        repo_id: "mlx-community/Qwen4-35B-A3B-4bit-text",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 32,
        recommended_ram_gb: 48,
        disk_gb: 31.3,
        resident_gb: 19.4,
        requires_ple_offload: true,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: Some(DFLASH2_QWEN4_DRAFT),
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "Zero-remote-code Qwen 4 MLX 4-bit (native 48-64 GB daily, tight 32 GB w/ PLE offload)",
    },
    CatalogEntry {
        alias: "qwen4-oq4h",
        repo_id: "Jundot/Qwen4-35B-A3B-oQ4h-mtp",
        publisher: "Jundot",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 48,
        recommended_ram_gb: 64,
        disk_gb: 35.2,
        resident_gb: 22.4,
        requires_ple_offload: true,
        trust_remote_code: true,
        default_engine: EngineKind::Omlx,
        dflash2_draft: Some(DFLASH2_QWEN4_DRAFT),
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "64 GB daily personal-assistant leader (oQh v2 4-bit trellis, 131K ctx, opt-in trust_remote_code)",
    },
    CatalogEntry {
        alias: "qwen4-gguf-iq3-v35",
        repo_id: "unsloth/Qwen4-35B-A3B-GGUF",
        publisher: "unsloth",
        format: ModelFormat::Gguf,
        subdir: Some("UD-IQ3_XXS"),
        min_ram_gb: 32,
        recommended_ram_gb: 32,
        disk_gb: 28.8,
        resident_gb: 16.8,
        requires_ple_offload: true,
        trust_remote_code: false,
        default_engine: EngineKind::Splash,
        dflash2_draft: Some(DFLASH2_QWEN4_DRAFT),
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "32 GB Splash-M1 Dynamic v3.5 GGUF (UD-IQ3_XXS, zero remote code, DFlash2 ready)",
    },
    CatalogEntry {
        alias: "qwen4-gguf-q4xl-v35",
        repo_id: "unsloth/Qwen4-35B-A3B-GGUF",
        publisher: "unsloth",
        format: ModelFormat::Gguf,
        subdir: Some("UD-Q4_K_XL"),
        min_ram_gb: 48,
        recommended_ram_gb: 64,
        disk_gb: 36.6,
        resident_gb: 24.8,
        requires_ple_offload: true,
        trust_remote_code: false,
        default_engine: EngineKind::Splash,
        dflash2_draft: Some(DFLASH2_QWEN4_DRAFT),
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "64 GB Splash-M1 Dynamic v3.5 GGUF (UD-Q4_K_XL, zero remote code, DFlash2 ready)",
    },
    CatalogEntry {
        alias: "qwen4-gguf-q4",
        repo_id: "unsloth/Qwen4-35B-A3B-GGUF",
        publisher: "unsloth",
        format: ModelFormat::Gguf,
        subdir: Some("UD-Q4_K_M"),
        min_ram_gb: 32,
        recommended_ram_gb: 48,
        disk_gb: 35.2,
        resident_gb: 23.7,
        requires_ple_offload: true,
        trust_remote_code: false,
        default_engine: EngineKind::Splash,
        dflash2_draft: Some(DFLASH2_QWEN4_DRAFT),
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "Qwen 4 GGUF Q4_K_M with Splash + DFlash2 (tight on 32 GB, ideal 48 GB+)",
    },
    CatalogEntry {
        alias: "qwen4-gguf-iq4",
        repo_id: "unsloth/Qwen4-35B-A3B-GGUF",
        publisher: "unsloth",
        format: ModelFormat::Gguf,
        subdir: Some("UD-IQ4_XS"),
        min_ram_gb: 32,
        recommended_ram_gb: 32,
        disk_gb: 32.0,
        resident_gb: 20.5,
        requires_ple_offload: true,
        trust_remote_code: false,
        default_engine: EngineKind::Splash,
        dflash2_draft: Some(DFLASH2_QWEN4_DRAFT),
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "32 GB Splash-M1 GGUF candidate (smaller than Q4_K_M, zero remote code)",
    },
    CatalogEntry {
        alias: "qwen4-gguf-q3",
        repo_id: "unsloth/Qwen4-35B-A3B-GGUF",
        publisher: "unsloth",
        format: ModelFormat::Gguf,
        subdir: Some("UD-Q3_K_XL"),
        min_ram_gb: 32,
        recommended_ram_gb: 32,
        disk_gb: 30.9,
        resident_gb: 19.4,
        requires_ple_offload: true,
        trust_remote_code: false,
        default_engine: EngineKind::Splash,
        dflash2_draft: Some(DFLASH2_QWEN4_DRAFT),
        license: "Apache-2.0",
        use_case: "long-context",
        summary: "32 GB Splash-M1 long-context GGUF candidate",
    },
    CatalogEntry {
        alias: "muse-glimmer-1.5-30b",
        repo_id: "meta-models/Muse-Glimmer-1.5-30B-GGUF",
        publisher: "meta-models",
        format: ModelFormat::Gguf,
        subdir: None,
        min_ram_gb: 24,
        recommended_ram_gb: 32,
        disk_gb: 15.7,
        resident_gb: 15.7,
        requires_ple_offload: false,
        trust_remote_code: false,
        default_engine: EngineKind::Splash,
        dflash2_draft: None,
        license: "Apache-2.0",
        use_case: "multimodal",
        summary: "Fast Apache-2.0 daily assistant & multimodal 30B GGUF (15.7 GB Q4_K, zero remote code)",
    },
    CatalogEntry {
        alias: "mistral5-nano-oq3e",
        repo_id: "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 64,
        recommended_ram_gb: 64,
        disk_gb: 49.98,
        resident_gb: 43.4,
        requires_ple_offload: false,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: None,
        license: "Mistral 5 Ecosystem Open-Weight",
        use_case: "daily-agentic",
        summary: "64 GB Mistral 5 Nano Preview (95B/6.7B MoE, 1M native ctx, native oMLX 0.8.9, reasoning low/high/max)",
    },
    CatalogEntry {
        alias: "mistral5-nano-iq3s",
        repo_id: "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
        publisher: "ISTA-DASLab",
        format: ModelFormat::Gguf,
        subdir: Some("IQ3_S"),
        min_ram_gb: 64,
        recommended_ram_gb: 64,
        disk_gb: 39.97,
        resident_gb: 39.97,
        requires_ple_offload: false,
        trust_remote_code: false,
        default_engine: EngineKind::Splash,
        dflash2_draft: None,
        license: "Mistral 5 Ecosystem Open-Weight",
        use_case: "daily-agentic",
        summary: "64 GB Mistral 5 Nano Preview IQ3_S GGUF for Splash-M1 (0.64 GiB 128K INT8 KV)",
    },
    CatalogEntry {
        alias: "mistral5-nano-iq3xxs",
        repo_id: "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
        publisher: "ISTA-DASLab",
        format: ModelFormat::Gguf,
        subdir: Some("IQ3_XXS"),
        min_ram_gb: 64,
        recommended_ram_gb: 64,
        disk_gb: 37.01,
        resident_gb: 37.01,
        requires_ple_offload: false,
        trust_remote_code: false,
        default_engine: EngineKind::Splash,
        dflash2_draft: None,
        license: "Mistral 5 Ecosystem Open-Weight",
        use_case: "long-context",
        summary: "64 GB Mistral 5 Nano Preview IQ3_XXS GGUF for Splash-M1 with extra long-context headroom",
    },
    CatalogEntry {
        alias: "ministral3-14b",
        repo_id: "mlx-community/Ministral-3-14B-Instruct-2512-4bit",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 16,
        recommended_ram_gb: 24,
        disk_gb: 8.46,
        resident_gb: 8.46,
        requires_ple_offload: false,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: None,
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "Compact Apache-2.0 Mistral 14B daily assistant (16-32 GB Macs, fast tool calling)",
    },
    CatalogEntry {
        alias: "ministral3-8b",
        repo_id: "mlx-community/Ministral-3-8B-Instruct-2512-4bit",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 16,
        recommended_ram_gb: 16,
        disk_gb: 5.63,
        resident_gb: 5.63,
        requires_ple_offload: false,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: None,
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "Lightweight Apache-2.0 Mistral 8B daily assistant (16-24 GB Macs)",
    },
    CatalogEntry {
        alias: "qwen4-6bit",
        repo_id: "mlx-community/Qwen4-35B-A3B-6bit-text",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 64,
        recommended_ram_gb: 64,
        disk_gb: 45.1,
        resident_gb: 33.0,
        requires_ple_offload: true,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: Some(DFLASH2_QWEN4_DRAFT),
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "High-precision Qwen 4 MLX 6-bit for 64 GB+ Macs",
    },
    CatalogEntry {
        alias: "qwen4-8bit",
        repo_id: "mlx-community/Qwen4-35B-A3B-8bit",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 96,
        recommended_ram_gb: 128,
        disk_gb: 60.0,
        resident_gb: 48.0,
        requires_ple_offload: true,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: Some(DFLASH2_QWEN4_DRAFT),
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "Near-lossless Qwen 4 MLX 8-bit for 96-128 GB Macs",
    },
    CatalogEntry {
        alias: "qwen36-35b",
        repo_id: "mlx-community/Qwen3.6-35B-A3B-4bit-DWQ",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 32,
        recommended_ram_gb: 32,
        disk_gb: 20.7,
        resident_gb: 20.7,
        requires_ple_offload: false,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: None,
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "32 GB zero-offload everyday MoE (no 12 GB PLE table; ~35-70 tok/s native)",
    },
    CatalogEntry {
        alias: "qwen38-27b",
        repo_id: "mlx-community/Qwen3.8-27B-4bit",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 24,
        recommended_ram_gb: 32,
        disk_gb: 16.1,
        resident_gb: 16.1,
        requires_ple_offload: false,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: None,
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "24-32 GB dense high-reasoning fallback",
    },
    CatalogEntry {
        alias: "qwen35-9b",
        repo_id: "mlx-community/Qwen3.5-9B-4bit",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 16,
        recommended_ram_gb: 16,
        disk_gb: 5.95,
        resident_gb: 5.95,
        requires_ple_offload: false,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: None,
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "16-24 GB fast everyday model",
    },
    CatalogEntry {
        alias: "qwen35-4b",
        repo_id: "mlx-community/Qwen3.5-4B-MLX-4bit",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 8,
        recommended_ram_gb: 16,
        disk_gb: 3.03,
        resident_gb: 3.03,
        requires_ple_offload: false,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: None,
        license: "Apache-2.0",
        use_case: "daily-agentic",
        summary: "16 GB ultra-light / smoke-test model",
    },
    CatalogEntry {
        alias: "devstral-small-2",
        repo_id: "mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 24,
        recommended_ram_gb: 32,
        disk_gb: 15.1,
        resident_gb: 15.1,
        requires_ple_offload: false,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: None,
        license: "Apache-2.0",
        use_case: "coding-optional",
        summary: "Optional coding-focused Mistral 24B model (not recommended as daily personal-assistant default)",
    },
    CatalogEntry {
        alias: "qwen3-coder-next",
        repo_id: "mlx-community/Qwen3-Coder-Next-4bit",
        publisher: "mlx-community",
        format: ModelFormat::MlxSafetensors,
        subdir: None,
        min_ram_gb: 64,
        recommended_ram_gb: 64,
        disk_gb: 44.8,
        resident_gb: 44.8,
        requires_ple_offload: false,
        trust_remote_code: false,
        default_engine: EngineKind::Omlx,
        dflash2_draft: None,
        license: "Apache-2.0",
        use_case: "coding-optional",
        summary: "Optional 64 GB+ dedicated coding MoE (80B / 3B active; not a daily personal-assistant default)",
    },
];

/// Returns the full curated catalog of verified models.
pub fn curated_catalog() -> &'static [CatalogEntry] {
    CURATED_CATALOG
}

/// Finds a curated catalog entry by alias, Hugging Face repo ID, `repo_id:subdir`,
/// or Hugging Face URL.
pub fn find_catalog_entry(alias_or_repo: &str) -> Option<&'static CatalogEntry> {
    let normalized = normalize_model_query(alias_or_repo);

    // 1. Exact case-insensitive alias match.
    if let Some(entry) = CURATED_CATALOG
        .iter()
        .find(|e| e.alias.eq_ignore_ascii_case(&normalized))
    {
        return Some(entry);
    }

    // 2. Match `repo_id:subdir` or `repo_id/subdir` for GGUF multi-variant repos.
    if let Some(entry) = CURATED_CATALOG.iter().find(|e| {
        if let Some(sub) = e.subdir {
            let colon_form = format!("{}:{sub}", e.repo_id);
            let slash_form = format!("{}/{sub}", e.repo_id);
            normalized.eq_ignore_ascii_case(&colon_form)
                || normalized.eq_ignore_ascii_case(&slash_form)
        } else {
            false
        }
    }) {
        return Some(entry);
    }

    // 3. Exact case-insensitive repo_id match (returns the first matching entry).
    CURATED_CATALOG
        .iter()
        .find(|e| e.repo_id.eq_ignore_ascii_case(&normalized))
}

/// Recommends the primary curated model for the given total unified memory (in GiB).
pub fn recommend_for_ram(ram_gb: u64) -> &'static CatalogEntry {
    let target_alias = if ram_gb < 16 {
        "qwen35-4b"
    } else if ram_gb < 24 {
        "qwen35-9b"
    } else if ram_gb < 32 {
        "ministral3-14b"
    } else if ram_gb < 48 {
        "qwen4-oq3h"
    } else if ram_gb < 96 {
        "qwen4-oq4h"
    } else {
        "qwen4-8bit"
    };

    find_catalog_entry(target_alias).unwrap_or(&CURATED_CATALOG[0])
}

/// Returns all curated entries whose `min_ram_gb` fits within `ram_gb`.
pub fn compatible_for_ram(ram_gb: u64) -> Vec<&'static CatalogEntry> {
    CURATED_CATALOG
        .iter()
        .filter(|entry| entry.min_ram_gb <= ram_gb)
        .collect()
}

fn normalize_model_query(input: &str) -> String {
    let trimmed = input.trim().trim_end_matches('/');
    let stripped = trimmed
        .strip_prefix("https://huggingface.co/")
        .or_else(|| trimmed.strip_prefix("http://huggingface.co/"))
        .or_else(|| trimmed.strip_prefix("huggingface.co/"))
        .unwrap_or(trimmed);
    stripped.trim_end_matches('/').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_runtimes_match_verified_hashes() {
        assert_eq!(OMLX_V0_8_9.size_bytes, 405_651_272);
        assert_eq!(
            OMLX_V0_8_9.sha256,
            "a8d48a76ebf0253cea0bbca61ebe8d3c39af0c19877b63ffca7676080a6264f9"
        );
        assert_eq!(OMLX_V0_8_9.codesign_team_id, Some("PSK5Q5T46L"));
        assert_eq!(OMLX_V0_8_9.codesign_identifier, Some("app.omlx"));

        assert_eq!(SPLASH_OFFICIAL_V1_9_3.size_bytes, 130_530_151);
        assert_eq!(
            SPLASH_OFFICIAL_V1_9_3.sha256,
            "d6af21edb269290b286c270b1e5f9e866561f49c56eb65f7e15e3ed6d1b19756"
        );

        assert_eq!(SPLASH_M1_V1_9_3_M1.size_bytes, 143_975_664);
        assert_eq!(
            SPLASH_M1_V1_9_3_M1.sha256,
            "4d994c86bee07d3c5ab2481515ad6cadb92d50bb63c21f5c4e3400c6a68b54e4"
        );
    }

    #[test]
    fn catalog_lookup_supports_alias_repo_subdir_and_url() {
        assert_eq!(curated_catalog().len(), 23);

        let entry = find_catalog_entry("qwen4-4bit").expect("alias lookup");
        assert_eq!(entry.repo_id, "mlx-community/Qwen4-35B-A3B-4bit-text");
        assert!(entry.requires_ple_offload);
        assert!(!entry.trust_remote_code);

        let q3 = find_catalog_entry("qwen4-3bit").expect("qwen4-3bit");
        assert!((q3.resident_gb - 15.3).abs() < 0.01);

        let by_repo = find_catalog_entry("https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ3h-mtp/")
            .expect("url lookup");
        assert_eq!(by_repo.alias, "qwen4-oq3h");
        assert!(by_repo.trust_remote_code);

        let by_subdir = find_catalog_entry("unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS")
            .expect("gguf subdir lookup");
        assert_eq!(by_subdir.alias, "qwen4-gguf-iq3-v35");
        assert_eq!(by_subdir.format, ModelFormat::Gguf);
        assert_eq!(by_subdir.subdir, Some("UD-IQ3_XXS"));

        let mistral = find_catalog_entry("mistral5-nano-oq3e").expect("mistral5");
        assert_eq!(mistral.license, "Mistral 5 Ecosystem Open-Weight");
        assert_eq!(mistral.use_case, "daily-agentic");

        // Ensure broken Mistral Small 3.2 2506 template is never present.
        assert!(
            find_catalog_entry("mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit").is_none()
        );
    }

    #[test]
    fn ram_recommendations_match_tiers() {
        assert_eq!(recommend_for_ram(8).alias, "qwen35-4b");
        assert_eq!(recommend_for_ram(16).alias, "qwen35-9b");
        assert_eq!(recommend_for_ram(24).alias, "ministral3-14b");
        assert_eq!(recommend_for_ram(32).alias, "qwen4-oq3h");
        assert_eq!(recommend_for_ram(48).alias, "qwen4-oq4h");
        assert_eq!(recommend_for_ram(64).alias, "qwen4-oq4h");
        assert_eq!(recommend_for_ram(128).alias, "qwen4-8bit");
    }
}
