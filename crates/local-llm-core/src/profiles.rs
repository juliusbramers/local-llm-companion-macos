use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::atomic::{read_json, write_json_atomic};
use crate::catalog::DFLASH2_QWEN4_DRAFT;
use crate::config::{
    EngineKind, KvScheme, MemoryGuard, ModelSettings, PleOffloadMode, ThinkingMode,
};
use crate::error::{CoreError, CoreResult};

/// A named, reusable model tuning profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelProfile {
    pub name: String,
    pub description: String,
    pub builtin: bool,
    pub model_alias: Option<String>,
    pub settings: ModelSettings,
}

/// Returns the tested built-in profiles from `docs/MODELS.md`.
pub fn builtin_profiles() -> Vec<ModelProfile> {
    vec![
        ModelProfile {
            name: "qwen4-daily".to_string(),
            description: "Default 32 GB M1/M2 Max daily personal-assistant profile (Qwen 4 oQ3h, 65K ctx, 100% experts, SSD prefix cache)".to_string(),
            builtin: true,
            model_alias: Some("qwen4-oq3h".to_string()),
            settings: ModelSettings {
                engine: EngineKind::Omlx,
                context_length: 65_536,
                max_tokens: 8_192,
                kv_scheme: KvScheme::Affine8,
                memory_guard: MemoryGuard::Aggressive,
                memory_guard_gb: Some(23.5),
                ple_offload: PleOffloadMode::Auto,
                expert_residency_pct: Some(100),
                hot_cache_mb: 256,
                ssd_prefix_cache: true,
                prefill_step_size: None,
                thinking: ThinkingMode::Auto,
                temperature: 1.0,
                top_p: 0.95,
                top_k: Some(20),
                presence_penalty: Some(0.0),
                draft_model: None,
                trust_remote_code: true,
            },
        },
        ModelProfile {
            name: "qwen4-long-32g".to_string(),
            description: "Extended 114K context 32 GB M1/M2 Max profile (100% experts, PLE on SSD, prefill_step_size 512, thinking off)".to_string(),
            builtin: true,
            model_alias: Some("qwen4-oq3h".to_string()),
            settings: ModelSettings {
                engine: EngineKind::Omlx,
                context_length: 114_688,
                max_tokens: 8_192,
                kv_scheme: KvScheme::Affine8,
                memory_guard: MemoryGuard::Aggressive,
                memory_guard_gb: Some(24.0),
                ple_offload: PleOffloadMode::On,
                expert_residency_pct: Some(100),
                hot_cache_mb: 0,
                ssd_prefix_cache: true,
                prefill_step_size: Some(512),
                thinking: ThinkingMode::Off,
                temperature: 0.7,
                top_p: 0.8,
                top_k: Some(20),
                presence_penalty: None,
                draft_model: None,
                trust_remote_code: true,
            },
        },
        ModelProfile {
            name: "qwen4-128k-32g".to_string(),
            description: "Validated 131K upper-ceiling 32 GB profile (100% experts, 0 MB RAM hot cache + SSD prefix cache)".to_string(),
            builtin: true,
            model_alias: Some("qwen4-oq3h".to_string()),
            settings: ModelSettings {
                engine: EngineKind::Omlx,
                context_length: 131_072,
                max_tokens: 8_192,
                kv_scheme: KvScheme::Affine8,
                memory_guard: MemoryGuard::Aggressive,
                memory_guard_gb: Some(24.5),
                ple_offload: PleOffloadMode::On,
                expert_residency_pct: Some(100),
                hot_cache_mb: 0,
                ssd_prefix_cache: true,
                prefill_step_size: Some(512),
                thinking: ThinkingMode::Off,
                temperature: 0.7,
                top_p: 0.8,
                top_k: Some(20),
                presence_penalty: None,
                draft_model: None,
                trust_remote_code: true,
            },
        },
        ModelProfile {
            name: "qwen4-128k-64g".to_string(),
            description: "Standard 64 GB M1/M2 Max 131K daily profile (Qwen 4 oQ4h, 100% experts, 1024 MB hot cache + SSD cache)".to_string(),
            builtin: true,
            model_alias: Some("qwen4-oq4h".to_string()),
            settings: ModelSettings {
                engine: EngineKind::Omlx,
                context_length: 131_072,
                max_tokens: 8_192,
                kv_scheme: KvScheme::Affine8,
                memory_guard: MemoryGuard::Balanced,
                memory_guard_gb: None,
                ple_offload: PleOffloadMode::Auto,
                expert_residency_pct: Some(100),
                hot_cache_mb: 1_024,
                ssd_prefix_cache: true,
                prefill_step_size: None,
                thinking: ThinkingMode::Auto,
                temperature: 1.0,
                top_p: 0.95,
                top_k: Some(20),
                presence_penalty: Some(0.0),
                draft_model: None,
                trust_remote_code: true,
            },
        },
        ModelProfile {
            name: "qwen4-fast".to_string(),
            description: "High-speed Qwen 4 GGUF profile via Splash / splash-m1 with int8 KV, DFlash2 speculative decoding, and client-controlled reasoning".to_string(),
            builtin: true,
            model_alias: Some("qwen4-gguf-iq3-v35".to_string()),
            settings: ModelSettings {
                engine: EngineKind::Splash,
                context_length: 65_536,
                max_tokens: 8_192,
                kv_scheme: KvScheme::Int8,
                memory_guard: MemoryGuard::Balanced,
                memory_guard_gb: Some(22.0),
                ple_offload: PleOffloadMode::Auto,
                expert_residency_pct: None,
                hot_cache_mb: 512,
                ssd_prefix_cache: true,
                prefill_step_size: None,
                thinking: ThinkingMode::Auto,
                temperature: 0.7,
                top_p: 0.8,
                top_k: Some(20),
                presence_penalty: None,
                draft_model: Some(DFLASH2_QWEN4_DRAFT.to_string()),
                trust_remote_code: false,
            },
        },
        ModelProfile {
            name: "qwen36-safe".to_string(),
            description: "Zero-offload 32 GB fallback profile using Qwen3.6-35B-A3B-4bit-DWQ (zero PLE)".to_string(),
            builtin: true,
            model_alias: Some("qwen36-35b".to_string()),
            settings: ModelSettings {
                engine: EngineKind::Omlx,
                context_length: 65_536,
                max_tokens: 4_096,
                kv_scheme: KvScheme::Affine8,
                memory_guard: MemoryGuard::Safe,
                memory_guard_gb: None,
                ple_offload: PleOffloadMode::Off,
                expert_residency_pct: Some(100),
                hot_cache_mb: 512,
                ssd_prefix_cache: true,
                prefill_step_size: None,
                thinking: ThinkingMode::Off,
                temperature: 0.7,
                top_p: 0.8,
                top_k: Some(20),
                presence_penalty: None,
                draft_model: None,
                trust_remote_code: false,
            },
        },
        ModelProfile {
            name: "mistral5-nano-64g".to_string(),
            description: "64 GB daily assistant profile using Mistral 5 Nano Preview (95B/6.7B MoE) on native oMLX 0.8.9".to_string(),
            builtin: true,
            model_alias: Some("mistral5-nano-oq3e".to_string()),
            settings: ModelSettings {
                engine: EngineKind::Omlx,
                context_length: 65_536,
                max_tokens: 8_192,
                kv_scheme: KvScheme::Bf16,
                memory_guard: MemoryGuard::Balanced,
                memory_guard_gb: None,
                ple_offload: PleOffloadMode::Off,
                expert_residency_pct: Some(100),
                hot_cache_mb: 1_024,
                ssd_prefix_cache: true,
                prefill_step_size: None,
                thinking: ThinkingMode::Auto,
                temperature: 0.7,
                top_p: 0.95,
                top_k: None,
                presence_penalty: None,
                draft_model: None,
                trust_remote_code: false,
            },
        },
        ModelProfile {
            name: "muse-daily".to_string(),
            description: "Fast Apache-2.0 daily assistant profile using Muse Glimmer 1.5 30B GGUF on Splash".to_string(),
            builtin: true,
            model_alias: Some("muse-glimmer-1.5-30b".to_string()),
            settings: ModelSettings {
                engine: EngineKind::Splash,
                context_length: 65_536,
                max_tokens: 8_192,
                kv_scheme: KvScheme::Int8,
                memory_guard: MemoryGuard::Balanced,
                memory_guard_gb: None,
                ple_offload: PleOffloadMode::Off,
                expert_residency_pct: None,
                hot_cache_mb: 512,
                ssd_prefix_cache: true,
                prefill_step_size: None,
                thinking: ThinkingMode::Off,
                temperature: 0.7,
                top_p: 0.8,
                top_k: Some(20),
                presence_penalty: None,
                draft_model: None,
                trust_remote_code: false,
            },
        },
    ]
}

fn find_builtin(name: &str) -> Option<ModelProfile> {
    builtin_profiles().into_iter().find(|p| p.name == name)
}

/// Manages built-in profiles and user-defined profiles/overrides in `profiles.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileStore {
    #[serde(default = "default_schema_version")]
    pub version: u32,
    #[serde(default)]
    pub custom: BTreeMap<String, ModelProfile>,
}

const fn default_schema_version() -> u32 {
    1
}

impl Default for ProfileStore {
    fn default() -> Self {
        Self {
            version: default_schema_version(),
            custom: BTreeMap::new(),
        }
    }
}

impl ProfileStore {
    /// Loads `profiles.json`, returning an empty custom store if the file does not exist.
    pub fn load(path: &Path) -> CoreResult<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        read_json(path)
    }

    /// Atomically persists custom profiles and overrides to `profiles.json` (`0600`).
    pub fn save_to_disk(&self, path: &Path) -> CoreResult<()> {
        write_json_atomic(path, self)
    }

    /// Lists all profiles, merging built-ins with user overrides and custom profiles.
    pub fn list(&self) -> Vec<ModelProfile> {
        let mut merged = BTreeMap::new();
        for profile in builtin_profiles() {
            merged.insert(profile.name.clone(), profile);
        }
        for (name, profile) in &self.custom {
            merged.insert(name.clone(), profile.clone());
        }
        merged.into_values().collect()
    }

    /// Looks up a profile by name, preferring user overrides over built-in defaults.
    pub fn get(&self, name: &str) -> Option<ModelProfile> {
        if let Some(custom) = self.custom.get(name) {
            return Some(custom.clone());
        }
        find_builtin(name)
    }

    /// Validates and saves a custom profile (or user override of a built-in profile).
    pub fn save(&mut self, mut profile: ModelProfile) -> CoreResult<()> {
        validate_profile_name(&profile.name)?;
        profile.settings.validate()?;
        profile.builtin = false;
        self.custom.insert(profile.name.clone(), profile);
        Ok(())
    }

    /// Restores a built-in profile by removing any user override.
    pub fn reset(&mut self, name: &str) -> CoreResult<ModelProfile> {
        let builtin = find_builtin(name).ok_or_else(|| {
            CoreError::InvalidProfile(format!(
                "'{name}' is not a built-in profile and cannot be reset"
            ))
        })?;
        self.custom.remove(name);
        Ok(builtin)
    }

    /// Deletes a custom profile or a user override of a built-in profile.
    /// Refuses to delete a built-in profile that has no user override.
    pub fn delete(&mut self, name: &str) -> CoreResult<()> {
        if self.custom.remove(name).is_some() {
            return Ok(());
        }
        if find_builtin(name).is_some() {
            return Err(CoreError::InvalidProfile(format!(
                "cannot delete built-in profile '{name}' (use reset to restore defaults)"
            )));
        }
        Err(CoreError::InvalidProfile(format!(
            "profile '{name}' not found"
        )))
    }
}

fn validate_profile_name(name: &str) -> CoreResult<()> {
    if name.is_empty() || name.len() > 64 {
        return Err(CoreError::InvalidProfile(
            "profile name must be 1..=64 characters".to_string(),
        ));
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(CoreError::InvalidProfile(format!(
            "profile name '{name}' contains invalid characters (allowed: A-Z, a-z, 0-9, '-', '_', '.')"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn builtin_profiles_are_all_valid() {
        let profiles = builtin_profiles();
        assert_eq!(profiles.len(), 8);
        for p in &profiles {
            p.settings
                .validate()
                .unwrap_or_else(|e| panic!("builtin profile {} invalid: {e}", p.name));
            // Verify no built-in profile defaults to partial MoE expert offload.
            if let Some(pct) = p.settings.expert_residency_pct {
                assert_eq!(
                    pct, 100,
                    "builtin profile {} must keep 100% expert residency",
                    p.name
                );
            }
        }

        let fast = profiles
            .iter()
            .find(|p| p.name == "qwen4-fast")
            .expect("fast");
        assert_eq!(fast.settings.engine, EngineKind::Splash);
        assert_eq!(
            fast.settings.draft_model.as_deref(),
            Some(DFLASH2_QWEN4_DRAFT)
        );

        let long32 = profiles
            .iter()
            .find(|p| p.name == "qwen4-long-32g")
            .expect("qwen4-long-32g");
        assert_eq!(long32.settings.context_length, 114_688);
        assert_eq!(long32.settings.prefill_step_size, Some(512));

        let ctx128 = profiles
            .iter()
            .find(|p| p.name == "qwen4-128k-32g")
            .expect("qwen4-128k-32g");
        assert_eq!(ctx128.settings.context_length, 131_072);
        assert_eq!(ctx128.settings.hot_cache_mb, 0);
        assert!(ctx128.settings.ssd_prefix_cache);
    }

    #[test]
    fn profile_store_crud_override_and_reset() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("profiles.json");

        let mut store = ProfileStore::load(&path).expect("load empty");
        assert_eq!(store.list().len(), 8);

        // Cannot delete untouched built-in profile.
        assert!(store.delete("qwen4-daily").is_err());

        // Override built-in profile.
        let mut overridden = store.get("qwen4-daily").expect("qwen4-daily");
        overridden.settings.context_length = 81_920;
        store.save(overridden).expect("save override");
        assert_eq!(
            store
                .get("qwen4-daily")
                .expect("get")
                .settings
                .context_length,
            81_920
        );
        assert!(!store.get("qwen4-daily").expect("get").builtin);

        // Save custom profile.
        let custom = ModelProfile {
            name: "coding-max".to_string(),
            description: "Custom coding profile".to_string(),
            builtin: false,
            model_alias: Some("qwen4-4bit".to_string()),
            settings: ModelSettings {
                context_length: 131_072,
                max_tokens: 16_384,
                ..ModelSettings::default()
            },
        };
        store.save(custom).expect("save custom");
        assert_eq!(store.list().len(), 9);

        // Persist and reload.
        store.save_to_disk(&path).expect("save disk");
        let mut reloaded = ProfileStore::load(&path).expect("reload");
        assert_eq!(reloaded.list().len(), 9);
        assert_eq!(
            reloaded
                .get("coding-max")
                .expect("custom")
                .settings
                .context_length,
            131_072
        );

        // Reset built-in restores original context length.
        let restored = reloaded.reset("qwen4-daily").expect("reset");
        assert!(restored.builtin);
        assert_eq!(restored.settings.context_length, 65_536);

        // Cannot reset a non-builtin.
        assert!(reloaded.reset("coding-max").is_err());

        // Delete custom succeeds.
        reloaded.delete("coding-max").expect("delete custom");
        assert!(reloaded.get("coding-max").is_none());
    }
}
