use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use chrono::{DateTime, Utc};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::atomic::{read_json, write_json_atomic};
use crate::catalog::ModelFormat;
use crate::error::{CoreError, CoreResult};

const fn default_schema_version() -> u32 {
    1
}

/// Structured model family used for family-aware gateway and validation rules.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelFamily {
    Qwen4,
    Qwen3,
    Mistral5Nano,
    MistralDense,
    MuseGlimmer,
    #[default]
    Generic,
}

impl ModelFamily {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4",
            Self::Qwen3 => "qwen3",
            Self::Mistral5Nano => "mistral5-nano",
            Self::MistralDense => "mistral-dense",
            Self::MuseGlimmer => "muse-glimmer",
            Self::Generic => "generic",
        }
    }
}

/// Reasoning-effort normalization schema supported by a model family.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReasoningCapability {
    #[default]
    None,
    /// `off` / `low` / `high` / `xhigh`
    Qwen4Enum,
    /// `low` / `high` / `max` (no native `none`/`off` mode)
    Mistral5NanoEnum,
    /// `none` / `high`
    MistralSmall4Enum,
    Generic,
}

/// Classifies a model into its structured [`ModelFamily`] and [`ReasoningCapability`]
/// from `config.json` / GGUF `architecture`, repo ID, alias, and PLE tensor presence.
pub fn classify_model_family(
    arch_or_model_type: Option<&str>,
    repo_id: &str,
    alias: &str,
    has_ple: bool,
) -> (ModelFamily, ReasoningCapability) {
    let arch = arch_or_model_type
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let repo_lower = repo_id.to_ascii_lowercase();
    let alias_lower = alias.to_ascii_lowercase();

    if has_ple
        || arch.starts_with("qwen4")
        || repo_lower.contains("qwen4")
        || alias_lower.starts_with("qwen4")
    {
        return (ModelFamily::Qwen4, ReasoningCapability::Qwen4Enum);
    }

    if arch.contains("nemochonk")
        || arch.contains("mistral5")
        || repo_lower.contains("nemochonk")
        || repo_lower.contains("mistral5")
        || alias_lower.starts_with("mistral5-nano")
    {
        return (
            ModelFamily::Mistral5Nano,
            ReasoningCapability::Mistral5NanoEnum,
        );
    }

    if arch.contains("muse")
        || arch.contains("glimmer")
        || repo_lower.contains("muse-glimmer")
        || alias_lower.starts_with("muse")
    {
        return (ModelFamily::MuseGlimmer, ReasoningCapability::Generic);
    }

    if arch.starts_with("qwen3") || repo_lower.contains("qwen3") || alias_lower.starts_with("qwen3")
    {
        return (ModelFamily::Qwen3, ReasoningCapability::Generic);
    }

    if arch.contains("mistral")
        || arch.contains("ministral")
        || repo_lower.contains("mistral")
        || repo_lower.contains("ministral")
        || repo_lower.contains("devstral")
        || alias_lower.starts_with("ministral")
        || alias_lower.starts_with("devstral")
    {
        let cap = if repo_lower.contains("mistral-small-4") {
            ReasoningCapability::MistralSmall4Enum
        } else {
            ReasoningCapability::None
        };
        return (ModelFamily::MistralDense, cap);
    }

    (ModelFamily::Generic, ReasoningCapability::None)
}

/// Metadata for a locally installed model recorded in `models.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledModel {
    pub id: String,
    pub canonical_key: String,
    pub repo_id: String,
    pub revision: String,
    pub subdir: Option<String>,
    pub format: ModelFormat,
    pub local_dir: PathBuf,
    pub total_bytes: u64,
    pub has_ple_tensors: bool,
    pub ple_bytes: u64,
    pub trust_remote_code: bool,
    #[serde(default)]
    pub family: ModelFamily,
    #[serde(default)]
    pub native_context_length: Option<u32>,
    #[serde(default)]
    pub reasoning_capability: ReasoningCapability,
    pub installed_at: DateTime<Utc>,
}

/// Installed model registry persisted in `models.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelsRegistry {
    #[serde(default = "default_schema_version")]
    pub version: u32,
    #[serde(default)]
    pub models: BTreeMap<String, InstalledModel>,
}

impl Default for ModelsRegistry {
    fn default() -> Self {
        Self {
            version: default_schema_version(),
            models: BTreeMap::new(),
        }
    }
}

impl ModelsRegistry {
    pub fn load(path: &Path) -> CoreResult<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        read_json(path)
    }

    pub fn save(&self, path: &Path) -> CoreResult<()> {
        write_json_atomic(path, self)
    }

    pub fn upsert(&mut self, model: InstalledModel) {
        self.models.insert(model.id.clone(), model);
    }

    pub fn get(&self, id_or_key: &str) -> Option<&InstalledModel> {
        self.models.get(id_or_key).or_else(|| {
            self.models
                .values()
                .find(|m| m.canonical_key == id_or_key || m.repo_id == id_or_key)
        })
    }

    pub fn remove(&mut self, id_or_key: &str) -> Option<InstalledModel> {
        if let Some(removed) = self.models.remove(id_or_key) {
            return Some(removed);
        }
        let key = self
            .models
            .iter()
            .find(|(_, m)| m.canonical_key == id_or_key || m.repo_id == id_or_key)
            .map(|(k, _)| k.clone());
        key.and_then(|k| self.models.remove(&k))
    }

    pub fn list(&self) -> Vec<&InstalledModel> {
        self.models.values().collect()
    }
}

/// In-flight transactional update journal entry stored inside `state.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateJournal {
    pub component: String,
    pub from_version: Option<String>,
    pub to_version: String,
    pub phase: String,
    pub started_at: DateTime<Utc>,
}

/// Active/previous runtime pointers and update journal persisted in `state.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeState {
    #[serde(default = "default_schema_version")]
    pub version: u32,
    pub active_omlx_version: Option<String>,
    pub previous_omlx_version: Option<String>,
    pub active_splash_version: Option<String>,
    pub previous_splash_version: Option<String>,
    /// `"official"` (M3+) or `"m1"` (M1/M2).
    pub splash_variant: Option<String>,
    #[serde(default)]
    pub previous_splash_variant: Option<String>,
    pub active_cli_version: Option<String>,
    pub update_journal: Option<UpdateJournal>,
}

impl Default for RuntimeState {
    fn default() -> Self {
        Self {
            version: default_schema_version(),
            active_omlx_version: None,
            previous_omlx_version: None,
            active_splash_version: None,
            previous_splash_version: None,
            splash_variant: None,
            previous_splash_variant: None,
            active_cli_version: None,
            update_journal: None,
        }
    }
}

impl RuntimeState {
    pub fn load(path: &Path) -> CoreResult<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        read_json(path)
    }

    pub fn save(&self, path: &Path) -> CoreResult<()> {
        write_json_atomic(path, self)
    }
}

/// Single active API key record persisted in `auth.json` (`0600`).
///
/// Only the SHA-256 digest is stored on disk; the raw secret is returned once
/// at creation time and never logged or persisted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthStore {
    pub key_id: String,
    pub sha256_hex: String,
    pub created_at: DateTime<Utc>,
}

impl AuthStore {
    pub fn load(path: &Path) -> CoreResult<Self> {
        let store: Self = read_json(path)?;
        store.decode_digest_hex()?;
        Ok(store)
    }

    pub fn save(&self, path: &Path) -> CoreResult<()> {
        self.decode_digest_hex()?;
        write_json_atomic(path, self)
    }

    /// Decodes `sha256_hex` into a fixed 32-byte digest for constant-time verification.
    pub fn decode_digest_hex(&self) -> CoreResult<[u8; 32]> {
        let bytes = hex::decode(&self.sha256_hex).map_err(|err| {
            CoreError::KeyStore(format!("invalid SHA-256 hex digest in auth store: {err}"))
        })?;
        let digest: [u8; 32] = bytes.try_into().map_err(|_| {
            CoreError::KeyStore("SHA-256 digest in auth store must be exactly 32 bytes".to_string())
        })?;
        Ok(digest)
    }
}

/// Generates a fresh single active API key (`sk-local-<8hex>-<32-byte-base64url>`)
/// and its corresponding `AuthStore` containing only the SHA-256 hex digest.
pub fn generate_api_key() -> (String, AuthStore) {
    let mut id_bytes = [0u8; 4];
    let mut secret_bytes = [0u8; 32];
    let mut rng = rand::rng();
    rng.fill_bytes(&mut id_bytes);
    rng.fill_bytes(&mut secret_bytes);

    let id_hex = hex::encode(id_bytes);
    let secret_b64 = URL_SAFE_NO_PAD.encode(secret_bytes);
    let raw_key = format!("sk-local-{id_hex}-{secret_b64}");

    let digest = hash_token(&raw_key);
    let store = AuthStore {
        key_id: format!("sk-local-{id_hex}"),
        sha256_hex: hex::encode(digest),
        created_at: Utc::now(),
    };

    (raw_key, store)
}

/// Computes the SHA-256 digest of a raw Bearer token.
pub fn hash_token(raw: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(raw.as_bytes());
    let output = hasher.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&output);
    digest
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn api_key_generation_and_digest_verification() {
        let (raw1, store1) = generate_api_key();
        let (raw2, store2) = generate_api_key();

        assert_ne!(raw1, raw2);
        assert_ne!(store1.sha256_hex, store2.sha256_hex);
        assert!(raw1.starts_with("sk-local-"));
        assert!(raw1.starts_with(&format!("{}-", store1.key_id)));
        // `sk-local-` (9) + 8 hex + `-` (1) + 43 base64url chars = 61 chars
        assert_eq!(raw1.len(), 61);
        assert_eq!(store1.key_id.len(), 17);
        assert_eq!(store1.sha256_hex.len(), 64);

        let decoded = store1.decode_digest_hex().expect("decode digest");
        assert_eq!(decoded, hash_token(&raw1));
        assert_ne!(decoded, hash_token(&raw2));

        let dir = tempdir().expect("tempdir");
        let auth_path = dir.path().join("auth.json");
        store1.save(&auth_path).expect("save auth");
        let loaded = AuthStore::load(&auth_path).expect("load auth");
        assert_eq!(loaded, store1);
    }

    #[test]
    fn auth_store_rejects_corrupted_digest() {
        let bad = AuthStore {
            key_id: "sk-local-deadbeef".to_string(),
            sha256_hex: "not-valid-hex".to_string(),
            created_at: Utc::now(),
        };
        assert!(bad.decode_digest_hex().is_err());

        let short = AuthStore {
            key_id: "sk-local-deadbeef".to_string(),
            sha256_hex: "deadbeef".to_string(),
            created_at: Utc::now(),
        };
        assert!(short.decode_digest_hex().is_err());
    }

    #[test]
    fn models_registry_and_runtime_state_round_trip() {
        let dir = tempdir().expect("tempdir");
        let models_path = dir.path().join("models.json");
        let state_path = dir.path().join("state.json");

        let mut reg = ModelsRegistry::load(&models_path).expect("load empty models");
        reg.upsert(InstalledModel {
            id: "qwen4-4bit".to_string(),
            canonical_key: "mlx-community__Qwen4-35B-A3B-4bit-text".to_string(),
            repo_id: "mlx-community/Qwen4-35B-A3B-4bit-text".to_string(),
            revision: "abcdef123456".to_string(),
            subdir: None,
            format: ModelFormat::MlxSafetensors,
            local_dir: dir.path().join("store/qwen4-4bit"),
            total_bytes: 31_300_000_000,
            has_ple_tensors: true,
            ple_bytes: 12_000_000_000,
            trust_remote_code: false,
            family: ModelFamily::Qwen4,
            native_context_length: Some(262_144),
            reasoning_capability: ReasoningCapability::Qwen4Enum,
            installed_at: Utc::now(),
        });
        reg.save(&models_path).expect("save models");

        let reloaded_reg = ModelsRegistry::load(&models_path).expect("reload models");
        assert_eq!(reloaded_reg.list().len(), 1);
        assert!(reloaded_reg.get("qwen4-4bit").is_some());
        assert!(
            reloaded_reg
                .get("mlx-community/Qwen4-35B-A3B-4bit-text")
                .is_some()
        );

        let state = RuntimeState {
            active_omlx_version: Some("0.8.7".to_string()),
            active_splash_version: Some("1.8.2-m1.1".to_string()),
            splash_variant: Some("m1".to_string()),
            update_journal: Some(UpdateJournal {
                component: "omlx".to_string(),
                from_version: Some("0.8.6".to_string()),
                to_version: "0.8.7".to_string(),
                phase: "staged".to_string(),
                started_at: Utc::now(),
            }),
            ..RuntimeState::default()
        };
        state.save(&state_path).expect("save state");
        let reloaded_state = RuntimeState::load(&state_path).expect("reload state");
        assert_eq!(reloaded_state, state);
    }
}
