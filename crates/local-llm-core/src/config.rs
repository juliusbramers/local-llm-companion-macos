use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::atomic::{read_toml, write_toml_atomic};
use crate::error::{CoreError, CoreResult};
use crate::state::ModelFamily;

pub const DEFAULT_GATEWAY_PORT: u16 = 8787;
pub const DEFAULT_ENGINE_PORT: u16 = 8788;
pub const DEFAULT_TAILSCALE_HTTPS_PORT: u16 = 443;
pub const MIN_CONTEXT_LENGTH: u32 = 4_096;
pub const MAX_CONTEXT_LENGTH: u32 = 1_048_576;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TransportMode {
    #[default]
    ServeHttps,
    TailnetHttp,
    LocalOnly,
}

impl TransportMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ServeHttps => "serve-https",
            Self::TailnetHttp => "tailnet-http",
            Self::LocalOnly => "local-only",
        }
    }
}

impl fmt::Display for TransportMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TransportMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "serve-https" | "serve_https" | "https" => Ok(Self::ServeHttps),
            "tailnet-http" | "tailnet_http" | "http" => Ok(Self::TailnetHttp),
            "local-only" | "local_only" | "local" => Ok(Self::LocalOnly),
            other => Err(CoreError::InvalidConfig(format!(
                "unknown transport mode '{other}' (expected: serve-https, tailnet-http, local-only)"
            ))),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EngineKind {
    #[default]
    Omlx,
    Splash,
}

impl EngineKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Omlx => "omlx",
            Self::Splash => "splash",
        }
    }
}

impl fmt::Display for EngineKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EngineKind {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "omlx" => Ok(Self::Omlx),
            "splash" => Ok(Self::Splash),
            other => Err(CoreError::InvalidConfig(format!(
                "unknown engine '{other}' (expected: omlx, splash)"
            ))),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MemoryGuard {
    Off,
    Safe,
    #[default]
    Balanced,
    Aggressive,
}

impl MemoryGuard {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Safe => "safe",
            Self::Balanced => "balanced",
            Self::Aggressive => "aggressive",
        }
    }
}

impl fmt::Display for MemoryGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MemoryGuard {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "safe" => Ok(Self::Safe),
            "balanced" => Ok(Self::Balanced),
            "aggressive" => Ok(Self::Aggressive),
            other => Err(CoreError::InvalidConfig(format!(
                "unknown memory guard '{other}' (expected: off, safe, balanced, aggressive)"
            ))),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum KvScheme {
    #[default]
    Affine8,
    Affine4,
    Turboquant,
    Int8,
    Nvfp4,
    Bf16,
}

impl KvScheme {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Affine8 => "affine8",
            Self::Affine4 => "affine4",
            Self::Turboquant => "turboquant",
            Self::Int8 => "int8",
            Self::Nvfp4 => "nvfp4",
            Self::Bf16 => "bf16",
        }
    }
}

impl fmt::Display for KvScheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for KvScheme {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "affine8" => Ok(Self::Affine8),
            "affine4" => Ok(Self::Affine4),
            "turboquant" => Ok(Self::Turboquant),
            "int8" => Ok(Self::Int8),
            "nvfp4" => Ok(Self::Nvfp4),
            "bf16" => Ok(Self::Bf16),
            other => Err(CoreError::InvalidConfig(format!(
                "unknown KV scheme '{other}' (expected: affine8, affine4, turboquant, int8, nvfp4, bf16)"
            ))),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThinkingMode {
    #[default]
    Off,
    Auto,
}

impl ThinkingMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
        }
    }
}

impl fmt::Display for ThinkingMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ThinkingMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "false" | "disabled" => Ok(Self::Off),
            "auto" | "on" | "true" | "enabled" => Ok(Self::Auto),
            other => Err(CoreError::InvalidConfig(format!(
                "unknown thinking mode '{other}' (expected: off, auto)"
            ))),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PleOffloadMode {
    #[default]
    Auto,
    On,
    Off,
}

impl PleOffloadMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

impl fmt::Display for PleOffloadMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PleOffloadMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" | "true" | "enabled" => Ok(Self::On),
            "off" | "false" | "disabled" => Ok(Self::Off),
            other => Err(CoreError::InvalidConfig(format!(
                "unknown PLE offload mode '{other}' (expected: auto, on, off)"
            ))),
        }
    }
}

/// Controls when `local-llm serve` holds a macOS `IOPMAssertion` (`PreventUserIdleSystemSleep`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SleepAssertionMode {
    #[default]
    Always,
    OnDemand,
}

impl SleepAssertionMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Always => "always",
            Self::OnDemand => "on-demand",
        }
    }
}

impl fmt::Display for SleepAssertionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SleepAssertionMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "always" | "daemon" => Ok(Self::Always),
            "on-demand" | "on_demand" | "request" => Ok(Self::OnDemand),
            other => Err(CoreError::InvalidConfig(format!(
                "unknown sleep assertion mode '{other}' (expected: always, on-demand)"
            ))),
        }
    }
}

/// Top-level user configuration persisted in `config.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub gateway_port: u16,
    pub engine_port: u16,
    pub transport: TransportMode,
    pub tailscale_https_port: u16,
    pub active_model: Option<String>,
    pub active_profile: Option<String>,
    pub max_concurrent_requests: usize,
    pub max_queued_requests: usize,
    pub prefill_timeout_secs: u64,
    pub stream_idle_timeout_secs: u64,
    pub queue_wait_timeout_secs: u64,
    pub prevent_sleep: bool,
    pub sleep_assertion_mode: SleepAssertionMode,
    pub model_settings: BTreeMap<String, ModelSettings>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            gateway_port: DEFAULT_GATEWAY_PORT,
            engine_port: DEFAULT_ENGINE_PORT,
            transport: TransportMode::ServeHttps,
            tailscale_https_port: DEFAULT_TAILSCALE_HTTPS_PORT,
            active_model: None,
            active_profile: None,
            max_concurrent_requests: 1,
            max_queued_requests: 1,
            prefill_timeout_secs: 1800,
            stream_idle_timeout_secs: 300,
            queue_wait_timeout_secs: 300,
            prevent_sleep: true,
            sleep_assertion_mode: SleepAssertionMode::Always,
            model_settings: BTreeMap::new(),
        }
    }
}

impl Config {
    /// Loads `config.toml`, returning `Config::default()` if the file does not exist.
    pub fn load_or_default(path: &Path) -> CoreResult<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let cfg: Self = read_toml(path)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates and atomically persists `config.toml` with mode `0600`.
    pub fn save(&self, path: &Path) -> CoreResult<()> {
        self.validate()?;
        write_toml_atomic(path, self)
    }

    /// Returns the settings for `model_id` if configured, or default settings.
    pub fn settings_for(&self, model_id: &str) -> ModelSettings {
        self.model_settings
            .get(model_id)
            .cloned()
            .unwrap_or_default()
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.gateway_port == 0 {
            return Err(CoreError::Validation(
                "gateway_port must be greater than 0".to_string(),
            ));
        }
        if self.engine_port == 0 {
            return Err(CoreError::Validation(
                "engine_port must be greater than 0".to_string(),
            ));
        }
        if self.gateway_port == self.engine_port {
            return Err(CoreError::Validation(format!(
                "gateway_port and engine_port must differ (both are {})",
                self.gateway_port
            )));
        }
        if self.tailscale_https_port == 0 {
            return Err(CoreError::Validation(
                "tailscale_https_port must be greater than 0".to_string(),
            ));
        }
        if self.max_concurrent_requests == 0 {
            return Err(CoreError::Validation(
                "max_concurrent_requests must be at least 1".to_string(),
            ));
        }
        if self.prefill_timeout_secs < 10 {
            return Err(CoreError::Validation(
                "prefill_timeout_secs must be at least 10 seconds".to_string(),
            ));
        }
        if self.stream_idle_timeout_secs < 5 {
            return Err(CoreError::Validation(
                "stream_idle_timeout_secs must be at least 5 seconds".to_string(),
            ));
        }
        if self.queue_wait_timeout_secs < 1 {
            return Err(CoreError::Validation(
                "queue_wait_timeout_secs must be at least 1 second".to_string(),
            ));
        }

        for (model_key, settings) in &self.model_settings {
            settings.validate().map_err(|err| {
                CoreError::Validation(format!("model '{model_key}' settings invalid: {err}"))
            })?;
        }

        Ok(())
    }
}

const fn default_ssd_prefix_cache() -> bool {
    true
}

/// Per-model runtime and sampling configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelSettings {
    pub engine: EngineKind,
    pub context_length: u32,
    pub max_tokens: u32,
    pub kv_scheme: KvScheme,
    pub memory_guard: MemoryGuard,
    pub memory_guard_gb: Option<f32>,
    pub ple_offload: PleOffloadMode,
    pub expert_residency_pct: Option<u8>,
    pub hot_cache_mb: u32,
    #[serde(default = "default_ssd_prefix_cache")]
    pub ssd_prefix_cache: bool,
    pub prefill_step_size: Option<u32>,
    pub thinking: ThinkingMode,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<u32>,
    pub presence_penalty: Option<f32>,
    pub draft_model: Option<String>,
    pub trust_remote_code: bool,
}

impl Default for ModelSettings {
    fn default() -> Self {
        Self {
            engine: EngineKind::Omlx,
            context_length: 65_536,
            max_tokens: 8_192,
            kv_scheme: KvScheme::Affine8,
            memory_guard: MemoryGuard::Balanced,
            memory_guard_gb: None,
            ple_offload: PleOffloadMode::Auto,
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
        }
    }
}

impl ModelSettings {
    pub fn validate(&self) -> CoreResult<()> {
        if !(MIN_CONTEXT_LENGTH..=MAX_CONTEXT_LENGTH).contains(&self.context_length) {
            return Err(CoreError::Validation(format!(
                "context_length {} out of range ({MIN_CONTEXT_LENGTH}..={MAX_CONTEXT_LENGTH})",
                self.context_length
            )));
        }
        if self.max_tokens == 0 || self.max_tokens >= self.context_length {
            return Err(CoreError::Validation(format!(
                "max_tokens ({}) must be >= 1 and strictly less than context_length ({})",
                self.max_tokens, self.context_length
            )));
        }
        if let Some(gb) = self.memory_guard_gb {
            if !gb.is_finite() || gb <= 0.0 || gb > 1024.0 {
                return Err(CoreError::Validation(format!(
                    "memory_guard_gb ({gb}) must be finite and within (0, 1024]"
                )));
            }
        }
        if let Some(pct) = self.expert_residency_pct {
            if !(1..=100).contains(&pct) {
                return Err(CoreError::Validation(format!(
                    "expert_residency_pct ({pct}) must be within 1..=100"
                )));
            }
        }
        if let Some(step) = self.prefill_step_size {
            if !(128..=8192).contains(&step) {
                return Err(CoreError::Validation(format!(
                    "prefill_step_size ({step}) must be within 128..=8192"
                )));
            }
        }
        if !self.temperature.is_finite() || !(0.0..=2.0).contains(&self.temperature) {
            return Err(CoreError::Validation(format!(
                "temperature ({}) must be within 0.0..=2.0",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(CoreError::Validation(format!(
                "top_p ({}) must be within (0.0, 1.0]",
                self.top_p
            )));
        }
        if let Some(k) = self.top_k {
            if k == 0 {
                return Err(CoreError::Validation("top_k must be >= 1".to_string()));
            }
        }
        if let Some(penalty) = self.presence_penalty {
            if !penalty.is_finite() || !(-2.0..=2.0).contains(&penalty) {
                return Err(CoreError::Validation(format!(
                    "presence_penalty ({penalty}) must be within -2.0..=2.0"
                )));
            }
        }

        Ok(())
    }

    /// Validates KV scheme and context compatibility against a specific model family
    /// and its native context length. Returns a list of non-fatal warnings.
    pub fn validate_for_model(
        &self,
        family: ModelFamily,
        native_context_length: Option<u32>,
    ) -> CoreResult<Vec<String>> {
        self.validate()?;

        if self.kv_scheme == KvScheme::Nvfp4 && family != ModelFamily::Qwen4 {
            return Err(CoreError::Validation(format!(
                "KV scheme 'nvfp4' is only supported on Qwen 4 models (got family '{}'); use 'int8' or 'affine8'",
                family.as_str()
            )));
        }

        if self.kv_scheme == KvScheme::Turboquant && family == ModelFamily::Qwen4 {
            return Err(CoreError::Validation(
                "KV scheme 'turboquant' is unsupported on Qwen 4 QSA attention in stock oMLX 0.8.9; use 'affine8' (default) or 'affine4'".to_string(),
            ));
        }

        let mut warnings = Vec::new();
        if let Some(native_ctx) = native_context_length
            && self.context_length > native_ctx
        {
            warnings.push(format!(
                "configured context_length ({}) exceeds model native context length ({native_ctx})",
                self.context_length
            ));
        }

        Ok(warnings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn default_config_and_settings_are_valid() {
        let cfg = Config::default();
        assert_eq!(cfg.gateway_port, 8787);
        assert_eq!(cfg.engine_port, 8788);
        assert_eq!(cfg.transport, TransportMode::ServeHttps);
        assert_eq!(cfg.tailscale_https_port, 443);
        assert_eq!(cfg.max_concurrent_requests, 1);
        assert_eq!(cfg.max_queued_requests, 1);
        assert_eq!(cfg.prefill_timeout_secs, 1800);
        assert_eq!(cfg.stream_idle_timeout_secs, 300);
        assert!(cfg.prevent_sleep);
        cfg.validate().expect("default config valid");

        let settings = ModelSettings::default();
        assert_eq!(settings.engine, EngineKind::Omlx);
        assert_eq!(settings.context_length, 65_536);
        assert_eq!(settings.max_tokens, 8_192);
        assert_eq!(settings.kv_scheme, KvScheme::Affine8);
        assert_eq!(settings.memory_guard, MemoryGuard::Balanced);
        assert_eq!(settings.ple_offload, PleOffloadMode::Auto);
        assert_eq!(settings.expert_residency_pct, Some(100));
        assert_eq!(settings.hot_cache_mb, 512);
        assert!(settings.ssd_prefix_cache);
        assert_eq!(settings.prefill_step_size, None);
        assert_eq!(settings.thinking, ThinkingMode::Off);
        settings.validate().expect("default settings valid");
    }

    #[test]
    fn settings_validation_rejects_invalid_values() {
        let s = ModelSettings {
            context_length: 2048,
            ..ModelSettings::default()
        };
        assert!(s.validate().is_err());

        let default_ctx = ModelSettings::default().context_length;
        let s = ModelSettings {
            max_tokens: default_ctx,
            ..ModelSettings::default()
        };
        assert!(s.validate().is_err());

        let s = ModelSettings {
            expert_residency_pct: Some(0),
            ..ModelSettings::default()
        };
        assert!(s.validate().is_err());

        let s = ModelSettings {
            expert_residency_pct: Some(101),
            ..ModelSettings::default()
        };
        assert!(s.validate().is_err());

        let s = ModelSettings {
            temperature: 2.5,
            ..ModelSettings::default()
        };
        assert!(s.validate().is_err());

        let s = ModelSettings {
            top_p: 0.0,
            ..ModelSettings::default()
        };
        assert!(s.validate().is_err());

        let s = ModelSettings {
            memory_guard_gb: Some(-1.0),
            ..ModelSettings::default()
        };
        assert!(s.validate().is_err());

        let s = ModelSettings {
            prefill_step_size: Some(64),
            ..ModelSettings::default()
        };
        assert!(s.validate().is_err());

        let s = ModelSettings {
            prefill_step_size: Some(16384),
            ..ModelSettings::default()
        };
        assert!(s.validate().is_err());

        let s = ModelSettings {
            prefill_step_size: Some(512),
            ..ModelSettings::default()
        };
        assert!(s.validate().is_ok());

        // Family-aware validation: nvfp4 rejected on non-Qwen4, turboquant rejected on Qwen4.
        let nvfp4 = ModelSettings {
            kv_scheme: KvScheme::Nvfp4,
            ..ModelSettings::default()
        };
        assert!(nvfp4.validate_for_model(ModelFamily::Qwen4, None).is_ok());
        assert!(
            nvfp4
                .validate_for_model(ModelFamily::Mistral5Nano, None)
                .is_err()
        );

        let tq = ModelSettings {
            kv_scheme: KvScheme::Turboquant,
            ..ModelSettings::default()
        };
        assert!(tq.validate_for_model(ModelFamily::Qwen4, None).is_err());
        assert!(tq.validate_for_model(ModelFamily::Qwen3, None).is_ok());

        let warnings = ModelSettings {
            context_length: 131_072,
            ..ModelSettings::default()
        }
        .validate_for_model(ModelFamily::MistralDense, Some(65_536))
        .expect("exceeding native ctx warns, does not error");
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn config_validation_rejects_port_collision() {
        let default_gw = Config::default().gateway_port;
        let cfg = Config {
            engine_port: default_gw,
            ..Config::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn config_toml_round_trip() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("config.toml");

        let mut cfg = Config {
            active_model: Some("qwen4-4bit".to_string()),
            active_profile: Some("qwen4-daily".to_string()),
            ..Config::default()
        };
        cfg.model_settings.insert(
            "qwen4-4bit".to_string(),
            ModelSettings {
                expert_residency_pct: Some(70),
                ..ModelSettings::default()
            },
        );

        cfg.save(&path).expect("save config");
        let loaded = Config::load_or_default(&path).expect("load config");
        assert_eq!(loaded, cfg);
    }
}
