use thiserror::Error;

/// Unified error type for `local-llm-core`.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("TOML error: {0}")]
    Toml(String),

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("invalid profile: {0}")]
    InvalidProfile(String),

    #[error("invalid model reference: {0}")]
    InvalidModelRef(String),

    #[error("validation error: {0}")]
    Validation(String),

    #[error("key store error: {0}")]
    KeyStore(String),

    #[error("safetensors inspection error: {0}")]
    Safetensors(String),
}

impl From<toml::de::Error> for CoreError {
    fn from(err: toml::de::Error) -> Self {
        Self::Toml(err.to_string())
    }
}

impl From<toml::ser::Error> for CoreError {
    fn from(err: toml::ser::Error) -> Self {
        Self::Toml(err.to_string())
    }
}

pub type CoreResult<T> = Result<T, CoreError>;
