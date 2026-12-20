use thiserror::Error;

pub type ServiceResult<T> = Result<T, ServiceError>;

#[derive(Debug, Error)]
pub enum ServiceError {
    #[error(transparent)]
    Core(#[from] local_llm_core::CoreError),

    #[error(transparent)]
    MacOs(#[from] local_llm_macos::MacOsError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("HTTP client error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("runtime error: {0}")]
    Runtime(String),

    #[error("download error: {0}")]
    Download(String),

    #[error("Tailscale error: {0}")]
    Tailscale(String),

    #[error("gateway error: {0}")]
    Gateway(String),

    #[error("control plane error: {0}")]
    Control(String),

    #[error("supervisor error: {0}")]
    Supervisor(String),

    #[error("update error: {0}")]
    Update(String),
}
