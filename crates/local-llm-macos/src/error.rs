use thiserror::Error;

/// Errors returned by macOS-specific hardware, telemetry, power, launchd, and
/// verification helpers.
#[derive(Debug, Error)]
pub enum MacOsError {
    /// A `sysctlbyname` or `sysconf` query failed.
    #[error("sysctl query `{name}` failed: {message}")]
    Sysctl { name: String, message: String },

    /// No Metal GPU device could be acquired on this host.
    #[error("Metal GPU device unavailable: {0}")]
    MetalUnavailable(String),

    /// Failed to read Mach VM or swap memory telemetry.
    #[error("memory telemetry failed: {0}")]
    MemoryTelemetry(String),

    /// Failed to acquire or manage an IOKit power assertion.
    #[error("power assertion failed: {0}")]
    PowerAssertion(String),

    /// A launchd plist or `launchctl` operation failed.
    #[error("launchd operation failed: {0}")]
    Launchd(String),

    /// Code signature or disk image verification/extraction failed.
    #[error("verification failed: {0}")]
    Verification(String),

    /// Underlying filesystem or process I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
