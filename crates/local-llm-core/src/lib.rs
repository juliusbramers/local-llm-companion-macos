pub mod atomic;
pub mod catalog;
pub mod config;
pub mod error;
pub mod paths;
pub mod profiles;
pub mod protocol;
pub mod safetensors;
pub mod state;

pub use atomic::{
    DIR_MODE_PRIVATE, FILE_MODE_PRIVATE, ensure_private_dir, read_json, read_toml, write_atomic,
    write_json_atomic, write_toml_atomic,
};
pub use catalog::{
    CatalogEntry, DFLASH2_QWEN4_DRAFT, ModelFormat, OMLX_V0_8_9, PinnedRuntime,
    SPLASH_M1_V1_9_3_M1, SPLASH_OFFICIAL_V1_9_3, compatible_for_ram, curated_catalog,
    find_catalog_entry, recommend_for_ram,
};
pub use config::{
    Config, DEFAULT_ENGINE_PORT, DEFAULT_GATEWAY_PORT, DEFAULT_TAILSCALE_HTTPS_PORT, EngineKind,
    KvScheme, MAX_CONTEXT_LENGTH, MIN_CONTEXT_LENGTH, MemoryGuard, ModelSettings, PleOffloadMode,
    SleepAssertionMode, ThinkingMode, TransportMode,
};
pub use error::{CoreError, CoreResult};
pub use paths::{AppPaths, LAUNCH_AGENT_LABEL, LAUNCH_AGENT_PLIST_NAME};
pub use profiles::{ModelProfile, ProfileStore, builtin_profiles};
pub use protocol::{ControlRequest, ControlResponse, ServiceStatusSnapshot};
pub use safetensors::{GgufInspection, PleInspection, inspect_gguf_header, inspect_model_dir};
pub use state::{
    AuthStore, InstalledModel, ModelFamily, ModelsRegistry, ReasoningCapability, RuntimeState,
    UpdateJournal, classify_model_family, generate_api_key, hash_token,
};
