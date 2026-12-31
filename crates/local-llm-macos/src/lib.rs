//! macOS Apple Silicon hardware probing, VM memory telemetry, IOKit sleep
//! assertions, `launchd` LaunchAgent management, and bundle verification.

pub mod error;
pub mod hardware;
pub mod launchd;
pub mod memory;
pub mod power;
pub mod verify;

pub use error::MacOsError;
pub use hardware::{
    ChipTier, HardwareInfo, OsVersion, classify_chip_tier, parse_os_version, probe_hardware,
};
pub use launchd::{
    LaunchAgentConfig, bootout, bootstrap, install_plist, is_loaded, kickstart, render_plist,
    uninstall_plist, user_gui_domain,
};
pub use memory::{
    MemoryPressure, MemoryPressureMonitor, MemorySnapshot, SwapoutDeltaTracker, snapshot_memory,
};
pub use power::SleepAssertion;
pub use verify::{
    CodeSignInfo, extract_dmg_bundle, parse_codesign_output, verify_app_bundle_signature,
};
