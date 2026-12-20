use std::ffi::CString;

use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily};
use serde::{Deserialize, Serialize};

use crate::error::MacOsError;

/// Broad Apple Silicon GPU generation used for runtime selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChipTier {
    /// Apple M1 and M2 families (Apple7 / Apple8 GPUs).
    M1M2,
    /// Apple M3, M4, M5+ families (Apple9+ GPUs with dynamic caching).
    M3Plus,
    /// Unrecognized or non-Apple-Silicon hardware.
    Unknown,
}

impl ChipTier {
    /// Returns `true` when this chip should use the official Splash release
    /// rather than the M1/M2 compatibility build (`splash-m1`).
    pub fn prefers_official_splash(&self) -> bool {
        matches!(self, Self::M3Plus)
    }
}

/// Parsed macOS product version and build identifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub build: String,
}

impl OsVersion {
    /// Returns `true` if this macOS version meets the minimum requirement for oMLX (macOS 26+).
    pub fn supports_omlx(&self) -> bool {
        self.major >= 26
    }

    /// Returns `true` if this macOS version meets the minimum requirement for Splash (macOS 26.4+).
    pub fn supports_splash(&self) -> bool {
        self.major > 26 || (self.major == 26 && self.minor >= 4)
    }
}

/// Hardware and Metal capabilities probed from the local macOS host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub chip_name: String,
    pub chip_tier: ChipTier,
    pub physical_memory_bytes: u64,
    pub os_version: OsVersion,
    pub gpu_name: String,
    pub has_unified_memory: bool,
    pub recommended_max_working_set_bytes: u64,
    pub max_buffer_length_bytes: u64,
    pub supports_apple9: bool,
    pub wired_limit_mb: Option<u64>,
}

/// Classifies the Apple Silicon chip tier from the CPU brand string and Metal
/// `MTLGPUFamily::Apple9` capability.
pub fn classify_chip_tier(brand: &str, supports_apple9: bool) -> ChipTier {
    if supports_apple9 {
        return ChipTier::M3Plus;
    }

    if let Some(generation) = parse_apple_m_generation(brand) {
        return if generation >= 3 {
            ChipTier::M3Plus
        } else if generation == 1 || generation == 2 {
            ChipTier::M1M2
        } else {
            ChipTier::Unknown
        };
    }

    ChipTier::Unknown
}

fn parse_apple_m_generation(brand: &str) -> Option<u32> {
    for token in brand.split_whitespace() {
        let trimmed = token.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        let Some(rest) = trimmed
            .strip_prefix('M')
            .or_else(|| trimmed.strip_prefix('m'))
        else {
            continue;
        };
        if !rest.is_empty()
            && rest.chars().all(|c| c.is_ascii_digit())
            && let Ok(generation) = rest.parse::<u32>()
        {
            return Some(generation);
        }
    }
    None
}

/// Parses a dotted macOS version string (e.g. `"26.4.1"` or `"26.4"`) and build string.
pub fn parse_os_version(ver: &str, build: &str) -> OsVersion {
    let mut parts = ver.trim().split('.');
    let major = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let patch = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);

    OsVersion {
        major,
        minor,
        patch,
        build: build.trim().to_string(),
    }
}

/// Probes the local macOS host via `sysctlbyname` and Metal (`MTLCreateSystemDefaultDevice`).
pub fn probe_hardware() -> Result<HardwareInfo, MacOsError> {
    let chip_name = sysctl_string("machdep.cpu.brand_string")?;
    let physical_memory_bytes = sysctl_u64("hw.memsize")?;
    let product_version = sysctl_string("kern.osproductversion")?;
    let build_version = sysctl_string("kern.osversion")?;
    let os_version = parse_os_version(&product_version, &build_version);
    let wired_limit_mb = sysctl_optional_int("iogpu.wired_limit_mb");

    let device = MTLCreateSystemDefaultDevice().ok_or_else(|| {
        MacOsError::MetalUnavailable("MTLCreateSystemDefaultDevice returned nil".to_string())
    })?;

    let gpu_name = device.name().to_string();
    let has_unified_memory = device.hasUnifiedMemory();
    let recommended_max_working_set_bytes = device.recommendedMaxWorkingSetSize();
    let max_buffer_length_bytes = device.maxBufferLength() as u64;
    let supports_apple9 = device.supportsFamily(MTLGPUFamily::Apple9);

    let chip_tier = classify_chip_tier(&chip_name, supports_apple9);

    Ok(HardwareInfo {
        chip_name,
        chip_tier,
        physical_memory_bytes,
        os_version,
        gpu_name,
        has_unified_memory,
        recommended_max_working_set_bytes,
        max_buffer_length_bytes,
        supports_apple9,
        wired_limit_mb,
    })
}

pub(crate) fn sysctl_string(name: &str) -> Result<String, MacOsError> {
    let c_name = CString::new(name).map_err(|_| MacOsError::Sysctl {
        name: name.to_string(),
        message: "sysctl name contains interior NUL byte".to_string(),
    })?;

    let mut len: libc::size_t = 0;
    // SAFETY: Passing null oldp queries the required buffer size for `c_name`.
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            std::ptr::null_mut(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(MacOsError::Sysctl {
            name: name.to_string(),
            message: std::io::Error::last_os_error().to_string(),
        });
    }
    if len == 0 {
        return Ok(String::new());
    }

    let mut buf = vec![0u8; len];
    // SAFETY: `buf` has capacity and length `len` as reported by the previous call.
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(MacOsError::Sysctl {
            name: name.to_string(),
            message: std::io::Error::last_os_error().to_string(),
        });
    }

    buf.truncate(len);
    while buf.last() == Some(&0) {
        buf.pop();
    }

    Ok(String::from_utf8_lossy(&buf).into_owned())
}

pub(crate) fn sysctl_u64(name: &str) -> Result<u64, MacOsError> {
    let c_name = CString::new(name).map_err(|_| MacOsError::Sysctl {
        name: name.to_string(),
        message: "sysctl name contains interior NUL byte".to_string(),
    })?;

    let mut value: u64 = 0;
    let mut len: libc::size_t = std::mem::size_of::<u64>();
    // SAFETY: `value` is a valid aligned `u64` buffer of size `len`.
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            (&mut value as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(MacOsError::Sysctl {
            name: name.to_string(),
            message: std::io::Error::last_os_error().to_string(),
        });
    }
    Ok(value)
}

fn sysctl_optional_int(name: &str) -> Option<u64> {
    let c_name = CString::new(name).ok()?;
    let mut buf = [0u8; 8];
    let mut len: libc::size_t = buf.len();
    // SAFETY: `buf` is an 8-byte stack buffer; `len` is initialized to its size.
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    match len {
        4 => Some(u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]) as u64),
        8 => Some(u64::from_ne_bytes(buf)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_chip_tier_prefers_apple9_signal() {
        assert_eq!(classify_chip_tier("Apple M3 Max", true), ChipTier::M3Plus);
        assert_eq!(classify_chip_tier("Apple M4 Pro", true), ChipTier::M3Plus);
        assert_eq!(classify_chip_tier("Unknown CPU", true), ChipTier::M3Plus);
        assert!(ChipTier::M3Plus.prefers_official_splash());
    }

    #[test]
    fn classify_chip_tier_from_brand_fallback() {
        assert_eq!(classify_chip_tier("Apple M1", false), ChipTier::M1M2);
        assert_eq!(classify_chip_tier("Apple M1 Ultra", false), ChipTier::M1M2);
        assert_eq!(classify_chip_tier("Apple M2 Max", false), ChipTier::M1M2);
        assert_eq!(classify_chip_tier("Apple M3", false), ChipTier::M3Plus);
        assert_eq!(classify_chip_tier("Apple M4 Max", false), ChipTier::M3Plus);
        assert_eq!(
            classify_chip_tier("Apple M5 Ultra", false),
            ChipTier::M3Plus
        );
        assert_eq!(
            classify_chip_tier("Intel(R) Core(TM) i9", false),
            ChipTier::Unknown
        );
        assert!(!ChipTier::M1M2.prefers_official_splash());
        assert!(!ChipTier::Unknown.prefers_official_splash());
    }

    #[test]
    fn parse_os_version_and_support_checks() {
        let v26_3 = parse_os_version("26.3.9", "25D100");
        assert_eq!(v26_3.major, 26);
        assert_eq!(v26_3.minor, 3);
        assert_eq!(v26_3.patch, 9);
        assert_eq!(v26_3.build, "25D100");
        assert!(v26_3.supports_omlx());
        assert!(!v26_3.supports_splash());

        let v26_4 = parse_os_version("26.4", "25E200");
        assert_eq!(v26_4.patch, 0);
        assert!(v26_4.supports_omlx());
        assert!(v26_4.supports_splash());

        let v27_0 = parse_os_version("27.0.0", "26A100");
        assert!(v27_0.supports_omlx());
        assert!(v27_0.supports_splash());

        let v15_4 = parse_os_version("15.4.1", "24E263");
        assert!(!v15_4.supports_omlx());
        assert!(!v15_4.supports_splash());
    }
}
