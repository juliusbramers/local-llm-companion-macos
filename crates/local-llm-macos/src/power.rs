use std::ffi::c_void;

use crate::error::MacOsError;

const K_IOPM_ASSERTION_LEVEL_ON: u32 = 255;
const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
const ASSERTION_TYPE_PREVENT_USER_IDLE_SYSTEM_SLEEP: &str = "PreventUserIdleSystemSleep";

type CFStringRef = *const c_void;
type CFAllocatorRef = *const c_void;
type IOReturn = i32;
type IOPMAssertionID = u32;
type IOPMAssertionLevel = u32;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithBytes(
        alloc: CFAllocatorRef,
        bytes: *const u8,
        num_bytes: isize,
        encoding: u32,
        is_external_representation: u8,
    ) -> CFStringRef;
    fn CFRelease(cf: *const c_void);
}

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOPMAssertionCreateWithName(
        assertion_type: CFStringRef,
        assertion_level: IOPMAssertionLevel,
        reason_for_activity: CFStringRef,
        assertion_id: *mut IOPMAssertionID,
    ) -> IOReturn;
    fn IOPMAssertionRelease(assertion_id: IOPMAssertionID) -> IOReturn;
}

struct CfString(CFStringRef);

impl CfString {
    fn new(value: &str) -> Result<Self, MacOsError> {
        let bytes = value.as_bytes();
        // SAFETY: `bytes` is valid UTF-8 for `bytes.len()` bytes; `null()` uses the default allocator.
        let ptr = unsafe {
            CFStringCreateWithBytes(
                std::ptr::null(),
                bytes.as_ptr(),
                bytes.len() as isize,
                K_CF_STRING_ENCODING_UTF8,
                0,
            )
        };
        if ptr.is_null() {
            return Err(MacOsError::PowerAssertion(
                "CFStringCreateWithBytes returned null".to_string(),
            ));
        }
        Ok(Self(ptr))
    }

    fn as_ptr(&self) -> CFStringRef {
        self.0
    }
}

impl Drop for CfString {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was created by `CFStringCreateWithBytes` and is owned by `Self`.
            unsafe {
                CFRelease(self.0);
            }
        }
    }
}

/// RAII guard holding an IOKit `PreventUserIdleSystemSleep` power assertion.
///
/// The assertion is automatically released when this guard is dropped.
#[derive(Debug)]
pub struct SleepAssertion {
    id: IOPMAssertionID,
}

impl SleepAssertion {
    /// Acquires an IOKit `PreventUserIdleSystemSleep` assertion with the given
    /// human-readable reason (shown in `pmset -g assertions`).
    pub fn acquire(reason: &str) -> Result<Self, MacOsError> {
        let assertion_type = CfString::new(ASSERTION_TYPE_PREVENT_USER_IDLE_SYSTEM_SLEEP)?;
        let reason_cf = CfString::new(reason)?;
        let mut id: IOPMAssertionID = 0;

        // SAFETY: Both `CFStringRef` arguments are valid for the duration of the call, and
        // `id` is a valid out-pointer.
        let rc = unsafe {
            IOPMAssertionCreateWithName(
                assertion_type.as_ptr(),
                K_IOPM_ASSERTION_LEVEL_ON,
                reason_cf.as_ptr(),
                &mut id,
            )
        };

        if rc != 0 {
            return Err(MacOsError::PowerAssertion(format!(
                "IOPMAssertionCreateWithName failed with IOReturn 0x{rc:08x}"
            )));
        }

        Ok(Self { id })
    }

    /// Returns the underlying IOKit assertion identifier.
    pub fn assertion_id(&self) -> u32 {
        self.id
    }
}

impl Drop for SleepAssertion {
    fn drop(&mut self) {
        // SAFETY: `self.id` was acquired via `IOPMAssertionCreateWithName` and is released once.
        unsafe {
            let _ = IOPMAssertionRelease(self.id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquire_and_drop_sleep_assertion() {
        match SleepAssertion::acquire("local-llm-macos unit test") {
            Ok(assertion) => {
                assert_ne!(assertion.assertion_id(), 0);
                drop(assertion);
            }
            // Seatbelt sandbox environments return kIOReturnNotPermitted (0xe00002c9)
            // when Mach IPC to com.apple.PowerManagement.control is restricted.
            Err(MacOsError::PowerAssertion(msg)) if msg.contains("0xe00002c9") => {}
            Err(err) => panic!("SleepAssertion::acquire failed unexpectedly: {err}"),
        }
    }
}
