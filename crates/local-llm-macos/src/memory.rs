use std::ffi::{CString, c_void};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::MacOsError;

/// macOS kernel VM memory pressure level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryPressure {
    Normal,
    Warning,
    Critical,
    Unavailable,
}

/// Tracks per-interval `swapouts` page deltas multiplied by the live host page size.
#[derive(Debug, Default, Clone)]
pub struct SwapoutDeltaTracker {
    last_swapouts: Option<u64>,
}

impl SwapoutDeltaTracker {
    pub const fn new() -> Self {
        Self {
            last_swapouts: None,
        }
    }

    /// Records a [`MemorySnapshot`] and returns the bytes swapped out since the previous sample.
    ///
    /// Returns `0` on the first sample or if the kernel counter resets.
    pub fn observe(&mut self, snapshot: &MemorySnapshot) -> u64 {
        let delta_pages = match self.last_swapouts {
            Some(prev) => snapshot.swapouts_total.saturating_sub(prev),
            None => 0,
        };
        self.last_swapouts = Some(snapshot.swapouts_total);
        delta_pages.saturating_mul(snapshot.page_size)
    }
}

/// Point-in-time snapshot of macOS Mach VM statistics, swap usage, and pressure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySnapshot {
    pub page_size: u64,
    pub free_bytes: u64,
    pub active_bytes: u64,
    pub inactive_bytes: u64,
    pub wired_bytes: u64,
    pub compressed_bytes: u64,
    pub swapouts_total: u64,
    pub swap_used_bytes: u64,
    pub swap_total_bytes: u64,
    pub pressure: MemoryPressure,
}

// Mach VM statistics FFI definitions (`<mach/mach_host.h>`, `<mach/vm_statistics.h>`).
const HOST_VM_INFO64: libc::c_int = 4;
const KERN_SUCCESS: libc::c_int = 0;

#[repr(C)]
#[derive(Default)]
struct VmStatistics64 {
    free_count: u32,
    active_count: u32,
    inactive_count: u32,
    wire_count: u32,
    zero_fill_count: u64,
    reactivations: u64,
    pageins: u64,
    pageouts: u64,
    faults: u64,
    cow_faults: u64,
    lookups: u64,
    hits: u64,
    purges: u64,
    purgeable_count: u32,
    speculative_count: u32,
    decompressions: u64,
    compressions: u64,
    swapins: u64,
    swapouts: u64,
    compressor_page_count: u32,
    throttled_count: u32,
    external_page_count: u32,
    internal_page_count: u32,
    total_uncompressed_pages_in_compressor: u64,
}

#[repr(C)]
#[derive(Default)]
struct XswUsage {
    xsu_total: u64,
    xsu_avail: u64,
    xsu_used: u64,
    xsu_pagesize: u32,
    xsu_encrypted: bool,
}

unsafe extern "C" {
    fn mach_host_self() -> u32;
    fn host_statistics64(
        host_priv: u32,
        flavor: libc::c_int,
        host_info64_out: *mut libc::c_int,
        host_info64_out_cnt: *mut u32,
    ) -> libc::c_int;
}

/// Captures a snapshot of macOS VM memory, swap usage, and kernel memory pressure.
pub fn snapshot_memory() -> Result<MemorySnapshot, MacOsError> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a standard POSIX query with no preconditions.
    let raw_page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if raw_page_size <= 0 {
        return Err(MacOsError::MemoryTelemetry(
            "failed to query system page size".to_string(),
        ));
    }
    let page_size = raw_page_size as u64;

    let mut vm_stat = VmStatistics64::default();
    let mut count = (std::mem::size_of::<VmStatistics64>() / std::mem::size_of::<u32>()) as u32;

    // SAFETY: `vm_stat` matches the macOS `vm_statistics64_data_t` layout and `count` is in
    // `natural_t` (u32) units as required by `host_statistics64`.
    let kr = unsafe {
        host_statistics64(
            mach_host_self(),
            HOST_VM_INFO64,
            (&mut vm_stat as *mut VmStatistics64).cast(),
            &mut count,
        )
    };
    if kr != KERN_SUCCESS {
        return Err(MacOsError::MemoryTelemetry(format!(
            "host_statistics64(HOST_VM_INFO64) returned kern_return_t {kr}"
        )));
    }

    let swap = query_swap_usage()?;
    let pressure = query_memory_pressure();

    Ok(MemorySnapshot {
        page_size,
        free_bytes: u64::from(vm_stat.free_count).saturating_mul(page_size),
        active_bytes: u64::from(vm_stat.active_count).saturating_mul(page_size),
        inactive_bytes: u64::from(vm_stat.inactive_count).saturating_mul(page_size),
        wired_bytes: u64::from(vm_stat.wire_count).saturating_mul(page_size),
        compressed_bytes: u64::from(vm_stat.compressor_page_count).saturating_mul(page_size),
        swapouts_total: vm_stat.swapouts,
        swap_used_bytes: swap.xsu_used,
        swap_total_bytes: swap.xsu_total,
        pressure,
    })
}

fn query_swap_usage() -> Result<XswUsage, MacOsError> {
    let c_name = CString::new("vm.swapusage")
        .map_err(|_| MacOsError::MemoryTelemetry("invalid sysctl name vm.swapusage".to_string()))?;
    let mut usage = XswUsage::default();
    let mut len: libc::size_t = std::mem::size_of::<XswUsage>();

    // SAFETY: `usage` matches `struct xsw_usage` and `len` is its exact byte size.
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            (&mut usage as *mut XswUsage).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(MacOsError::MemoryTelemetry(format!(
            "sysctlbyname(vm.swapusage) failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(usage)
}

fn query_memory_pressure() -> MemoryPressure {
    let Ok(c_name) = CString::new("kern.memorystatus_vm_pressure_level") else {
        return MemoryPressure::Unavailable;
    };
    let mut level: i32 = 0;
    let mut len: libc::size_t = std::mem::size_of::<i32>();

    // SAFETY: `level` is a valid `i32` buffer of size `len`.
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            (&mut level as *mut i32).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return MemoryPressure::Unavailable;
    }

    pressure_from_level(level)
}

fn pressure_from_level(level: i32) -> MemoryPressure {
    match level {
        4.. => MemoryPressure::Critical,
        2 | 3 => MemoryPressure::Warning,
        _ => MemoryPressure::Normal,
    }
}

// Grand Central Dispatch `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` FFI.
type DispatchObject = *mut c_void;
type DispatchQueue = *mut c_void;
type DispatchSource = *mut c_void;

const DISPATCH_MEMORYPRESSURE_NORMAL: usize = 0x01;
const DISPATCH_MEMORYPRESSURE_WARN: usize = 0x02;
const DISPATCH_MEMORYPRESSURE_CRITICAL: usize = 0x04;
const DISPATCH_MEMORYPRESSURE_ALL: usize = DISPATCH_MEMORYPRESSURE_NORMAL
    | DISPATCH_MEMORYPRESSURE_WARN
    | DISPATCH_MEMORYPRESSURE_CRITICAL;
const DISPATCH_QUEUE_PRIORITY_DEFAULT: isize = 0;

unsafe extern "C" {
    static _dispatch_source_type_memorypressure: c_void;
    fn dispatch_get_global_queue(identifier: isize, flags: usize) -> DispatchQueue;
    fn dispatch_source_create(
        source_type: *const c_void,
        handle: usize,
        mask: usize,
        queue: DispatchQueue,
    ) -> DispatchSource;
    fn dispatch_set_context(object: DispatchObject, context: *mut c_void);
    fn dispatch_source_set_event_handler_f(
        source: DispatchSource,
        handler: extern "C" fn(*mut c_void),
    );
    fn dispatch_source_set_cancel_handler_f(
        source: DispatchSource,
        handler: extern "C" fn(*mut c_void),
    );
    fn dispatch_source_get_data(source: DispatchSource) -> usize;
    fn dispatch_resume(object: DispatchObject);
    fn dispatch_source_cancel(source: DispatchSource);
    fn dispatch_release(object: DispatchObject);
}

struct PressureCallbackContext {
    source: DispatchSource,
    callback: Arc<dyn Fn(MemoryPressure) + Send + Sync>,
}

extern "C" fn memory_pressure_event_handler(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` is a valid pointer to `PressureCallbackContext` kept alive until cancel handler runs.
    let state = unsafe { &*(ctx as *const PressureCallbackContext) };
    // SAFETY: `state.source` is the active GCD dispatch source.
    let flags = unsafe { dispatch_source_get_data(state.source) };
    let pressure = if flags & DISPATCH_MEMORYPRESSURE_CRITICAL != 0 {
        MemoryPressure::Critical
    } else if flags & DISPATCH_MEMORYPRESSURE_WARN != 0 {
        MemoryPressure::Warning
    } else {
        MemoryPressure::Normal
    };
    (state.callback)(pressure);
}

extern "C" fn memory_pressure_cancel_handler(ctx: *mut c_void) {
    if !ctx.is_null() {
        // SAFETY: Reclaims the `Box<PressureCallbackContext>` allocated in `MemoryPressureMonitor::start`.
        unsafe {
            drop(Box::from_raw(ctx as *mut PressureCallbackContext));
        }
    }
}

/// RAII handle for a macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` subscription.
///
/// Cancels and releases the GCD dispatch source when dropped.
pub struct MemoryPressureMonitor {
    source: DispatchSource,
}

// SAFETY: `DispatchSource` is thread-safe for `dispatch_source_cancel` / `dispatch_release`.
unsafe impl Send for MemoryPressureMonitor {}
unsafe impl Sync for MemoryPressureMonitor {}

impl MemoryPressureMonitor {
    /// Subscribes to macOS kernel memory pressure notifications via GCD and invokes
    /// `on_pressure` whenever the kernel reports `Normal`, `Warning`, or `Critical`.
    pub fn start<F>(on_pressure: F) -> Result<Self, MacOsError>
    where
        F: Fn(MemoryPressure) + Send + Sync + 'static,
    {
        // SAFETY: Standard libdispatch calls; all pointers are checked for null.
        unsafe {
            let queue = dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0);
            if queue.is_null() {
                return Err(MacOsError::MemoryTelemetry(
                    "dispatch_get_global_queue returned null".to_string(),
                ));
            }
            let source = dispatch_source_create(
                &_dispatch_source_type_memorypressure as *const c_void,
                0,
                DISPATCH_MEMORYPRESSURE_ALL,
                queue,
            );
            if source.is_null() {
                return Err(MacOsError::MemoryTelemetry(
                    "dispatch_source_create(MEMORYPRESSURE) returned null".to_string(),
                ));
            }

            let ctx = Box::into_raw(Box::new(PressureCallbackContext {
                source,
                callback: Arc::new(on_pressure),
            }));
            dispatch_set_context(source, ctx.cast());
            dispatch_source_set_event_handler_f(source, memory_pressure_event_handler);
            dispatch_source_set_cancel_handler_f(source, memory_pressure_cancel_handler);
            dispatch_resume(source);

            Ok(Self { source })
        }
    }
}

impl Drop for MemoryPressureMonitor {
    fn drop(&mut self) {
        if !self.source.is_null() {
            // SAFETY: Cancels the GCD source (triggering cancel_handler to free ctx) and releases our ref.
            unsafe {
                dispatch_source_cancel(self.source);
                dispatch_release(self.source);
            }
            self.source = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_level_mapping() {
        assert_eq!(pressure_from_level(1), MemoryPressure::Normal);
        assert_eq!(pressure_from_level(2), MemoryPressure::Warning);
        assert_eq!(pressure_from_level(4), MemoryPressure::Critical);
    }

    #[test]
    fn swapout_delta_tracker_computes_bytes_and_handles_reset() {
        let mut tracker = SwapoutDeltaTracker::new();
        let make = |swapouts_total: u64| MemorySnapshot {
            page_size: 16_384,
            free_bytes: 0,
            active_bytes: 0,
            inactive_bytes: 0,
            wired_bytes: 0,
            compressed_bytes: 0,
            swapouts_total,
            swap_used_bytes: 0,
            swap_total_bytes: 0,
            pressure: MemoryPressure::Normal,
        };

        assert_eq!(tracker.observe(&make(100)), 0);
        assert_eq!(tracker.observe(&make(110)), 10 * 16_384);
        assert_eq!(tracker.observe(&make(110)), 0);
        // Counter decrease/reset saturates to 0.
        assert_eq!(tracker.observe(&make(50)), 0);
        assert_eq!(tracker.observe(&make(55)), 5 * 16_384);
    }

    #[test]
    fn snapshot_memory_succeeds_on_macos() {
        let snap = snapshot_memory().expect("snapshot_memory should succeed on macOS");
        assert!(snap.page_size >= 4096);
        assert!(snap.active_bytes + snap.wired_bytes + snap.free_bytes > 0);
        assert!(snap.swap_used_bytes <= snap.swap_total_bytes || snap.swap_total_bytes == 0);
    }
}
