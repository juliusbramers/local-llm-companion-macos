use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};

use flate2::read::GzDecoder;
use tar::Archive;

use local_llm_core::{
    AppPaths, PinnedRuntime, SPLASH_M1_V1_9_3_M1, SPLASH_OFFICIAL_V1_9_3, ensure_private_dir,
};
use local_llm_macos::ChipTier;

use crate::downloads::{DownloadProgress, DownloadProgressFn, download_file_resumable};
use crate::error::{ServiceError, ServiceResult};

/// Selects the appropriate pinned Splash runtime for the detected Apple Silicon chip tier.
pub fn select_splash_runtime(tier: ChipTier) -> (&'static str, &'static PinnedRuntime) {
    match tier {
        ChipTier::M3Plus => ("official", &SPLASH_OFFICIAL_V1_9_3),
        ChipTier::M1M2 | ChipTier::Unknown => ("m1", &SPLASH_M1_V1_9_3_M1),
    }
}

/// Returns the private wrapper binary filename for a Splash variant (`"official"` or `"m1"`).
pub fn splash_binary_name(variant: &str) -> &'static str {
    match variant {
        "m1" => "splash-m1",
        _ => "splash",
    }
}

/// Writes an executable (`0755`) wrapper script at `runtime_dir/bin/<binary_name>`
/// that invokes the extracted Splash bundled Python + `launcher.py` (or native binary).
pub fn write_splash_wrapper(runtime_dir: &Path, binary_name: &str) -> ServiceResult<PathBuf> {
    if binary_name.is_empty()
        || binary_name.contains('/')
        || binary_name.contains('\\')
        || binary_name.contains('\0')
    {
        return Err(ServiceError::Runtime(format!(
            "invalid splash wrapper binary name '{binary_name}'"
        )));
    }

    let bin_dir = runtime_dir.join("bin");
    ensure_private_dir(&bin_dir)?;
    let wrapper_path = bin_dir.join(binary_name);

    let search_roots = collect_search_roots(runtime_dir);
    let bounded_prefill = binary_name == "splash-m1";
    let script = if let Some((python_path, launcher_path)) = find_python_launcher(&search_roots) {
        let cmd = format!(
            "{} {}",
            shell_quote(&python_path),
            shell_quote(&launcher_path)
        );
        render_wrapper_script(&cmd, true, bounded_prefill)
    } else if let Some(native_bin) = find_native_binary(&search_roots, &wrapper_path) {
        let cmd = shell_quote(&native_bin);
        render_wrapper_script(&cmd, false, bounded_prefill)
    } else {
        return Err(ServiceError::Runtime(format!(
            "could not locate Splash Python launcher (`launcher.py`) or native binary under '{}'",
            runtime_dir.display()
        )));
    };

    fs::write(&wrapper_path, script)?;
    fs::set_permissions(&wrapper_path, fs::Permissions::from_mode(0o755))?;
    Ok(wrapper_path)
}

fn render_wrapper_script(exec_cmd: &str, is_python: bool, bounded_prefill: bool) -> String {
    let mut script = String::from("#!/bin/sh\nset -eu\n");
    if is_python {
        script.push_str("export PYTHONNOUSERSITE=1\n");
    }
    script.push_str("export HF_HUB_OFFLINE=1\n");
    script.push_str("export TRANSFORMERS_OFFLINE=1\n");
    script.push_str("export DO_NOT_TRACK=1\n");

    if bounded_prefill {
        script.push_str("export SPLASH_PREFILL_BOUND_MS=\"${SPLASH_PREFILL_BOUND_MS:-2000}\"\n");
        script.push_str(
            "export SPLASH_PREFILL_BOUND_SCOPE=\"${SPLASH_PREFILL_BOUND_SCOPE:-buffer}\"\n",
        );
        script.push_str(
            "has_prefill_mode=0\n\
             for arg in \"$@\"; do\n\
               case \"$arg\" in\n\
                 --prefill-mode|--prefill-mode=*) has_prefill_mode=1 ;;\n\
               esac\n\
             done\n\
             if [ \"${1:-}\" = \"serve\" ] && [ \"$has_prefill_mode\" -eq 0 ]; then\n",
        );
        script.push_str(&format!(
            "  exec {exec_cmd} \"$@\" --prefill-mode bounded --prefill-bound-ms 2000 --prefill-bound-scope buffer\n"
        ));
        script.push_str(&format!("else\n  exec {exec_cmd} \"$@\"\nfi\n"));
    } else {
        script.push_str(&format!("exec {exec_cmd} \"$@\"\n"));
    }

    script
}

fn collect_search_roots(runtime_dir: &Path) -> Vec<PathBuf> {
    let mut roots = vec![runtime_dir.to_path_buf()];
    if let Ok(entries) = fs::read_dir(runtime_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() && path.file_name().is_some_and(|n| n != "bin") {
                roots.push(path);
            }
        }
    }
    roots
}

fn find_python_launcher(roots: &[PathBuf]) -> Option<(PathBuf, PathBuf)> {
    let python_rel_candidates = [
        "python/bin/python3",
        "python/bin/python",
        "venv/bin/python3",
        "venv/bin/python",
        ".venv/bin/python3",
        "bin/python3",
    ];
    let launcher_rel_candidates = [
        "install/launcher.py",
        "launcher.py",
        "splash/launcher.py",
        "src/launcher.py",
    ];

    for root in roots {
        let launcher = launcher_rel_candidates
            .iter()
            .map(|rel| root.join(rel))
            .find(|p| p.is_file());
        let Some(launcher_path) = launcher else {
            continue;
        };

        let python = python_rel_candidates
            .iter()
            .map(|rel| root.join(rel))
            .find(|p| p.is_file());
        if let Some(python_path) = python {
            return Some((python_path, launcher_path));
        }
    }

    None
}

fn find_native_binary(roots: &[PathBuf], wrapper_path: &Path) -> Option<PathBuf> {
    let candidates = [
        "engine/splash",
        "splash",
        "splash-m1",
        "bin/splash",
        "bin/splash-m1",
    ];
    for root in roots {
        for rel in &candidates {
            let candidate = root.join(rel);
            if candidate == wrapper_path || !candidate.is_file() {
                continue;
            }
            if let Ok(meta) = fs::metadata(&candidate)
                && (meta.permissions().mode() & 0o111 != 0)
            {
                return Some(candidate);
            }
        }
    }
    None
}

fn shell_quote(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let escaped = raw.replace('\'', "'\"'\"'");
    format!("'{escaped}'")
}

/// Downloads, SHA-256 verifies, extracts, and wraps the chip-appropriate Splash runtime.
///
/// Returns `(variant, wrapper_path)` where `variant` is `"official"` or `"m1"`.
pub async fn provision_splash(
    paths: &AppPaths,
    tier: ChipTier,
    progress: Option<DownloadProgressFn>,
) -> ServiceResult<(String, PathBuf)> {
    let (variant, pinned) = select_splash_runtime(tier);
    let downloads_dir = paths.downloads_cache_dir();
    ensure_private_dir(&downloads_dir)?;

    let archive_path = downloads_dir.join(pinned.filename);
    let client = reqwest::Client::new();

    let progress_cb = progress.map(|cb| {
        let file_name = pinned.filename.to_string();
        move |downloaded_bytes: u64, total_bytes: u64| {
            cb(DownloadProgress {
                file: file_name.clone(),
                downloaded_bytes,
                total_bytes,
                file_index: 0,
                total_files: 1,
            });
        }
    });
    let cb_ref: Option<&(dyn Fn(u64, u64) + Send + Sync)> = progress_cb
        .as_ref()
        .map(|f| f as &(dyn Fn(u64, u64) + Send + Sync));

    download_file_resumable(
        &client,
        pinned.url,
        &archive_path,
        Some(pinned.size_bytes),
        Some(pinned.sha256),
        cb_ref,
    )
    .await?;

    let runtime_dir = paths.splash_runtime_dir(pinned.version);
    ensure_private_dir(&runtime_dir)?;
    extract_tar_gz_safe(&archive_path, &runtime_dir)?;

    let wrapper = write_splash_wrapper(&runtime_dir, splash_binary_name(variant))?;
    Ok((variant.to_string(), wrapper))
}

/// Safely extracts a `.tar.gz` archive into `dest_dir`, rejecting path traversal entries.
pub(crate) fn extract_tar_gz_safe(archive_path: &Path, dest_dir: &Path) -> ServiceResult<()> {
    let file = fs::File::open(archive_path)?;
    let gz = GzDecoder::new(file);
    let mut archive = Archive::new(gz);

    for entry_res in archive.entries()? {
        let mut entry = entry_res?;
        let rel_path = entry.path()?.into_owned();
        if rel_path.is_absolute()
            || rel_path.components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            })
        {
            return Err(ServiceError::Runtime(format!(
                "refusing to extract unsafe archive path '{}'",
                rel_path.display()
            )));
        }
        entry.unpack_in(dest_dir)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn select_splash_runtime_matches_chip_tier() {
        let (variant_m3, rt_m3) = select_splash_runtime(ChipTier::M3Plus);
        assert_eq!(variant_m3, "official");
        assert_eq!(rt_m3.version, SPLASH_OFFICIAL_V1_9_3.version);
        assert_eq!(splash_binary_name(variant_m3), "splash");

        let (variant_m1, rt_m1) = select_splash_runtime(ChipTier::M1M2);
        assert_eq!(variant_m1, "m1");
        assert_eq!(rt_m1.version, SPLASH_M1_V1_9_3_M1.version);
        assert_eq!(splash_binary_name(variant_m1), "splash-m1");

        let (variant_unk, rt_unk) = select_splash_runtime(ChipTier::Unknown);
        assert_eq!(variant_unk, "m1");
        assert_eq!(rt_unk.version, SPLASH_M1_V1_9_3_M1.version);
    }

    #[test]
    fn write_splash_wrapper_supports_python_launcher_and_native_binary() {
        // Case 1: Bundled Python + launcher.py inside a nested release folder (M1/M2 bounded prefill).
        let dir1 = tempdir().expect("tempdir");
        let extracted = dir1.path().join("splash-1.9.3-m1");
        fs::create_dir_all(extracted.join("python/bin")).expect("mkdir python");
        fs::write(extracted.join("python/bin/python3"), b"#!/bin/sh\n").expect("write py");
        fs::write(extracted.join("launcher.py"), b"print('hi')\n").expect("write launcher");

        let wrapper1 = write_splash_wrapper(dir1.path(), "splash-m1").expect("write wrapper");
        assert_eq!(wrapper1, dir1.path().join("bin/splash-m1"));
        let content1 = fs::read_to_string(&wrapper1).expect("read wrapper");
        assert!(content1.starts_with("#!/bin/sh\n"));
        assert!(content1.contains("PYTHONNOUSERSITE=1"));
        assert!(content1.contains("python/bin/python3"));
        assert!(content1.contains("launcher.py"));
        assert!(content1.contains(
            "--prefill-mode bounded --prefill-bound-ms 2000 --prefill-bound-scope buffer"
        ));
        let mode1 = fs::metadata(&wrapper1).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode1, 0o755);

        // Case 2: Native executable binary directly in extracted layout (official M3+ omits M1 bounded flag).
        let dir2 = tempdir().expect("tempdir");
        let native = dir2.path().join("splash");
        fs::write(&native, b"#!/bin/sh\necho native\n").expect("write native");
        fs::set_permissions(&native, fs::Permissions::from_mode(0o755)).expect("chmod");

        let wrapper2 = write_splash_wrapper(dir2.path(), "splash").expect("write native wrapper");
        let content2 = fs::read_to_string(&wrapper2).expect("read native wrapper");
        assert!(content2.contains("exec "));
        assert!(content2.contains(&native.to_string_lossy().into_owned()));
        assert!(!content2.contains("--prefill-bound-ms"));

        // Case 3: Empty directory returns clear error.
        let dir3 = tempdir().expect("tempdir");
        assert!(write_splash_wrapper(dir3.path(), "splash").is_err());
    }
}
