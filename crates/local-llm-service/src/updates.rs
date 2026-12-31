use std::fmt;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use chrono::Utc;
use serde::{Deserialize, Serialize};

use local_llm_core::{AppPaths, RuntimeState, UpdateJournal, ensure_private_dir};

use crate::downloads::download_file_resumable;
use crate::engines::splash::extract_tar_gz_safe;
use crate::error::{ServiceError, ServiceResult};

/// Returns `true` only if `tag` represents a stable release (not marked prerelease
/// and containing no `.dev`, `-dev`, `rc`, `alpha`, `beta`, `nightly`, or `canary` markers).
pub fn is_stable_release_tag(tag: &str, prerelease: bool) -> bool {
    if prerelease {
        return false;
    }
    let lower = tag.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    const UNSTABLE_MARKERS: &[&str] = &[".dev", "-dev", "rc", "alpha", "beta", "nightly", "canary"];
    !UNSTABLE_MARKERS.iter().any(|marker| lower.contains(marker))
}

/// Independently updatable component managed by `local-llm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum UpdateComponent {
    Cli,
    Omlx,
    Splash,
}

impl UpdateComponent {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cli => "cli",
            Self::Omlx => "omlx",
            Self::Splash => "splash",
        }
    }
}

impl fmt::Display for UpdateComponent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of checking whether a newer version of a component is available.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateCheckResult {
    pub component: UpdateComponent,
    pub current: Option<String>,
    pub latest: String,
    pub update_available: bool,
    pub download_url: String,
}

/// Transactional, journaled update and rollback manager for CLI and runtime components.
pub struct UpdateManager;

impl UpdateManager {
    /// Starts a new update journal entry in `state.json`.
    ///
    /// Fails if an unrecovered update journal is already present.
    pub fn begin_journal(
        paths: &AppPaths,
        component: UpdateComponent,
        from: Option<String>,
        to: &str,
    ) -> ServiceResult<UpdateJournal> {
        let state_path = paths.state_file();
        let mut state = RuntimeState::load(&state_path)?;
        if let Some(existing) = &state.update_journal {
            return Err(ServiceError::Update(format!(
                "an update journal for '{}' ({} -> {}, phase '{}') is already in progress; recover it first",
                existing.component,
                existing.from_version.as_deref().unwrap_or("<none>"),
                existing.to_version,
                existing.phase
            )));
        }

        let journal = UpdateJournal {
            component: component.as_str().to_string(),
            from_version: from,
            to_version: to.to_string(),
            phase: "started".to_string(),
            started_at: Utc::now(),
        };
        state.update_journal = Some(journal.clone());
        state.save(&state_path)?;
        Ok(journal)
    }

    /// Advances the active update journal to `phase` atomically in `state.json`.
    pub fn advance_journal(paths: &AppPaths, phase: &str) -> ServiceResult<UpdateJournal> {
        let state_path = paths.state_file();
        let mut state = RuntimeState::load(&state_path)?;
        let Some(journal) = state.update_journal.as_mut() else {
            return Err(ServiceError::Update(
                "cannot advance update journal: no active journal exists".to_string(),
            ));
        };
        journal.phase = phase.to_string();
        let updated = journal.clone();
        state.save(&state_path)?;
        Ok(updated)
    }

    /// Commits and clears the active update journal in `state.json`.
    pub fn commit_journal(paths: &AppPaths) -> ServiceResult<()> {
        let state_path = paths.state_file();
        let mut state = RuntimeState::load(&state_path)?;
        state.update_journal = None;
        state.save(&state_path)?;
        Ok(())
    }

    /// Recovers from an interrupted update journal on startup or before a new update.
    ///
    /// If the active pointer had already moved to `to_version`, restores it to `from_version`
    /// and clears `update_journal` atomically. Returns the recovered journal if one existed.
    pub fn recover_interrupted_journal(paths: &AppPaths) -> ServiceResult<Option<UpdateJournal>> {
        let state_path = paths.state_file();
        let mut state = RuntimeState::load(&state_path)?;
        let Some(journal) = state.update_journal.take() else {
            return Ok(None);
        };

        match journal.component.as_str() {
            "omlx" if state.active_omlx_version.as_deref() == Some(journal.to_version.as_str()) => {
                state.active_omlx_version = journal.from_version.clone();
            }
            "splash"
                if state.active_splash_version.as_deref() == Some(journal.to_version.as_str()) =>
            {
                state.active_splash_version = journal.from_version.clone();
            }
            "cli" if state.active_cli_version.as_deref() == Some(journal.to_version.as_str()) => {
                state.active_cli_version = journal.from_version.clone();
            }
            _ => {}
        }

        state.save(&state_path)?;
        Ok(Some(journal))
    }

    /// Rolls back `component` by swapping `active_*` and `previous_*` atomically in `state.json`
    /// after verifying that the previous runtime directory still exists on disk.
    ///
    /// Returns the newly active (rolled-back) version string.
    pub fn rollback_runtime(paths: &AppPaths, component: UpdateComponent) -> ServiceResult<String> {
        let state_path = paths.state_file();
        let mut state = RuntimeState::load(&state_path)?;

        match component {
            UpdateComponent::Omlx => {
                let prev = state.previous_omlx_version.clone().ok_or_else(|| {
                    ServiceError::Update(
                        "no previous oMLX runtime version recorded for rollback".to_string(),
                    )
                })?;
                let prev_dir = paths.omlx_runtime_dir(&prev);
                if !prev_dir.is_dir() {
                    return Err(ServiceError::Update(format!(
                        "cannot roll back oMLX to '{prev}': runtime directory '{}' is missing",
                        prev_dir.display()
                    )));
                }
                let current = state.active_omlx_version.replace(prev.clone());
                state.previous_omlx_version = current;
                state.save(&state_path)?;
                Ok(prev)
            }
            UpdateComponent::Splash => {
                let prev = state.previous_splash_version.clone().ok_or_else(|| {
                    ServiceError::Update(
                        "no previous Splash runtime version recorded for rollback".to_string(),
                    )
                })?;
                let prev_dir = paths.splash_runtime_dir(&prev);
                if !prev_dir.is_dir() {
                    return Err(ServiceError::Update(format!(
                        "cannot roll back Splash to '{prev}': runtime directory '{}' is missing",
                        prev_dir.display()
                    )));
                }
                let current = state.active_splash_version.replace(prev.clone());
                state.previous_splash_version = current;
                let prev_variant = state.previous_splash_variant.clone();
                if let Some(pv) = prev_variant {
                    let cur_variant = state.splash_variant.replace(pv);
                    state.previous_splash_variant = cur_variant;
                }
                state.save(&state_path)?;
                Ok(prev)
            }
            UpdateComponent::Cli => {
                let prev_bin = paths.releases_dir().join("previous").join("local-llm");
                if !prev_bin.is_file() {
                    return Err(ServiceError::Update(format!(
                        "no previous CLI binary found at '{}' for rollback",
                        prev_bin.display()
                    )));
                }
                Ok("previous".to_string())
            }
        }
    }

    /// Downloads a CLI release tarball, verifies its SHA-256 digest, extracts it into
    /// `releases/<ver>/local-llm`, runs a `--version` smoke check, and preserves a copy
    /// of `current_exe` in `releases/previous/local-llm` for rollback.
    pub async fn stage_and_verify_cli_binary(
        paths: &AppPaths,
        archive_url: &str,
        expected_sha256: &str,
        current_exe: &Path,
    ) -> ServiceResult<PathBuf> {
        let downloads_dir = paths.downloads_cache_dir();
        ensure_private_dir(&downloads_dir)?;

        let release_tag = infer_release_tag(archive_url, expected_sha256);
        let archive_path = downloads_dir.join(format!("local-llm-{release_tag}.tar.gz"));

        let client = reqwest::Client::new();
        download_file_resumable(
            &client,
            archive_url,
            &archive_path,
            None,
            Some(expected_sha256),
            None,
        )
        .await?;

        let release_dir = paths.releases_dir().join(&release_tag);
        if release_dir.exists() {
            fs::remove_dir_all(&release_dir)?;
        }
        ensure_private_dir(&release_dir)?;

        extract_tar_gz_safe(&archive_path, &release_dir)?;

        let extracted_bin = locate_extracted_cli_binary(&release_dir).ok_or_else(|| {
            ServiceError::Update(format!(
                "downloaded archive '{}' did not contain a `local-llm` binary",
                archive_url
            ))
        })?;

        let staged_bin = release_dir.join("local-llm");
        if extracted_bin != staged_bin {
            fs::copy(&extracted_bin, &staged_bin)?;
        }
        fs::set_permissions(&staged_bin, fs::Permissions::from_mode(0o755))?;

        // Smoke check the staged binary before returning it for activation.
        let smoke = Command::new(&staged_bin).arg("--version").output()?;
        if !smoke.status.success() {
            let stderr = String::from_utf8_lossy(&smoke.stderr).trim().to_string();
            return Err(ServiceError::Update(format!(
                "staged CLI binary '{}' failed `--version` smoke check: {stderr}",
                staged_bin.display()
            )));
        }

        // Preserve a copy of the currently running binary for rollback.
        if current_exe.is_file() {
            let prev_dir = paths.releases_dir().join("previous");
            ensure_private_dir(&prev_dir)?;
            let prev_copy = prev_dir.join("local-llm");
            fs::copy(current_exe, &prev_copy)?;
            fs::set_permissions(&prev_copy, fs::Permissions::from_mode(0o755))?;
        }

        Ok(staged_bin)
    }

    /// Queries GitHub Releases for `repo` (e.g. `"juliusbramers/local-llm-companion-macos"`)
    /// and returns the latest stable release `(version, html_url)`, strictly filtering out
    /// prereleases and `.dev`/`rc`/`alpha`/`beta`/`nightly`/`canary` tags.
    pub async fn fetch_latest_stable_github_release(
        repo: &str,
    ) -> ServiceResult<Option<(String, String)>> {
        #[derive(Deserialize)]
        struct GhRelease {
            tag_name: String,
            prerelease: bool,
            draft: bool,
            html_url: String,
        }

        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(5))
            .user_agent(concat!("local-llm/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| ServiceError::Update(format!("failed building HTTP client: {e}")))?;

        let url = format!("https://api.github.com/repos/{repo}/releases?per_page=10");
        let resp = client
            .get(&url)
            .header("Accept", "application/vnd.github+json")
            .send()
            .await
            .map_err(|e| ServiceError::Update(format!("GitHub release check failed: {e}")))?;

        if !resp.status().is_success() {
            return Err(ServiceError::Update(format!(
                "GitHub releases API returned HTTP {}",
                resp.status().as_u16()
            )));
        }

        let releases: Vec<GhRelease> = resp
            .json()
            .await
            .map_err(|e| ServiceError::Update(format!("invalid GitHub releases JSON: {e}")))?;

        for rel in releases {
            if rel.draft || !is_stable_release_tag(&rel.tag_name, rel.prerelease) {
                continue;
            }
            let version = rel.tag_name.trim_start_matches('v').to_string();
            return Ok(Some((version, rel.html_url)));
        }

        Ok(None)
    }
}

fn infer_release_tag(archive_url: &str, expected_sha256: &str) -> String {
    let filename = archive_url
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .split('?')
        .next()
        .unwrap_or_default();

    let stripped = filename
        .strip_prefix("local-llm-")
        .unwrap_or(filename)
        .trim_end_matches(".tar.gz")
        .trim_end_matches(".tgz");

    let candidate = stripped
        .split('-')
        .next()
        .unwrap_or_default()
        .trim_start_matches('v');

    if !candidate.is_empty()
        && candidate
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_')
    {
        return candidate.to_string();
    }

    let prefix_len = expected_sha256.len().min(12);
    expected_sha256[..prefix_len].to_string()
}

fn locate_extracted_cli_binary(release_dir: &Path) -> Option<PathBuf> {
    let direct = release_dir.join("local-llm");
    if direct.is_file() {
        return Some(direct);
    }

    if let Ok(entries) = fs::read_dir(release_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                let nested = path.join("local-llm");
                if nested.is_file() {
                    return Some(nested);
                }
                let nested_bin = path.join("bin/local-llm");
                if nested_bin.is_file() {
                    return Some(nested_bin);
                }
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::routing::get;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use sha2::{Digest, Sha256};
    use tempfile::tempdir;
    use tokio::net::TcpListener;

    fn test_paths(root: &Path) -> AppPaths {
        let paths = AppPaths::from_roots(
            root.join("app-support"),
            root.join("logs"),
            root.join("caches"),
            root.join("launch-agents"),
        );
        paths.ensure_dirs().expect("ensure_dirs");
        paths
    }

    #[test]
    fn stable_release_tag_filter_rejects_dev_and_prerelease_tags() {
        assert!(is_stable_release_tag("v0.8.9", false));
        assert!(is_stable_release_tag("0.8.9", false));
        assert!(is_stable_release_tag("v1.9.3", false));
        assert!(is_stable_release_tag("v1.9.3-m1", false));

        // GitHub sometimes publishes `.dev` tags with `prerelease: false`.
        assert!(!is_stable_release_tag("v0.8.10.dev1", false));
        assert!(!is_stable_release_tag("v0.8.10-dev.2", false));
        assert!(!is_stable_release_tag("v0.9.0-rc1", false));
        assert!(!is_stable_release_tag("v1.0.0-alpha.1", false));
        assert!(!is_stable_release_tag("v1.0.0-BETA2", false));
        assert!(!is_stable_release_tag("v1.0.0-nightly", false));
        assert!(!is_stable_release_tag("v1.0.0-canary", false));
        assert!(!is_stable_release_tag("v0.8.9", true));
        assert!(!is_stable_release_tag("", false));
    }

    #[test]
    fn journal_lifecycle_and_interrupted_recovery() {
        let root = tempdir().expect("tempdir");
        let paths = test_paths(root.path());

        let initial = RuntimeState {
            active_omlx_version: Some("0.8.6".to_string()),
            ..RuntimeState::default()
        };
        initial.save(&paths.state_file()).expect("save initial");

        let started = UpdateManager::begin_journal(
            &paths,
            UpdateComponent::Omlx,
            Some("0.8.6".to_string()),
            "0.8.7",
        )
        .expect("begin journal");
        assert_eq!(started.phase, "started");

        // Second concurrent journal should fail.
        assert!(
            UpdateManager::begin_journal(&paths, UpdateComponent::Omlx, None, "0.8.8").is_err()
        );

        let advanced = UpdateManager::advance_journal(&paths, "activating").expect("advance");
        assert_eq!(advanced.phase, "activating");

        // Simulate crash after pointer moved to 0.8.7 before commit.
        let mut crashed = RuntimeState::load(&paths.state_file()).expect("load crashed");
        crashed.active_omlx_version = Some("0.8.7".to_string());
        crashed.save(&paths.state_file()).expect("save crashed");

        let recovered = UpdateManager::recover_interrupted_journal(&paths)
            .expect("recover")
            .expect("had journal");
        assert_eq!(recovered.to_version, "0.8.7");
        assert_eq!(recovered.phase, "activating");

        let after = RuntimeState::load(&paths.state_file()).expect("load after");
        assert_eq!(after.active_omlx_version.as_deref(), Some("0.8.6"));
        assert!(after.update_journal.is_none());

        // Normal commit clears journal.
        UpdateManager::begin_journal(
            &paths,
            UpdateComponent::Splash,
            Some("1.8.2-m1.1".to_string()),
            "1.9.0",
        )
        .expect("begin splash");
        UpdateManager::commit_journal(&paths).expect("commit");
        assert!(
            UpdateManager::recover_interrupted_journal(&paths)
                .expect("no journal")
                .is_none()
        );
    }

    #[test]
    fn rollback_runtime_verifies_previous_dir_and_swaps_pointers() {
        let root = tempdir().expect("tempdir");
        let paths = test_paths(root.path());

        let state = RuntimeState {
            active_omlx_version: Some("0.8.7".to_string()),
            previous_omlx_version: Some("0.8.6".to_string()),
            ..RuntimeState::default()
        };
        state.save(&paths.state_file()).expect("save state");

        // Fails if previous runtime directory does not exist on disk.
        assert!(UpdateManager::rollback_runtime(&paths, UpdateComponent::Omlx).is_err());

        // Create previous runtime dir and retry.
        fs::create_dir_all(paths.omlx_runtime_dir("0.8.6")).expect("mkdir prev");
        let rolled = UpdateManager::rollback_runtime(&paths, UpdateComponent::Omlx)
            .expect("rollback succeeds");
        assert_eq!(rolled, "0.8.6");

        let reloaded = RuntimeState::load(&paths.state_file()).expect("reload state");
        assert_eq!(reloaded.active_omlx_version.as_deref(), Some("0.8.6"));
        assert_eq!(reloaded.previous_omlx_version.as_deref(), Some("0.8.7"));
    }

    #[tokio::test]
    async fn stage_and_verify_cli_binary_downloads_extracts_smokes_and_backs_up() {
        let root = tempdir().expect("tempdir");
        let paths = test_paths(root.path());

        // Build a hermetic `.tar.gz` containing a mock executable `local-llm` shell script.
        let mut tar_bytes = Vec::new();
        {
            let gz = GzEncoder::new(&mut tar_bytes, Compression::default());
            let mut builder = tar::Builder::new(gz);
            let script = b"#!/bin/sh\necho local-llm 0.2.0\n";
            let mut header = tar::Header::new_gnu();
            header.set_size(script.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            builder
                .append_data(&mut header, "local-llm", &script[..])
                .expect("append tar entry");
            let gz = builder.into_inner().expect("inner gz");
            gz.finish().expect("finish gz");
        }
        let archive_sha = hex::encode(Sha256::digest(&tar_bytes));
        let body_bytes = tar_bytes.clone();

        let app = Router::new().route(
            "/releases/local-llm-0.2.0-aarch64-apple-darwin.tar.gz",
            get(move || {
                let data = body_bytes.clone();
                async move { data }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let current_exe = root.path().join("current-local-llm");
        fs::write(&current_exe, b"#!/bin/sh\necho local-llm 0.1.0\n").expect("write current");
        fs::set_permissions(&current_exe, fs::Permissions::from_mode(0o755)).expect("chmod");

        let url = format!("http://{addr}/releases/local-llm-0.2.0-aarch64-apple-darwin.tar.gz");
        let staged =
            UpdateManager::stage_and_verify_cli_binary(&paths, &url, &archive_sha, &current_exe)
                .await
                .expect("stage cli");

        assert_eq!(staged, paths.releases_dir().join("0.2.0/local-llm"));
        assert!(staged.is_file());
        assert!(paths.releases_dir().join("previous/local-llm").is_file());

        server.abort();
    }
}
