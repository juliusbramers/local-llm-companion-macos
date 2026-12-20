use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use futures_util::StreamExt;
use reqwest::StatusCode;
use reqwest::header::{CONTENT_RANGE, RANGE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::fs::{self, OpenOptions};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use url::Url;

use local_llm_core::{ensure_private_dir, find_catalog_entry};

use crate::error::{ServiceError, ServiceResult};

pub const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";

/// Parsed reference to a Hugging Face model repository, optional revision, and optional subdirectory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedModelRef {
    pub repo_id: String,
    pub revision: Option<String>,
    pub subdir: Option<String>,
}

/// Single file entry planned for download from a Hugging Face repository.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfFileEntry {
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
}

/// Resolved, pinned download plan for a Hugging Face model repository.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfRepoPlan {
    pub repo_id: String,
    pub revision: String,
    pub subdir: Option<String>,
    pub files: Vec<HfFileEntry>,
    pub total_bytes: u64,
    pub has_python_files: bool,
}

/// Progress update emitted during multi-file model or runtime downloads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadProgress {
    pub file: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub file_index: usize,
    pub total_files: usize,
}

/// Thread-safe callback invoked as download bytes arrive.
pub type DownloadProgressFn = Arc<dyn Fn(DownloadProgress) + Send + Sync>;

/// Parses a catalog alias, `org/repo`, `org/repo:subdir`, `org/repo@rev:subdir`,
/// or full Hugging Face URL into a [`ParsedModelRef`].
pub fn parse_model_ref(input: &str) -> ServiceResult<ParsedModelRef> {
    let trimmed = input.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(ServiceError::Download(
            "model reference cannot be empty".to_string(),
        ));
    }

    // 1. Bare catalog alias (no slash, not a URL).
    if !trimmed.contains('/') && !trimmed.contains(':') && !trimmed.contains('@') {
        if let Some(entry) = find_catalog_entry(trimmed) {
            return Ok(ParsedModelRef {
                repo_id: entry.repo_id.to_string(),
                revision: None,
                subdir: entry.subdir.map(str::to_string),
            });
        }
        return Err(ServiceError::Download(format!(
            "unknown model alias '{trimmed}'; expected a curated catalog alias, 'org/repo', or a Hugging Face URL"
        )));
    }

    // 2. Full Hugging Face URL (`https://huggingface.co/...`, `http://...`, `huggingface.co/...`, `hf.co/...`).
    if trimmed.starts_with("https://")
        || trimmed.starts_with("http://")
        || trimmed.starts_with("huggingface.co/")
        || trimmed.starts_with("hf.co/")
    {
        return parse_hf_url(trimmed);
    }

    // 3. Plain `org/repo`, `org/repo:subdir`, `org/repo@rev`, `org/repo@rev:subdir`, or `org/repo/subdir`.
    let (left, colon_subdir) = match trimmed.split_once(':') {
        Some((l, r)) => (l, non_empty_trimmed(r)),
        None => (trimmed, None),
    };

    let (repo_and_path, revision) = match left.split_once('@') {
        Some((l, r)) => (l, non_empty_trimmed(r)),
        None => (left, None),
    };

    let segments: Vec<&str> = repo_and_path.split('/').filter(|s| !s.is_empty()).collect();
    if segments.len() < 2 {
        return Err(ServiceError::Download(format!(
            "invalid model reference '{trimmed}'; expected 'org/repo'"
        )));
    }

    validate_segment(segments[0], "organization")?;
    validate_segment(segments[1], "repository")?;
    let repo_id = format!("{}/{}", segments[0], segments[1]);

    let path_subdir = if segments.len() > 2 {
        let rest = &segments[2..];
        for seg in rest {
            validate_segment(seg, "subdirectory")?;
        }
        Some(rest.join("/"))
    } else {
        None
    };

    let subdir = match (path_subdir, colon_subdir) {
        (Some(a), Some(b)) => {
            validate_rel_path(&b)?;
            Some(format!("{a}/{b}"))
        }
        (Some(a), None) => Some(a),
        (None, Some(b)) => {
            validate_rel_path(&b)?;
            Some(b)
        }
        (None, None) => None,
    };

    Ok(ParsedModelRef {
        repo_id,
        revision,
        subdir,
    })
}

fn parse_hf_url(raw: &str) -> ServiceResult<ParsedModelRef> {
    let url_str = if raw.starts_with("http://") || raw.starts_with("https://") {
        raw.to_string()
    } else {
        format!("https://{raw}")
    };

    let parsed = Url::parse(&url_str).map_err(|err| {
        ServiceError::Download(format!("invalid Hugging Face URL '{raw}': {err}"))
    })?;

    let host = parsed.host_str().unwrap_or_default().to_ascii_lowercase();
    if host != "huggingface.co" && host != "www.huggingface.co" && host != "hf.co" {
        return Err(ServiceError::Download(format!(
            "unsupported model host '{host}' in URL '{raw}' (expected huggingface.co)"
        )));
    }

    let segments: Vec<&str> = parsed
        .path_segments()
        .map(|s| s.filter(|seg| !seg.is_empty()).collect())
        .unwrap_or_default();

    if segments.len() < 2 {
        return Err(ServiceError::Download(format!(
            "Hugging Face URL '{raw}' must include both organization and repository"
        )));
    }

    let org = segments[0];
    let (repo, repo_colon_subdir) = match segments[1].split_once(':') {
        Some((r, sub)) => (r, non_empty_trimmed(sub)),
        None => (segments[1], None),
    };
    validate_segment(org, "organization")?;
    validate_segment(repo, "repository")?;
    let repo_id = format!("{org}/{repo}");

    let (revision, path_subdir) =
        if segments.len() >= 4 && matches!(segments[2], "tree" | "blob" | "resolve") {
            let rev = segments[3];
            validate_segment(rev, "revision")?;
            let sub = if segments.len() > 4 {
                let rest = &segments[4..];
                for seg in rest {
                    validate_segment(seg, "subdirectory")?;
                }
                Some(rest.join("/"))
            } else {
                None
            };
            (Some(rev.to_string()), sub)
        } else if segments.len() > 2 {
            let rest = &segments[2..];
            for seg in rest {
                validate_segment(seg, "subdirectory")?;
            }
            (None, Some(rest.join("/")))
        } else {
            (None, None)
        };

    let subdir = match (path_subdir, repo_colon_subdir) {
        (Some(a), Some(b)) => {
            validate_rel_path(&b)?;
            Some(format!("{a}/{b}"))
        }
        (Some(a), None) => Some(a),
        (None, Some(b)) => {
            validate_rel_path(&b)?;
            Some(b)
        }
        (None, None) => None,
    };

    Ok(ParsedModelRef {
        repo_id,
        revision,
        subdir,
    })
}

fn non_empty_trimmed(input: &str) -> Option<String> {
    let s = input.trim().trim_matches('/');
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

fn validate_segment(seg: &str, label: &str) -> ServiceResult<()> {
    if seg.is_empty()
        || seg == "."
        || seg == ".."
        || seg.contains('\0')
        || seg.contains('\\')
        || seg.chars().any(char::is_whitespace)
    {
        return Err(ServiceError::Download(format!(
            "invalid {label} segment '{seg}' in model reference"
        )));
    }
    Ok(())
}

fn validate_rel_path(rel: &str) -> ServiceResult<()> {
    if rel.is_empty() || rel.contains('\0') || rel.contains('\\') {
        return Err(ServiceError::Download(format!(
            "invalid relative path '{rel}'"
        )));
    }
    let path = Path::new(rel);
    if path.is_absolute() {
        return Err(ServiceError::Download(format!(
            "path '{rel}' must be relative"
        )));
    }
    for comp in path.components() {
        match comp {
            Component::Normal(_) => {}
            _ => {
                return Err(ServiceError::Download(format!(
                    "unsafe path component in '{rel}'"
                )));
            }
        }
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct HfRevisionResponse {
    sha: Option<String>,
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    #[serde(default)]
    size: u64,
    lfs: Option<HfLfsInfo>,
}

#[derive(Debug, Deserialize)]
struct HfLfsInfo {
    oid: Option<String>,
    size: Option<u64>,
}

/// Resolves a Hugging Face model reference to a pinned commit SHA and file manifest.
pub async fn resolve_hf_repo(
    client: &reqwest::Client,
    hf_base_url: &str,
    parsed: &ParsedModelRef,
) -> ServiceResult<HfRepoPlan> {
    let base = hf_base_url.trim_end_matches('/');
    let requested_rev = parsed.revision.as_deref().unwrap_or("main");

    let rev_url = format!(
        "{base}/api/models/{}/revision/{}?blobs=true",
        parsed.repo_id, requested_rev
    );
    let rev_resp = client.get(&rev_url).send().await?;
    if !rev_resp.status().is_success() {
        return Err(ServiceError::Download(format!(
            "Hugging Face revision lookup failed (HTTP {}) for '{rev_url}'",
            rev_resp.status()
        )));
    }
    let rev_info: HfRevisionResponse = rev_resp.json().await?;
    let pinned_revision = rev_info
        .sha
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| requested_rev.to_string());

    let tree_url = match &parsed.subdir {
        Some(sub) => format!(
            "{base}/api/models/{}/tree/{pinned_revision}/{sub}?recursive=true",
            parsed.repo_id
        ),
        None => format!(
            "{base}/api/models/{}/tree/{pinned_revision}?recursive=true",
            parsed.repo_id
        ),
    };

    let tree_resp = client.get(&tree_url).send().await?;
    if !tree_resp.status().is_success() {
        return Err(ServiceError::Download(format!(
            "Hugging Face tree listing failed (HTTP {}) for '{tree_url}'",
            tree_resp.status()
        )));
    }
    let entries: Vec<HfTreeEntry> = tree_resp.json().await?;

    let mut files = Vec::new();
    let mut total_bytes = 0u64;
    let mut has_python_files = false;

    for entry in entries {
        if entry.entry_type != "file" {
            continue;
        }
        validate_rel_path(&entry.path)?;

        let size = entry
            .lfs
            .as_ref()
            .and_then(|l| l.size)
            .unwrap_or(entry.size);
        let sha256 = entry
            .lfs
            .and_then(|l| l.oid)
            .filter(|oid| oid.len() == 64 && oid.chars().all(|c| c.is_ascii_hexdigit()));

        if entry.path.ends_with(".py") {
            has_python_files = true;
        }
        total_bytes = total_bytes.saturating_add(size);
        files.push(HfFileEntry {
            path: entry.path,
            size,
            sha256,
        });
    }

    files.sort_by(|a, b| a.path.cmp(&b.path));

    if files.is_empty() {
        return Err(ServiceError::Download(format!(
            "no downloadable files found in '{}' (revision '{pinned_revision}')",
            parsed.repo_id
        )));
    }

    Ok(HfRepoPlan {
        repo_id: parsed.repo_id.clone(),
        revision: pinned_revision,
        subdir: parsed.subdir.clone(),
        files,
        total_bytes,
        has_python_files,
    })
}

/// Downloads a file with `.part` resume (`Range` / `206 Partial Content` + `Content-Range`
/// validation), streaming SHA-256 verification, and atomic rename into `dest`.
///
/// Returns the lowercase hex SHA-256 digest of the completed file.
pub async fn download_file_resumable(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
    on_progress: Option<&(dyn Fn(u64, u64) + Send + Sync)>,
) -> ServiceResult<String> {
    if let Some(parent) = dest.parent() {
        ensure_private_dir(parent)?;
    }

    // Fast path: destination already exists and matches expectations.
    if dest.is_file() {
        let meta = fs::metadata(dest).await?;
        let size_ok = expected_size.is_none_or(|exp| meta.len() == exp);
        if size_ok {
            let digest = compute_file_sha256(dest).await?;
            let sha_ok = expected_sha256.is_none_or(|exp| digest.eq_ignore_ascii_case(exp));
            if sha_ok {
                if let Some(cb) = on_progress {
                    cb(meta.len(), meta.len());
                }
                return Ok(digest);
            }
        }
    }

    let part_path = part_file_path(dest);
    let mut existing_len = match fs::metadata(&part_path).await {
        Ok(meta) => meta.len(),
        Err(_) => 0,
    };

    if let Some(exp) = expected_size
        && existing_len > exp
    {
        let _ = fs::remove_file(&part_path).await;
        existing_len = 0;
    }

    let mut req = client.get(url);
    if existing_len > 0 {
        req = req.header(RANGE, format!("bytes={existing_len}-"));
    }

    let resp = req.send().await?;
    let status = resp.status();

    // Handle 416 Range Not Satisfiable when `.part` already holds the complete file.
    if status == StatusCode::RANGE_NOT_SATISFIABLE && existing_len > 0 {
        if expected_size == Some(existing_len) {
            let digest = compute_file_sha256(&part_path).await?;
            if expected_sha256.is_none_or(|exp| digest.eq_ignore_ascii_case(exp)) {
                fs::rename(&part_path, dest).await?;
                if let Some(cb) = on_progress {
                    cb(existing_len, existing_len);
                }
                return Ok(digest);
            }
        }
        let _ = fs::remove_file(&part_path).await;
        return Box::pin(download_file_resumable(
            client,
            url,
            dest,
            expected_size,
            expected_sha256,
            on_progress,
        ))
        .await;
    }

    let (mut file, mut hasher, mut downloaded, total_bytes) = match status {
        StatusCode::PARTIAL_CONTENT => {
            let cr_header = resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| {
                    ServiceError::Download(format!(
                        "server returned 206 Partial Content without Content-Range header for '{url}'"
                    ))
                })?;
            let (range_start, range_total) = parse_content_range(cr_header).ok_or_else(|| {
                ServiceError::Download(format!(
                    "malformed Content-Range header '{cr_header}' for '{url}'"
                ))
            })?;
            if range_start != existing_len {
                return Err(ServiceError::Download(format!(
                    "Content-Range start {range_start} did not match requested offset {existing_len} for '{url}'"
                )));
            }

            let mut seeded_hasher = Sha256::new();
            feed_file_into_hasher(&part_path, &mut seeded_hasher).await?;
            let f = OpenOptions::new().append(true).open(&part_path).await?;
            let total = range_total
                .or(expected_size)
                .unwrap_or(existing_len.saturating_add(resp.content_length().unwrap_or(0)));
            (f, seeded_hasher, existing_len, total)
        }
        StatusCode::OK => {
            // Server returned full body (either fresh download or ignored Range).
            // Safely restart from byte 0.
            let f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&part_path)
                .await?;
            let total = resp.content_length().or(expected_size).unwrap_or(0);
            (f, Sha256::new(), 0u64, total)
        }
        other => {
            return Err(ServiceError::Download(format!(
                "unexpected HTTP status {other} downloading '{url}'"
            )));
        }
    };

    if let Some(cb) = on_progress {
        cb(downloaded, total_bytes);
    }

    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res?;
        file.write_all(&chunk).await?;
        hasher.update(&chunk);
        downloaded = downloaded.saturating_add(chunk.len() as u64);
        if let Some(cb) = on_progress {
            cb(downloaded, total_bytes);
        }
    }

    file.flush().await?;
    file.sync_all().await?;
    drop(file);

    if let Some(exp_size) = expected_size
        && downloaded != exp_size
    {
        return Err(ServiceError::Download(format!(
            "downloaded size mismatch for '{url}': expected {exp_size} bytes, got {downloaded} bytes"
        )));
    }

    let sha256_hex = hex::encode(hasher.finalize());
    if let Some(exp_sha) = expected_sha256
        && !sha256_hex.eq_ignore_ascii_case(exp_sha)
    {
        let _ = fs::remove_file(&part_path).await;
        return Err(ServiceError::Download(format!(
            "SHA-256 verification failed for '{url}': expected {exp_sha}, got {sha256_hex}"
        )));
    }

    fs::rename(&part_path, dest).await?;
    Ok(sha256_hex)
}

/// Downloads all files in an [`HfRepoPlan`] into `dest_dir` with resumable verification.
pub async fn download_hf_model(
    client: &reqwest::Client,
    hf_base_url: &str,
    plan: &HfRepoPlan,
    dest_dir: &Path,
    progress: Option<DownloadProgressFn>,
) -> ServiceResult<()> {
    ensure_private_dir(dest_dir)?;
    let base = hf_base_url.trim_end_matches('/');
    let total_files = plan.files.len();

    for (file_index, entry) in plan.files.iter().enumerate() {
        validate_rel_path(&entry.path)?;

        let local_rel = match &plan.subdir {
            Some(sub) => {
                let prefix = format!("{}/", sub.trim_matches('/'));
                entry.path.strip_prefix(&prefix).unwrap_or(&entry.path)
            }
            None => entry.path.as_str(),
        };
        validate_rel_path(local_rel)?;

        let dest_path = dest_dir.join(local_rel);
        let url = format!(
            "{base}/{}/resolve/{}/{}",
            plan.repo_id, plan.revision, entry.path
        );

        let progress_cb = progress.as_ref().map(|cb| {
            let cb = Arc::clone(cb);
            let file_name = entry.path.clone();
            move |downloaded_bytes: u64, total_bytes: u64| {
                cb(DownloadProgress {
                    file: file_name.clone(),
                    downloaded_bytes,
                    total_bytes,
                    file_index,
                    total_files,
                });
            }
        });

        let cb_ref: Option<&(dyn Fn(u64, u64) + Send + Sync)> = progress_cb
            .as_ref()
            .map(|f| f as &(dyn Fn(u64, u64) + Send + Sync));

        download_file_resumable(
            client,
            &url,
            &dest_path,
            Some(entry.size),
            entry.sha256.as_deref(),
            cb_ref,
        )
        .await?;
    }

    Ok(())
}

fn part_file_path(dest: &Path) -> PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

/// Parses `Content-Range: bytes <start>-<end>/<total|*>` returning `(start, Option<total>)`.
pub(crate) fn parse_content_range(header: &str) -> Option<(u64, Option<u64>)> {
    let rest = header.trim().strip_prefix("bytes ")?;
    let (range_part, total_part) = rest.split_once('/')?;
    let (start_str, _end_str) = range_part.split_once('-')?;
    let start = start_str.trim().parse::<u64>().ok()?;
    let total = if total_part.trim() == "*" {
        None
    } else {
        Some(total_part.trim().parse::<u64>().ok()?)
    };
    Some((start, total))
}

async fn feed_file_into_hasher(path: &Path, hasher: &mut Sha256) -> ServiceResult<()> {
    let mut file = fs::File::open(path).await?;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(())
}

async fn compute_file_sha256(path: &Path) -> ServiceResult<String> {
    let mut hasher = Sha256::new();
    feed_file_into_hasher(path, &mut hasher).await?;
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::body::Body;
    use axum::extract::State;
    use axum::http::{HeaderMap, Response};
    use axum::routing::get;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::tempdir;
    use tokio::net::TcpListener;

    #[test]
    fn parse_model_ref_handles_aliases_repos_subdirs_and_urls() {
        let alias = parse_model_ref("qwen4-4bit").expect("catalog alias");
        assert_eq!(alias.repo_id, "mlx-community/Qwen4-35B-A3B-4bit-text");
        assert_eq!(alias.revision, None);
        assert_eq!(alias.subdir, None);

        let gguf_alias = parse_model_ref("qwen4-gguf-q4").expect("gguf alias");
        assert_eq!(gguf_alias.repo_id, "unsloth/Qwen4-35B-A3B-GGUF");
        assert_eq!(gguf_alias.subdir.as_deref(), Some("UD-Q4_K_M"));

        let plain = parse_model_ref("mlx-community/Qwen4-35B-A3B-4bit-text").expect("plain repo");
        assert_eq!(plain.repo_id, "mlx-community/Qwen4-35B-A3B-4bit-text");
        assert_eq!(plain.subdir, None);

        let colon_sub =
            parse_model_ref("unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS").expect("colon subdir");
        assert_eq!(colon_sub.repo_id, "unsloth/Qwen4-35B-A3B-GGUF");
        assert_eq!(colon_sub.subdir.as_deref(), Some("UD-IQ4_XS"));

        let url_root =
            parse_model_ref("https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text")
                .expect("hf url");
        assert_eq!(url_root.repo_id, "mlx-community/Qwen4-35B-A3B-4bit-text");
        assert_eq!(url_root.revision, None);
        assert_eq!(url_root.subdir, None);

        let url_tree = parse_model_ref(
            "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M",
        )
        .expect("hf tree url");
        assert_eq!(url_tree.repo_id, "unsloth/Qwen4-35B-A3B-GGUF");
        assert_eq!(url_tree.revision.as_deref(), Some("main"));
        assert_eq!(url_tree.subdir.as_deref(), Some("UD-Q4_K_M"));

        assert!(parse_model_ref("").is_err());
        assert!(parse_model_ref("not-a-real-alias").is_err());
        assert!(parse_model_ref("https://example.com/org/repo").is_err());
        assert!(parse_model_ref("org/repo:../escape").is_err());
    }

    #[test]
    fn parse_content_range_validates_format() {
        assert_eq!(parse_content_range("bytes 10-19/20"), Some((10, Some(20))));
        assert_eq!(parse_content_range("bytes 0-99/*"), Some((0, None)));
        assert_eq!(parse_content_range("invalid"), None);
    }

    #[derive(Clone)]
    struct MockState {
        payload: Vec<u8>,
        range_requests: Arc<AtomicUsize>,
    }

    #[tokio::test]
    async fn resumable_download_handles_206_range_and_sha256_verification() {
        let payload = b"0123456789abcdef-resumable-model-weights-payload".to_vec();
        let sha256 = hex::encode(Sha256::digest(&payload));
        let range_requests = Arc::new(AtomicUsize::new(0));

        let state = MockState {
            payload: payload.clone(),
            range_requests: Arc::clone(&range_requests),
        };

        let app = Router::new()
            .route(
                "/file.bin",
                get(
                    |State(st): State<MockState>, headers: HeaderMap| async move {
                        if let Some(range_val) = headers.get(RANGE).and_then(|v| v.to_str().ok())
                            && let Some(start_str) = range_val
                                .strip_prefix("bytes=")
                                .and_then(|s| s.strip_suffix('-'))
                            && let Ok(start) = start_str.parse::<usize>()
                            && start < st.payload.len()
                        {
                            st.range_requests.fetch_add(1, Ordering::SeqCst);
                            let slice = st.payload[start..].to_vec();
                            let end = st.payload.len() - 1;
                            let total = st.payload.len();
                            return Response::builder()
                                .status(StatusCode::PARTIAL_CONTENT)
                                .header(CONTENT_RANGE, format!("bytes {start}-{end}/{total}"))
                                .body(Body::from(slice))
                                .expect("206 response");
                        }
                        Response::builder()
                            .status(StatusCode::OK)
                            .body(Body::from(st.payload.clone()))
                            .expect("200 response")
                    },
                ),
            )
            .with_state(state);

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempdir().expect("tempdir");
        let dest = dir.path().join("model.safetensors");
        let part = part_file_path(&dest);

        // Pre-populate first 10 bytes in `.part` to simulate an interrupted download.
        fs::write(&part, &payload[..10]).await.expect("write part");

        let client = reqwest::Client::new();
        let url = format!("http://{addr}/file.bin");
        let got_sha = download_file_resumable(
            &client,
            &url,
            &dest,
            Some(payload.len() as u64),
            Some(&sha256),
            None,
        )
        .await
        .expect("resumable download");

        assert_eq!(got_sha, sha256);
        assert_eq!(range_requests.load(Ordering::SeqCst), 1);
        assert!(dest.is_file());
        assert!(!part.exists());
        assert_eq!(fs::read(&dest).await.expect("read dest"), payload);

        // Corrupt SHA-256 expectation should fail and remove `.part`.
        let bad_dest = dir.path().join("bad.bin");
        let err = download_file_resumable(
            &client,
            &url,
            &bad_dest,
            Some(payload.len() as u64),
            Some("0000000000000000000000000000000000000000000000000000000000000000"),
            None,
        )
        .await;
        assert!(err.is_err());
        assert!(!bad_dest.exists());
        assert!(!part_file_path(&bad_dest).exists());

        server.abort();
    }

    #[tokio::test]
    async fn resolve_and_download_hf_model_against_mock_server() {
        let weights = b"mock-gguf-shard-bytes".to_vec();
        let weights_sha = hex::encode(Sha256::digest(&weights));
        let weights_len = weights.len() as u64;

        let weights_clone = weights.clone();
        let sha_clone = weights_sha.clone();

        let app = Router::new()
            .route(
                "/api/models/unsloth/Qwen4-35B-A3B-GGUF/revision/main",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "sha": "deadbeef1234567890"
                    }))
                }),
            )
            .route(
                "/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/deadbeef1234567890/UD-Q4_K_M",
                get(move || {
                    let sha = sha_clone.clone();
                    async move {
                        axum::Json(serde_json::json!([
                            {
                                "type": "file",
                                "path": "UD-Q4_K_M/model-00001-of-00002.gguf",
                                "size": weights_len,
                                "lfs": { "oid": sha, "size": weights_len }
                            }
                        ]))
                    }
                }),
            )
            .route(
                "/unsloth/Qwen4-35B-A3B-GGUF/resolve/deadbeef1234567890/UD-Q4_K_M/model-00001-of-00002.gguf",
                get(move || {
                    let body = weights_clone.clone();
                    async move { body }
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base_url = format!("http://{addr}");
        let parsed = parse_model_ref("qwen4-gguf-q4").expect("parse alias");
        let plan = resolve_hf_repo(&client, &base_url, &parsed)
            .await
            .expect("resolve");

        assert_eq!(plan.revision, "deadbeef1234567890");
        assert_eq!(plan.files.len(), 1);
        assert_eq!(plan.total_bytes, weights_len);
        assert!(!plan.has_python_files);

        let dest = tempdir().expect("tempdir");
        download_hf_model(&client, &base_url, &plan, dest.path(), None)
            .await
            .expect("download model");

        let downloaded = dest.path().join("model-00001-of-00002.gguf");
        assert!(downloaded.is_file());
        assert_eq!(fs::read(&downloaded).await.expect("read"), weights);

        server.abort();
    }
}
