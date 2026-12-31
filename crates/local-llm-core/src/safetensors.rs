use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{CoreError, CoreResult};
use crate::state::{ModelFamily, ReasoningCapability, classify_model_family};

/// Upper bound on safetensors JSON header size (128 MiB) to guard against corrupt files.
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 128 * 1024 * 1024;
const MAX_GGUF_KV_PAIRS: u64 = 4_096;
const MAX_GGUF_STRING_BYTES: u64 = 1_048_576;

/// Result of inspecting a model directory (safetensors and/or GGUF) for model family,
/// native context length, and Qwen 4 Per-Layer Embedding (PLE) tensors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleInspection {
    pub model_type: Option<String>,
    pub is_qwen4: bool,
    pub has_ngram_embeddings: bool,
    pub ple_bytes: u64,
    pub total_weight_bytes: u64,
    pub native_context_length: Option<u32>,
    pub family: ModelFamily,
    pub reasoning_capability: ReasoningCapability,
}

/// Metadata extracted from a GGUF v2/v3 file header without reading tensor weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufInspection {
    pub version: u32,
    pub tensor_count: u64,
    pub architecture: Option<String>,
    pub context_length: Option<u32>,
    pub has_ple_or_engram: bool,
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    #[serde(default)]
    weight_map: BTreeMap<String, String>,
}

/// Inspects `dir` for model architecture, native context length, and Qwen 4 PLE tensors
/// by reading `config.json`, 8-byte length-prefixed safetensors headers, and/or GGUF v2/v3 headers.
pub fn inspect_model_dir(dir: &Path) -> CoreResult<PleInspection> {
    if !dir.is_dir() {
        return Err(CoreError::Safetensors(format!(
            "model directory does not exist: {}",
            dir.display()
        )));
    }

    let (mut model_type, mut native_context_length) = read_config_metadata(dir)?;
    let shard_paths = discover_safetensors_files(dir)?;
    let mut has_ngram_embeddings = false;
    let mut ple_bytes: u64 = 0;
    let mut total_weight_bytes: u64 = 0;

    for shard in shard_paths {
        let stats = inspect_safetensors_header(&shard)?;
        if stats.has_ngram_embeddings {
            has_ngram_embeddings = true;
        }
        ple_bytes = ple_bytes.saturating_add(stats.ple_bytes);
        total_weight_bytes = total_weight_bytes.saturating_add(stats.total_weight_bytes);
    }

    // Also inspect GGUF headers when present (e.g. Unsloth Dynamic v3.5, Muse Glimmer, Mistral 5 GGUF).
    let gguf_paths = discover_gguf_files(dir)?;
    for gguf in gguf_paths {
        if let Ok(info) = inspect_gguf_header(&gguf) {
            if model_type.is_none() {
                model_type = info.architecture;
            }
            if native_context_length.is_none() {
                native_context_length = info.context_length;
            }
            if info.has_ple_or_engram {
                has_ngram_embeddings = true;
            }
        }
        if let Ok(meta) = fs::metadata(&gguf) {
            total_weight_bytes = total_weight_bytes.saturating_add(meta.len());
        }
    }

    let dir_name = dir.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let is_qwen4 = model_type.as_deref().is_some_and(is_qwen4_model_type) || has_ngram_embeddings;
    let (family, reasoning_capability) = classify_model_family(
        model_type.as_deref(),
        dir_name,
        dir_name,
        has_ngram_embeddings,
    );

    Ok(PleInspection {
        model_type,
        is_qwen4,
        has_ngram_embeddings,
        ple_bytes,
        total_weight_bytes,
        native_context_length,
        family,
        reasoning_capability,
    })
}

fn read_config_metadata(dir: &Path) -> CoreResult<(Option<String>, Option<u32>)> {
    let config_path = dir.join("config.json");
    if !config_path.exists() {
        return Ok((None, None));
    }
    let raw = fs::read_to_string(&config_path)?;
    let value: Value = serde_json::from_str(&raw)?;
    let model_type = value
        .get("model_type")
        .and_then(Value::as_str)
        .or_else(|| {
            value
                .get("text_config")
                .and_then(|tc| tc.get("model_type"))
                .and_then(Value::as_str)
        })
        .map(ToString::to_string);
    let native_ctx = value
        .get("max_position_embeddings")
        .and_then(Value::as_u64)
        .or_else(|| {
            value
                .get("text_config")
                .and_then(|tc| tc.get("max_position_embeddings"))
                .and_then(Value::as_u64)
        })
        .and_then(|v| u32::try_from(v).ok());
    Ok((model_type, native_ctx))
}

fn discover_gguf_files(dir: &Path) -> CoreResult<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// Lean, zero-dependency GGUF v2/v3 header reader extracting `general.architecture`,
/// `<arch>.context_length`, and PLE/engram hints without reading weight payloads.
pub fn inspect_gguf_header(path: &Path) -> CoreResult<GgufInspection> {
    let mut file = File::open(path)?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).map_err(|err| {
        CoreError::Safetensors(format!(
            "failed to read GGUF magic from {}: {err}",
            path.display()
        ))
    })?;
    if &magic != b"GGUF" {
        return Err(CoreError::Safetensors(format!(
            "invalid GGUF magic in {}",
            path.display()
        )));
    }

    let version = read_u32_le(&mut file)?;
    if version != 2 && version != 3 {
        return Err(CoreError::Safetensors(format!(
            "unsupported GGUF version {version} in {}",
            path.display()
        )));
    }

    let tensor_count = read_u64_le(&mut file)?;
    let kv_count = read_u64_le(&mut file)?;

    let mut architecture: Option<String> = None;
    let mut context_length: Option<u32> = None;
    let mut has_ple_or_engram = path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
        let l = n.to_ascii_lowercase();
        l.contains("engram") || l.contains("ple")
    });

    let limit = kv_count.min(MAX_GGUF_KV_PAIRS);
    for _ in 0..limit {
        let key = read_gguf_string(&mut file)?;
        let val_type = read_u32_le(&mut file)?;

        if key == "general.architecture" && val_type == 8 {
            architecture = Some(read_gguf_string(&mut file)?);
            continue;
        }

        if key.ends_with(".context_length") {
            match val_type {
                4 => context_length = Some(read_u32_le(&mut file)?),
                5 => {
                    let v = read_i32_le(&mut file)?;
                    if v > 0 {
                        context_length = Some(v as u32);
                    }
                }
                10 => {
                    let v = read_u64_le(&mut file)?;
                    context_length = u32::try_from(v).ok();
                }
                11 => {
                    let v = read_i64_le(&mut file)?;
                    if v > 0 {
                        context_length = u32::try_from(v as u64).ok();
                    }
                }
                other => skip_gguf_value(&mut file, other)?,
            }
            continue;
        }

        let key_lower = key.to_ascii_lowercase();
        if key_lower.contains("ngram") || key_lower.contains("engram") || key_lower.contains("ple")
        {
            has_ple_or_engram = true;
        }

        skip_gguf_value(&mut file, val_type)?;
    }

    Ok(GgufInspection {
        version,
        tensor_count,
        architecture,
        context_length,
        has_ple_or_engram,
    })
}

fn read_u32_le<R: Read>(r: &mut R) -> CoreResult<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i32_le<R: Read>(r: &mut R) -> CoreResult<i32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(i32::from_le_bytes(buf))
}

fn read_u64_le<R: Read>(r: &mut R) -> CoreResult<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_i64_le<R: Read>(r: &mut R) -> CoreResult<i64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(i64::from_le_bytes(buf))
}

fn read_gguf_string<R: Read>(r: &mut R) -> CoreResult<String> {
    let len = read_u64_le(r)?;
    if len > MAX_GGUF_STRING_BYTES {
        return Err(CoreError::Safetensors(format!(
            "GGUF string length {len} exceeds limit"
        )));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, val_type: u32) -> CoreResult<()> {
    match val_type {
        // UINT8, INT8, BOOL
        0 | 1 | 7 => {
            r.seek(SeekFrom::Current(1))?;
        }
        // UINT16, INT16
        2 | 3 => {
            r.seek(SeekFrom::Current(2))?;
        }
        // UINT32, INT32, FLOAT32
        4..=6 => {
            r.seek(SeekFrom::Current(4))?;
        }
        // STRING
        8 => {
            let len = read_u64_le(r)?;
            r.seek(SeekFrom::Current(i64::try_from(len).map_err(|_| {
                CoreError::Safetensors("GGUF seek overflow".into())
            })?))?;
        }
        // ARRAY
        9 => {
            let elem_type = read_u32_le(r)?;
            let count = read_u64_le(r)?;
            if let Some(elem_size) = gguf_scalar_size(elem_type) {
                let skip = count
                    .checked_mul(elem_size)
                    .and_then(|v| i64::try_from(v).ok())
                    .ok_or_else(|| CoreError::Safetensors("GGUF array size overflow".into()))?;
                r.seek(SeekFrom::Current(skip))?;
            } else {
                for _ in 0..count {
                    skip_gguf_value(r, elem_type)?;
                }
            }
        }
        // UINT64, INT64, FLOAT64
        10..=12 => {
            r.seek(SeekFrom::Current(8))?;
        }
        other => {
            return Err(CoreError::Safetensors(format!(
                "unsupported GGUF metadata value type {other}"
            )));
        }
    }
    Ok(())
}

const fn gguf_scalar_size(val_type: u32) -> Option<u64> {
    match val_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn is_qwen4_model_type(model_type: &str) -> bool {
    let normalized = model_type.trim().to_ascii_lowercase();
    let base = normalized.strip_suffix("_text").unwrap_or(&normalized);
    matches!(base, "qwen4_moe" | "qwen4_exp")
}

fn discover_safetensors_files(dir: &Path) -> CoreResult<Vec<PathBuf>> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let raw = fs::read_to_string(&index_path)?;
        let index: SafetensorsIndex = serde_json::from_str(&raw)?;
        let mut unique = BTreeSet::new();
        for filename in index.weight_map.values() {
            let rel = Path::new(filename);
            if rel.is_absolute()
                || rel.components().any(|c| {
                    matches!(
                        c,
                        Component::ParentDir | Component::RootDir | Component::Prefix(_)
                    )
                })
            {
                return Err(CoreError::Safetensors(format!(
                    "unsafe shard path '{filename}' in model.safetensors.index.json"
                )));
            }
            unique.insert(dir.join(rel));
        }
        return Ok(unique.into_iter().collect());
    }

    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }

    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

struct HeaderStats {
    has_ngram_embeddings: bool,
    ple_bytes: u64,
    total_weight_bytes: u64,
}

fn inspect_safetensors_header(path: &Path) -> CoreResult<HeaderStats> {
    let mut file = File::open(path)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).map_err(|err| {
        CoreError::Safetensors(format!(
            "failed to read 8-byte header length from {}: {err}",
            path.display()
        ))
    })?;

    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(CoreError::Safetensors(format!(
            "invalid safetensors header length ({header_len} bytes) in {}",
            path.display()
        )));
    }

    let header_len_usize = usize::try_from(header_len).map_err(|_| {
        CoreError::Safetensors(format!(
            "safetensors header length exceeds addressable memory in {}",
            path.display()
        ))
    })?;

    let mut header_bytes = vec![0u8; header_len_usize];
    file.read_exact(&mut header_bytes).map_err(|err| {
        CoreError::Safetensors(format!(
            "truncated safetensors header in {}: {err}",
            path.display()
        ))
    })?;

    let header: Value = serde_json::from_slice(&header_bytes).map_err(|err| {
        CoreError::Safetensors(format!(
            "invalid safetensors JSON header in {}: {err}",
            path.display()
        ))
    })?;

    let obj = header.as_object().ok_or_else(|| {
        CoreError::Safetensors(format!(
            "safetensors header in {} is not a JSON object",
            path.display()
        ))
    })?;

    let mut has_ngram_embeddings = false;
    let mut ple_bytes: u64 = 0;
    let mut total_weight_bytes: u64 = 0;

    for (tensor_name, meta) in obj {
        if tensor_name == "__metadata__" {
            continue;
        }
        let offsets = meta
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                CoreError::Safetensors(format!(
                    "tensor '{tensor_name}' in {} is missing data_offsets",
                    path.display()
                ))
            })?;
        if offsets.len() != 2 {
            return Err(CoreError::Safetensors(format!(
                "tensor '{tensor_name}' in {} has malformed data_offsets",
                path.display()
            )));
        }
        let start = offsets[0].as_u64().ok_or_else(|| {
            CoreError::Safetensors(format!(
                "tensor '{tensor_name}' in {} has non-integer start offset",
                path.display()
            ))
        })?;
        let end = offsets[1].as_u64().ok_or_else(|| {
            CoreError::Safetensors(format!(
                "tensor '{tensor_name}' in {} has non-integer end offset",
                path.display()
            ))
        })?;
        if end < start {
            return Err(CoreError::Safetensors(format!(
                "tensor '{tensor_name}' in {} has inverted data_offsets [{start}, {end}]",
                path.display()
            )));
        }

        let size = end - start;
        total_weight_bytes = total_weight_bytes.saturating_add(size);

        if tensor_name.contains(".ngram_embedding.") || tensor_name.starts_with("ngram_embedding.")
        {
            has_ngram_embeddings = true;
            ple_bytes = ple_bytes.saturating_add(size);
        }
    }

    Ok(HeaderStats {
        has_ngram_embeddings,
        ple_bytes,
        total_weight_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::tempdir;

    fn write_fake_safetensors(path: &Path, header_json: &Value) {
        let header_bytes = serde_json::to_vec(header_json).expect("serialize header");
        let len = (header_bytes.len() as u64).to_le_bytes();
        let mut f = File::create(path).expect("create safetensors");
        f.write_all(&len).expect("write len");
        f.write_all(&header_bytes).expect("write header");
        // Intentionally omit weight payload bytes to prove inspection never reads payloads.
    }

    #[test]
    fn inspects_sharded_qwen4_ple_headers_without_reading_payloads() {
        let dir = tempdir().expect("tempdir");

        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen4_moe_text", "vocab_size": 151936}"#,
        )
        .expect("write config.json");

        fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{
                "weight_map": {
                    "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                    "model.layers.0.ngram_embedding.weight": "model-00002-of-00002.safetensors",
                    "model.layers.1.ngram_embedding.scales": "model-00002-of-00002.safetensors"
                }
            }"#,
        )
        .expect("write index");

        write_fake_safetensors(
            &dir.path().join("model-00001-of-00002.safetensors"),
            &serde_json::json!({
                "__metadata__": {"format": "mlx"},
                "model.layers.0.self_attn.q_proj.weight": {
                    "dtype": "U32",
                    "shape": [4096, 512],
                    "data_offsets": [0, 8_388_608]
                }
            }),
        );

        write_fake_safetensors(
            &dir.path().join("model-00002-of-00002.safetensors"),
            &serde_json::json!({
                "model.layers.0.ngram_embedding.weight": {
                    "dtype": "U32",
                    "shape": [100000, 128],
                    "data_offsets": [0, 51_200_000]
                },
                "model.layers.1.ngram_embedding.scales": {
                    "dtype": "BF16",
                    "shape": [100000, 4],
                    "data_offsets": [51_200_000, 52_000_000]
                }
            }),
        );

        let result = inspect_model_dir(dir.path()).expect("inspect dir");
        assert_eq!(result.model_type.as_deref(), Some("qwen4_moe_text"));
        assert!(result.is_qwen4);
        assert!(result.has_ngram_embeddings);
        assert_eq!(result.ple_bytes, 52_000_000);
        assert_eq!(result.total_weight_bytes, 60_388_608);
    }

    #[test]
    fn inspects_single_non_qwen4_safetensors() {
        let dir = tempdir().expect("tempdir");

        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen3_moe"}"#,
        )
        .expect("write config.json");

        write_fake_safetensors(
            &dir.path().join("model.safetensors"),
            &serde_json::json!({
                "model.embed_tokens.weight": {
                    "dtype": "BF16",
                    "shape": [1024, 1024],
                    "data_offsets": [0, 2_097_152]
                }
            }),
        );

        let result = inspect_model_dir(dir.path()).expect("inspect single");
        assert_eq!(result.model_type.as_deref(), Some("qwen3_moe"));
        assert!(!result.is_qwen4);
        assert!(!result.has_ngram_embeddings);
        assert_eq!(result.ple_bytes, 0);
        assert_eq!(result.total_weight_bytes, 2_097_152);
        assert_eq!(result.family, ModelFamily::Qwen3);
    }

    #[test]
    fn inspects_gguf_v3_header_metadata() {
        let dir = tempdir().expect("tempdir");
        let gguf_path = dir.path().join("model.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&42u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&2u64.to_le_bytes()); // kv_count

        // KV 1: general.architecture = "qwen4moe"
        let k1 = b"general.architecture";
        let v1 = b"qwen4moe";
        buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        buf.extend_from_slice(k1);
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        buf.extend_from_slice(&(v1.len() as u64).to_le_bytes());
        buf.extend_from_slice(v1);

        // KV 2: qwen4moe.context_length = 262144
        let k2 = b"qwen4moe.context_length";
        buf.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        buf.extend_from_slice(k2);
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&262_144u32.to_le_bytes());

        fs::write(&gguf_path, &buf).expect("write gguf");

        let info = inspect_gguf_header(&gguf_path).expect("inspect gguf");
        assert_eq!(info.version, 3);
        assert_eq!(info.tensor_count, 42);
        assert_eq!(info.architecture.as_deref(), Some("qwen4moe"));
        assert_eq!(info.context_length, Some(262_144));

        let dir_info = inspect_model_dir(dir.path()).expect("inspect dir");
        assert_eq!(dir_info.native_context_length, Some(262_144));
        assert_eq!(dir_info.family, ModelFamily::Qwen4);
        assert_eq!(
            dir_info.reasoning_capability,
            ReasoningCapability::Qwen4Enum
        );
    }
}
