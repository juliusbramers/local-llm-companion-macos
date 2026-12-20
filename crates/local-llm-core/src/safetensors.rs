use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{CoreError, CoreResult};

/// Upper bound on safetensors JSON header size (128 MiB) to guard against corrupt files.
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 128 * 1024 * 1024;

/// Result of inspecting a model directory for Qwen 4 Per-Layer Embedding (PLE) tensors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleInspection {
    pub model_type: Option<String>,
    pub is_qwen4: bool,
    pub has_ngram_embeddings: bool,
    pub ple_bytes: u64,
    pub total_weight_bytes: u64,
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    #[serde(default)]
    weight_map: BTreeMap<String, String>,
}

/// Inspects `dir` for Qwen 4 `model_type` and `.ngram_embedding.` PLE tensors by reading
/// `config.json` and only the 8-byte length-prefixed JSON headers of safetensors files.
pub fn inspect_model_dir(dir: &Path) -> CoreResult<PleInspection> {
    if !dir.is_dir() {
        return Err(CoreError::Safetensors(format!(
            "model directory does not exist: {}",
            dir.display()
        )));
    }

    let model_type = read_model_type(dir)?;
    let is_qwen4 = model_type.as_deref().is_some_and(is_qwen4_model_type);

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

    Ok(PleInspection {
        model_type,
        is_qwen4,
        has_ngram_embeddings,
        ple_bytes,
        total_weight_bytes,
    })
}

fn read_model_type(dir: &Path) -> CoreResult<Option<String>> {
    let config_path = dir.join("config.json");
    if !config_path.exists() {
        return Ok(None);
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
    Ok(model_type)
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
    }
}
