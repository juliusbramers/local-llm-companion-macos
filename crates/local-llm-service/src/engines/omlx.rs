use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use local_llm_core::{
    AppPaths, Config, EngineKind, InstalledModel, KvScheme, MemoryGuard, ModelSettings,
    PinnedRuntime, PleOffloadMode, RuntimeState, ThinkingMode, ensure_private_dir, read_json,
    write_json_atomic,
};
use local_llm_macos::{extract_dmg_bundle, verify_app_bundle_signature};

use crate::downloads::{DownloadProgress, DownloadProgressFn, download_file_resumable};
use crate::engines::splash::splash_binary_name;
use crate::error::{ServiceError, ServiceResult};

/// Internal loopback credentials shared only between the local Rust gateway and oMLX.
///
/// Persisted with mode `0600` in `engine-data/internal-creds.json` and redacted in `Debug`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OmlxInternalCreds {
    pub admin_key: String,
    pub secret_key: String,
    pub inference_key: String,
}

impl fmt::Debug for OmlxInternalCreds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OmlxInternalCreds")
            .field("admin_key", &"[REDACTED]")
            .field("secret_key", &"[REDACTED]")
            .field("inference_key", &"[REDACTED]")
            .finish()
    }
}

impl OmlxInternalCreds {
    /// Loads existing internal oMLX credentials from `path`, or creates and persists fresh
    /// cryptographically random credentials with mode `0600`.
    pub fn load_or_create(path: &Path) -> ServiceResult<Self> {
        if path.exists() {
            let creds: Self = read_json(path)?;
            if creds.admin_key.is_empty()
                || creds.secret_key.is_empty()
                || creds.inference_key.is_empty()
            {
                return Err(ServiceError::Runtime(format!(
                    "internal oMLX credentials file '{}' contains empty keys",
                    path.display()
                )));
            }
            return Ok(creds);
        }

        let creds = Self {
            admin_key: generate_internal_secret("omlx-adm"),
            secret_key: generate_internal_secret("omlx-sec"),
            inference_key: generate_internal_secret("omlx-inf"),
        };
        write_json_atomic(path, &creds)?;
        Ok(creds)
    }
}

fn generate_internal_secret(prefix: &str) -> String {
    let mut bytes = [0u8; 32];
    rand::rng().fill_bytes(&mut bytes);
    format!("{prefix}-{}", hex::encode(bytes))
}

/// Complete, sanitized process launch specification for headless oMLX.
#[derive(Clone, PartialEq, Eq)]
pub struct OmlxLaunchPlan {
    pub cli_path: PathBuf,
    pub argv: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub engine_port: u16,
    pub internal_inference_key: String,
    pub active_model_alias: String,
    /// The model ID that oMLX itself discovers (directory name for MLX, GGUF stem for GGUF).
    pub upstream_model_id: String,
}

/// Infers the exact model identifier oMLX's `model_discovery` will register for `model`.
///
/// For MLX safetensors directories, oMLX uses the staged directory name (`model.id`).
/// For GGUF models, oMLX uses the `.gguf` filename stem with any `-00001-of-0000N` shard suffix stripped.
pub fn infer_omlx_model_name(model: &InstalledModel) -> String {
    if model.format != local_llm_core::ModelFormat::Gguf {
        return model.id.clone();
    }
    let Ok(entries) = fs::read_dir(&model.local_dir) else {
        return model.id.clone();
    };
    let mut gguf_names: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.to_ascii_lowercase().ends_with(".gguf").then_some(name)
        })
        .collect();
    gguf_names.sort();
    let Some(first) = gguf_names.first() else {
        return model.id.clone();
    };
    let stem = first
        .strip_suffix(".gguf")
        .or_else(|| first.strip_suffix(".GGUF"))
        .unwrap_or(first);
    strip_gguf_shard_suffix(stem).to_string()
}

fn strip_gguf_shard_suffix(stem: &str) -> &str {
    // Strip trailing `-00001-of-00002` style multi-shard suffix.
    if let Some((prefix, rest)) = stem.rsplit_once("-of-")
        && !rest.is_empty()
        && rest.bytes().all(|b| b.is_ascii_digit())
        && let Some((base, shard_idx)) = prefix.rsplit_once('-')
        && !shard_idx.is_empty()
        && shard_idx.bytes().all(|b| b.is_ascii_digit())
    {
        return base;
    }
    stem
}

impl fmt::Debug for OmlxLaunchPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OmlxLaunchPlan")
            .field("cli_path", &self.cli_path)
            .field("argv", &self.argv)
            .field("env", &self.env)
            .field("engine_port", &self.engine_port)
            .field("internal_inference_key", &"[REDACTED]")
            .field("active_model_alias", &self.active_model_alias)
            .finish()
    }
}

/// Stages a clean per-file symlink view in `active_dir/<model_alias>/` pointing into
/// `model_store_dir`, clearing any previous entries in `active_dir` so oMLX discovers
/// exclusively the single active model.
pub fn stage_active_model_view(
    active_dir: &Path,
    model_alias: &str,
    model_store_dir: &Path,
) -> ServiceResult<PathBuf> {
    if model_alias.is_empty()
        || model_alias == "."
        || model_alias == ".."
        || model_alias.contains('/')
        || model_alias.contains('\\')
        || model_alias.contains('\0')
    {
        return Err(ServiceError::Runtime(format!(
            "invalid active model alias '{model_alias}'"
        )));
    }

    if !model_store_dir.is_dir() {
        return Err(ServiceError::Runtime(format!(
            "model store directory '{}' does not exist",
            model_store_dir.display()
        )));
    }

    ensure_private_dir(active_dir)?;

    // Clear all previous entries in `active_dir` so stale models are never exposed to oMLX.
    for entry_res in fs::read_dir(active_dir)? {
        let entry = entry_res?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_dir() {
            fs::remove_dir_all(&path)?;
        } else {
            fs::remove_file(&path)?;
        }
    }

    let alias_dir = active_dir.join(model_alias);
    ensure_private_dir(&alias_dir)?;
    symlink_tree_files(model_store_dir, &alias_dir)?;

    Ok(alias_dir)
}

fn symlink_tree_files(src_dir: &Path, dst_dir: &Path) -> ServiceResult<()> {
    for entry_res in fs::read_dir(src_dir)? {
        let entry = entry_res?;
        let src_path = entry.path();
        let file_name = entry.file_name();
        let dst_path = dst_dir.join(&file_name);
        let meta = fs::symlink_metadata(&src_path)?;

        if meta.file_type().is_dir() {
            ensure_private_dir(&dst_path)?;
            symlink_tree_files(&src_path, &dst_path)?;
        } else {
            symlink(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

/// Renders oMLX v0.8.9 global `settings.json` (schema `"version": "1.0"`).
pub fn render_global_settings(
    config: &Config,
    settings: &ModelSettings,
    active_dir: &Path,
    creds: &OmlxInternalCreds,
    splash_path: Option<&Path>,
) -> Value {
    let active_dir_str = active_dir.to_string_lossy().into_owned();
    let prefill_memory_guard = !matches!(settings.memory_guard, MemoryGuard::Off);
    let splash_kv_format = match settings.kv_scheme {
        KvScheme::Nvfp4 => "nvfp4",
        KvScheme::Bf16 => "bf16",
        KvScheme::Affine8 | KvScheme::Affine4 | KvScheme::Turboquant | KvScheme::Int8 => "int8",
    };

    let hot_cache_max_size = if settings.hot_cache_mb > 0 {
        format!("{}MB", settings.hot_cache_mb)
    } else {
        "0".to_string()
    };
    let cache_enabled = settings.ssd_prefix_cache || settings.hot_cache_mb > 0;

    json!({
        "version": "1.0",
        "server": {
            "host": "127.0.0.1",
            "port": config.engine_port,
        },
        "model": {
            "model_dirs": [active_dir_str],
            "model_dir": active_dir.to_string_lossy().into_owned(),
        },
        "memory": {
            "prefill_memory_guard": prefill_memory_guard,
            "memory_guard_tier": settings.memory_guard.as_str(),
            "memory_guard_custom_ceiling_gb": settings.memory_guard_gb.unwrap_or(0.0),
        },
        "scheduler": {
            "max_concurrent_requests": config.max_concurrent_requests,
        },
        "cache": {
            "hot_cache_max_size": hot_cache_max_size,
            "enabled": cache_enabled,
        },
        "auth": {
            "api_key": creds.admin_key,
            "secret_key": creds.secret_key,
            "sub_keys": [
                {
                    "key": creds.inference_key,
                    "name": "local-llm-gateway",
                    "role": "inference",
                }
            ],
            "skip_api_key_verification": false,
            "allow_unauthenticated_inference": false,
        },
        "huggingface": {
            "hf_cache_enabled": false,
        },
        "integrations": {
            "splash_path": splash_path.map(|p| p.to_string_lossy().into_owned()),
            "splash_kv_format": splash_kv_format,
            "splash_activations": "bf16",
            "splash_max_memory_gb": settings.memory_guard_gb,
            "splash_ane_prefill": true,
        },
    })
}

/// Renders oMLX v0.8.7 `model_settings.json` (schema `"version": 4` integer).
pub fn render_model_settings(
    alias: &str,
    settings: &ModelSettings,
    has_ple: bool,
    draft_dir: Option<&Path>,
) -> Value {
    let qwen4_ple_ssd_offload = match settings.ple_offload {
        PleOffloadMode::On => true,
        PleOffloadMode::Off => false,
        PleOffloadMode::Auto => has_ple,
    };

    let moe_expert_offload_enabled = settings.expert_residency_pct.is_some_and(|pct| pct < 100);
    let moe_expert_offload_resident_fraction = settings
        .expert_residency_pct
        .map(|pct| f64::from(pct) / 100.0)
        .unwrap_or(0.25);

    let (turboquant_kv_enabled, turboquant_kv_scheme, turboquant_kv_bits) = match settings.kv_scheme
    {
        KvScheme::Affine8 => (true, "affine8", 8u32),
        KvScheme::Affine4 => (true, "affine4", 4u32),
        KvScheme::Turboquant => (true, "turboquant", 4u32),
        // Splash-only or uncompressed schemes must still emit valid native TurboQuant fields
        // because oMLX v0.8.7 validates `turboquant_kv_scheme` even when disabled.
        KvScheme::Int8 | KvScheme::Nvfp4 | KvScheme::Bf16 => (false, "turboquant", 4u32),
    };

    let enable_thinking = matches!(settings.thinking, ThinkingMode::Auto);
    let external_engine: Option<&str> = match settings.engine {
        EngineKind::Splash => Some("splash"),
        EngineKind::Omlx => None,
    };
    let dflash_draft_model = if settings.engine == EngineKind::Splash {
        draft_dir.map(|p| p.to_string_lossy().into_owned())
    } else {
        None
    };

    let mut model_entry = serde_json::Map::new();
    model_entry.insert(
        "max_context_window".to_string(),
        json!(settings.context_length),
    );
    model_entry.insert("max_tokens".to_string(), json!(settings.max_tokens));
    model_entry.insert("is_pinned".to_string(), json!(true));
    model_entry.insert("is_default".to_string(), json!(true));
    model_entry.insert(
        "trust_remote_code".to_string(),
        json!(settings.trust_remote_code),
    );
    model_entry.insert(
        "qwen4_ple_ssd_offload".to_string(),
        json!(qwen4_ple_ssd_offload),
    );
    model_entry.insert(
        "moe_expert_offload_enabled".to_string(),
        json!(moe_expert_offload_enabled),
    );
    model_entry.insert(
        "moe_expert_offload_resident_fraction".to_string(),
        json!(moe_expert_offload_resident_fraction),
    );
    model_entry.insert(
        "turboquant_kv_enabled".to_string(),
        json!(turboquant_kv_enabled),
    );
    model_entry.insert(
        "turboquant_kv_scheme".to_string(),
        json!(turboquant_kv_scheme),
    );
    model_entry.insert("turboquant_kv_bits".to_string(), json!(turboquant_kv_bits));
    model_entry.insert("enable_thinking".to_string(), json!(enable_thinking));
    model_entry.insert("temperature".to_string(), json!(settings.temperature));
    model_entry.insert("top_p".to_string(), json!(settings.top_p));
    model_entry.insert("top_k".to_string(), json!(settings.top_k));
    model_entry.insert(
        "presence_penalty".to_string(),
        json!(settings.presence_penalty),
    );
    model_entry.insert("external_engine".to_string(), json!(external_engine));
    model_entry.insert("dflash_draft_model".to_string(), json!(dflash_draft_model));
    if let Some(step_size) = settings.prefill_step_size {
        model_entry.insert("prefill_step_size".to_string(), json!(step_size));
    }

    let mut models_map = serde_json::Map::new();
    models_map.insert(alias.to_string(), Value::Object(model_entry));

    json!({
        "version": 4,
        "models": Value::Object(models_map),
    })
}

/// Writes oMLX settings, stages the active model symlink view, and builds the
/// sanitized headless launch plan.
pub fn build_launch_plan(
    paths: &AppPaths,
    config: &Config,
    model: &InstalledModel,
    settings: &ModelSettings,
    runtime_state: &RuntimeState,
    draft_dir: Option<&Path>,
) -> ServiceResult<OmlxLaunchPlan> {
    config.validate()?;
    let warnings = settings.validate_for_model(model.family, model.native_context_length)?;
    for warning in warnings {
        tracing::warn!(model = %model.id, "{warning}");
    }

    let omlx_version = runtime_state
        .active_omlx_version
        .as_deref()
        .ok_or_else(|| {
            ServiceError::Runtime(
                "no active oMLX runtime is installed; run `local-llm init` or `local-llm update`"
                    .to_string(),
            )
        })?;
    let omlx_dir = paths.omlx_runtime_dir(omlx_version);
    let cli_path = locate_omlx_cli(&omlx_dir);

    let splash_path = match settings.engine {
        EngineKind::Splash => {
            let splash_ver = runtime_state
                .active_splash_version
                .as_deref()
                .ok_or_else(|| {
                    ServiceError::Runtime(
                        "model settings request Splash engine, but no Splash runtime is installed"
                            .to_string(),
                    )
                })?;
            let variant = runtime_state.splash_variant.as_deref().unwrap_or("m1");
            let bin_name = splash_binary_name(variant);
            let wrapper = paths
                .splash_runtime_dir(splash_ver)
                .join("bin")
                .join(bin_name);
            Some(wrapper)
        }
        EngineKind::Omlx => runtime_state
            .active_splash_version
            .as_deref()
            .map(|splash_ver| {
                let variant = runtime_state.splash_variant.as_deref().unwrap_or("m1");
                paths
                    .splash_runtime_dir(splash_ver)
                    .join("bin")
                    .join(splash_binary_name(variant))
            })
            .filter(|p| p.exists()),
    };

    let engine_data_dir = paths.engine_data_dir();
    let isolated_home = engine_data_dir.join("home");
    let isolated_tmp = engine_data_dir.join("tmp");
    ensure_private_dir(&engine_data_dir)?;
    ensure_private_dir(&isolated_home)?;
    ensure_private_dir(&isolated_tmp)?;

    let creds = OmlxInternalCreds::load_or_create(&engine_data_dir.join("internal-creds.json"))?;

    let active_dir = paths.active_dir();
    stage_active_model_view(&active_dir, &model.id, &model.local_dir)?;

    let global_settings = render_global_settings(
        config,
        settings,
        &active_dir,
        &creds,
        splash_path.as_deref(),
    );
    write_json_atomic(&engine_data_dir.join("settings.json"), &global_settings)?;

    let upstream_model_id = infer_omlx_model_name(model);
    let model_settings = render_model_settings(
        &upstream_model_id,
        settings,
        model.has_ple_tensors,
        draft_dir,
    );
    write_json_atomic(
        &engine_data_dir.join("model_settings.json"),
        &model_settings,
    )?;

    let mut env = BTreeMap::new();
    env.insert(
        "HOME".to_string(),
        isolated_home.to_string_lossy().into_owned(),
    );
    env.insert(
        "TMPDIR".to_string(),
        isolated_tmp.to_string_lossy().into_owned(),
    );
    env.insert(
        "PATH".to_string(),
        "/usr/bin:/bin:/usr/sbin:/sbin".to_string(),
    );
    env.insert("HF_HUB_OFFLINE".to_string(), "1".to_string());
    env.insert("TRANSFORMERS_OFFLINE".to_string(), "1".to_string());
    env.insert("DO_NOT_TRACK".to_string(), "1".to_string());
    env.insert("PYTHONNOUSERSITE".to_string(), "1".to_string());

    let argv = vec![
        "serve".to_string(),
        "--headless".to_string(),
        "--base-path".to_string(),
        engine_data_dir.to_string_lossy().into_owned(),
        "--model-dir".to_string(),
        active_dir.to_string_lossy().into_owned(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        config.engine_port.to_string(),
        "--no-hf-cache".to_string(),
    ];

    Ok(OmlxLaunchPlan {
        cli_path,
        argv,
        env,
        engine_port: config.engine_port,
        internal_inference_key: creds.inference_key,
        active_model_alias: model.id.clone(),
        upstream_model_id,
    })
}

fn locate_omlx_cli(runtime_dir: &Path) -> PathBuf {
    let candidates = [
        runtime_dir.join("oMLX.app/Contents/MacOS/omlx-cli"),
        runtime_dir.join("oMLX.app/Contents/Resources/bin/omlx-cli"),
        runtime_dir.join("bin/omlx-cli"),
    ];
    for candidate in &candidates {
        if candidate.is_file() {
            return candidate.clone();
        }
    }
    candidates[0].clone()
}

/// Downloads, SHA-256 verifies, extracts, and `codesign`-verifies a pinned oMLX DMG,
/// returning the path to `omlx-cli`.
pub async fn provision_omlx(
    paths: &AppPaths,
    pinned: &PinnedRuntime,
    progress: Option<DownloadProgressFn>,
) -> ServiceResult<PathBuf> {
    let downloads_dir = paths.downloads_cache_dir();
    ensure_private_dir(&downloads_dir)?;

    let dmg_path = downloads_dir.join(pinned.filename);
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
        &dmg_path,
        Some(pinned.size_bytes),
        Some(pinned.sha256),
        cb_ref,
    )
    .await?;

    let runtime_dir = paths.omlx_runtime_dir(pinned.version);
    ensure_private_dir(&runtime_dir)?;

    let app_bundle = extract_dmg_bundle(&dmg_path, "oMLX.app", &runtime_dir)?;

    if let (Some(expected_id), Some(expected_team)) =
        (pinned.codesign_identifier, pinned.codesign_team_id)
    {
        verify_app_bundle_signature(&app_bundle, expected_id, expected_team)?;
    }

    let cli_path = locate_omlx_cli(&runtime_dir);
    if !cli_path.is_file() {
        return Err(ServiceError::Runtime(format!(
            "extracted oMLX bundle '{}' is missing `omlx-cli` at '{}'",
            app_bundle.display(),
            cli_path.display()
        )));
    }

    Ok(cli_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use local_llm_core::ModelFormat;
    use tempfile::tempdir;

    #[test]
    fn internal_creds_persist_and_redact_debug() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("internal-creds.json");

        let created = OmlxInternalCreds::load_or_create(&path).expect("create creds");
        assert!(created.admin_key.starts_with("omlx-adm-"));
        assert!(created.secret_key.starts_with("omlx-sec-"));
        assert!(created.inference_key.starts_with("omlx-inf-"));

        let reloaded = OmlxInternalCreds::load_or_create(&path).expect("reload creds");
        assert_eq!(created, reloaded);

        let dbg = format!("{created:?}");
        assert!(!dbg.contains(&created.admin_key));
        assert!(!dbg.contains(&created.secret_key));
        assert!(!dbg.contains(&created.inference_key));
        assert!(dbg.contains("[REDACTED]"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).expect("meta").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn render_global_settings_schema_v1_0() {
        let cfg = Config::default();
        let settings = ModelSettings {
            memory_guard: MemoryGuard::Balanced,
            memory_guard_gb: Some(22.5),
            hot_cache_mb: 1024,
            kv_scheme: KvScheme::Nvfp4,
            ..ModelSettings::default()
        };
        let creds = OmlxInternalCreds {
            admin_key: "adm-k".to_string(),
            secret_key: "sec-k".to_string(),
            inference_key: "inf-k".to_string(),
        };

        let rendered = render_global_settings(
            &cfg,
            &settings,
            Path::new("/tmp/active"),
            &creds,
            Some(Path::new("/tmp/runtimes/splash/1.8.2-m1.1/bin/splash-m1")),
        );

        assert_eq!(rendered["version"], "1.0");
        assert_eq!(rendered["server"]["host"], "127.0.0.1");
        assert_eq!(rendered["server"]["port"], 8788);
        assert_eq!(rendered["model"]["model_dir"], "/tmp/active");
        assert_eq!(rendered["model"]["model_dirs"][0], "/tmp/active");
        assert_eq!(rendered["memory"]["prefill_memory_guard"], true);
        assert_eq!(rendered["memory"]["memory_guard_tier"], "balanced");
        assert_eq!(rendered["memory"]["memory_guard_custom_ceiling_gb"], 22.5);
        assert_eq!(rendered["scheduler"]["max_concurrent_requests"], 1);
        assert_eq!(rendered["cache"]["hot_cache_max_size"], "1024MB");
        assert_eq!(rendered["cache"]["enabled"], true);
        assert_eq!(rendered["auth"]["api_key"], "adm-k");
        assert_eq!(rendered["auth"]["secret_key"], "sec-k");
        assert_eq!(rendered["auth"]["sub_keys"][0]["key"], "inf-k");
        assert_eq!(rendered["auth"]["skip_api_key_verification"], false);
        assert_eq!(rendered["auth"]["allow_unauthenticated_inference"], false);
        assert_eq!(rendered["huggingface"]["hf_cache_enabled"], false);
        assert_eq!(
            rendered["integrations"]["splash_path"],
            "/tmp/runtimes/splash/1.8.2-m1.1/bin/splash-m1"
        );
        assert_eq!(rendered["integrations"]["splash_kv_format"], "nvfp4");
        assert_eq!(rendered["integrations"]["splash_activations"], "bf16");
        assert_eq!(rendered["integrations"]["splash_max_memory_gb"], 22.5);
        assert_eq!(rendered["integrations"]["splash_ane_prefill"], true);

        // Decoupled SSD prefix cache: 0 MB RAM hot cache with ssd_prefix_cache = true keeps cache.enabled = true.
        let ssd_only = ModelSettings {
            hot_cache_mb: 0,
            ssd_prefix_cache: true,
            ..ModelSettings::default()
        };
        let rendered_ssd =
            render_global_settings(&cfg, &ssd_only, Path::new("/tmp/active"), &creds, None);
        assert_eq!(rendered_ssd["cache"]["hot_cache_max_size"], "0");
        assert_eq!(rendered_ssd["cache"]["enabled"], true);

        let cache_off = ModelSettings {
            hot_cache_mb: 0,
            ssd_prefix_cache: false,
            ..ModelSettings::default()
        };
        let rendered_off =
            render_global_settings(&cfg, &cache_off, Path::new("/tmp/active"), &creds, None);
        assert_eq!(rendered_off["cache"]["enabled"], false);
    }

    #[test]
    fn render_model_settings_schema_v4_native_and_splash() {
        let native_settings = ModelSettings {
            engine: EngineKind::Omlx,
            context_length: 65_536,
            max_tokens: 8_192,
            kv_scheme: KvScheme::Affine8,
            ple_offload: PleOffloadMode::Auto,
            expert_residency_pct: Some(70),
            prefill_step_size: Some(512),
            thinking: ThinkingMode::Off,
            trust_remote_code: false,
            ..ModelSettings::default()
        };

        let native_json = render_model_settings("qwen4-4bit", &native_settings, true, None);
        assert_eq!(native_json["version"], 4);
        let entry = &native_json["models"]["qwen4-4bit"];
        assert_eq!(entry["max_context_window"], 65_536);
        assert_eq!(entry["max_tokens"], 8_192);
        assert_eq!(entry["prefill_step_size"], 512);
        assert_eq!(entry["is_pinned"], true);
        assert_eq!(entry["is_default"], true);
        assert_eq!(entry["trust_remote_code"], false);
        assert_eq!(entry["qwen4_ple_ssd_offload"], true);
        assert_eq!(entry["moe_expert_offload_enabled"], true);
        assert_eq!(entry["moe_expert_offload_resident_fraction"], 0.7);
        assert_eq!(entry["turboquant_kv_enabled"], true);
        assert_eq!(entry["turboquant_kv_scheme"], "affine8");
        assert_eq!(entry["turboquant_kv_bits"], 8);
        assert_eq!(entry["enable_thinking"], false);
        assert!(entry["external_engine"].is_null());
        assert!(entry["dflash_draft_model"].is_null());

        let splash_settings = ModelSettings {
            engine: EngineKind::Splash,
            thinking: ThinkingMode::Auto,
            ple_offload: PleOffloadMode::Off,
            expert_residency_pct: Some(100),
            ..ModelSettings::default()
        };
        let draft = Path::new("/tmp/drafts/Qwen4-35B-A3B-DFlash2");
        let splash_json =
            render_model_settings("qwen4-gguf-q4", &splash_settings, true, Some(draft));
        assert_eq!(splash_json["version"], 4);
        let sp = &splash_json["models"]["qwen4-gguf-q4"];
        assert_eq!(sp["qwen4_ple_ssd_offload"], false);
        assert_eq!(sp["moe_expert_offload_enabled"], false);
        assert_eq!(sp["moe_expert_offload_resident_fraction"], 1.0);
        assert_eq!(sp["enable_thinking"], true);
        assert_eq!(sp["external_engine"], "splash");
        assert_eq!(
            sp["dflash_draft_model"],
            "/tmp/drafts/Qwen4-35B-A3B-DFlash2"
        );
    }

    #[test]
    fn stage_active_model_view_clears_old_entries_and_symlinks_files() {
        let dir = tempdir().expect("tempdir");
        let active_dir = dir.path().join("active");
        let store_a = dir.path().join("store/model-a");
        let store_b = dir.path().join("store/model-b");
        fs::create_dir_all(&store_a).expect("mkdir a");
        fs::create_dir_all(store_b.join("sub")).expect("mkdir b");
        fs::write(store_a.join("config.json"), b"{}").expect("write a");
        fs::write(store_b.join("config.json"), b"{}").expect("write b");
        fs::write(store_b.join("sub/weights.safetensors"), b"data").expect("write b sub");

        let staged_a = stage_active_model_view(&active_dir, "model-a", &store_a).expect("stage a");
        assert!(staged_a.join("config.json").is_symlink());

        let staged_b = stage_active_model_view(&active_dir, "model-b", &store_b).expect("stage b");
        assert!(!active_dir.join("model-a").exists());
        assert!(staged_b.join("config.json").is_symlink());
        assert!(staged_b.join("sub/weights.safetensors").is_symlink());
        assert_eq!(
            fs::read_link(staged_b.join("config.json")).expect("readlink"),
            store_b.join("config.json")
        );
    }

    #[test]
    fn build_launch_plan_writes_configs_and_sanitizes_env() {
        let root = tempdir().expect("tempdir");
        let paths = AppPaths::from_roots(
            root.path().join("app-support"),
            root.path().join("logs"),
            root.path().join("caches"),
            root.path().join("launch-agents"),
        );
        paths.ensure_dirs().expect("ensure_dirs");

        let model_dir = paths.models_store_dir().join("qwen4-4bit");
        fs::create_dir_all(&model_dir).expect("mkdir model");
        fs::write(model_dir.join("config.json"), b"{}").expect("write config");

        let model = InstalledModel {
            id: "qwen4-4bit".to_string(),
            canonical_key: "mlx-community__Qwen4-35B-A3B-4bit-text".to_string(),
            repo_id: "mlx-community/Qwen4-35B-A3B-4bit-text".to_string(),
            revision: "abc123".to_string(),
            subdir: None,
            format: ModelFormat::MlxSafetensors,
            local_dir: model_dir,
            total_bytes: 100,
            has_ple_tensors: true,
            ple_bytes: 40,
            trust_remote_code: false,
            family: local_llm_core::ModelFamily::Qwen4,
            native_context_length: Some(262_144),
            reasoning_capability: local_llm_core::ReasoningCapability::Qwen4Enum,
            installed_at: Utc::now(),
        };

        let runtime_state = RuntimeState {
            active_omlx_version: Some("0.8.7".to_string()),
            ..RuntimeState::default()
        };

        let cfg = Config::default();
        let settings = ModelSettings::default();
        let plan = build_launch_plan(&paths, &cfg, &model, &settings, &runtime_state, None)
            .expect("build plan");

        assert_eq!(plan.engine_port, 8788);
        assert_eq!(plan.active_model_alias, "qwen4-4bit");
        assert!(plan.argv.contains(&"--headless".to_string()));
        assert!(plan.argv.contains(&"--no-hf-cache".to_string()));
        assert_eq!(
            plan.env.get("HF_HUB_OFFLINE").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            plan.env.get("TRANSFORMERS_OFFLINE").map(String::as_str),
            Some("1")
        );
        assert_eq!(plan.env.get("DO_NOT_TRACK").map(String::as_str), Some("1"));
        assert_eq!(
            plan.env.get("PYTHONNOUSERSITE").map(String::as_str),
            Some("1")
        );
        assert!(paths.engine_data_dir().join("settings.json").is_file());
        assert!(
            paths
                .engine_data_dir()
                .join("model_settings.json")
                .is_file()
        );
        assert!(
            paths
                .active_dir()
                .join("qwen4-4bit/config.json")
                .is_symlink()
        );
    }
}
