use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use local_llm_core::{
    Config, ControlRequest, ControlResponse, DFLASH2_QWEN4_DRAFT, EngineKind, InstalledModel,
    ModelFormat, ModelsRegistry, ProfileStore, classify_model_family, curated_catalog,
    find_catalog_entry, inspect_model_dir,
};
use local_llm_macos::probe_hardware;
use local_llm_service::control::send_control_request;
use local_llm_service::downloads::hf::DEFAULT_HF_BASE_URL;
use local_llm_service::downloads::{download_hf_model, parse_model_ref, resolve_hf_repo};
use owo_colors::OwoColorize;
use serde::Serialize;

use crate::cli::{ModelCommand, ModelListArgs, ModelPullArgs, ModelRemoveArgs, ModelUseArgs};
use crate::commands::CommandContext;
use crate::ui;

#[derive(Debug, Serialize)]
struct ModelListOutput {
    active_model: Option<String>,
    installed: Vec<InstalledModel>,
    catalog: Option<Vec<CatalogListItem>>,
}

#[derive(Debug, Serialize)]
struct CatalogListItem {
    alias: &'static str,
    repo_id: &'static str,
    format: ModelFormat,
    disk_gb: f32,
    resident_gb: f32,
    ram_fit: &'static str,
    trust_remote_code: bool,
    installed: bool,
    summary: &'static str,
}

#[derive(Debug, Serialize)]
struct ModelActionOutput {
    action: String,
    model_id: String,
    message: String,
}

pub async fn run(ctx: &CommandContext, cmd: ModelCommand) -> Result<()> {
    match cmd {
        ModelCommand::List(args) => run_list(ctx, args),
        ModelCommand::Pull(args) => run_pull(ctx, args).await,
        ModelCommand::Use(args) => run_use(ctx, args).await,
        ModelCommand::Remove(args) => run_remove(ctx, args),
    }
}

fn detected_ram_gb() -> u64 {
    probe_hardware()
        .map(|hw| ui::bytes_to_gib_u64(hw.physical_memory_bytes))
        .unwrap_or(32)
}

fn detected_working_set_bytes() -> Option<u64> {
    probe_hardware()
        .ok()
        .map(|hw| hw.recommended_max_working_set_bytes)
}

fn run_list(ctx: &CommandContext, args: ModelListArgs) -> Result<()> {
    let cfg = Config::load_or_default(&ctx.paths.config_file())?;
    let registry = ModelsRegistry::load(&ctx.paths.models_file())?;
    let ram_gb = detected_ram_gb();

    let installed: Vec<InstalledModel> = registry.list().into_iter().cloned().collect();
    let catalog_items = if args.all {
        Some(
            curated_catalog()
                .iter()
                .map(|entry| CatalogListItem {
                    alias: entry.alias,
                    repo_id: entry.repo_id,
                    format: entry.format,
                    disk_gb: entry.disk_gb,
                    resident_gb: entry.resident_gb,
                    ram_fit: ui::ram_fit_badge(entry, ram_gb),
                    trust_remote_code: entry.trust_remote_code,
                    installed: registry.get(entry.alias).is_some()
                        || registry.get(entry.repo_id).is_some(),
                    summary: entry.summary,
                })
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };

    if ctx.json {
        return ui::print_json(&ModelListOutput {
            active_model: cfg.active_model,
            installed,
            catalog: catalog_items,
        });
    }

    println!("{}", "Installed Models".bold().cyan());
    if installed.is_empty() {
        println!(
            "  {} No models installed yet. Run {} or {}.",
            "i".cyan(),
            "local-llm model pull".cyan(),
            "local-llm model list --all".cyan()
        );
    } else {
        let mut table =
            ui::styled_table(&["ID", "Repo", "Format", "Disk", "PLE Offload", "Remote Code"]);
        for m in &installed {
            let is_active = cfg.active_model.as_deref() == Some(m.id.as_str());
            let id_col = if is_active {
                format!("* {}", m.id)
            } else {
                m.id.clone()
            };
            let ple_col = if m.has_ple_tensors {
                format!("yes ({})", ui::format_bytes(m.ple_bytes))
            } else {
                "no".to_string()
            };
            table.add_row(vec![
                id_col,
                m.repo_id.clone(),
                m.format.as_str().to_string(),
                ui::format_bytes(m.total_bytes),
                ple_col,
                if m.trust_remote_code {
                    "opt-in".to_string()
                } else {
                    "no".to_string()
                },
            ]);
        }
        println!("{table}");
    }

    if let Some(items) = catalog_items {
        println!();
        println!(
            "{} (detected {ram_gb} GiB unified RAM)",
            "Curated Catalog".bold().cyan()
        );
        let mut cat_table = ui::styled_table(&[
            "Alias",
            "Repo",
            "Format",
            "Disk",
            "Resident",
            "RAM Fit",
            "Installed",
        ]);
        for item in items {
            let fit = match item.ram_fit {
                "Recommended" => format!("{}", "Recommended".green()),
                "Tight Fit" => format!("{}", "Tight Fit".yellow()),
                _ => format!("{}", "Exceeds RAM".red()),
            };
            cat_table.add_row(vec![
                item.alias.to_string(),
                item.repo_id.to_string(),
                item.format.as_str().to_string(),
                format!("{:.1} GB", item.disk_gb),
                format!("~{:.1} GB", item.resident_gb),
                fit,
                if item.installed { "yes" } else { "-" }.to_string(),
            ]);
        }
        println!("{cat_table}");
    }

    Ok(())
}

async fn run_pull(ctx: &CommandContext, args: ModelPullArgs) -> Result<()> {
    ctx.paths.ensure_dirs()?;

    let reference = match args.reference {
        Some(r) => r,
        None => {
            if !ctx.is_interactive() {
                bail!(
                    "missing model reference; pass an alias, `org/repo`, or Hugging Face URL (or run interactively)"
                );
            }
            prompt_for_model_ref()?
        }
    };

    let installed = pull_model_ref(ctx, &reference, args.trust_remote_code).await?;

    if ctx.json {
        return ui::print_json(&installed);
    }

    println!(
        "{} Installed model {} ({}) -> {}",
        "✓".green().bold(),
        installed.id.cyan().bold(),
        ui::format_bytes(installed.total_bytes),
        installed.local_dir.display()
    );
    if installed.has_ple_tensors {
        println!(
            "  {} Detected Qwen 4 PLE tensors ({}); PLE SSD offload will be enabled automatically.",
            "i".cyan(),
            ui::format_bytes(installed.ple_bytes)
        );
    }
    println!(
        "  Activate with: {}",
        format!("local-llm model use {}", installed.id).cyan()
    );

    Ok(())
}

pub fn prompt_for_model_ref() -> Result<String> {
    let ram_gb = detected_ram_gb();
    let mut selector = cliclack::select(format!(
        "Select a curated model (detected {ram_gb} GiB RAM) or paste any Hugging Face repo/URL"
    ));

    for entry in curated_catalog() {
        let fit = ui::ram_fit_badge(entry, ram_gb);
        let label = format!(
            "{} ({:.1} GB disk, ~{:.1} GB resident) [{}]",
            entry.alias, entry.disk_gb, entry.resident_gb, fit
        );
        selector = selector.item(entry.alias.to_string(), label, entry.summary);
    }
    selector = selector.item(
        "__custom__".to_string(),
        "Custom Hugging Face repo ID or URL...".to_string(),
        "Paste any `org/repo`, `org/repo:subdir`, or `https://huggingface.co/...` link",
    );

    let chosen = selector.interact()?;
    if chosen == "__custom__" {
        let pasted: String = cliclack::input("Enter Hugging Face repo ID or URL")
            .placeholder("mlx-community/Qwen4-35B-A3B-4bit-text")
            .validate(|input: &String| {
                if input.trim().is_empty() {
                    Err("Model reference cannot be empty")
                } else {
                    Ok(())
                }
            })
            .interact()?;
        Ok(pasted.trim().to_string())
    } else {
        Ok(chosen)
    }
}

/// Shared resumable download, RAM-fit check, `trust_remote_code` gate, PLE inspection,
/// and registry persistence used by both `local-llm model pull` and `local-llm init`.
pub async fn pull_model_ref(
    ctx: &CommandContext,
    reference: &str,
    allow_trust_remote_code: bool,
) -> Result<InstalledModel> {
    ctx.paths.ensure_dirs()?;

    let catalog_entry = find_catalog_entry(reference);
    let parsed = parse_model_ref(reference)
        .with_context(|| format!("invalid model reference '{reference}'"))?;

    let hf_client = Default::default();
    let plan = resolve_hf_repo(&hf_client, DEFAULT_HF_BASE_URL, &parsed)
        .await
        .with_context(|| {
            format!(
                "failed to resolve Hugging Face repository '{}'",
                parsed.repo_id
            )
        })?;

    // Check RAM fit against Metal recommendedMaxWorkingSetSize.
    if let Some(working_set) = detected_working_set_bytes() {
        let estimated_resident = if let Some(entry) = catalog_entry {
            (f64::from(entry.resident_gb) * 1024.0 * 1024.0 * 1024.0) as u64
        } else {
            plan.total_bytes
        };
        if estimated_resident > working_set && !ctx.json {
            println!(
                "{} Warning: estimated resident size ({}) exceeds Metal recommended working set ({}).",
                "!".yellow().bold(),
                ui::format_bytes(estimated_resident),
                ui::format_bytes(working_set)
            );
        }
    }

    // Security gate for `trust_remote_code` (never silently enabled).
    let needs_remote_code =
        plan.has_python_files || catalog_entry.is_some_and(|e| e.trust_remote_code);
    let trust_remote_code = if needs_remote_code {
        if allow_trust_remote_code {
            true
        } else if ctx.is_interactive() {
            let confirmed = cliclack::confirm(format!(
                "Repository '{}' contains custom Python code (`trust_remote_code`). Allow executing remote model code?",
                plan.repo_id
            ))
            .initial_value(false)
            .interact()?;
            if !confirmed {
                bail!("aborted download: `trust_remote_code` was declined by user");
            }
            true
        } else {
            bail!(
                "repository '{}' requires `trust_remote_code`; re-run with `--trust-remote-code` to opt in explicitly",
                plan.repo_id
            );
        }
    } else {
        false
    };

    let canonical_key = make_canonical_key(&plan.repo_id, plan.subdir.as_deref());
    let model_id = catalog_entry
        .map(|e| e.alias.to_string())
        .unwrap_or_else(|| default_model_id(&plan.repo_id, plan.subdir.as_deref()));

    let dest_dir = ctx.paths.models_store_dir().join(&canonical_key);
    let (pb, cb) = ui::create_download_progress(&model_id, plan.total_bytes, ctx.json);
    let dl_res =
        download_hf_model(&hf_client, DEFAULT_HF_BASE_URL, &plan, &dest_dir, Some(cb)).await;
    pb.finish_and_clear();
    dl_res.with_context(|| format!("failed downloading model '{}'", plan.repo_id))?;

    let format = catalog_entry.map(|e| e.format).unwrap_or_else(|| {
        if plan
            .files
            .iter()
            .any(|f| f.path.to_ascii_lowercase().ends_with(".gguf"))
        {
            ModelFormat::Gguf
        } else {
            ModelFormat::MlxSafetensors
        }
    });

    let (has_ple_tensors, ple_bytes, native_context_length, model_type) =
        match inspect_model_dir(&dest_dir) {
            Ok(info) => (
                info.has_ngram_embeddings || catalog_entry.is_some_and(|e| e.requires_ple_offload),
                info.ple_bytes,
                info.native_context_length,
                info.model_type,
            ),
            Err(_) => (
                catalog_entry.is_some_and(|e| e.requires_ple_offload),
                0,
                None,
                None,
            ),
        };
    let (family, reasoning_capability) = classify_model_family(
        model_type.as_deref(),
        &plan.repo_id,
        &model_id,
        has_ple_tensors,
    );

    let installed = InstalledModel {
        id: model_id,
        canonical_key,
        repo_id: plan.repo_id,
        revision: plan.revision,
        subdir: plan.subdir,
        format,
        local_dir: dest_dir,
        total_bytes: plan.total_bytes,
        has_ple_tensors,
        ple_bytes,
        trust_remote_code,
        family,
        native_context_length,
        reasoning_capability,
        installed_at: local_llm_core::generate_api_key().1.created_at,
    };

    let models_path = ctx.paths.models_file();
    let mut registry = ModelsRegistry::load(&models_path)?;
    registry.upsert(installed.clone());
    registry.save(&models_path)?;

    Ok(installed)
}

/// Ensures the official DFlash2 speculative draft model for Qwen 4 is downloaded into `drafts/`.
pub async fn ensure_dflash2_draft(ctx: &CommandContext) -> Result<PathBuf> {
    let canonical = DFLASH2_QWEN4_DRAFT.replace('/', "__");
    let dest_dir = ctx.paths.drafts_dir().join(&canonical);
    if dest_dir.join("config.json").is_file() {
        return Ok(dest_dir);
    }

    let parsed = parse_model_ref(DFLASH2_QWEN4_DRAFT)?;
    let hf_client = Default::default();
    let plan = resolve_hf_repo(&hf_client, DEFAULT_HF_BASE_URL, &parsed).await?;
    let (pb, cb) = ui::create_download_progress("DFlash2 draft", plan.total_bytes, ctx.json);
    let res = download_hf_model(&hf_client, DEFAULT_HF_BASE_URL, &plan, &dest_dir, Some(cb)).await;
    pb.finish_and_clear();
    res?;
    Ok(dest_dir)
}

async fn run_use(ctx: &CommandContext, args: ModelUseArgs) -> Result<()> {
    ctx.paths.ensure_dirs()?;
    let registry = ModelsRegistry::load(&ctx.paths.models_file())?;
    let installed = registry.get(&args.model).ok_or_else(|| {
        anyhow::anyhow!(
            "model '{}' is not installed (run `local-llm model list` or `local-llm model pull {}`)",
            args.model,
            args.model
        )
    })?;

    let config_path = ctx.paths.config_file();
    let mut cfg = Config::load_or_default(&config_path)?;
    cfg.active_model = Some(installed.id.clone());

    if let Some(profile_name) = &args.profile {
        let store = ProfileStore::load(&ctx.paths.profiles_file())?;
        let profile = store
            .get(profile_name)
            .ok_or_else(|| anyhow::anyhow!("profile '{profile_name}' not found"))?;
        let mut settings = profile.settings;
        settings.trust_remote_code = installed.trust_remote_code;
        if settings.engine == EngineKind::Splash
            && settings.draft_model.is_none()
            && installed.has_ple_tensors
        {
            settings.draft_model = Some(DFLASH2_QWEN4_DRAFT.to_string());
        }
        cfg.active_profile = Some(profile.name);
        cfg.model_settings.insert(installed.id.clone(), settings);
    } else if !cfg.model_settings.contains_key(&installed.id) {
        let mut settings = cfg.settings_for(&installed.id);
        settings.trust_remote_code = installed.trust_remote_code;
        if let Some(entry) =
            find_catalog_entry(&installed.id).or_else(|| find_catalog_entry(&installed.repo_id))
        {
            settings.engine = entry.default_engine;
            if settings.engine == EngineKind::Splash {
                settings.kv_scheme = local_llm_core::KvScheme::Int8;
                if let Some(draft) = entry.dflash2_draft {
                    settings.draft_model = Some(draft.to_string());
                }
            }
        }
        cfg.model_settings.insert(installed.id.clone(), settings);
    }

    cfg.save(&config_path)?;

    let mut message = format!("Active model set to '{}'.", installed.id);
    if !args.no_restart {
        let sock_path = ctx.paths.control_socket();
        if sock_path.exists() {
            match send_control_request(
                &sock_path,
                &ControlRequest::SwitchModel {
                    model_id: installed.id.clone(),
                },
            )
            .await
            {
                Ok(ControlResponse::Ok { message: resp }) => {
                    message = format!("{message} Notified running supervisor: {resp}.");
                }
                Ok(ControlResponse::Error { message: err }) => {
                    message = format!(
                        "{message} Supervisor returned error ({err}); run `local-llm restart`."
                    );
                }
                _ => {
                    message = format!("{message} Run `local-llm restart` to reload the engine.");
                }
            }
        }
    }

    if ctx.json {
        return ui::print_json(&ModelActionOutput {
            action: "use".to_string(),
            model_id: installed.id.clone(),
            message,
        });
    }

    println!("{} {message}", "✓".green().bold());
    Ok(())
}

fn run_remove(ctx: &CommandContext, args: ModelRemoveArgs) -> Result<()> {
    let config_path = ctx.paths.config_file();
    let models_path = ctx.paths.models_file();
    let cfg = Config::load_or_default(&config_path)?;
    let mut registry = ModelsRegistry::load(&models_path)?;

    let installed = registry
        .get(&args.model)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("model '{}' is not installed", args.model))?;

    let is_active = cfg.active_model.as_deref() == Some(installed.id.as_str());
    if is_active && !args.force {
        bail!(
            "refusing to remove currently active model '{}' (switch models first or pass `--force`)",
            installed.id
        );
    }

    if !args.yes && ctx.is_interactive() {
        let confirmed = cliclack::confirm(format!(
            "Remove model '{}' ({}) from {}?",
            installed.id,
            ui::format_bytes(installed.total_bytes),
            installed.local_dir.display()
        ))
        .initial_value(false)
        .interact()?;
        if !confirmed {
            println!("Cancelled.");
            return Ok(());
        }
    } else if !args.yes && !ctx.json {
        bail!(
            "pass `--yes` to confirm removing model '{}' in non-interactive mode",
            installed.id
        );
    }

    if installed.local_dir.exists() {
        fs::remove_dir_all(&installed.local_dir).with_context(|| {
            format!(
                "failed to delete model directory {}",
                installed.local_dir.display()
            )
        })?;
    }

    registry.remove(&installed.id);
    registry.save(&models_path)?;

    if is_active && args.force {
        let mut updated_cfg = cfg;
        updated_cfg.active_model = None;
        updated_cfg.save(&config_path)?;
    }

    let message = format!(
        "Removed model '{}' ({}).",
        installed.id,
        ui::format_bytes(installed.total_bytes)
    );
    if ctx.json {
        return ui::print_json(&ModelActionOutput {
            action: "remove".to_string(),
            model_id: installed.id,
            message,
        });
    }

    println!("{} {message}", "✓".green().bold());
    Ok(())
}

fn make_canonical_key(repo_id: &str, subdir: Option<&str>) -> String {
    let base = repo_id.replace('/', "__");
    match subdir {
        Some(sub) => format!("{base}__{}", sub.replace('/', "__")),
        None => base,
    }
}

fn default_model_id(repo_id: &str, subdir: Option<&str>) -> String {
    let repo_name = repo_id.rsplit('/').next().unwrap_or(repo_id);
    match subdir {
        Some(sub) => format!("{repo_name}-{sub}")
            .to_ascii_lowercase()
            .replace('/', "-"),
        None => repo_name.to_ascii_lowercase(),
    }
}
