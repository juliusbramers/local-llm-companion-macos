use anyhow::{Context, Result, bail};
use local_llm_core::{
    Config, ControlRequest, ControlResponse, ModelProfile, ModelsRegistry, ProfileStore,
    classify_model_family,
};
use local_llm_service::control::send_control_request;
use owo_colors::OwoColorize;
use serde::Serialize;

use crate::cli::ProfileCommand;
use crate::commands::CommandContext;
use crate::ui;

#[derive(Debug, Serialize)]
struct ProfileActionOutput {
    action: String,
    profile: String,
    active_model: Option<String>,
    message: String,
}

pub async fn run(ctx: &CommandContext, cmd: ProfileCommand) -> Result<()> {
    match cmd {
        ProfileCommand::List => run_list(ctx),
        ProfileCommand::Show { name } => run_show(ctx, &name),
        ProfileCommand::Use { name } => run_use(ctx, &name).await,
        ProfileCommand::Save { name, description } => run_save(ctx, &name, description),
        ProfileCommand::Reset { name } => run_reset(ctx, &name),
        ProfileCommand::Delete { name } => run_delete(ctx, &name),
    }
}

fn run_list(ctx: &CommandContext) -> Result<()> {
    let store = ProfileStore::load(&ctx.paths.profiles_file())?;
    let cfg = Config::load_or_default(&ctx.paths.config_file())?;
    let profiles = store.list();

    if ctx.json {
        return ui::print_json(&profiles);
    }

    let mut table = ui::styled_table(&[
        "Profile",
        "Source",
        "Model",
        "Engine",
        "Context",
        "KV",
        "Description",
    ]);

    for p in profiles {
        let is_active = cfg.active_profile.as_deref() == Some(p.name.as_str());
        let name_col = if is_active {
            format!("* {}", p.name)
        } else {
            p.name.clone()
        };
        let source = if p.builtin { "built-in" } else { "custom" };
        let model = p.model_alias.as_deref().unwrap_or("-");
        table.add_row(vec![
            name_col,
            source.to_string(),
            model.to_string(),
            p.settings.engine.to_string(),
            p.settings.context_length.to_string(),
            p.settings.kv_scheme.to_string(),
            p.description,
        ]);
    }

    println!("{table}");
    Ok(())
}

fn run_show(ctx: &CommandContext, name: &str) -> Result<()> {
    let store = ProfileStore::load(&ctx.paths.profiles_file())?;
    let Some(profile) = store.get(name) else {
        bail!(
            "profile '{name}' not found (run `local-llm profile list` to see available profiles)"
        );
    };

    if ctx.json {
        return ui::print_json(&profile);
    }

    let mut table = ui::styled_table(&["Setting", "Value"]);
    table.add_row(vec!["Name", &profile.name]);
    table.add_row(vec![
        "Source",
        if profile.builtin {
            "built-in"
        } else {
            "custom / user override"
        },
    ]);
    table.add_row(vec!["Description", &profile.description]);
    table.add_row(vec![
        "Default Model",
        profile.model_alias.as_deref().unwrap_or("(none)"),
    ]);
    table.add_row(vec!["Engine", profile.settings.engine.as_str()]);
    table.add_row(vec![
        "Context Length",
        &profile.settings.context_length.to_string(),
    ]);
    table.add_row(vec!["Max Tokens", &profile.settings.max_tokens.to_string()]);
    table.add_row(vec!["KV Scheme", profile.settings.kv_scheme.as_str()]);
    table.add_row(vec!["Memory Guard", profile.settings.memory_guard.as_str()]);
    table.add_row(vec![
        "Memory Guard GB",
        &profile
            .settings
            .memory_guard_gb
            .map(|gb| format!("{gb:.1} GiB"))
            .unwrap_or_else(|| "auto".to_string()),
    ]);
    table.add_row(vec!["PLE Offload", profile.settings.ple_offload.as_str()]);
    table.add_row(vec![
        "Expert Residency",
        &profile
            .settings
            .expert_residency_pct
            .map(|pct| format!("{pct}%"))
            .unwrap_or_else(|| "auto".to_string()),
    ]);
    table.add_row(vec![
        "Hot Cache",
        &format!("{} MB", profile.settings.hot_cache_mb),
    ]);
    table.add_row(vec!["Thinking", profile.settings.thinking.as_str()]);
    table.add_row(vec![
        "Sampling",
        &format!(
            "temp={}, top_p={}, top_k={}, presence_penalty={}",
            profile.settings.temperature,
            profile.settings.top_p,
            profile
                .settings
                .top_k
                .map(|k| k.to_string())
                .unwrap_or_else(|| "none".to_string()),
            profile
                .settings
                .presence_penalty
                .map(|p| format!("{p:.2}"))
                .unwrap_or_else(|| "none".to_string()),
        ),
    ]);
    table.add_row(vec![
        "Draft Model",
        profile.settings.draft_model.as_deref().unwrap_or("none"),
    ]);

    println!("{table}");
    Ok(())
}

async fn run_use(ctx: &CommandContext, name: &str) -> Result<()> {
    ctx.paths.ensure_dirs()?;
    let store = ProfileStore::load(&ctx.paths.profiles_file())?;
    let Some(profile) = store.get(name) else {
        bail!(
            "profile '{name}' not found (run `local-llm profile list` to see available profiles)"
        );
    };

    let config_path = ctx.paths.config_file();
    let mut cfg = Config::load_or_default(&config_path)?;
    let registry = ModelsRegistry::load(&ctx.paths.models_file()).unwrap_or_default();

    // Reconcile target model: prefer profile's target model when installed, or current active model
    // if compatible; never silently apply incompatible KV/engine settings or flip trust_remote_code.
    let target_model = if let Some(alias) = &profile.model_alias {
        if registry.get(alias).is_some() {
            cfg.active_model = Some(alias.clone());
            alias.clone()
        } else if let Some(active) = &cfg.active_model {
            active.clone()
        } else {
            cfg.active_model = Some(alias.clone());
            alias.clone()
        }
    } else {
        cfg.active_model
            .clone()
            .unwrap_or_else(|| "default".to_string())
    };

    let mut reconciled_settings = profile.settings.clone();
    if let Some(installed) = registry.get(&target_model) {
        let (family, _) = if installed.family == local_llm_core::ModelFamily::Generic {
            classify_model_family(
                None,
                &installed.repo_id,
                &installed.id,
                installed.has_ple_tensors,
            )
        } else {
            (installed.family, installed.reasoning_capability)
        };
        reconciled_settings
            .validate_for_model(family, installed.native_context_length)
            .with_context(|| {
                format!(
                    "profile '{}' is incompatible with active model '{}'",
                    profile.name, installed.id
                )
            })?;
        // Preserve the installed model's explicit trust_remote_code consent.
        reconciled_settings.trust_remote_code = installed.trust_remote_code;
    }

    if reconciled_settings.engine == local_llm_core::EngineKind::Splash
        && reconciled_settings.draft_model.as_deref() == Some(local_llm_core::DFLASH2_QWEN4_DRAFT)
    {
        let _ = crate::commands::model::ensure_dflash2_draft(ctx).await?;
    }

    cfg.active_profile = Some(profile.name.clone());
    cfg.model_settings
        .insert(target_model.clone(), reconciled_settings);
    cfg.save(&config_path)
        .with_context(|| format!("failed to save {}", config_path.display()))?;

    let mut message = format!(
        "Applied profile '{}' to model '{}'. Run `local-llm restart` to apply engine changes.",
        profile.name, target_model
    );

    let sock_path = ctx.paths.control_socket();
    if sock_path.exists() {
        match send_control_request(
            &sock_path,
            &ControlRequest::SwitchModel {
                model_id: target_model.clone(),
            },
        )
        .await
        {
            Ok(ControlResponse::Ok { message: resp }) => {
                message = format!("Applied profile '{}' ({resp}).", profile.name);
            }
            Ok(ControlResponse::Error { message: err }) => {
                message = format!(
                    "Applied profile '{}' in config, but live reload failed ({err}). Run `local-llm restart`.",
                    profile.name
                );
            }
            Err(_) | Ok(_) => {}
        }
    }

    if ctx.json {
        return ui::print_json(&ProfileActionOutput {
            action: "use".to_string(),
            profile: profile.name,
            active_model: cfg.active_model,
            message,
        });
    }

    println!("{} {message}", "✓".green().bold());
    Ok(())
}

fn run_save(ctx: &CommandContext, name: &str, description: Option<String>) -> Result<()> {
    ctx.paths.ensure_dirs()?;
    let cfg = Config::load_or_default(&ctx.paths.config_file())?;
    let active_model = cfg.active_model.clone();
    let model_key = active_model.as_deref().unwrap_or("default");
    let settings = cfg.settings_for(model_key);

    let profiles_path = ctx.paths.profiles_file();
    let mut store = ProfileStore::load(&profiles_path)?;
    let profile = ModelProfile {
        name: name.to_string(),
        description: description.unwrap_or_else(|| {
            format!(
                "Custom profile saved from {} ({}, ctx {})",
                model_key, settings.engine, settings.context_length
            )
        }),
        builtin: false,
        model_alias: active_model.clone(),
        settings,
    };

    store.save(profile)?;
    store.save_to_disk(&profiles_path)?;

    let message = format!("Saved profile '{name}' to {}", profiles_path.display());
    if ctx.json {
        return ui::print_json(&ProfileActionOutput {
            action: "save".to_string(),
            profile: name.to_string(),
            active_model,
            message,
        });
    }

    println!("{} {message}", "✓".green().bold());
    Ok(())
}

fn run_reset(ctx: &CommandContext, name: &str) -> Result<()> {
    ctx.paths.ensure_dirs()?;
    let profiles_path = ctx.paths.profiles_file();
    let mut store = ProfileStore::load(&profiles_path)?;
    let restored = store.reset(name)?;
    store.save_to_disk(&profiles_path)?;

    let message = format!(
        "Restored built-in profile '{}' to factory defaults.",
        restored.name
    );
    if ctx.json {
        return ui::print_json(&ProfileActionOutput {
            action: "reset".to_string(),
            profile: restored.name,
            active_model: restored.model_alias,
            message,
        });
    }

    println!("{} {message}", "✓".green().bold());
    Ok(())
}

fn run_delete(ctx: &CommandContext, name: &str) -> Result<()> {
    ctx.paths.ensure_dirs()?;
    let profiles_path = ctx.paths.profiles_file();
    let mut store = ProfileStore::load(&profiles_path)?;
    store.delete(name)?;
    store.save_to_disk(&profiles_path)?;

    let message = format!("Deleted profile '{name}'.");
    if ctx.json {
        return ui::print_json(&ProfileActionOutput {
            action: "delete".to_string(),
            profile: name.to_string(),
            active_model: None,
            message,
        });
    }

    println!("{} {message}", "✓".green().bold());
    Ok(())
}
