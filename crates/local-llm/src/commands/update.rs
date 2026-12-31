use anyhow::{Context, Result};
use local_llm_core::{Config, ControlRequest, ControlResponse, OMLX_V0_8_9, RuntimeState};
use local_llm_macos::{ChipTier, probe_hardware};
use local_llm_service::control::send_control_request;
use local_llm_service::engines::{provision_omlx, provision_splash, select_splash_runtime};
use local_llm_service::updates::{UpdateCheckResult, UpdateComponent, UpdateManager};
use owo_colors::OwoColorize;
use serde::Serialize;

use crate::cli::{RollbackArgs, RollbackTarget, UpdateArgs, UpdateTarget};
use crate::commands::CommandContext;
use crate::ui;

const CLI_RELEASES_URL: &str =
    "https://github.com/juliusbramers/local-llm-companion-macos/releases";

#[derive(Debug, Serialize)]
struct UpdateRunOutput {
    check_only: bool,
    checks: Vec<UpdateCheckResult>,
    applied: Vec<String>,
}

#[derive(Debug, Serialize)]
struct RollbackOutput {
    component: UpdateComponent,
    restored_version: String,
    message: String,
}

pub async fn run_update(ctx: &CommandContext, args: UpdateArgs) -> Result<()> {
    ctx.paths.ensure_dirs()?;

    if let Some(recovered) = UpdateManager::recover_interrupted_journal(&ctx.paths)? {
        if !ctx.json {
            println!(
                "{} Recovered interrupted update journal for {} ({} -> {}).",
                "!".yellow().bold(),
                recovered.component,
                recovered.from_version.as_deref().unwrap_or("none"),
                recovered.to_version
            );
        }
    }

    let chip_tier = probe_hardware()
        .map(|hw| hw.chip_tier)
        .unwrap_or(ChipTier::M1M2);
    let (_splash_variant, pinned_splash) = select_splash_runtime(chip_tier);
    let state = RuntimeState::load(&ctx.paths.state_file())?;

    let mut checks = Vec::new();
    let include_cli = matches!(args.component, UpdateTarget::All | UpdateTarget::Cli);
    let include_omlx = matches!(args.component, UpdateTarget::All | UpdateTarget::Omlx);
    let include_splash = matches!(args.component, UpdateTarget::All | UpdateTarget::Splash);

    if include_cli {
        let current = env!("CARGO_PKG_VERSION").to_string();
        let (latest, update_available, download_url) =
            match UpdateManager::fetch_latest_stable_github_release(
                "juliusbramers/local-llm-companion-macos",
            )
            .await
            {
                Ok(Some((ver, url))) => {
                    let avail = ver != current;
                    (ver, avail, url)
                }
                _ => (current.clone(), false, CLI_RELEASES_URL.to_string()),
            };
        checks.push(UpdateCheckResult {
            component: UpdateComponent::Cli,
            current: Some(current),
            latest,
            update_available,
            download_url,
        });
    }

    if include_omlx {
        let current = state.active_omlx_version.clone();
        let update_available = current.as_deref() != Some(OMLX_V0_8_9.version);
        checks.push(UpdateCheckResult {
            component: UpdateComponent::Omlx,
            current,
            latest: OMLX_V0_8_9.version.to_string(),
            update_available,
            download_url: OMLX_V0_8_9.url.to_string(),
        });
    }

    if include_splash {
        let current = state.active_splash_version.clone();
        let update_available = current.as_deref() != Some(pinned_splash.version);
        checks.push(UpdateCheckResult {
            component: UpdateComponent::Splash,
            current,
            latest: pinned_splash.version.to_string(),
            update_available,
            download_url: pinned_splash.url.to_string(),
        });
    }

    let mut applied = Vec::new();
    if !args.check {
        if include_omlx && state.active_omlx_version.as_deref() != Some(OMLX_V0_8_9.version) {
            let msg = update_omlx_transactional(ctx).await?;
            applied.push(msg);
        }
        if include_splash && state.active_splash_version.as_deref() != Some(pinned_splash.version) {
            let msg = update_splash_transactional(ctx, chip_tier).await?;
            applied.push(msg);
        }
    }

    if ctx.json {
        return ui::print_json(&UpdateRunOutput {
            check_only: args.check,
            checks,
            applied,
        });
    }

    let mut table = ui::styled_table(&["Component", "Current", "Pinned / Target", "Status"]);
    for c in &checks {
        let status = if c.update_available {
            ui::warn_badge("update available")
        } else {
            ui::status_badge(true, "up to date", "")
        };
        table.add_row(vec![
            c.component.as_str().to_string(),
            c.current
                .clone()
                .unwrap_or_else(|| "not installed".to_string()),
            c.latest.clone(),
            status,
        ]);
    }
    println!("{table}");

    for msg in &applied {
        println!("{} {msg}", "✓".green().bold());
    }

    Ok(())
}

async fn update_omlx_transactional(ctx: &CommandContext) -> Result<String> {
    let state_path = ctx.paths.state_file();
    let initial = RuntimeState::load(&state_path)?;
    let from_ver = initial.active_omlx_version.clone();
    let to_ver = OMLX_V0_8_9.version;

    UpdateManager::begin_journal(&ctx.paths, UpdateComponent::Omlx, from_ver.clone(), to_ver)?;

    let (pb, cb) =
        ui::create_download_progress(&format!("oMLX v{to_ver}"), OMLX_V0_8_9.size_bytes, ctx.json);
    let provision_res = provision_omlx(&ctx.paths, &OMLX_V0_8_9, Some(cb)).await;
    pb.finish_and_clear();

    if let Err(err) = provision_res {
        let _ = UpdateManager::recover_interrupted_journal(&ctx.paths);
        return Err(err).context("oMLX staged provisioning failed; journal recovered");
    }

    UpdateManager::advance_journal(&ctx.paths, "staged")?;

    let mut next_state = RuntimeState::load(&state_path)?;
    next_state.previous_omlx_version = from_ver.clone();
    next_state.active_omlx_version = Some(to_ver.to_string());
    next_state.save(&state_path)?;
    UpdateManager::advance_journal(&ctx.paths, "activating")?;

    if let Err(err) = verify_candidate_runtime_smoke(ctx).await {
        let _ = UpdateManager::recover_interrupted_journal(&ctx.paths);
        return Err(err).context("smoke verification failed after oMLX activation; rolled back");
    }

    UpdateManager::commit_journal(&ctx.paths)?;
    Ok(format!("Updated oMLX to v{to_ver}"))
}

async fn update_splash_transactional(ctx: &CommandContext, chip_tier: ChipTier) -> Result<String> {
    let (_variant, pinned) = select_splash_runtime(chip_tier);
    let state_path = ctx.paths.state_file();
    let initial = RuntimeState::load(&state_path)?;
    let from_ver = initial.active_splash_version.clone();
    let to_ver = pinned.version;

    UpdateManager::begin_journal(
        &ctx.paths,
        UpdateComponent::Splash,
        from_ver.clone(),
        to_ver,
    )?;

    let (pb, cb) =
        ui::create_download_progress(&format!("Splash v{to_ver}"), pinned.size_bytes, ctx.json);
    let provision_res = provision_splash(&ctx.paths, chip_tier, Some(cb)).await;
    pb.finish_and_clear();

    let (variant, _wrapper) = match provision_res {
        Ok(ok) => ok,
        Err(err) => {
            let _ = UpdateManager::recover_interrupted_journal(&ctx.paths);
            return Err(err).context("Splash staged provisioning failed; journal recovered");
        }
    };

    UpdateManager::advance_journal(&ctx.paths, "staged")?;

    let mut next_state = RuntimeState::load(&state_path)?;
    next_state.previous_splash_version = from_ver.clone();
    next_state.previous_splash_variant = initial.splash_variant.clone();
    next_state.active_splash_version = Some(to_ver.to_string());
    next_state.splash_variant = Some(variant.clone());
    next_state.save(&state_path)?;
    UpdateManager::advance_journal(&ctx.paths, "activating")?;

    if let Err(err) = verify_candidate_runtime_smoke(ctx).await {
        let _ = UpdateManager::recover_interrupted_journal(&ctx.paths);
        return Err(err).context("smoke verification failed after Splash activation; rolled back");
    }

    UpdateManager::commit_journal(&ctx.paths)?;
    Ok(format!("Updated Splash ({variant}) to v{to_ver}"))
}

async fn verify_candidate_runtime_smoke(ctx: &CommandContext) -> Result<()> {
    let sock = ctx.paths.control_socket();
    if !sock.exists() {
        return Ok(());
    }
    // Reload the running supervisor's engine child with the newly staged runtime in state.json
    // so the smoke probe actually verifies the candidate runtime (not the old process).
    let cfg = Config::load_or_default(&ctx.paths.config_file())?;
    if let Some(active_model) = cfg.active_model {
        match send_control_request(
            &sock,
            &ControlRequest::SwitchModel {
                model_id: active_model,
            },
        )
        .await?
        {
            ControlResponse::Ok { .. } => return Ok(()),
            ControlResponse::Error { message } => {
                return Err(anyhow::anyhow!(
                    "candidate runtime reload/smoke probe failed: {message}"
                ));
            }
            other => {
                return Err(anyhow::anyhow!(
                    "unexpected control response during candidate reload: {other:?}"
                ));
            }
        }
    }
    match send_control_request(&sock, &ControlRequest::SmokeProbe).await? {
        ControlResponse::Ok { .. } => Ok(()),
        ControlResponse::Error { message } => Err(anyhow::anyhow!("smoke probe failed: {message}")),
        other => Err(anyhow::anyhow!("unexpected control response: {other:?}")),
    }
}

pub async fn run_rollback(ctx: &CommandContext, args: RollbackArgs) -> Result<()> {
    let component = match args.component {
        RollbackTarget::Omlx => UpdateComponent::Omlx,
        RollbackTarget::Splash => UpdateComponent::Splash,
        RollbackTarget::Cli => UpdateComponent::Cli,
    };

    let restored = UpdateManager::rollback_runtime(&ctx.paths, component)?;
    let message = format!(
        "Rolled back {component} to version '{restored}'. Run `local-llm restart` to activate."
    );

    if ctx.json {
        return ui::print_json(&RollbackOutput {
            component,
            restored_version: restored,
            message,
        });
    }

    println!("{} {message}", "✓".green().bold());
    Ok(())
}
