use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use local_llm_core::{ControlRequest, ControlResponse, LAUNCH_AGENT_LABEL, ServiceStatusSnapshot};
use local_llm_macos::{
    LaunchAgentConfig, bootout, bootstrap, install_plist, is_loaded, kickstart, uninstall_plist,
};
use local_llm_service::control::send_control_request;
use owo_colors::OwoColorize;
use serde::Serialize;

use crate::cli::{LogsArgs, ServiceCommand, ServiceInstallArgs, StatusArgs};
use crate::commands::CommandContext;
use crate::ui;

#[derive(Debug, Serialize)]
struct ServiceActionOutput {
    action: String,
    label: String,
    plist_path: String,
    loaded: bool,
    message: String,
}

#[derive(Debug, Serialize)]
struct StatusOutput {
    running: bool,
    launch_agent_installed: bool,
    launch_agent_loaded: bool,
    snapshot: Option<ServiceStatusSnapshot>,
    smoke_probe: Option<String>,
}

pub fn build_launch_agent_config(
    ctx: &CommandContext,
    use_caffeinate: bool,
) -> Result<LaunchAgentConfig> {
    let exe =
        std::env::current_exe().context("failed to resolve current `local-llm` executable path")?;
    let mut env = BTreeMap::new();
    env.insert(
        "PATH".to_string(),
        "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin".to_string(),
    );
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        env.insert("HOME".to_string(), home);
    }

    Ok(LaunchAgentConfig {
        label: LAUNCH_AGENT_LABEL.to_string(),
        program: exe,
        args: vec!["serve".to_string()],
        stdout_log: ctx.paths.gateway_log(),
        stderr_log: ctx.paths.gateway_log(),
        env,
        keep_alive: true,
        throttle_interval: 30,
        process_type: "Standard".to_string(),
        use_caffeinate,
    })
}

pub async fn run_service(ctx: &CommandContext, cmd: ServiceCommand) -> Result<()> {
    match cmd {
        ServiceCommand::Install(args) => run_service_install(ctx, args),
        ServiceCommand::Uninstall => run_service_uninstall(ctx).await,
        ServiceCommand::Status => run_service_status(ctx),
    }
}

/// Installs the LaunchAgent plist without printing CLI output (used by `init`).
pub fn install_service_quiet(ctx: &CommandContext) -> Result<()> {
    ctx.paths.ensure_dirs()?;
    let plist_path = ctx.paths.launch_agent_plist();
    let cfg = build_launch_agent_config(ctx, false)?;
    install_plist(&plist_path, &cfg)
        .with_context(|| format!("failed to install LaunchAgent at {}", plist_path.display()))?;
    Ok(())
}

/// Starts or reloads the LaunchAgent without printing CLI output (used by `init`).
pub async fn start_service_quiet(ctx: &CommandContext) -> Result<()> {
    let plist_path = ctx.paths.launch_agent_plist();
    if !plist_path.is_file() {
        install_service_quiet(ctx)?;
    }
    if is_loaded(LAUNCH_AGENT_LABEL).unwrap_or(false) {
        kickstart(LAUNCH_AGENT_LABEL)
            .context("failed to start already-loaded LaunchAgent via launchctl kickstart")?;
    } else {
        bootstrap(&plist_path)
            .with_context(|| format!("failed to load LaunchAgent {}", plist_path.display()))?;
    }
    Ok(())
}

pub fn run_service_install(ctx: &CommandContext, args: ServiceInstallArgs) -> Result<()> {
    ctx.paths.ensure_dirs()?;
    let plist_path = ctx.paths.launch_agent_plist();
    // Daemon holds native IOKit IOPMAssertion; caffeinate wrapper is opt-out / off by default.
    let _ = args.no_caffeinate;
    let cfg = build_launch_agent_config(ctx, false)?;
    install_plist(&plist_path, &cfg)
        .with_context(|| format!("failed to install LaunchAgent at {}", plist_path.display()))?;

    let loaded = is_loaded(LAUNCH_AGENT_LABEL).unwrap_or(false);
    let message = format!(
        "Installed LaunchAgent plist at {} (caffeinate: {}). Run `local-llm start` to launch.",
        plist_path.display(),
        if cfg.use_caffeinate { "on" } else { "off" }
    );

    if ctx.json {
        return ui::print_json(&ServiceActionOutput {
            action: "install".to_string(),
            label: LAUNCH_AGENT_LABEL.to_string(),
            plist_path: plist_path.display().to_string(),
            loaded,
            message,
        });
    }

    println!("{} {message}", "✓".green().bold());
    Ok(())
}

async fn run_service_uninstall(ctx: &CommandContext) -> Result<()> {
    let plist_path = ctx.paths.launch_agent_plist();
    let _ = try_graceful_shutdown(ctx).await;

    if is_loaded(LAUNCH_AGENT_LABEL).unwrap_or(false) {
        let _ = bootout(LAUNCH_AGENT_LABEL);
    }
    uninstall_plist(&plist_path)
        .with_context(|| format!("failed to remove LaunchAgent at {}", plist_path.display()))?;

    let message = format!(
        "Uninstalled LaunchAgent {} ({}).",
        LAUNCH_AGENT_LABEL,
        plist_path.display()
    );
    if ctx.json {
        return ui::print_json(&ServiceActionOutput {
            action: "uninstall".to_string(),
            label: LAUNCH_AGENT_LABEL.to_string(),
            plist_path: plist_path.display().to_string(),
            loaded: false,
            message,
        });
    }

    println!("{} {message}", "✓".green().bold());
    Ok(())
}

fn run_service_status(ctx: &CommandContext) -> Result<()> {
    let plist_path = ctx.paths.launch_agent_plist();
    let installed = plist_path.is_file();
    let loaded = is_loaded(LAUNCH_AGENT_LABEL).unwrap_or(false);
    let message = format!(
        "LaunchAgent {} is {} and {}.",
        LAUNCH_AGENT_LABEL,
        if installed {
            "installed"
        } else {
            "not installed"
        },
        if loaded { "loaded" } else { "not loaded" }
    );

    if ctx.json {
        return ui::print_json(&ServiceActionOutput {
            action: "status".to_string(),
            label: LAUNCH_AGENT_LABEL.to_string(),
            plist_path: plist_path.display().to_string(),
            loaded,
            message,
        });
    }

    let mut table = ui::styled_table(&["Property", "Value"]);
    table.add_row(vec!["Label", LAUNCH_AGENT_LABEL]);
    table.add_row(vec!["Plist Path", &plist_path.display().to_string()]);
    table.add_row(vec!["Installed", &ui::status_badge(installed, "yes", "no")]);
    table.add_row(vec!["Loaded", &ui::status_badge(loaded, "yes", "no")]);
    println!("{table}");
    Ok(())
}

pub async fn run_start(ctx: &CommandContext) -> Result<()> {
    let plist_path = ctx.paths.launch_agent_plist();
    if !plist_path.is_file() {
        run_service_install(
            ctx,
            ServiceInstallArgs {
                no_caffeinate: false,
            },
        )?;
    }

    if is_loaded(LAUNCH_AGENT_LABEL).unwrap_or(false) {
        kickstart(LAUNCH_AGENT_LABEL)
            .context("failed to start already-loaded LaunchAgent via launchctl kickstart")?;
    } else {
        bootstrap(&plist_path)
            .with_context(|| format!("failed to load LaunchAgent {}", plist_path.display()))?;
    }

    let message = format!("Started service {LAUNCH_AGENT_LABEL}.");
    if ctx.json {
        return ui::print_json(&ServiceActionOutput {
            action: "start".to_string(),
            label: LAUNCH_AGENT_LABEL.to_string(),
            plist_path: plist_path.display().to_string(),
            loaded: true,
            message,
        });
    }

    println!("{} {message}", "✓".green().bold());
    Ok(())
}

pub async fn run_stop(ctx: &CommandContext) -> Result<()> {
    let plist_path = ctx.paths.launch_agent_plist();
    let graceful = try_graceful_shutdown(ctx).await;

    if is_loaded(LAUNCH_AGENT_LABEL).unwrap_or(false) {
        bootout(LAUNCH_AGENT_LABEL)
            .context("failed to unload LaunchAgent via launchctl bootout")?;
    } else if !graceful {
        if ctx.json {
            return ui::print_json(&ServiceActionOutput {
                action: "stop".to_string(),
                label: LAUNCH_AGENT_LABEL.to_string(),
                plist_path: plist_path.display().to_string(),
                loaded: false,
                message: "Service is already stopped.".to_string(),
            });
        }
        println!("{} Service is already stopped.", "i".cyan());
        return Ok(());
    }

    let message = format!("Stopped service {LAUNCH_AGENT_LABEL}.");
    if ctx.json {
        return ui::print_json(&ServiceActionOutput {
            action: "stop".to_string(),
            label: LAUNCH_AGENT_LABEL.to_string(),
            plist_path: plist_path.display().to_string(),
            loaded: false,
            message,
        });
    }

    println!("{} {message}", "✓".green().bold());
    Ok(())
}

pub async fn run_restart(ctx: &CommandContext) -> Result<()> {
    let plist_path = ctx.paths.launch_agent_plist();
    if !plist_path.is_file() {
        bail!(
            "LaunchAgent plist not found at {}; run `local-llm service install` or `local-llm init` first",
            plist_path.display()
        );
    }

    let _ = try_graceful_shutdown(ctx).await;

    if is_loaded(LAUNCH_AGENT_LABEL).unwrap_or(false) {
        kickstart(LAUNCH_AGENT_LABEL)
            .context("failed to restart LaunchAgent via launchctl kickstart")?;
    } else {
        bootstrap(&plist_path)
            .with_context(|| format!("failed to load LaunchAgent {}", plist_path.display()))?;
    }

    let message = format!("Restarted service {LAUNCH_AGENT_LABEL}.");
    if ctx.json {
        return ui::print_json(&ServiceActionOutput {
            action: "restart".to_string(),
            label: LAUNCH_AGENT_LABEL.to_string(),
            plist_path: plist_path.display().to_string(),
            loaded: true,
            message,
        });
    }

    println!("{} {message}", "✓".green().bold());
    Ok(())
}

async fn try_graceful_shutdown(ctx: &CommandContext) -> bool {
    let sock_path = ctx.paths.control_socket();
    if !sock_path.exists() {
        return false;
    }
    match send_control_request(&sock_path, &ControlRequest::Shutdown).await {
        Ok(ControlResponse::Ok { .. }) => {
            // Poll for control socket removal up to 12s (matching daemon drain budget).
            for _ in 0..60 {
                if !sock_path.exists() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            true
        }
        _ => false,
    }
}

pub async fn run_status(ctx: &CommandContext, args: StatusArgs) -> Result<()> {
    let plist_installed = ctx.paths.launch_agent_plist().is_file();
    let launch_agent_loaded = is_loaded(LAUNCH_AGENT_LABEL).unwrap_or(false);
    let sock_path = ctx.paths.control_socket();

    let snapshot = if sock_path.exists() {
        match send_control_request(&sock_path, &ControlRequest::Status).await {
            Ok(ControlResponse::Status { snapshot }) => Some(snapshot),
            _ => None,
        }
    } else {
        None
    };

    let mut smoke_probe = None;
    if args.smoke {
        if snapshot.is_none() {
            bail!(
                "cannot run `--smoke`: service is not running on {}",
                sock_path.display()
            );
        }
        match send_control_request(&sock_path, &ControlRequest::SmokeProbe).await? {
            ControlResponse::Ok { message } => smoke_probe = Some(message),
            ControlResponse::Error { message } => {
                bail!("smoke probe failed: {message}");
            }
            other => {
                bail!("unexpected smoke probe response: {other:?}");
            }
        }
    }

    let output = StatusOutput {
        running: snapshot.is_some(),
        launch_agent_installed: plist_installed,
        launch_agent_loaded,
        snapshot: snapshot.clone(),
        smoke_probe: smoke_probe.clone(),
    };

    if ctx.json {
        return ui::print_json(&output);
    }

    let mut table = ui::styled_table(&["Property", "Value"]);
    table.add_row(vec![
        "Service State",
        &ui::status_badge(snapshot.is_some(), "RUNNING", "STOPPED"),
    ]);
    table.add_row(vec![
        "LaunchAgent",
        &format!(
            "{} / {}",
            if plist_installed {
                "installed"
            } else {
                "not installed"
            },
            if launch_agent_loaded {
                "loaded"
            } else {
                "unloaded"
            }
        ),
    ]);

    if let Some(s) = snapshot {
        table.add_row(vec![
            "Health",
            &ui::status_badge(s.healthy, "HEALTHY (admitting)", "LOADING / DRAINING"),
        ]);
        table.add_row(vec![
            "Active Model",
            s.active_model.as_deref().unwrap_or("(none)"),
        ]);
        table.add_row(vec![
            "Active Profile",
            s.active_profile.as_deref().unwrap_or("(none)"),
        ]);
        table.add_row(vec!["Engine", s.engine.as_str()]);
        table.add_row(vec!["Gateway Bind", &s.gateway_bind]);
        table.add_row(vec!["Engine URL", &s.engine_url]);
        table.add_row(vec!["Uptime", &ui::format_duration_secs(s.uptime_secs)]);
        table.add_row(vec![
            "Requests",
            &format!(
                "{} active / {} queued",
                s.active_requests, s.queued_requests
            ),
        ]);
        table.add_row(vec!["API Key ID", s.key_id.as_deref().unwrap_or("(none)")]);
        table.add_row(vec![
            "oMLX Version",
            s.omlx_version.as_deref().unwrap_or("(none)"),
        ]);
        table.add_row(vec![
            "Splash Version",
            s.splash_version.as_deref().unwrap_or("(not active)"),
        ]);
    }

    if let Some(probe) = smoke_probe {
        table.add_row(vec!["Smoke Probe", &probe]);
    }

    println!("{table}");
    Ok(())
}

pub async fn run_logs(ctx: &CommandContext, args: LogsArgs) -> Result<()> {
    let show_gateway = args.gateway || !args.engine;
    let show_engine = args.engine || !args.gateway;

    let mut targets = Vec::new();
    if show_gateway {
        targets.push(("gateway", ctx.paths.gateway_log()));
    }
    if show_engine {
        targets.push(("engine", ctx.paths.engine_log()));
    }

    let multi = targets.len() > 1;
    let mut offsets: Vec<(String, std::path::PathBuf, u64)> = Vec::new();

    for (label, path) in targets {
        if path.is_file() {
            let tail = read_last_lines(&path, args.lines)?;
            for line in tail {
                if multi {
                    println!("{} {line}", format!("[{label}]").cyan());
                } else {
                    println!("{line}");
                }
            }
            let len = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            offsets.push((label.to_string(), path, len));
        } else {
            println!(
                "{} Log file not yet created: {}",
                "i".dimmed(),
                path.display()
            );
            offsets.push((label.to_string(), path, 0));
        }
    }

    if !args.follow {
        return Ok(());
    }

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                break;
            }
            _ = tokio::time::sleep(Duration::from_millis(250)) => {
                for (label, path, offset) in &mut offsets {
                    let Ok(meta) = fs::metadata(&path) else {
                        continue;
                    };
                    if meta.len() < *offset {
                        *offset = 0;
                    }
                    if meta.len() == *offset {
                        continue;
                    }
                    if let Ok(mut file) = File::open(&path)
                        && file.seek(SeekFrom::Start(*offset)).is_ok()
                    {
                        let mut reader = BufReader::new(file);
                        let mut line = String::new();
                        while let Ok(n) = reader.read_line(&mut line) {
                            if n == 0 {
                                break;
                            }
                            *offset = offset.saturating_add(n as u64);
                            let trimmed = line.trim_end_matches(['\r', '\n']);
                            if multi {
                                println!("{} {trimmed}", format!("[{label}]").cyan());
                            } else {
                                println!("{trimmed}");
                            }
                            line.clear();
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

fn read_last_lines(path: &Path, count: usize) -> Result<Vec<String>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut ring = std::collections::VecDeque::with_capacity(count);
    for line_res in reader.lines() {
        let line = line_res?;
        if ring.len() == count {
            ring.pop_front();
        }
        ring.push_back(line);
    }
    Ok(ring.into_iter().collect())
}
