use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use local_llm_core::{Config, ControlRequest, LAUNCH_AGENT_LABEL, TransportMode};
use local_llm_macos::{bootout, is_loaded, uninstall_plist};
use local_llm_service::{control::send_control_request, tailscale::disable_tailscale_serve};
use owo_colors::OwoColorize;
use serde::Serialize;

use crate::cli::UninstallArgs;
use crate::commands::CommandContext;
use crate::ui;

#[derive(Debug, Serialize)]
struct UninstallReport {
    dry_run: bool,
    purge_models: bool,
    models_bytes: u64,
    models_dir: PathBuf,
    service_stopped: bool,
    tailscale_disabled: bool,
    launch_agent_removed: bool,
    removed_paths: Vec<PathBuf>,
    kept_paths: Vec<PathBuf>,
    binary_removed: Option<PathBuf>,
    warnings: Vec<String>,
}

/// Computes total regular-file bytes under `path` without following symlinks.
fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.file_type().is_symlink() {
        return 0;
    }
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }

    let mut total: u64 = 0;
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    for entry in entries.flatten() {
        total = total.saturating_add(dir_size_bytes(&entry.path()));
    }
    total
}

fn remove_path_if_exists(path: &Path) -> Result<bool> {
    const MAX_ATTEMPTS: usize = 6;
    for attempt in 0..MAX_ATTEMPTS {
        let meta = match fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(err) => {
                return Err(err).with_context(|| format!("failed to inspect {}", path.display()));
            }
        };

        let res = if meta.is_dir() && !meta.file_type().is_symlink() {
            fs::remove_dir_all(path)
        } else {
            fs::remove_file(path)
        };

        match res {
            Ok(()) => return Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(true),
            Err(err)
                if err.kind() == std::io::ErrorKind::DirectoryNotEmpty
                    && attempt + 1 < MAX_ATTEMPTS =>
            {
                // An exiting engine child may flush a final cache file during shutdown.
                std::thread::sleep(Duration::from_millis(250));
            }
            Err(err) => {
                return Err(err).with_context(|| format!("failed to remove {}", path.display()));
            }
        }
    }
    Ok(false)
}

/// Returns the current executable path only when it looks like a real installed binary
/// (not a Cargo dev build under `target/` and not a custom `--root` test run).
fn removable_binary_path(ctx: &CommandContext, keep_binary: bool) -> Option<PathBuf> {
    if keep_binary || ctx.custom_root {
        return None;
    }
    let exe = std::env::current_exe().ok()?;
    let components: Vec<String> = exe
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if components.iter().any(|c| c == "target") {
        return None;
    }
    Some(exe)
}

pub async fn run(ctx: &CommandContext, args: UninstallArgs) -> Result<()> {
    let paths = &ctx.paths;
    let models_dir = paths.models_dir();
    let models_exist = models_dir.exists();
    let models_bytes = dir_size_bytes(&models_dir);

    let purge_models = if args.purge_models {
        true
    } else if args.keep_models {
        false
    } else if ctx.is_interactive() && models_exist {
        let prompt = format!(
            "Also delete downloaded models and drafts ({} in {})?",
            ui::format_bytes(models_bytes),
            models_dir.display()
        );
        cliclack::confirm(prompt).initial_value(false).interact()?
    } else {
        // Safe default when non-interactive or when no models directory exists:
        // preserve downloaded models unless `--purge-models` was explicitly requested.
        false
    };

    let binary_candidate = removable_binary_path(ctx, args.keep_binary);

    // Collect planned target paths strictly inside `local-llm`'s confined directories.
    let mut planned_removals: Vec<PathBuf> = Vec::new();
    let mut planned_keeps: Vec<PathBuf> = Vec::new();

    if paths.launch_agent_plist().exists() {
        planned_removals.push(paths.launch_agent_plist());
    }
    if paths.logs_dir().exists() {
        planned_removals.push(paths.logs_dir().to_path_buf());
    }
    if paths.caches_dir().exists() {
        planned_removals.push(paths.caches_dir().to_path_buf());
    }

    if purge_models {
        if paths.app_support_dir().exists() {
            planned_removals.push(paths.app_support_dir().to_path_buf());
        }
    } else {
        let app_items = [
            paths.auth_file(),
            paths.config_file(),
            paths.state_file(),
            paths.profiles_file(),
            paths.models_file(),
            paths.run_dir(),
            paths.active_dir(),
            paths.runtimes_dir(),
            paths.engine_data_dir(),
            paths.releases_dir(),
        ];
        for item in app_items {
            if item.exists() {
                planned_removals.push(item);
            }
        }
        if models_exist {
            planned_keeps.push(models_dir.clone());
        }
    }

    if let Some(ref bin) = binary_candidate {
        planned_removals.push(bin.clone());
    }

    if args.dry_run {
        let report = UninstallReport {
            dry_run: true,
            purge_models,
            models_bytes,
            models_dir,
            service_stopped: false,
            tailscale_disabled: false,
            launch_agent_removed: false,
            removed_paths: planned_removals,
            kept_paths: planned_keeps,
            binary_removed: binary_candidate,
            warnings: Vec::new(),
        };
        if ctx.json {
            return ui::print_json(&report);
        }
        println!(
            "{} Uninstall dry run (no files modified):",
            "dry-run:".yellow().bold()
        );
        if report.removed_paths.is_empty() {
            println!("  Nothing to remove.");
        } else {
            println!("  Would remove:");
            for p in &report.removed_paths {
                println!("    - {}", p.display());
            }
        }
        if !report.kept_paths.is_empty() {
            println!("  Would keep:");
            for p in &report.kept_paths {
                println!(
                    "    - {} ({})",
                    p.display(),
                    ui::format_bytes(report.models_bytes)
                );
            }
        }
        return Ok(());
    }

    if !args.yes {
        if !ctx.is_interactive() {
            bail!(
                "refusing to uninstall in non-interactive mode without `--yes` \
                 (pass `--keep-models` or `--purge-models` along with `--yes`)"
            );
        }
        if !planned_removals.is_empty() {
            println!("{}", "Paths to remove:".bold());
            for p in &planned_removals {
                println!("  - {}", p.display());
            }
        }
        if !planned_keeps.is_empty() {
            println!("{}", "Paths kept:".bold());
            for p in &planned_keeps {
                println!("  - {} ({})", p.display(), ui::format_bytes(models_bytes));
            }
        }
        let confirmed = cliclack::confirm("Proceed with uninstalling local-llm?")
            .initial_value(false)
            .interact()?;
        if !confirmed {
            println!("Uninstall cancelled.");
            return Ok(());
        }
    }

    let mut warnings = Vec::new();
    let mut service_stopped = false;
    let mut tailscale_disabled = false;
    let mut launch_agent_removed = false;

    // 1. Gracefully stop running supervisor over the private control socket.
    let sock = paths.control_socket();
    if sock.exists() {
        match send_control_request(&sock, &ControlRequest::Shutdown).await {
            Ok(_) => service_stopped = true,
            Err(err) => warnings.push(format!("control socket shutdown skipped: {err}")),
        }
    }

    // 2. Remove Tailscale Serve route if ServeHttps was configured (never in --root test mode).
    if !ctx.custom_root
        && paths.config_file().exists()
        && let Ok(cfg) = Config::load_or_default(&paths.config_file())
        && cfg.transport == TransportMode::ServeHttps
    {
        match disable_tailscale_serve(cfg.tailscale_https_port) {
            Ok(()) => tailscale_disabled = true,
            Err(err) => warnings.push(format!("could not disable tailscale serve route: {err}")),
        }
    }

    // 3. Unload and delete LaunchAgent plist.
    let plist = paths.launch_agent_plist();
    if !ctx.custom_root && is_loaded(LAUNCH_AGENT_LABEL).unwrap_or(false) {
        if let Err(err) = bootout(LAUNCH_AGENT_LABEL) {
            warnings.push(format!("launchctl bootout warning: {err}"));
        } else {
            service_stopped = true;
        }
    }
    if service_stopped {
        // Give the supervisor and oMLX child a brief window to finish flushing and exit
        // before removing directories so `remove_dir_all` does not race with shutdown writes.
        for _ in 0..20 {
            let sock_gone = !sock.exists();
            let job_gone = ctx.custom_root || !is_loaded(LAUNCH_AGENT_LABEL).unwrap_or(false);
            if sock_gone && job_gone {
                break;
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    if plist.exists() {
        uninstall_plist(&plist)?;
        launch_agent_removed = true;
    }

    // 4. Remove confined logs, caches, runtimes, keys, state, and optionally models.
    let mut removed_paths = Vec::new();
    if launch_agent_removed {
        removed_paths.push(plist);
    }
    if remove_path_if_exists(paths.logs_dir())? {
        removed_paths.push(paths.logs_dir().to_path_buf());
    }
    if remove_path_if_exists(paths.caches_dir())? {
        removed_paths.push(paths.caches_dir().to_path_buf());
    }

    if purge_models {
        if remove_path_if_exists(paths.app_support_dir())? {
            removed_paths.push(paths.app_support_dir().to_path_buf());
        }
    } else {
        let app_items = [
            paths.auth_file(),
            paths.config_file(),
            paths.state_file(),
            paths.profiles_file(),
            paths.models_file(),
            paths.run_dir(),
            paths.active_dir(),
            paths.runtimes_dir(),
            paths.engine_data_dir(),
            paths.releases_dir(),
        ];
        for item in app_items {
            if remove_path_if_exists(&item)? {
                removed_paths.push(item);
            }
        }
        // If `models/` did not exist and `app_support_dir` is now empty, remove the empty dir too.
        if !models_dir.exists() && paths.app_support_dir().exists() {
            let is_empty = fs::read_dir(paths.app_support_dir())
                .map(|mut d| d.next().is_none())
                .unwrap_or(false);
            if is_empty && remove_path_if_exists(paths.app_support_dir())? {
                removed_paths.push(paths.app_support_dir().to_path_buf());
            }
        }
    }

    // 5. Remove installed `local-llm` binary itself (Unix allows unlinking running executable).
    let mut binary_removed = None;
    if let Some(bin) = binary_candidate {
        match fs::remove_file(&bin) {
            Ok(()) => {
                removed_paths.push(bin.clone());
                binary_removed = Some(bin);
            }
            Err(err) => warnings.push(format!("could not remove binary {}: {err}", bin.display())),
        }
    }

    let kept_paths = if !purge_models && models_dir.exists() {
        vec![models_dir.clone()]
    } else {
        Vec::new()
    };

    let report = UninstallReport {
        dry_run: false,
        purge_models,
        models_bytes,
        models_dir,
        service_stopped,
        tailscale_disabled,
        launch_agent_removed,
        removed_paths,
        kept_paths,
        binary_removed,
        warnings,
    };

    if ctx.json {
        return ui::print_json(&report);
    }

    println!("{} Uninstalled local-llm cleanly.", "✓".green().bold());
    if !report.kept_paths.is_empty() {
        println!(
            "  Kept downloaded models ({}) at {}",
            ui::format_bytes(report.models_bytes),
            report.models_dir.display()
        );
        println!(
            "  Remove them later anytime with: rm -rf \"{}\"",
            report.models_dir.display()
        );
    } else if purge_models {
        println!("  All downloaded models, runtimes, keys, logs, and caches have been removed.");
    }
    for warn in &report.warnings {
        println!("{} {warn}", "warning:".yellow().bold());
    }
    Ok(())
}
