use anyhow::{Result, bail};
use local_llm_core::{
    AuthStore, Config, ControlRequest, ControlResponse, LAUNCH_AGENT_LABEL, ModelsRegistry,
    RuntimeState, ServiceStatusSnapshot, recommend_for_ram,
};
use local_llm_macos::{
    HardwareInfo, MemoryPressure, MemorySnapshot, is_loaded, probe_hardware, snapshot_memory,
};
use local_llm_service::control::send_control_request;
use local_llm_service::engines::select_splash_runtime;
use local_llm_service::tailscale::{TailscaleStatus, query_tailscale_status};
use owo_colors::OwoColorize;
use serde::Serialize;

use crate::cli::DoctorArgs;
use crate::commands::CommandContext;
use crate::ui;

#[derive(Debug, Serialize)]
struct DoctorReport {
    hardware: Option<HardwareInfo>,
    hardware_error: Option<String>,
    memory: Option<MemorySnapshot>,
    memory_error: Option<String>,
    recommended_model: Option<String>,
    recommended_splash_variant: Option<String>,
    config_present: bool,
    auth_configured: bool,
    active_model: Option<String>,
    active_profile: Option<String>,
    installed_models: Vec<String>,
    runtime_state: RuntimeState,
    tailscale: Option<TailscaleStatus>,
    tailscale_error: Option<String>,
    launch_agent_installed: bool,
    launch_agent_loaded: bool,
    service: Option<ServiceStatusSnapshot>,
    smoke_probe: Option<String>,
}

pub async fn run(ctx: &CommandContext, args: DoctorArgs) -> Result<()> {
    let (hardware, hardware_error) = match probe_hardware() {
        Ok(hw) => (Some(hw), None),
        Err(err) => (None, Some(err.to_string())),
    };

    let (memory, memory_error) = match snapshot_memory() {
        Ok(mem) => (Some(mem), None),
        Err(err) => (None, Some(err.to_string())),
    };

    let recommended_model = hardware.as_ref().map(|hw| {
        recommend_for_ram(ui::bytes_to_gib_u64(hw.physical_memory_bytes))
            .alias
            .to_string()
    });
    let recommended_splash_variant = hardware.as_ref().map(|hw| {
        let (variant, pinned) = select_splash_runtime(hw.chip_tier);
        format!("{variant} ({})", pinned.version)
    });

    let config_present = ctx.paths.config_file().is_file();
    let cfg = Config::load_or_default(&ctx.paths.config_file()).unwrap_or_default();
    let auth_configured =
        ctx.paths.auth_file().is_file() && AuthStore::load(&ctx.paths.auth_file()).is_ok();
    let registry = ModelsRegistry::load(&ctx.paths.models_file()).unwrap_or_default();
    let installed_models: Vec<String> = registry.list().into_iter().map(|m| m.id.clone()).collect();
    let runtime_state = RuntimeState::load(&ctx.paths.state_file()).unwrap_or_default();

    let (tailscale, tailscale_error) = match query_tailscale_status() {
        Ok(ts) => (Some(ts), None),
        Err(err) => (None, Some(err.to_string())),
    };

    let launch_agent_installed = ctx.paths.launch_agent_plist().is_file();
    let launch_agent_loaded = is_loaded(LAUNCH_AGENT_LABEL).unwrap_or(false);

    let sock_path = ctx.paths.control_socket();
    let service = if sock_path.exists() {
        match send_control_request(&sock_path, &ControlRequest::Status).await {
            Ok(ControlResponse::Status { snapshot }) => Some(snapshot),
            _ => None,
        }
    } else {
        None
    };

    let mut smoke_probe = None;
    if args.smoke {
        if service.is_none() {
            bail!(
                "cannot run `--smoke`: service is not running on {}",
                sock_path.display()
            );
        }
        match send_control_request(&sock_path, &ControlRequest::SmokeProbe).await? {
            ControlResponse::Ok { message } => smoke_probe = Some(message),
            ControlResponse::Error { message } => bail!("smoke probe failed: {message}"),
            other => bail!("unexpected smoke probe response: {other:?}"),
        }
    }

    let report = DoctorReport {
        hardware,
        hardware_error,
        memory,
        memory_error,
        recommended_model,
        recommended_splash_variant,
        config_present,
        auth_configured,
        active_model: cfg.active_model.clone(),
        active_profile: cfg.active_profile.clone(),
        installed_models,
        runtime_state,
        tailscale,
        tailscale_error,
        launch_agent_installed,
        launch_agent_loaded,
        service,
        smoke_probe,
    };

    if ctx.json {
        return ui::print_json(&report);
    }

    println!("{}", "local-llm doctor".bold().cyan());
    println!();

    let mut table = ui::styled_table(&["Check", "Status / Details"]);

    if let Some(hw) = &report.hardware {
        let ram_gib = ui::bytes_to_gib_u64(hw.physical_memory_bytes);
        table.add_row(vec![
            "Hardware",
            &format!(
                "{} ({ram_gib} GiB unified, tier {:?})",
                hw.chip_name, hw.chip_tier
            ),
        ]);
        table.add_row(vec![
            "macOS",
            &format!(
                "{}.{}.{} ({}) — oMLX: {}, Splash: {}",
                hw.os_version.major,
                hw.os_version.minor,
                hw.os_version.patch,
                hw.os_version.build,
                if hw.os_version.supports_omlx() {
                    "supported"
                } else {
                    "needs 26+"
                },
                if hw.os_version.supports_splash() {
                    "supported"
                } else {
                    "needs 26.4+"
                },
            ),
        ]);
        table.add_row(vec![
            "Metal GPU",
            &format!(
                "{} — working set {}, max buffer {}, Apple9+: {}",
                hw.gpu_name,
                ui::format_bytes(hw.recommended_max_working_set_bytes),
                ui::format_bytes(hw.max_buffer_length_bytes),
                if hw.supports_apple9 { "yes" } else { "no" },
            ),
        ]);
    } else if let Some(err) = &report.hardware_error {
        table.add_row(vec!["Hardware", &format!("{}", err.red())]);
    }

    if let Some(mem) = &report.memory {
        let pressure_str = match mem.pressure {
            MemoryPressure::Normal => format!("{}", "Normal".green()),
            MemoryPressure::Warning => format!("{}", "Warning".yellow()),
            MemoryPressure::Critical => format!("{}", "Critical".red().bold()),
        };
        table.add_row(vec![
            "Memory & Swap",
            &format!(
                "pressure {pressure_str}, wired {}, compressed {}, swap {}/{}, swapouts {}",
                ui::format_bytes(mem.wired_bytes),
                ui::format_bytes(mem.compressed_bytes),
                ui::format_bytes(mem.swap_used_bytes),
                ui::format_bytes(mem.swap_total_bytes),
                mem.swapouts_total
            ),
        ]);
    } else if let Some(err) = &report.memory_error {
        table.add_row(vec!["Memory & Swap", &format!("{}", err.red())]);
    }

    table.add_row(vec![
        "Runtimes",
        &format!(
            "oMLX: {}, Splash: {} (recommended: {})",
            report
                .runtime_state
                .active_omlx_version
                .as_deref()
                .unwrap_or("not installed"),
            report
                .runtime_state
                .active_splash_version
                .as_deref()
                .unwrap_or("not installed"),
            report
                .recommended_splash_variant
                .as_deref()
                .unwrap_or("unknown"),
        ),
    ]);

    table.add_row(vec![
        "Models",
        &format!(
            "{} installed (active: {}, recommended: {})",
            report.installed_models.len(),
            report.active_model.as_deref().unwrap_or("none"),
            report.recommended_model.as_deref().unwrap_or("unknown"),
        ),
    ]);

    table.add_row(vec![
        "API Key",
        &ui::status_badge(report.auth_configured, "configured (SHA-256)", "missing"),
    ]);

    if let Some(ts) = &report.tailscale {
        let ts_summary = if !ts.installed {
            "not installed".to_string()
        } else {
            format!(
                "{} — IPv4: {}, MagicDNS: {}, HTTPS: {}, Serve: {}",
                ts.backend_state,
                ts.ipv4.as_deref().unwrap_or("none"),
                ts.dns_name.as_deref().unwrap_or("none"),
                if ts.https_enabled { "yes" } else { "no" },
                ts.serve_active_url.as_deref().unwrap_or("none"),
            )
        };
        table.add_row(vec!["Tailscale", &ts_summary]);
    } else if let Some(err) = &report.tailscale_error {
        table.add_row(vec!["Tailscale", &format!("{}", err.yellow())]);
    }

    let svc_summary = if let Some(s) = &report.service {
        format!(
            "{} — bind {}, model {}, uptime {}",
            ui::status_badge(s.healthy, "HEALTHY", "LOADING"),
            s.gateway_bind,
            s.active_model.as_deref().unwrap_or("none"),
            ui::format_duration_secs(s.uptime_secs)
        )
    } else {
        format!(
            "not running (LaunchAgent installed: {}, loaded: {})",
            report.launch_agent_installed, report.launch_agent_loaded
        )
    };
    table.add_row(vec!["Service", &svc_summary]);

    if let Some(probe) = &report.smoke_probe {
        table.add_row(vec!["Smoke Probe", &format!("{}", probe.green())]);
    }

    println!("{table}");
    Ok(())
}
