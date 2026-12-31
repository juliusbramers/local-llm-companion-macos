use anyhow::{Context, Result, bail};
use local_llm_core::{Config, TransportMode};
use local_llm_service::tailscale::{
    EnableServeOutcome, TailscaleStatus, disable_tailscale_serve, enable_tailscale_serve,
    query_tailscale_status, tailscale_install_hint,
};
use owo_colors::OwoColorize;
use serde::Serialize;

use crate::cli::{ClientConfigArgs, ClientConfigFormat, TailscaleCommand, TailscaleEnableArgs};
use crate::commands::CommandContext;
use crate::ui;

#[derive(Debug, Serialize)]
struct TailscaleEnableOutput {
    transport: TransportMode,
    configured: bool,
    base_url: Option<String>,
    consent_url: Option<String>,
    message: String,
}

#[derive(Debug, Serialize)]
struct ClientConfigOutput {
    format: String,
    base_url: String,
    model_id: String,
    transport: TransportMode,
    snippet: String,
}

pub async fn run(ctx: &CommandContext, cmd: TailscaleCommand) -> Result<()> {
    match cmd {
        TailscaleCommand::Status => run_status(ctx),
        TailscaleCommand::Enable(args) => run_enable(ctx, args),
        TailscaleCommand::Disable => run_disable(ctx).await,
    }
}

fn run_status(ctx: &CommandContext) -> Result<()> {
    let status = query_tailscale_status()?;
    if ctx.json {
        return ui::print_json(&status);
    }

    print_tailscale_status_table(&status);
    Ok(())
}

pub fn print_tailscale_status_table(status: &TailscaleStatus) {
    if !status.installed {
        println!(
            "{} Tailscale is not installed on this Mac.",
            "!".yellow().bold()
        );
        println!("  {}", tailscale_install_hint());
        return;
    }

    let mut table = ui::styled_table(&["Tailscale Property", "Value"]);
    table.add_row(vec![
        "CLI Path",
        &status
            .cli_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(unknown)".to_string()),
    ]);
    table.add_row(vec!["Backend State", &status.backend_state]);
    table.add_row(vec![
        "Tailscale IPv4",
        status.ipv4.as_deref().unwrap_or("(none)"),
    ]);
    table.add_row(vec![
        "MagicDNS Name",
        status.dns_name.as_deref().unwrap_or("(none)"),
    ]);
    table.add_row(vec![
        "MagicDNS Enabled",
        if status.magic_dns_enabled {
            "yes"
        } else {
            "no"
        },
    ]);
    table.add_row(vec![
        "HTTPS Capability",
        if status.https_enabled { "yes" } else { "no" },
    ]);
    table.add_row(vec![
        "Active Serve URL",
        status.serve_active_url.as_deref().unwrap_or("(none)"),
    ]);

    println!("{table}");

    if let Some(auth_url) = &status.auth_url {
        println!(
            "{} Tailscale requires login: {}",
            "!".yellow().bold(),
            auth_url.cyan()
        );
    }
    for warning in &status.health_warnings {
        println!("{} Tailscale health: {warning}", "!".yellow().bold());
    }
}

fn run_enable(ctx: &CommandContext, args: TailscaleEnableArgs) -> Result<()> {
    if args.transport == TransportMode::LocalOnly {
        bail!(
            "cannot pass `--transport local-only` to `tailscale enable` (use `local-llm tailscale disable` instead)"
        );
    }

    ctx.paths.ensure_dirs()?;
    let status = query_tailscale_status()?;
    if !status.installed {
        bail!("Tailscale is not installed. {}", tailscale_install_hint());
    }
    if status.backend_state != "Running" {
        if let Some(auth_url) = status.auth_url {
            bail!(
                "Tailscale is not running (state: {}). Sign in at: {auth_url}",
                status.backend_state
            );
        }
        bail!(
            "Tailscale is not running (state: {}). Open the Tailscale app and connect first.",
            status.backend_state
        );
    }

    let config_path = ctx.paths.config_file();
    let mut cfg = Config::load_or_default(&config_path)?;

    match args.transport {
        TransportMode::ServeHttps => {
            cfg.transport = TransportMode::ServeHttps;
            cfg.tailscale_https_port = args.https_port;

            match enable_tailscale_serve(cfg.gateway_port, args.https_port)? {
                EnableServeOutcome::Configured { url } => {
                    cfg.save(&config_path)?;
                    let base_url = format!("{}/v1", url.trim_end_matches('/'));
                    let msg = format!(
                        "Tailscale Serve HTTPS configured: {base_url} -> http://127.0.0.1:{}",
                        cfg.gateway_port
                    );
                    if ctx.json {
                        return ui::print_json(&TailscaleEnableOutput {
                            transport: TransportMode::ServeHttps,
                            configured: true,
                            base_url: Some(base_url),
                            consent_url: None,
                            message: msg,
                        });
                    }
                    println!("{} {msg}", "✓".green().bold());
                }
                EnableServeOutcome::ConsentRequired {
                    consent_url,
                    raw_output: _,
                } => {
                    cfg.save(&config_path)?;
                    let msg = format!(
                        "Tailscale Serve requires one-time tailnet HTTPS consent. Open this URL in your browser, approve, then re-run `local-llm tailscale enable`: {consent_url}"
                    );
                    if ctx.json {
                        return ui::print_json(&TailscaleEnableOutput {
                            transport: TransportMode::ServeHttps,
                            configured: false,
                            base_url: None,
                            consent_url: Some(consent_url),
                            message: msg,
                        });
                    }
                    println!(
                        "{} Tailscale Serve HTTPS requires one-time approval:",
                        "!".yellow().bold()
                    );
                    println!("  {}", consent_url.cyan().bold());
                    println!(
                        "After approving in your browser, re-run `local-llm tailscale enable` (or switch to `--transport tailnet-http` for zero Admin Console clicks)."
                    );
                }
            }
        }
        TransportMode::TailnetHttp => {
            let ip = status.ipv4.ok_or_else(|| {
                anyhow::anyhow!("Tailscale is running but no Tailscale IPv4 address was reported")
            })?;
            cfg.transport = TransportMode::TailnetHttp;
            cfg.save(&config_path)?;

            let base_url = format!("http://{ip}:{}/v1", cfg.gateway_port);
            let msg = format!(
                "Configured tailnet-http on {base_url}. Run `local-llm restart` to bind the gateway to {ip}."
            );
            if ctx.json {
                return ui::print_json(&TailscaleEnableOutput {
                    transport: TransportMode::TailnetHttp,
                    configured: true,
                    base_url: Some(base_url),
                    consent_url: None,
                    message: msg,
                });
            }
            println!("{} {msg}", "✓".green().bold());
        }
        TransportMode::LocalOnly => unreachable!(),
    }

    Ok(())
}

async fn run_disable(ctx: &CommandContext) -> Result<()> {
    ctx.paths.ensure_dirs()?;
    let config_path = ctx.paths.config_file();
    let mut cfg = Config::load_or_default(&config_path)?;
    let previous_transport = cfg.transport;

    let status = query_tailscale_status()?;
    if status.installed && status.backend_state == "Running" {
        if let Err(err) = disable_tailscale_serve(cfg.tailscale_https_port) {
            tracing::warn!(error = %err, "disable_tailscale_serve returned warning");
        }
    }

    cfg.transport = TransportMode::LocalOnly;
    cfg.save(&config_path)
        .with_context(|| format!("failed to save {}", config_path.display()))?;

    let mut rebound_note = String::new();
    if previous_transport == TransportMode::TailnetHttp && ctx.paths.control_socket().exists() {
        if crate::commands::service::run_restart(ctx).await.is_ok() {
            rebound_note = " Restarted daemon to rebind gateway to 127.0.0.1.".to_string();
        } else {
            rebound_note =
                " Run `local-llm restart` to rebind the running gateway to 127.0.0.1.".to_string();
        }
    }

    let msg = format!(
        "Disabled Tailscale exposure and switched transport to `local-only` (http://127.0.0.1:{}/v1).{rebound_note}",
        cfg.gateway_port
    );
    if ctx.json {
        return ui::print_json(&TailscaleEnableOutput {
            transport: TransportMode::LocalOnly,
            configured: true,
            base_url: Some(format!("http://127.0.0.1:{}/v1", cfg.gateway_port)),
            consent_url: None,
            message: msg,
        });
    }

    println!("{} {msg}", "✓".green().bold());
    Ok(())
}

/// Computes the client-facing OpenAI API Base URL from `config` and optional live `TailscaleStatus`.
pub fn compute_base_url(config: &Config, ts: Option<&TailscaleStatus>) -> String {
    match config.transport {
        TransportMode::ServeHttps => {
            if let Some(ts) = ts {
                if let Some(serve_url) = &ts.serve_active_url {
                    return format!("{}/v1", serve_url.trim_end_matches('/'));
                }
                if let Some(dns) = &ts.dns_name {
                    return if config.tailscale_https_port == 443 {
                        format!("https://{dns}/v1")
                    } else {
                        format!("https://{dns}:{}/v1", config.tailscale_https_port)
                    };
                }
            }
            format!("http://127.0.0.1:{}/v1", config.gateway_port)
        }
        TransportMode::TailnetHttp => {
            if let Some(ip) = ts.and_then(|s| s.ipv4.as_deref()) {
                format!("http://{ip}:{}/v1", config.gateway_port)
            } else {
                format!("http://127.0.0.1:{}/v1", config.gateway_port)
            }
        }
        TransportMode::LocalOnly => format!("http://127.0.0.1:{}/v1", config.gateway_port),
    }
}

/// Renders a copy-paste client configuration snippet using `$LOCAL_LLM_API_KEY` (never leaks secrets).
pub fn render_client_snippet(format: ClientConfigFormat, base_url: &str, model_id: &str) -> String {
    match format {
        ClientConfigFormat::Openai => format!(
            "# OpenAI-compatible SDK environment variables\n\
             export OPENAI_BASE_URL=\"{base_url}\"\n\
             export OPENAI_API_KEY=\"$LOCAL_LLM_API_KEY\"\n\
             export OPENAI_MODEL=\"{model_id}\"\n"
        ),
        ClientConfigFormat::Hermes => format!(
            "# Hermes Agent (~/.hermes/config.yaml)\n\
             model:\n\
             \x20 provider: custom\n\
             \x20 base_url: \"{base_url}\"\n\
             \x20 api_key: \"$LOCAL_LLM_API_KEY\"\n\
             \x20 default: \"{model_id}\"\n\
             \x20 timeout_seconds: 600\n"
        ),
        ClientConfigFormat::Opencode => format!(
            "{{\n\
             \x20 \"$schema\": \"https://opencode.ai/config.json\",\n\
             \x20 \"provider\": {{\n\
             \x20   \"local-llm\": {{\n\
             \x20     \"npm\": \"@ai-sdk/openai-compatible\",\n\
             \x20     \"name\": \"Local LLM (Apple Silicon)\",\n\
             \x20     \"options\": {{\n\
             \x20       \"baseURL\": \"{base_url}\",\n\
             \x20       \"apiKey\": \"{{env:LOCAL_LLM_API_KEY}}\"\n\
             \x20     }},\n\
             \x20     \"models\": {{\n\
             \x20       \"{model_id}\": {{\n\
             \x20         \"name\": \"{model_id}\"\n\
             \x20       }}\n\
             \x20     }}\n\
             \x20   }}\n\
             \x20 }}\n\
             }}\n"
        ),
        ClientConfigFormat::Curl => format!(
            "curl --fail-with-body \\\n\
             \x20 -H \"Authorization: Bearer $LOCAL_LLM_API_KEY\" \\\n\
             \x20 -H \"Content-Type: application/json\" \\\n\
             \x20 -d '{{\"model\":\"{model_id}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello!\"}}]}}' \\\n\
             \x20 {base_url}/chat/completions\n"
        ),
    }
}

pub async fn run_client_config(ctx: &CommandContext, args: ClientConfigArgs) -> Result<()> {
    let cfg = Config::load_or_default(&ctx.paths.config_file())?;
    let ts_status = query_tailscale_status().ok();
    let base_url = compute_base_url(&cfg, ts_status.as_ref());
    let model_id = cfg
        .active_model
        .clone()
        .unwrap_or_else(|| "qwen4-4bit".to_string());
    let snippet = render_client_snippet(args.format, &base_url, &model_id);

    let format_name = match args.format {
        ClientConfigFormat::Openai => "openai",
        ClientConfigFormat::Hermes => "hermes",
        ClientConfigFormat::Opencode => "opencode",
        ClientConfigFormat::Curl => "curl",
    };

    if ctx.json {
        return ui::print_json(&ClientConfigOutput {
            format: format_name.to_string(),
            base_url,
            model_id,
            transport: cfg.transport,
            snippet,
        });
    }

    println!(
        "{} {} (transport: {}, model: {})",
        "Base URL:".bold().cyan(),
        base_url.green(),
        cfg.transport,
        model_id.cyan()
    );
    println!();
    print!("{snippet}");
    Ok(())
}
