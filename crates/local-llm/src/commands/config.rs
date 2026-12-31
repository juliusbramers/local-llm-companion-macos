use anyhow::{Context, Result, bail};
use local_llm_core::{
    Config, EngineKind, KvScheme, MemoryGuard, ModelSettings, PleOffloadMode, ThinkingMode,
    TransportMode,
};
use owo_colors::OwoColorize;

use crate::cli::{ConfigCommand, ConfigSetArgs};
use crate::commands::CommandContext;
use crate::ui;

pub async fn run(ctx: &CommandContext, cmd: Option<ConfigCommand>) -> Result<()> {
    match cmd {
        Some(ConfigCommand::Show) => run_show(ctx),
        Some(ConfigCommand::Set(args)) => run_set(ctx, args),
        None => {
            if ctx.is_interactive() {
                run_interactive(ctx)
            } else {
                run_show(ctx)
            }
        }
    }
}

fn run_show(ctx: &CommandContext) -> Result<()> {
    let cfg = Config::load_or_default(&ctx.paths.config_file())?;
    if ctx.json {
        return ui::print_json(&cfg);
    }

    let active_model = cfg.active_model.as_deref().unwrap_or("(none)");
    let active_profile = cfg.active_profile.as_deref().unwrap_or("(none)");
    let settings = cfg.settings_for(cfg.active_model.as_deref().unwrap_or("default"));

    let mut srv_table = ui::styled_table(&["Server Setting", "Value"]);
    srv_table.add_row(vec!["Active Model", active_model]);
    srv_table.add_row(vec!["Active Profile", active_profile]);
    srv_table.add_row(vec!["Transport", cfg.transport.as_str()]);
    srv_table.add_row(vec!["Gateway Port", &cfg.gateway_port.to_string()]);
    srv_table.add_row(vec!["Engine Port", &cfg.engine_port.to_string()]);
    srv_table.add_row(vec![
        "Tailscale HTTPS Port",
        &cfg.tailscale_https_port.to_string(),
    ]);
    srv_table.add_row(vec![
        "Max Concurrent / Queued",
        &format!(
            "{} active / {} queued",
            cfg.max_concurrent_requests, cfg.max_queued_requests
        ),
    ]);
    srv_table.add_row(vec![
        "Prefill Timeout",
        &format!("{}s", cfg.prefill_timeout_secs),
    ]);
    srv_table.add_row(vec![
        "Stream Idle Timeout",
        &format!("{}s", cfg.stream_idle_timeout_secs),
    ]);
    srv_table.add_row(vec![
        "Queue Wait Timeout",
        &format!("{}s", cfg.queue_wait_timeout_secs),
    ]);
    srv_table.add_row(vec![
        "Prevent Idle Sleep",
        if cfg.prevent_sleep {
            "enabled"
        } else {
            "disabled"
        },
    ]);

    println!("{}", "Server Configuration".bold().cyan());
    println!("{srv_table}");
    println!();

    let mut model_table = ui::styled_table(&["Active Model Setting", "Value"]);
    model_table.add_row(vec!["Engine", settings.engine.as_str()]);
    model_table.add_row(vec!["Context Length", &settings.context_length.to_string()]);
    model_table.add_row(vec!["Max Tokens", &settings.max_tokens.to_string()]);
    model_table.add_row(vec!["KV Scheme", settings.kv_scheme.as_str()]);
    model_table.add_row(vec!["Memory Guard", settings.memory_guard.as_str()]);
    model_table.add_row(vec![
        "Memory Guard Ceiling",
        &settings
            .memory_guard_gb
            .map(|gb| format!("{gb:.1} GiB"))
            .unwrap_or_else(|| "auto".to_string()),
    ]);
    model_table.add_row(vec!["PLE Offload", settings.ple_offload.as_str()]);
    model_table.add_row(vec![
        "Expert Residency",
        &settings
            .expert_residency_pct
            .map(|pct| format!("{pct}%"))
            .unwrap_or_else(|| "auto".to_string()),
    ]);
    model_table.add_row(vec!["Hot Cache", &format!("{} MB", settings.hot_cache_mb)]);
    model_table.add_row(vec![
        "SSD Prefix Cache",
        if settings.ssd_prefix_cache {
            "enabled"
        } else {
            "disabled"
        },
    ]);
    model_table.add_row(vec![
        "Prefill Step Size",
        &settings
            .prefill_step_size
            .map(|n| n.to_string())
            .unwrap_or_else(|| "auto".to_string()),
    ]);
    model_table.add_row(vec!["Thinking", settings.thinking.as_str()]);
    model_table.add_row(vec!["Temperature", &format!("{:.2}", settings.temperature)]);
    model_table.add_row(vec!["Top-P", &format!("{:.2}", settings.top_p)]);
    model_table.add_row(vec![
        "Top-K",
        &settings
            .top_k
            .map(|k| k.to_string())
            .unwrap_or_else(|| "none".to_string()),
    ]);
    model_table.add_row(vec![
        "Presence Penalty",
        &settings
            .presence_penalty
            .map(|p| format!("{p:.2}"))
            .unwrap_or_else(|| "none".to_string()),
    ]);
    model_table.add_row(vec![
        "Draft Model",
        settings.draft_model.as_deref().unwrap_or("none"),
    ]);
    model_table.add_row(vec![
        "Trust Remote Code",
        if settings.trust_remote_code {
            "true"
        } else {
            "false"
        },
    ]);

    println!(
        "{} ({})",
        "Model Settings".bold().cyan(),
        active_model.dimmed()
    );
    println!("{model_table}");
    Ok(())
}

fn run_set(ctx: &CommandContext, args: ConfigSetArgs) -> Result<()> {
    ctx.paths.ensure_dirs()?;
    let config_path = ctx.paths.config_file();
    let mut cfg = Config::load_or_default(&config_path)?;

    let mut changed = false;

    if let Some(port) = args.gateway_port {
        cfg.gateway_port = port;
        changed = true;
    }
    if let Some(port) = args.engine_port {
        cfg.engine_port = port;
        changed = true;
    }
    if let Some(transport) = args.transport {
        cfg.transport = transport;
        changed = true;
    }
    if let Some(port) = args.tailscale_https_port {
        cfg.tailscale_https_port = port;
        changed = true;
    }
    if let Some(conc) = args.max_concurrent {
        cfg.max_concurrent_requests = conc;
        changed = true;
    }
    if let Some(secs) = args.prefill_timeout {
        cfg.prefill_timeout_secs = secs;
        changed = true;
    }
    if let Some(secs) = args.stream_idle_timeout {
        cfg.stream_idle_timeout_secs = secs;
        changed = true;
    }
    if let Some(secs) = args.queue_wait_timeout {
        cfg.queue_wait_timeout_secs = secs;
        changed = true;
    }
    if let Some(prevent) = args.prevent_sleep {
        cfg.prevent_sleep = prevent;
        changed = true;
    }

    let model_key = cfg
        .active_model
        .clone()
        .unwrap_or_else(|| "default".to_string());
    let mut settings = cfg.settings_for(&model_key);
    let mut model_changed = false;

    if let Some(context) = args.context {
        settings.context_length = context;
        model_changed = true;
    }
    if let Some(max_tokens) = args.max_tokens {
        settings.max_tokens = max_tokens;
        model_changed = true;
    }
    if let Some(kv) = args.kv {
        settings.kv_scheme = kv;
        model_changed = true;
    }
    if let Some(guard) = args.memory_guard {
        settings.memory_guard = guard;
        model_changed = true;
    }
    if let Some(gb) = args.memory_guard_gb {
        settings.memory_guard_gb = Some(gb);
        model_changed = true;
    }
    if let Some(engine) = args.engine {
        settings.engine = engine;
        model_changed = true;
    }
    if let Some(ple) = args.ple_offload {
        settings.ple_offload = ple;
        model_changed = true;
    }
    if let Some(pct) = args.expert_residency {
        settings.expert_residency_pct = Some(pct);
        model_changed = true;
    }
    if let Some(mb) = args.hot_cache_mb {
        settings.hot_cache_mb = mb;
        model_changed = true;
    }
    if let Some(ssd_cache) = args.ssd_prefix_cache {
        settings.ssd_prefix_cache = ssd_cache;
        model_changed = true;
    }
    if let Some(step) = args.prefill_step_size {
        settings.prefill_step_size = Some(step);
        model_changed = true;
    }
    if let Some(thinking) = args.thinking {
        settings.thinking = thinking;
        model_changed = true;
    }
    if let Some(temp) = args.temperature {
        settings.temperature = temp;
        model_changed = true;
    }
    if let Some(top_p) = args.top_p {
        settings.top_p = top_p;
        model_changed = true;
    }
    if let Some(top_k) = args.top_k {
        settings.top_k = Some(top_k);
        model_changed = true;
    }
    if let Some(penalty) = args.presence_penalty {
        settings.presence_penalty = Some(penalty);
        model_changed = true;
    }

    if !changed && !model_changed {
        bail!(
            "no configuration flags provided (run `local-llm config set --help` to see all options)"
        );
    }

    if model_changed {
        settings.validate().context("invalid model settings")?;
        cfg.model_settings.insert(model_key.clone(), settings);
    }

    cfg.save(&config_path)
        .with_context(|| format!("failed to validate and save {}", config_path.display()))?;

    if ctx.json {
        return ui::print_json(&cfg);
    }

    println!(
        "{} Updated configuration in {}. Run {} to apply changes to a running service.",
        "✓".green().bold(),
        config_path.display(),
        "local-llm restart".cyan()
    );
    Ok(())
}

fn run_interactive(ctx: &CommandContext) -> Result<()> {
    ctx.paths.ensure_dirs()?;
    let config_path = ctx.paths.config_file();
    let mut cfg = Config::load_or_default(&config_path)?;
    let model_key = cfg
        .active_model
        .clone()
        .unwrap_or_else(|| "default".to_string());
    let mut settings: ModelSettings = cfg.settings_for(&model_key);

    cliclack::intro(format!("local-llm config ({model_key})"))?;

    let engine = cliclack::select("Inference engine")
        .initial_value(settings.engine)
        .item(
            EngineKind::Omlx,
            "oMLX (native)",
            "Stable everyday engine with PLE SSD offload & prefix cache",
        )
        .item(
            EngineKind::Splash,
            "Splash (external engine)",
            "High-speed speculative decoding (DFlash2) via splash / splash-m1",
        )
        .interact()?;
    settings.engine = engine;

    let context_str: String = cliclack::input("Context window length (tokens)")
        .default_input(&settings.context_length.to_string())
        .validate(|input: &String| match input.trim().parse::<u32>() {
            Ok(v) if (4_096..=1_048_576).contains(&v) => Ok(()),
            _ => Err("Enter an integer between 4096 and 1048576"),
        })
        .interact()?;
    settings.context_length = context_str.trim().parse()?;

    let kv = cliclack::select("KV cache quantization scheme")
        .initial_value(settings.kv_scheme)
        .item(KvScheme::Affine8, "affine8", "Verified 8-bit KV for oMLX")
        .item(KvScheme::Int8, "int8", "8-bit KV for Splash")
        .item(
            KvScheme::Nvfp4,
            "nvfp4",
            "4-bit KV for Splash (~1.7x capacity)",
        )
        .item(KvScheme::Affine4, "affine4", "4-bit affine KV for oMLX")
        .item(KvScheme::Turboquant, "turboquant", "4-bit TurboQuant KV")
        .item(KvScheme::Bf16, "bf16", "Unquantized BF16 KV (highest RAM)")
        .interact()?;
    settings.kv_scheme = kv;

    let guard = cliclack::select("Memory guard tier")
        .initial_value(settings.memory_guard)
        .item(MemoryGuard::Safe, "safe", "Conservative memory headroom")
        .item(
            MemoryGuard::Balanced,
            "balanced",
            "Recommended 32 GB default",
        )
        .item(
            MemoryGuard::Aggressive,
            "aggressive",
            "Maximize context/cache",
        )
        .item(MemoryGuard::Off, "off", "Disable prefill memory guard")
        .interact()?;
    settings.memory_guard = guard;

    let ple = cliclack::select("Qwen 4 PLE SSD offload")
        .initial_value(settings.ple_offload)
        .item(
            PleOffloadMode::Auto,
            "auto",
            "Auto-enable when PLE tensors detected",
        )
        .item(PleOffloadMode::On, "on", "Always stream PLE table from SSD")
        .item(
            PleOffloadMode::Off,
            "off",
            "Keep full embeddings resident in RAM",
        )
        .interact()?;
    settings.ple_offload = ple;

    let thinking = cliclack::select("Thinking / reasoning mode")
        .initial_value(settings.thinking)
        .item(
            ThinkingMode::Off,
            "off",
            "Fast direct answers (recommended for agents)",
        )
        .item(
            ThinkingMode::Auto,
            "auto",
            "Enable Qwen 4 reasoning_effort normalization",
        )
        .interact()?;
    settings.thinking = thinking;

    let transport = cliclack::select("Network transport")
        .initial_value(cfg.transport)
        .item(
            TransportMode::ServeHttps,
            "serve-https",
            "Tailscale Serve HTTPS (trusted TLS, 127.0.0.1 gateway)",
        )
        .item(
            TransportMode::TailnetHttp,
            "tailnet-http",
            "Direct WireGuard HTTP on Tailscale 100.x.y.z IP",
        )
        .item(
            TransportMode::LocalOnly,
            "local-only",
            "Loopback only (127.0.0.1)",
        )
        .interact()?;
    cfg.transport = transport;

    settings.validate()?;
    cfg.model_settings.insert(model_key, settings);
    cfg.save(&config_path)?;

    cliclack::outro(format!(
        "Saved {} — run `local-llm restart` to apply.",
        config_path.display()
    ))?;
    Ok(())
}
