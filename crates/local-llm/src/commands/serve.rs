use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use local_llm_core::{
    AuthStore, Config, ModelsRegistry, RuntimeState, SleepAssertionMode, ThinkingMode,
    TransportMode,
};
use local_llm_macos::SleepAssertion;
use local_llm_service::engines::build_launch_plan;
use local_llm_service::gateway::{ActiveKeyState, AvailableModelInfo, GatewayConfig, GatewayState};
use local_llm_service::supervisor::{
    EngineLaunchSpec, Supervisor, SupervisorConfig, validate_bind_addr,
};
use local_llm_service::tailscale::query_tailscale_status;
use local_llm_service::updates::UpdateManager;
use tracing::{info, warn};

use crate::commands::CommandContext;

pub async fn run(ctx: &CommandContext) -> Result<()> {
    ctx.paths.ensure_dirs()?;

    if let Some(recovered) = UpdateManager::recover_interrupted_journal(&ctx.paths)? {
        warn!(
            component = %recovered.component,
            from = ?recovered.from_version,
            to = %recovered.to_version,
            phase = %recovered.phase,
            "recovered interrupted update journal on daemon startup"
        );
    }

    let config =
        Config::load_or_default(&ctx.paths.config_file()).context("failed to load config.toml")?;
    let registry =
        ModelsRegistry::load(&ctx.paths.models_file()).context("failed to load models.json")?;
    let runtime_state =
        RuntimeState::load(&ctx.paths.state_file()).context("failed to load state.json")?;

    let auth_path = ctx.paths.auth_file();
    if !auth_path.exists() {
        bail!(
            "no API key store found at {}; run `local-llm init` or `local-llm key rotate` first",
            auth_path.display()
        );
    }
    let auth_store = AuthStore::load(&auth_path)
        .with_context(|| format!("failed to load {}", auth_path.display()))?;

    let active_model_id = config.active_model.as_deref().ok_or_else(|| {
        anyhow::anyhow!(
            "no active model configured in {}; run `local-llm init` or `local-llm model use <model>`",
            ctx.paths.config_file().display()
        )
    })?;

    let installed = registry.get(active_model_id).ok_or_else(|| {
        anyhow::anyhow!(
            "active model '{active_model_id}' is not installed in {}; run `local-llm model pull {active_model_id}`",
            ctx.paths.models_file().display()
        )
    })?;

    let settings = config.settings_for(&installed.id);
    let (family, reasoning_capability) = if installed.family == local_llm_core::ModelFamily::Generic
        && installed.reasoning_capability == local_llm_core::ReasoningCapability::None
    {
        local_llm_core::classify_model_family(
            None,
            &installed.repo_id,
            &installed.id,
            installed.has_ple_tensors,
        )
    } else {
        (installed.family, installed.reasoning_capability)
    };
    let validation_warnings = settings
        .validate_for_model(family, installed.native_context_length)
        .context("incompatible model settings")?;
    for warning in validation_warnings {
        warn!(model = %installed.id, "{warning}");
    }

    let draft_dir = resolve_draft_dir(&ctx.paths.drafts_dir(), settings.draft_model.as_deref());

    let plan = build_launch_plan(
        &ctx.paths,
        &config,
        installed,
        &settings,
        &runtime_state,
        draft_dir.as_deref(),
    )
    .context("failed to build oMLX launch plan")?;

    let bind_addr = resolve_gateway_bind_addr(&config)?;
    validate_bind_addr(bind_addr)?;

    let thinking_enabled = matches!(settings.thinking, ThinkingMode::Auto);

    let engine_spec = EngineLaunchSpec {
        cli_path: plan.cli_path,
        argv: plan.argv,
        env: plan.env.into_iter().collect(),
        engine_port: plan.engine_port,
        internal_inference_key: plan.internal_inference_key.clone(),
        active_model_id: plan.active_model_alias.clone(),
        upstream_model_id: plan.upstream_model_id.clone(),
        context_length: settings.context_length,
        max_tokens: settings.max_tokens,
        family,
        reasoning_capability,
        thinking_enabled,
        engine_log_path: ctx.paths.engine_log(),
    };

    let auth_state = ActiveKeyState::from_store(Some(&auth_store))?;
    let per_request_sleep =
        config.prevent_sleep && config.sleep_assertion_mode == SleepAssertionMode::OnDemand;
    let available_models = registry
        .list()
        .into_iter()
        .map(|m| {
            let s = config.settings_for(&m.id);
            AvailableModelInfo {
                id: m.id.clone(),
                context_length: s.context_length,
                max_tokens: s.max_tokens,
            }
        })
        .collect();
    let gateway_config = GatewayConfig {
        upstream_base_url: format!("http://127.0.0.1:{}", plan.engine_port),
        internal_inference_key: plan.internal_inference_key,
        active_model_id: plan.active_model_alias,
        upstream_model_id: plan.upstream_model_id,
        context_length: settings.context_length,
        max_tokens: settings.max_tokens,
        family,
        reasoning_capability,
        thinking_enabled,
        max_concurrent_requests: config.max_concurrent_requests,
        max_queued_requests: config.max_queued_requests,
        prefill_timeout_secs: config.prefill_timeout_secs,
        stream_idle_timeout_secs: config.stream_idle_timeout_secs,
        queue_wait_timeout_secs: config.queue_wait_timeout_secs,
        prevent_sleep: per_request_sleep,
        available_models,
    };
    let gateway_state = Arc::new(GatewayState::new(auth_state, gateway_config)?);

    // Hold daemon-lifetime IOPMAssertion when `prevent_sleep` is enabled in `always` mode.
    let _daemon_sleep_assertion = if config.prevent_sleep
        && config.sleep_assertion_mode == SleepAssertionMode::Always
    {
        match SleepAssertion::acquire("local-llm daemon active") {
            Ok(guard) => Some(guard),
            Err(err) => {
                warn!(error = %err, "unable to acquire daemon-lifetime IOKit sleep assertion; continuing");
                None
            }
        }
    } else {
        None
    };

    let mut sup_cfg = SupervisorConfig::new(
        ctx.paths.clone(),
        bind_addr,
        gateway_state,
        Some(engine_spec),
    );
    sup_cfg.engine_kind = settings.engine;
    sup_cfg.active_profile = config.active_profile.clone();
    sup_cfg.omlx_version = runtime_state.active_omlx_version.clone();
    sup_cfg.splash_version = runtime_state.active_splash_version.clone();

    info!(
        bind = %bind_addr,
        model = %installed.id,
        engine = %settings.engine,
        transport = %config.transport,
        "starting local-llm supervisor"
    );

    Supervisor::new(sup_cfg).run().await?;
    Ok(())
}

fn resolve_draft_dir(drafts_root: &std::path::Path, draft_ref: Option<&str>) -> Option<PathBuf> {
    let draft = draft_ref?;
    let direct = PathBuf::from(draft);
    if direct.is_dir() {
        return Some(direct);
    }
    let canonical = draft.replace('/', "__");
    let under_canonical = drafts_root.join(&canonical);
    if under_canonical.is_dir() {
        return Some(under_canonical);
    }
    let short_name = draft.rsplit('/').next().unwrap_or(draft);
    let under_short = drafts_root.join(short_name);
    if under_short.is_dir() {
        return Some(under_short);
    }
    None
}

fn resolve_gateway_bind_addr(config: &Config) -> Result<SocketAddr> {
    match config.transport {
        TransportMode::ServeHttps | TransportMode::LocalOnly => Ok(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            config.gateway_port,
        )),
        TransportMode::TailnetHttp => {
            let status = query_tailscale_status()
                .context("tailnet-http transport requires Tailscale to be installed and running")?;
            let ipv4_str = status.ipv4.ok_or_else(|| {
                anyhow::anyhow!(
                    "tailnet-http transport requires a Tailscale IPv4 address, but Tailscale state is '{}'",
                    status.backend_state
                )
            })?;
            let ip: Ipv4Addr = ipv4_str
                .parse()
                .with_context(|| format!("Tailscale returned invalid IPv4 address '{ipv4_str}'"))?;
            if ip.is_unspecified() {
                bail!("refusing to bind gateway to unspecified address 0.0.0.0");
            }
            Ok(SocketAddr::new(IpAddr::V4(ip), config.gateway_port))
        }
    }
}
