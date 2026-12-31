use anyhow::{Context, Result};
use local_llm_core::{
    Config, EngineKind, KvScheme, OMLX_V0_8_9, ProfileStore, RuntimeState, TransportMode,
    find_catalog_entry, generate_api_key, recommend_for_ram,
};
use local_llm_macos::{ChipTier, probe_hardware};
use local_llm_service::engines::{provision_omlx, provision_splash, select_splash_runtime};
use local_llm_service::tailscale::{
    EnableServeOutcome, enable_tailscale_serve, query_tailscale_status, tailscale_install_hint,
};
use owo_colors::OwoColorize;
use serde::Serialize;

use crate::cli::{ClientConfigFormat, InitArgs, ServiceInstallArgs};
use crate::commands::CommandContext;
use crate::commands::model::{ensure_dflash2_draft, prompt_for_model_ref, pull_model_ref};
use crate::commands::service::{run_service_install, run_start};
use crate::commands::tailscale::{compute_base_url, render_client_snippet};
use crate::ui;

#[derive(Debug, Serialize)]
struct InitOutput {
    model_id: String,
    profile: String,
    engine: EngineKind,
    transport: TransportMode,
    base_url: String,
    key_id: String,
    api_key: String,
    omlx_version: String,
    splash_version: Option<String>,
    service_started: bool,
}

pub async fn run(ctx: &CommandContext, args: InitArgs) -> Result<()> {
    ctx.paths.ensure_dirs()?;
    let interactive = ctx.is_interactive();

    if interactive {
        cliclack::intro("local-llm — Apple Silicon Setup Wizard")?;
    }

    // 1. Hardware probe.
    let hw = probe_hardware().ok();
    let ram_gb = hw
        .as_ref()
        .map(|h| ui::bytes_to_gib_u64(h.physical_memory_bytes))
        .unwrap_or(32);
    let chip_tier = hw.as_ref().map(|h| h.chip_tier).unwrap_or(ChipTier::M1M2);

    if let Some(hw_info) = &hw {
        let summary = format!(
            "{} · {} GiB unified RAM · Metal working set {} · macOS {}.{}.{} ({}) · Splash: {}",
            hw_info.chip_name,
            ram_gb,
            ui::format_bytes(hw_info.recommended_max_working_set_bytes),
            hw_info.os_version.major,
            hw_info.os_version.minor,
            hw_info.os_version.patch,
            hw_info.os_version.build,
            if hw_info.os_version.supports_splash() {
                "supported"
            } else {
                "requires macOS 26.4+"
            }
        );
        if interactive {
            cliclack::log::info(summary)?;
        } else if !ctx.json {
            println!("{} {summary}", "i".cyan());
        }
    }

    // 2. Profile & model selection.
    let recommended = recommend_for_ram(ram_gb);
    let profile_store = ProfileStore::load(&ctx.paths.profiles_file())?;
    let default_profile_name = if ram_gb >= 64 {
        "qwen4-128k-64g"
    } else if ram_gb >= 32 {
        "qwen4-daily"
    } else {
        "qwen36-safe"
    };

    let explicit_profile = args.profile.is_some();
    let explicit_model = args.model.is_some();

    let (active_profile_name, mut base_settings, profile_model_alias) =
        if let Some(p) = args.profile {
            let chosen = profile_store
                .get(&p)
                .with_context(|| format!("unknown profile '{p}'"))?;
            (Some(chosen.name), chosen.settings, chosen.model_alias)
        } else if explicit_model {
            // When the user explicitly selects a model (e.g. `--model muse-glimmer-1.5-30b`) without
            // specifying `--profile`, seed from catalog defaults (engine, draft model, KV scheme).
            let mut settings = local_llm_core::ModelSettings::default();
            if let Some(entry) = args.model.as_deref().and_then(find_catalog_entry) {
                settings.engine = entry.default_engine;
                if settings.engine == EngineKind::Splash {
                    settings.kv_scheme = KvScheme::Int8;
                    settings.draft_model = entry.dflash2_draft.map(ToString::to_string);
                }
            }
            (None, settings, None)
        } else if interactive {
            let mut sel = cliclack::select("Choose a starting tuning profile")
                .initial_value(default_profile_name.to_string());
            for p in profile_store.list() {
                sel = sel.item(p.name.clone(), p.name.clone(), p.description);
            }
            let picked = sel.interact()?;
            let chosen = profile_store
                .get(&picked)
                .with_context(|| format!("unknown profile '{picked}'"))?;
            (Some(chosen.name), chosen.settings, chosen.model_alias)
        } else {
            let chosen = profile_store
                .get(default_profile_name)
                .with_context(|| format!("unknown profile '{default_profile_name}'"))?;
            (Some(chosen.name), chosen.settings, chosen.model_alias)
        };

    let _ = explicit_profile;

    let model_ref = if let Some(m) = args.model {
        m
    } else if interactive {
        let use_recommended = cliclack::confirm(format!(
            "Use recommended model `{}` ({}, {:.1} GB disk, ~{:.1} GB resident)?",
            recommended.alias, recommended.repo_id, recommended.disk_gb, recommended.resident_gb
        ))
        .initial_value(true)
        .interact()?;
        if use_recommended {
            recommended.alias.to_string()
        } else {
            prompt_for_model_ref()?
        }
    } else {
        profile_model_alias.unwrap_or_else(|| recommended.alias.to_string())
    };

    // 3. Provision private oMLX v0.8.9 (+ adaptive Splash if selected).
    let state_path = ctx.paths.state_file();
    let mut runtime_state = RuntimeState::load(&state_path)?;

    if runtime_state.active_omlx_version.as_deref() != Some(OMLX_V0_8_9.version) {
        let (pb, cb) = ui::create_download_progress(
            &format!("Provisioning oMLX v{}", OMLX_V0_8_9.version),
            OMLX_V0_8_9.size_bytes,
            ctx.json,
        );
        let res = provision_omlx(&ctx.paths, &OMLX_V0_8_9, Some(cb)).await;
        pb.finish_and_clear();
        res.context("failed to provision oMLX runtime")?;
        runtime_state.active_omlx_version = Some(OMLX_V0_8_9.version.to_string());
        runtime_state.save(&state_path)?;
    }

    let selected_engine = base_settings.engine;
    let mut splash_version_installed = runtime_state.active_splash_version.clone();
    if selected_engine == EngineKind::Splash {
        let (variant_name, pinned_splash) = select_splash_runtime(chip_tier);
        if runtime_state.active_splash_version.as_deref() != Some(pinned_splash.version) {
            let (pb, cb) = ui::create_download_progress(
                &format!(
                    "Provisioning Splash ({variant_name}) v{}",
                    pinned_splash.version
                ),
                pinned_splash.size_bytes,
                ctx.json,
            );
            let res = provision_splash(&ctx.paths, chip_tier, Some(cb)).await;
            pb.finish_and_clear();
            let (variant, _wrapper) = res.context("failed to provision Splash runtime")?;
            runtime_state.active_splash_version = Some(pinned_splash.version.to_string());
            runtime_state.splash_variant = Some(variant);
            runtime_state.save(&state_path)?;
            splash_version_installed = Some(pinned_splash.version.to_string());
        }
    }

    // 4. Download selected model (+ DFlash2 draft if Splash engine & model supports it).
    let installed = pull_model_ref(ctx, &model_ref, args.trust_remote_code).await?;

    if base_settings.engine == EngineKind::Splash && base_settings.draft_model.is_some() {
        let _ = ensure_dflash2_draft(ctx).await?;
    }

    // 5. Generate single active API key (store SHA-256 hash only).
    let (raw_key, auth_store) = generate_api_key();
    auth_store.save(&ctx.paths.auth_file())?;

    // 6. Tailscale transport setup.
    let mut cfg = Config::load_or_default(&ctx.paths.config_file())?;
    cfg.active_model = Some(installed.id.clone());
    cfg.active_profile = active_profile_name.clone();
    base_settings.trust_remote_code = installed.trust_remote_code;
    cfg.model_settings
        .insert(installed.id.clone(), base_settings);

    let chosen_transport = if args.skip_tailscale {
        TransportMode::LocalOnly
    } else if let Some(t) = args.transport {
        t
    } else if interactive {
        cliclack::select("Choose network transport")
            .initial_value(TransportMode::ServeHttps)
            .item(
                TransportMode::ServeHttps,
                "Tailscale Serve HTTPS (recommended)",
                "Trusted HTTPS URL on your tailnet (gateway binds 127.0.0.1)",
            )
            .item(
                TransportMode::TailnetHttp,
                "Tailnet Direct HTTP (zero Admin Console clicks)",
                "WireGuard-encrypted HTTP directly on your 100.x.y.z Tailscale IP",
            )
            .item(
                TransportMode::LocalOnly,
                "Localhost only",
                "Only reachable on this Mac (http://127.0.0.1:8787/v1)",
            )
            .interact()?
    } else {
        TransportMode::ServeHttps
    };

    cfg.transport = chosen_transport;

    let ts_status = if !args.skip_tailscale && chosen_transport != TransportMode::LocalOnly {
        match query_tailscale_status() {
            Ok(ts) if !ts.installed => {
                if interactive {
                    cliclack::log::warning(format!(
                        "Tailscale not found. {}",
                        tailscale_install_hint()
                    ))?;
                }
                cfg.transport = TransportMode::LocalOnly;
                Some(ts)
            }
            Ok(ts) if ts.backend_state != "Running" => {
                if interactive {
                    cliclack::log::warning(format!(
                        "Tailscale is not connected (state: {}). Falling back to local-only for now.",
                        ts.backend_state
                    ))?;
                }
                cfg.transport = TransportMode::LocalOnly;
                Some(ts)
            }
            Ok(ts) => {
                if chosen_transport == TransportMode::ServeHttps {
                    match enable_tailscale_serve(cfg.gateway_port, cfg.tailscale_https_port) {
                        Ok(EnableServeOutcome::Configured { url }) => {
                            if interactive {
                                cliclack::log::success(format!(
                                    "Tailscale Serve HTTPS active at {url}/v1"
                                ))?;
                            }
                        }
                        Ok(EnableServeOutcome::ConsentRequired { consent_url, .. }) => {
                            if interactive {
                                cliclack::note(
                                    "Tailscale HTTPS Consent Required",
                                    format!(
                                        "Open this URL once in your browser to enable Tailscale Serve HTTPS:\n{consent_url}\nThen run `local-llm tailscale enable`."
                                    ),
                                )?;
                            }
                        }
                        Err(err) => {
                            if interactive {
                                cliclack::log::warning(format!(
                                    "Could not enable Tailscale Serve automatically: {err}"
                                ))?;
                            }
                        }
                    }
                }
                Some(ts)
            }
            Err(_) => {
                cfg.transport = TransportMode::LocalOnly;
                None
            }
        }
    } else {
        None
    };

    cfg.save(&ctx.paths.config_file())?;

    // 7. Install & start launchd LaunchAgent unless --skip-service.
    let mut service_started = false;
    if !args.skip_service {
        let use_caffeinate = if interactive {
            cliclack::confirm("Keep Mac awake while the LaunchAgent runs (`caffeinate -i`)?")
                .initial_value(true)
                .interact()?
        } else {
            true
        };
        run_service_install(
            ctx,
            ServiceInstallArgs {
                no_caffeinate: !use_caffeinate,
            },
        )?;
        run_start(ctx).await?;
        service_started = true;
    }

    let base_url = compute_base_url(&cfg, ts_status.as_ref());

    if ctx.json {
        return ui::print_json(&InitOutput {
            model_id: installed.id,
            profile: active_profile_name.unwrap_or_else(|| "default".to_string()),
            engine: selected_engine,
            transport: cfg.transport,
            base_url,
            key_id: auth_store.key_id,
            api_key: raw_key,
            omlx_version: OMLX_V0_8_9.version.to_string(),
            splash_version: splash_version_installed,
            service_started,
        });
    }

    let snippet = render_client_snippet(ClientConfigFormat::Openai, &base_url, &installed.id);
    if interactive {
        cliclack::note(
            "API Key (shown ONCE — save it now)",
            format!("Key ID: {}\nBearer: {raw_key}", auth_store.key_id),
        )?;
        cliclack::note("Client Configuration", snippet)?;
        cliclack::outro(
            "Setup complete! Run `local-llm doctor --smoke` to verify live inference.",
        )?;
    } else {
        println!("{} Setup complete.", "✓".green().bold());
        println!("  Base URL: {base_url}");
        println!("  Model ID: {}", installed.id);
        println!("  API Key (shown once): {raw_key}");
        println!();
        print!("{snippet}");
    }

    Ok(())
}
