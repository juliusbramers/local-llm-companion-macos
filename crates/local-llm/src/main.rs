mod cli;
mod commands;
mod ui;

use std::process::ExitCode;

use clap::Parser;
use owo_colors::OwoColorize;
use tracing_subscriber::EnvFilter;

use crate::cli::{Cli, Command};

fn init_tracing(default_info: bool) {
    let default_level = if default_info { "info" } else { "warn" };
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_target(false)
        .try_init();
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let json_mode = cli.json;
    init_tracing(matches!(cli.command, Command::Serve));

    if let Err(err) = commands::dispatch(cli).await {
        if json_mode {
            let payload = serde_json::json!({
                "error": format!("{err:#}"),
            });
            eprintln!("{payload}");
        } else {
            eprintln!("{} {err:#}", "error:".red().bold());
        }
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use clap::Parser;
    use local_llm_core::{
        AuthStore, Config, EngineKind, KvScheme, MemoryGuard, PleOffloadMode, ProfileStore,
        ThinkingMode, TransportMode,
    };
    use local_llm_service::tailscale::TailscaleStatus;

    use crate::cli::{
        Cli, ClientConfigFormat, Command, ConfigCommand, KeyCommand, ModelCommand, ProfileCommand,
        RollbackTarget, ServiceCommand, TailscaleCommand, UpdateTarget,
    };
    use crate::commands::dispatch;
    use crate::commands::tailscale::{compute_base_url, render_client_snippet};
    use crate::ui;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct HermeticRoot {
        path: PathBuf,
    }

    impl HermeticRoot {
        fn new(label: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "local-llm-cli-test-{label}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create hermetic test root");
            Self { path }
        }

        fn arg(&self) -> String {
            self.path.to_string_lossy().into_owned()
        }
    }

    impl Drop for HermeticRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn clap_parses_all_subcommands_and_flags() {
        let init = Cli::try_parse_from([
            "local-llm",
            "--non-interactive",
            "init",
            "--model",
            "qwen4-4bit",
            "--profile",
            "qwen4-daily",
            "--transport",
            "tailnet-http",
            "--skip-tailscale",
            "--skip-service",
        ])
        .expect("parse init");
        assert!(init.non_interactive);
        assert!(matches!(init.command, Command::Init(_)));

        let doctor = Cli::try_parse_from(["local-llm", "--json", "doctor", "--smoke"])
            .expect("parse doctor");
        assert!(doctor.json);
        assert!(matches!(doctor.command, Command::Doctor(a) if a.smoke));

        let serve = Cli::try_parse_from(["local-llm", "serve"]).expect("parse serve");
        assert!(matches!(serve.command, Command::Serve));

        let logs = Cli::try_parse_from(["local-llm", "logs", "-f", "--engine", "--lines", "50"])
            .expect("parse logs");
        assert!(matches!(
            logs.command,
            Command::Logs(a) if a.follow && a.engine && !a.gateway && a.lines == 50
        ));

        let svc_install =
            Cli::try_parse_from(["local-llm", "service", "install", "--no-caffeinate"])
                .expect("parse service install");
        assert!(matches!(
            svc_install.command,
            Command::Service {
                command: ServiceCommand::Install(a)
            } if a.no_caffeinate
        ));

        let model_pull = Cli::try_parse_from([
            "local-llm",
            "model",
            "pull",
            "qwen4-oq3h",
            "--trust-remote-code",
        ])
        .expect("parse model pull");
        assert!(matches!(
            model_pull.command,
            Command::Model {
                command: ModelCommand::Pull(a)
            } if a.reference.as_deref() == Some("qwen4-oq3h") && a.trust_remote_code
        ));

        let model_use = Cli::try_parse_from([
            "local-llm",
            "model",
            "use",
            "qwen4-4bit",
            "--profile",
            "qwen4-fast",
            "--no-restart",
        ])
        .expect("parse model use");
        assert!(matches!(
            model_use.command,
            Command::Model {
                command: ModelCommand::Use(a)
            } if a.model == "qwen4-4bit" && a.profile.as_deref() == Some("qwen4-fast") && a.no_restart
        ));

        let cfg_set = Cli::try_parse_from([
            "local-llm",
            "config",
            "set",
            "--context",
            "98304",
            "--max-tokens",
            "8192",
            "--kv",
            "affine8",
            "--memory-guard",
            "balanced",
            "--memory-guard-gb",
            "22.5",
            "--engine",
            "omlx",
            "--ple-offload",
            "on",
            "--expert-residency",
            "70",
            "--hot-cache-mb",
            "1024",
            "--thinking",
            "auto",
            "--temperature",
            "0.7",
            "--top-p",
            "0.8",
            "--top-k",
            "20",
            "--presence-penalty",
            "0.1",
            "--gateway-port",
            "8787",
            "--engine-port",
            "8788",
            "--transport",
            "serve-https",
            "--tailscale-https-port",
            "443",
            "--max-concurrent",
            "1",
            "--prefill-timeout",
            "1800",
            "--stream-idle-timeout",
            "300",
            "--prevent-sleep",
            "true",
        ])
        .expect("parse config set");
        match cfg_set.command {
            Command::Config {
                command: Some(ConfigCommand::Set(a)),
            } => {
                assert_eq!(a.context, Some(98_304));
                assert_eq!(a.kv, Some(KvScheme::Affine8));
                assert_eq!(a.memory_guard, Some(MemoryGuard::Balanced));
                assert_eq!(a.engine, Some(EngineKind::Omlx));
                assert_eq!(a.ple_offload, Some(PleOffloadMode::On));
                assert_eq!(a.thinking, Some(ThinkingMode::Auto));
                assert_eq!(a.transport, Some(TransportMode::ServeHttps));
            }
            other => panic!("unexpected parsed command: {other:?}"),
        }

        let key_recreate =
            Cli::try_parse_from(["local-llm", "key", "recreate"]).expect("parse key recreate");
        assert!(matches!(
            key_recreate.command,
            Command::Key {
                command: KeyCommand::Rotate
            }
        ));

        let prof_save = Cli::try_parse_from([
            "local-llm",
            "profile",
            "save",
            "my-fast",
            "--description",
            "Fast coding",
        ])
        .expect("parse profile save");
        assert!(matches!(
            prof_save.command,
            Command::Profile {
                command: ProfileCommand::Save { name, description }
            } if name == "my-fast" && description.as_deref() == Some("Fast coding")
        ));

        let ts_enable = Cli::try_parse_from([
            "local-llm",
            "tailscale",
            "enable",
            "--transport",
            "tailnet-http",
            "--https-port",
            "8443",
        ])
        .expect("parse tailscale enable");
        assert!(matches!(
            ts_enable.command,
            Command::Tailscale {
                command: TailscaleCommand::Enable(a)
            } if a.transport == TransportMode::TailnetHttp && a.https_port == 8443
        ));

        let update =
            Cli::try_parse_from(["local-llm", "update", "--check", "--component", "splash"])
                .expect("parse update");
        assert!(matches!(
            update.command,
            Command::Update(a) if a.check && a.component == UpdateTarget::Splash
        ));

        let rollback = Cli::try_parse_from(["local-llm", "rollback", "--component", "omlx"])
            .expect("parse rollback");
        assert!(matches!(
            rollback.command,
            Command::Rollback(a) if a.component == RollbackTarget::Omlx
        ));
    }

    #[test]
    fn client_config_renders_all_four_formats_without_leaking_secrets() {
        let base_url = "https://mac-studio.example.ts.net/v1";
        let model_id = "qwen4-4bit";

        let openai = render_client_snippet(ClientConfigFormat::Openai, base_url, model_id);
        assert!(openai.contains("OPENAI_BASE_URL=\"https://mac-studio.example.ts.net/v1\""));
        assert!(openai.contains("$LOCAL_LLM_API_KEY"));
        assert!(openai.contains("qwen4-4bit"));

        let hermes = render_client_snippet(ClientConfigFormat::Hermes, base_url, model_id);
        assert!(hermes.contains("provider: custom"));
        assert!(hermes.contains(base_url));
        assert!(hermes.contains("$LOCAL_LLM_API_KEY"));

        let opencode = render_client_snippet(ClientConfigFormat::Opencode, base_url, model_id);
        let parsed: serde_json::Value =
            serde_json::from_str(&opencode).expect("opencode snippet must be valid JSON");
        assert_eq!(
            parsed["provider"]["local-llm"]["options"]["baseURL"],
            base_url
        );
        assert_eq!(
            parsed["provider"]["local-llm"]["options"]["apiKey"],
            "{env:LOCAL_LLM_API_KEY}"
        );

        let curl = render_client_snippet(ClientConfigFormat::Curl, base_url, model_id);
        assert!(curl.contains("Authorization: Bearer $LOCAL_LLM_API_KEY"));
        assert!(curl.contains("https://mac-studio.example.ts.net/v1/chat/completions"));
    }

    #[test]
    fn compute_base_url_respects_transport_mode() {
        let ts = TailscaleStatus {
            installed: true,
            cli_path: None,
            backend_state: "Running".to_string(),
            ipv4: Some("100.82.14.9".to_string()),
            dns_name: Some("mac-studio.example.ts.net".to_string()),
            magic_dns_enabled: true,
            https_enabled: true,
            auth_url: None,
            serve_active_url: Some("https://mac-studio.example.ts.net".to_string()),
            health_warnings: Vec::new(),
        };

        let cfg_https = Config::default();
        assert_eq!(
            compute_base_url(&cfg_https, Some(&ts)),
            "https://mac-studio.example.ts.net/v1"
        );

        let cfg_http = Config {
            transport: TransportMode::TailnetHttp,
            gateway_port: 8787,
            ..Config::default()
        };
        assert_eq!(
            compute_base_url(&cfg_http, Some(&ts)),
            "http://100.82.14.9:8787/v1"
        );

        let cfg_local = Config {
            transport: TransportMode::LocalOnly,
            gateway_port: 8787,
            ..Config::default()
        };
        assert_eq!(
            compute_base_url(&cfg_local, Some(&ts)),
            "http://127.0.0.1:8787/v1"
        );
    }

    #[test]
    fn ui_formatting_helpers_produce_clean_strings() {
        assert_eq!(ui::format_bytes(512), "512 B");
        assert_eq!(ui::format_bytes(2048), "2.0 KiB");
        assert_eq!(ui::format_bytes(5 * 1024 * 1024), "5.0 MiB");
        assert_eq!(ui::format_bytes(32 * 1024 * 1024 * 1024), "32.00 GiB");
        assert_eq!(ui::bytes_to_gib_u64(32 * 1024 * 1024 * 1024), 32);
        assert_eq!(ui::format_duration_secs(45), "45s");
        assert_eq!(ui::format_duration_secs(125), "2m 5s");
        assert_eq!(ui::format_duration_secs(3661), "1h 1m 1s");
    }

    #[tokio::test]
    async fn hermetic_config_profile_and_key_commands_round_trip() {
        let root = HermeticRoot::new("e2e");
        let root_arg = root.arg();

        // 1. config set updates config.toml atomically.
        let cli_set = Cli::try_parse_from([
            "local-llm",
            "--json",
            "--non-interactive",
            "--root",
            &root_arg,
            "config",
            "set",
            "--context",
            "81920",
            "--kv",
            "affine8",
            "--expert-residency",
            "70",
            "--transport",
            "local-only",
        ])
        .expect("parse set");
        dispatch(cli_set).await.expect("run config set");

        let paths = ui::resolve_app_paths(Some(&root.path)).expect("paths");
        let loaded_cfg = Config::load_or_default(&paths.config_file()).expect("load cfg");
        assert_eq!(loaded_cfg.transport, TransportMode::LocalOnly);
        assert_eq!(loaded_cfg.settings_for("default").context_length, 81_920);
        assert_eq!(
            loaded_cfg.settings_for("default").expert_residency_pct,
            Some(70)
        );

        // 2. profile save, use, and delete against hermetic root.
        let cli_prof_save = Cli::try_parse_from([
            "local-llm",
            "--json",
            "--root",
            &root_arg,
            "profile",
            "save",
            "pilot-80k",
            "--description",
            "Hermetic 80k test profile",
        ])
        .expect("parse profile save");
        dispatch(cli_prof_save).await.expect("run profile save");

        let store = ProfileStore::load(&paths.profiles_file()).expect("load profiles");
        let saved = store.get("pilot-80k").expect("saved profile exists");
        assert_eq!(saved.settings.context_length, 81_920);

        let cli_prof_use = Cli::try_parse_from([
            "local-llm",
            "--json",
            "--root",
            &root_arg,
            "profile",
            "use",
            "qwen4-daily",
        ])
        .expect("parse profile use");
        dispatch(cli_prof_use).await.expect("run profile use");

        let after_use = Config::load_or_default(&paths.config_file()).expect("load cfg after use");
        assert_eq!(after_use.active_profile.as_deref(), Some("qwen4-daily"));
        assert_eq!(after_use.active_model.as_deref(), Some("qwen4-4bit"));

        let cli_prof_del = Cli::try_parse_from([
            "local-llm",
            "--json",
            "--root",
            &root_arg,
            "profile",
            "delete",
            "pilot-80k",
        ])
        .expect("parse profile delete");
        dispatch(cli_prof_del).await.expect("run profile delete");
        let store_after = ProfileStore::load(&paths.profiles_file()).expect("reload profiles");
        assert!(store_after.get("pilot-80k").is_none());

        // 3. key rotate creates auth.json (0600, SHA-256 only) and key show succeeds.
        let cli_key_rot =
            Cli::try_parse_from(["local-llm", "--json", "--root", &root_arg, "key", "rotate"])
                .expect("parse key rotate");
        dispatch(cli_key_rot).await.expect("run key rotate");

        let auth = AuthStore::load(&paths.auth_file()).expect("load auth.json");
        assert!(auth.key_id.starts_with("sk-local-"));
        assert_eq!(auth.sha256_hex.len(), 64);

        let cli_key_show =
            Cli::try_parse_from(["local-llm", "--json", "--root", &root_arg, "key", "show"])
                .expect("parse key show");
        dispatch(cli_key_show).await.expect("run key show");
    }

    #[tokio::test]
    async fn hermetic_uninstall_dry_run_keep_models_and_purge_models() {
        let root = HermeticRoot::new("uninstall");
        let root_arg = root.arg();
        let paths = ui::resolve_app_paths(Some(&root.path)).expect("paths");
        paths.ensure_dirs().expect("ensure dirs");

        // Populate fake confined data: config, auth, runtime, log, cache, plist, and a model weight.
        Config::default()
            .save(&paths.config_file())
            .expect("save config");
        let (_, auth) = local_llm_core::generate_api_key();
        auth.save(&paths.auth_file()).expect("save auth");
        fs::write(paths.gateway_log(), "log line\n").expect("write log");
        fs::write(paths.downloads_cache_dir().join("part.bin"), "cache").expect("write cache");
        fs::create_dir_all(paths.launch_agents_dir()).expect("create launch_agents dir");
        fs::write(paths.launch_agent_plist(), "<plist/>").expect("write plist");
        let model_file = paths.models_store_dir().join("qwen4-4bit.safetensors");
        fs::write(&model_file, vec![0u8; 1024]).expect("write model");

        // 1. --dry-run changes nothing.
        let cli_dry = Cli::try_parse_from([
            "local-llm",
            "--json",
            "--non-interactive",
            "--root",
            &root_arg,
            "uninstall",
            "--dry-run",
            "--purge-models",
        ])
        .expect("parse dry-run");
        dispatch(cli_dry).await.expect("run dry-run");
        assert!(paths.config_file().exists());
        assert!(paths.auth_file().exists());
        assert!(model_file.exists());

        // 2. --keep-models --yes removes app data, keys, logs, caches, plist but keeps models/.
        let cli_keep = Cli::try_parse_from([
            "local-llm",
            "--json",
            "--non-interactive",
            "--root",
            &root_arg,
            "uninstall",
            "--keep-models",
            "--yes",
        ])
        .expect("parse keep-models");
        dispatch(cli_keep).await.expect("run keep-models");
        assert!(!paths.config_file().exists());
        assert!(!paths.auth_file().exists());
        assert!(!paths.launch_agent_plist().exists());
        assert!(!paths.logs_dir().exists());
        assert!(!paths.caches_dir().exists());
        assert!(!paths.runtimes_dir().exists());
        assert!(model_file.exists(), "models must remain with --keep-models");

        // 3. --purge-models --yes wipes the remaining confined models/ and app_support root cleanly.
        let cli_purge = Cli::try_parse_from([
            "local-llm",
            "--json",
            "--non-interactive",
            "--root",
            &root_arg,
            "uninstall",
            "--purge-models",
            "--yes",
        ])
        .expect("parse purge-models");
        dispatch(cli_purge).await.expect("run purge-models");
        assert!(!paths.models_dir().exists());
        assert!(!paths.app_support_dir().exists());
    }
}
