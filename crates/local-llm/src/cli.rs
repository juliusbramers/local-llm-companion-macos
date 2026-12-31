use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use local_llm_core::{
    EngineKind, KvScheme, MemoryGuard, PleOffloadMode, ThinkingMode, TransportMode,
};

#[derive(Debug, Parser)]
#[command(
    name = "local-llm",
    version,
    about = "Standalone Apple Silicon local LLM server and Tailscale OpenAI gateway",
    propagate_version = true
)]
pub struct Cli {
    /// Emit machine-readable JSON output where supported.
    #[arg(long, global = true)]
    pub json: bool,

    /// Disable interactive prompts and use defaults or explicit flags.
    #[arg(long, global = true)]
    pub non_interactive: bool,

    /// Override the root directory for app data, logs, caches, and LaunchAgents (for testing).
    #[arg(long, global = true, hide = true, value_name = "PATH")]
    pub root: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Guided interactive setup wizard for hardware, model, runtime, API key, and Tailscale.
    Init(InitArgs),

    /// Read-only hardware, Metal, memory, runtime, model, Tailscale, and service diagnostics.
    Doctor(DoctorArgs),

    /// Internal foreground daemon invoked by launchd (runs supervisor, gateway, and control socket).
    Serve,

    /// Start the local-llm LaunchAgent service.
    Start,

    /// Gracefully stop the local-llm service.
    Stop,

    /// Restart the local-llm service.
    Restart,

    /// Show live status of the running local-llm service.
    Status(StatusArgs),

    /// View or follow gateway and engine logs.
    Logs(LogsArgs),

    /// Manage the macOS launchd LaunchAgent plist.
    Service {
        #[command(subcommand)]
        command: ServiceCommand,
    },

    /// List, download, switch, and remove local models.
    Model {
        #[command(subcommand)]
        command: ModelCommand,
    },

    /// Inspect or modify server and active model configuration.
    Config {
        #[command(subcommand)]
        command: Option<ConfigCommand>,
    },

    /// List, inspect, apply, save, reset, or delete model tuning profiles.
    Profile {
        #[command(subcommand)]
        command: ProfileCommand,
    },

    /// Inspect or rotate the single active Bearer API key.
    Key {
        #[command(subcommand)]
        command: KeyCommand,
    },

    /// Check or configure Tailscale exposure (Serve HTTPS or Tailnet Direct HTTP).
    Tailscale {
        #[command(subcommand)]
        command: TailscaleCommand,
    },

    /// Print ready-to-paste client configuration snippets (OpenAI, Hermes, OpenCode, curl).
    ClientConfig(ClientConfigArgs),

    /// Check for or apply journaled non-breaking updates to CLI, oMLX, or Splash.
    Update(UpdateArgs),

    /// Roll back a runtime or CLI component to its previous verified version.
    Rollback(RollbackArgs),

    /// Uninstall local-llm, stop its service, and optionally remove downloaded models.
    Uninstall(UninstallArgs),
}

#[derive(Debug, Args)]
pub struct InitArgs {
    /// Model catalog alias, Hugging Face repo ID (`org/repo`), or Hugging Face URL.
    #[arg(long, value_name = "ALIAS_OR_URL")]
    pub model: Option<String>,

    /// Built-in or custom model profile to apply (e.g. `qwen4-daily`, `qwen4-fast`).
    #[arg(long, value_name = "NAME")]
    pub profile: Option<String>,

    /// Network transport mode (`serve-https`, `tailnet-http`, or `local-only`).
    #[arg(long, value_name = "TRANSPORT")]
    pub transport: Option<TransportMode>,

    /// Skip Tailscale discovery and configuration during setup.
    #[arg(long)]
    pub skip_tailscale: bool,

    /// Skip LaunchAgent installation and service startup during setup.
    #[arg(long)]
    pub skip_service: bool,

    /// Explicitly authorize `trust_remote_code` for models containing Python files (unattended setup).
    #[arg(long)]
    pub trust_remote_code: bool,
}

#[derive(Debug, Args)]
pub struct DoctorArgs {
    /// Run a live generation smoke probe against the running service over control.sock.
    #[arg(long)]
    pub smoke: bool,
}

#[derive(Debug, Args)]
pub struct StatusArgs {
    /// Run a live generation smoke probe against the running service.
    #[arg(long)]
    pub smoke: bool,
}

#[derive(Debug, Args)]
pub struct LogsArgs {
    /// Follow log output continuously.
    #[arg(short = 'f', long)]
    pub follow: bool,

    /// Show only engine logs (`engine.log`).
    #[arg(long)]
    pub engine: bool,

    /// Show only gateway logs (`gateway.log`).
    #[arg(long)]
    pub gateway: bool,

    /// Number of trailing lines to show per log file.
    #[arg(long, default_value_t = 100, value_name = "N")]
    pub lines: usize,
}

#[derive(Debug, Subcommand)]
pub enum ServiceCommand {
    /// Install the macOS launchd LaunchAgent plist.
    Install(ServiceInstallArgs),
    /// Unload and remove the macOS launchd LaunchAgent plist.
    Uninstall,
    /// Show LaunchAgent installation and load state.
    Status,
}

#[derive(Debug, Args)]
pub struct ServiceInstallArgs {
    /// Do not wrap the LaunchAgent command with `/usr/bin/caffeinate -i`.
    #[arg(long)]
    pub no_caffeinate: bool,
}

#[derive(Debug, Subcommand)]
pub enum ModelCommand {
    /// List installed models (use `--all` to include the full curated catalog).
    List(ModelListArgs),
    /// Download a model by catalog alias, Hugging Face repo ID, or URL (interactive if omitted).
    Pull(ModelPullArgs),
    /// Select the active model and notify or restart the running service.
    Use(ModelUseArgs),
    /// Remove a downloaded model from disk and the local registry.
    Remove(ModelRemoveArgs),
}

#[derive(Debug, Args)]
pub struct ModelListArgs {
    /// Include all curated catalog entries alongside installed models.
    #[arg(long)]
    pub all: bool,
}

#[derive(Debug, Args)]
pub struct ModelPullArgs {
    /// Catalog alias, `org/repo[:subdir]`, or Hugging Face URL. Prompts interactively if omitted.
    #[arg(value_name = "REF")]
    pub reference: Option<String>,

    /// Explicitly authorize `trust_remote_code` for models containing Python files.
    #[arg(long)]
    pub trust_remote_code: bool,
}

#[derive(Debug, Args)]
pub struct ModelUseArgs {
    /// Installed model ID, canonical key, or repo ID.
    #[arg(value_name = "MODEL")]
    pub model: String,

    /// Also apply a named profile when switching models.
    #[arg(long, value_name = "NAME")]
    pub profile: Option<String>,

    /// Update config without notifying or restarting the running service.
    #[arg(long)]
    pub no_restart: bool,
}

#[derive(Debug, Args)]
pub struct ModelRemoveArgs {
    /// Installed model ID, canonical key, or repo ID to remove.
    #[arg(value_name = "MODEL")]
    pub model: String,

    /// Skip confirmation prompt.
    #[arg(long, short = 'y')]
    pub yes: bool,

    /// Allow removing the currently active model.
    #[arg(long)]
    pub force: bool,
}

#[derive(Debug, Subcommand)]
pub enum ConfigCommand {
    /// Display current server and active model configuration.
    Show,
    /// Update one or more server or active model configuration fields.
    Set(ConfigSetArgs),
}

#[derive(Debug, Args, Default)]
pub struct ConfigSetArgs {
    /// Context window length in tokens (4096..=1048576).
    #[arg(long, value_name = "N")]
    pub context: Option<u32>,

    /// Default max reply tokens reserved per generation.
    #[arg(long, value_name = "N")]
    pub max_tokens: Option<u32>,

    /// KV cache quantization scheme (`affine8`, `affine4`, `turboquant`, `int8`, `nvfp4`, `bf16`).
    #[arg(long, value_name = "SCHEME")]
    pub kv: Option<KvScheme>,

    /// Memory guard tier (`off`, `safe`, `balanced`, `aggressive`).
    #[arg(long, value_name = "TIER")]
    pub memory_guard: Option<MemoryGuard>,

    /// Explicit memory guard ceiling in GiB.
    #[arg(long, value_name = "GB")]
    pub memory_guard_gb: Option<f32>,

    /// Inference engine (`omlx` or `splash`).
    #[arg(long, value_name = "ENGINE")]
    pub engine: Option<EngineKind>,

    /// Qwen 4 Per-Layer Embedding SSD offload mode (`auto`, `on`, `off`).
    #[arg(long, value_name = "MODE")]
    pub ple_offload: Option<PleOffloadMode>,

    /// MoE expert residency percentage (1..=100).
    #[arg(long, value_name = "PCT")]
    pub expert_residency: Option<u8>,

    /// RAM prefix hot-cache size in MB.
    #[arg(long, value_name = "MB")]
    pub hot_cache_mb: Option<u32>,

    /// Enable or disable SSD prefix cache (decoupled from RAM hot cache).
    #[arg(long, value_name = "BOOL")]
    pub ssd_prefix_cache: Option<bool>,

    /// Prefill step size in tokens (128..=8192) for long-context memory pacing.
    #[arg(long, value_name = "N")]
    pub prefill_step_size: Option<u32>,

    /// Thinking / reasoning mode (`off` or `auto`).
    #[arg(long, value_name = "MODE")]
    pub thinking: Option<ThinkingMode>,

    /// Default sampling temperature (0.0..=2.0).
    #[arg(long, value_name = "TEMP")]
    pub temperature: Option<f32>,

    /// Default nucleus sampling top_p (0.0..=1.0).
    #[arg(long, value_name = "TOP_P")]
    pub top_p: Option<f32>,

    /// Default top_k sampling cutoff (>= 1).
    #[arg(long, value_name = "TOP_K")]
    pub top_k: Option<u32>,

    /// Default presence penalty (-2.0..=2.0).
    #[arg(long, value_name = "PENALTY")]
    pub presence_penalty: Option<f32>,

    /// OpenAI gateway listen port.
    #[arg(long, value_name = "PORT")]
    pub gateway_port: Option<u16>,

    /// Internal loopback oMLX engine port.
    #[arg(long, value_name = "PORT")]
    pub engine_port: Option<u16>,

    /// Network transport mode (`serve-https`, `tailnet-http`, `local-only`).
    #[arg(long, value_name = "TRANSPORT")]
    pub transport: Option<TransportMode>,

    /// Tailscale Serve HTTPS port (default 443).
    #[arg(long, value_name = "PORT")]
    pub tailscale_https_port: Option<u16>,

    /// Maximum concurrent active inference requests.
    #[arg(long, value_name = "N")]
    pub max_concurrent: Option<usize>,

    /// Prefill / response header timeout in seconds.
    #[arg(long, value_name = "SECS")]
    pub prefill_timeout: Option<u64>,

    /// Per-chunk SSE stream idle timeout in seconds.
    #[arg(long, value_name = "SECS")]
    pub stream_idle_timeout: Option<u64>,

    /// Maximum seconds a queued request waits for a concurrency slot before HTTP 429.
    #[arg(long, value_name = "SECS")]
    pub queue_wait_timeout: Option<u64>,

    /// Enable or disable macOS idle-sleep prevention during active inference.
    #[arg(long, value_name = "BOOL")]
    pub prevent_sleep: Option<bool>,
}

#[derive(Debug, Subcommand)]
pub enum ProfileCommand {
    /// List built-in and custom model profiles.
    List,
    /// Show detailed settings for a named profile.
    Show {
        #[arg(value_name = "NAME")]
        name: String,
    },
    /// Apply a profile to `config.toml`.
    Use {
        #[arg(value_name = "NAME")]
        name: String,
    },
    /// Save the current active model settings as a named profile.
    Save {
        #[arg(value_name = "NAME")]
        name: String,
        #[arg(long, value_name = "TEXT")]
        description: Option<String>,
    },
    /// Restore a built-in profile to its factory defaults.
    Reset {
        #[arg(value_name = "NAME")]
        name: String,
    },
    /// Delete a custom profile or a user override of a built-in profile.
    Delete {
        #[arg(value_name = "NAME")]
        name: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum KeyCommand {
    /// Show metadata for the single active API key (never prints the raw secret).
    Show,
    /// Generate a new active API key, save its SHA-256 hash, and hot-reload the running gateway.
    #[command(alias = "recreate")]
    Rotate,
}

#[derive(Debug, Subcommand)]
pub enum TailscaleCommand {
    /// Check Tailscale installation, login state, MagicDNS, HTTPS capability, and Serve URL.
    Status,
    /// Enable Tailscale exposure (`serve-https` or `tailnet-http`).
    Enable(TailscaleEnableArgs),
    /// Disable Tailscale Serve and switch config to `local-only`.
    Disable,
}

#[derive(Debug, Args)]
pub struct TailscaleEnableArgs {
    /// Tailscale transport mode (`serve-https` or `tailnet-http`).
    #[arg(long, default_value = "serve-https", value_name = "TRANSPORT")]
    pub transport: TransportMode,

    /// Tailscale Serve HTTPS port (used with `serve-https`).
    #[arg(long, default_value_t = 443, value_name = "PORT")]
    pub https_port: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ClientConfigFormat {
    Openai,
    Hermes,
    Opencode,
    Curl,
}

#[derive(Debug, Args)]
pub struct ClientConfigArgs {
    /// Snippet output format (`openai`, `hermes`, `opencode`, `curl`).
    #[arg(long, value_enum, default_value_t = ClientConfigFormat::Openai)]
    pub format: ClientConfigFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum UpdateTarget {
    All,
    Cli,
    Omlx,
    Splash,
}

#[derive(Debug, Args)]
pub struct UpdateArgs {
    /// Only check versions without downloading or modifying runtimes.
    #[arg(long)]
    pub check: bool,

    /// Component to check or update (`all`, `cli`, `omlx`, `splash`).
    #[arg(long, value_enum, default_value_t = UpdateTarget::All)]
    pub component: UpdateTarget,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RollbackTarget {
    Omlx,
    Splash,
    Cli,
}

#[derive(Debug, Args)]
pub struct RollbackArgs {
    /// Component to roll back (`omlx`, `splash`, or `cli`).
    #[arg(long, value_enum)]
    pub component: RollbackTarget,
}

#[derive(Debug, Args)]
pub struct UninstallArgs {
    /// Keep downloaded model weights and drafts under the confined `models/` folder.
    #[arg(long, conflicts_with = "purge_models")]
    pub keep_models: bool,

    /// Also delete all downloaded model weights and drafts without prompting.
    #[arg(long, conflicts_with = "keep_models")]
    pub purge_models: bool,

    /// Preview what would be removed without deleting anything.
    #[arg(long)]
    pub dry_run: bool,

    /// Skip the final confirmation prompt.
    #[arg(long)]
    pub yes: bool,

    /// Keep the `local-llm` CLI executable itself while removing app data and service.
    #[arg(long)]
    pub keep_binary: bool,
}
