pub mod config;
pub mod doctor;
pub mod init;
pub mod key;
pub mod model;
pub mod profile;
pub mod serve;
pub mod service;
pub mod tailscale;
pub mod uninstall;
pub mod update;

use anyhow::Result;
use local_llm_core::AppPaths;

use crate::cli::{Cli, Command};
use crate::ui;

/// Shared execution context passed to every CLI command handler.
#[derive(Debug, Clone)]
pub struct CommandContext {
    pub paths: AppPaths,
    pub json: bool,
    pub non_interactive: bool,
    pub custom_root: bool,
}

impl CommandContext {
    pub fn from_cli(cli: &Cli) -> Result<Self> {
        let paths = ui::resolve_app_paths(cli.root.as_deref())?;
        Ok(Self {
            paths,
            json: cli.json,
            non_interactive: cli.non_interactive,
            custom_root: cli.root.is_some(),
        })
    }

    pub fn is_interactive(&self) -> bool {
        ui::can_prompt(self.non_interactive, self.json)
    }
}

/// Top-level command dispatcher.
pub async fn dispatch(cli: Cli) -> Result<()> {
    let ctx = CommandContext::from_cli(&cli)?;

    match cli.command {
        Command::Init(args) => init::run(&ctx, args).await,
        Command::Doctor(args) => doctor::run(&ctx, args).await,
        Command::Serve => serve::run(&ctx).await,
        Command::Start => service::run_start(&ctx).await,
        Command::Stop => service::run_stop(&ctx).await,
        Command::Restart => service::run_restart(&ctx).await,
        Command::Status(args) => service::run_status(&ctx, args).await,
        Command::Logs(args) => service::run_logs(&ctx, args).await,
        Command::Service { command } => service::run_service(&ctx, command).await,
        Command::Model { command } => model::run(&ctx, command).await,
        Command::Config { command } => config::run(&ctx, command).await,
        Command::Profile { command } => profile::run(&ctx, command).await,
        Command::Key { command } => key::run(&ctx, command).await,
        Command::Tailscale { command } => tailscale::run(&ctx, command).await,
        Command::ClientConfig(args) => tailscale::run_client_config(&ctx, args).await,
        Command::Update(args) => update::run_update(&ctx, args).await,
        Command::Rollback(args) => update::run_rollback(&ctx, args).await,
        Command::Uninstall(args) => uninstall::run(&ctx, args).await,
    }
}
