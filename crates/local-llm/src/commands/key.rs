use anyhow::{Context, Result};
use local_llm_core::{AuthStore, ControlRequest, ControlResponse, generate_api_key};
use local_llm_service::control::send_control_request;
use owo_colors::OwoColorize;
use serde::Serialize;

use crate::cli::KeyCommand;
use crate::commands::CommandContext;
use crate::ui;

#[derive(Debug, Serialize)]
struct KeyShowOutput {
    configured: bool,
    key_id: Option<String>,
    created_at: Option<String>,
}

#[derive(Debug, Serialize)]
struct KeyRotateOutput {
    key_id: String,
    api_key: String,
    created_at: String,
    reloaded_live: bool,
    reload_message: Option<String>,
}

pub async fn run(ctx: &CommandContext, cmd: KeyCommand) -> Result<()> {
    match cmd {
        KeyCommand::Show => run_show(ctx),
        KeyCommand::Rotate => run_rotate(ctx).await,
    }
}

fn run_show(ctx: &CommandContext) -> Result<()> {
    let auth_path = ctx.paths.auth_file();
    if !auth_path.exists() {
        let out = KeyShowOutput {
            configured: false,
            key_id: None,
            created_at: None,
        };
        if ctx.json {
            return ui::print_json(&out);
        }
        println!(
            "{} No API key configured yet. Run {} or {} to create one.",
            "!".yellow().bold(),
            "local-llm init".cyan(),
            "local-llm key rotate".cyan()
        );
        return Ok(());
    }

    let store = AuthStore::load(&auth_path).with_context(|| {
        format!(
            "failed to load API key metadata from {}",
            auth_path.display()
        )
    })?;

    let out = KeyShowOutput {
        configured: true,
        key_id: Some(store.key_id.clone()),
        created_at: Some(store.created_at.to_rfc3339()),
    };

    if ctx.json {
        return ui::print_json(&out);
    }

    let mut table = ui::styled_table(&["Field", "Value"]);
    table.add_row(vec!["Key ID", &store.key_id]);
    table.add_row(vec!["Created At", &store.created_at.to_rfc3339()]);
    table.add_row(vec![
        "Secret",
        "<hidden — only SHA-256 hash is stored; run `local-llm key rotate` for a new key>",
    ]);
    println!("{table}");
    Ok(())
}

async fn run_rotate(ctx: &CommandContext) -> Result<()> {
    ctx.paths.ensure_dirs()?;

    let (raw_key, store) = generate_api_key();
    let auth_path = ctx.paths.auth_file();
    store
        .save(&auth_path)
        .with_context(|| format!("failed to save rotated API key to {}", auth_path.display()))?;

    let mut reloaded_live = false;
    let mut reload_message = None;

    let sock_path = ctx.paths.control_socket();
    if sock_path.exists() {
        match send_control_request(&sock_path, &ControlRequest::ReloadAuth).await {
            Ok(ControlResponse::Ok { message }) => {
                reloaded_live = true;
                reload_message = Some(message);
            }
            Ok(ControlResponse::Error { message }) => {
                reload_message = Some(format!("warning: live reload returned error: {message}"));
            }
            Ok(_) => {}
            Err(err) => {
                reload_message = Some(format!(
                    "service not reachable on control socket ({err}); new key will apply on next start"
                ));
            }
        }
    }

    let out = KeyRotateOutput {
        key_id: store.key_id.clone(),
        api_key: raw_key.clone(),
        created_at: store.created_at.to_rfc3339(),
        reloaded_live,
        reload_message: reload_message.clone(),
    };

    if ctx.json {
        return ui::print_json(&out);
    }

    println!(
        "{} Generated new single active API key ({}):",
        "✓".green().bold(),
        store.key_id.cyan()
    );
    println!();
    println!("  {}", raw_key.bold().green());
    println!();
    println!(
        "{}",
        "Save this key now — it will NOT be shown again (only its SHA-256 digest is stored)."
            .yellow()
    );
    if reloaded_live {
        println!(
            "{} Hot-reloaded running gateway with zero model reload.",
            "✓".green().bold()
        );
    } else if let Some(msg) = reload_message {
        println!("{} {msg}", "i".cyan());
    }

    Ok(())
}
