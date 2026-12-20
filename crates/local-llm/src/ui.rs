use std::io::IsTerminal;
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use comfy_table::presets::UTF8_FULL_CONDENSED;
use comfy_table::{ContentArrangement, Table};
use indicatif::{ProgressBar, ProgressStyle};
use local_llm_core::{AppPaths, CatalogEntry};
use local_llm_service::downloads::{DownloadProgress, DownloadProgressFn};
use owo_colors::OwoColorize;
use serde::Serialize;

/// Resolves `AppPaths` from an optional test `--root` override or standard macOS directories.
pub fn resolve_app_paths(root_override: Option<&Path>) -> Result<AppPaths> {
    if let Some(root) = root_override {
        Ok(AppPaths::from_roots(
            root.join("app-support"),
            root.join("logs"),
            root.join("caches"),
            root.join("launch-agents"),
        ))
    } else {
        Ok(AppPaths::discover()?)
    }
}

/// Returns `true` when interactive terminal prompts are allowed and attached to a TTY.
pub fn can_prompt(non_interactive: bool, json: bool) -> bool {
    !non_interactive && !json && std::io::stdin().is_terminal() && std::io::stderr().is_terminal()
}

/// Serializes `value` as pretty-printed JSON to stdout.
pub fn print_json<T: Serialize>(value: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

/// Builds a cleanly styled `comfy-table` with dynamic terminal width wrapping.
pub fn styled_table(headers: &[&str]) -> Table {
    let mut table = Table::new();
    table
        .load_style(UTF8_FULL_CONDENSED)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(headers);
    table
}

/// Formats a byte count into human-readable binary units (`B`, `KiB`, `MiB`, `GiB`).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;

    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Converts a byte count into rounded whole GiB.
pub fn bytes_to_gib_u64(bytes: u64) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    (bytes.saturating_add(GIB / 2)) / GIB
}

/// Formats seconds into a compact human-readable uptime string.
pub fn format_duration_secs(secs: u64) -> String {
    let days = secs / 86_400;
    let hours = (secs % 86_400) / 3_600;
    let mins = (secs % 3_600) / 60;
    let rem = secs % 60;

    if days > 0 {
        format!("{days}d {hours}h {mins}m")
    } else if hours > 0 {
        format!("{hours}h {mins}m {rem}s")
    } else if mins > 0 {
        format!("{mins}m {rem}s")
    } else {
        format!("{rem}s")
    }
}

/// Computes a human-readable RAM fit badge for a curated catalog entry given detected RAM (GiB).
pub fn ram_fit_badge(entry: &CatalogEntry, ram_gb: u64) -> &'static str {
    if ram_gb >= entry.recommended_ram_gb {
        "Recommended"
    } else if ram_gb >= entry.min_ram_gb {
        "Tight Fit"
    } else {
        "Exceeds RAM"
    }
}

/// Formats a colored status pill for terminal output.
pub fn status_badge(ok: bool, ok_label: &str, err_label: &str) -> String {
    if ok {
        format!("{}", ok_label.green().bold())
    } else {
        format!("{}", err_label.red().bold())
    }
}

/// Formats a warning badge.
pub fn warn_badge(label: &str) -> String {
    format!("{}", label.yellow().bold())
}

/// Creates a shared `indicatif` progress bar and a [`DownloadProgressFn`] callback
/// suitable for both single-file runtime downloads and multi-file Hugging Face pulls.
pub fn create_download_progress(
    label: &str,
    total_bytes: u64,
    quiet: bool,
) -> (ProgressBar, DownloadProgressFn) {
    let pb = if quiet {
        ProgressBar::hidden()
    } else {
        let bar = ProgressBar::new(total_bytes);
        let style = ProgressStyle::with_template(
            "{spinner:.cyan} {msg} [{bar:32.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, {eta})",
        )
        .unwrap_or_else(|_| ProgressStyle::default_bar())
        .progress_chars("=>-");
        bar.set_style(style);
        bar.set_message(label.to_string());
        bar
    };

    let pb_clone = pb.clone();
    let base_label = label.to_string();
    let cb: DownloadProgressFn = Arc::new(move |update: DownloadProgress| {
        if update.total_files <= 1 {
            if update.total_bytes > 0 {
                pb_clone.set_length(update.total_bytes);
            }
            pb_clone.set_position(update.downloaded_bytes);
            pb_clone.set_message(base_label.clone());
        } else {
            if update.total_bytes > 0 {
                pb_clone.set_length(update.total_bytes);
            }
            pb_clone.set_position(update.downloaded_bytes);
            let short_file = update
                .file
                .rsplit('/')
                .next()
                .unwrap_or(update.file.as_str());
            pb_clone.set_message(format!(
                "[{}/{}] {}",
                update.file_index + 1,
                update.total_files,
                short_file
            ));
        }
    });

    (pb, cb)
}
