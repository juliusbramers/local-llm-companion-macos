use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::error::MacOsError;

const DEFAULT_SOFT_NOFILE_LIMIT: u64 = 16_384;

/// Configuration for generating a macOS `launchd` User LaunchAgent plist.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchAgentConfig {
    pub label: String,
    pub program: PathBuf,
    pub args: Vec<String>,
    pub stdout_log: PathBuf,
    pub stderr_log: PathBuf,
    pub env: BTreeMap<String, String>,
    pub keep_alive: bool,
    pub throttle_interval: u32,
    pub process_type: String,
    pub use_caffeinate: bool,
}

/// Renders a valid XML `launchd` property list for the given configuration.
pub fn render_plist(config: &LaunchAgentConfig) -> String {
    let mut out = String::with_capacity(1024);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str(
        "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \
         \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n",
    );
    out.push_str("<plist version=\"1.0\">\n");
    out.push_str("<dict>\n");

    push_string_entry(&mut out, 1, "Label", &config.label);

    out.push_str("    <key>ProgramArguments</key>\n");
    out.push_str("    <array>\n");
    if config.use_caffeinate {
        push_array_string(&mut out, 2, "/usr/bin/caffeinate");
        push_array_string(&mut out, 2, "-i");
    }
    push_array_string(&mut out, 2, &config.program.to_string_lossy());
    for arg in &config.args {
        push_array_string(&mut out, 2, arg);
    }
    out.push_str("    </array>\n");

    let process_type = if config.process_type.trim().is_empty() {
        "Standard"
    } else {
        config.process_type.as_str()
    };
    push_string_entry(&mut out, 1, "ProcessType", process_type);

    out.push_str("    <key>RunAtLoad</key>\n");
    out.push_str("    <true/>\n");

    out.push_str("    <key>KeepAlive</key>\n");
    if config.keep_alive {
        out.push_str("    <true/>\n");
    } else {
        out.push_str("    <false/>\n");
    }

    out.push_str("    <key>ThrottleInterval</key>\n");
    out.push_str(&format!(
        "    <integer>{}</integer>\n",
        config.throttle_interval
    ));

    push_string_entry(
        &mut out,
        1,
        "StandardOutPath",
        &config.stdout_log.to_string_lossy(),
    );
    push_string_entry(
        &mut out,
        1,
        "StandardErrorPath",
        &config.stderr_log.to_string_lossy(),
    );

    if !config.env.is_empty() {
        out.push_str("    <key>EnvironmentVariables</key>\n");
        out.push_str("    <dict>\n");
        for (key, value) in &config.env {
            push_string_entry(&mut out, 2, key, value);
        }
        out.push_str("    </dict>\n");
    }

    out.push_str("    <key>SoftResourceLimits</key>\n");
    out.push_str("    <dict>\n");
    out.push_str("        <key>NumberOfFiles</key>\n");
    out.push_str(&format!(
        "        <integer>{DEFAULT_SOFT_NOFILE_LIMIT}</integer>\n"
    ));
    out.push_str("    </dict>\n");

    out.push_str("</dict>\n");
    out.push_str("</plist>\n");
    out
}

fn push_string_entry(out: &mut String, indent_levels: usize, key: &str, value: &str) {
    let indent = "    ".repeat(indent_levels);
    out.push_str(&indent);
    out.push_str("<key>");
    escape_xml_into(out, key);
    out.push_str("</key>\n");
    out.push_str(&indent);
    out.push_str("<string>");
    escape_xml_into(out, value);
    out.push_str("</string>\n");
}

fn push_array_string(out: &mut String, indent_levels: usize, value: &str) {
    let indent = "    ".repeat(indent_levels);
    out.push_str(&indent);
    out.push_str("<string>");
    escape_xml_into(out, value);
    out.push_str("</string>\n");
}

fn escape_xml_into(out: &mut String, input: &str) {
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
}

/// Atomically writes the rendered LaunchAgent plist to `plist_path`.
pub fn install_plist(plist_path: &Path, config: &LaunchAgentConfig) -> Result<(), MacOsError> {
    let parent = plist_path.parent().ok_or_else(|| {
        MacOsError::Launchd(format!(
            "plist path `{}` has no parent directory",
            plist_path.display()
        ))
    })?;
    fs::create_dir_all(parent)?;

    let content = render_plist(config);
    let file_name = plist_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            MacOsError::Launchd(format!(
                "plist path `{}` has an invalid file name",
                plist_path.display()
            ))
        })?;
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}", std::process::id()));

    let mut file = fs::File::create(&tmp_path)?;
    file.write_all(content.as_bytes())?;
    file.sync_all()?;
    drop(file);

    fs::rename(&tmp_path, plist_path)?;
    Ok(())
}

/// Removes `plist_path` if it exists.
pub fn uninstall_plist(plist_path: &Path) -> Result<(), MacOsError> {
    match fs::remove_file(plist_path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(MacOsError::Io(err)),
    }
}

/// Returns the current user's `launchd` GUI domain target (`gui/<uid>`).
pub fn user_gui_domain() -> String {
    // SAFETY: `geteuid()` is always safe to call and cannot fail.
    let uid = unsafe { libc::geteuid() };
    format!("gui/{uid}")
}

/// Loads a LaunchAgent plist into the current user's `gui/<uid>` domain.
pub fn bootstrap(plist_path: &Path) -> Result<(), MacOsError> {
    let domain = user_gui_domain();
    let plist_str = plist_path.to_str().ok_or_else(|| {
        MacOsError::Launchd(format!(
            "plist path `{}` is not valid UTF-8",
            plist_path.display()
        ))
    })?;
    run_launchctl(&["bootstrap", &domain, plist_str])
}

/// Unloads a LaunchAgent by label from the current user's `gui/<uid>` domain.
pub fn bootout(label: &str) -> Result<(), MacOsError> {
    let target = format!("{}/{label}", user_gui_domain());
    run_launchctl(&["bootout", &target])
}

/// Restarts a loaded LaunchAgent in the current user's `gui/<uid>` domain.
pub fn kickstart(label: &str) -> Result<(), MacOsError> {
    let target = format!("{}/{label}", user_gui_domain());
    run_launchctl(&["kickstart", "-k", &target])
}

/// Returns `true` if the LaunchAgent with `label` is currently loaded in `gui/<uid>`.
pub fn is_loaded(label: &str) -> Result<bool, MacOsError> {
    let target = format!("{}/{label}", user_gui_domain());
    let output = Command::new("/bin/launchctl")
        .args(["print", &target])
        .output()?;
    Ok(output.status.success())
}

fn run_launchctl(args: &[&str]) -> Result<(), MacOsError> {
    let output = Command::new("/bin/launchctl").args(args).output()?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let detail = if !stderr.is_empty() {
        stderr
    } else if !stdout.is_empty() {
        stdout
    } else {
        format!("exit status {}", output.status)
    };
    Err(MacOsError::Launchd(format!(
        "launchctl {} failed: {detail}",
        args.join(" ")
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> LaunchAgentConfig {
        let mut env = BTreeMap::new();
        env.insert("PATH".to_string(), "/usr/bin:/bin".to_string());
        env.insert("XML_TEST".to_string(), "a&b<c>d\"e'f".to_string());

        LaunchAgentConfig {
            label: "io.github.juliusbramers.local-llm".to_string(),
            program: PathBuf::from("/usr/local/bin/local-llm"),
            args: vec!["serve".to_string(), "--flag=<val>&1".to_string()],
            stdout_log: PathBuf::from("/tmp/logs/gateway.log"),
            stderr_log: PathBuf::from("/tmp/logs/gateway.err.log"),
            env,
            keep_alive: true,
            throttle_interval: 30,
            process_type: "Standard".to_string(),
            use_caffeinate: true,
        }
    }

    #[test]
    fn render_plist_includes_caffeinate_limits_and_escaping() {
        let xml = render_plist(&sample_config());
        assert!(xml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
        assert!(
            xml.contains(
                "<key>Label</key>\n    <string>io.github.juliusbramers.local-llm</string>"
            )
        );
        assert!(xml.contains("<string>/usr/bin/caffeinate</string>"));
        assert!(xml.contains("<string>-i</string>"));
        assert!(xml.contains("<string>/usr/local/bin/local-llm</string>"));
        assert!(xml.contains("<string>--flag=&lt;val&gt;&amp;1</string>"));
        assert!(xml.contains("<key>ProcessType</key>\n    <string>Standard</string>"));
        assert!(xml.contains("<key>KeepAlive</key>\n    <true/>"));
        assert!(xml.contains("<key>ThrottleInterval</key>\n    <integer>30</integer>"));
        assert!(xml.contains("<key>NumberOfFiles</key>\n        <integer>16384</integer>"));
        assert!(xml.contains(
            "<key>XML_TEST</key>\n        <string>a&amp;b&lt;c&gt;d&quot;e&apos;f</string>"
        ));
    }

    #[test]
    fn render_plist_without_caffeinate_or_env() {
        let mut cfg = sample_config();
        cfg.use_caffeinate = false;
        cfg.keep_alive = false;
        cfg.env.clear();

        let xml = render_plist(&cfg);
        assert!(!xml.contains("/usr/bin/caffeinate"));
        assert!(xml.contains("<key>KeepAlive</key>\n    <false/>"));
        assert!(!xml.contains("<key>EnvironmentVariables</key>"));
    }

    #[test]
    fn install_and_uninstall_plist_in_temp_dir() {
        let dir = std::env::temp_dir().join(format!(
            "local-llm-macos-launchd-test-{}",
            std::process::id()
        ));
        let plist_path = dir.join("test.plist");

        install_plist(&plist_path, &sample_config()).expect("install_plist should succeed");
        let written = fs::read_to_string(&plist_path).expect("plist should be readable");
        assert!(written.contains("io.github.juliusbramers.local-llm"));

        uninstall_plist(&plist_path).expect("uninstall_plist should succeed");
        assert!(!plist_path.exists());

        // Second uninstall is a no-op.
        uninstall_plist(&plist_path).expect("idempotent uninstall should succeed");
        let _ = fs::remove_dir_all(&dir);
    }
}
