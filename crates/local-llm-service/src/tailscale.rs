use std::env;
use std::net::Ipv4Addr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{ServiceError, ServiceResult};

/// Discovered Tailscale CLI binary on macOS.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TailscaleBinary {
    pub path: PathBuf,
    pub is_app_bundle: bool,
}

impl TailscaleBinary {
    /// Builds a `std::process::Command` for this Tailscale binary, automatically
    /// setting `TAILSCALE_BE_CLI=1` when invoking the macOS GUI app bundle.
    pub fn command(&self) -> Command {
        let mut cmd = Command::new(&self.path);
        if self.is_app_bundle {
            cmd.env("TAILSCALE_BE_CLI", "1");
        }
        cmd
    }
}

/// Parsed Tailscale daemon and Serve status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TailscaleStatus {
    pub installed: bool,
    pub cli_path: Option<PathBuf>,
    pub backend_state: String,
    pub ipv4: Option<String>,
    pub dns_name: Option<String>,
    pub magic_dns_enabled: bool,
    pub https_enabled: bool,
    pub auth_url: Option<String>,
    pub serve_active_url: Option<String>,
    pub health_warnings: Vec<String>,
}

/// Outcome of attempting to configure `tailscale serve --bg --https=<port>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EnableServeOutcome {
    Configured {
        url: String,
    },
    ConsentRequired {
        consent_url: String,
        raw_output: String,
    },
}

/// Discovers the Tailscale CLI across standard macOS installation locations:
/// `PATH`, `/Applications/Tailscale.app`, `~/Applications/Tailscale.app`,
/// Homebrew (`/opt/homebrew/bin/tailscale`), and Standalone (`/usr/local/bin/tailscale`).
pub fn discover_tailscale_cli() -> Option<TailscaleBinary> {
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join("tailscale");
            if is_executable_file(&candidate) {
                let is_app_bundle = candidate.to_string_lossy().contains(".app/Contents/MacOS/");
                return Some(TailscaleBinary {
                    path: candidate,
                    is_app_bundle,
                });
            }
        }
    }

    let mut static_candidates: Vec<(PathBuf, bool)> = vec![(
        PathBuf::from("/Applications/Tailscale.app/Contents/MacOS/Tailscale"),
        true,
    )];

    if let Some(home) = env::var_os("HOME").filter(|h| !h.is_empty()) {
        static_candidates.push((
            PathBuf::from(home).join("Applications/Tailscale.app/Contents/MacOS/Tailscale"),
            true,
        ));
    }

    static_candidates.push((PathBuf::from("/opt/homebrew/bin/tailscale"), false));
    static_candidates.push((PathBuf::from("/usr/local/bin/tailscale"), false));

    for (path, is_app_bundle) in static_candidates {
        if is_executable_file(&path) {
            return Some(TailscaleBinary {
                path,
                is_app_bundle,
            });
        }
    }

    None
}

fn is_executable_file(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
        .unwrap_or(false)
}

/// Parses the JSON output of `tailscale status --json`.
pub fn parse_status_json(raw: &str) -> ServiceResult<TailscaleStatus> {
    let val: Value = serde_json::from_str(raw)?;

    let backend_state = val
        .get("BackendState")
        .and_then(Value::as_str)
        .unwrap_or("Unknown")
        .to_string();

    let auth_url = val
        .get("AuthURL")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let ipv4 = val
        .get("TailscaleIPs")
        .and_then(Value::as_array)
        .and_then(|ips| {
            ips.iter()
                .filter_map(Value::as_str)
                .find(|ip| ip.parse::<Ipv4Addr>().is_ok())
                .map(str::to_string)
        });

    let self_obj = val.get("Self");

    let dns_name = self_obj
        .and_then(|s| s.get("DNSName"))
        .and_then(Value::as_str)
        .map(|s| s.trim().trim_end_matches('.'))
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let magic_dns_enabled = val
        .get("CurrentTailnet")
        .and_then(|t| t.get("MagicDNSEnabled"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let https_enabled = self_obj
        .and_then(|s| s.get("CapMap"))
        .and_then(Value::as_object)
        .is_some_and(|cap_map| cap_map.contains_key("https"));

    let health_warnings = val
        .get("Health")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    Ok(TailscaleStatus {
        installed: true,
        cli_path: None,
        backend_state,
        ipv4,
        dns_name,
        magic_dns_enabled,
        https_enabled,
        auth_url,
        serve_active_url: None,
        health_warnings,
    })
}

/// Extracts a Tailscale login/Serve consent URL (`https://login.tailscale.com/...`) from CLI output.
pub fn extract_consent_url(output: &str) -> Option<String> {
    const PREFIX: &str = "https://login.tailscale.com/";
    let start = output.find(PREFIX)?;
    let rest = &output[start..];
    let end = rest
        .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | ')' | ']'))
        .unwrap_or(rest.len());
    let candidate = rest[..end].trim_end_matches(['.', ',', ';']);
    if candidate.len() > PREFIX.len() {
        Some(candidate.to_string())
    } else {
        None
    }
}

/// Parses `tailscale serve status --json` to verify whether an HTTPS Serve proxy is active
/// for `http://127.0.0.1:<gateway_port>` on `https_port`.
pub fn parse_serve_status_url(raw: &str, gateway_port: u16, https_port: u16) -> Option<String> {
    let val: Value = serde_json::from_str(raw).ok()?;
    let web = val.get("Web")?.as_object()?;

    let expected_targets = [
        format!("http://127.0.0.1:{gateway_port}"),
        format!("http://localhost:{gateway_port}"),
    ];
    let port_suffix = format!(":{https_port}");

    for (host_port, cfg) in web {
        if !host_port.ends_with(&port_suffix) {
            continue;
        }
        let Some(handlers) = cfg.get("Handlers").and_then(Value::as_object) else {
            continue;
        };
        let matches_target = handlers.values().any(|handler| {
            handler
                .get("Proxy")
                .and_then(Value::as_str)
                .is_some_and(|proxy| {
                    let trimmed = proxy.trim_end_matches('/');
                    expected_targets.iter().any(|exp| trimmed == exp)
                })
        });
        if matches_target {
            let host = host_port
                .strip_suffix(&port_suffix)
                .unwrap_or(host_port)
                .trim_end_matches('.');
            return if https_port == 443 {
                Some(format!("https://{host}"))
            } else {
                Some(format!("https://{host}:{https_port}"))
            };
        }
    }

    None
}

/// Queries the local Tailscale installation and daemon status.
pub fn query_tailscale_status() -> ServiceResult<TailscaleStatus> {
    let Some(binary) = discover_tailscale_cli() else {
        return Ok(TailscaleStatus {
            installed: false,
            cli_path: None,
            backend_state: "NotInstalled".to_string(),
            ipv4: None,
            dns_name: None,
            magic_dns_enabled: false,
            https_enabled: false,
            auth_url: None,
            serve_active_url: None,
            health_warnings: Vec::new(),
        });
    };

    let out = binary.command().args(["status", "--json"]).output()?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(ServiceError::Tailscale(format!(
            "`tailscale status --json` failed: {stderr}"
        )));
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut status = parse_status_json(&stdout)?;
    status.cli_path = Some(binary.path.clone());

    if status.backend_state == "Running"
        && let Ok(serve_out) = binary
            .command()
            .args(["serve", "status", "--json"])
            .output()
        && serve_out.status.success()
    {
        let serve_json = String::from_utf8_lossy(&serve_out.stdout);
        status.serve_active_url = first_active_https_serve_url(&serve_json);
    }

    Ok(status)
}

fn first_active_https_serve_url(raw: &str) -> Option<String> {
    let val: Value = serde_json::from_str(raw).ok()?;
    let web = val.get("Web")?.as_object()?;
    let (host_port, _) = web.iter().next()?;
    if let Some((host, port)) = host_port.rsplit_once(':') {
        let host = host.trim_end_matches('.');
        if port == "443" {
            Some(format!("https://{host}"))
        } else {
            Some(format!("https://{host}:{port}"))
        }
    } else {
        Some(format!("https://{}", host_port.trim_end_matches('.')))
    }
}

/// Configures `tailscale serve --bg --https=<https_port> http://127.0.0.1:<gateway_port>`,
/// detects one-time Tailscale Serve consent prompts, and verifies the live route via
/// `tailscale serve status --json`.
pub fn enable_tailscale_serve(
    gateway_port: u16,
    https_port: u16,
) -> ServiceResult<EnableServeOutcome> {
    let binary = discover_tailscale_cli().ok_or_else(|| {
        ServiceError::Tailscale(format!(
            "Tailscale CLI not found. {}",
            tailscale_install_hint()
        ))
    })?;

    let https_arg = format!("--https={https_port}");
    let target = format!("http://127.0.0.1:{gateway_port}");
    let out = binary
        .command()
        .args(["serve", "--bg", &https_arg, &target])
        .output()?;

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let combined = format!("{stdout}\n{stderr}").trim().to_string();

    if let Some(consent_url) = extract_consent_url(&combined) {
        return Ok(EnableServeOutcome::ConsentRequired {
            consent_url,
            raw_output: combined,
        });
    }

    if !out.status.success() {
        return Err(ServiceError::Tailscale(format!(
            "`tailscale serve` failed (exit {}): {combined}",
            out.status
        )));
    }

    // Never assume exit 0 alone means Serve is active — verify via `tailscale serve status --json`.
    let verify_out = binary
        .command()
        .args(["serve", "status", "--json"])
        .output()?;
    if !verify_out.status.success() {
        let verify_err = String::from_utf8_lossy(&verify_out.stderr)
            .trim()
            .to_string();
        return Err(ServiceError::Tailscale(format!(
            "`tailscale serve status --json` verification failed: {verify_err}"
        )));
    }

    let verify_json = String::from_utf8_lossy(&verify_out.stdout);
    if let Some(url) = parse_serve_status_url(&verify_json, gateway_port, https_port) {
        Ok(EnableServeOutcome::Configured { url })
    } else {
        Err(ServiceError::Tailscale(format!(
            "`tailscale serve` exited 0, but route for {target} on HTTPS port {https_port} was not found in `tailscale serve status --json`"
        )))
    }
}

/// Disables the Tailscale Serve route on `https_port`.
pub fn disable_tailscale_serve(https_port: u16) -> ServiceResult<()> {
    let binary = discover_tailscale_cli().ok_or_else(|| {
        ServiceError::Tailscale(format!(
            "Tailscale CLI not found. {}",
            tailscale_install_hint()
        ))
    })?;

    let https_arg = format!("--https={https_port}");
    let out = binary
        .command()
        .args(["serve", &https_arg, "off"])
        .output()?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(ServiceError::Tailscale(format!(
            "`tailscale serve {https_arg} off` failed: {stderr}"
        )));
    }

    Ok(())
}

/// Actionable installation instructions when Tailscale is not installed on macOS.
pub fn tailscale_install_hint() -> &'static str {
    "Install Tailscale on macOS via `brew install --cask tailscale` or from https://tailscale.com/download/mac, then sign in and re-run `local-llm tailscale enable`."
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_status_json_running_with_https_cap() {
        let raw = r#"{
            "BackendState": "Running",
            "AuthURL": "",
            "TailscaleIPs": ["100.82.14.9", "fd7a:115c:a1e0::1"],
            "CurrentTailnet": {
                "Name": "example.ts.net",
                "MagicDNSEnabled": true
            },
            "Self": {
                "DNSName": "mac-studio.example.ts.net.",
                "CapMap": {
                    "https": []
                }
            },
            "Health": []
        }"#;

        let status = parse_status_json(raw).expect("parse running status");
        assert!(status.installed);
        assert_eq!(status.backend_state, "Running");
        assert_eq!(status.ipv4.as_deref(), Some("100.82.14.9"));
        assert_eq!(
            status.dns_name.as_deref(),
            Some("mac-studio.example.ts.net")
        );
        assert!(status.magic_dns_enabled);
        assert!(status.https_enabled);
        assert_eq!(status.auth_url, None);
        assert!(status.health_warnings.is_empty());
    }

    #[test]
    fn parse_status_json_needs_login_without_https() {
        let raw = r#"{
            "BackendState": "NeedsLogin",
            "AuthURL": "https://login.tailscale.com/a/1234567890",
            "TailscaleIPs": [],
            "CurrentTailnet": {
                "MagicDNSEnabled": false
            },
            "Self": {
                "DNSName": "",
                "CapMap": {}
            },
            "Health": ["Tailscale is logged out"]
        }"#;

        let status = parse_status_json(raw).expect("parse needs login");
        assert_eq!(status.backend_state, "NeedsLogin");
        assert_eq!(
            status.auth_url.as_deref(),
            Some("https://login.tailscale.com/a/1234567890")
        );
        assert_eq!(status.ipv4, None);
        assert_eq!(status.dns_name, None);
        assert!(!status.magic_dns_enabled);
        assert!(!status.https_enabled);
        assert_eq!(status.health_warnings, vec!["Tailscale is logged out"]);
    }

    #[test]
    fn extract_consent_url_handles_serve_prompt_output() {
        let output = "Serve is not enabled on your tailnet.\nTo enable, visit:\n\n         https://login.tailscale.com/f/serve?node=n123456CNTRL\n";
        assert_eq!(
            extract_consent_url(output).as_deref(),
            Some("https://login.tailscale.com/f/serve?node=n123456CNTRL")
        );
        assert_eq!(extract_consent_url("Available within your tailnet"), None);
    }

    #[test]
    fn parse_serve_status_url_verifies_matching_port_and_target() {
        let raw = r#"{
            "Web": {
                "mac-studio.example.ts.net:443": {
                    "Handlers": {
                        "/": {
                            "Proxy": "http://127.0.0.1:8787"
                        }
                    }
                }
            }
        }"#;

        assert_eq!(
            parse_serve_status_url(raw, 8787, 443).as_deref(),
            Some("https://mac-studio.example.ts.net")
        );
        assert_eq!(parse_serve_status_url(raw, 9999, 443), None);
        assert_eq!(parse_serve_status_url(raw, 8787, 8443), None);
    }

    #[test]
    fn app_bundle_binary_sets_tailscale_be_cli_env() {
        let bin = TailscaleBinary {
            path: PathBuf::from("/Applications/Tailscale.app/Contents/MacOS/Tailscale"),
            is_app_bundle: true,
        };
        let cmd = bin.command();
        let has_env = cmd
            .get_envs()
            .any(|(k, v)| k == "TAILSCALE_BE_CLI" && v == Some(std::ffi::OsStr::new("1")));
        assert!(has_env);
    }
}
