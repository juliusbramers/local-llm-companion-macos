use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::error::MacOsError;

/// Parsed metadata from `codesign -dv --verbose=4`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeSignInfo {
    pub identifier: Option<String>,
    pub team_id: Option<String>,
    pub authority: Option<String>,
}

/// Parses the stderr output of `codesign -dv --verbose=4`.
pub fn parse_codesign_output(stderr: &str) -> CodeSignInfo {
    let mut identifier = None;
    let mut team_id = None;
    let mut authority = None;

    for line in stderr.lines() {
        let trimmed = line.trim();
        if let Some(val) = trimmed.strip_prefix("Identifier=") {
            let val = val.trim();
            if !val.is_empty() {
                identifier = Some(val.to_string());
            }
        } else if let Some(val) = trimmed.strip_prefix("TeamIdentifier=") {
            let val = val.trim();
            if !val.is_empty() && val != "not set" {
                team_id = Some(val.to_string());
            }
        } else if authority.is_none()
            && let Some(val) = trimmed.strip_prefix("Authority=")
        {
            let val = val.trim();
            if !val.is_empty() {
                authority = Some(val.to_string());
            }
        }
    }

    CodeSignInfo {
        identifier,
        team_id,
        authority,
    }
}

/// Verifies a macOS `.app` bundle's code signature using `codesign --verify --deep --strict`
/// and checks that its bundle identifier and Apple Developer Team ID match expectations.
pub fn verify_app_bundle_signature(
    app_path: &Path,
    expected_identifier: &str,
    expected_team_id: &str,
) -> Result<CodeSignInfo, MacOsError> {
    let verify_out = Command::new("/usr/bin/codesign")
        .args(["--verify", "--deep", "--strict"])
        .arg(app_path)
        .output()?;
    if !verify_out.status.success() {
        let stderr = String::from_utf8_lossy(&verify_out.stderr)
            .trim()
            .to_string();
        return Err(MacOsError::Verification(format!(
            "codesign --verify failed for `{}`: {stderr}",
            app_path.display()
        )));
    }

    let info_out = Command::new("/usr/bin/codesign")
        .args(["-dv", "--verbose=4"])
        .arg(app_path)
        .output()?;
    if !info_out.status.success() {
        let stderr = String::from_utf8_lossy(&info_out.stderr).trim().to_string();
        return Err(MacOsError::Verification(format!(
            "codesign -dv failed for `{}`: {stderr}",
            app_path.display()
        )));
    }

    let stderr = String::from_utf8_lossy(&info_out.stderr);
    let info = parse_codesign_output(&stderr);

    if info.identifier.as_deref() != Some(expected_identifier) {
        return Err(MacOsError::Verification(format!(
            "unexpected bundle identifier for `{}`: expected `{expected_identifier}`, got `{}`",
            app_path.display(),
            info.identifier.as_deref().unwrap_or("<none>")
        )));
    }

    if info.team_id.as_deref() != Some(expected_team_id) {
        return Err(MacOsError::Verification(format!(
            "unexpected team ID for `{}`: expected `{expected_team_id}`, got `{}`",
            app_path.display(),
            info.team_id.as_deref().unwrap_or("<none>")
        )));
    }

    Ok(info)
}

/// RAII guard that always detaches a mounted DMG volume on drop.
struct DmgMountGuard {
    mount_point: PathBuf,
}

impl Drop for DmgMountGuard {
    fn drop(&mut self) {
        let status = Command::new("/usr/bin/hdiutil")
            .args(["detach", "-quiet"])
            .arg(&self.mount_point)
            .status();
        if !matches!(status, Ok(s) if s.success()) {
            let _ = Command::new("/usr/bin/hdiutil")
                .args(["detach", "-force", "-quiet"])
                .arg(&self.mount_point)
                .status();
        }
    }
}

/// Mounts `dmg_path` read-only with `hdiutil`, copies `bundle_name` into `dest_dir` via
/// `ditto` (preserving extended attributes and signatures), and always detaches the volume.
pub fn extract_dmg_bundle(
    dmg_path: &Path,
    bundle_name: &str,
    dest_dir: &Path,
) -> Result<PathBuf, MacOsError> {
    let attach_out = Command::new("/usr/bin/hdiutil")
        .args(["attach", "-nobrowse", "-readonly", "-plist"])
        .arg(dmg_path)
        .output()?;
    if !attach_out.status.success() {
        let stderr = String::from_utf8_lossy(&attach_out.stderr)
            .trim()
            .to_string();
        return Err(MacOsError::Verification(format!(
            "hdiutil attach failed for `{}`: {stderr}",
            dmg_path.display()
        )));
    }

    let stdout = String::from_utf8_lossy(&attach_out.stdout);
    let mount_point = parse_hdiutil_mount_point(&stdout)?;
    let _guard = DmgMountGuard {
        mount_point: mount_point.clone(),
    };

    let source_bundle = mount_point.join(bundle_name);
    if !source_bundle.exists() {
        return Err(MacOsError::Verification(format!(
            "bundle `{bundle_name}` not found in mounted DMG `{}`",
            mount_point.display()
        )));
    }

    fs::create_dir_all(dest_dir)?;
    let dest_bundle = dest_dir.join(bundle_name);
    if dest_bundle.exists() {
        if dest_bundle.is_dir() {
            fs::remove_dir_all(&dest_bundle)?;
        } else {
            fs::remove_file(&dest_bundle)?;
        }
    }

    let ditto_out = Command::new("/usr/bin/ditto")
        .arg(&source_bundle)
        .arg(&dest_bundle)
        .output()?;
    if !ditto_out.status.success() {
        let stderr = String::from_utf8_lossy(&ditto_out.stderr)
            .trim()
            .to_string();
        return Err(MacOsError::Verification(format!(
            "ditto failed copying `{}` to `{}`: {stderr}",
            source_bundle.display(),
            dest_bundle.display()
        )));
    }

    Ok(dest_bundle)
}

fn parse_hdiutil_mount_point(plist_xml: &str) -> Result<PathBuf, MacOsError> {
    const KEY_TAG: &str = "<key>mount-point</key>";
    let Some(key_idx) = plist_xml.find(KEY_TAG) else {
        return Err(MacOsError::Verification(
            "hdiutil plist output did not contain a mount-point entry".to_string(),
        ));
    };
    let after_key = &plist_xml[key_idx + KEY_TAG.len()..];
    let Some(start_rel) = after_key.find("<string>") else {
        return Err(MacOsError::Verification(
            "hdiutil plist mount-point missing <string> element".to_string(),
        ));
    };
    let value_start = &after_key[start_rel + "<string>".len()..];
    let Some(end_rel) = value_start.find("</string>") else {
        return Err(MacOsError::Verification(
            "hdiutil plist mount-point missing closing </string> element".to_string(),
        ));
    };
    let raw_path = unescape_xml(&value_start[..end_rel]);
    if raw_path.is_empty() {
        return Err(MacOsError::Verification(
            "hdiutil plist mount-point was empty".to_string(),
        ));
    }
    Ok(PathBuf::from(raw_path))
}

fn unescape_xml(input: &str) -> String {
    input
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_codesign_output_extracts_fields() {
        let sample = "\
Executable=/Applications/oMLX.app/Contents/MacOS/oMLX
Identifier=app.omlx
Format=app bundle with Mach-O universal (arm64)
CodeDirectory v=20500 size=1234 flags=0x10000(runtime) hashes=32+7 location=embedded
Authority=Developer ID Application: Example Corp (PSK5Q5T46L)
Authority=Developer ID Certification Authority
Authority=Apple Root CA
Timestamp=2026-04-01 12:00:00 +0000
TeamIdentifier=PSK5Q5T46L
";
        let info = parse_codesign_output(sample);
        assert_eq!(info.identifier.as_deref(), Some("app.omlx"));
        assert_eq!(info.team_id.as_deref(), Some("PSK5Q5T46L"));
        assert_eq!(
            info.authority.as_deref(),
            Some("Developer ID Application: Example Corp (PSK5Q5T46L)")
        );
    }

    #[test]
    fn parse_codesign_output_handles_adhoc_not_set() {
        let sample = "\
Identifier=com.example.unsigned
TeamIdentifier=not set
Signature=adhoc
";
        let info = parse_codesign_output(sample);
        assert_eq!(info.identifier.as_deref(), Some("com.example.unsigned"));
        assert_eq!(info.team_id, None);
        assert_eq!(info.authority, None);
    }

    #[test]
    fn parse_hdiutil_mount_point_extracts_path() {
        let plist = r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
    <key>system-entities</key>
    <array>
        <dict>
            <key>dev-entry</key>
            <string>/dev/disk5s1</string>
            <key>mount-point</key>
            <string>/Volumes/oMLX &amp; Tools 0.8.7</string>
        </dict>
    </array>
</dict>
</plist>"#;
        let mount = parse_hdiutil_mount_point(plist).expect("should parse mount point");
        assert_eq!(mount, PathBuf::from("/Volumes/oMLX & Tools 0.8.7"));
    }
}
