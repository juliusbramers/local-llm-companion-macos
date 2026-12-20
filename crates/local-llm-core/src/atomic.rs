use std::fs;
use std::io::Write;
use std::path::Path;

use serde::Serialize;
use serde::de::DeserializeOwned;
use tempfile::NamedTempFile;

use crate::error::{CoreError, CoreResult};

pub const DIR_MODE_PRIVATE: u32 = 0o700;
pub const FILE_MODE_PRIVATE: u32 = 0o600;

/// Creates `path` (and missing parent directories) and sets mode `0700` on Unix.
pub fn ensure_private_dir(path: &Path) -> CoreResult<()> {
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(DIR_MODE_PRIVATE))?;
    }
    Ok(())
}

/// Atomically writes `bytes` to `path` with the given Unix file mode.
///
/// Creates a temporary file in the same directory, applies the file mode before
/// writing content, flushes and `sync_all()`s to disk, then atomically renames
/// into place.
pub fn write_atomic(path: &Path, bytes: &[u8], mode: u32) -> CoreResult<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| {
            CoreError::InvalidConfig(format!("path has no parent directory: {}", path.display()))
        })?;

    ensure_private_dir(parent)?;

    let mut temp = NamedTempFile::new_in(parent)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        temp.as_file()
            .set_permissions(fs::Permissions::from_mode(mode))?;
    }

    temp.as_file_mut().write_all(bytes)?;
    temp.as_file().sync_all()?;
    temp.persist(path).map_err(|err| CoreError::Io(err.error))?;

    Ok(())
}

/// Reads and deserializes a JSON file.
pub fn read_json<T: DeserializeOwned>(path: &Path) -> CoreResult<T> {
    let raw = fs::read_to_string(path)?;
    Ok(serde_json::from_str(&raw)?)
}

/// Serializes `value` as pretty JSON and writes it atomically with mode `0600`.
pub fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> CoreResult<()> {
    let mut json = serde_json::to_string_pretty(value)?;
    json.push('\n');
    write_atomic(path, json.as_bytes(), FILE_MODE_PRIVATE)
}

/// Reads and deserializes a TOML file.
pub fn read_toml<T: DeserializeOwned>(path: &Path) -> CoreResult<T> {
    let raw = fs::read_to_string(path)?;
    Ok(toml::from_str(&raw)?)
}

/// Serializes `value` as pretty TOML and writes it atomically with mode `0600`.
pub fn write_toml_atomic<T: Serialize>(path: &Path, value: &T) -> CoreResult<()> {
    let content = toml::to_string_pretty(value)?;
    write_atomic(path, content.as_bytes(), FILE_MODE_PRIVATE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};
    use tempfile::tempdir;

    #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct SampleDoc {
        name: String,
        count: u32,
    }

    #[test]
    fn write_atomic_sets_mode_and_replaces_existing() {
        let dir = tempdir().expect("tempdir");
        let target = dir.path().join("nested").join("secret.txt");

        write_atomic(&target, b"first", FILE_MODE_PRIVATE).expect("first write");
        assert_eq!(fs::read(&target).expect("read first"), b"first");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let file_mode = fs::metadata(&target).expect("meta").permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600);
            let dir_mode = fs::metadata(target.parent().expect("parent"))
                .expect("dir meta")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(dir_mode, 0o700);
        }

        write_atomic(&target, b"second-version", FILE_MODE_PRIVATE).expect("second write");
        assert_eq!(fs::read(&target).expect("read second"), b"second-version");
    }

    #[test]
    fn json_and_toml_round_trip() {
        let dir = tempdir().expect("tempdir");
        let doc = SampleDoc {
            name: "qwen4".to_string(),
            count: 42,
        };

        let json_path = dir.path().join("doc.json");
        write_json_atomic(&json_path, &doc).expect("write json");
        let loaded_json: SampleDoc = read_json(&json_path).expect("read json");
        assert_eq!(loaded_json, doc);

        let toml_path = dir.path().join("doc.toml");
        write_toml_atomic(&toml_path, &doc).expect("write toml");
        let loaded_toml: SampleDoc = read_toml(&toml_path).expect("read toml");
        assert_eq!(loaded_toml, doc);
    }
}
