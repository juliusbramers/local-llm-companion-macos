use std::env;
use std::path::{Path, PathBuf};

use crate::atomic::ensure_private_dir;
use crate::error::{CoreError, CoreResult};

pub const LAUNCH_AGENT_LABEL: &str = "io.github.juliusbramers.local-llm";
pub const LAUNCH_AGENT_PLIST_NAME: &str = "io.github.juliusbramers.local-llm.plist";

/// Standard macOS directory layout for `local-llm`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppPaths {
    pub app_support: PathBuf,
    pub logs: PathBuf,
    pub caches: PathBuf,
    pub launch_agents: PathBuf,
}

impl AppPaths {
    /// Resolves standard macOS paths under `$HOME/Library/...`.
    pub fn discover() -> CoreResult<Self> {
        let home = env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| {
                CoreError::InvalidConfig("HOME environment variable is not set".to_string())
            })?;

        let library = home.join("Library");
        Ok(Self::from_roots(
            library.join("Application Support").join("local-llm"),
            library.join("Logs").join("local-llm"),
            library.join("Caches").join("local-llm"),
            library.join("LaunchAgents"),
        ))
    }

    /// Creates an `AppPaths` rooted at custom directories (ideal for hermetic tests).
    pub fn from_roots(
        app_support: impl Into<PathBuf>,
        logs: impl Into<PathBuf>,
        caches: impl Into<PathBuf>,
        launch_agents: impl Into<PathBuf>,
    ) -> Self {
        Self {
            app_support: app_support.into(),
            logs: logs.into(),
            caches: caches.into(),
            launch_agents: launch_agents.into(),
        }
    }

    pub fn app_support_dir(&self) -> &Path {
        &self.app_support
    }

    pub fn config_file(&self) -> PathBuf {
        self.app_support.join("config.toml")
    }

    pub fn auth_file(&self) -> PathBuf {
        self.app_support.join("auth.json")
    }

    pub fn state_file(&self) -> PathBuf {
        self.app_support.join("state.json")
    }

    pub fn profiles_file(&self) -> PathBuf {
        self.app_support.join("profiles.json")
    }

    pub fn models_file(&self) -> PathBuf {
        self.app_support.join("models.json")
    }

    pub fn run_dir(&self) -> PathBuf {
        self.app_support.join("run")
    }

    pub fn control_socket(&self) -> PathBuf {
        self.run_dir().join("control.sock")
    }

    pub fn active_dir(&self) -> PathBuf {
        self.app_support.join("active")
    }

    pub fn models_dir(&self) -> PathBuf {
        self.app_support.join("models")
    }

    pub fn models_store_dir(&self) -> PathBuf {
        self.models_dir().join("store")
    }

    pub fn drafts_dir(&self) -> PathBuf {
        self.models_dir().join("drafts")
    }

    pub fn runtimes_dir(&self) -> PathBuf {
        self.app_support.join("runtimes")
    }

    pub fn omlx_runtime_dir(&self, version: &str) -> PathBuf {
        self.runtimes_dir().join("omlx").join(version)
    }

    pub fn splash_runtime_dir(&self, version: &str) -> PathBuf {
        self.runtimes_dir().join("splash").join(version)
    }

    pub fn engine_data_dir(&self) -> PathBuf {
        self.app_support.join("engine-data")
    }

    pub fn releases_dir(&self) -> PathBuf {
        self.app_support.join("releases")
    }

    pub fn logs_dir(&self) -> &Path {
        &self.logs
    }

    pub fn gateway_log(&self) -> PathBuf {
        self.logs.join("gateway.log")
    }

    pub fn engine_log(&self) -> PathBuf {
        self.logs.join("engine.log")
    }

    pub fn caches_dir(&self) -> &Path {
        &self.caches
    }

    pub fn downloads_cache_dir(&self) -> PathBuf {
        self.caches.join("downloads")
    }

    pub fn launch_agents_dir(&self) -> &Path {
        &self.launch_agents
    }

    pub fn launch_agent_plist(&self) -> PathBuf {
        self.launch_agents.join(LAUNCH_AGENT_PLIST_NAME)
    }

    /// Creates all `local-llm` private directories with mode `0700` on Unix.
    pub fn ensure_dirs(&self) -> CoreResult<()> {
        let private_dirs = [
            self.app_support.clone(),
            self.run_dir(),
            self.active_dir(),
            self.models_dir(),
            self.models_store_dir(),
            self.drafts_dir(),
            self.runtimes_dir(),
            self.runtimes_dir().join("omlx"),
            self.runtimes_dir().join("splash"),
            self.engine_data_dir(),
            self.releases_dir(),
            self.logs.clone(),
            self.caches.clone(),
            self.downloads_cache_dir(),
        ];

        for dir in &private_dirs {
            ensure_private_dir(dir)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn custom_roots_and_ensure_dirs() {
        let root = tempdir().expect("tempdir");
        let paths = AppPaths::from_roots(
            root.path().join("app-support"),
            root.path().join("logs"),
            root.path().join("caches"),
            root.path().join("launch-agents"),
        );

        paths.ensure_dirs().expect("ensure_dirs");

        assert!(paths.run_dir().is_dir());
        assert!(paths.active_dir().is_dir());
        assert!(paths.models_store_dir().is_dir());
        assert!(paths.drafts_dir().is_dir());
        assert!(paths.runtimes_dir().is_dir());
        assert!(paths.engine_data_dir().is_dir());
        assert!(paths.releases_dir().is_dir());
        assert!(paths.logs_dir().is_dir());
        assert!(paths.downloads_cache_dir().is_dir());

        assert_eq!(
            paths.control_socket(),
            root.path().join("app-support/run/control.sock")
        );
        assert_eq!(
            paths.omlx_runtime_dir("0.8.7"),
            root.path().join("app-support/runtimes/omlx/0.8.7")
        );
        assert_eq!(
            paths.splash_runtime_dir("1.8.2-m1.1"),
            root.path().join("app-support/runtimes/splash/1.8.2-m1.1")
        );
        assert_eq!(
            paths.launch_agent_plist(),
            root.path()
                .join("launch-agents/io.github.juliusbramers.local-llm.plist")
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(paths.run_dir())
                .expect("meta")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o700);
        }
    }
}
