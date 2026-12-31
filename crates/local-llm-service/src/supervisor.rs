use std::fs::{self, OpenOptions};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use local_llm_core::{
    AppPaths, AuthStore, Config, EngineKind, ModelsRegistry, RuntimeState, ServiceStatusSnapshot,
    ThinkingMode, classify_model_family, ensure_private_dir,
};
use local_llm_macos::{
    MemoryPressure, MemoryPressureMonitor, SwapoutDeltaTracker, snapshot_memory,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::{mpsc, oneshot, watch};
use tracing::{debug, error, info, warn};

use crate::control::{BoxFuture, ControlHandler, spawn_control_server_with_shutdown};
use crate::engines::build_launch_plan;
use crate::error::{ServiceError, ServiceResult};
use crate::gateway::{
    AvailableModelInfo, GatewayConfig, GatewayState, MemoryGuardPolicy, ModelSwitcher,
    SupervisorState, build_gateway_router,
};

const DEFAULT_READY_TIMEOUT: Duration = Duration::from_secs(360);
const DEFAULT_DRAIN_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_CHILD_KILL_GRACE: Duration = Duration::from_secs(5);
const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(250);
const MEMORY_SAMPLE_INTERVAL: Duration = Duration::from_secs(5);

struct SwitchModelCommand {
    model_id: String,
    reply: oneshot::Sender<ServiceResult<String>>,
}

/// Decoupled engine launch specification passed to [`Supervisor`].
#[derive(Debug, Clone)]
pub struct EngineLaunchSpec {
    pub cli_path: PathBuf,
    pub argv: Vec<String>,
    pub env: Vec<(String, String)>,
    pub engine_port: u16,
    pub internal_inference_key: String,
    pub active_model_id: String,
    pub upstream_model_id: String,
    pub context_length: u32,
    pub max_tokens: u32,
    pub family: local_llm_core::ModelFamily,
    pub reasoning_capability: local_llm_core::ReasoningCapability,
    pub thinking_enabled: bool,
    pub engine_log_path: PathBuf,
}

/// Result of an authenticated end-to-end generation smoke probe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmokeProbeResult {
    pub ttft_ms: u64,
    pub total_ms: u64,
    pub ok: bool,
    pub message: String,
}

/// Configuration for [`Supervisor::new`].
pub struct SupervisorConfig {
    pub paths: AppPaths,
    pub bind_addr: SocketAddr,
    pub gateway_state: Arc<GatewayState>,
    pub engine_spec: Option<EngineLaunchSpec>,
    pub engine_kind: EngineKind,
    pub active_profile: Option<String>,
    pub omlx_version: Option<String>,
    pub splash_version: Option<String>,
    pub ready_timeout: Duration,
    pub drain_timeout: Duration,
    pub child_kill_grace: Duration,
}

impl SupervisorConfig {
    pub fn new(
        paths: AppPaths,
        bind_addr: SocketAddr,
        gateway_state: Arc<GatewayState>,
        engine_spec: Option<EngineLaunchSpec>,
    ) -> Self {
        Self {
            paths,
            bind_addr,
            gateway_state,
            engine_spec,
            engine_kind: EngineKind::Omlx,
            active_profile: None,
            omlx_version: None,
            splash_version: None,
            ready_timeout: DEFAULT_READY_TIMEOUT,
            drain_timeout: DEFAULT_DRAIN_TIMEOUT,
            child_kill_grace: DEFAULT_CHILD_KILL_GRACE,
        }
    }
}

/// Validates that the gateway bind address is never an unspecified wildcard
/// (`0.0.0.0` or `::`).
pub fn validate_bind_addr(addr: SocketAddr) -> ServiceResult<()> {
    if addr.ip().is_unspecified() {
        return Err(ServiceError::Supervisor(format!(
            "refusing to bind gateway to unspecified address {addr}; bind to 127.0.0.1 or an explicit Tailscale IPv4 address"
        )));
    }
    Ok(())
}

/// Polls `GET <upstream_base_url>/health` until the engine returns HTTP 200.
///
/// Treats `503 Service Unavailable` (e.g. model loading) and transient loopback
/// connection errors as retryable until `timeout` expires.
pub async fn wait_for_engine_ready(
    upstream_base_url: &str,
    timeout: Duration,
) -> ServiceResult<()> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(2))
        .timeout(Duration::from_secs(5))
        .build()
        .map_err(|err| ServiceError::Supervisor(format!("failed to build health client: {err}")))?;

    let health_url = format!("{}/health", upstream_base_url.trim_end_matches('/'));
    let deadline = Instant::now() + timeout;

    loop {
        let last_status = match client.get(&health_url).send().await {
            Ok(resp) if resp.status().is_success() => return Ok(()),
            Ok(resp) => format!("HTTP {}", resp.status().as_u16()),
            Err(err) => err.to_string(),
        };

        if Instant::now() >= deadline {
            return Err(ServiceError::Supervisor(format!(
                "engine did not become ready at {health_url} within {}s (last status: {last_status})",
                timeout.as_secs(),
            )));
        }

        tokio::time::sleep(HEALTH_POLL_INTERVAL).await;
    }
}

/// Executes a tiny authenticated `POST /v1/chat/completions` generation probe
/// (`max_tokens: 4`) against the upstream engine.
///
/// Fails if HTTP status != 200, if the JSON payload contains a non-null
/// `"error"` object (even on HTTP 200), or if `"choices"` is missing/empty.
pub async fn run_smoke_probe(
    upstream_base_url: &str,
    internal_key: &str,
    model_id: &str,
) -> ServiceResult<SmokeProbeResult> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|err| ServiceError::Supervisor(format!("failed to build smoke client: {err}")))?;

    let url = format!(
        "{}/v1/chat/completions",
        upstream_base_url.trim_end_matches('/')
    );

    let payload = json!({
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": false
    });

    let started = Instant::now();
    let mut req = client.post(&url).json(&payload);
    if !internal_key.is_empty() {
        req = req.header("Authorization", format!("Bearer {internal_key}"));
    }

    let resp = req
        .send()
        .await
        .map_err(|err| ServiceError::Supervisor(format!("smoke probe request failed: {err}")))?;

    let ttft_ms = started.elapsed().as_millis() as u64;
    let status = resp.status();
    let body_bytes = resp.bytes().await.map_err(|err| {
        ServiceError::Supervisor(format!("failed reading smoke probe body: {err}"))
    })?;
    let total_ms = started.elapsed().as_millis() as u64;

    if !status.is_success() {
        return Err(ServiceError::Supervisor(format!(
            "smoke probe failed with HTTP {}",
            status.as_u16()
        )));
    }

    let parsed: Value = serde_json::from_slice(&body_bytes).map_err(|err| {
        ServiceError::Supervisor(format!("smoke probe returned invalid JSON: {err}"))
    })?;

    if let Some(err_val) = parsed.get("error")
        && !err_val.is_null()
    {
        let err_msg = err_val
            .get("message")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| err_val.to_string());
        return Err(ServiceError::Supervisor(format!(
            "smoke probe returned error payload on HTTP 200: {err_msg}"
        )));
    }

    let has_choices = parsed
        .get("choices")
        .and_then(Value::as_array)
        .is_some_and(|choices| !choices.is_empty());

    if !has_choices {
        return Err(ServiceError::Supervisor(
            "smoke probe response missing non-empty 'choices' array".to_string(),
        ));
    }

    Ok(SmokeProbeResult {
        ttft_ms,
        total_ms,
        ok: true,
        message: format!("smoke probe passed in {total_ms}ms (ttft {ttft_ms}ms)"),
    })
}

/// Long-running service supervisor owning the gateway, Unix control plane, and
/// optional inference engine child process.
pub struct Supervisor {
    config: SupervisorConfig,
    current_spec: Option<EngineLaunchSpec>,
    child: Option<Child>,
    shutdown_tx: watch::Sender<bool>,
}

impl Supervisor {
    pub fn new(config: SupervisorConfig) -> Self {
        let (shutdown_tx, _rx) = watch::channel(false);
        let current_spec = config.engine_spec.clone();
        Self {
            config,
            current_spec,
            child: None,
            shutdown_tx,
        }
    }

    /// Returns a sender that can be used to trigger graceful shutdown programmatically.
    pub fn shutdown_handle(&self) -> watch::Sender<bool> {
        self.shutdown_tx.clone()
    }

    /// Runs the full supervisor lifecycle until signaled (`SIGINT`/`SIGTERM`),
    /// instructed via `ControlRequest::Shutdown`, or the child engine exits.
    pub async fn run(mut self) -> ServiceResult<()> {
        validate_bind_addr(self.config.bind_addr)?;

        let gateway_state = Arc::clone(&self.config.gateway_state);
        gateway_state.set_admitting(false);
        gateway_state.set_supervisor_state(SupervisorState::Starting);

        let tcp_listener = TcpListener::bind(self.config.bind_addr)
            .await
            .map_err(|err| {
                ServiceError::Supervisor(format!(
                    "failed to bind gateway listener on {}: {err}",
                    self.config.bind_addr
                ))
            })?;
        let actual_bind = tcp_listener.local_addr().unwrap_or(self.config.bind_addr);
        info!(bind = %actual_bind, "gateway TCP listener bound");

        let (switch_tx, mut switch_rx) = mpsc::channel::<SwitchModelCommand>(4);
        gateway_state.set_model_switcher(Arc::new(SupervisorModelSwitcher {
            switch_tx: switch_tx.clone(),
        }));
        let started_at = Instant::now();
        let control_handler = Arc::new(SupervisorControlHandler {
            paths: self.config.paths.clone(),
            gateway_state: Arc::clone(&gateway_state),
            shutdown_tx: self.shutdown_tx.clone(),
            switch_tx,
            engine_kind: self.config.engine_kind,
            gateway_bind: actual_bind.to_string(),
            active_profile: self.config.active_profile.clone(),
            omlx_version: self.config.omlx_version.clone(),
            splash_version: self.config.splash_version.clone(),
            started_at,
        });

        let control_socket_path = self.config.paths.control_socket();
        let control_handle = spawn_control_server_with_shutdown(
            &control_socket_path,
            control_handler,
            self.shutdown_tx.subscribe(),
        )?;

        let gateway_router = build_gateway_router(Arc::clone(&gateway_state));
        let mut gateway_shutdown_rx = self.shutdown_tx.subscribe();
        let gateway_handle = tokio::spawn(async move {
            let shutdown_fut = async move {
                if *gateway_shutdown_rx.borrow() {
                    return;
                }
                while gateway_shutdown_rx.changed().await.is_ok() {
                    if *gateway_shutdown_rx.borrow() {
                        break;
                    }
                }
            };
            if let Err(err) = axum::serve(tcp_listener, gateway_router)
                .with_graceful_shutdown(shutdown_fut)
                .await
            {
                warn!(error = %err, "gateway server exited with error");
            }
        });

        // Start proactive macOS memory pressure & swapout delta guard monitor.
        let memory_monitor_handle =
            spawn_memory_guard_monitor(Arc::clone(&gateway_state), self.shutdown_tx.subscribe());

        if let Some(spec) = self.current_spec.clone() {
            gateway_state.set_supervisor_state(SupervisorState::Loading);
            match self.start_and_verify_engine(&spec).await {
                Ok(probe) => {
                    info!(
                        ttft_ms = probe.ttft_ms,
                        total_ms = probe.total_ms,
                        model = %spec.active_model_id,
                        "engine ready and smoke probe passed"
                    );
                }
                Err(err) => {
                    error!(error = %err, "engine startup verification failed; shutting down");
                    memory_monitor_handle.abort();
                    self.perform_shutdown(&control_socket_path, gateway_handle, control_handle)
                        .await;
                    return Err(err);
                }
            }
        }

        gateway_state.set_supervisor_state(SupervisorState::Ready);
        gateway_state.set_admitting(true);
        info!(bind = %actual_bind, "supervisor admitting inference traffic");

        let run_result = self.run_event_loop(&mut switch_rx).await;

        memory_monitor_handle.abort();
        self.perform_shutdown(&control_socket_path, gateway_handle, control_handle)
            .await;

        run_result
    }

    async fn start_and_verify_engine(
        &mut self,
        spec: &EngineLaunchSpec,
    ) -> ServiceResult<SmokeProbeResult> {
        let child = spawn_engine_process(spec)?;
        self.child = Some(child);

        let upstream_url = format!("http://127.0.0.1:{}", spec.engine_port);
        wait_for_engine_ready(&upstream_url, self.config.ready_timeout).await?;

        let probe_model = if spec.upstream_model_id.is_empty() {
            &spec.active_model_id
        } else {
            &spec.upstream_model_id
        };
        run_smoke_probe(&upstream_url, &spec.internal_inference_key, probe_model).await
    }

    async fn run_event_loop(
        &mut self,
        switch_rx: &mut mpsc::Receiver<SwitchModelCommand>,
    ) -> ServiceResult<()> {
        let mut sigint = signal(SignalKind::interrupt()).map_err(|err| {
            ServiceError::Supervisor(format!("failed to register SIGINT handler: {err}"))
        })?;
        let mut sigterm = signal(SignalKind::terminate()).map_err(|err| {
            ServiceError::Supervisor(format!("failed to register SIGTERM handler: {err}"))
        })?;
        let mut shutdown_rx = self.shutdown_tx.subscribe();

        loop {
            let wait_shutdown = async {
                if *shutdown_rx.borrow() {
                    return;
                }
                while shutdown_rx.changed().await.is_ok() {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
            };

            if let Some(child) = self.child.as_mut() {
                tokio::select! {
                    _ = sigint.recv() => {
                        info!("received SIGINT; initiating graceful shutdown");
                        return Ok(());
                    }
                    _ = sigterm.recv() => {
                        info!("received SIGTERM; initiating graceful shutdown");
                        return Ok(());
                    }
                    _ = wait_shutdown => {
                        info!("received control shutdown request; initiating graceful shutdown");
                        return Ok(());
                    }
                    Some(cmd) = switch_rx.recv() => {
                        let res = self.handle_switch_model(&cmd.model_id).await;
                        let _ = cmd.reply.send(res);
                    }
                    status = child.wait() => {
                        match status {
                            Ok(exit) => return Err(ServiceError::Supervisor(format!(
                                "inference engine exited unexpectedly with status {exit}"
                            ))),
                            Err(err) => return Err(ServiceError::Supervisor(format!(
                                "failed waiting on inference engine process: {err}"
                            ))),
                        }
                    }
                }
            } else {
                tokio::select! {
                    _ = sigint.recv() => {
                        info!("received SIGINT; initiating graceful shutdown");
                        return Ok(());
                    }
                    _ = sigterm.recv() => {
                        info!("received SIGTERM; initiating graceful shutdown");
                        return Ok(());
                    }
                    _ = wait_shutdown => {
                        info!("received control shutdown request; initiating graceful shutdown");
                        return Ok(());
                    }
                    Some(cmd) = switch_rx.recv() => {
                        let res = self.handle_switch_model(&cmd.model_id).await;
                        let _ = cmd.reply.send(res);
                    }
                }
            }
        }
    }

    async fn handle_switch_model(&mut self, model_id: &str) -> ServiceResult<String> {
        if model_id.trim().is_empty() {
            return Err(ServiceError::Control(
                "model_id must not be empty".to_string(),
            ));
        }

        // If supervisor has no managed engine child (e.g. unit test / mock mode), update gateway config only.
        if self.current_spec.is_none() {
            let mut cfg = self.config.gateway_state.config_snapshot()?;
            cfg.active_model_id = model_id.to_string();
            self.config.gateway_state.update_config(cfg)?;
            return Ok(format!("switched active model to {model_id}"));
        }

        // Load latest on-disk config, registry, and runtime state before disrupting traffic.
        let app_cfg = Config::load_or_default(&self.config.paths.config_file())?;
        let registry = ModelsRegistry::load(&self.config.paths.models_file())?;
        let runtime_state = RuntimeState::load(&self.config.paths.state_file())?;

        let installed = registry.get(model_id).ok_or_else(|| {
            ServiceError::Control(format!(
                "model '{model_id}' is not installed in {}",
                self.config.paths.models_file().display()
            ))
        })?;
        let settings = app_cfg.settings_for(&installed.id);
        let (family, reasoning_capability) = if installed.family
            == local_llm_core::ModelFamily::Generic
            && installed.reasoning_capability == local_llm_core::ReasoningCapability::None
        {
            classify_model_family(
                None,
                &installed.repo_id,
                &installed.id,
                installed.has_ple_tensors,
            )
        } else {
            (installed.family, installed.reasoning_capability)
        };
        settings.validate_for_model(family, installed.native_context_length)?;

        let draft_dir = settings.draft_model.as_deref().and_then(|draft| {
            let direct = PathBuf::from(draft);
            if direct.is_dir() {
                return Some(direct);
            }
            let canonical = self
                .config
                .paths
                .drafts_dir()
                .join(draft.replace('/', "__"));
            if canonical.is_dir() {
                return Some(canonical);
            }
            let short = self
                .config
                .paths
                .drafts_dir()
                .join(draft.rsplit('/').next().unwrap_or(draft));
            short.is_dir().then_some(short)
        });

        let previous_spec = self.current_spec.clone();
        let previous_gw_cfg = self.config.gateway_state.config_snapshot()?;

        // 1. Pause admission and drain in-flight requests.
        self.config.gateway_state.set_admitting(false);
        self.config
            .gateway_state
            .set_supervisor_state(SupervisorState::Recovering);
        let drain_deadline = Instant::now() + self.config.drain_timeout;
        while self.config.gateway_state.active_requests() > 0 && Instant::now() < drain_deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        // 2. Stop existing engine child cleanly.
        if let Some(mut child) = self.child.take() {
            terminate_child(&mut child, self.config.child_kill_grace).await;
        }

        // 3. Re-stage active/ symlinks, rewrite settings.json + model_settings.json, and launch candidate.
        let plan_res = build_launch_plan(
            &self.config.paths,
            &app_cfg,
            installed,
            &settings,
            &runtime_state,
            draft_dir.as_deref(),
        );

        let switch_res: ServiceResult<(EngineLaunchSpec, GatewayConfig, SmokeProbeResult)> =
            match plan_res {
                Ok(plan) => {
                    let thinking_enabled = matches!(settings.thinking, ThinkingMode::Auto);
                    let next_spec = EngineLaunchSpec {
                        cli_path: plan.cli_path,
                        argv: plan.argv,
                        env: plan.env.into_iter().collect(),
                        engine_port: plan.engine_port,
                        internal_inference_key: plan.internal_inference_key.clone(),
                        active_model_id: plan.active_model_alias.clone(),
                        upstream_model_id: plan.upstream_model_id.clone(),
                        context_length: settings.context_length,
                        max_tokens: settings.max_tokens,
                        family,
                        reasoning_capability,
                        thinking_enabled,
                        engine_log_path: self.config.paths.engine_log(),
                    };
                    let available_models = registry
                        .list()
                        .into_iter()
                        .map(|m| {
                            let s = app_cfg.settings_for(&m.id);
                            AvailableModelInfo {
                                id: m.id.clone(),
                                context_length: s.context_length,
                                max_tokens: s.max_tokens,
                            }
                        })
                        .collect();
                    let next_gw = GatewayConfig {
                        upstream_base_url: format!("http://127.0.0.1:{}", plan.engine_port),
                        internal_inference_key: plan.internal_inference_key,
                        active_model_id: plan.active_model_alias,
                        upstream_model_id: plan.upstream_model_id,
                        context_length: settings.context_length,
                        max_tokens: settings.max_tokens,
                        family,
                        reasoning_capability,
                        thinking_enabled,
                        max_concurrent_requests: app_cfg.max_concurrent_requests,
                        max_queued_requests: app_cfg.max_queued_requests,
                        prefill_timeout_secs: app_cfg.prefill_timeout_secs,
                        stream_idle_timeout_secs: app_cfg.stream_idle_timeout_secs,
                        queue_wait_timeout_secs: app_cfg.queue_wait_timeout_secs,
                        prevent_sleep: app_cfg.prevent_sleep,
                        available_models,
                    };
                    match self.start_and_verify_engine(&next_spec).await {
                        Ok(probe) => Ok((next_spec, next_gw, probe)),
                        Err(err) => Err(err),
                    }
                }
                Err(err) => Err(err),
            };

        match switch_res {
            Ok((next_spec, next_gw, probe)) => {
                // Persist active_model in config.toml so restarts preserve the switched model.
                let mut updated_cfg = app_cfg;
                updated_cfg.active_model = Some(installed.id.clone());
                if let Err(save_err) = updated_cfg.save(&self.config.paths.config_file()) {
                    warn!(error = %save_err, "failed persisting active_model after live switch");
                }
                self.config.engine_kind = settings.engine;
                self.config.gateway_state.update_config(next_gw)?;
                self.current_spec = Some(next_spec);
                self.config
                    .gateway_state
                    .set_supervisor_state(SupervisorState::Ready);
                self.config.gateway_state.set_admitting(true);
                info!(
                    model = %installed.id,
                    total_ms = probe.total_ms,
                    "live model switch completed and smoke probe passed"
                );
                Ok(format!(
                    "reloaded engine with model '{}' ({})",
                    installed.id, probe.message
                ))
            }
            Err(err) => {
                warn!(
                    model = %installed.id,
                    error = %err,
                    "live model switch failed; rolling back to previous model"
                );
                if let Some(mut failed_child) = self.child.take() {
                    terminate_child(&mut failed_child, self.config.child_kill_grace).await;
                }
                if let Some(prev_spec) = previous_spec {
                    if let Err(rb_err) = self.start_and_verify_engine(&prev_spec).await {
                        error!(error = %rb_err, "rollback to previous engine also failed");
                    } else {
                        let _ = self.config.gateway_state.update_config(previous_gw_cfg);
                        self.current_spec = Some(prev_spec);
                        self.config
                            .gateway_state
                            .set_supervisor_state(SupervisorState::Ready);
                        self.config.gateway_state.set_admitting(true);
                    }
                }
                Err(ServiceError::Supervisor(format!(
                    "failed to reload engine with model '{}': {err}",
                    installed.id
                )))
            }
        }
    }

    async fn perform_shutdown(
        &mut self,
        control_socket_path: &Path,
        gateway_handle: tokio::task::JoinHandle<()>,
        control_handle: tokio::task::JoinHandle<()>,
    ) {
        // 1. Stop admitting new inference requests.
        self.config.gateway_state.set_admitting(false);

        // 2. Drain active requests up to drain_timeout (default 10s).
        let drain_deadline = Instant::now() + self.config.drain_timeout;
        while self.config.gateway_state.active_requests() > 0 && Instant::now() < drain_deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let remaining = self.config.gateway_state.active_requests();
        if remaining > 0 {
            warn!(
                remaining,
                "drain timeout elapsed with active requests still in flight"
            );
        }

        // 3. Signal gateway and control servers to shut down gracefully.
        let _ = self.shutdown_tx.send(true);

        // 4. Terminate child engine process cleanly (SIGTERM, then SIGKILL after grace).
        if let Some(mut child) = self.child.take() {
            terminate_child(&mut child, self.config.child_kill_grace).await;
        }

        // 5. Await server tasks with a bounded wait.
        let _ = tokio::time::timeout(Duration::from_secs(5), gateway_handle).await;
        let _ = tokio::time::timeout(Duration::from_secs(5), control_handle).await;

        // 6. Clean up control socket file.
        if let Err(err) = fs::remove_file(control_socket_path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            warn!(
                socket = %control_socket_path.display(),
                error = %err,
                "failed to remove control socket during shutdown"
            );
        }
    }
}

fn spawn_engine_process(spec: &EngineLaunchSpec) -> ServiceResult<Child> {
    if let Some(parent) = spec.engine_log_path.parent() {
        ensure_private_dir(parent)?;
    }

    let stdout_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&spec.engine_log_path)
        .map_err(|err| {
            ServiceError::Supervisor(format!(
                "failed to open engine log {}: {err}",
                spec.engine_log_path.display()
            ))
        })?;
    let stderr_file = stdout_file.try_clone().map_err(|err| {
        ServiceError::Supervisor(format!(
            "failed to clone engine log file handle {}: {err}",
            spec.engine_log_path.display()
        ))
    })?;

    let mut cmd = Command::new(&spec.cli_path);
    cmd.args(&spec.argv)
        .env_clear()
        .envs(spec.env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .kill_on_drop(true);

    cmd.spawn().map_err(|err| {
        ServiceError::Supervisor(format!(
            "failed to spawn engine '{}': {err}",
            spec.cli_path.display()
        ))
    })
}

async fn terminate_child(child: &mut Child, grace: Duration) {
    // Check if already exited.
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }

    if let Some(pid) = child.id() {
        let _ = Command::new("/bin/kill")
            .args(["-TERM", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }

    match tokio::time::timeout(grace, child.wait()).await {
        Ok(Ok(_)) => {}
        Ok(Err(err)) => {
            warn!(error = %err, "error waiting for child process after SIGTERM");
        }
        Err(_) => {
            warn!("child engine did not exit after SIGTERM; sending SIGKILL");
            if let Err(err) = child.kill().await {
                warn!(error = %err, "failed to send SIGKILL to child engine");
            }
            let _ = child.wait().await;
        }
    }
}

fn spawn_memory_guard_monitor(
    gateway_state: Arc<GatewayState>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel::<MemoryPressure>();
        let _monitor = match MemoryPressureMonitor::start(move |pressure| {
            let _ = event_tx.send(pressure);
        }) {
            Ok(m) => Some(m),
            Err(err) => {
                debug!(error = %err, "GCD memory pressure monitor unavailable; using polling only");
                None
            }
        };

        let mut tracker = SwapoutDeltaTracker::new();
        let mut policy = MemoryGuardPolicy::new();
        let mut ticker = tokio::time::interval(MEMORY_SAMPLE_INTERVAL);

        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
                Some(pressure) = event_rx.recv() => {
                    let prev = policy.state();
                    let next = policy.observe_kernel_event(pressure);
                    if next != prev {
                        warn!(from = prev.as_str(), to = next.as_str(), "memory pressure guard transition (GCD event)");
                        gateway_state.set_memory_guard_state(next);
                    }
                }
                _ = ticker.tick() => {
                    if let Ok(snap) = snapshot_memory() {
                        let swapout_delta = tracker.observe(&snap);
                        let prev = policy.state();
                        let next = policy.observe(snap.pressure, swapout_delta);
                        if next != prev {
                            warn!(
                                from = prev.as_str(),
                                to = next.as_str(),
                                swapout_delta_bytes = swapout_delta,
                                "memory pressure guard transition"
                            );
                            gateway_state.set_memory_guard_state(next);
                        }
                    }
                }
            }
        }
    })
}

struct SupervisorModelSwitcher {
    switch_tx: mpsc::Sender<SwitchModelCommand>,
}

impl ModelSwitcher for SupervisorModelSwitcher {
    fn switch_model(&self, model_id: String) -> BoxFuture<'_, ServiceResult<String>> {
        Box::pin(async move {
            let (reply_tx, reply_rx) = oneshot::channel();
            self.switch_tx
                .send(SwitchModelCommand {
                    model_id,
                    reply: reply_tx,
                })
                .await
                .map_err(|_| {
                    ServiceError::Control("supervisor switch channel closed".to_string())
                })?;
            reply_rx.await.map_err(|_| {
                ServiceError::Control("supervisor dropped switch reply channel".to_string())
            })?
        })
    }
}

struct SupervisorControlHandler {
    paths: AppPaths,
    gateway_state: Arc<GatewayState>,
    shutdown_tx: watch::Sender<bool>,
    switch_tx: mpsc::Sender<SwitchModelCommand>,
    engine_kind: EngineKind,
    gateway_bind: String,
    active_profile: Option<String>,
    omlx_version: Option<String>,
    splash_version: Option<String>,
    started_at: Instant,
}

impl ControlHandler for SupervisorControlHandler {
    fn status(&self) -> BoxFuture<'_, ServiceResult<ServiceStatusSnapshot>> {
        Box::pin(async move {
            let cfg = self.gateway_state.config_snapshot()?;
            let active_model = if cfg.active_model_id.is_empty() {
                None
            } else {
                Some(cfg.active_model_id)
            };

            Ok(ServiceStatusSnapshot {
                running: true,
                healthy: self.gateway_state.is_admitting(),
                active_model,
                active_profile: self.active_profile.clone(),
                engine: self.engine_kind,
                gateway_bind: self.gateway_bind.clone(),
                engine_url: cfg.upstream_base_url,
                uptime_secs: self.started_at.elapsed().as_secs(),
                active_requests: self.gateway_state.active_requests(),
                queued_requests: self.gateway_state.queued_requests(),
                key_id: self.gateway_state.auth().active_key_id(),
                omlx_version: self.omlx_version.clone(),
                splash_version: self.splash_version.clone(),
            })
        })
    }

    fn reload_auth(&self) -> BoxFuture<'_, ServiceResult<String>> {
        Box::pin(async move {
            let auth_path = self.paths.auth_file();
            let store = AuthStore::load(&auth_path)?;
            let key_id = store.key_id.clone();
            self.gateway_state.auth().reload_from_store(Some(&store))?;
            info!(key_id = %key_id, "reloaded active API key from auth store");
            Ok(format!("reloaded active key {key_id}"))
        })
    }

    fn switch_model(&self, model_id: String) -> BoxFuture<'_, ServiceResult<String>> {
        Box::pin(async move {
            if model_id.trim().is_empty() {
                return Err(ServiceError::Control(
                    "model_id must not be empty".to_string(),
                ));
            }
            let (reply_tx, reply_rx) = oneshot::channel();
            self.switch_tx
                .send(SwitchModelCommand {
                    model_id,
                    reply: reply_tx,
                })
                .await
                .map_err(|_| {
                    ServiceError::Control("supervisor switch channel closed".to_string())
                })?;
            reply_rx.await.map_err(|_| {
                ServiceError::Control("supervisor dropped switch reply channel".to_string())
            })?
        })
    }

    fn smoke_probe(&self) -> BoxFuture<'_, ServiceResult<String>> {
        Box::pin(async move {
            let cfg = self.gateway_state.config_snapshot()?;
            let probe_model = if cfg.upstream_model_id.is_empty() {
                &cfg.active_model_id
            } else {
                &cfg.upstream_model_id
            };
            let result = run_smoke_probe(
                &cfg.upstream_base_url,
                &cfg.internal_inference_key,
                probe_model,
            )
            .await?;
            Ok(result.message)
        })
    }

    fn shutdown(&self) -> BoxFuture<'_, ServiceResult<String>> {
        Box::pin(async move {
            let _ = self.shutdown_tx.send(true);
            Ok("graceful shutdown initiated".to_string())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use local_llm_core::{ControlRequest, ControlResponse, generate_api_key};
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::tempdir;

    use crate::control::send_control_request;
    use crate::gateway::{ActiveKeyState, GatewayConfig};

    async fn spawn_mock_engine(router: Router) -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock engine");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        format!("http://{addr}")
    }

    #[test]
    fn validate_bind_addr_refuses_unspecified_addresses() {
        let v4_any = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8787);
        assert!(validate_bind_addr(v4_any).is_err());

        let v6_any = SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 8787);
        assert!(validate_bind_addr(v6_any).is_err());

        let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8787);
        assert!(validate_bind_addr(loopback).is_ok());

        let tailscale_ip = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(100, 82, 14, 9)), 8787);
        assert!(validate_bind_addr(tailscale_ip).is_ok());
    }

    #[tokio::test]
    async fn smoke_probe_passes_on_valid_response() {
        let router = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Json(json!({
                    "id": "chatcmpl-test",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}}]
                }))
            }),
        );
        let url = spawn_mock_engine(router).await;

        let res = run_smoke_probe(&url, "internal-key", "qwen4-35b-a3b")
            .await
            .expect("smoke probe should succeed");
        assert!(res.ok);
        assert!(res.message.contains("smoke probe passed"));
    }

    #[tokio::test]
    async fn smoke_probe_fails_on_http_200_with_error_json() {
        let router = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                (
                    StatusCode::OK,
                    Json(json!({
                        "error": {
                            "message": "model failed to load weights",
                            "type": "server_error"
                        }
                    })),
                )
            }),
        );
        let url = spawn_mock_engine(router).await;

        let err = run_smoke_probe(&url, "internal-key", "qwen4-35b-a3b")
            .await
            .expect_err("smoke probe must fail on HTTP 200 error JSON");
        assert!(err.to_string().contains("model failed to load weights"));
    }

    #[tokio::test]
    async fn wait_for_engine_ready_handles_503_loading_then_200() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_clone = Arc::clone(&attempts);

        let router = Router::new().route(
            "/health",
            get(move || {
                let c = Arc::clone(&attempts_clone);
                async move {
                    let n = c.fetch_add(1, Ordering::SeqCst);
                    if n < 2 {
                        (
                            StatusCode::SERVICE_UNAVAILABLE,
                            Json(json!({"status": "loading"})),
                        )
                    } else {
                        (StatusCode::OK, Json(json!({"status": "ok"})))
                    }
                }
            }),
        );
        let url = spawn_mock_engine(router).await;

        wait_for_engine_ready(&url, Duration::from_secs(5))
            .await
            .expect("engine becomes ready");
        assert!(attempts.load(Ordering::SeqCst) >= 3);
    }

    #[tokio::test]
    async fn supervisor_lifecycle_and_control_shutdown() {
        let dir = tempdir().expect("tempdir");
        let paths = AppPaths::from_roots(
            dir.path().join("app"),
            dir.path().join("logs"),
            dir.path().join("caches"),
            dir.path().join("launch"),
        );
        paths.ensure_dirs().expect("ensure dirs");

        let (_raw_key, store) = generate_api_key();
        store.save(&paths.auth_file()).expect("save auth");

        let auth = ActiveKeyState::from_store(Some(&store)).expect("auth");
        let gw_cfg = GatewayConfig {
            upstream_base_url: "http://127.0.0.1:8788".to_string(),
            internal_inference_key: "internal".to_string(),
            active_model_id: "qwen4-35b-a3b".to_string(),
            upstream_model_id: "qwen4-35b-a3b".to_string(),
            context_length: 65_536,
            max_tokens: 4_096,
            family: local_llm_core::ModelFamily::Qwen4,
            reasoning_capability: local_llm_core::ReasoningCapability::Qwen4Enum,
            thinking_enabled: true,
            max_concurrent_requests: 1,
            max_queued_requests: 1,
            prefill_timeout_secs: 30,
            stream_idle_timeout_secs: 30,
            queue_wait_timeout_secs: 30,
            prevent_sleep: false,
            available_models: Vec::new(),
        };
        let gw_state = Arc::new(GatewayState::new(auth, gw_cfg).expect("gw state"));

        let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        let sup_cfg = SupervisorConfig::new(paths.clone(), bind_addr, gw_state, None);
        let supervisor = Supervisor::new(sup_cfg);

        let sock_path = paths.control_socket();
        let sup_task = tokio::spawn(async move { supervisor.run().await });

        // Wait for control socket to come up.
        let mut ready = false;
        for _ in 0..40 {
            if let Ok(ControlResponse::Pong) =
                send_control_request(&sock_path, &ControlRequest::Ping).await
            {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(ready, "control socket did not respond to Ping");

        let shutdown_resp = send_control_request(&sock_path, &ControlRequest::Shutdown)
            .await
            .expect("shutdown");
        assert!(matches!(shutdown_resp, ControlResponse::Ok { .. }));

        let res = tokio::time::timeout(Duration::from_secs(10), sup_task)
            .await
            .expect("supervisor exited promptly")
            .expect("join ok");
        assert!(res.is_ok());
        assert!(!sock_path.exists(), "control socket should be removed");
    }
}
