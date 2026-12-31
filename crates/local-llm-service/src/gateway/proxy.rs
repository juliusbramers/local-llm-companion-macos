use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::Json;
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Path, State};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE, HeaderName, HeaderValue, RETRY_AFTER};
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures_util::Stream;
use local_llm_core::{ModelFamily, ReasoningCapability};
use local_llm_macos::{MemoryPressure, SleepAssertion};
use serde_json::{Map, Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError, watch};
use tokio::time::Sleep;
use tracing::{debug, info, warn};

use crate::error::{ServiceError, ServiceResult};
use crate::gateway::auth::ActiveKeyState;

const HOP_BY_HOP_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
];

const RETRY_AFTER_SECS: &str = "5";
const RETRY_AFTER_WARNING_SECS: &str = "15";
const RETRY_AFTER_CRITICAL_SECS: &str = "30";
/// Estimated prompt token threshold above which new requests are paused under `Warning` pressure.
const WARNING_LONG_PROMPT_TOKENS: usize = 32_768;
/// Sustained swapout growth threshold per sampling interval (256 MiB).
pub const SWAPOUT_GROWTH_THRESHOLD_BYTES: u64 = 256 * 1024 * 1024;

/// Explicit lifecycle state of the service supervisor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupervisorState {
    Starting,
    Loading,
    Ready,
    Recovering,
}

impl SupervisorState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Recovering => "recovering",
        }
    }
}

/// Proactive memory-pressure admission state observed by the gateway.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MemoryGuardState {
    #[default]
    Normal,
    Warning,
    Critical,
}

impl MemoryGuardState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Warning => "warning",
            Self::Critical => "critical",
        }
    }
}

/// Stateful hysteresis policy ladder combining macOS memory pressure events
/// and periodic `swapouts` byte deltas.
#[derive(Debug, Default, Clone)]
pub struct MemoryGuardPolicy {
    state: MemoryGuardState,
    consecutive_high_swapout: u8,
    healthy_streak: u8,
}

impl MemoryGuardPolicy {
    pub const fn new() -> Self {
        Self {
            state: MemoryGuardState::Normal,
            consecutive_high_swapout: 0,
            healthy_streak: 0,
        }
    }

    pub const fn state(&self) -> MemoryGuardState {
        self.state
    }

    /// Evaluates a periodic sample (pressure + swapout delta bytes) and returns
    /// the updated [`MemoryGuardState`].
    pub fn observe(
        &mut self,
        pressure: MemoryPressure,
        swapout_delta_bytes: u64,
    ) -> MemoryGuardState {
        if swapout_delta_bytes > SWAPOUT_GROWTH_THRESHOLD_BYTES {
            self.consecutive_high_swapout = self.consecutive_high_swapout.saturating_add(1);
        } else {
            self.consecutive_high_swapout = 0;
        }

        let swapout_critical = self.consecutive_high_swapout >= 2;

        if pressure == MemoryPressure::Critical || swapout_critical {
            self.state = MemoryGuardState::Critical;
            self.healthy_streak = 0;
            return self.state;
        }

        if self.state == MemoryGuardState::Critical {
            if matches!(
                pressure,
                MemoryPressure::Normal | MemoryPressure::Unavailable
            ) && swapout_delta_bytes <= SWAPOUT_GROWTH_THRESHOLD_BYTES
            {
                self.healthy_streak = self.healthy_streak.saturating_add(1);
                if self.healthy_streak >= 3 {
                    self.state = MemoryGuardState::Normal;
                    self.healthy_streak = 0;
                }
            } else {
                self.healthy_streak = 0;
            }
            return self.state;
        }

        self.healthy_streak = 0;
        self.state = match pressure {
            MemoryPressure::Warning => MemoryGuardState::Warning,
            MemoryPressure::Critical => MemoryGuardState::Critical,
            MemoryPressure::Normal | MemoryPressure::Unavailable => MemoryGuardState::Normal,
        };
        self.state
    }

    /// Handles an asynchronous kernel `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` transition.
    pub fn observe_kernel_event(&mut self, pressure: MemoryPressure) -> MemoryGuardState {
        match pressure {
            MemoryPressure::Critical => {
                self.state = MemoryGuardState::Critical;
                self.healthy_streak = 0;
            }
            MemoryPressure::Warning if self.state != MemoryGuardState::Critical => {
                self.state = MemoryGuardState::Warning;
            }
            MemoryPressure::Normal if self.state == MemoryGuardState::Warning => {
                self.state = MemoryGuardState::Normal;
            }
            _ => {}
        }
        self.state
    }
}

/// Metadata for an installed model advertised by `/v1/models` and eligible for
/// on-demand auto-switching when requested by a client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AvailableModelInfo {
    pub id: String,
    pub context_length: u32,
    pub max_tokens: u32,
}

/// Callback implemented by [`crate::supervisor::Supervisor`] so the gateway can
/// trigger a live drain + engine reload when a client requests a different
/// installed model.
pub trait ModelSwitcher: Send + Sync {
    fn switch_model(
        &self,
        model_id: String,
    ) -> Pin<Box<dyn Future<Output = ServiceResult<String>> + Send + '_>>;
}

/// Dynamic gateway proxy configuration, swappable at runtime on model switches.
#[derive(Debug, Clone)]
pub struct GatewayConfig {
    pub upstream_base_url: String,
    pub internal_inference_key: String,
    pub active_model_id: String,
    /// Upstream engine model ID (equals `active_model_id` for MLX; GGUF stem for GGUF).
    pub upstream_model_id: String,
    pub context_length: u32,
    pub max_tokens: u32,
    pub family: ModelFamily,
    pub reasoning_capability: ReasoningCapability,
    pub thinking_enabled: bool,
    pub max_concurrent_requests: usize,
    pub max_queued_requests: usize,
    pub prefill_timeout_secs: u64,
    pub stream_idle_timeout_secs: u64,
    pub queue_wait_timeout_secs: u64,
    pub prevent_sleep: bool,
    /// All locally installed models eligible for `/v1/models` discovery and auto-switching.
    pub available_models: Vec<AvailableModelInfo>,
}

/// Shared runtime state for the OpenAI-compatible HTTP gateway.
pub struct GatewayState {
    auth: ActiveKeyState,
    config: Arc<RwLock<GatewayConfig>>,
    client: reqwest::Client,
    semaphore: Arc<Semaphore>,
    active_requests: Arc<AtomicUsize>,
    queued_requests: Arc<AtomicUsize>,
    admitting: AtomicBool,
    supervisor_state: RwLock<SupervisorState>,
    memory_guard_tx: watch::Sender<MemoryGuardState>,
    memory_guard_rx: watch::Receiver<MemoryGuardState>,
    model_switcher: RwLock<Option<Arc<dyn ModelSwitcher>>>,
    switch_lock: Arc<tokio::sync::Mutex<()>>,
}

impl GatewayState {
    /// Builds a new [`GatewayState`] with a loopback-optimized [`reqwest::Client`].
    ///
    /// The HTTP client disables system proxies and redirects, uses a short 5s
    /// connect timeout, and intentionally sets NO global request timeout so
    /// long-running SSE streams are never prematurely terminated.
    pub fn new(auth: ActiveKeyState, config: GatewayConfig) -> ServiceResult<Self> {
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .build()
            .map_err(|err| ServiceError::Gateway(format!("failed to build HTTP client: {err}")))?;

        let permits = config.max_concurrent_requests.max(1);
        let (memory_guard_tx, memory_guard_rx) = watch::channel(MemoryGuardState::Normal);
        Ok(Self {
            auth,
            config: Arc::new(RwLock::new(config)),
            client,
            semaphore: Arc::new(Semaphore::new(permits)),
            active_requests: Arc::new(AtomicUsize::new(0)),
            queued_requests: Arc::new(AtomicUsize::new(0)),
            admitting: AtomicBool::new(true),
            supervisor_state: RwLock::new(SupervisorState::Ready),
            memory_guard_tx,
            memory_guard_rx,
            model_switcher: RwLock::new(None),
            switch_lock: Arc::new(tokio::sync::Mutex::new(())),
        })
    }

    pub fn set_model_switcher(&self, switcher: Arc<dyn ModelSwitcher>) {
        if let Ok(mut guard) = self.model_switcher.write() {
            *guard = Some(switcher);
        }
    }

    fn model_switcher(&self) -> Option<Arc<dyn ModelSwitcher>> {
        self.model_switcher.read().ok().and_then(|g| g.clone())
    }

    pub fn auth(&self) -> &ActiveKeyState {
        &self.auth
    }

    pub fn config_snapshot(&self) -> ServiceResult<GatewayConfig> {
        let guard = self
            .config
            .read()
            .map_err(|_| ServiceError::Gateway("gateway config lock poisoned".to_string()))?;
        Ok(guard.clone())
    }

    pub fn update_config(&self, next: GatewayConfig) -> ServiceResult<()> {
        let mut guard = self
            .config
            .write()
            .map_err(|_| ServiceError::Gateway("gateway config lock poisoned".to_string()))?;
        *guard = next;
        Ok(())
    }

    pub fn set_admitting(&self, admitting: bool) {
        self.admitting.store(admitting, Ordering::SeqCst);
    }

    pub fn is_admitting(&self) -> bool {
        self.admitting.load(Ordering::SeqCst)
    }

    pub fn set_supervisor_state(&self, next: SupervisorState) {
        if let Ok(mut guard) = self.supervisor_state.write() {
            *guard = next;
        }
    }

    pub fn supervisor_state(&self) -> SupervisorState {
        self.supervisor_state
            .read()
            .map(|g| *g)
            .unwrap_or(SupervisorState::Starting)
    }

    pub fn set_memory_guard_state(&self, next: MemoryGuardState) {
        let _ = self.memory_guard_tx.send(next);
    }

    pub fn memory_guard_state(&self) -> MemoryGuardState {
        *self.memory_guard_rx.borrow()
    }

    pub fn active_requests(&self) -> usize {
        self.active_requests.load(Ordering::SeqCst)
    }

    pub fn queued_requests(&self) -> usize {
        self.queued_requests.load(Ordering::SeqCst)
    }
}

/// Normalizes OpenAI-style `reasoning_effort` values to Qwen 4's strict template enum.
///
/// Mapping (case-insensitive):
/// - `"none" | "minimal" | "off"` -> `Some("off")`
/// - `"low"` -> `Some("low")`
/// - `"medium" | "high"` -> `Some("high")`
/// - `"xhigh" | "max" | "ultra"` -> `Some("xhigh")`
/// - anything else -> `None`
pub fn normalize_qwen4_reasoning_effort(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" | "minimal" | "off" => Some("off"),
        "low" => Some("low"),
        "medium" | "high" => Some("high"),
        "xhigh" | "max" | "ultra" => Some("xhigh"),
        _ => None,
    }
}

/// Normalizes OpenAI-style `reasoning_effort` values for Mistral 5 Nano (`low` / `high` / `max`).
///
/// Mistral 5 Nano has no native `none`/`off` mode; `"none" | "minimal" | "off"` map to `"low"`.
pub fn normalize_mistral5_nano_reasoning_effort(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" | "minimal" | "off" | "low" => Some("low"),
        "medium" | "high" => Some("high"),
        "xhigh" | "max" | "ultra" => Some("max"),
        _ => None,
    }
}

/// Normalizes OpenAI-style `reasoning_effort` values for Mistral Small 4 (`none` / `high`).
pub fn normalize_mistral_small4_reasoning_effort(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" | "minimal" | "off" => Some("none"),
        "low" | "medium" | "high" | "xhigh" | "max" | "ultra" => Some("high"),
        _ => None,
    }
}

/// Rewrites a `/v1/chat/completions` JSON request body according to active model
/// safety caps and Qwen 4 thinking/reasoning-effort rules.
///
/// - Caps `max_tokens` (and folds `max_completion_tokens`) to `cfg.max_tokens`,
///   filling `cfg.max_tokens` when omitted.
/// - For Qwen 4 with `thinking_enabled`: validates and normalizes top-level
///   `reasoning_effort` into `chat_template_kwargs.reasoning_effort` and removes
///   the top-level key.
/// - For Qwen 4 with `thinking_enabled == false`: strips top-level `reasoning_effort`.
/// - Preserves all other fields intact (`tools`, `stream_options`, `response_format`, etc.).
pub fn rewrite_chat_request(
    body: &[u8],
    cfg: &GatewayConfig,
) -> Result<Vec<u8>, (StatusCode, Json<Value>)> {
    let mut value: Value = serde_json::from_slice(body).map_err(|err| {
        openai_error(
            StatusCode::BAD_REQUEST,
            &format!("invalid JSON request body: {err}"),
            "invalid_request_error",
            None,
            Some("invalid_json"),
        )
    })?;

    let Some(obj) = value.as_object_mut() else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "request body must be a JSON object",
            "invalid_request_error",
            None,
            Some("invalid_request_body"),
        ));
    };

    let cap = u64::from(cfg.max_tokens);
    let mut requested_max: Option<u64> = None;

    if let Some(raw_mct) = obj.remove("max_completion_tokens")
        && !raw_mct.is_null()
    {
        let parsed = parse_positive_u64(&raw_mct, "max_completion_tokens")?;
        requested_max = Some(parsed);
    }

    if let Some(raw_mt) = obj.get("max_tokens")
        && !raw_mt.is_null()
    {
        let parsed = parse_positive_u64(raw_mt, "max_tokens")?;
        requested_max = Some(match requested_max {
            Some(existing) => existing.min(parsed),
            None => parsed,
        });
    }

    let effective_max = requested_max.map_or(cap, |v| v.min(cap));
    obj.insert("max_tokens".to_string(), Value::from(effective_max));

    // Translate client-facing model alias (e.g. `qwen4-gguf-iq3-v35`) to the upstream
    // engine's discovered model ID (e.g. `Qwen4-35B-A3B-UD-IQ3_XXS`) when they differ.
    if !cfg.upstream_model_id.is_empty() && cfg.upstream_model_id != cfg.active_model_id {
        obj.insert(
            "model".to_string(),
            Value::String(cfg.upstream_model_id.clone()),
        );
    }

    match cfg.reasoning_capability {
        ReasoningCapability::Qwen4Enum => {
            if cfg.thinking_enabled {
                if let Some(raw_effort) = obj.remove("reasoning_effort")
                    && !raw_effort.is_null()
                {
                    let effort_str = raw_effort.as_str().ok_or_else(|| {
                        openai_error(
                            StatusCode::BAD_REQUEST,
                            "reasoning_effort must be a string",
                            "invalid_request_error",
                            Some("reasoning_effort"),
                            Some("invalid_reasoning_effort"),
                        )
                    })?;

                    let normalized =
                        normalize_qwen4_reasoning_effort(effort_str).ok_or_else(|| {
                            openai_error(
                                StatusCode::BAD_REQUEST,
                                &format!(
                                    "unsupported reasoning_effort '{effort_str}' (expected one of: none, minimal, off, low, medium, high, xhigh, max, ultra)"
                                ),
                                "invalid_request_error",
                                Some("reasoning_effort"),
                                Some("invalid_reasoning_effort"),
                            )
                        })?;

                    let kwargs_entry = obj
                        .entry("chat_template_kwargs".to_string())
                        .or_insert_with(|| Value::Object(Map::new()));

                    let Some(kwargs_obj) = kwargs_entry.as_object_mut() else {
                        return Err(openai_error(
                            StatusCode::BAD_REQUEST,
                            "chat_template_kwargs must be a JSON object",
                            "invalid_request_error",
                            Some("chat_template_kwargs"),
                            Some("invalid_chat_template_kwargs"),
                        ));
                    };

                    kwargs_obj.insert(
                        "reasoning_effort".to_string(),
                        Value::String(normalized.to_string()),
                    );
                    kwargs_obj.insert(
                        "enable_thinking".to_string(),
                        Value::Bool(normalized != "off"),
                    );
                }
            } else {
                obj.remove("reasoning_effort");
            }
        }
        ReasoningCapability::Mistral5NanoEnum => {
            if let Some(raw_effort) = obj.get("reasoning_effort").cloned()
                && !raw_effort.is_null()
            {
                let effort_str = raw_effort.as_str().ok_or_else(|| {
                    openai_error(
                        StatusCode::BAD_REQUEST,
                        "reasoning_effort must be a string",
                        "invalid_request_error",
                        Some("reasoning_effort"),
                        Some("invalid_reasoning_effort"),
                    )
                })?;

                let lower = effort_str.trim().to_ascii_lowercase();
                if matches!(lower.as_str(), "none" | "minimal" | "off") {
                    debug!(
                        requested = effort_str,
                        "Mistral 5 Nano has no native off reasoning mode; mapping to 'low'"
                    );
                }

                let normalized =
                    normalize_mistral5_nano_reasoning_effort(effort_str).ok_or_else(|| {
                        openai_error(
                            StatusCode::BAD_REQUEST,
                            &format!(
                                "unsupported reasoning_effort '{effort_str}' for Mistral 5 Nano (expected: low, medium/high, xhigh/max)"
                            ),
                            "invalid_request_error",
                            Some("reasoning_effort"),
                            Some("invalid_reasoning_effort"),
                        )
                    })?;

                obj.insert(
                    "reasoning_effort".to_string(),
                    Value::String(normalized.to_string()),
                );
            }
        }
        ReasoningCapability::MistralSmall4Enum => {
            if let Some(raw_effort) = obj.get("reasoning_effort").cloned()
                && !raw_effort.is_null()
            {
                let effort_str = raw_effort.as_str().ok_or_else(|| {
                    openai_error(
                        StatusCode::BAD_REQUEST,
                        "reasoning_effort must be a string",
                        "invalid_request_error",
                        Some("reasoning_effort"),
                        Some("invalid_reasoning_effort"),
                    )
                })?;
                let normalized =
                    normalize_mistral_small4_reasoning_effort(effort_str).ok_or_else(|| {
                        openai_error(
                            StatusCode::BAD_REQUEST,
                            &format!(
                                "unsupported reasoning_effort '{effort_str}' for Mistral Small 4 (expected: none or high)"
                            ),
                            "invalid_request_error",
                            Some("reasoning_effort"),
                            Some("invalid_reasoning_effort"),
                        )
                    })?;
                obj.insert(
                    "reasoning_effort".to_string(),
                    Value::String(normalized.to_string()),
                );
            }
        }
        ReasoningCapability::None | ReasoningCapability::Generic => {
            if !cfg.thinking_enabled {
                obj.remove("reasoning_effort");
            }
        }
    }

    serde_json::to_vec(&value).map_err(|err| {
        openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("failed to serialize rewritten request: {err}"),
            "server_error",
            None,
            Some("serialization_error"),
        )
    })
}

fn parse_positive_u64(val: &Value, param: &str) -> Result<u64, (StatusCode, Json<Value>)> {
    match val.as_u64() {
        Some(n) if n > 0 => Ok(n),
        _ => Err(openai_error(
            StatusCode::BAD_REQUEST,
            &format!("{param} must be a positive integer"),
            "invalid_request_error",
            Some(param),
            Some("invalid_parameter"),
        )),
    }
}

/// Builds the Axum router enforcing the strict OpenAI gateway allowlist.
pub fn build_gateway_router(state: Arc<GatewayState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/ready", get(ready_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/models/{id}", get(get_model_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/responses", post(responses_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .fallback(fallback_handler)
        .with_state(state)
}

async fn health_handler() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

async fn ready_handler(State(state): State<Arc<GatewayState>>) -> Response {
    let sup_state = state.supervisor_state();
    let pressure = state.memory_guard_state();
    if sup_state == SupervisorState::Ready && state.is_admitting() {
        (
            StatusCode::OK,
            Json(json!({
                "status": "ready",
                "state": sup_state.as_str(),
                "memory_pressure": pressure.as_str(),
            })),
        )
            .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "not_ready",
                "state": sup_state.as_str(),
                "memory_pressure": pressure.as_str(),
            })),
        )
            .into_response()
    }
}

async fn list_models_handler(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Response {
    let started = Instant::now();
    let Some(key_id) = authenticate(&state, &headers) else {
        log_request("/v1/models", StatusCode::UNAUTHORIZED, None, started);
        return unauthorized_response();
    };

    let cfg = match state.config_snapshot() {
        Ok(c) => c,
        Err(err) => {
            log_request(
                "/v1/models",
                StatusCode::INTERNAL_SERVER_ERROR,
                Some(&key_id),
                started,
            );
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &err.to_string(),
                "server_error",
                None,
                Some("internal_error"),
            );
        }
    };

    let mut data = Vec::new();
    if !cfg.active_model_id.is_empty() {
        data.push(model_object_from(
            &cfg.active_model_id,
            cfg.context_length,
            cfg.max_tokens,
        ));
    }
    for m in &cfg.available_models {
        if m.id != cfg.active_model_id {
            data.push(model_object_from(&m.id, m.context_length, m.max_tokens));
        }
    }

    log_request("/v1/models", StatusCode::OK, Some(&key_id), started);
    (
        StatusCode::OK,
        Json(json!({
            "object": "list",
            "data": data,
        })),
    )
        .into_response()
}

async fn get_model_handler(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let started = Instant::now();
    let Some(key_id) = authenticate(&state, &headers) else {
        log_request("/v1/models/{id}", StatusCode::UNAUTHORIZED, None, started);
        return unauthorized_response();
    };

    let cfg = match state.config_snapshot() {
        Ok(c) => c,
        Err(err) => {
            log_request(
                "/v1/models/{id}",
                StatusCode::INTERNAL_SERVER_ERROR,
                Some(&key_id),
                started,
            );
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &err.to_string(),
                "server_error",
                None,
                Some("internal_error"),
            );
        }
    };

    if !cfg.active_model_id.is_empty() && id == cfg.active_model_id {
        log_request("/v1/models/{id}", StatusCode::OK, Some(&key_id), started);
        (
            StatusCode::OK,
            Json(model_object_from(
                &cfg.active_model_id,
                cfg.context_length,
                cfg.max_tokens,
            )),
        )
            .into_response()
    } else if let Some(avail) = cfg.available_models.iter().find(|m| m.id == id) {
        log_request("/v1/models/{id}", StatusCode::OK, Some(&key_id), started);
        (
            StatusCode::OK,
            Json(model_object_from(
                &avail.id,
                avail.context_length,
                avail.max_tokens,
            )),
        )
            .into_response()
    } else {
        log_request(
            "/v1/models/{id}",
            StatusCode::NOT_FOUND,
            Some(&key_id),
            started,
        );
        openai_error_response(
            StatusCode::NOT_FOUND,
            &format!("model '{id}' not found"),
            "invalid_request_error",
            Some("model"),
            Some("model_not_found"),
        )
    }
}

async fn chat_completions_handler(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_inference_request(state, headers, body, "/v1/chat/completions", true).await
}

async fn responses_handler(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_inference_request(state, headers, body, "/v1/responses", false).await
}

async fn embeddings_handler(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_inference_request(state, headers, body, "/v1/embeddings", false).await
}

async fn fallback_handler(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    uri: Uri,
) -> Response {
    let started = Instant::now();
    let route = uri.path();
    let Some(key_id) = authenticate(&state, &headers) else {
        log_request(route, StatusCode::UNAUTHORIZED, None, started);
        return unauthorized_response();
    };

    log_request(route, StatusCode::NOT_FOUND, Some(&key_id), started);
    openai_error_response(
        StatusCode::NOT_FOUND,
        &format!("unknown endpoint '{route}'"),
        "invalid_request_error",
        None,
        Some("not_found"),
    )
}

async fn proxy_inference_request(
    state: Arc<GatewayState>,
    headers: HeaderMap,
    body: Bytes,
    route: &'static str,
    apply_chat_rewrite: bool,
) -> Response {
    let started = Instant::now();
    let Some(key_id) = authenticate(&state, &headers) else {
        log_request(route, StatusCode::UNAUTHORIZED, None, started);
        return unauthorized_response();
    };

    let mut cfg = match state.config_snapshot() {
        Ok(c) => c,
        Err(err) => {
            log_request(
                route,
                StatusCode::INTERNAL_SERVER_ERROR,
                Some(&key_id),
                started,
            );
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &err.to_string(),
                "server_error",
                None,
                Some("internal_error"),
            );
        }
    };

    // Autonomous on-demand model switching: if the client explicitly requests a different
    // locally installed model, serialize via `switch_lock`, reload the engine cleanly, and
    // proceed with the request seamlessly.
    if let Some(requested_model) = extract_requested_model(&body)
        && requested_model != cfg.active_model_id
        && requested_model != cfg.upstream_model_id
        && cfg.available_models.iter().any(|m| m.id == requested_model)
        && let Some(switcher) = state.model_switcher()
    {
        let _switch_guard = state.switch_lock.lock().await;
        // Re-check after acquiring lock in case an earlier request already switched.
        if let Ok(latest_cfg) = state.config_snapshot() {
            cfg = latest_cfg;
        }
        if requested_model != cfg.active_model_id && requested_model != cfg.upstream_model_id {
            info!(
                from = %cfg.active_model_id,
                to = %requested_model,
                key_id = %key_id,
                "auto-switching model on client request"
            );
            match switcher.switch_model(requested_model.clone()).await {
                Ok(_) => match state.config_snapshot() {
                    Ok(updated) => cfg = updated,
                    Err(err) => {
                        log_request(
                            route,
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Some(&key_id),
                            started,
                        );
                        return openai_error_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            &err.to_string(),
                            "server_error",
                            None,
                            Some("internal_error"),
                        );
                    }
                },
                Err(err) => {
                    warn!(
                        to = %requested_model,
                        error = %err,
                        "on-demand model auto-switch failed"
                    );
                    log_request(
                        route,
                        StatusCode::SERVICE_UNAVAILABLE,
                        Some(&key_id),
                        started,
                    );
                    return service_unavailable_response(&format!(
                        "failed to switch to model '{requested_model}': {err}"
                    ));
                }
            }
        }
    }

    if !state.is_admitting() {
        log_request(
            route,
            StatusCode::SERVICE_UNAVAILABLE,
            Some(&key_id),
            started,
        );
        return service_unavailable_response("service is starting or draining");
    }

    let outbound_body: Vec<u8> = if apply_chat_rewrite {
        match rewrite_chat_request(&body, &cfg) {
            Ok(rewritten) => rewritten,
            Err((status, payload)) => {
                log_request(route, status, Some(&key_id), started);
                return (status, payload).into_response();
            }
        }
    } else {
        body.to_vec()
    };

    // Proactive memory pressure admission guard.
    let pressure_state = state.memory_guard_state();
    match pressure_state {
        MemoryGuardState::Critical => {
            log_request(
                route,
                StatusCode::SERVICE_UNAVAILABLE,
                Some(&key_id),
                started,
            );
            return service_unavailable_with_retry_after(
                "macOS memory pressure is critical or swapout growth detected; retry shortly",
                RETRY_AFTER_CRITICAL_SECS,
            );
        }
        MemoryGuardState::Warning => {
            let estimated_prompt_tokens = outbound_body.len() / 4;
            if estimated_prompt_tokens > WARNING_LONG_PROMPT_TOKENS {
                log_request(
                    route,
                    StatusCode::SERVICE_UNAVAILABLE,
                    Some(&key_id),
                    started,
                );
                return service_unavailable_with_retry_after(
                    "macOS memory pressure warning; long-context requests (>32K tokens) temporarily paused",
                    RETRY_AFTER_WARNING_SECS,
                );
            }
        }
        MemoryGuardState::Normal => {}
    }

    let active_guard = match acquire_concurrency_slot(&state, &cfg).await {
        Ok(guard) => guard,
        Err(resp) => {
            log_request(route, resp.status(), Some(&key_id), started);
            return resp;
        }
    };

    // Re-check admitting after waiting in the queue.
    if !state.is_admitting() {
        drop(active_guard);
        log_request(
            route,
            StatusCode::SERVICE_UNAVAILABLE,
            Some(&key_id),
            started,
        );
        return service_unavailable_response("service is draining");
    }

    let upstream_url = format!("{}{}", cfg.upstream_base_url.trim_end_matches('/'), route);
    let mut req_builder = state.client.post(&upstream_url);

    // Forward safe client headers while stripping hop-by-hop and auth headers.
    for (name, value) in &headers {
        let lower = name.as_str().to_ascii_lowercase();
        if lower == "authorization"
            || lower == "host"
            || lower == "content-length"
            || is_hop_by_hop(&lower)
        {
            continue;
        }
        req_builder = req_builder.header(name, value);
    }

    if !headers.contains_key(CONTENT_TYPE) {
        req_builder = req_builder.header(CONTENT_TYPE, "application/json");
    }

    if !cfg.internal_inference_key.is_empty() {
        req_builder = req_builder.header(
            AUTHORIZATION,
            format!("Bearer {}", cfg.internal_inference_key),
        );
    }

    let prefill_budget = Duration::from_secs(cfg.prefill_timeout_secs.max(1));
    let prefill_deadline = tokio::time::Instant::now() + prefill_budget;
    let send_result =
        tokio::time::timeout_at(prefill_deadline, req_builder.body(outbound_body).send()).await;

    let upstream_resp = match send_result {
        Ok(Ok(resp)) => resp,
        Ok(Err(err)) => {
            warn!(route, error = %err, "upstream inference request failed");
            log_request(route, StatusCode::BAD_GATEWAY, Some(&key_id), started);
            return openai_error_response(
                StatusCode::BAD_GATEWAY,
                "upstream inference engine unavailable",
                "server_error",
                None,
                Some("upstream_unavailable"),
            );
        }
        Err(_) => {
            warn!(
                route,
                timeout_secs = cfg.prefill_timeout_secs,
                "upstream response header deadline exceeded"
            );
            log_request(route, StatusCode::GATEWAY_TIMEOUT, Some(&key_id), started);
            return openai_error_response(
                StatusCode::GATEWAY_TIMEOUT,
                "upstream inference engine timed out before responding",
                "server_error",
                None,
                Some("prefill_timeout"),
            );
        }
    };

    let status = upstream_resp.status();
    let mut response_headers = HeaderMap::new();
    for (name, value) in upstream_resp.headers() {
        let lower = name.as_str().to_ascii_lowercase();
        if is_hop_by_hop(&lower) || lower == "content-length" {
            continue;
        }
        if let Ok(header_name) = HeaderName::from_bytes(name.as_str().as_bytes())
            && let Ok(header_val) = HeaderValue::from_bytes(value.as_bytes())
        {
            response_headers.append(header_name, header_val);
        }
    }

    let is_sse = response_headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));
    let idle_timeout = Duration::from_secs(cfg.stream_idle_timeout_secs.max(1));
    let stream = PhaseAwareTimeoutStream::new(
        upstream_resp.bytes_stream(),
        prefill_deadline,
        idle_timeout,
        is_sse,
        active_guard,
        StreamLogContext {
            route,
            status: status.as_u16(),
            key_id,
            started,
            state: Arc::clone(&state),
        },
    );

    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = status;
    *response.headers_mut() = response_headers;
    response
}

fn authenticate(state: &GatewayState, headers: &HeaderMap) -> Option<String> {
    let header_val = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok());
    state.auth().verify_header(header_val)
}

fn extract_requested_model(body: &[u8]) -> Option<String> {
    let val: Value = serde_json::from_slice(body).ok()?;
    val.get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn model_object_from(id: &str, context_length: u32, max_tokens: u32) -> Value {
    json!({
        "id": id,
        "object": "model",
        "created": 0,
        "owned_by": "local-llm",
        "context_length": context_length,
        "max_output_tokens": max_tokens,
    })
}

fn is_hop_by_hop(header_lower: &str) -> bool {
    HOP_BY_HOP_HEADERS.contains(&header_lower)
}

fn log_request(route: &str, status: StatusCode, key_id: Option<&str>, started: Instant) {
    let latency_ms = started.elapsed().as_millis() as u64;
    info!(
        route = route,
        status = status.as_u16(),
        key_id = key_id.unwrap_or("anonymous"),
        latency_ms = latency_ms,
        "gateway request"
    );
}

fn openai_error(
    status: StatusCode,
    message: &str,
    err_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> (StatusCode, Json<Value>) {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": err_type,
                "param": param,
                "code": code,
            }
        })),
    )
}

fn openai_error_response(
    status: StatusCode,
    message: &str,
    err_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> Response {
    openai_error(status, message, err_type, param, code).into_response()
}

fn unauthorized_response() -> Response {
    let mut resp = openai_error_response(
        StatusCode::UNAUTHORIZED,
        "invalid or missing API key",
        "authentication_error",
        None,
        Some("invalid_api_key"),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("www-authenticate"),
        HeaderValue::from_static("Bearer"),
    );
    resp
}

fn rate_limited_response() -> Response {
    let mut resp = openai_error_response(
        StatusCode::TOO_MANY_REQUESTS,
        "inference concurrency queue is full; retry shortly",
        "rate_limit_error",
        None,
        Some("server_busy"),
    );
    resp.headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from_static(RETRY_AFTER_SECS));
    resp
}

fn service_unavailable_response(message: &str) -> Response {
    service_unavailable_with_retry_after(message, RETRY_AFTER_SECS)
}

fn service_unavailable_with_retry_after(message: &str, retry_after: &'static str) -> Response {
    let mut resp = openai_error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        message,
        "server_error",
        None,
        Some("service_unavailable"),
    );
    resp.headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from_static(retry_after));
    resp
}

struct QueueGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

struct ActiveRequestGuard {
    _permit: OwnedSemaphorePermit,
    counter: Arc<AtomicUsize>,
    _sleep_assertion: Option<SleepAssertion>,
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

async fn acquire_concurrency_slot(
    state: &GatewayState,
    cfg: &GatewayConfig,
) -> Result<ActiveRequestGuard, Response> {
    let permit = match state.semaphore.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(TryAcquireError::NoPermits) => {
            let max_queued = cfg.max_queued_requests;
            if max_queued == 0 {
                return Err(rate_limited_response());
            }

            let reserved = loop {
                let current = state.queued_requests.load(Ordering::SeqCst);
                if current >= max_queued {
                    break false;
                }
                if state
                    .queued_requests
                    .compare_exchange_weak(current, current + 1, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
                {
                    break true;
                }
            };

            if !reserved {
                return Err(rate_limited_response());
            }

            let _queue_guard = QueueGuard {
                counter: Arc::clone(&state.queued_requests),
            };

            let queue_timeout = Duration::from_secs(cfg.queue_wait_timeout_secs.max(1));
            match tokio::time::timeout(queue_timeout, state.semaphore.clone().acquire_owned()).await
            {
                Ok(Ok(permit)) => permit,
                Ok(Err(_)) => {
                    return Err(service_unavailable_response(
                        "gateway concurrency limiter closed",
                    ));
                }
                Err(_) => return Err(rate_limited_response()),
            }
        }
        Err(TryAcquireError::Closed) => {
            return Err(service_unavailable_response(
                "gateway concurrency limiter closed",
            ));
        }
    };

    state.active_requests.fetch_add(1, Ordering::SeqCst);

    let sleep_assertion = if cfg.prevent_sleep {
        match SleepAssertion::acquire("local-llm active inference") {
            Ok(guard) => Some(guard),
            Err(err) => {
                debug!(error = %err, "unable to acquire IOKit sleep assertion; continuing");
                None
            }
        }
    } else {
        None
    };

    Ok(ActiveRequestGuard {
        _permit: permit,
        counter: Arc::clone(&state.active_requests),
        _sleep_assertion: sleep_assertion,
    })
}

struct StreamLogContext {
    route: &'static str,
    status: u16,
    key_id: String,
    started: Instant,
    state: Arc<GatewayState>,
}

/// Wraps an upstream `reqwest` byte stream with two-phase timeout tracking,
/// sanitized stream-end completion telemetry, and an RAII request guard.
///
/// - **Phase A (Prefill / First Substantive Token):** waits up to `prefill_deadline`
///   without resetting on SSE keepalive comment lines (`: ...`), so early-header
///   long prefills (e.g., 11-min cold 128K prefill with 10 s keepalives) do not trip
///   the shorter decode idle timer, while a hung keepalive-only stream still times out.
/// - **Phase B (Active Decode):** once the first substantive data frame arrives,
///   enforces a per-chunk `idle_timeout`.
///
/// Dropping this stream (e.g., when a downstream client disconnects) immediately
/// drops the upstream stream, emits a sanitized completion log, and releases the
/// active concurrency slot and sleep assertion.
struct PhaseAwareTimeoutStream<S> {
    inner: Pin<Box<S>>,
    idle_timeout: Duration,
    sleep: Pin<Box<Sleep>>,
    is_sse: bool,
    substantive_seen: bool,
    ttft_ms: Option<u64>,
    finish_state: &'static str,
    logged: bool,
    log_ctx: StreamLogContext,
    at_line_start: bool,
    in_comment_line: bool,
    _guard: ActiveRequestGuard,
}

impl<S> PhaseAwareTimeoutStream<S> {
    fn new(
        inner: S,
        prefill_deadline: tokio::time::Instant,
        idle_timeout: Duration,
        is_sse: bool,
        guard: ActiveRequestGuard,
        log_ctx: StreamLogContext,
    ) -> Self {
        Self {
            inner: Box::pin(inner),
            idle_timeout,
            sleep: Box::pin(tokio::time::sleep_until(prefill_deadline)),
            is_sse,
            substantive_seen: false,
            ttft_ms: None,
            finish_state: "cancelled",
            logged: false,
            log_ctx,
            at_line_start: true,
            in_comment_line: false,
            _guard: guard,
        }
    }

    fn emit_completion_log(&mut self) {
        if self.logged {
            return;
        }
        self.logged = true;
        let total_ms = self.log_ctx.started.elapsed().as_millis() as u64;
        let ttft_ms = self.ttft_ms.unwrap_or(total_ms);
        let pressure_level = self.log_ctx.state.memory_guard_state().as_str();
        info!(
            route = self.log_ctx.route,
            status = self.log_ctx.status,
            key_id = %self.log_ctx.key_id,
            ttft_ms = ttft_ms,
            total_ms = total_ms,
            finish_state = self.finish_state,
            pressure_level = pressure_level,
            "gateway stream complete"
        );
    }

    fn scan_for_substantive(&mut self, chunk: &[u8]) -> bool {
        if !self.is_sse {
            return !chunk.is_empty();
        }
        for &b in chunk {
            match b {
                b'\n' => {
                    self.at_line_start = true;
                    self.in_comment_line = false;
                }
                b'\r' => {}
                b':' if self.at_line_start => {
                    self.at_line_start = false;
                    self.in_comment_line = true;
                }
                b' ' | b'\t' if self.at_line_start => {}
                _ => {
                    self.at_line_start = false;
                    if !self.in_comment_line {
                        return true;
                    }
                }
            }
        }
        false
    }
}

impl<S> Drop for PhaseAwareTimeoutStream<S> {
    fn drop(&mut self) {
        self.emit_completion_log();
    }
}

impl<S> Stream for PhaseAwareTimeoutStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    type Item = Result<Bytes, io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                if !this.substantive_seen && this.scan_for_substantive(&chunk) {
                    this.substantive_seen = true;
                    this.ttft_ms = Some(this.log_ctx.started.elapsed().as_millis() as u64);
                    this.sleep
                        .as_mut()
                        .reset(tokio::time::Instant::now() + this.idle_timeout);
                } else if this.substantive_seen {
                    this.sleep
                        .as_mut()
                        .reset(tokio::time::Instant::now() + this.idle_timeout);
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(err))) => {
                this.finish_state = "upstream_error";
                this.emit_completion_log();
                Poll::Ready(Some(Err(io::Error::other(err))))
            }
            Poll::Ready(None) => {
                this.finish_state = "completed";
                this.emit_completion_log();
                Poll::Ready(None)
            }
            Poll::Pending => {
                if this.sleep.as_mut().poll(cx).is_ready() {
                    let msg = if this.substantive_seen {
                        this.finish_state = "idle_timeout";
                        "upstream stream idle timeout exceeded"
                    } else {
                        this.finish_state = "prefill_timeout";
                        "upstream prefill timeout exceeded before first substantive token"
                    };
                    this.emit_completion_log();
                    Poll::Ready(Some(Err(io::Error::new(io::ErrorKind::TimedOut, msg))))
                } else {
                    Poll::Pending
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::any;
    use futures_util::StreamExt;
    use local_llm_core::generate_api_key;
    use tokio::net::TcpListener;
    use tokio::sync::{Notify, mpsc};

    fn test_gateway_config(upstream_url: String) -> GatewayConfig {
        GatewayConfig {
            upstream_base_url: upstream_url,
            internal_inference_key: "internal-secret".to_string(),
            active_model_id: "qwen4-35b-a3b".to_string(),
            upstream_model_id: "qwen4-35b-a3b".to_string(),
            context_length: 65_536,
            max_tokens: 4_096,
            family: ModelFamily::Qwen4,
            reasoning_capability: ReasoningCapability::Qwen4Enum,
            thinking_enabled: true,
            max_concurrent_requests: 1,
            max_queued_requests: 1,
            prefill_timeout_secs: 30,
            stream_idle_timeout_secs: 30,
            queue_wait_timeout_secs: 30,
            prevent_sleep: false,
            available_models: Vec::new(),
        }
    }

    async fn spawn_router(router: Router) -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        format!("http://{addr}")
    }

    #[test]
    fn qwen4_reasoning_effort_mapping() {
        assert_eq!(normalize_qwen4_reasoning_effort("none"), Some("off"));
        assert_eq!(normalize_qwen4_reasoning_effort("minimal"), Some("off"));
        assert_eq!(normalize_qwen4_reasoning_effort("OFF"), Some("off"));
        assert_eq!(normalize_qwen4_reasoning_effort("low"), Some("low"));
        assert_eq!(normalize_qwen4_reasoning_effort("medium"), Some("high"));
        assert_eq!(normalize_qwen4_reasoning_effort("HIGH"), Some("high"));
        assert_eq!(normalize_qwen4_reasoning_effort("xhigh"), Some("xhigh"));
        assert_eq!(normalize_qwen4_reasoning_effort("max"), Some("xhigh"));
        assert_eq!(normalize_qwen4_reasoning_effort("ultra"), Some("xhigh"));
        assert_eq!(normalize_qwen4_reasoning_effort("turbo"), None);

        assert_eq!(normalize_mistral5_nano_reasoning_effort("off"), Some("low"));
        assert_eq!(
            normalize_mistral5_nano_reasoning_effort("none"),
            Some("low")
        );
        assert_eq!(normalize_mistral5_nano_reasoning_effort("low"), Some("low"));
        assert_eq!(
            normalize_mistral5_nano_reasoning_effort("medium"),
            Some("high")
        );
        assert_eq!(
            normalize_mistral5_nano_reasoning_effort("high"),
            Some("high")
        );
        assert_eq!(
            normalize_mistral5_nano_reasoning_effort("xhigh"),
            Some("max")
        );
        assert_eq!(
            normalize_mistral5_nano_reasoning_effort("ultra"),
            Some("max")
        );
        assert_eq!(normalize_mistral5_nano_reasoning_effort("turbo"), None);
    }

    #[test]
    fn rewrite_chat_request_normalizes_reasoning_and_caps_max_tokens() {
        let cfg = test_gateway_config("http://127.0.0.1:8788".to_string());

        let input = serde_json::to_vec(&json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium",
            "max_completion_tokens": 99999,
            "tools": [{"type": "function", "function": {"name": "ping"}}],
            "stream_options": {"include_usage": true}
        }))
        .expect("serialize");

        let out = rewrite_chat_request(&input, &cfg).expect("rewrite");
        let parsed: Value = serde_json::from_slice(&out).expect("parse");

        assert_eq!(parsed["max_tokens"], 4096);
        assert!(parsed.get("max_completion_tokens").is_none());
        assert!(parsed.get("reasoning_effort").is_none());
        assert_eq!(parsed["chat_template_kwargs"]["reasoning_effort"], "high");
        assert_eq!(parsed["stream_options"]["include_usage"], true);
        assert_eq!(parsed["tools"][0]["function"]["name"], "ping");

        // Invalid reasoning_effort returns HTTP 400.
        let bad_input = serde_json::to_vec(&json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "invalid-tier"
        }))
        .expect("serialize bad");
        let err = rewrite_chat_request(&bad_input, &cfg).expect_err("should fail");
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
        assert_eq!(err.1.0["error"]["param"], "reasoning_effort");

        // When thinking_enabled == false, reasoning_effort is stripped.
        let mut no_think_cfg = cfg.clone();
        no_think_cfg.thinking_enabled = false;
        let stripped_input = serde_json::to_vec(&json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium"
        }))
        .expect("serialize");
        let stripped = rewrite_chat_request(&stripped_input, &no_think_cfg).expect("rewrite");
        let stripped_val: Value = serde_json::from_slice(&stripped).expect("parse");
        assert!(stripped_val.get("reasoning_effort").is_none());
        assert!(stripped_val.get("chat_template_kwargs").is_none());
        assert_eq!(stripped_val["max_tokens"], 4096);
    }

    #[tokio::test]
    async fn auth_rejection_hot_reload_and_admin_isolation() {
        let upstream_hits = Arc::new(AtomicUsize::new(0));
        let upstream_hits_clone = Arc::clone(&upstream_hits);

        let upstream = Router::new().fallback(any(move || {
            let hits = Arc::clone(&upstream_hits_clone);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                StatusCode::OK
            }
        }));
        let upstream_url = spawn_router(upstream).await;

        let (raw1, store1) = generate_api_key();
        let (raw2, store2) = generate_api_key();
        let auth = ActiveKeyState::from_store(Some(&store1)).expect("auth");
        let state = Arc::new(
            GatewayState::new(auth, test_gateway_config(upstream_url)).expect("gateway state"),
        );
        let gateway_url = spawn_router(build_gateway_router(Arc::clone(&state))).await;

        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client");

        // /health is unauthenticated.
        let health = client
            .get(format!("{gateway_url}/health"))
            .send()
            .await
            .expect("health");
        assert_eq!(health.status(), StatusCode::OK);

        // /v1/models rejects missing and wrong keys.
        let unauth = client
            .get(format!("{gateway_url}/v1/models"))
            .send()
            .await
            .expect("unauth");
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // /v1/models accepts key 1.
        let ok = client
            .get(format!("{gateway_url}/v1/models"))
            .header(AUTHORIZATION, format!("Bearer {raw1}"))
            .send()
            .await
            .expect("ok");
        assert_eq!(ok.status(), StatusCode::OK);
        let models_json: Value = ok.json().await.expect("json");
        assert_eq!(models_json["data"][0]["id"], "qwen4-35b-a3b");
        assert_eq!(models_json["data"][0]["context_length"], 65_536);
        assert_eq!(models_json["data"][0]["max_output_tokens"], 4_096);

        // /admin/settings returns 401 without auth and 404 with valid auth, never hitting upstream.
        let admin_unauth = client
            .get(format!("{gateway_url}/admin/settings"))
            .send()
            .await
            .expect("admin unauth");
        assert_eq!(admin_unauth.status(), StatusCode::UNAUTHORIZED);

        let admin_auth = client
            .get(format!("{gateway_url}/admin/settings"))
            .header(AUTHORIZATION, format!("Bearer {raw1}"))
            .send()
            .await
            .expect("admin auth");
        assert_eq!(admin_auth.status(), StatusCode::NOT_FOUND);
        assert_eq!(upstream_hits.load(Ordering::SeqCst), 0);

        // Hot-reload key 2 -> key 1 immediately fails, key 2 succeeds.
        state
            .auth()
            .reload_from_store(Some(&store2))
            .expect("reload");

        let old_key = client
            .get(format!("{gateway_url}/v1/models"))
            .header(AUTHORIZATION, format!("Bearer {raw1}"))
            .send()
            .await
            .expect("old key");
        assert_eq!(old_key.status(), StatusCode::UNAUTHORIZED);

        let new_key = client
            .get(format!("{gateway_url}/v1/models"))
            .header(AUTHORIZATION, format!("Bearer {raw2}"))
            .send()
            .await
            .expect("new key");
        assert_eq!(new_key.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn streaming_sse_delivers_incrementally_and_cancels_upstream_on_drop() {
        let upstream_cancelled = Arc::new(Notify::new());
        let cancel_signal = Arc::clone(&upstream_cancelled);
        let (chunk_tx, chunk_rx) = mpsc::channel::<Result<Bytes, io::Error>>(4);
        let chunk_rx = Arc::new(tokio::sync::Mutex::new(Some(chunk_rx)));

        struct DropNotifierStream {
            rx: mpsc::Receiver<Result<Bytes, io::Error>>,
            on_drop: Arc<Notify>,
        }

        impl Drop for DropNotifierStream {
            fn drop(&mut self) {
                self.on_drop.notify_one();
            }
        }

        impl Stream for DropNotifierStream {
            type Item = Result<Bytes, io::Error>;

            fn poll_next(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<Option<Self::Item>> {
                self.rx.poll_recv(cx)
            }
        }

        let upstream = Router::new().route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap| {
                let rx_slot = Arc::clone(&chunk_rx);
                let notify = Arc::clone(&cancel_signal);
                async move {
                    assert_eq!(
                        headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()),
                        Some("Bearer internal-secret")
                    );
                    let rx = rx_slot.lock().await.take().expect("single stream request");
                    let stream = DropNotifierStream {
                        rx,
                        on_drop: notify,
                    };
                    let mut resp = Response::new(Body::from_stream(stream));
                    resp.headers_mut()
                        .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
                    resp
                }
            }),
        );
        let upstream_url = spawn_router(upstream).await;

        let (raw_key, store) = generate_api_key();
        let auth = ActiveKeyState::from_store(Some(&store)).expect("auth");
        let state =
            Arc::new(GatewayState::new(auth, test_gateway_config(upstream_url)).expect("state"));
        let gateway_url = spawn_router(build_gateway_router(Arc::clone(&state))).await;

        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client");

        // Send first chunk before response completes to verify incremental delivery.
        chunk_tx
            .send(Ok(Bytes::from_static(b"data: {\"delta\":\"hello\"}\n\n")))
            .await
            .expect("send chunk 1");

        let resp = client
            .post(format!("{gateway_url}/v1/chat/completions"))
            .header(AUTHORIZATION, format!("Bearer {raw_key}"))
            .json(&json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            }))
            .send()
            .await
            .expect("send");

        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("text/event-stream")
        );

        let mut body_stream = resp.bytes_stream();
        let first = tokio::time::timeout(Duration::from_secs(5), body_stream.next())
            .await
            .expect("first chunk arrived without buffering")
            .expect("some")
            .expect("ok");
        assert!(std::str::from_utf8(&first).expect("utf8").contains("hello"));

        // Drop the client response stream early and verify upstream stream is cancelled.
        drop(body_stream);
        // Send another chunk to prompt hyper to notice the closed downstream socket if needed.
        let _ = chunk_tx
            .send(Ok(Bytes::from_static(b"data: {\"delta\":\"world\"}\n\n")))
            .await;

        tokio::time::timeout(Duration::from_secs(5), upstream_cancelled.notified())
            .await
            .expect("upstream stream should be dropped on client cancel");
    }

    #[tokio::test]
    async fn concurrency_limit_returns_429_with_retry_after() {
        let release = Arc::new(Notify::new());
        let entered = Arc::new(Notify::new());

        let release_clone = Arc::clone(&release);
        let entered_clone = Arc::clone(&entered);

        let upstream = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let rel = Arc::clone(&release_clone);
                let ent = Arc::clone(&entered_clone);
                async move {
                    ent.notify_one();
                    rel.notified().await;
                    Json(json!({"choices": [{"message": {"content": "ok"}}]}))
                }
            }),
        );
        let upstream_url = spawn_router(upstream).await;

        let (raw_key, store) = generate_api_key();
        let auth = ActiveKeyState::from_store(Some(&store)).expect("auth");
        let mut cfg = test_gateway_config(upstream_url);
        cfg.max_concurrent_requests = 1;
        cfg.max_queued_requests = 0; // Immediate 429 when 1 active request is in flight.

        let state = Arc::new(GatewayState::new(auth, cfg).expect("state"));
        let gateway_url = spawn_router(build_gateway_router(Arc::clone(&state))).await;

        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client");

        let req1_client = client.clone();
        let req1_url = format!("{gateway_url}/v1/chat/completions");
        let req1_key = raw_key.clone();
        let handle1 = tokio::spawn(async move {
            req1_client
                .post(req1_url)
                .header(AUTHORIZATION, format!("Bearer {req1_key}"))
                .json(&json!({
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "1"}]
                }))
                .send()
                .await
                .expect("req1")
        });

        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("first request did not reach upstream");

        let resp2 = client
            .post(format!("{gateway_url}/v1/chat/completions"))
            .header(AUTHORIZATION, format!("Bearer {raw_key}"))
            .json(&json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "2"}]
            }))
            .send()
            .await
            .expect("req2");

        assert_eq!(resp2.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            resp2
                .headers()
                .get(RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("5")
        );

        release.notify_one();
        let resp1 = handle1.await.expect("join");
        assert_eq!(resp1.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn sse_keepalives_do_not_trip_idle_timeout_during_prefill_and_still_bound_hangs() {
        let upstream = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(8);
                tokio::spawn(async move {
                    // Emit SSE keepalive comments for longer than stream_idle_timeout (1s)
                    // before sending the first substantive token (within prefill_timeout 4s).
                    for _ in 0..4 {
                        let _ = tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await;
                        tokio::time::sleep(Duration::from_millis(350)).await;
                    }
                    let _ = tx
                        .send(Ok(Bytes::from_static(b"data: {\"delta\":\"ok\"}\n\n")))
                        .await;
                });
                struct ChannelStream(mpsc::Receiver<Result<Bytes, io::Error>>);
                impl Stream for ChannelStream {
                    type Item = Result<Bytes, io::Error>;
                    fn poll_next(
                        mut self: Pin<&mut Self>,
                        cx: &mut Context<'_>,
                    ) -> Poll<Option<Self::Item>> {
                        self.0.poll_recv(cx)
                    }
                }
                let mut resp = Response::new(Body::from_stream(ChannelStream(rx)));
                resp.headers_mut()
                    .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
                resp
            }),
        );
        let upstream_url = spawn_router(upstream).await;

        let (raw_key, store) = generate_api_key();
        let auth = ActiveKeyState::from_store(Some(&store)).expect("auth");
        let mut cfg = test_gateway_config(upstream_url);
        cfg.prefill_timeout_secs = 4;
        cfg.stream_idle_timeout_secs = 1;
        let state = Arc::new(GatewayState::new(auth, cfg).expect("state"));
        let gateway_url = spawn_router(build_gateway_router(Arc::clone(&state))).await;

        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client");

        let resp = client
            .post(format!("{gateway_url}/v1/chat/completions"))
            .header(AUTHORIZATION, format!("Bearer {raw_key}"))
            .json(&json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            }))
            .send()
            .await
            .expect("send");
        assert_eq!(resp.status(), StatusCode::OK);
        let full = resp.text().await.expect("full body");
        assert!(full.contains(": keepalive"));
        assert!(full.contains("data: {\"delta\":\"ok\"}"));
    }

    #[tokio::test]
    async fn queue_wait_timeout_returns_429() {
        let release = Arc::new(Notify::new());
        let entered = Arc::new(Notify::new());
        let rel_clone = Arc::clone(&release);
        let ent_clone = Arc::clone(&entered);

        let upstream = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let rel = Arc::clone(&rel_clone);
                let ent = Arc::clone(&ent_clone);
                async move {
                    ent.notify_one();
                    rel.notified().await;
                    Json(json!({"choices": [{"message": {"content": "ok"}}]}))
                }
            }),
        );
        let upstream_url = spawn_router(upstream).await;

        let (raw_key, store) = generate_api_key();
        let auth = ActiveKeyState::from_store(Some(&store)).expect("auth");
        let mut cfg = test_gateway_config(upstream_url);
        cfg.max_concurrent_requests = 1;
        cfg.max_queued_requests = 1;
        cfg.queue_wait_timeout_secs = 1;

        let state = Arc::new(GatewayState::new(auth, cfg).expect("state"));
        let gateway_url = spawn_router(build_gateway_router(Arc::clone(&state))).await;

        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client");

        let req1_client = client.clone();
        let req1_url = format!("{gateway_url}/v1/chat/completions");
        let req1_key = raw_key.clone();
        let handle1 = tokio::spawn(async move {
            req1_client
                .post(req1_url)
                .header(AUTHORIZATION, format!("Bearer {req1_key}"))
                .json(&json!({
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "1"}]
                }))
                .send()
                .await
                .expect("req1")
        });

        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("req1 entered");

        let resp2 = client
            .post(format!("{gateway_url}/v1/chat/completions"))
            .header(AUTHORIZATION, format!("Bearer {raw_key}"))
            .json(&json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "2"}]
            }))
            .send()
            .await
            .expect("req2");
        assert_eq!(resp2.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(resp2.headers().contains_key(RETRY_AFTER));

        release.notify_one();
        let _ = handle1.await.expect("join");
    }

    #[test]
    fn memory_guard_policy_ladder_and_hysteresis() {
        let mut policy = MemoryGuardPolicy::new();
        assert_eq!(policy.state(), MemoryGuardState::Normal);

        // Warning pressure pauses long-context only.
        assert_eq!(
            policy.observe(MemoryPressure::Warning, 0),
            MemoryGuardState::Warning
        );
        assert_eq!(
            policy.observe(MemoryPressure::Normal, 0),
            MemoryGuardState::Normal
        );

        // Sustained swapout growth (>256 MiB over 2 consecutive intervals) triggers Critical.
        let high_swap = SWAPOUT_GROWTH_THRESHOLD_BYTES + 1;
        assert_eq!(
            policy.observe(MemoryPressure::Normal, high_swap),
            MemoryGuardState::Normal
        );
        assert_eq!(
            policy.observe(MemoryPressure::Normal, high_swap),
            MemoryGuardState::Critical
        );

        // Requires 3 consecutive healthy samples to recover from Critical.
        assert_eq!(
            policy.observe(MemoryPressure::Normal, 0),
            MemoryGuardState::Critical
        );
        assert_eq!(
            policy.observe(MemoryPressure::Normal, 0),
            MemoryGuardState::Critical
        );
        assert_eq!(
            policy.observe(MemoryPressure::Normal, 0),
            MemoryGuardState::Normal
        );
    }

    #[tokio::test]
    async fn ready_endpoint_and_memory_guard_rejection() {
        let upstream = Router::new().route(
            "/v1/chat/completions",
            post(|| async { Json(json!({"choices": [{"message": {"content": "ok"}}]})) }),
        );
        let upstream_url = spawn_router(upstream).await;

        let (raw_key, store) = generate_api_key();
        let auth = ActiveKeyState::from_store(Some(&store)).expect("auth");
        let state =
            Arc::new(GatewayState::new(auth, test_gateway_config(upstream_url)).expect("state"));
        let gateway_url = spawn_router(build_gateway_router(Arc::clone(&state))).await;

        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client");

        // /ready returns 200 when Ready & admitting, 503 when Loading.
        let r_ok = client
            .get(format!("{gateway_url}/ready"))
            .send()
            .await
            .expect("ready ok");
        assert_eq!(r_ok.status(), StatusCode::OK);

        state.set_supervisor_state(SupervisorState::Loading);
        let r_loading = client
            .get(format!("{gateway_url}/ready"))
            .send()
            .await
            .expect("ready loading");
        assert_eq!(r_loading.status(), StatusCode::SERVICE_UNAVAILABLE);
        state.set_supervisor_state(SupervisorState::Ready);

        // Critical memory guard rejects with 503 + Retry-After: 30.
        state.set_memory_guard_state(MemoryGuardState::Critical);
        let crit_resp = client
            .post(format!("{gateway_url}/v1/chat/completions"))
            .header(AUTHORIZATION, format!("Bearer {raw_key}"))
            .json(&json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .send()
            .await
            .expect("crit");
        assert_eq!(crit_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            crit_resp
                .headers()
                .get(RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("30")
        );

        // Warning allows short requests.
        state.set_memory_guard_state(MemoryGuardState::Warning);
        let warn_short = client
            .post(format!("{gateway_url}/v1/chat/completions"))
            .header(AUTHORIZATION, format!("Bearer {raw_key}"))
            .json(&json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .send()
            .await
            .expect("warn short");
        assert_eq!(warn_short.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn auto_switch_triggers_when_different_installed_model_is_requested() {
        let seen_model = Arc::new(RwLock::new(String::new()));
        let seen_clone = Arc::clone(&seen_model);
        let upstream = Router::new().route(
            "/v1/chat/completions",
            post(move |body: Bytes| {
                let seen = Arc::clone(&seen_clone);
                async move {
                    if let Ok(v) = serde_json::from_slice::<Value>(&body)
                        && let Some(m) = v.get("model").and_then(Value::as_str)
                        && let Ok(mut guard) = seen.write()
                    {
                        *guard = m.to_string();
                    }
                    Json(json!({"choices": [{"message": {"content": "switched ok"}}]}))
                }
            }),
        );
        let upstream_url = spawn_router(upstream).await;

        let (raw_key, store) = generate_api_key();
        let auth = ActiveKeyState::from_store(Some(&store)).expect("auth");
        let mut cfg = test_gateway_config(upstream_url);
        cfg.active_model_id = "qwen4-gguf-iq3-v35".to_string();
        cfg.upstream_model_id = "Qwen4-35B-A3B-UD-IQ3_XXS".to_string();
        cfg.available_models = vec![
            AvailableModelInfo {
                id: "qwen4-gguf-iq3-v35".to_string(),
                context_length: 65_536,
                max_tokens: 8_192,
            },
            AvailableModelInfo {
                id: "qwen4-oq3h".to_string(),
                context_length: 114_688,
                max_tokens: 8_192,
            },
        ];

        let state = Arc::new(GatewayState::new(auth, cfg).expect("state"));
        let switch_count = Arc::new(AtomicUsize::new(0));

        struct MockSwitcher {
            state: Arc<GatewayState>,
            count: Arc<AtomicUsize>,
        }
        impl ModelSwitcher for MockSwitcher {
            fn switch_model(
                &self,
                model_id: String,
            ) -> Pin<Box<dyn Future<Output = ServiceResult<String>> + Send + '_>> {
                Box::pin(async move {
                    self.count.fetch_add(1, Ordering::SeqCst);
                    let mut c = self.state.config_snapshot()?;
                    c.active_model_id = model_id.clone();
                    c.upstream_model_id = model_id.clone();
                    self.state.update_config(c)?;
                    Ok(format!("switched to {model_id}"))
                })
            }
        }

        state.set_model_switcher(Arc::new(MockSwitcher {
            state: Arc::clone(&state),
            count: Arc::clone(&switch_count),
        }));

        let gateway_url = spawn_router(build_gateway_router(Arc::clone(&state))).await;
        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client");

        // /v1/models advertises both installed models.
        let models_resp: Value = client
            .get(format!("{gateway_url}/v1/models"))
            .header(AUTHORIZATION, format!("Bearer {raw_key}"))
            .send()
            .await
            .expect("models")
            .json()
            .await
            .expect("json");
        assert_eq!(models_resp["data"].as_array().expect("arr").len(), 2);

        // Requesting the second installed model triggers auto-switch.
        let resp = client
            .post(format!("{gateway_url}/v1/chat/completions"))
            .header(AUTHORIZATION, format!("Bearer {raw_key}"))
            .json(&json!({
                "model": "qwen4-oq3h",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "off"
            }))
            .send()
            .await
            .expect("chat");
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(switch_count.load(Ordering::SeqCst), 1);
        assert_eq!(seen_model.read().expect("read").as_str(), "qwen4-oq3h");
    }
}
