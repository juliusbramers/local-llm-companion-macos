use std::fs;
use std::future::Future;
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use local_llm_core::{
    ControlRequest, ControlResponse, FILE_MODE_PRIVATE, ServiceStatusSnapshot, ensure_private_dir,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tracing::{debug, warn};

use crate::error::{ServiceError, ServiceResult};

const CONTROL_CLIENT_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_CONTROL_RESPONSE_BYTES: usize = 1024 * 1024;

/// Boxed `Send` future alias used by [`ControlHandler`] for dyn-compatibility.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Service-side handler for local Unix domain socket control plane commands.
pub trait ControlHandler: Send + Sync {
    fn status(&self) -> BoxFuture<'_, ServiceResult<ServiceStatusSnapshot>>;
    fn reload_auth(&self) -> BoxFuture<'_, ServiceResult<String>>;
    fn switch_model(&self, model_id: String) -> BoxFuture<'_, ServiceResult<String>>;
    fn smoke_probe(&self) -> BoxFuture<'_, ServiceResult<String>>;
    fn shutdown(&self) -> BoxFuture<'_, ServiceResult<String>>;
}

/// Binds a Unix domain socket at `socket_path` (`0600` permissions) and spawns
/// the Axum control server handling `POST /control`.
pub fn spawn_control_server(
    socket_path: &Path,
    handler: Arc<dyn ControlHandler>,
) -> ServiceResult<JoinHandle<()>> {
    let listener = bind_control_socket(socket_path)?;
    let router = build_control_router(handler);

    let handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            warn!(error = %err, "control plane server exited with error");
        }
    });

    Ok(handle)
}

/// Like [`spawn_control_server`], but supports graceful shutdown via a `watch` channel.
pub fn spawn_control_server_with_shutdown(
    socket_path: &Path,
    handler: Arc<dyn ControlHandler>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> ServiceResult<JoinHandle<()>> {
    let listener = bind_control_socket(socket_path)?;
    let router = build_control_router(handler);

    let handle = tokio::spawn(async move {
        let shutdown_fut = async move {
            if *shutdown_rx.borrow() {
                return;
            }
            while shutdown_rx.changed().await.is_ok() {
                if *shutdown_rx.borrow() {
                    break;
                }
            }
        };

        if let Err(err) = axum::serve(listener, router)
            .with_graceful_shutdown(shutdown_fut)
            .await
        {
            warn!(error = %err, "control plane server exited with error");
        }
    });

    Ok(handle)
}

fn bind_control_socket(socket_path: &Path) -> ServiceResult<UnixListener> {
    if let Some(parent) = socket_path.parent() {
        ensure_private_dir(parent)?;
    }

    // Safely remove a stale socket file before binding; refuse to unlink non-sockets.
    match fs::symlink_metadata(socket_path) {
        Ok(meta) => {
            if !meta.file_type().is_socket() {
                return Err(ServiceError::Control(format!(
                    "refusing to remove non-socket path at {}",
                    socket_path.display()
                )));
            }
            fs::remove_file(socket_path).map_err(|err| {
                ServiceError::Control(format!(
                    "failed to remove stale control socket {}: {err}",
                    socket_path.display()
                ))
            })?;
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(ServiceError::Control(format!(
                "failed to inspect control socket path {}: {err}",
                socket_path.display()
            )));
        }
    }

    let listener = UnixListener::bind(socket_path).map_err(|err| {
        ServiceError::Control(format!(
            "failed to bind control socket {}: {err}",
            socket_path.display()
        ))
    })?;

    fs::set_permissions(socket_path, fs::Permissions::from_mode(FILE_MODE_PRIVATE)).map_err(
        |err| {
            ServiceError::Control(format!(
                "failed to set 0600 permissions on {}: {err}",
                socket_path.display()
            ))
        },
    )?;

    debug!(socket = %socket_path.display(), "control socket bound");
    Ok(listener)
}

fn build_control_router(handler: Arc<dyn ControlHandler>) -> Router {
    Router::new()
        .route("/control", post(control_endpoint))
        .with_state(handler)
}

async fn control_endpoint(
    State(handler): State<Arc<dyn ControlHandler>>,
    Json(req): Json<ControlRequest>,
) -> Json<ControlResponse> {
    let response = match req {
        ControlRequest::Ping => ControlResponse::Pong,
        ControlRequest::Status => match handler.status().await {
            Ok(snapshot) => ControlResponse::Status { snapshot },
            Err(err) => ControlResponse::Error {
                message: err.to_string(),
            },
        },
        ControlRequest::ReloadAuth => match handler.reload_auth().await {
            Ok(message) => ControlResponse::Ok { message },
            Err(err) => ControlResponse::Error {
                message: err.to_string(),
            },
        },
        ControlRequest::SwitchModel { model_id } => match handler.switch_model(model_id).await {
            Ok(message) => ControlResponse::Ok { message },
            Err(err) => ControlResponse::Error {
                message: err.to_string(),
            },
        },
        ControlRequest::SmokeProbe => match handler.smoke_probe().await {
            Ok(message) => ControlResponse::Ok { message },
            Err(err) => ControlResponse::Error {
                message: err.to_string(),
            },
        },
        ControlRequest::Shutdown => match handler.shutdown().await {
            Ok(message) => ControlResponse::Ok { message },
            Err(err) => ControlResponse::Error {
                message: err.to_string(),
            },
        },
    };

    Json(response)
}

/// Sends a single [`ControlRequest`] over the local Unix domain socket and
/// decodes the [`ControlResponse`].
pub async fn send_control_request(
    socket_path: &Path,
    req: &ControlRequest,
) -> ServiceResult<ControlResponse> {
    tokio::time::timeout(
        CONTROL_CLIENT_TIMEOUT,
        send_control_request_inner(socket_path, req),
    )
    .await
    .map_err(|_| {
        ServiceError::Control(format!(
            "control request timed out after {}s on {}",
            CONTROL_CLIENT_TIMEOUT.as_secs(),
            socket_path.display()
        ))
    })?
}

async fn send_control_request_inner(
    socket_path: &Path,
    req: &ControlRequest,
) -> ServiceResult<ControlResponse> {
    let mut stream = UnixStream::connect(socket_path).await.map_err(|err| {
        ServiceError::Control(format!(
            "failed to connect to control socket {}: {err}",
            socket_path.display()
        ))
    })?;

    let body = serde_json::to_vec(req)?;
    let http_req = format!(
        "POST /control HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );

    stream.write_all(http_req.as_bytes()).await?;
    stream.write_all(&body).await?;
    stream.flush().await?;

    let mut raw_resp = Vec::new();
    let mut limited = stream.take((MAX_CONTROL_RESPONSE_BYTES + 1) as u64);
    limited.read_to_end(&mut raw_resp).await?;

    if raw_resp.len() > MAX_CONTROL_RESPONSE_BYTES {
        return Err(ServiceError::Control(
            "control response exceeded maximum allowed size".to_string(),
        ));
    }

    let Some(split_pos) = find_header_end(&raw_resp) else {
        return Err(ServiceError::Control(
            "malformed HTTP response from control socket".to_string(),
        ));
    };

    let header_bytes = &raw_resp[..split_pos];
    let body_bytes = &raw_resp[split_pos + 4..];

    let header_str = std::str::from_utf8(header_bytes).map_err(|err| {
        ServiceError::Control(format!("non-UTF-8 HTTP headers from control socket: {err}"))
    })?;

    let status_line = header_str.lines().next().unwrap_or_default();
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            ServiceError::Control(format!(
                "invalid HTTP status line from control socket: '{status_line}'"
            ))
        })?;

    if !(200..300).contains(&status_code) {
        return Err(ServiceError::Control(format!(
            "control socket returned HTTP {status_code}"
        )));
    }

    let is_chunked = header_str.lines().skip(1).any(|line| {
        if let Some((name, val)) = line.split_once(':') {
            name.trim().eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
        } else {
            false
        }
    });

    let decoded_body = if is_chunked {
        decode_chunked_body(body_bytes)?
    } else {
        body_bytes.to_vec()
    };

    let response: ControlResponse = serde_json::from_slice(&decoded_body)?;
    Ok(response)
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn decode_chunked_body(mut input: &[u8]) -> ServiceResult<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(crlf) = input.windows(2).position(|w| w == b"\r\n") else {
            return Err(ServiceError::Control(
                "truncated chunked response from control socket".to_string(),
            ));
        };
        let size_str = std::str::from_utf8(&input[..crlf])
            .map_err(|_| ServiceError::Control("invalid chunk size encoding".to_string()))?;
        let size_hex = size_str.split(';').next().unwrap_or_default().trim();
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| ServiceError::Control(format!("invalid chunk size '{size_hex}'")))?;

        input = &input[crlf + 2..];
        if size == 0 {
            break;
        }
        if input.len() < size + 2 {
            return Err(ServiceError::Control(
                "incomplete chunk payload from control socket".to_string(),
            ));
        }
        out.extend_from_slice(&input[..size]);
        input = &input[size + 2..];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use local_llm_core::EngineKind;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use tempfile::tempdir;

    struct MockControlHandler {
        reloads: AtomicUsize,
        shutdown_called: AtomicBool,
    }

    impl ControlHandler for MockControlHandler {
        fn status(&self) -> BoxFuture<'_, ServiceResult<ServiceStatusSnapshot>> {
            Box::pin(async move {
                Ok(ServiceStatusSnapshot {
                    running: true,
                    healthy: true,
                    active_model: Some("qwen4-35b-a3b".to_string()),
                    active_profile: Some("daily".to_string()),
                    engine: EngineKind::Omlx,
                    gateway_bind: "127.0.0.1:8787".to_string(),
                    engine_url: "http://127.0.0.1:8788".to_string(),
                    uptime_secs: 42,
                    active_requests: 0,
                    queued_requests: 0,
                    key_id: Some("sk-local-12345678".to_string()),
                    omlx_version: Some("0.8.7".to_string()),
                    splash_version: None,
                })
            })
        }

        fn reload_auth(&self) -> BoxFuture<'_, ServiceResult<String>> {
            Box::pin(async move {
                let count = self.reloads.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(format!("reloaded #{count}"))
            })
        }

        fn switch_model(&self, model_id: String) -> BoxFuture<'_, ServiceResult<String>> {
            Box::pin(async move { Ok(format!("switched to {model_id}")) })
        }

        fn smoke_probe(&self) -> BoxFuture<'_, ServiceResult<String>> {
            Box::pin(async move { Ok("smoke ok".to_string()) })
        }

        fn shutdown(&self) -> BoxFuture<'_, ServiceResult<String>> {
            Box::pin(async move {
                self.shutdown_called.store(true, Ordering::SeqCst);
                Ok("shutting down".to_string())
            })
        }
    }

    #[tokio::test]
    async fn control_socket_round_trip_and_permissions() {
        let dir = tempdir().expect("tempdir");
        let sock_path = dir.path().join("run").join("control.sock");

        let handler = Arc::new(MockControlHandler {
            reloads: AtomicUsize::new(0),
            shutdown_called: AtomicBool::new(false),
        });

        let handle = spawn_control_server(&sock_path, handler.clone()).expect("spawn control");

        // Verify socket permissions are 0600.
        let mode = fs::metadata(&sock_path).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode, FILE_MODE_PRIVATE);

        // Ping -> Pong
        let pong = send_control_request(&sock_path, &ControlRequest::Ping)
            .await
            .expect("ping");
        assert_eq!(pong, ControlResponse::Pong);

        // Status
        let status = send_control_request(&sock_path, &ControlRequest::Status)
            .await
            .expect("status");
        match status {
            ControlResponse::Status { snapshot } => {
                assert!(snapshot.running);
                assert_eq!(snapshot.active_model.as_deref(), Some("qwen4-35b-a3b"));
            }
            other => panic!("unexpected status response: {other:?}"),
        }

        // ReloadAuth
        let reload = send_control_request(&sock_path, &ControlRequest::ReloadAuth)
            .await
            .expect("reload");
        assert_eq!(
            reload,
            ControlResponse::Ok {
                message: "reloaded #1".to_string()
            }
        );

        // Shutdown
        let shutdown = send_control_request(&sock_path, &ControlRequest::Shutdown)
            .await
            .expect("shutdown");
        assert_eq!(
            shutdown,
            ControlResponse::Ok {
                message: "shutting down".to_string()
            }
        );
        assert!(handler.shutdown_called.load(Ordering::SeqCst));

        handle.abort();
    }
}
