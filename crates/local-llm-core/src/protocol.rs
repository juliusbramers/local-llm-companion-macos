use serde::{Deserialize, Serialize};

use crate::config::EngineKind;

/// Commands sent from the `local-llm` CLI to the running supervisor over `run/control.sock`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ControlRequest {
    Ping,
    Status,
    ReloadAuth,
    SwitchModel { model_id: String },
    SmokeProbe,
    Shutdown,
}

/// Live snapshot of the running `local-llm` service returned by `ControlRequest::Status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceStatusSnapshot {
    pub running: bool,
    pub healthy: bool,
    pub active_model: Option<String>,
    pub active_profile: Option<String>,
    pub engine: EngineKind,
    pub gateway_bind: String,
    pub engine_url: String,
    pub uptime_secs: u64,
    pub active_requests: usize,
    pub queued_requests: usize,
    pub key_id: Option<String>,
    pub omlx_version: Option<String>,
    pub splash_version: Option<String>,
}

/// Responses sent by the supervisor back to the CLI over `run/control.sock`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ControlResponse {
    Pong,
    Status { snapshot: ServiceStatusSnapshot },
    Ok { message: String },
    Error { message: String },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_protocol_json_round_trip() {
        let req = ControlRequest::SwitchModel {
            model_id: "qwen4-4bit".to_string(),
        };
        let encoded = serde_json::to_string(&req).expect("serialize req");
        let decoded: ControlRequest = serde_json::from_str(&encoded).expect("deserialize req");
        assert_eq!(decoded, req);

        let resp = ControlResponse::Status {
            snapshot: ServiceStatusSnapshot {
                running: true,
                healthy: true,
                active_model: Some("qwen4-4bit".to_string()),
                active_profile: Some("qwen4-daily".to_string()),
                engine: EngineKind::Omlx,
                gateway_bind: "127.0.0.1:8787".to_string(),
                engine_url: "http://127.0.0.1:8788".to_string(),
                uptime_secs: 120,
                active_requests: 0,
                queued_requests: 0,
                key_id: Some("sk-local-a1b2c3d4".to_string()),
                omlx_version: Some("0.8.7".to_string()),
                splash_version: None,
            },
        };
        let encoded = serde_json::to_string(&resp).expect("serialize resp");
        let decoded: ControlResponse = serde_json::from_str(&encoded).expect("deserialize resp");
        assert_eq!(decoded, resp);
    }
}
