//! Axum HTTP/1.1 API, Admin Model Manager (`/v1/admin/*`), and embedded `/playground` + `/sdk/*`
//! routes for `laya-server`.

use crate::batcher::NativeBatcher;
use crate::manager::ModelManager;
use crate::mcp::{McpOutcome, handle_mcp_value};
use crate::skill_export::build_skill_zip_bytes;
use crate::trainer::{
    TrainJobRequest, TrainingManager, build_dataset_template, build_prelabel_payload,
    parse_optional_min_conf, resolve_default_datasets_dir,
};
use crate::vision::{NativeVisionConfig, NativeVisionManager, parse_vision_adapter_name};
use axum::Router;
use axum::body::Body;
use axum::extract::{Path as AxumPath, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use bytes::Bytes;
use http_body_util::BodyExt;
use laya_core::{
    LayaError, MinConfidenceSpec, PredictOptions, QuantFormat, SafeTensorsArchive,
    export_layaq_bytes, lang::BUNDLE_REPO, write_safetensors_bytes,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
const MAX_VISION_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_TRAIN_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_DRAIN_AFTER_413: usize = 4 * 1024 * 1024;
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(10);
const VISION_PROXY_TIMEOUT: Duration = Duration::from_secs(30);
const REFUSED_KEYS: &[&str] = &["hooks", "image", "audio", "video", "diagnostics"];

#[cfg(feature = "embed-playground")]
const EMBEDDED_PLAYGROUND_HTML: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/embedded_playground.html"));
#[cfg(not(feature = "embed-playground"))]
const EMBEDDED_PLAYGROUND_HTML: &[u8] = b"Playground disabled at build time.";

#[cfg(feature = "embed-playground")]
const EMBEDDED_WASM_JS: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/embedded_laya_webgpu.js"));
#[cfg(not(feature = "embed-playground"))]
const EMBEDDED_WASM_JS: &[u8] = b"";

#[cfg(feature = "embed-playground")]
const EMBEDDED_WASM_BIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/embedded_laya_webgpu.wasm"));
#[cfg(not(feature = "embed-playground"))]
const EMBEDDED_WASM_BIN: &[u8] = b"";

#[derive(Clone)]
pub struct ServerHttpConfig {
    pub api_key: Option<String>,
    pub max_concurrent: usize,
    pub allow_model_download: bool,
    pub runtime_assets_dir: Option<PathBuf>,
    pub datasets_dir: Option<PathBuf>,
    pub vision_worker_url: Option<String>,
    pub vision_cfg: Option<NativeVisionConfig>,
}

impl Default for ServerHttpConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            max_concurrent: 128,
            allow_model_download: false,
            runtime_assets_dir: None,
            datasets_dir: None,
            vision_worker_url: None,
            vision_cfg: None,
        }
    }
}

pub struct AppState {
    pub manager: Arc<ModelManager>,
    pub batcher: Arc<NativeBatcher>,
    pub trainer: Arc<TrainingManager>,
    pub vision: Option<Arc<NativeVisionManager>>,
    pub semaphore: Arc<Semaphore>,
    pub cfg: ServerHttpConfig,
}

impl AppState {
    pub fn new(
        manager: Arc<ModelManager>,
        batcher: Arc<NativeBatcher>,
        cfg: ServerHttpConfig,
    ) -> Arc<Self> {
        let cap = cfg.max_concurrent.clamp(1, 4096);
        let ds_dir = resolve_default_datasets_dir(cfg.datasets_dir.clone());
        let vision = cfg.vision_cfg.clone().map(NativeVisionManager::new);
        let trainer = TrainingManager::new(ds_dir, Arc::clone(&manager), vision.clone());
        Arc::new(Self {
            manager,
            batcher,
            trainer,
            vision,
            semaphore: Arc::new(Semaphore::new(cap)),
            cfg,
        })
    }

    pub fn vision_enabled(&self) -> bool {
        self.vision.is_some() || self.cfg.vision_worker_url.is_some()
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/route", post(handle_route))
        .route("/v1/systemone", post(handle_systemone))
        .route("/v1/systemone/batch", post(handle_systemone_batch))
        .route("/v1/vision/health", get(handle_vision_health))
        .route("/v1/vision/systemone", post(handle_vision_systemone))
        .route("/v1/vision/step", post(handle_vision_step))
        .route("/v1/admin/models", get(handle_admin_models))
        .route("/v1/admin/models/load", post(handle_admin_load))
        .route("/v1/admin/models/unload", post(handle_admin_unload))
        .route("/v1/admin/reload", post(handle_admin_reload))
        .route("/v1/admin/template", post(handle_admin_template))
        .route(
            "/v1/admin/feedback",
            get(handle_admin_feedback_get).post(handle_admin_feedback_post),
        )
        .route("/v1/admin/prelabel", post(handle_admin_prelabel))
        .route(
            "/v1/admin/train",
            get(handle_admin_train_list).post(handle_admin_train_submit),
        )
        .route("/v1/admin/train/{job_id}", get(handle_admin_train_get))
        .route("/mcp", post(handle_mcp))
        .route("/playground", get(handle_playground))
        .route("/playground/", get(handle_playground))
        .route("/sdk/laya-webgpu.js", get(handle_sdk_js))
        .route("/sdk/laya-webgpu.wasm", get(handle_sdk_wasm))
        .route("/sdk/laya-skill.zip", get(handle_sdk_skill_zip))
        .route("/sdk/models/{name}/{*file}", get(handle_sdk_model_file))
        .route("/sdk/loras/{name}", get(handle_sdk_lora_file))
        .with_state(state)
}

// ---------------------------------------------------------------------------------------------
// Auth, Admission Control & Streaming Body Helpers
// ---------------------------------------------------------------------------------------------

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff = a.len() ^ b.len();
    for i in 0..max_len {
        let av = a.get(i).copied().unwrap_or(0);
        let bv = b.get(i).copied().unwrap_or(0);
        diff |= (av ^ bv) as usize;
    }
    diff == 0
}

fn is_authorized(headers: &HeaderMap, api_key: Option<&str>) -> bool {
    let Some(expected) = api_key.filter(|s| !s.is_empty()) else {
        return true;
    };
    let Some(raw) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    let Some(token) = raw
        .strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))
    else {
        return false;
    };
    constant_time_eq(token.trim().as_bytes(), expected.as_bytes())
}

fn unauthorized_response() -> Response {
    let mut resp = json_error(
        StatusCode::UNAUTHORIZED,
        "Missing or invalid Authorization: Bearer <LAYA_API_KEY> header.",
    );
    resp.headers_mut().insert(
        header::WWW_AUTHENTICATE,
        HeaderValue::from_static("Bearer"),
    );
    resp
}

fn busy_503_response() -> Response {
    let mut resp = json_error(StatusCode::SERVICE_UNAVAILABLE, "Server busy; retry shortly.");
    resp.headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    resp
}

fn json_error(status: StatusCode, detail: impl Into<String>) -> Response {
    let payload = json!({ "detail": detail.into() });
    json_response(status, &payload)
}

fn json_response(status: StatusCode, payload: &Value) -> Response {
    let bytes = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    let mut resp = Response::new(Body::from(bytes));
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp
}

fn attach_inference_headers(resp: &mut Response, infer_ms: f64) {
    if let Ok(hv) = HeaderValue::from_str(&format!("inference;dur={infer_ms:.3}")) {
        resp.headers_mut().insert("server-timing", hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&format!("{infer_ms:.3}")) {
        resp.headers_mut().insert("x-inference-time-ms", hv);
    }
}

fn contains_lone_utf16_surrogate(bytes: &[u8]) -> bool {
    // Scan JSON `\uD800`..`\uDFFF` escapes and verify high surrogates are paired with low surrogates.
    let mut i = 0usize;
    while i + 5 < bytes.len() {
        if bytes[i] == b'\\' && bytes[i + 1] == b'u' {
            // Check odd number of preceding backslashes
            let mut bs = 0usize;
            let mut k = i;
            while k > 0 && bytes[k - 1] == b'\\' {
                bs += 1;
                k -= 1;
            }
            if bs % 2 == 0
                && let Some(hi) = parse_hex4(&bytes[i + 2..i + 6])
            {
                if (0xDC00..=0xDFFF).contains(&hi) {
                    return true;
                }
                if (0xD800..=0xDBFF).contains(&hi) {
                    if i + 11 >= bytes.len() || bytes[i + 6] != b'\\' || bytes[i + 7] != b'u' {
                        return true;
                    }
                    let Some(lo) = parse_hex4(&bytes[i + 8..i + 12]) else {
                        return true;
                    };
                    if !(0xDC00..=0xDFFF).contains(&lo) {
                        return true;
                    }
                    i += 12;
                    continue;
                }
            }
        }
        i += 1;
    }
    false
}

fn parse_hex4(b: &[u8]) -> Option<u16> {
    if b.len() < 4 {
        return None;
    }
    let mut val = 0u16;
    for &c in &b[..4] {
        let d = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => return None,
        };
        val = (val << 4) | (d as u16);
    }
    Some(val)
}

async fn read_capped_json_body(req: Request, allow_empty: bool) -> Result<Value, Response> {
    read_capped_json_body_with_limit(req, allow_empty, MAX_BODY_BYTES).await
}

async fn read_capped_json_body_with_limit(
    req: Request,
    allow_empty: bool,
    max_body_bytes: usize,
) -> Result<Value, Response> {
    if let Some(cl) = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok())
        && cl > max_body_bytes
    {
        let mut body = req.into_body();
        let _ = tokio::time::timeout(Duration::from_millis(100), async {
            let mut drained = 0usize;
            while drained < MAX_DRAIN_AFTER_413 {
                match body.frame().await {
                    Some(Ok(frame)) => {
                        if let Some(data) = frame.data_ref() {
                            drained += data.len();
                        }
                    }
                    _ => break,
                }
            }
        })
        .await;
        return Err(json_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("Request body exceeds {max_body_bytes} bytes."),
        ));
    }

    let mut body = req.into_body();
    let mut buf = Vec::new();
    let read_res = tokio::time::timeout(BODY_READ_TIMEOUT, async {
        while let Some(frame_res) = body.frame().await {
            let frame = frame_res.map_err(|e| {
                json_error(StatusCode::BAD_REQUEST, format!("Error reading request body: {e}"))
            })?;
            if let Some(chunk) = frame.data_ref() {
                if buf.len() + chunk.len() > max_body_bytes {
                    let mut drained = chunk.len();
                    let _ = tokio::time::timeout(Duration::from_millis(100), async {
                        while drained < MAX_DRAIN_AFTER_413 {
                            match body.frame().await {
                                Some(Ok(f)) => {
                                    if let Some(d) = f.data_ref() {
                                        drained += d.len();
                                    }
                                }
                                _ => break,
                            }
                        }
                    })
                    .await;
                    return Err(json_error(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        format!("Request body exceeds {max_body_bytes} bytes."),
                    ));
                }
                buf.extend_from_slice(chunk);
            }
        }
        Ok::<(), Response>(())
    })
    .await;

    match read_res {
        Err(_) => {
            return Err(json_error(
                StatusCode::REQUEST_TIMEOUT,
                "Request body read timed out.",
            ));
        }
        Ok(Err(resp)) => return Err(resp),
        Ok(Ok(())) => {}
    }

    if buf.iter().all(u8::is_ascii_whitespace) {
        if allow_empty {
            return Ok(json!({}));
        }
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            "Request body must not be empty.",
        ));
    }

    if contains_lone_utf16_surrogate(&buf) {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            "Request JSON contains an unpaired UTF-16 surrogate.",
        ));
    }

    serde_json::from_slice::<Value>(&buf)
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, format!("Invalid JSON body: {e}")))
}

fn validate_wire_model_spec(raw: &str) -> Result<(), Response> {
    let trimmed = raw.trim();
    let base = trimmed.split_once(':').map(|(b, _)| b).unwrap_or(trimmed);
    let lower = base.to_ascii_lowercase();
    if lower == BUNDLE_REPO
        || lower == "convaiinnovations/laya-multilingual"
        || lower == "convaiinnovations/laya-typed-decisions"
    {
        return Ok(());
    }
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") || base.starts_with('.') {
        return Err(json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "Filesystem paths and arbitrary HuggingFace repositories ('{trimmed}') are not permitted over HTTP; configure checkpoints via --models-dir."
            ),
        ));
    }
    Ok(())
}

fn parse_common_predict_options(obj: &Map<String, Value>, jev_strict: bool) -> Result<PredictOptions, Response> {
    for &bad in REFUSED_KEYS {
        if obj.contains_key(bad) {
            return Err(json_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("'{bad}' is not supported over the HTTP API."),
            ));
        }
    }

    let max_len = match obj.get("max_len") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                json_error(StatusCode::UNPROCESSABLE_ENTITY, "'max_len' must be an integer in [16, 8192].")
            })?;
            if !(16..=8192).contains(&n) {
                return Err(json_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!("'max_len' must be in [16, 8192], got {n}."),
                ));
            }
            Some(n as usize)
        }
    };

    let head_max_len = match obj.get("head_max_len") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                json_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "'head_max_len' must be an integer in [16, 2048].",
                )
            })?;
            if !(16..=2048).contains(&n) {
                return Err(json_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!("'head_max_len' must be in [16, 2048], got {n}."),
                ));
            }
            Some(n as usize)
        }
    };

    let min_confidence = match obj.get("min_confidence") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            MinConfidenceSpec::from_json(v)
                .map_err(|e| json_error(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?,
        ),
    };

    let lang = match obj.get("lang") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        _ => {
            return Err(json_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "'lang' must be a string if provided.",
            ));
        }
    };

    Ok(PredictOptions {
        max_len,
        head_max_len,
        lang,
        min_confidence,
        jev_strict,
        route: None,
    })
}

fn map_laya_error(err: LayaError) -> Response {
    match err {
        LayaError::InvalidQuestion(_) | LayaError::Config(_) | LayaError::Adapter(_) => {
            json_error(StatusCode::UNPROCESSABLE_ENTITY, err.to_string())
        }
        _ => json_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

// ---------------------------------------------------------------------------------------------
// Core Laya Endpoints
// ---------------------------------------------------------------------------------------------

async fn handle_health(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !is_authorized(&headers, state.cfg.api_key.as_deref()) {
        return json_response(StatusCode::OK, &json!({ "status": "ok" }));
    }
    json_response(StatusCode::OK, &state.manager.health_payload())
}

async fn handle_route(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let Ok(_permit) = state.semaphore.clone().try_acquire_owned() else {
        return busy_503_response();
    };
    let val = match read_capped_json_body(req, false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let Some(obj) = val.as_object() else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "Body must be a JSON object.");
    };
    let Some(state_val) = obj.get("state").filter(|v| !v.is_null()) else {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "'state' is required and must not be null.",
        );
    };

    let qids: Vec<&str> = match obj.get("questions") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Object(qmap)) => qmap.keys().map(String::as_str).collect(),
        _ => {
            return json_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "'questions' must be an object if provided.",
            );
        }
    };

    let explicit_model = match obj.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            if let Err(resp) = validate_wire_model_spec(s) {
                return resp;
            }
            Some(s.as_str())
        }
        _ => {
            return json_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "'model' must be a string if provided.",
            );
        }
    };
    if is_vision_payload(obj) {
        let ad_opt = match parse_vision_adapter_name(explicit_model) {
            Ok(a) => a,
            Err(e) => return map_laya_error(e),
        };
        let mut out = Map::new();
        out.insert("model".into(), json!("vision"));
        out.insert("repo".into(), json!("thaitea/laya-vision"));
        out.insert(
            "reason".into(),
            json!(if ad_opt.is_some() {
                "explicit vision adapter"
            } else {
                "multimodal image input"
            }),
        );
        if let Some(ad) = ad_opt {
            out.insert("adapter".into(), json!(ad));
        }
        return json_response(StatusCode::OK, &Value::Object(out));
    }
    let task = obj.get("task").and_then(Value::as_str);
    let lang = obj.get("lang").and_then(Value::as_str);
    let lang_guess = obj.get("lang_guess").and_then(Value::as_str);

    let rd = state.manager.resolve_route(
        state_val,
        &qids,
        explicit_model,
        task,
        lang,
        lang_guess,
    );

    let mut out = Map::new();
    out.insert("model".into(), json!(rd.model));
    out.insert("repo".into(), json!(rd.repo));
    out.insert("reason".into(), json!(rd.reason));
    if let Some(ad) = rd.adapter {
        out.insert("adapter".into(), json!(ad));
    }
    json_response(StatusCode::OK, &Value::Object(out))
}

async fn handle_systemone(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let Ok(_permit) = state.semaphore.clone().try_acquire_owned() else {
        return busy_503_response();
    };
    let limit = if state.vision_enabled() {
        MAX_VISION_BODY_BYTES
    } else {
        MAX_BODY_BYTES
    };
    let val = match read_capped_json_body_with_limit(req, false, limit).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let Some(obj) = val.as_object() else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "Body must be a JSON object.");
    };

    if is_vision_payload(obj) {
        return dispatch_vision_systemone_http(&state, obj, &val).await;
    }

    let opts = match parse_common_predict_options(obj, state.manager.cfg.jev_strict) {
        Ok(o) => o,
        Err(resp) => return resp,
    };

    let Some(state_val) = obj.get("state").filter(|v| !v.is_null()).cloned() else {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "'state' is required and must not be null.",
        );
    };
    let Some(questions_val) = obj
        .get("questions")
        .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
        .cloned()
    else {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "'questions' must be a non-empty JSON object.",
        );
    };

    let explicit_model = match obj.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            if let Err(resp) = validate_wire_model_spec(s) {
                return resp;
            }
            Some(s.clone())
        }
        _ => {
            return json_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "'model' must be a string if provided.",
            );
        }
    };
    let task = obj.get("task").and_then(Value::as_str).map(str::to_string);
    let lang = obj.get("lang").and_then(Value::as_str).map(str::to_string);
    let lang_guess = obj
        .get("lang_guess")
        .and_then(Value::as_str)
        .map(str::to_string);

    match state
        .batcher
        .submit_single(
            state_val,
            questions_val,
            explicit_model.as_deref(),
            task.as_deref(),
            lang.as_deref(),
            lang_guess.as_deref(),
            opts,
        )
        .await
    {
        Ok((payload, infer_ms)) => {
            let mut resp = json_response(StatusCode::OK, &payload);
            attach_inference_headers(&mut resp, infer_ms);
            resp
        }
        Err(e) => map_laya_error(e),
    }
}

async fn handle_systemone_batch(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let Ok(_permit) = state.semaphore.clone().try_acquire_owned() else {
        return busy_503_response();
    };
    let limit = if state.vision_enabled() {
        MAX_VISION_BODY_BYTES
    } else {
        MAX_BODY_BYTES
    };
    let val = match read_capped_json_body_with_limit(req, false, limit).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let Some(obj) = val.as_object() else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "Body must be a JSON object.");
    };

    if is_vision_payload(obj) {
        return dispatch_vision_batch_http(&state, obj, &val).await;
    }

    let base_opts = match parse_common_predict_options(obj, state.manager.cfg.jev_strict) {
        Ok(o) => o,
        Err(resp) => return resp,
    };

    let Some(states_arr) = obj.get("states").and_then(Value::as_array) else {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "'states' is required and must be a JSON array.",
        );
    };
    if states_arr.is_empty() || states_arr.len() > 64 {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("'states' must contain 1..=64 items, got {}.", states_arr.len()),
        );
    }
    if states_arr.iter().any(Value::is_null) {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Items in 'states' must not be null.",
        );
    }

    let Some(questions_val) = obj
        .get("questions")
        .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
        .cloned()
    else {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "'questions' must be a non-empty JSON object.",
        );
    };
    let explicit_model = match obj.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            if let Err(resp) = validate_wire_model_spec(s) {
                return resp;
            }
            Some(s.clone())
        }
        _ => {
            return json_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "'model' must be a string if provided.",
            );
        }
    };
    let task = obj.get("task").and_then(Value::as_str);
    let lang = obj.get("lang").and_then(Value::as_str);
    let lang_guess = obj.get("lang_guess").and_then(Value::as_str);

    match execute_batch_inference(
        &state,
        states_arr,
        &questions_val,
        explicit_model.as_deref(),
        task,
        lang,
        lang_guess,
        &base_opts,
    )
    .await
    {
        Ok((ordered_results, infer_ms)) => {
            let mut resp = json_response(StatusCode::OK, &json!({ "results": ordered_results }));
            attach_inference_headers(&mut resp, infer_ms);
            resp
        }
        Err(e) => map_laya_error(e),
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn execute_batch_inference(
    state: &Arc<AppState>,
    states_arr: &[Value],
    questions_val: &Value,
    explicit_model: Option<&str>,
    task: Option<&str>,
    lang: Option<&str>,
    lang_guess: Option<&str>,
    base_opts: &PredictOptions,
) -> laya_core::Result<(Vec<Value>, f64)> {
    let qids: Vec<&str> = questions_val
        .as_object()
        .map(|m| m.keys().map(String::as_str).collect())
        .unwrap_or_default();

    // Group states by resolved `(model, adapter)` while preserving original indices `0..N`!
    let mut groups: HashMap<(String, Option<String>), Vec<(usize, Value, laya_core::RouteDecision)>> =
        HashMap::new();
    for (idx, st_val) in states_arr.iter().enumerate() {
        let rd = state.manager.resolve_route(
            st_val,
            &qids,
            explicit_model,
            task,
            lang,
            lang_guess,
        );
        groups
            .entry((rd.model.clone(), rd.adapter.clone()))
            .or_default()
            .push((idx, st_val.clone(), rd));
    }

    let t0 = Instant::now();
    let mut ordered_results: Vec<Value> = vec![Value::Null; states_arr.len()];

    for ((model_name, adapter_name), bucket) in groups {
        let ckpt = state.manager.acquire_routed_checkpoint(&model_name).await?;
        let adapter_arc = if let Some(ref ad) = adapter_name {
            let full = format!("{model_name}:{ad}");
            Some(state.manager.ensure_adapter_loaded(&full).await?)
        } else {
            None
        };

        let sub_states: Vec<Value> = bucket.iter().map(|(_, s, _)| s.clone()).collect();
        let q_clone = questions_val.clone();
        let mut opts_clone = base_opts.clone();
        opts_clone.route = Some(bucket[0].2.clone());
        let guard = ckpt.acquire_least_busy();

        let sub_out = tokio::task::spawn_blocking(move || {
            let r = guard.slot().runner.predict_states(
                &sub_states,
                &q_clone,
                adapter_arc.as_deref(),
                &opts_clone,
            );
            drop(guard);
            r
        })
        .await
        .map_err(|e| LayaError::Backend(format!("batch worker panicked: {e}")))??;

        for ((orig_idx, _, rd), mut item_val) in bucket.into_iter().zip(sub_out) {
            if !base_opts.jev_strict
                && let Some(root) = item_val.as_object_mut()
            {
                let mut rmap = Map::new();
                rmap.insert("model".into(), json!(rd.model));
                rmap.insert("repo".into(), json!(rd.repo));
                rmap.insert("reason".into(), json!(rd.reason));
                if let Some(ad) = rd.adapter {
                    rmap.insert("adapter".into(), json!(ad));
                }
                root.insert("routing".into(), Value::Object(rmap));
            }
            ordered_results[orig_idx] = item_val;
        }
    }

    let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((ordered_results, infer_ms))
}

// ---------------------------------------------------------------------------------------------
// Admin Model & Multi-LoRA Manager Endpoints (`/v1/admin/*`)
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize, Default)]
struct AdminLoadRequest {
    model: Option<String>,
    device: Option<String>,
    quant: Option<String>,
    path: Option<String>,
}

async fn handle_admin_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !is_authorized(&headers, state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let mut models_val = serde_json::to_value(state.manager.catalog_snapshot().await)
        .unwrap_or_else(|_| json!([]));
    if let Some(vision_entries) = fetch_vision_admin_models(&state).await
        && let Some(arr) = models_val.as_array_mut()
    {
        arr.extend(vision_entries);
    }
    let cfg = &state.manager.cfg;
    json_response(
        StatusCode::OK,
        &json!({
            "models": models_val,
            "preload": cfg.preload_spec,
            "lazy_auto_load": cfg.lazy_auto_load,
            "max_loaded": cfg.max_loaded,
            "idle_unload_secs": cfg.idle_unload_secs,
            "default_device": cfg.default_device,
            "default_quant": cfg.default_quant.as_str(),
            "vision_enabled": state.vision_enabled(),
        }),
    )
}

async fn handle_admin_load(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let val = match read_capped_json_body(req, false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let parsed: AdminLoadRequest = match serde_json::from_value(val) {
        Ok(p) => p,
        Err(e) => return json_error(StatusCode::UNPROCESSABLE_ENTITY, format!("Invalid payload: {e}")),
    };
    let Some(model) = parsed.model.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "'model' is required.");
    };
    if is_vision_model_name(model) {
        let path_buf = parsed.path.as_deref().map(PathBuf::from);
        if let Some(ref pb) = path_buf
            && pb.to_string_lossy().contains("..")
        {
            return json_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Relative '..' segments are not allowed in admin 'path'.",
            );
        }
        return dispatch_vision_admin_load_http(
            &state,
            model,
            parsed.device.as_deref(),
            parsed.quant.as_deref(),
            path_buf.as_deref(),
            false,
        )
        .await;
    }
    let quant_opt = match parsed.quant.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        None => None,
        Some(q) => match q.parse::<QuantFormat>() {
            Ok(qf) => Some(qf),
            Err(e) => return json_error(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
    };
    let path_buf = parsed.path.as_deref().map(PathBuf::from);
    if let Some(ref pb) = path_buf
        && pb.to_string_lossy().contains("..")
    {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Relative '..' segments are not allowed in admin 'path'.",
        );
    }

    match state
        .manager
        .load_or_reload_model(
            model,
            parsed.device.as_deref().filter(|s| !s.trim().is_empty()),
            quant_opt,
            path_buf.as_deref(),
            false,
        )
        .await
    {
        Ok(_) => {
            let models = state.manager.catalog_snapshot().await;
            json_response(
                StatusCode::OK,
                &json!({
                    "status": "loaded",
                    "model": model,
                    "models": models,
                }),
            )
        }
        Err(e) => json_error(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn handle_admin_unload(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let val = match read_capped_json_body(req, false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let Some(model) = val
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "'model' is required.");
    };
    if is_vision_model_name(model) {
        return dispatch_vision_admin_unload_http(&state, model).await;
    }
    let removed = state.manager.unload_model(model).await;
    let models = state.manager.catalog_snapshot().await;
    json_response(
        StatusCode::OK,
        &json!({
            "status": if removed { "unloaded" } else { "not_loaded" },
            "model": model,
            "models": models,
        }),
    )
}

async fn handle_admin_reload(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let val = match read_capped_json_body(req, true).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let parsed: AdminLoadRequest = match serde_json::from_value(val) {
        Ok(p) => p,
        Err(e) => return json_error(StatusCode::UNPROCESSABLE_ENTITY, format!("Invalid payload: {e}")),
    };

    if let Some(model) = parsed.model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let path_buf = parsed.path.as_deref().map(PathBuf::from);
        if let Some(ref pb) = path_buf
            && pb.to_string_lossy().contains("..")
        {
            return json_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Relative '..' segments are not allowed in admin 'path'.",
            );
        }
        if is_vision_model_name(model) {
            return dispatch_vision_admin_load_http(
                &state,
                model,
                parsed.device.as_deref(),
                parsed.quant.as_deref(),
                path_buf.as_deref(),
                true,
            )
            .await;
        }
        let quant_opt = match parsed.quant.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            None => None,
            Some(q) => match q.parse::<QuantFormat>() {
                Ok(qf) => Some(qf),
                Err(e) => return json_error(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
            },
        };
        match state
            .manager
            .load_or_reload_model(
                model,
                parsed.device.as_deref().filter(|s| !s.trim().is_empty()),
                quant_opt,
                path_buf.as_deref(),
                true,
            )
            .await
        {
            Ok(_) => {
                let models = state.manager.catalog_snapshot().await;
                json_response(
                    StatusCode::OK,
                    &json!({
                        "status": "reloaded",
                        "reloaded": [model],
                        "models": models,
                    }),
                )
            }
            Err(e) => json_error(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        }
    } else {
        match state.manager.reload_all_active().await {
            Ok(mut reloaded) => {
                if let Some(ref vm) = state.vision {
                    match vm.reload_all_adapters().await {
                        Ok(vis_reloaded) => reloaded.extend(vis_reloaded),
                        Err(e) => return json_error(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
                    }
                }
                let mut models_val = serde_json::to_value(state.manager.catalog_snapshot().await)
                    .unwrap_or_else(|_| json!([]));
                if let Some(vision_entries) = fetch_vision_admin_models(&state).await
                    && let Some(arr) = models_val.as_array_mut()
                {
                    arr.extend(vision_entries);
                }
                json_response(
                    StatusCode::OK,
                    &json!({
                        "status": "reloaded",
                        "reloaded": reloaded,
                        "models": models_val,
                    }),
                )
            }
            Err(e) => json_error(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Embedded Playground & Browser WebGPU SDK Endpoints
// ---------------------------------------------------------------------------------------------

fn read_runtime_asset(state: &AppState, rel: &str) -> Option<Vec<u8>> {
    if let Some(ref dir) = state.cfg.runtime_assets_dir {
        let p = dir.join(rel);
        if p.is_file()
            && let Ok(bytes) = std::fs::read(p)
        {
            return Some(bytes);
        }
    }
    None
}

async fn handle_playground(State(state): State<Arc<AppState>>) -> Response {
    let bytes = read_runtime_asset(&state, "playground.html")
        .map(Bytes::from)
        .unwrap_or_else(|| Bytes::from_static(EMBEDDED_PLAYGROUND_HTML));
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        bytes,
    )
        .into_response()
}

async fn handle_sdk_js(State(state): State<Arc<AppState>>) -> Response {
    let bytes = read_runtime_asset(&state, "sdk/laya-webgpu.js")
        .map(Bytes::from)
        .unwrap_or_else(|| Bytes::from_static(EMBEDDED_WASM_JS));
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/javascript; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        bytes,
    )
        .into_response()
}

async fn handle_sdk_wasm(State(state): State<Arc<AppState>>) -> Response {
    let bytes = read_runtime_asset(&state, "sdk/laya-webgpu.wasm")
        .map(Bytes::from)
        .unwrap_or_else(|| Bytes::from_static(EMBEDDED_WASM_BIN));
    if bytes.is_empty() {
        return json_error(
            StatusCode::NOT_FOUND,
            "laya-webgpu.wasm was not embedded at build time; build crates/laya-wasm into crates/laya-server/assets/sdk/ first.",
        );
    }
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/wasm"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        bytes,
    )
        .into_response()
}

fn is_safe_segment(s: &str) -> bool {
    !s.is_empty() && !s.contains("..") && !s.contains('\\') && !s.starts_with('/')
}

async fn handle_sdk_model_file(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath((name, file)): AxumPath<(String, String)>,
) -> Response {
    if !state.cfg.allow_model_download {
        return json_error(
            StatusCode::FORBIDDEN,
            "Browser model download is disabled; start laya-server serve with --allow-model-download.",
        );
    }
    if !is_authorized(&headers, state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let clean_file = file.trim_start_matches('/');
    if !is_safe_segment(&name) || !is_safe_segment(clean_file) {
        return json_error(StatusCode::BAD_REQUEST, "Invalid model or file path.");
    }

    let Some(ckpt_dir) = state.manager.checkpoint_path(&name).await else {
        return json_error(
            StatusCode::NOT_FOUND,
            format!("Checkpoint '{name}' not found."),
        );
    };

    // On-the-fly `.layaq` quantized stream fallback if `model.q8_0.layaq` / `model.q4_0.layaq` is
    // requested by `/playground` before `laya-server export` has been run on disk!
    if matches!(clean_file, "model.q8_0.layaq" | "model.q4_0.layaq") {
        let disk_path = ckpt_dir.join(clean_file);
        if disk_path.is_file() {
            return serve_disk_file(&disk_path, "application/octet-stream").await;
        }
        let st_path = ckpt_dir.join("model.safetensors");
        if st_path.is_file() {
            let qf = if clean_file.contains("q4_0") {
                QuantFormat::Q4_0
            } else {
                QuantFormat::Q8_0
            };
            let res = tokio::task::spawn_blocking(move || -> laya_core::Result<Vec<u8>> {
                let arch = SafeTensorsArchive::open_mmap(&st_path)?;
                export_layaq_bytes(&arch, qf)
            })
            .await;
            return match res {
                Ok(Ok(bytes)) => (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "application/octet-stream")],
                    Bytes::from(bytes),
                )
                    .into_response(),
                Ok(Err(e)) => json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
                Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
            };
        }
    }

    let (candidates, content_type): (Vec<PathBuf>, &'static str) = match clean_file {
        "model.safetensors" => (vec![ckpt_dir.join("model.safetensors")], "application/octet-stream"),
        "rl_agent_config.json" => (vec![ckpt_dir.join("rl_agent_config.json")], "application/json"),
        "config.json" | "encoder/config.json" => (
            vec![ckpt_dir.join("encoder/config.json"), ckpt_dir.join("config.json")],
            "application/json",
        ),
        "tokenizer.json" | "tokenizer/tokenizer.json" => (
            vec![
                ckpt_dir.join("tokenizer/tokenizer.json"),
                ckpt_dir.join("tokenizer.json"),
            ],
            "application/json",
        ),
        "tokenizer_config.json" | "tokenizer/tokenizer_config.json" => (
            vec![
                ckpt_dir.join("tokenizer/tokenizer_config.json"),
                ckpt_dir.join("tokenizer_config.json"),
            ],
            "application/json",
        ),
        _ => {
            return json_error(
                StatusCode::NOT_FOUND,
                format!("Unsupported checkpoint asset '{clean_file}'."),
            );
        }
    };

    for p in candidates {
        if p.is_file() {
            return serve_disk_file(&p, content_type).await;
        }
    }
    json_error(
        StatusCode::NOT_FOUND,
        format!("File '{clean_file}' not found in checkpoint '{name}'."),
    )
}

async fn handle_sdk_lora_file(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    if !state.cfg.allow_model_download {
        return json_error(
            StatusCode::FORBIDDEN,
            "Browser LoRA download is disabled; start laya-server serve with --allow-model-download.",
        );
    }
    if !is_authorized(&headers, state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    if !is_safe_segment(&name) || name.contains('/') {
        return json_error(StatusCode::BAD_REQUEST, "Invalid LoRA name.");
    }
    let Some(p) = state.manager.lora_path(&name).await else {
        return json_error(StatusCode::NOT_FOUND, format!("LoRA '{name}' not found."));
    };
    let file_path = if p.is_dir() {
        let a = p.join("adapter_model.safetensors");
        if a.is_file() {
            a
        } else {
            p.join("lora.safetensors")
        }
    } else {
        p
    };
    if file_path.extension().and_then(|s| s.to_str()) == Some("json") && file_path.is_file() {
        // Standalone `<name>.adapter_config.json` calibration-only adapter -> synthesize valid SafeTensors
        return match tokio::fs::read_to_string(&file_path).await {
            Ok(cfg_txt) => {
                let mut meta = HashMap::new();
                meta.insert("calibration_only".to_string(), "true".to_string());
                meta.insert("adapter_config".to_string(), cfg_txt);
                match write_safetensors_bytes(&[], Some(&meta)) {
                    Ok(st_bytes) => (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "application/octet-stream")],
                        Bytes::from(st_bytes),
                    )
                        .into_response(),
                    Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
                }
            }
            Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        };
    }
    if !file_path.is_file() {
        return json_error(
            StatusCode::NOT_FOUND,
            format!("LoRA weights file missing for '{name}'."),
        );
    }
    serve_disk_file(&file_path, "application/octet-stream").await
}

// ---------------------------------------------------------------------------------------------
// Phase 3 Endpoints: Dataset Template, Feedback, Pre-Label, Training Jobs, MCP, & Skill Export
// ---------------------------------------------------------------------------------------------

fn parse_query_params(query: Option<&str>) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Some(q) = query else {
        return map;
    };
    for pair in q.split('&').filter(|s| !s.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(percent_decode(k), percent_decode(v));
    }
    map
}

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

async fn handle_admin_template(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let query = parse_query_params(req.uri().query());
    let accept_raw = req
        .headers()
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|a| a.contains("text/csv") || a.contains("application/x-ndjson"));
    let val = match read_capped_json_body(req, false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let Some(obj) = val.as_object() else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "Body must be a JSON object.");
    };
    let Some(questions_val) = obj.get("questions") else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "'questions' is required.");
    };
    let fmt = obj
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or("csv")
        .trim()
        .to_ascii_lowercase();
    let raw_mode = obj.get("raw").and_then(Value::as_bool).unwrap_or(false)
        || query.get("raw").is_some_and(|v| v == "1" || v == "true")
        || accept_raw;

    match build_dataset_template(questions_val, &fmt) {
        Ok((filename, content, columns)) => {
            if raw_mode {
                let ctype = if fmt == "jsonl" {
                    "application/x-ndjson; charset=utf-8"
                } else {
                    "text/csv; charset=utf-8"
                };
                let disp = format!("attachment; filename=\"{filename}\"");
                let mut resp = Response::new(Body::from(content.into_bytes()));
                *resp.status_mut() = StatusCode::OK;
                resp.headers_mut()
                    .insert(header::CONTENT_TYPE, HeaderValue::from_static(ctype));
                if let Ok(hv) = HeaderValue::from_str(&disp) {
                    resp.headers_mut().insert(header::CONTENT_DISPOSITION, hv);
                }
                resp
            } else {
                json_response(
                    StatusCode::OK,
                    &json!({
                        "format": if fmt == "jsonl" { "jsonl" } else { "csv" },
                        "filename": filename,
                        "bom": fmt != "jsonl",
                        "columns": columns,
                        "rows": 2,
                        "content": content,
                    }),
                )
            }
        }
        Err(e) => map_laya_error(e),
    }
}

async fn handle_admin_feedback_post(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let val = match read_capped_json_body(req, false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let Some(obj) = val.as_object() else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "Body must be a JSON object.");
    };
    let Some(state_val) = obj.get("state").cloned() else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "'state' is required.");
    };
    let Some(questions_val) = obj.get("questions").cloned() else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "'questions' is required.");
    };
    let Some(labels_val) = obj
        .get("labels")
        .or_else(|| obj.get("expected"))
        .cloned()
    else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "'labels' is required.");
    };
    let dataset = obj.get("dataset").and_then(Value::as_str);

    match state
        .trainer
        .append_feedback(state_val, questions_val, labels_val, dataset)
        .await
    {
        Ok(summary) => json_response(StatusCode::OK, &summary),
        Err(fail) => json_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            &serde_json::to_value(fail).unwrap_or_else(|_| json!({"detail": "Validation failed"})),
        ),
    }
}

async fn handle_admin_feedback_get(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let query = parse_query_params(req.uri().query());
    let dataset = query.get("dataset").map(String::as_str);
    let limit = query
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(20);
    match state.trainer.read_feedback_summary(dataset, limit).await {
        Ok(summary) => json_response(StatusCode::OK, &summary),
        Err(e) => map_laya_error(e),
    }
}

async fn handle_admin_prelabel(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let Ok(_permit) = state.semaphore.clone().try_acquire_owned() else {
        return busy_503_response();
    };
    let val = match read_capped_json_body(req, false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let Some(obj) = val.as_object() else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "Body must be a JSON object.");
    };
    let Some(states_arr) = obj.get("states").and_then(Value::as_array) else {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "'states' is required and must be a JSON array.",
        );
    };
    if states_arr.is_empty() || states_arr.len() > 64 {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("'states' must contain 1..=64 items, got {}.", states_arr.len()),
        );
    }
    if states_arr.iter().any(Value::is_null) {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Items in 'states' must not be null.",
        );
    }
    let Some(questions_val) = obj
        .get("questions")
        .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
        .cloned()
    else {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "'questions' must be a non-empty JSON object.",
        );
    };
    let explicit_model = match obj.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.trim().is_empty() => {
            if let Err(resp) = validate_wire_model_spec(s) {
                return resp;
            }
            Some(s.clone())
        }
        Some(Value::String(_)) => None,
        Some(_) => {
            return json_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "'model' must be a string if provided.",
            );
        }
    };
    let (min_conf_scalar, min_conf_spec) =
        match parse_optional_min_conf(obj.get("min_confidence"), 0.85) {
            Ok(pair) => pair,
            Err(e) => return map_laya_error(e),
        };

    let lang = obj.get("lang").and_then(Value::as_str).map(str::to_string);
    let base_opts = PredictOptions {
        max_len: None,
        head_max_len: None,
        lang: lang.clone(),
        min_confidence: Some(min_conf_spec),
        jev_strict: false,
        route: None,
    };

    let (batch_results, infer_ms) = match execute_batch_inference(
        &state,
        states_arr,
        &questions_val,
        explicit_model.as_deref(),
        obj.get("task").and_then(Value::as_str),
        lang.as_deref(),
        obj.get("lang_guess").and_then(Value::as_str),
        &base_opts,
    )
    .await
    {
        Ok(pair) => pair,
        Err(e) => return map_laya_error(e),
    };

    match build_prelabel_payload(states_arr, &batch_results, &questions_val, min_conf_scalar) {
        Ok(payload) => {
            let mut resp = json_response(StatusCode::OK, &payload);
            attach_inference_headers(&mut resp, infer_ms);
            resp
        }
        Err(e) => map_laya_error(e),
    }
}

async fn handle_admin_train_submit(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let val = match read_capped_json_body_with_limit(req, false, MAX_TRAIN_BODY_BYTES).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let parsed: TrainJobRequest = match serde_json::from_value(val) {
        Ok(p) => p,
        Err(e) => {
            return json_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("Invalid training request payload: {e}"),
            );
        }
    };
    match state.trainer.submit_job(parsed).await {
        Ok(record) => {
            let payload = serde_json::to_value(record).unwrap_or_else(|_| json!({}));
            json_response(StatusCode::OK, &payload)
        }
        Err(fail) => json_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            &serde_json::to_value(fail).unwrap_or_else(|_| json!({"detail": "Validation failed"})),
        ),
    }
}

async fn handle_admin_train_list(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !is_authorized(&headers, state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let jobs = state.trainer.list_jobs().await;
    json_response(StatusCode::OK, &json!({ "jobs": jobs }))
}

async fn handle_admin_train_get(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    if !is_authorized(&headers, state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    match state.trainer.get_job(&job_id).await {
        Some(job) => {
            let payload = serde_json::to_value(job).unwrap_or_else(|_| json!({}));
            json_response(StatusCode::OK, &payload)
        }
        None => json_error(
            StatusCode::NOT_FOUND,
            format!("Training job '{job_id}' not found."),
        ),
    }
}

async fn handle_mcp(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let val = match read_capped_json_body_with_limit(req, false, MAX_TRAIN_BODY_BYTES).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match handle_mcp_value(&state, val).await {
        McpOutcome::NotificationAck => {
            let mut resp = Response::new(Body::empty());
            *resp.status_mut() = StatusCode::ACCEPTED;
            resp
        }
        McpOutcome::Response(rpc_val) => json_response(StatusCode::OK, &rpc_val),
    }
}

async fn handle_sdk_skill_zip(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let query = parse_query_params(req.uri().query());
    let inferred_url = query
        .get("base_url")
        .cloned()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            req.headers()
                .get(header::HOST)
                .and_then(|v| v.to_str().ok())
                .map(|h| format!("http://{h}"))
        })
        .unwrap_or_else(|| "http://127.0.0.1:7885".into());
    let schema_param = query.get("schema").cloned();
    let catalog = state.manager.catalog_snapshot().await;
    let zip_bytes = build_skill_zip_bytes(
        &inferred_url,
        &catalog,
        state.manager.cfg.models_dir.as_deref(),
        schema_param.as_deref(),
    );

    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/zip"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"laya-skill.zip\"",
            ),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        Bytes::from(zip_bytes),
    )
        .into_response()
}

async fn serve_disk_file(path: &Path, content_type: &'static str) -> Response {
    match tokio::fs::read(path).await {
        Ok(bytes) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, content_type)],
            Bytes::from(bytes),
        )
            .into_response(),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to read '{}': {e}", path.display()),
        ),
    }
}

// ---------------------------------------------------------------------------------------------
// Local Vision Sidecar Proxy (Phase A: image URL / base64 + optional text)
// ---------------------------------------------------------------------------------------------

pub(crate) fn is_vision_model_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower == "vision"
        || lower == "laya-vision"
        || lower.starts_with("vision:")
        || lower.starts_with("laya-vision-")
}

fn value_has_image(v: &Value) -> bool {
    match v {
        Value::Object(m) => {
            m.get("image").is_some_and(|x| !x.is_null())
                || m.get("images")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| !arr.is_empty())
        }
        _ => false,
    }
}

pub(crate) fn is_vision_payload(obj: &Map<String, Value>) -> bool {
    if obj.get("image").is_some_and(|x| !x.is_null())
        || obj
            .get("images")
            .and_then(Value::as_array)
            .is_some_and(|arr| !arr.is_empty())
    {
        return true;
    }
    if let Some(m) = obj.get("model").and_then(Value::as_str)
        && is_vision_model_name(m)
    {
        return true;
    }
    if obj.get("state").is_some_and(value_has_image) {
        return true;
    }
    if obj
        .get("states")
        .and_then(Value::as_array)
        .is_some_and(|arr| arr.iter().any(value_has_image))
    {
        return true;
    }
    false
}

pub(crate) async fn proxy_vision_json(
    base_url: &str,
    method: &str,
    path: &str,
    body: Option<&Value>,
    timeout: Duration,
) -> std::result::Result<(u16, Value), String> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let rest = base_url
        .strip_prefix("http://")
        .ok_or_else(|| format!("Vision worker URL must start with http://, got '{base_url}'"))?;
    let host_port = rest.split('/').next().unwrap_or(rest);
    let body_bytes = match body {
        Some(v) => serde_json::to_vec(v).map_err(|e| format!("encode json: {e}"))?,
        None => Vec::new(),
    };

    let io_fut = async {
        let mut stream = tokio::net::TcpStream::connect(host_port)
            .await
            .map_err(|e| format!("connect vision worker {host_port}: {e}"))?;
        let _ = stream.set_nodelay(true);

        let mut req_head = format!(
            "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nAccept: application/json\r\nConnection: close\r\n"
        );
        if !body_bytes.is_empty() || method == "POST" {
            req_head.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                body_bytes.len()
            ));
        }
        req_head.push_str("\r\n");

        stream
            .write_all(req_head.as_bytes())
            .await
            .map_err(|e| format!("write headers: {e}"))?;
        if !body_bytes.is_empty() {
            stream
                .write_all(&body_bytes)
                .await
                .map_err(|e| format!("write body: {e}"))?;
        }
        stream.flush().await.ok();

        let mut raw_resp = Vec::new();
        stream
            .read_to_end(&mut raw_resp)
            .await
            .map_err(|e| format!("read response: {e}"))?;

        let Some(hdr_end) = raw_resp.windows(4).position(|w| w == b"\r\n\r\n") else {
            return Err("Malformed HTTP response from vision worker.".into());
        };
        let head_str = String::from_utf8_lossy(&raw_resp[..hdr_end]);
        let mut lines = head_str.lines();
        let status_line = lines.next().ok_or("Empty HTTP status line.")?;
        let status_code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| format!("Invalid HTTP status line '{status_line}'"))?;

        let mut is_chunked = false;
        let mut content_len: Option<usize> = None;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let vl = v.trim().to_ascii_lowercase();
                if kl == "transfer-encoding" && vl.contains("chunked") {
                    is_chunked = true;
                } else if kl == "content-length"
                    && let Ok(n) = vl.parse::<usize>()
                {
                    content_len = Some(n);
                }
            }
        }

        let body_slice = &raw_resp[hdr_end + 4..];
        let payload_bytes = if is_chunked {
            decode_http1_chunked(body_slice)?
        } else if let Some(cl) = content_len {
            body_slice[..cl.min(body_slice.len())].to_vec()
        } else {
            body_slice.to_vec()
        };

        let val: Value = serde_json::from_slice(&payload_bytes).unwrap_or_else(|_| {
            json!({ "detail": String::from_utf8_lossy(&payload_bytes).trim().to_string() })
        });
        Ok((status_code, val))
    };

    tokio::time::timeout(timeout, io_fut)
        .await
        .map_err(|_| format!("Vision worker timed out after {}s", timeout.as_secs()))?
}

fn decode_http1_chunked(mut buf: &[u8]) -> std::result::Result<Vec<u8>, String> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        let Some(crlf) = buf.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_hex = String::from_utf8_lossy(&buf[..crlf]);
        let clean_hex = size_hex.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(clean_hex, 16)
            .map_err(|_| format!("Invalid chunk length '{clean_hex}'"))?;
        buf = &buf[crlf + 2..];
        if chunk_len == 0 {
            break;
        }
        if buf.len() < chunk_len {
            return Err("Truncated chunked body from vision worker.".into());
        }
        out.extend_from_slice(&buf[..chunk_len]);
        buf = &buf[chunk_len..];
        if buf.starts_with(b"\r\n") {
            buf = &buf[2..];
        }
    }
    Ok(out)
}

pub(crate) async fn fetch_vision_admin_models(state: &Arc<AppState>) -> Option<Vec<Value>> {
    if let Some(ref vm) = state.vision {
        return Some(vm.admin_model_entries().await);
    }
    let base = state.cfg.vision_worker_url.as_deref()?;
    match proxy_vision_json(base, "GET", "/v1/admin/models", None, Duration::from_millis(1500)).await {
        Ok((200, val)) => val.get("models").and_then(Value::as_array).cloned(),
        _ => None,
    }
}

pub(crate) async fn execute_vision_systemone(
    state: &Arc<AppState>,
    obj: &Map<String, Value>,
) -> std::result::Result<(Value, f64), (StatusCode, String)> {
    if let Some(ref vm) = state.vision {
        return vm.predict_systemone(obj).await.map_err(|e| {
            let status = match e {
                LayaError::InvalidQuestion(_)
                | LayaError::Config(_)
                | LayaError::Unsupported(_)
                | LayaError::Adapter(_) => StatusCode::UNPROCESSABLE_ENTITY,
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            };
            (status, e.to_string())
        });
    }
    let Some(base) = state.cfg.vision_worker_url.as_deref() else {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "Image inputs require --vision-model (LAYA_VISION_MODEL) or --vision-worker-url (LAYA_VISION_WORKER_URL).".into(),
        ));
    };
    let payload = Value::Object(obj.clone());
    let t0 = Instant::now();
    let (code, val) = proxy_vision_json(base, "POST", "/v1/systemone", Some(&payload), VISION_PROXY_TIMEOUT)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Vision worker error: {e}")))?;
    if (200..300).contains(&code) {
        let ms = val
            .get("infer_ms")
            .and_then(Value::as_f64)
            .unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);
        Ok((val, ms))
    } else {
        let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
        let msg = val
            .get("detail")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("Vision worker HTTP {code}: {val}"));
        Err((status, msg))
    }
}

pub(crate) async fn execute_vision_batch(
    state: &Arc<AppState>,
    obj: &Map<String, Value>,
) -> std::result::Result<(Value, f64), (StatusCode, String)> {
    if let Some(ref vm) = state.vision {
        return vm.predict_systemone_batch(obj).await.map_err(|e| {
            let status = match e {
                LayaError::InvalidQuestion(_)
                | LayaError::Config(_)
                | LayaError::Unsupported(_)
                | LayaError::Adapter(_) => StatusCode::UNPROCESSABLE_ENTITY,
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            };
            (status, e.to_string())
        });
    }
    let Some(base) = state.cfg.vision_worker_url.as_deref() else {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "Image inputs require --vision-model (LAYA_VISION_MODEL) or --vision-worker-url (LAYA_VISION_WORKER_URL).".into(),
        ));
    };
    let payload = Value::Object(obj.clone());
    let t0 = Instant::now();
    let (code, val) = proxy_vision_json(base, "POST", "/v1/systemone/batch", Some(&payload), VISION_PROXY_TIMEOUT)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Vision worker error: {e}")))?;
    if (200..300).contains(&code) {
        let ms = val
            .get("infer_ms")
            .and_then(Value::as_f64)
            .unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);
        Ok((val, ms))
    } else {
        let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
        let msg = val
            .get("detail")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("Vision worker HTTP {code}: {val}"));
        Err((status, msg))
    }
}

pub(crate) async fn execute_vision_admin_load(
    state: &Arc<AppState>,
    model_spec: &str,
    device: Option<&str>,
    quant: Option<&str>,
    explicit_path: Option<&Path>,
    force_reload: bool,
) -> std::result::Result<Value, (StatusCode, String)> {
    if let Some(ref vm) = state.vision {
        let adapter_opt = parse_vision_adapter_name(Some(model_spec))
            .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
        if let Some(ad_name) = adapter_opt {
            let ad = vm
                .ensure_adapter_loaded(&ad_name, explicit_path, force_reload)
                .await
                .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
            let entries = vm.admin_model_entries().await;
            return Ok(json!({
                "status": if force_reload { "reloaded" } else { "loaded" },
                "model": format!("vision:{ad_name}"),
                "adapter": ad_name,
                "version": ad.version,
                "calibration_only": ad.is_calibration_only(),
                "rank": ad.rank,
                "entries": entries,
            }));
        }
        vm.ensure_loaded(device, quant)
            .await
            .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
        if force_reload {
            let _ = vm.reload_all_adapters().await;
        }
        let entry = vm.admin_model_entry().await;
        return Ok(json!({
            "status": if force_reload { "reloaded" } else { "loaded" },
            "model": "vision",
            "entry": entry,
        }));
    }
    let Some(base) = state.cfg.vision_worker_url.as_deref() else {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "Vision is not configured (--vision-model or --vision-worker-url).".into(),
        ));
    };
    let (code, val) = proxy_vision_json(base, "POST", "/v1/admin/models/load", Some(&json!({})), VISION_PROXY_TIMEOUT)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Vision worker error: {e}")))?;
    if (200..300).contains(&code) {
        Ok(val)
    } else {
        Err((
            StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY),
            format!("Vision load HTTP {code}: {val}"),
        ))
    }
}

pub(crate) async fn execute_vision_admin_unload(
    state: &Arc<AppState>,
    model_spec: &str,
) -> std::result::Result<Value, (StatusCode, String)> {
    if let Some(ref vm) = state.vision {
        let adapter_opt = parse_vision_adapter_name(Some(model_spec))
            .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
        if let Some(ad_name) = adapter_opt {
            let removed = vm.unload_adapter(&ad_name).await;
            return Ok(json!({
                "status": if removed { "unloaded" } else { "not_loaded" },
                "model": format!("vision:{ad_name}"),
            }));
        }
        let removed = vm.unload().await;
        return Ok(json!({
            "status": if removed { "unloaded" } else { "not_loaded" },
            "model": "vision",
        }));
    }
    let Some(base) = state.cfg.vision_worker_url.as_deref() else {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "Vision is not configured (--vision-model or --vision-worker-url).".into(),
        ));
    };
    let (code, val) = proxy_vision_json(base, "POST", "/v1/admin/models/unload", Some(&json!({})), Duration::from_secs(15))
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Vision worker error: {e}")))?;
    if (200..300).contains(&code) {
        Ok(val)
    } else {
        Err((
            StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY),
            format!("Vision unload HTTP {code}: {val}"),
        ))
    }
}

async fn dispatch_vision_systemone_http(
    state: &Arc<AppState>,
    obj: &Map<String, Value>,
    raw_val: &Value,
) -> Response {
    if state.vision.is_some() {
        return match execute_vision_systemone(state, obj).await {
            Ok((payload, infer_ms)) => {
                let mut resp = json_response(StatusCode::OK, &payload);
                attach_inference_headers(&mut resp, infer_ms);
                resp
            }
            Err((status, msg)) => json_error(status, msg),
        };
    }
    forward_vision_http(state, "POST", "/v1/systemone", Some(raw_val)).await
}

async fn dispatch_vision_batch_http(
    state: &Arc<AppState>,
    obj: &Map<String, Value>,
    raw_val: &Value,
) -> Response {
    if state.vision.is_some() {
        return match execute_vision_batch(state, obj).await {
            Ok((payload, infer_ms)) => {
                let mut resp = json_response(StatusCode::OK, &payload);
                attach_inference_headers(&mut resp, infer_ms);
                resp
            }
            Err((status, msg)) => json_error(status, msg),
        };
    }
    forward_vision_http(state, "POST", "/v1/systemone/batch", Some(raw_val)).await
}

async fn dispatch_vision_admin_load_http(
    state: &Arc<AppState>,
    model_spec: &str,
    device: Option<&str>,
    quant: Option<&str>,
    explicit_path: Option<&Path>,
    force_reload: bool,
) -> Response {
    match execute_vision_admin_load(state, model_spec, device, quant, explicit_path, force_reload)
        .await
    {
        Ok(val) => json_response(StatusCode::OK, &val),
        Err((status, msg)) => json_error(status, msg),
    }
}

async fn dispatch_vision_admin_unload_http(state: &Arc<AppState>, model_spec: &str) -> Response {
    match execute_vision_admin_unload(state, model_spec).await {
        Ok(val) => json_response(StatusCode::OK, &val),
        Err((status, msg)) => json_error(status, msg),
    }
}

async fn forward_vision_http(
    state: &Arc<AppState>,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> Response {
    let Some(base) = state.cfg.vision_worker_url.as_deref() else {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Image inputs require --vision-model (LAYA_VISION_MODEL) or --vision-worker-url (LAYA_VISION_WORKER_URL).",
        );
    };
    let t0 = Instant::now();
    match proxy_vision_json(base, method, path, body, VISION_PROXY_TIMEOUT).await {
        Ok((code, val)) => {
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
            let mut resp = json_response(status, &val);
            if status.is_success() {
                let ms = val
                    .get("infer_ms")
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);
                attach_inference_headers(&mut resp, ms);
            }
            resp
        }
        Err(e) => json_error(StatusCode::BAD_GATEWAY, format!("Vision worker error: {e}")),
    }
}

async fn handle_vision_health(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !is_authorized(&headers, state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    if let Some(ref vm) = state.vision {
        return json_response(StatusCode::OK, &vm.health_json().await);
    }
    if state.cfg.vision_worker_url.is_none() {
        return json_response(
            StatusCode::OK,
            &json!({ "status": "disabled", "loaded": [] }),
        );
    }
    forward_vision_http(&state, "GET", "/health", None).await
}

async fn handle_vision_systemone(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let Ok(_permit) = state.semaphore.clone().try_acquire_owned() else {
        return busy_503_response();
    };
    let val = match read_capped_json_body_with_limit(req, false, MAX_VISION_BODY_BYTES).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let Some(obj) = val.as_object() else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "Body must be a JSON object.");
    };
    dispatch_vision_systemone_http(&state, obj, &val).await
}

async fn handle_vision_step(State(state): State<Arc<AppState>>, req: Request) -> Response {
    if !is_authorized(req.headers(), state.cfg.api_key.as_deref()) {
        return unauthorized_response();
    }
    let Ok(_permit) = state.semaphore.clone().try_acquire_owned() else {
        return busy_503_response();
    };
    let val = match read_capped_json_body_with_limit(req, false, MAX_VISION_BODY_BYTES).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let Some(obj) = val.as_object() else {
        return json_error(StatusCode::UNPROCESSABLE_ENTITY, "Body must be a JSON object.");
    };
    if let Some(ref vm) = state.vision {
        return match vm.predict_step(obj).await {
            Ok((payload, infer_ms)) => {
                let mut resp = json_response(StatusCode::OK, &payload);
                attach_inference_headers(&mut resp, infer_ms);
                resp
            }
            Err(e) => map_laya_error(e),
        };
    }
    forward_vision_http(&state, "POST", "/v1/vision/step", Some(&val)).await
}
