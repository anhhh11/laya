#![forbid(unsafe_code)]
//! Multi-GPU Rust HTTP/1.1 gateway and per-model adaptive micro-batcher for Laya (`laya-serve`).

pub mod batcher;
pub mod language_hint;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::serve::ListenerExt;
use batcher::{AdaptiveBatcher, UpstreamResponse, WorkerPool};
use bytes::Bytes;
use http_body_util::BodyExt;
use serde_json::{Map, Value, json};
use std::env;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
pub const DEFAULT_HOST: &str = "0.0.0.0";
pub const DEFAULT_PORT: u16 = 7885;
pub const DEFAULT_WORKERS: &str = "http://127.0.0.1:7886,http://127.0.0.1:7887";
pub const DEFAULT_MICROBATCH_MS: f64 = 1.5;
pub const DEFAULT_MAX_BATCH: usize = 16;
pub const DEFAULT_MAX_CONCURRENT: usize = 128;
pub const DEFAULT_BODY_READ_TIMEOUT_SECS: f64 = 10.0;
pub const DEFAULT_MAX_TOKEN_BUDGET: i64 = 8192;

#[derive(Debug, Clone)]
pub struct GatewayConfig {
    pub host: String,
    pub port: u16,
    pub workers: Vec<String>,
    pub microbatch_ms: f64,
    pub max_batch: usize,
    pub max_concurrent: usize,
    pub body_read_timeout: Duration,
    pub max_token_budget: i64,
    pub auto_task_detection: bool,
    pub default_model: String,
    pub api_key: Option<String>,
    pub root_path: String,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            workers: vec![
                "http://127.0.0.1:7886".to_string(),
                "http://127.0.0.1:7887".to_string(),
            ],
            microbatch_ms: DEFAULT_MICROBATCH_MS,
            max_batch: DEFAULT_MAX_BATCH,
            max_concurrent: DEFAULT_MAX_CONCURRENT,
            body_read_timeout: Duration::from_secs_f64(DEFAULT_BODY_READ_TIMEOUT_SECS),
            max_token_budget: DEFAULT_MAX_TOKEN_BUDGET,
            auto_task_detection: false,
            default_model: "multilingual".to_string(),
            api_key: None,
            root_path: String::new(),
        }
    }
}

impl GatewayConfig {
    pub fn from_env() -> Result<Self, String> {
        let host = env_non_blank("LAYA_GATEWAY_HOST")
            .or_else(|| env_non_blank("LAYA_HOST"))
            .unwrap_or_else(|| DEFAULT_HOST.to_string());

        let port = match env_non_blank("LAYA_GATEWAY_PORT").or_else(|| env_non_blank("LAYA_PORT")) {
            None => DEFAULT_PORT,
            Some(raw) => {
                let parsed: i64 = raw
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid gateway port {raw:?}: must be 1-65535"))?;
                if !(1..=65535).contains(&parsed) {
                    return Err(format!("invalid gateway port {raw:?}: must be 1-65535"));
                }
                parsed as u16
            }
        };

        let workers_raw =
            env_non_blank("LAYA_WORKERS").unwrap_or_else(|| DEFAULT_WORKERS.to_string());
        let workers: Vec<String> = workers_raw
            .split(',')
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if workers.is_empty() {
            return Err("LAYA_WORKERS must name at least one worker URL".to_string());
        }

        let microbatch_ms = env_float("LAYA_GATEWAY_MICROBATCH_MS")
            .map(|v| if v.is_finite() && v > 0.0 { v } else { 0.0 })
            .unwrap_or(DEFAULT_MICROBATCH_MS);

        let max_batch = env_usize("LAYA_GATEWAY_MAX_BATCH")
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_MAX_BATCH);

        let max_concurrent = env_usize("LAYA_GATEWAY_MAX_CONCURRENT")
            .or_else(|| env_usize("LAYA_MAX_CONCURRENT"))
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_MAX_CONCURRENT);

        let body_timeout_secs = env_float("LAYA_BODY_READ_TIMEOUT")
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(DEFAULT_BODY_READ_TIMEOUT_SECS);

        let max_token_budget = env_i64("LAYA_MAX_TOKEN_BUDGET")
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_MAX_TOKEN_BUDGET);

        let auto_task_detection = env_bool("LAYA_AUTO_TASK", false);

        let default_model = match env_non_blank("LAYA_DEFAULT_MODEL") {
            None => "multilingual".to_string(),
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "en" | "english" | "laya" | "default" => "english".to_string(),
                "ml" | "multi" | "multilingual" | "laya-multilingual" => "multilingual".to_string(),
                "typed" | "typed_decisions" | "typed-decisions" | "decisions" => {
                    "typed-decisions".to_string()
                }
                other => other.to_string(),
            },
        };

        let api_key = env::var("LAYA_API_KEY").ok().filter(|k| !k.is_empty());
        let root_path = env::var("LAYA_ROOT_PATH").unwrap_or_default();

        Ok(Self {
            host,
            port,
            workers,
            microbatch_ms,
            max_batch,
            max_concurrent,
            body_read_timeout: Duration::from_secs_f64(body_timeout_secs),
            max_token_budget,
            auto_task_detection,
            default_model,
            api_key,
            root_path,
        })
    }
}

fn env_non_blank(name: &str) -> Option<String> {
    env::var(name).ok().filter(|v| !v.trim().is_empty())
}

fn env_bool(name: &str, default: bool) -> bool {
    let Some(raw) = env_non_blank(name) else {
        return default;
    };
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn env_usize(name: &str) -> Option<usize> {
    env_non_blank(name)?.trim().parse::<usize>().ok()
}

fn env_i64(name: &str) -> Option<i64> {
    env_non_blank(name)?.trim().parse::<i64>().ok()
}

fn env_float(name: &str) -> Option<f64> {
    env_non_blank(name)?.trim().parse::<f64>().ok()
}

pub struct GatewayState {
    pub config: GatewayConfig,
    pub pool: Arc<WorkerPool>,
    pub batcher: Arc<AdaptiveBatcher>,
    pub admission: Arc<Semaphore>,
    expected_auth: Option<Vec<u8>>,
}

impl GatewayState {
    pub fn new(config: GatewayConfig) -> Arc<Self> {
        language_hint::warmup();

        // Persistent HTTP/1.1 keep-alive connection pool with TCP_NODELAY and idle timeout below
        // uvicorn's default 5s `timeout_keep_alive` so pooled sockets never race server FINs.
        let client = reqwest::Client::builder()
            .tcp_nodelay(true)
            .http1_only()
            .pool_max_idle_per_host(config.max_concurrent.max(64))
            .pool_idle_timeout(Duration::from_secs(3))
            .connect_timeout(Duration::from_secs(5))
            .no_proxy()
            .build()
            .expect("failed to build reqwest HTTP client");

        let pool = Arc::new(WorkerPool::new(config.workers.clone(), client));
        let batcher = AdaptiveBatcher::new(
            Arc::clone(&pool),
            config.microbatch_ms,
            config.max_batch,
            config.max_token_budget,
            config.auto_task_detection,
            config.default_model.clone(),
        );
        let admission = Arc::new(Semaphore::new(config.max_concurrent));
        let expected_auth = config
            .api_key
            .as_ref()
            .map(|k| format!("Bearer {k}").into_bytes());

        Arc::new(Self {
            config,
            pool,
            batcher,
            admission,
            expected_auth,
        })
    }

    fn is_authorized(&self, headers: &HeaderMap) -> bool {
        let Some(ref expected) = self.expected_auth else {
            return true;
        };
        let supplied = headers
            .get(header::AUTHORIZATION)
            .map(|v| v.as_bytes())
            .unwrap_or(b"");
        constant_time_eq(supplied, expected)
    }

    fn try_admit(&self) -> Result<OwnedSemaphorePermit, Response> {
        Arc::clone(&self.admission)
            .try_acquire_owned()
            .map_err(|_| busy_503_response())
    }
}

/// Constant-time byte comparison that handles arbitrary non-UTF-8 header bytes without panicking.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn build_app(state: Arc<GatewayState>) -> Router {
    let base_routes = Router::new()
        .route("/health", get(handle_health))
        .route("/v1/route", post(handle_route))
        .route("/v1/systemone", post(handle_systemone))
        .route("/v1/systemone/batch", post(handle_systemone_batch))
        .route("/docs", get(handle_docs))
        .route("/redoc", get(handle_redoc))
        .route("/openapi.json", get(handle_openapi));

    let root = state.config.root_path.trim().trim_end_matches('/').to_string();
    let app = if !root.is_empty() && root != "/" {
        let prefixed = if root.starts_with('/') {
            root
        } else {
            format!("/{root}")
        };
        base_routes.clone().nest(&prefixed, base_routes)
    } else {
        base_routes
    };

    app.with_state(state)
}

/// Serve `app` over `listener` ensuring `TCP_NODELAY` is enabled on accepted sockets.
pub async fn serve_with_shutdown<F>(
    listener: TcpListener,
    app: Router,
    shutdown: F,
) -> std::io::Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    let nodelay_listener = listener.tap_io(|tcp_stream| {
        let _ = tcp_stream.set_nodelay(true);
    });
    axum::serve(nodelay_listener, app)
        .with_graceful_shutdown(shutdown)
        .await
}

async fn handle_health(State(state): State<Arc<GatewayState>>, headers: HeaderMap) -> Response {
    if !state.is_authorized(&headers) {
        return json_status_response(StatusCode::OK, Bytes::from_static(b"{\"status\":\"ok\"}"));
    }

    let auth = headers.get(header::AUTHORIZATION).cloned();
    let worker_count = state.pool.workers().len();
    let mut tasks = Vec::with_capacity(worker_count);
    for idx in 0..worker_count {
        let pool = Arc::clone(&state.pool);
        let auth_clone = auth.clone();
        tasks.push(tokio::spawn(async move {
            pool.get_on_worker(
                idx,
                "/health",
                auth_clone.as_ref(),
                Some(Duration::from_secs(5)),
            )
            .await
        }));
    }

    let mut payloads: Vec<Map<String, Value>> = Vec::with_capacity(worker_count);
    for task in tasks {
        let Ok(Ok(resp)) = task.await else {
            return json_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "one or more backend workers unreachable",
            );
        };
        if resp.status != StatusCode::OK {
            return upstream_to_response(resp);
        }
        let Ok(map) = serde_json::from_slice::<Map<String, Value>>(&resp.body) else {
            return json_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "invalid health payload from worker",
            );
        };
        if map.get("status").and_then(|v| v.as_str()) != Some("ok") {
            return json_error_response(StatusCode::SERVICE_UNAVAILABLE, "worker unhealthy");
        }
        payloads.push(map);
    }

    let merged = merge_health_payloads(&payloads);
    let bytes = serde_json::to_vec(&merged)
        .map(Bytes::from)
        .unwrap_or_else(|_| Bytes::from_static(b"{\"status\":\"ok\"}"));
    json_status_response(StatusCode::OK, bytes)
}

fn merge_health_payloads(payloads: &[Map<String, Value>]) -> Map<String, Value> {
    let mut out = Map::new();
    out.insert("status".to_string(), Value::String("ok".to_string()));

    if payloads.is_empty() || payloads.iter().all(|m| m.len() == 1) {
        return out;
    }

    let mut loaded: Vec<String> = Vec::new();
    let mut revisions = Map::new();
    let mut checkpoint_devices = Map::new();
    let mut cpu_fallbacks: Map<String, Value> = Map::new();
    let mut any_real_device = false;
    let mut first_device: Option<String> = None;
    let mut idle_unload_seconds: Option<Value> = None;
    let mut min_idle_seconds: Option<f64> = None;

    for m in payloads {
        if let Some(arr) = m.get("loaded").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(name) = item.as_str()
                    && !loaded.iter().any(|existing| existing == name)
                {
                    loaded.push(name.to_string());
                }
            }
        }
        if let Some(revs) = m.get("revisions").and_then(|v| v.as_object()) {
            for (k, v) in revs {
                revisions.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
        if let Some(devs) = m.get("checkpoint_devices").and_then(|v| v.as_object()) {
            for (k, v) in devs {
                checkpoint_devices
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
        }
        if m.get("device_is_preference").and_then(|v| v.as_bool()) == Some(false) {
            any_real_device = true;
        }
        if first_device.is_none()
            && let Some(dev) = m.get("device").and_then(|v| v.as_str())
        {
            first_device = Some(dev.to_string());
        }
        if let Some(fbs) = m.get("cpu_fallbacks").and_then(|v| v.as_object()) {
            for (ckpt, fb_val) in fbs {
                let count = fb_val
                    .get("count")
                    .and_then(|c| c.as_u64())
                    .unwrap_or(0);
                let reason = fb_val.get("last_reason").cloned().unwrap_or(Value::Null);
                match cpu_fallbacks.get_mut(ckpt).and_then(|v| v.as_object_mut()) {
                    Some(existing) => {
                        let prev = existing
                            .get("count")
                            .and_then(|c| c.as_u64())
                            .unwrap_or(0);
                        existing.insert("count".to_string(), json!(prev + count));
                        if existing
                            .get("last_reason")
                            .is_none_or(|r| r.is_null())
                            && !reason.is_null()
                        {
                            existing.insert("last_reason".to_string(), reason);
                        }
                    }
                    None => {
                        cpu_fallbacks.insert(
                            ckpt.clone(),
                            json!({
                                "count": count,
                                "last_reason": reason,
                            }),
                        );
                    }
                }
            }
        }
        if idle_unload_seconds.is_none()
            && let Some(v) = m.get("idle_unload_seconds")
        {
            idle_unload_seconds = Some(v.clone());
        }
        if let Some(secs) = m.get("idle_seconds").and_then(|v| v.as_f64()) {
            min_idle_seconds = Some(match min_idle_seconds {
                Some(cur) => cur.min(secs),
                None => secs,
            });
        }
    }

    let resolved_device = loaded
        .first()
        .and_then(|first_ckpt| checkpoint_devices.get(first_ckpt))
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or(first_device)
        .unwrap_or_else(|| "cpu".to_string());

    let loaded_vals: Vec<Value> = loaded.into_iter().map(Value::String).collect();
    out.insert("loaded".to_string(), Value::Array(loaded_vals));
    out.insert("revisions".to_string(), Value::Object(revisions));
    out.insert("device".to_string(), Value::String(resolved_device));
    out.insert(
        "device_is_preference".to_string(),
        Value::Bool(!any_real_device && checkpoint_devices.is_empty()),
    );
    out.insert(
        "checkpoint_devices".to_string(),
        Value::Object(checkpoint_devices),
    );
    out.insert("cpu_fallbacks".to_string(), Value::Object(cpu_fallbacks));
    if let Some(ius) = idle_unload_seconds {
        out.insert("idle_unload_seconds".to_string(), ius);
    }
    if let Some(isecs) = min_idle_seconds {
        out.insert("idle_seconds".to_string(), json!(isecs));
    }
    out
}

async fn handle_route(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    if !state.is_authorized(req.headers()) {
        return unauthorized_401_response();
    }
    let _permit = match state.try_admit() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let content_type = req.headers().get(header::CONTENT_TYPE).cloned();
    let auth = req.headers().get(header::AUTHORIZATION).cloned();
    let body = match read_body_capped(req, state.config.body_read_timeout).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let upstream = state
        .pool
        .post_least_busy("/v1/route", content_type.as_ref(), auth.as_ref(), body)
        .await;
    upstream_to_response(upstream)
}

async fn handle_systemone(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    if !state.is_authorized(req.headers()) {
        return unauthorized_401_response();
    }
    let _permit = match state.try_admit() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let content_type = req.headers().get(header::CONTENT_TYPE).cloned();
    let auth = req.headers().get(header::AUTHORIZATION).cloned();
    let body = match read_body_capped(req, state.config.body_read_timeout).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let upstream = state
        .batcher
        .handle_systemone(content_type, auth, body)
        .await;
    upstream_to_response(upstream)
}

async fn handle_systemone_batch(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    if !state.is_authorized(req.headers()) {
        return unauthorized_401_response();
    }
    let _permit = match state.try_admit() {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let content_type = req.headers().get(header::CONTENT_TYPE).cloned();
    let auth = req.headers().get(header::AUTHORIZATION).cloned();
    let body = match read_body_capped(req, state.config.body_read_timeout).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let upstream = state
        .pool
        .post_least_busy(
            "/v1/systemone/batch",
            content_type.as_ref(),
            auth.as_ref(),
            body,
        )
        .await;
    upstream_to_response(upstream)
}

async fn handle_docs(State(state): State<Arc<GatewayState>>, headers: HeaderMap) -> Response {
    proxy_doc_route(&state, &headers, "/docs").await
}

async fn handle_redoc(State(state): State<Arc<GatewayState>>, headers: HeaderMap) -> Response {
    proxy_doc_route(&state, &headers, "/redoc").await
}

async fn handle_openapi(State(state): State<Arc<GatewayState>>, headers: HeaderMap) -> Response {
    proxy_doc_route(&state, &headers, "/openapi.json").await
}

async fn proxy_doc_route(
    state: &GatewayState,
    headers: &HeaderMap,
    path: &str,
) -> Response {
    if state.expected_auth.is_some() {
        return json_error_response(StatusCode::NOT_FOUND, "Not Found");
    }
    let auth = headers.get(header::AUTHORIZATION);
    match state
        .pool
        .get_on_worker(0, path, auth, Some(Duration::from_secs(5)))
        .await
    {
        Ok(resp) => upstream_to_response(resp),
        Err(_) => json_error_response(StatusCode::SERVICE_UNAVAILABLE, "backend worker unavailable"),
    }
}

async fn drain_excess_gracefully(body: &mut Body, already_read: usize) {
    const MAX_DRAIN_BYTES: usize = 4 * 1024 * 1024;
    let mut drained = already_read;
    let _ = tokio::time::timeout(Duration::from_millis(100), async {
        while drained <= MAX_DRAIN_BYTES {
            let Some(Ok(frame)) = body.frame().await else {
                break;
            };
            if let Ok(chunk) = frame.into_data() {
                drained = drained.saturating_add(chunk.len());
            }
        }
    })
    .await;
}

async fn read_body_capped(req: Request<Body>, timeout: Duration) -> Result<Bytes, Response> {
    let declared_over = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<usize>().ok())
        .is_some_and(|cl| cl > MAX_BODY_BYTES);

    let mut body = req.into_body();
    if declared_over {
        drain_excess_gracefully(&mut body, 0).await;
        return Err(json_error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request body too large",
        ));
    }

    let read_fut = async move {
        let mut first_chunk: Option<Bytes> = None;
        let mut acc: Option<Vec<u8>> = None;
        let mut total = 0usize;

        while let Some(frame_res) = body.frame().await {
            let frame = frame_res.map_err(|_| {
                json_error_response(StatusCode::BAD_REQUEST, "failed to read request body")
            })?;
            let Ok(chunk) = frame.into_data() else {
                continue;
            };
            if chunk.is_empty() {
                continue;
            }
            total = total.saturating_add(chunk.len());
            if total > MAX_BODY_BYTES {
                drop(first_chunk);
                drop(acc);
                drain_excess_gracefully(&mut body, total).await;
                return Err(json_error_response(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "request body too large",
                ));
            }
            if let Some(ref mut buf) = acc {
                buf.extend_from_slice(&chunk);
            } else if let Some(prev) = first_chunk.take() {
                let mut buf = Vec::with_capacity(total.max(prev.len() * 2));
                buf.extend_from_slice(&prev);
                buf.extend_from_slice(&chunk);
                acc = Some(buf);
            } else {
                first_chunk = Some(chunk);
            }
        }

        if let Some(buf) = acc {
            Ok(Bytes::from(buf))
        } else if let Some(single) = first_chunk {
            Ok(single)
        } else {
            Ok(Bytes::new())
        }
    };

    match tokio::time::timeout(timeout, read_fut).await {
        Ok(res) => res,
        Err(_) => Err(json_error_response(
            StatusCode::REQUEST_TIMEOUT,
            "request body was not received in time",
        )),
    }
}

fn upstream_to_response(upstream: UpstreamResponse) -> Response {
    let mut resp = (upstream.status, upstream.body).into_response();
    let headers = resp.headers_mut();
    for (k, v) in upstream.headers.iter() {
        headers.insert(k.clone(), v.clone());
    }
    if !headers.contains_key(header::CONTENT_TYPE) {
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
    }
    resp
}

fn json_status_response(status: StatusCode, body: Bytes) -> Response {
    let mut resp = (status, body).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp
}

fn json_error_response(status: StatusCode, detail: &str) -> Response {
    let payload = serde_json::to_vec(&json!({ "detail": detail }))
        .map(Bytes::from)
        .unwrap_or_else(|_| Bytes::from_static(b"{\"detail\":\"error\"}"));
    json_status_response(status, payload)
}

fn unauthorized_401_response() -> Response {
    json_status_response(
        StatusCode::UNAUTHORIZED,
        Bytes::from_static(b"{\"detail\":\"invalid or missing bearer token\"}"),
    )
}

fn busy_503_response() -> Response {
    let mut resp = json_status_response(
        StatusCode::SERVICE_UNAVAILABLE,
        Bytes::from_static(b"{\"detail\":\"server busy, try again later\"}"),
    );
    resp.headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    resp
}
