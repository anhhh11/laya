use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use laya_gateway::{GatewayConfig, GatewayState, build_app, serve_with_shutdown};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

#[derive(Default)]
struct MockWorkerState {
    worker_id: usize,
    single_delay: Duration,
    batch_delay: Duration,
    serialize_gpu: bool,
    gpu_gate: tokio::sync::Mutex<()>,
    active_http: AtomicUsize,
    peak_active_http: AtomicUsize,
    single_calls: AtomicUsize,
    batch_calls: AtomicUsize,
    route_calls: AtomicUsize,
    recorded_batches: Mutex<Vec<Vec<Value>>>,
    fallback_count: usize,
    require_bearer: Option<String>,
}

struct ActiveHttpTracker<'a>(&'a MockWorkerState);

impl<'a> ActiveHttpTracker<'a> {
    fn enter(st: &'a MockWorkerState) -> Self {
        let cur = st.active_http.fetch_add(1, Ordering::AcqRel) + 1;
        st.peak_active_http.fetch_max(cur, Ordering::AcqRel);
        Self(st)
    }
}

impl Drop for ActiveHttpTracker<'_> {
    fn drop(&mut self) {
        self.0.active_http.fetch_sub(1, Ordering::AcqRel);
    }
}

async fn spawn_mock_worker(state: Arc<MockWorkerState>) -> (String, oneshot::Sender<()>) {
    let app = Router::new()
        .route("/health", get(mock_health))
        .route("/v1/route", post(mock_route))
        .route("/v1/systemone", post(mock_systemone))
        .route("/v1/systemone/batch", post(mock_systemone_batch))
        .route("/docs", get(|| async { (StatusCode::OK, "docs") }))
        .route(
            "/openapi.json",
            get(|| async { (StatusCode::OK, "{\"openapi\":\"3.1.0\"}") }),
        )
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = serve_with_shutdown(listener, app, async move {
            let _ = rx.await;
        })
        .await;
    });
    (format!("http://{addr}"), tx)
}

async fn spawn_gateway(config: GatewayConfig) -> (String, Arc<GatewayState>, oneshot::Sender<()>) {
    let state = GatewayState::new(config);
    let app = build_app(Arc::clone(&state));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = serve_with_shutdown(listener, app, async move {
            let _ = rx.await;
        })
        .await;
    });
    (format!("http://{addr}"), state, tx)
}

fn check_worker_auth(state: &MockWorkerState, headers: &HeaderMap) -> bool {
    let Some(ref key) = state.require_bearer else {
        return true;
    };
    let expected = format!("Bearer {key}");
    headers
        .get(header::AUTHORIZATION)
        .map(|v| v.as_bytes() == expected.as_bytes())
        .unwrap_or(false)
}

async fn mock_health(State(st): State<Arc<MockWorkerState>>, headers: HeaderMap) -> Response {
    if !check_worker_auth(&st, &headers) {
        return (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "application/json")],
            "{\"status\":\"ok\"}",
        )
            .into_response();
    }
    let body = json!({
        "status": "ok",
        "loaded": ["english", "multilingual", "typed-decisions"],
        "revisions": {"english": null, "multilingual": null, "typed-decisions": null},
        "device": "cuda",
        "device_is_preference": false,
        "checkpoint_devices": {
            "english": "cuda",
            "multilingual": "cuda",
            "typed-decisions": "cuda"
        },
        "cpu_fallbacks": {
            "english": {"count": st.fallback_count, "last_reason": if st.fallback_count > 0 { Some("oom") } else { None }},
            "multilingual": {"count": 0, "last_reason": null},
            "typed-decisions": {"count": 0, "last_reason": null}
        }
    });
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        serde_json::to_vec(&body).unwrap(),
    )
        .into_response()
}

async fn mock_route(
    State(st): State<Arc<MockWorkerState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !check_worker_auth(&st, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            [(header::CONTENT_TYPE, "application/json")],
            "{\"detail\":\"invalid or missing bearer token\"}",
        )
            .into_response();
    }
    st.route_calls.fetch_add(1, Ordering::AcqRel);
    let Ok(val) = serde_json::from_slice::<Value>(&body) else {
        return (
            StatusCode::BAD_REQUEST,
            [(header::CONTENT_TYPE, "application/json")],
            "{\"detail\":\"request body must be valid JSON\"}",
        )
            .into_response();
    };
    let out = json!({
        "model": val.get("model").and_then(|v| v.as_str()).unwrap_or("english"),
        "repo": "convaiinnovations/laya",
        "reason": format!("worker={}", st.worker_id),
    });
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        serde_json::to_vec(&out).unwrap(),
    )
        .into_response()
}

fn make_single_result(state_val: &Value, worker_id: usize) -> Result<Value, (StatusCode, String)> {
    if state_val.is_null() {
        return Err((StatusCode::BAD_REQUEST, "'state' is required".to_string()));
    }
    let state_str = match state_val {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap(),
    };
    if state_str.contains("POISON_422") {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "question 'dept': poisoned state in test".to_string(),
        ));
    }
    Ok(json!({
        "model": "laya-rl-agent",
        "answers": {
            "dept": {
                "type": "choice",
                "choice": "billing",
                "probabilities": {"billing": 0.95, "tech": 0.05},
                "confidence": 0.90,
                "answer_confidence": 0.95,
                "x_jev_confidence": 0.90,
                "echo_state": state_str,
                "worker_id": worker_id
            }
        },
        "usage": {"input_tokens": 42, "output_tokens": 0},
        "routing": {"model": "english", "reason": "English Latin text"}
    }))
}

async fn mock_systemone(
    State(st): State<Arc<MockWorkerState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !check_worker_auth(&st, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            [(header::CONTENT_TYPE, "application/json")],
            "{\"detail\":\"invalid or missing bearer token\"}",
        )
            .into_response();
    }
    st.single_calls.fetch_add(1, Ordering::AcqRel);
    let Ok(val) = serde_json::from_slice::<Value>(&body) else {
        return (
            StatusCode::BAD_REQUEST,
            [(header::CONTENT_TYPE, "application/json")],
            "{\"detail\":\"request body must be valid JSON\"}",
        )
            .into_response();
    };
    let Some(obj) = val.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            [(header::CONTENT_TYPE, "application/json")],
            "{\"detail\":\"request body must be an object with a 'questions' field\"}",
        )
            .into_response();
    };
    if !obj.contains_key("questions") {
        return (
            StatusCode::BAD_REQUEST,
            [(header::CONTENT_TYPE, "application/json")],
            "{\"detail\":\"request body must be an object with a 'questions' field\"}",
        )
            .into_response();
    }
    if obj.contains_key("hooks") || obj.contains_key("image") {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            [(header::CONTENT_TYPE, "application/json")],
            "{\"detail\":\"refused parameter in body\"}",
        )
            .into_response();
    }
    if let Some(m) = obj.get("model").and_then(|v| v.as_str())
        && (m.starts_with('/') || m.contains('/'))
        && !m.starts_with("convaiinnovations/")
    {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            [(header::CONTENT_TYPE, "application/json")],
            "{\"detail\":\"unknown model path\"}",
        )
            .into_response();
    }

    let _active = ActiveHttpTracker::enter(&st);
    if !st.single_delay.is_zero() {
        if st.serialize_gpu {
            let _lock_guard = st.gpu_gate.lock().await;
            tokio::time::sleep(st.single_delay).await;
        } else {
            tokio::time::sleep(st.single_delay).await;
        }
    }

    let state_val = obj.get("state").unwrap_or(&Value::Null);
    match make_single_result(state_val, st.worker_id) {
        Ok(res) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, HeaderValue::from_static("application/json")),
                (
                    header::HeaderName::from_static("server-timing"),
                    HeaderValue::from_static("inference;dur=1.85"),
                ),
                (
                    header::HeaderName::from_static("x-inference-time-ms"),
                    HeaderValue::from_static("1.85"),
                ),
            ],
            serde_json::to_vec(&res).unwrap(),
        )
            .into_response(),
        Err((code, msg)) => (
            code,
            [(header::CONTENT_TYPE, "application/json")],
            serde_json::to_vec(&json!({"detail": msg})).unwrap(),
        )
            .into_response(),
    }
}

async fn mock_systemone_batch(
    State(st): State<Arc<MockWorkerState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !check_worker_auth(&st, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            [(header::CONTENT_TYPE, "application/json")],
            "{\"detail\":\"invalid or missing bearer token\"}",
        )
            .into_response();
    }
    st.batch_calls.fetch_add(1, Ordering::AcqRel);
    let Ok(val) = serde_json::from_slice::<Value>(&body) else {
        return (
            StatusCode::BAD_REQUEST,
            [(header::CONTENT_TYPE, "application/json")],
            "{\"detail\":\"request body must be valid JSON\"}",
        )
            .into_response();
    };
    let Some(states) = val.get("states").and_then(|v| v.as_array()) else {
        return (
            StatusCode::BAD_REQUEST,
            [(header::CONTENT_TYPE, "application/json")],
            "{\"detail\":\"'states' must be a non-empty list\"}",
        )
            .into_response();
    };

    let _active = ActiveHttpTracker::enter(&st);
    st.recorded_batches.lock().unwrap().push(states.clone());

    if !st.batch_delay.is_zero() {
        if st.serialize_gpu {
            let _lock_guard = st.gpu_gate.lock().await;
            tokio::time::sleep(st.batch_delay).await;
        } else {
            tokio::time::sleep(st.batch_delay).await;
        }
    }

    let mut results = Vec::with_capacity(states.len());
    for s in states {
        match make_single_result(s, st.worker_id) {
            Ok(r) => results.push(r),
            Err((code, msg)) => {
                return (
                    code,
                    [(header::CONTENT_TYPE, "application/json")],
                    serde_json::to_vec(&json!({"detail": msg})).unwrap(),
                )
                    .into_response();
            }
        }
    }

    let total_in = (results.len() as u64) * 42;
    let out = json!({
        "results": results,
        "total_usage": {"input_tokens": total_in, "output_tokens": 0}
    });
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/json")),
            (
                header::HeaderName::from_static("server-timing"),
                HeaderValue::from_static("inference;dur=5.40"),
            ),
            (
                header::HeaderName::from_static("x-inference-time-ms"),
                HeaderValue::from_static("5.40"),
            ),
        ],
        serde_json::to_vec(&out).unwrap(),
    )
        .into_response()
}

fn sample_questions() -> Value {
    json!({
        "dept": {
            "type": "choice",
            "instructions": "Which team handles this ticket?",
            "criteria": {"billing": null, "tech": null}
        }
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_zero_wait_uncontended_passthrough() {
    let w0 = Arc::new(MockWorkerState {
        worker_id: 0,
        ..Default::default()
    });
    let w1 = Arc::new(MockWorkerState {
        worker_id: 1,
        ..Default::default()
    });
    let (url0, _stop0) = spawn_mock_worker(Arc::clone(&w0)).await;
    let (url1, _stop1) = spawn_mock_worker(Arc::clone(&w1)).await;

    // Deliberately set microbatch_ms = 200.0 ms so any accidental sleep on sequential requests is caught!
    let cfg = GatewayConfig {
        workers: vec![url0, url1],
        microbatch_ms: 200.0,
        max_batch: 16,
        ..Default::default()
    };
    let (gw_url, gw_state, _stop_gw) = spawn_gateway(cfg).await;
    let client = reqwest::Client::builder()
        .tcp_nodelay(true)
        .no_proxy()
        .build()
        .unwrap();

    for i in 0..6 {
        let t0 = Instant::now();
        let resp = client
            .post(format!("{gw_url}/v1/systemone"))
            .json(&json!({
                "state": format!("Please refund duplicate charge #{i} on my invoice"),
                "questions": sample_questions()
            }))
            .send()
            .await
            .unwrap();
        let elapsed = t0.elapsed();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            elapsed < Duration::from_millis(80),
            "sequential fast-path must have 0.0ms coalescing sleep (window=200ms), got {elapsed:?}"
        );
        assert_eq!(
            resp.headers()
                .get("x-inference-time-ms")
                .unwrap()
                .to_str()
                .unwrap(),
            "1.85"
        );
        assert_eq!(
            resp.headers()
                .get("server-timing")
                .unwrap()
                .to_str()
                .unwrap(),
            "inference;dur=1.85"
        );
        let body: Value = resp.json().await.unwrap();
        assert_eq!(
            body["answers"]["dept"]["echo_state"],
            format!("Please refund duplicate charge #{i} on my invoice")
        );
    }

    assert_eq!(w0.batch_calls.load(Ordering::Acquire), 0);
    assert_eq!(w1.batch_calls.load(Ordering::Acquire), 0);
    assert_eq!(w0.single_calls.load(Ordering::Acquire), 3);
    assert_eq!(w1.single_calls.load(Ordering::Acquire), 3);
    assert_eq!(
        gw_state.batcher.stats.fastpath_singles.load(Ordering::Relaxed),
        6
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_adaptive_burst_coalescing_into_batch() {
    let w0 = Arc::new(MockWorkerState {
        worker_id: 0,
        single_delay: Duration::from_millis(15),
        batch_delay: Duration::from_millis(10),
        ..Default::default()
    });
    let w1 = Arc::new(MockWorkerState {
        worker_id: 1,
        single_delay: Duration::from_millis(15),
        batch_delay: Duration::from_millis(10),
        ..Default::default()
    });
    let (url0, _stop0) = spawn_mock_worker(Arc::clone(&w0)).await;
    let (url1, _stop1) = spawn_mock_worker(Arc::clone(&w1)).await;

    let cfg = GatewayConfig {
        workers: vec![url0, url1],
        microbatch_ms: 4.0,
        max_batch: 16,
        ..Default::default()
    };
    let (gw_url, gw_state, _stop_gw) = spawn_gateway(cfg).await;
    let client = reqwest::Client::new();

    let mut joins = Vec::new();
    for i in 0..14 {
        let c = client.clone();
        let url = format!("{gw_url}/v1/systemone");
        joins.push(tokio::spawn(async move {
            let resp = c
                .post(url)
                .json(&json!({
                    "state": format!("I was charged twice for item #{i}, please refund"),
                    "questions": sample_questions()
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let infer_hdr = resp
                .headers()
                .get("x-inference-time-ms")
                .unwrap()
                .to_str()
                .unwrap()
                .to_string();
            let body: Value = resp.json().await.unwrap();
            (i, infer_hdr, body)
        }));
    }

    for j in joins {
        let (i, infer_hdr, body) = j.await.unwrap();
        assert!(infer_hdr == "1.85" || infer_hdr == "5.40");
        assert_eq!(
            body["answers"]["dept"]["echo_state"],
            format!("I was charged twice for item #{i}, please refund")
        );
    }

    let total_batches =
        w0.batch_calls.load(Ordering::Acquire) + w1.batch_calls.load(Ordering::Acquire);
    assert!(
        total_batches >= 1,
        "expected concurrent burst to coalesce into /v1/systemone/batch"
    );
    assert!(
        gw_state
            .batcher
            .stats
            .coalesced_items
            .load(Ordering::Relaxed)
            >= 8,
        "expected majority of 14-item burst to coalesce, got {}",
        gw_state
            .batcher
            .stats
            .coalesced_items
            .load(Ordering::Relaxed)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_mixed_model_separation_english_vs_multilingual() {
    let w0 = Arc::new(MockWorkerState {
        worker_id: 0,
        single_delay: Duration::from_millis(20),
        batch_delay: Duration::from_millis(10),
        ..Default::default()
    });
    let (url0, _stop0) = spawn_mock_worker(Arc::clone(&w0)).await;

    let cfg = GatewayConfig {
        workers: vec![url0],
        microbatch_ms: 6.0,
        max_batch: 16,
        ..Default::default()
    };
    let (gw_url, _gw_state, _stop_gw) = spawn_gateway(cfg).await;
    let client = reqwest::Client::new();

    // Occupy the single worker first so all subsequent burst items enter micro-batch buckets.
    let primer_client = client.clone();
    let primer_url = format!("{gw_url}/v1/systemone");
    let primer = tokio::spawn(async move {
        primer_client
            .post(primer_url)
            .json(&json!({
                "state": "Please refund my duplicate subscription payment today",
                "questions": sample_questions()
            }))
            .send()
            .await
            .unwrap()
    });
    tokio::time::sleep(Duration::from_millis(2)).await;

    let mut tasks = Vec::new();
    for i in 0..10 {
        let c = client.clone();
        let url = format!("{gw_url}/v1/systemone");
        let state_text = if i % 2 == 0 {
            format!("EN_TAG_{i}: Please refund the duplicate charge on my billing statement")
        } else {
            format!("ML_TAG_{i}: Cảm ơn bạn nhiều nhé, tôi muốn được hoàn tiền đơn hàng này")
        };
        tasks.push(tokio::spawn(async move {
            let r = c
                .post(url)
                .json(&json!({
                    "state": state_text,
                    "questions": sample_questions()
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::OK);
            let b: Value = r.json().await.unwrap();
            (state_text, b["answers"]["dept"]["echo_state"].as_str().unwrap().to_string())
        }));
    }

    assert_eq!(primer.await.unwrap().status(), StatusCode::OK);
    for t in tasks {
        let (expected, got) = t.await.unwrap();
        assert_eq!(expected, got);
    }

    let batches = w0.recorded_batches.lock().unwrap();
    assert!(batches.len() >= 2, "expected separate batches for EN and ML, got {}", batches.len());
    for batch_states in batches.iter() {
        let has_en = batch_states
            .iter()
            .any(|v| v.as_str().unwrap_or("").starts_with("EN_TAG_"));
        let has_ml = batch_states
            .iter()
            .any(|v| v.as_str().unwrap_or("").starts_with("ML_TAG_"));
        assert!(
            !(has_en && has_ml),
            "English and Multilingual states were mixed in one batch: {batch_states:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_per_item_error_isolation_fallback() {
    let w0 = Arc::new(MockWorkerState {
        worker_id: 0,
        single_delay: Duration::from_millis(15),
        batch_delay: Duration::from_millis(5),
        ..Default::default()
    });
    let (url0, _stop0) = spawn_mock_worker(Arc::clone(&w0)).await;

    let cfg = GatewayConfig {
        workers: vec![url0],
        microbatch_ms: 6.0,
        max_batch: 16,
        ..Default::default()
    };
    let (gw_url, gw_state, _stop_gw) = spawn_gateway(cfg).await;
    let client = reqwest::Client::new();

    // Occupy worker so the burst forms a coalesced batch containing 1 poisoned item + 5 healthy items.
    let c0 = client.clone();
    let u0 = format!("{gw_url}/v1/systemone");
    let primer = tokio::spawn(async move {
        c0.post(u0)
            .json(&json!({
                "state": "Please check my account balance and billing history",
                "questions": sample_questions()
            }))
            .send()
            .await
            .unwrap()
    });
    tokio::time::sleep(Duration::from_millis(2)).await;

    let mut handles = Vec::new();
    for i in 0..6 {
        let c = client.clone();
        let url = format!("{gw_url}/v1/systemone");
        let st_str = if i == 3 {
            "Please refund my account POISON_422 right away".to_string()
        } else {
            format!("Please refund my duplicate charge number {i} immediately")
        };
        handles.push(tokio::spawn(async move {
            let resp = c
                .post(url)
                .json(&json!({
                    "state": st_str,
                    "questions": sample_questions()
                }))
                .send()
                .await
                .unwrap();
            let status = resp.status();
            let body: Value = resp.json().await.unwrap();
            (i, st_str, status, body)
        }));
    }

    assert_eq!(primer.await.unwrap().status(), StatusCode::OK);
    for h in handles {
        let (i, st_str, status, body) = h.await.unwrap();
        if i == 3 {
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
            assert!(
                body["detail"]
                    .as_str()
                    .unwrap_or("")
                    .contains("poisoned state")
            );
        } else {
            assert_eq!(status, StatusCode::OK, "healthy sibling {i} failed: {body}");
            assert_eq!(body["answers"]["dept"]["echo_state"], st_str);
        }
    }

    assert!(
        gw_state
            .batcher
            .stats
            .fallback_batches
            .load(Ordering::Relaxed)
            >= 1,
        "expected batch error to trigger per-item fallback"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_auth_401_422_413_503_and_health_merging() {
    let w0 = Arc::new(MockWorkerState {
        worker_id: 0,
        single_delay: Duration::from_millis(40),
        fallback_count: 2,
        require_bearer: Some("s3cret".to_string()),
        ..Default::default()
    });
    let w1 = Arc::new(MockWorkerState {
        worker_id: 1,
        single_delay: Duration::from_millis(40),
        fallback_count: 1,
        require_bearer: Some("s3cret".to_string()),
        ..Default::default()
    });
    let (url0, _stop0) = spawn_mock_worker(Arc::clone(&w0)).await;
    let (url1, _stop1) = spawn_mock_worker(Arc::clone(&w1)).await;

    let cfg = GatewayConfig {
        workers: vec![url0, url1],
        microbatch_ms: 1.5,
        max_batch: 16,
        max_concurrent: 2,
        api_key: Some("s3cret".to_string()),
        ..Default::default()
    };
    let (gw_url, _gw_state, _stop_gw) = spawn_gateway(cfg).await;
    let client = reqwest::Client::new();

    // 1. Unauthenticated /health returns liveness-only {"status": "ok"}
    let h_unauth: Value = client
        .get(format!("{gw_url}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(h_unauth, json!({"status": "ok"}));

    // 2. Authenticated /health merges both workers (summing cpu_fallbacks 2 + 1 = 3)
    let h_auth: Value = client
        .get(format!("{gw_url}/health"))
        .bearer_auth("s3cret")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(h_auth["status"], "ok");
    assert_eq!(h_auth["device"], "cuda");
    assert_eq!(h_auth["device_is_preference"], false);
    assert_eq!(h_auth["cpu_fallbacks"]["english"]["count"], 3);
    assert_eq!(h_auth["cpu_fallbacks"]["english"]["last_reason"], "oom");

    // 3. Docs/OpenAPI locked down (404) when api_key is set
    assert_eq!(
        client
            .get(format!("{gw_url}/docs"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        client
            .get(format!("{gw_url}/openapi.json"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );

    // 4. 401 on missing or non-ASCII Authorization header
    assert_eq!(
        client
            .post(format!("{gw_url}/v1/systemone"))
            .json(&json!({"state": "hi", "questions": sample_questions()}))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::UNAUTHORIZED
    );
    let non_ascii_auth = HeaderValue::from_bytes(b"Bearer s\xe9cret").unwrap();
    assert_eq!(
        client
            .post(format!("{gw_url}/v1/systemone"))
            .header(header::AUTHORIZATION, non_ascii_auth)
            .json(&json!({"state": "hi", "questions": sample_questions()}))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::UNAUTHORIZED
    );

    // 5. 400 & 422 passthrough (null state, refused hooks, unpublished model path)
    let r_null = client
        .post(format!("{gw_url}/v1/systemone"))
        .bearer_auth("s3cret")
        .json(&json!({"state": null, "questions": sample_questions()}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_null.status(), StatusCode::BAD_REQUEST);

    let r_hooks = client
        .post(format!("{gw_url}/v1/systemone"))
        .bearer_auth("s3cret")
        .json(&json!({"state": "ok", "questions": sample_questions(), "hooks": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_hooks.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let r_path = client
        .post(format!("{gw_url}/v1/systemone"))
        .bearer_auth("s3cret")
        .json(&json!({"state": "ok", "questions": sample_questions(), "model": "/tmp/bad"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_path.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // 6. 413 oversized payload (> 2 MiB) both with Content-Length and Transfer-Encoding: chunked
    let big_body = vec![b'a'; laya_gateway::MAX_BODY_BYTES + 1024];
    let r_413 = client
        .post(format!("{gw_url}/v1/systemone"))
        .bearer_auth("s3cret")
        .header(header::CONTENT_TYPE, "application/json")
        .body(big_body)
        .send()
        .await
        .unwrap();
    assert_eq!(r_413.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // Raw HTTP/1.1 chunked upload exceeding MAX_BODY_BYTES with no Content-Length header
    {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let host_port = gw_url.strip_prefix("http://").unwrap();
        let mut sock = tokio::net::TcpStream::connect(host_port).await.unwrap();
        let req_head = format!(
            "POST /v1/systemone HTTP/1.1\r\nHost: {host_port}\r\nAuthorization: Bearer s3cret\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        );
        sock.write_all(req_head.as_bytes()).await.unwrap();
        let chunk_size = 65536usize;
        let chunk_header = format!("{chunk_size:x}\r\n");
        let chunk_data = vec![b'x'; chunk_size];
        let num_chunks = (laya_gateway::MAX_BODY_BYTES / chunk_size) + 2;
        for _ in 0..num_chunks {
            if sock.write_all(chunk_header.as_bytes()).await.is_err() {
                break;
            }
            if sock.write_all(&chunk_data).await.is_err() {
                break;
            }
            if sock.write_all(b"\r\n").await.is_err() {
                break;
            }
        }
        let _ = sock.write_all(b"0\r\n\r\n").await;
        let mut resp_buf = Vec::new();
        sock.read_to_end(&mut resp_buf).await.unwrap();
        let resp_head = String::from_utf8_lossy(&resp_buf);
        assert!(
            resp_head.starts_with("HTTP/1.1 413 "),
            "expected HTTP/1.1 413 for chunked upload, got: {}",
            resp_head.lines().next().unwrap_or("")
        );
    }

    // 7. 503 with Retry-After: 1 when max_concurrent=2 is saturated, while /health stays 200 OK
    let mut hold = Vec::new();
    for _ in 0..2 {
        let c = client.clone();
        let u = format!("{gw_url}/v1/systemone");
        hold.push(tokio::spawn(async move {
            c.post(u)
                .bearer_auth("s3cret")
                .json(&json!({
                    "state": "Please refund my duplicate subscription charge",
                    "questions": sample_questions()
                }))
                .send()
                .await
                .unwrap()
        }));
    }
    tokio::time::sleep(Duration::from_millis(8)).await;

    let r_503 = client
        .post(format!("{gw_url}/v1/systemone"))
        .bearer_auth("s3cret")
        .json(&json!({"state": "third request", "questions": sample_questions()}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_503.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        r_503
            .headers()
            .get(header::RETRY_AFTER)
            .unwrap()
            .to_str()
            .unwrap(),
        "1"
    );

    let r_health_busy = client
        .get(format!("{gw_url}/health"))
        .bearer_auth("s3cret")
        .send()
        .await
        .unwrap();
    assert_eq!(r_health_busy.status(), StatusCode::OK);

    for h in hold {
        assert_eq!(h.await.unwrap().status(), StatusCode::OK);
    }

    // 8. /v1/route and /v1/systemone/batch least-busy dual-worker routing
    for _ in 0..4 {
        let r = client
            .post(format!("{gw_url}/v1/route"))
            .bearer_auth("s3cret")
            .json(&json!({"state": "refund please", "questions": sample_questions()}))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
    }
    assert_eq!(w0.route_calls.load(Ordering::Acquire), 2);
    assert_eq!(w1.route_calls.load(Ordering::Acquire), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_gateway_mock_latency_and_throughput_benchmark() {
    // Simulates dual RTX 2060 workers: 2.0ms single pass, 6.0ms batch-16 pass.
    let w0 = Arc::new(MockWorkerState {
        worker_id: 0,
        single_delay: Duration::from_millis(2),
        batch_delay: Duration::from_millis(6),
        ..Default::default()
    });
    let w1 = Arc::new(MockWorkerState {
        worker_id: 1,
        single_delay: Duration::from_millis(2),
        batch_delay: Duration::from_millis(6),
        ..Default::default()
    });
    let (url0, _stop0) = spawn_mock_worker(Arc::clone(&w0)).await;
    let (url1, _stop1) = spawn_mock_worker(Arc::clone(&w1)).await;

    let cfg = GatewayConfig {
        workers: vec![url0, url1],
        microbatch_ms: 1.5,
        max_batch: 16,
        max_concurrent: 128,
        ..Default::default()
    };
    let (gw_url, gw_state, _stop_gw) = spawn_gateway(cfg).await;
    let client = reqwest::Client::builder()
        .tcp_nodelay(true)
        .pool_max_idle_per_host(64)
        .build()
        .unwrap();

    let payload = serde_json::to_vec(&json!({
        "state": {"body": "I was charged twice for my annual subscription, please refund the duplicate charge."},
        "questions": sample_questions()
    }))
    .unwrap();

    // Warm up connection pool
    for _ in 0..4 {
        let r = client
            .post(format!("{gw_url}/v1/systemone"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(payload.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
    }

    // 1. Sequential latency (conc=1, 40 requests, 2.0ms mock GPU)
    let mut seq_lat_ms = Vec::with_capacity(40);
    for _ in 0..40 {
        let t0 = Instant::now();
        let r = client
            .post(format!("{gw_url}/v1/systemone"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(payload.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let _ = r.bytes().await.unwrap();
        seq_lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    seq_lat_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let seq_p50 = seq_lat_ms[seq_lat_ms.len() / 2];

    // 2. Concurrent throughput (conc=32, 320 requests, 6.0ms batch-16 mock GPU on 2 workers)
    let total_reqs = 320usize;
    let conc = 32usize;
    let per_client = total_reqs / conc;
    let t_bench = Instant::now();
    let mut workers = Vec::with_capacity(conc);
    for _ in 0..conc {
        let c = client.clone();
        let u = format!("{gw_url}/v1/systemone");
        let p = Bytes::from(payload.clone());
        workers.push(tokio::spawn(async move {
            let mut lats = Vec::with_capacity(per_client);
            for _ in 0..per_client {
                let ts = Instant::now();
                let r = c
                    .post(&u)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(p.clone())
                    .send()
                    .await
                    .unwrap();
                assert_eq!(r.status(), StatusCode::OK);
                let _ = r.bytes().await.unwrap();
                lats.push(ts.elapsed().as_secs_f64() * 1000.0);
            }
            lats
        }));
    }
    let mut conc_lats = Vec::with_capacity(total_reqs);
    for w in workers {
        conc_lats.extend(w.await.unwrap());
    }
    let wall_secs = t_bench.elapsed().as_secs_f64();
    conc_lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let conc_p50 = conc_lats[conc_lats.len() / 2];
    let conc_p95 = conc_lats[(conc_lats.len() * 95) / 100];
    let rps = (total_reqs as f64) / wall_secs;

    eprintln!(
        "[bench-2ms/6ms-gpu] seq_p50={seq_p50:.2}ms (over 2.0ms sleep) | conc32_rps={rps:.1} req/s, p50={conc_p50:.2}ms, p95={conc_p95:.2}ms | coalesced_batches={} coalesced_items={}",
        gw_state.batcher.stats.coalesced_batches.load(Ordering::Relaxed),
        gw_state.batcher.stats.coalesced_items.load(Ordering::Relaxed),
    );
    assert!(rps > 250.0, "expected high coalesced throughput, got {rps:.1} req/s");

    // 3. Pure 0.0ms mock backend ceiling (apples-to-apples vs Python 267.9 req/s / 5.00ms wall)
    let z0 = Arc::new(MockWorkerState {
        worker_id: 0,
        ..Default::default()
    });
    let z1 = Arc::new(MockWorkerState {
        worker_id: 1,
        ..Default::default()
    });
    let (zurl0, _zstop0) = spawn_mock_worker(z0).await;
    let (zurl1, _zstop1) = spawn_mock_worker(z1).await;
    let (zgw_url, _zgw_state, _zstop_gw) = spawn_gateway(GatewayConfig {
        workers: vec![zurl0, zurl1],
        microbatch_ms: 1.5,
        max_batch: 16,
        max_concurrent: 128,
        ..Default::default()
    })
    .await;

    for _ in 0..4 {
        let _ = client
            .post(format!("{zgw_url}/v1/systemone"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(payload.clone())
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
    }
    let mut z_seq = Vec::with_capacity(50);
    for _ in 0..50 {
        let t0 = Instant::now();
        let r = client
            .post(format!("{zgw_url}/v1/systemone"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(payload.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let _ = r.bytes().await.unwrap();
        z_seq.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    z_seq.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let z_seq_p50 = z_seq[z_seq.len() / 2];

    let z_total = 640usize;
    let z_per = z_total / conc;
    let tz = Instant::now();
    let mut z_tasks = Vec::with_capacity(conc);
    for _ in 0..conc {
        let c = client.clone();
        let u = format!("{zgw_url}/v1/systemone");
        let p = Bytes::from(payload.clone());
        z_tasks.push(tokio::spawn(async move {
            let mut lats = Vec::with_capacity(z_per);
            for _ in 0..z_per {
                let ts = Instant::now();
                let r = c
                    .post(&u)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(p.clone())
                    .send()
                    .await
                    .unwrap();
                assert_eq!(r.status(), StatusCode::OK);
                let _ = r.bytes().await.unwrap();
                lats.push(ts.elapsed().as_secs_f64() * 1000.0);
            }
            lats
        }));
    }
    let mut z_lats = Vec::with_capacity(z_total);
    for t in z_tasks {
        z_lats.extend(t.await.unwrap());
    }
    let z_rps = (z_total as f64) / tz.elapsed().as_secs_f64();
    z_lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let z_p50 = z_lats[z_lats.len() / 2];
    let z_p95 = z_lats[(z_lats.len() * 95) / 100];
    eprintln!(
        "[bench-0ms-mock] seq_p50={z_seq_p50:.2}ms | conc32_rps={z_rps:.1} req/s, p50={z_p50:.2}ms, p95={z_p95:.2}ms"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_backpressure_no_premature_flush_under_gated_gpu() {
    // Models real Dual-RTX-2060 Python workers (`w.get_gate()` FIFO lock):
    // single forward = 10ms, batch-16 forward = 45ms, microbatch_ms = 1.5ms.
    // Without worker-pull backpressure, 1.5ms timers would prematurely flush tiny 1-3 item
    // batches into `gpu_gate`, spiking `peak_active_http` to 8-16 and p95 latency to >400ms.
    let w0 = Arc::new(MockWorkerState {
        worker_id: 0,
        single_delay: Duration::from_millis(10),
        batch_delay: Duration::from_millis(45),
        serialize_gpu: true,
        ..Default::default()
    });
    let w1 = Arc::new(MockWorkerState {
        worker_id: 1,
        single_delay: Duration::from_millis(10),
        batch_delay: Duration::from_millis(45),
        serialize_gpu: true,
        ..Default::default()
    });
    let (url0, _stop0) = spawn_mock_worker(Arc::clone(&w0)).await;
    let (url1, _stop1) = spawn_mock_worker(Arc::clone(&w1)).await;

    let cfg = GatewayConfig {
        workers: vec![url0, url1],
        microbatch_ms: 1.5,
        max_batch: 16,
        max_concurrent: 128,
        ..Default::default()
    };
    let (gw_url, gw_state, _stop_gw) = spawn_gateway(cfg).await;
    let client = reqwest::Client::builder()
        .tcp_nodelay(true)
        .no_proxy()
        .pool_max_idle_per_host(64)
        .build()
        .unwrap();

    // Concurrency = 32 clients × 4 rounds = 128 requests, with slight staggered arrival jitter
    // (0..4ms) to reproduce real threaded/async client bursts while GPUs are mid-forward-pass.
    let conc = 32usize;
    let rounds = 4usize;
    let total_reqs = conc * rounds;
    let t_start = Instant::now();
    let mut tasks = Vec::with_capacity(conc);
    for cid in 0..conc {
        let c = client.clone();
        let u = format!("{gw_url}/v1/systemone");
        tasks.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_micros((cid as u64) * 150)).await;
            let mut lats = Vec::with_capacity(rounds);
            for r in 0..rounds {
                let ts = Instant::now();
                let state_str = format!(
                    "Please refund duplicate subscription charge client={cid} round={r}"
                );
                let resp = c
                    .post(&u)
                    .json(&json!({
                        "state": state_str,
                        "questions": sample_questions()
                    }))
                    .send()
                    .await
                    .unwrap();
                assert_eq!(resp.status(), StatusCode::OK);
                let body: Value = resp.json().await.unwrap();
                assert_eq!(body["answers"]["dept"]["echo_state"], state_str);
                lats.push(ts.elapsed().as_secs_f64() * 1000.0);
            }
            lats
        }));
    }

    let mut all_lats = Vec::with_capacity(total_reqs);
    for t in tasks {
        all_lats.extend(t.await.unwrap());
    }
    let elapsed_s = t_start.elapsed().as_secs_f64();
    all_lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = all_lats[all_lats.len() / 2];
    let p95 = all_lats[(all_lats.len() * 95) / 100];
    let rps = (total_reqs as f64) / elapsed_s;

    let peak0 = w0.peak_active_http.load(Ordering::Acquire);
    let peak1 = w1.peak_active_http.load(Ordering::Acquire);
    let batches = gw_state.batcher.stats.coalesced_batches.load(Ordering::Relaxed);
    let items = gw_state.batcher.stats.coalesced_items.load(Ordering::Relaxed);
    let avg_batch = (items as f64) / (batches.max(1) as f64);

    eprintln!(
        "[gated-45ms-gpu] conc32x4: rps={rps:.1} req/s, p50={p50:.1}ms, p95={p95:.1}ms | batches={batches} items={items} avg_batch={avg_batch:.1} | peak_worker_inflight=({peak0}, {peak1})"
    );

    assert!(
        peak0 <= 2 && peak1 <= 2,
        "per-worker in-flight must never exceed 2 (1 active + 1 pre-staged full batch), got ({peak0}, {peak1})"
    );
    assert!(
        avg_batch >= 10.0,
        "expected large coalesced batches under backpressure, got avg_batch={avg_batch:.2}"
    );
    assert!(
        p95 < 160.0,
        "expected tight p95 tail latency (<160ms for 45ms GPU batch), got p95={p95:.1}ms"
    );
}
