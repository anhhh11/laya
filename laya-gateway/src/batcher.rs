//! Worker pool with least-busy + round-robin scheduling and per-model worker-pull adaptive
//! micro-batching with strict per-worker backpressure (`in_flight <= 2`).

use crate::language_hint::{names_unpublished_source, resolve_model_hint};
use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use serde::Deserialize;
use serde_json::value::RawValue;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{Notify, oneshot};
use tokio::task::AbortHandle;

pub const COALESCE_MAX_BODY_BYTES: usize = 512 * 1024;
const MAX_STATE_CHARS: usize = 50_000;
const MAX_QUESTIONS: usize = 64;
const MAX_CHOICE_OPTIONS: usize = 100;
const MAX_SCORE_LEVELS: usize = 32;
const MAX_TOTAL_OPTIONS: usize = 512;
const MAX_BATCH_STATES: usize = 64;

static SERVER_TIMING: HeaderName = HeaderName::from_static("server-timing");
static X_INFERENCE_TIME_MS: HeaderName = HeaderName::from_static("x-inference-time-ms");

#[derive(Debug, Clone)]
pub struct UpstreamResponse {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Bytes,
}

pub struct Worker {
    pub idx: usize,
    pub base_url: String,
    pub in_flight: AtomicUsize,
    on_release: Arc<Notify>,
}

pub struct WorkerGuard {
    worker: Arc<Worker>,
}

impl WorkerGuard {
    pub fn worker(&self) -> &Worker {
        &self.worker
    }
}

impl Drop for WorkerGuard {
    fn drop(&mut self) {
        let prev = self.worker.in_flight.fetch_sub(1, Ordering::AcqRel);
        // Wake the adaptive batcher whenever a worker becomes idle (`1 -> 0`) or drops below the
        // pre-stage cap (`2 -> 1`) so waiting coalesced batches dispatch with 0.0 ms idle gap.
        if prev <= 2 {
            self.worker.on_release.notify_one();
        }
    }
}

pub struct WorkerPool {
    workers: Vec<Arc<Worker>>,
    rr: AtomicUsize,
    client: reqwest::Client,
    release_notify: Arc<Notify>,
}

impl WorkerPool {
    pub fn new(worker_urls: Vec<String>, client: reqwest::Client) -> Self {
        let release_notify = Arc::new(Notify::new());
        let workers = worker_urls
            .into_iter()
            .enumerate()
            .map(|(idx, url)| {
                Arc::new(Worker {
                    idx,
                    base_url: url.trim_end_matches('/').to_string(),
                    in_flight: AtomicUsize::new(0),
                    on_release: Arc::clone(&release_notify),
                })
            })
            .collect();
        Self {
            workers,
            rr: AtomicUsize::new(0),
            client,
            release_notify,
        }
    }

    pub fn workers(&self) -> &[Arc<Worker>] {
        &self.workers
    }

    pub fn client(&self) -> &reqwest::Client {
        &self.client
    }

    pub fn release_notify(&self) -> &Arc<Notify> {
        &self.release_notify
    }

    /// Atomically claim a completely idle worker (`in_flight == 0 -> 1`) using round-robin
    /// tie-breaking. Returns `None` when every worker has at least one active forward pass.
    pub fn try_claim_idle(&self) -> Option<WorkerGuard> {
        let n = self.workers.len();
        if n == 0 {
            return None;
        }
        let start = self.rr.fetch_add(1, Ordering::Relaxed) % n;
        for offset in 0..n {
            let w = &self.workers[(start + offset) % n];
            if w.in_flight
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some(WorkerGuard {
                    worker: Arc::clone(w),
                });
            }
        }
        None
    }

    /// Atomically pre-stage one full `max_batch` onto a worker with `in_flight == 1 -> 2` (never
    /// `> 2`), so Python parses/validates the next full batch while the GPU finishes its active
    /// pass without piling up partial batches behind `w.get_gate()`.
    pub fn try_claim_prestage_full(&self) -> Option<WorkerGuard> {
        if let Some(idle) = self.try_claim_idle() {
            return Some(idle);
        }
        let n = self.workers.len();
        if n == 0 {
            return None;
        }
        let start = self.rr.fetch_add(1, Ordering::Relaxed) % n;
        for offset in 0..n {
            let w = &self.workers[(start + offset) % n];
            if w.in_flight
                .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some(WorkerGuard {
                    worker: Arc::clone(w),
                });
            }
        }
        None
    }

    /// Acquire the worker with the fewest in-flight requests, breaking ties via round-robin.
    /// Used for direct passthrough endpoints (`/v1/route`, `/v1/systemone/batch`, non-coalesced).
    pub fn acquire_least_busy(&self) -> WorkerGuard {
        let n = self.workers.len();
        assert!(n > 0, "WorkerPool must have at least one worker");
        if n == 1 {
            self.workers[0].in_flight.fetch_add(1, Ordering::AcqRel);
            return WorkerGuard {
                worker: Arc::clone(&self.workers[0]),
            };
        }
        let start = self.rr.fetch_add(1, Ordering::Relaxed) % n;
        let mut best_idx = start;
        let mut best_load = self.workers[start].in_flight.load(Ordering::Acquire);
        for offset in 1..n {
            let idx = (start + offset) % n;
            let load = self.workers[idx].in_flight.load(Ordering::Acquire);
            if load < best_load {
                best_load = load;
                best_idx = idx;
            }
        }
        self.workers[best_idx]
            .in_flight
            .fetch_add(1, Ordering::AcqRel);
        WorkerGuard {
            worker: Arc::clone(&self.workers[best_idx]),
        }
    }

    /// Forward an HTTP POST with an already-acquired `WorkerGuard`, retrying once on transient
    /// keep-alive/connect transport error.
    pub async fn post_with_guard(
        &self,
        guard: WorkerGuard,
        path: &str,
        content_type: Option<&HeaderValue>,
        authorization: Option<&HeaderValue>,
        body: Bytes,
    ) -> UpstreamResponse {
        let primary_idx = guard.worker().idx;
        let url = format!("{}{}", guard.worker().base_url, path);
        match self
            .send_post_once(&url, content_type, authorization, body.clone())
            .await
        {
            Ok(resp) => {
                drop(guard);
                resp
            }
            Err(err) if err.is_connect() || err.is_request() => {
                drop(guard);
                let retry_worker = if self.workers.len() > 1 {
                    let alt_idx = (primary_idx + 1) % self.workers.len();
                    self.workers[alt_idx]
                        .in_flight
                        .fetch_add(1, Ordering::AcqRel);
                    WorkerGuard {
                        worker: Arc::clone(&self.workers[alt_idx]),
                    }
                } else {
                    self.acquire_least_busy()
                };
                let retry_url = format!("{}{}", retry_worker.worker().base_url, path);
                match self
                    .send_post_once(&retry_url, content_type, authorization, body)
                    .await
                {
                    Ok(resp) => resp,
                    Err(_) => unavailable_upstream_response(),
                }
            }
            Err(_) => unavailable_upstream_response(),
        }
    }

    pub async fn post_least_busy(
        &self,
        path: &str,
        content_type: Option<&HeaderValue>,
        authorization: Option<&HeaderValue>,
        body: Bytes,
    ) -> UpstreamResponse {
        let guard = self.acquire_least_busy();
        self.post_with_guard(guard, path, content_type, authorization, body)
            .await
    }

    pub async fn get_on_worker(
        &self,
        worker_idx: usize,
        path: &str,
        authorization: Option<&HeaderValue>,
        timeout: Option<Duration>,
    ) -> Result<UpstreamResponse, reqwest::Error> {
        let w = &self.workers[worker_idx % self.workers.len()];
        let url = format!("{}{}", w.base_url, path);
        let mut req = self.client.get(&url);
        if let Some(auth) = authorization {
            req = req.header(header::AUTHORIZATION, auth.clone());
        }
        if let Some(t) = timeout {
            req = req.timeout(t);
        }
        let resp = req.send().await?;
        collect_reqwest_response(resp).await
    }

    async fn send_post_once(
        &self,
        url: &str,
        content_type: Option<&HeaderValue>,
        authorization: Option<&HeaderValue>,
        body: Bytes,
    ) -> Result<UpstreamResponse, reqwest::Error> {
        let mut req = self.client.post(url);
        if let Some(ct) = content_type {
            req = req.header(header::CONTENT_TYPE, ct.clone());
        } else {
            req = req.header(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
        }
        if let Some(auth) = authorization {
            req = req.header(header::AUTHORIZATION, auth.clone());
        }
        let resp = req.body(body).send().await?;
        collect_reqwest_response(resp).await
    }
}

async fn collect_reqwest_response(
    resp: reqwest::Response,
) -> Result<UpstreamResponse, reqwest::Error> {
    let status = resp.status();
    let resp_headers = resp.headers();
    let mut headers = HeaderMap::with_capacity(4);
    for name in [
        header::CONTENT_TYPE,
        SERVER_TIMING.clone(),
        X_INFERENCE_TIME_MS.clone(),
        header::RETRY_AFTER,
        header::WWW_AUTHENTICATE,
    ] {
        if let Some(val) = resp_headers.get(&name) {
            headers.insert(name, val.clone());
        }
    }
    let body = resp.bytes().await?;
    Ok(UpstreamResponse {
        status,
        headers,
        body,
    })
}

fn unavailable_upstream_response() -> UpstreamResponse {
    let mut headers = HeaderMap::with_capacity(2);
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    UpstreamResponse {
        status: StatusCode::SERVICE_UNAVAILABLE,
        headers,
        body: Bytes::from_static(b"{\"detail\":\"backend worker unavailable\"}"),
    }
}

#[derive(Debug, Default)]
pub struct BatcherStats {
    pub fastpath_singles: AtomicU64,
    pub passthrough_singles: AtomicU64,
    pub coalesced_batches: AtomicU64,
    pub coalesced_items: AtomicU64,
    pub fallback_batches: AtomicU64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BatchGroupKey {
    model_hint: String,
    questions_compact: String,
    controls_key: String,
    auth_bytes: Option<Bytes>,
}

struct PendingItem {
    raw_body: Bytes,
    state_json: String,
    content_type: Option<HeaderValue>,
    tx: oneshot::Sender<UpstreamResponse>,
}

struct QueuedGroup {
    id: u64,
    questions_json: String,
    controls_json_tail: String,
    auth_header: Option<HeaderValue>,
    items: VecDeque<PendingItem>,
    ready_partial: bool,
    timer_epoch: u64,
    timer_abort: Option<AbortHandle>,
}

struct DispatchedSlice {
    guard: WorkerGuard,
    questions_json: String,
    controls_json_tail: String,
    auth_header: Option<HeaderValue>,
    items: Vec<PendingItem>,
}

#[derive(Default)]
struct SchedulerState {
    groups: HashMap<BatchGroupKey, QueuedGroup>,
    next_id: u64,
}

#[derive(Deserialize)]
struct BatchEnvelope<'a> {
    #[serde(borrow)]
    results: Vec<&'a RawValue>,
}

pub struct AdaptiveBatcher {
    pool: Arc<WorkerPool>,
    microbatch_window: Duration,
    max_batch: usize,
    max_token_budget: i64,
    auto_task_detection: bool,
    default_model: String,
    sched: Mutex<SchedulerState>,
    pump_started: AtomicUsize,
    pub stats: BatcherStats,
}

impl AdaptiveBatcher {
    pub fn new(
        pool: Arc<WorkerPool>,
        microbatch_ms: f64,
        max_batch: usize,
        max_token_budget: i64,
        auto_task_detection: bool,
        default_model: String,
    ) -> Arc<Self> {
        let clamped_batch = max_batch.clamp(1, MAX_BATCH_STATES);
        let window = if microbatch_ms > 0.0 && microbatch_ms.is_finite() {
            Duration::from_secs_f64(microbatch_ms / 1000.0)
        } else {
            Duration::ZERO
        };
        Arc::new(Self {
            pool,
            microbatch_window: window,
            max_batch: clamped_batch,
            max_token_budget,
            auto_task_detection,
            default_model,
            sched: Mutex::new(SchedulerState {
                groups: HashMap::new(),
                next_id: 1,
            }),
            pump_started: AtomicUsize::new(0),
            stats: BatcherStats::default(),
        })
    }

    fn ensure_pump_task(self: &Arc<Self>) {
        if self
            .pump_started
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let this = Arc::clone(self);
            tokio::spawn(async move {
                loop {
                    this.drain_dispatchable();
                    this.pool.release_notify().notified().await;
                }
            });
        }
    }

    fn arm_group_timer(
        self: &Arc<Self>,
        group: &mut QueuedGroup,
        key: BatchGroupKey,
    ) {
        if let Some(prev) = group.timer_abort.take() {
            prev.abort();
        }
        group.ready_partial = false;
        group.timer_epoch = group.timer_epoch.wrapping_add(1);
        let expected_epoch = group.timer_epoch;
        let expected_id = group.id;
        let window = self.microbatch_window;
        let this = Arc::clone(self);
        let join = tokio::spawn(async move {
            tokio::time::sleep(window).await;
            let mut became_ready = false;
            {
                let mut sched = this.sched.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(g) = sched.groups.get_mut(&key)
                    && g.id == expected_id
                    && g.timer_epoch == expected_epoch
                {
                    g.ready_partial = true;
                    g.timer_abort = None;
                    became_ready = true;
                }
            }
            if became_ready {
                // Only dispatches a partial batch if a worker is currently IDLE (`in_flight == 0`);
                // if all workers are busy (`in_flight >= 1`), items stay in `QueuedGroup` so
                // subsequent arrivals keep coalescing until a worker finishes (`release_notify`).
                this.drain_dispatchable();
            }
        });
        group.timer_abort = Some(join.abort_handle());
    }

    /// Pop and spawn as many ready slices as current worker capacity allows:
    /// - Any ready group (`items.len() >= max_batch || ready_partial`) onto an IDLE worker (`0 -> 1`).
    /// - Only a FULL batch (`items.len() >= max_batch`) pre-staged onto a 1-busy worker (`1 -> 2`).
    /// Never pushes a worker above `in_flight == 2`, and never flushes a partial batch onto a busy worker.
    fn drain_dispatchable(self: &Arc<Self>) {
        loop {
            let slice_opt: Option<DispatchedSlice> = {
                let mut sched = self.sched.lock().unwrap_or_else(|e| e.into_inner());

                // Prune disconnected callers before inspecting readiness or claiming a worker.
                let mut empty_keys: Vec<BatchGroupKey> = Vec::new();
                for (k, g) in sched.groups.iter_mut() {
                    g.items.retain(|item| !item.tx.is_closed());
                    if g.items.is_empty() {
                        if let Some(abort) = g.timer_abort.take() {
                            abort.abort();
                        }
                        empty_keys.push(k.clone());
                    }
                }
                for k in empty_keys {
                    sched.groups.remove(&k);
                }

                if sched.groups.is_empty() {
                    break;
                }

                // 1. Check oldest group eligible for an IDLE worker (`in_flight == 0 -> 1`).
                let best_for_idle: Option<BatchGroupKey> = sched
                    .groups
                    .iter()
                    .filter(|(_, g)| g.items.len() >= self.max_batch || g.ready_partial)
                    .min_by_key(|(_, g)| g.id)
                    .map(|(k, _)| k.clone());

                let mut chosen: Option<(BatchGroupKey, WorkerGuard)> = None;
                if let Some(key) = best_for_idle
                    && let Some(guard) = self.pool.try_claim_idle()
                {
                    chosen = Some((key, guard));
                }

                // 2. If no idle worker is free, pre-stage ONLY a FULL `max_batch` (`1 -> 2`).
                if chosen.is_none() {
                    let best_full: Option<BatchGroupKey> = sched
                        .groups
                        .iter()
                        .filter(|(_, g)| g.items.len() >= self.max_batch)
                        .min_by_key(|(_, g)| g.id)
                        .map(|(k, _)| k.clone());

                    if let Some(key) = best_full
                        && let Some(guard) = self.pool.try_claim_prestage_full()
                    {
                        chosen = Some((key, guard));
                    }
                }

                let Some((chosen_key, guard)) = chosen else {
                    break;
                };

                let next_id = sched.next_id;
                sched.next_id = sched.next_id.wrapping_add(1);

                let group = sched.groups.get_mut(&chosen_key).unwrap();
                let take_n = group.items.len().min(self.max_batch);
                let items: Vec<PendingItem> = group.items.drain(..take_n).collect();
                let questions_json = group.questions_json.clone();
                let controls_json_tail = group.controls_json_tail.clone();
                let auth_header = group.auth_header.clone();

                if group.items.is_empty() {
                    if let Some(abort) = group.timer_abort.take() {
                        abort.abort();
                    }
                    sched.groups.remove(&chosen_key);
                } else {
                    // Advance FIFO id so remaining items round-robin fairly across active models.
                    group.id = next_id;
                    if group.items.len() < self.max_batch {
                        // Arm a fresh coalescing window for the leftover tail so it collects
                        // newly arriving siblings rather than immediately flushing as a tiny batch.
                        self.arm_group_timer(group, chosen_key);
                    }
                }

                Some(DispatchedSlice {
                    guard,
                    questions_json,
                    controls_json_tail,
                    auth_header,
                    items,
                })
            };

            let Some(slice) = slice_opt else {
                break;
            };

            let this = Arc::clone(self);
            tokio::spawn(async move {
                this.execute_slice(slice).await;
            });
        }
    }

    pub async fn handle_systemone(
        self: &Arc<Self>,
        content_type: Option<HeaderValue>,
        authorization: Option<HeaderValue>,
        raw_body: Bytes,
    ) -> UpstreamResponse {
        if self.microbatch_window.is_zero() || self.max_batch <= 1 {
            self.stats
                .passthrough_singles
                .fetch_add(1, Ordering::Relaxed);
            return self
                .pool
                .post_least_busy(
                    "/v1/systemone",
                    content_type.as_ref(),
                    authorization.as_ref(),
                    raw_body,
                )
                .await;
        }

        self.ensure_pump_task();

        let auth_bytes = authorization
            .as_ref()
            .map(|h| Bytes::copy_from_slice(h.as_bytes()));

        let Some(candidate) = self.inspect_coalesceable(&raw_body, auth_bytes) else {
            self.stats
                .passthrough_singles
                .fetch_add(1, Ordering::Relaxed);
            return self
                .pool
                .post_least_busy(
                    "/v1/systemone",
                    content_type.as_ref(),
                    authorization.as_ref(),
                    raw_body,
                )
                .await;
        };

        let (tx, rx) = oneshot::channel::<UpstreamResponse>();
        let mut immediate_idle_guard: Option<(WorkerGuard, Option<HeaderValue>)> = None;
        let mut hit_full_batch = false;

        {
            let mut sched = self.sched.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(group) = sched.groups.get_mut(&candidate.key) {
                group.items.push_back(PendingItem {
                    raw_body: raw_body.clone(),
                    state_json: candidate.state_json,
                    content_type,
                    tx,
                });
                if group.items.len() >= self.max_batch {
                    hit_full_batch = true;
                }
            } else if let Some(guard) = self.pool.try_claim_idle() {
                // Zero-wait uncontended fast path: an idle worker (`in_flight == 0 -> 1`) is free
                // AND no queued batch exists for this group -> 0.0 ms sleep!
                immediate_idle_guard = Some((guard, content_type));
            } else {
                let id = sched.next_id;
                sched.next_id = sched.next_id.wrapping_add(1);
                let mut items = VecDeque::with_capacity(self.max_batch);
                items.push_back(PendingItem {
                    raw_body: raw_body.clone(),
                    state_json: candidate.state_json,
                    content_type,
                    tx,
                });
                let mut group = QueuedGroup {
                    id,
                    questions_json: candidate.questions_json,
                    controls_json_tail: candidate.controls_json_tail,
                    auth_header: authorization.clone(),
                    items,
                    ready_partial: false,
                    timer_epoch: 0,
                    timer_abort: None,
                };
                self.arm_group_timer(&mut group, candidate.key.clone());
                sched.groups.insert(candidate.key, group);
            }
        }

        if let Some((guard, ct)) = immediate_idle_guard {
            self.stats.fastpath_singles.fetch_add(1, Ordering::Relaxed);
            return self
                .pool
                .post_with_guard(
                    guard,
                    "/v1/systemone",
                    ct.as_ref(),
                    authorization.as_ref(),
                    raw_body,
                )
                .await;
        }

        if hit_full_batch {
            self.drain_dispatchable();
        }

        rx.await.unwrap_or_else(|_| unavailable_upstream_response())
    }

    async fn execute_slice(self: &Arc<Self>, slice: DispatchedSlice) {
        let DispatchedSlice {
            guard,
            questions_json,
            controls_json_tail,
            auth_header,
            items,
        } = slice;

        let mut live_items: Vec<PendingItem> = items
            .into_iter()
            .filter(|item| !item.tx.is_closed())
            .collect();

        if live_items.is_empty() {
            drop(guard);
            return;
        }

        if live_items.len() == 1 {
            let item = live_items.pop().unwrap();
            self.stats.fastpath_singles.fetch_add(1, Ordering::Relaxed);
            let resp = self
                .pool
                .post_with_guard(
                    guard,
                    "/v1/systemone",
                    item.content_type.as_ref(),
                    auth_header.as_ref(),
                    item.raw_body,
                )
                .await;
            let _ = item.tx.send(resp);
            return;
        }

        let item_count = live_items.len();
        let batch_payload = build_batch_payload(&live_items, &questions_json, &controls_json_tail);

        let batch_resp = self
            .pool
            .post_with_guard(
                guard,
                "/v1/systemone/batch",
                None,
                auth_header.as_ref(),
                batch_payload,
            )
            .await;

        if batch_resp.status == StatusCode::OK
            && let Ok(resp_str) = std::str::from_utf8(&batch_resp.body)
            && let Ok(envelope) = serde_json::from_str::<BatchEnvelope<'_>>(resp_str)
            && envelope.results.len() == item_count
        {
            self.stats.coalesced_batches.fetch_add(1, Ordering::Relaxed);
            self.stats
                .coalesced_items
                .fetch_add(item_count as u64, Ordering::Relaxed);

            let mut shared_headers = HeaderMap::with_capacity(3);
            shared_headers.insert(
                header::CONTENT_TYPE,
                batch_resp
                    .headers
                    .get(header::CONTENT_TYPE)
                    .cloned()
                    .unwrap_or_else(|| HeaderValue::from_static("application/json")),
            );
            if let Some(st) = batch_resp.headers.get(&SERVER_TIMING) {
                shared_headers.insert(SERVER_TIMING.clone(), st.clone());
            }
            if let Some(xi) = batch_resp.headers.get(&X_INFERENCE_TIME_MS) {
                shared_headers.insert(X_INFERENCE_TIME_MS.clone(), xi.clone());
            }

            for (item, raw_res) in live_items.into_iter().zip(envelope.results) {
                let single_body = batch_resp.body.slice_ref(raw_res.get().as_bytes());
                let _ = item.tx.send(UpstreamResponse {
                    status: StatusCode::OK,
                    headers: shared_headers.clone(),
                    body: single_body,
                });
            }
            return;
        }

        // Strict error isolation fallback: replay each item individually to `/v1/systemone` so
        // healthy siblings get their exact 200 response and any invalid item gets its exact 4xx.
        self.stats.fallback_batches.fetch_add(1, Ordering::Relaxed);
        let mut handles = Vec::with_capacity(live_items.len());
        for item in live_items {
            if item.tx.is_closed() {
                continue;
            }
            let pool = Arc::clone(&self.pool);
            let auth = auth_header.clone();
            handles.push(tokio::spawn(async move {
                let resp = pool
                    .post_least_busy(
                        "/v1/systemone",
                        item.content_type.as_ref(),
                        auth.as_ref(),
                        item.raw_body,
                    )
                    .await;
                let _ = item.tx.send(resp);
            }));
        }
        for h in handles {
            let _ = h.await;
        }
    }

    fn inspect_coalesceable(
        &self,
        raw_body: &Bytes,
        auth_bytes: Option<Bytes>,
    ) -> Option<CoalesceCandidate> {
        if raw_body.is_empty() || raw_body.len() > COALESCE_MAX_BODY_BYTES {
            return None;
        }
        if contains_surrogate_escape(raw_body) {
            return None;
        }
        let body_str = std::str::from_utf8(raw_body).ok()?;
        let top_map: HashMap<&str, &RawValue> = serde_json::from_str(body_str).ok()?;

        for &key in top_map.keys() {
            if !matches!(
                key,
                "state"
                    | "questions"
                    | "model"
                    | "max_len"
                    | "head_max_len"
                    | "task"
                    | "lang"
                    | "lang_guess"
                    | "min_confidence"
            ) {
                return None;
            }
        }

        let state_raw = top_map.get("state")?.get().trim();
        if state_raw.is_empty() || state_raw == "null" || state_raw.len() > MAX_STATE_CHARS {
            return None;
        }
        let state_val: serde_json::Value = serde_json::from_str(state_raw).ok()?;
        if state_val.is_null() {
            return None;
        }
        if let serde_json::Value::String(ref s) = state_val
            && s.chars().count() > MAX_STATE_CHARS
        {
            return None;
        }

        let questions_raw = top_map.get("questions")?.get().trim();
        if !questions_raw.starts_with('{') {
            return None;
        }
        let questions_val: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(questions_raw).ok()?;
        if questions_val.is_empty() || questions_val.len() > MAX_QUESTIONS {
            return None;
        }

        let mut total_options = 0usize;
        let mut question_ids: Vec<&str> = Vec::with_capacity(questions_val.len());
        for (qid, qval) in &questions_val {
            question_ids.push(qid.as_str());
            let qobj = qval.as_object()?;
            let qtype = qobj.get("type").and_then(|v| v.as_str())?;
            match qtype {
                "choice" => {
                    let crit = qobj.get("criteria")?;
                    let count = match crit {
                        serde_json::Value::Object(m) => m.len(),
                        serde_json::Value::Array(a) => a.len(),
                        _ => return None,
                    };
                    if count == 0 || count > MAX_CHOICE_OPTIONS {
                        return None;
                    }
                    total_options += count;
                }
                "score" => {
                    let crit = qobj.get("criteria")?.as_array()?;
                    if crit.is_empty()
                        || crit.len() > MAX_SCORE_LEVELS
                        || crit.iter().any(|v| v.is_null())
                    {
                        return None;
                    }
                    total_options += crit.len();
                }
                "noul" => {}
                _ => return None,
            }
        }
        if total_options > MAX_TOTAL_OPTIONS {
            return None;
        }

        let model_opt = parse_optional_string(&top_map, "model")?;
        if let Some(ref m) = model_opt
            && names_unpublished_source(m)
        {
            return None;
        }
        let max_len_opt = parse_optional_budget(&top_map, "max_len", self.max_token_budget)?;
        let head_max_len_opt =
            parse_optional_budget(&top_map, "head_max_len", self.max_token_budget)?;
        let task_opt = parse_optional_string(&top_map, "task")?;
        let lang_opt = parse_optional_string(&top_map, "lang")?;
        let lang_guess_opt = parse_optional_string(&top_map, "lang_guess")?;
        let min_conf_compact_opt = parse_optional_min_confidence(&top_map)?;

        let mut controls_tail = String::new();
        if let Some(ref m) = model_opt {
            controls_tail.push_str(",\"model\":");
            controls_tail.push_str(&serde_json::to_string(m).ok()?);
        }
        if let Some(ml) = max_len_opt {
            controls_tail.push_str(&format!(",\"max_len\":{ml}"));
        }
        if let Some(hml) = head_max_len_opt {
            controls_tail.push_str(&format!(",\"head_max_len\":{hml}"));
        }
        if let Some(ref t) = task_opt {
            controls_tail.push_str(",\"task\":");
            controls_tail.push_str(&serde_json::to_string(t).ok()?);
        }
        if let Some(ref l) = lang_opt {
            controls_tail.push_str(",\"lang\":");
            controls_tail.push_str(&serde_json::to_string(l).ok()?);
        }
        if let Some(ref lg) = lang_guess_opt {
            controls_tail.push_str(",\"lang_guess\":");
            controls_tail.push_str(&serde_json::to_string(lg).ok()?);
        }
        if let Some(ref mc) = min_conf_compact_opt {
            controls_tail.push_str(",\"min_confidence\":");
            controls_tail.push_str(mc);
        }

        let model_hint = resolve_model_hint(
            model_opt.as_deref(),
            task_opt.as_deref(),
            lang_opt.as_deref(),
            lang_guess_opt.as_deref(),
            &question_ids,
            &state_val,
            self.auto_task_detection,
            &self.default_model,
        );

        let questions_compact = compact_json_whitespace(questions_raw);

        Some(CoalesceCandidate {
            key: BatchGroupKey {
                model_hint,
                questions_compact,
                controls_key: controls_tail.clone(),
                auth_bytes,
            },
            state_json: state_raw.to_string(),
            questions_json: questions_raw.to_string(),
            controls_json_tail: controls_tail,
        })
    }
}

struct CoalesceCandidate {
    key: BatchGroupKey,
    state_json: String,
    questions_json: String,
    controls_json_tail: String,
}

fn build_batch_payload(
    items: &[PendingItem],
    questions_json: &str,
    controls_json_tail: &str,
) -> Bytes {
    let states_len: usize = items.iter().map(|i| i.state_json.len() + 1).sum();
    let cap = 32 + states_len + questions_json.len() + controls_json_tail.len();
    let mut buf = Vec::with_capacity(cap);
    buf.extend_from_slice(b"{\"states\":[");
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            buf.push(b',');
        }
        buf.extend_from_slice(item.state_json.as_bytes());
    }
    buf.extend_from_slice(b"],\"questions\":");
    buf.extend_from_slice(questions_json.as_bytes());
    buf.extend_from_slice(controls_json_tail.as_bytes());
    buf.push(b'}');
    Bytes::from(buf)
}

fn contains_surrogate_escape(bytes: &[u8]) -> bool {
    if bytes.len() < 6 {
        return false;
    }
    let mut i = 0;
    let end = bytes.len() - 5;
    while i < end {
        if bytes[i] == b'\\'
            && bytes[i + 1] == b'u'
            && matches!(bytes[i + 2], b'd' | b'D')
            && matches!(
                bytes[i + 3],
                b'8'..=b'9' | b'a'..=b'f' | b'A'..=b'F'
            )
        {
            return true;
        }
        i += 1;
    }
    false
}

fn compact_json_whitespace(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_str = false;
    let mut escape = false;
    for ch in raw.chars() {
        if in_str {
            out.push(ch);
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
            out.push(ch);
        } else if !matches!(ch, ' ' | '\t' | '\r' | '\n') {
            out.push(ch);
        }
    }
    out
}

fn parse_optional_string(
    map: &HashMap<&str, &RawValue>,
    key: &str,
) -> Option<Option<String>> {
    let Some(raw) = map.get(key) else {
        return Some(None);
    };
    let val: serde_json::Value = serde_json::from_str(raw.get()).ok()?;
    match val {
        serde_json::Value::Null => Some(None),
        serde_json::Value::String(s) => Some(Some(s)),
        _ => None,
    }
}

fn parse_optional_budget(
    map: &HashMap<&str, &RawValue>,
    key: &str,
    cap: i64,
) -> Option<Option<i64>> {
    let Some(raw) = map.get(key) else {
        return Some(None);
    };
    let val: serde_json::Value = serde_json::from_str(raw.get()).ok()?;
    match val {
        serde_json::Value::Null => Some(None),
        serde_json::Value::Number(num) => {
            let n = num.as_i64()?;
            if n >= 1 && n <= cap {
                Some(Some(n))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn parse_optional_min_confidence(
    map: &HashMap<&str, &RawValue>,
) -> Option<Option<String>> {
    let Some(raw) = map.get("min_confidence") else {
        return Some(None);
    };
    let val: serde_json::Value = serde_json::from_str(raw.get()).ok()?;
    match val {
        serde_json::Value::Null => Some(None),
        serde_json::Value::Number(ref num) => {
            let f = num.as_f64()?;
            if f.is_finite() && (0.0..=1.0).contains(&f) {
                Some(Some(compact_json_whitespace(raw.get())))
            } else {
                None
            }
        }
        serde_json::Value::Object(ref obj) => {
            if obj.is_empty() {
                return None;
            }
            for v in obj.values() {
                let f = v.as_f64()?;
                if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                    return None;
                }
            }
            Some(Some(compact_json_whitespace(raw.get())))
        }
        _ => None,
    }
}
