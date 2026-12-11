//! In-process worker-pull adaptive micro-batcher for `laya-server` (`0.0 ms` uncontended fast
//! path + `in_flight <= 2` backpressure coalescing + per-item error isolation).

use crate::manager::{LoadedCheckpoint, ModelManager, RunnerSlotGuard};
use laya_core::{LayaError, LoraAdapter, PredictOptions, Result};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;
use tokio::task::AbortHandle;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct GroupKey {
    model: String,
    adapter: Option<String>,
    questions_compact: String,
    controls_sig: String,
}

struct PendingSingle {
    state: Value,
    tx: oneshot::Sender<Result<(Value, f64)>>,
}

struct QueuedGroup {
    id: u64,
    questions_json: Arc<Value>,
    opts: PredictOptions,
    items: VecDeque<PendingSingle>,
    ready_partial: bool,
    timer_epoch: u64,
    timer_abort: Option<AbortHandle>,
}

#[derive(Default)]
struct SchedulerState {
    groups: HashMap<GroupKey, QueuedGroup>,
    next_id: u64,
}

struct DispatchedWork {
    guard: RunnerSlotGuard,
    adapter: Option<Arc<LoraAdapter>>,
    questions_json: Arc<Value>,
    opts: PredictOptions,
    items: Vec<PendingSingle>,
}

pub struct NativeBatcher {
    pub manager: Arc<ModelManager>,
    pub microbatch_window: Duration,
    pub max_batch: usize,
    sched: Mutex<SchedulerState>,
    pump_started: AtomicUsize,
    pub coalesced_batches: AtomicU64,
    pub coalesced_items: AtomicU64,
}

impl NativeBatcher {
    pub fn new(manager: Arc<ModelManager>, microbatch_ms: f64, max_batch: usize) -> Arc<Self> {
        let window = if microbatch_ms > 0.0 && microbatch_ms.is_finite() {
            Duration::from_secs_f64(microbatch_ms / 1000.0)
        } else {
            Duration::ZERO
        };
        Arc::new(Self {
            manager,
            microbatch_window: window,
            max_batch: max_batch.clamp(1, 64),
            sched: Mutex::new(SchedulerState {
                groups: HashMap::new(),
                next_id: 1,
            }),
            pump_started: AtomicUsize::new(0),
            coalesced_batches: AtomicU64::new(0),
            coalesced_items: AtomicU64::new(0),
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
                    this.manager.global_release_notify.notified().await;
                }
            });
        }
    }

    pub async fn submit_single(
        self: &Arc<Self>,
        state: Value,
        questions_json: Value,
        explicit_model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&str>,
        mut opts: PredictOptions,
    ) -> Result<(Value, f64)> {
        let q_obj = questions_json
            .as_object()
            .ok_or_else(|| LayaError::InvalidQuestion("'questions' must be an object".into()))?;
        let qids: Vec<&str> = q_obj.keys().map(String::as_str).collect();

        let route = self.manager.resolve_route(
            &state,
            &qids,
            explicit_model,
            task,
            lang,
            lang_guess,
        );
        opts.route = Some(route.clone());

        let ckpt = self.manager.acquire_routed_checkpoint(&route.model).await?;
        let adapter_arc = if let Some(ref ad_name) = route.adapter {
            let full_key = format!("{}:{ad_name}", route.model);
            Some(self.manager.ensure_adapter_loaded(&full_key).await?)
        } else {
            None
        };

        if self.microbatch_window.is_zero() || self.max_batch <= 1 {
            return run_single_on_ckpt(&ckpt, state, questions_json, adapter_arc, opts).await;
        }

        self.ensure_pump_task();

        let questions_compact = serde_json::to_string(&questions_json).unwrap_or_default();
        let controls_sig = format!(
            "{:?}:{:?}:{:?}:{:?}:{}",
            opts.max_len,
            opts.head_max_len,
            opts.lang,
            opts.min_confidence.as_ref().map(|m| serde_json::to_string(m).unwrap_or_default()),
            opts.jev_strict
        );
        let key = GroupKey {
            model: route.model.clone(),
            adapter: route.adapter.clone(),
            questions_compact,
            controls_sig,
        };

        let (tx, rx) = oneshot::channel();
        let mut fast_guard: Option<RunnerSlotGuard> = None;
        let mut hit_full = false;

        {
            let mut sched = self.sched.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(group) = sched.groups.get_mut(&key) {
                group.items.push_back(PendingSingle {
                    state: state.clone(),
                    tx,
                });
                if group.items.len() >= self.max_batch {
                    hit_full = true;
                }
            } else if let Some(idle_guard) = ckpt.try_claim_idle() {
                fast_guard = Some(idle_guard);
            } else {
                let id = sched.next_id;
                sched.next_id = sched.next_id.wrapping_add(1);
                let mut items = VecDeque::with_capacity(self.max_batch);
                items.push_back(PendingSingle {
                    state: state.clone(),
                    tx,
                });
                let mut group = QueuedGroup {
                    id,
                    questions_json: Arc::new(questions_json.clone()),
                    opts: opts.clone(),
                    items,
                    ready_partial: false,
                    timer_epoch: 0,
                    timer_abort: None,
                };
                self.arm_timer(&mut group, key.clone());
                sched.groups.insert(key, group);
            }
        }

        if let Some(guard) = fast_guard {
            let t0 = Instant::now();
            let res = tokio::task::spawn_blocking(move || {
                let r = guard.slot().runner.predict_single(
                    &state,
                    &questions_json,
                    adapter_arc.as_deref(),
                    &opts,
                );
                drop(guard);
                r
            })
            .await
            .map_err(|e| LayaError::Backend(format!("join error: {e}")))??;
            return Ok((res, t0.elapsed().as_secs_f64() * 1000.0));
        }

        if hit_full {
            self.drain_dispatchable();
        }

        rx.await
            .map_err(|_| LayaError::Backend("micro-batch channel closed".into()))?
    }

    fn arm_timer(self: &Arc<Self>, group: &mut QueuedGroup, key: GroupKey) {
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
            let mut ready = false;
            {
                let mut sched = this.sched.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(g) = sched.groups.get_mut(&key)
                    && g.id == expected_id
                    && g.timer_epoch == expected_epoch
                {
                    g.ready_partial = true;
                    g.timer_abort = None;
                    ready = true;
                }
            }
            if ready {
                this.drain_dispatchable();
            }
        });
        group.timer_abort = Some(join.abort_handle());
    }

    fn drain_dispatchable(self: &Arc<Self>) {
        loop {
            let work_opt: Option<DispatchedWork> = {
                let mut sched = self.sched.lock().unwrap_or_else(|e| e.into_inner());
                let mut empty = Vec::new();
                for (k, g) in sched.groups.iter_mut() {
                    g.items.retain(|item| !item.tx.is_closed());
                    if g.items.is_empty() {
                        if let Some(ab) = g.timer_abort.take() {
                            ab.abort();
                        }
                        empty.push(k.clone());
                    }
                }
                for k in empty {
                    sched.groups.remove(&k);
                }
                if sched.groups.is_empty() {
                    break;
                }

                // Order candidate groups by FIFO `id`, trying idle (`0 -> 1`) on any ready group,
                // or pre-stage (`1 -> 2`) on full (`>= max_batch`) groups.
                let mut ordered_keys: Vec<(u64, GroupKey, bool, bool)> = sched
                    .groups
                    .iter()
                    .map(|(k, g)| {
                        (
                            g.id,
                            k.clone(),
                            g.items.len() >= self.max_batch,
                            g.ready_partial,
                        )
                    })
                    .collect();
                ordered_keys.sort_by_key(|x| x.0);

                let mut picked: Option<(GroupKey, RunnerSlotGuard)> = None;
                for &(_, ref k, is_full, is_ready) in &ordered_keys {
                    if !(is_full || is_ready) {
                        continue;
                    }
                    if let Some(ckpt) = self.manager.get_loaded_fast(&k.model)
                        && let Some(g) = ckpt.try_claim_idle()
                    {
                        picked = Some((k.clone(), g));
                        break;
                    }
                }
                if picked.is_none() {
                    for &(_, ref k, is_full, _) in &ordered_keys {
                        if !is_full {
                            continue;
                        }
                        if let Some(ckpt) = self.manager.get_loaded_fast(&k.model)
                            && let Some(g) = ckpt.try_claim_prestage_full()
                        {
                            picked = Some((k.clone(), g));
                            break;
                        }
                    }
                }

                let Some((chosen_key, guard)) = picked else {
                    break;
                };

                let next_id = sched.next_id;
                sched.next_id = sched.next_id.wrapping_add(1);

                let group = sched.groups.get_mut(&chosen_key).unwrap();
                let take_n = group.items.len().min(self.max_batch);
                let items: Vec<PendingSingle> = group.items.drain(..take_n).collect();
                let q_json = Arc::clone(&group.questions_json);
                let opts = group.opts.clone();

                let adapter = chosen_key.adapter.as_ref().and_then(|ad_name| {
                    let full = format!("{}:{ad_name}", chosen_key.model);
                    self.manager
                        .adapters
                        .get(&full)
                        .or_else(|| self.manager.adapters.get(ad_name))
                });

                if group.items.is_empty() {
                    if let Some(ab) = group.timer_abort.take() {
                        ab.abort();
                    }
                    sched.groups.remove(&chosen_key);
                } else {
                    group.id = next_id;
                    if group.items.len() < self.max_batch {
                        self.arm_timer(group, chosen_key);
                    }
                }

                Some(DispatchedWork {
                    guard,
                    adapter,
                    questions_json: q_json,
                    opts,
                    items,
                })
            };

            let Some(work) = work_opt else {
                break;
            };
            let this = Arc::clone(self);
            tokio::spawn(async move {
                this.execute_work(work).await;
            });
        }
    }

    async fn execute_work(self: &Arc<Self>, work: DispatchedWork) {
        let DispatchedWork {
            guard,
            adapter,
            questions_json,
            opts,
            items,
        } = work;

        let live: Vec<PendingSingle> = items
            .into_iter()
            .filter(|it| !it.tx.is_closed())
            .collect();
        if live.is_empty() {
            drop(guard);
            return;
        }

        let states: Vec<Value> = live.iter().map(|it| it.state.clone()).collect();
        let count = states.len();
        let runner = Arc::clone(&guard.slot().runner);
        let q_clone = Arc::clone(&questions_json);
        let ad_clone = adapter.clone();
        let opts_clone = opts.clone();

        let t0 = Instant::now();
        let batch_res = tokio::task::spawn_blocking(move || {
            let out = runner.predict_states(&states, &q_clone, ad_clone.as_deref(), &opts_clone);
            drop(guard);
            out
        })
        .await;
        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if let Ok(Ok(results)) = batch_res
            && results.len() == count
        {
            if count > 1 {
                self.coalesced_batches.fetch_add(1, Ordering::Relaxed);
                self.coalesced_items
                    .fetch_add(count as u64, Ordering::Relaxed);
            }
            for (item, res) in live.into_iter().zip(results) {
                let _ = item.tx.send(Ok((res, infer_ms)));
            }
            return;
        }

        // Per-item error isolation fallback
        for item in live {
            if item.tx.is_closed() {
                continue;
            }
            let model_name = opts
                .route
                .as_ref()
                .map(|r| r.model.clone())
                .unwrap_or_else(|| self.manager.cfg.default_model.clone());
            if let Ok(ckpt) = self.manager.acquire_routed_checkpoint(&model_name).await {
                let res = run_single_on_ckpt(
                    &ckpt,
                    item.state,
                    (*questions_json).clone(),
                    adapter.clone(),
                    opts.clone(),
                )
                .await;
                let _ = item.tx.send(res);
            } else {
                let _ = item
                    .tx
                    .send(Err(LayaError::Backend("checkpoint unavailable".into())));
            }
        }
    }
}

async fn run_single_on_ckpt(
    ckpt: &LoadedCheckpoint,
    state: Value,
    questions_json: Value,
    adapter: Option<Arc<LoraAdapter>>,
    opts: PredictOptions,
) -> Result<(Value, f64)> {
    let guard = ckpt.acquire_least_busy();
    let t0 = Instant::now();
    let res = tokio::task::spawn_blocking(move || {
        let out =
            guard
                .slot()
                .runner
                .predict_single(&state, &questions_json, adapter.as_deref(), &opts);
        drop(guard);
        out
    })
    .await
    .map_err(|e| LayaError::Backend(format!("join error: {e}")))??;
    Ok((res, t0.elapsed().as_secs_f64() * 1000.0))
}
