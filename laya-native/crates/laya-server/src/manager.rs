//! Lazy-loading, LRU-evicting, idle-unloading, zero-downtime `ArcSwap` Model & Multi-LoRA Manager.

use crate::backends::{BackendSlotSpec, SimpleTestTokenizer, instantiate_backend_slots};
use arc_swap::ArcSwap;
use laya_core::{
    AdapterRegistry, CheckpointConfig, HfTokenizer, LayaError, LayaModelWeights, LayaTokenizer,
    LoraAdapter, ModelRunner, PredictOptions, QuantFormat, Result, lang::warmup_language_tables,
    normalise_builtin_model, split_model_and_adapter,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex as AsyncMutex, Notify};

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub struct RunnerSlot {
    pub idx: usize,
    pub device_label: String,
    pub quant: QuantFormat,
    pub is_spillover: bool,
    pub runner: Arc<ModelRunner>,
    pub in_flight: AtomicUsize,
    on_release: Arc<Notify>,
}

pub struct RunnerSlotGuard {
    slot: Arc<RunnerSlot>,
}

impl RunnerSlotGuard {
    pub fn slot(&self) -> &RunnerSlot {
        &self.slot
    }
}

impl Drop for RunnerSlotGuard {
    fn drop(&mut self) {
        let prev = self.slot.in_flight.fetch_sub(1, Ordering::AcqRel);
        if prev <= 2 {
            self.slot.on_release.notify_one();
        }
    }
}

pub struct LoadedCheckpoint {
    pub name: String,
    pub path: PathBuf,
    pub device_summary: String,
    pub quant_summary: String,
    pub slots: Vec<Arc<RunnerSlot>>,
    rr: AtomicUsize,
    pub last_used_ms: AtomicU64,
    pub release_notify: Arc<Notify>,
}

impl LoadedCheckpoint {
    pub fn touch(&self) {
        self.last_used_ms.store(now_epoch_ms(), Ordering::Relaxed);
    }

    pub fn idle_secs(&self) -> f64 {
        let now = now_epoch_ms();
        let last = self.last_used_ms.load(Ordering::Relaxed);
        (now.saturating_sub(last) as f64) / 1000.0
    }

    pub fn memory_bytes(&self) -> u64 {
        self.slots
            .iter()
            .map(|s| s.runner.backend.memory_bytes())
            .sum()
    }

    /// Claim a completely idle (`in_flight == 0 -> 1`) primary (non-spillover) slot first, falling
    /// back to an idle spillover slot (`hybrid` CPU) only when all primary GPU slots are busy.
    pub fn try_claim_idle(&self) -> Option<RunnerSlotGuard> {
        let n = self.slots.len();
        if n == 0 {
            return None;
        }
        let start = self.rr.fetch_add(1, Ordering::Relaxed) % n;
        for pass_spillover in [false, true] {
            for offset in 0..n {
                let s = &self.slots[(start + offset) % n];
                if s.is_spillover != pass_spillover {
                    continue;
                }
                if s.in_flight
                    .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return Some(RunnerSlotGuard {
                        slot: Arc::clone(s),
                    });
                }
            }
        }
        None
    }

    /// Claim up to 1 pre-staged full batch (`in_flight == 1 -> 2`) on any slot.
    pub fn try_claim_prestage_full(&self) -> Option<RunnerSlotGuard> {
        if let Some(idle) = self.try_claim_idle() {
            return Some(idle);
        }
        let n = self.slots.len();
        let start = self.rr.fetch_add(1, Ordering::Relaxed) % n;
        for pass_spillover in [false, true] {
            for offset in 0..n {
                let s = &self.slots[(start + offset) % n];
                if s.is_spillover != pass_spillover {
                    continue;
                }
                if s.in_flight
                    .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return Some(RunnerSlotGuard {
                        slot: Arc::clone(s),
                    });
                }
            }
        }
        None
    }

    pub fn acquire_least_busy(&self) -> RunnerSlotGuard {
        let n = self.slots.len();
        let start = self.rr.fetch_add(1, Ordering::Relaxed) % n;
        let mut best_idx = start;
        let mut best_score = slot_score(&self.slots[start]);
        for offset in 1..n {
            let idx = (start + offset) % n;
            let sc = slot_score(&self.slots[idx]);
            if sc < best_score {
                best_score = sc;
                best_idx = idx;
            }
        }
        self.slots[best_idx].in_flight.fetch_add(1, Ordering::AcqRel);
        RunnerSlotGuard {
            slot: Arc::clone(&self.slots[best_idx]),
        }
    }
}

fn slot_score(s: &RunnerSlot) -> usize {
    let base = s.in_flight.load(Ordering::Acquire) * 2;
    if s.is_spillover { base + 1 } else { base }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCatalogEntry {
    pub name: String,
    pub kind: String,
    pub status: String,
    pub device: Option<String>,
    pub quant: Option<String>,
    pub memory_mb: f64,
    pub idle_secs: Option<f64>,
    pub version: Option<u64>,
    pub rank: Option<usize>,
    pub path: String,
}

#[derive(Debug, Clone)]
pub struct ManagerConfig {
    pub models_dir: Option<PathBuf>,
    pub loras_dir: Option<PathBuf>,
    pub default_device: String,
    pub default_quant: QuantFormat,
    pub threads: Option<usize>,
    pub preload_spec: String,
    pub preload_graceful_if_missing: bool,
    pub lazy_auto_load: bool,
    pub max_loaded: usize,
    pub idle_unload_secs: u64,
    pub unload_on_memory_pressure: bool,
    pub question_cache_size: usize,
    pub default_model: String,
    pub auto_task_detection: bool,
    pub jev_strict: bool,
}

impl Default for ManagerConfig {
    fn default() -> Self {
        Self {
            models_dir: None,
            loras_dir: None,
            default_device: "auto".into(),
            default_quant: QuantFormat::Auto,
            threads: None,
            preload_spec: "multilingual".into(),
            preload_graceful_if_missing: true,
            lazy_auto_load: true,
            max_loaded: 3,
            idle_unload_secs: 0,
            unload_on_memory_pressure: false,
            question_cache_size: 4096,
            default_model: "multilingual".into(),
            auto_task_detection: false,
            jev_strict: false,
        }
    }
}

pub struct ModelManager {
    pub cfg: ManagerConfig,
    discovered_checkpoints: AsyncMutex<HashMap<String, PathBuf>>,
    discovered_loras: AsyncMutex<HashMap<String, PathBuf>>,
    loaded: ArcSwap<HashMap<String, Arc<LoadedCheckpoint>>>,
    pub adapters: AdapterRegistry,
    load_lock: AsyncMutex<()>,
    pub global_release_notify: Arc<Notify>,
}

impl ModelManager {
    pub async fn new(cfg: ManagerConfig) -> Result<Arc<Self>> {
        warmup_language_tables();
        let ckpts = discover_checkpoints(cfg.models_dir.as_deref());
        let loras = discover_loras(cfg.loras_dir.as_deref(), cfg.models_dir.as_deref());

        let mgr = Arc::new(Self {
            cfg,
            discovered_checkpoints: AsyncMutex::new(ckpts),
            discovered_loras: AsyncMutex::new(loras),
            loaded: ArcSwap::from_pointee(HashMap::new()),
            adapters: AdapterRegistry::new(),
            load_lock: AsyncMutex::new(()),
            global_release_notify: Arc::new(Notify::new()),
        });

        mgr.apply_startup_preload().await?;
        mgr.spawn_idle_reaper_if_enabled();
        Ok(mgr)
    }

    async fn apply_startup_preload(self: &Arc<Self>) -> Result<()> {
        let raw = self.cfg.preload_spec.trim().to_ascii_lowercase();
        if raw.is_empty() || matches!(raw.as_str(), "none" | "0" | "false" | "off" | "lazy") {
            return Ok(());
        }
        let names: Vec<String> = if matches!(raw.as_str(), "all" | "1" | "true" | "on") {
            let disc = self.discovered_checkpoints.lock().await;
            let mut keys: Vec<String> = disc.keys().cloned().collect();
            keys.sort();
            keys
        } else {
            self.cfg
                .preload_spec
                .split(',')
                .map(|s| {
                    let t = s.trim();
                    normalise_builtin_model(t).unwrap_or(t).to_string()
                })
                .filter(|s| !s.is_empty())
                .collect()
        };

        for name in names {
            let exists = {
                let disc = self.discovered_checkpoints.lock().await;
                disc.contains_key(&name)
            };
            if !exists && self.cfg.preload_graceful_if_missing {
                continue;
            }
            self.load_or_reload_model(&name, None, None, None, false)
                .await?;
        }
        Ok(())
    }

    /// Resolve routing with `--lazy-auto-load` awareness: when `lazy_auto_load == false` and the
    /// caller did not explicitly pin a model/task, keep traffic on already-resident `multilingual`
    /// (or the first loaded checkpoint) instead of cold-loading `english` on English text.
    pub fn resolve_route(
        &self,
        state: &Value,
        qids: &[&str],
        explicit_model: Option<&str>,
        task: Option<&str>,
        lang: Option<&str>,
        lang_guess: Option<&str>,
    ) -> laya_core::RouteDecision {
        let mut route = laya_core::route_request(
            state,
            qids,
            explicit_model,
            task,
            lang,
            lang_guess,
            self.cfg.auto_task_detection,
            &self.cfg.default_model,
        );
        let is_explicit = explicit_model.is_some_and(|m| {
            let base = m.split_once(':').map(|(b, _)| b).unwrap_or(m).trim();
            let lower = base.to_ascii_lowercase();
            !lower.is_empty()
                && lower != "auto"
                && lower != laya_core::lang::BUNDLE_REPO
                && !lower.starts_with("jev-")
        }) || task.is_some_and(|t| !t.trim().is_empty());

        if !self.cfg.lazy_auto_load && !is_explicit && self.get_loaded_fast(&route.model).is_none()
        {
            let fallback = if self.get_loaded_fast("multilingual").is_some() {
                Some("multilingual".to_string())
            } else {
                self.loaded_names().into_iter().next()
            };
            if let Some(res_model) = fallback {
                route.reason = format!(
                    "{}; routed to resident '{}' (lazy_auto_load=false)",
                    route.reason, res_model
                );
                route.repo = laya_core::lang::default_repo_for(&res_model);
                route.model = res_model;
            }
        }
        route
    }

    /// Acquire a loaded checkpoint according to `self.cfg.lazy_auto_load`.
    pub async fn acquire_routed_checkpoint(&self, name: &str) -> Result<Arc<LoadedCheckpoint>> {
        let canonical = normalise_builtin_model(name).unwrap_or(name);
        if let Some(hit) = self.get_loaded_fast(canonical) {
            return Ok(hit);
        }
        if !self.cfg.lazy_auto_load {
            return Err(LayaError::Config(format!(
                "model '{canonical}' is not loaded and --lazy-auto-load is false; load it via POST /v1/admin/models/load first"
            )));
        }
        self.load_or_reload_model(canonical, None, None, None, false)
            .await
    }

    fn spawn_idle_reaper_if_enabled(self: &Arc<Self>) {
        let idle_limit = self.cfg.idle_unload_secs;
        let watch_pressure = self.cfg.unload_on_memory_pressure;
        if idle_limit == 0 && !watch_pressure {
            return;
        }
        let weak = Arc::downgrade(self);
        let interval = if idle_limit > 0 {
            Duration::from_secs((idle_limit / 4).clamp(1, 5))
        } else {
            Duration::from_secs(3)
        };
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(interval).await;
                let Some(mgr) = weak.upgrade() else {
                    break;
                };
                if idle_limit > 0 {
                    mgr.reap_idle_models(idle_limit as f64).await;
                }
                if watch_pressure {
                    let level = laya_core::system_memory_pressure_level();
                    if level >= 4 {
                        let evicted = mgr.reap_idle_models(0.0).await;
                        if !evicted.is_empty() {
                            eprintln!(
                                "[laya-server] high memory pressure (CRITICAL, level={level}): unloaded {:?}",
                                evicted
                            );
                        }
                    } else if level >= 2 {
                        let evicted = mgr.reap_idle_models(10.0).await;
                        if !evicted.is_empty() {
                            eprintln!(
                                "[laya-server] elevated memory pressure (WARN, level={level}): unloaded idle {:?}",
                                evicted
                            );
                        }
                    }
                }
            }
        });
    }

    pub async fn reap_idle_models(&self, idle_limit_secs: f64) -> Vec<String> {
        let _guard = self.load_lock.lock().await;
        let cur = self.loaded.load();
        let mut evicted = Vec::new();
        let mut next = (**cur).clone();
        for (name, ckpt) in cur.iter() {
            let busy = ckpt
                .slots
                .iter()
                .any(|s| s.in_flight.load(Ordering::Acquire) > 0);
            if !busy && ckpt.idle_secs() >= idle_limit_secs {
                next.remove(name);
                evicted.push(name.clone());
            }
        }
        if !evicted.is_empty() {
            self.loaded.store(Arc::new(next));
        }
        evicted
    }

    pub fn loaded_names(&self) -> Vec<String> {
        let cur = self.loaded.load();
        let mut names: Vec<String> = cur.keys().cloned().collect();
        names.sort();
        names
    }

    pub fn get_loaded_fast(&self, name: &str) -> Option<Arc<LoadedCheckpoint>> {
        let canonical = normalise_builtin_model(name).unwrap_or(name);
        let ckpt = self.loaded.load().get(canonical).cloned()?;
        ckpt.touch();
        Some(ckpt)
    }

    /// Lazy-load on demand if not resident yet; lock-free `ArcSwap` read when already loaded.
    pub async fn ensure_checkpoint_loaded(&self, name: &str) -> Result<Arc<LoadedCheckpoint>> {
        let canonical = normalise_builtin_model(name).unwrap_or(name);
        if let Some(hit) = self.get_loaded_fast(canonical) {
            return Ok(hit);
        }
        self.load_base_checkpoint(canonical, None, None, None, false)
            .await
    }

    pub async fn ensure_adapter_loaded(&self, full_or_short_name: &str) -> Result<Arc<LoraAdapter>> {
        if let Some(hit) = self.adapters.get(full_or_short_name) {
            return Ok(hit);
        }
        let short = full_or_short_name
            .split_once(':')
            .map(|(_, a)| a)
            .unwrap_or(full_or_short_name);
        if let Some(hit) = self.adapters.get(short) {
            return Ok(hit);
        }
        self.refresh_discovery_locked().await;
        let Some(path) = self.lora_path(full_or_short_name).await else {
            return Err(LayaError::Adapter(format!(
                "unknown LoRA adapter '{full_or_short_name}'"
            )));
        };
        let ver = self.adapters.next_version();
        let key = full_or_short_name.to_string();
        let key_for_build = key.clone();
        let adapter = tokio::task::spawn_blocking(move || {
            LoraAdapter::from_path(key_for_build, path, ver)
        })
        .await
        .map_err(|e| LayaError::Adapter(format!("adapter load task failed: {e}")))??;
        let arc_ad = Arc::new(adapter);
        self.adapters.upsert(key, Arc::clone(&arc_ad));
        Ok(arc_ad)
    }

    async fn shadow_load_and_verify_adapter(
        &self,
        canonical_base: &str,
        adapter_short: &str,
        full_lora_key: &str,
        lora_path: PathBuf,
    ) -> Result<(Arc<LoadedCheckpoint>, Arc<LoraAdapter>)> {
        let ver = self.adapters.next_version();
        let key_for_build = full_lora_key.to_string();
        let path_for_build = lora_path.clone();
        let ad = tokio::task::spawn_blocking(move || {
            LoraAdapter::from_path(key_for_build, path_for_build, ver)
        })
        .await
        .map_err(|e| LayaError::Adapter(format!("join error: {e}")))??;

        let ckpt = self.ensure_checkpoint_loaded(canonical_base).await?;

        // 1-pass finite sanity check with the shadow LoRA BEFORE publishing to `self.adapters`!
        let guard = ckpt.acquire_least_busy();
        let runner = Arc::clone(&guard.slot().runner);
        let arc_ad = Arc::new(ad);
        let ad_for_sanity = Arc::clone(&arc_ad);
        let sanity_ok = tokio::task::spawn_blocking(move || -> Result<bool> {
            let res = runner.predict_single(
                &json!("Sanity check state"),
                &json!({
                    "ok": {
                        "type": "choice",
                        "instructions": "Sanity check?",
                        "criteria": {"yes": null, "no": null}
                    }
                }),
                Some(&ad_for_sanity),
                &PredictOptions::default(),
            )?;
            drop(guard);
            Ok(res
                .get("answers")
                .and_then(|a| a.get("ok"))
                .and_then(|o| o.get("answer_confidence"))
                .and_then(|v| v.as_f64())
                .is_some_and(f64::is_finite))
        })
        .await
        .map_err(|e| LayaError::Adapter(format!("LoRA sanity check join error: {e}")))??;

        if !sanity_ok {
            return Err(LayaError::Adapter(format!(
                "1-pass finite sanity check failed for LoRA '{}' ({})",
                full_lora_key,
                lora_path.display()
            )));
        }

        self.adapters.upsert(full_lora_key, Arc::clone(&arc_ad));
        if self.adapters.get(adapter_short).is_some() {
            self.adapters.upsert(adapter_short, Arc::clone(&arc_ad));
        }
        Ok((ckpt, arc_ad))
    }

    /// Load or shadow-reload a checkpoint (or `base:lora` spec) with a 1-pass finite sanity check
    /// BEFORE atomic `ArcSwap` publication so corrupt weights never disrupt live traffic.
    pub async fn load_or_reload_model(
        &self,
        model_spec: &str,
        device_override: Option<&str>,
        quant_override: Option<QuantFormat>,
        explicit_path: Option<&Path>,
        force_reload: bool,
    ) -> Result<Arc<LoadedCheckpoint>> {
        let (base_opt, adapter_opt) = split_model_and_adapter(model_spec);
        let base_raw = base_opt.ok_or_else(|| LayaError::Config("empty model name".into()))?;
        let canonical = normalise_builtin_model(base_raw)
            .unwrap_or(base_raw)
            .to_string();

        if let Some(adapter_name) = adapter_opt {
            let full_lora_key = format!("{canonical}:{adapter_name}");
            if let Some(p) = explicit_path {
                let p_buf = p.to_path_buf();
                let (ckpt, _) = self
                    .shadow_load_and_verify_adapter(&canonical, adapter_name, &full_lora_key, p_buf.clone())
                    .await?;
                self.discovered_loras
                    .lock()
                    .await
                    .insert(full_lora_key, p_buf);
                return Ok(ckpt);
            }
            if force_reload {
                self.refresh_discovery_locked().await;
                let lora_path = self.lora_path(&full_lora_key).await.ok_or_else(|| {
                    LayaError::Adapter(format!(
                        "unknown LoRA adapter '{full_lora_key}' for hot-reload"
                    ))
                })?;
                let (ckpt, _) = self
                    .shadow_load_and_verify_adapter(&canonical, adapter_name, &full_lora_key, lora_path)
                    .await?;
                return Ok(ckpt);
            }
            let _ = self.ensure_adapter_loaded(&full_lora_key).await?;
            return self.ensure_checkpoint_loaded(&canonical).await;
        }

        self.load_base_checkpoint(
            &canonical,
            device_override,
            quant_override,
            explicit_path,
            force_reload,
        )
        .await
    }

    async fn load_base_checkpoint(
        &self,
        canonical: &str,
        device_override: Option<&str>,
        quant_override: Option<QuantFormat>,
        explicit_path: Option<&Path>,
        force_reload: bool,
    ) -> Result<Arc<LoadedCheckpoint>> {
        let canonical = canonical.to_string();

        let _guard = self.load_lock.lock().await;
        if !force_reload
            && device_override.is_none()
            && quant_override.is_none()
            && explicit_path.is_none()
            && let Some(existing) = self.loaded.load().get(&canonical).cloned()
        {
            existing.touch();
            return Ok(existing);
        }

        let ckpt_path = if let Some(p) = explicit_path {
            let pb = p.to_path_buf();
            self.discovered_checkpoints
                .lock()
                .await
                .insert(canonical.clone(), pb.clone());
            pb
        } else {
            self.refresh_discovery_locked().await;
            let disc = self.discovered_checkpoints.lock().await;
            disc.get(&canonical).cloned().ok_or_else(|| {
                LayaError::Config(format!(
                    "checkpoint '{canonical}' not found in models directory {:?}",
                    self.cfg.models_dir
                ))
            })?
        };

        let dev_str = device_override
            .unwrap_or(&self.cfg.default_device)
            .to_string();
        let quant = quant_override.unwrap_or(self.cfg.default_quant);
        let threads = self.cfg.threads;
        let qcache = self.cfg.question_cache_size;
        let release_notify = Arc::clone(&self.global_release_notify);
        let canonical_for_build = canonical.clone();
        let path_for_build = ckpt_path.clone();

        let shadow_ckpt = tokio::task::spawn_blocking(move || -> Result<LoadedCheckpoint> {
            let cfg = Arc::new(CheckpointConfig::from_checkpoint_dir(&path_for_build)?);
            let weights = LayaModelWeights::open_checkpoint_dir(
                &path_for_build,
                &cfg.encoder,
                cfg.agent.head_layers,
            )?;
            let tok: Arc<dyn LayaTokenizer> =
                if path_for_build.join("tokenizer/tokenizer.json").is_file()
                    || path_for_build.join("tokenizer.json").is_file()
                {
                    Arc::new(HfTokenizer::from_checkpoint_dir(&path_for_build)?)
                } else {
                    Arc::new(SimpleTestTokenizer::new())
                };

            let slot_specs: Vec<BackendSlotSpec> =
                instantiate_backend_slots(&cfg, &weights, &dev_str, quant, threads)?;

            let mut dev_labels = Vec::with_capacity(slot_specs.len());
            let mut quant_labels = Vec::with_capacity(slot_specs.len());
            let mut slots = Vec::with_capacity(slot_specs.len());

            for (idx, sp) in slot_specs.into_iter().enumerate() {
                sp.backend.warmup()?;
                dev_labels.push(sp.device_label.clone());
                quant_labels.push(sp.effective_quant.as_str().to_string());
                let runner = Arc::new(ModelRunner::new(
                    &canonical_for_build,
                    Arc::clone(&cfg),
                    Arc::clone(&tok),
                    sp.backend,
                    qcache,
                ));

                // 1-pass finite sanity check before publishing via ArcSwap!
                let sanity_res = runner.predict_single(
                    &json!("Sanity check state"),
                    &json!({
                        "ok": {
                            "type": "choice",
                            "instructions": "Sanity check?",
                            "criteria": {"yes": null, "no": null}
                        }
                    }),
                    None,
                    &PredictOptions::default(),
                )?;
                let prob_ok = sanity_res
                    .get("answers")
                    .and_then(|a| a.get("ok"))
                    .and_then(|o| o.get("answer_confidence"))
                    .and_then(|v| v.as_f64())
                    .is_some_and(f64::is_finite);
                if !prob_ok {
                    return Err(LayaError::Weights(format!(
                        "1-pass finite sanity check failed on '{}'",
                        path_for_build.display()
                    )));
                }

                slots.push(Arc::new(RunnerSlot {
                    idx,
                    device_label: sp.device_label,
                    quant: sp.effective_quant,
                    is_spillover: sp.is_spillover,
                    runner,
                    in_flight: AtomicUsize::new(0),
                    on_release: Arc::clone(&release_notify),
                }));
            }

            quant_labels.dedup();
            Ok(LoadedCheckpoint {
                name: canonical_for_build,
                path: path_for_build,
                device_summary: dev_labels.join(","),
                quant_summary: quant_labels.join(","),
                slots,
                rr: AtomicUsize::new(0),
                last_used_ms: AtomicU64::new(now_epoch_ms()),
                release_notify,
            })
        })
        .await
        .map_err(|e| LayaError::Backend(format!("checkpoint build join error: {e}")))??;

        let arc_ckpt = Arc::new(shadow_ckpt);
        let mut next = (**self.loaded.load()).clone();

        // Enforce `--max-loaded` via LRU eviction when inserting a newly loaded model.
        if !next.contains_key(&canonical) && self.cfg.max_loaded > 0 {
            while next.len() >= self.cfg.max_loaded {
                let lru_key = next
                    .iter()
                    .min_by_key(|(_, c)| c.last_used_ms.load(Ordering::Relaxed))
                    .map(|(k, _)| k.clone());
                if let Some(evict_k) = lru_key {
                    next.remove(&evict_k);
                } else {
                    break;
                }
            }
        }

        next.insert(canonical, Arc::clone(&arc_ckpt));
        self.loaded.store(Arc::new(next));
        Ok(arc_ckpt)
    }

    pub async fn unload_model(&self, model_spec: &str) -> bool {
        let (base_opt, adapter_opt) = split_model_and_adapter(model_spec);
        let Some(base_raw) = base_opt else {
            return false;
        };
        let canonical = normalise_builtin_model(base_raw).unwrap_or(base_raw);
        if let Some(ad) = adapter_opt {
            let full = format!("{canonical}:{ad}");
            return self.adapters.remove(&full) || self.adapters.remove(ad);
        }
        let _guard = self.load_lock.lock().await;
        let cur = self.loaded.load();
        if !cur.contains_key(canonical) {
            return false;
        }
        let mut next = (**cur).clone();
        next.remove(canonical);
        self.loaded.store(Arc::new(next));
        true
    }

    pub async fn reload_all_active(&self) -> Result<Vec<String>> {
        self.refresh_discovery_locked().await;
        let active_names = self.loaded_names();
        let mut reloaded = Vec::new();
        for name in active_names {
            self.load_or_reload_model(&name, None, None, None, true)
                .await?;
            reloaded.push(name);
        }
        for (lora_key, _, _) in self.adapters.list() {
            if let Some(p) = self.lora_path(&lora_key).await {
                let (base_opt, ad_opt) = split_model_and_adapter(&lora_key);
                let canonical_base = base_opt
                    .and_then(normalise_builtin_model)
                    .or(base_opt)
                    .unwrap_or(&self.cfg.default_model);
                let short = ad_opt.unwrap_or(&lora_key);
                let full_key = if ad_opt.is_some() {
                    format!("{canonical_base}:{short}")
                } else {
                    lora_key.clone()
                };
                self.shadow_load_and_verify_adapter(canonical_base, short, &full_key, p)
                    .await?;
                reloaded.push(lora_key);
            }
        }
        Ok(reloaded)
    }

    pub async fn catalog_snapshot(&self) -> Vec<ModelCatalogEntry> {
        self.refresh_discovery_locked().await;
        let disc_ckpts = self.discovered_checkpoints.lock().await.clone();
        let disc_loras = self.discovered_loras.lock().await.clone();
        let loaded_map = self.loaded.load();

        let mut all_ckpt_names: Vec<String> = disc_ckpts.keys().cloned().collect();
        for k in loaded_map.keys() {
            if !all_ckpt_names.contains(k) {
                all_ckpt_names.push(k.clone());
            }
        }
        all_ckpt_names.sort();

        let mut entries = Vec::new();
        for name in all_ckpt_names {
            if let Some(ckpt) = loaded_map.get(&name) {
                entries.push(ModelCatalogEntry {
                    name: name.clone(),
                    kind: "checkpoint".into(),
                    status: "loaded".into(),
                    device: Some(ckpt.device_summary.clone()),
                    quant: Some(ckpt.quant_summary.clone()),
                    memory_mb: ((ckpt.memory_bytes() as f64) / (1024.0 * 1024.0) * 100.0).round()
                        / 100.0,
                    idle_secs: Some((ckpt.idle_secs() * 10.0).round() / 10.0),
                    version: None,
                    rank: None,
                    path: ckpt.path.display().to_string(),
                });
            } else if let Some(p) = disc_ckpts.get(&name) {
                entries.push(ModelCatalogEntry {
                    name,
                    kind: "checkpoint".into(),
                    status: "unloaded".into(),
                    device: None,
                    quant: None,
                    memory_mb: 0.0,
                    idle_secs: None,
                    version: None,
                    rank: None,
                    path: p.display().to_string(),
                });
            }
        }

        let mut lora_keys: Vec<String> = disc_loras.keys().cloned().collect();
        for (k, _, _) in self.adapters.list() {
            if !lora_keys.contains(&k) {
                lora_keys.push(k);
            }
        }
        lora_keys.sort();

        let explicit_qualified_shorts: HashSet<String> = lora_keys
            .iter()
            .filter(|k| k.contains(':'))
            .filter_map(|k| split_model_and_adapter(k).1.map(str::to_string))
            .collect();

        let mut dedup_loras: BTreeMap<String, ModelCatalogEntry> = BTreeMap::new();
        for lk in lora_keys {
            if !lk.contains(':')
                && explicit_qualified_shorts.contains(&lk)
                && self.adapters.get(&lk).is_none()
                && self
                    .adapters
                    .get(&format!("{}:{lk}", self.cfg.default_model))
                    .is_none()
            {
                continue;
            }

            let display_spec = if lk.contains(':') {
                let (b_opt, a_opt) = split_model_and_adapter(&lk);
                let canon_b = b_opt
                    .and_then(normalise_builtin_model)
                    .or(b_opt)
                    .unwrap_or(&self.cfg.default_model);
                format!("{canon_b}:{}", a_opt.unwrap_or(&lk))
            } else {
                format!("{}:{lk}", self.cfg.default_model)
            };
            let short_name = split_model_and_adapter(&display_spec)
                .1
                .unwrap_or(&lk);

            let ad_opt = self
                .adapters
                .get(&display_spec)
                .or_else(|| self.adapters.get(&lk))
                .or_else(|| self.adapters.get(short_name));
            let disk_path_opt = disc_loras
                .get(&display_spec)
                .or_else(|| disc_loras.get(&lk))
                .or_else(|| disc_loras.get(short_name));

            let candidate_opt = if let Some(ad) = ad_opt {
                let p_str = disk_path_opt
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "<in-memory>".into());
                Some(ModelCatalogEntry {
                    name: display_spec.clone(),
                    kind: "lora".into(),
                    status: "loaded".into(),
                    device: Some("shared".into()),
                    quant: Some("fp32".into()),
                    memory_mb: ((ad.memory_bytes() as f64) / (1024.0 * 1024.0) * 100.0).round()
                        / 100.0,
                    idle_secs: Some(0.0),
                    version: Some(ad.version),
                    rank: Some(ad.rank),
                    path: p_str,
                })
            } else {
                disk_path_opt.map(|p| ModelCatalogEntry {
                    name: display_spec.clone(),
                    kind: "lora".into(),
                    status: "unloaded".into(),
                    device: None,
                    quant: None,
                    memory_mb: 0.0,
                    idle_secs: None,
                    version: None,
                    rank: None,
                    path: p.display().to_string(),
                })
            };

            if let Some(candidate) = candidate_opt {
                match dedup_loras.get_mut(&display_spec) {
                    None => {
                        dedup_loras.insert(display_spec, candidate);
                    }
                    Some(existing) => {
                        if existing.status != "loaded" && candidate.status == "loaded" {
                            let mut merged = candidate;
                            if merged.path == "<in-memory>" && existing.path != "<in-memory>" {
                                merged.path = existing.path.clone();
                            }
                            *existing = merged;
                        } else if existing.path == "<in-memory>" && candidate.path != "<in-memory>"
                        {
                            existing.path = candidate.path;
                        }
                    }
                }
            }
        }
        entries.extend(dedup_loras.into_values());

        entries
    }

    pub async fn checkpoint_path(&self, name: &str) -> Option<PathBuf> {
        let canonical = normalise_builtin_model(name).unwrap_or(name);
        if let Some(c) = self.loaded.load().get(canonical) {
            return Some(c.path.clone());
        }
        self.discovered_checkpoints
            .lock()
            .await
            .get(canonical)
            .cloned()
    }

    pub async fn lora_path(&self, name: &str) -> Option<PathBuf> {
        let trimmed = name
            .trim()
            .strip_suffix(".safetensors")
            .or_else(|| name.trim().strip_suffix(".adapter_config.json"))
            .unwrap_or(name.trim());
        let short = trimmed.split_once(':').map(|(_, a)| a).unwrap_or(trimmed);
        let disc = self.discovered_loras.lock().await;
        disc.get(name.trim())
            .or_else(|| disc.get(trimmed))
            .or_else(|| disc.get(short))
            .cloned()
    }

    async fn refresh_discovery_locked(&self) {
        let fresh_ckpts = discover_checkpoints(self.cfg.models_dir.as_deref());
        let mut guard_c = self.discovered_checkpoints.lock().await;
        guard_c.retain(|_, p| is_checkpoint_dir(p));
        for (k, v) in fresh_ckpts {
            guard_c.insert(k, v);
        }
        drop(guard_c);

        let fresh_loras =
            discover_loras(self.cfg.loras_dir.as_deref(), self.cfg.models_dir.as_deref());
        let mut guard_l = self.discovered_loras.lock().await;
        guard_l.retain(|_, p| is_valid_lora_entry(p));
        for (k, v) in fresh_loras {
            guard_l.insert(k, v);
        }
    }

    pub fn health_payload(&self) -> Value {
        let loaded_map = self.loaded.load();
        let mut loaded_names: Vec<String> = loaded_map.keys().cloned().collect();
        loaded_names.sort();

        let mut revisions = serde_json::Map::new();
        let mut ckpt_devs = serde_json::Map::new();
        let mut fallbacks = serde_json::Map::new();

        for name in &loaded_names {
            revisions.insert(name.clone(), Value::Null);
            if let Some(c) = loaded_map.get(name) {
                ckpt_devs.insert(name.clone(), json!(c.device_summary));
            }
            fallbacks.insert(
                name.clone(),
                json!({
                    "count": 0,
                    "last_reason": null,
                }),
            );
        }

        let first_dev = loaded_names
            .first()
            .and_then(|n| loaded_map.get(n))
            .map(|c| c.device_summary.clone());
        let device_is_pref = first_dev.is_none();
        let device = first_dev.unwrap_or_else(|| self.cfg.default_device.clone());

        let mut out = serde_json::Map::new();
        out.insert("status".into(), json!("ok"));
        out.insert("loaded".into(), json!(loaded_names));
        out.insert("revisions".into(), Value::Object(revisions));
        out.insert("device".into(), json!(device));
        out.insert("device_is_preference".into(), json!(device_is_pref));
        out.insert("checkpoint_devices".into(), Value::Object(ckpt_devs));
        out.insert("cpu_fallbacks".into(), Value::Object(fallbacks));
        if self.cfg.idle_unload_secs > 0 {
            out.insert("idle_unload_seconds".into(), json!(self.cfg.idle_unload_secs));
        }
        if self.cfg.unload_on_memory_pressure {
            out.insert("unload_on_memory_pressure".into(), json!(true));
            out.insert(
                "memory_pressure_level".into(),
                json!(laya_core::system_memory_pressure_level()),
            );
        }
        Value::Object(out)
    }
}

fn is_checkpoint_dir(dir: &Path) -> bool {
    dir.join("rl_agent_config.json").is_file()
        && (dir.join("model.safetensors").is_file()
            || dir.join("model.q8_0.layaq").is_file()
            || dir.join("model.q4_0.layaq").is_file())
}

fn is_valid_lora_entry(path: &Path) -> bool {
    if path.is_dir() {
        path.join("adapter_model.safetensors").is_file()
            || path.join("lora.safetensors").is_file()
            || path.join("adapter_config.json").is_file()
    } else {
        path.is_file()
    }
}

pub fn discover_checkpoints(models_dir: Option<&Path>) -> HashMap<String, PathBuf> {
    let mut map = HashMap::new();

    if let Some(root) = models_dir
        && root.is_dir()
    {
        if is_checkpoint_dir(root) {
            let root_name = root
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(normalise_builtin_model)
                .unwrap_or("english");
            map.insert(root_name.to_string(), root.to_path_buf());
        }
        if let Ok(entries) = std::fs::read_dir(root) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir()
                    && is_checkpoint_dir(&p)
                    && let Some(fname) = p.file_name().and_then(|s| s.to_str())
                {
                    let key = normalise_builtin_model(fname)
                        .unwrap_or(fname)
                        .to_string();
                    map.insert(key, p);
                }
            }
        }
    }

    if let Ok(extra_raw) = std::env::var("LAYA_EXTRA_MODELS")
        && !extra_raw.trim().is_empty()
        && let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&extra_raw)
    {
        for (name, val) in obj {
            if let Some(s) = val.as_str() {
                let pb = PathBuf::from(s);
                if pb.is_dir() {
                    map.insert(name, pb);
                }
            }
        }
    }

    map
}

fn adapter_config_is_vision(cfg_path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(cfg_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&txt) else {
        return false;
    };
    val.get("base_model_name_or_path")
        .and_then(Value::as_str)
        .is_some_and(crate::vision::is_vision_base_alias)
}

pub fn discover_loras(loras_dir: Option<&Path>, models_dir: Option<&Path>) -> HashMap<String, PathBuf> {
    let mut out = HashMap::new();
    let candidate = loras_dir
        .map(Path::to_path_buf)
        .or_else(|| models_dir.map(|m| m.join("loras")));
    let Some(root) = candidate else {
        return out;
    };
    if !root.is_dir() {
        return out;
    }
    if let Ok(entries) = std::fs::read_dir(&root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir()
                && (p.join("adapter_model.safetensors").is_file()
                    || p.join("lora.safetensors").is_file()
                    || p.join("adapter_config.json").is_file())
                && !adapter_config_is_vision(&p.join("adapter_config.json"))
                && let Some(stem) = p.file_name().and_then(|s| s.to_str())
            {
                out.insert(stem.to_string(), p);
            } else if p.extension().and_then(|s| s.to_str()) == Some("safetensors")
                && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
            {
                let sib = root.join(format!("{stem}.adapter_config.json"));
                if !adapter_config_is_vision(&sib) {
                    out.insert(stem.to_string(), p);
                }
            } else if let Some(fname) = p.file_name().and_then(|s| s.to_str())
                && let Some(stem) = fname.strip_suffix(".adapter_config.json")
                && !stem.is_empty()
                && !adapter_config_is_vision(&p)
            {
                out.entry(stem.to_string()).or_insert(p);
            }
        }
    }
    out
}
