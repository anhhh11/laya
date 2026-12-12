//! Zero-Python native multimodal Vision manager (`NativeVisionManager`) for `laya-server`.
//!
//! Lazily (or eagerly) loads a `SmolVLM-201M` Laya vision checkpoint into `CudaVisionBackend`
//! (FP16 Tensor Core WMMA FlashAttention on NVIDIA CUDA GPUs) or `CpuVisionBackend` (Multi-ISA
//! `Q8_0` / `FP32` SIMD fallback), fetches `http(s)://` image URLs natively via `ureq` (when
//! compiled with `--features download`), decodes inline base64 / data-URI images, and exposes
//! exact `/v1/systemone`, `/v1/systemone/batch`, `/v1/vision/step`, `/v1/vision/health`, and
//! `/v1/admin/models/{load,unload}` support with zero-leak VRAM release on unload.

use laya_core::vision::{
    DEFAULT_VISION_MAX_BYTES, ImageRef, RgbImage, VisionAdapter, VisionBackend, VisionModelRunner,
    VisionTokenizer, VisionWeights, decode_image_bytes, decode_image_inline, extract_vision_refs,
};
use laya_core::{
    LayaError, MinConfidenceSpec, PredictOptions, QuantFormat, Result, split_model_and_adapter,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, RwLock};

const VISION_URL_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone)]
pub struct NativeVisionConfig {
    pub model_dir: PathBuf,
    pub loras_dir: Option<PathBuf>,
    pub device: String,
    pub quant: String,
    pub threads: Option<usize>,
    pub jev_strict: bool,
}

struct LoadedVision {
    runner: Arc<VisionModelRunner>,
    device_spec: String,
    quant_spec: String,
    last_used: Instant,
}

struct LoadedVisionAdapter {
    adapter: Arc<VisionAdapter>,
    path: PathBuf,
}

pub struct NativeVisionManager {
    cfg: NativeVisionConfig,
    loaded: Mutex<Option<LoadedVision>>,
    discovered_adapters: Mutex<HashMap<String, PathBuf>>,
    loaded_adapters: RwLock<HashMap<String, LoadedVisionAdapter>>,
    adapter_load_lock: Mutex<()>,
    next_adapter_version: AtomicU64,
}

pub fn is_vision_base_alias(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower == "vision" || lower == "laya-vision" || lower.starts_with("smolvlm")
}

/// Parse an optional wire `model` specification for a vision adapter suffix (`vision:<adapter>`).
pub fn parse_vision_adapter_name(model_spec: Option<&str>) -> Result<Option<String>> {
    let Some(raw) = model_spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let (base_opt, ad_opt) = split_model_and_adapter(raw);
    if !base_opt.is_some_and(is_vision_base_alias) {
        return Ok(None);
    }
    let Some(ad) = ad_opt else {
        return Ok(None);
    };
    if !is_safe_adapter_id(ad) {
        return Err(LayaError::Adapter(format!(
            "invalid vision adapter name '{ad}'; expected ASCII letters, digits, '-', '_', '.'"
        )));
    }
    Ok(Some(ad.to_string()))
}

fn is_safe_adapter_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && !s.starts_with('.')
        && !s.contains("..")
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn config_declares_vision_base(cfg_path: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(cfg_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&txt) else {
        return false;
    };
    val.get("base_model_name_or_path")
        .and_then(Value::as_str)
        .is_some_and(is_vision_base_alias)
}

fn scan_vision_dir(dir: &Path, require_vision_tag: bool, out: &mut HashMap<String, PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let has_files = p.join("adapter_model.safetensors").is_file()
                || p.join("lora.safetensors").is_file()
                || p.join("adapter_config.json").is_file();
            if !has_files {
                continue;
            }
            if require_vision_tag && !config_declares_vision_base(&p.join("adapter_config.json")) {
                continue;
            }
            if let Some(stem) = p.file_name().and_then(|s| s.to_str())
                && is_safe_adapter_id(stem)
            {
                out.insert(stem.to_string(), p);
            }
        } else if p.extension().and_then(|s| s.to_str()) == Some("safetensors")
            && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
            && is_safe_adapter_id(stem)
        {
            if require_vision_tag {
                let sib = dir.join(format!("{stem}.adapter_config.json"));
                if !config_declares_vision_base(&sib) {
                    continue;
                }
            }
            out.insert(stem.to_string(), p);
        } else if let Some(fname) = p.file_name().and_then(|s| s.to_str())
            && let Some(stem) = fname.strip_suffix(".adapter_config.json")
            && is_safe_adapter_id(stem)
        {
            if require_vision_tag && !config_declares_vision_base(&p) {
                continue;
            }
            out.entry(stem.to_string()).or_insert(p);
        }
    }
}

pub fn discover_vision_adapters(loras_dir: Option<&Path>) -> HashMap<String, PathBuf> {
    let mut out = HashMap::new();
    let Some(root) = loras_dir else {
        return out;
    };
    if !root.is_dir() {
        return out;
    }
    // 1. Top-level adapters whose config declares `base_model_name_or_path == "vision"`
    scan_vision_dir(root, true, &mut out);
    // 2. Dedicated `<loras_dir>/vision/` namespace (highest precedence)
    let vdir = root.join("vision");
    if vdir.is_dir() {
        scan_vision_dir(&vdir, false, &mut out);
    }
    out
}

impl NativeVisionManager {
    pub fn new(cfg: NativeVisionConfig) -> Arc<Self> {
        let disc = discover_vision_adapters(cfg.loras_dir.as_deref());
        Arc::new(Self {
            cfg,
            loaded: Mutex::new(None),
            discovered_adapters: Mutex::new(disc),
            loaded_adapters: RwLock::new(HashMap::new()),
            adapter_load_lock: Mutex::new(()),
            next_adapter_version: AtomicU64::new(1),
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.cfg.model_dir
    }

    pub fn loras_dir(&self) -> Option<&Path> {
        self.cfg.loras_dir.as_deref()
    }

    pub async fn is_loaded(&self) -> bool {
        self.loaded.lock().await.is_some()
    }

    async fn refresh_vision_adapters_locked(&self) {
        let fresh = discover_vision_adapters(self.cfg.loras_dir.as_deref());
        let mut disc = self.discovered_adapters.lock().await;
        disc.retain(|_, p| p.exists());
        for (k, v) in fresh {
            disc.insert(k, v);
        }
    }

    pub async fn ensure_adapter_loaded(
        &self,
        adapter_name: &str,
        explicit_path: Option<&Path>,
        force_reload: bool,
    ) -> Result<Arc<VisionAdapter>> {
        let clean = adapter_name.trim();
        if !is_safe_adapter_id(clean) {
            return Err(LayaError::Adapter(format!(
                "invalid vision adapter name '{adapter_name}'"
            )));
        }
        if !force_reload
            && explicit_path.is_none()
            && let Some(cur) = self.loaded_adapters.read().await.get(clean)
        {
            return Ok(Arc::clone(&cur.adapter));
        }

        let _load_guard = self.adapter_load_lock.lock().await;
        if !force_reload
            && explicit_path.is_none()
            && let Some(cur) = self.loaded_adapters.read().await.get(clean)
        {
            return Ok(Arc::clone(&cur.adapter));
        }

        let resolved_path = if let Some(p) = explicit_path {
            if !p.exists() {
                return Err(LayaError::Adapter(format!(
                    "vision adapter path '{}' does not exist",
                    p.display()
                )));
            }
            p.to_path_buf()
        } else {
            self.refresh_vision_adapters_locked().await;
            let disc = self.discovered_adapters.lock().await;
            disc.get(clean).cloned().ok_or_else(|| {
                LayaError::Adapter(format!(
                    "vision adapter 'vision:{clean}' not found (checked {:?})",
                    self.cfg.loras_dir.as_ref().map(|d| d.join("vision"))
                ))
            })?
        };

        let ver = self.next_adapter_version.fetch_add(1, Ordering::Relaxed);
        let name_owned = clean.to_string();
        let path_for_io = resolved_path.clone();
        let adapter = tokio::task::spawn_blocking(move || {
            VisionAdapter::from_path(name_owned, &path_for_io, ver)
        })
        .await
        .map_err(|e| LayaError::Backend(format!("vision adapter loader panicked: {e}")))??;

        let arc = Arc::new(adapter);
        self.discovered_adapters
            .lock()
            .await
            .insert(clean.to_string(), resolved_path.clone());
        self.loaded_adapters.write().await.insert(
            clean.to_string(),
            LoadedVisionAdapter {
                adapter: Arc::clone(&arc),
                path: resolved_path,
            },
        );
        Ok(arc)
    }

    pub async fn unload_adapter(&self, adapter_name: &str) -> bool {
        let clean = adapter_name.trim();
        self.loaded_adapters.write().await.remove(clean).is_some()
    }

    pub async fn reload_all_adapters(&self) -> Result<Vec<String>> {
        let names: Vec<String> = self
            .loaded_adapters
            .read()
            .await
            .keys()
            .cloned()
            .collect();
        let mut reloaded = Vec::new();
        for name in names {
            self.ensure_adapter_loaded(&name, None, true).await?;
            reloaded.push(format!("vision:{name}"));
        }
        Ok(reloaded)
    }

    /// Ensure the native vision runner is loaded (reloading only if an explicit `device` or `quant`
    /// override differs from the currently loaded runner).
    pub async fn ensure_loaded(
        &self,
        device_override: Option<&str>,
        quant_override: Option<&str>,
    ) -> Result<Arc<VisionModelRunner>> {
        let dev_ov = device_override.map(str::trim).filter(|s| !s.is_empty());
        let quant_ov = quant_override.map(str::trim).filter(|s| !s.is_empty());

        let mut guard = self.loaded.lock().await;
        if let Some(ref mut cur) = *guard {
            let dev_matches = dev_ov.is_none_or(|d| cur.device_spec == d);
            let quant_matches = quant_ov.is_none_or(|q| cur.quant_spec == q);
            if dev_matches && quant_matches {
                cur.last_used = Instant::now();
                return Ok(Arc::clone(&cur.runner));
            }
        }

        let desired_dev = dev_ov
            .map(str::to_string)
            .or_else(|| guard.as_ref().map(|c| c.device_spec.clone()))
            .unwrap_or_else(|| self.cfg.device.clone());
        let desired_quant = quant_ov
            .map(str::to_string)
            .or_else(|| guard.as_ref().map(|c| c.quant_spec.clone()))
            .unwrap_or_else(|| self.cfg.quant.clone());

        // Drop old runner BEFORE allocating new GPU/CPU weights to avoid double peak memory.
        *guard = None;

        let dir = self.cfg.model_dir.clone();
        let dev_clone = desired_dev.clone();
        let quant_clone = desired_quant.clone();
        let threads = self.cfg.threads;

        let runner = tokio::task::spawn_blocking(move || {
            load_vision_runner_blocking(&dir, &dev_clone, &quant_clone, threads)
        })
        .await
        .map_err(|e| LayaError::Backend(format!("vision loader panicked: {e}")))??;

        let arc = Arc::new(runner);
        *guard = Some(LoadedVision {
            runner: Arc::clone(&arc),
            device_spec: desired_dev,
            quant_spec: desired_quant,
            last_used: Instant::now(),
        });
        Ok(arc)
    }

    /// Unload the native vision runner immediately, releasing 100% of GPU VRAM / RAM.
    pub async fn unload(&self) -> bool {
        let mut guard = self.loaded.lock().await;
        guard.take().is_some()
    }

    pub async fn health_json(&self) -> Value {
        let mut loaded_adapters: Vec<String> = self
            .loaded_adapters
            .read()
            .await
            .keys()
            .map(|k| format!("vision:{k}"))
            .collect();
        loaded_adapters.sort();

        let guard = self.loaded.lock().await;
        if let Some(ref cur) = *guard {
            json!({
                "status": "ok",
                "mode": "native",
                "loaded": ["vision"],
                "loaded_adapters": loaded_adapters,
                "backend": cur.runner.backend.backend_name(),
                "device": cur.runner.backend.device_label(),
                "dtype": cur.runner.backend.dtype_label(),
                "memory_mb": (cur.runner.backend.memory_mb() * 10.0).round() / 10.0,
                "model_path": cur.runner.model_path,
            })
        } else {
            json!({
                "status": "ok",
                "mode": "native",
                "loaded": [],
                "loaded_adapters": loaded_adapters,
                "device": self.cfg.device,
                "quant": self.cfg.quant,
                "model_path": self.cfg.model_dir.display().to_string(),
            })
        }
    }

    pub async fn admin_model_entry(&self) -> Value {
        let guard = self.loaded.lock().await;
        if let Some(ref cur) = *guard {
            json!({
                "name": "vision",
                "kind": "vision",
                "status": "loaded",
                "device": cur.runner.backend.device_label(),
                "quant": cur.runner.backend.dtype_label(),
                "backend": cur.runner.backend.backend_name(),
                "memory_mb": (cur.runner.backend.memory_mb() * 10.0).round() / 10.0,
                "idle_secs": cur.last_used.elapsed().as_secs(),
                "path": cur.runner.model_path,
            })
        } else {
            json!({
                "name": "vision",
                "kind": "vision",
                "status": "discovered",
                "device": self.cfg.device,
                "quant": self.cfg.quant,
                "backend": "native-vision",
                "memory_mb": 0.0,
                "idle_secs": Value::Null,
                "path": self.cfg.model_dir.display().to_string(),
            })
        }
    }

    pub async fn admin_model_entries(&self) -> Vec<Value> {
        let mut out = vec![self.admin_model_entry().await];
        self.refresh_vision_adapters_locked().await;
        let disc = self.discovered_adapters.lock().await.clone();
        let loaded = self.loaded_adapters.read().await;

        let mut all_names: BTreeSet<String> = disc.keys().cloned().collect();
        for k in loaded.keys() {
            all_names.insert(k.clone());
        }
        for name in all_names {
            if let Some(la) = loaded.get(&name) {
                let mb = ((la.adapter.memory_bytes() as f64) / (1024.0 * 1024.0) * 100.0).round()
                    / 100.0;
                out.push(json!({
                    "name": format!("vision:{name}"),
                    "kind": "vision_lora",
                    "status": "loaded",
                    "calibration_only": la.adapter.is_calibration_only(),
                    "has_vision_tower_deltas": la.adapter.has_vision_tower_deltas(),
                    "rank": la.adapter.rank,
                    "version": la.adapter.version,
                    "memory_mb": mb,
                    "path": la.path.display().to_string(),
                }));
            } else if let Some(path) = disc.get(&name) {
                out.push(json!({
                    "name": format!("vision:{name}"),
                    "kind": "vision_lora",
                    "status": "discovered",
                    "memory_mb": 0.0,
                    "path": path.display().to_string(),
                }));
            }
        }
        out
    }

    /// Execute a single multimodal `/v1/systemone` (or `/v1/vision/systemone`) request natively.
    pub async fn predict_systemone(&self, obj: &Map<String, Value>) -> Result<(Value, f64)> {
        let questions_val = obj
            .get("questions")
            .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
            .cloned()
            .ok_or_else(|| {
                LayaError::InvalidQuestion("'questions' must be a non-empty JSON object.".into())
            })?;

        let opts = parse_vision_predict_options(obj, self.cfg.jev_strict)?;
        let adapter_name = parse_vision_adapter_name(obj.get("model").and_then(Value::as_str))?;
        let adapter = match adapter_name.as_deref() {
            Some(name) => Some(self.ensure_adapter_loaded(name, None, false).await?),
            None => None,
        };
        let (refs, state_text) =
            extract_vision_refs(obj.get("state"), obj.get("image"), obj.get("images"))?;

        let runner = self.ensure_loaded(None, None).await?;
        let t0 = Instant::now();
        let jev_strict = opts.jev_strict;
        let adapter_for_worker = adapter.clone();

        let mut payload = tokio::task::spawn_blocking(move || -> Result<Value> {
            let images = resolve_image_refs(&refs)?;
            runner.predict_single_with_adapter(
                &images,
                &state_text,
                &questions_val,
                adapter_for_worker,
                &opts,
            )
        })
        .await
        .map_err(|e| LayaError::Backend(format!("vision worker panicked: {e}")))??;

        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(root) = payload.as_object_mut() {
            root.insert("infer_ms".into(), json!((infer_ms * 1000.0).round() / 1000.0));
            if !jev_strict {
                let mut rmap = Map::new();
                rmap.insert("model".into(), json!("vision"));
                rmap.insert("repo".into(), json!("thaitea/laya-vision"));
                rmap.insert(
                    "reason".into(),
                    json!(if adapter_name.is_some() {
                        "explicit vision adapter"
                    } else {
                        "multimodal image input"
                    }),
                );
                if let Some(ref ad) = adapter_name {
                    rmap.insert("adapter".into(), json!(ad));
                }
                root.insert("routing".into(), Value::Object(rmap));
            }
        }
        Ok((payload, infer_ms))
    }

    /// Execute a multimodal `/v1/systemone/batch` request natively.
    pub async fn predict_systemone_batch(&self, obj: &Map<String, Value>) -> Result<(Value, f64)> {
        let states_arr = obj
            .get("states")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                LayaError::InvalidQuestion("'states' is required and must be a JSON array.".into())
            })?;
        if states_arr.is_empty() || states_arr.len() > 64 {
            return Err(LayaError::InvalidQuestion(format!(
                "'states' must contain 1..=64 items, got {}.",
                states_arr.len()
            )));
        }
        let questions_val = obj
            .get("questions")
            .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
            .cloned()
            .ok_or_else(|| {
                LayaError::InvalidQuestion("'questions' must be a non-empty JSON object.".into())
            })?;

        let opts = parse_vision_predict_options(obj, self.cfg.jev_strict)?;
        let adapter_name = parse_vision_adapter_name(obj.get("model").and_then(Value::as_str))?;
        let adapter = match adapter_name.as_deref() {
            Some(name) => Some(self.ensure_adapter_loaded(name, None, false).await?),
            None => None,
        };
        let top_image = obj.get("image");
        let top_images = obj.get("images");

        let mut items = Vec::with_capacity(states_arr.len());
        for st in states_arr {
            if st.is_null() {
                return Err(LayaError::InvalidQuestion(
                    "Items in 'states' must not be null.".into(),
                ));
            }
            let (refs, state_text) = extract_vision_refs(Some(st), top_image, top_images)?;
            items.push((refs, state_text));
        }

        let runner = self.ensure_loaded(None, None).await?;
        let t0 = Instant::now();
        let jev_strict = opts.jev_strict;
        let ad_name_worker = adapter_name.clone();

        let results = tokio::task::spawn_blocking(move || -> Result<Vec<Value>> {
            let mut out = Vec::with_capacity(items.len());
            for (refs, state_text) in items {
                let images = resolve_image_refs(&refs)?;
                let mut res = runner.predict_single_with_adapter(
                    &images,
                    &state_text,
                    &questions_val,
                    adapter.clone(),
                    &opts,
                )?;
                if !jev_strict
                    && let Some(root) = res.as_object_mut()
                {
                    let mut rmap = Map::new();
                    rmap.insert("model".into(), json!("vision"));
                    rmap.insert("repo".into(), json!("thaitea/laya-vision"));
                    rmap.insert(
                        "reason".into(),
                        json!(if ad_name_worker.is_some() {
                            "explicit vision adapter"
                        } else {
                            "multimodal image input"
                        }),
                    );
                    if let Some(ref ad) = ad_name_worker {
                        rmap.insert("adapter".into(), json!(ad));
                    }
                    root.insert("routing".into(), Value::Object(rmap));
                }
                out.push(res);
            }
            Ok(out)
        })
        .await
        .map_err(|e| LayaError::Backend(format!("vision batch worker panicked: {e}")))??;

        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let payload = json!({
            "results": results,
            "infer_ms": (infer_ms * 1000.0).round() / 1000.0,
        });
        Ok((payload, infer_ms))
    }

    /// Execute a single-frame low-latency `/v1/vision/step` request natively.
    pub async fn predict_step(&self, obj: &Map<String, Value>) -> Result<(Value, f64)> {
        let question_val = obj
            .get("question")
            .filter(|v| !v.is_null())
            .cloned()
            .or_else(|| {
                obj.get("questions")
                    .and_then(Value::as_object)
                    .and_then(|m| m.values().next().cloned())
            })
            .ok_or_else(|| {
                LayaError::InvalidQuestion("'question' (or single-entry 'questions') is required.".into())
            })?;
        let questions_map = json!({ "step": question_val });

        let opts = parse_vision_predict_options(obj, self.cfg.jev_strict)?;
        let adapter_name = parse_vision_adapter_name(obj.get("model").and_then(Value::as_str))?;
        let adapter = match adapter_name.as_deref() {
            Some(name) => Some(self.ensure_adapter_loaded(name, None, false).await?),
            None => None,
        };
        let (refs, state_text) =
            extract_vision_refs(obj.get("state"), obj.get("image"), obj.get("images"))?;

        let runner = self.ensure_loaded(None, None).await?;
        let t0 = Instant::now();

        let raw = tokio::task::spawn_blocking(move || -> Result<Value> {
            let images = resolve_image_refs(&refs)?;
            runner.predict_single_with_adapter(&images, &state_text, &questions_map, adapter, &opts)
        })
        .await
        .map_err(|e| LayaError::Backend(format!("vision step worker panicked: {e}")))??;

        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let answer = raw
            .get("answers")
            .and_then(|a| a.get("step"))
            .cloned()
            .unwrap_or(Value::Null);
        let model_label = match adapter_name {
            Some(ref ad) => format!("vision:{ad}"),
            None => "vision".to_string(),
        };
        let mut payload = json!({
            "answer": answer,
            "infer_ms": (infer_ms * 1000.0).round() / 1000.0,
            "model": model_label,
            "backend": raw.get("backend").cloned().unwrap_or(json!("native-vision")),
            "device": raw.get("device").cloned().unwrap_or(Value::Null),
            "dtype": raw.get("dtype").cloned().unwrap_or(Value::Null),
            "n_images": raw.get("n_images").cloned().unwrap_or(json!(0)),
        });
        if let Some(ref ad) = adapter_name
            && let Some(map) = payload.as_object_mut()
        {
            map.insert("adapter".into(), json!(ad));
        }
        Ok((payload, infer_ms))
    }
}

fn parse_vision_predict_options(
    obj: &Map<String, Value>,
    jev_strict: bool,
) -> Result<PredictOptions> {
    let max_len = match obj.get("max_len") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                LayaError::InvalidQuestion("'max_len' must be an integer in [16, 8192].".into())
            })?;
            if !(16..=8192).contains(&n) {
                return Err(LayaError::InvalidQuestion(format!(
                    "'max_len' must be in [16, 8192], got {n}."
                )));
            }
            Some(n as usize)
        }
    };
    let head_max_len = match obj.get("head_max_len") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                LayaError::InvalidQuestion(
                    "'head_max_len' must be an integer in [16, 2048].".into(),
                )
            })?;
            if !(16..=2048).contains(&n) {
                return Err(LayaError::InvalidQuestion(format!(
                    "'head_max_len' must be in [16, 2048], got {n}."
                )));
            }
            Some(n as usize)
        }
    };
    let min_confidence = match obj.get("min_confidence") {
        None | Some(Value::Null) => None,
        Some(v) => Some(MinConfidenceSpec::from_json(v)?),
    };
    let lang = match obj.get("lang") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let t = s.trim();
            if t.is_empty() { None } else { Some(t.to_string()) }
        }
        Some(_) => {
            return Err(LayaError::InvalidQuestion(
                "'lang' must be a string if provided.".into(),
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

fn fetch_image_url_bytes(url: &str) -> Result<Vec<u8>> {
    #[cfg(feature = "download")]
    {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(VISION_URL_TIMEOUT))
            .max_redirects(5)
            .user_agent("laya-vision/0.1")
            .build();
        let agent = ureq::Agent::new_with_config(config);
        let mut resp = agent.get(url).call().map_err(|e| {
            LayaError::InvalidQuestion(format!("failed to fetch image URL '{url}': {e}"))
        })?;
        let bytes = resp
            .body_mut()
            .with_config()
            .limit(DEFAULT_VISION_MAX_BYTES as u64)
            .read_to_vec()
            .map_err(|e| {
                LayaError::InvalidQuestion(format!("failed to read image URL '{url}': {e}"))
            })?;
        Ok(bytes)
    }
    #[cfg(not(feature = "download"))]
    {
        let _ = (url, VISION_URL_TIMEOUT, DEFAULT_VISION_MAX_BYTES);
        Err(LayaError::Unsupported(
            "Fetching image URLs requires building laya-server with `--features download`; pass base64/data URI instead.".into(),
        ))
    }
}

fn resolve_image_refs(refs: &[ImageRef]) -> Result<Vec<RgbImage>> {
    let mut out = Vec::with_capacity(refs.len());
    for r in refs {
        match r {
            ImageRef::Url(u) => {
                let bytes = fetch_image_url_bytes(u)?;
                out.push(decode_image_bytes(&bytes)?);
            }
            ImageRef::Inline(s) => {
                out.push(decode_image_inline(s)?);
            }
        }
    }
    Ok(out)
}

/// Resolve image references for server-side training/calibration jobs (allows local file paths on
/// the training server in addition to HTTP(S) URLs and base64/data URIs).
pub(crate) fn resolve_training_image_refs(refs: &[ImageRef]) -> Result<Vec<RgbImage>> {
    let mut out = Vec::with_capacity(refs.len());
    for r in refs {
        match r {
            ImageRef::Url(u) => {
                let bytes = fetch_image_url_bytes(u)?;
                out.push(decode_image_bytes(&bytes)?);
            }
            ImageRef::Inline(s) => {
                let trimmed = s.trim();
                if !trimmed.starts_with("data:")
                    && trimmed.len() <= 4096
                    && !trimmed.contains('\n')
                    && Path::new(trimmed).is_file()
                {
                    let bytes = std::fs::read(trimmed)?;
                    out.push(decode_image_bytes(&bytes)?);
                } else {
                    out.push(decode_image_inline(s)?);
                }
            }
        }
    }
    Ok(out)
}

fn load_vision_runner_blocking(
    dir: &Path,
    device_spec: &str,
    quant_spec: &str,
    threads: Option<usize>,
) -> Result<VisionModelRunner> {
    if !dir.is_dir() {
        return Err(LayaError::Config(format!(
            "Vision checkpoint directory '{}' does not exist",
            dir.display()
        )));
    }
    let weights = VisionWeights::load_from_dir(dir)?;
    let cfg = weights.cfg.clone();
    let tokenizer = VisionTokenizer::from_dir(dir)?;

    let dev_lower = device_spec.trim().to_ascii_lowercase();
    let quant_lower = quant_spec.trim().to_ascii_lowercase();

    let backend: Arc<dyn VisionBackend> = build_vision_backend(
        weights,
        &dev_lower,
        &quant_lower,
        threads,
    )?;

    Ok(VisionModelRunner::new(
        cfg,
        tokenizer,
        backend,
        dir.display().to_string(),
    ))
}

fn build_vision_backend(
    weights: VisionWeights,
    dev_lower: &str,
    quant_lower: &str,
    threads: Option<usize>,
) -> Result<Arc<dyn VisionBackend>> {
    // 1. Explicit CUDA or Auto with available NVIDIA GPU
    let want_cuda_idx: Option<usize> = if dev_lower == "cpu" {
        None
    } else if dev_lower == "cuda" || dev_lower == "gpu" {
        Some(0)
    } else if let Some(rest) = dev_lower.strip_prefix("cuda:") {
        let idx = rest.parse::<usize>().map_err(|_| {
            LayaError::Config(format!("invalid vision CUDA device '{dev_lower}'"))
        })?;
        Some(idx)
    } else if dev_lower == "auto" {
        #[cfg(feature = "cuda")]
        {
            // Pick the CUDA GPU with the most free VRAM (usually GPU 1 when GPU 0 hosts text models)
            let devs = laya_cuda::probe_cuda_devices();
            devs.into_iter()
                .max_by_key(|d| d.free_vram_bytes)
                .map(|d| d.index)
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    } else {
        return Err(LayaError::Config(format!(
            "unsupported vision device '{dev_lower}'; expected auto, cpu, cuda, or cuda:<idx>"
        )));
    };

    if let Some(cuda_idx) = want_cuda_idx {
        #[cfg(feature = "cuda")]
        {
            let (cuda_quant, fp16_accum) = match quant_lower {
                "" | "auto" | "fp16" | "f16" => (QuantFormat::Fp16, false),
                "fp16_fast" | "fp16_acc16" | "acc16" => (QuantFormat::Fp16, true),
                "w8a16" | "q8" | "q8_0" | "int8" => (QuantFormat::W8A16, false),
                "w8a16_fast" => (QuantFormat::W8A16, true),
                other => {
                    return Err(LayaError::Config(format!(
                        "unsupported CUDA vision quant '{other}'; expected auto, fp16, fp16_fast, w8a16, or q8_0"
                    )));
                }
            };
            let be = laya_cuda::CudaVisionBackend::from_weights_with_options(
                weights,
                cuda_idx,
                cuda_quant,
                fp16_accum,
            )?;
            return Ok(Arc::new(be));
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = cuda_idx;
            if dev_lower != "auto" {
                return Err(LayaError::Unsupported(
                    "CUDA vision requested, but laya-server was built without `--features cuda`."
                        .into(),
                ));
            }
        }
    }

    // 2. Portable Multi-ISA CPU Vision fallback (`Q8_0` default, or `q4_0`, `fp32`, `fp16`)
    #[cfg(feature = "cpu")]
    {
        let qf = match quant_lower {
            "" | "auto" | "q8" | "q8_0" => QuantFormat::Q8_0,
            "q4" | "q4_0" => QuantFormat::Q4_0,
            "fp32" | "f32" => QuantFormat::Fp32,
            "fp16" | "f16" => QuantFormat::Fp16,
            other => {
                return Err(LayaError::Config(format!(
                    "unsupported CPU vision quant '{other}'; expected auto, q8_0, q4_0, fp32, or fp16"
                )));
            }
        };
        let be = laya_cpu::CpuVisionBackend::from_weights(weights, qf, threads)?;
        Ok(Arc::new(be))
    }
    #[cfg(not(feature = "cpu"))]
    {
        let _ = (weights, quant_lower, threads);
        Err(LayaError::Unsupported(
            "No vision backend enabled in this build (enable `cuda` or `cpu` feature).".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_vision_adapter_name() {
        assert_eq!(parse_vision_adapter_name(None).unwrap(), None);
        assert_eq!(parse_vision_adapter_name(Some("vision")).unwrap(), None);
        assert_eq!(
            parse_vision_adapter_name(Some("multilingual:vi-support")).unwrap(),
            None
        );
        assert_eq!(
            parse_vision_adapter_name(Some("vision:defect-qa")).unwrap(),
            Some("defect-qa".to_string())
        );
        assert_eq!(
            parse_vision_adapter_name(Some("laya-vision:v1_cal")).unwrap(),
            Some("v1_cal".to_string())
        );
        assert!(parse_vision_adapter_name(Some("vision:../bad")).is_err());
    }

    #[test]
    fn test_discover_vision_adapters_isolation() {
        let base = std::env::temp_dir().join(format!(
            "laya_vis_disc_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("vision")).unwrap();

        // Text adapter at top-level -> must NOT be discovered as vision adapter
        std::fs::write(
            base.join("text-only.adapter_config.json"),
            r#"{"base_model_name_or_path":"multilingual","temperature":[1.1,1.0,1.0]}"#,
        )
        .unwrap();
        // Top-level vision-tagged adapter -> MUST be discovered
        std::fs::write(
            base.join("top-vis.adapter_config.json"),
            r#"{"base_model_name_or_path":"vision","temperature":[1.4,1.2,1.1]}"#,
        )
        .unwrap();
        // Dedicated vision/ subdirectory adapter -> MUST be discovered
        std::fs::write(
            base.join("vision/sub-vis.adapter_config.json"),
            r#"{"base_model_name_or_path":"vision","temperature":[1.5,1.3,1.2]}"#,
        )
        .unwrap();

        let vis = discover_vision_adapters(Some(&base));
        assert!(vis.contains_key("top-vis"));
        assert!(vis.contains_key("sub-vis"));
        assert!(!vis.contains_key("text-only"));

        let text = crate::manager::discover_loras(Some(&base), None);
        assert!(text.contains_key("text-only"));
        assert!(!text.contains_key("top-vis"));
        assert!(!text.contains_key("sub-vis"));

        let _ = std::fs::remove_dir_all(&base);
    }
}
