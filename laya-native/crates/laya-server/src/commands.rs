//! CLI subcommands (`doctor`, `benchmark`, `predict`, `serve`, `export`, `mcp`, `export-skill`)
//! for `laya-server`.

use crate::backends::{
    SimpleTestTokenizer, build_synthetic_micro_checkpoint, discover_host_backends,
    instantiate_backend_slots,
};
use crate::batcher::NativeBatcher;
use crate::http::{AppState, ServerHttpConfig, build_router};
use crate::manager::{
    ManagerConfig, ModelCatalogEntry, ModelManager, discover_checkpoints, discover_loras,
};
use crate::mcp::{McpStdioTarget, normalize_remote_mcp_url, run_mcp_stdio_loop};
use crate::skill_export::write_skill_export_to_disk;
use crate::vision::NativeVisionConfig;
use axum::serve::ListenerExt;
use clap::{ArgAction, Parser, Subcommand};
use laya_core::{
    CheckpointConfig, HfTokenizer, LayaError, LayaModelWeights, LayaTokenizer, MinConfidenceSpec,
    ModelRunner, PredictOptions, QuantFormat, Result, SafeTensorsArchive, export_layaq_bytes,
    normalise_builtin_model,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::net::TcpListener as StdTcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "laya-server",
    version,
    about = "Unified zero-Python Laya decision engine CLI & HTTP/Playground server"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Inspect host hardware, SIMD tier, GPUs, checkpoints, port, and run a 1-pass deterministic self-test
    Doctor(DoctorArgs),
    /// Benchmark workloads across CPU / WebGPU / CUDA / Hybrid backends and verify numerical parity
    Benchmark(BenchmarkArgs),
    /// Run one-shot structured inference from the command line
    Predict(PredictArgs),
    /// Launch the unified HTTP API, Admin Model Manager, and Browser WebGPU Playground server
    Serve(ServeArgs),
    /// Export compact quantized (.layaq) weights + tokenizer + browser WebGPU SDK bundle
    Export(ExportArgs),
    /// Run JSON-RPC 2.0 Model Context Protocol over stdio (in-process local or `--remote URL` proxy)
    Mcp(McpArgs),
    /// Export the ready-to-install `laya-system1` Agent Skill bundle (directory + `laya-skill.zip`)
    ExportSkill(ExportSkillArgs),
}

#[derive(Parser, Debug, Clone)]
pub struct DoctorArgs {
    #[arg(long, env = "LAYA_MODELS_DIR")]
    pub models_dir: Option<PathBuf>,
    #[arg(long, env = "LAYA_LORAS_DIR")]
    pub loras_dir: Option<PathBuf>,
    #[arg(long, env = "LAYA_DEVICE", default_value = "auto")]
    pub device: String,
    #[arg(long, env = "LAYA_QUANT", default_value = "auto")]
    pub quant: String,
    #[arg(long, env = "LAYA_THREADS", default_value = "auto")]
    pub threads: String,
    #[arg(long, env = "LAYA_PORT", default_value_t = 7885)]
    pub port: u16,
    #[arg(long)]
    pub json: bool,
}

#[derive(Parser, Debug, Clone)]
pub struct BenchmarkArgs {
    #[arg(long, env = "LAYA_MODELS_DIR")]
    pub models_dir: Option<PathBuf>,
    #[arg(long, default_value = "multilingual")]
    pub models: String,
    #[arg(long, default_value = "auto")]
    pub devices: String,
    #[arg(long, default_value = "auto")]
    pub quant: String,
    #[arg(long, default_value = "auto")]
    pub threads: String,
    #[arg(long, default_value_t = 2)]
    pub warmup: usize,
    #[arg(long, default_value_t = 5)]
    pub iters: usize,
    #[arg(long)]
    pub json: bool,
}

#[derive(Parser, Debug, Clone)]
pub struct PredictArgs {
    #[arg(long)]
    pub state: String,
    #[arg(long)]
    pub questions: String,
    #[arg(long)]
    pub model: Option<String>,
    #[arg(long, env = "LAYA_MODELS_DIR")]
    pub models_dir: Option<PathBuf>,
    #[arg(long, env = "LAYA_LORAS_DIR")]
    pub loras_dir: Option<PathBuf>,
    #[arg(long, env = "LAYA_DEVICE", default_value = "auto")]
    pub device: String,
    #[arg(long, env = "LAYA_QUANT", default_value = "auto")]
    pub quant: String,
    #[arg(long, env = "LAYA_THREADS", default_value = "auto")]
    pub threads: String,
    #[arg(long)]
    pub max_len: Option<usize>,
    #[arg(long)]
    pub head_max_len: Option<usize>,
    #[arg(long)]
    pub lang: Option<String>,
    #[arg(long)]
    pub min_confidence: Option<f64>,
    #[arg(long, env = "LAYA_JEV_STRICT", default_value_t = false)]
    pub jev_strict: bool,
}

#[derive(Parser, Debug, Clone)]
pub struct ServeArgs {
    #[arg(long, env = "LAYA_HOST", default_value = "0.0.0.0")]
    pub host: String,
    #[arg(long, env = "LAYA_PORT", default_value_t = 7885)]
    pub port: u16,
    #[arg(long, env = "LAYA_MODELS_DIR")]
    pub models_dir: Option<PathBuf>,
    #[arg(long, env = "LAYA_LORAS_DIR")]
    pub loras_dir: Option<PathBuf>,
    #[arg(long, env = "LAYA_DATASETS_DIR")]
    pub datasets_dir: Option<PathBuf>,
    #[arg(long, env = "LAYA_DEVICE", default_value = "auto")]
    pub device: String,
    #[arg(long, env = "LAYA_QUANT", default_value = "auto")]
    pub quant: String,
    #[arg(long, env = "LAYA_THREADS", default_value = "auto")]
    pub threads: String,
    /// Checkpoints to preload at startup: `multilingual` (default), `none` (0 MB pure lazy), `all`, or comma list
    #[arg(long, env = "LAYA_PRELOAD", default_value = "multilingual")]
    pub preload: String,
    /// Auto-load unloaded checkpoints on demand; when `false`, auto-routing stays on resident `multilingual`
    #[arg(
        long,
        env = "LAYA_LAZY_AUTO_LOAD",
        default_value_t = true,
        action = ArgAction::Set
    )]
    pub lazy_auto_load: bool,
    /// Maximum loaded checkpoints in memory before LRU eviction (0 = unlimited)
    #[arg(long, env = "LAYA_MAX_LOADED", default_value_t = 3)]
    pub max_loaded: usize,
    /// Auto-unload checkpoints idle for >= N seconds (0 = disabled)
    #[arg(long, env = "LAYA_IDLE_UNLOAD_SECS", default_value_t = 0)]
    pub idle_unload_secs: u64,
    /// Auto-unload checkpoints only when OS VM memory pressure hits Warn (>=10s idle) or Critical (immediate)
    #[arg(long, env = "LAYA_UNLOAD_ON_MEMORY_PRESSURE", default_value_t = false)]
    pub unload_on_memory_pressure: bool,
    #[arg(long, env = "LAYA_MICROBATCH_MS", default_value_t = 1.5)]
    pub microbatch_ms: f64,
    #[arg(long, env = "LAYA_MAX_BATCH", default_value_t = 16)]
    pub max_batch: usize,
    #[arg(long, env = "LAYA_MAX_CONCURRENT", default_value_t = 128)]
    pub max_concurrent: usize,
    #[arg(long, env = "LAYA_QUESTION_CACHE_SIZE", default_value_t = 4096)]
    pub question_cache_size: usize,
    #[arg(long, env = "LAYA_DEFAULT_MODEL", default_value = "multilingual")]
    pub default_model: String,
    #[arg(long, env = "LAYA_AUTO_TASK_DETECTION", default_value_t = false)]
    pub auto_task_detection: bool,
    #[arg(long, env = "LAYA_JEV_STRICT", default_value_t = false)]
    pub jev_strict: bool,
    #[arg(long, env = "LAYA_ALLOW_MODEL_DOWNLOAD", default_value_t = false)]
    pub allow_model_download: bool,
    /// Optional path to a native SmolVLM-201M Laya vision checkpoint directory (zero-Python CUDA/CPU)
    #[arg(long, env = "LAYA_VISION_MODEL")]
    pub vision_model: Option<PathBuf>,
    /// Execution device for the native vision model: `auto` (free-VRAM CUDA or CPU), `cuda:N`, or `cpu`
    #[arg(long, env = "LAYA_VISION_DEVICE", default_value = "auto")]
    pub vision_device: String,
    /// Quantization for native vision: `auto` (`fp16` on CUDA, `q8_0` on CPU), `fp16`, `fp16_fast`, `w8a16`, `q8_0`, `q4_0`, or `fp32`
    #[arg(long, env = "LAYA_VISION_QUANT", default_value = "auto")]
    pub vision_quant: String,
    /// Optional legacy local Vision sidecar URL (e.g. `http://127.0.0.1:7886`) if `--vision-model` is unset
    #[arg(long, env = "LAYA_VISION_WORKER_URL")]
    pub vision_worker_url: Option<String>,
    #[arg(long, default_value_t = false)]
    pub download: bool,
}

#[derive(Parser, Debug, Clone)]
pub struct ExportArgs {
    #[arg(long, default_value = "multilingual")]
    pub model: String,
    #[arg(long, env = "LAYA_MODELS_DIR")]
    pub models_dir: Option<PathBuf>,
    #[arg(long, env = "LAYA_LORAS_DIR")]
    pub loras_dir: Option<PathBuf>,
    #[arg(long)]
    pub lora: Option<String>,
    #[arg(long, default_value = "q8_0")]
    pub quant: String,
    #[arg(long)]
    pub out: PathBuf,
}

#[derive(Parser, Debug, Clone)]
pub struct McpArgs {
    /// Optional remote `laya-server` URL (`http://127.0.0.1:7885`); when set, proxies MCP over HTTP
    #[arg(long)]
    pub remote: Option<String>,
    /// Optional Bearer API key for `--remote` HTTP MCP proxy
    #[arg(long, env = "LAYA_API_KEY")]
    pub api_key: Option<String>,
    #[arg(long, env = "LAYA_MODELS_DIR")]
    pub models_dir: Option<PathBuf>,
    #[arg(long, env = "LAYA_LORAS_DIR")]
    pub loras_dir: Option<PathBuf>,
    #[arg(long, env = "LAYA_DATASETS_DIR")]
    pub datasets_dir: Option<PathBuf>,
    #[arg(long, env = "LAYA_DEVICE", default_value = "auto")]
    pub device: String,
    #[arg(long, env = "LAYA_QUANT", default_value = "auto")]
    pub quant: String,
    #[arg(long, env = "LAYA_THREADS", default_value = "auto")]
    pub threads: String,
    #[arg(long, env = "LAYA_PRELOAD", default_value = "none")]
    pub preload: String,
}

#[derive(Parser, Debug, Clone)]
pub struct ExportSkillArgs {
    /// Output directory (writes `<out>/laya-system1/...` + `<out>/laya-skill.zip`) or `.zip` file path
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, env = "LAYA_URL", default_value = "http://127.0.0.1:7885")]
    pub server_url: String,
    #[arg(long, env = "LAYA_MODELS_DIR")]
    pub models_dir: Option<PathBuf>,
    #[arg(long, env = "LAYA_LORAS_DIR")]
    pub loras_dir: Option<PathBuf>,
    #[arg(long)]
    pub schema: Option<String>,
}

// ---------------------------------------------------------------------------------------------
// Shared Helpers
// ---------------------------------------------------------------------------------------------

pub fn resolve_default_models_dir(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p);
    }
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(home).join("laya_models");
        if h.is_dir() {
            return Some(h);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(root) = exe.parent().and_then(|p| p.parent())
    {
        let sibling = root.join("checkpoints/laya");
        if sibling.is_dir() {
            return Some(sibling);
        }
    }
    None
}

pub fn resolve_default_loras_dir(
    explicit: Option<PathBuf>,
    models_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p);
    }
    if let Some(md) = models_dir {
        for ancestor in [md.parent(), md.parent().and_then(|p| p.parent())] {
            if let Some(dir) = ancestor {
                let candidate = dir.join("loras");
                if candidate.is_dir() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Hardware-aware Tier-2 checkpoint auto-selection (`--model auto` / `--preload auto` /
/// `--default-model auto` / `doctor`):
/// - **CUDA GPU (`cuda` / `hybrid`)** -> full 22-layer `multilingual` (~3.3 ms FP16 on Tensor Cores).
/// - **Android mobile or `<= 4`-core CPU without GPU** -> prefers `multilingual-l7` (7L, ~3x faster)
///   -> `multilingual-l13` -> `multilingual`.
/// - **Desktop CPU (`>= 6` cores) or Integrated WebGPU** -> prefers `multilingual-l13` (13L, ~1.7x
///   faster, ~96%+ quality) -> `multilingual`.
pub fn resolve_hardware_auto_model(
    device_spec: &str,
    host: &crate::backends::HostBackendsSummary,
    discovered: &std::collections::HashMap<String, PathBuf>,
) -> String {
    let dev = device_spec.trim().to_ascii_lowercase();
    let effective_dev = if dev.is_empty() || dev == "auto" {
        host.recommended_device.as_str()
    } else {
        dev.as_str()
    };
    let is_cuda = effective_dev.starts_with("cuda") || effective_dev == "hybrid";
    let is_mobile_or_edge = host.hardware.os.eq_ignore_ascii_case("android")
        || (effective_dev == "cpu" && host.hardware.physical_cores <= 4);

    let candidates: &[&str] = if is_cuda {
        &["multilingual", "multilingual-l13", "multilingual-l7"]
    } else if is_mobile_or_edge {
        &["multilingual-l7", "multilingual-l13", "multilingual"]
    } else {
        &["multilingual-l13", "multilingual", "multilingual-l7"]
    };

    for &name in candidates {
        if discovered.contains_key(name) {
            return name.to_string();
        }
    }
    "multilingual".to_string()
}

pub fn parse_threads_spec(raw: &str) -> Result<Option<usize>> {
    let t = raw.trim().to_ascii_lowercase();
    if t.is_empty() || t == "auto" || t == "0" {
        return Ok(None);
    }
    let n = t
        .parse::<usize>()
        .map_err(|_| LayaError::Config(format!("invalid --threads '{raw}' (expected 'auto' or integer >= 1)")))?;
    Ok(Some(n.max(1)))
}

fn find_runtime_assets_dir() -> Option<PathBuf> {
    let candidates = [
        PathBuf::from("assets"),
        PathBuf::from("crates/laya-server/assets"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets"),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

// ---------------------------------------------------------------------------------------------
// 1. `doctor`
// ---------------------------------------------------------------------------------------------

pub fn run_doctor(args: &DoctorArgs) -> Result<Value> {
    let host = discover_host_backends();
    let models_dir = resolve_default_models_dir(args.models_dir.clone());
    let quant = args.quant.parse::<QuantFormat>()?;
    let threads = parse_threads_spec(&args.threads)?;

    let ckpts = discover_checkpoints(models_dir.as_deref());
    let loras = discover_loras(args.loras_dir.as_deref(), models_dir.as_deref());

    let mut ckpt_checks = Vec::new();
    let mut ckpt_keys: Vec<_> = ckpts.keys().cloned().collect();
    ckpt_keys.sort();
    for k in &ckpt_keys {
        let p = &ckpts[k];
        let has_cfg = p.join("encoder/config.json").is_file() || p.join("config.json").is_file();
        let has_agent = p.join("rl_agent_config.json").is_file();
        let has_tok = p.join("tokenizer/tokenizer.json").is_file() || p.join("tokenizer.json").is_file();
        let has_weights = p.join("model.safetensors").is_file()
            || p.join("model.q8_0.layaq").is_file()
            || p.join("model.q4_0.layaq").is_file();
        ckpt_checks.push(json!({
            "name": k,
            "path": p.display().to_string(),
            "valid": has_cfg && has_agent && has_tok && has_weights,
            "has_config": has_cfg,
            "has_agent_config": has_agent,
            "has_tokenizer": has_tok,
            "has_weights": has_weights,
        }));
    }

    let port_status = match StdTcpListener::bind(("127.0.0.1", args.port)) {
        Ok(l) => {
            drop(l);
            "available"
        }
        Err(_) => "in_use",
    };

    // Run 1-pass finite + deterministic self-test using synthetic micro-checkpoint on selected backend!
    let (syn_cfg, syn_bytes) = build_synthetic_micro_checkpoint()?;
    let syn_cfg_arc = Arc::new(syn_cfg);
    let syn_weights = LayaModelWeights::from_safetensors_bytes(
        syn_bytes,
        &syn_cfg_arc.encoder,
        syn_cfg_arc.agent.head_layers,
    )?;
    let slots = instantiate_backend_slots(&syn_cfg_arc, &syn_weights, &args.device, quant, threads)?;
    let primary = &slots[0];
    primary.backend.warmup()?;
    let runner = ModelRunner::new(
        "doctor-selftest",
        Arc::clone(&syn_cfg_arc),
        Arc::new(SimpleTestTokenizer::new()),
        Arc::clone(&primary.backend),
        64,
    );

    let q_json = json!({
        "route": {
            "type": "choice",
            "instructions": "Select department",
            "criteria": {"billing": "Payment issue", "support": "Technical issue"}
        }
    });
    let st_json = json!("Customer billed twice on invoice #1042");
    let t0 = Instant::now();
    let r1 = runner.predict_single(&st_json, &q_json, None, &PredictOptions::default())?;
    let r2 = runner.predict_single(&st_json, &q_json, None, &PredictOptions::default())?;
    let selftest_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let p1 = r1["answers"]["route"]["probabilities"]["billing"]
        .as_f64()
        .unwrap_or(f64::NAN);
    let p2 = r2["answers"]["route"]["probabilities"]["billing"]
        .as_f64()
        .unwrap_or(f64::NAN);
    let finite = p1.is_finite() && p2.is_finite() && (0.0..=1.0).contains(&p1);
    let deterministic = finite && (p1 - p2).abs() == 0.0;
    if !finite || !deterministic {
        return Err(LayaError::Backend(format!(
            "doctor self-test failed (finite={finite}, deterministic={deterministic})"
        )));
    }

    let recommended_model = resolve_hardware_auto_model(&args.device, &host, &ckpts);
    let report = json!({
        "status": "ok",
        "os": host.hardware.os,
        "arch": host.hardware.arch,
        "cpu_model": host.hardware.cpu_model,
        "simd_tier": host.hardware.simd_tier.as_str(),
        "logical_cores": host.hardware.logical_cores,
        "physical_or_big_cores": host.hardware.physical_cores,
        "selected_cpu_ids": host.hardware.performance_core_ids,
        "total_ram_mb": host.hardware.total_ram_bytes / (1024 * 1024),
        "available_ram_mb": host.hardware.available_ram_bytes / (1024 * 1024),
        "cuda_devices": host.hardware.cuda_devices,
        "metal_devices": host.metal_devices,
        "wgpu_adapters": host.wgpu_adapters,
        "available_backends": host.available_backends,
        "recommended": {
            "device": host.recommended_device,
            "quant": host.recommended_quant,
            "threads": host.hardware.physical_cores,
            "model": recommended_model,
        },
        "models_dir": models_dir.as_ref().map(|p| p.display().to_string()),
        "checkpoints": ckpt_checks,
        "discovered_loras": loras.keys().collect::<Vec<_>>(),
        "port_check": {
            "port": args.port,
            "status": port_status,
        },
        "selftest": {
            "passed": true,
            "backend": primary.backend.name(),
            "device_info": primary.backend.device_info(),
            "quant": primary.effective_quant.as_str(),
            "finite": finite,
            "deterministic": deterministic,
            "elapsed_ms": (selftest_ms * 100.0).round() / 100.0,
        }
    });

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("=== Laya Native Doctor ===");
        println!(
            "Host       : {}/{} — {}",
            host.hardware.os, host.hardware.arch, host.hardware.cpu_model
        );
        println!(
            "SIMD / CPU : {} | {} performance/physical cores (logical={}) {:?}",
            host.hardware.simd_tier.as_str(),
            host.hardware.physical_cores,
            host.hardware.logical_cores,
            host.hardware.performance_core_ids
        );
        println!(
            "System RAM : {} MB available / {} MB total",
            host.hardware.available_ram_bytes / (1024 * 1024),
            host.hardware.total_ram_bytes / (1024 * 1024)
        );
        if host.hardware.cuda_devices.is_empty() {
            println!("CUDA GPUs  : none detected (dynamic libcuda probe)");
        } else {
            for g in &host.hardware.cuda_devices {
                println!(
                    "CUDA GPU {} : {} (SM {}.{}, {} MB VRAM)",
                    g.index,
                    g.name,
                    g.compute_capability.0,
                    g.compute_capability.1,
                    g.total_vram_bytes / (1024 * 1024)
                );
            }
        }
        if !host.metal_devices.is_empty() {
            for m in &host.metal_devices {
                println!(
                    "Metal GPU {} : {} (unified={}, max_ws={} MB)",
                    m.index, m.name, m.unified_memory, m.recommended_max_working_set_mb
                );
            }
        }
        if host.wgpu_adapters.is_empty() {
            println!("WebGPU     : none enumerated");
        } else {
            for w in &host.wgpu_adapters {
                println!("WebGPU {}   : {} ({} / {})", w.index, w.name, w.backend, w.device_type);
            }
        }
        println!("Checkpoints: {} discovered in {:?}", ckpt_checks.len(), models_dir);
        for c in &ckpt_checks {
            println!(
                "  - {:<16} valid={} ({})",
                c["name"].as_str().unwrap_or(""),
                c["valid"],
                c["path"].as_str().unwrap_or("")
            );
        }
        println!("Port {:<5} : {}", args.port, port_status);
        println!(
            "Self-Test  : PASS (finite + deterministic on {}, {:.2} ms)",
            primary.backend.device_info(),
            selftest_ms
        );
        println!(
            "Recommended: --device {} --quant {} --threads {} --model {}",
            host.recommended_device, host.recommended_quant, host.hardware.physical_cores, recommended_model
        );
    }

    Ok(report)
}

// ---------------------------------------------------------------------------------------------
// 2. `benchmark`
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct WorkloadMetric {
    pub workload: String,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub mean_ms: f64,
    pub decisions_per_sec: f64,
    pub zero_nan_inf: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendBenchEntry {
    pub model: String,
    pub device: String,
    pub backend_name: String,
    pub quant: String,
    pub memory_mb: f64,
    pub argmax_agreement_pct: f64,
    pub max_abs_dp_vs_ref: f64,
    pub workloads: Vec<WorkloadMetric>,
}

pub fn run_benchmark(args: &BenchmarkArgs) -> Result<Value> {
    let host = discover_host_backends();
    let models_dir = resolve_default_models_dir(args.models_dir.clone());
    let quant_req = args.quant.parse::<QuantFormat>()?;
    let threads = parse_threads_spec(&args.threads)?;
    let warmup = args.warmup.max(1);
    let iters = args.iters.max(1);

    let devices: Vec<String> = {
        let d = args.devices.trim().to_ascii_lowercase();
        if d == "auto" {
            vec![host.recommended_device.clone()]
        } else if d == "all" {
            let mut list = Vec::new();
            for g in &host.hardware.cuda_devices {
                if cfg!(feature = "cuda") {
                    list.push(format!("cuda:{}", g.index));
                }
            }
            if !host.metal_devices.is_empty() && cfg!(all(feature = "metal", target_os = "macos")) {
                list.push("metal".to_string());
            }
            if !host.wgpu_adapters.is_empty() && cfg!(feature = "wgpu") {
                list.push("webgpu".to_string());
            }
            list.push("cpu".to_string());
            if list.len() > 1 {
                list.push("hybrid".to_string());
            }
            list
        } else {
            args.devices
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        }
    };

    let disc = discover_checkpoints(models_dir.as_deref());
    let requested_models: Vec<String> = args
        .models
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| normalise_builtin_model(s).unwrap_or(s).to_string())
        .collect();

    let q1 = json!({
        "dept": {
            "type": "choice",
            "instructions": "Route ticket",
            "criteria": {"billing": "Payment/refund", "tech": "Bug/crash", "sales": "Upgrade"}
        }
    });
    let q3 = json!({
        "dept": {
            "type": "choice",
            "instructions": "Route ticket",
            "criteria": {"billing": "Payment/refund", "tech": "Bug/crash", "sales": "Upgrade"}
        },
        "urgency": {
            "type": "score",
            "instructions": "Urgency level",
            "criteria": ["low", "medium", "high", "critical"]
        },
        "escalate": {
            "type": "noul",
            "instructions": "Needs immediate human escalation?"
        }
    });
    let short_state = json!("We were charged twice on enterprise invoice #8841 and SSO login fails.");
    let long_text = "Production incident report: ".to_string()
        + &"Customer checkout API returned HTTP 502 across EU-West gateways while billing webhook retries queued duplicate ledger entries. ".repeat(18);
    let long_state = json!(long_text);
    let batch16_states: Vec<Value> = (0..16)
        .map(|i| json!(format!("Ticket #{i}: duplicate invoice charge and API timeout under load.")))
        .collect();

    let mut all_entries: Vec<BackendBenchEntry> = Vec::new();

    let model_targets: Vec<(String, Option<PathBuf>)> = if requested_models.iter().all(|m| disc.contains_key(m))
        && !requested_models.is_empty()
    {
        requested_models
            .into_iter()
            .map(|m| {
                let p = disc.get(&m).cloned();
                (m, p)
            })
            .collect()
    } else if requested_models.iter().any(|m| disc.contains_key(m)) {
        requested_models
            .into_iter()
            .filter_map(|m| disc.get(&m).cloned().map(|p| (m, Some(p))))
            .collect()
    } else {
        vec![("synthetic-micro".to_string(), None)]
    };

    for (model_name, path_opt) in model_targets {
        let (cfg_arc, weights, tok): (Arc<CheckpointConfig>, LayaModelWeights, Arc<dyn LayaTokenizer>) =
            if let Some(ref p) = path_opt {
                let c = Arc::new(CheckpointConfig::from_checkpoint_dir(p)?);
                let w = LayaModelWeights::open_checkpoint_dir(p, &c.encoder, c.agent.head_layers)?;
                let t: Arc<dyn LayaTokenizer> =
                    if p.join("tokenizer/tokenizer.json").is_file() || p.join("tokenizer.json").is_file() {
                        Arc::new(HfTokenizer::from_checkpoint_dir(p)?)
                    } else {
                        Arc::new(SimpleTestTokenizer::new())
                    };
                (c, w, t)
            } else {
                let (c, bytes) = build_synthetic_micro_checkpoint()?;
                let ca = Arc::new(c);
                let w = LayaModelWeights::from_safetensors_bytes(bytes, &ca.encoder, ca.agent.head_layers)?;
                (ca, w, Arc::new(SimpleTestTokenizer::new()))
            };

        let mut ref_sig: Option<(Vec<String>, Vec<f64>)> = None;

        for dev in &devices {
            let slots = match instantiate_backend_slots(&cfg_arc, &weights, dev, quant_req, threads) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("[benchmark] skipping device '{dev}' on '{model_name}': {e}");
                    continue;
                }
            };
            let mem_bytes: u64 = slots.iter().map(|s| s.backend.memory_bytes()).sum();
            let primary = &slots[0];
            primary.backend.warmup()?;
            let runner = ModelRunner::new(
                &model_name,
                Arc::clone(&cfg_arc),
                Arc::clone(&tok),
                Arc::clone(&primary.backend),
                512,
            );

            // Parity snapshot on `short_x3`
            let parity_val = runner.predict_single(&short_state, &q3, None, &PredictOptions::default())?;
            let (choices, probs) = extract_parity_signature(&parity_val);
            let (agree_pct, max_dp) = if let Some((ref rc, ref rp)) = ref_sig {
                let matches = rc
                    .iter()
                    .zip(&choices)
                    .filter(|(a, b)| a == b)
                    .count();
                let pct = if rc.is_empty() {
                    100.0
                } else {
                    (matches as f64) * 100.0 / (rc.len() as f64)
                };
                let mdp = rp
                    .iter()
                    .zip(&probs)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                (pct, mdp)
            } else {
                ref_sig = Some((choices, probs));
                (100.0, 0.0)
            };

            let mut w_metrics = Vec::new();
            w_metrics.push(measure_workload("short_x1", warmup, iters, 1, || {
                runner.predict_single(&short_state, &q1, None, &PredictOptions::default())
            })?);
            w_metrics.push(measure_workload("short_x3", warmup, iters, 3, || {
                runner.predict_single(&short_state, &q3, None, &PredictOptions::default())
            })?);
            w_metrics.push(measure_workload("long_x3", warmup, iters, 3, || {
                runner.predict_single(&long_state, &q3, None, &PredictOptions::default())
            })?);
            w_metrics.push(measure_workload_vec("batch16x3", warmup, iters, 48, || {
                runner.predict_states(&batch16_states, &q3, None, &PredictOptions::default())
            })?);

            all_entries.push(BackendBenchEntry {
                model: model_name.clone(),
                device: dev.clone(),
                backend_name: primary.backend.name().to_string(),
                quant: primary.effective_quant.as_str().to_string(),
                memory_mb: ((mem_bytes as f64) / (1024.0 * 1024.0) * 100.0).round() / 100.0,
                argmax_agreement_pct: agree_pct,
                max_abs_dp_vs_ref: (max_dp * 10000.0).round() / 10000.0,
                workloads: w_metrics,
            });
        }
    }

    let best = all_entries.iter().min_by(|a, b| {
        let pa = a
            .workloads
            .iter()
            .find(|w| w.workload == "short_x3")
            .map(|w| w.p50_ms)
            .unwrap_or(f64::MAX);
        let pb = b
            .workloads
            .iter()
            .find(|w| w.workload == "short_x3")
            .map(|w| w.p50_ms)
            .unwrap_or(f64::MAX);
        pa.partial_cmp(&pb).unwrap_or(std::cmp::Ordering::Equal)
    });

    let recommendation = if let Some(b) = best {
        json!({
            "device": b.device,
            "quant": b.quant,
            "threads": threads.unwrap_or(host.hardware.physical_cores),
        })
    } else {
        json!({
            "device": host.recommended_device,
            "quant": host.recommended_quant,
            "threads": host.hardware.physical_cores,
        })
    };

    let out = json!({
        "host": {
            "cpu_model": host.hardware.cpu_model,
            "simd_tier": host.hardware.simd_tier.as_str(),
            "physical_cores": host.hardware.physical_cores,
        },
        "results": all_entries,
        "recommended": recommendation,
    });

    if args.json {
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!(
            "{:<14} {:<10} {:<7} {:>8} {:>10} {:>10} {:>10} {:>10} {:>8}",
            "MODEL", "DEVICE", "QUANT", "MEM(MB)", "short_x1", "short_x3", "long_x3", "batch16x3", "max|dp|"
        );
        println!("{}", "-".repeat(95));
        for e in &all_entries {
            let get_p50 = |name: &str| {
                e.workloads
                    .iter()
                    .find(|w| w.workload == name)
                    .map(|w| format!("{:.2}ms", w.p50_ms))
                    .unwrap_or_else(|| "-".into())
            };
            println!(
                "{:<14} {:<10} {:<7} {:>8.1} {:>10} {:>10} {:>10} {:>10} {:>8.4}",
                e.model,
                e.device,
                e.quant,
                e.memory_mb,
                get_p50("short_x1"),
                get_p50("short_x3"),
                get_p50("long_x3"),
                get_p50("batch16x3"),
                e.max_abs_dp_vs_ref,
            );
        }
        println!(
            "\nOptimal configuration: --device {} --quant {} --threads {}",
            recommendation["device"].as_str().unwrap_or("auto"),
            recommendation["quant"].as_str().unwrap_or("auto"),
            recommendation["threads"].as_u64().unwrap_or(1)
        );
    }

    Ok(out)
}

fn extract_parity_signature(val: &Value) -> (Vec<String>, Vec<f64>) {
    let mut choices = Vec::new();
    let mut probs = Vec::new();
    if let Some(ans) = val.get("answers").and_then(Value::as_object) {
        for (_, qv) in ans {
            if let Some(c) = qv.get("choice").and_then(Value::as_str) {
                choices.push(c.to_string());
            } else if let Some(sc) = qv.get("score").and_then(Value::as_f64) {
                choices.push(format!("{:.1}", sc.round()));
            } else if let Some(nl) = qv.get("noul").and_then(Value::as_f64) {
                choices.push(if nl >= 0.5 { "true".into() } else { "false".into() });
            }
            if let Some(pm) = qv.get("probabilities").and_then(Value::as_object) {
                for (_, pv) in pm {
                    if let Some(f) = pv.as_f64() {
                        probs.push(f);
                    }
                }
            } else if let Some(nl) = qv.get("noul").and_then(Value::as_f64) {
                probs.push(nl);
            }
        }
    }
    (choices, probs)
}

fn check_value_finite(v: &Value) -> bool {
    match v {
        Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
        Value::Array(a) => a.iter().all(check_value_finite),
        Value::Object(m) => m.values().all(check_value_finite),
        _ => true,
    }
}

fn measure_workload<F>(
    name: &str,
    warmup: usize,
    iters: usize,
    decisions_per_call: usize,
    mut f: F,
) -> Result<WorkloadMetric>
where
    F: FnMut() -> Result<Value>,
{
    let mut finite_ok = true;
    for _ in 0..warmup {
        let v = f()?;
        finite_ok &= check_value_finite(&v);
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let v = f()?;
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        finite_ok &= check_value_finite(&v);
    }
    Ok(summarize_samples(name, &mut samples, decisions_per_call, finite_ok))
}

fn measure_workload_vec<F>(
    name: &str,
    warmup: usize,
    iters: usize,
    decisions_per_call: usize,
    mut f: F,
) -> Result<WorkloadMetric>
where
    F: FnMut() -> Result<Vec<Value>>,
{
    let mut finite_ok = true;
    for _ in 0..warmup {
        let vs = f()?;
        finite_ok &= vs.iter().all(check_value_finite);
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let vs = f()?;
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        finite_ok &= vs.iter().all(check_value_finite);
    }
    Ok(summarize_samples(name, &mut samples, decisions_per_call, finite_ok))
}

fn summarize_samples(
    name: &str,
    samples: &mut [f64],
    decisions_per_call: usize,
    zero_nan_inf: bool,
) -> WorkloadMetric {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = samples.len().max(1);
    let p50 = samples[(n - 1) / 2];
    let p95 = samples[((n * 95) / 100).min(n - 1)];
    let mean = samples.iter().sum::<f64>() / (n as f64);
    let dps = if mean > 0.0 {
        (decisions_per_call as f64) * 1000.0 / mean
    } else {
        0.0
    };
    WorkloadMetric {
        workload: name.to_string(),
        p50_ms: (p50 * 1000.0).round() / 1000.0,
        p95_ms: (p95 * 1000.0).round() / 1000.0,
        mean_ms: (mean * 1000.0).round() / 1000.0,
        decisions_per_sec: (dps * 10.0).round() / 10.0,
        zero_nan_inf,
    }
}

// ---------------------------------------------------------------------------------------------
// 3. `predict`
// ---------------------------------------------------------------------------------------------

pub async fn run_predict(args: &PredictArgs) -> Result<Value> {
    let state_val: Value = serde_json::from_str(&args.state)
        .unwrap_or_else(|_| Value::String(args.state.clone()));

    let q_raw = if let Some(stripped) = args.questions.strip_prefix('@') {
        std::fs::read_to_string(stripped)?
    } else if Path::new(&args.questions).is_file() {
        std::fs::read_to_string(&args.questions)?
    } else {
        args.questions.clone()
    };
    let questions_val: Value = serde_json::from_str(&q_raw)?;

    let quant = args.quant.parse::<QuantFormat>()?;
    let threads = parse_threads_spec(&args.threads)?;
    let models_dir = resolve_default_models_dir(args.models_dir.clone());
    let effective_model = match args.model.as_deref().map(str::trim) {
        Some(m) if m.eq_ignore_ascii_case("auto") => {
            let host = discover_host_backends();
            let disc = discover_checkpoints(models_dir.as_deref());
            Some(resolve_hardware_auto_model(&args.device, &host, &disc))
        }
        other => other.map(str::to_string),
    };
    let default_model = effective_model
        .clone()
        .unwrap_or_else(|| "multilingual".into());
    let mgr_cfg = ManagerConfig {
        models_dir,
        loras_dir: args.loras_dir.clone(),
        default_device: args.device.clone(),
        default_quant: quant,
        threads,
        preload_spec: "none".into(),
        preload_graceful_if_missing: true,
        lazy_auto_load: true,
        max_loaded: 2,
        idle_unload_secs: 0,
        unload_on_memory_pressure: false,
        question_cache_size: 256,
        default_model,
        auto_task_detection: false,
        jev_strict: args.jev_strict,
    };

    let mgr = ModelManager::new(mgr_cfg).await?;
    let batcher = NativeBatcher::new(mgr, 0.0, 1);
    let opts = PredictOptions {
        max_len: args.max_len,
        head_max_len: args.head_max_len,
        lang: args.lang.clone(),
        min_confidence: args.min_confidence.map(MinConfidenceSpec::Scalar),
        jev_strict: args.jev_strict,
        route: None,
    };

    let (res, _) = batcher
        .submit_single(
            state_val,
            questions_val,
            effective_model.as_deref(),
            None,
            args.lang.as_deref(),
            None,
            opts,
        )
        .await?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(res)
}

// ---------------------------------------------------------------------------------------------
// 4. `serve`
// ---------------------------------------------------------------------------------------------

pub async fn run_serve(args: ServeArgs) -> Result<()> {
    let models_dir = resolve_default_models_dir(args.models_dir.clone());
    if args.download {
        maybe_download_default_checkpoint(models_dir.as_deref())?;
    }

    let quant = args.quant.parse::<QuantFormat>()?;
    let threads = parse_threads_spec(&args.threads)?;
    let needs_auto_model = args.default_model.trim().eq_ignore_ascii_case("auto")
        || args.preload.trim().eq_ignore_ascii_case("auto");
    let auto_tier2_model = if needs_auto_model {
        let host = discover_host_backends();
        let disc = discover_checkpoints(models_dir.as_deref());
        Some(resolve_hardware_auto_model(&args.device, &host, &disc))
    } else {
        None
    };
    let effective_default_model = if args.default_model.trim().eq_ignore_ascii_case("auto") {
        auto_tier2_model.clone().unwrap_or_else(|| "multilingual".into())
    } else {
        args.default_model.clone()
    };
    let preload_raw = if args.preload.trim().eq_ignore_ascii_case("auto") {
        auto_tier2_model.unwrap_or_else(|| "multilingual".into())
    } else {
        args.preload.clone()
    };
    let preload_vision = preload_raw.trim().eq_ignore_ascii_case("all")
        || preload_raw
            .split(',')
            .any(|tok| tok.trim().eq_ignore_ascii_case("vision"));
    let effective_preload = if preload_raw.trim().eq_ignore_ascii_case("all")
        || preload_raw.trim().eq_ignore_ascii_case("none")
    {
        preload_raw
    } else {
        let kept: Vec<&str> = preload_raw
            .split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty() && !t.eq_ignore_ascii_case("vision"))
            .collect();
        if kept.is_empty() {
            "none".into()
        } else {
            kept.join(",")
        }
    };
    let preload_is_default = args.preload.trim().eq_ignore_ascii_case("multilingual")
        || args.preload.trim().eq_ignore_ascii_case("auto");

    let loras_dir = resolve_default_loras_dir(args.loras_dir.clone(), models_dir.as_deref());
    let mgr_cfg = ManagerConfig {
        models_dir,
        loras_dir: loras_dir.clone(),
        default_device: args.device.clone(),
        default_quant: quant,
        threads,
        preload_spec: effective_preload,
        preload_graceful_if_missing: preload_is_default,
        lazy_auto_load: args.lazy_auto_load,
        max_loaded: args.max_loaded,
        idle_unload_secs: args.idle_unload_secs,
        unload_on_memory_pressure: args.unload_on_memory_pressure,
        question_cache_size: args.question_cache_size,
        default_model: effective_default_model,
        auto_task_detection: args.auto_task_detection,
        jev_strict: args.jev_strict,
    };

    let mgr = ModelManager::new(mgr_cfg).await?;
    let batcher = NativeBatcher::new(Arc::clone(&mgr), args.microbatch_ms, args.max_batch);

    let api_key = std::env::var("LAYA_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let vision_worker_url = args
        .vision_worker_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('/').to_string());

    let vision_cfg = args.vision_model.clone().map(|dir| NativeVisionConfig {
        model_dir: dir,
        loras_dir: loras_dir.clone(),
        device: args.vision_device.clone(),
        quant: args.vision_quant.clone(),
        threads,
        jev_strict: args.jev_strict,
    });

    let http_cfg = ServerHttpConfig {
        api_key,
        max_concurrent: args.max_concurrent,
        allow_model_download: args.allow_model_download,
        runtime_assets_dir: find_runtime_assets_dir(),
        datasets_dir: args.datasets_dir.clone(),
        vision_worker_url: vision_worker_url.clone(),
        vision_cfg: vision_cfg.clone(),
    };

    let app_state = AppState::new(Arc::clone(&mgr), batcher, http_cfg);
    if preload_vision
        && let Some(ref vm) = app_state.vision
    {
        let t_v = Instant::now();
        vm.ensure_loaded(None, None).await?;
        eprintln!(
            "[laya-server] preloaded native vision ({}) in {:.1} ms",
            vm.model_path().display(),
            t_v.elapsed().as_secs_f64() * 1000.0
        );
    }
    let vision_summary = if let Some(ref vc) = vision_cfg {
        format!("native({}, dev={})", vc.model_dir.display(), vc.device)
    } else if let Some(ref url) = vision_worker_url {
        format!("worker({url})")
    } else {
        "disabled".to_string()
    };
    let app = build_router(app_state);

    #[cfg(unix)]
    {
        let mgr_sighup = Arc::clone(&mgr);
        tokio::spawn(async move {
            use tokio::signal::unix::{SignalKind, signal};
            if let Ok(mut sig) = signal(SignalKind::hangup()) {
                while sig.recv().await.is_some() {
                    match mgr_sighup.reload_all_active().await {
                        Ok(reloaded) => {
                            eprintln!("[laya-server] SIGHUP hot-reloaded: {:?}", reloaded);
                        }
                        Err(e) => {
                            eprintln!("[laya-server] SIGHUP hot-reload rejected (live models preserved): {e}");
                        }
                    }
                }
            }
        });
    }

    let bind_addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .map_err(|e| LayaError::Io(std::io::Error::new(e.kind(), format!("bind {bind_addr}: {e}"))))?;
    let local_addr = listener.local_addr()?;

    eprintln!(
        "[laya-server] listening on http://{local_addr} | loaded={:?} | preload={} | lazy_auto_load={} | vision={} | playground=http://{local_addr}/playground",
        mgr.loaded_names(),
        args.preload,
        args.lazy_auto_load,
        vision_summary,
    );

    let listener = listener.tap_io(|tcp_stream| {
        let _ = tcp_stream.set_nodelay(true);
    });

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(LayaError::Io)?;

    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut sigterm) = signal(SignalKind::terminate()) {
            sigterm.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

fn maybe_download_default_checkpoint(models_dir: Option<&Path>) -> Result<()> {
    #[cfg(feature = "download")]
    {
        let target_root = models_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("laya_models"));
        let ml_dir = target_root.join("multilingual");
        if ml_dir.join("model.safetensors").is_file() {
            return Ok(());
        }
        std::fs::create_dir_all(ml_dir.join("encoder"))?;
        std::fs::create_dir_all(ml_dir.join("tokenizer"))?;
        let base_url = "https://huggingface.co/convaiinnovations/laya/resolve/main/multilingual";
        let files = [
            ("rl_agent_config.json", "rl_agent_config.json"),
            ("encoder/config.json", "encoder/config.json"),
            ("tokenizer/tokenizer.json", "tokenizer/tokenizer.json"),
            ("model.safetensors", "model.safetensors"),
        ];
        for (remote, local) in files {
            let url = format!("{base_url}/{remote}");
            eprintln!("[laya-server] downloading {url} ...");
            let mut resp = ureq::get(&url)
                .call()
                .map_err(|e| LayaError::Config(format!("download failed for {url}: {e}")))?;
            let bytes = resp
                .body_mut()
                .with_config()
                .limit(2 * 1024 * 1024 * 1024)
                .read_to_vec()
                .map_err(|e| LayaError::Config(format!("download read failed: {e}")))?;
            std::fs::write(ml_dir.join(local), bytes)?;
        }
        Ok(())
    }
    #[cfg(not(feature = "download"))]
    {
        let _ = models_dir;
        Err(LayaError::Config(
            "laya-server was built without the 'download' feature; recompile with `--features download` or provide --models-dir".into(),
        ))
    }
}

// ---------------------------------------------------------------------------------------------
// 5. `export`
// ---------------------------------------------------------------------------------------------

pub fn run_export(args: &ExportArgs) -> Result<Value> {
    let models_dir = resolve_default_models_dir(args.models_dir.clone());
    let ckpts = discover_checkpoints(models_dir.as_deref());
    let canonical = normalise_builtin_model(&args.model).unwrap_or(args.model.as_str());
    let src_dir = ckpts.get(canonical).cloned().ok_or_else(|| {
        LayaError::Config(format!(
            "checkpoint '{}' not found in {:?}",
            args.model, models_dir
        ))
    })?;

    let quant = args.quant.parse::<QuantFormat>()?;
    if !matches!(quant, QuantFormat::Q8_0 | QuantFormat::Q4_0 | QuantFormat::W8A16) {
        return Err(LayaError::Config(format!(
            "export --quant expects q8_0, q4_0, or w8a16, got '{}'",
            args.quant
        )));
    }

    std::fs::create_dir_all(args.out.join("encoder"))?;
    std::fs::create_dir_all(args.out.join("tokenizer"))?;

    let st_src = src_dir.join("model.safetensors");
    let archive = SafeTensorsArchive::open_mmap(&st_src)?;
    let layaq_bytes = export_layaq_bytes(&archive, quant)?;
    let layaq_name = format!("model.{}.layaq", quant.as_str());
    let layaq_dst = args.out.join(&layaq_name);
    std::fs::write(&layaq_dst, &layaq_bytes)?;

    // Copy configs & tokenizer to both nested (`encoder/`, `tokenizer/`) and flat browser paths!
    let copy_first = |srcs: &[PathBuf], dsts: &[PathBuf]| -> Result<()> {
        if let Some(found) = srcs.iter().find(|p| p.is_file()) {
            for d in dsts {
                std::fs::copy(found, d)?;
            }
        }
        Ok(())
    };
    copy_first(
        &[src_dir.join("rl_agent_config.json")],
        &[args.out.join("rl_agent_config.json")],
    )?;
    copy_first(
        &[src_dir.join("encoder/config.json"), src_dir.join("config.json")],
        &[args.out.join("encoder/config.json"), args.out.join("config.json")],
    )?;
    copy_first(
        &[
            src_dir.join("tokenizer/tokenizer.json"),
            src_dir.join("tokenizer.json"),
        ],
        &[
            args.out.join("tokenizer/tokenizer.json"),
            args.out.join("tokenizer.json"),
        ],
    )?;
    copy_first(
        &[
            src_dir.join("tokenizer/tokenizer_config.json"),
            src_dir.join("tokenizer_config.json"),
        ],
        &[
            args.out.join("tokenizer/tokenizer_config.json"),
            args.out.join("tokenizer_config.json"),
        ],
    )?;

    let mut exported_lora = None;
    if let Some(ref lora_name) = args.lora {
        let loras = discover_loras(args.loras_dir.as_deref(), models_dir.as_deref());
        let short = lora_name.split_once(':').map(|(_, a)| a).unwrap_or(lora_name);
        let lp = loras
            .get(lora_name.as_str())
            .or_else(|| loras.get(short))
            .ok_or_else(|| LayaError::Adapter(format!("LoRA '{lora_name}' not found")))?;
        let src_file = if lp.is_dir() {
            let a = lp.join("adapter_model.safetensors");
            if a.is_file() { a } else { lp.join("lora.safetensors") }
        } else {
            lp.clone()
        };
        let dst_name = format!("{short}.safetensors");
        std::fs::copy(&src_file, args.out.join(&dst_name))?;
        exported_lora = Some(dst_name);
    }

    if let Some(assets_dir) = find_runtime_assets_dir() {
        for sdk_file in ["laya-webgpu.js", "laya-webgpu.wasm"] {
            let s = assets_dir.join("sdk").join(sdk_file);
            if s.is_file() {
                let _ = std::fs::copy(&s, args.out.join(sdk_file));
            }
        }
    }

    let manifest = json!({
        "model": canonical,
        "quant": quant.as_str(),
        "weights_file": layaq_name,
        "weights_bytes": layaq_bytes.len(),
        "lora_file": exported_lora,
    });
    std::fs::write(
        args.out.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;

    println!("{}", serde_json::to_string_pretty(&manifest)?);
    Ok(manifest)
}

// ---------------------------------------------------------------------------------------------
// 6. `mcp` (`stdio` local in-process OR `--remote URL` HTTP proxy)
// ---------------------------------------------------------------------------------------------

pub async fn run_mcp(args: McpArgs) -> Result<()> {
    if let Some(ref remote_url) = args.remote
        && !remote_url.trim().is_empty()
    {
        let mcp_url = normalize_remote_mcp_url(remote_url);
        let api_key = args
            .api_key
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        return run_mcp_stdio_loop(McpStdioTarget::Remote { mcp_url, api_key }).await;
    }

    let models_dir = resolve_default_models_dir(args.models_dir.clone());
    let loras_dir = resolve_default_loras_dir(args.loras_dir.clone(), models_dir.as_deref());
    let quant = args.quant.parse::<QuantFormat>()?;
    let threads = parse_threads_spec(&args.threads)?;
    let mgr_cfg = ManagerConfig {
        models_dir,
        loras_dir: loras_dir.clone(),
        default_device: args.device,
        default_quant: quant,
        threads,
        preload_spec: args.preload,
        preload_graceful_if_missing: true,
        lazy_auto_load: true,
        max_loaded: 3,
        idle_unload_secs: 0,
        unload_on_memory_pressure: false,
        question_cache_size: 2048,
        default_model: "multilingual".into(),
        auto_task_detection: false,
        jev_strict: false,
    };

    let mgr = ModelManager::new(mgr_cfg).await?;
    let batcher = NativeBatcher::new(Arc::clone(&mgr), 1.0, 16);
    let vision_worker_url = std::env::var("LAYA_VISION_WORKER_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty());
    let vision_cfg = std::env::var("LAYA_VISION_MODEL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|dir| NativeVisionConfig {
            model_dir: PathBuf::from(dir),
            loras_dir: loras_dir.clone(),
            device: std::env::var("LAYA_VISION_DEVICE").unwrap_or_else(|_| "auto".into()),
            quant: std::env::var("LAYA_VISION_QUANT").unwrap_or_else(|_| "auto".into()),
            threads,
            jev_strict: false,
        });
    let http_cfg = ServerHttpConfig {
        api_key: None,
        max_concurrent: 64,
        allow_model_download: false,
        runtime_assets_dir: None,
        datasets_dir: args.datasets_dir,
        vision_worker_url,
        vision_cfg,
    };
    let app_state = AppState::new(mgr, batcher, http_cfg);
    run_mcp_stdio_loop(McpStdioTarget::Local(app_state)).await
}

// ---------------------------------------------------------------------------------------------
// 7. `export-skill`
// ---------------------------------------------------------------------------------------------

pub fn run_export_skill(args: &ExportSkillArgs) -> Result<Value> {
    let models_dir = resolve_default_models_dir(args.models_dir.clone());
    let loras_dir = resolve_default_loras_dir(args.loras_dir.clone(), models_dir.as_deref());
    let ckpts = discover_checkpoints(models_dir.as_deref());
    let loras = discover_loras(loras_dir.as_deref(), models_dir.as_deref());

    let mut catalog = Vec::new();
    let mut ckpt_keys: Vec<_> = ckpts.keys().cloned().collect();
    ckpt_keys.sort();
    for k in ckpt_keys {
        catalog.push(ModelCatalogEntry {
            name: k.clone(),
            kind: "checkpoint".into(),
            status: "discovered".into(),
            device: None,
            quant: None,
            memory_mb: 0.0,
            idle_secs: None,
            version: None,
            rank: None,
            path: ckpts[&k].display().to_string(),
        });
    }
    let mut lora_keys: Vec<_> = loras.keys().cloned().collect();
    lora_keys.sort();
    for lk in lora_keys {
        catalog.push(ModelCatalogEntry {
            name: if lk.contains(':') {
                lk.clone()
            } else {
                format!("multilingual:{lk}")
            },
            kind: "lora".into(),
            status: "discovered".into(),
            device: None,
            quant: None,
            memory_mb: 0.0,
            idle_secs: None,
            version: None,
            rank: None,
            path: loras[&lk].display().to_string(),
        });
    }

    let (zip_path, zip_bytes) = write_skill_export_to_disk(
        &args.out,
        &args.server_url,
        &catalog,
        models_dir.as_deref(),
        args.schema.as_deref(),
    )?;

    let out = json!({
        "status": "exported",
        "out": args.out.display().to_string(),
        "zip_path": zip_path.display().to_string(),
        "zip_bytes": zip_bytes,
        "server_url": args.server_url,
        "discovered_models": catalog.len(),
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(out)
}

#[cfg(test)]
mod tier2_auto_tests {
    use super::*;
    use crate::backends::HostBackendsSummary;
    use laya_core::{HardwareReport, SimdTier};
    use std::collections::HashMap;

    fn mock_host(os: &str, physical_cores: usize, rec_dev: &str) -> HostBackendsSummary {
        HostBackendsSummary {
            hardware: HardwareReport {
                os: os.to_string(),
                arch: if os == "android" { "aarch64" } else { "x86_64" }.to_string(),
                cpu_model: "mock".to_string(),
                simd_tier: SimdTier::Scalar,
                logical_cores: physical_cores,
                physical_cores,
                performance_core_ids: (0..physical_cores).collect(),
                recommended_threads: physical_cores,
                total_ram_bytes: 8 * 1024 * 1024 * 1024,
                available_ram_bytes: 4 * 1024 * 1024 * 1024,
                cuda_devices: vec![],
            },
            metal_devices: vec![],
            wgpu_adapters: vec![],
            available_backends: vec![rec_dev.to_string()],
            recommended_device: rec_dev.to_string(),
            recommended_quant: if rec_dev == "cuda" { "fp16" } else { "q8_0" }.to_string(),
        }
    }

    #[test]
    fn test_hardware_auto_tier2_selection() {
        let mut all = HashMap::new();
        all.insert("multilingual".to_string(), PathBuf::from("/m/22"));
        all.insert("multilingual-l13".to_string(), PathBuf::from("/m/13"));
        all.insert("multilingual-l7".to_string(), PathBuf::from("/m/7"));

        // CUDA -> full 22L multilingual
        assert_eq!(
            resolve_hardware_auto_model("auto", &mock_host("linux", 14, "cuda"), &all),
            "multilingual"
        );
        // Desktop 6-core CPU / WebGPU -> 13L Bekko pruned model
        assert_eq!(
            resolve_hardware_auto_model("auto", &mock_host("linux", 6, "cpu"), &all),
            "multilingual-l13"
        );
        assert_eq!(
            resolve_hardware_auto_model("auto", &mock_host("linux", 4, "webgpu"), &all),
            "multilingual-l13"
        );
        // Android mobile & 4-core CPU-only edge -> 7L ultra-fast pruned model
        assert_eq!(
            resolve_hardware_auto_model("auto", &mock_host("android", 4, "cpu"), &all),
            "multilingual-l7"
        );
        assert_eq!(
            resolve_hardware_auto_model("auto", &mock_host("linux", 4, "cpu"), &all),
            "multilingual-l7"
        );
        // Graceful fallback when pruned checkpoints are absent
        let mut base_only = HashMap::new();
        base_only.insert("multilingual".to_string(), PathBuf::from("/m/22"));
        assert_eq!(
            resolve_hardware_auto_model("auto", &mock_host("android", 4, "cpu"), &base_only),
            "multilingual"
        );
    }
}
