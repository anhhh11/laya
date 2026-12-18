//! Unified backend discovery & instantiation layer, plus synthetic micro-checkpoint builder for
//! zero-disk `doctor` self-tests and integration testing.

use crate::ref_backend::RefBackend;
use half::f16;
use laya_core::{
    CheckpointConfig, HardwareReport, LayaBackend, LayaError, LayaModelWeights, LayaTokenizer,
    QuantFormat, RawTensorWrite, Result, SpecialTokens, TensorDtype, probe_hardware,
    write_safetensors_bytes,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WgpuDeviceSummary {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub is_software: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetalDeviceInfo {
    pub index: usize,
    pub name: String,
    pub unified_memory: bool,
    pub recommended_max_working_set_mb: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostBackendsSummary {
    pub hardware: HardwareReport,
    pub metal_devices: Vec<MetalDeviceInfo>,
    pub wgpu_adapters: Vec<WgpuDeviceSummary>,
    pub available_backends: Vec<String>,
    pub recommended_device: String,
    pub recommended_quant: String,
}

fn host_cuda_usable(hw: &HardwareReport) -> bool {
    #[cfg(feature = "cuda")]
    {
        let _ = hw;
        laya_cuda::cuda_available()
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = hw;
        false
    }
}

pub fn discover_host_backends() -> HostBackendsSummary {
    let hardware = probe_hardware();
    let metal_devices = probe_metal_devices();
    let wgpu_adapters = probe_wgpu_devices();
    let has_cuda = host_cuda_usable(&hardware);
    let has_metal = !metal_devices.is_empty() && cfg!(all(feature = "metal", target_os = "macos"));
    let has_any_wgpu = !wgpu_adapters.is_empty() && cfg!(feature = "wgpu");
    let has_hw_wgpu = wgpu_adapters.iter().any(|a| !a.is_software) && cfg!(feature = "wgpu");

    let mut available_backends = Vec::new();
    if has_cuda {
        available_backends.push("cuda".to_string());
    }
    if has_metal {
        available_backends.push("metal".to_string());
    }
    if has_any_wgpu {
        available_backends.push("webgpu".to_string());
    }
    available_backends.push("cpu".to_string());
    if has_cuda || has_metal || has_hw_wgpu {
        available_backends.push("hybrid".to_string());
    }

    let (recommended_device, recommended_quant) = select_recommended_device_and_quant_v2(
        has_cuda,
        hardware.cuda_devices.len(),
        has_metal,
        has_hw_wgpu,
        cfg!(target_os = "android"),
    );

    HostBackendsSummary {
        hardware,
        metal_devices,
        wgpu_adapters,
        available_backends,
        recommended_device,
        recommended_quant,
    }
}

pub fn select_recommended_device_and_quant(
    has_cuda: bool,
    cuda_device_count: usize,
    has_hw_wgpu: bool,
    is_android: bool,
) -> (String, String) {
    select_recommended_device_and_quant_v2(has_cuda, cuda_device_count, false, has_hw_wgpu, is_android)
}

pub fn select_recommended_device_and_quant_v2(
    has_cuda: bool,
    cuda_device_count: usize,
    has_metal: bool,
    has_hw_wgpu: bool,
    is_android: bool,
) -> (String, String) {
    if has_cuda {
        let count = cuda_device_count.max(1);
        if count > 1 {
            let list = (0..count)
                .map(|i| format!("cuda:{i}"))
                .collect::<Vec<_>>()
                .join(",");
            (list, "fp16".to_string())
        } else {
            ("cuda:0".to_string(), "fp16".to_string())
        }
    } else if has_metal {
        ("metal".to_string(), "fp16".to_string())
    } else if is_android {
        // On Android (e.g. 4x Cortex-A76 ARMv8.2 sdot = 369 ms, 137 MB RAM vs mobile Adreno WebGPU
        // = 1,055 ms, 350 MB), Multi-ISA NEON/sdot CPU is significantly faster and leaner; explicit
        // `--device webgpu` remains selectable.
        ("cpu".to_string(), "q8_0".to_string())
    } else if has_hw_wgpu {
        ("webgpu".to_string(), "q8_0".to_string())
    } else {
        ("cpu".to_string(), "q8_0".to_string())
    }
}

pub fn probe_metal_devices() -> Vec<MetalDeviceInfo> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        laya_metal::probe_metal_devices()
            .into_iter()
            .map(|d| MetalDeviceInfo {
                index: d.index,
                name: d.name,
                unified_memory: d.unified_memory,
                recommended_max_working_set_mb: d.recommended_max_working_set_bytes / (1024 * 1024),
            })
            .collect()
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        Vec::new()
    }
}

pub fn probe_wgpu_devices() -> Vec<WgpuDeviceSummary> {
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    {
        laya_wgpu::probe_wgpu_adapters()
            .into_iter()
            .map(|a| WgpuDeviceSummary {
                index: a.index,
                name: a.name,
                backend: a.backend,
                device_type: a.device_type,
                is_software: a.is_software,
            })
            .collect()
    }
    #[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
    {
        Vec::new()
    }
}

pub struct BackendSlotSpec {
    pub device_label: String,
    pub effective_quant: QuantFormat,
    pub is_spillover: bool,
    pub backend: Arc<dyn LayaBackend>,
}

/// Instantiate one or more backend worker slots for `(device_spec, quant, threads)`.
/// Supports:
/// - `"auto"`: picks multi-CUDA -> WebGPU -> CPU automatically
/// - `"cuda"` / `"cuda:0"` / `"cuda:0,cuda:1"`: 1 slot per specified GPU
/// - `"webgpu"` / `"wgpu"`: WebGPU compute slot
/// - `"cpu"`: Multi-ISA SIMD CPU slot
/// - `"hybrid"`: Primary fast GPU slot (`cuda:0` or `webgpu`) + secondary `cpu` spillover slot
pub fn instantiate_backend_slots(
    cfg: &CheckpointConfig,
    weights: &LayaModelWeights,
    device_spec: &str,
    quant: QuantFormat,
    threads: Option<usize>,
) -> Result<Vec<BackendSlotSpec>> {
    let spec = device_spec.trim();
    let lower = spec.to_ascii_lowercase();

    if lower.is_empty() || lower == "auto" {
        let host = discover_host_backends();
        return instantiate_backend_slots(
            cfg,
            weights,
            &host.recommended_device,
            quant,
            threads,
        );
    }

    if lower == "hybrid" {
        let host = discover_host_backends();
        let mut slots = Vec::new();
        if !host.hardware.cuda_devices.is_empty() && cfg!(feature = "cuda") {
            let gpu_q = resolve_quant_for("cuda", quant);
            if let Ok(gpu_slot) = build_single_cuda_slot(cfg, weights, 0, gpu_q) {
                slots.push(gpu_slot);
            }
        } else if !host.metal_devices.is_empty() && cfg!(all(feature = "metal", target_os = "macos")) {
            let gpu_q = resolve_quant_for("metal", quant);
            if let Ok(metal_slot) = build_single_metal_slot(cfg, weights, gpu_q) {
                slots.push(metal_slot);
            }
        } else if !host.wgpu_adapters.is_empty() && cfg!(feature = "wgpu") {
            let gpu_q = resolve_quant_for("webgpu", quant);
            if let Ok(wgpu_slot) = build_single_wgpu_slot(cfg, weights, gpu_q) {
                slots.push(wgpu_slot);
            }
        }
        let cpu_q = resolve_quant_for("cpu", quant);
        let mut cpu_slot = build_single_cpu_slot(cfg, weights, cpu_q, threads)?;
        cpu_slot.is_spillover = !slots.is_empty();
        slots.push(cpu_slot);
        return Ok(slots);
    }

    if lower.contains(',') {
        let mut slots = Vec::new();
        for part in lower.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let mut sub = instantiate_backend_slots(cfg, weights, part, quant, threads)?;
            slots.append(&mut sub);
        }
        if slots.is_empty() {
            return Err(LayaError::Config(format!("invalid device spec '{spec}'")));
        }
        return Ok(slots);
    }

    if lower == "cuda" || lower.starts_with("cuda:") {
        let idx = lower
            .strip_prefix("cuda:")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let q = resolve_quant_for("cuda", quant);
        return Ok(vec![build_single_cuda_slot(cfg, weights, idx, q)?]);
    }

    if lower == "metal" || lower == "mps" {
        let q = resolve_quant_for("metal", quant);
        return Ok(vec![build_single_metal_slot(cfg, weights, q)?]);
    }

    if lower == "webgpu" || lower == "wgpu" || lower == "vulkan" {
        let q = resolve_quant_for("webgpu", quant);
        return Ok(vec![build_single_wgpu_slot(cfg, weights, q)?]);
    }

    if lower == "cpu" {
        let q = resolve_quant_for("cpu", quant);
        return Ok(vec![build_single_cpu_slot(cfg, weights, q, threads)?]);
    }

    if lower == "ref" {
        let q = resolve_quant_for("cpu", quant);
        let label = format!("ref:{}", q.as_str());
        let be = RefBackend::load(cfg, weights, q, &label)?;
        return Ok(vec![BackendSlotSpec {
            device_label: "ref".to_string(),
            effective_quant: q,
            is_spillover: false,
            backend: Arc::new(be),
        }]);
    }

    Err(LayaError::Config(format!(
        "unknown device '{spec}' (expected auto, cuda, cuda:0,cuda:1, metal, webgpu, cpu, or hybrid)"
    )))
}

pub fn resolve_quant_for(kind: &str, requested: QuantFormat) -> QuantFormat {
    if requested != QuantFormat::Auto {
        return requested;
    }
    match kind {
        "cuda" | "metal" => QuantFormat::Fp16,
        _ => QuantFormat::Q8_0,
    }
}

fn build_single_metal_slot(
    cfg: &CheckpointConfig,
    weights: &LayaModelWeights,
    quant: QuantFormat,
) -> Result<BackendSlotSpec> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        let be = laya_metal::MetalBackend::load(cfg, weights, quant)?;
        Ok(BackendSlotSpec {
            device_label: "metal".to_string(),
            effective_quant: quant,
            is_spillover: false,
            backend: Arc::new(be),
        })
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (cfg, weights, quant);
        Err(LayaError::Config(
            "native Metal backend is only available on macOS with the 'metal' feature".into(),
        ))
    }
}

fn build_single_cpu_slot(
    cfg: &CheckpointConfig,
    weights: &LayaModelWeights,
    quant: QuantFormat,
    threads: Option<usize>,
) -> Result<BackendSlotSpec> {
    #[cfg(feature = "cpu")]
    {
        let be = laya_cpu::CpuBackend::load(cfg, weights, quant, threads)?;
        Ok(BackendSlotSpec {
            device_label: "cpu".to_string(),
            effective_quant: quant,
            is_spillover: false,
            backend: Arc::new(be),
        })
    }
    #[cfg(not(feature = "cpu"))]
    {
        let _ = threads;
        let label = format!("cpu:{}", quant.as_str());
        let be = RefBackend::load(cfg, weights, quant, &label)?;
        Ok(BackendSlotSpec {
            device_label: "cpu".to_string(),
            effective_quant: quant,
            is_spillover: false,
            backend: Arc::new(be),
        })
    }
}

fn build_single_cuda_slot(
    cfg: &CheckpointConfig,
    weights: &LayaModelWeights,
    device_idx: usize,
    quant: QuantFormat,
) -> Result<BackendSlotSpec> {
    #[cfg(feature = "cuda")]
    {
        let be = laya_cuda::CudaBackend::load(cfg, weights, device_idx, quant)?;
        Ok(BackendSlotSpec {
            device_label: format!("cuda:{device_idx}"),
            effective_quant: quant,
            is_spillover: false,
            backend: Arc::new(be),
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (cfg, weights, device_idx, quant);
        Err(LayaError::Config(
            "laya-server was built without the 'cuda' feature; recompile with --features cuda".into(),
        ))
    }
}

fn build_single_wgpu_slot(
    cfg: &CheckpointConfig,
    weights: &LayaModelWeights,
    quant: QuantFormat,
) -> Result<BackendSlotSpec> {
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    {
        let be = laya_wgpu::WgpuBackend::load(cfg, weights, quant)?;
        Ok(BackendSlotSpec {
            device_label: "webgpu".to_string(),
            effective_quant: quant,
            is_spillover: false,
            backend: Arc::new(be),
        })
    }
    #[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
    {
        let _ = (cfg, weights, quant);
        Err(LayaError::Config(
            "laya-server was built without the 'wgpu' feature; recompile with --features wgpu".into(),
        ))
    }
}

// ---------------------------------------------------------------------------------------------
// Synthetic Micro-Checkpoint + Whitespace Tokenizer (for zero-disk `doctor` & server tests)
// ---------------------------------------------------------------------------------------------

pub struct SimpleTestTokenizer {
    special: SpecialTokens,
}

impl Default for SimpleTestTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl SimpleTestTokenizer {
    pub fn new() -> Self {
        Self {
            special: SpecialTokens {
                pad_id: 0,
                cls_id: 1,
                sep_id: 2,
                mask_id: 3,
                unk_id: 4,
                mask_token: "[MASK]".into(),
            },
        }
    }
}

impl LayaTokenizer for SimpleTestTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let ids = text
            .bytes()
            .take(256)
            .map(|b| 5u32 + ((b as u32) % 120))
            .collect();
        Ok(ids)
    }

    fn special(&self) -> &SpecialTokens {
        &self.special
    }
}

pub fn build_synthetic_micro_checkpoint() -> Result<(CheckpointConfig, Vec<u8>)> {
    let vocab = 128usize;
    let d = 128usize;
    let f_dim = 128usize;
    let enc_json = json!({
        "model_type": "modernbert",
        "vocab_size": vocab,
        "hidden_size": d,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "intermediate_size": f_dim,
        "local_attention": 32,
        "norm_eps": 1e-5,
        "max_position_embeddings": 256,
        "rope_parameters": {
            "full_attention": {"rope_theta": 160000.0},
            "sliding_attention": {"rope_theta": 10000.0}
        }
    });
    let agent_json = json!({
        "encoder": "synthetic-micro",
        "model_name": "laya-rl-agent",
        "head_layers": 2,
        "max_len": 128,
        "head_max_len": 64,
        "temperature": [1.0, 1.0, 1.0],
        "temperature_by_options": {}
    });
    let cfg = CheckpointConfig::from_json_bytes(
        &serde_json::to_vec(&enc_json)?,
        &serde_json::to_vec(&agent_json)?,
    )?;

    let mut entries: Vec<(String, TensorDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    fn add_f16(
        entries: &mut Vec<(String, TensorDtype, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: Vec<usize>,
        scale: f32,
    ) {
        let n: usize = shape.iter().product();
        let bits: Vec<u16> = (0..n)
            .map(|i| {
                let v = (((i * 19 + name.len() * 7) % 29) as f32 - 14.0) * 0.01 * scale;
                f16::from_f32(v).to_bits()
            })
            .collect();
        entries.push((
            name.to_string(),
            TensorDtype::F16,
            shape,
            bytemuck::cast_slice(&bits).to_vec(),
        ));
    }
    fn add_ones_f16(
        entries: &mut Vec<(String, TensorDtype, Vec<usize>, Vec<u8>)>,
        name: &str,
        len: usize,
    ) {
        let bits: Vec<u16> = vec![f16::from_f32(1.0).to_bits(); len];
        entries.push((
            name.to_string(),
            TensorDtype::F16,
            vec![len],
            bytemuck::cast_slice(&bits).to_vec(),
        ));
    }
    fn add_zeros_f16(
        entries: &mut Vec<(String, TensorDtype, Vec<usize>, Vec<u8>)>,
        name: &str,
        len: usize,
    ) {
        let bits: Vec<u16> = vec![f16::from_f32(0.0).to_bits(); len];
        entries.push((
            name.to_string(),
            TensorDtype::F16,
            vec![len],
            bytemuck::cast_slice(&bits).to_vec(),
        ));
    }

    add_f16(&mut entries, "encoder.embeddings.tok_embeddings.weight", vec![vocab, d], 1.0);
    add_ones_f16(&mut entries, "encoder.embeddings.norm.weight", d);
    for i in 0..2 {
        if i > 0 {
            add_ones_f16(&mut entries, &format!("encoder.layers.{i}.attn_norm.weight"), d);
        }
        add_f16(&mut entries, &format!("encoder.layers.{i}.attn.Wqkv.weight"), vec![3 * d, d], 0.5);
        add_f16(&mut entries, &format!("encoder.layers.{i}.attn.Wo.weight"), vec![d, d], 0.5);
        add_ones_f16(&mut entries, &format!("encoder.layers.{i}.mlp_norm.weight"), d);
        add_f16(&mut entries, &format!("encoder.layers.{i}.mlp.Wi.weight"), vec![2 * f_dim, d], 0.5);
        add_f16(&mut entries, &format!("encoder.layers.{i}.mlp.Wo.weight"), vec![d, f_dim], 0.5);
    }
    add_ones_f16(&mut entries, "encoder.final_norm.weight", d);
    add_f16(&mut entries, "type_emb.weight", vec![3, d], 0.2);

    for j in 0..2 {
        let p = format!("head.layers.{j}");
        add_ones_f16(&mut entries, &format!("{p}.norm1.weight"), d);
        add_zeros_f16(&mut entries, &format!("{p}.norm1.bias"), d);
        add_f16(&mut entries, &format!("{p}.self_attn.in_proj_weight"), vec![3 * d, d], 0.5);
        add_zeros_f16(&mut entries, &format!("{p}.self_attn.in_proj_bias"), 3 * d);
        add_f16(&mut entries, &format!("{p}.self_attn.out_proj.weight"), vec![d, d], 0.5);
        add_zeros_f16(&mut entries, &format!("{p}.self_attn.out_proj.bias"), d);
        add_ones_f16(&mut entries, &format!("{p}.norm2.weight"), d);
        add_zeros_f16(&mut entries, &format!("{p}.norm2.bias"), d);
        add_f16(&mut entries, &format!("{p}.linear1.weight"), vec![4 * d, d], 0.5);
        add_zeros_f16(&mut entries, &format!("{p}.linear1_bias_unused"), 0);
        entries.pop();
        add_zeros_f16(&mut entries, &format!("{p}.linear1.bias"), 4 * d);
        add_f16(&mut entries, &format!("{p}.linear2.weight"), vec![d, 4 * d], 0.5);
        add_zeros_f16(&mut entries, &format!("{p}.linear2.bias"), d);
    }

    add_ones_f16(&mut entries, "scorer.0.weight", d);
    add_zeros_f16(&mut entries, "scorer.0.bias", d);
    add_f16(&mut entries, "scorer.1.weight", vec![d, d], 0.8);
    add_zeros_f16(&mut entries, "scorer.1.bias", d);
    add_f16(&mut entries, "scorer.3.weight", vec![1, d], 1.0);
    add_zeros_f16(&mut entries, "scorer.3.bias", 1);

    add_f16(&mut entries, "act_head.0.weight", vec![256, d + 4], 0.8);
    add_zeros_f16(&mut entries, "act_head.0.bias", 256);
    add_f16(&mut entries, "act_head.2.weight", vec![2, 256], 1.0);
    add_zeros_f16(&mut entries, "act_head.2.bias", 2);

    let writes: Vec<RawTensorWrite<'_>> = entries
        .iter()
        .map(|(name, dt, sh, data)| RawTensorWrite {
            name: name.clone(),
            dtype: *dt,
            shape: sh.clone(),
            data,
        })
        .collect();
    let meta = HashMap::new();
    let st_bytes = write_safetensors_bytes(&writes, Some(&meta))?;
    Ok((cfg, st_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_android_auto_picks_cpu_ahead_of_webgpu() {
        assert_eq!(
            select_recommended_device_and_quant(false, 0, true, true),
            ("cpu".to_string(), "q8_0".to_string())
        );
        assert_eq!(
            select_recommended_device_and_quant(false, 0, true, false),
            ("webgpu".to_string(), "q8_0".to_string())
        );
        assert_eq!(
            select_recommended_device_and_quant(true, 2, true, false),
            ("cuda:0,cuda:1".to_string(), "fp16".to_string())
        );
    }
}
