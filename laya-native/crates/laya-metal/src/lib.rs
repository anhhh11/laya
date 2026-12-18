//! `laya-metal`: Native Apple Silicon Metal FP16 + `simdgroup_matrix` + Unified Memory compute
//! backend for Laya on macOS.
//!
//! Eliminates WebGPU translation overhead on Apple Silicon:
//! - Hardware `simdgroup_half8x8` / `simdgroup_float8x8` (`simdgroup_multiply_accumulate`) GEMM
//! - Zero-barrier `simd_sum` small-M GEMV and LayerNorms
//! - True zero-copy `MTLResourceStorageModeShared` Unified Memory input/output buffers
//! - Single `MTLCommandBuffer` + single `MTLComputeCommandEncoder` per forward pass
//! - Inline `set_bytes` parameters with zero per-call bind-group allocations
//! - Full Multi-LoRA, Selective Final Decision Head, and Fused Post-Head support

#[cfg(not(target_os = "macos"))]
use laya_core::{
    CheckpointConfig, ForwardBatch, ForwardOutput, LayaBackend, LayaModelWeights, QuantFormat,
    Result,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetalDeviceSummary {
    pub index: usize,
    pub name: String,
    pub unified_memory: bool,
    pub recommended_max_working_set_bytes: u64,
}

#[cfg(not(target_os = "macos"))]
pub fn probe_metal_devices() -> Vec<MetalDeviceSummary> {
    Vec::new()
}

#[cfg(not(target_os = "macos"))]
pub struct MetalBackend;

#[cfg(not(target_os = "macos"))]
impl MetalBackend {
    pub fn load(
        _cfg: &CheckpointConfig,
        _weights: &LayaModelWeights,
        _quant: QuantFormat,
    ) -> Result<Self> {
        Err(laya_core::LayaError::Backend(
            "laya-metal is only supported on macOS".into(),
        ))
    }
}

#[cfg(not(target_os = "macos"))]
impl LayaBackend for MetalBackend {
    fn name(&self) -> &str {
        "metal"
    }
    fn device_info(&self) -> String {
        "unavailable".into()
    }
    fn memory_bytes(&self) -> u64 {
        0
    }
    fn max_len(&self) -> usize {
        0
    }
    fn forward(&self, _batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
        Err(laya_core::LayaError::Backend(
            "laya-metal is only supported on macOS".into(),
        ))
    }
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use super::MetalDeviceSummary;
    use bytemuck::{Pod, Zeroable};
    use core::ffi::c_void;
    use laya_core::{
        AttentionLayerType, CheckpointConfig, ForwardBatch, ForwardOutput, LayaBackend, LayaError,
        LayaModelWeights, LinearWeight, LoraAdapter, LoraLinearDelta, QuantFormat, Result,
    };
    use metal::{
        Buffer, CommandQueue, CompileOptions, ComputeCommandEncoderRef, ComputePipelineState,
        Device, MTLResourceOptions, MTLSize,
    };
    use objc::rc::autoreleasepool;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    const MSL_SOURCE: &str = include_str!("shaders.metal");

    pub fn probe_metal_devices() -> Vec<MetalDeviceSummary> {
        autoreleasepool(|| {
            Device::all()
                .into_iter()
                .enumerate()
                .map(|(index, dev)| MetalDeviceSummary {
                    index,
                    name: dev.name().to_string(),
                    unified_memory: dev.has_unified_memory(),
                    recommended_max_working_set_bytes: dev.recommended_max_working_set_size(),
                })
                .collect()
        })
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct EmbLnParams {
        m_rows: u32,
        dim: u32,
        vocab_size: u32,
        pad_id: u32,
        eps: f32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct MatmulParams {
        m_rows: u32,
        n_cols: u32,
        k_cols: u32,
        has_bias: u32,
        act_mode: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct LoraParams {
        m_rows: u32,
        n_cols: u32,
        k_cols: u32,
        rank: u32,
        scale: f32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct RopeParams {
        m_rows: u32,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        half_dim: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct SdpaParams {
        batch_size: u32,
        q_len: u32,
        kv_len: u32,
        num_heads: u32,
        head_dim: u32,
        window: u32,
        scale: f32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct AddLnParams {
        m_rows: u32,
        seq_len: u32,
        dim: u32,
        has_residual: u32,
        has_res_bias: u32,
        do_ln: u32,
        has_ln_bias: u32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GegluParams {
        m_rows: u32,
        f_dim: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GatherParams {
        batch_size: u32,
        seq_len: u32,
        sel_len: u32,
        dim: u32,
        has_y: u32,
        pos_offset: u32,
        pos_stride: u32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct PostHeadParams {
        batch_size: u32,
        num_markers: u32,
        sel_stride: u32,
        dim: u32,
        act_h_dim: u32,
        n_act: u32,
        eps: f32,
        _pad0: u32,
    }

    struct MetalPipelines {
        emb_ln_f16: ComputePipelineState,
        matmul_f16_simdgroup: ComputePipelineState,
        matmul_f16_simdgroup_small_m: ComputePipelineState,
        gemv_f16_simd: ComputePipelineState,
        matmul_f32_simdgroup: ComputePipelineState,
        gemv_f32_simd: ComputePipelineState,
        lora_down: ComputePipelineState,
        lora_up_add: ComputePipelineState,
        rope_qkv: ComputePipelineState,
        sdpa_packed_dh64: ComputePipelineState,
        sdpa_packed: ComputePipelineState,
        sdpa_selective: ComputePipelineState,
        add_ln: ComputePipelineState,
        type_emb_ln: ComputePipelineState,
        geglu: ComputePipelineState,
        gather_xy: ComputePipelineState,
        scorer_ln: ComputePipelineState,
        scorer_gelu_linear2_mask: ComputePipelineState,
        logits_to_act_in: ComputePipelineState,
        act_head_out_softmax: ComputePipelineState,
    }

    impl MetalPipelines {
        fn new(device: &Device) -> Result<Self> {
            let opts = CompileOptions::new();
            let lib = device
                .new_library_with_source(MSL_SOURCE, &opts)
                .map_err(|e| LayaError::Backend(format!("Metal MSL compile failed: {e}")))?;
            let mk = |name: &str| -> Result<ComputePipelineState> {
                let f = lib
                    .get_function(name, None)
                    .map_err(|e| LayaError::Backend(format!("Metal function '{name}': {e}")))?;
                device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(|e| LayaError::Backend(format!("Metal pipeline '{name}': {e}")))
            };
            Ok(Self {
                emb_ln_f16: mk("emb_ln_f16")?,
                matmul_f16_simdgroup: mk("matmul_f16_simdgroup")?,
                matmul_f16_simdgroup_small_m: mk("matmul_f16_simdgroup_small_m")?,
                gemv_f16_simd: mk("gemv_f16_simd")?,
                matmul_f32_simdgroup: mk("matmul_f32_simdgroup")?,
                gemv_f32_simd: mk("gemv_f32_simd")?,
                lora_down: mk("lora_down")?,
                lora_up_add: mk("lora_up_add")?,
                rope_qkv: mk("rope_qkv")?,
                sdpa_packed_dh64: mk("sdpa_packed_dh64")?,
                sdpa_packed: mk("sdpa_packed")?,
                sdpa_selective: mk("sdpa_selective")?,
                add_ln: mk("add_ln")?,
                type_emb_ln: mk("type_emb_ln")?,
                geglu: mk("geglu")?,
                gather_xy: mk("gather_xy")?,
                scorer_ln: mk("scorer_ln")?,
                scorer_gelu_linear2_mask: mk("scorer_gelu_linear2_mask")?,
                logits_to_act_in: mk("logits_to_act_in")?,
                act_head_out_softmax: mk("act_head_out_softmax")?,
            })
        }
    }

    enum MetalLinear {
        F16 {
            buf: Buffer,
            rows: usize,
            cols: usize,
            bytes: u64,
        },
        F32 {
            buf: Buffer,
            rows: usize,
            cols: usize,
            bytes: u64,
        },
    }

    impl MetalLinear {
        fn buf(&self) -> &Buffer {
            match self {
                Self::F16 { buf, .. } | Self::F32 { buf, .. } => buf,
            }
        }
        fn rows(&self) -> usize {
            match self {
                Self::F16 { rows, .. } | Self::F32 { rows, .. } => *rows,
            }
        }
        fn cols(&self) -> usize {
            match self {
                Self::F16 { cols, .. } | Self::F32 { cols, .. } => *cols,
            }
        }
        fn bytes(&self) -> u64 {
            match self {
                Self::F16 { bytes, .. } | Self::F32 { bytes, .. } => *bytes,
            }
        }
        fn is_f16(&self) -> bool {
            matches!(self, Self::F16 { .. })
        }
    }

    struct MetalEncoderLayer {
        attention_type: AttentionLayerType,
        sliding_window: u32,
        attn_norm_w: Option<Buffer>,
        wqkv: MetalLinear,
        wo: MetalLinear,
        mlp_norm_w: Buffer,
        wi: MetalLinear,
        wo2: MetalLinear,
    }

    struct MetalHeadLayer {
        norm1_w: Buffer,
        norm1_b: Buffer,
        in_proj_w: MetalLinear,
        in_proj_b: Buffer,
        q_w: Option<MetalLinear>,
        q_b: Option<Buffer>,
        kv_w: Option<MetalLinear>,
        kv_b: Option<Buffer>,
        out_proj_w: MetalLinear,
        out_proj_b: Buffer,
        norm2_w: Buffer,
        norm2_b: Buffer,
        linear1_w: MetalLinear,
        linear1_b: Buffer,
        linear2_w: MetalLinear,
        linear2_b: Buffer,
    }

    struct MetalLoraLinear {
        a_buf: Buffer,
        b_buf: Buffer,
        in_features: u32,
        out_features: u32,
        rank: u32,
        scale: f32,
    }

    struct MetalLoraLayer {
        wqkv: Option<MetalLoraLinear>,
        wo: Option<MetalLoraLinear>,
        wi: Option<MetalLoraLinear>,
        wo2: Option<MetalLoraLinear>,
    }

    struct MetalLoraAdapter {
        max_rank: usize,
        layers: Vec<MetalLoraLayer>,
    }

    struct ScratchBuffers {
        cap_m: usize,
        cap_b: usize,
        cap_s: usize,
        cap_k: usize,
        cap_lora_r: usize,
        // Zero-copy shared host<->GPU I/O buffers
        ids_buf: Buffer,
        lens_buf: Buffer,
        qtype_buf: Buffer,
        sel_pos_buf: Buffer,
        mmask_buf: Buffer,
        comb_out_buf: Buffer,
        // GPU intermediate activation buffers
        x_buf: Buffer,
        y_buf: Buffer,
        proj_buf: Buffer,
        qkv_buf: Buffer,
        attn_out_buf: Buffer,
        wi_out_buf: Buffer,
        g_buf: Buffer,
        head_f1_buf: Buffer,
        x_sel_buf: Buffer,
        y_sel_buf: Buffer,
        q_sel_buf: Buffer,
        attn_sel_buf: Buffer,
        proj_sel_buf: Buffer,
        f1_sel_buf: Buffer,
        mk_norm_buf: Buffer,
        sc_h_buf: Buffer,
        logits_buf: Buffer,
        act_in_buf: Buffer,
        act_h_buf: Buffer,
        lora_tmp_buf: Buffer,
    }

    struct RuntimeState {
        scratch: Option<ScratchBuffers>,
        lora_cache: HashMap<usize, Arc<MetalLoraAdapter>>,
    }

    fn buf_from_slice<T: Pod>(device: &Device, data: &[T]) -> (Buffer, u64) {
        let bytes = core::mem::size_of_val(data).max(16) as u64;
        if data.is_empty() {
            let b = device.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
            (b, bytes)
        } else {
            let b = device.new_buffer_with_data(
                data.as_ptr() as *const c_void,
                core::mem::size_of_val(data) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            (b, core::mem::size_of_val(data) as u64)
        }
    }

    fn upload_linear(device: &Device, lw: &LinearWeight, use_f16: bool) -> Result<MetalLinear> {
        let (rows, cols) = lw.shape();
        if use_f16 {
            let bits = lw.to_f16_bits()?;
            let (buf, bytes) = buf_from_slice(device, &bits);
            Ok(MetalLinear::F16 {
                buf,
                rows,
                cols,
                bytes,
            })
        } else {
            let f32s = lw.to_f32()?;
            let (buf, bytes) = buf_from_slice(device, &f32s);
            Ok(MetalLinear::F32 {
                buf,
                rows,
                cols,
                bytes,
            })
        }
    }

    fn upload_linear_slice(
        device: &Device,
        lw: &LinearWeight,
        row_start: usize,
        row_end: usize,
        use_f16: bool,
    ) -> Result<MetalLinear> {
        let (_r, cols) = lw.shape();
        let rows = row_end - row_start;
        if use_f16 {
            let all = lw.to_f16_bits()?;
            let slice = &all[row_start * cols..row_end * cols];
            let (buf, bytes) = buf_from_slice(device, slice);
            Ok(MetalLinear::F16 {
                buf,
                rows,
                cols,
                bytes,
            })
        } else {
            let all = lw.to_f32()?;
            let slice = &all[row_start * cols..row_end * cols];
            let (buf, bytes) = buf_from_slice(device, slice);
            Ok(MetalLinear::F32 {
                buf,
                rows,
                cols,
                bytes,
            })
        }
    }

    fn write_shared<T: Pod>(buf: &Buffer, data: &[T]) {
        if data.is_empty() {
            return;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(
                data.as_ptr() as *const u8,
                buf.contents() as *mut u8,
                core::mem::size_of_val(data),
            );
        }
    }

    #[inline]
    fn set_params<T: Pod>(enc: &ComputeCommandEncoderRef, idx: u64, val: &T) {
        enc.set_bytes(
            idx,
            core::mem::size_of::<T>() as u64,
            val as *const T as *const c_void,
        );
    }

    pub struct MetalBackend {
        device: Device,
        queue: CommandQueue,
        pipelines: MetalPipelines,
        device_label: String,
        quant_mode: QuantFormat,
        resident_bytes: u64,

        vocab_size: usize,
        pad_id: u32,
        hidden_size: usize,
        intermediate_size: usize,
        num_heads: usize,
        head_dim: usize,
        head_num_heads: usize,
        head_dim_head: usize,
        norm_eps: f32,
        scorer_eps: f32,
        act_h_dim: usize,
        n_act: usize,
        max_seq_len: usize,

        emb_f16: Buffer,
        emb_ln_w: Buffer,
        full_cos: Buffer,
        full_sin: Buffer,
        sliding_cos: Buffer,
        sliding_sin: Buffer,
        encoder_layers: Vec<MetalEncoderLayer>,
        final_norm_w: Buffer,
        type_emb_w: Buffer,
        head_layers: Vec<MetalHeadLayer>,

        scorer_ln_w: Buffer,
        scorer_ln_b: Buffer,
        scorer_w1: MetalLinear,
        scorer_b1: Buffer,
        scorer_w2: Buffer,
        scorer_b2: Buffer,
        act_w1: MetalLinear,
        act_b1: Buffer,
        act_w2: Buffer,
        act_b2: Buffer,
        dummy_buf: Buffer,

        state: Mutex<RuntimeState>,
    }

    // Metal `Device`, `CommandQueue`, `Buffer`, and `ComputePipelineState` are thread-safe in Apple Metal,
    // and all mutable scratch/cache state is guarded by `self.state: Mutex<RuntimeState>`.
    unsafe impl Send for MetalBackend {}
    unsafe impl Sync for MetalBackend {}

    impl MetalBackend {
        pub fn load(
            cfg: &CheckpointConfig,
            weights: &LayaModelWeights,
            quant: QuantFormat,
        ) -> Result<Self> {
            autoreleasepool(|| Self::load_inner(cfg, weights, quant))
        }

        fn load_inner(
            cfg: &CheckpointConfig,
            weights: &LayaModelWeights,
            quant: QuantFormat,
        ) -> Result<Self> {
            let enc = &cfg.encoder;
            if !matches!(enc.head_dim, 32 | 64 | 128) {
                return Err(LayaError::Config(format!(
                    "laya-metal requires encoder head_dim in (32, 64, 128), got {}",
                    enc.head_dim
                )));
            }
            let head_dim_head = enc.decision_head_dim();
            if !matches!(head_dim_head, 32 | 64 | 128) {
                return Err(LayaError::Config(format!(
                    "laya-metal requires decision head_dim in (32, 64, 128), got {head_dim_head}"
                )));
            }

            let device = Device::system_default().ok_or_else(|| {
                LayaError::Backend("no default Apple Metal GPU device found".into())
            })?;
            let queue = device.new_command_queue();
            let pipelines = MetalPipelines::new(&device)?;

            let effective_quant = match quant {
                QuantFormat::Fp32 => QuantFormat::Fp32,
                _ => QuantFormat::Fp16,
            };
            let use_f16 = effective_quant == QuantFormat::Fp16;
            let mut total_bytes: u64 = 0;

            let emb_bits = weights.embeddings.to_f16_bits()?;
            let (emb_f16, sz) = buf_from_slice(&device, &emb_bits);
            total_bytes += sz;
            let (emb_ln_w, sz) = buf_from_slice(&device, &weights.emb_norm_w);
            total_bytes += sz;

            let max_seq_len = cfg
                .agent
                .max_len
                .max(1024)
                .min(enc.max_position_embeddings.min(8192));
            let rope = enc.precompute_rope_tables(max_seq_len, false);
            let (full_cos, s1) = buf_from_slice(&device, &rope.full_cos);
            let (full_sin, s2) = buf_from_slice(&device, &rope.full_sin);
            let (sliding_cos, s3) = buf_from_slice(&device, &rope.sliding_cos);
            let (sliding_sin, s4) = buf_from_slice(&device, &rope.sliding_sin);
            total_bytes += s1 + s2 + s3 + s4;

            let mut encoder_layers = Vec::with_capacity(weights.encoder_layers.len());
            for ly in &weights.encoder_layers {
                let attn_norm_w = ly.attn_norm_w.as_ref().map(|w| {
                    let (b, s) = buf_from_slice(&device, w);
                    total_bytes += s;
                    b
                });
                let wqkv = upload_linear(&device, &ly.wqkv, use_f16)?;
                total_bytes += wqkv.bytes();
                let wo = upload_linear(&device, &ly.wo, use_f16)?;
                total_bytes += wo.bytes();
                let (mlp_norm_w, s) = buf_from_slice(&device, &ly.mlp_norm_w);
                total_bytes += s;
                let wi = upload_linear(&device, &ly.wi, use_f16)?;
                total_bytes += wi.bytes();
                let wo2 = upload_linear(&device, &ly.wo2, use_f16)?;
                total_bytes += wo2.bytes();
                encoder_layers.push(MetalEncoderLayer {
                    attention_type: ly.attention_type,
                    sliding_window: ly.sliding_window as u32,
                    attn_norm_w,
                    wqkv,
                    wo,
                    mlp_norm_w,
                    wi,
                    wo2,
                });
            }

            let (final_norm_w, s1) = buf_from_slice(&device, &weights.final_norm_w);
            let (type_emb_w, s2) = buf_from_slice(&device, &weights.type_emb_w);
            total_bytes += s1 + s2;

            let d = enc.hidden_size;
            let n_head = weights.head_layers.len();
            let mut head_layers = Vec::with_capacity(n_head);
            for (j, hl) in weights.head_layers.iter().enumerate() {
                let (norm1_w, s1) = buf_from_slice(&device, &hl.norm1_w);
                let (norm1_b, s2) = buf_from_slice(&device, &hl.norm1_b);
                let in_proj_w = upload_linear(&device, &hl.in_proj_w, use_f16)?;
                let (in_proj_b, s3) = buf_from_slice(&device, &hl.in_proj_b);
                let out_proj_w = upload_linear(&device, &hl.out_proj_w, use_f16)?;
                let (out_proj_b, s4) = buf_from_slice(&device, &hl.out_proj_b);
                let (norm2_w, s5) = buf_from_slice(&device, &hl.norm2_w);
                let (norm2_b, s6) = buf_from_slice(&device, &hl.norm2_b);
                let linear1_w = upload_linear(&device, &hl.linear1_w, use_f16)?;
                let (linear1_b, s7) = buf_from_slice(&device, &hl.linear1_b);
                let linear2_w = upload_linear(&device, &hl.linear2_w, use_f16)?;
                let (linear2_b, s8) = buf_from_slice(&device, &hl.linear2_b);
                total_bytes += s1
                    + s2
                    + in_proj_w.bytes()
                    + s3
                    + out_proj_w.bytes()
                    + s4
                    + s5
                    + s6
                    + linear1_w.bytes()
                    + s7
                    + linear2_w.bytes()
                    + s8;

                let (q_w, q_b, kv_w, kv_b) = if j + 1 == n_head {
                    let qw = upload_linear_slice(&device, &hl.in_proj_w, 0, d, use_f16)?;
                    let (qb, sq) = buf_from_slice(&device, &hl.in_proj_b[0..d]);
                    let kvw = upload_linear_slice(&device, &hl.in_proj_w, d, 3 * d, use_f16)?;
                    let (kvb, skv) = buf_from_slice(&device, &hl.in_proj_b[d..3 * d]);
                    total_bytes += qw.bytes() + sq + kvw.bytes() + skv;
                    (Some(qw), Some(qb), Some(kvw), Some(kvb))
                } else {
                    (None, None, None, None)
                };

                head_layers.push(MetalHeadLayer {
                    norm1_w,
                    norm1_b,
                    in_proj_w,
                    in_proj_b,
                    q_w,
                    q_b,
                    kv_w,
                    kv_b,
                    out_proj_w,
                    out_proj_b,
                    norm2_w,
                    norm2_b,
                    linear1_w,
                    linear1_b,
                    linear2_w,
                    linear2_b,
                });
            }

            // Calibration-critical scorer & act_head stay strictly FP32!
            let (scorer_ln_w, s1) = buf_from_slice(&device, &weights.scorer.ln_w);
            let (scorer_ln_b, s2) = buf_from_slice(&device, &weights.scorer.ln_b);
            let scorer_w1 = upload_linear(&device, &weights.scorer.w1, false)?;
            let (scorer_b1, s3) = buf_from_slice(&device, &weights.scorer.b1);
            let (scorer_w2, s4) = buf_from_slice(&device, &weights.scorer.w2);
            let (scorer_b2, s5) = buf_from_slice(&device, &[weights.scorer.b2]);
            let act_w1 = upload_linear(&device, &weights.act_head.w1, false)?;
            let (act_b1, s6) = buf_from_slice(&device, &weights.act_head.b1);
            let (act_w2, s7) = buf_from_slice(&device, &weights.act_head.w2);
            let (act_b2, s8) = buf_from_slice(&device, &weights.act_head.b2);
            total_bytes += s1
                + s2
                + scorer_w1.bytes()
                + s3
                + s4
                + s5
                + act_w1.bytes()
                + s6
                + s7
                + s8;

            let (dummy_buf, _) = buf_from_slice(&device, &[0.0f32; 4]);
            let device_label = format!(
                "{} (Native Metal, {})",
                device.name(),
                if device.has_unified_memory() {
                    "UnifiedMemory"
                } else {
                    "Discrete"
                }
            );

            Ok(Self {
                device,
                queue,
                pipelines,
                device_label,
                quant_mode: effective_quant,
                resident_bytes: total_bytes,
                vocab_size: weights.embeddings.vocab_size,
                pad_id: 0,
                hidden_size: d,
                intermediate_size: enc.intermediate_size,
                num_heads: enc.num_attention_heads,
                head_dim: enc.head_dim,
                head_num_heads: enc.decision_head_num_heads(),
                head_dim_head,
                norm_eps: enc.norm_eps,
                scorer_eps: 1e-5,
                act_h_dim: weights.act_head.hidden_dim,
                n_act: weights.act_head.num_actions,
                max_seq_len,
                emb_f16,
                emb_ln_w,
                full_cos,
                full_sin,
                sliding_cos,
                sliding_sin,
                encoder_layers,
                final_norm_w,
                type_emb_w,
                head_layers,
                scorer_ln_w,
                scorer_ln_b,
                scorer_w1,
                scorer_b1,
                scorer_w2,
                scorer_b2,
                act_w1,
                act_b1,
                act_w2,
                act_b2,
                dummy_buf,
                state: Mutex::new(RuntimeState {
                    scratch: None,
                    lora_cache: HashMap::new(),
                }),
            })
        }

        fn ensure_lora(
            &self,
            cache: &mut HashMap<usize, Arc<MetalLoraAdapter>>,
            adapter: &LoraAdapter,
        ) -> Arc<MetalLoraAdapter> {
            let key = (adapter as *const LoraAdapter) as usize;
            if let Some(hit) = cache.get(&key) {
                return Arc::clone(hit);
            }
            if cache.len() >= 16 {
                cache.clear();
            }
            let mut max_rank = 0usize;
            let upload_delta = |delta: &LoraLinearDelta| -> MetalLoraLinear {
                let (a_buf, _) = buf_from_slice(&self.device, &delta.lora_a);
                let (b_buf, _) = buf_from_slice(&self.device, &delta.lora_b);
                MetalLoraLinear {
                    a_buf,
                    b_buf,
                    in_features: delta.in_features as u32,
                    out_features: delta.out_features as u32,
                    rank: delta.rank as u32,
                    scale: delta.scale,
                }
            };
            let mut layers = Vec::with_capacity(self.encoder_layers.len());
            for i in 0..self.encoder_layers.len() {
                if let Some(ld) = adapter.layers.get(i) {
                    for opt in [&ld.wqkv, &ld.wo, &ld.wi, &ld.wo2] {
                        if let Some(d) = opt {
                            max_rank = max_rank.max(d.rank);
                        }
                    }
                    layers.push(MetalLoraLayer {
                        wqkv: ld.wqkv.as_ref().map(&upload_delta),
                        wo: ld.wo.as_ref().map(&upload_delta),
                        wi: ld.wi.as_ref().map(&upload_delta),
                        wo2: ld.wo2.as_ref().map(&upload_delta),
                    });
                } else {
                    layers.push(MetalLoraLayer {
                        wqkv: None,
                        wo: None,
                        wi: None,
                        wo2: None,
                    });
                }
            }
            let gpu_ad = Arc::new(MetalLoraAdapter { max_rank, layers });
            cache.insert(key, Arc::clone(&gpu_ad));
            gpu_ad
        }

        fn ensure_scratch<'s>(
            &self,
            slot: &'s mut Option<ScratchBuffers>,
            m_req: usize,
            b_req: usize,
            s_req: usize,
            k_req: usize,
            lora_r_req: usize,
        ) -> &'s ScratchBuffers {
            let needs_alloc = match slot {
                None => true,
                Some(sc) => {
                    m_req > sc.cap_m
                        || b_req > sc.cap_b
                        || s_req > sc.cap_s
                        || k_req > sc.cap_k
                        || lora_r_req > sc.cap_lora_r
                }
            };
            if needs_alloc {
                let prev = slot.as_ref();
                let cap_m = m_req.max(prev.map_or(256, |p| p.cap_m)).next_power_of_two();
                let cap_b = b_req.max(prev.map_or(8, |p| p.cap_b)).next_power_of_two();
                let cap_s = s_req.max(prev.map_or(16, |p| p.cap_s)).next_power_of_two();
                let cap_k = k_req.max(prev.map_or(16, |p| p.cap_k)).next_power_of_two();
                let cap_lora_r = lora_r_req
                    .max(prev.map_or(16, |p| p.cap_lora_r))
                    .next_power_of_two();

                let d = self.hidden_size;
                let f = self.intermediate_size;
                let ms = cap_b * cap_s;
                let bk = cap_b * cap_k;
                let comb_elems = cap_b * (cap_k + self.n_act);

                let mk_shared = |elems_4b: usize| -> Buffer {
                    self.device.new_buffer(
                        (elems_4b.max(4) * 4) as u64,
                        MTLResourceOptions::StorageModeShared,
                    )
                };
                let mk_private = |elems_4b: usize| -> Buffer {
                    self.device.new_buffer(
                        (elems_4b.max(4) * 4) as u64,
                        MTLResourceOptions::StorageModePrivate,
                    )
                };

                *slot = Some(ScratchBuffers {
                    cap_m,
                    cap_b,
                    cap_s,
                    cap_k,
                    cap_lora_r,
                    ids_buf: mk_shared(cap_m),
                    lens_buf: mk_shared(cap_b),
                    qtype_buf: mk_shared(cap_b),
                    sel_pos_buf: mk_shared(ms),
                    mmask_buf: mk_shared(bk),
                    comb_out_buf: mk_shared(comb_elems),
                    x_buf: mk_private(cap_m * d),
                    y_buf: mk_private(cap_m * d),
                    proj_buf: mk_private(cap_m * d),
                    qkv_buf: mk_private(cap_m * 3 * d),
                    attn_out_buf: mk_private(cap_m * d),
                    wi_out_buf: mk_private(cap_m * 2 * f),
                    g_buf: mk_private(cap_m * f),
                    head_f1_buf: mk_private(cap_m * 4 * d),
                    x_sel_buf: mk_private(ms * d),
                    y_sel_buf: mk_private(ms * d),
                    q_sel_buf: mk_private(ms * d),
                    attn_sel_buf: mk_private(ms * d),
                    proj_sel_buf: mk_private(ms * d),
                    f1_sel_buf: mk_private(ms * 4 * d),
                    mk_norm_buf: mk_private(bk * d),
                    sc_h_buf: mk_private(bk * d),
                    logits_buf: mk_private(bk),
                    act_in_buf: mk_private(cap_b * (d + 4)),
                    act_h_buf: mk_private(cap_b * self.act_h_dim),
                    lora_tmp_buf: mk_private(cap_m * cap_lora_r),
                });
            }
            slot.as_ref().unwrap()
        }

        fn dispatch_matmul(
            &self,
            enc: &ComputeCommandEncoderRef,
            x_buf: &Buffer,
            w: &MetalLinear,
            bias: Option<&Buffer>,
            y_buf: &Buffer,
            m: usize,
            act_mode: u32,
        ) {
            let n = w.rows();
            let k = w.cols();
            let params = MatmulParams {
                m_rows: m as u32,
                n_cols: n as u32,
                k_cols: k as u32,
                has_bias: u32::from(bias.is_some()),
                act_mode,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let b_buf = bias.unwrap_or(&self.dummy_buf);
            if w.is_f16() {
                if m <= 8 {
                    enc.set_compute_pipeline_state(&self.pipelines.gemv_f16_simd);
                    set_params(enc, 0, &params);
                    enc.set_buffer(1, Some(x_buf), 0);
                    enc.set_buffer(2, Some(w.buf()), 0);
                    enc.set_buffer(3, Some(b_buf), 0);
                    enc.set_buffer(4, Some(y_buf), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n.div_ceil(4) as u64, m as u64, 1),
                        MTLSize::new(32, 4, 1),
                    );
                } else if m <= 96 {
                    enc.set_compute_pipeline_state(&self.pipelines.matmul_f16_simdgroup_small_m);
                    set_params(enc, 0, &params);
                    enc.set_buffer(1, Some(x_buf), 0);
                    enc.set_buffer(2, Some(w.buf()), 0);
                    enc.set_buffer(3, Some(b_buf), 0);
                    enc.set_buffer(4, Some(y_buf), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n.div_ceil(32) as u64, m.div_ceil(16) as u64, 1),
                        MTLSize::new(64, 1, 1),
                    );
                } else {
                    enc.set_compute_pipeline_state(&self.pipelines.matmul_f16_simdgroup);
                    set_params(enc, 0, &params);
                    enc.set_buffer(1, Some(x_buf), 0);
                    enc.set_buffer(2, Some(w.buf()), 0);
                    enc.set_buffer(3, Some(b_buf), 0);
                    enc.set_buffer(4, Some(y_buf), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n.div_ceil(64) as u64, m.div_ceil(32) as u64, 1),
                        MTLSize::new(128, 1, 1),
                    );
                }
            } else if m <= 8 {
                enc.set_compute_pipeline_state(&self.pipelines.gemv_f32_simd);
                set_params(enc, 0, &params);
                enc.set_buffer(1, Some(x_buf), 0);
                enc.set_buffer(2, Some(w.buf()), 0);
                enc.set_buffer(3, Some(b_buf), 0);
                enc.set_buffer(4, Some(y_buf), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(n.div_ceil(4) as u64, m as u64, 1),
                    MTLSize::new(32, 4, 1),
                );
            } else {
                enc.set_compute_pipeline_state(&self.pipelines.matmul_f32_simdgroup);
                set_params(enc, 0, &params);
                enc.set_buffer(1, Some(x_buf), 0);
                enc.set_buffer(2, Some(w.buf()), 0);
                enc.set_buffer(3, Some(b_buf), 0);
                enc.set_buffer(4, Some(y_buf), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(n.div_ceil(32) as u64, m.div_ceil(32) as u64, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
        }

        fn dispatch_lora(
            &self,
            enc: &ComputeCommandEncoderRef,
            x_buf: &Buffer,
            lora: &MetalLoraLinear,
            lora_tmp: &Buffer,
            y_inout: &Buffer,
            m: usize,
        ) {
            if lora.rank == 0 || m == 0 {
                return;
            }
            let params = LoraParams {
                m_rows: m as u32,
                n_cols: lora.out_features,
                k_cols: lora.in_features,
                rank: lora.rank,
                scale: lora.scale,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            enc.set_compute_pipeline_state(&self.pipelines.lora_down);
            set_params(enc, 0, &params);
            enc.set_buffer(1, Some(x_buf), 0);
            enc.set_buffer(2, Some(&lora.a_buf), 0);
            enc.set_buffer(3, Some(lora_tmp), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(lora.rank as u64, m as u64, 1),
                MTLSize::new(32, 1, 1),
            );

            enc.set_compute_pipeline_state(&self.pipelines.lora_up_add);
            set_params(enc, 0, &params);
            enc.set_buffer(1, Some(lora_tmp), 0);
            enc.set_buffer(2, Some(&lora.b_buf), 0);
            enc.set_buffer(3, Some(y_inout), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(lora.out_features.div_ceil(64) as u64, m as u64, 1),
                MTLSize::new(64, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_add_ln(
            &self,
            enc: &ComputeCommandEncoderRef,
            x_inout: &Buffer,
            r_in: Option<&Buffer>,
            res_bias: Option<&Buffer>,
            ln_w: Option<&Buffer>,
            ln_b: Option<&Buffer>,
            y_out: Option<&Buffer>,
            m: usize,
            seq_len: usize,
            eps: f32,
        ) {
            let params = AddLnParams {
                m_rows: m as u32,
                seq_len: seq_len as u32,
                dim: self.hidden_size as u32,
                has_residual: u32::from(r_in.is_some()),
                has_res_bias: u32::from(res_bias.is_some()),
                do_ln: u32::from(ln_w.is_some() && y_out.is_some()),
                has_ln_bias: u32::from(ln_b.is_some()),
                eps,
            };
            enc.set_compute_pipeline_state(&self.pipelines.add_ln);
            set_params(enc, 0, &params);
            enc.set_buffer(1, Some(x_inout), 0);
            enc.set_buffer(2, Some(r_in.unwrap_or(&self.dummy_buf)), 0);
            enc.set_buffer(3, Some(res_bias.unwrap_or(&self.dummy_buf)), 0);
            enc.set_buffer(4, Some(ln_w.unwrap_or(&self.dummy_buf)), 0);
            enc.set_buffer(5, Some(ln_b.unwrap_or(&self.dummy_buf)), 0);
            enc.set_buffer(6, Some(y_out.unwrap_or(&self.dummy_buf)), 0);
            enc.dispatch_thread_groups(MTLSize::new(m as u64, 1, 1), MTLSize::new(256, 1, 1));
        }

        fn forward_inner(&self, batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
            let b_sz = batch.batch_size;
            let seq_len = batch.seq_len;
            let k_orig = batch.num_markers;
            if b_sz == 0 || seq_len == 0 {
                return Ok(ForwardOutput {
                    logits: Vec::new(),
                    act_probs: Vec::new(),
                });
            }
            if seq_len > self.max_seq_len {
                return Err(LayaError::Backend(format!(
                    "sequence length {seq_len} exceeds laya-metal RoPE table ({})",
                    self.max_seq_len
                )));
            }

            let m_rows = b_sz * seq_len;
            let k_eff = k_orig.max(1);
            let s_len = 1 + k_eff;
            let d = self.hidden_size;
            let f = self.intermediate_size;
            let use_selective = !self.head_layers.is_empty() && s_len < seq_len;

            let mut sel_pos = vec![0i32; b_sz * s_len];
            let mut mmask_i32 = vec![0i32; b_sz * k_eff];
            for b in 0..b_sz {
                sel_pos[b * s_len] = 0;
                if k_orig == 0 {
                    sel_pos[b * s_len + 1] = 0;
                    mmask_i32[b * k_eff] = 0;
                } else {
                    for k in 0..k_orig {
                        let p = batch.marker_pos[b * k_orig + k]
                            .max(0)
                            .min((seq_len.saturating_sub(1)) as i32);
                        sel_pos[b * s_len + 1 + k] = p;
                        mmask_i32[b * k_eff + k] = i32::from(batch.marker_mask[b * k_orig + k] != 0);
                    }
                }
            }

            let mut rt = self
                .state
                .lock()
                .map_err(|_| LayaError::Backend("laya-metal state mutex poisoned".into()))?;
            let gpu_lora = batch
                .adapter
                .filter(|a| a.rank > 0 && !a.layers.is_empty())
                .map(|a| self.ensure_lora(&mut rt.lora_cache, a));
            let lora_r = gpu_lora.as_ref().map_or(1, |l| l.max_rank.max(1));

            let sc = self.ensure_scratch(&mut rt.scratch, m_rows, b_sz, s_len, k_eff, lora_r);

            // Zero-copy UMA writes directly into shared buffers
            write_shared(&sc.ids_buf, batch.input_ids);
            write_shared(&sc.lens_buf, batch.lens);
            write_shared(&sc.qtype_buf, batch.qtype);
            write_shared(&sc.sel_pos_buf, &sel_pos);
            write_shared(&sc.mmask_buf, &mmask_i32);

            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();

            // 1. Embeddings + Embedding LayerNorm -> x_buf & y_buf
            {
                let params = EmbLnParams {
                    m_rows: m_rows as u32,
                    dim: d as u32,
                    vocab_size: self.vocab_size as u32,
                    pad_id: self.pad_id,
                    eps: self.norm_eps,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                enc.set_compute_pipeline_state(&self.pipelines.emb_ln_f16);
                set_params(enc, 0, &params);
                enc.set_buffer(1, Some(&sc.ids_buf), 0);
                enc.set_buffer(2, Some(&self.emb_f16), 0);
                enc.set_buffer(3, Some(&self.emb_ln_w), 0);
                enc.set_buffer(4, Some(&sc.x_buf), 0);
                enc.set_buffer(5, Some(&sc.y_buf), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(m_rows as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
            }

            // 2. Encoder Layers
            let enc_scale = 1.0f32 / (self.head_dim as f32).sqrt();
            let half = self.head_dim / 2;
            let nl = self.encoder_layers.len();
            for (i, ly) in self.encoder_layers.iter().enumerate() {
                let lora_ly = gpu_lora.as_ref().and_then(|l| l.layers.get(i));

                // Wqkv + optional LoRA
                self.dispatch_matmul(enc, &sc.y_buf, &ly.wqkv, None, &sc.qkv_buf, m_rows, 0);
                if let Some(ll) = lora_ly.and_then(|l| l.wqkv.as_ref()) {
                    self.dispatch_lora(enc, &sc.y_buf, ll, &sc.lora_tmp_buf, &sc.qkv_buf, m_rows);
                }

                // In-place RoPE
                {
                    let (cos_b, sin_b) = match ly.attention_type {
                        AttentionLayerType::FullAttention => (&self.full_cos, &self.full_sin),
                        AttentionLayerType::SlidingAttention => (&self.sliding_cos, &self.sliding_sin),
                    };
                    let params = RopeParams {
                        m_rows: m_rows as u32,
                        seq_len: seq_len as u32,
                        num_heads: self.num_heads as u32,
                        head_dim: self.head_dim as u32,
                        half_dim: half as u32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    enc.set_compute_pipeline_state(&self.pipelines.rope_qkv);
                    set_params(enc, 0, &params);
                    enc.set_buffer(1, Some(cos_b), 0);
                    enc.set_buffer(2, Some(sin_b), 0);
                    enc.set_buffer(3, Some(&sc.qkv_buf), 0);
                    let total_qk = 2 * self.num_heads * half;
                    enc.dispatch_thread_groups(
                        MTLSize::new(total_qk.div_ceil(64) as u64, m_rows as u64, 1),
                        MTLSize::new(64, 1, 1),
                    );
                }

                // Online-softmax FlashAttention (global or sliding window W=64)
                {
                    let params = SdpaParams {
                        batch_size: b_sz as u32,
                        q_len: seq_len as u32,
                        kv_len: seq_len as u32,
                        num_heads: self.num_heads as u32,
                        head_dim: self.head_dim as u32,
                        window: ly.sliding_window,
                        scale: enc_scale,
                        _pad0: 0,
                    };
                    if self.head_dim == 64 {
                        enc.set_compute_pipeline_state(&self.pipelines.sdpa_packed_dh64);
                    } else {
                        enc.set_compute_pipeline_state(&self.pipelines.sdpa_packed);
                    }
                    set_params(enc, 0, &params);
                    enc.set_buffer(1, Some(&sc.qkv_buf), 0);
                    enc.set_buffer(2, Some(&sc.lens_buf), 0);
                    enc.set_buffer(3, Some(&sc.attn_out_buf), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(seq_len.div_ceil(32) as u64, (b_sz * self.num_heads) as u64, 1),
                        MTLSize::new(32, 1, 1),
                    );
                }

                // Wo + LoRA + Residual Add + mlp_norm -> y_buf
                self.dispatch_matmul(enc, &sc.attn_out_buf, &ly.wo, None, &sc.proj_buf, m_rows, 0);
                if let Some(ll) = lora_ly.and_then(|l| l.wo.as_ref()) {
                    self.dispatch_lora(enc, &sc.attn_out_buf, ll, &sc.lora_tmp_buf, &sc.proj_buf, m_rows);
                }
                self.dispatch_add_ln(
                    enc,
                    &sc.x_buf,
                    Some(&sc.proj_buf),
                    None,
                    Some(&ly.mlp_norm_w),
                    None,
                    Some(&sc.y_buf),
                    m_rows,
                    seq_len,
                    self.norm_eps,
                );

                // Wi + LoRA + exact erf-GeGLU
                self.dispatch_matmul(enc, &sc.y_buf, &ly.wi, None, &sc.wi_out_buf, m_rows, 0);
                if let Some(ll) = lora_ly.and_then(|l| l.wi.as_ref()) {
                    self.dispatch_lora(enc, &sc.y_buf, ll, &sc.lora_tmp_buf, &sc.wi_out_buf, m_rows);
                }
                {
                    let params = GegluParams {
                        m_rows: m_rows as u32,
                        f_dim: f as u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    enc.set_compute_pipeline_state(&self.pipelines.geglu);
                    set_params(enc, 0, &params);
                    enc.set_buffer(1, Some(&sc.wi_out_buf), 0);
                    enc.set_buffer(2, Some(&sc.g_buf), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(f.div_ceil(256) as u64, m_rows as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }

                // Wo2 + LoRA + Residual Add + next attn_norm (or final_norm) -> y_buf
                self.dispatch_matmul(enc, &sc.g_buf, &ly.wo2, None, &sc.proj_buf, m_rows, 0);
                if let Some(ll) = lora_ly.and_then(|l| l.wo2.as_ref()) {
                    self.dispatch_lora(enc, &sc.g_buf, ll, &sc.lora_tmp_buf, &sc.proj_buf, m_rows);
                }
                let nxt_ln = if i + 1 < nl {
                    self.encoder_layers[i + 1]
                        .attn_norm_w
                        .as_ref()
                        .unwrap_or(&self.final_norm_w)
                } else {
                    &self.final_norm_w
                };
                self.dispatch_add_ln(
                    enc,
                    &sc.x_buf,
                    Some(&sc.proj_buf),
                    None,
                    Some(nxt_ln),
                    None,
                    Some(&sc.y_buf),
                    m_rows,
                    seq_len,
                    self.norm_eps,
                );
            }

            // 3. Decision Head Layers
            let n_head = self.head_layers.len();
            let head_scale = 1.0f32 / (self.head_dim_head as f32).sqrt();
            if n_head == 0 {
                let params = AddLnParams {
                    m_rows: m_rows as u32,
                    seq_len: seq_len as u32,
                    dim: d as u32,
                    has_residual: 1,
                    has_res_bias: 1,
                    do_ln: 0,
                    has_ln_bias: 0,
                    eps: 1e-5,
                };
                enc.set_compute_pipeline_state(&self.pipelines.type_emb_ln);
                set_params(enc, 0, &params);
                enc.set_buffer(1, Some(&sc.x_buf), 0);
                enc.set_buffer(2, Some(&sc.y_buf), 0);
                enc.set_buffer(3, Some(&self.type_emb_w), 0);
                enc.set_buffer(4, Some(&self.dummy_buf), 0);
                enc.set_buffer(5, Some(&self.dummy_buf), 0);
                enc.set_buffer(6, Some(&sc.qtype_buf), 0);
                enc.set_buffer(7, Some(&self.dummy_buf), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(m_rows as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
            } else {
                // Head entry: X = Y_enc + type_emb[qtype], proj_buf = LN(X, head[0].norm1)
                {
                    let h0 = &self.head_layers[0];
                    let params = AddLnParams {
                        m_rows: m_rows as u32,
                        seq_len: seq_len as u32,
                        dim: d as u32,
                        has_residual: 1,
                        has_res_bias: 1,
                        do_ln: 1,
                        has_ln_bias: 1,
                        eps: 1e-5,
                    };
                    enc.set_compute_pipeline_state(&self.pipelines.type_emb_ln);
                    set_params(enc, 0, &params);
                    enc.set_buffer(1, Some(&sc.x_buf), 0);
                    enc.set_buffer(2, Some(&sc.y_buf), 0);
                    enc.set_buffer(3, Some(&self.type_emb_w), 0);
                    enc.set_buffer(4, Some(&h0.norm1_w), 0);
                    enc.set_buffer(5, Some(&h0.norm1_b), 0);
                    enc.set_buffer(6, Some(&sc.qtype_buf), 0);
                    enc.set_buffer(7, Some(&sc.proj_buf), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(m_rows as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }

                let full_head_end = if use_selective { n_head - 1 } else { n_head };
                for j in 0..full_head_end {
                    let hl = &self.head_layers[j];
                    // in_proj (reads proj_buf) -> qkv_buf
                    self.dispatch_matmul(
                        enc,
                        &sc.proj_buf,
                        &hl.in_proj_w,
                        Some(&hl.in_proj_b),
                        &sc.qkv_buf,
                        m_rows,
                        0,
                    );
                    // Full bidirectional SDPA
                    {
                        let params = SdpaParams {
                            batch_size: b_sz as u32,
                            q_len: seq_len as u32,
                            kv_len: seq_len as u32,
                            num_heads: self.head_num_heads as u32,
                            head_dim: self.head_dim_head as u32,
                            window: 0,
                            scale: head_scale,
                            _pad0: 0,
                        };
                        if self.head_dim_head == 64 {
                            enc.set_compute_pipeline_state(&self.pipelines.sdpa_packed_dh64);
                        } else {
                            enc.set_compute_pipeline_state(&self.pipelines.sdpa_packed);
                        }
                        set_params(enc, 0, &params);
                        enc.set_buffer(1, Some(&sc.qkv_buf), 0);
                        enc.set_buffer(2, Some(&sc.lens_buf), 0);
                        enc.set_buffer(3, Some(&sc.attn_out_buf), 0);
                        enc.dispatch_thread_groups(
                            MTLSize::new(
                                seq_len.div_ceil(32) as u64,
                                (b_sz * self.head_num_heads) as u64,
                                1,
                            ),
                            MTLSize::new(32, 1, 1),
                        );
                    }
                    // out_proj -> y_buf; residual + norm2 -> proj_buf
                    self.dispatch_matmul(
                        enc,
                        &sc.attn_out_buf,
                        &hl.out_proj_w,
                        None,
                        &sc.y_buf,
                        m_rows,
                        0,
                    );
                    self.dispatch_add_ln(
                        enc,
                        &sc.x_buf,
                        Some(&sc.y_buf),
                        Some(&hl.out_proj_b),
                        Some(&hl.norm2_w),
                        Some(&hl.norm2_b),
                        Some(&sc.proj_buf),
                        m_rows,
                        seq_len,
                        1e-5,
                    );
                    // FFN linear1 (ReLU) -> head_f1_buf; linear2 -> y_buf
                    self.dispatch_matmul(
                        enc,
                        &sc.proj_buf,
                        &hl.linear1_w,
                        Some(&hl.linear1_b),
                        &sc.head_f1_buf,
                        m_rows,
                        1,
                    );
                    self.dispatch_matmul(
                        enc,
                        &sc.head_f1_buf,
                        &hl.linear2_w,
                        None,
                        &sc.y_buf,
                        m_rows,
                        0,
                    );
                    if j + 1 < n_head {
                        let nxt = &self.head_layers[j + 1];
                        self.dispatch_add_ln(
                            enc,
                            &sc.x_buf,
                            Some(&sc.y_buf),
                            Some(&hl.linear2_b),
                            Some(&nxt.norm1_w),
                            Some(&nxt.norm1_b),
                            Some(&sc.proj_buf),
                            m_rows,
                            seq_len,
                            1e-5,
                        );
                    } else {
                        self.dispatch_add_ln(
                            enc,
                            &sc.x_buf,
                            Some(&sc.y_buf),
                            Some(&hl.linear2_b),
                            None,
                            None,
                            None,
                            m_rows,
                            seq_len,
                            1e-5,
                        );
                    }
                }
            }

            // 4. Selective Final Decision Head Layer OR Gather [CLS] + Markers -> x_sel_buf
            let ms = b_sz * s_len;
            if use_selective {
                let h_last = self.head_layers.last().unwrap();
                // KV [M, 2*D] into qkv_buf
                self.dispatch_matmul(
                    enc,
                    &sc.proj_buf,
                    h_last.kv_w.as_ref().unwrap(),
                    h_last.kv_b.as_ref(),
                    &sc.qkv_buf,
                    m_rows,
                    0,
                );
                // Gather X & normed Y (proj_buf) into x_sel_buf & y_sel_buf
                {
                    let params = GatherParams {
                        batch_size: b_sz as u32,
                        seq_len: seq_len as u32,
                        sel_len: s_len as u32,
                        dim: d as u32,
                        has_y: 1,
                        pos_offset: 0,
                        pos_stride: s_len as u32,
                        _pad0: 0,
                    };
                    enc.set_compute_pipeline_state(&self.pipelines.gather_xy);
                    set_params(enc, 0, &params);
                    enc.set_buffer(1, Some(&sc.x_buf), 0);
                    enc.set_buffer(2, Some(&sc.proj_buf), 0);
                    enc.set_buffer(3, Some(&sc.sel_pos_buf), 0);
                    enc.set_buffer(4, Some(&sc.x_sel_buf), 0);
                    enc.set_buffer(5, Some(&sc.y_sel_buf), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(d.div_ceil(256) as u64, ms as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                // Q_sel [B*S, D]
                self.dispatch_matmul(
                    enc,
                    &sc.y_sel_buf,
                    h_last.q_w.as_ref().unwrap(),
                    h_last.q_b.as_ref(),
                    &sc.q_sel_buf,
                    ms,
                    0,
                );
                // Selective SDPA
                {
                    let params = SdpaParams {
                        batch_size: b_sz as u32,
                        q_len: s_len as u32,
                        kv_len: seq_len as u32,
                        num_heads: self.head_num_heads as u32,
                        head_dim: self.head_dim_head as u32,
                        window: 0,
                        scale: head_scale,
                        _pad0: 0,
                    };
                    enc.set_compute_pipeline_state(&self.pipelines.sdpa_selective);
                    set_params(enc, 0, &params);
                    enc.set_buffer(1, Some(&sc.q_sel_buf), 0);
                    enc.set_buffer(2, Some(&sc.qkv_buf), 0);
                    enc.set_buffer(3, Some(&sc.lens_buf), 0);
                    enc.set_buffer(4, Some(&sc.attn_sel_buf), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(s_len.div_ceil(4) as u64, (b_sz * self.head_num_heads) as u64, 1),
                        MTLSize::new(16, 4, 1),
                    );
                }
                // out_proj_sel + LN2 + FFN_sel + final residual into x_sel_buf
                self.dispatch_matmul(
                    enc,
                    &sc.attn_sel_buf,
                    &h_last.out_proj_w,
                    None,
                    &sc.proj_sel_buf,
                    ms,
                    0,
                );
                self.dispatch_add_ln(
                    enc,
                    &sc.x_sel_buf,
                    Some(&sc.proj_sel_buf),
                    Some(&h_last.out_proj_b),
                    Some(&h_last.norm2_w),
                    Some(&h_last.norm2_b),
                    Some(&sc.y_sel_buf),
                    ms,
                    s_len,
                    1e-5,
                );
                self.dispatch_matmul(
                    enc,
                    &sc.y_sel_buf,
                    &h_last.linear1_w,
                    Some(&h_last.linear1_b),
                    &sc.f1_sel_buf,
                    ms,
                    1,
                );
                self.dispatch_matmul(
                    enc,
                    &sc.f1_sel_buf,
                    &h_last.linear2_w,
                    None,
                    &sc.proj_sel_buf,
                    ms,
                    0,
                );
                self.dispatch_add_ln(
                    enc,
                    &sc.x_sel_buf,
                    Some(&sc.proj_sel_buf),
                    Some(&h_last.linear2_b),
                    None,
                    None,
                    None,
                    ms,
                    s_len,
                    1e-5,
                );
            } else {
                let params = GatherParams {
                    batch_size: b_sz as u32,
                    seq_len: seq_len as u32,
                    sel_len: s_len as u32,
                    dim: d as u32,
                    has_y: 0,
                    pos_offset: 0,
                    pos_stride: s_len as u32,
                    _pad0: 0,
                };
                enc.set_compute_pipeline_state(&self.pipelines.gather_xy);
                set_params(enc, 0, &params);
                enc.set_buffer(1, Some(&sc.x_buf), 0);
                enc.set_buffer(2, Some(&self.dummy_buf), 0);
                enc.set_buffer(3, Some(&sc.sel_pos_buf), 0);
                enc.set_buffer(4, Some(&sc.x_sel_buf), 0);
                enc.set_buffer(5, Some(&self.dummy_buf), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(d.div_ceil(256) as u64, ms as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
            }

            // 5. Fused Post-Head (strictly FP32)
            let ph_params = PostHeadParams {
                batch_size: b_sz as u32,
                num_markers: k_eff as u32,
                sel_stride: s_len as u32,
                dim: d as u32,
                act_h_dim: self.act_h_dim as u32,
                n_act: self.n_act as u32,
                eps: self.scorer_eps,
                _pad0: 0,
            };
            let bk = b_sz * k_eff;

            // 5a. scorer_ln
            enc.set_compute_pipeline_state(&self.pipelines.scorer_ln);
            set_params(enc, 0, &ph_params);
            enc.set_buffer(1, Some(&sc.x_sel_buf), 0);
            enc.set_buffer(2, Some(&self.scorer_ln_w), 0);
            enc.set_buffer(3, Some(&self.scorer_ln_b), 0);
            enc.set_buffer(4, Some(&sc.mk_norm_buf), 0);
            enc.dispatch_thread_groups(MTLSize::new(bk as u64, 1, 1), MTLSize::new(256, 1, 1));

            // 5b. scorer Linear1 (FP32)
            self.dispatch_matmul(
                enc,
                &sc.mk_norm_buf,
                &self.scorer_w1,
                Some(&self.scorer_b1),
                &sc.sc_h_buf,
                bk,
                0,
            );

            // 5c. scorer GELU + Linear2 + mask
            enc.set_compute_pipeline_state(&self.pipelines.scorer_gelu_linear2_mask);
            set_params(enc, 0, &ph_params);
            enc.set_buffer(1, Some(&sc.sc_h_buf), 0);
            enc.set_buffer(2, Some(&self.scorer_w2), 0);
            enc.set_buffer(3, Some(&self.scorer_b2), 0);
            enc.set_buffer(4, Some(&sc.mmask_buf), 0);
            enc.set_buffer(5, Some(&sc.logits_buf), 0);
            enc.dispatch_thread_groups(MTLSize::new(bk as u64, 1, 1), MTLSize::new(256, 1, 1));

            // 5d. logits_to_act_in
            enc.set_compute_pipeline_state(&self.pipelines.logits_to_act_in);
            set_params(enc, 0, &ph_params);
            enc.set_buffer(1, Some(&sc.x_sel_buf), 0);
            enc.set_buffer(2, Some(&sc.logits_buf), 0);
            enc.set_buffer(3, Some(&sc.mmask_buf), 0);
            enc.set_buffer(4, Some(&sc.act_in_buf), 0);
            enc.dispatch_thread_groups(MTLSize::new(b_sz as u64, 1, 1), MTLSize::new(256, 1, 1));

            // 5e. act_head Linear1 (FP32)
            self.dispatch_matmul(
                enc,
                &sc.act_in_buf,
                &self.act_w1,
                Some(&self.act_b1),
                &sc.act_h_buf,
                b_sz,
                0,
            );

            // 5f. act_head GELU + Linear2 + softmax -> comb_out_buf (shared UMA!)
            enc.set_compute_pipeline_state(&self.pipelines.act_head_out_softmax);
            set_params(enc, 0, &ph_params);
            enc.set_buffer(1, Some(&sc.act_h_buf), 0);
            enc.set_buffer(2, Some(&self.act_w2), 0);
            enc.set_buffer(3, Some(&self.act_b2), 0);
            enc.set_buffer(4, Some(&sc.logits_buf), 0);
            enc.set_buffer(5, Some(&sc.comb_out_buf), 0);
            enc.dispatch_thread_groups(MTLSize::new(b_sz as u64, 1, 1), MTLSize::new(256, 1, 1));

            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            // Zero-copy read directly from shared UMA output buffer!
            let comb_stride = k_eff + self.n_act;
            let raw_f32 = unsafe {
                core::slice::from_raw_parts(
                    sc.comb_out_buf.contents() as *const f32,
                    b_sz * comb_stride,
                )
            };

            let mut logits = Vec::with_capacity(b_sz * k_orig);
            let mut act_probs = Vec::with_capacity(b_sz * 2);
            for b in 0..b_sz {
                let row = &raw_f32[b * comb_stride..(b + 1) * comb_stride];
                if k_orig > 0 {
                    logits.extend_from_slice(&row[0..k_orig]);
                }
                act_probs.push(row.get(k_eff).copied().unwrap_or(1.0));
                act_probs.push(row.get(k_eff + 1).copied().unwrap_or(0.0));
            }
            Ok(ForwardOutput { logits, act_probs })
        }
    }

    impl LayaBackend for MetalBackend {
        fn name(&self) -> &str {
            match self.quant_mode {
                QuantFormat::Fp32 => "metal-fp32",
                _ => "metal-fp16",
            }
        }

        fn device_info(&self) -> String {
            self.device_label.clone()
        }

        fn memory_bytes(&self) -> u64 {
            self.resident_bytes
        }

        fn max_len(&self) -> usize {
            self.max_seq_len
        }

        fn warmup(&self) -> Result<()> {
            let ids = vec![0i32; 8];
            let lens = vec![8i32];
            let mpos = vec![1i32, 2i32];
            let mmask = vec![1u8, 1u8];
            let qtype = vec![0i32];
            let batch = ForwardBatch {
                input_ids: &ids,
                lens: &lens,
                marker_pos: &mpos,
                marker_mask: &mmask,
                qtype: &qtype,
                batch_size: 1,
                seq_len: 8,
                num_markers: 2,
                adapter: None,
            };
            let _ = self.forward(&batch)?;
            Ok(())
        }

        fn forward(&self, batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
            autoreleasepool(|| self.forward_inner(batch))
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos_impl::{MetalBackend, probe_metal_devices};
