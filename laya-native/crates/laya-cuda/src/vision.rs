//! Zero-Python native CUDA Vision Backend (`SigLIP-B/16` + 4× Pixel-Shuffle + `SmolLM2` GQA
//! with `option_block_mask` + FP32 Bidirectional Decision Head).
//!
//! Uses `libcuda` + `libcublas` via dynamic FFI (`crate::ffi`) and the AOT-compiled vision kernels
//! embedded in `laya_kernels.bin` (`sm_75`+, zero register spills). Backbone weights live in FP16
//! with FP32 cuBLAS Tensor Core accumulation (`CUBLAS_COMPUTE_32F`, matching PyTorch FP16 on Turing
//! and Ampere+ without BF16 requirement), while LayerNorm, RMSNorm, RoPE, Decision Head, Scorer,
//! and Action Head run in exact FP32.

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod imp {
    use std::ffi::{c_char, c_int, c_void};
    use std::sync::Mutex;

    use half::f16;
    use laya_core::error::{LayaError, Result};
    use laya_core::gelu_erf_f32;
    use laya_core::vision::{
        VisionBackend, VisionCheckpointConfig, VisionForwardBatch, VisionForwardOutput,
        VisionWeights,
    };

    use crate::ffi::*;

    static KERNEL_BLOB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/laya_kernels.bin"));

    struct VisBuf {
        ctx: CUcontext,
        ptr: CUdeviceptr,
        bytes: usize,
    }

    unsafe impl Send for VisBuf {}
    unsafe impl Sync for VisBuf {}

    impl VisBuf {
        fn alloc(api: &CudaDriverApi, ctx: CUcontext, bytes: usize) -> Result<Self> {
            let alloc_sz = bytes.max(16);
            unsafe {
                let rc_ctx = (api.cu_ctx_set_current)(ctx);
                if rc_ctx != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuCtxSetCurrent failed: {}",
                        api.error_string(rc_ctx)
                    )));
                }
                let mut ptr: CUdeviceptr = 0;
                let rc = (api.cu_mem_alloc)(&mut ptr, alloc_sz);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuMemAlloc({alloc_sz} B) failed: {}",
                        api.error_string(rc)
                    )));
                }
                Ok(Self {
                    ctx,
                    ptr,
                    bytes: alloc_sz,
                })
            }
        }

        fn upload_slice<T: Copy>(api: &CudaDriverApi, ctx: CUcontext, slice: &[T]) -> Result<Self> {
            let raw_bytes = std::mem::size_of_val(slice);
            let buf = Self::alloc(api, ctx, raw_bytes)?;
            if raw_bytes > 0 {
                unsafe {
                    let rc = (api.cu_memcpy_htod)(
                        buf.ptr,
                        slice.as_ptr() as *const c_void,
                        raw_bytes,
                    );
                    if rc != CUDA_SUCCESS {
                        return Err(LayaError::Backend(format!(
                            "cuMemcpyHtoD({raw_bytes} B) failed: {}",
                            api.error_string(rc)
                        )));
                    }
                }
            }
            Ok(buf)
        }

        fn upload_f32_as_f16(api: &CudaDriverApi, ctx: CUcontext, data: &[f32]) -> Result<Self> {
            let bits: Vec<u16> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            Self::upload_slice(api, ctx, &bits)
        }

        fn ensure_cap(&mut self, api: &CudaDriverApi, need_bytes: usize) -> Result<()> {
            if self.bytes >= need_bytes {
                return Ok(());
            }
            let next_sz = need_bytes.max(16);
            let fresh = Self::alloc(api, self.ctx, next_sz)?;
            *self = fresh;
            Ok(())
        }
    }

    impl Drop for VisBuf {
        fn drop(&mut self) {
            if self.ptr != 0
                && let Ok(api) = driver_api()
            {
                unsafe {
                    let _ = (api.cu_ctx_set_current)(self.ctx);
                    let _ = (api.cu_mem_free)(self.ptr);
                }
                self.ptr = 0;
            }
        }
    }

    struct VisionKernels {
        add_bias_pos_f16: CUfunction,
        add_bias_f16: CUfunction,
        bias_gelu_tanh_f16: CUfunction,
        res_add_bias_f16: CUfunction,
        ln_f16: CUfunction,
        rmsnorm_f16: CUfunction,
        pixel_shuffle_f16: CUfunction,
        emb_splice_f16: CUfunction,
        rope_gqa_f16: CUfunction,
        swiglu_f16: CUfunction,
        sdpa_d64_f16: CUfunction,
        f16_to_f32_type_emb: CUfunction,
        ln_f32: CUfunction,
        head_sdpa_d64_f32: CUfunction,
        res_add_bias_f32: CUfunction,
        bias_relu_f32: CUfunction,
        add_bias_f32: CUfunction,
        flash_attn_qkv_d64: CUfunction,
    }

    unsafe impl Send for VisionKernels {}
    unsafe impl Sync for VisionKernels {}

    impl VisionKernels {
        fn load(api: &CudaDriverApi, module: CUmodule) -> Result<Self> {
            let get = |name: &[u8]| -> Result<CUfunction> {
                let mut f: CUfunction = std::ptr::null_mut();
                let rc = unsafe {
                    (api.cu_module_get_function)(&mut f, module, name.as_ptr() as *const c_char)
                };
                if rc != CUDA_SUCCESS {
                    let s = String::from_utf8_lossy(name);
                    return Err(LayaError::Backend(format!(
                        "cuModuleGetFunction({s}) failed: {}",
                        api.error_string(rc)
                    )));
                }
                Ok(f)
            };
            Ok(Self {
                add_bias_pos_f16: get(b"laya_vis_add_bias_pos_f16\0")?,
                add_bias_f16: get(b"laya_vis_add_bias_f16\0")?,
                bias_gelu_tanh_f16: get(b"laya_vis_bias_gelu_tanh_f16\0")?,
                res_add_bias_f16: get(b"laya_vis_res_add_bias_f16\0")?,
                ln_f16: get(b"laya_vis_ln_f16\0")?,
                rmsnorm_f16: get(b"laya_vis_rmsnorm_f16\0")?,
                pixel_shuffle_f16: get(b"laya_vis_pixel_shuffle_f16\0")?,
                emb_splice_f16: get(b"laya_vis_emb_splice_f16\0")?,
                rope_gqa_f16: get(b"laya_vis_rope_gqa_f16\0")?,
                swiglu_f16: get(b"laya_vis_swiglu_f16\0")?,
                sdpa_d64_f16: get(b"laya_vis_sdpa_d64_f16\0")?,
                f16_to_f32_type_emb: get(b"laya_vis_f16_to_f32_type_emb\0")?,
                ln_f32: get(b"laya_vis_ln_f32\0")?,
                head_sdpa_d64_f32: get(b"laya_vis_head_sdpa_d64_f32\0")?,
                res_add_bias_f32: get(b"laya_vis_res_add_bias_f32\0")?,
                bias_relu_f32: get(b"laya_vis_bias_relu_f32\0")?,
                add_bias_f32: get(b"laya_vis_add_bias_f32\0")?,
                flash_attn_qkv_d64: get(b"laya_flash_attn_qkv_d64_f16\0")?,
            })
        }
    }

    #[inline]
    unsafe fn launch(
        api: &CudaDriverApi,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        stream: CUstream,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let rc = unsafe {
            (api.cu_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(LayaError::Backend(format!(
                "cuLaunchKernel failed: {}",
                api.error_string(rc)
            )));
        }
        Ok(())
    }

    #[inline]
    fn gemm_row_major_f16(
        api: &CudaDriverApi,
        cublas: CublasHandle,
        d_a: CUdeviceptr,
        d_w_nk: CUdeviceptr,
        d_out: CUdeviceptr,
        m_rows: usize,
        n_out: usize,
        k_in: usize,
    ) -> Result<()> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let st = unsafe {
            (api.cublas_gemm_ex)(
                cublas,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n_out as c_int,
                m_rows as c_int,
                k_in as c_int,
                &alpha as *const f32 as *const c_void,
                d_w_nk as *const c_void,
                CUDA_R_16F,
                k_in as c_int,
                d_a as *const c_void,
                CUDA_R_16F,
                k_in as c_int,
                &beta as *const f32 as *const c_void,
                d_out as *mut c_void,
                CUDA_R_16F,
                n_out as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        if st != CUBLAS_STATUS_SUCCESS {
            return Err(LayaError::Backend(format!(
                "cublasGemmEx(f16, M={m_rows}, N={n_out}, K={k_in}) failed: status {st}"
            )));
        }
        Ok(())
    }

    #[inline]
    fn gemm_row_major_f32(
        api: &CudaDriverApi,
        cublas: CublasHandle,
        d_a: CUdeviceptr,
        d_w_nk: CUdeviceptr,
        d_out: CUdeviceptr,
        m_rows: usize,
        n_out: usize,
        k_in: usize,
    ) -> Result<()> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let st = unsafe {
            (api.cublas_gemm_ex)(
                cublas,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n_out as c_int,
                m_rows as c_int,
                k_in as c_int,
                &alpha as *const f32 as *const c_void,
                d_w_nk as *const c_void,
                CUDA_R_32F,
                k_in as c_int,
                d_a as *const c_void,
                CUDA_R_32F,
                k_in as c_int,
                &beta as *const f32 as *const c_void,
                d_out as *mut c_void,
                CUDA_R_32F,
                n_out as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        if st != CUBLAS_STATUS_SUCCESS {
            return Err(LayaError::Backend(format!(
                "cublasGemmEx(f32, M={m_rows}, N={n_out}, K={k_in}) failed: status {st}"
            )));
        }
        Ok(())
    }

    fn build_rope_tables(max_len: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
        let half = head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            inv_freq.push(1.0 / theta.powf((2 * i) as f64 / (head_dim as f64)));
        }
        let mut cos = vec![0.0f32; max_len * half];
        let mut sin = vec![0.0f32; max_len * half];
        for pos in 0..max_len {
            let p = pos as f64;
            let row = pos * half;
            for i in 0..half {
                let ang = p * inv_freq[i];
                cos[row + i] = ang.cos() as f32;
                sin[row + i] = ang.sin() as f32;
            }
        }
        (cos, sin)
    }

    #[inline]
    fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
        let mut s = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            s += x * y;
        }
        s
    }

    fn layernorm_row_host(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
        let d = x.len();
        let inv_d = 1.0f32 / (d as f32);
        let mean = x.iter().copied().sum::<f32>() * inv_d;
        let var = x
            .iter()
            .map(|&v| {
                let diff = v - mean;
                diff * diff
            })
            .sum::<f32>()
            * inv_d;
        let inv = 1.0f32 / (var + eps).sqrt();
        for i in 0..d {
            out[i] = (x[i] - mean) * inv * w[i] + b[i];
        }
    }

    struct GpuSiglipLayer {
        ln1_w: VisBuf,
        ln1_b: VisBuf,
        qkv_w: VisBuf, // [3 * Dv, Dv] fused Q;K;V
        qkv_b: VisBuf, // [3 * Dv]
        o_w: VisBuf,
        o_b: VisBuf,
        ln2_w: VisBuf,
        ln2_b: VisBuf,
        fc1_w: VisBuf,
        fc1_b: VisBuf,
        fc2_w: VisBuf,
        fc2_b: VisBuf,
    }

    struct GpuLlamaLayer {
        in_norm_w: VisBuf,
        q_w: VisBuf,
        k_w: VisBuf,
        v_w: VisBuf,
        o_w: VisBuf,
        post_norm_w: VisBuf,
        gate_w: VisBuf,
        up_w: VisBuf,
        down_w: VisBuf,
    }

    struct GpuHeadLayer {
        head_ffn: usize,
        norm1_w: VisBuf,
        norm1_b: VisBuf,
        in_proj_w: VisBuf,
        in_proj_b: VisBuf,
        out_proj_w: VisBuf,
        out_proj_b: VisBuf,
        norm2_w: VisBuf,
        norm2_b: VisBuf,
        linear1_w: VisBuf,
        linear1_b: VisBuf,
        linear2_w: VisBuf,
        linear2_b: VisBuf,
    }

    struct VisionScratch {
        // Vision workspace (resized on demand by n_images)
        v_patches: VisBuf,
        v_x: VisBuf,
        v_xn: VisBuf,
        v_qkv: VisBuf,
        v_o: VisBuf,
        v_fc1: VisBuf,
        v_shuf: VisBuf,
        v_img_feats: VisBuf,
        v_lens: VisBuf,
        // Text + Decision Head workspace (resized on demand by total_m / batch_size)
        t_tok_or_img: VisBuf,
        t_pos_ids: VisBuf,
        t_tok_qtype: VisBuf,
        t_row_offsets: VisBuf,
        t_lens: VisBuf,
        t_span_s0: VisBuf,
        t_span_s1: VisBuf,
        t_h: VisBuf,
        t_xn: VisBuf,
        t_q: VisBuf,
        t_k: VisBuf,
        t_v: VisBuf,
        t_o: VisBuf,
        t_gate: VisBuf,
        t_up: VisBuf,
        h_f32: VisBuf,
        h_xn_f32: VisBuf,
        h_qkv_f32: VisBuf,
        h_o_f32: VisBuf,
        h_ffn_f32: VisBuf,
        // Reusable host staging buffers
        patches_f16_host: Vec<u16>,
        h_f32_host: Vec<f32>,
    }

    impl VisionScratch {
        fn new(api: &CudaDriverApi, ctx: CUcontext) -> Result<Self> {
            let a = |n| VisBuf::alloc(api, ctx, n);
            Ok(Self {
                v_patches: a(16)?,
                v_x: a(16)?,
                v_xn: a(16)?,
                v_qkv: a(16)?,
                v_o: a(16)?,
                v_fc1: a(16)?,
                v_shuf: a(16)?,
                v_img_feats: a(16)?,
                v_lens: a(16)?,
                t_tok_or_img: a(16)?,
                t_pos_ids: a(16)?,
                t_tok_qtype: a(16)?,
                t_row_offsets: a(16)?,
                t_lens: a(16)?,
                t_span_s0: a(16)?,
                t_span_s1: a(16)?,
                t_h: a(16)?,
                t_xn: a(16)?,
                t_q: a(16)?,
                t_k: a(16)?,
                t_v: a(16)?,
                t_o: a(16)?,
                t_gate: a(16)?,
                t_up: a(16)?,
                h_f32: a(16)?,
                h_xn_f32: a(16)?,
                h_qkv_f32: a(16)?,
                h_o_f32: a(16)?,
                h_ffn_f32: a(16)?,
                patches_f16_host: Vec::new(),
                h_f32_host: Vec::new(),
            })
        }
    }

    struct CudaVisionInner {
        // Vision weights
        patch_emb_w: VisBuf,
        patch_emb_b: VisBuf,
        pos_emb: VisBuf,
        vision_layers: Vec<GpuSiglipLayer>,
        vision_post_ln_w: VisBuf,
        vision_post_ln_b: VisBuf,
        connector_proj_w: VisBuf,
        // Text weights
        embed_tokens: VisBuf,
        text_layers: Vec<GpuLlamaLayer>,
        text_final_norm_w: VisBuf,
        rope_cos: VisBuf,
        rope_sin: VisBuf,
        max_rope_len: usize,
        // Decision head weights (FP32)
        type_emb: VisBuf,
        head_layers: Vec<GpuHeadLayer>,
        max_head_ffn: usize,
        // Host FP32 scorer + act_head
        scorer_ln_w: Vec<f32>,
        scorer_ln_b: Vec<f32>,
        scorer_ln_eps: f32,
        scorer_w1: Vec<f32>,
        scorer_b1: Vec<f32>,
        scorer_w2: Vec<f32>,
        scorer_b2: f32,
        act_w1: Vec<f32>,
        act_b1: Vec<f32>,
        act_w2: Vec<f32>,
        act_b2: Vec<f32>,
        act_hidden: usize,
        // Synchronized scratch workspace
        scratch: Mutex<VisionScratch>,
    }

    pub struct CudaVisionBackend {
        cfg: VisionCheckpointConfig,
        device_index: usize,
        device_name: String,
        dev: CUdevice,
        ctx: CUcontext,
        module: CUmodule,
        kernels: VisionKernels,
        stream: CUstream,
        cublas: CublasHandle,
        mem_bytes: u64,
        inner: Option<CudaVisionInner>,
    }

    unsafe impl Send for CudaVisionBackend {}
    unsafe impl Sync for CudaVisionBackend {}

    impl Drop for CudaVisionBackend {
        fn drop(&mut self) {
            if let Ok(api) = driver_api() {
                unsafe {
                    let _ = (api.cu_ctx_set_current)(self.ctx);
                    let _ = (api.cu_stream_synchronize)(self.stream);
                }
                // Free every device buffer BEFORE destroying cublas/stream/module/context.
                self.inner = None;
                unsafe {
                    let _ = (api.cu_ctx_set_current)(self.ctx);
                    let _ = (api.cublas_destroy)(self.cublas);
                    let _ = (api.cu_stream_destroy)(self.stream);
                    let _ = (api.cu_module_unload)(self.module);
                    let _ = (api.cu_device_primary_ctx_release)(self.dev);
                }
            } else {
                self.inner = None;
            }
        }
    }

    impl CudaVisionBackend {
        pub fn from_weights(w: VisionWeights, device_index: usize) -> Result<Self> {
            let api = driver_api().map_err(|e| LayaError::Backend(e.to_string()))?;
            let devices = probe_cuda_devices();
            let info = devices
                .into_iter()
                .find(|d| d.index == device_index)
                .ok_or_else(|| {
                    LayaError::Backend(format!("CUDA device cuda:{device_index} not found"))
                })?;

            let vision_head_dim = w.cfg.vision.hidden_size / w.cfg.vision.num_attention_heads;
            if vision_head_dim != 64 || w.cfg.text.head_dim != 64 {
                return Err(LayaError::Unsupported(format!(
                    "CudaVisionBackend currently requires head_dim == 64 (got vision={vision_head_dim}, text={})",
                    w.cfg.text.head_dim
                )));
            }

            unsafe {
                let mut dev: CUdevice = 0;
                let rc = (api.cu_device_get)(&mut dev, device_index as c_int);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuDeviceGet({device_index}) failed: {}",
                        api.error_string(rc)
                    )));
                }
                let mut ctx: CUcontext = std::ptr::null_mut();
                let rc = (api.cu_device_primary_ctx_retain)(&mut ctx, dev);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuDevicePrimaryCtxRetain({device_index}) failed: {}",
                        api.error_string(rc)
                    )));
                }
                let rc = (api.cu_ctx_set_current)(ctx);
                if rc != CUDA_SUCCESS {
                    let _ = (api.cu_device_primary_ctx_release)(dev);
                    return Err(LayaError::Backend(format!(
                        "cuCtxSetCurrent failed: {}",
                        api.error_string(rc)
                    )));
                }

                let mut module: CUmodule = std::ptr::null_mut();
                let rc =
                    (api.cu_module_load_data)(&mut module, KERNEL_BLOB.as_ptr() as *const c_void);
                if rc != CUDA_SUCCESS {
                    let _ = (api.cu_device_primary_ctx_release)(dev);
                    return Err(LayaError::Backend(format!(
                        "cuModuleLoadData failed on {}: {}",
                        info.name,
                        api.error_string(rc)
                    )));
                }
                let kernels = match VisionKernels::load(api, module) {
                    Ok(k) => k,
                    Err(e) => {
                        let _ = (api.cu_module_unload)(module);
                        let _ = (api.cu_device_primary_ctx_release)(dev);
                        return Err(e);
                    }
                };

                let mut stream: CUstream = std::ptr::null_mut();
                let rc = (api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING);
                if rc != CUDA_SUCCESS {
                    let _ = (api.cu_module_unload)(module);
                    let _ = (api.cu_device_primary_ctx_release)(dev);
                    return Err(LayaError::Backend(format!(
                        "cuStreamCreate failed: {}",
                        api.error_string(rc)
                    )));
                }

                let mut cublas: CublasHandle = std::ptr::null_mut();
                let cb_rc = (api.cublas_create)(&mut cublas);
                if cb_rc != CUBLAS_STATUS_SUCCESS {
                    let _ = (api.cu_stream_destroy)(stream);
                    let _ = (api.cu_module_unload)(module);
                    let _ = (api.cu_device_primary_ctx_release)(dev);
                    return Err(LayaError::Backend(format!(
                        "cublasCreate_v2 failed: status {cb_rc}"
                    )));
                }
                let cb_rc = (api.cublas_set_stream)(cublas, stream);
                if cb_rc != CUBLAS_STATUS_SUCCESS {
                    let _ = (api.cublas_destroy)(cublas);
                    let _ = (api.cu_stream_destroy)(stream);
                    let _ = (api.cu_module_unload)(module);
                    let _ = (api.cu_device_primary_ctx_release)(dev);
                    return Err(LayaError::Backend(format!(
                        "cublasSetStream_v2 failed: status {cb_rc}"
                    )));
                }

                // Upload all model weights into a temporary helper closure so any error cleans up handles.
                let upload_res: Result<(CudaVisionInner, u64)> = (|| {
                    let mem = std::cell::Cell::new(0u64);
                    let up_f16 = |v: &[f32]| -> Result<VisBuf> {
                        let b = VisBuf::upload_f32_as_f16(api, ctx, v)?;
                        mem.set(mem.get() + b.bytes as u64);
                        Ok(b)
                    };
                    let up_f32 = |v: &[f32]| -> Result<VisBuf> {
                        let b = VisBuf::upload_slice(api, ctx, v)?;
                        mem.set(mem.get() + b.bytes as u64);
                        Ok(b)
                    };

                    let patch_emb_w = up_f16(&w.patch_emb_w)?;
                    let patch_emb_b = up_f16(&w.patch_emb_b)?;
                    let pos_emb = up_f16(&w.pos_emb)?;

                    let mut vision_layers = Vec::with_capacity(w.vision_layers.len());
                    for l in &w.vision_layers {
                        let mut qkv_w_host = Vec::with_capacity(l.q_w.len() * 3);
                        qkv_w_host.extend_from_slice(&l.q_w);
                        qkv_w_host.extend_from_slice(&l.k_w);
                        qkv_w_host.extend_from_slice(&l.v_w);
                        let mut qkv_b_host = Vec::with_capacity(l.q_b.len() * 3);
                        qkv_b_host.extend_from_slice(&l.q_b);
                        qkv_b_host.extend_from_slice(&l.k_b);
                        qkv_b_host.extend_from_slice(&l.v_b);
                        vision_layers.push(GpuSiglipLayer {
                            ln1_w: up_f32(&l.ln1_w)?,
                            ln1_b: up_f32(&l.ln1_b)?,
                            qkv_w: up_f16(&qkv_w_host)?,
                            qkv_b: up_f16(&qkv_b_host)?,
                            o_w: up_f16(&l.o_w)?,
                            o_b: up_f16(&l.o_b)?,
                            ln2_w: up_f32(&l.ln2_w)?,
                            ln2_b: up_f32(&l.ln2_b)?,
                            fc1_w: up_f16(&l.fc1_w)?,
                            fc1_b: up_f16(&l.fc1_b)?,
                            fc2_w: up_f16(&l.fc2_w)?,
                            fc2_b: up_f16(&l.fc2_b)?,
                        });
                    }
                    let vision_post_ln_w = up_f32(&w.vision_post_ln_w)?;
                    let vision_post_ln_b = up_f32(&w.vision_post_ln_b)?;
                    let connector_proj_w = up_f16(&w.connector_proj_w)?;

                    let embed_tokens = up_f16(&w.embed_tokens)?;
                    let mut text_layers = Vec::with_capacity(w.text_layers.len());
                    for l in &w.text_layers {
                        text_layers.push(GpuLlamaLayer {
                            in_norm_w: up_f32(&l.in_norm_w)?,
                            q_w: up_f16(&l.q_w)?,
                            k_w: up_f16(&l.k_w)?,
                            v_w: up_f16(&l.v_w)?,
                            o_w: up_f16(&l.o_w)?,
                            post_norm_w: up_f32(&l.post_norm_w)?,
                            gate_w: up_f16(&l.gate_w)?,
                            up_w: up_f16(&l.up_w)?,
                            down_w: up_f16(&l.down_w)?,
                        });
                    }
                    let text_final_norm_w = up_f32(&w.text_final_norm_w)?;

                    let max_rope_len = w.cfg.max_len.max(4096);
                    let (cos_vec, sin_vec) = build_rope_tables(
                        max_rope_len,
                        w.cfg.text.head_dim,
                        w.cfg.text.rope_theta,
                    );
                    let rope_cos = up_f32(&cos_vec)?;
                    let rope_sin = up_f32(&sin_vec)?;

                    let type_emb = up_f32(&w.type_emb)?;
                    let mut head_layers = Vec::with_capacity(w.head_layers.len());
                    let mut max_head_ffn = 4 * w.cfg.text.hidden_size;
                    for hl in &w.head_layers {
                        let in_w = hl.in_proj_w.to_f32()?;
                        let out_w = hl.out_proj_w.to_f32()?;
                        let l1_w = hl.linear1_w.to_f32()?;
                        let l2_w = hl.linear2_w.to_f32()?;
                        let head_ffn = hl.linear1_w.rows;
                        if head_ffn > max_head_ffn {
                            max_head_ffn = head_ffn;
                        }
                        head_layers.push(GpuHeadLayer {
                            head_ffn,
                            norm1_w: up_f32(&hl.norm1_w)?,
                            norm1_b: up_f32(&hl.norm1_b)?,
                            in_proj_w: up_f32(&in_w)?,
                            in_proj_b: up_f32(&hl.in_proj_b)?,
                            out_proj_w: up_f32(&out_w)?,
                            out_proj_b: up_f32(&hl.out_proj_b)?,
                            norm2_w: up_f32(&hl.norm2_w)?,
                            norm2_b: up_f32(&hl.norm2_b)?,
                            linear1_w: up_f32(&l1_w)?,
                            linear1_b: up_f32(&hl.linear1_b)?,
                            linear2_w: up_f32(&l2_w)?,
                            linear2_b: up_f32(&hl.linear2_b)?,
                        });
                    }

                    let scorer_w1 = w.scorer.w1.to_f32()?;
                    let act_w1 = w.act_head.w1.to_f32()?;
                    let scratch = VisionScratch::new(api, ctx)?;

                    Ok((
                        CudaVisionInner {
                            patch_emb_w,
                            patch_emb_b,
                            pos_emb,
                            vision_layers,
                            vision_post_ln_w,
                            vision_post_ln_b,
                            connector_proj_w,
                            embed_tokens,
                            text_layers,
                            text_final_norm_w,
                            rope_cos,
                            rope_sin,
                            max_rope_len,
                            type_emb,
                            head_layers,
                            max_head_ffn,
                            scorer_ln_w: w.scorer.ln_w,
                            scorer_ln_b: w.scorer.ln_b,
                            scorer_ln_eps: w.scorer.ln_eps,
                            scorer_w1,
                            scorer_b1: w.scorer.b1,
                            scorer_w2: w.scorer.w2,
                            scorer_b2: w.scorer.b2,
                            act_w1,
                            act_b1: w.act_head.b1,
                            act_w2: w.act_head.w2,
                            act_b2: w.act_head.b2,
                            act_hidden: w.act_head.hidden_dim,
                            scratch: Mutex::new(scratch),
                        },
                        mem.get(),
                    ))
                })();

                let (inner, mem_bytes) = match upload_res {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = (api.cublas_destroy)(cublas);
                        let _ = (api.cu_stream_destroy)(stream);
                        let _ = (api.cu_module_unload)(module);
                        let _ = (api.cu_device_primary_ctx_release)(dev);
                        return Err(e);
                    }
                };

                Ok(Self {
                    cfg: w.cfg,
                    device_index,
                    device_name: info.name,
                    dev,
                    ctx,
                    module,
                    kernels,
                    stream,
                    cublas,
                    mem_bytes,
                    inner: Some(inner),
                })
            }
        }
    }

    impl VisionBackend for CudaVisionBackend {
        fn backend_name(&self) -> &'static str {
            "cuda-vision"
        }

        fn device_label(&self) -> String {
            format!("cuda:{} ({})", self.device_index, self.device_name)
        }

        fn dtype_label(&self) -> &'static str {
            "fp16"
        }

        fn memory_mb(&self) -> f64 {
            (self.mem_bytes as f64) / (1024.0 * 1024.0)
        }

        fn forward(&self, batch: &VisionForwardBatch) -> Result<VisionForwardOutput> {
            let bsz = batch.batch_size;
            let max_k = batch.max_k;
            if bsz == 0 {
                return Ok(VisionForwardOutput {
                    logits: Vec::new(),
                    act_probs: Vec::new(),
                    batch_size: 0,
                    max_k,
                });
            }

            let inner = self
                .inner
                .as_ref()
                .ok_or_else(|| LayaError::Backend("CudaVisionBackend already dropped".into()))?;
            let api = driver_api().map_err(|e| LayaError::Backend(e.to_string()))?;

            let mut sc = inner
                .scratch
                .lock()
                .map_err(|_| LayaError::Backend("CudaVisionBackend scratch mutex poisoned".into()))?;

            unsafe {
                let rc = (api.cu_ctx_set_current)(self.ctx);
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuCtxSetCurrent failed: {}",
                        api.error_string(rc)
                    )));
                }
            }

            let dv = self.cfg.vision.hidden_size;
            let hv = self.cfg.vision.num_attention_heads;
            let iv = self.cfg.vision.intermediate_size;
            let np = self.cfg.num_patches();
            let grid_side = self.cfg.vision.image_size / self.cfg.vision.patch_size;
            let sf = self.cfg.scale_factor;
            let conn_in = sf * sf * dv;
            let img_seq_len = self.cfg.image_seq_len;
            let v_eps = self.cfg.vision.layer_norm_eps as f32;

            let dt = self.cfg.text.hidden_size;
            let hq = self.cfg.text.num_attention_heads;
            let hkv = self.cfg.text.num_key_value_heads;
            let dh = self.cfg.text.head_dim;
            let kv_d = hkv * dh;
            let it = self.cfg.text.intermediate_size;
            let t_eps = self.cfg.text.rms_norm_eps as f32;
            let vocab = self.cfg.text.vocab_size;

            // 1. Vision Tower (SigLIP-B/16) + 4x Pixel-Shuffle + Connector (runs ONCE per state)
            let n_img = batch.n_images;
            if n_img > 0 {
                let total_p = n_img * np;
                let patch_in = 3 * self.cfg.vision.patch_size * self.cfg.vision.patch_size;
                let n_patch_elems = total_p * patch_in;
                if batch.image_patches.len() < n_patch_elems {
                    return Err(LayaError::Backend(format!(
                        "image_patches len {} < expected {}",
                        batch.image_patches.len(),
                        n_patch_elems
                    )));
                }

                sc.patches_f16_host.clear();
                sc.patches_f16_host.reserve(n_patch_elems);
                for &v in &batch.image_patches[..n_patch_elems] {
                    sc.patches_f16_host.push(f16::from_f32(v).to_bits());
                }

                sc.v_patches.ensure_cap(api, n_patch_elems * 2)?;
                sc.v_x.ensure_cap(api, total_p * dv * 2)?;
                sc.v_xn.ensure_cap(api, total_p * dv * 2)?;
                sc.v_qkv.ensure_cap(api, total_p * 3 * dv * 2)?;
                sc.v_o.ensure_cap(api, total_p * dv * 2)?;
                sc.v_fc1.ensure_cap(api, total_p * iv * 2)?;
                sc.v_shuf.ensure_cap(api, n_img * img_seq_len * conn_in * 2)?;
                sc.v_img_feats.ensure_cap(api, n_img * img_seq_len * dt * 2)?;
                sc.v_lens.ensure_cap(api, n_img * 4)?;

                let v_lens_host: Vec<i32> = vec![np as i32; n_img];

                unsafe {
                    let rc1 = (api.cu_memcpy_htod_async)(
                        sc.v_patches.ptr,
                        sc.patches_f16_host.as_ptr() as *const c_void,
                        n_patch_elems * 2,
                        self.stream,
                    );
                    let rc2 = (api.cu_memcpy_htod_async)(
                        sc.v_lens.ptr,
                        v_lens_host.as_ptr() as *const c_void,
                        n_img * 4,
                        self.stream,
                    );
                    if rc1 != CUDA_SUCCESS || rc2 != CUDA_SUCCESS {
                        return Err(LayaError::Backend(
                            "cuMemcpyHtoDAsync for vision inputs failed".into(),
                        ));
                    }
                }

                // Patch embedding GEMM: [N*NP, 768] @ [768, 768]^T
                gemm_row_major_f16(
                    api,
                    self.cublas,
                    sc.v_patches.ptr,
                    inner.patch_emb_w.ptr,
                    sc.v_x.ptr,
                    total_p,
                    dv,
                    patch_in,
                )?;

                // + patch_emb_b + pos_emb
                unsafe {
                    let mut px = sc.v_x.ptr;
                    let mut pb = inner.patch_emb_b.ptr;
                    let mut ppos = inner.pos_emb.ptr;
                    let mut c_nimg = n_img as i32;
                    let mut c_np = np as i32;
                    let mut c_dv = dv as i32;
                    let mut args: [*mut c_void; 6] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut c_nimg as *mut _ as *mut c_void,
                        &mut c_np as *mut _ as *mut c_void,
                        &mut c_dv as *mut _ as *mut c_void,
                    ];
                    let total_elems = (n_img * np * dv) as u32;
                    launch(
                        api,
                        self.kernels.add_bias_pos_f16,
                        (total_elems.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }

                // 12 SigLIP encoder layers (WMMA Tensor Core FlashAttention v2!)
                let total_v_elems = (total_p * dv) as u32;
                let total_v_qkv = (total_p * 3 * dv) as u32;
                let total_v_fc1 = (total_p * iv) as u32;
                let flash_grid_v = (np.div_ceil(32) as u32, (n_img * hv) as u32, 1u32);

                for ly in &inner.vision_layers {
                    // LN1
                    unsafe {
                        let mut px = sc.v_x.ptr;
                        let mut pw = ly.ln1_w.ptr;
                        let mut pb = ly.ln1_b.ptr;
                        let mut pout = sc.v_xn.ptr;
                        let mut c_m = total_p as i32;
                        let mut c_d = dv as i32;
                        let mut c_eps = v_eps;
                        let mut args: [*mut c_void; 7] = [
                            &mut px as *mut _ as *mut c_void,
                            &mut pw as *mut _ as *mut c_void,
                            &mut pb as *mut _ as *mut c_void,
                            &mut pout as *mut _ as *mut c_void,
                            &mut c_m as *mut _ as *mut c_void,
                            &mut c_d as *mut _ as *mut c_void,
                            &mut c_eps as *mut _ as *mut c_void,
                        ];
                        launch(
                            api,
                            self.kernels.ln_f16,
                            (total_p as u32, 1, 1),
                            (256, 1, 1),
                            self.stream,
                            &mut args,
                        )?;
                    }

                    // Fused QKV GEMM + bias + WMMA Tensor Core FlashAttention v2 (full bidirectional)
                    gemm_row_major_f16(api, self.cublas, sc.v_xn.ptr, ly.qkv_w.ptr, sc.v_qkv.ptr, total_p, 3 * dv, dv)?;
                    unsafe {
                        let mut px = sc.v_qkv.ptr;
                        let mut pb = ly.qkv_b.ptr;
                        let mut c_m = total_p as i32;
                        let mut c_3d = (3 * dv) as i32;
                        let mut b_args: [*mut c_void; 4] = [
                            &mut px as *mut _ as *mut c_void,
                            &mut pb as *mut _ as *mut c_void,
                            &mut c_m as *mut _ as *mut c_void,
                            &mut c_3d as *mut _ as *mut c_void,
                        ];
                        launch(
                            api,
                            self.kernels.add_bias_f16,
                            (total_v_qkv.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            self.stream,
                            &mut b_args,
                        )?;

                        let mut pqkv = sc.v_qkv.ptr;
                        let mut plens = sc.v_lens.ptr;
                        let mut po = sc.v_o.ptr;
                        let mut c_b = n_img as i32;
                        let mut c_l = np as i32;
                        let mut c_h = hv as i32;
                        let mut c_w: i32 = 0;
                        let mut a_args: [*mut c_void; 7] = [
                            &mut pqkv as *mut _ as *mut c_void,
                            &mut plens as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut c_b as *mut _ as *mut c_void,
                            &mut c_l as *mut _ as *mut c_void,
                            &mut c_h as *mut _ as *mut c_void,
                            &mut c_w as *mut _ as *mut c_void,
                        ];
                        launch(
                            api,
                            self.kernels.flash_attn_qkv_d64,
                            flash_grid_v,
                            (64, 1, 1),
                            self.stream,
                            &mut a_args,
                        )?;
                    }

                    // Out proj + residual + bias
                    gemm_row_major_f16(api, self.cublas, sc.v_o.ptr, ly.o_w.ptr, sc.v_xn.ptr, total_p, dv, dv)?;
                    unsafe {
                        let mut px = sc.v_x.ptr;
                        let mut pd = sc.v_xn.ptr;
                        let mut pb = ly.o_b.ptr;
                        let mut c_m = total_p as i32;
                        let mut c_d = dv as i32;
                        let mut args: [*mut c_void; 5] = [
                            &mut px as *mut _ as *mut c_void,
                            &mut pd as *mut _ as *mut c_void,
                            &mut pb as *mut _ as *mut c_void,
                            &mut c_m as *mut _ as *mut c_void,
                            &mut c_d as *mut _ as *mut c_void,
                        ];
                        launch(
                            api,
                            self.kernels.res_add_bias_f16,
                            (total_v_elems.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            self.stream,
                            &mut args,
                        )?;
                    }

                    // LN2 -> fc1 + bias + GELU(tanh) -> fc2 + residual + bias
                    unsafe {
                        let mut px = sc.v_x.ptr;
                        let mut pw = ly.ln2_w.ptr;
                        let mut pb = ly.ln2_b.ptr;
                        let mut pout = sc.v_xn.ptr;
                        let mut c_m = total_p as i32;
                        let mut c_d = dv as i32;
                        let mut c_eps = v_eps;
                        let mut args: [*mut c_void; 7] = [
                            &mut px as *mut _ as *mut c_void,
                            &mut pw as *mut _ as *mut c_void,
                            &mut pb as *mut _ as *mut c_void,
                            &mut pout as *mut _ as *mut c_void,
                            &mut c_m as *mut _ as *mut c_void,
                            &mut c_d as *mut _ as *mut c_void,
                            &mut c_eps as *mut _ as *mut c_void,
                        ];
                        launch(
                            api,
                            self.kernels.ln_f16,
                            (total_p as u32, 1, 1),
                            (256, 1, 1),
                            self.stream,
                            &mut args,
                        )?;
                    }

                    gemm_row_major_f16(api, self.cublas, sc.v_xn.ptr, ly.fc1_w.ptr, sc.v_fc1.ptr, total_p, iv, dv)?;
                    unsafe {
                        let mut px = sc.v_fc1.ptr;
                        let mut pb = ly.fc1_b.ptr;
                        let mut c_m = total_p as i32;
                        let mut c_d = iv as i32;
                        let mut args: [*mut c_void; 4] = [
                            &mut px as *mut _ as *mut c_void,
                            &mut pb as *mut _ as *mut c_void,
                            &mut c_m as *mut _ as *mut c_void,
                            &mut c_d as *mut _ as *mut c_void,
                        ];
                        launch(
                            api,
                            self.kernels.bias_gelu_tanh_f16,
                            (total_v_fc1.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            self.stream,
                            &mut args,
                        )?;
                    }

                    gemm_row_major_f16(api, self.cublas, sc.v_fc1.ptr, ly.fc2_w.ptr, sc.v_xn.ptr, total_p, dv, iv)?;
                    unsafe {
                        let mut px = sc.v_x.ptr;
                        let mut pd = sc.v_xn.ptr;
                        let mut pb = ly.fc2_b.ptr;
                        let mut c_m = total_p as i32;
                        let mut c_d = dv as i32;
                        let mut args: [*mut c_void; 5] = [
                            &mut px as *mut _ as *mut c_void,
                            &mut pd as *mut _ as *mut c_void,
                            &mut pb as *mut _ as *mut c_void,
                            &mut c_m as *mut _ as *mut c_void,
                            &mut c_d as *mut _ as *mut c_void,
                        ];
                        launch(
                            api,
                            self.kernels.res_add_bias_f16,
                            (total_v_elems.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            self.stream,
                            &mut args,
                        )?;
                    }
                }

                // Post-LayerNorm -> Pixel-Shuffle -> Connector linear
                unsafe {
                    let mut px = sc.v_x.ptr;
                    let mut pw = inner.vision_post_ln_w.ptr;
                    let mut pb = inner.vision_post_ln_b.ptr;
                    let mut pout = sc.v_xn.ptr;
                    let mut c_m = total_p as i32;
                    let mut c_d = dv as i32;
                    let mut c_eps = v_eps;
                    let mut args: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                        &mut c_eps as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.ln_f16,
                        (total_p as u32, 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;

                    let mut psrc = sc.v_xn.ptr;
                    let mut pdst = sc.v_shuf.ptr;
                    let mut c_nimg = n_img as i32;
                    let mut c_grid = grid_side as i32;
                    let mut c_sf = sf as i32;
                    let mut c_dv = dv as i32;
                    let mut s_args: [*mut c_void; 6] = [
                        &mut psrc as *mut _ as *mut c_void,
                        &mut pdst as *mut _ as *mut c_void,
                        &mut c_nimg as *mut _ as *mut c_void,
                        &mut c_grid as *mut _ as *mut c_void,
                        &mut c_sf as *mut _ as *mut c_void,
                        &mut c_dv as *mut _ as *mut c_void,
                    ];
                    let total_shuf = (n_img * img_seq_len * conn_in) as u32;
                    launch(
                        api,
                        self.kernels.pixel_shuffle_f16,
                        (total_shuf.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut s_args,
                    )?;
                }

                gemm_row_major_f16(
                    api,
                    self.cublas,
                    sc.v_shuf.ptr,
                    inner.connector_proj_w.ptr,
                    sc.v_img_feats.ptr,
                    n_img * img_seq_len,
                    dt,
                    conn_in,
                )?;
            }

            // 2. Pack valid sequence rows + build token/image splice & metadata
            let mut row_offsets_usize = Vec::with_capacity(bsz + 1);
            row_offsets_usize.push(0usize);
            let mut max_seq_l = 0usize;
            for &l in &batch.lens {
                row_offsets_usize.push(row_offsets_usize.last().unwrap() + l);
                if l > max_seq_l {
                    max_seq_l = l;
                }
            }
            let total_m = *row_offsets_usize.last().unwrap();
            if total_m == 0 {
                return Ok(VisionForwardOutput {
                    logits: vec![-1e4; bsz * max_k],
                    act_probs: vec![0.5; bsz * 2],
                    batch_size: bsz,
                    max_k,
                });
            }
            if max_seq_l > inner.max_rope_len {
                return Err(LayaError::Backend(format!(
                    "Vision sequence length {max_seq_l} exceeds RoPE table {}",
                    inner.max_rope_len
                )));
            }

            let mut tok_or_img = Vec::with_capacity(total_m);
            let mut pos_ids = Vec::with_capacity(total_m);
            let mut tok_qtype = Vec::with_capacity(total_m);
            let mut row_offsets_i32 = Vec::with_capacity(bsz);
            let mut lens_i32 = Vec::with_capacity(bsz);
            let mut span_s0_i32 = Vec::with_capacity(bsz);
            let mut span_s1_i32 = Vec::with_capacity(bsz);

            let img_tok_id = self.cfg.image_token_id;
            let max_img_slots = n_img * img_seq_len;
            for b in 0..bsz {
                let l_b = batch.lens[b];
                let qt = (batch.qtypes[b] as i32).clamp(0, 2);
                row_offsets_i32.push(row_offsets_usize[b] as i32);
                lens_i32.push(l_b as i32);
                let (s0, s1) = batch.option_spans[b];
                span_s0_i32.push(s0 as i32);
                span_s1_i32.push(s1 as i32);

                let mut img_slot = 0usize;
                for t in 0..l_b {
                    let tid = batch.input_ids[b * batch.max_len + t];
                    if tid == img_tok_id && img_slot < max_img_slots {
                        tok_or_img.push(-((img_slot as i32) + 1));
                        img_slot += 1;
                    } else {
                        tok_or_img.push((tid as usize).min(vocab - 1) as i32);
                    }
                    pos_ids.push(t as i32);
                    tok_qtype.push(qt);
                }
            }

            // Ensure text + decision head scratch capacity
            sc.t_tok_or_img.ensure_cap(api, total_m * 4)?;
            sc.t_pos_ids.ensure_cap(api, total_m * 4)?;
            sc.t_tok_qtype.ensure_cap(api, total_m * 4)?;
            sc.t_row_offsets.ensure_cap(api, bsz * 4)?;
            sc.t_lens.ensure_cap(api, bsz * 4)?;
            sc.t_span_s0.ensure_cap(api, bsz * 4)?;
            sc.t_span_s1.ensure_cap(api, bsz * 4)?;

            sc.t_h.ensure_cap(api, total_m * dt * 2)?;
            sc.t_xn.ensure_cap(api, total_m * dt * 2)?;
            sc.t_q.ensure_cap(api, total_m * dt * 2)?;
            sc.t_k.ensure_cap(api, total_m * kv_d * 2)?;
            sc.t_v.ensure_cap(api, total_m * kv_d * 2)?;
            sc.t_o.ensure_cap(api, total_m * dt * 2)?;
            sc.t_gate.ensure_cap(api, total_m * it * 2)?;
            sc.t_up.ensure_cap(api, total_m * it * 2)?;

            sc.h_f32.ensure_cap(api, total_m * dt * 4)?;
            sc.h_xn_f32.ensure_cap(api, total_m * dt * 4)?;
            sc.h_qkv_f32.ensure_cap(api, total_m * 3 * dt * 4)?;
            sc.h_o_f32.ensure_cap(api, total_m * dt * 4)?;
            sc.h_ffn_f32.ensure_cap(api, total_m * inner.max_head_ffn * 4)?;

            unsafe {
                let copies = [
                    (sc.t_tok_or_img.ptr, tok_or_img.as_ptr() as *const c_void, total_m * 4),
                    (sc.t_pos_ids.ptr, pos_ids.as_ptr() as *const c_void, total_m * 4),
                    (sc.t_tok_qtype.ptr, tok_qtype.as_ptr() as *const c_void, total_m * 4),
                    (sc.t_row_offsets.ptr, row_offsets_i32.as_ptr() as *const c_void, bsz * 4),
                    (sc.t_lens.ptr, lens_i32.as_ptr() as *const c_void, bsz * 4),
                    (sc.t_span_s0.ptr, span_s0_i32.as_ptr() as *const c_void, bsz * 4),
                    (sc.t_span_s1.ptr, span_s1_i32.as_ptr() as *const c_void, bsz * 4),
                ];
                for (dst, src, nbytes) in copies {
                    let rc = (api.cu_memcpy_htod_async)(dst, src, nbytes, self.stream);
                    if rc != CUDA_SUCCESS {
                        return Err(LayaError::Backend(format!(
                            "cuMemcpyHtoDAsync({nbytes} B) failed: {}",
                            api.error_string(rc)
                        )));
                    }
                }
            }

            // Embedding lookup + image feature splice
            let total_t_elems = (total_m * dt) as u32;
            unsafe {
                let mut p_code = sc.t_tok_or_img.ptr;
                let mut p_emb = inner.embed_tokens.ptr;
                let mut p_img = if n_img > 0 { sc.v_img_feats.ptr } else { 0 };
                let mut p_out = sc.t_h.ptr;
                let mut c_m = total_m as i32;
                let mut c_d = dt as i32;
                let mut c_v = vocab as i32;
                let mut args: [*mut c_void; 7] = [
                    &mut p_code as *mut _ as *mut c_void,
                    &mut p_emb as *mut _ as *mut c_void,
                    &mut p_img as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut c_m as *mut _ as *mut c_void,
                    &mut c_d as *mut _ as *mut c_void,
                    &mut c_v as *mut _ as *mut c_void,
                ];
                launch(
                    api,
                    self.kernels.emb_splice_f16,
                    (total_t_elems.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    self.stream,
                    &mut args,
                )?;
            }

            // 3. SmolLM2 20-layer GQA Transformer
            let rope_total_q = (total_m * hq * (dh / 2)) as u32;
            let swiglu_n = (total_m * it) as u32;
            let sdpa_grid_t = (max_seq_l.div_ceil(4) as u32, hq as u32, bsz as u32);
            let sdpa_mode: i32 = if self.cfg.option_attention == "block" { 2 } else { 1 };

            for ly in &inner.text_layers {
                // Input RMSNorm
                unsafe {
                    let mut px = sc.t_h.ptr;
                    let mut pw = ly.in_norm_w.ptr;
                    let mut pout = sc.t_xn.ptr;
                    let mut c_m = total_m as i32;
                    let mut c_d = dt as i32;
                    let mut c_eps = t_eps;
                    let mut args: [*mut c_void; 6] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                        &mut c_eps as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.rmsnorm_f16,
                        (total_m as u32, 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }

                // Q, K, V GEMMs (bias-free)
                gemm_row_major_f16(api, self.cublas, sc.t_xn.ptr, ly.q_w.ptr, sc.t_q.ptr, total_m, dt, dt)?;
                gemm_row_major_f16(api, self.cublas, sc.t_xn.ptr, ly.k_w.ptr, sc.t_k.ptr, total_m, kv_d, dt)?;
                gemm_row_major_f16(api, self.cublas, sc.t_xn.ptr, ly.v_w.ptr, sc.t_v.ptr, total_m, kv_d, dt)?;

                // GQA RoPE + FlashAttention (causal or option_block_mask)
                unsafe {
                    let mut pq = sc.t_q.ptr;
                    let mut pk = sc.t_k.ptr;
                    let mut ppos = sc.t_pos_ids.ptr;
                    let mut pcos = inner.rope_cos.ptr;
                    let mut psin = inner.rope_sin.ptr;
                    let mut c_m = total_m as i32;
                    let mut c_hq = hq as i32;
                    let mut c_hkv = hkv as i32;
                    let mut c_dh = dh as i32;
                    let mut r_args: [*mut c_void; 9] = [
                        &mut pq as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut pcos as *mut _ as *mut c_void,
                        &mut psin as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_hq as *mut _ as *mut c_void,
                        &mut c_hkv as *mut _ as *mut c_void,
                        &mut c_dh as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.rope_gqa_f16,
                        (rope_total_q.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut r_args,
                    )?;

                    let mut pv = sc.t_v.ptr;
                    let mut po = sc.t_o.ptr;
                    let mut poff = sc.t_row_offsets.ptr;
                    let mut plens = sc.t_lens.ptr;
                    let mut ps0 = sc.t_span_s0.ptr;
                    let mut ps1 = sc.t_span_s1.ptr;
                    let mut c_b = bsz as i32;
                    let mut c_mode = sdpa_mode;
                    let mut a_args: [*mut c_void; 12] = [
                        &mut pq as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                        &mut pv as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut poff as *mut _ as *mut c_void,
                        &mut plens as *mut _ as *mut c_void,
                        &mut ps0 as *mut _ as *mut c_void,
                        &mut ps1 as *mut _ as *mut c_void,
                        &mut c_b as *mut _ as *mut c_void,
                        &mut c_hq as *mut _ as *mut c_void,
                        &mut c_hkv as *mut _ as *mut c_void,
                        &mut c_mode as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.sdpa_d64_f16,
                        sdpa_grid_t,
                        (128, 1, 1),
                        self.stream,
                        &mut a_args,
                    )?;
                }

                // O proj + residual
                gemm_row_major_f16(api, self.cublas, sc.t_o.ptr, ly.o_w.ptr, sc.t_xn.ptr, total_m, dt, dt)?;
                unsafe {
                    let mut px = sc.t_h.ptr;
                    let mut pd = sc.t_xn.ptr;
                    let mut pb: CUdeviceptr = 0;
                    let mut c_m = total_m as i32;
                    let mut c_d = dt as i32;
                    let mut args: [*mut c_void; 5] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.res_add_bias_f16,
                        (total_t_elems.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }

                // Post-attention RMSNorm -> SwiGLU MLP -> residual
                unsafe {
                    let mut px = sc.t_h.ptr;
                    let mut pw = ly.post_norm_w.ptr;
                    let mut pout = sc.t_xn.ptr;
                    let mut c_m = total_m as i32;
                    let mut c_d = dt as i32;
                    let mut c_eps = t_eps;
                    let mut args: [*mut c_void; 6] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                        &mut c_eps as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.rmsnorm_f16,
                        (total_m as u32, 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }

                gemm_row_major_f16(api, self.cublas, sc.t_xn.ptr, ly.gate_w.ptr, sc.t_gate.ptr, total_m, it, dt)?;
                gemm_row_major_f16(api, self.cublas, sc.t_xn.ptr, ly.up_w.ptr, sc.t_up.ptr, total_m, it, dt)?;
                unsafe {
                    let mut pg = sc.t_gate.ptr;
                    let mut pu = sc.t_up.ptr;
                    let mut pout = sc.t_gate.ptr;
                    let mut c_n = (total_m * it) as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut c_n as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.swiglu_f16,
                        (swiglu_n.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }

                gemm_row_major_f16(api, self.cublas, sc.t_gate.ptr, ly.down_w.ptr, sc.t_xn.ptr, total_m, dt, it)?;
                unsafe {
                    let mut px = sc.t_h.ptr;
                    let mut pd = sc.t_xn.ptr;
                    let mut pb: CUdeviceptr = 0;
                    let mut c_m = total_m as i32;
                    let mut c_d = dt as i32;
                    let mut args: [*mut c_void; 5] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.res_add_bias_f16,
                        (total_t_elems.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }
            }

            // Final SmolLM2 RMSNorm -> promote FP16 -> FP32 + add type_emb[qtype]
            unsafe {
                let mut px = sc.t_h.ptr;
                let mut pw = inner.text_final_norm_w.ptr;
                let mut pout = sc.t_xn.ptr;
                let mut c_m = total_m as i32;
                let mut c_d = dt as i32;
                let mut c_eps = t_eps;
                let mut n_args: [*mut c_void; 6] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut c_m as *mut _ as *mut c_void,
                    &mut c_d as *mut _ as *mut c_void,
                    &mut c_eps as *mut _ as *mut c_void,
                ];
                launch(
                    api,
                    self.kernels.rmsnorm_f16,
                    (total_m as u32, 1, 1),
                    (256, 1, 1),
                    self.stream,
                    &mut n_args,
                )?;

                let mut pin = sc.t_xn.ptr;
                let mut pte = inner.type_emb.ptr;
                let mut pqt = sc.t_tok_qtype.ptr;
                let mut ph32 = sc.h_f32.ptr;
                let mut c_m2 = total_m as i32;
                let mut c_d2 = dt as i32;
                let mut t_args: [*mut c_void; 6] = [
                    &mut pin as *mut _ as *mut c_void,
                    &mut pte as *mut _ as *mut c_void,
                    &mut pqt as *mut _ as *mut c_void,
                    &mut ph32 as *mut _ as *mut c_void,
                    &mut c_m2 as *mut _ as *mut c_void,
                    &mut c_d2 as *mut _ as *mut c_void,
                ];
                launch(
                    api,
                    self.kernels.f16_to_f32_type_emb,
                    (total_t_elems.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    self.stream,
                    &mut t_args,
                )?;
            }

            // 4. 2-Layer FP32 Bidirectional Pre-Norm Decision Head (ReLU)
            let total_qkv_elems = (total_m * 3 * dt) as u32;
            let head_eps: f32 = 1e-5;
            for hl in &inner.head_layers {
                let ffn_d = hl.head_ffn;
                let total_ffn_elems = (total_m * ffn_d) as u32;

                // norm1
                unsafe {
                    let mut px = sc.h_f32.ptr;
                    let mut pw = hl.norm1_w.ptr;
                    let mut pb = hl.norm1_b.ptr;
                    let mut pout = sc.h_xn_f32.ptr;
                    let mut c_m = total_m as i32;
                    let mut c_d = dt as i32;
                    let mut c_eps = head_eps;
                    let mut args: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                        &mut c_eps as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.ln_f32,
                        (total_m as u32, 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }

                // in_proj + bias -> bidirectional MHA
                gemm_row_major_f32(api, self.cublas, sc.h_xn_f32.ptr, hl.in_proj_w.ptr, sc.h_qkv_f32.ptr, total_m, 3 * dt, dt)?;
                unsafe {
                    let mut pqkv = sc.h_qkv_f32.ptr;
                    let mut pb = hl.in_proj_b.ptr;
                    let mut c_m = total_m as i32;
                    let mut c_3d = (3 * dt) as i32;
                    let mut b_args: [*mut c_void; 4] = [
                        &mut pqkv as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_3d as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.add_bias_f32,
                        (total_qkv_elems.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut b_args,
                    )?;

                    let mut po = sc.h_o_f32.ptr;
                    let mut poff = sc.t_row_offsets.ptr;
                    let mut plens = sc.t_lens.ptr;
                    let mut c_b = bsz as i32;
                    let mut c_h = hq as i32;
                    let mut s_args: [*mut c_void; 6] = [
                        &mut pqkv as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut poff as *mut _ as *mut c_void,
                        &mut plens as *mut _ as *mut c_void,
                        &mut c_b as *mut _ as *mut c_void,
                        &mut c_h as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.head_sdpa_d64_f32,
                        sdpa_grid_t,
                        (128, 1, 1),
                        self.stream,
                        &mut s_args,
                    )?;
                }

                // out_proj + residual + bias
                gemm_row_major_f32(api, self.cublas, sc.h_o_f32.ptr, hl.out_proj_w.ptr, sc.h_xn_f32.ptr, total_m, dt, dt)?;
                unsafe {
                    let mut px = sc.h_f32.ptr;
                    let mut pd = sc.h_xn_f32.ptr;
                    let mut pb = hl.out_proj_b.ptr;
                    let mut c_m = total_m as i32;
                    let mut c_d = dt as i32;
                    let mut args: [*mut c_void; 5] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.res_add_bias_f32,
                        (total_t_elems.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }

                // norm2 -> linear1 + bias + ReLU -> linear2 + residual + bias
                unsafe {
                    let mut px = sc.h_f32.ptr;
                    let mut pw = hl.norm2_w.ptr;
                    let mut pb = hl.norm2_b.ptr;
                    let mut pout = sc.h_xn_f32.ptr;
                    let mut c_m = total_m as i32;
                    let mut c_d = dt as i32;
                    let mut c_eps = head_eps;
                    let mut args: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                        &mut c_eps as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.ln_f32,
                        (total_m as u32, 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }

                gemm_row_major_f32(api, self.cublas, sc.h_xn_f32.ptr, hl.linear1_w.ptr, sc.h_ffn_f32.ptr, total_m, ffn_d, dt)?;
                unsafe {
                    let mut px = sc.h_ffn_f32.ptr;
                    let mut pb = hl.linear1_b.ptr;
                    let mut c_m = total_m as i32;
                    let mut c_d = ffn_d as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.bias_relu_f32,
                        (total_ffn_elems.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }

                gemm_row_major_f32(api, self.cublas, sc.h_ffn_f32.ptr, hl.linear2_w.ptr, sc.h_xn_f32.ptr, total_m, dt, ffn_d)?;
                unsafe {
                    let mut px = sc.h_f32.ptr;
                    let mut pd = sc.h_xn_f32.ptr;
                    let mut pb = hl.linear2_b.ptr;
                    let mut c_m = total_m as i32;
                    let mut c_d = dt as i32;
                    let mut args: [*mut c_void; 5] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.res_add_bias_f32,
                        (total_t_elems.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }
            }

            // 5. D2H final Decision Head activations and evaluate exact FP32 Scorer + ActHead
            let n_h_floats = total_m * dt;
            sc.h_f32_host.resize(n_h_floats, 0.0f32);
            unsafe {
                let rc = (api.cu_memcpy_dtoh_async)(
                    sc.h_f32_host.as_mut_ptr() as *mut c_void,
                    sc.h_f32.ptr,
                    n_h_floats * 4,
                    self.stream,
                );
                if rc != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuMemcpyDtoHAsync failed: {}",
                        api.error_string(rc)
                    )));
                }
                let rc_sync = (api.cu_stream_synchronize)(self.stream);
                if rc_sync != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuStreamSynchronize failed: {}",
                        api.error_string(rc_sync)
                    )));
                }
            }

            let h = &sc.h_f32_host;
            let mut logits = vec![-1e4f32; bsz * max_k];
            let mut act_probs = vec![0.0f32; bsz * 2];
            let mut ln_m = vec![0.0f32; dt];
            let mut hid_s = vec![0.0f32; dt];
            let mut act_in = vec![0.0f32; dt + 4];
            let mut act_hid = vec![0.0f32; inner.act_hidden];

            for b in 0..bsz {
                let r_off = row_offsets_usize[b];
                let l_b = batch.lens[b];
                for k_idx in 0..max_k {
                    if !batch.marker_mask[b * max_k + k_idx] {
                        continue;
                    }
                    let mp = batch.marker_pos[b * max_k + k_idx].min(l_b - 1);
                    let vec_m = &h[(r_off + mp) * dt..(r_off + mp + 1) * dt];
                    layernorm_row_host(
                        vec_m,
                        &inner.scorer_ln_w,
                        &inner.scorer_ln_b,
                        inner.scorer_ln_eps,
                        &mut ln_m,
                    );
                    for o in 0..dt {
                        let rw = &inner.scorer_w1[o * dt..(o + 1) * dt];
                        hid_s[o] = gelu_erf_f32(dot_f32_scalar(&ln_m, rw) + inner.scorer_b1[o]);
                    }
                    logits[b * max_k + k_idx] =
                        dot_f32_scalar(&hid_s, &inner.scorer_w2) + inner.scorer_b2;
                }

                let row_lg = &logits[b * max_k..(b + 1) * max_k];
                let mut max_l = f32::NEG_INFINITY;
                let mut valid_k = 0usize;
                for k_idx in 0..max_k {
                    if batch.marker_mask[b * max_k + k_idx] {
                        valid_k += 1;
                    }
                    if row_lg[k_idx] > max_l {
                        max_l = row_lg[k_idx];
                    }
                }
                let mut p_vec = vec![0.0f32; max_k];
                let mut p_sum = 0.0f32;
                for k_idx in 0..max_k {
                    let e = (row_lg[k_idx] - max_l).exp();
                    p_vec[k_idx] = e;
                    p_sum += e;
                }
                let inv_p = 1.0 / p_sum.max(1e-12);
                let mut top1 = 0.0f32;
                let mut top2 = 0.0f32;
                let mut ent = 0.0f32;
                for p in p_vec.iter_mut() {
                    *p *= inv_p;
                    let pv = *p;
                    if pv > top1 {
                        top2 = top1;
                        top1 = pv;
                    } else if pv > top2 {
                        top2 = pv;
                    }
                    ent -= pv * pv.max(1e-9).ln();
                }
                let kf = (valid_k.max(2)) as f32;
                let norm_ent = ent / kf.ln();

                let pooled = &h[(r_off + l_b - 1) * dt..(r_off + l_b) * dt];
                act_in[..dt].copy_from_slice(pooled);
                act_in[dt] = top1;
                act_in[dt + 1] = top1 - top2;
                act_in[dt + 2] = norm_ent;
                act_in[dt + 3] = kf / 255.0;

                let in_d = dt + 4;
                for o in 0..inner.act_hidden {
                    let rw = &inner.act_w1[o * in_d..(o + 1) * in_d];
                    act_hid[o] = gelu_erf_f32(dot_f32_scalar(&act_in, rw) + inner.act_b1[o]);
                }
                let a0 = dot_f32_scalar(&act_hid, &inner.act_w2[0..inner.act_hidden]) + inner.act_b2[0];
                let a1 = dot_f32_scalar(&act_hid, &inner.act_w2[inner.act_hidden..2 * inner.act_hidden])
                    + inner.act_b2[1];
                let m_a = a0.max(a1);
                let e0 = (a0 - m_a).exp();
                let e1 = (a1 - m_a).exp();
                act_probs[b * 2] = e0 / (e0 + e1);
                act_probs[b * 2 + 1] = e1 / (e0 + e1);
            }

            Ok(VisionForwardOutput {
                logits,
                act_probs,
                batch_size: bsz,
                max_k,
            })
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod imp {
    use laya_core::error::{LayaError, Result};
    use laya_core::vision::{
        VisionBackend, VisionForwardBatch, VisionForwardOutput, VisionWeights,
    };

    pub struct CudaVisionBackend;

    impl CudaVisionBackend {
        pub fn from_weights(_w: VisionWeights, _device_index: usize) -> Result<Self> {
            Err(LayaError::Unsupported(
                "CUDA vision backend is not available on this target platform".into(),
            ))
        }
    }

    impl VisionBackend for CudaVisionBackend {
        fn backend_name(&self) -> &'static str {
            "cuda-vision"
        }
        fn device_label(&self) -> String {
            "unavailable".into()
        }
        fn dtype_label(&self) -> &'static str {
            "fp16"
        }
        fn memory_mb(&self) -> f64 {
            0.0
        }
        fn forward(&self, _batch: &VisionForwardBatch) -> Result<VisionForwardOutput> {
            Err(LayaError::Unsupported(
                "CUDA vision backend is not available on this target platform".into(),
            ))
        }
    }
}

pub use imp::CudaVisionBackend;
