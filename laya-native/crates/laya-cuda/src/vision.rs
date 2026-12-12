//! High-performance zero-Python native CUDA Vision Backend (`SigLIP-B/16` + 4× Pixel-Shuffle +
//! `SmolLM2` GQA with `option_block_mask` + FP32 Bidirectional Decision Head).
//!
//! Optimizations included:
//! 1. **GPU-side sparse-banded Lanczos-3 + direct Conv2D patch unfold** (`prefers_raw_images() == true`),
//!    cutting preprocessing from ~7.5 ms on CPU to ~0.3 ms on GPU and shrinking PCIe H2D by ~13×.
//! 2. **Static `CUgraphExec` CUDA Graphs** for the fixed-shape Vision Tower + Connector and for
//!    bucketed single-question (`B == 1`) SmolLM2 + Decision Head execution.
//! 3. **Fused GEMMs + WMMA FlashAttention v2 + `CUBLAS_COMPUTE_16F`**: fused SigLIP QKV (52 TFLOPS
//!    WMMA FlashAttention), fused SmolLM2 QKV + GateUp, and FP16 Tensor Core accumulation (keeping
//!    FP32 accumulation on the 12,288-wide connector & FP32 Decision Head for `< 0.001` golden parity).
//! 4. **GPU Image Feature LRU Cache** (`[64, 576]` = 72 KiB/image) + **Exact Shared Prefix KV-Cache**
//!    for multi-question (`B > 1`) requests sharing the same image + state prefix.
//! 5. **Optional `W8A16` (`Q8`) quantization** (INT8 linear weights + Split-K WMMA / vectorized
//!    dequant + Row-Q8 token embeddings) cutting resident GPU VRAM by ~45% (`~260 MiB` vs `~476 MiB`).

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod imp {
    use std::collections::{HashMap, VecDeque};
    use std::ffi::{c_char, c_int, c_void};
    use std::sync::{Arc, Mutex};

    use half::f16;
    use laya_core::error::{LayaError, Result};
    use laya_core::lora::LoraLinearDelta;
    use laya_core::vision::{
        SparseLanczosTable, VisionAdapter, VisionBackend, VisionCheckpointConfig,
        VisionForwardBatch, VisionForwardOutput, VisionWeights, build_lanczos_tables_for_image,
    };
    use laya_core::{QuantFormat, gelu_erf_f32};

    use crate::ffi::*;

    static KERNEL_BLOB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/laya_kernels.bin"));

    const MAX_CACHED_IMAGES: usize = 32;
    const MAX_CACHED_LANCZOS_SHAPES: usize = 16;
    const MAX_CACHED_B1_GRAPHS: usize = 24;
    const MAX_CACHED_VISION_LORAS: usize = 16;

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

        /// Returns `true` if reallocated (invalidating any captured CUDA graph referencing `self.ptr`).
        fn ensure_cap(&mut self, api: &CudaDriverApi, need_bytes: usize) -> Result<bool> {
            if self.bytes >= need_bytes {
                return Ok(false);
            }
            let next_sz = need_bytes.max(16);
            let fresh = Self::alloc(api, self.ctx, next_sz)?;
            *self = fresh;
            Ok(true)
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

    struct CapturedGraph {
        ctx: CUcontext,
        exec: CUgraphExec,
    }

    unsafe impl Send for CapturedGraph {}
    unsafe impl Sync for CapturedGraph {}

    impl Drop for CapturedGraph {
        fn drop(&mut self) {
            if !self.exec.is_null()
                && let Ok(api) = driver_api()
            {
                unsafe {
                    let _ = (api.cu_ctx_set_current)(self.ctx);
                    let _ = (api.cu_graph_exec_destroy)(self.exec);
                }
                self.exec = std::ptr::null_mut();
            }
        }
    }

    struct GpuLanczosAxis {
        row_lo: VisBuf,
        row_len: VisBuf,
        row_off: VisBuf,
        weights: VisBuf,
    }

    impl GpuLanczosAxis {
        fn upload(api: &CudaDriverApi, ctx: CUcontext, tbl: &SparseLanczosTable) -> Result<Self> {
            Ok(Self {
                row_lo: VisBuf::upload_slice(api, ctx, &tbl.row_lo)?,
                row_len: VisBuf::upload_slice(api, ctx, &tbl.row_len)?,
                row_off: VisBuf::upload_slice(api, ctx, &tbl.row_off)?,
                weights: VisBuf::upload_slice(api, ctx, &tbl.weights)?,
            })
        }
    }

    struct GpuLanczosPair {
        v: GpuLanczosAxis,
        h: GpuLanczosAxis,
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
        emb_splice_q8_f16: CUfunction,
        f16_to_f32_type_emb: CUfunction,
        ln_f32: CUfunction,
        head_sdpa_d64_f32: CUfunction,
        res_add_bias_f32: CUfunction,
        bias_relu_f32: CUfunction,
        add_bias_f32: CUfunction,
        flash_attn_qkv_d64: CUfunction,
        // Optimization kernels
        lanczos_v: CUfunction,
        lanczos_h_unfold: CUfunction,
        rope_gqa_packed: CUfunction,
        extract_kv_packed: CUfunction,
        sdpa_gqa_packed: CUfunction,
        sdpa_prefix_gqa_packed: CUfunction,
        swiglu_packed: CUfunction,
        merge_prefix_suf_f32: CUfunction,
        // W8A16 kernels (reused from main laya_kernels.cu)
        dequant_w8: CUfunction,
        w8_sk_16_4: CUfunction,
        w8_sk_16_2: CUfunction,
        w8_sk_16_1: CUfunction,
        w8_sk_48_4: CUfunction,
        w8_sk_48_2: CUfunction,
        w8_sk_48_1: CUfunction,
        w8_sk_80_4: CUfunction,
        w8_sk_80_2: CUfunction,
        w8_sk_80_1: CUfunction,
        w8_red_4: CUfunction,
        w8_red_2: CUfunction,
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
                emb_splice_q8_f16: get(b"laya_vis_emb_splice_q8_f16\0")?,
                f16_to_f32_type_emb: get(b"laya_vis_f16_to_f32_type_emb\0")?,
                ln_f32: get(b"laya_vis_ln_f32\0")?,
                head_sdpa_d64_f32: get(b"laya_vis_head_sdpa_d64_f32\0")?,
                res_add_bias_f32: get(b"laya_vis_res_add_bias_f32\0")?,
                bias_relu_f32: get(b"laya_vis_bias_relu_f32\0")?,
                add_bias_f32: get(b"laya_vis_add_bias_f32\0")?,
                flash_attn_qkv_d64: get(b"laya_flash_attn_qkv_d64_f16\0")?,
                lanczos_v: get(b"laya_vis_lanczos_v_u8_to_f32\0")?,
                lanczos_h_unfold: get(b"laya_vis_lanczos_h_unfold_f16\0")?,
                rope_gqa_packed: get(b"laya_vis_rope_gqa_packed_f16\0")?,
                extract_kv_packed: get(b"laya_vis_extract_kv_packed_f16\0")?,
                sdpa_gqa_packed: get(b"laya_vis_sdpa_gqa_packed_d64_f16\0")?,
                sdpa_prefix_gqa_packed: get(b"laya_vis_sdpa_prefix_gqa_packed_d64_f16\0")?,
                swiglu_packed: get(b"laya_vis_swiglu_packed_f16\0")?,
                merge_prefix_suf_f32: get(b"laya_vis_merge_prefix_suf_f32\0")?,
                dequant_w8: get(b"laya_dequant_w8_f16\0")?,
                w8_sk_16_4: get(b"laya_w8a16_sk_16_4\0")?,
                w8_sk_16_2: get(b"laya_w8a16_sk_16_2\0")?,
                w8_sk_16_1: get(b"laya_w8a16_sk_16_1\0")?,
                w8_sk_48_4: get(b"laya_w8a16_sk_48_4\0")?,
                w8_sk_48_2: get(b"laya_w8a16_sk_48_2\0")?,
                w8_sk_48_1: get(b"laya_w8a16_sk_48_1\0")?,
                w8_sk_80_4: get(b"laya_w8a16_sk_80_4\0")?,
                w8_sk_80_2: get(b"laya_w8a16_sk_80_2\0")?,
                w8_sk_80_1: get(b"laya_w8a16_sk_80_1\0")?,
                w8_red_4: get(b"laya_w8a16_reduce_4\0")?,
                w8_red_2: get(b"laya_w8a16_reduce_2\0")?,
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
        fp16_accum: bool,
    ) -> Result<()> {
        let alpha_u16: u16 = 0x3C00; // 1.0h
        let beta_u16: u16 = 0x0000; // 0.0h
        let alpha_f32: f32 = 1.0;
        let beta_f32: f32 = 0.0;
        let (compute_type, alpha_ptr, beta_ptr) = if fp16_accum {
            (
                CUBLAS_COMPUTE_16F,
                &alpha_u16 as *const u16 as *const c_void,
                &beta_u16 as *const u16 as *const c_void,
            )
        } else {
            (
                CUBLAS_COMPUTE_32F,
                &alpha_f32 as *const f32 as *const c_void,
                &beta_f32 as *const f32 as *const c_void,
            )
        };
        let st = unsafe {
            (api.cublas_gemm_ex)(
                cublas,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n_out as c_int,
                m_rows as c_int,
                k_in as c_int,
                alpha_ptr,
                d_w_nk as *const c_void,
                CUDA_R_16F,
                k_in as c_int,
                d_a as *const c_void,
                CUDA_R_16F,
                k_in as c_int,
                beta_ptr,
                d_out as *mut c_void,
                CUDA_R_16F,
                n_out as c_int,
                compute_type,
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

    fn quantize_row_sym_i8(data: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
        let mut q = vec![0i8; rows * cols];
        let mut scales = vec![0.0f32; rows];
        for r in 0..rows {
            let src = &data[r * cols..(r + 1) * cols];
            let mut max_abs = 0.0f32;
            for &v in src {
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            let sc = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let inv = 1.0 / sc;
            scales[r] = sc;
            let dst = &mut q[r * cols..(r + 1) * cols];
            for c in 0..cols {
                dst[c] = (src[c] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
        (q, scales)
    }

    enum VisLinear {
        Fp16 {
            w: VisBuf,
        },
        W8A16 {
            w_i8: VisBuf,
            scales: VisBuf,
        },
    }

    impl VisLinear {
        fn upload(
            api: &CudaDriverApi,
            ctx: CUcontext,
            data: &[f32],
            rows: usize,
            cols: usize,
            use_w8: bool,
            mem: &std::cell::Cell<u64>,
        ) -> Result<Self> {
            if use_w8 {
                let (qi8, sc) = quantize_row_sym_i8(data, rows, cols);
                let w_i8 = VisBuf::upload_slice(api, ctx, &qi8)?;
                let scales = VisBuf::upload_slice(api, ctx, &sc)?;
                mem.set(mem.get() + (w_i8.bytes + scales.bytes) as u64);
                Ok(Self::W8A16 { w_i8, scales })
            } else {
                let w = VisBuf::upload_f32_as_f16(api, ctx, data)?;
                mem.set(mem.get() + w.bytes as u64);
                Ok(Self::Fp16 { w })
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn gemm(
            &self,
            api: &CudaDriverApi,
            kernels: &VisionKernels,
            stream: CUstream,
            cublas: CublasHandle,
            d_a: CUdeviceptr,
            d_out: CUdeviceptr,
            m_rows: usize,
            n_out: usize,
            k_in: usize,
            fp16_accum: bool,
            d_w_deq: CUdeviceptr,
            d_w8_ws: CUdeviceptr,
            w8_ws_bytes: usize,
        ) -> Result<()> {
            match self {
                Self::Fp16 { w } => {
                    gemm_row_major_f16(api, cublas, d_a, w.ptr, d_out, m_rows, n_out, k_in, fp16_accum)
                }
                Self::W8A16 { w_i8, scales } => {
                    if m_rows <= 80 && n_out.is_multiple_of(64) && k_in.is_multiple_of(32) {
                        let tiles_n = n_out / 64;
                        let k_tiles = k_in / 32;
                        let mut split_k = if m_rows <= 16 {
                            if tiles_n <= 16 { 4 } else { 2 }
                        } else if tiles_n <= 16 {
                            4
                        } else {
                            1
                        };
                        while split_k > 1 && k_tiles < split_k {
                            split_k /= 2;
                        }
                        while split_k > 1 && w8_ws_bytes < (split_k * m_rows * n_out * 4) {
                            split_k /= 2;
                        }
                        let (sk_fn, gy) = if m_rows <= 16 {
                            let f = match split_k {
                                4 => kernels.w8_sk_16_4,
                                2 => kernels.w8_sk_16_2,
                                _ => kernels.w8_sk_16_1,
                            };
                            (f, 1u32)
                        } else if m_rows <= 48 {
                            let f = match split_k {
                                4 => kernels.w8_sk_48_4,
                                2 => kernels.w8_sk_48_2,
                                _ => kernels.w8_sk_48_1,
                            };
                            (f, 1u32)
                        } else {
                            let f = match split_k {
                                4 => kernels.w8_sk_80_4,
                                2 => kernels.w8_sk_80_2,
                                _ => kernels.w8_sk_80_1,
                            };
                            (f, 1u32)
                        };
                        unsafe {
                            let mut pa = d_a;
                            let mut pb = w_i8.ptr;
                            let mut ps = scales.ptr;
                            let mut pc = d_out;
                            let mut pws = d_w8_ws;
                            let mut cm = m_rows as i32;
                            let mut cn = n_out as i32;
                            let mut ck = k_in as i32;
                            let mut args: [*mut c_void; 8] = [
                                &mut pa as *mut _ as *mut c_void,
                                &mut pb as *mut _ as *mut c_void,
                                &mut ps as *mut _ as *mut c_void,
                                &mut pc as *mut _ as *mut c_void,
                                &mut pws as *mut _ as *mut c_void,
                                &mut cm as *mut _ as *mut c_void,
                                &mut cn as *mut _ as *mut c_void,
                                &mut ck as *mut _ as *mut c_void,
                            ];
                            launch(
                                api,
                                sk_fn,
                                (tiles_n as u32, gy, split_k as u32),
                                (128, 1, 1),
                                stream,
                                &mut args,
                            )?;
                            if split_k > 1 {
                                let red_fn = if split_k == 4 {
                                    kernels.w8_red_4
                                } else {
                                    kernels.w8_red_2
                                };
                                let mut mn = (m_rows * n_out) as i32;
                                let mut r_args: [*mut c_void; 3] = [
                                    &mut pws as *mut _ as *mut c_void,
                                    &mut pc as *mut _ as *mut c_void,
                                    &mut mn as *mut _ as *mut c_void,
                                ];
                                launch(
                                    api,
                                    red_fn,
                                    (((m_rows * n_out) / 2).div_ceil(256) as u32, 1, 1),
                                    (256, 1, 1),
                                    stream,
                                    &mut r_args,
                                )?;
                            }
                        }
                        Ok(())
                    } else {
                        unsafe {
                            let mut pi8 = w_i8.ptr;
                            let mut psc = scales.ptr;
                            let mut pout = d_w_deq;
                            let mut cn = n_out as i32;
                            let mut ck = k_in as i32;
                            let mut d_args: [*mut c_void; 5] = [
                                &mut pi8 as *mut _ as *mut c_void,
                                &mut psc as *mut _ as *mut c_void,
                                &mut pout as *mut _ as *mut c_void,
                                &mut cn as *mut _ as *mut c_void,
                                &mut ck as *mut _ as *mut c_void,
                            ];
                            let n_threads = if k_in.is_multiple_of(4) {
                                n_out * (k_in / 4)
                            } else {
                                n_out * k_in
                            };
                            launch(
                                api,
                                kernels.dequant_w8,
                                (n_threads.div_ceil(256) as u32, 1, 1),
                                (256, 1, 1),
                                stream,
                                &mut d_args,
                            )?;
                        }
                        gemm_row_major_f16(
                            api, cublas, d_a, d_w_deq, d_out, m_rows, n_out, k_in, fp16_accum,
                        )
                    }
                }
            }
        }
    }

    enum VisEmbed {
        Fp16 { w: VisBuf },
        Q8 { w_i8: VisBuf, scales: VisBuf },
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

    fn bucket_b1_len(l: usize) -> usize {
        if l <= 128 {
            128
        } else if l <= 256 {
            l.div_ceil(32) * 32
        } else {
            l.div_ceil(64) * 64
        }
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
        qkv_w: VisLinear,
        qkv_b: VisBuf,
        o_w: VisLinear,
        o_b: VisBuf,
        ln2_w: VisBuf,
        ln2_b: VisBuf,
        fc1_w: VisLinear,
        fc1_b: VisBuf,
        fc2_w: VisLinear,
        fc2_b: VisBuf,
    }

    struct GpuLlamaLayer {
        in_norm_w: VisBuf,
        qkv_w: VisLinear, // [dt + 2*kv_d, dt] fused Q;K;V
        o_w: VisLinear,
        post_norm_w: VisBuf,
        gate_up_w: VisLinear, // [2*it, dt] fused gate;up
        down_w: VisLinear,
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

    struct GpuVisionLoraLinear {
        a: VisBuf, // [rank_pad, in_features] FP16
        b: VisBuf, // [out_features, rank_pad] FP16
        in_features: usize,
        out_features: usize,
        rank_pad: usize,
        scale: f32,
    }

    impl GpuVisionLoraLinear {
        fn upload(
            api: &CudaDriverApi,
            ctx: CUcontext,
            delta: &LoraLinearDelta,
        ) -> Result<Self> {
            let r = delta.rank;
            let in_f = delta.in_features;
            let out_f = delta.out_features;
            let rank_pad = r.max(1).div_ceil(8) * 8;
            let mut a_bits = vec![0u16; rank_pad * in_f];
            for row in 0..r {
                let src = &delta.lora_a[row * in_f..(row + 1) * in_f];
                let dst = &mut a_bits[row * in_f..(row + 1) * in_f];
                for c in 0..in_f {
                    dst[c] = f16::from_f32(src[c]).to_bits();
                }
            }
            let mut b_bits = vec![0u16; out_f * rank_pad];
            for row in 0..out_f {
                let src = &delta.lora_b[row * r..(row + 1) * r];
                let dst = &mut b_bits[row * rank_pad..(row + 1) * rank_pad];
                for c in 0..r {
                    dst[c] = f16::from_f32(src[c]).to_bits();
                }
            }
            Ok(Self {
                a: VisBuf::upload_slice(api, ctx, &a_bits)?,
                b: VisBuf::upload_slice(api, ctx, &b_bits)?,
                in_features: in_f,
                out_features: out_f,
                rank_pad,
                scale: delta.scale,
            })
        }

        /// Adds `scale * (X @ A^T) @ B^T` directly into strided FP16 matrix slice `Y[:, col_off..col_off + out_features]`
        /// (`Y` has row stride `out_stride` in FP16 elements), using FP32 accumulation for parity.
        #[allow(clippy::too_many_arguments)]
        fn apply_strided(
            &self,
            api: &CudaDriverApi,
            cublas: CublasHandle,
            d_x: CUdeviceptr,
            d_y: CUdeviceptr,
            d_tmp: CUdeviceptr,
            m_rows: usize,
            col_off: usize,
            out_stride: usize,
        ) -> Result<()> {
            if m_rows == 0 || self.scale == 0.0 {
                return Ok(());
            }
            let one: f32 = 1.0;
            let zero: f32 = 0.0;
            let scale: f32 = self.scale;
            // Step 1: tmp[M, R_pad] = X[M, K] @ A[R_pad, K]^T
            let st1 = unsafe {
                (api.cublas_gemm_ex)(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    self.rank_pad as c_int,
                    m_rows as c_int,
                    self.in_features as c_int,
                    &one as *const f32 as *const c_void,
                    self.a.ptr as *const c_void,
                    CUDA_R_16F,
                    self.in_features as c_int,
                    d_x as *const c_void,
                    CUDA_R_16F,
                    self.in_features as c_int,
                    &zero as *const f32 as *const c_void,
                    d_tmp as *mut c_void,
                    CUDA_R_16F,
                    self.rank_pad as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            };
            if st1 != CUBLAS_STATUS_SUCCESS {
                return Err(LayaError::Backend(format!(
                    "cublasGemmEx(vision LoRA A, M={m_rows}, R={}, K={}) failed: status {st1}",
                    self.rank_pad, self.in_features
                )));
            }
            // Step 2: Y[:, col_off..col_off + N] += scale * (tmp[M, R_pad] @ B[N, R_pad]^T)
            let d_y_slice = d_y + ((col_off * 2) as u64);
            let st2 = unsafe {
                (api.cublas_gemm_ex)(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    self.out_features as c_int,
                    m_rows as c_int,
                    self.rank_pad as c_int,
                    &scale as *const f32 as *const c_void,
                    self.b.ptr as *const c_void,
                    CUDA_R_16F,
                    self.rank_pad as c_int,
                    d_tmp as *const c_void,
                    CUDA_R_16F,
                    self.rank_pad as c_int,
                    &one as *const f32 as *const c_void,
                    d_y_slice as *mut c_void,
                    CUDA_R_16F,
                    out_stride as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            };
            if st2 != CUBLAS_STATUS_SUCCESS {
                return Err(LayaError::Backend(format!(
                    "cublasGemmEx(vision LoRA B, M={m_rows}, N={}, R={}) failed: status {st2}",
                    self.out_features, self.rank_pad
                )));
            }
            Ok(())
        }
    }

    #[derive(Default)]
    struct GpuSiglipLoraLayer {
        q_proj: Option<GpuVisionLoraLinear>,
        k_proj: Option<GpuVisionLoraLinear>,
        v_proj: Option<GpuVisionLoraLinear>,
        out_proj: Option<GpuVisionLoraLinear>,
        fc1: Option<GpuVisionLoraLinear>,
        fc2: Option<GpuVisionLoraLinear>,
    }

    #[derive(Default)]
    struct GpuLlamaLoraLayer {
        q_proj: Option<GpuVisionLoraLinear>,
        k_proj: Option<GpuVisionLoraLinear>,
        v_proj: Option<GpuVisionLoraLinear>,
        o_proj: Option<GpuVisionLoraLinear>,
        gate_proj: Option<GpuVisionLoraLinear>,
        up_proj: Option<GpuVisionLoraLinear>,
        down_proj: Option<GpuVisionLoraLinear>,
    }

    struct GpuVisionLora {
        vision_layers: Vec<GpuSiglipLoraLayer>,
        connector: Option<GpuVisionLoraLinear>,
        text_layers: Vec<GpuLlamaLoraLayer>,
        has_vision_tower_deltas: bool,
        max_rank_pad: usize,
        cache_tag: u64,
    }

    impl GpuVisionLora {
        fn upload(
            api: &CudaDriverApi,
            ctx: CUcontext,
            cfg: &VisionCheckpointConfig,
            ad: &VisionAdapter,
        ) -> Result<Self> {
            let dv = cfg.vision.hidden_size;
            let iv = cfg.vision.intermediate_size;
            let conn_in = cfg.scale_factor * cfg.scale_factor * dv;
            let dt = cfg.text.hidden_size;
            let kv_d = cfg.text.num_key_value_heads * cfg.text.head_dim;
            let it = cfg.text.intermediate_size;

            let mut max_rank_pad = 0usize;
            let mut up = |opt: &Option<LoraLinearDelta>, exp_out: usize, exp_in: usize, tag: &str| -> Result<Option<GpuVisionLoraLinear>> {
                let Some(d) = opt.as_ref() else {
                    return Ok(None);
                };
                if d.out_features != exp_out || d.in_features != exp_in {
                    return Err(LayaError::Adapter(format!(
                        "vision LoRA '{}' shape mismatch on {tag}: got {}x{}, expected {}x{}",
                        ad.name, d.out_features, d.in_features, exp_out, exp_in
                    )));
                }
                let g = GpuVisionLoraLinear::upload(api, ctx, d)?;
                if g.rank_pad > max_rank_pad {
                    max_rank_pad = g.rank_pad;
                }
                Ok(Some(g))
            };

            let mut vision_layers = Vec::with_capacity(ad.vision_layers.len());
            for (i, ly) in ad.vision_layers.iter().enumerate() {
                if i >= cfg.vision.num_hidden_layers {
                    return Err(LayaError::Adapter(format!(
                        "vision LoRA '{}' references vision layer {i} >= {}",
                        ad.name, cfg.vision.num_hidden_layers
                    )));
                }
                vision_layers.push(GpuSiglipLoraLayer {
                    q_proj: up(&ly.q_proj, dv, dv, "vision.q_proj")?,
                    k_proj: up(&ly.k_proj, dv, dv, "vision.k_proj")?,
                    v_proj: up(&ly.v_proj, dv, dv, "vision.v_proj")?,
                    out_proj: up(&ly.out_proj, dv, dv, "vision.out_proj")?,
                    fc1: up(&ly.fc1, iv, dv, "vision.fc1")?,
                    fc2: up(&ly.fc2, dv, iv, "vision.fc2")?,
                });
            }
            let connector = up(&ad.connector, dt, conn_in, "connector.proj")?;

            let mut text_layers = Vec::with_capacity(ad.text_layers.len());
            for (i, ly) in ad.text_layers.iter().enumerate() {
                if i >= cfg.text.num_hidden_layers {
                    return Err(LayaError::Adapter(format!(
                        "vision LoRA '{}' references text layer {i} >= {}",
                        ad.name, cfg.text.num_hidden_layers
                    )));
                }
                text_layers.push(GpuLlamaLoraLayer {
                    q_proj: up(&ly.q_proj, dt, dt, "text.q_proj")?,
                    k_proj: up(&ly.k_proj, kv_d, dt, "text.k_proj")?,
                    v_proj: up(&ly.v_proj, kv_d, dt, "text.v_proj")?,
                    o_proj: up(&ly.o_proj, dt, dt, "text.o_proj")?,
                    gate_proj: up(&ly.gate_proj, it, dt, "text.gate_proj")?,
                    up_proj: up(&ly.up_proj, it, dt, "text.up_proj")?,
                    down_proj: up(&ly.down_proj, dt, it, "text.down_proj")?,
                });
            }

            let has_vision_tower_deltas = ad.has_vision_tower_deltas();
            let cache_tag = if has_vision_tower_deltas {
                let mut h = 0xcbf29ce484222325u64;
                for &b in ad.name.as_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                for &b in &ad.version.to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                h.max(1)
            } else {
                0
            };

            Ok(Self {
                vision_layers,
                connector,
                text_layers,
                has_vision_tower_deltas,
                max_rank_pad,
                cache_tag,
            })
        }
    }

    struct VisionScratch {
        // GPU Lanczos buffers + shape cache
        v_rgb_u8: VisBuf,
        v_tmp_f32: VisBuf,
        lanczos_cache: HashMap<(usize, usize), GpuLanczosPair>,
        lanczos_lru: VecDeque<(usize, usize)>,
        // Vision tower workspace + captured CUDA Graphs (keyed by n_miss)
        v_patches: VisBuf,
        v_x: VisBuf,
        v_xn: VisBuf,
        v_qkv: VisBuf,
        v_o: VisBuf,
        v_fc1: VisBuf,
        v_shuf: VisBuf,
        v_img_feats: VisBuf,
        v_lens: VisBuf,
        vision_graphs: HashMap<usize, CapturedGraph>,
        // GPU Image Feature LRU Cache (keyed by (64-bit RGB content hash, vision_adapter_tag))
        // Note: tag == 0 for base & SmolLM2-only LoRAs so image features stay 100% shared!
        img_cache: HashMap<(u64, u64), VisBuf>,
        img_cache_lru: VecDeque<(u64, u64)>,
        // Contiguous assembled image features for the current request (`[n_images, img_seq_len, dt]`)
        t_img_feats_slot: VisBuf,
        // Vision LoRA device cache + rank scratch buffer (never touches CUDA Graph buffers)
        loras: HashMap<(String, u64), Arc<GpuVisionLora>>,
        lora_lru: VecDeque<(String, u64)>,
        d_lora_tmp: VisBuf,
        // Text + Prefix KV-Cache + Decision Head workspace
        t_tok_or_img: VisBuf,
        t_pos_ids: VisBuf,
        t_tok_qtype: VisBuf,
        t_row_offsets: VisBuf,
        t_lens: VisBuf,
        t_span_s0: VisBuf,
        t_span_s1: VisBuf,
        t_h: VisBuf,
        t_xn: VisBuf,
        t_qkv: VisBuf,
        t_o: VisBuf,
        t_gu: VisBuf,
        t_act: VisBuf,
        // Prefix KV-cache buffers (used when B > 1 and common_prefix >= 32)
        p_h_norm: VisBuf,
        p_k_cache: Vec<VisBuf>,
        p_v_cache: Vec<VisBuf>,
        p_full_row_offsets: VisBuf,
        p_full_lens: VisBuf,
        p_row_qtypes: VisBuf,
        // FP32 Decision Head workspace
        h_f32: VisBuf,
        h_xn_f32: VisBuf,
        h_qkv_f32: VisBuf,
        h_o_f32: VisBuf,
        h_ffn_f32: VisBuf,
        // W8A16 scratch (only allocated when use_w8 == true)
        w_deq: VisBuf,
        w8_ws: VisBuf,
        // Captured B==1 Text+Head CUDA Graphs (keyed by (l_bucket, has_img))
        b1_graphs: HashMap<(usize, bool), CapturedGraph>,
        b1_graph_lru: VecDeque<(usize, bool)>,
        // Reusable host staging
        patches_f16_host: Vec<u16>,
        h_f32_host: Vec<f32>,
    }

    impl VisionScratch {
        fn new(
            api: &CudaDriverApi,
            ctx: CUcontext,
            cfg: &VisionCheckpointConfig,
            max_head_ffn: usize,
            use_w8: bool,
        ) -> Result<Self> {
            let a = |n| VisBuf::alloc(api, ctx, n);
            let np = cfg.num_patches();
            let dv = cfg.vision.hidden_size;
            let iv = cfg.vision.intermediate_size;
            let sf = cfg.scale_factor;
            let conn_in = sf * sf * dv;
            let img_seq_len = cfg.image_seq_len;
            let dt = cfg.text.hidden_size;
            let kv_d = cfg.text.num_key_value_heads * cfg.text.head_dim;
            let qkv_t = dt + 2 * kv_d;
            let it = cfg.text.intermediate_size;
            let n_text_layers = cfg.text.num_hidden_layers;

            // Pre-size vision buffers for n_img = 1 and text/head buffers for M = 1024, B = 16
            // so normal serving never reallocates or invalidates captured CUDA graphs!
            let init_m = 1024usize;
            let init_b = 16usize;
            let mut p_k_cache = Vec::with_capacity(n_text_layers);
            let mut p_v_cache = Vec::with_capacity(n_text_layers);
            for _ in 0..n_text_layers {
                p_k_cache.push(a(256 * kv_d * 2)?);
                p_v_cache.push(a(256 * kv_d * 2)?);
            }

            let w_deq_sz = if use_w8 {
                (dt * conn_in).max(3 * dv * dv).max(2 * it * dt) * 2
            } else {
                16
            };
            let w8_ws_sz = if use_w8 { 4 * 80 * (2 * it).max(3 * dv) * 4 } else { 16 };

            Ok(Self {
                v_rgb_u8: a(640 * 480 * 3)?,
                v_tmp_f32: a(cfg.vision.image_size * 640 * 3 * 4)?,
                lanczos_cache: HashMap::new(),
                lanczos_lru: VecDeque::new(),
                v_patches: a(np * 3 * cfg.vision.patch_size * cfg.vision.patch_size * 2)?,
                v_x: a(np * dv * 2)?,
                v_xn: a(np * dv * 2)?,
                v_qkv: a(np * 3 * dv * 2)?,
                v_o: a(np * dv * 2)?,
                v_fc1: a(np * iv * 2)?,
                v_shuf: a(img_seq_len * conn_in * 2)?,
                v_img_feats: a(img_seq_len * dt * 2)?,
                v_lens: a(16 * 4)?,
                vision_graphs: HashMap::new(),
                img_cache: HashMap::new(),
                img_cache_lru: VecDeque::new(),
                t_img_feats_slot: a(4 * img_seq_len * dt * 2)?,
                loras: HashMap::new(),
                lora_lru: VecDeque::new(),
                d_lora_tmp: a(init_m * 32 * 2)?,
                t_tok_or_img: a(init_m * 4)?,
                t_pos_ids: a(init_m * 4)?,
                t_tok_qtype: a(init_m * 4)?,
                t_row_offsets: a(init_b * 4)?,
                t_lens: a(init_b * 4)?,
                t_span_s0: a(init_b * 4)?,
                t_span_s1: a(init_b * 4)?,
                t_h: a(init_m * dt * 2)?,
                t_xn: a(init_m * dt * 2)?,
                t_qkv: a(init_m * qkv_t * 2)?,
                t_o: a(init_m * dt * 2)?,
                t_gu: a(init_m * 2 * it * 2)?,
                t_act: a(init_m * it * 2)?,
                p_h_norm: a(256 * dt * 2)?,
                p_k_cache,
                p_v_cache,
                p_full_row_offsets: a(init_b * 4)?,
                p_full_lens: a(init_b * 4)?,
                p_row_qtypes: a(init_b * 4)?,
                h_f32: a(init_m * dt * 4)?,
                h_xn_f32: a(init_m * dt * 4)?,
                h_qkv_f32: a(init_m * 3 * dt * 4)?,
                h_o_f32: a(init_m * dt * 4)?,
                h_ffn_f32: a(init_m * max_head_ffn * 4)?,
                w_deq: a(w_deq_sz)?,
                w8_ws: a(w8_ws_sz)?,
                b1_graphs: HashMap::new(),
                b1_graph_lru: VecDeque::new(),
                patches_f16_host: Vec::new(),
                h_f32_host: Vec::new(),
            })
        }

        fn ensure_vision_cap(
            &mut self,
            api: &CudaDriverApi,
            cfg: &VisionCheckpointConfig,
            n_img: usize,
        ) -> Result<()> {
            let np = cfg.num_patches();
            let total_p = n_img * np;
            let dv = cfg.vision.hidden_size;
            let iv = cfg.vision.intermediate_size;
            let sf = cfg.scale_factor;
            let conn_in = sf * sf * dv;
            let img_seq_len = cfg.image_seq_len;
            let dt = cfg.text.hidden_size;
            let patch_in = 3 * cfg.vision.patch_size * cfg.vision.patch_size;

            let mut moved = false;
            moved |= self.v_patches.ensure_cap(api, total_p * patch_in * 2)?;
            moved |= self.v_x.ensure_cap(api, total_p * dv * 2)?;
            moved |= self.v_xn.ensure_cap(api, total_p * dv * 2)?;
            moved |= self.v_qkv.ensure_cap(api, total_p * 3 * dv * 2)?;
            moved |= self.v_o.ensure_cap(api, total_p * dv * 2)?;
            moved |= self.v_fc1.ensure_cap(api, total_p * iv * 2)?;
            moved |= self.v_shuf.ensure_cap(api, n_img * img_seq_len * conn_in * 2)?;
            moved |= self.v_img_feats.ensure_cap(api, n_img * img_seq_len * dt * 2)?;
            moved |= self.v_lens.ensure_cap(api, n_img * 4)?;
            if moved {
                self.vision_graphs.clear();
            }
            Ok(())
        }

        fn ensure_text_cap(
            &mut self,
            api: &CudaDriverApi,
            cfg: &VisionCheckpointConfig,
            max_head_ffn: usize,
            m_cap: usize,
            b_cap: usize,
            img_slots_cap: usize,
        ) -> Result<()> {
            let dt = cfg.text.hidden_size;
            let kv_d = cfg.text.num_key_value_heads * cfg.text.head_dim;
            let qkv_t = dt + 2 * kv_d;
            let it = cfg.text.intermediate_size;

            let mut moved = false;
            moved |= self.t_img_feats_slot.ensure_cap(api, img_slots_cap.max(1) * dt * 2)?;
            moved |= self.t_tok_or_img.ensure_cap(api, m_cap * 4)?;
            moved |= self.t_pos_ids.ensure_cap(api, m_cap * 4)?;
            moved |= self.t_tok_qtype.ensure_cap(api, m_cap * 4)?;
            moved |= self.t_row_offsets.ensure_cap(api, b_cap * 4)?;
            moved |= self.t_lens.ensure_cap(api, b_cap * 4)?;
            moved |= self.t_span_s0.ensure_cap(api, b_cap * 4)?;
            moved |= self.t_span_s1.ensure_cap(api, b_cap * 4)?;
            moved |= self.t_h.ensure_cap(api, m_cap * dt * 2)?;
            moved |= self.t_xn.ensure_cap(api, m_cap * dt * 2)?;
            moved |= self.t_qkv.ensure_cap(api, m_cap * qkv_t * 2)?;
            moved |= self.t_o.ensure_cap(api, m_cap * dt * 2)?;
            moved |= self.t_gu.ensure_cap(api, m_cap * 2 * it * 2)?;
            moved |= self.t_act.ensure_cap(api, m_cap * it * 2)?;
            moved |= self.h_f32.ensure_cap(api, m_cap * dt * 4)?;
            moved |= self.h_xn_f32.ensure_cap(api, m_cap * dt * 4)?;
            moved |= self.h_qkv_f32.ensure_cap(api, m_cap * 3 * dt * 4)?;
            moved |= self.h_o_f32.ensure_cap(api, m_cap * dt * 4)?;
            moved |= self.h_ffn_f32.ensure_cap(api, m_cap * max_head_ffn * 4)?;
            if moved {
                self.b1_graphs.clear();
                self.b1_graph_lru.clear();
            }
            Ok(())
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
        connector_proj_w: VisLinear,
        // Text weights
        embed_tokens: VisEmbed,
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
        // Synchronized scratch, caches & captured graphs
        scratch: Mutex<VisionScratch>,
    }

    pub struct CudaVisionBackend {
        cfg: VisionCheckpointConfig,
        device_index: usize,
        device_name: String,
        use_w8: bool,
        fp16_accum: bool,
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
                // Free every VisBuf & CapturedGraph BEFORE destroying cublas/stream/module/context.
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
            Self::from_weights_with_options(w, device_index, QuantFormat::Fp16, false)
        }

        pub fn from_weights_with_options(
            w: VisionWeights,
            device_index: usize,
            quant: QuantFormat,
            fp16_accum: bool,
        ) -> Result<Self> {
            let use_w8 = matches!(quant, QuantFormat::W8A16 | QuantFormat::Q8_0);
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

                    let dv = w.cfg.vision.hidden_size;
                    let iv = w.cfg.vision.intermediate_size;
                    let conn_in = w.cfg.scale_factor * w.cfg.scale_factor * dv;
                    let dt = w.cfg.text.hidden_size;
                    let kv_d = w.cfg.text.num_key_value_heads * w.cfg.text.head_dim;
                    let it = w.cfg.text.intermediate_size;
                    let vocab = w.cfg.text.vocab_size;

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
                            qkv_w: VisLinear::upload(api, ctx, &qkv_w_host, 3 * dv, dv, use_w8, &mem)?,
                            qkv_b: up_f16(&qkv_b_host)?,
                            o_w: VisLinear::upload(api, ctx, &l.o_w, dv, dv, use_w8, &mem)?,
                            o_b: up_f16(&l.o_b)?,
                            ln2_w: up_f32(&l.ln2_w)?,
                            ln2_b: up_f32(&l.ln2_b)?,
                            fc1_w: VisLinear::upload(api, ctx, &l.fc1_w, iv, dv, use_w8, &mem)?,
                            fc1_b: up_f16(&l.fc1_b)?,
                            fc2_w: VisLinear::upload(api, ctx, &l.fc2_w, dv, iv, use_w8, &mem)?,
                            fc2_b: up_f16(&l.fc2_b)?,
                        });
                    }
                    let vision_post_ln_w = up_f32(&w.vision_post_ln_w)?;
                    let vision_post_ln_b = up_f32(&w.vision_post_ln_b)?;
                    let connector_proj_w =
                        VisLinear::upload(api, ctx, &w.connector_proj_w, dt, conn_in, use_w8, &mem)?;

                    let embed_tokens = if use_w8 {
                        let (qi8, sc) = quantize_row_sym_i8(&w.embed_tokens, vocab, dt);
                        let w_i8 = VisBuf::upload_slice(api, ctx, &qi8)?;
                        let scales = VisBuf::upload_slice(api, ctx, &sc)?;
                        mem.set(mem.get() + (w_i8.bytes + scales.bytes) as u64);
                        VisEmbed::Q8 { w_i8, scales }
                    } else {
                        VisEmbed::Fp16 {
                            w: up_f16(&w.embed_tokens)?,
                        }
                    };

                    let mut text_layers = Vec::with_capacity(w.text_layers.len());
                    for l in &w.text_layers {
                        let mut qkv_w_host = Vec::with_capacity(l.q_w.len() + l.k_w.len() + l.v_w.len());
                        qkv_w_host.extend_from_slice(&l.q_w);
                        qkv_w_host.extend_from_slice(&l.k_w);
                        qkv_w_host.extend_from_slice(&l.v_w);

                        let mut gu_w_host = Vec::with_capacity(l.gate_w.len() + l.up_w.len());
                        gu_w_host.extend_from_slice(&l.gate_w);
                        gu_w_host.extend_from_slice(&l.up_w);

                        text_layers.push(GpuLlamaLayer {
                            in_norm_w: up_f32(&l.in_norm_w)?,
                            qkv_w: VisLinear::upload(
                                api,
                                ctx,
                                &qkv_w_host,
                                dt + 2 * kv_d,
                                dt,
                                use_w8,
                                &mem,
                            )?,
                            o_w: VisLinear::upload(api, ctx, &l.o_w, dt, dt, use_w8, &mem)?,
                            post_norm_w: up_f32(&l.post_norm_w)?,
                            gate_up_w: VisLinear::upload(
                                api,
                                ctx,
                                &gu_w_host,
                                2 * it,
                                dt,
                                use_w8,
                                &mem,
                            )?,
                            down_w: VisLinear::upload(api, ctx, &l.down_w, dt, it, use_w8, &mem)?,
                        });
                    }
                    let text_final_norm_w = up_f32(&w.text_final_norm_w)?;

                    let max_rope_len = w.cfg.max_len.max(4096);
                    let (cos_vec, sin_vec) =
                        build_rope_tables(max_rope_len, w.cfg.text.head_dim, w.cfg.text.rope_theta);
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
                    let scratch = VisionScratch::new(api, ctx, &w.cfg, max_head_ffn, use_w8)?;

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
                    use_w8,
                    fp16_accum,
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

        /// Enqueue SigLIP-B/16 (12L) + Post-LN + 4× Pixel-Shuffle + Connector for `n_img` images
        /// already unpacked in `sc.v_patches` -> writes `[n_img * img_seq_len, dt]` into `sc.v_img_feats`.
        /// 100% CUDA Graph capture-safe when `lora.is_none()`!
        fn enqueue_vision_tower(
            &self,
            api: &CudaDriverApi,
            inner: &CudaVisionInner,
            sc: &VisionScratch,
            n_img: usize,
            lora: Option<&GpuVisionLora>,
        ) -> Result<()> {
            let dv = self.cfg.vision.hidden_size;
            let hv = self.cfg.vision.num_attention_heads;
            let iv = self.cfg.vision.intermediate_size;
            let np = self.cfg.num_patches();
            let grid_side = self.cfg.vision.image_size / self.cfg.vision.patch_size;
            let sf = self.cfg.scale_factor;
            let conn_in = sf * sf * dv;
            let img_seq_len = self.cfg.image_seq_len;
            let patch_in = 3 * self.cfg.vision.patch_size * self.cfg.vision.patch_size;
            let v_eps = self.cfg.vision.layer_norm_eps as f32;
            let dt = self.cfg.text.hidden_size;

            let total_p = n_img * np;
            let total_v_elems = (total_p * dv) as u32;
            let total_v_qkv = (total_p * 3 * dv) as u32;
            let total_v_fc1 = (total_p * iv) as u32;
            let flash_grid_v = (np.div_ceil(32) as u32, (n_img * hv) as u32, 1u32);

            // Patch embedding GEMM (always FP32 accum for clean input features)
            gemm_row_major_f16(
                api,
                self.cublas,
                sc.v_patches.ptr,
                inner.patch_emb_w.ptr,
                sc.v_x.ptr,
                total_p,
                dv,
                patch_in,
                false,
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
                launch(
                    api,
                    self.kernels.add_bias_pos_f16,
                    (total_v_elems.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    self.stream,
                    &mut args,
                )?;
            }

            // 12 SigLIP encoder layers (WMMA Tensor Core FlashAttention v2!)
            for (ly_idx, ly) in inner.vision_layers.iter().enumerate() {
                let v_lora = lora.and_then(|l| l.vision_layers.get(ly_idx));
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

                ly.qkv_w.gemm(
                    api, &self.kernels, self.stream, self.cublas,
                    sc.v_xn.ptr, sc.v_qkv.ptr, total_p, 3 * dv, dv,
                    self.fp16_accum, sc.w_deq.ptr, sc.w8_ws.ptr, sc.w8_ws.bytes,
                )?;
                if let Some(vl) = v_lora {
                    if let Some(d) = vl.q_proj.as_ref() {
                        d.apply_strided(api, self.cublas, sc.v_xn.ptr, sc.v_qkv.ptr, sc.d_lora_tmp.ptr, total_p, 0, 3 * dv)?;
                    }
                    if let Some(d) = vl.k_proj.as_ref() {
                        d.apply_strided(api, self.cublas, sc.v_xn.ptr, sc.v_qkv.ptr, sc.d_lora_tmp.ptr, total_p, dv, 3 * dv)?;
                    }
                    if let Some(d) = vl.v_proj.as_ref() {
                        d.apply_strided(api, self.cublas, sc.v_xn.ptr, sc.v_qkv.ptr, sc.d_lora_tmp.ptr, total_p, 2 * dv, 3 * dv)?;
                    }
                }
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

                ly.o_w.gemm(
                    api, &self.kernels, self.stream, self.cublas,
                    sc.v_o.ptr, sc.v_xn.ptr, total_p, dv, dv,
                    self.fp16_accum, sc.w_deq.ptr, sc.w8_ws.ptr, sc.w8_ws.bytes,
                )?;
                if let Some(d) = v_lora.and_then(|vl| vl.out_proj.as_ref()) {
                    d.apply_strided(api, self.cublas, sc.v_o.ptr, sc.v_xn.ptr, sc.d_lora_tmp.ptr, total_p, 0, dv)?;
                }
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

                ly.fc1_w.gemm(
                    api, &self.kernels, self.stream, self.cublas,
                    sc.v_xn.ptr, sc.v_fc1.ptr, total_p, iv, dv,
                    self.fp16_accum, sc.w_deq.ptr, sc.w8_ws.ptr, sc.w8_ws.bytes,
                )?;
                if let Some(d) = v_lora.and_then(|vl| vl.fc1.as_ref()) {
                    d.apply_strided(api, self.cublas, sc.v_xn.ptr, sc.v_fc1.ptr, sc.d_lora_tmp.ptr, total_p, 0, iv)?;
                }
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

                ly.fc2_w.gemm(
                    api, &self.kernels, self.stream, self.cublas,
                    sc.v_fc1.ptr, sc.v_xn.ptr, total_p, dv, iv,
                    self.fp16_accum, sc.w_deq.ptr, sc.w8_ws.ptr, sc.w8_ws.bytes,
                )?;
                if let Some(d) = v_lora.and_then(|vl| vl.fc2.as_ref()) {
                    d.apply_strided(api, self.cublas, sc.v_fc1.ptr, sc.v_xn.ptr, sc.d_lora_tmp.ptr, total_p, 0, dv)?;
                }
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

            // Post-LN -> 4x Pixel-Shuffle -> Connector (FP32 accum because K=12288!)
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

            inner.connector_proj_w.gemm(
                api, &self.kernels, self.stream, self.cublas,
                sc.v_shuf.ptr, sc.v_img_feats.ptr, n_img * img_seq_len, dt, conn_in,
                false, sc.w_deq.ptr, sc.w8_ws.ptr, sc.w8_ws.bytes,
            )?;
            if let Some(d) = lora.and_then(|l| l.connector.as_ref()) {
                d.apply_strided(
                    api,
                    self.cublas,
                    sc.v_shuf.ptr,
                    sc.v_img_feats.ptr,
                    sc.d_lora_tmp.ptr,
                    n_img * img_seq_len,
                    0,
                    dt,
                )?;
            }

            Ok(())
        }

        fn enqueue_emb_splice(
            &self,
            api: &CudaDriverApi,
            inner: &CudaVisionInner,
            sc: &VisionScratch,
            m_tokens: usize,
            has_img: bool,
        ) -> Result<()> {
            let dt = self.cfg.text.hidden_size;
            let vocab = self.cfg.text.vocab_size;
            let total_t_elems = (m_tokens * dt) as u32;
            let img_ptr = if has_img { sc.t_img_feats_slot.ptr } else { 0 };
            match &inner.embed_tokens {
                VisEmbed::Fp16 { w } => unsafe {
                    let mut p_code = sc.t_tok_or_img.ptr;
                    let mut p_emb = w.ptr;
                    let mut p_img = img_ptr;
                    let mut p_out = sc.t_h.ptr;
                    let mut c_m = m_tokens as i32;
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
                    )
                },
                VisEmbed::Q8 { w_i8, scales } => unsafe {
                    let mut p_code = sc.t_tok_or_img.ptr;
                    let mut p_i8 = w_i8.ptr;
                    let mut p_sc = scales.ptr;
                    let mut p_img = img_ptr;
                    let mut p_out = sc.t_h.ptr;
                    let mut c_m = m_tokens as i32;
                    let mut c_d = dt as i32;
                    let mut c_v = vocab as i32;
                    let mut args: [*mut c_void; 8] = [
                        &mut p_code as *mut _ as *mut c_void,
                        &mut p_i8 as *mut _ as *mut c_void,
                        &mut p_sc as *mut _ as *mut c_void,
                        &mut p_img as *mut _ as *mut c_void,
                        &mut p_out as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_d as *mut _ as *mut c_void,
                        &mut c_v as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.emb_splice_q8_f16,
                        (total_t_elems.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )
                },
            }
        }

        /// Enqueue 20-layer SmolLM2 GQA (fused QKV + fused GateUp).
        /// - If `save_prefix_kv` is `true`, saves `(K, V)` of each layer into `sc.p_k_cache`/`sc.p_v_cache`
        ///   (requires `bsz == 1` and `m_tokens == prefix_len`).
        /// - If `use_prefix_len > 0`, attends each suffix query to `(sc.p_k_cache, sc.p_v_cache)` of length
        ///   `use_prefix_len` plus the suffix tokens!
        #[allow(clippy::too_many_arguments)]
        fn enqueue_smollm2_layers(
            &self,
            api: &CudaDriverApi,
            inner: &CudaVisionInner,
            sc: &VisionScratch,
            m_tokens: usize,
            bsz: usize,
            max_seq_l: usize,
            sdpa_mode: i32,
            save_prefix_kv: bool,
            use_prefix_len: usize,
            lora: Option<&GpuVisionLora>,
        ) -> Result<()> {
            let dt = self.cfg.text.hidden_size;
            let hq = self.cfg.text.num_attention_heads;
            let hkv = self.cfg.text.num_key_value_heads;
            let dh = self.cfg.text.head_dim;
            let kv_d = hkv * dh;
            let qkv_dim = dt + 2 * kv_d;
            let it = self.cfg.text.intermediate_size;
            let t_eps = self.cfg.text.rms_norm_eps as f32;

            let total_t_elems = (m_tokens * dt) as u32;
            let rope_total_q = (m_tokens * hq * (dh / 2)) as u32;
            let swiglu_n = (m_tokens * it) as u32;
            let sdpa_grid_t = (max_seq_l.div_ceil(4) as u32, hq as u32, bsz as u32);
            let kv_extract_n = (m_tokens * kv_d) as u32;

            for (ly_idx, ly) in inner.text_layers.iter().enumerate() {
                let t_lora = lora.and_then(|l| l.text_layers.get(ly_idx));
                // Input RMSNorm
                unsafe {
                    let mut px = sc.t_h.ptr;
                    let mut pw = ly.in_norm_w.ptr;
                    let mut pout = sc.t_xn.ptr;
                    let mut c_m = m_tokens as i32;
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
                        (m_tokens as u32, 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }

                // Fused QKV GEMM + optional strided Vision LoRA deltas
                ly.qkv_w.gemm(
                    api, &self.kernels, self.stream, self.cublas,
                    sc.t_xn.ptr, sc.t_qkv.ptr, m_tokens, qkv_dim, dt,
                    self.fp16_accum, sc.w_deq.ptr, sc.w8_ws.ptr, sc.w8_ws.bytes,
                )?;
                if let Some(tl) = t_lora {
                    if let Some(d) = tl.q_proj.as_ref() {
                        d.apply_strided(api, self.cublas, sc.t_xn.ptr, sc.t_qkv.ptr, sc.d_lora_tmp.ptr, m_tokens, 0, qkv_dim)?;
                    }
                    if let Some(d) = tl.k_proj.as_ref() {
                        d.apply_strided(api, self.cublas, sc.t_xn.ptr, sc.t_qkv.ptr, sc.d_lora_tmp.ptr, m_tokens, dt, qkv_dim)?;
                    }
                    if let Some(d) = tl.v_proj.as_ref() {
                        d.apply_strided(api, self.cublas, sc.t_xn.ptr, sc.t_qkv.ptr, sc.d_lora_tmp.ptr, m_tokens, dt + kv_d, qkv_dim)?;
                    }
                }

                // Packed GQA RoPE + optional KV extraction + SDPA
                unsafe {
                    let mut pqkv = sc.t_qkv.ptr;
                    let mut ppos = sc.t_pos_ids.ptr;
                    let mut pcos = inner.rope_cos.ptr;
                    let mut psin = inner.rope_sin.ptr;
                    let mut c_m = m_tokens as i32;
                    let mut c_hq = hq as i32;
                    let mut c_hkv = hkv as i32;
                    let mut c_dh = dh as i32;
                    let mut r_args: [*mut c_void; 8] = [
                        &mut pqkv as *mut _ as *mut c_void,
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
                        self.kernels.rope_gqa_packed,
                        (rope_total_q.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut r_args,
                    )?;

                    if save_prefix_kv {
                        let mut pk_out = sc.p_k_cache[ly_idx].ptr;
                        let mut pv_out = sc.p_v_cache[ly_idx].ptr;
                        let mut c_p = m_tokens as i32;
                        let mut e_args: [*mut c_void; 7] = [
                            &mut pqkv as *mut _ as *mut c_void,
                            &mut pk_out as *mut _ as *mut c_void,
                            &mut pv_out as *mut _ as *mut c_void,
                            &mut c_p as *mut _ as *mut c_void,
                            &mut c_hq as *mut _ as *mut c_void,
                            &mut c_hkv as *mut _ as *mut c_void,
                            &mut c_dh as *mut _ as *mut c_void,
                        ];
                        launch(
                            api,
                            self.kernels.extract_kv_packed,
                            (kv_extract_n.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            self.stream,
                            &mut e_args,
                        )?;
                    }

                    let mut po = sc.t_o.ptr;
                    let mut poff = sc.t_row_offsets.ptr;
                    let mut plens = sc.t_lens.ptr;
                    let mut ps0 = sc.t_span_s0.ptr;
                    let mut ps1 = sc.t_span_s1.ptr;
                    let mut c_b = bsz as i32;
                    let mut c_mode = sdpa_mode;

                    if use_prefix_len > 0 {
                        let mut pk_pre = sc.p_k_cache[ly_idx].ptr;
                        let mut pv_pre = sc.p_v_cache[ly_idx].ptr;
                        let mut c_plen = use_prefix_len as i32;
                        let mut a_args: [*mut c_void; 13] = [
                            &mut pqkv as *mut _ as *mut c_void,
                            &mut pk_pre as *mut _ as *mut c_void,
                            &mut pv_pre as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut poff as *mut _ as *mut c_void,
                            &mut plens as *mut _ as *mut c_void,
                            &mut ps0 as *mut _ as *mut c_void,
                            &mut ps1 as *mut _ as *mut c_void,
                            &mut c_plen as *mut _ as *mut c_void,
                            &mut c_b as *mut _ as *mut c_void,
                            &mut c_hq as *mut _ as *mut c_void,
                            &mut c_hkv as *mut _ as *mut c_void,
                            &mut c_mode as *mut _ as *mut c_void,
                        ];
                        launch(
                            api,
                            self.kernels.sdpa_prefix_gqa_packed,
                            sdpa_grid_t,
                            (128, 1, 1),
                            self.stream,
                            &mut a_args,
                        )?;
                    } else {
                        let mut a_args: [*mut c_void; 10] = [
                            &mut pqkv as *mut _ as *mut c_void,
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
                            self.kernels.sdpa_gqa_packed,
                            sdpa_grid_t,
                            (128, 1, 1),
                            self.stream,
                            &mut a_args,
                        )?;
                    }
                }

                // O proj + optional LoRA + residual
                ly.o_w.gemm(
                    api, &self.kernels, self.stream, self.cublas,
                    sc.t_o.ptr, sc.t_xn.ptr, m_tokens, dt, dt,
                    self.fp16_accum, sc.w_deq.ptr, sc.w8_ws.ptr, sc.w8_ws.bytes,
                )?;
                if let Some(d) = t_lora.and_then(|tl| tl.o_proj.as_ref()) {
                    d.apply_strided(api, self.cublas, sc.t_o.ptr, sc.t_xn.ptr, sc.d_lora_tmp.ptr, m_tokens, 0, dt)?;
                }
                unsafe {
                    let mut px = sc.t_h.ptr;
                    let mut pd = sc.t_xn.ptr;
                    let mut pb: CUdeviceptr = 0;
                    let mut c_m = m_tokens as i32;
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

                // Post-attention RMSNorm -> Fused Gate+Up GEMM -> Packed SwiGLU -> Down + residual
                unsafe {
                    let mut px = sc.t_h.ptr;
                    let mut pw = ly.post_norm_w.ptr;
                    let mut pout = sc.t_xn.ptr;
                    let mut c_m = m_tokens as i32;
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
                        (m_tokens as u32, 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }

                ly.gate_up_w.gemm(
                    api, &self.kernels, self.stream, self.cublas,
                    sc.t_xn.ptr, sc.t_gu.ptr, m_tokens, 2 * it, dt,
                    self.fp16_accum, sc.w_deq.ptr, sc.w8_ws.ptr, sc.w8_ws.bytes,
                )?;
                if let Some(tl) = t_lora {
                    if let Some(d) = tl.gate_proj.as_ref() {
                        d.apply_strided(api, self.cublas, sc.t_xn.ptr, sc.t_gu.ptr, sc.d_lora_tmp.ptr, m_tokens, 0, 2 * it)?;
                    }
                    if let Some(d) = tl.up_proj.as_ref() {
                        d.apply_strided(api, self.cublas, sc.t_xn.ptr, sc.t_gu.ptr, sc.d_lora_tmp.ptr, m_tokens, it, 2 * it)?;
                    }
                }
                unsafe {
                    let mut pgu = sc.t_gu.ptr;
                    let mut pout = sc.t_act.ptr;
                    let mut c_m = m_tokens as i32;
                    let mut c_i = it as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut pgu as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut c_m as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    launch(
                        api,
                        self.kernels.swiglu_packed,
                        (swiglu_n.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut args,
                    )?;
                }

                ly.down_w.gemm(
                    api, &self.kernels, self.stream, self.cublas,
                    sc.t_act.ptr, sc.t_xn.ptr, m_tokens, dt, it,
                    self.fp16_accum, sc.w_deq.ptr, sc.w8_ws.ptr, sc.w8_ws.bytes,
                )?;
                if let Some(d) = t_lora.and_then(|tl| tl.down_proj.as_ref()) {
                    d.apply_strided(api, self.cublas, sc.t_act.ptr, sc.t_xn.ptr, sc.d_lora_tmp.ptr, m_tokens, 0, dt)?;
                }
                unsafe {
                    let mut px = sc.t_h.ptr;
                    let mut pd = sc.t_xn.ptr;
                    let mut pb: CUdeviceptr = 0;
                    let mut c_m = m_tokens as i32;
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
            Ok(())
        }

        /// Enqueue 2-Layer FP32 Bidirectional Pre-Norm Decision Head (ReLU) over `sc.h_f32`.
        #[allow(clippy::too_many_arguments)]
        fn enqueue_decision_head(
            &self,
            api: &CudaDriverApi,
            inner: &CudaVisionInner,
            sc: &VisionScratch,
            total_m: usize,
            bsz: usize,
            max_seq_l: usize,
            d_row_offsets: CUdeviceptr,
            d_lens: CUdeviceptr,
        ) -> Result<()> {
            let dt = self.cfg.text.hidden_size;
            let hq = self.cfg.text.num_attention_heads;
            let total_t_elems = (total_m * dt) as u32;
            let total_qkv_elems = (total_m * 3 * dt) as u32;
            let sdpa_grid_t = (max_seq_l.div_ceil(4) as u32, hq as u32, bsz as u32);
            let head_eps: f32 = 1e-5;

            for hl in &inner.head_layers {
                let ffn_d = hl.head_ffn;
                let total_ffn_elems = (total_m * ffn_d) as u32;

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

                gemm_row_major_f32(
                    api, self.cublas, sc.h_xn_f32.ptr, hl.in_proj_w.ptr, sc.h_qkv_f32.ptr,
                    total_m, 3 * dt, dt,
                )?;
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
                    let mut poff = d_row_offsets;
                    let mut plens = d_lens;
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

                gemm_row_major_f32(
                    api, self.cublas, sc.h_o_f32.ptr, hl.out_proj_w.ptr, sc.h_xn_f32.ptr,
                    total_m, dt, dt,
                )?;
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

                gemm_row_major_f32(
                    api, self.cublas, sc.h_xn_f32.ptr, hl.linear1_w.ptr, sc.h_ffn_f32.ptr,
                    total_m, ffn_d, dt,
                )?;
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

                gemm_row_major_f32(
                    api, self.cublas, sc.h_ffn_f32.ptr, hl.linear2_w.ptr, sc.h_xn_f32.ptr,
                    total_m, dt, ffn_d,
                )?;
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
            Ok(())
        }

        /// Enqueue full standard Text + Decision Head (used for B==1 graph capture, LoRA eager, and fallback).
        #[allow(clippy::too_many_arguments)]
        fn enqueue_text_and_head_standard(
            &self,
            api: &CudaDriverApi,
            inner: &CudaVisionInner,
            sc: &VisionScratch,
            total_m: usize,
            bsz: usize,
            max_seq_l: usize,
            has_img: bool,
            sdpa_mode: i32,
            lora: Option<&GpuVisionLora>,
        ) -> Result<()> {
            let dt = self.cfg.text.hidden_size;
            let t_eps = self.cfg.text.rms_norm_eps as f32;
            let total_t_elems = (total_m * dt) as u32;

            self.enqueue_emb_splice(api, inner, sc, total_m, has_img)?;
            self.enqueue_smollm2_layers(
                api, inner, sc, total_m, bsz, max_seq_l, sdpa_mode, false, 0, lora,
            )?;

            // Final SmolLM2 RMSNorm -> promote FP16 -> FP32 + type_emb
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

            self.enqueue_decision_head(
                api, inner, sc, total_m, bsz, max_seq_l, sc.t_row_offsets.ptr, sc.t_lens.ptr,
            )
        }

        fn capture_graph<F>(&self, api: &CudaDriverApi, f: F) -> Result<CapturedGraph>
        where
            F: FnOnce() -> Result<()>,
        {
            unsafe {
                let rc_sync = (api.cu_stream_synchronize)(self.stream);
                if rc_sync != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuStreamSynchronize before capture failed: {}",
                        api.error_string(rc_sync)
                    )));
                }
                let rc_beg =
                    (api.cu_stream_begin_capture)(self.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
                if rc_beg != CUDA_SUCCESS {
                    return Err(LayaError::Backend(format!(
                        "cuStreamBeginCapture failed: {}",
                        api.error_string(rc_beg)
                    )));
                }
            }

            let cap_res = f();
            let mut graph: CUgraph = std::ptr::null_mut();
            let rc_end = unsafe { (api.cu_stream_end_capture)(self.stream, &mut graph) };
            cap_res?;
            if rc_end != CUDA_SUCCESS || graph.is_null() {
                return Err(LayaError::Backend(format!(
                    "cuStreamEndCapture failed: {}",
                    api.error_string(rc_end)
                )));
            }
            let exec = unsafe {
                let res = api.instantiate_graph(graph);
                let _ = (api.cu_graph_destroy)(graph);
                res.map_err(LayaError::Backend)?
            };
            Ok(CapturedGraph {
                ctx: self.ctx,
                exec,
            })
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
            if self.use_w8 { "w8a16" } else { "fp16" }
        }

        fn memory_mb(&self) -> f64 {
            (self.mem_bytes as f64) / (1024.0 * 1024.0)
        }

        fn prefers_raw_images(&self) -> bool {
            true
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

            let np = self.cfg.num_patches();
            let img_size = self.cfg.vision.image_size;
            let patch_size = self.cfg.vision.patch_size;
            let patch_in = 3 * patch_size * patch_size;
            let img_seq_len = self.cfg.image_seq_len;
            let dt = self.cfg.text.hidden_size;
            let kv_d = self.cfg.text.num_key_value_heads * self.cfg.text.head_dim;
            let t_eps = self.cfg.text.rms_norm_eps as f32;
            let vocab = self.cfg.text.vocab_size;

            // 0. Resolve optional Vision LoRA on GPU (calibration-only adapters stay on base CUDA Graph path!)
            let gpu_lora: Option<Arc<GpuVisionLora>> =
                if let Some(ad) = batch.adapter.as_ref().filter(|a| !a.is_calibration_only()) {
                    let key = (ad.name.clone(), ad.version);
                    if let Some(cached) = sc.loras.get(&key) {
                        Some(Arc::clone(cached))
                    } else {
                        if sc.loras.len() >= MAX_CACHED_VISION_LORAS
                            && let Some(old_k) = sc.lora_lru.pop_front()
                        {
                            sc.loras.remove(&old_k);
                        }
                        let uploaded = Arc::new(GpuVisionLora::upload(api, self.ctx, &self.cfg, ad)?);
                        sc.loras.insert(key.clone(), Arc::clone(&uploaded));
                        sc.lora_lru.push_back(key);
                        Some(uploaded)
                    }
                } else {
                    None
                };
            let vis_lora_ref = gpu_lora
                .as_deref()
                .filter(|l| l.has_vision_tower_deltas);
            let img_cache_tag = gpu_lora.as_deref().map_or(0u64, |l| l.cache_tag);

            // 1. Resolve shared image features via GPU LRU Cache + GPU Lanczos-3 + Vision CUDA Graph
            let n_img = batch.n_images;
            if n_img > 0 {
                let feat_bytes_per_img = img_seq_len * dt * 2;
                let has_hashes = batch.image_hashes.len() == n_img;

                // Identify which images missed the GPU feature cache
                let mut miss_indices: Vec<usize> = Vec::new();
                for im in 0..n_img {
                    let hit = has_hashes
                        && sc.img_cache.contains_key(&(batch.image_hashes[im], img_cache_tag));
                    if !hit {
                        miss_indices.push(im);
                    }
                }

                if !miss_indices.is_empty() {
                    let n_miss = miss_indices.len();
                    sc.ensure_vision_cap(api, &self.cfg, n_miss)?;
                    if let Some(vl) = vis_lora_ref {
                        sc.d_lora_tmp
                            .ensure_cap(api, (n_miss * np).max(1) * vl.max_rank_pad * 2)?;
                    }

                    let use_raw = batch.raw_images.len() == n_img;
                    if use_raw {
                        // GPU-side sparse-banded Lanczos-3 + direct Conv2D patch unfold!
                        for (miss_pos, &orig_im) in miss_indices.iter().enumerate() {
                            let img = &batch.raw_images[orig_im];
                            let h = img.height;
                            let w = img.width;
                            let rgb_bytes = img.data.len();
                            sc.v_rgb_u8.ensure_cap(api, rgb_bytes)?;
                            sc.v_tmp_f32.ensure_cap(api, img_size * w * 3 * 4)?;

                            if !sc.lanczos_cache.contains_key(&(h, w)) {
                                if sc.lanczos_cache.len() >= MAX_CACHED_LANCZOS_SHAPES
                                    && let Some(old_k) = sc.lanczos_lru.pop_front()
                                {
                                    sc.lanczos_cache.remove(&old_k);
                                }
                                let (tbl_v, tbl_h) = build_lanczos_tables_for_image(h, w, img_size);
                                let pair = GpuLanczosPair {
                                    v: GpuLanczosAxis::upload(api, self.ctx, &tbl_v)?,
                                    h: GpuLanczosAxis::upload(api, self.ctx, &tbl_h)?,
                                };
                                sc.lanczos_cache.insert((h, w), pair);
                                sc.lanczos_lru.push_back((h, w));
                            }
                            let lpair = sc.lanczos_cache.get(&(h, w)).unwrap();
                            let patch_dst =
                                sc.v_patches.ptr + ((miss_pos * np * patch_in * 2) as u64);

                            unsafe {
                                let rc = (api.cu_memcpy_htod_async)(
                                    sc.v_rgb_u8.ptr,
                                    img.data.as_ptr() as *const c_void,
                                    rgb_bytes,
                                    self.stream,
                                );
                                if rc != CUDA_SUCCESS {
                                    return Err(LayaError::Backend(format!(
                                        "cuMemcpyHtoDAsync(rgb) failed: {}",
                                        api.error_string(rc)
                                    )));
                                }

                                let mut psrc = sc.v_rgb_u8.ptr;
                                let mut ptmp = sc.v_tmp_f32.ptr;
                                let mut pv_lo = lpair.v.row_lo.ptr;
                                let mut pv_len = lpair.v.row_len.ptr;
                                let mut pv_off = lpair.v.row_off.ptr;
                                let mut pv_w = lpair.v.weights.ptr;
                                let mut c_s = img_size as i32;
                                let mut c_w = w as i32;
                                let mut v_args: [*mut c_void; 8] = [
                                    &mut psrc as *mut _ as *mut c_void,
                                    &mut ptmp as *mut _ as *mut c_void,
                                    &mut pv_lo as *mut _ as *mut c_void,
                                    &mut pv_len as *mut _ as *mut c_void,
                                    &mut pv_off as *mut _ as *mut c_void,
                                    &mut pv_w as *mut _ as *mut c_void,
                                    &mut c_s as *mut _ as *mut c_void,
                                    &mut c_w as *mut _ as *mut c_void,
                                ];
                                let total_v = (img_size * w) as u32;
                                launch(
                                    api,
                                    self.kernels.lanczos_v,
                                    (total_v.div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    self.stream,
                                    &mut v_args,
                                )?;

                                let mut pdst = patch_dst;
                                let mut ph_lo = lpair.h.row_lo.ptr;
                                let mut ph_len = lpair.h.row_len.ptr;
                                let mut ph_off = lpair.h.row_off.ptr;
                                let mut ph_w = lpair.h.weights.ptr;
                                let mut c_p = patch_size as i32;
                                let mut h_args: [*mut c_void; 9] = [
                                    &mut ptmp as *mut _ as *mut c_void,
                                    &mut pdst as *mut _ as *mut c_void,
                                    &mut ph_lo as *mut _ as *mut c_void,
                                    &mut ph_len as *mut _ as *mut c_void,
                                    &mut ph_off as *mut _ as *mut c_void,
                                    &mut ph_w as *mut _ as *mut c_void,
                                    &mut c_s as *mut _ as *mut c_void,
                                    &mut c_w as *mut _ as *mut c_void,
                                    &mut c_p as *mut _ as *mut c_void,
                                ];
                                let total_h = (img_size * img_size) as u32;
                                launch(
                                    api,
                                    self.kernels.lanczos_h_unfold,
                                    (total_h.div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    self.stream,
                                    &mut h_args,
                                )?;
                            }
                        }
                    } else {
                        // Fallback if caller supplied precomputed f32 patches directly
                        let floats_per_img = np * patch_in;
                        if batch.image_patches.len() < n_img * floats_per_img {
                            return Err(LayaError::Backend(
                                "VisionForwardBatch missing both raw_images and image_patches".into(),
                            ));
                        }
                        sc.patches_f16_host.clear();
                        sc.patches_f16_host.reserve(n_miss * floats_per_img);
                        for &orig_im in &miss_indices {
                            let sl = &batch.image_patches
                                [orig_im * floats_per_img..(orig_im + 1) * floats_per_img];
                            for &v in sl {
                                sc.patches_f16_host.push(f16::from_f32(v).to_bits());
                            }
                        }
                        unsafe {
                            let rc = (api.cu_memcpy_htod_async)(
                                sc.v_patches.ptr,
                                sc.patches_f16_host.as_ptr() as *const c_void,
                                sc.patches_f16_host.len() * 2,
                                self.stream,
                            );
                            if rc != CUDA_SUCCESS {
                                return Err(LayaError::Backend(
                                    "cuMemcpyHtoDAsync(patches) failed".into(),
                                ));
                            }
                        }
                    }

                    let v_lens_host: Vec<i32> = vec![np as i32; n_miss];
                    unsafe {
                        let rc = (api.cu_memcpy_htod_async)(
                            sc.v_lens.ptr,
                            v_lens_host.as_ptr() as *const c_void,
                            n_miss * 4,
                            self.stream,
                        );
                        if rc != CUDA_SUCCESS {
                            return Err(LayaError::Backend("cuMemcpyHtoDAsync(v_lens) failed".into()));
                        }
                    }

                    // Run Vision Tower + Connector via Captured CUDA Graph (for base & SmolLM2-only LoRAs, n_miss <= 4)!
                    if vis_lora_ref.is_some() {
                        self.enqueue_vision_tower(api, inner, &sc, n_miss, vis_lora_ref)?;
                    } else if n_miss <= 4 {
                        if let Some(g) = sc.vision_graphs.get(&n_miss) {
                            unsafe {
                                let rc = (api.cu_graph_launch)(g.exec, self.stream);
                                if rc != CUDA_SUCCESS {
                                    return Err(LayaError::Backend(format!(
                                        "cuGraphLaunch(vision) failed: {}",
                                        api.error_string(rc)
                                    )));
                                }
                            }
                        } else {
                            // 1st call for n_miss: execute eagerly (warms cuBLAS + produces real output), then capture!
                            self.enqueue_vision_tower(api, inner, &sc, n_miss, None)?;
                            let cg = self.capture_graph(api, || {
                                self.enqueue_vision_tower(api, inner, &sc, n_miss, None)
                            })?;
                            sc.vision_graphs.insert(n_miss, cg);
                        }
                    } else {
                        self.enqueue_vision_tower(api, inner, &sc, n_miss, None)?;
                    }

                    // Store newly encoded image features into GPU LRU cache
                    if has_hashes {
                        for (miss_pos, &orig_im) in miss_indices.iter().enumerate() {
                            let ckey = (batch.image_hashes[orig_im], img_cache_tag);
                            if sc.img_cache.contains_key(&ckey) {
                                continue;
                            }
                            if sc.img_cache.len() >= MAX_CACHED_IMAGES
                                && let Some(old_h) = sc.img_cache_lru.pop_front()
                            {
                                sc.img_cache.remove(&old_h);
                            }
                            let dst_buf = VisBuf::alloc(api, self.ctx, feat_bytes_per_img)?;
                            let src_ptr =
                                sc.v_img_feats.ptr + ((miss_pos * feat_bytes_per_img) as u64);
                            unsafe {
                                let rc = (api.cu_memcpy_dtod_async)(
                                    dst_buf.ptr,
                                    src_ptr,
                                    feat_bytes_per_img,
                                    self.stream,
                                );
                                if rc != CUDA_SUCCESS {
                                    return Err(LayaError::Backend(format!(
                                        "cuMemcpyDtoDAsync(img_cache) failed: {}",
                                        api.error_string(rc)
                                    )));
                                }
                            }
                            sc.img_cache.insert(ckey, dst_buf);
                            sc.img_cache_lru.push_back(ckey);
                        }
                    }
                }

                // Assemble contiguous image features into `sc.t_img_feats_slot` (~0.2 us per image!)
                if sc.t_img_feats_slot.ensure_cap(api, n_img * feat_bytes_per_img)? {
                    sc.b1_graphs.clear();
                    sc.b1_graph_lru.clear();
                }
                if has_hashes {
                    for im in 0..n_img {
                        let ckey = (batch.image_hashes[im], img_cache_tag);
                        let src_ptr = sc.img_cache.get(&ckey).unwrap().ptr;
                        let dst_ptr =
                            sc.t_img_feats_slot.ptr + ((im * feat_bytes_per_img) as u64);
                        unsafe {
                            let rc = (api.cu_memcpy_dtod_async)(
                                dst_ptr,
                                src_ptr,
                                feat_bytes_per_img,
                                self.stream,
                            );
                            if rc != CUDA_SUCCESS {
                                return Err(LayaError::Backend(
                                    "cuMemcpyDtoDAsync(slot) failed".into(),
                                ));
                            }
                        }
                    }
                } else {
                    unsafe {
                        let rc = (api.cu_memcpy_dtod_async)(
                            sc.t_img_feats_slot.ptr,
                            sc.v_img_feats.ptr,
                            n_img * feat_bytes_per_img,
                            self.stream,
                        );
                        if rc != CUDA_SUCCESS {
                            return Err(LayaError::Backend(
                                "cuMemcpyDtoDAsync(slot-all) failed".into(),
                            ));
                        }
                    }
                }
            }

            // 2. Analyze batch lengths + common prefix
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

            let img_tok_id = self.cfg.image_token_id;
            let max_img_slots = n_img * img_seq_len;
            let sdpa_mode: i32 = if self.cfg.option_attention == "block" { 2 } else { 1 };
            let has_img = n_img > 0;

            // Compute exact shared prefix length for multi-question (`B > 1`) Prefix KV-Cache Sharing!
            let common_prefix = if bsz > 1 {
                let mut cap = batch.lens.iter().copied().min().unwrap_or(0).saturating_sub(1);
                for &(s0, _) in &batch.option_spans {
                    cap = cap.min(s0);
                }
                let mut p = 0usize;
                while p < cap {
                    let t0 = batch.input_ids[p];
                    let mut all_eq = true;
                    for b in 1..bsz {
                        if batch.input_ids[b * batch.max_len + p] != t0 {
                            all_eq = false;
                            break;
                        }
                    }
                    if !all_eq {
                        break;
                    }
                    p += 1;
                }
                p
            } else {
                0
            };

            if bsz == 1 {
                // =========================================================================
                // FAST PATH A: `B == 1` Bucketed Static CUDA Graph (base) or Eager LoRA
                // =========================================================================
                let l_actual = batch.lens[0];
                let l_bucket = if gpu_lora.is_some() {
                    l_actual
                } else {
                    bucket_b1_len(l_actual)
                };
                sc.ensure_text_cap(
                    api,
                    &self.cfg,
                    inner.max_head_ffn,
                    l_bucket,
                    1,
                    max_img_slots,
                )?;
                if let Some(gl) = gpu_lora.as_deref() {
                    sc.d_lora_tmp
                        .ensure_cap(api, l_bucket.max(1) * gl.max_rank_pad * 2)?;
                }

                let mut tok_or_img = vec![0i32; l_bucket];
                let mut pos_ids = vec![0i32; l_bucket];
                let qt = (batch.qtypes[0] as i32).clamp(0, 2);
                let tok_qtype = vec![qt; l_bucket];
                let mut img_slot = 0usize;
                for t in 0..l_actual {
                    let tid = batch.input_ids[t];
                    if tid == img_tok_id && img_slot < max_img_slots {
                        tok_or_img[t] = -((img_slot as i32) + 1);
                        img_slot += 1;
                    } else {
                        tok_or_img[t] = (tid as usize).min(vocab - 1) as i32;
                    }
                    pos_ids[t] = t as i32;
                }
                let row_off_i32 = [0i32];
                let lens_i32 = [l_actual as i32];
                let (s0, s1) = batch.option_spans[0];
                let s0_i32 = [s0 as i32];
                let s1_i32 = [s1 as i32];

                unsafe {
                    let copies = [
                        (sc.t_tok_or_img.ptr, tok_or_img.as_ptr() as *const c_void, l_bucket * 4),
                        (sc.t_pos_ids.ptr, pos_ids.as_ptr() as *const c_void, l_bucket * 4),
                        (sc.t_tok_qtype.ptr, tok_qtype.as_ptr() as *const c_void, l_bucket * 4),
                        (sc.t_row_offsets.ptr, row_off_i32.as_ptr() as *const c_void, 4),
                        (sc.t_lens.ptr, lens_i32.as_ptr() as *const c_void, 4),
                        (sc.t_span_s0.ptr, s0_i32.as_ptr() as *const c_void, 4),
                        (sc.t_span_s1.ptr, s1_i32.as_ptr() as *const c_void, 4),
                    ];
                    for (dst, src, nbytes) in copies {
                        let rc = (api.cu_memcpy_htod_async)(dst, src, nbytes, self.stream);
                        if rc != CUDA_SUCCESS {
                            return Err(LayaError::Backend(format!(
                                "cuMemcpyHtoDAsync(b1) failed: {}",
                                api.error_string(rc)
                            )));
                        }
                    }
                }

                if gpu_lora.is_some() {
                    self.enqueue_text_and_head_standard(
                        api,
                        inner,
                        &sc,
                        l_actual,
                        1,
                        l_actual,
                        has_img,
                        sdpa_mode,
                        gpu_lora.as_deref(),
                    )?;
                } else {
                    let gkey = (l_bucket, has_img);
                    if let Some(g) = sc.b1_graphs.get(&gkey) {
                        unsafe {
                            let rc = (api.cu_graph_launch)(g.exec, self.stream);
                            if rc != CUDA_SUCCESS {
                                return Err(LayaError::Backend(format!(
                                    "cuGraphLaunch(b1) failed: {}",
                                    api.error_string(rc)
                                )));
                            }
                        }
                    } else {
                        // 1st call for this l_bucket: run eagerly (produces real output), then capture!
                        self.enqueue_text_and_head_standard(
                            api, inner, &sc, l_bucket, 1, l_bucket, has_img, sdpa_mode, None,
                        )?;
                        if sc.b1_graphs.len() >= MAX_CACHED_B1_GRAPHS
                            && let Some(old_k) = sc.b1_graph_lru.pop_front()
                        {
                            sc.b1_graphs.remove(&old_k);
                        }
                        let cg = self.capture_graph(api, || {
                            self.enqueue_text_and_head_standard(
                                api, inner, &sc, l_bucket, 1, l_bucket, has_img, sdpa_mode, None,
                            )
                        })?;
                        sc.b1_graphs.insert(gkey, cg);
                        sc.b1_graph_lru.push_back(gkey);
                    }
                }
            } else if common_prefix >= 32 {
                // =========================================================================
                // FAST PATH B: Multi-Question (`B > 1`) Exact Shared Prefix KV-Cache!
                // =========================================================================
                let p_len = common_prefix;
                let mut suf_offsets_usize = Vec::with_capacity(bsz + 1);
                suf_offsets_usize.push(0usize);
                let mut max_suf_l = 0usize;
                for &l in &batch.lens {
                    let sl = l - p_len;
                    suf_offsets_usize.push(suf_offsets_usize.last().unwrap() + sl);
                    if sl > max_suf_l {
                        max_suf_l = sl;
                    }
                }
                let total_suf = *suf_offsets_usize.last().unwrap();
                let m_cap = total_m.max(p_len);

                sc.ensure_text_cap(
                    api,
                    &self.cfg,
                    inner.max_head_ffn,
                    m_cap,
                    bsz,
                    max_img_slots,
                )?;
                if let Some(gl) = gpu_lora.as_deref() {
                    sc.d_lora_tmp
                        .ensure_cap(api, total_suf.max(p_len).max(1) * gl.max_rank_pad * 2)?;
                }
                sc.p_h_norm.ensure_cap(api, p_len * dt * 2)?;
                for ly_i in 0..inner.text_layers.len() {
                    sc.p_k_cache[ly_i].ensure_cap(api, p_len * kv_d * 2)?;
                    sc.p_v_cache[ly_i].ensure_cap(api, p_len * kv_d * 2)?;
                }
                sc.p_full_row_offsets.ensure_cap(api, bsz * 4)?;
                sc.p_full_lens.ensure_cap(api, bsz * 4)?;
                sc.p_row_qtypes.ensure_cap(api, bsz * 4)?;

                // Pass B.1: Shared prefix `[0..p_len]` ONCE (`B = 1`, causal `mode = 1`), saving KV cache
                let mut pre_tok_or_img = Vec::with_capacity(p_len);
                let mut pre_pos = Vec::with_capacity(p_len);
                let mut img_slot_pre = 0usize;
                for t in 0..p_len {
                    let tid = batch.input_ids[t];
                    if tid == img_tok_id && img_slot_pre < max_img_slots {
                        pre_tok_or_img.push(-((img_slot_pre as i32) + 1));
                        img_slot_pre += 1;
                    } else {
                        pre_tok_or_img.push((tid as usize).min(vocab - 1) as i32);
                    }
                    pre_pos.push(t as i32);
                }
                let zero_i32 = [0i32];
                let plen_i32 = [p_len as i32];
                unsafe {
                    for (dst, src, nb) in [
                        (sc.t_tok_or_img.ptr, pre_tok_or_img.as_ptr() as *const c_void, p_len * 4),
                        (sc.t_pos_ids.ptr, pre_pos.as_ptr() as *const c_void, p_len * 4),
                        (sc.t_row_offsets.ptr, zero_i32.as_ptr() as *const c_void, 4),
                        (sc.t_lens.ptr, plen_i32.as_ptr() as *const c_void, 4),
                        (sc.t_span_s0.ptr, zero_i32.as_ptr() as *const c_void, 4),
                        (sc.t_span_s1.ptr, zero_i32.as_ptr() as *const c_void, 4),
                    ] {
                        let rc = (api.cu_memcpy_htod_async)(dst, src, nb, self.stream);
                        if rc != CUDA_SUCCESS {
                            return Err(LayaError::Backend("cuMemcpyHtoDAsync(pre) failed".into()));
                        }
                    }
                }
                self.enqueue_emb_splice(api, inner, &sc, p_len, has_img)?;
                self.enqueue_smollm2_layers(
                    api,
                    inner,
                    &sc,
                    p_len,
                    1,
                    p_len,
                    1,
                    true,
                    0,
                    gpu_lora.as_deref(),
                )?;

                // Final RMSNorm on prefix -> `sc.p_h_norm`
                unsafe {
                    let mut px = sc.t_h.ptr;
                    let mut pw = inner.text_final_norm_w.ptr;
                    let mut pout = sc.p_h_norm.ptr;
                    let mut c_m = p_len as i32;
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
                        (p_len as u32, 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut n_args,
                    )?;
                }

                // Pass B.2: `B` short suffixes `[p_len..L_b]` attending to shared KV cache!
                let mut suf_tok_or_img = Vec::with_capacity(total_suf);
                let mut suf_pos = Vec::with_capacity(total_suf);
                let mut suf_off_i32 = Vec::with_capacity(bsz);
                let mut suf_lens_i32 = Vec::with_capacity(bsz);
                let mut suf_s0_i32 = Vec::with_capacity(bsz);
                let mut suf_s1_i32 = Vec::with_capacity(bsz);
                let mut full_off_i32 = Vec::with_capacity(bsz);
                let mut full_lens_i32 = Vec::with_capacity(bsz);
                let mut row_qtypes_i32 = Vec::with_capacity(bsz);

                for b in 0..bsz {
                    let l_b = batch.lens[b];
                    let sl = l_b - p_len;
                    suf_off_i32.push(suf_offsets_usize[b] as i32);
                    suf_lens_i32.push(sl as i32);
                    let (s0, s1) = batch.option_spans[b];
                    suf_s0_i32.push(s0.saturating_sub(p_len) as i32);
                    suf_s1_i32.push(s1.saturating_sub(p_len) as i32);
                    full_off_i32.push(row_offsets_usize[b] as i32);
                    full_lens_i32.push(l_b as i32);
                    row_qtypes_i32.push((batch.qtypes[b] as i32).clamp(0, 2));

                    let mut img_slot = img_slot_pre;
                    for t in p_len..l_b {
                        let tid = batch.input_ids[b * batch.max_len + t];
                        if tid == img_tok_id && img_slot < max_img_slots {
                            suf_tok_or_img.push(-((img_slot as i32) + 1));
                            img_slot += 1;
                        } else {
                            suf_tok_or_img.push((tid as usize).min(vocab - 1) as i32);
                        }
                        suf_pos.push(t as i32);
                    }
                }

                unsafe {
                    for (dst, src, nb) in [
                        (sc.t_tok_or_img.ptr, suf_tok_or_img.as_ptr() as *const c_void, total_suf * 4),
                        (sc.t_pos_ids.ptr, suf_pos.as_ptr() as *const c_void, total_suf * 4),
                        (sc.t_row_offsets.ptr, suf_off_i32.as_ptr() as *const c_void, bsz * 4),
                        (sc.t_lens.ptr, suf_lens_i32.as_ptr() as *const c_void, bsz * 4),
                        (sc.t_span_s0.ptr, suf_s0_i32.as_ptr() as *const c_void, bsz * 4),
                        (sc.t_span_s1.ptr, suf_s1_i32.as_ptr() as *const c_void, bsz * 4),
                        (sc.p_full_row_offsets.ptr, full_off_i32.as_ptr() as *const c_void, bsz * 4),
                        (sc.p_full_lens.ptr, full_lens_i32.as_ptr() as *const c_void, bsz * 4),
                        (sc.p_row_qtypes.ptr, row_qtypes_i32.as_ptr() as *const c_void, bsz * 4),
                    ] {
                        let rc = (api.cu_memcpy_htod_async)(dst, src, nb, self.stream);
                        if rc != CUDA_SUCCESS {
                            return Err(LayaError::Backend("cuMemcpyHtoDAsync(suf) failed".into()));
                        }
                    }
                }

                self.enqueue_emb_splice(api, inner, &sc, total_suf, has_img)?;
                self.enqueue_smollm2_layers(
                    api,
                    inner,
                    &sc,
                    total_suf,
                    bsz,
                    max_suf_l,
                    sdpa_mode,
                    false,
                    p_len,
                    gpu_lora.as_deref(),
                )?;

                // Final RMSNorm on suffixes -> merge prefix + suffix + type_emb straight into `sc.h_f32`
                unsafe {
                    let mut px = sc.t_h.ptr;
                    let mut pw = inner.text_final_norm_w.ptr;
                    let mut pout = sc.t_xn.ptr;
                    let mut c_m = total_suf as i32;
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
                        (total_suf as u32, 1, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut n_args,
                    )?;

                    let mut p_pre = sc.p_h_norm.ptr;
                    let mut p_suf = sc.t_xn.ptr;
                    let mut p_te = inner.type_emb.ptr;
                    let mut p_foff = sc.p_full_row_offsets.ptr;
                    let mut p_soff = sc.t_row_offsets.ptr;
                    let mut p_flen = sc.p_full_lens.ptr;
                    let mut p_rqt = sc.p_row_qtypes.ptr;
                    let mut p_out32 = sc.h_f32.ptr;
                    let mut c_p = p_len as i32;
                    let mut c_b = bsz as i32;
                    let mut c_d2 = dt as i32;
                    let mut m_args: [*mut c_void; 11] = [
                        &mut p_pre as *mut _ as *mut c_void,
                        &mut p_suf as *mut _ as *mut c_void,
                        &mut p_te as *mut _ as *mut c_void,
                        &mut p_foff as *mut _ as *mut c_void,
                        &mut p_soff as *mut _ as *mut c_void,
                        &mut p_flen as *mut _ as *mut c_void,
                        &mut p_rqt as *mut _ as *mut c_void,
                        &mut p_out32 as *mut _ as *mut c_void,
                        &mut c_p as *mut _ as *mut c_void,
                        &mut c_b as *mut _ as *mut c_void,
                        &mut c_d2 as *mut _ as *mut c_void,
                    ];
                    let max_row_elems = (max_seq_l * dt) as u32;
                    launch(
                        api,
                        self.kernels.merge_prefix_suf_f32,
                        (max_row_elems.div_ceil(256), bsz as u32, 1),
                        (256, 1, 1),
                        self.stream,
                        &mut m_args,
                    )?;
                }

                // 2-Layer FP32 Decision Head over full sequences
                self.enqueue_decision_head(
                    api,
                    inner,
                    &sc,
                    total_m,
                    bsz,
                    max_seq_l,
                    sc.p_full_row_offsets.ptr,
                    sc.p_full_lens.ptr,
                )?;
            } else {
                // =========================================================================
                // FALLBACK PATH C: `B > 1` without a long shared prefix
                // =========================================================================
                sc.ensure_text_cap(
                    api,
                    &self.cfg,
                    inner.max_head_ffn,
                    total_m,
                    bsz,
                    max_img_slots,
                )?;
                if let Some(gl) = gpu_lora.as_deref() {
                    sc.d_lora_tmp
                        .ensure_cap(api, total_m.max(1) * gl.max_rank_pad * 2)?;
                }

                let mut tok_or_img = Vec::with_capacity(total_m);
                let mut pos_ids = Vec::with_capacity(total_m);
                let mut tok_qtype = Vec::with_capacity(total_m);
                let mut row_offsets_i32 = Vec::with_capacity(bsz);
                let mut lens_i32 = Vec::with_capacity(bsz);
                let mut span_s0_i32 = Vec::with_capacity(bsz);
                let mut span_s1_i32 = Vec::with_capacity(bsz);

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

                unsafe {
                    for (dst, src, nb) in [
                        (sc.t_tok_or_img.ptr, tok_or_img.as_ptr() as *const c_void, total_m * 4),
                        (sc.t_pos_ids.ptr, pos_ids.as_ptr() as *const c_void, total_m * 4),
                        (sc.t_tok_qtype.ptr, tok_qtype.as_ptr() as *const c_void, total_m * 4),
                        (sc.t_row_offsets.ptr, row_offsets_i32.as_ptr() as *const c_void, bsz * 4),
                        (sc.t_lens.ptr, lens_i32.as_ptr() as *const c_void, bsz * 4),
                        (sc.t_span_s0.ptr, span_s0_i32.as_ptr() as *const c_void, bsz * 4),
                        (sc.t_span_s1.ptr, span_s1_i32.as_ptr() as *const c_void, bsz * 4),
                    ] {
                        let rc = (api.cu_memcpy_htod_async)(dst, src, nb, self.stream);
                        if rc != CUDA_SUCCESS {
                            return Err(LayaError::Backend("cuMemcpyHtoDAsync(std) failed".into()));
                        }
                    }
                }

                self.enqueue_text_and_head_standard(
                    api,
                    inner,
                    &sc,
                    total_m,
                    bsz,
                    max_seq_l,
                    has_img,
                    sdpa_mode,
                    gpu_lora.as_deref(),
                )?;
            }

            // 3. D2H final Decision Head activations (`total_m` real tokens) & exact FP32 Scorer + ActHead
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
                let a0 =
                    dot_f32_scalar(&act_hid, &inner.act_w2[0..inner.act_hidden]) + inner.act_b2[0];
                let a1 = dot_f32_scalar(
                    &act_hid,
                    &inner.act_w2[inner.act_hidden..2 * inner.act_hidden],
                ) + inner.act_b2[1];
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
    use laya_core::QuantFormat;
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

        pub fn from_weights_with_options(
            _w: VisionWeights,
            _device_index: usize,
            _quant: QuantFormat,
            _fp16_accum: bool,
        ) -> Result<Self> {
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
