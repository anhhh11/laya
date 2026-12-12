//! Native Rust Multi-ISA CPU Vision Backend (`SigLIP-B/16` + 4× Pixel-Shuffle + `SmolLM2` GQA
//! with `option_block_mask` + Bidirectional Decision Head).
//!
//! Supports both `Q8_0` (fast portable SIMD across AVX-VNNI / AVX2 / SSE4.2 / ARM64 `sdot` / NEON)
//! and `FP32` (bit-exact reference for cross-backend golden parity verification).

use crate::ops::CpuWeight;
use crate::pool::CpuThreadPool;
use crate::simd::{Q8ActBuffer, axpy_f32, dot_f32, layernorm_row_f32};
use laya_core::vision::{
    VisionAdapter, VisionBackend, VisionCheckpointConfig, VisionForwardBatch, VisionForwardOutput,
    VisionWeights,
};
use laya_core::{
    QuantFormat, Result, SimdTier, detect_simd_tier, gelu_erf_f32, quantize_q4_0, quantize_q8_0,
};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

const MAX_CPU_IMG_CACHE: usize = 16;

enum CpuEmbedTable {
    Fp32 {
        data: Vec<f32>,
        cols: usize,
    },
    RowQ8 {
        data: Vec<i8>,
        scales: Vec<f32>,
        cols: usize,
    },
}

impl CpuEmbedTable {
    fn build(data: Vec<f32>, vocab: usize, cols: usize, use_row_q8: bool) -> Self {
        if !use_row_q8 {
            return Self::Fp32 { data, cols };
        }
        let mut q = vec![0i8; vocab * cols];
        let mut scales = vec![0.0f32; vocab];
        for r in 0..vocab {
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
        Self::RowQ8 {
            data: q,
            scales,
            cols,
        }
    }

    fn memory_bytes(&self) -> u64 {
        match self {
            Self::Fp32 { data, .. } => (data.len() * 4) as u64,
            Self::RowQ8 { data, scales, .. } => (data.len() + scales.len() * 4) as u64,
        }
    }

    #[inline]
    fn gather_row(&self, idx: usize, dst: &mut [f32]) {
        match self {
            Self::Fp32 { data, cols } => {
                dst.copy_from_slice(&data[idx * *cols..(idx + 1) * *cols]);
            }
            Self::RowQ8 { data, scales, cols } => {
                let sc = scales[idx];
                let src = &data[idx * *cols..(idx + 1) * *cols];
                for (d, &q) in dst.iter_mut().zip(src.iter()) {
                    *d = (q as f32) * sc;
                }
            }
        }
    }
}

fn adapter_cache_tag(adapter: Option<&VisionAdapter>) -> u64 {
    let Some(ad) = adapter.filter(|a| a.has_vision_tower_deltas()) else {
        return 0;
    };
    let mut h: u64 = 0xcbf29ce484222325;
    for b in ad.name.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= ad.version;
    h = h.wrapping_mul(0x100000001b3);
    h.max(1)
}

#[derive(Default)]
struct CpuImgCache {
    entries: HashMap<(u64, u64), Vec<f32>>,
    lru: VecDeque<(u64, u64)>,
}

struct CpuSiglipLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    q_w: CpuWeight,
    q_b: Vec<f32>,
    k_w: CpuWeight,
    k_b: Vec<f32>,
    v_w: CpuWeight,
    v_b: Vec<f32>,
    o_w: CpuWeight,
    o_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1_w: CpuWeight,
    fc1_b: Vec<f32>,
    fc2_w: CpuWeight,
    fc2_b: Vec<f32>,
}

struct CpuLlamaLayer {
    in_norm_w: Vec<f32>,
    q_w: CpuWeight,
    k_w: CpuWeight,
    v_w: CpuWeight,
    o_w: CpuWeight,
    post_norm_w: Vec<f32>,
    gate_w: CpuWeight,
    up_w: CpuWeight,
    down_w: CpuWeight,
}

struct CpuHeadLayer {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    in_proj_w: CpuWeight,
    in_proj_b: Vec<f32>,
    out_proj_w: CpuWeight,
    out_proj_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    linear1_w: CpuWeight,
    linear1_b: Vec<f32>,
    linear2_w: CpuWeight,
    linear2_b: Vec<f32>,
}

fn make_weight(data: Vec<f32>, rows: usize, cols: usize, quant: QuantFormat) -> CpuWeight {
    match quant {
        QuantFormat::Fp32 => CpuWeight::Fp32 { data, rows, cols },
        QuantFormat::Fp16 => CpuWeight::Fp16 {
            data: data.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect(),
            rows,
            cols,
        },
        QuantFormat::Q4_0 => CpuWeight::Q4_0(quantize_q4_0(&data, rows, cols)),
        _ => CpuWeight::Q8_0(quantize_q8_0(&data, rows, cols)),
    }
}

#[inline]
fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn rms_norm_rows(x: &[f32], w: &[f32], rows: usize, d: usize, eps: f32, out: &mut [f32]) {
    for r in 0..rows {
        let src = &x[r * d..(r + 1) * d];
        let dst = &mut out[r * d..(r + 1) * d];
        let mut ss = 0.0f64;
        for &v in src {
            let fv = v as f64;
            ss += fv * fv;
        }
        let inv = (1.0 / ((ss / (d as f64)) + (eps as f64)).sqrt()) as f32;
        for j in 0..d {
            dst[j] = src[j] * inv * w[j];
        }
    }
}

fn layernorm_rows(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    rows: usize,
    d: usize,
    eps: f32,
    out: &mut [f32],
    tier: SimdTier,
) {
    for r in 0..rows {
        layernorm_row_f32(
            &x[r * d..(r + 1) * d],
            w,
            Some(b),
            eps,
            &mut out[r * d..(r + 1) * d],
            tier,
        );
    }
}

fn build_rope_tables(max_pos: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for j in 0..half {
        inv_freq.push(theta.powf(-((2 * j) as f64) / (head_dim as f64)));
    }
    let mut cos = vec![0.0f32; max_pos * half];
    let mut sin = vec![0.0f32; max_pos * half];
    for pos in 0..max_pos {
        for j in 0..half {
            let ang = (pos as f64) * inv_freq[j];
            cos[pos * half + j] = ang.cos() as f32;
            sin[pos * half + j] = ang.sin() as f32;
        }
    }
    (cos, sin)
}

fn apply_rope_inplace(
    buf: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    let stride = num_heads * head_dim;
    for pos in 0..seq_len {
        let c = &cos[pos * half..(pos + 1) * half];
        let s = &sin[pos * half..(pos + 1) * half];
        for h in 0..num_heads {
            let base = pos * stride + h * head_dim;
            for j in 0..half {
                let x0 = buf[base + j];
                let x1 = buf[base + half + j];
                buf[base + j] = x0 * c[j] - x1 * s[j];
                buf[base + half + j] = x1 * c[j] + x0 * s[j];
            }
        }
    }
}

pub struct CpuVisionBackend {
    cfg: VisionCheckpointConfig,
    quant: QuantFormat,
    tier: SimdTier,
    pool: Arc<CpuThreadPool>,
    act_buf: Mutex<Q8ActBuffer>,
    img_cache: Mutex<CpuImgCache>,
    // Vision tower
    patch_emb_w: CpuWeight,
    patch_emb_b: Vec<f32>,
    pos_emb: Vec<f32>,
    vision_layers: Vec<CpuSiglipLayer>,
    vision_post_ln_w: Vec<f32>,
    vision_post_ln_b: Vec<f32>,
    // Connector
    connector_proj_w: CpuWeight,
    // Text tower
    embed_tokens: CpuEmbedTable,
    text_layers: Vec<CpuLlamaLayer>,
    text_final_norm_w: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    // Head (kept in FP32 for exact calibrated logits)
    type_emb: Vec<f32>,
    head_layers: Vec<CpuHeadLayer>,
    scorer_ln_w: Vec<f32>,
    scorer_ln_b: Vec<f32>,
    scorer_w1: Vec<f32>,
    scorer_b1: Vec<f32>,
    scorer_w2: Vec<f32>,
    scorer_b2: f32,
    act_w1: Vec<f32>,
    act_b1: Vec<f32>,
    act_w2: Vec<f32>,
    act_b2: Vec<f32>,
    act_hidden: usize,
    mem_bytes: u64,
}

impl CpuVisionBackend {
    pub fn from_weights(
        w: VisionWeights,
        quant: QuantFormat,
        threads: Option<usize>,
    ) -> Result<Self> {
        let eff_quant = match quant {
            QuantFormat::Auto => QuantFormat::Q8_0,
            other => other,
        };
        let tier = detect_simd_tier();
        let (pool_raw, _hw) = CpuThreadPool::new(threads)?;
        let pool = Arc::new(pool_raw);
        let cfg = w.cfg;
        let dv = cfg.vision.hidden_size;
        let iv = cfg.vision.intermediate_size;
        let dt = cfg.text.hidden_size;
        let it = cfg.text.intermediate_size;
        let kv_d = cfg.text.num_key_value_heads * cfg.text.head_dim;
        let patch_in = 3 * cfg.vision.patch_size * cfg.vision.patch_size;
        let conn_in = dv * cfg.scale_factor * cfg.scale_factor;

        let mut mem_bytes = 0u64;
        let patch_emb_w = make_weight(w.patch_emb_w, dv, patch_in, eff_quant);
        mem_bytes += patch_emb_w.memory_bytes() + ((w.patch_emb_b.len() + w.pos_emb.len()) * 4) as u64;

        let mut vision_layers = Vec::with_capacity(w.vision_layers.len());
        for l in w.vision_layers {
            let q_w = make_weight(l.q_w, dv, dv, eff_quant);
            let k_w = make_weight(l.k_w, dv, dv, eff_quant);
            let v_w = make_weight(l.v_w, dv, dv, eff_quant);
            let o_w = make_weight(l.o_w, dv, dv, eff_quant);
            let fc1_w = make_weight(l.fc1_w, iv, dv, eff_quant);
            let fc2_w = make_weight(l.fc2_w, dv, iv, eff_quant);
            mem_bytes += q_w.memory_bytes()
                + k_w.memory_bytes()
                + v_w.memory_bytes()
                + o_w.memory_bytes()
                + fc1_w.memory_bytes()
                + fc2_w.memory_bytes();
            vision_layers.push(CpuSiglipLayer {
                ln1_w: l.ln1_w,
                ln1_b: l.ln1_b,
                q_w,
                q_b: l.q_b,
                k_w,
                k_b: l.k_b,
                v_w,
                v_b: l.v_b,
                o_w,
                o_b: l.o_b,
                ln2_w: l.ln2_w,
                ln2_b: l.ln2_b,
                fc1_w,
                fc1_b: l.fc1_b,
                fc2_w,
                fc2_b: l.fc2_b,
            });
        }

        let connector_proj_w = make_weight(w.connector_proj_w, dt, conn_in, eff_quant);
        let use_row_q8_emb = matches!(eff_quant, QuantFormat::Q8_0 | QuantFormat::Q4_0 | QuantFormat::W8A16);
        let embed_tokens = CpuEmbedTable::build(w.embed_tokens, cfg.text.vocab_size, dt, use_row_q8_emb);
        mem_bytes += connector_proj_w.memory_bytes() + embed_tokens.memory_bytes();

        let mut text_layers = Vec::with_capacity(w.text_layers.len());
        for l in w.text_layers {
            let q_w = make_weight(l.q_w, dt, dt, eff_quant);
            let k_w = make_weight(l.k_w, kv_d, dt, eff_quant);
            let v_w = make_weight(l.v_w, kv_d, dt, eff_quant);
            let o_w = make_weight(l.o_w, dt, dt, eff_quant);
            let gate_w = make_weight(l.gate_w, it, dt, eff_quant);
            let up_w = make_weight(l.up_w, it, dt, eff_quant);
            let down_w = make_weight(l.down_w, dt, it, eff_quant);
            mem_bytes += q_w.memory_bytes()
                + k_w.memory_bytes()
                + v_w.memory_bytes()
                + o_w.memory_bytes()
                + gate_w.memory_bytes()
                + up_w.memory_bytes()
                + down_w.memory_bytes();
            text_layers.push(CpuLlamaLayer {
                in_norm_w: l.in_norm_w,
                q_w,
                k_w,
                v_w,
                o_w,
                post_norm_w: l.post_norm_w,
                gate_w,
                up_w,
                down_w,
            });
        }

        let mut head_layers = Vec::with_capacity(w.head_layers.len());
        for hl in w.head_layers {
            let in_proj_w = CpuWeight::from_linear(&hl.in_proj_w, QuantFormat::Fp32)?;
            let out_proj_w = CpuWeight::from_linear(&hl.out_proj_w, QuantFormat::Fp32)?;
            let linear1_w = CpuWeight::from_linear(&hl.linear1_w, QuantFormat::Fp32)?;
            let linear2_w = CpuWeight::from_linear(&hl.linear2_w, QuantFormat::Fp32)?;
            mem_bytes += in_proj_w.memory_bytes()
                + out_proj_w.memory_bytes()
                + linear1_w.memory_bytes()
                + linear2_w.memory_bytes();
            head_layers.push(CpuHeadLayer {
                norm1_w: hl.norm1_w,
                norm1_b: hl.norm1_b,
                in_proj_w,
                in_proj_b: hl.in_proj_b,
                out_proj_w,
                out_proj_b: hl.out_proj_b,
                norm2_w: hl.norm2_w,
                norm2_b: hl.norm2_b,
                linear1_w,
                linear1_b: hl.linear1_b,
                linear2_w,
                linear2_b: hl.linear2_b,
            });
        }

        let scorer_w1 = w.scorer.w1.to_f32()?;
        let act_w1 = w.act_head.w1.to_f32()?;
        let (rope_cos, rope_sin) = build_rope_tables(
            cfg.max_len.max(2048),
            cfg.text.head_dim,
            cfg.text.rope_theta,
        );

        Ok(Self {
            cfg,
            quant: eff_quant,
            tier,
            pool,
            act_buf: Mutex::new(Q8ActBuffer::default()),
            img_cache: Mutex::new(CpuImgCache::default()),
            patch_emb_w,
            patch_emb_b: w.patch_emb_b,
            pos_emb: w.pos_emb,
            vision_layers,
            vision_post_ln_w: w.vision_post_ln_w,
            vision_post_ln_b: w.vision_post_ln_b,
            connector_proj_w,
            embed_tokens,
            text_layers,
            text_final_norm_w: w.text_final_norm_w,
            rope_cos,
            rope_sin,
            type_emb: w.type_emb,
            head_layers,
            scorer_ln_w: w.scorer.ln_w,
            scorer_ln_b: w.scorer.ln_b,
            scorer_w1,
            scorer_b1: w.scorer.b1,
            scorer_w2: w.scorer.w2,
            scorer_b2: w.scorer.b2,
            act_w1,
            act_b1: w.act_head.b1,
            act_w2: w.act_head.w2,
            act_b2: w.act_head.b2,
            act_hidden: w.act_head.hidden_dim,
            mem_bytes,
        })
    }

    fn encode_images(
        &self,
        patches: &[f32],
        n_images: usize,
        act: &mut Q8ActBuffer,
        adapter: Option<&VisionAdapter>,
    ) -> Vec<f32> {
        let np = self.cfg.num_patches();
        let dv = self.cfg.vision.hidden_size;
        let hv = self.cfg.vision.num_attention_heads;
        let dh = dv / hv;
        let iv = self.cfg.vision.intermediate_size;
        let eps = self.cfg.vision.layer_norm_eps;
        let dt = self.cfg.text.hidden_size;
        let sf = self.cfg.scale_factor;
        let grid = self.cfg.patches_per_side();
        let out_grid = grid / sf;
        let out_seq = self.cfg.image_seq_len;
        let conn_in = dv * sf * sf;

        let total_p = n_images * np;
        let mut x = vec![0.0f32; total_p * dv];
        self.patch_emb_w.linear(
            patches,
            total_p,
            Some(&self.patch_emb_b),
            false,
            &mut x,
            act,
            &self.pool,
            self.tier,
        );
        // Add position embeddings
        for im in 0..n_images {
            let base = im * np * dv;
            for j in 0..np * dv {
                x[base + j] += self.pos_emb[j];
            }
        }

        let mut norm = vec![0.0f32; total_p * dv];
        let mut q = vec![0.0f32; total_p * dv];
        let mut k = vec![0.0f32; total_p * dv];
        let mut v = vec![0.0f32; total_p * dv];
        let mut attn = vec![0.0f32; total_p * dv];
        let mut proj = vec![0.0f32; total_p * dv];
        let mut mlp1 = vec![0.0f32; total_p * iv];
        let scale = 1.0f32 / (dh as f32).sqrt();

        for (ly_idx, layer) in self.vision_layers.iter().enumerate() {
            let v_lora = adapter.and_then(|a| a.vision_layers.get(ly_idx));
            layernorm_rows(&x, &layer.ln1_w, &layer.ln1_b, total_p, dv, eps, &mut norm, self.tier);
            layer.q_w.linear(&norm, total_p, Some(&layer.q_b), false, &mut q, act, &self.pool, self.tier);
            layer.k_w.linear(&norm, total_p, Some(&layer.k_b), false, &mut k, act, &self.pool, self.tier);
            layer.v_w.linear(&norm, total_p, Some(&layer.v_b), false, &mut v, act, &self.pool, self.tier);
            if let Some(vl) = v_lora {
                if let Some(ref d) = vl.q_proj {
                    d.apply_f32(&norm, &mut q, total_p);
                }
                if let Some(ref d) = vl.k_proj {
                    d.apply_f32(&norm, &mut k, total_p);
                }
                if let Some(ref d) = vl.v_proj {
                    d.apply_f32(&norm, &mut v, total_p);
                }
            }

            // Bidirectional full SDPA per image across heads in parallel
            for im in 0..n_images {
                let off = im * np * dv;
                let q_im = &q[off..off + np * dv];
                let k_im = &k[off..off + np * dv];
                let v_im = &v[off..off + np * dv];
                let out_im = &mut attn[off..off + np * dv];
                let tier = self.tier;
                let out_ptr = out_im.as_mut_ptr() as usize;
                self.pool.par_for(hv, move |h| {
                    let mut scores = vec![0.0f32; np];
                    let h_off = h * dh;
                    for qi in 0..np {
                        let q_vec = &q_im[qi * dv + h_off..qi * dv + h_off + dh];
                        let mut max_s = f32::NEG_INFINITY;
                        for ki in 0..np {
                            let k_vec = &k_im[ki * dv + h_off..ki * dv + h_off + dh];
                            let s = dot_f32(q_vec, k_vec, tier) * scale;
                            scores[ki] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum = 0.0f32;
                        for s in scores.iter_mut() {
                            let e = (*s - max_s).exp();
                            *s = e;
                            sum += e;
                        }
                        let inv = 1.0 / sum.max(1e-12);
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_ptr as *mut f32).add(qi * dv + h_off),
                                dh,
                            )
                        };
                        dst.fill(0.0);
                        for ki in 0..np {
                            let p = scores[ki] * inv;
                            let v_vec = &v_im[ki * dv + h_off..ki * dv + h_off + dh];
                            axpy_f32(dst, v_vec, p, tier);
                        }
                    }
                });
            }

            layer.o_w.linear(&attn, total_p, Some(&layer.o_b), false, &mut proj, act, &self.pool, self.tier);
            if let Some(ref d) = v_lora.and_then(|vl| vl.out_proj.as_ref()) {
                d.apply_f32(&attn, &mut proj, total_p);
            }
            for j in 0..x.len() {
                x[j] += proj[j];
            }

            layernorm_rows(&x, &layer.ln2_w, &layer.ln2_b, total_p, dv, eps, &mut norm, self.tier);
            layer.fc1_w.linear(&norm, total_p, Some(&layer.fc1_b), false, &mut mlp1, act, &self.pool, self.tier);
            if let Some(ref d) = v_lora.and_then(|vl| vl.fc1.as_ref()) {
                d.apply_f32(&norm, &mut mlp1, total_p);
            }
            for v in mlp1.iter_mut() {
                *v = gelu_tanh_f32(*v);
            }
            layer.fc2_w.linear(&mlp1, total_p, Some(&layer.fc2_b), false, &mut proj, act, &self.pool, self.tier);
            if let Some(ref d) = v_lora.and_then(|vl| vl.fc2.as_ref()) {
                d.apply_f32(&mlp1, &mut proj, total_p);
            }
            for j in 0..x.len() {
                x[j] += proj[j];
            }
        }

        // Post LayerNorm
        layernorm_rows(&x, &self.vision_post_ln_w, &self.vision_post_ln_b, total_p, dv, eps, &mut norm, self.tier);

        // Exact 4x Pixel Shuffle: [n_images, 1024, 768] -> [n_images * 64, 12288]
        let mut shuffled = vec![0.0f32; n_images * out_seq * conn_in];
        for im in 0..n_images {
            let src_im = &norm[im * np * dv..(im + 1) * np * dv];
            let dst_im = &mut shuffled[im * out_seq * conn_in..(im + 1) * out_seq * conn_in];
            for bh in 0..out_grid {
                for bw in 0..out_grid {
                    let out_tok = bh * out_grid + bw;
                    let dst_tok = &mut dst_im[out_tok * conn_in..(out_tok + 1) * conn_in];
                    for dh_i in 0..sf {
                        for dw_i in 0..sf {
                            let src_patch = (bh * sf + dh_i) * grid + (bw * sf + dw_i);
                            let sub = dh_i * sf + dw_i;
                            dst_tok[sub * dv..(sub + 1) * dv]
                                .copy_from_slice(&src_im[src_patch * dv..(src_patch + 1) * dv]);
                        }
                    }
                }
            }
        }

        let mut img_feats = vec![0.0f32; n_images * out_seq * dt];
        self.connector_proj_w.linear(
            &shuffled,
            n_images * out_seq,
            None,
            false,
            &mut img_feats,
            act,
            &self.pool,
            self.tier,
        );
        if let Some(ref d) = adapter.and_then(|a| a.connector.as_ref()) {
            d.apply_f32(&shuffled, &mut img_feats, n_images * out_seq);
        }
        img_feats
    }
}

impl VisionBackend for CpuVisionBackend {
    fn backend_name(&self) -> &'static str {
        "cpu-vision"
    }

    fn device_label(&self) -> String {
        format!("cpu ({:?}, {}T)", self.tier, self.pool.num_threads())
    }

    fn dtype_label(&self) -> &'static str {
        self.quant.as_str()
    }

    fn memory_mb(&self) -> f64 {
        (self.mem_bytes as f64) / (1024.0 * 1024.0)
    }

    fn forward(&self, batch: &VisionForwardBatch) -> Result<VisionForwardOutput> {
        let mut act = self.act_buf.lock().unwrap();
        let dt = self.cfg.text.hidden_size;
        let it = self.cfg.text.intermediate_size;
        let hq = self.cfg.text.num_attention_heads;
        let hkv = self.cfg.text.num_key_value_heads;
        let dh = self.cfg.text.head_dim;
        let kv_d = hkv * dh;
        let group = hq / hkv;
        let eps = self.cfg.text.rms_norm_eps;
        let is_block = self.cfg.option_attention == "block";
        let scale = 1.0f32 / (dh as f32).sqrt();

        let adapter = batch
            .adapter
            .as_deref()
            .filter(|a| !a.is_calibration_only());
        let ad_tag = adapter_cache_tag(adapter);

        // 1. Encode shared images ONCE (with 16-entry content-hash feature cache)
        let img_feats = if batch.n_images > 0 {
            let feat_len = self.cfg.image_seq_len * dt;
            let has_hashes = batch.image_hashes.len() == batch.n_images;
            if has_hashes {
                let patch_floats = self.cfg.num_patches()
                    * 3
                    * self.cfg.vision.patch_size
                    * self.cfg.vision.patch_size;
                let mut cache = self.img_cache.lock().unwrap();
                let mut out = Vec::with_capacity(batch.n_images * feat_len);
                for im in 0..batch.n_images {
                    let h_key = (batch.image_hashes[im], ad_tag);
                    if let Some(hit) = cache.entries.get(&h_key) {
                        out.extend_from_slice(hit);
                    } else {
                        let sl = &batch.image_patches[im * patch_floats..(im + 1) * patch_floats];
                        let enc = self.encode_images(sl, 1, &mut act, adapter);
                        out.extend_from_slice(&enc);
                        if cache.entries.len() >= MAX_CPU_IMG_CACHE
                            && let Some(old_k) = cache.lru.pop_front()
                        {
                            cache.entries.remove(&old_k);
                        }
                        cache.entries.insert(h_key, enc);
                        cache.lru.push_back(h_key);
                    }
                }
                out
            } else {
                self.encode_images(&batch.image_patches, batch.n_images, &mut act, adapter)
            }
        } else {
            Vec::new()
        };

        // Pack valid tokens across all rows tightly (zero wasted compute on padding!)
        let bsz = batch.batch_size;
        let mut row_offsets = Vec::with_capacity(bsz + 1);
        row_offsets.push(0usize);
        for &l in &batch.lens {
            row_offsets.push(row_offsets.last().unwrap() + l);
        }
        let total_m = *row_offsets.last().unwrap();

        // 2. Embed tokens + splice image features at `image_token_id` positions
        let mut h = vec![0.0f32; total_m * dt];
        let img_tok_id = self.cfg.image_token_id;
        let vocab = self.cfg.text.vocab_size;
        for b in 0..bsz {
            let l_b = batch.lens[b];
            let r_off = row_offsets[b];
            let mut img_slot = 0usize;
            for t in 0..l_b {
                let tid = batch.input_ids[b * batch.max_len + t];
                let dst = &mut h[(r_off + t) * dt..(r_off + t + 1) * dt];
                if tid == img_tok_id && !img_feats.is_empty() {
                    let src_base = img_slot * dt;
                    if src_base + dt <= img_feats.len() {
                        dst.copy_from_slice(&img_feats[src_base..src_base + dt]);
                    }
                    img_slot += 1;
                } else {
                    let idx = (tid as usize).min(vocab - 1);
                    self.embed_tokens.gather_row(idx, dst);
                }
            }
        }

        // 3. SmolLM2 20-layer GQA transformer
        let mut xn = vec![0.0f32; total_m * dt];
        let mut q = vec![0.0f32; total_m * dt];
        let mut k = vec![0.0f32; total_m * kv_d];
        let mut v = vec![0.0f32; total_m * kv_d];
        let mut attn = vec![0.0f32; total_m * dt];
        let mut proj = vec![0.0f32; total_m * dt];
        let mut gate = vec![0.0f32; total_m * it];
        let mut up = vec![0.0f32; total_m * it];

        for (ly_idx, layer) in self.text_layers.iter().enumerate() {
            let t_lora = adapter.and_then(|a| a.text_layers.get(ly_idx));
            rms_norm_rows(&h, &layer.in_norm_w, total_m, dt, eps, &mut xn);
            layer.q_w.linear(&xn, total_m, None, false, &mut q, &mut act, &self.pool, self.tier);
            layer.k_w.linear(&xn, total_m, None, false, &mut k, &mut act, &self.pool, self.tier);
            layer.v_w.linear(&xn, total_m, None, false, &mut v, &mut act, &self.pool, self.tier);
            if let Some(tl) = t_lora {
                if let Some(ref d) = tl.q_proj {
                    d.apply_f32(&xn, &mut q, total_m);
                }
                if let Some(ref d) = tl.k_proj {
                    d.apply_f32(&xn, &mut k, total_m);
                }
                if let Some(ref d) = tl.v_proj {
                    d.apply_f32(&xn, &mut v, total_m);
                }
            }

            for b in 0..bsz {
                let l_b = batch.lens[b];
                let r_off = row_offsets[b];
                apply_rope_inplace(
                    &mut q[r_off * dt..(r_off + l_b) * dt],
                    l_b,
                    hq,
                    dh,
                    &self.rope_cos,
                    &self.rope_sin,
                );
                apply_rope_inplace(
                    &mut k[r_off * kv_d..(r_off + l_b) * kv_d],
                    l_b,
                    hkv,
                    dh,
                    &self.rope_cos,
                    &self.rope_sin,
                );

                let (s0, s1) = batch.option_spans[b];
                let q_row = &q[r_off * dt..(r_off + l_b) * dt];
                let k_row = &k[r_off * kv_d..(r_off + l_b) * kv_d];
                let v_row = &v[r_off * kv_d..(r_off + l_b) * kv_d];
                let out_row = &mut attn[r_off * dt..(r_off + l_b) * dt];
                let tier = self.tier;
                let out_ptr = out_row.as_mut_ptr() as usize;

                self.pool.par_for(hq, move |head| {
                    let mut scores = vec![0.0f32; l_b];
                    let kv_h = head / group;
                    let q_off = head * dh;
                    let kv_off = kv_h * dh;
                    for qi in 0..l_b {
                        let q_in_span = is_block && qi >= s0 && qi < s1;
                        let k_limit = if q_in_span { s1.min(l_b) } else { qi + 1 };
                        let q_vec = &q_row[qi * dt + q_off..qi * dt + q_off + dh];
                        let mut max_s = f32::NEG_INFINITY;
                        for ki in 0..k_limit {
                            let k_vec = &k_row[ki * kv_d + kv_off..ki * kv_d + kv_off + dh];
                            let s = dot_f32(q_vec, k_vec, tier) * scale;
                            scores[ki] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum = 0.0f32;
                        for ki in 0..k_limit {
                            let e = (scores[ki] - max_s).exp();
                            scores[ki] = e;
                            sum += e;
                        }
                        let inv = 1.0 / sum.max(1e-12);
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_ptr as *mut f32).add(qi * dt + q_off),
                                dh,
                            )
                        };
                        dst.fill(0.0);
                        for ki in 0..k_limit {
                            let p = scores[ki] * inv;
                            let v_vec = &v_row[ki * kv_d + kv_off..ki * kv_d + kv_off + dh];
                            axpy_f32(dst, v_vec, p, tier);
                        }
                    }
                });
            }

            layer.o_w.linear(&attn, total_m, None, false, &mut proj, &mut act, &self.pool, self.tier);
            if let Some(ref d) = t_lora.and_then(|tl| tl.o_proj.as_ref()) {
                d.apply_f32(&attn, &mut proj, total_m);
            }
            for j in 0..h.len() {
                h[j] += proj[j];
            }

            rms_norm_rows(&h, &layer.post_norm_w, total_m, dt, eps, &mut xn);
            layer.gate_w.linear(&xn, total_m, None, false, &mut gate, &mut act, &self.pool, self.tier);
            layer.up_w.linear(&xn, total_m, None, false, &mut up, &mut act, &self.pool, self.tier);
            if let Some(tl) = t_lora {
                if let Some(ref d) = tl.gate_proj {
                    d.apply_f32(&xn, &mut gate, total_m);
                }
                if let Some(ref d) = tl.up_proj {
                    d.apply_f32(&xn, &mut up, total_m);
                }
            }
            for j in 0..gate.len() {
                gate[j] = silu_f32(gate[j]) * up[j];
            }
            layer.down_w.linear(&gate, total_m, None, false, &mut proj, &mut act, &self.pool, self.tier);
            if let Some(ref d) = t_lora.and_then(|tl| tl.down_proj.as_ref()) {
                d.apply_f32(&gate, &mut proj, total_m);
            }
            for j in 0..h.len() {
                h[j] += proj[j];
            }
        }

        // Final RMSNorm
        rms_norm_rows(&h, &self.text_final_norm_w, total_m, dt, eps, &mut xn);
        h.copy_from_slice(&xn);

        // 4. Add type_emb[qtype] + 2-layer bidirectional pre-norm Decision Head (ReLU!)
        for b in 0..bsz {
            let qt = (batch.qtypes[b] as usize).min(2);
            let te = &self.type_emb[qt * dt..(qt + 1) * dt];
            let r_off = row_offsets[b];
            for t in 0..batch.lens[b] {
                let dst = &mut h[(r_off + t) * dt..(r_off + t + 1) * dt];
                for j in 0..dt {
                    dst[j] += te[j];
                }
            }
        }

        let head_ffn = 4 * dt;
        let mut qkv_h = vec![0.0f32; total_m * 3 * dt];
        let mut ffn1 = vec![0.0f32; total_m * head_ffn];
        for hl in &self.head_layers {
            layernorm_rows(&h, &hl.norm1_w, &hl.norm1_b, total_m, dt, 1e-5, &mut xn, self.tier);
            hl.in_proj_w.linear(&xn, total_m, Some(&hl.in_proj_b), false, &mut qkv_h, &mut act, &self.pool, self.tier);

            // Bidirectional MHA over valid row tokens
            for b in 0..bsz {
                let l_b = batch.lens[b];
                let r_off = row_offsets[b];
                let qkv_row = &qkv_h[r_off * 3 * dt..(r_off + l_b) * 3 * dt];
                let out_row = &mut attn[r_off * dt..(r_off + l_b) * dt];
                let tier = self.tier;
                let out_ptr = out_row.as_mut_ptr() as usize;
                self.pool.par_for(hq, move |head| {
                    let mut scores = vec![0.0f32; l_b];
                    let h_off = head * dh;
                    for qi in 0..l_b {
                        let q_vec = &qkv_row[qi * 3 * dt + h_off..qi * 3 * dt + h_off + dh];
                        let mut max_s = f32::NEG_INFINITY;
                        for ki in 0..l_b {
                            let k_vec = &qkv_row[ki * 3 * dt + dt + h_off..ki * 3 * dt + dt + h_off + dh];
                            let s = dot_f32(q_vec, k_vec, tier) * scale;
                            scores[ki] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum = 0.0f32;
                        for ki in 0..l_b {
                            let e = (scores[ki] - max_s).exp();
                            scores[ki] = e;
                            sum += e;
                        }
                        let inv = 1.0 / sum.max(1e-12);
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_ptr as *mut f32).add(qi * dt + h_off),
                                dh,
                            )
                        };
                        dst.fill(0.0);
                        for ki in 0..l_b {
                            let p = scores[ki] * inv;
                            let v_vec = &qkv_row[ki * 3 * dt + 2 * dt + h_off..ki * 3 * dt + 2 * dt + h_off + dh];
                            axpy_f32(dst, v_vec, p, tier);
                        }
                    }
                });
            }

            hl.out_proj_w.linear(&attn, total_m, Some(&hl.out_proj_b), false, &mut proj, &mut act, &self.pool, self.tier);
            for j in 0..h.len() {
                h[j] += proj[j];
            }

            layernorm_rows(&h, &hl.norm2_w, &hl.norm2_b, total_m, dt, 1e-5, &mut xn, self.tier);
            hl.linear1_w.linear(&xn, total_m, Some(&hl.linear1_b), true, &mut ffn1, &mut act, &self.pool, self.tier);
            hl.linear2_w.linear(&ffn1, total_m, Some(&hl.linear2_b), false, &mut proj, &mut act, &self.pool, self.tier);
            for j in 0..h.len() {
                h[j] += proj[j];
            }
        }

        // 5. Post-head: Scorer at marker positions + Act Head at last real token
        let max_k = batch.max_k;
        let mut logits = vec![-1e4f32; bsz * max_k];
        let mut act_probs = vec![0.0f32; bsz * 2];
        let mut ln_m = vec![0.0f32; dt];
        let mut hid_s = vec![0.0f32; dt];
        let mut act_in = vec![0.0f32; dt + 4];
        let mut act_hid = vec![0.0f32; self.act_hidden];

        for b in 0..bsz {
            let r_off = row_offsets[b];
            let l_b = batch.lens[b];
            for k_idx in 0..max_k {
                if !batch.marker_mask[b * max_k + k_idx] {
                    continue;
                }
                let mp = batch.marker_pos[b * max_k + k_idx].min(l_b - 1);
                let vec_m = &h[(r_off + mp) * dt..(r_off + mp + 1) * dt];
                layernorm_row_f32(vec_m, &self.scorer_ln_w, Some(&self.scorer_ln_b), 1e-5, &mut ln_m, self.tier);
                for o in 0..dt {
                    let row_w = &self.scorer_w1[o * dt..(o + 1) * dt];
                    hid_s[o] = gelu_erf_f32(dot_f32(&ln_m, row_w, self.tier) + self.scorer_b1[o]);
                }
                logits[b * max_k + k_idx] = dot_f32(&hid_s, &self.scorer_w2, self.tier) + self.scorer_b2;
            }

            // Compute uncertainty features from softmax(logits)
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
            for o in 0..self.act_hidden {
                let rw = &self.act_w1[o * in_d..(o + 1) * in_d];
                act_hid[o] = gelu_erf_f32(dot_f32(&act_in, rw, self.tier) + self.act_b1[o]);
            }
            let a0 = dot_f32(&act_hid, &self.act_w2[0..self.act_hidden], self.tier) + self.act_b2[0];
            let a1 = dot_f32(&act_hid, &self.act_w2[self.act_hidden..2 * self.act_hidden], self.tier)
                + self.act_b2[1];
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
