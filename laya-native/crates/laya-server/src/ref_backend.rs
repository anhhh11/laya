//! Portable pure-Rust reference ModernBERT/mmBERT + Selective Decision Head + Multi-LoRA engine
//! (`RefBackend`), supporting `FP32` and `Q8_0` weights with `mmap` token embedding gather.
//!
//! Used for standalone `doctor` self-tests, parity cross-checks, and automatic fallback whenever
//! an optional accelerator backend is disabled at compile time.

use laya_core::{
    AttentionLayerType, CheckpointConfig, EmbeddingStore, ForwardBatch, ForwardOutput, LayaBackend,
    LayaModelWeights, LoraLinearDelta, QuantFormat, QuantQ8_0, Result, RopeTables,
    eval_post_head_f32, gelu_erf_f32,
};

enum MatrixStore {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Q8(QuantQ8_0),
}

impl MatrixStore {
    fn from_linear(lw: &laya_core::LinearWeight, quant: QuantFormat) -> Result<Self> {
        match quant {
            QuantFormat::Q8_0 | QuantFormat::Auto => Ok(Self::Q8(lw.to_q8_0()?)),
            _ => Ok(Self::F32 {
                rows: lw.rows,
                cols: lw.cols,
                data: lw.to_f32()?,
            }),
        }
    }

    fn memory_bytes(&self) -> u64 {
        match self {
            Self::F32 { data, .. } => (data.len() * 4) as u64,
            Self::Q8(q) => q.memory_bytes(),
        }
    }

    fn matmul(&self, x: &[f32], m_rows: usize, bias: Option<&[f32]>, out: &mut [f32]) {
        match self {
            Self::F32 { rows, cols, data } => {
                let n = *rows;
                let k = *cols;
                for m in 0..m_rows {
                    let x_row = &x[m * k..(m + 1) * k];
                    let o_row = &mut out[m * n..(m + 1) * n];
                    for r in 0..n {
                        let w_row = &data[r * k..(r + 1) * k];
                        let mut acc = bias.map_or(0.0f32, |b| b[r]);
                        for c in 0..k {
                            acc += x_row[c] * w_row[c];
                        }
                        o_row[r] = acc;
                    }
                }
            }
            Self::Q8(q) => {
                let n = q.rows;
                let k = q.cols;
                let nb = q.blocks_per_row;
                for m in 0..m_rows {
                    let x_row = &x[m * k..(m + 1) * k];
                    let o_row = &mut out[m * n..(m + 1) * n];
                    for r in 0..n {
                        let mut acc = bias.map_or(0.0f32, |b| b[r]);
                        for b_idx in 0..nb {
                            let s = q.scales[r * nb + b_idx];
                            if s == 0.0 {
                                continue;
                            }
                            let q_base = (r * nb + b_idx) * 32;
                            let col_base = b_idx * 32;
                            let valid = (k - col_base).min(32);
                            let mut block_sum = 0.0f32;
                            for j in 0..valid {
                                block_sum += x_row[col_base + j] * (q.qs[q_base + j] as f32);
                            }
                            acc += block_sum * s;
                        }
                        o_row[r] = acc;
                    }
                }
            }
        }
    }

    fn matmul_row_range(
        &self,
        x: &[f32],
        m_rows: usize,
        row_start: usize,
        row_end: usize,
        bias_slice: &[f32],
        out: &mut [f32],
    ) {
        let out_cols = row_end - row_start;
        match self {
            Self::F32 { cols, data, .. } => {
                let k = *cols;
                for m in 0..m_rows {
                    let x_row = &x[m * k..(m + 1) * k];
                    let o_row = &mut out[m * out_cols..(m + 1) * out_cols];
                    for (dst_r, r) in (row_start..row_end).enumerate() {
                        let w_row = &data[r * k..(r + 1) * k];
                        let mut acc = bias_slice[dst_r];
                        for c in 0..k {
                            acc += x_row[c] * w_row[c];
                        }
                        o_row[dst_r] = acc;
                    }
                }
            }
            Self::Q8(q) => {
                let k = q.cols;
                let nb = q.blocks_per_row;
                for m in 0..m_rows {
                    let x_row = &x[m * k..(m + 1) * k];
                    let o_row = &mut out[m * out_cols..(m + 1) * out_cols];
                    for (dst_r, r) in (row_start..row_end).enumerate() {
                        let mut acc = bias_slice[dst_r];
                        for b_idx in 0..nb {
                            let s = q.scales[r * nb + b_idx];
                            if s == 0.0 {
                                continue;
                            }
                            let q_base = (r * nb + b_idx) * 32;
                            let col_base = b_idx * 32;
                            let valid = (k - col_base).min(32);
                            let mut block_sum = 0.0f32;
                            for j in 0..valid {
                                block_sum += x_row[col_base + j] * (q.qs[q_base + j] as f32);
                            }
                            acc += block_sum * s;
                        }
                        o_row[dst_r] = acc;
                    }
                }
            }
        }
    }
}

struct RefEncLayer {
    attention_type: AttentionLayerType,
    sliding_window: usize,
    attn_norm_w: Option<Vec<f32>>,
    wqkv: MatrixStore,
    wo: MatrixStore,
    mlp_norm_w: Vec<f32>,
    wi: MatrixStore,
    wo2: MatrixStore,
}

struct RefHeadLayer {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    in_proj_w: MatrixStore,
    in_proj_b: Vec<f32>,
    out_proj_w: MatrixStore,
    out_proj_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    linear1_w: MatrixStore,
    linear1_b: Vec<f32>,
    linear2_w: MatrixStore,
    linear2_b: Vec<f32>,
}

pub struct RefBackend {
    label: String,
    cfg: CheckpointConfig,
    embeddings: EmbeddingStore,
    emb_norm_w: Vec<f32>,
    enc_layers: Vec<RefEncLayer>,
    final_norm_w: Vec<f32>,
    type_emb_w: Vec<f32>,
    head_layers: Vec<RefHeadLayer>,
    scorer: laya_core::ScorerWeights,
    scorer_w1_f32: Vec<f32>,
    act_head: laya_core::ActHeadWeights,
    act_w1_f32: Vec<f32>,
    rope: RopeTables,
    mem_bytes: u64,
}

impl RefBackend {
    pub fn load(
        cfg: &CheckpointConfig,
        weights: &LayaModelWeights,
        quant: QuantFormat,
        label: impl Into<String>,
    ) -> Result<Self> {
        let mut mem_bytes = 0u64;
        let mut enc_layers = Vec::with_capacity(weights.encoder_layers.len());
        for ly in &weights.encoder_layers {
            let wqkv = MatrixStore::from_linear(&ly.wqkv, quant)?;
            let wo = MatrixStore::from_linear(&ly.wo, quant)?;
            let wi = MatrixStore::from_linear(&ly.wi, quant)?;
            let wo2 = MatrixStore::from_linear(&ly.wo2, quant)?;
            mem_bytes += wqkv.memory_bytes()
                + wo.memory_bytes()
                + wi.memory_bytes()
                + wo2.memory_bytes();
            enc_layers.push(RefEncLayer {
                attention_type: ly.attention_type,
                sliding_window: ly.sliding_window,
                attn_norm_w: ly.attn_norm_w.clone(),
                wqkv,
                wo,
                mlp_norm_w: ly.mlp_norm_w.clone(),
                wi,
                wo2,
            });
        }

        let mut head_layers = Vec::with_capacity(weights.head_layers.len());
        for hl in &weights.head_layers {
            let in_proj_w = MatrixStore::from_linear(&hl.in_proj_w, quant)?;
            let out_proj_w = MatrixStore::from_linear(&hl.out_proj_w, quant)?;
            let linear1_w = MatrixStore::from_linear(&hl.linear1_w, quant)?;
            let linear2_w = MatrixStore::from_linear(&hl.linear2_w, quant)?;
            mem_bytes += in_proj_w.memory_bytes()
                + out_proj_w.memory_bytes()
                + linear1_w.memory_bytes()
                + linear2_w.memory_bytes();
            head_layers.push(RefHeadLayer {
                norm1_w: hl.norm1_w.clone(),
                norm1_b: hl.norm1_b.clone(),
                in_proj_w,
                in_proj_b: hl.in_proj_b.clone(),
                out_proj_w,
                out_proj_b: hl.out_proj_b.clone(),
                norm2_w: hl.norm2_w.clone(),
                norm2_b: hl.norm2_b.clone(),
                linear1_w,
                linear1_b: hl.linear1_b.clone(),
                linear2_w,
                linear2_b: hl.linear2_b.clone(),
            });
        }

        let scorer_w1_f32 = weights.scorer.w1.to_f32()?;
        let act_w1_f32 = weights.act_head.w1.to_f32()?;
        mem_bytes += ((scorer_w1_f32.len() + act_w1_f32.len()) * 4) as u64;

        let max_seq = cfg
            .agent
            .max_len
            .max(1024)
            .min(cfg.encoder.max_position_embeddings);
        let rope = cfg.encoder.precompute_rope_tables(max_seq, true);

        Ok(Self {
            label: label.into(),
            cfg: cfg.clone(),
            embeddings: weights.embeddings.clone(),
            emb_norm_w: weights.emb_norm_w.clone(),
            enc_layers,
            final_norm_w: weights.final_norm_w.clone(),
            type_emb_w: weights.type_emb_w.clone(),
            head_layers,
            scorer: weights.scorer.clone(),
            scorer_w1_f32,
            act_head: weights.act_head.clone(),
            act_w1_f32,
            rope,
            mem_bytes,
        })
    }
}

impl LayaBackend for RefBackend {
    fn name(&self) -> &str {
        &self.label
    }

    fn device_info(&self) -> String {
        format!("{} (portable Rust engine)", self.label)
    }

    fn max_len(&self) -> usize {
        self.rope.max_seq_len
    }

    fn memory_bytes(&self) -> u64 {
        self.mem_bytes
    }

    fn forward(&self, batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
        let b_sz = batch.batch_size;
        let l_sz = batch.seq_len;
        let k_sz = batch.num_markers;
        let m_rows = b_sz * l_sz;
        let d = self.cfg.encoder.hidden_size;
        let f_dim = self.cfg.encoder.intermediate_size;
        let h_enc = self.cfg.encoder.num_attention_heads;
        let dh_enc = self.cfg.encoder.head_dim;
        let eps = self.cfg.encoder.norm_eps;

        let mut x = vec![0.0f32; m_rows * d];
        self.embeddings.gather_batch_f32(batch.input_ids, &mut x)?;
        let mut y = vec![0.0f32; m_rows * d];
        layer_norm_rows(&x, &self.emb_norm_w, None, eps, d, &mut y);
        x.copy_from_slice(&y);

        let mut qkv = vec![0.0f32; m_rows * 3 * d];
        let mut attn_out = vec![0.0f32; m_rows * d];
        let mut wi_out = vec![0.0f32; m_rows * 2 * f_dim];
        let mut geglu_out = vec![0.0f32; m_rows * f_dim];

        let num_enc = self.enc_layers.len();
        for (i, ly) in self.enc_layers.iter().enumerate() {
            ly.wqkv.matmul(&y, m_rows, None, &mut qkv);
            if let Some(ad) = batch.adapter
                && let Some(slot) = ad.layers.get(i)
                && let Some(ref delta) = slot.wqkv
            {
                apply_lora_safe(delta, &y, &mut qkv, m_rows);
            }

            let (cos_t, sin_t) = self.rope.cos_sin_for(ly.attention_type);
            apply_rope_qkv(&mut qkv, cos_t, sin_t, b_sz, l_sz, h_enc, dh_enc);
            sdpa_packed_qkv(
                &qkv,
                batch.lens,
                b_sz,
                l_sz,
                h_enc,
                dh_enc,
                ly.sliding_window,
                &mut attn_out,
            );

            ly.wo.matmul(&attn_out, m_rows, None, &mut y);
            if let Some(ad) = batch.adapter
                && let Some(slot) = ad.layers.get(i)
                && let Some(ref delta) = slot.wo
            {
                apply_lora_safe(delta, &attn_out, &mut y, m_rows);
            }

            add_residual_and_ln(&mut x, &y, None, &ly.mlp_norm_w, None, eps, d, &mut attn_out);
            y.copy_from_slice(&attn_out);

            ly.wi.matmul(&y, m_rows, None, &mut wi_out);
            if let Some(ad) = batch.adapter
                && let Some(slot) = ad.layers.get(i)
                && let Some(ref delta) = slot.wi
            {
                apply_lora_safe(delta, &y, &mut wi_out, m_rows);
            }

            for m in 0..m_rows {
                let row_in = &wi_out[m * 2 * f_dim..(m + 1) * 2 * f_dim];
                let row_g = &mut geglu_out[m * f_dim..(m + 1) * f_dim];
                for j in 0..f_dim {
                    row_g[j] = gelu_erf_f32(row_in[j]) * row_in[f_dim + j];
                }
            }

            ly.wo2.matmul(&geglu_out, m_rows, None, &mut y);
            if let Some(ad) = batch.adapter
                && let Some(slot) = ad.layers.get(i)
                && let Some(ref delta) = slot.wo2
            {
                apply_lora_safe(delta, &geglu_out, &mut y, m_rows);
            }

            let next_ln = if i + 1 < num_enc {
                self.enc_layers[i + 1].attn_norm_w.as_deref().unwrap()
            } else {
                &self.final_norm_w
            };
            add_residual_and_ln(&mut x, &y, None, next_ln, None, eps, d, &mut attn_out);
            y.copy_from_slice(&attn_out);
        }

        // Decision Head (2 layers; final layer is selective on [CLS] + K markers!)
        let mut pooled = vec![0.0f32; b_sz * d];
        let mut markers = vec![0.0f32; b_sz * k_sz * d];

        if self.head_layers.is_empty() {
            for b in 0..b_sz {
                let qt = (batch.qtype[b].clamp(0, 2)) as usize;
                let te = &self.type_emb_w[qt * d..(qt + 1) * d];
                for j in 0..d {
                    pooled[b * d + j] = y[b * l_sz * d + j] + te[j];
                }
                for k in 0..k_sz {
                    let mpos = (batch.marker_pos[b * k_sz + k].max(0) as usize).min(l_sz - 1);
                    let src = &y[(b * l_sz + mpos) * d..(b * l_sz + mpos + 1) * d];
                    let dst = &mut markers[(b * k_sz + k) * d..(b * k_sz + k + 1) * d];
                    for j in 0..d {
                        dst[j] = src[j] + te[j];
                    }
                }
            }
        } else {
            // Add type_emb onto encoder output `y` -> `x` residual, then `norm1` of head[0] -> `y`
            for b in 0..b_sz {
                let qt = (batch.qtype[b].clamp(0, 2)) as usize;
                let te = &self.type_emb_w[qt * d..(qt + 1) * d];
                for pos in 0..l_sz {
                    let row = b * l_sz + pos;
                    for j in 0..d {
                        x[row * d + j] = y[row * d + j] + te[j];
                    }
                }
            }
            let h0 = &self.head_layers[0];
            layer_norm_rows(&x, &h0.norm1_w, Some(&h0.norm1_b), 1e-5, d, &mut y);

            let h_head = self.cfg.encoder.decision_head_num_heads();
            let dh_head = self.cfg.encoder.decision_head_dim();
            let n_head = self.head_layers.len();
            let full_count = n_head - 1;
            let mut f1_buf = vec![0.0f32; m_rows * 4 * d];

            for j_idx in 0..full_count {
                let hl = &self.head_layers[j_idx];
                hl.in_proj_w
                    .matmul(&y, m_rows, Some(&hl.in_proj_b), &mut qkv);
                sdpa_packed_qkv(&qkv, batch.lens, b_sz, l_sz, h_head, dh_head, 0, &mut attn_out);
                hl.out_proj_w.matmul(&attn_out, m_rows, None, &mut y);
                add_residual_and_ln(
                    &mut x,
                    &y,
                    Some(&hl.out_proj_b),
                    &hl.norm2_w,
                    Some(&hl.norm2_b),
                    1e-5,
                    d,
                    &mut attn_out,
                );
                y.copy_from_slice(&attn_out);

                hl.linear1_w
                    .matmul(&y, m_rows, Some(&hl.linear1_b), &mut f1_buf);
                for v in &mut f1_buf {
                    *v = v.max(0.0);
                }
                hl.linear2_w.matmul(&f1_buf, m_rows, None, &mut y);

                let nxt = &self.head_layers[j_idx + 1];
                add_residual_and_ln(
                    &mut x,
                    &y,
                    Some(&hl.linear2_b),
                    &nxt.norm1_w,
                    Some(&nxt.norm1_b),
                    1e-5,
                    d,
                    &mut attn_out,
                );
                y.copy_from_slice(&attn_out);
            }

            // Selective final head layer: queries ONLY at `[0, marker_pos_0..K-1]` (`S = 1 + K`)
            let h_last = self.head_layers.last().unwrap();
            let s_cnt = 1 + k_sz;
            let ms = b_sz * s_cnt;
            let mut kv_all = vec![0.0f32; m_rows * 2 * d];
            h_last.in_proj_w.matmul_row_range(
                &y,
                m_rows,
                d,
                3 * d,
                &h_last.in_proj_b[d..3 * d],
                &mut kv_all,
            );

            let mut x_sel = vec![0.0f32; ms * d];
            let mut y_sel = vec![0.0f32; ms * d];
            for b in 0..b_sz {
                x_sel[(b * s_cnt) * d..(b * s_cnt + 1) * d]
                    .copy_from_slice(&x[(b * l_sz) * d..(b * l_sz + 1) * d]);
                y_sel[(b * s_cnt) * d..(b * s_cnt + 1) * d]
                    .copy_from_slice(&y[(b * l_sz) * d..(b * l_sz + 1) * d]);
                for k in 0..k_sz {
                    let pos = (batch.marker_pos[b * k_sz + k].max(0) as usize).min(l_sz - 1);
                    let dst_r = b * s_cnt + 1 + k;
                    let src_r = b * l_sz + pos;
                    x_sel[dst_r * d..(dst_r + 1) * d]
                        .copy_from_slice(&x[src_r * d..(src_r + 1) * d]);
                    y_sel[dst_r * d..(dst_r + 1) * d]
                        .copy_from_slice(&y[src_r * d..(src_r + 1) * d]);
                }
            }

            let mut q_sel = vec![0.0f32; ms * d];
            h_last
                .in_proj_w
                .matmul_row_range(&y_sel, ms, 0, d, &h_last.in_proj_b[0..d], &mut q_sel);

            let mut o_sel = vec![0.0f32; ms * d];
            sdpa_selective(
                &q_sel,
                &kv_all,
                batch.lens,
                b_sz,
                s_cnt,
                l_sz,
                h_head,
                dh_head,
                &mut o_sel,
            );

            h_last.out_proj_w.matmul(&o_sel, ms, None, &mut y_sel);
            let mut ln_sel = vec![0.0f32; ms * d];
            add_residual_and_ln(
                &mut x_sel,
                &y_sel,
                Some(&h_last.out_proj_b),
                &h_last.norm2_w,
                Some(&h_last.norm2_b),
                1e-5,
                d,
                &mut ln_sel,
            );

            let mut f1_sel = vec![0.0f32; ms * 4 * d];
            h_last
                .linear1_w
                .matmul(&ln_sel, ms, Some(&h_last.linear1_b), &mut f1_sel);
            for v in &mut f1_sel {
                *v = v.max(0.0);
            }
            h_last.linear2_w.matmul(&f1_sel, ms, None, &mut y_sel);
            for m in 0..ms {
                for j in 0..d {
                    x_sel[m * d + j] += y_sel[m * d + j] + h_last.linear2_b[j];
                }
            }

            for b in 0..b_sz {
                pooled[b * d..(b + 1) * d]
                    .copy_from_slice(&x_sel[(b * s_cnt) * d..(b * s_cnt + 1) * d]);
                for k in 0..k_sz {
                    let src_r = b * s_cnt + 1 + k;
                    markers[(b * k_sz + k) * d..(b * k_sz + k + 1) * d]
                        .copy_from_slice(&x_sel[src_r * d..(src_r + 1) * d]);
                }
            }
        }

        Ok(eval_post_head_f32(
            &pooled,
            &markers,
            batch.marker_mask,
            b_sz,
            k_sz,
            d,
            &self.scorer,
            &self.scorer_w1_f32,
            &self.act_head,
            &self.act_w1_f32,
        ))
    }
}

fn apply_lora_safe(delta: &LoraLinearDelta, x: &[f32], y: &mut [f32], rows: usize) {
    if rows * delta.in_features <= x.len() && rows * delta.out_features <= y.len() {
        delta.apply_f32(x, y, rows);
    }
}

fn layer_norm_rows(
    src: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    eps: f32,
    d: usize,
    out_y: &mut [f32],
) {
    let rows = src.len() / d;
    for r in 0..rows {
        let row = &src[r * d..(r + 1) * d];
        let mean = row.iter().sum::<f32>() / (d as f32);
        let mut var = 0.0f32;
        for &v in row {
            let df = v - mean;
            var += df * df;
        }
        var /= d as f32;
        let rstd = 1.0 / (var + eps).sqrt();
        for j in 0..d {
            out_y[r * d + j] = (row[j] - mean) * rstd * w[j] + b.map_or(0.0, |bv| bv[j]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_residual_and_ln(
    x: &mut [f32],
    residual: &[f32],
    res_bias: Option<&[f32]>,
    ln_w: &[f32],
    ln_b: Option<&[f32]>,
    eps: f32,
    d: usize,
    out_y: &mut [f32],
) {
    let rows = x.len() / d;
    for r in 0..rows {
        let xr = &mut x[r * d..(r + 1) * d];
        let rr = &residual[r * d..(r + 1) * d];
        let mut sum = 0.0f32;
        for j in 0..d {
            xr[j] += rr[j] + res_bias.map_or(0.0, |rb| rb[j]);
            sum += xr[j];
        }
        let mean = sum / (d as f32);
        let mut var = 0.0f32;
        for &v in xr.iter() {
            let df = v - mean;
            var += df * df;
        }
        var /= d as f32;
        let rstd = 1.0 / (var + eps).sqrt();
        let yr = &mut out_y[r * d..(r + 1) * d];
        for j in 0..d {
            yr[j] = (xr[j] - mean) * rstd * ln_w[j] + ln_b.map_or(0.0, |b| b[j]);
        }
    }
}

fn apply_rope_qkv(
    qkv: &mut [f32],
    cos_t: &[f32],
    sin_t: &[f32],
    b_sz: usize,
    l_sz: usize,
    h_cnt: usize,
    dh: usize,
) {
    let half = dh / 2;
    let stride = 3 * h_cnt * dh;
    for b in 0..b_sz {
        for pos in 0..l_sz {
            let cs = &cos_t[pos * half..(pos + 1) * half];
            let sn = &sin_t[pos * half..(pos + 1) * half];
            let row = &mut qkv[(b * l_sz + pos) * stride..(b * l_sz + pos + 1) * stride];
            // Rotate Q (heads 0..H) and K (heads H..2*H), leave V (2*H..3*H) untouched.
            for h in 0..(2 * h_cnt) {
                let h_slice = &mut row[h * dh..(h + 1) * dh];
                for j in 0..half {
                    let x0 = h_slice[j];
                    let x1 = h_slice[j + half];
                    h_slice[j] = x0 * cs[j] - x1 * sn[j];
                    h_slice[j + half] = x1 * cs[j] + x0 * sn[j];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sdpa_packed_qkv(
    qkv: &[f32],
    lens: &[i32],
    b_sz: usize,
    l_sz: usize,
    h_cnt: usize,
    dh: usize,
    window: usize,
    out: &mut [f32],
) {
    let d = h_cnt * dh;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let mut scores = vec![0.0f32; l_sz];

    for b in 0..b_sz {
        let valid_n = (lens[b].max(1) as usize).min(l_sz);
        for q_pos in 0..l_sz {
            let out_row = &mut out[(b * l_sz + q_pos) * d..(b * l_sz + q_pos + 1) * d];
            if q_pos >= valid_n {
                out_row.fill(0.0);
                continue;
            }
            let (k_lo, k_hi) = if window > 0 {
                (
                    q_pos.saturating_sub(window),
                    (q_pos + window + 1).min(valid_n),
                )
            } else {
                (0, valid_n)
            };
            let q_base = (b * l_sz + q_pos) * (3 * d);
            for h in 0..h_cnt {
                let q_vec = &qkv[q_base + h * dh..q_base + (h + 1) * dh];
                let mut m_max = f32::NEG_INFINITY;
                for (k_pos, score_slot) in scores.iter_mut().enumerate().take(k_hi).skip(k_lo) {
                    let k_base = (b * l_sz + k_pos) * (3 * d) + d + h * dh;
                    let k_vec = &qkv[k_base..k_base + dh];
                    let mut dot = 0.0f32;
                    for j in 0..dh {
                        dot += q_vec[j] * k_vec[j];
                    }
                    let s = dot * scale;
                    *score_slot = s;
                    m_max = m_max.max(s);
                }
                let mut sum_e = 0.0f32;
                for score_slot in scores.iter_mut().take(k_hi).skip(k_lo) {
                    *score_slot = (*score_slot - m_max).exp();
                    sum_e += *score_slot;
                }
                let o_vec = &mut out_row[h * dh..(h + 1) * dh];
                o_vec.fill(0.0);
                if sum_e > 0.0 {
                    let inv = 1.0 / sum_e;
                    for (k_pos, &weight) in scores.iter().enumerate().take(k_hi).skip(k_lo) {
                        let w = weight * inv;
                        let v_base = (b * l_sz + k_pos) * (3 * d) + 2 * d + h * dh;
                        let v_vec = &qkv[v_base..v_base + dh];
                        for j in 0..dh {
                            o_vec[j] += w * v_vec[j];
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sdpa_selective(
    q_sel: &[f32],
    kv_all: &[f32],
    lens: &[i32],
    b_sz: usize,
    s_cnt: usize,
    l_sz: usize,
    h_cnt: usize,
    dh: usize,
    out_sel: &mut [f32],
) {
    let d = h_cnt * dh;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let mut scores = vec![0.0f32; l_sz];

    for b in 0..b_sz {
        let valid_n = (lens[b].max(1) as usize).min(l_sz);
        for s_idx in 0..s_cnt {
            let q_base = (b * s_cnt + s_idx) * d;
            let o_row = &mut out_sel[q_base..q_base + d];
            for h in 0..h_cnt {
                let q_vec = &q_sel[q_base + h * dh..q_base + (h + 1) * dh];
                let mut m_max = f32::NEG_INFINITY;
                for (k_pos, score_slot) in scores.iter_mut().enumerate().take(valid_n) {
                    let k_base = (b * l_sz + k_pos) * (2 * d) + h * dh;
                    let k_vec = &kv_all[k_base..k_base + dh];
                    let mut dot = 0.0f32;
                    for j in 0..dh {
                        dot += q_vec[j] * k_vec[j];
                    }
                    let sc = dot * scale;
                    *score_slot = sc;
                    m_max = m_max.max(sc);
                }
                let mut sum_e = 0.0f32;
                for score_slot in scores.iter_mut().take(valid_n) {
                    *score_slot = (*score_slot - m_max).exp();
                    sum_e += *score_slot;
                }
                let o_vec = &mut o_row[h * dh..(h + 1) * dh];
                o_vec.fill(0.0);
                if sum_e > 0.0 {
                    let inv = 1.0 / sum_e;
                    for (k_pos, &weight) in scores.iter().enumerate().take(valid_n) {
                        let w = weight * inv;
                        let v_base = (b * l_sz + k_pos) * (2 * d) + d + h * dh;
                        let v_vec = &kv_all[v_base..v_base + dh];
                        for j in 0..dh {
                            o_vec[j] += w * v_vec[j];
                        }
                    }
                }
            }
        }
    }
}
