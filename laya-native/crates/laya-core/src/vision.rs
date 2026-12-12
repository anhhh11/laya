//! Native zero-Python Multimodal Vision core for Laya (`SmolVLM-201M` / `Idefics3` architecture):
//! - Checkpoint config parsing (`vlm_agent_config.json` + `backbone/config.json`)
//! - Pure-Rust image decoding (PNG, JPEG, WebP, GIF, BMP from raw bytes, data URIs, base64)
//! - Exact 1-step separable composed Lanczos-3 resize (`H×W -> 2048 -> 512`) -> `[1024, 768]` patches
//! - SmolVLM terminator prompt construction with exact 48-token option budgets & `option_span`
//! - SafeTensors loading for SigLIP-B/16 + 4× Pixel-Shuffle Connector + SmolLM2 GQA + Decision Head
//! - Shared `VisionBackend` trait & `VisionModelRunner` emitting the exact `/v1/systemone` wire schema.

use crate::answers::{PredictOptions, decode_question_answer};
use crate::config::{LangTemperatureEntry, clamp_temperature, temp_bucket};
use crate::error::{LayaError, Result};
use crate::lora::{LoraConfigJson, LoraLinearDelta};
use crate::sequence::{PythonJson, Question, QuestionSet, QuestionType};
use crate::weights::{
    ActHeadWeights, DecisionHeadLayerWeights, RawTensorWrite, SafeTensorsArchive, ScorerWeights,
    TensorDtype, write_safetensors_bytes,
};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

pub const DEFAULT_VISION_MAX_BYTES: usize = 20 * 1024 * 1024;
const LANCZOS_STAGE1: usize = 2048;

// ---------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionTowerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub patch_size: usize,
    pub image_size: usize,
    pub layer_norm_eps: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionTextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub vocab_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionCheckpointConfig {
    pub name: String,
    pub vision: VisionTowerConfig,
    pub text: VisionTextConfig,
    pub image_token_id: u32,
    pub pad_token_id: u32,
    pub scale_factor: usize,
    pub image_seq_len: usize,
    pub head_layers: usize,
    pub n_act: usize,
    pub max_len: usize,
    pub head_max_len: usize,
    pub option_attention: String,
    pub readout: String,
    pub temperature: [f64; 3],
    pub temperature_by_options: HashMap<String, f64>,
}

impl VisionCheckpointConfig {
    pub fn temperature_for(&self, qtype: QuestionType, opt_count: usize) -> f64 {
        let bucket = temp_bucket(qtype, opt_count);
        if let Some(&t) = self.temperature_by_options.get(&bucket) {
            return clamp_temperature(t);
        }
        clamp_temperature(self.temperature[qtype as usize])
    }

    pub fn patches_per_side(&self) -> usize {
        self.vision.image_size / self.vision.patch_size
    }

    pub fn num_patches(&self) -> usize {
        let s = self.patches_per_side();
        s * s
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let agent_path = dir.join("vlm_agent_config.json");
        let backbone_path = dir.join("backbone").join("config.json");
        let agent_json: Value = serde_json::from_str(&std::fs::read_to_string(&agent_path)?)
            .map_err(|e| LayaError::Config(format!("parse {}: {e}", agent_path.display())))?;
        let bb_json: Value = serde_json::from_str(&std::fs::read_to_string(&backbone_path)?)
            .map_err(|e| LayaError::Config(format!("parse {}: {e}", backbone_path.display())))?;
        let name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("vision")
            .to_string();
        Self::from_json_values(&name, &agent_json, &bb_json)
    }

    pub fn from_json_values(name: &str, agent: &Value, bb: &Value) -> Result<Self> {
        let vc = bb
            .get("vision_config")
            .ok_or_else(|| LayaError::Config("backbone/config.json missing vision_config".into()))?;
        let tc = bb
            .get("text_config")
            .ok_or_else(|| LayaError::Config("backbone/config.json missing text_config".into()))?;

        let image_size = agent
            .get("image_size")
            .and_then(Value::as_u64)
            .or_else(|| vc.get("image_size").and_then(Value::as_u64))
            .unwrap_or(512) as usize;
        let patch_size = vc.get("patch_size").and_then(Value::as_u64).unwrap_or(16) as usize;
        let scale_factor = bb.get("scale_factor").and_then(Value::as_u64).unwrap_or(4) as usize;
        let grid = image_size / patch_size;
        let image_seq_len = (grid * grid) / (scale_factor * scale_factor);

        let vision = VisionTowerConfig {
            hidden_size: vc.get("hidden_size").and_then(Value::as_u64).unwrap_or(768) as usize,
            intermediate_size: vc
                .get("intermediate_size")
                .and_then(Value::as_u64)
                .unwrap_or(3072) as usize,
            num_hidden_layers: vc
                .get("num_hidden_layers")
                .and_then(Value::as_u64)
                .unwrap_or(12) as usize,
            num_attention_heads: vc
                .get("num_attention_heads")
                .and_then(Value::as_u64)
                .unwrap_or(12) as usize,
            patch_size,
            image_size,
            layer_norm_eps: vc
                .get("layer_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(1e-6) as f32,
        };

        let text_hidden = tc.get("hidden_size").and_then(Value::as_u64).unwrap_or(576) as usize;
        let num_heads = tc
            .get("num_attention_heads")
            .and_then(Value::as_u64)
            .unwrap_or(9) as usize;
        let head_dim = tc
            .get("head_dim")
            .and_then(Value::as_u64)
            .unwrap_or((text_hidden / num_heads) as u64) as usize;
        let rope_theta = tc
            .get("rope_theta")
            .and_then(Value::as_f64)
            .or_else(|| {
                tc.get("rope_parameters")
                    .and_then(|rp| rp.get("rope_theta"))
                    .and_then(Value::as_f64)
            })
            .unwrap_or(100_000.0);

        let text = VisionTextConfig {
            hidden_size: text_hidden,
            intermediate_size: tc
                .get("intermediate_size")
                .and_then(Value::as_u64)
                .unwrap_or(1536) as usize,
            num_hidden_layers: tc
                .get("num_hidden_layers")
                .and_then(Value::as_u64)
                .unwrap_or(20) as usize,
            num_attention_heads: num_heads,
            num_key_value_heads: tc
                .get("num_key_value_heads")
                .and_then(Value::as_u64)
                .unwrap_or(3) as usize,
            head_dim,
            rms_norm_eps: tc
                .get("rms_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(1e-5) as f32,
            rope_theta,
            vocab_size: tc
                .get("vocab_size")
                .or_else(|| bb.get("vocab_size"))
                .and_then(Value::as_u64)
                .unwrap_or(49280) as usize,
        };

        let mut temperature = [1.0f64; 3];
        if let Some(arr) = agent.get("temperature").and_then(Value::as_array) {
            for (i, v) in arr.iter().take(3).enumerate() {
                if let Some(f) = v.as_f64() {
                    temperature[i] = clamp_temperature(f);
                }
            }
        }
        let mut temperature_by_options = HashMap::new();
        if let Some(obj) = agent
            .get("temperature_by_options")
            .and_then(Value::as_object)
        {
            for (k, v) in obj {
                if let Some(f) = v.as_f64() {
                    temperature_by_options.insert(k.clone(), clamp_temperature(f));
                }
            }
        }

        let raw_opt_attn = agent
            .get("option_attention")
            .and_then(Value::as_str)
            .unwrap_or("block");
        let option_attention = if raw_opt_attn == "bidirectional" {
            "block".to_string()
        } else {
            raw_opt_attn.to_string()
        };

        Ok(Self {
            name: name.to_string(),
            vision,
            text,
            image_token_id: bb
                .get("image_token_id")
                .and_then(Value::as_u64)
                .unwrap_or(49190) as u32,
            pad_token_id: tc
                .get("pad_token_id")
                .or_else(|| bb.get("pad_token_id"))
                .and_then(Value::as_u64)
                .unwrap_or(2) as u32,
            scale_factor,
            image_seq_len,
            head_layers: agent
                .get("head_layers")
                .and_then(Value::as_u64)
                .unwrap_or(2) as usize,
            n_act: agent.get("n_act").and_then(Value::as_u64).unwrap_or(2) as usize,
            max_len: agent.get("max_len").and_then(Value::as_u64).unwrap_or(1024) as usize,
            head_max_len: agent
                .get("head_max_len")
                .and_then(Value::as_u64)
                .unwrap_or(256) as usize,
            option_attention,
            readout: agent
                .get("readout")
                .and_then(Value::as_str)
                .unwrap_or("terminator")
                .to_string(),
            temperature,
            temperature_by_options,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Image Decoding & Exact Composed Lanczos-3 Preprocessing
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    /// Interleaved RGB `u8` pixels (`height * width * 3`).
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageRef {
    Url(String),
    Inline(String),
}

pub fn decode_image_bytes(raw: &[u8]) -> Result<RgbImage> {
    if raw.len() > DEFAULT_VISION_MAX_BYTES {
        return Err(LayaError::InvalidQuestion(format!(
            "image payload exceeds maximum size ({} bytes)",
            DEFAULT_VISION_MAX_BYTES
        )));
    }
    let dyn_img = image::load_from_memory(raw)
        .map_err(|e| LayaError::InvalidQuestion(format!("failed to decode image bytes: {e}")))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(RgbImage {
        width: w as usize,
        height: h as usize,
        data: rgb.into_raw(),
    })
}

/// Decode `data:image/...;base64,...` URI or raw base64 string into an `RgbImage`.
pub fn decode_image_inline(raw_str: &str) -> Result<RgbImage> {
    let s = raw_str.trim();
    if s.is_empty() {
        return Err(LayaError::InvalidQuestion("image string must not be empty".into()));
    }
    let b64 = if s.starts_with("data:") {
        let Some(comma) = s.find(',') else {
            return Err(LayaError::InvalidQuestion(
                "data URI image is missing ',' separator".into(),
            ));
        };
        if !s[..comma].to_ascii_lowercase().contains(";base64") {
            return Err(LayaError::InvalidQuestion(
                "data URI image must use ';base64,' encoding".into(),
            ));
        }
        &s[comma + 1..]
    } else {
        s
    };

    let compact: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(compact.as_bytes())
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(compact.as_bytes()))
        .map_err(|e| LayaError::InvalidQuestion(format!("invalid base64 image: {e}")))?;
    decode_image_bytes(&bytes)
}

fn classify_image_value(v: &Value) -> Result<ImageRef> {
    let s = v.as_str().ok_or_else(|| {
        LayaError::InvalidQuestion(
            "image entry must be a string (http(s):// URL, data:image/...;base64,... URI, or base64)".into(),
        )
    })?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(LayaError::InvalidQuestion("image string must not be empty".into()));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        Ok(ImageRef::Url(trimmed.to_string()))
    } else {
        Ok(ImageRef::Inline(trimmed.to_string()))
    }
}

/// Extract `(image_refs, remaining_text)` from a `/v1/systemone` state + optional top-level `image`/`images`.
pub fn extract_vision_refs(
    state: Option<&Value>,
    top_image: Option<&Value>,
    top_images: Option<&Value>,
) -> Result<(Vec<ImageRef>, String)> {
    let mut refs = Vec::new();
    if let Some(im) = top_image.filter(|v| !v.is_null()) {
        refs.push(classify_image_value(im)?);
    }
    if let Some(arr) = top_images.and_then(Value::as_array) {
        for im in arr {
            if !im.is_null() {
                refs.push(classify_image_value(im)?);
            }
        }
    }

    let text = match state {
        None | Some(Value::Null) => String::new(),
        Some(Value::Object(map)) => {
            if let Some(im) = map.get("image").filter(|v| !v.is_null()) {
                refs.push(classify_image_value(im)?);
            }
            if let Some(arr) = map.get("images").and_then(Value::as_array) {
                for im in arr {
                    if !im.is_null() {
                        refs.push(classify_image_value(im)?);
                    }
                }
            }
            let mut rest = Map::new();
            for (k, v) in map {
                if k != "image" && k != "images" {
                    rest.insert(k.clone(), v.clone());
                }
            }
            if rest.is_empty() {
                String::new()
            } else if rest.len() == 1
                && let Some(Value::String(t)) = rest.get("text")
            {
                t.clone()
            } else {
                PythonJson::state(&Value::Object(rest))
            }
        }
        Some(other) => PythonJson::state(other),
    };
    Ok((refs, text))
}

#[inline]
fn sinc_f64(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

#[inline]
fn lanczos3_f64(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        1.0
    } else if ax < 3.0 {
        sinc_f64(ax) * sinc_f64(ax / 3.0)
    } else {
        0.0
    }
}

/// Sparse banded row `[lo..lo + coeffs.len()]` of a separable Lanczos-3 resampling matrix.
struct SparseAxisWeights {
    rows: Vec<(usize, Vec<f64>)>,
}

/// Sparse banded `[n_out, n_in]` antialiased Lanczos-3 matrix matching `laya/vlm_preprocess.py`.
fn axis_weights_sparse_f64(n_in: usize, n_out: usize) -> SparseAxisWeights {
    let mut rows = Vec::with_capacity(n_out);
    if n_in == n_out {
        for i in 0..n_in {
            rows.push((i, vec![1.0f64]));
        }
        return SparseAxisWeights { rows };
    }
    let scale = (n_in as f64) / (n_out as f64);
    let stretch = scale.max(1.0);
    let support = 3.0 * stretch;
    let span = (support.ceil() as usize) * 2 + 2;

    for i in 0..n_out {
        let centre = ((i as f64) + 0.5) * scale;
        let lo = (centre - support + 0.5).floor().max(0.0) as usize;
        let hi = (lo + span).min(n_in);
        let len = hi.saturating_sub(lo);
        let mut coeffs = vec![0.0f64; len];
        let mut sum = 0.0f64;
        for (k, slot) in coeffs.iter_mut().enumerate() {
            let idx = lo + k;
            let w = lanczos3_f64((((idx as f64) + 0.5) - centre) / stretch);
            *slot = w;
            sum += w;
        }
        if sum.abs() > 1e-12 {
            let inv = 1.0 / sum;
            for v in coeffs.iter_mut() {
                *v *= inv;
            }
        }
        // Trim exact leading/trailing zeros
        let first_nz = coeffs.iter().position(|&v| v != 0.0).unwrap_or(coeffs.len());
        let last_nz = coeffs
            .iter()
            .rposition(|&v| v != 0.0)
            .map(|p| p + 1)
            .unwrap_or(first_nz);
        rows.push((lo + first_nz, coeffs[first_nz..last_nz].to_vec()));
    }
    SparseAxisWeights { rows }
}

/// Composed sparse banded `[n_out, n_in]` Lanczos-3 rows (`W2 @ W1`), cached by `(n_in, n_stage1, n_out)`.
type SparseAxisF32 = Vec<(usize, Vec<f32>)>;

fn composed_lanczos_sparse(n_in: usize, n_stage1: usize, n_out: usize) -> Arc<SparseAxisF32> {
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize, usize), Arc<SparseAxisF32>>>> =
        OnceLock::new();
    let key = (n_in, n_stage1, n_out);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(&key)
    {
        return Arc::clone(hit);
    }

    let w1 = axis_weights_sparse_f64(n_in, n_stage1);
    let w2 = axis_weights_sparse_f64(n_stage1, n_out);
    let mut composed = Vec::with_capacity(n_out);
    let mut accum = vec![0.0f32; n_in];

    for (lo2, c2) in &w2.rows {
        let mut min_col = n_in;
        let mut max_col = 0usize;
        for (k2, &av) in c2.iter().enumerate() {
            if av == 0.0 {
                continue;
            }
            let (lo1, c1) = &w1.rows[lo2 + k2];
            if c1.is_empty() {
                continue;
            }
            if *lo1 < min_col {
                min_col = *lo1;
            }
            let end1 = *lo1 + c1.len();
            if end1 > max_col {
                max_col = end1;
            }
            for (k1, &bv) in c1.iter().enumerate() {
                accum[*lo1 + k1] += (av * bv) as f32;
            }
        }
        if min_col < max_col {
            let slice = accum[min_col..max_col].to_vec();
            accum[min_col..max_col].fill(0.0);
            composed.push((min_col, slice));
        } else {
            composed.push((0, Vec::new()));
        }
    }

    let arc = Arc::new(composed);
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 64 {
            guard.clear();
        }
        guard.insert(key, Arc::clone(&arc));
    }
    arc
}

/// Compact GPU-uploadable sparse banded Lanczos-3 table for one axis (`[S, N_in]`).
#[derive(Debug, Clone)]
pub struct SparseLanczosTable {
    pub row_lo: Vec<i32>,
    pub row_len: Vec<i32>,
    pub row_off: Vec<i32>,
    pub weights: Vec<f32>,
}

fn flatten_sparse_axis(rows: &SparseAxisF32) -> SparseLanczosTable {
    let mut row_lo = Vec::with_capacity(rows.len());
    let mut row_len = Vec::with_capacity(rows.len());
    let mut row_off = Vec::with_capacity(rows.len());
    let mut weights = Vec::new();
    for (lo, coeffs) in rows {
        row_lo.push(*lo as i32);
        row_len.push(coeffs.len() as i32);
        row_off.push(weights.len() as i32);
        weights.extend_from_slice(coeffs);
    }
    SparseLanczosTable {
        row_lo,
        row_len,
        row_off,
        weights,
    }
}

/// Build (cached) sparse banded vertical & horizontal Lanczos-3 tables for GPU preprocessing.
pub fn build_lanczos_tables_for_image(
    height: usize,
    width: usize,
    image_size: usize,
) -> (SparseLanczosTable, SparseLanczosTable) {
    let (h1, w1) = if height >= width {
        (
            LANCZOS_STAGE1,
            (((width as f64) * (LANCZOS_STAGE1 as f64) / (height as f64)).round() as usize).max(1),
        )
    } else {
        (
            (((height as f64) * (LANCZOS_STAGE1 as f64) / (width as f64)).round() as usize).max(1),
            LANCZOS_STAGE1,
        )
    };
    let wh = composed_lanczos_sparse(height, h1, image_size);
    let ww = composed_lanczos_sparse(width, w1, image_size);
    (flatten_sparse_axis(&wh), flatten_sparse_axis(&ww))
}

/// Fast deterministic 64-bit content hash of an `RgbImage` (dimensions + RGB bytes) for GPU feature caching.
pub fn hash_rgb_image(img: &RgbImage) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x100000001b3);
    };
    mix(&mut h, img.width as u64);
    mix(&mut h, img.height as u64);
    let chunks = img.data.chunks_exact(8);
    let rem = chunks.remainder();
    for ch in chunks {
        mix(&mut h, u64::from_le_bytes(ch.try_into().unwrap()));
    }
    for &b in rem {
        mix(&mut h, b as u64);
    }
    h
}

/// Exact composed Lanczos-3 resize (`H×W -> 2048 -> image_size`), normalization `(v - 127.5) / 127.5`,
/// and patch unfolding into `[num_patches, 3 * patch_size * patch_size]` (`[1024, 768]`) ready for
/// a single GEMM with `patch_embedding.weight`.
pub fn preprocess_image_to_patches(
    img: &RgbImage,
    image_size: usize,
    patch_size: usize,
) -> Vec<f32> {
    let h = img.height;
    let w = img.width;
    let (h1, w1) = if h >= w {
        (
            LANCZOS_STAGE1,
            (((w as f64) * (LANCZOS_STAGE1 as f64) / (h as f64)).round() as usize).max(1),
        )
    } else {
        (
            (((h as f64) * (LANCZOS_STAGE1 as f64) / (w as f64)).round() as usize).max(1),
            LANCZOS_STAGE1,
        )
    };

    let wh = composed_lanczos_sparse(h, h1, image_size); // [S, H] sparse banded
    let ww = composed_lanczos_sparse(w, w1, image_size); // [S, W] sparse banded

    // Interleaved RGB separable resize: compute all 3 channels in a single cache-hot pass!
    let s = image_size;
    let mut tmp = vec![0.0f32; s * w * 3];
    for (i, (lo_h, coeffs_h)) in wh.iter().enumerate() {
        let tmp_row = &mut tmp[i * w * 3..(i + 1) * w * 3];
        for (k, &coeff) in coeffs_h.iter().enumerate() {
            if coeff == 0.0 {
                continue;
            }
            let src_row = &img.data[(*lo_h + k) * w * 3..(*lo_h + k + 1) * w * 3];
            for (dst_px, &src_px) in tmp_row.iter_mut().zip(src_row.iter()) {
                *dst_px += coeff * (src_px as f32);
            }
        }
    }

    let mut norm_chw = vec![0.0f32; 3 * s * s];
    let plane = s * s;
    let inv_1275 = 1.0f32 / 127.5f32;
    for i in 0..s {
        let tmp_row = &tmp[i * w * 3..(i + 1) * w * 3];
        let dst_r0 = i * s;
        let dst_g0 = plane + i * s;
        let dst_b0 = 2 * plane + i * s;
        for (j, (lo_w, coeffs_w)) in ww.iter().enumerate() {
            let mut acc_r = 0.0f32;
            let mut acc_g = 0.0f32;
            let mut acc_b = 0.0f32;
            let mut src_idx = (*lo_w) * 3;
            for &coeff in coeffs_w {
                acc_r += tmp_row[src_idx] * coeff;
                acc_g += tmp_row[src_idx + 1] * coeff;
                acc_b += tmp_row[src_idx + 2] * coeff;
                src_idx += 3;
            }
            norm_chw[dst_r0 + j] = (acc_r.round_ties_even().clamp(0.0, 255.0) - 127.5) * inv_1275;
            norm_chw[dst_g0 + j] = (acc_g.round_ties_even().clamp(0.0, 255.0) - 127.5) * inv_1275;
            norm_chw[dst_b0 + j] = (acc_b.round_ties_even().clamp(0.0, 255.0) - 127.5) * inv_1275;
        }
    }

    // Unfold into Conv2d patches: [grid * grid, 3 * patch_size * patch_size]
    let grid = s / patch_size;
    let patch_dim = 3 * patch_size * patch_size;
    let mut patches = vec![0.0f32; grid * grid * patch_dim];
    for py in 0..grid {
        for px in 0..grid {
            let p_idx = py * grid + px;
            let dst = &mut patches[p_idx * patch_dim..(p_idx + 1) * patch_dim];
            let mut off = 0usize;
            for c in 0..3 {
                let c_base = c * s * s;
                for ky in 0..patch_size {
                    let row_base = c_base + (py * patch_size + ky) * s + (px * patch_size);
                    dst[off..off + patch_size].copy_from_slice(&norm_chw[row_base..row_base + patch_size]);
                    off += patch_size;
                }
            }
        }
    }
    patches
}

/// Deterministic 320×240 synthetic scene (blue sky, green grass, yellow sun, red ball) matching
/// `tests/fixtures/laya_vision_smolvlm201m_golden.json` for golden parity verification.
pub fn make_synthetic_golden_scene() -> RgbImage {
    let w = 320usize;
    let h = 240usize;
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let dx_b = x as isize - 150;
            let dy_b = y as isize - 170;
            let dx_s = x as isize - 257;
            let dy_s = y as isize - 47;
            let (r, g, b) = if dx_b * dx_b + dy_b * dy_b <= 30 * 30 {
                (220u8, 35u8, 35u8)
            } else if dx_s * dx_s + dy_s * dy_s <= 27 * 27 {
                (255u8, 230u8, 60u8)
            } else if y >= 150 {
                (45u8, 160u8, 55u8)
            } else {
                (110u8, 185u8, 250u8)
            };
            data.push(r);
            data.push(g);
            data.push(b);
        }
    }
    RgbImage {
        width: w,
        height: h,
        data,
    }
}

// ---------------------------------------------------------------------------------------------
// SmolVLM Sequence Builder & Tokenizer
// ---------------------------------------------------------------------------------------------

pub struct VisionTokenizer {
    inner: Tokenizer,
    newline_id: u32,
}

impl VisionTokenizer {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("processor").join("tokenizer.json");
        let p = if p.is_file() {
            p
        } else {
            dir.join("tokenizer.json")
        };
        let inner = Tokenizer::from_file(&p)
            .map_err(|e| LayaError::Tokenizer(format!("load {}: {e}", p.display())))?;
        Self::from_tokenizer(inner)
    }

    pub fn from_tokenizer(inner: Tokenizer) -> Result<Self> {
        let nl = inner
            .encode("\n", false)
            .map_err(|e| LayaError::Tokenizer(e.to_string()))?;
        let ids = nl.get_ids();
        if ids.len() != 1 {
            return Err(LayaError::Tokenizer(format!(
                "expected single newline token id, got {:?}",
                ids
            )));
        }
        Ok(Self {
            inner,
            newline_id: ids[0],
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| LayaError::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn newline_id(&self) -> u32 {
        self.newline_id
    }
}

#[derive(Debug, Clone)]
pub struct BuiltVisionSequence {
    pub ids: Vec<u32>,
    pub markers: Vec<usize>,
    pub option_span: (usize, usize),
    pub qtype: QuestionType,
}

fn render_vlm_options(q: &Question) -> Vec<String> {
    match q {
        Question::Choice { options, .. } => options
            .iter()
            .map(|(label, desc)| {
                if desc.is_null() || matches!(desc, Value::String(s) if s.is_empty()) {
                    label.clone()
                } else {
                    format!("{label}: {}", PythonJson::criterion(desc))
                }
            })
            .collect(),
        Question::Score { levels, .. } => levels
            .iter()
            .enumerate()
            .map(|(i, lv)| format!("level {i}: {}", PythonJson::criterion(lv)))
            .collect(),
        Question::Noul {
            if_false, if_true, ..
        } => {
            let f_desc = if if_false.is_null() || matches!(if_false, Value::String(s) if s.is_empty()) {
                "no, the statement does not hold".to_string()
            } else {
                PythonJson::criterion(if_false)
            };
            let t_desc = if if_true.is_null() || matches!(if_true, Value::String(s) if s.is_empty()) {
                "yes, the statement holds".to_string()
            } else {
                PythonJson::criterion(if_true)
            };
            vec![format!("false: {f_desc}"), format!("true: {t_desc}")]
        }
    }
}

pub fn build_vlm_prefix_ids(
    tok: &VisionTokenizer,
    n_images: usize,
    image_seq_len: usize,
) -> Result<Vec<u32>> {
    let mut prompt = String::from("<|im_start|>User:");
    if n_images > 0 {
        let mut block = String::with_capacity(64 + image_seq_len * 7);
        block.push_str("<fake_token_around_image><global-img>");
        for _ in 0..image_seq_len {
            block.push_str("<image>");
        }
        block.push_str("<fake_token_around_image>");
        for _ in 0..n_images {
            prompt.push_str(&block);
        }
    }
    tok.encode(&prompt)
}

pub fn build_vlm_sequence(
    tok: &VisionTokenizer,
    prefix_ids: &[u32],
    state_text: &str,
    q: &Question,
    max_len: usize,
    head_max_len: usize,
) -> Result<BuiltVisionSequence> {
    let end_id = tok.newline_id();
    let opts = render_vlm_options(q);
    let mut opt_ids: Vec<Vec<u32>> = Vec::with_capacity(opts.len());
    for opt in &opts {
        let clean = opt.replace('\n', " ");
        let mut ids = tok.encode(&format!("- {clean}"))?;
        if ids.len() > 48 {
            ids.truncate(48);
        }
        opt_ids.push(ids);
    }

    let ins_str = PythonJson::criterion(q.instructions()).replace("<end_of_utterance>", " ");
    let q_hdr = format!(
        "\n{} question: {}<end_of_utterance>\nAssistant: Options:\n",
        q.question_type().as_str(),
        ins_str
    );
    let mut head_ids = tok.encode(&q_hdr)?;

    let mut opt_total: usize = opt_ids.iter().map(|o| o.len() + 1).sum();
    let mut opt_budget: isize = (head_max_len as isize) - (opt_total as isize);
    if opt_budget < 16 {
        let per = (((head_max_len.saturating_sub(16)) / opts.len().max(1)).saturating_sub(1)).max(4);
        for o in &mut opt_ids {
            if o.len() > per {
                o.truncate(per);
            }
        }
        opt_total = opt_ids.iter().map(|o| o.len() + 1).sum();
        opt_budget = (head_max_len as isize) - (opt_total as isize);
    }
    let keep_head = opt_budget.max(8) as usize;
    if head_ids.len() > keep_head {
        let half = keep_head / 2;
        let right = keep_head - half;
        let mut trimmed = Vec::with_capacity(keep_head);
        trimmed.extend_from_slice(&head_ids[..half]);
        trimmed.extend_from_slice(&head_ids[head_ids.len() - right..]);
        head_ids = trimmed;
    }

    let mut tail = head_ids;
    let span_start = tail.len();
    let mut markers = Vec::with_capacity(opt_ids.len());
    for o in &opt_ids {
        tail.extend_from_slice(o);
        tail.push(end_id);
        markers.push(tail.len() - 1);
    }
    let span_end = tail.len();

    if prefix_ids.len() + tail.len() > max_len {
        return Err(LayaError::InvalidQuestion(format!(
            "question + options + images ({}) exceed max_len={max_len}",
            prefix_ids.len() + tail.len()
        )));
    }
    let room = max_len - prefix_ids.len() - tail.len();
    let mut st = if state_text.is_empty() {
        Vec::new()
    } else {
        tok.encode(state_text)?
    };
    if st.len() > room {
        st.truncate(room);
    }

    let off = prefix_ids.len() + st.len();
    let mut ids = Vec::with_capacity(off + tail.len());
    ids.extend_from_slice(prefix_ids);
    ids.extend_from_slice(&st);
    ids.extend_from_slice(&tail);

    Ok(BuiltVisionSequence {
        ids,
        markers: markers.into_iter().map(|m| m + off).collect(),
        option_span: (span_start + off, span_end + off),
        qtype: q.question_type(),
    })
}

// ---------------------------------------------------------------------------------------------
// Weights (Loaded from `model.safetensors`)
// ---------------------------------------------------------------------------------------------

pub struct SiglipLayerWeights {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub q_w: Vec<f32>,
    pub q_b: Vec<f32>,
    pub k_w: Vec<f32>,
    pub k_b: Vec<f32>,
    pub v_w: Vec<f32>,
    pub v_b: Vec<f32>,
    pub o_w: Vec<f32>,
    pub o_b: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

pub struct LlamaLayerWeights {
    pub in_norm_w: Vec<f32>,
    pub q_w: Vec<f32>,
    pub k_w: Vec<f32>,
    pub v_w: Vec<f32>,
    pub o_w: Vec<f32>,
    pub post_norm_w: Vec<f32>,
    pub gate_w: Vec<f32>,
    pub up_w: Vec<f32>,
    pub down_w: Vec<f32>,
}

pub struct VisionWeights {
    pub cfg: VisionCheckpointConfig,
    // Vision tower
    pub patch_emb_w: Vec<f32>, // [768, 768] (flattened [768, 3, 16, 16])
    pub patch_emb_b: Vec<f32>, // [768]
    pub pos_emb: Vec<f32>,     // [1024, 768]
    pub vision_layers: Vec<SiglipLayerWeights>,
    pub vision_post_ln_w: Vec<f32>,
    pub vision_post_ln_b: Vec<f32>,
    // Connector
    pub connector_proj_w: Vec<f32>, // [576, 12288]
    // Text tower (SmolLM2)
    pub embed_tokens: Vec<f32>, // [49280, 576]
    pub text_layers: Vec<LlamaLayerWeights>,
    pub text_final_norm_w: Vec<f32>, // [576]
    // Decision head (shared layout with text Laya)
    pub type_emb: Vec<f32>, // [3, 576]
    pub head_layers: Vec<DecisionHeadLayerWeights>,
    pub scorer: ScorerWeights,
    pub act_head: ActHeadWeights,
}

impl VisionWeights {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let cfg = VisionCheckpointConfig::from_dir(dir)?;
        let st_path = dir.join("model.safetensors");
        let st = SafeTensorsArchive::open_mmap(&st_path)?;

        let req = |name: &str| -> Result<Vec<f32>> { st.read_f32(name) };

        let patch_emb_w = req("encoder.vision_model.embeddings.patch_embedding.weight")?;
        let patch_emb_b = req("encoder.vision_model.embeddings.patch_embedding.bias")?;
        let pos_emb = req("encoder.vision_model.embeddings.position_embedding.weight")?;

        let mut vision_layers = Vec::with_capacity(cfg.vision.num_hidden_layers);
        for i in 0..cfg.vision.num_hidden_layers {
            let p = format!("encoder.vision_model.encoder.layers.{i}");
            vision_layers.push(SiglipLayerWeights {
                ln1_w: req(&format!("{p}.layer_norm1.weight"))?,
                ln1_b: req(&format!("{p}.layer_norm1.bias"))?,
                q_w: req(&format!("{p}.self_attn.q_proj.weight"))?,
                q_b: req(&format!("{p}.self_attn.q_proj.bias"))?,
                k_w: req(&format!("{p}.self_attn.k_proj.weight"))?,
                k_b: req(&format!("{p}.self_attn.k_proj.bias"))?,
                v_w: req(&format!("{p}.self_attn.v_proj.weight"))?,
                v_b: req(&format!("{p}.self_attn.v_proj.bias"))?,
                o_w: req(&format!("{p}.self_attn.out_proj.weight"))?,
                o_b: req(&format!("{p}.self_attn.out_proj.bias"))?,
                ln2_w: req(&format!("{p}.layer_norm2.weight"))?,
                ln2_b: req(&format!("{p}.layer_norm2.bias"))?,
                fc1_w: req(&format!("{p}.mlp.fc1.weight"))?,
                fc1_b: req(&format!("{p}.mlp.fc1.bias"))?,
                fc2_w: req(&format!("{p}.mlp.fc2.weight"))?,
                fc2_b: req(&format!("{p}.mlp.fc2.bias"))?,
            });
        }
        let vision_post_ln_w = req("encoder.vision_model.post_layernorm.weight")?;
        let vision_post_ln_b = req("encoder.vision_model.post_layernorm.bias")?;
        let connector_proj_w = req("encoder.connector.modality_projection.proj.weight")?;

        let embed_tokens = req("encoder.text_model.embed_tokens.weight")?;
        let mut text_layers = Vec::with_capacity(cfg.text.num_hidden_layers);
        for i in 0..cfg.text.num_hidden_layers {
            let p = format!("encoder.text_model.layers.{i}");
            text_layers.push(LlamaLayerWeights {
                in_norm_w: req(&format!("{p}.input_layernorm.weight"))?,
                q_w: req(&format!("{p}.self_attn.q_proj.weight"))?,
                k_w: req(&format!("{p}.self_attn.k_proj.weight"))?,
                v_w: req(&format!("{p}.self_attn.v_proj.weight"))?,
                o_w: req(&format!("{p}.self_attn.o_proj.weight"))?,
                post_norm_w: req(&format!("{p}.post_attention_layernorm.weight"))?,
                gate_w: req(&format!("{p}.mlp.gate_proj.weight"))?,
                up_w: req(&format!("{p}.mlp.up_proj.weight"))?,
                down_w: req(&format!("{p}.mlp.down_proj.weight"))?,
            });
        }
        let text_final_norm_w = req("encoder.text_model.norm.weight")?;

        let type_emb = req("type_emb.weight")?;
        let d_t = cfg.text.hidden_size;
        let mut head_layers = Vec::with_capacity(cfg.head_layers);
        for i in 0..cfg.head_layers {
            let p = format!("head.layers.{i}");
            head_layers.push(DecisionHeadLayerWeights {
                layer_idx: i,
                norm1_w: req(&format!("{p}.norm1.weight"))?,
                norm1_b: req(&format!("{p}.norm1.bias"))?,
                in_proj_w: crate::weights::LinearWeight::from_archive(
                    &st,
                    &format!("{p}.self_attn.in_proj_weight"),
                )?,
                in_proj_b: req(&format!("{p}.self_attn.in_proj_bias"))?,
                out_proj_w: crate::weights::LinearWeight::from_archive(
                    &st,
                    &format!("{p}.self_attn.out_proj.weight"),
                )?,
                out_proj_b: req(&format!("{p}.self_attn.out_proj.bias"))?,
                norm2_w: req(&format!("{p}.norm2.weight"))?,
                norm2_b: req(&format!("{p}.norm2.bias"))?,
                linear1_w: crate::weights::LinearWeight::from_archive(
                    &st,
                    &format!("{p}.linear1.weight"),
                )?,
                linear1_b: req(&format!("{p}.linear1.bias"))?,
                linear2_w: crate::weights::LinearWeight::from_archive(
                    &st,
                    &format!("{p}.linear2.weight"),
                )?,
                linear2_b: req(&format!("{p}.linear2.bias"))?,
            });
        }

        let scorer_b2_vec = req("scorer.3.bias")?;
        let scorer = ScorerWeights {
            ln_w: req("scorer.0.weight")?,
            ln_b: req("scorer.0.bias")?,
            ln_eps: 1e-5,
            w1: crate::weights::LinearWeight::from_archive(&st, "scorer.1.weight")?,
            b1: req("scorer.1.bias")?,
            w2: req("scorer.3.weight")?,
            b2: scorer_b2_vec.first().copied().unwrap_or(0.0),
        };
        let act_w1 = crate::weights::LinearWeight::from_archive(&st, "act_head.0.weight")?;
        let act_head = ActHeadWeights {
            hidden_dim: act_w1.rows,
            num_actions: cfg.n_act,
            w1: act_w1,
            b1: req("act_head.0.bias")?,
            w2: req("act_head.2.weight")?,
            b2: req("act_head.2.bias")?,
        };
        let _ = d_t;

        Ok(Self {
            cfg,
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
            type_emb,
            head_layers,
            scorer,
            act_head,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Calibrated Vision Adapters (Calibration-Only Sidecar & Multi-LoRA for SmolVLM-201M)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct VisionSiglipLoraDeltas {
    pub q_proj: Option<LoraLinearDelta>,
    pub k_proj: Option<LoraLinearDelta>,
    pub v_proj: Option<LoraLinearDelta>,
    pub out_proj: Option<LoraLinearDelta>,
    pub fc1: Option<LoraLinearDelta>,
    pub fc2: Option<LoraLinearDelta>,
}

impl VisionSiglipLoraDeltas {
    pub fn is_empty(&self) -> bool {
        self.q_proj.is_none()
            && self.k_proj.is_none()
            && self.v_proj.is_none()
            && self.out_proj.is_none()
            && self.fc1.is_none()
            && self.fc2.is_none()
    }

    pub fn memory_bytes(&self) -> u64 {
        [
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.out_proj,
            &self.fc1,
            &self.fc2,
        ]
        .into_iter()
        .map(|o| o.as_ref().map_or(0, LoraLinearDelta::memory_bytes))
        .sum()
    }
}

#[derive(Debug, Clone, Default)]
pub struct VisionLlamaLoraDeltas {
    pub q_proj: Option<LoraLinearDelta>,
    pub k_proj: Option<LoraLinearDelta>,
    pub v_proj: Option<LoraLinearDelta>,
    pub o_proj: Option<LoraLinearDelta>,
    pub gate_proj: Option<LoraLinearDelta>,
    pub up_proj: Option<LoraLinearDelta>,
    pub down_proj: Option<LoraLinearDelta>,
}

impl VisionLlamaLoraDeltas {
    pub fn is_empty(&self) -> bool {
        self.q_proj.is_none()
            && self.k_proj.is_none()
            && self.v_proj.is_none()
            && self.o_proj.is_none()
            && self.gate_proj.is_none()
            && self.up_proj.is_none()
            && self.down_proj.is_none()
    }

    pub fn memory_bytes(&self) -> u64 {
        [
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ]
        .into_iter()
        .map(|o| o.as_ref().map_or(0, LoraLinearDelta::memory_bytes))
        .sum()
    }
}

#[derive(Debug, Clone)]
pub struct VisionAdapter {
    pub name: String,
    pub version: u64,
    pub rank: usize,
    pub alpha: f32,
    pub base_model: Option<String>,
    pub vision_layers: Vec<VisionSiglipLoraDeltas>,
    pub connector: Option<LoraLinearDelta>,
    pub text_layers: Vec<VisionLlamaLoraDeltas>,
    pub temperature_override: Option<[f64; 3]>,
    pub temperature_by_options_override: Option<HashMap<String, f64>>,
    pub lang_temperatures_override: HashMap<String, LangTemperatureEntry>,
}

fn parse_vision_adapter_cfg(
    cfg_json: Option<&str>,
) -> Result<(
    Option<usize>,
    Option<f32>,
    Option<String>,
    Option<[f64; 3]>,
    Option<HashMap<String, f64>>,
    HashMap<String, LangTemperatureEntry>,
)> {
    let Some(raw) = cfg_json.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((None, None, None, None, None, HashMap::new()));
    };
    let cfg: LoraConfigJson = serde_json::from_str(raw)
        .map_err(|e| LayaError::Adapter(format!("invalid vision adapter_config.json: {e}")))?;
    let temp_ov = cfg.temperature.map(|arr| {
        [
            clamp_temperature(arr[0]),
            clamp_temperature(arr[1]),
            clamp_temperature(arr[2]),
        ]
    });
    let tbo_ov = cfg.temperature_by_options.map(|m| {
        m.into_iter()
            .map(|(k, v)| (k, clamp_temperature(v)))
            .collect()
    });
    let mut lang_ov = HashMap::new();
    if let Some(lm) = cfg.lang_temperatures {
        for (lang, entry) in lm {
            let norm_lang = lang.trim().to_ascii_lowercase();
            if norm_lang.is_empty() {
                continue;
            }
            let lt = LangTemperatureEntry {
                temperature: entry.temperature.map(|arr| {
                    [
                        clamp_temperature(arr[0]),
                        clamp_temperature(arr[1]),
                        clamp_temperature(arr[2]),
                    ]
                }),
                temperature_by_options: entry
                    .temperature_by_options
                    .into_iter()
                    .map(|(k, v)| (k, clamp_temperature(v)))
                    .collect(),
            };
            lang_ov.insert(norm_lang, lt);
        }
    }
    Ok((
        cfg.r,
        cfg.lora_alpha,
        cfg.base_model_name_or_path,
        temp_ov,
        tbo_ov,
        lang_ov,
    ))
}

impl VisionAdapter {
    #[inline]
    pub fn is_calibration_only(&self) -> bool {
        self.connector.is_none()
            && self.vision_layers.iter().all(VisionSiglipLoraDeltas::is_empty)
            && self.text_layers.iter().all(VisionLlamaLoraDeltas::is_empty)
    }

    #[inline]
    pub fn has_vision_tower_deltas(&self) -> bool {
        self.connector.is_some()
            || self
                .vision_layers
                .iter()
                .any(|ly| !ly.is_empty())
    }

    pub fn memory_bytes(&self) -> u64 {
        let v: u64 = self
            .vision_layers
            .iter()
            .map(VisionSiglipLoraDeltas::memory_bytes)
            .sum();
        let c = self
            .connector
            .as_ref()
            .map_or(0, LoraLinearDelta::memory_bytes);
        let t: u64 = self
            .text_layers
            .iter()
            .map(VisionLlamaLoraDeltas::memory_bytes)
            .sum();
        v + c + t
    }

    /// Resolve per-adapter temperature override with upstream priority:
    /// `lang_temperatures[lang].temperature_by_options[bucket]` -> `lang_temperatures[lang].temperature[qtype]`
    /// -> `temperature_by_options[bucket]` -> `temperature[qtype]`.
    pub fn resolve_temperature(
        &self,
        qtype: QuestionType,
        option_count: usize,
        lang: Option<&str>,
    ) -> Option<f64> {
        let bucket = temp_bucket(qtype, option_count);
        if let Some(l) = lang {
            let code = l.trim().to_ascii_lowercase();
            let primary = code.split(['-', '_', '.']).next().unwrap_or("");
            for cand in [code.as_str(), primary] {
                if cand.is_empty() {
                    continue;
                }
                if let Some(lt) = self.lang_temperatures_override.get(cand) {
                    if let Some(&t) = lt.temperature_by_options.get(&bucket) {
                        return Some(t);
                    }
                    if let Some(arr) = lt.temperature {
                        return Some(arr[qtype as usize]);
                    }
                }
            }
        }
        if let Some(ref map) = self.temperature_by_options_override
            && let Some(&t) = map.get(&bucket)
        {
            return Some(t);
        }
        self.temperature_override.map(|arr| arr[qtype as usize])
    }

    /// Load a standalone calibration-only vision adapter from an `adapter_config.json` string.
    pub fn from_config_only(
        name: impl Into<String>,
        cfg_json: &str,
        version: u64,
    ) -> Result<Self> {
        let (r_opt, alpha_opt, base_model, temp_ov, tbo_ov, lang_ov) =
            parse_vision_adapter_cfg(Some(cfg_json))?;
        Ok(Self {
            name: name.into(),
            version,
            rank: r_opt.unwrap_or(0),
            alpha: alpha_opt.unwrap_or(0.0),
            base_model,
            vision_layers: Vec::new(),
            connector: None,
            text_layers: Vec::new(),
            temperature_override: temp_ov,
            temperature_by_options_override: tbo_ov,
            lang_temperatures_override: lang_ov,
        })
    }

    /// Load a vision LoRA + calibration adapter from raw SafeTensors bytes + optional JSON config.
    pub fn from_bytes(
        name: impl Into<String>,
        safetensors_bytes: Vec<u8>,
        cfg_json: Option<&str>,
        version: u64,
    ) -> Result<Self> {
        let archive = SafeTensorsArchive::from_bytes(safetensors_bytes)?;
        let meta_cfg = archive.metadata().get("adapter_config").map(String::as_str);
        let eff_cfg = cfg_json.or(meta_cfg);
        let (mut r_opt, mut alpha_opt, base_model, temp_ov, tbo_ov, lang_ov) =
            parse_vision_adapter_cfg(eff_cfg)?;

        if r_opt.is_none()
            && let Some(s) = archive.metadata().get("r").or_else(|| archive.metadata().get("lora_r"))
        {
            r_opt = s.parse::<usize>().ok();
        }
        if alpha_opt.is_none()
            && let Some(s) = archive
                .metadata()
                .get("lora_alpha")
                .or_else(|| archive.metadata().get("alpha"))
        {
            alpha_opt = s.parse::<f32>().ok();
        }

        // Collect all `*.lora_A*.weight` / `*.lora_B*.weight` pairs
        let mut pairs: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
        for tname in archive.tensor_names() {
            let norm = tname
                .strip_prefix("base_model.model.")
                .unwrap_or(tname);
            if let Some((prefix, _)) = norm.split_once(".lora_A.") {
                pairs.entry(prefix.to_string()).or_default().0 = Some(tname.to_string());
            } else if let Some((prefix, _)) = norm.split_once(".lora_B.") {
                pairs.entry(prefix.to_string()).or_default().1 = Some(tname.to_string());
            }
        }

        let mut inferred_rank = r_opt.unwrap_or(0);
        let mut vision_layers: Vec<VisionSiglipLoraDeltas> = Vec::new();
        let mut text_layers: Vec<VisionLlamaLoraDeltas> = Vec::new();
        let mut connector: Option<LoraLinearDelta> = None;

        for (prefix, (a_opt, b_opt)) in pairs {
            let (Some(a_name), Some(b_name)) = (a_opt, b_opt) else {
                return Err(LayaError::Adapter(format!(
                    "vision LoRA target '{prefix}' is missing lora_A or lora_B"
                )));
            };
            let a_info = archive.info(&a_name)?;
            let b_info = archive.info(&b_name)?;
            if a_info.shape.len() != 2 || b_info.shape.len() != 2 {
                return Err(LayaError::Adapter(format!(
                    "vision LoRA tensors for '{prefix}' must be 2D"
                )));
            }
            let rank = a_info.shape[0];
            let in_features = a_info.shape[1];
            let out_features = b_info.shape[0];
            if b_info.shape[1] != rank {
                return Err(LayaError::Adapter(format!(
                    "vision LoRA rank mismatch on '{prefix}': A={:?}, B={:?}",
                    a_info.shape, b_info.shape
                )));
            }
            if inferred_rank == 0 {
                inferred_rank = rank;
            }
            let eff_alpha = alpha_opt.unwrap_or(rank as f32);
            let delta = LoraLinearDelta {
                rank,
                in_features,
                out_features,
                scale: if rank > 0 { eff_alpha / (rank as f32) } else { 0.0 },
                lora_a: archive.read_f32(&a_name)?,
                lora_b: archive.read_f32(&b_name)?,
            };

            let clean = prefix.strip_prefix("encoder.").unwrap_or(&prefix);
            if let Some(rest) = clean.strip_prefix("text_model.layers.") {
                let mut parts = rest.splitn(2, '.');
                let idx = parts
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| {
                        LayaError::Adapter(format!("bad text_model layer index in '{prefix}'"))
                    })?;
                let target = parts.next().unwrap_or("");
                if text_layers.len() <= idx {
                    text_layers.resize_with(idx + 1, VisionLlamaLoraDeltas::default);
                }
                match target {
                    "self_attn.q_proj" => text_layers[idx].q_proj = Some(delta),
                    "self_attn.k_proj" => text_layers[idx].k_proj = Some(delta),
                    "self_attn.v_proj" => text_layers[idx].v_proj = Some(delta),
                    "self_attn.o_proj" => text_layers[idx].o_proj = Some(delta),
                    "mlp.gate_proj" => text_layers[idx].gate_proj = Some(delta),
                    "mlp.up_proj" => text_layers[idx].up_proj = Some(delta),
                    "mlp.down_proj" => text_layers[idx].down_proj = Some(delta),
                    other => {
                        return Err(LayaError::Adapter(format!(
                            "unsupported SmolLM2 LoRA target '{other}' in '{prefix}'"
                        )));
                    }
                }
            } else if let Some(rest) = clean.strip_prefix("vision_model.encoder.layers.") {
                let mut parts = rest.splitn(2, '.');
                let idx = parts
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| {
                        LayaError::Adapter(format!("bad vision_model layer index in '{prefix}'"))
                    })?;
                let target = parts.next().unwrap_or("");
                if vision_layers.len() <= idx {
                    vision_layers.resize_with(idx + 1, VisionSiglipLoraDeltas::default);
                }
                match target {
                    "self_attn.q_proj" => vision_layers[idx].q_proj = Some(delta),
                    "self_attn.k_proj" => vision_layers[idx].k_proj = Some(delta),
                    "self_attn.v_proj" => vision_layers[idx].v_proj = Some(delta),
                    "self_attn.out_proj" => vision_layers[idx].out_proj = Some(delta),
                    "mlp.fc1" => vision_layers[idx].fc1 = Some(delta),
                    "mlp.fc2" => vision_layers[idx].fc2 = Some(delta),
                    other => {
                        return Err(LayaError::Adapter(format!(
                            "unsupported SigLIP LoRA target '{other}' in '{prefix}'"
                        )));
                    }
                }
            } else if clean == "connector.modality_projection.proj" {
                connector = Some(delta);
            } else {
                return Err(LayaError::Adapter(format!(
                    "unrecognized vision LoRA module key '{prefix}'"
                )));
            }
        }

        Ok(Self {
            name: name.into(),
            version,
            rank: inferred_rank,
            alpha: alpha_opt.unwrap_or(inferred_rank as f32),
            base_model,
            vision_layers,
            connector,
            text_layers,
            temperature_override: temp_ov,
            temperature_by_options_override: tbo_ov,
            lang_temperatures_override: lang_ov,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_path(name: impl Into<String>, path: &Path, version: u64) -> Result<Self> {
        let name = name.into();
        if path.is_dir() {
            let st_path = if path.join("adapter_model.safetensors").is_file() {
                path.join("adapter_model.safetensors")
            } else {
                path.join("lora.safetensors")
            };
            let cfg_path = path.join("adapter_config.json");
            let cfg_txt = if cfg_path.is_file() {
                Some(std::fs::read_to_string(&cfg_path)?)
            } else {
                None
            };
            if st_path.is_file() {
                let bytes = std::fs::read(&st_path)?;
                return Self::from_bytes(name, bytes, cfg_txt.as_deref(), version);
            }
            if let Some(txt) = cfg_txt {
                return Self::from_config_only(name, &txt, version);
            }
            return Err(LayaError::Adapter(format!(
                "no adapter_model.safetensors or adapter_config.json in {}",
                path.display()
            )));
        }
        if path.extension().and_then(|s| s.to_str()) == Some("json") {
            let txt = std::fs::read_to_string(path)?;
            return Self::from_config_only(name, &txt, version);
        }
        let bytes = std::fs::read(path)?;
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&name);
        let sibling_cfg = path
            .parent()
            .map(|p| p.join(format!("{stem}.adapter_config.json")))
            .filter(|p| p.is_file());
        let cfg_txt = match sibling_cfg {
            Some(p) => Some(std::fs::read_to_string(p)?),
            None => None,
        };
        Self::from_bytes(name, bytes, cfg_txt.as_deref(), version)
    }

    /// Build synthetic SafeTensors Vision LoRA bytes targeting SmolLM2 `q_proj`/`v_proj`/`o_proj`/`gate_proj`/`down_proj`
    /// (and optionally SigLIP `q_proj` + `connector`) for cross-backend parity tests.
    pub fn build_synthetic_safetensors(
        dt: usize,
        kv_d: usize,
        it: usize,
        num_text_layers: usize,
        rank: usize,
        alpha: f32,
        scale_val: f32,
        include_vision_tower: Option<(usize, usize, usize)>, // (dv, conn_in, num_vision_layers)
    ) -> Result<Vec<u8>> {
        let mut blobs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push_pair = |prefix: &str, out_d: usize, in_d: usize, seed: f32| {
            let mut a_bytes = Vec::with_capacity(rank * in_d * 4);
            for i in 0..(rank * in_d) {
                let v = (((i as f32) * 0.031 + seed).sin()) * scale_val;
                a_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let mut b_bytes = Vec::with_capacity(out_d * rank * 4);
            for i in 0..(out_d * rank) {
                let v = (((i as f32) * 0.047 + seed * 1.3).cos()) * scale_val;
                b_bytes.extend_from_slice(&v.to_le_bytes());
            }
            blobs.push((format!("{prefix}.lora_A.weight"), vec![rank, in_d], a_bytes));
            blobs.push((format!("{prefix}.lora_B.weight"), vec![out_d, rank], b_bytes));
        };

        for i in 0..num_text_layers {
            let p = format!("encoder.text_model.layers.{i}");
            let s = (i as f32 + 1.0) * 0.17;
            push_pair(&format!("{p}.self_attn.q_proj"), dt, dt, s);
            push_pair(&format!("{p}.self_attn.v_proj"), kv_d, dt, s + 0.3);
            push_pair(&format!("{p}.self_attn.o_proj"), dt, dt, s + 0.6);
            push_pair(&format!("{p}.mlp.gate_proj"), it, dt, s + 0.9);
            push_pair(&format!("{p}.mlp.down_proj"), dt, it, s + 1.2);
        }

        if let Some((dv, conn_in, n_vl)) = include_vision_tower {
            for i in 0..n_vl {
                let p = format!("encoder.vision_model.encoder.layers.{i}");
                push_pair(&format!("{p}.self_attn.q_proj"), dv, dv, 2.0 + i as f32 * 0.11);
            }
            push_pair("encoder.connector.modality_projection.proj", dt, conn_in, 5.5);
        }

        let writes: Vec<RawTensorWrite<'_>> = blobs
            .iter()
            .map(|(n, sh, data)| RawTensorWrite {
                name: n.clone(),
                dtype: TensorDtype::F32,
                shape: sh.clone(),
                data: data.as_slice(),
            })
            .collect();
        let mut meta = HashMap::new();
        meta.insert("r".to_string(), rank.to_string());
        meta.insert("lora_alpha".to_string(), format!("{alpha}"));
        write_safetensors_bytes(&writes, Some(&meta))
    }
}

// ---------------------------------------------------------------------------------------------
// VisionBackend Trait & High-Level VisionModelRunner
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct VisionForwardBatch {
    /// Patch-unfolded image tensors for CPU backends:
    /// length = `n_images * num_patches * (3 * patch_size * patch_size)` (empty when `prefers_raw_images()` is true).
    pub image_patches: Vec<f32>,
    /// Raw RGB images passed straight to GPU backends (`prefers_raw_images() == true`) for GPU Lanczos-3 resize.
    pub raw_images: Vec<RgbImage>,
    /// Deterministic 64-bit content hashes of the `n_images` images for image-feature caching.
    pub image_hashes: Vec<u64>,
    pub n_images: usize,
    pub batch_size: usize,
    pub max_len: usize,
    pub max_k: usize,
    /// `[batch_size, max_len]`
    pub input_ids: Vec<u32>,
    /// `[batch_size]` true unpadded lengths
    pub lens: Vec<usize>,
    /// `[batch_size, max_k]`
    pub marker_pos: Vec<usize>,
    /// `[batch_size, max_k]`
    pub marker_mask: Vec<bool>,
    /// `[batch_size]` `(span_start, span_end)` for `option_attention == "block"`
    pub option_spans: Vec<(usize, usize)>,
    /// `[batch_size]`
    pub qtypes: Vec<u8>,
    /// Optional Vision LoRA adapter (omitted for base or calibration-only adapters -> zero overhead).
    pub adapter: Option<Arc<VisionAdapter>>,
}

#[derive(Debug, Clone)]
pub struct VisionForwardOutput {
    /// `[batch_size, max_k]` option logits
    pub logits: Vec<f32>,
    /// `[batch_size, 2]` softmaxed act probabilities (`[act_prob, abstain_prob]`)
    pub act_probs: Vec<f32>,
    pub batch_size: usize,
    pub max_k: usize,
}

pub trait VisionBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn device_label(&self) -> String;
    fn dtype_label(&self) -> &'static str;
    fn memory_mb(&self) -> f64;
    /// When `true`, `VisionModelRunner` skips CPU Lanczos-3 and passes raw RGB images to `forward()`.
    fn prefers_raw_images(&self) -> bool {
        false
    }
    fn forward(&self, batch: &VisionForwardBatch) -> Result<VisionForwardOutput>;
}

pub struct VisionModelRunner {
    pub cfg: VisionCheckpointConfig,
    pub tokenizer: VisionTokenizer,
    pub backend: Arc<dyn VisionBackend>,
    pub model_path: String,
}

impl VisionModelRunner {
    pub fn new(
        cfg: VisionCheckpointConfig,
        tokenizer: VisionTokenizer,
        backend: Arc<dyn VisionBackend>,
        model_path: String,
    ) -> Self {
        Self {
            cfg,
            tokenizer,
            backend,
            model_path,
        }
    }

    pub fn predict_raw_logits(
        &self,
        images: &[RgbImage],
        state_text: &str,
        questions_val: &Value,
        adapter: Option<Arc<VisionAdapter>>,
        opts: &PredictOptions,
    ) -> Result<(QuestionSet, VisionForwardOutput)> {
        let qset = QuestionSet::from_json(questions_val)?;
        let n_images = images.len();
        let max_len = opts.max_len.unwrap_or(self.cfg.max_len);
        let head_max_len = opts.head_max_len.unwrap_or(self.cfg.head_max_len);

        let prefix_ids = build_vlm_prefix_ids(&self.tokenizer, n_images, self.cfg.image_seq_len)?;

        // Compute fast content hashes for feature caching, and skip CPU Lanczos when backend runs on GPU!
        let image_hashes: Vec<u64> = images.iter().map(hash_rgb_image).collect();
        let (image_patches, raw_images) = if self.backend.prefers_raw_images() {
            (Vec::new(), images.to_vec())
        } else {
            let patch_floats =
                self.cfg.num_patches() * 3 * self.cfg.vision.patch_size * self.cfg.vision.patch_size;
            let mut patches = Vec::with_capacity(n_images * patch_floats);
            for im in images {
                let p = preprocess_image_to_patches(
                    im,
                    self.cfg.vision.image_size,
                    self.cfg.vision.patch_size,
                );
                patches.extend_from_slice(&p);
            }
            (patches, Vec::new())
        };

        let mut seqs = Vec::with_capacity(qset.items.len());
        for (_, q) in &qset.items {
            let seq = build_vlm_sequence(
                &self.tokenizer,
                &prefix_ids,
                state_text,
                q,
                max_len,
                head_max_len,
            )?;
            seqs.push(seq);
        }

        let bsz = seqs.len();
        let batch_max_l = seqs.iter().map(|s| s.ids.len()).max().unwrap_or(1);
        let batch_max_k = seqs.iter().map(|s| s.markers.len()).max().unwrap_or(2);
        let mut input_ids = vec![self.cfg.pad_token_id; bsz * batch_max_l];
        let mut lens = Vec::with_capacity(bsz);
        let mut marker_pos = vec![0usize; bsz * batch_max_k];
        let mut marker_mask = vec![false; bsz * batch_max_k];
        let mut option_spans = Vec::with_capacity(bsz);
        let mut qtypes = Vec::with_capacity(bsz);

        for (i, s) in seqs.iter().enumerate() {
            input_ids[i * batch_max_l..i * batch_max_l + s.ids.len()].copy_from_slice(&s.ids);
            lens.push(s.ids.len());
            for (j, &m) in s.markers.iter().enumerate() {
                marker_pos[i * batch_max_k + j] = m;
                marker_mask[i * batch_max_k + j] = true;
            }
            option_spans.push(s.option_span);
            qtypes.push(s.qtype as u8);
        }

        // Skip backend LoRA path entirely (`0.00 ms` overhead) for calibration-only adapters!
        let active_lora = adapter.filter(|a| !a.is_calibration_only());

        let batch = VisionForwardBatch {
            image_patches,
            raw_images,
            image_hashes,
            n_images,
            batch_size: bsz,
            max_len: batch_max_l,
            max_k: batch_max_k,
            input_ids,
            lens,
            marker_pos,
            marker_mask,
            option_spans,
            qtypes,
            adapter: active_lora,
        };

        let out = self.backend.forward(&batch)?;
        Ok((qset, out))
    }

    pub fn predict_single(
        &self,
        images: &[RgbImage],
        state_text: &str,
        questions_val: &Value,
        opts: &PredictOptions,
    ) -> Result<Value> {
        self.predict_single_with_adapter(images, state_text, questions_val, None, opts)
    }

    pub fn predict_single_with_adapter(
        &self,
        images: &[RgbImage],
        state_text: &str,
        questions_val: &Value,
        adapter: Option<Arc<VisionAdapter>>,
        opts: &PredictOptions,
    ) -> Result<Value> {
        let (qset, out) = self.predict_raw_logits(
            images,
            state_text,
            questions_val,
            adapter.clone(),
            opts,
        )?;
        let n_images = images.len();
        let bsz = qset.items.len();
        let mut answers = Map::with_capacity(bsz);
        for (row, (qid, q)) in qset.items.iter().enumerate() {
            let temp = adapter
                .as_ref()
                .and_then(|ad| {
                    ad.resolve_temperature(q.question_type(), q.option_count(), opts.lang.as_deref())
                })
                .unwrap_or_else(|| self.cfg.temperature_for(q.question_type(), q.option_count()));
            let lg = &out.logits[row * out.max_k..(row + 1) * out.max_k];
            let act_p = out.act_probs[row * 2];
            let ans = decode_question_answer(
                q,
                lg,
                act_p,
                temp,
                opts.min_confidence.as_ref(),
                opts.jev_strict,
            );
            answers.insert(qid.clone(), ans);
        }

        let model_label = match adapter.as_ref() {
            Some(ad) => format!("vision:{}", ad.name),
            None => "vision".to_string(),
        };
        let mut obj = json!({
            "answers": Value::Object(answers),
            "model": model_label,
            "backend": self.backend.backend_name(),
            "device": self.backend.device_label(),
            "dtype": self.backend.dtype_label(),
            "n_images": n_images,
        });
        if let Some(ad) = adapter.as_ref()
            && let Some(m) = obj.as_object_mut()
        {
            m.insert("adapter".into(), json!(ad.name));
        }
        Ok(obj)
    }
}
