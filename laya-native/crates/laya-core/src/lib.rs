//! `laya-core`: Shared cross-platform foundation for `laya-native` (`x86_64`, `aarch64`, `wasm32`).
//!
//! Provides dynamic checkpoint configuration, zero-copy SafeTensors & `.layaq` (`Q8_0`, `Q4_0`,
//! `W8A16`) quantization, Multi-LoRA hot-reloadable registry (`ArcSwap`), pure-Rust `fancy-regex`
//! HuggingFace tokenization, Python-identical sequence building & collation, language routing,
//! calibrated answer decoding, hardware/SIMD discovery, and the locked `LayaBackend` trait.

pub mod answers;
pub mod backend;
pub mod config;
pub mod error;
pub mod hardware;
pub mod lang;
pub mod lora;
pub mod sequence;
pub mod tokenizer;
pub mod vision;
pub mod weights;

pub use answers::{
    MinConfidenceSpec, ModelRunner, PredictOptions, decode_question_answer, entropy_confidence,
    jev_confidence, round4, tempered_probabilities,
};
pub use backend::{ForwardBatch, ForwardOutput, LayaBackend, erf_f32, eval_post_head_f32, gelu_erf_f32};
pub use config::{
    AgentConfig, AttentionLayerType, CheckpointConfig, EncoderConfig, RopeTables, clamp_temperature,
    temp_bucket,
};
pub use error::{LayaError, Result};
pub use hardware::{
    CudaDeviceSummary, HardwareReport, SimdTier, detect_simd_tier, pin_current_thread_to_cpus,
    probe_hardware, system_memory_pressure_level,
};
pub use lang::{LanguageDetection, RouteDecision, normalise_builtin_model, route_request};
pub use lora::{
    AdapterRegistry, LoraAdapter, LoraLayerDeltas, LoraLinearDelta, split_model_and_adapter,
};
pub use sequence::{
    BuiltSequence, CachedQuestionHead, CollatedBatch, PythonJson, Question, QuestionHeadCache,
    QuestionSet, QuestionType, SequenceBuilder, collate_sequences, deduplicate_sequences,
};
pub use tokenizer::{HfTokenizer, LayaTokenizer, SpecialTokens};
pub use vision::{
    ImageRef, LlamaLayerWeights, RgbImage, SiglipLayerWeights, VisionAdapter, VisionBackend,
    VisionCheckpointConfig, VisionForwardBatch, VisionForwardOutput, VisionLlamaLoraDeltas,
    VisionModelRunner, VisionSiglipLoraDeltas, VisionWeights, decode_image_bytes,
    decode_image_inline, extract_vision_refs, preprocess_image_to_patches,
};
pub use weights::{
    ActHeadWeights, DecisionHeadLayerWeights, EmbeddingStore, EncoderLayerWeights,
    LayaModelWeights, LinearWeight, QuantFormat, QuantQ4_0, QuantQ8_0, QuantW8A16, RawTensorWrite,
    SafeTensorsArchive, ScorerWeights, TensorDtype, TensorInfo, export_layaq_bytes, quantize_q4_0,
    quantize_q8_0, quantize_w8a16, write_safetensors_bytes,
};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;
    use std::sync::Arc;

    #[test]
    fn test_quant_q8_q4_w8_and_layaq_roundtrip() {
        // Non-multiple-of-32 cols (like act_head.0.weight = 772 or 1028!)
        let rows = 8;
        let cols = 70;
        let orig: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.137).sin()) * 2.5)
            .collect();

        let q8 = quantize_q8_0(&orig, rows, cols);
        assert_eq!(q8.cols_padded, 96);
        assert_eq!(q8.qs_as_u32_le().len(), (rows * 96) / 4);
        let deq8 = q8.dequantize_f32();
        let max_err8 = orig
            .iter()
            .zip(&deq8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err8 < 0.025, "Q8_0 max error too high: {max_err8}");

        let q4 = quantize_q4_0(&orig, rows, cols);
        let deq4 = q4.dequantize_f32();
        assert_eq!(deq4.len(), orig.len());

        let w8 = quantize_w8a16(&orig, rows, cols);
        let deqw8 = w8.dequantize_f32();
        let max_err_w8 = orig
            .iter()
            .zip(&deqw8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_w8 < 0.025, "W8A16 max error too high: {max_err_w8}");

        // SafeTensors + `.layaq` pack export/reload roundtrip
        let bytes = write_safetensors_bytes(
            &[RawTensorWrite {
                name: "encoder.layers.0.attn.Wo.weight".into(),
                dtype: TensorDtype::F32,
                shape: vec![rows, cols],
                data: bytemuck::cast_slice(&orig),
            }],
            None,
        )
        .unwrap();
        let archive = SafeTensorsArchive::from_bytes(bytes).unwrap();
        let layaq_bytes = export_layaq_bytes(&archive, QuantFormat::Q8_0).unwrap();
        let layaq_arch = SafeTensorsArchive::from_bytes(layaq_bytes).unwrap();
        assert_eq!(layaq_arch.metadata().get("quant").map(String::as_str), Some("q8_0"));
        let lw = LinearWeight::from_archive(&layaq_arch, "encoder.layers.0.attn.Wo.weight").unwrap();
        assert_eq!(lw.shape(), (rows, cols));
        assert_eq!(lw.to_q8_0().unwrap().qs, q8.qs);
    }

    #[test]
    fn test_lora_adapter_and_arcswap_registry() {
        let st_bytes = LoraAdapter::build_synthetic_safetensors(64, 2, 4, 8.0, 1.0).unwrap();
        let adapter = Arc::new(LoraAdapter::from_bytes("vi-support", st_bytes, None, 1).unwrap());
        assert_eq!(adapter.rank, 4);
        assert_eq!(adapter.layers.len(), 2);

        let x = vec![0.5f32; 2 * 64];
        let mut y = vec![1.0f32; 2 * 192];
        let y_orig = y.clone();
        adapter.layers[0].wqkv.as_ref().unwrap().apply_f32(&x, &mut y, 2);
        assert_ne!(y, y_orig);

        let reg = AdapterRegistry::new();
        reg.upsert("multilingual:vi-support", Arc::clone(&adapter));
        assert!(reg.get("multilingual:vi-support").is_some());
        assert_eq!(
            split_model_and_adapter("multilingual:vi-support"),
            (Some("multilingual"), Some("vi-support"))
        );
    }

    #[test]
    fn test_config_routing_calibration_and_hardware() {
        let enc_json = json!({
            "vocab_size": 50368,
            "hidden_size": 1024,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "intermediate_size": 2624,
            "local_attention": 128,
            "rope_parameters": {
                "full_attention": {"rope_theta": 160000.0},
                "sliding_attention": {"rope_theta": 10000.0}
            }
        });
        let agent_json = json!({
            "head_layers": 2,
            "max_len": 512,
            "head_max_len": 192,
            "temperature": [1.5, 1.2, 2.0],
            "temperature_by_options": {"choice:11+": 0.10}
        });
        let cfg = CheckpointConfig::from_json_bytes(
            &serde_json::to_vec(&enc_json).unwrap(),
            &serde_json::to_vec(&agent_json).unwrap(),
        )
        .unwrap();
        assert_eq!(cfg.encoder.head_dim, 64);
        assert_eq!(cfg.encoder.sliding_window_radius(), 64);
        // Clamped from 0.10 -> 0.50!
        assert_eq!(
            cfg.agent.resolve_temperature(QuestionType::Choice, 12, None),
            0.5
        );
        let rope = cfg.encoder.precompute_rope_tables(64, true);
        assert_eq!(rope.full_cos.len(), 64 * 32);

        let rd_en = route_request(
            &json!("Please refund the duplicate charge on my invoice"),
            &["dept"],
            None,
            None,
            None,
            None,
            false,
            "multilingual",
        );
        assert_eq!(rd_en.model, "english");

        let rd_lora = route_request(
            &json!("Cảm ơn bạn nhiều nhé"),
            &["dept"],
            Some("multilingual:vi-support"),
            None,
            None,
            None,
            false,
            "multilingual",
        );
        assert_eq!(rd_lora.model, "multilingual");
        assert_eq!(rd_lora.adapter.as_deref(), Some("vi-support"));

        let q = Question::from_json(
            "dept",
            &json!({
                "type": "choice",
                "instructions": "Which team?",
                "criteria": {"billing": null, "tech": null}
            }),
        )
        .unwrap();
        let ans = decode_question_answer(
            &q,
            &[3.0, 0.2],
            0.91,
            1.0,
            Some(&MinConfidenceSpec::Scalar(0.80)),
            false,
        );
        assert_eq!(ans["choice"], "billing");
        assert_eq!(ans["abstention"], "passed");
        assert!(ans.get("x_jev_confidence").is_some());

        let hw = probe_hardware();
        assert!(hw.logical_cores >= 1);
        assert!(hw.physical_cores >= 1);
        let _ = HashMap::<String, f64>::new();
    }

    #[test]
    fn test_row_q8_embeddings_export_and_roundtrip() {
        let vocab = 64usize;
        let hidden = 72usize;
        let mut orig = vec![0.0f32; vocab * hidden];
        for r in 0..vocab {
            let scale = 0.05 + (r as f32) * 0.015;
            for c in 0..hidden {
                orig[r * hidden + c] = scale * ((r * 13 + c * 7) as f32 * 0.19).sin();
            }
        }
        let f16_bytes: Vec<u8> = orig
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let raw_st = write_safetensors_bytes(
            &[RawTensorWrite {
                name: "encoder.embeddings.tok_embeddings.weight".to_string(),
                dtype: TensorDtype::F16,
                shape: vec![vocab, hidden],
                data: &f16_bytes,
            }],
            None,
        )
        .unwrap();
        let orig_arch = SafeTensorsArchive::from_bytes(raw_st).unwrap();
        let layaq = export_layaq_bytes(&orig_arch, QuantFormat::Q8_0).unwrap();
        let q_arch = SafeTensorsArchive::from_bytes(layaq).unwrap();

        assert!(q_arch.contains("encoder.embeddings.tok_embeddings.weight.q8_row_qs"));
        assert!(q_arch.contains("encoder.embeddings.tok_embeddings.weight.q8_row_scales"));
        assert!(!q_arch.contains("encoder.embeddings.tok_embeddings.weight"));

        let emb = EmbeddingStore::from_archive(q_arch, "encoder.embeddings.tok_embeddings.weight")
            .unwrap();
        assert!(emb.is_q8_row());
        assert_eq!(emb.vocab_size, vocab);
        assert_eq!(emb.hidden_size, hidden);

        let mut row_out = vec![0.0f32; hidden];
        let mut min_cos = 1.0f32;
        for r in 0..vocab {
            emb.gather_row_f32(r as u32, &mut row_out).unwrap();
            let ref_row = &orig[r * hidden..(r + 1) * hidden];
            let dot: f32 = row_out.iter().zip(ref_row).map(|(a, b)| a * b).sum();
            let na: f32 = row_out.iter().map(|a| a * a).sum::<f32>().sqrt();
            let nb: f32 = ref_row.iter().map(|b| b * b).sum::<f32>().sqrt();
            let cos = dot / (na * nb).max(1e-9);
            min_cos = min_cos.min(cos);
        }
        assert!(min_cos >= 0.9998, "min row cosine {min_cos} too low");
        assert_eq!(emb.to_f16_bits().unwrap().len(), vocab * hidden);
        assert_eq!(emb.to_f32().unwrap().len(), vocab * hidden);
    }

    #[test]
    fn test_exact_whole_input_deduplication() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingBackend {
            last_batch: AtomicUsize,
        }
        impl LayaBackend for CountingBackend {
            fn name(&self) -> &str {
                "counting-mock"
            }
            fn device_info(&self) -> String {
                "mock".into()
            }
            fn max_len(&self) -> usize {
                128
            }
            fn memory_bytes(&self) -> u64 {
                0
            }
            fn forward(&self, batch: &ForwardBatch<'_>) -> Result<ForwardOutput> {
                self.last_batch.store(batch.batch_size, Ordering::SeqCst);
                let mut logits = vec![-10_000.0f32; batch.batch_size * batch.num_markers];
                let mut act_probs = vec![0.0f32; batch.batch_size * 2];
                for b in 0..batch.batch_size {
                    let row_sum: i32 = batch.input_ids[b * batch.seq_len..b * batch.seq_len + batch.lens[b] as usize]
                        .iter()
                        .sum();
                    for k in 0..batch.num_markers {
                        if batch.marker_mask[b * batch.num_markers + k] == 1 {
                            logits[b * batch.num_markers + k] =
                                ((row_sum % 17) as f32) * 0.1 + (k as f32) * 0.7;
                        }
                    }
                    act_probs[b * 2] = 0.91;
                    act_probs[b * 2 + 1] = 0.09;
                }
                Ok(ForwardOutput { logits, act_probs })
            }
        }

        struct ByteTok {
            sp: SpecialTokens,
        }
        impl LayaTokenizer for ByteTok {
            fn special(&self) -> &SpecialTokens {
                &self.sp
            }
            fn encode(&self, text: &str) -> Result<Vec<u32>> {
                Ok(text.bytes().map(|b| (b as u32) + 10).collect())
            }
        }

        let enc_json = br#"{"vocab_size":300,"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":64}"#;
        let ag_json = br#"{"head_layers":1,"max_len":128,"head_max_len":64,"model_name":"mock","temperature":[1.0,1.0,1.0]}"#;
        let cfg = Arc::new(CheckpointConfig::from_json_bytes(enc_json, ag_json).unwrap());
        let tok: Arc<dyn LayaTokenizer> = Arc::new(ByteTok {
            sp: SpecialTokens {
                cls_id: 1,
                sep_id: 2,
                pad_id: 0,
                mask_id: 3,
                unk_id: 4,
                mask_token: "[MASK]".into(),
            },
        });
        let backend = Arc::new(CountingBackend {
            last_batch: AtomicUsize::new(0),
        });
        let runner = ModelRunner::new("mock", cfg, tok, backend.clone(), 64);

        // 6 states with only 2 unique states × 2 identical questions = 12 rows -> only 2 unique forward rows!
        let states = vec![
            json!("same ticket alpha"),
            json!("same ticket beta"),
            json!("same ticket alpha"),
            json!("same ticket alpha"),
            json!("same ticket beta"),
            json!("same ticket alpha"),
        ];
        let q = json!({
            "q1": {"type": "choice", "instructions": "Pick", "criteria": {"a": "opt A", "b": "opt B"}},
            "q2": {"type": "choice", "instructions": "Pick", "criteria": {"a": "opt A", "b": "opt B"}}
        });
        let out = runner
            .predict_states(&states, &q, None, &PredictOptions::default())
            .unwrap();
        assert_eq!(out.len(), 6);
        assert_eq!(
            backend.last_batch.load(Ordering::SeqCst),
            2,
            "12 duplicate rows must collapse to exactly 2 unique forward passes"
        );
        assert_eq!(out[0], out[2]);
        assert_eq!(out[0], out[3]);
        assert_eq!(out[1], out[4]);
        assert_eq!(out[0]["answers"]["q1"], out[0]["answers"]["q2"]);
    }
}
