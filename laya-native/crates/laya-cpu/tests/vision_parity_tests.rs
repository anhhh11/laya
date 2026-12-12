//! Golden parity & preprocessing tests for `laya-core::vision` + `laya-cpu::CpuVisionBackend`.

use laya_core::vision::{
    ImageRef, VisionAdapter, VisionModelRunner, VisionTokenizer, VisionWeights, decode_image_inline,
    extract_vision_refs, make_synthetic_golden_scene, preprocess_image_to_patches,
};
use laya_core::{PredictOptions, QuantFormat, QuestionType};
use laya_cpu::CpuVisionBackend;
use serde_json::json;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[test]
fn test_vision_preprocess_and_ref_extraction() {
    let scene = make_synthetic_golden_scene();
    assert_eq!(scene.width, 320);
    assert_eq!(scene.height, 240);
    let patches = preprocess_image_to_patches(&scene, 512, 16);
    assert_eq!(patches.len(), 1024 * 768);
    assert!(patches.iter().all(|v| v.is_finite() && *v >= -1.001 && *v <= 1.001));

    let st = json!({
        "image": "https://example.com/photo.jpg",
        "note": "arrived damaged"
    });
    let (refs, text) = extract_vision_refs(Some(&st), None, None).unwrap();
    assert_eq!(refs, vec![ImageRef::Url("https://example.com/photo.jpg".into())]);
    assert!(text.contains("arrived damaged"));

    // Tiny valid 1x1 PNG in base64 data URI
    let tiny_png_uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    let decoded = decode_image_inline(tiny_png_uri).unwrap();
    assert_eq!((decoded.width, decoded.height), (1, 1));
    assert_eq!(decoded.data, vec![255, 0, 0]);
}

#[test]
fn test_vision_adapter_load_and_temperature_resolution() {
    let cal_cfg = r#"{
        "base_model_name_or_path": "vision",
        "temperature": [1.8, 1.4, 0.9],
        "temperature_by_options": { "choice:3-5": 2.2 },
        "lang_temperatures": {
            "vi": { "temperature": [1.5, 1.3, 0.85], "temperature_by_options": { "choice:3-5": 1.95 } }
        }
    }"#;
    let cal = VisionAdapter::from_config_only("cal-only", cal_cfg, 1).expect("parse cal-only");
    assert!(cal.is_calibration_only());
    assert!(!cal.has_vision_tower_deltas());
    assert_eq!(cal.memory_bytes(), 0);
    assert_eq!(cal.resolve_temperature(QuestionType::Choice, 4, None), Some(2.2));
    assert_eq!(cal.resolve_temperature(QuestionType::Choice, 2, None), Some(1.8));
    assert_eq!(cal.resolve_temperature(QuestionType::Choice, 4, Some("vi-VN")), Some(1.95));
    assert_eq!(cal.resolve_temperature(QuestionType::Noul, 2, Some("vi")), Some(0.85));

    // SmolLM2-only Vision LoRA
    let st_text = VisionAdapter::build_synthetic_safetensors(576, 192, 1536, 2, 4, 8.0, 0.02, None)
        .expect("build synthetic text lora");
    let ad_text = VisionAdapter::from_bytes("vis-lora-text", st_text, Some(cal_cfg), 2)
        .expect("load synthetic text lora");
    assert!(!ad_text.is_calibration_only());
    assert!(!ad_text.has_vision_tower_deltas());
    assert_eq!(ad_text.text_layers.len(), 2);
    assert_eq!(ad_text.rank, 4);
    assert_eq!(ad_text.alpha, 8.0);
    assert!(ad_text.memory_bytes() > 0);
    assert_eq!(ad_text.resolve_temperature(QuestionType::Choice, 4, None), Some(2.2));

    // Full Vision Tower + Connector + SmolLM2 LoRA
    let st_full = VisionAdapter::build_synthetic_safetensors(
        576,
        192,
        1536,
        2,
        4,
        8.0,
        0.02,
        Some((768, 12288, 2)),
    )
    .expect("build synthetic full lora");
    let ad_full = VisionAdapter::from_bytes("vis-lora-full", st_full, None, 3)
        .expect("load synthetic full lora");
    assert!(!ad_full.is_calibration_only());
    assert!(ad_full.has_vision_tower_deltas());
    assert_eq!(ad_full.vision_layers.len(), 2);
    assert!(ad_full.connector.is_some());
    assert_eq!(ad_full.text_layers.len(), 2);
}

#[test]
fn test_real_smolvlm201m_cpu_golden_parity_if_present() {
    let Ok(dir_str) = std::env::var("LAYA_VISION_TEST_DIR") else {
        eprintln!("[skip] set LAYA_VISION_TEST_DIR to run real SmolVLM-201M CPU parity test");
        return;
    };
    let dir = Path::new(&dir_str);
    assert!(dir.is_dir(), "LAYA_VISION_TEST_DIR does not exist: {dir_str}");

    let fixture_path = std::env::var("LAYA_VISION_GOLDEN_PATH")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../..")
                .join("tests/fixtures/laya_vision_smolvlm201m_golden.json")
        });
    let fixture: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&fixture_path).expect("read golden fixture"))
            .expect("parse golden fixture");
    let scene = make_synthetic_golden_scene();
    let questions = &fixture["questions"];
    let note = fixture["note"].as_str().unwrap_or("");
    let state_text = laya_core::PythonJson::state(&json!({ "note": note }));
    let expected = &fixture["expected_answers"];

    for (label, quant, tol) in [
        ("FP32", QuantFormat::Fp32, 0.005f64),
        ("Q8_0", QuantFormat::Q8_0, 0.045f64),
        ("Q4_0", QuantFormat::Q4_0, 0.25f64),
    ] {
        let t_load = Instant::now();
        let weights = VisionWeights::load_from_dir(dir).expect("load weights");
        let cfg = weights.cfg.clone();
        let tok = VisionTokenizer::from_dir(dir).expect("load tokenizer");
        let backend = Arc::new(CpuVisionBackend::from_weights(weights, quant, None).expect("build cpu vision"));
        let runner = VisionModelRunner::new(cfg, tok, backend, dir_str.clone());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let t_inf = Instant::now();
        let out = runner
            .predict_single(&[scene.clone()], &state_text, questions, &PredictOptions::default())
            .expect("vision predict");
        let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;

        // 2nd call hits the CPU image feature LRU cache (skips 12L SigLIP!)
        let t_cached = Instant::now();
        let out_cached = runner
            .predict_single(&[scene.clone()], &state_text, questions, &PredictOptions::default())
            .expect("vision predict cached");
        let cached_ms = t_cached.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(out["answers"], out_cached["answers"]);

        let got = &out["answers"];
        let mut max_dp = 0.0f64;
        for qid in ["scene", "color", "has_sun"] {
            let g = &got[qid];
            let e = &expected[qid];
            if let Some(ep) = e.get("probabilities").and_then(|v| v.as_object()) {
                assert_eq!(g["choice"], e["choice"], "[{label}] argmax mismatch on {qid}");
                for (k, ev) in ep {
                    let dp = (g["probabilities"][k].as_f64().unwrap() - ev.as_f64().unwrap()).abs();
                    max_dp = max_dp.max(dp);
                }
            } else {
                let dp = (g["noul"].as_f64().unwrap() - e["noul"].as_f64().unwrap()).abs();
                max_dp = max_dp.max(dp);
                assert!((g["noul"].as_f64().unwrap() > 0.5) == (e["noul"].as_f64().unwrap() > 0.5));
            }
        }
        eprintln!(
            "[CpuVisionBackend {label}] load={load_ms:.1}ms new_img_3q={inf_ms:.1}ms cached_img_3q={cached_ms:.1}ms max_|dp|={max_dp:.5} mem={:.1}MB\n  got={}",
            runner.backend.memory_mb(),
            serde_json::to_string(got).unwrap()
        );
        assert!(
            max_dp <= tol,
            "[{label}] max |dp| = {max_dp:.5} exceeded tolerance {tol}"
        );
    }
}
