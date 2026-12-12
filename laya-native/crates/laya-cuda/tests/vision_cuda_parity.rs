//! Golden parity, full-optimization latency (new-frame vs cached-frame, 1q vs 3q, FP16 vs W8A16),
//! and VRAM release tests for `laya-cuda::CudaVisionBackend`.

use laya_core::vision::{
    VisionModelRunner, VisionTokenizer, VisionWeights, make_synthetic_golden_scene,
};
use laya_core::{PredictOptions, QuantFormat};
use laya_cuda::{CudaVisionBackend, cuda_available, probe_cuda_devices};
use serde_json::json;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[test]
fn test_real_smolvlm201m_cuda_golden_parity_if_present() {
    if !cuda_available() {
        eprintln!("[skip] no CUDA GPU available on this host");
        return;
    }
    let Ok(dir_str) = std::env::var("LAYA_VISION_TEST_DIR") else {
        eprintln!("[skip] set LAYA_VISION_TEST_DIR to run real SmolVLM-201M CUDA parity test");
        return;
    };
    let dev_idx: usize = std::env::var("LAYA_VISION_TEST_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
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
    let q1 = json!({ "scene": questions["scene"] });
    let note = fixture["note"].as_str().unwrap_or("");
    let state_text = laya_core::PythonJson::state(&json!({ "note": note }));
    let expected = &fixture["expected_answers"];

    for (label, quant, fp16_accum, tol) in [
        ("FP16(acc32)", QuantFormat::Fp16, false, 0.005f64),
        ("FP16(acc16)", QuantFormat::Fp16, true, 0.025f64),
        ("W8A16(acc32)", QuantFormat::W8A16, false, 0.025f64),
    ] {
        let free_before = probe_cuda_devices()
            .into_iter()
            .find(|d| d.index == dev_idx)
            .expect("cuda device exists")
            .free_vram_bytes;

        let t_load = Instant::now();
        let weights = VisionWeights::load_from_dir(dir).expect("load weights");
        let cfg = weights.cfg.clone();
        let tok = VisionTokenizer::from_dir(dir).expect("load tokenizer");
        let backend = Arc::new(
            CudaVisionBackend::from_weights_with_options(weights, dev_idx, quant, fp16_accum)
                .expect("build cuda vision"),
        );
        let runner = VisionModelRunner::new(cfg, tok, backend, dir_str.clone());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let free_loaded = probe_cuda_devices()
            .into_iter()
            .find(|d| d.index == dev_idx)
            .unwrap()
            .free_vram_bytes;

        // 1. Parity + determinism (1st call eager + capture; 2nd call cached image + graph replay)
        let out_3q = runner
            .predict_single(&[scene.clone()], &state_text, questions, &PredictOptions::default())
            .expect("cuda vision 3q");
        let out_3q_2 = runner
            .predict_single(&[scene.clone()], &state_text, questions, &PredictOptions::default())
            .expect("cuda vision 3q repeat");
        assert_eq!(out_3q["answers"], out_3q_2["answers"], "[{label}] 3q determinism mismatch");

        let out_1q = runner
            .predict_single(&[scene.clone()], &state_text, &q1, &PredictOptions::default())
            .expect("cuda vision 1q");
        let out_1q_2 = runner
            .predict_single(&[scene.clone()], &state_text, &q1, &PredictOptions::default())
            .expect("cuda vision 1q repeat");
        assert_eq!(out_1q["answers"], out_1q_2["answers"], "[{label}] 1q graph determinism mismatch");

        let got = &out_3q["answers"];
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
                assert!(
                    (g["noul"].as_f64().unwrap() > 0.5) == (e["noul"].as_f64().unwrap() > 0.5)
                );
            }
        }
        // Verify 1q graph matches 3q prefix-shared answer on `scene`!
        let dp_1q_vs_3q = (out_1q["answers"]["scene"]["probabilities"]["outdoors daytime"]
            .as_f64()
            .unwrap()
            - got["scene"]["probabilities"]["outdoors daytime"]
                .as_f64()
                .unwrap())
        .abs();
        assert!(
            dp_1q_vs_3q < 0.005,
            "[{label}] 1q graph vs 3q prefix-KV mismatch: {dp_1q_vs_3q}"
        );

        // 2. Benchmark NEW-FRAME latency (distinct image hash each call -> GPU Lanczos + Vision Graph + Text)
        let mut new_1q = Vec::new();
        for i in 0..10u8 {
            let mut f = scene.clone();
            f.data[0] = i.wrapping_mul(17);
            let t = Instant::now();
            let _ = runner
                .predict_single(&[f], &state_text, &q1, &PredictOptions::default())
                .unwrap();
            new_1q.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        new_1q.sort_by(|a, b| a.total_cmp(b));

        let mut new_3q = Vec::new();
        for i in 10..20u8 {
            let mut f = scene.clone();
            f.data[0] = i.wrapping_mul(19);
            let t = Instant::now();
            let _ = runner
                .predict_single(&[f], &state_text, questions, &PredictOptions::default())
                .unwrap();
            new_3q.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        new_3q.sort_by(|a, b| a.total_cmp(b));

        // 3. Benchmark CACHED-FRAME latency (same image -> skips Lanczos + SigLIP completely!)
        let mut cached_1q = Vec::new();
        for _ in 0..10 {
            let t = Instant::now();
            let _ = runner
                .predict_single(&[scene.clone()], &state_text, &q1, &PredictOptions::default())
                .unwrap();
            cached_1q.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        cached_1q.sort_by(|a, b| a.total_cmp(b));

        let mut cached_3q = Vec::new();
        for _ in 0..10 {
            let t = Instant::now();
            let _ = runner
                .predict_single(&[scene.clone()], &state_text, questions, &PredictOptions::default())
                .unwrap();
            cached_3q.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        cached_3q.sort_by(|a, b| a.total_cmp(b));

        let vram_used_mb =
            (free_before.saturating_sub(free_loaded) as f64) / (1024.0 * 1024.0);
        eprintln!(
            "[{label} on {}] load={load_ms:.1}ms | NEW_IMG 1q={:.2}ms 3q={:.2}ms | CACHED_IMG 1q={:.2}ms 3q={:.2}ms | max_|dp|={max_dp:.5} (1q_vs_3q={dp_1q_vs_3q:.5}) | weights={:.1}MB vram_delta={vram_used_mb:.1}MB",
            runner.backend.device_label(),
            new_1q[new_1q.len() / 2],
            new_3q[new_3q.len() / 2],
            cached_1q[cached_1q.len() / 2],
            cached_3q[cached_3q.len() / 2],
            runner.backend.memory_mb(),
        );
        assert!(
            max_dp <= tol,
            "[{label}] max |dp| = {max_dp:.5} exceeded tolerance {tol}"
        );

        drop(runner);
        let free_after = probe_cuda_devices()
            .into_iter()
            .find(|d| d.index == dev_idx)
            .unwrap()
            .free_vram_bytes;
        let recovered_mb =
            (free_after.saturating_sub(free_loaded) as f64) / (1024.0 * 1024.0);
        eprintln!("  [{label} Drop] recovered_vram={recovered_mb:.1}MB");
        assert!(
            recovered_mb > 200.0,
            "[{label}] Expected > 200 MB VRAM recovered on Drop, got {recovered_mb:.1} MB"
        );
    }
}
