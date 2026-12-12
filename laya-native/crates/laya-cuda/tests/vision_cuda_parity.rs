//! Golden parity, latency, and VRAM release tests for `laya-cuda::CudaVisionBackend`.

use laya_core::PredictOptions;
use laya_core::vision::{
    VisionModelRunner, VisionTokenizer, VisionWeights, make_synthetic_golden_scene,
};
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
    let note = fixture["note"].as_str().unwrap_or("");
    let state_text = laya_core::PythonJson::state(&json!({ "note": note }));
    let expected = &fixture["expected_answers"];

    let free_before = probe_cuda_devices()
        .into_iter()
        .find(|d| d.index == dev_idx)
        .expect("cuda device exists")
        .free_vram_bytes;

    let t_load = Instant::now();
    let weights = VisionWeights::load_from_dir(dir).expect("load weights");
    let cfg = weights.cfg.clone();
    let tok = VisionTokenizer::from_dir(dir).expect("load tokenizer");
    let backend =
        Arc::new(CudaVisionBackend::from_weights(weights, dev_idx).expect("build cuda vision"));
    let runner = VisionModelRunner::new(cfg, tok, backend, dir_str.clone());
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let free_loaded = probe_cuda_devices()
        .into_iter()
        .find(|d| d.index == dev_idx)
        .unwrap()
        .free_vram_bytes;

    // Warmup + parity check
    let out = runner
        .predict_single(
            &[scene.clone()],
            &state_text,
            questions,
            &PredictOptions::default(),
        )
        .expect("cuda vision predict");
    let out2 = runner
        .predict_single(
            &[scene.clone()],
            &state_text,
            questions,
            &PredictOptions::default(),
        )
        .expect("cuda vision predict repeat");
    assert_eq!(
        out["answers"], out2["answers"],
        "CUDA vision forward must be deterministic"
    );

    let got = &out["answers"];
    let mut max_dp = 0.0f64;
    for qid in ["scene", "color", "has_sun"] {
        let g = &got[qid];
        let e = &expected[qid];
        if let Some(ep) = e.get("probabilities").and_then(|v| v.as_object()) {
            assert_eq!(g["choice"], e["choice"], "[CUDA FP16] argmax mismatch on {qid}");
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

    // Measure preprocess latency separately so we see CPU preprocess vs GPU forward split
    let t_pre = Instant::now();
    for _ in 0..10 {
        let _ = laya_core::vision::preprocess_image_to_patches(&scene, 512, 16);
    }
    let pre_ms = t_pre.elapsed().as_secs_f64() * 100.0;

    // Benchmark warmed 3q and 1q latency
    let q1 = json!({ "scene": questions["scene"] });
    let mut times_3q = Vec::new();
    for _ in 0..10 {
        let t = Instant::now();
        let _ = runner
            .predict_single(&[scene.clone()], &state_text, questions, &PredictOptions::default())
            .unwrap();
        times_3q.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    times_3q.sort_by(|a, b| a.total_cmp(b));

    let mut times_1q = Vec::new();
    for _ in 0..10 {
        let t = Instant::now();
        let _ = runner
            .predict_single(&[scene.clone()], &state_text, &q1, &PredictOptions::default())
            .unwrap();
        times_1q.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    times_1q.sort_by(|a, b| a.total_cmp(b));

    let vram_used_mb =
        (free_before.saturating_sub(free_loaded) as f64) / (1024.0 * 1024.0);
    eprintln!(
        "[CudaVisionBackend FP16 on {}] load={load_ms:.1}ms preproc={pre_ms:.2}ms p50_1q={:.2}ms p50_3q={:.2}ms max_|dp|={max_dp:.5} weights={:.1}MB vram_delta={vram_used_mb:.1}MB\n  got={}",
        runner.backend.device_label(),
        times_1q[times_1q.len() / 2],
        times_3q[times_3q.len() / 2],
        runner.backend.memory_mb(),
        serde_json::to_string(got).unwrap()
    );
    assert!(
        max_dp <= 0.005,
        "[CUDA FP16] max |dp| = {max_dp:.5} exceeded 0.005"
    );

    // Drop and verify VRAM is returned cleanly
    drop(runner);
    let free_after = probe_cuda_devices()
        .into_iter()
        .find(|d| d.index == dev_idx)
        .unwrap()
        .free_vram_bytes;
    let recovered_mb =
        (free_after.saturating_sub(free_loaded) as f64) / (1024.0 * 1024.0);
    eprintln!("[CudaVisionBackend Drop] recovered_vram={recovered_mb:.1}MB");
    assert!(
        recovered_mb > 300.0,
        "Expected > 300 MB VRAM recovered on Drop, got {recovered_mb:.1} MB"
    );
}
