use axum::serve::ListenerExt;
use laya_core::{CheckpointConfig, LayaModelWeights, LoraAdapter};
use laya_server::{
    AppState, BenchmarkArgs, DoctorArgs, ExportArgs, ExportSkillArgs, ManagerConfig, ModelManager,
    NativeBatcher, PredictArgs, ServerHttpConfig, build_router, build_synthetic_micro_checkpoint,
    run_benchmark, run_doctor, run_export, run_export_skill, run_predict,
};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tempfile::TempDir;

fn write_synthetic_checkpoint_dir(dir: &Path) {
    std::fs::create_dir_all(dir.join("encoder")).unwrap();
    std::fs::create_dir_all(dir.join("tokenizer")).unwrap();

    let (cfg, st_bytes) = build_synthetic_micro_checkpoint().unwrap();
    let enc_json = json!({
        "model_type": "modernbert",
        "vocab_size": cfg.encoder.vocab_size,
        "hidden_size": cfg.encoder.hidden_size,
        "num_hidden_layers": cfg.encoder.num_hidden_layers,
        "num_attention_heads": cfg.encoder.num_attention_heads,
        "intermediate_size": cfg.encoder.intermediate_size,
        "local_attention": cfg.encoder.local_attention,
        "norm_eps": cfg.encoder.norm_eps,
        "max_position_embeddings": cfg.encoder.max_position_embeddings,
        "rope_parameters": {
            "full_attention": {"rope_theta": cfg.encoder.global_rope_theta},
            "sliding_attention": {"rope_theta": cfg.encoder.local_rope_theta}
        }
    });
    let agent_json = json!({
        "encoder": "synthetic-micro",
        "model_name": "laya-rl-agent",
        "head_layers": cfg.agent.head_layers,
        "max_len": cfg.agent.max_len,
        "head_max_len": cfg.agent.head_max_len,
        "temperature": [1.0, 1.0, 1.0],
        "temperature_by_options": {}
    });

    std::fs::write(
        dir.join("encoder/config.json"),
        serde_json::to_vec_pretty(&enc_json).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("rl_agent_config.json"),
        serde_json::to_vec_pretty(&agent_json).unwrap(),
    )
    .unwrap();
    std::fs::write(dir.join("model.safetensors"), st_bytes).unwrap();
}

fn setup_test_models_tree() -> (TempDir, PathBuf, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let models_dir = tmp.path().join("models");
    let loras_dir = tmp.path().join("loras");
    std::fs::create_dir_all(&models_dir).unwrap();
    std::fs::create_dir_all(&loras_dir).unwrap();

    // Root `english` + subdirs `multilingual` & `typed-decisions` matching real layout!
    write_synthetic_checkpoint_dir(&models_dir);
    write_synthetic_checkpoint_dir(&models_dir.join("multilingual"));
    write_synthetic_checkpoint_dir(&models_dir.join("typed-decisions"));

    let lora_bytes = LoraAdapter::build_synthetic_safetensors(128, 2, 4, 16.0, 3.5).unwrap();
    std::fs::write(loras_dir.join("vi-support.safetensors"), lora_bytes).unwrap();

    (tmp, models_dir, loras_dir)
}

fn atomic_replace_file(path: &Path, bytes: &[u8]) {
    let tmp = path.with_extension("safetensors.tmp");
    std::fs::write(&tmp, bytes).unwrap();
    std::fs::rename(&tmp, path).unwrap();
}

#[tokio::test]
async fn test_default_preload_multilingual_and_lazy_auto_load_modes() {
    let (_tmp, models_dir, loras_dir) = setup_test_models_tree();

    // 1. Default ManagerConfig preloads ONLY `multilingual`!
    let mut cfg = ManagerConfig::default();
    cfg.models_dir = Some(models_dir.clone());
    cfg.loras_dir = Some(loras_dir.clone());
    cfg.default_device = "cpu".into();
    cfg.lazy_auto_load = false;

    let mgr = ModelManager::new(cfg).await.unwrap();
    assert_eq!(mgr.loaded_names(), vec!["multilingual".to_string()]);

    let batcher = NativeBatcher::new(Arc::clone(&mgr), 1.5, 8);
    let q = json!({
        "dept": {
            "type": "choice",
            "instructions": "Route ticket",
            "criteria": {"billing": null, "tech": null}
        }
    });

    // With `lazy_auto_load = false`, English text stays on resident `multilingual` (0 cold load!)
    let (res_en, _) = batcher
        .submit_single(
            json!("Please refund the duplicate charge on my invoice immediately"),
            q.clone(),
            None,
            None,
            None,
            None,
            Default::default(),
        )
        .await
        .unwrap();
    assert_eq!(res_en["routing"]["model"], "multilingual");
    assert_eq!(mgr.loaded_names(), vec!["multilingual".to_string()]);

    // Explicit unloaded model when `lazy_auto_load = false` is rejected cleanly until admin-loaded
    let explicit_err = batcher
        .submit_single(
            json!("Please refund my invoice"),
            q,
            Some("english"),
            None,
            None,
            None,
            Default::default(),
        )
        .await;
    assert!(explicit_err.is_err());

    // Idle reaper test
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    let evicted = mgr.reap_idle_models(0.01).await;
    assert_eq!(evicted, vec!["multilingual".to_string()]);
    assert!(mgr.loaded_names().is_empty());
}

#[tokio::test]
async fn test_http_api_admin_manager_lru_lora_and_zero_downtime_reload() {
    let (_tmp, models_dir, loras_dir) = setup_test_models_tree();

    let mut mgr_cfg = ManagerConfig::default();
    mgr_cfg.models_dir = Some(models_dir.clone());
    mgr_cfg.loras_dir = Some(loras_dir.clone());
    mgr_cfg.default_device = "cpu".into();
    mgr_cfg.preload_spec = "none".into();
    mgr_cfg.max_loaded = 2;

    let mgr = ModelManager::new(mgr_cfg).await.unwrap();
    assert!(mgr.loaded_names().is_empty());

    let batcher = NativeBatcher::new(Arc::clone(&mgr), 2.0, 8);
    let state = AppState::new(
        Arc::clone(&mgr),
        Arc::clone(&batcher),
        ServerHttpConfig {
            api_key: Some("test-key-123".into()),
            max_concurrent: 64,
            allow_model_download: true,
            runtime_assets_dir: None,
            datasets_dir: Some(_tmp.path().join("datasets")),
            vision_worker_url: None,
            vision_cfg: None,
        },
    );
    let app = build_router(state);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let srv = tokio::spawn(async move {
        let listener = listener.tap_io(|s| {
            let _ = s.set_nodelay(true);
        });
        axum::serve(listener, app).await.unwrap();
    });

    let client = reqwest::Client::new();
    let auth = ("Authorization", "Bearer test-key-123");

    // 1. Unauthenticated /health returns minimal {"status": "ok"}; authenticated returns full schema
    let h_unauth: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(h_unauth, json!({"status": "ok"}));

    let h_auth: Value = client
        .get(format!("{base}/health"))
        .header(auth.0, auth.1)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(h_auth["loaded"], json!([]));
    assert_eq!(h_auth["device_is_preference"], json!(true));

    // 2. Unauthenticated /v1/admin/models -> 401; authenticated lists 3 checkpoints + 1 LoRA unloaded
    let adm_401 = client
        .get(format!("{base}/v1/admin/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(adm_401.status(), 401);

    let adm_list: Value = client
        .get(format!("{base}/v1/admin/models"))
        .header(auth.0, auth.1)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(adm_list["models"].as_array().unwrap().len(), 4);

    // 3. Explicit Admin Load `multilingual`
    let load_resp = client
        .post(format!("{base}/v1/admin/models/load"))
        .header(auth.0, auth.1)
        .json(&json!({"model": "multilingual", "quant": "q8_0"}))
        .send()
        .await
        .unwrap();
    assert_eq!(load_resp.status(), 200);
    assert_eq!(mgr.loaded_names(), vec!["multilingual"]);

    // 4. Concurrent burst on `/v1/systemone` + headers + abstention check
    let q_payload = json!({
        "dept": {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": {"billing": "Payment", "tech": "Crash"}
        },
        "sev": {
            "type": "score",
            "instructions": "Severity",
            "criteria": ["low", "med", "high"]
        }
    });
    let mut tasks = Vec::new();
    for i in 0..8 {
        let c = client.clone();
        let b = base.clone();
        let qp = q_payload.clone();
        tasks.push(tokio::spawn(async move {
            c.post(format!("{b}/v1/systemone"))
                .header("Authorization", "Bearer test-key-123")
                .json(&json!({
                    "state": format!("Xin chào, đơn hàng #{i} của tôi bị trừ tiền hai lần!"),
                    "questions": qp,
                    "min_confidence": 0.99
                }))
                .send()
                .await
                .unwrap()
        }));
    }
    for t in tasks {
        let r = t.await.unwrap();
        assert_eq!(r.status(), 200);
        assert!(r.headers().contains_key("server-timing"));
        assert!(r.headers().contains_key("x-inference-time-ms"));
        let body: Value = r.json().await.unwrap();
        assert_eq!(body["routing"]["model"], "multilingual");
        assert!(body["answers"]["dept"]["x_jev_confidence"].is_number());
        assert!(body["answers"]["dept"]["abstention"].is_string());
    }

    // 5. `/v1/systemone/batch` mixed Vietnamese + English preserves exact order & lazy-loads `english`
    let batch_resp = client
        .post(format!("{base}/v1/systemone/batch"))
        .header(auth.0, auth.1)
        .json(&json!({
            "states": [
                "Xin chào, hỗ trợ hoàn tiền giúp tôi",
                "Please refund the duplicate charge on my invoice immediately",
                "Cảm ơn đội ngũ hỗ trợ rất nhiều"
            ],
            "questions": q_payload
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(batch_resp.status(), 200);
    let batch_val: Value = batch_resp.json().await.unwrap();
    let res_arr = batch_val["results"].as_array().unwrap();
    assert_eq!(res_arr.len(), 3);
    assert_eq!(res_arr[0]["routing"]["model"], "multilingual");
    assert_eq!(res_arr[1]["routing"]["model"], "english");
    assert_eq!(res_arr[2]["routing"]["model"], "multilingual");
    assert_eq!(mgr.loaded_names(), vec!["english", "multilingual"]);

    // 6. Multi-LoRA (`multilingual:vi-support`) shifts logits while base `multilingual` stays intact
    let base_out: Value = client
        .post(format!("{base}/v1/systemone"))
        .header(auth.0, auth.1)
        .json(&json!({
            "state": "Đơn hàng bị lỗi thanh toán",
            "questions": q_payload,
            "model": "multilingual"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let lora_out: Value = client
        .post(format!("{base}/v1/systemone"))
        .header(auth.0, auth.1)
        .json(&json!({
            "state": "Đơn hàng bị lỗi thanh toán",
            "questions": q_payload,
            "model": "multilingual:vi-support"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(lora_out["routing"]["adapter"], "vi-support");
    assert_ne!(
        base_out["answers"]["sev"]["score"],
        lora_out["answers"]["sev"]["score"],
        "LoRA adapter should deterministically change output distribution"
    );

    // 6b. Hot-reload discovered LoRA (`{"model": "multilingual:vi-support"}` WITHOUT `"path"`):
    // - Corrupt file on disk -> 422 while live v1 LoRA keeps serving exact v1 outputs!
    // - Valid v2 weights on disk -> 200 OK, version increments, and v2 weights take effect!
    let lora_disk_file = loras_dir.join("vi-support.safetensors");
    atomic_replace_file(&lora_disk_file, b"CORRUPT_LORA_SAFETENSORS");
    let bad_lora_reload = client
        .post(format!("{base}/v1/admin/reload"))
        .header(auth.0, auth.1)
        .json(&json!({"model": "multilingual:vi-support"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_lora_reload.status(), 422);

    let lora_still_v1: Value = client
        .post(format!("{base}/v1/systemone"))
        .header(auth.0, auth.1)
        .json(&json!({
            "state": "Đơn hàng bị lỗi thanh toán",
            "questions": q_payload,
            "model": "multilingual:vi-support"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        lora_still_v1["answers"]["sev"]["score"],
        lora_out["answers"]["sev"]["score"],
        "corrupt LoRA reload must keep live v1 adapter completely intact"
    );

    let lora_v2_bytes = LoraAdapter::build_synthetic_safetensors(128, 2, 4, 16.0, -5.5).unwrap();
    atomic_replace_file(&lora_disk_file, &lora_v2_bytes);
    let good_lora_reload = client
        .post(format!("{base}/v1/admin/reload"))
        .header(auth.0, auth.1)
        .json(&json!({"model": "multilingual:vi-support"}))
        .send()
        .await
        .unwrap();
    assert_eq!(good_lora_reload.status(), 200);

    let lora_v2_out: Value = client
        .post(format!("{base}/v1/systemone"))
        .header(auth.0, auth.1)
        .json(&json!({
            "state": "Đơn hàng bị lỗi thanh toán",
            "questions": q_payload,
            "model": "multilingual:vi-support"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_ne!(
        lora_v2_out["answers"]["sev"]["score"],
        lora_out["answers"]["sev"]["score"],
        "v2 LoRA hot-reload without path must update live adapter weights"
    );

    // Also verify empty-body `POST /v1/admin/reload` (`{}`) reloads active checkpoints & discovered LoRAs!
    let reload_all_resp = client
        .post(format!("{base}/v1/admin/reload"))
        .header(auth.0, auth.1)
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(reload_all_resp.status(), 200);

    // 7. LRU eviction (`max_loaded = 2`): loading `typed-decisions` keeps loaded count == 2
    let load_td = client
        .post(format!("{base}/v1/admin/models/load"))
        .header(auth.0, auth.1)
        .json(&json!({"model": "typed-decisions"}))
        .send()
        .await
        .unwrap();
    assert_eq!(load_td.status(), 200);
    assert_eq!(mgr.loaded_names().len(), 2);

    // 8. Zero-downtime hot-reload safety: replacing disk file with corrupt weights returns 422 while live model serves 200!
    let ml_st = models_dir.join("multilingual/model.safetensors");
    let valid_bytes = std::fs::read(&ml_st).unwrap();
    atomic_replace_file(&ml_st, b"CORRUPT_SAFETENSORS_HEADER");

    let bad_reload = client
        .post(format!("{base}/v1/admin/reload"))
        .header(auth.0, auth.1)
        .json(&json!({"model": "multilingual"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_reload.status(), 422);

    // Live `multilingual` MUST still answer 200 OK!
    let still_alive = client
        .post(format!("{base}/v1/systemone"))
        .header(auth.0, auth.1)
        .json(&json!({
            "state": "Đơn hàng bị lỗi thanh toán",
            "questions": q_payload,
            "model": "multilingual"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(still_alive.status(), 200);

    // Restore valid weights and hot-reload -> 200 OK!
    atomic_replace_file(&ml_st, &valid_bytes);
    let good_reload = client
        .post(format!("{base}/v1/admin/reload"))
        .header(auth.0, auth.1)
        .json(&json!({"model": "multilingual"}))
        .send()
        .await
        .unwrap();
    assert_eq!(good_reload.status(), 200);

    // 9. Playground + Browser SDK + `.layaq` on-the-fly download + validation edge cases
    let pg = client.get(format!("{base}/playground")).send().await.unwrap();
    assert_eq!(pg.status(), 200);
    let pg_text = pg.text().await.unwrap();
    assert!(pg_text.contains("Laya"));

    let layaq_dl = client
        .get(format!("{base}/sdk/models/multilingual/model.q8_0.layaq"))
        .header(auth.0, auth.1)
        .send()
        .await
        .unwrap();
    assert_eq!(layaq_dl.status(), 200);
    assert!(!layaq_dl.bytes().await.unwrap().is_empty());

    let lora_dl = client
        .get(format!("{base}/sdk/loras/vi-support.safetensors"))
        .header(auth.0, auth.1)
        .send()
        .await
        .unwrap();
    assert_eq!(lora_dl.status(), 200);

    let refused = client
        .post(format!("{base}/v1/systemone"))
        .header(auth.0, auth.1)
        .json(&json!({"state": "hi", "questions": q_payload, "hooks": true}))
        .send()
        .await
        .unwrap();
    assert_eq!(refused.status(), 422);

    let lone_surrogate = client
        .post(format!("{base}/v1/systemone"))
        .header(auth.0, auth.1)
        .header("content-type", "application/json")
        .body(r#"{"state": "bad \ud800 surrogate", "questions": {"q": {"type": "noul", "instructions": "ok"}}}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(lone_surrogate.status(), 400);

    let oversized = client
        .post(format!("{base}/v1/systemone"))
        .header(auth.0, auth.1)
        .header("content-type", "application/json")
        .body(vec![b' '; 2 * 1024 * 1024 + 1024])
        .send()
        .await
        .unwrap();
    assert_eq!(oversized.status(), 413);

    // Explicit unload
    let unl = client
        .post(format!("{base}/v1/admin/models/unload"))
        .header(auth.0, auth.1)
        .json(&json!({"model": "multilingual"}))
        .send()
        .await
        .unwrap();
    assert_eq!(unl.status(), 200);
    assert!(!mgr.loaded_names().contains(&"multilingual".to_string()));

    srv.abort();
}

#[tokio::test]
async fn test_cli_doctor_benchmark_predict_and_export() {
    let (tmp, models_dir, loras_dir) = setup_test_models_tree();

    let doc = run_doctor(&DoctorArgs {
        models_dir: Some(models_dir.clone()),
        loras_dir: Some(loras_dir.clone()),
        device: "cpu".into(),
        quant: "q8_0".into(),
        threads: "2".into(),
        port: 0,
        json: true,
    })
    .unwrap();
    assert_eq!(doc["selftest"]["passed"], json!(true));
    assert_eq!(doc["selftest"]["deterministic"], json!(true));

    let bench = run_benchmark(&BenchmarkArgs {
        models_dir: Some(models_dir.clone()),
        models: "multilingual".into(),
        devices: "cpu".into(),
        quant: "q8_0".into(),
        threads: "2".into(),
        warmup: 1,
        iters: 2,
        json: true,
    })
    .unwrap();
    assert_eq!(bench["results"].as_array().unwrap().len(), 1);

    let pred = run_predict(&PredictArgs {
        state: "Xin chào hỗ trợ khách hàng".into(),
        questions: r#"{"ok":{"type":"noul","instructions":"Is greeting?"}}"#.into(),
        model: Some("multilingual:vi-support".into()),
        models_dir: Some(models_dir.clone()),
        loras_dir: Some(loras_dir.clone()),
        device: "cpu".into(),
        quant: "q8_0".into(),
        threads: "2".into(),
        max_len: None,
        head_max_len: None,
        lang: None,
        min_confidence: None,
        jev_strict: false,
    })
    .await
    .unwrap();
    assert!(pred["answers"]["ok"]["noul"].is_number());

    let export_dir = tmp.path().join("exported_bundle");
    let exp = run_export(&ExportArgs {
        model: "multilingual".into(),
        models_dir: Some(models_dir),
        loras_dir: Some(loras_dir),
        lora: Some("vi-support".into()),
        quant: "q8_0".into(),
        out: export_dir.clone(),
    })
    .unwrap();
    assert_eq!(exp["weights_file"], "model.q8_0.layaq");

    // Verify exported `.layaq` bundle opens directly as a valid checkpoint!
    let exp_cfg = CheckpointConfig::from_checkpoint_dir(&export_dir).unwrap();
    let exp_w = LayaModelWeights::open_checkpoint_dir(
        &export_dir,
        &exp_cfg.encoder,
        exp_cfg.agent.head_layers,
    )
    .unwrap();
    assert_eq!(exp_w.encoder_layers.len(), 2);
    assert!(export_dir.join("vi-support.safetensors").is_file());
}

#[tokio::test]
async fn test_phase3_mcp_stdio_http_template_feedback_prelabel_train_and_skill_zip() {
    use std::process::Stdio;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    let (tmp, models_dir, loras_dir) = setup_test_models_tree();
    let datasets_dir = tmp.path().join("datasets");

    let mut mgr_cfg = ManagerConfig::default();
    mgr_cfg.models_dir = Some(models_dir.clone());
    mgr_cfg.loras_dir = Some(loras_dir.clone());
    mgr_cfg.default_device = "cpu".into();
    mgr_cfg.preload_spec = "multilingual".into();

    let mgr = ModelManager::new(mgr_cfg).await.unwrap();
    let batcher = NativeBatcher::new(Arc::clone(&mgr), 1.0, 8);
    let state = AppState::new(
        Arc::clone(&mgr),
        Arc::clone(&batcher),
        ServerHttpConfig {
            api_key: Some("mcp-secret-99".into()),
            max_concurrent: 64,
            allow_model_download: true,
            runtime_assets_dir: None,
            datasets_dir: Some(datasets_dir.clone()),
            vision_worker_url: None,
            vision_cfg: None,
        },
    );
    let app = build_router(state);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let srv = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let client = reqwest::Client::new();
    let auth = ("Authorization", "Bearer mcp-secret-99");

    let questions = json!({
        "dept": {
            "type": "choice",
            "instructions": "Phân loại yêu cầu khách hàng",
            "criteria": {
                "billing": "Hoàn tiền, trừ tiền trùng",
                "tech": "Lỗi ứng dụng, đăng nhập"
            }
        },
        "sev": {
            "type": "score",
            "instructions": "Mức độ nghiêm trọng",
            "criteria": ["low", "medium", "high"]
        },
        "urgent": {
            "type": "noul",
            "instructions": "Cần xử lý khẩn cấp?"
        }
    });

    // 1. Streamable HTTP MCP (`POST /mcp`): auth check, initialize, notification 202, tools/list, tools/call
    let mcp_401 = client
        .post(format!("{base}/mcp"))
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "ping"}))
        .send()
        .await
        .unwrap();
    assert_eq!(mcp_401.status(), 401);

    let mcp_init: Value = client
        .post(format!("{base}/mcp"))
        .header(auth.0, auth.1)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0.1"}
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mcp_init["result"]["protocolVersion"], "2025-03-26");

    let mcp_notif = client
        .post(format!("{base}/mcp"))
        .header(auth.0, auth.1)
        .json(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        .send()
        .await
        .unwrap();
    assert_eq!(mcp_notif.status(), 202);

    let mcp_tools: Value = client
        .post(format!("{base}/mcp"))
        .header(auth.0, auth.1)
        .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let tool_names: Vec<&str> = mcp_tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for expected_tool in [
        "laya_decide",
        "laya_decide_batch",
        "laya_route",
        "laya_models",
        "laya_load_model",
        "laya_unload_model",
        "laya_reload",
        "laya_doctor",
        "laya_train",
        "laya_train_status",
    ] {
        assert!(
            tool_names.contains(&expected_tool),
            "missing MCP tool {expected_tool}"
        );
    }

    let mcp_decide: Value = client
        .post(format!("{base}/mcp"))
        .header(auth.0, auth.1)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "laya_decide",
                "arguments": {
                    "state": "Đơn hàng bị trừ tiền hai lần, hoàn tiền giúp tôi",
                    "questions": questions,
                    "model": "multilingual",
                    "min_confidence": 0.80
                }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mcp_decide["result"]["isError"], json!(false));
    assert!(mcp_decide["result"]["structuredContent"]["answers"]["dept"]["choice"].is_string());

    let mcp_doc: Value = client
        .post(format!("{base}/mcp"))
        .header(auth.0, auth.1)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "laya_doctor", "arguments": {}}
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mcp_doc["result"]["structuredContent"]["status"], "ok");

    // 2. `laya-server mcp --remote URL --api-key KEY` stdio proxy test!
    let bin_path = env!("CARGO_BIN_EXE_laya-server");
    let mut child = tokio::process::Command::new(bin_path)
        .args(["mcp", "--remote", &base, "--api-key", "mcp-secret-99"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let mut c_in = child.stdin.take().unwrap();
    let mut c_out = BufReader::new(child.stdout.take().unwrap()).lines();

    c_in.write_all(
        b"{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2024-11-05\"}}\n",
    )
    .await
    .unwrap();
    c_in.write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
        .await
        .unwrap();
    c_in.write_all(
        b"{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"laya_models\",\"arguments\":{}}}\n",
    )
    .await
    .unwrap();
    c_in.flush().await.unwrap();

    let line1: Value = serde_json::from_str(&c_out.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(line1["id"], 10);
    assert_eq!(line1["result"]["protocolVersion"], "2024-11-05");

    // Notification must NOT emit a line; next line must be id=11 (`laya_models`)!
    let line2: Value = serde_json::from_str(&c_out.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(line2["id"], 11);
    assert_eq!(line2["result"]["isError"], false);
    assert!(line2["result"]["structuredContent"]["models"].is_array());
    drop(c_in);
    let _ = child.wait().await;

    // 3. `POST /v1/admin/template` (UTF-8 BOM CSV + JSONL)
    let tpl_csv: Value = client
        .post(format!("{base}/v1/admin/template"))
        .header(auth.0, auth.1)
        .json(&json!({"questions": questions, "format": "csv"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let csv_content = tpl_csv["content"].as_str().unwrap();
    assert!(csv_content.starts_with('\u{FEFF}'), "CSV template must start with UTF-8 BOM");
    assert_eq!(tpl_csv["rows"], 2);

    let tpl_jsonl: Value = client
        .post(format!("{base}/v1/admin/template"))
        .header(auth.0, auth.1)
        .json(&json!({"questions": questions, "format": "jsonl"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        tpl_jsonl["content"]
            .as_str()
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count(),
        2
    );

    // 4. `POST /v1/admin/feedback` + `GET /v1/admin/feedback` + typo rejection (422)
    let bad_fb = client
        .post(format!("{base}/v1/admin/feedback"))
        .header(auth.0, auth.1)
        .json(&json!({
            "state": "Đơn hàng lỗi",
            "questions": questions,
            "labels": {"dept": "biling", "sev": 1, "urgent": true}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_fb.status(), 422);
    let bad_fb_val: Value = bad_fb.json().await.unwrap();
    assert_eq!(bad_fb_val["errors"][0]["suggestion"], "billing");

    for i in 0..6 {
        let fb_ok = client
            .post(format!("{base}/v1/admin/feedback"))
            .header(auth.0, auth.1)
            .json(&json!({
                "state": format!("Khách hàng #{i} bị trừ tiền trùng hai lần qua thẻ tín dụng"),
                "questions": questions,
                "labels": {
                    "dept": if i % 2 == 0 { "billing" } else { "tech" },
                    "sev": i % 3,
                    "urgent": i % 2 == 0
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(fb_ok.status(), 200);
    }

    let fb_get: Value = client
        .get(format!("{base}/v1/admin/feedback?dataset=feedback"))
        .header(auth.0, auth.1)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fb_get["count"], 6);
    assert_eq!(fb_get["preview"].as_array().unwrap().len(), 6);

    // 5. `POST /v1/admin/prelabel` (active-learning uncertainty sorting + BOM CSV)
    let prelabel_resp: Value = client
        .post(format!("{base}/v1/admin/prelabel"))
        .header(auth.0, auth.1)
        .json(&json!({
            "states": [
                "Đơn hàng bị trừ tiền hai lần, hoàn tiền gấp",
                "Ứng dụng báo lỗi HTTP 500 khi đăng nhập",
                "Cho hỏi phí giao hàng nội thành"
            ],
            "questions": questions,
            "model": "multilingual",
            "min_confidence": 0.99
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(prelabel_resp["total"], 3);
    assert!(prelabel_resp["csv"].as_str().unwrap().starts_with('\u{FEFF}'));
    let pre_rows = prelabel_resp["rows"].as_array().unwrap();
    assert!(
        pre_rows[0]["min_confidence"].as_f64().unwrap()
            <= pre_rows[2]["min_confidence"].as_f64().unwrap()
    );

    // 6. `POST /v1/admin/train`: 422 row validation on typo + end-to-end `calibrate` + auto_reload!
    let bad_train = client
        .post(format!("{base}/v1/admin/train"))
        .header(auth.0, auth.1)
        .json(&json!({
            "base_model": "multilingual",
            "adapter_name": "vi-cal-bad",
            "mode": "calibrate",
            "questions": questions,
            "csv": "\u{FEFF}state,dept,sev,urgent\n\"Đơn hàng 1\",billing,1,true\n\"Đơn hàng 2\",biling,2,false\n"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_train.status(), 422);
    let bad_train_json: Value = bad_train.json().await.unwrap();
    assert_eq!(bad_train_json["errors"][0]["row"], 2);
    assert_eq!(bad_train_json["errors"][0]["suggestion"], "billing");

    let submit_train: Value = client
        .post(format!("{base}/v1/admin/train"))
        .header(auth.0, auth.1)
        .json(&json!({
            "base_model": "multilingual",
            "adapter_name": "vi-cal-smoke",
            "mode": "calibrate",
            "device": "cpu",
            "questions": questions,
            "dataset_name": "feedback",
            "lang": "vi",
            "auto_reload": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let job_id = submit_train["job_id"].as_str().unwrap().to_string();

    let mut final_job = Value::Null;
    for _ in 0..600 {
        let j: Value = client
            .get(format!("{base}/v1/admin/train/{job_id}"))
            .header(auth.0, auth.1)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if matches!(j["status"].as_str(), Some("completed" | "failed")) {
            final_job = j;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert_eq!(final_job["status"], "completed", "job failed: {final_job}");
    assert_eq!(final_job["reloaded"], true);
    assert!(final_job["before"]["val_ece"].is_number());
    assert!(final_job["after"]["val_ece"].is_number());
    assert!(final_job["recommended_min_confidence"].is_number());
    assert!(loras_dir.join("vi-cal-smoke.adapter_config.json").is_file());

    // Query calibrated adapter live!
    let cal_infer = client
        .post(format!("{base}/v1/systemone"))
        .header(auth.0, auth.1)
        .json(&json!({
            "state": "Khách hàng báo bị trừ tiền trùng",
            "questions": questions,
            "model": "multilingual:vi-cal-smoke",
            "lang": "vi"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(cal_infer.status(), 200);
    let cal_body: Value = cal_infer.json().await.unwrap();
    assert_eq!(cal_body["routing"]["adapter"], "vi-cal-smoke");

    // 6b. Catalog deduplication & deleted-file pruning regression check (#67):
    // - After `explicit_path` auto-reload while `vi-cal-smoke.*` also lives in `loras_dir`,
    //   `/v1/admin/models` must contain EXACTLY 1 `multilingual:vi-cal-smoke` (`loaded`) row!
    let cat_after_train: Value = client
        .get(format!("{base}/v1/admin/models"))
        .header(auth.0, auth.1)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let smoke_rows: Vec<&Value> = cat_after_train["models"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["name"] == "multilingual:vi-cal-smoke")
        .collect();
    assert_eq!(
        smoke_rows.len(),
        1,
        "expected exactly 1 deduplicated multilingual:vi-cal-smoke row, got {smoke_rows:?}"
    );
    assert_eq!(smoke_rows[0]["status"], "loaded");

    // - Unload `multilingual:vi-cal-smoke`, delete `vi-cal-smoke.*` from `loras_dir`, and verify
    //   both `/v1/admin/reload` and `/v1/admin/models` prune the deleted adapter cleanly!
    let unl_smoke = client
        .post(format!("{base}/v1/admin/models/unload"))
        .header(auth.0, auth.1)
        .json(&json!({"model": "multilingual:vi-cal-smoke"}))
        .send()
        .await
        .unwrap();
    assert_eq!(unl_smoke.status(), 200);
    let _ = std::fs::remove_file(loras_dir.join("vi-cal-smoke.safetensors"));
    let _ = std::fs::remove_file(loras_dir.join("vi-cal-smoke.adapter_config.json"));

    let reload_after_del: Value = client
        .post(format!("{base}/v1/admin/reload"))
        .header(auth.0, auth.1)
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let lingering: Vec<&Value> = reload_after_del["models"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| {
            m["name"]
                .as_str()
                .is_some_and(|n| n.contains("vi-cal-smoke"))
        })
        .collect();
    assert!(
        lingering.is_empty(),
        "deleted LoRA must be pruned from catalog, found {lingering:?}"
    );

    // 7. `GET /sdk/laya-skill.zip` + `run_export_skill` CLI
    let zip_resp = client
        .get(format!("{base}/sdk/laya-skill.zip?base_url=http://10.0.0.42:7885"))
        .send()
        .await
        .unwrap();
    assert_eq!(zip_resp.status(), 200);
    let zip_bytes = zip_resp.bytes().await.unwrap();
    assert!(zip_bytes.starts_with(b"PK\x03\x04"));
    let zip_lossy = String::from_utf8_lossy(&zip_bytes);
    assert!(zip_lossy.contains("laya-system1/SKILL.md"));
    assert!(zip_lossy.contains("laya-system1/scripts/laya_client.py"));
    assert!(zip_lossy.contains("http://10.0.0.42:7885/mcp"));

    let skill_out_dir = tmp.path().join("skill_bundle");
    let exp_skill = run_export_skill(&ExportSkillArgs {
        out: skill_out_dir.clone(),
        server_url: "http://10.0.0.42:7885".into(),
        models_dir: Some(models_dir),
        loras_dir: Some(loras_dir),
        schema: Some(r#"{"dept":{"type":"choice","criteria":["billing","tech"]}}"#.into()),
    })
    .unwrap();
    assert!(exp_skill["zip_bytes"].as_u64().unwrap() > 1024);
    assert!(skill_out_dir.join("laya-system1/SKILL.md").is_file());
    assert!(skill_out_dir.join("laya-system1/mcp_config.example.json").is_file());
    assert!(skill_out_dir.join("laya-skill.zip").is_file());

    srv.abort();
}
