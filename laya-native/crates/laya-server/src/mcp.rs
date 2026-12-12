//! Native Rust Model Context Protocol (`MCP` `2025-03-26` & `2024-11-05`) server & remote proxy:
//! - Streamable HTTP `POST /mcp` mounted directly inside `laya-server serve` (0 extra VRAM)
//! - `stdio` transport via `laya-server mcp` (in-process local engine OR `--remote URL` HTTP proxy)

use crate::backends::discover_host_backends;
use crate::http::{
    AppState, execute_batch_inference, fetch_vision_admin_models, is_vision_model_name,
    is_vision_payload, proxy_vision_json,
};
use crate::trainer::{TrainJobRequest, parse_optional_min_conf};
use laya_core::{
    LayaError, MinConfidenceSpec, PredictOptions, QuantFormat, Result, lang::BUNDLE_REPO,
};
use serde_json::{Map, Value, json};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

pub const MCP_LATEST_VERSION: &str = "2025-03-26";
pub const MCP_LEGACY_VERSION: &str = "2024-11-05";

pub enum McpOutcome {
    NotificationAck,
    Response(Value),
}

/// Process a JSON-RPC 2.0 MCP payload (single object or batch array) against live `AppState`.
pub async fn handle_mcp_value(state: &Arc<AppState>, payload: Value) -> McpOutcome {
    match payload {
        Value::Array(items) => {
            if items.is_empty() {
                return McpOutcome::Response(jsonrpc_error(
                    Value::Null,
                    -32600,
                    "Invalid Request: empty batch array",
                ));
            }
            let mut responses = Vec::new();
            for item in items {
                if let Some(resp) = dispatch_single_rpc(state, item).await {
                    responses.push(resp);
                }
            }
            if responses.is_empty() {
                McpOutcome::NotificationAck
            } else {
                McpOutcome::Response(Value::Array(responses))
            }
        }
        single => match dispatch_single_rpc(state, single).await {
            Some(resp) => McpOutcome::Response(resp),
            None => McpOutcome::NotificationAck,
        },
    }
}

async fn dispatch_single_rpc(state: &Arc<AppState>, msg: Value) -> Option<Value> {
    let Some(obj) = msg.as_object() else {
        return Some(jsonrpc_error(
            Value::Null,
            -32600,
            "Invalid Request: expected JSON-RPC object",
        ));
    };

    let has_id = obj.contains_key("id");
    let req_id = obj.get("id").cloned().unwrap_or(Value::Null);

    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return if has_id {
            Some(jsonrpc_error(req_id, -32600, "Invalid Request: missing 'method'"))
        } else {
            None
        };
    };

    // Notifications (no `id`) never produce a JSON-RPC response object.
    if !has_id || method.starts_with("notifications/") {
        return None;
    }

    let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));

    let response = match method {
        "initialize" => {
            let requested_ver = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or(MCP_LATEST_VERSION);
            let negotiated = if requested_ver == MCP_LEGACY_VERSION {
                MCP_LEGACY_VERSION
            } else {
                MCP_LATEST_VERSION
            };
            jsonrpc_ok(
                req_id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "laya-server",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                    "instructions": "Laya System-1 fast calibrated decision engine (~3.7ms choice/score/noul decisions, Multi-LoRA routing, model lifecycle, and Calibration/LoRA/Fine-Tune jobs)."
                }),
            )
        }
        "ping" => jsonrpc_ok(req_id, json!({})),
        "tools/list" => jsonrpc_ok(req_id, json!({ "tools": mcp_tool_definitions() })),
        "resources/list" => jsonrpc_ok(req_id, json!({ "resources": [] })),
        "prompts/list" => jsonrpc_ok(req_id, json!({ "prompts": [] })),
        "tools/call" => {
            let Some(pobj) = params.as_object() else {
                return Some(jsonrpc_error(
                    req_id,
                    -32602,
                    "Invalid params: 'params' must be an object",
                ));
            };
            let Some(tool_name) = pobj.get("name").and_then(Value::as_str) else {
                return Some(jsonrpc_error(
                    req_id,
                    -32602,
                    "Invalid params: missing tool 'name'",
                ));
            };
            let args = match pobj.get("arguments") {
                None | Some(Value::Null) => Map::new(),
                Some(Value::Object(m)) => m.clone(),
                _ => {
                    return Some(jsonrpc_error(
                        req_id,
                        -32602,
                        "Invalid params: 'arguments' must be an object",
                    ));
                }
            };
            if !is_known_tool(tool_name) {
                return Some(jsonrpc_error(
                    req_id,
                    -32602,
                    format!("Unknown MCP tool '{tool_name}'"),
                ));
            }
            match execute_tool_call(state, tool_name, args).await {
                Ok(val) => {
                    let text = serde_json::to_string(&val).unwrap_or_else(|_| "{}".into());
                    jsonrpc_ok(
                        req_id,
                        json!({
                            "content": [{ "type": "text", "text": text }],
                            "structuredContent": val,
                            "isError": false,
                        }),
                    )
                }
                Err(err_msg) => {
                    let err_val = json!({ "error": err_msg });
                    let text = serde_json::to_string(&err_val).unwrap_or(err_msg);
                    jsonrpc_ok(
                        req_id,
                        json!({
                            "content": [{ "type": "text", "text": text }],
                            "structuredContent": err_val,
                            "isError": true,
                        }),
                    )
                }
            }
        }
        other => jsonrpc_error(req_id, -32601, format!("Method not found: '{other}'")),
    };

    Some(response)
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i32, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        }
    })
}

fn is_known_tool(name: &str) -> bool {
    matches!(
        name,
        "laya_decide"
            | "laya_decide_batch"
            | "laya_route"
            | "laya_models"
            | "laya_load_model"
            | "laya_unload_model"
            | "laya_reload"
            | "laya_doctor"
            | "laya_train"
            | "laya_train_status"
    )
}

fn validate_mcp_model_spec(raw: &str) -> std::result::Result<(), String> {
    let trimmed = raw.trim();
    let base = trimmed.split_once(':').map(|(b, _)| b).unwrap_or(trimmed);
    let lower = base.to_ascii_lowercase();
    if lower == BUNDLE_REPO
        || lower == "convaiinnovations/laya-multilingual"
        || lower == "convaiinnovations/laya-typed-decisions"
    {
        return Ok(());
    }
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") || base.starts_with('.') {
        return Err(format!(
            "Invalid model specifier '{trimmed}': filesystem paths are not allowed."
        ));
    }
    Ok(())
}

async fn execute_tool_call(
    state: &Arc<AppState>,
    tool_name: &str,
    args: Map<String, Value>,
) -> std::result::Result<Value, String> {
    match tool_name {
        "laya_decide" => {
            if is_vision_payload(&args) {
                let base = state.cfg.vision_worker_url.as_deref().ok_or_else(|| {
                    "Image inputs require a vision worker (--vision-worker-url).".to_string()
                })?;
                let payload = Value::Object(args);
                let (code, val) = proxy_vision_json(
                    base,
                    "POST",
                    "/v1/systemone",
                    Some(&payload),
                    std::time::Duration::from_secs(30),
                )
                .await?;
                if (200..300).contains(&code) {
                    return Ok(val);
                }
                return Err(val
                    .get("detail")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("Vision worker HTTP {code}: {val}")));
            }
            let state_val = args
                .get("state")
                .filter(|v| !v.is_null())
                .cloned()
                .ok_or_else(|| "'state' is required.".to_string())?;
            let questions_val = args
                .get("questions")
                .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
                .cloned()
                .ok_or_else(|| "'questions' must be a non-empty object.".to_string())?;
            let explicit_model = match args.get("model").filter(|v| !v.is_null()) {
                None => None,
                Some(Value::String(s)) if !s.trim().is_empty() => {
                    validate_mcp_model_spec(s)?;
                    Some(s.clone())
                }
                Some(_) => return Err("'model' must be a string.".into()),
            };
            let min_confidence = match args.get("min_confidence").filter(|v| !v.is_null()) {
                None => None,
                Some(v) => Some(MinConfidenceSpec::from_json(v).map_err(|e| e.to_string())?),
            };
            let lang = args.get("lang").and_then(Value::as_str).map(str::to_string);
            let opts = PredictOptions {
                max_len: args.get("max_len").and_then(Value::as_u64).map(|n| n as usize),
                head_max_len: args
                    .get("head_max_len")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize),
                lang: lang.clone(),
                min_confidence,
                jev_strict: state.manager.cfg.jev_strict,
                route: None,
            };
            let (mut res, infer_ms) = state
                .batcher
                .submit_single(
                    state_val,
                    questions_val,
                    explicit_model.as_deref(),
                    args.get("task").and_then(Value::as_str),
                    lang.as_deref(),
                    args.get("lang_guess").and_then(Value::as_str),
                    opts,
                )
                .await
                .map_err(|e| e.to_string())?;
            if let Some(obj) = res.as_object_mut() {
                obj.insert("inference_ms".into(), json!((infer_ms * 1000.0).round() / 1000.0));
            }
            Ok(res)
        }
        "laya_decide_batch" => {
            if is_vision_payload(&args) {
                let base = state.cfg.vision_worker_url.as_deref().ok_or_else(|| {
                    "Image inputs require a vision worker (--vision-worker-url).".to_string()
                })?;
                let payload = Value::Object(args);
                let (code, val) = proxy_vision_json(
                    base,
                    "POST",
                    "/v1/systemone/batch",
                    Some(&payload),
                    std::time::Duration::from_secs(30),
                )
                .await?;
                if (200..300).contains(&code) {
                    return Ok(val);
                }
                return Err(val
                    .get("detail")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("Vision worker HTTP {code}: {val}")));
            }
            let states_arr = args
                .get("states")
                .and_then(Value::as_array)
                .ok_or_else(|| "'states' must be a JSON array of 1..=64 items.".to_string())?;
            if states_arr.is_empty() || states_arr.len() > 64 {
                return Err(format!(
                    "'states' must contain 1..=64 items, got {}.",
                    states_arr.len()
                ));
            }
            if states_arr.iter().any(Value::is_null) {
                return Err("Items in 'states' must not be null.".into());
            }
            let questions_val = args
                .get("questions")
                .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
                .cloned()
                .ok_or_else(|| "'questions' must be a non-empty object.".to_string())?;
            let explicit_model = match args.get("model").filter(|v| !v.is_null()) {
                None => None,
                Some(Value::String(s)) if !s.trim().is_empty() => {
                    validate_mcp_model_spec(s)?;
                    Some(s.clone())
                }
                Some(_) => return Err("'model' must be a string.".into()),
            };
            let min_confidence = match args.get("min_confidence").filter(|v| !v.is_null()) {
                None => None,
                Some(v) => Some(MinConfidenceSpec::from_json(v).map_err(|e| e.to_string())?),
            };
            let lang = args.get("lang").and_then(Value::as_str).map(str::to_string);
            let base_opts = PredictOptions {
                max_len: None,
                head_max_len: None,
                lang: lang.clone(),
                min_confidence,
                jev_strict: state.manager.cfg.jev_strict,
                route: None,
            };
            let (results, infer_ms) = execute_batch_inference(
                state,
                states_arr,
                &questions_val,
                explicit_model.as_deref(),
                args.get("task").and_then(Value::as_str),
                lang.as_deref(),
                args.get("lang_guess").and_then(Value::as_str),
                &base_opts,
            )
            .await
            .map_err(|e| e.to_string())?;
            Ok(json!({
                "results": results,
                "inference_ms": (infer_ms * 1000.0).round() / 1000.0,
            }))
        }
        "laya_route" => {
            let state_val = args
                .get("state")
                .filter(|v| !v.is_null())
                .ok_or_else(|| "'state' is required.".to_string())?;
            let qids: Vec<&str> = match args.get("questions") {
                Some(Value::Object(m)) => m.keys().map(String::as_str).collect(),
                _ => Vec::new(),
            };
            let explicit_model = match args.get("model").filter(|v| !v.is_null()) {
                None => None,
                Some(Value::String(s)) if !s.trim().is_empty() => {
                    validate_mcp_model_spec(s)?;
                    Some(s.as_str())
                }
                Some(_) => return Err("'model' must be a string.".into()),
            };
            let rd = state.manager.resolve_route(
                state_val,
                &qids,
                explicit_model,
                args.get("task").and_then(Value::as_str),
                args.get("lang").and_then(Value::as_str),
                args.get("lang_guess").and_then(Value::as_str),
            );
            let mut out = Map::new();
            out.insert("model".into(), json!(rd.model));
            out.insert("repo".into(), json!(rd.repo));
            out.insert("reason".into(), json!(rd.reason));
            if let Some(ad) = rd.adapter {
                out.insert("adapter".into(), json!(ad));
            }
            Ok(Value::Object(out))
        }
        "laya_models" => {
            let mut models_val = serde_json::to_value(state.manager.catalog_snapshot().await)
                .unwrap_or_else(|_| json!([]));
            if let Some(vision_entries) = fetch_vision_admin_models(state).await
                && let Some(arr) = models_val.as_array_mut()
            {
                arr.extend(vision_entries);
            }
            let cfg = &state.manager.cfg;
            Ok(json!({
                "models": models_val,
                "preload": cfg.preload_spec,
                "lazy_auto_load": cfg.lazy_auto_load,
                "max_loaded": cfg.max_loaded,
                "idle_unload_secs": cfg.idle_unload_secs,
                "default_device": cfg.default_device,
                "default_quant": cfg.default_quant.as_str(),
                "vision_enabled": state.cfg.vision_worker_url.is_some(),
            }))
        }
        "laya_load_model" => {
            let model = args
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "'model' is required.".to_string())?;
            if is_vision_model_name(model) {
                let base = state.cfg.vision_worker_url.as_deref().ok_or_else(|| {
                    "Vision worker is not configured (--vision-worker-url).".to_string()
                })?;
                let (code, val) = proxy_vision_json(
                    base,
                    "POST",
                    "/v1/admin/models/load",
                    Some(&json!({})),
                    std::time::Duration::from_secs(30),
                )
                .await?;
                if (200..300).contains(&code) {
                    return Ok(val);
                }
                return Err(format!("Vision load HTTP {code}: {val}"));
            }
            let quant_opt = match args
                .get("quant")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                None => None,
                Some(q) => Some(q.parse::<QuantFormat>().map_err(|e| e.to_string())?),
            };
            let dev_opt = args
                .get("device")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            state
                .manager
                .load_or_reload_model(model, dev_opt, quant_opt, None, false)
                .await
                .map_err(|e| e.to_string())?;
            let models = state.manager.catalog_snapshot().await;
            Ok(json!({
                "status": "loaded",
                "model": model,
                "models": models,
            }))
        }
        "laya_unload_model" => {
            let model = args
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "'model' is required.".to_string())?;
            if is_vision_model_name(model) {
                let base = state.cfg.vision_worker_url.as_deref().ok_or_else(|| {
                    "Vision worker is not configured (--vision-worker-url).".to_string()
                })?;
                let (code, val) = proxy_vision_json(
                    base,
                    "POST",
                    "/v1/admin/models/unload",
                    Some(&json!({})),
                    std::time::Duration::from_secs(15),
                )
                .await?;
                if (200..300).contains(&code) {
                    return Ok(val);
                }
                return Err(format!("Vision unload HTTP {code}: {val}"));
            }
            let removed = state.manager.unload_model(model).await;
            let models = state.manager.catalog_snapshot().await;
            Ok(json!({
                "status": if removed { "unloaded" } else { "not_loaded" },
                "model": model,
                "models": models,
            }))
        }
        "laya_reload" => {
            let model_opt = args
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let path_opt = args
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(std::path::PathBuf::from);
            if let Some(ref pb) = path_opt
                && pb.to_string_lossy().contains("..")
            {
                return Err("Relative '..' segments are not allowed in 'path'.".into());
            }
            if let Some(m) = model_opt {
                state
                    .manager
                    .load_or_reload_model(m, None, None, path_opt.as_deref(), true)
                    .await
                    .map_err(|e| e.to_string())?;
                let models = state.manager.catalog_snapshot().await;
                Ok(json!({
                    "status": "reloaded",
                    "reloaded": [m],
                    "models": models,
                }))
            } else {
                let reloaded = state
                    .manager
                    .reload_all_active()
                    .await
                    .map_err(|e| e.to_string())?;
                let models = state.manager.catalog_snapshot().await;
                Ok(json!({
                    "status": "reloaded",
                    "reloaded": reloaded,
                    "models": models,
                }))
            }
        }
        "laya_doctor" => {
            let host = discover_host_backends();
            let health = state.manager.health_payload();
            let models = state.manager.catalog_snapshot().await;
            Ok(json!({
                "status": "ok",
                "health": health,
                "hardware": {
                    "os": host.hardware.os,
                    "arch": host.hardware.arch,
                    "cpu_model": host.hardware.cpu_model,
                    "simd_tier": host.hardware.simd_tier.as_str(),
                    "logical_cores": host.hardware.logical_cores,
                    "physical_or_big_cores": host.hardware.physical_cores,
                    "total_ram_mb": host.hardware.total_ram_bytes / (1024 * 1024),
                    "available_ram_mb": host.hardware.available_ram_bytes / (1024 * 1024),
                    "cuda_devices": host.hardware.cuda_devices,
                    "wgpu_adapters": host.wgpu_adapters,
                    "available_backends": host.available_backends,
                    "recommended_device": host.recommended_device,
                    "recommended_quant": host.recommended_quant,
                },
                "models": models,
            }))
        }
        "laya_train" => {
            let req: TrainJobRequest = serde_json::from_value(Value::Object(args))
                .map_err(|e| format!("Invalid train arguments: {e}"))?;
            let record = state
                .trainer
                .submit_job(req)
                .await
                .map_err(|f| f.detail)?;
            serde_json::to_value(record).map_err(|e| e.to_string())
        }
        "laya_train_status" => {
            if let Some(job_id) = args
                .get("job_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let job = state
                    .trainer
                    .get_job(job_id)
                    .await
                    .ok_or_else(|| format!("Training job '{job_id}' not found."))?;
                serde_json::to_value(job).map_err(|e| e.to_string())
            } else {
                let jobs = state.trainer.list_jobs().await;
                Ok(json!({ "jobs": jobs }))
            }
        }
        _ => {
            let _ = parse_optional_min_conf(None, 0.85);
            Err(format!("Unsupported tool '{tool_name}'"))
        }
    }
}

pub fn mcp_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "laya_decide",
            "description": "Run fast calibrated System-1 structured decision inference (choice, score, noul) on text or image+text states (supports image URLs, data URIs, base64, base:lora routing, and min_confidence gating).",
            "inputSchema": {
                "type": "object",
                "required": ["state", "questions"],
                "properties": {
                    "state": { "description": "Input context (string, JSON object optionally containing 'image'/'images' URL or base64, or chat message array)." },
                    "image": { "type": "string", "description": "Optional image URL (http/https), data:image/...;base64,... URI, or raw base64 string (routes to vision model)." },
                    "images": { "type": "array", "items": { "type": "string" }, "description": "Optional array of image URLs or base64 strings." },
                    "questions": { "type": "object", "description": "Non-empty map of question_id -> {type: choice|score|noul, instructions, criteria}." },
                    "model": { "type": "string", "description": "Optional checkpoint ('multilingual', 'vision', 'english', 'typed-decisions') or 'base:lora' ('multilingual:vi-support')." },
                    "min_confidence": { "description": "Optional abstention threshold in [0.0, 1.0] or bucket map." },
                    "lang": { "type": "string", "description": "Optional ISO language code (e.g. 'vi', 'en') for per-language temperature calibration." }
                }
            }
        }),
        json!({
            "name": "laya_decide_batch",
            "description": "Run batched System-1 structured decisions across 1..=64 states sharing one questions dictionary in a single forward pass.",
            "inputSchema": {
                "type": "object",
                "required": ["states", "questions"],
                "properties": {
                    "states": { "type": "array", "minItems": 1, "maxItems": 64, "description": "Array of 1..=64 states." },
                    "questions": { "type": "object", "description": "Non-empty map of question_id -> QuestionSpec." },
                    "model": { "type": "string", "description": "Optional checkpoint or 'base:lora' spec." },
                    "min_confidence": { "description": "Optional abstention threshold in [0.0, 1.0] or bucket map." }
                }
            }
        }),
        json!({
            "name": "laya_route",
            "description": "Inspect which checkpoint and optional LoRA adapter Laya's language/task router selects for a state without running inference.",
            "inputSchema": {
                "type": "object",
                "required": ["state"],
                "properties": {
                    "state": { "description": "Input state to inspect." },
                    "questions": { "type": "object", "description": "Optional questions dictionary." },
                    "model": { "type": "string", "description": "Optional explicit model or 'base:lora'." },
                    "lang": { "type": "string", "description": "Optional language hint." }
                }
            }
        }),
        json!({
            "name": "laya_models",
            "description": "List all discovered checkpoints and Multi-LoRA / calibration adapters with loaded/unloaded status, device, quant, and memory_mb.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "laya_load_model",
            "description": "Eagerly load a checkpoint ('multilingual', 'english', 'typed-decisions') or 'base:lora' adapter into GPU/CPU memory.",
            "inputSchema": {
                "type": "object",
                "required": ["model"],
                "properties": {
                    "model": { "type": "string", "description": "Checkpoint or 'base:lora' name." },
                    "device": { "type": "string", "description": "Optional device override ('auto', 'cuda:0,cuda:1', 'webgpu', 'cpu')." },
                    "quant": { "type": "string", "description": "Optional quantization ('fp16', 'q8_0', 'q4_0', 'fp32')." }
                }
            }
        }),
        json!({
            "name": "laya_unload_model",
            "description": "Unload a checkpoint or LoRA adapter from GPU/CPU memory to free VRAM/RAM.",
            "inputSchema": {
                "type": "object",
                "required": ["model"],
                "properties": {
                    "model": { "type": "string", "description": "Checkpoint or 'base:lora' name to unload." }
                }
            }
        }),
        json!({
            "name": "laya_reload",
            "description": "Trigger atomic zero-downtime ArcSwap hot-reload of a specific checkpoint/LoRA or all active models.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": { "type": "string", "description": "Optional specific checkpoint or 'base:lora' (omit to reload all active)." },
                    "path": { "type": "string", "description": "Optional path to updated weights on server." }
                }
            }
        }),
        json!({
            "name": "laya_doctor",
            "description": "Inspect host hardware capabilities (CUDA GPUs, SIMD tier, WebGPU adapters, RAM), server health, and model catalog.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "laya_train",
            "description": "Launch an asynchronous Calibration, LoRA, LoRA+Calibrate, or Full Fine-Tune job with upfront dataset validation and optional auto hot-reload.",
            "inputSchema": {
                "type": "object",
                "required": ["adapter_name"],
                "properties": {
                    "base_model": { "type": "string", "default": "multilingual" },
                    "adapter_name": { "type": "string", "description": "Output adapter or checkpoint name (e.g. 'vi-support')." },
                    "mode": { "type": "string", "enum": ["calibrate", "lora", "lora+calibrate", "finetune"], "default": "lora+calibrate" },
                    "device": { "type": "string", "default": "auto" },
                    "questions": { "type": "object", "description": "Questions schema dictionary." },
                    "csv": { "type": "string", "description": "UTF-8 / UTF-8-BOM CSV dataset string." },
                    "jsonl": { "type": "string", "description": "JSONL dataset string." },
                    "dataset_name": { "type": "string", "description": "Named feedback dataset in datasets_dir." },
                    "rank": { "type": "integer", "default": 8 },
                    "alpha": { "type": "number", "default": 16.0 },
                    "epochs": { "type": "integer", "default": 3 },
                    "lr": { "type": "number", "default": 0.0001 },
                    "lang": { "type": "string", "description": "Optional ISO language code (e.g. 'vi')." },
                    "auto_reload": { "type": "boolean", "default": true }
                }
            }
        }),
        json!({
            "name": "laya_train_status",
            "description": "Poll live training/calibration job status, epoch/step/loss, before/after accuracy & ECE, and hot-reload status.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "job_id": { "type": "string", "description": "Specific job_id to inspect (omit to list all recent jobs)." }
                }
            }
        }),
    ]
}

// ---------------------------------------------------------------------------------------------
// `stdio` Transport Loop (In-Process Local OR `--remote URL` HTTP Proxy)
// ---------------------------------------------------------------------------------------------

pub enum McpStdioTarget {
    Local(Arc<AppState>),
    Remote {
        mcp_url: String,
        api_key: Option<String>,
    },
}

pub fn normalize_remote_mcp_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.ends_with("/mcp") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/mcp")
    }
}

pub async fn run_mcp_stdio_loop(target: McpStdioTarget) -> Result<()> {
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut reader = BufReader::new(stdin);

    while let Some((frame_bytes, use_content_length)) = read_next_stdio_frame(&mut reader).await? {
        let msg_val: Value = match serde_json::from_slice(&frame_bytes) {
            Ok(v) => v,
            Err(e) => {
                let err = jsonrpc_error(Value::Null, -32700, format!("Parse error: {e}"));
                write_stdio_frame(&mut stdout, &err, use_content_length).await?;
                continue;
            }
        };

        let outcome = match &target {
            McpStdioTarget::Local(state) => handle_mcp_value(state, msg_val).await,
            McpStdioTarget::Remote { mcp_url, api_key } => {
                proxy_mcp_to_remote(mcp_url, api_key.as_deref(), &msg_val).await
            }
        };

        if let McpOutcome::Response(resp_val) = outcome {
            write_stdio_frame(&mut stdout, &resp_val, use_content_length).await?;
        }
    }
    Ok(())
}

async fn read_next_stdio_frame<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
) -> Result<Option<(Vec<u8>, bool)>> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed
            .strip_prefix("Content-Length:")
            .or_else(|| trimmed.strip_prefix("content-length:"))
        {
            let len: usize = rest.trim().parse().map_err(|_| {
                LayaError::Config(format!("invalid MCP stdio Content-Length '{trimmed}'"))
            })?;
            // Consume remaining header lines up to blank `\r\n`
            loop {
                let mut hdr = String::new();
                let hn = reader.read_line(&mut hdr).await?;
                if hn == 0 || hdr.trim().is_empty() {
                    break;
                }
            }
            let mut body = vec![0u8; len];
            reader.read_exact(&mut body).await?;
            return Ok(Some((body, true)));
        }
        return Ok(Some((trimmed.as_bytes().to_vec(), false)));
    }
}

async fn write_stdio_frame<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    val: &Value,
    use_content_length: bool,
) -> Result<()> {
    let bytes = serde_json::to_vec(val)?;
    if use_content_length {
        let header = format!("Content-Length: {}\r\n\r\n", bytes.len());
        writer.write_all(header.as_bytes()).await?;
        writer.write_all(&bytes).await?;
    } else {
        writer.write_all(&bytes).await?;
        writer.write_all(b"\n").await?;
    }
    writer.flush().await?;
    Ok(())
}

pub async fn proxy_mcp_to_remote(
    mcp_url: &str,
    api_key: Option<&str>,
    msg_val: &Value,
) -> McpOutcome {
    let is_notification = msg_val
        .as_object()
        .is_some_and(|o| !o.contains_key("id"));
    let req_id = msg_val
        .as_object()
        .and_then(|o| o.get("id"))
        .cloned()
        .unwrap_or(Value::Null);

    let body_bytes = match serde_json::to_vec(msg_val) {
        Ok(b) => b,
        Err(e) => {
            return McpOutcome::Response(jsonrpc_error(
                req_id,
                -32603,
                format!("Failed serializing MCP request: {e}"),
            ));
        }
    };

    match http_post_json_bytes(mcp_url, api_key, &body_bytes).await {
        Ok((status, resp_bytes)) => {
            if is_notification || status == 202 || resp_bytes.iter().all(u8::is_ascii_whitespace) {
                return McpOutcome::NotificationAck;
            }
            if !(200..300).contains(&status) {
                let detail = String::from_utf8_lossy(&resp_bytes);
                return McpOutcome::Response(jsonrpc_error(
                    req_id,
                    -32000,
                    format!("Remote MCP HTTP {status}: {detail}"),
                ));
            }
            match serde_json::from_slice::<Value>(&resp_bytes) {
                Ok(v) => McpOutcome::Response(v),
                Err(e) => McpOutcome::Response(jsonrpc_error(
                    req_id,
                    -32700,
                    format!("Invalid JSON from remote MCP server: {e}"),
                )),
            }
        }
        Err(err_msg) => {
            if is_notification {
                McpOutcome::NotificationAck
            } else {
                McpOutcome::Response(jsonrpc_error(
                    req_id,
                    -32001,
                    format!("Remote MCP connection failed ({mcp_url}): {err_msg}"),
                ))
            }
        }
    }
}

/// Zero-dependency HTTP/1.1 `POST` client over `tokio::net::TcpStream` for `http://...` URLs
/// (with `ureq` TLS support when built with `--features download`).
pub async fn http_post_json_bytes(
    url: &str,
    api_key: Option<&str>,
    body: &[u8],
) -> std::result::Result<(u16, Vec<u8>), String> {
    if let Some(rest) = url.strip_prefix("http://") {
        let (authority, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/"),
        };
        let host_port = if authority.contains(':') {
            authority.to_string()
        } else {
            format!("{authority}:80")
        };

        let mut stream = tokio::net::TcpStream::connect(&host_port)
            .await
            .map_err(|e| format!("connect {host_port}: {e}"))?;
        let _ = stream.set_nodelay(true);

        let mut req_head = format!(
            "POST {path} HTTP/1.1\r\nHost: {authority}\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        if let Some(key) = api_key.map(str::trim).filter(|s| !s.is_empty()) {
            req_head.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        req_head.push_str("\r\n");

        stream
            .write_all(req_head.as_bytes())
            .await
            .map_err(|e| format!("write headers: {e}"))?;
        stream
            .write_all(body)
            .await
            .map_err(|e| format!("write body: {e}"))?;
        stream.flush().await.ok();

        let mut raw_resp = Vec::new();
        stream
            .read_to_end(&mut raw_resp)
            .await
            .map_err(|e| format!("read response: {e}"))?;
        return parse_http1_response(&raw_resp);
    }

    #[cfg(feature = "download")]
    if url.starts_with("https://") {
        let url_owned = url.to_string();
        let key_owned = api_key.map(str::to_string);
        let body_owned = body.to_vec();
        return tokio::task::spawn_blocking(move || -> std::result::Result<(u16, Vec<u8>), String> {
            let mut req = ureq::post(&url_owned)
                .header("Content-Type", "application/json")
                .header("Accept", "application/json");
            if let Some(ref k) = key_owned
                && !k.trim().is_empty()
            {
                req = req.header("Authorization", &format!("Bearer {}", k.trim()));
            }
            match req.send(&body_owned[..]) {
                Ok(mut resp) => {
                    let code = resp.status().as_u16();
                    let bytes = resp
                        .body_mut()
                        .read_to_vec()
                        .map_err(|e| format!("read body: {e}"))?;
                    Ok((code, bytes))
                }
                Err(ureq::Error::StatusCode(code)) => Ok((code, Vec::new())),
                Err(e) => Err(e.to_string()),
            }
        })
        .await
        .map_err(|e| e.to_string())?;
    }

    Err(format!(
        "Unsupported remote MCP URL '{url}' (expected http://host:port[/mcp])."
    ))
}

fn parse_http1_response(raw: &[u8]) -> std::result::Result<(u16, Vec<u8>), String> {
    let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err("Malformed HTTP response (missing header terminator).".into());
    };
    let head_str = String::from_utf8_lossy(&raw[..hdr_end]);
    let mut lines = head_str.lines();
    let status_line = lines.next().ok_or("Empty HTTP status line.")?;
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("Invalid HTTP status line '{status_line}'"))?;

    let mut is_chunked = false;
    let mut content_len: Option<usize> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim().to_ascii_lowercase();
            if kl == "transfer-encoding" && vl.contains("chunked") {
                is_chunked = true;
            } else if kl == "content-length"
                && let Ok(n) = vl.parse::<usize>()
            {
                content_len = Some(n);
            }
        }
    }

    let body_slice = &raw[hdr_end + 4..];
    if is_chunked {
        decode_chunked_body(body_slice).map(|b| (status_code, b))
    } else if let Some(cl) = content_len {
        let take = cl.min(body_slice.len());
        Ok((status_code, body_slice[..take].to_vec()))
    } else {
        Ok((status_code, body_slice.to_vec()))
    }
}

fn decode_chunked_body(mut buf: &[u8]) -> std::result::Result<Vec<u8>, String> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        let Some(crlf) = buf.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_hex = String::from_utf8_lossy(&buf[..crlf]);
        let clean_hex = size_hex.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(clean_hex, 16)
            .map_err(|_| format!("Invalid chunk length '{clean_hex}'"))?;
        buf = &buf[crlf + 2..];
        if chunk_len == 0 {
            break;
        }
        if buf.len() < chunk_len {
            return Err("Truncated HTTP chunked body.".into());
        }
        out.extend_from_slice(&buf[..chunk_len]);
        buf = &buf[chunk_len..];
        if buf.starts_with(b"\r\n") {
            buf = &buf[2..];
        }
    }
    Ok(out)
}
