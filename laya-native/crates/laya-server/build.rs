use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=assets");
    println!("cargo:rerun-if-changed=assets/playground.html");
    println!("cargo:rerun-if-changed=assets/sdk/laya-webgpu.js");
    println!("cargo:rerun-if-changed=assets/sdk/laya-webgpu.wasm");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let playground_src = manifest_dir.join("assets/playground.html");
    let playground_dst = out_dir.join("embedded_playground.html");
    if playground_src.is_file() {
        fs::copy(&playground_src, &playground_dst).unwrap();
        println!("cargo:rustc-cfg=has_playground_asset");
    } else {
        fs::write(&playground_dst, DEFAULT_FALLBACK_PLAYGROUND).unwrap();
    }

    let js_src = manifest_dir.join("assets/sdk/laya-webgpu.js");
    let js_dst = out_dir.join("embedded_laya_webgpu.js");
    if js_src.is_file() {
        fs::copy(&js_src, &js_dst).unwrap();
        println!("cargo:rustc-cfg=has_wasm_js_asset");
    } else {
        fs::write(
            &js_dst,
            b"// laya-webgpu.js was not built into assets/sdk/ at compile time.\nexport class LayaBrowserEngine {}\n",
        )
        .unwrap();
    }

    let wasm_src = manifest_dir.join("assets/sdk/laya-webgpu.wasm");
    let wasm_dst = out_dir.join("embedded_laya_webgpu.wasm");
    if wasm_src.is_file() {
        fs::copy(&wasm_src, &wasm_dst).unwrap();
        println!("cargo:rustc-cfg=has_wasm_bin_asset");
    } else {
        fs::write(&wasm_dst, b"").unwrap();
    }

    println!("cargo::rustc-check-cfg=cfg(has_playground_asset)");
    println!("cargo::rustc-check-cfg=cfg(has_wasm_js_asset)");
    println!("cargo::rustc-check-cfg=cfg(has_wasm_bin_asset)");
}

const DEFAULT_FALLBACK_PLAYGROUND: &[u8] = br#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Laya Native Playground</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 2rem; }
    .card { max-width: 900px; margin: 0 auto; background: #1e293b; padding: 1.5rem; border-radius: 12px; }
    textarea, input, select, button { font-family: inherit; border-radius: 6px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; padding: 0.5rem; }
    button { background: #2563eb; cursor: pointer; border: none; padding: 0.6rem 1.2rem; font-weight: 600; }
    pre { background: #020617; padding: 1rem; border-radius: 8px; overflow-x: auto; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Laya Unified Native Playground</h1>
    <p>Endpoints active: <code>GET /health</code>, <code>POST /v1/systemone</code>, <code>GET /v1/admin/models</code>.</p>
    <div id="models"></div>
  </div>
</body>
</html>
"#;
