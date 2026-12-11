//! Exportable `laya-system1` Agent Skill bundle builder (`GET /sdk/laya-skill.zip` and
//! `laya-server export-skill --out DIR [--server-url URL]`).
//!
//! Dynamically populates `laya-system1/SKILL.md`, `references/`, `scripts/`, and
//! `mcp_config.example.json` with the live server URL, MCP endpoint, and discovered models/LoRAs,
//! packaged via a pure-Rust zero-dependency PKZIP writer (valid across `unzip`, Python `zipfile`,
//! macOS Archive Utility, Windows Explorer, and Android).

use crate::manager::ModelCatalogEntry;
use laya_core::Result;
use serde_json::json;
use std::path::{Path, PathBuf};

const TEMPLATE_URL: &str = "http://127.0.0.1:7885";

const EMBED_SKILL_MD: &str = include_str!("../../../../skills/laya-system1/SKILL.md");
const EMBED_API_CONTRACT_MD: &str =
    include_str!("../../../../skills/laya-system1/references/api_contract.md");
const EMBED_DATASET_SCHEMA_MD: &str =
    include_str!("../../../../skills/laya-system1/references/dataset_schema.md");
const EMBED_LAYA_CLIENT_PY: &str =
    include_str!("../../../../skills/laya-system1/scripts/laya_client.py");
const EMBED_DATASET_TOOL_PY: &str =
    include_str!("../../../../skills/laya-system1/scripts/dataset_tool.py");
const EMBED_TRAIN_AND_RELOAD_PY: &str =
    include_str!("../../../../skills/laya-system1/scripts/train_and_reload.py");
const EMBED_LAYA_CLIENT_TS: &str =
    include_str!("../../../../skills/laya-system1/scripts/laya_client.ts");

pub struct SkillFileEntry {
    pub rel_path: String,
    pub executable: bool,
    pub content: Vec<u8>,
}

fn find_runtime_skill_dir() -> Option<PathBuf> {
    let mut candidates = vec![
        PathBuf::from("skills/laya-system1"),
        PathBuf::from("../skills/laya-system1"),
    ];
    if let Ok(exe) = std::env::current_exe()
        && let Some(root) = exe.parent().and_then(|p| p.parent())
    {
        candidates.push(root.join("skills/laya-system1"));
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../skills/laya-system1"));
    candidates
        .into_iter()
        .find(|p| p.join("SKILL.md").is_file())
}

fn load_skill_source_text(runtime_dir: Option<&Path>, rel: &str, embedded: &str) -> String {
    if let Some(dir) = runtime_dir {
        let p = dir.join(rel);
        if let Ok(txt) = std::fs::read_to_string(p) {
            return txt;
        }
    }
    embedded.to_string()
}

pub fn build_skill_files(
    server_url: &str,
    catalog: &[ModelCatalogEntry],
    models_dir_hint: Option<&Path>,
    custom_schema: Option<&str>,
) -> Vec<SkillFileEntry> {
    let clean_url = server_url.trim().trim_end_matches('/');
    let base_url = if clean_url.is_empty() {
        TEMPLATE_URL
    } else {
        clean_url
    };
    let mcp_url = format!("{base_url}/mcp");
    let runtime_dir = find_runtime_skill_dir();

    let rewrite = |src: String| -> Vec<u8> {
        if base_url == TEMPLATE_URL {
            src.into_bytes()
        } else {
            src.replace(TEMPLATE_URL, base_url).into_bytes()
        }
    };

    let mut skill_md = load_skill_source_text(runtime_dir.as_deref(), "SKILL.md", EMBED_SKILL_MD);
    if base_url != TEMPLATE_URL {
        skill_md = skill_md.replace(TEMPLATE_URL, base_url);
    }

    // Append live server catalog & optional custom schema section
    skill_md.push_str("\n\n## Live Exported Server Snapshot\n\n");
    skill_md.push_str(&format!("- **Server URL**: `{base_url}`\n"));
    skill_md.push_str(&format!("- **Streamable HTTP MCP**: `{mcp_url}`\n"));
    if !catalog.is_empty() {
        skill_md.push_str("- **Discovered Models & LoRAs**:\n");
        for item in catalog {
            let dev = item.device.as_deref().unwrap_or("-");
            skill_md.push_str(&format!(
                "  - `{}` ({}, status=`{}`, device=`{}`, {:.1} MB)\n",
                item.name, item.kind, item.status, dev, item.memory_mb
            ));
        }
    }
    if let Some(schema_str) = custom_schema.map(str::trim).filter(|s| !s.is_empty()) {
        skill_md.push_str("\n### Exported Question Schema Preset\n\n```json\n");
        skill_md.push_str(schema_str);
        skill_md.push_str("\n```\n");
    }

    let local_models_dir = models_dir_hint
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "~/laya_models".into());
    let mcp_cfg = json!({
        "mcpServers": {
            "laya-http": {
                "url": mcp_url,
                "headers": {}
            },
            "laya-stdio-remote": {
                "command": "laya-server",
                "args": ["mcp", "--remote", base_url],
                "env": {
                    "LAYA_URL": base_url
                }
            },
            "laya-stdio-local": {
                "command": "laya-server",
                "args": ["mcp", "--models-dir", local_models_dir, "--device", "auto"]
            }
        }
    });
    let mut mcp_cfg_bytes = serde_json::to_vec_pretty(&mcp_cfg).unwrap_or_default();
    mcp_cfg_bytes.push(b'\n');

    vec![
        SkillFileEntry {
            rel_path: "laya-system1/SKILL.md".into(),
            executable: false,
            content: skill_md.into_bytes(),
        },
        SkillFileEntry {
            rel_path: "laya-system1/mcp_config.example.json".into(),
            executable: false,
            content: mcp_cfg_bytes,
        },
        SkillFileEntry {
            rel_path: "laya-system1/references/api_contract.md".into(),
            executable: false,
            content: rewrite(load_skill_source_text(
                runtime_dir.as_deref(),
                "references/api_contract.md",
                EMBED_API_CONTRACT_MD,
            )),
        },
        SkillFileEntry {
            rel_path: "laya-system1/references/dataset_schema.md".into(),
            executable: false,
            content: rewrite(load_skill_source_text(
                runtime_dir.as_deref(),
                "references/dataset_schema.md",
                EMBED_DATASET_SCHEMA_MD,
            )),
        },
        SkillFileEntry {
            rel_path: "laya-system1/scripts/laya_client.py".into(),
            executable: true,
            content: rewrite(load_skill_source_text(
                runtime_dir.as_deref(),
                "scripts/laya_client.py",
                EMBED_LAYA_CLIENT_PY,
            )),
        },
        SkillFileEntry {
            rel_path: "laya-system1/scripts/dataset_tool.py".into(),
            executable: true,
            content: rewrite(load_skill_source_text(
                runtime_dir.as_deref(),
                "scripts/dataset_tool.py",
                EMBED_DATASET_TOOL_PY,
            )),
        },
        SkillFileEntry {
            rel_path: "laya-system1/scripts/train_and_reload.py".into(),
            executable: true,
            content: rewrite(load_skill_source_text(
                runtime_dir.as_deref(),
                "scripts/train_and_reload.py",
                EMBED_TRAIN_AND_RELOAD_PY,
            )),
        },
        SkillFileEntry {
            rel_path: "laya-system1/scripts/laya_client.ts".into(),
            executable: false,
            content: rewrite(load_skill_source_text(
                runtime_dir.as_deref(),
                "scripts/laya_client.ts",
                EMBED_LAYA_CLIENT_TS,
            )),
        },
    ]
}

pub fn build_skill_zip_bytes(
    server_url: &str,
    catalog: &[ModelCatalogEntry],
    models_dir_hint: Option<&Path>,
    custom_schema: Option<&str>,
) -> Vec<u8> {
    let files = build_skill_files(server_url, catalog, models_dir_hint, custom_schema);
    write_stored_zip(&files)
}

pub fn write_skill_export_to_disk(
    out_path: &Path,
    server_url: &str,
    catalog: &[ModelCatalogEntry],
    models_dir_hint: Option<&Path>,
    custom_schema: Option<&str>,
) -> Result<(PathBuf, usize)> {
    let files = build_skill_files(server_url, catalog, models_dir_hint, custom_schema);
    let zip_bytes = write_stored_zip(&files);

    if out_path.extension().and_then(|s| s.to_str()) == Some("zip") {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(out_path, &zip_bytes)?;
        return Ok((out_path.to_path_buf(), zip_bytes.len()));
    }

    std::fs::create_dir_all(out_path)?;
    for f in &files {
        let dst = out_path.join(&f.rel_path);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&dst, &f.content)?;
        #[cfg(unix)]
        if f.executable {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&dst, std::fs::Permissions::from_mode(0o755));
        }
    }
    let zip_dst = out_path.join("laya-skill.zip");
    std::fs::write(&zip_dst, &zip_bytes)?;
    Ok((zip_dst, zip_bytes.len()))
}

// ---------------------------------------------------------------------------------------------
// Pure-Rust Zero-Dependency PKZIP Writer (Stored Method 0 + IEEE 802.3 CRC-32)
// ---------------------------------------------------------------------------------------------

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

pub fn write_stored_zip(entries: &[SkillFileEntry]) -> Vec<u8> {
    struct CdRecord {
        name_bytes: Vec<u8>,
        crc: u32,
        size: u32,
        local_offset: u32,
        ext_attr: u32,
    }

    let mut out = Vec::with_capacity(64 * 1024);
    let mut cd_records = Vec::with_capacity(entries.len());

    // Fixed DOS timestamp: 2026-01-01 00:00:00 -> deterministic reproducible ZIP archive
    let dos_time: u16 = 0;
    let dos_date: u16 = ((2026 - 1980) << 9) | (1 << 5) | 1;

    for item in entries {
        let name_bytes = item.rel_path.as_bytes().to_vec();
        let crc = crc32_ieee(&item.content);
        let size = item.content.len() as u32;
        let local_offset = out.len() as u32;
        let unix_mode: u32 = if item.executable { 0o100755 } else { 0o100644 };
        let ext_attr = unix_mode << 16;

        // Local file header (30 bytes + filename)
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes()); // signature
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed (2.0)
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // general purpose bit 11 (UTF-8)
        out.extend_from_slice(&0u16.to_le_bytes()); // compression method 0 (stored)
        out.extend_from_slice(&dos_time.to_le_bytes());
        out.extend_from_slice(&dos_date.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes()); // compressed size
        out.extend_from_slice(&size.to_le_bytes()); // uncompressed size
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra field len
        out.extend_from_slice(&name_bytes);
        out.extend_from_slice(&item.content);

        cd_records.push(CdRecord {
            name_bytes,
            crc,
            size,
            local_offset,
            ext_attr,
        });
    }

    let cd_start = out.len() as u32;
    for rec in &cd_records {
        // Central directory file header (46 bytes + filename)
        out.extend_from_slice(&0x0201_4B50u32.to_le_bytes()); // signature
        out.extend_from_slice(&0x0314u16.to_le_bytes()); // version made by: Unix (3), 2.0 (20)
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 flag
        out.extend_from_slice(&0u16.to_le_bytes()); // compression method 0
        out.extend_from_slice(&dos_time.to_le_bytes());
        out.extend_from_slice(&dos_date.to_le_bytes());
        out.extend_from_slice(&rec.crc.to_le_bytes());
        out.extend_from_slice(&rec.size.to_le_bytes());
        out.extend_from_slice(&rec.size.to_le_bytes());
        out.extend_from_slice(&(rec.name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
        out.extend_from_slice(&0u16.to_le_bytes()); // disk number start
        out.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        out.extend_from_slice(&rec.ext_attr.to_le_bytes()); // external attrs (Unix permissions)
        out.extend_from_slice(&rec.local_offset.to_le_bytes());
        out.extend_from_slice(&rec.name_bytes);
    }
    let cd_size = (out.len() as u32) - cd_start;

    // End of central directory record (22 bytes)
    let count = cd_records.len() as u16;
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes()); // EOCD signature
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // disk with CD
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_start.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len

    out
}
