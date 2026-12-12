//! Dataset template generator (`UTF-8 BOM` CSV & JSONL), human/agent feedback store, active-learning
//! pre-labeler, strict dataset validator, and async Calibration / LoRA / Fine-Tune job manager
//! (`scripts/laya_train_worker.py` subprocess + built-in zero-Python Rust calibration engine).

use crate::manager::ModelManager;
use crate::vision::{
    NativeVisionManager, is_vision_base_alias, resolve_training_image_refs,
};
use indexmap::IndexMap;
use laya_core::vision::{VisionModelRunner, extract_vision_refs};
use laya_core::{
    ForwardBatch, LayaError, MinConfidenceSpec, PredictOptions, PythonJson, Question, QuestionSet,
    QuestionType, Result, SequenceBuilder, clamp_temperature, collate_sequences,
    normalise_builtin_model, round4, temp_bucket, tempered_probabilities, write_safetensors_bytes,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex as AsyncMutex, RwLock};

pub const UTF8_BOM: &str = "\u{FEFF}";

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn resolve_default_datasets_dir(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }
    if let Ok(env_p) = std::env::var("LAYA_DATASETS_DIR") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(root) = exe.parent().and_then(|p| p.parent())
    {
        let sibling = root.join("datasets");
        if sibling.is_dir() {
            return sibling;
        }
    }
    PathBuf::from("datasets")
}

pub fn is_safe_identifier(raw: &str) -> bool {
    !raw.is_empty()
        && raw.len() <= 128
        && !raw.starts_with('.')
        && !raw.contains("..")
        && raw
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

// ---------------------------------------------------------------------------------------------
// Validation Error & Normalized Row Types
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RowValidationError {
    pub row: usize,
    pub line: usize,
    pub question: Option<String>,
    pub value: Option<String>,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetValidationFailure {
    pub detail: String,
    pub errors: Vec<RowValidationError>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NormalizedRow {
    pub state: Value,
    pub labels: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidatedDataset {
    pub format: String,
    pub rows: Vec<NormalizedRow>,
    pub questions: Value,
    pub class_counts: IndexMap<String, IndexMap<String, usize>>,
}

// ---------------------------------------------------------------------------------------------
// RFC 4180 UTF-8 BOM CSV Reader & Writer
// ---------------------------------------------------------------------------------------------

pub fn csv_escape_field(val: &str) -> String {
    if val.contains([',', '"', '\n', '\r'])
        || val.starts_with(char::is_whitespace)
        || val.ends_with(char::is_whitespace)
    {
        format!("\"{}\"", val.replace('"', "\"\""))
    } else {
        val.to_string()
    }
}

/// Parse RFC 4180 CSV text (automatically stripping UTF-8 BOM `\u{FEFF}`), returning `(headers, Vec<(line_1based, fields)>)`.
pub fn parse_csv_records(raw: &str) -> std::result::Result<(Vec<String>, Vec<(usize, Vec<String>)>), String> {
    let text = raw.strip_prefix(UTF8_BOM).unwrap_or(raw);
    let mut chars = text.chars().peekable();
    let mut records: Vec<(usize, Vec<String>)> = Vec::new();
    let mut cur_field = String::new();
    let mut cur_row: Vec<String> = Vec::new();
    let mut in_quotes = false;
    let mut line_no = 1usize;
    let mut row_start_line = 1usize;
    let mut field_touched = false;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur_field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                if ch == '\n' {
                    line_no += 1;
                }
                cur_field.push(ch);
            }
        } else {
            match ch {
                '"' if cur_field.is_empty() => {
                    in_quotes = true;
                    field_touched = true;
                }
                ',' => {
                    cur_row.push(std::mem::take(&mut cur_field));
                    field_touched = true;
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    cur_row.push(std::mem::take(&mut cur_field));
                    if field_touched || cur_row.iter().any(|s| !s.trim().is_empty()) {
                        records.push((row_start_line, std::mem::take(&mut cur_row)));
                    } else {
                        cur_row.clear();
                    }
                    field_touched = false;
                    line_no += 1;
                    row_start_line = line_no;
                }
                '\n' => {
                    cur_row.push(std::mem::take(&mut cur_field));
                    if field_touched || cur_row.iter().any(|s| !s.trim().is_empty()) {
                        records.push((row_start_line, std::mem::take(&mut cur_row)));
                    } else {
                        cur_row.clear();
                    }
                    field_touched = false;
                    line_no += 1;
                    row_start_line = line_no;
                }
                other => {
                    cur_field.push(other);
                    field_touched = true;
                }
            }
        }
    }

    if in_quotes {
        return Err(format!("Unterminated quoted CSV string starting near line {row_start_line}."));
    }
    if field_touched || !cur_field.is_empty() || !cur_row.is_empty() {
        cur_row.push(cur_field);
        if cur_row.iter().any(|s| !s.trim().is_empty()) {
            records.push((row_start_line, cur_row));
        }
    }

    if records.is_empty() {
        return Err("CSV input is empty (missing header row).".into());
    }
    let (_, header_raw) = records.remove(0);
    let headers: Vec<String> = header_raw.into_iter().map(|h| h.trim().to_string()).collect();
    Ok((headers, records))
}

fn edit_distance(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let m = ac.len();
    let n = bc.len();
    let mut dp: Vec<usize> = (0..=n).collect();
    for i in 1..=m {
        let mut prev = dp[0];
        dp[0] = i;
        for j in 1..=n {
            let temp = dp[j];
            let cost = usize::from(ac[i - 1] != bc[j - 1]);
            dp[j] = (dp[j] + 1).min(dp[j - 1] + 1).min(prev + cost);
            prev = temp;
        }
    }
    dp[n]
}

fn suggest_closest(input: &str, candidates: &[String]) -> Option<String> {
    let lower = input.trim().to_lowercase();
    for c in candidates {
        if c.to_lowercase() == lower {
            return Some(c.clone());
        }
    }
    let mut best: Option<(usize, &String)> = None;
    for c in candidates {
        let d = edit_distance(&lower, &c.to_lowercase());
        let max_dist = (c.chars().count() / 2).max(2);
        if d <= max_dist && best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, c));
        }
    }
    best.map(|(_, c)| c.clone())
}

fn validate_state_value(val: &Value) -> std::result::Result<Value, String> {
    match val {
        Value::Null => Err("'state' must not be null.".into()),
        Value::String(s) => {
            if s.trim().is_empty() {
                Err("'state' must not be empty or whitespace-only.".into())
            } else {
                Ok(Value::String(s.clone()))
            }
        }
        Value::Object(m) if m.is_empty() => Err("'state' object must not be empty.".into()),
        Value::Array(a) if a.is_empty() => Err("'state' array must not be empty.".into()),
        other => Ok(other.clone()),
    }
}

fn parse_csv_state_cell(cell: &str) -> std::result::Result<Value, String> {
    let trimmed = cell.trim();
    if trimmed.is_empty() {
        return Err("'state' cell is empty.".into());
    }
    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
    {
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
            && matches!(parsed, Value::Object(_) | Value::Array(_))
        {
            return validate_state_value(&parsed);
        }
    }
    Ok(Value::String(cell.to_string()))
}

fn validate_label_value(
    qid: &str,
    question: &Question,
    raw_val: Option<&Value>,
    row_num: usize,
    line_num: usize,
    allow_score_float: bool,
) -> std::result::Result<(Value, String), RowValidationError> {
    let Some(val) = raw_val.filter(|v| !v.is_null()) else {
        return Err(RowValidationError {
            row: row_num,
            line: line_num,
            question: Some(qid.to_string()),
            value: None,
            message: format!("Row {row_num} (line {line_num}): missing label for question '{qid}'."),
            suggestion: None,
            allowed: None,
        });
    };

    match question {
        Question::Choice { options, .. } => {
            let allowed: Vec<String> = options.iter().map(|(k, _)| k.clone()).collect();
            let raw_str = match val {
                Value::String(s) => s.clone(),
                Value::Bool(b) => b.to_string(),
                Value::Number(n) => n.to_string(),
                other => other.to_string(),
            };
            if allowed.iter().any(|k| k == &raw_str) {
                return Ok((Value::String(raw_str.clone()), raw_str));
            }
            let suggestion = suggest_closest(&raw_str, &allowed);
            let hint = match &suggestion {
                Some(sug) => format!(" (did you mean '{sug}'?)"),
                None => String::new(),
            };
            Err(RowValidationError {
                row: row_num,
                line: line_num,
                question: Some(qid.to_string()),
                value: Some(raw_str.clone()),
                message: format!(
                    "Row {row_num} (line {line_num}): invalid choice label '{raw_str}' for '{qid}'{hint}; allowed options: {allowed:?}."
                ),
                suggestion,
                allowed: Some(allowed),
            })
        }
        Question::Score { levels, .. } => {
            let max_idx = levels.len().saturating_sub(1);
            let allowed: Vec<String> = (0..levels.len()).map(|i| i.to_string()).collect();
            let parsed_idx: Option<usize> = match val {
                Value::Number(n) => {
                    if let Some(u) = n.as_u64() {
                        usize::try_from(u).ok().filter(|&idx| idx <= max_idx)
                    } else if allow_score_float
                        && let Some(f) = n.as_f64()
                        && f.is_finite()
                        && f >= 0.0
                        && f <= (max_idx as f64)
                    {
                        Some((f.round() as usize).min(max_idx))
                    } else {
                        None
                    }
                }
                Value::String(s) => {
                    let t = s.trim();
                    if let Ok(u) = t.parse::<usize>() {
                        (u <= max_idx).then_some(u)
                    } else {
                        levels.iter().position(|lv| {
                            lv.as_str().is_some_and(|ls| ls.eq_ignore_ascii_case(t))
                        })
                    }
                }
                _ => None,
            };

            if let Some(idx) = parsed_idx {
                return Ok((json!(idx), idx.to_string()));
            }
            let raw_str = match val {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            Err(RowValidationError {
                row: row_num,
                line: line_num,
                question: Some(qid.to_string()),
                value: Some(raw_str.clone()),
                message: format!(
                    "Row {row_num} (line {line_num}): invalid score label '{raw_str}' for '{qid}'; expected 0-based integer in 0..={max_idx}."
                ),
                suggestion: None,
                allowed: Some(allowed),
            })
        }
        Question::Noul { .. } => {
            let parsed_bool: Option<bool> = match val {
                Value::Bool(b) => Some(*b),
                Value::Number(n) => match n.as_i64() {
                    Some(1) => Some(true),
                    Some(0) => Some(false),
                    _ => None,
                },
                Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" => Some(true),
                    "false" | "0" | "no" => Some(false),
                    _ => None,
                },
                _ => None,
            };

            if let Some(b) = parsed_bool {
                let b_str = if b { "true" } else { "false" };
                return Ok((Value::Bool(b), b_str.to_string()));
            }
            let raw_str = match val {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            let allowed = vec!["false".to_string(), "true".to_string()];
            Err(RowValidationError {
                row: row_num,
                line: line_num,
                question: Some(qid.to_string()),
                value: Some(raw_str.clone()),
                message: format!(
                    "Row {row_num} (line {line_num}): invalid boolean label '{raw_str}' for noul question '{qid}'; expected true/false (or 1/0, yes/no)."
                ),
                suggestion: None,
                allowed: Some(allowed),
            })
        }
    }
}

pub fn validate_csv_dataset(
    csv_text: &str,
    questions_val: &Value,
) -> std::result::Result<ValidatedDataset, DatasetValidationFailure> {
    let qset = QuestionSet::from_json(questions_val).map_err(|e| DatasetValidationFailure {
        detail: format!("Invalid 'questions' schema: {e}"),
        errors: Vec::new(),
    })?;

    let (headers, records) = parse_csv_records(csv_text).map_err(|msg| DatasetValidationFailure {
        detail: msg.clone(),
        errors: vec![RowValidationError {
            row: 0,
            line: 1,
            question: None,
            value: None,
            message: msg,
            suggestion: None,
            allowed: None,
        }],
    })?;

    let state_col_opt = headers
        .iter()
        .position(|h| h == "state")
        .or_else(|| headers.iter().position(|h| h.eq_ignore_ascii_case("state")));
    let image_col_opt = headers
        .iter()
        .position(|h| h == "image")
        .or_else(|| headers.iter().position(|h| h.eq_ignore_ascii_case("image")));
    if state_col_opt.is_none() && image_col_opt.is_none() {
        let msg = format!(
            "CSV header must include a 'state' or 'image' column (found: {headers:?})."
        );
        return Err(DatasetValidationFailure {
            detail: msg.clone(),
            errors: vec![RowValidationError {
                row: 0,
                line: 1,
                question: None,
                value: None,
                message: msg,
                suggestion: None,
                allowed: None,
            }],
        });
    }

    let mut q_cols: Vec<(String, &Question, usize)> = Vec::with_capacity(qset.items.len());
    let mut header_errors = Vec::new();
    for (qid, q) in &qset.items {
        let label_alias = format!("label_{qid}");
        if let Some(col_idx) = headers
            .iter()
            .position(|h| h == qid)
            .or_else(|| headers.iter().position(|h| h == &label_alias))
        {
            q_cols.push((qid.clone(), q, col_idx));
        } else {
            let suggestion = suggest_closest(qid, &headers);
            header_errors.push(RowValidationError {
                row: 0,
                line: 1,
                question: Some(qid.clone()),
                value: None,
                message: format!(
                    "CSV header missing column '{qid}' (found columns: {headers:?})."
                ),
                suggestion,
                allowed: None,
            });
        }
    }
    if !header_errors.is_empty() {
        return Err(DatasetValidationFailure {
            detail: header_errors[0].message.clone(),
            errors: header_errors,
        });
    }

    if records.is_empty() {
        return Err(DatasetValidationFailure {
            detail: "CSV dataset contains 0 data rows.".into(),
            errors: Vec::new(),
        });
    }

    let mut class_counts = init_class_counts(&qset);
    let mut rows = Vec::with_capacity(records.len());
    let mut errors = Vec::new();

    for (idx, (line_no, fields)) in records.iter().enumerate() {
        let row_num = idx + 1;
        let img_cell = image_col_opt
            .and_then(|c| fields.get(c))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());
        let st_cell = state_col_opt
            .and_then(|c| fields.get(c))
            .map(String::as_str)
            .unwrap_or("");
        let state_val = match (state_col_opt, img_cell) {
            (Some(_), None) => match parse_csv_state_cell(st_cell) {
                Ok(v) => v,
                Err(msg) => {
                    errors.push(RowValidationError {
                        row: row_num,
                        line: *line_no,
                        question: None,
                        value: Some(st_cell.to_string()),
                        message: format!("Row {row_num} (line {line_no}): {msg}"),
                        suggestion: None,
                        allowed: None,
                    });
                    Value::Null
                }
            },
            (None, Some(img)) => json!({ "image": img }),
            (None, None) => {
                errors.push(RowValidationError {
                    row: row_num,
                    line: *line_no,
                    question: None,
                    value: None,
                    message: format!("Row {row_num} (line {line_no}): 'image' cell is empty."),
                    suggestion: None,
                    allowed: None,
                });
                Value::Null
            }
            (Some(_), Some(img)) => {
                if st_cell.trim().is_empty() {
                    json!({ "image": img })
                } else {
                    match parse_csv_state_cell(st_cell) {
                        Ok(Value::Object(mut m)) => {
                            m.entry("image".to_string())
                                .or_insert_with(|| Value::String(img.to_string()));
                            Value::Object(m)
                        }
                        Ok(Value::String(txt)) => json!({ "image": img, "text": txt }),
                        Ok(other) => json!({ "image": img, "state": other }),
                        Err(_) => json!({ "image": img }),
                    }
                }
            }
        };

        let mut labels_map = Map::with_capacity(q_cols.len());
        for (qid, q, col_idx) in &q_cols {
            let cell_opt = fields
                .get(*col_idx)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| Value::String(s.to_string()));
            match validate_label_value(qid, q, cell_opt.as_ref(), row_num, *line_no, false) {
                Ok((norm_val, bucket_key)) => {
                    if let Some(qmap) = class_counts.get_mut(qid) {
                        *qmap.entry(bucket_key).or_insert(0) += 1;
                    }
                    labels_map.insert(qid.clone(), norm_val);
                }
                Err(err) => errors.push(err),
            }
        }

        if errors.is_empty() {
            rows.push(NormalizedRow {
                state: state_val,
                labels: labels_map,
            });
        }
    }

    if !errors.is_empty() {
        let first = errors[0].message.clone();
        return Err(DatasetValidationFailure {
            detail: format!("Dataset validation failed with {} error(s): {first}", errors.len()),
            errors,
        });
    }

    Ok(ValidatedDataset {
        format: "csv".into(),
        rows,
        questions: questions_val.clone(),
        class_counts,
    })
}

pub fn validate_jsonl_dataset(
    jsonl_text: &str,
    shared_questions: Option<&Value>,
) -> std::result::Result<ValidatedDataset, DatasetValidationFailure> {
    let text = jsonl_text.strip_prefix(UTF8_BOM).unwrap_or(jsonl_text);
    let mut parsed_lines: Vec<(usize, Map<String, Value>)> = Vec::new();
    let mut errors = Vec::new();

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line_no = line_idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(trimmed) {
            Ok(Value::Object(obj)) => parsed_lines.push((line_no, obj)),
            Ok(_) => errors.push(RowValidationError {
                row: parsed_lines.len() + 1,
                line: line_no,
                question: None,
                value: None,
                message: format!("Line {line_no}: JSONL entry must be a JSON object."),
                suggestion: None,
                allowed: None,
            }),
            Err(e) => errors.push(RowValidationError {
                row: parsed_lines.len() + 1,
                line: line_no,
                question: None,
                value: None,
                message: format!("Line {line_no}: invalid JSON: {e}"),
                suggestion: None,
                allowed: None,
            }),
        }
    }

    if !errors.is_empty() {
        return Err(DatasetValidationFailure {
            detail: errors[0].message.clone(),
            errors,
        });
    }
    if parsed_lines.is_empty() {
        return Err(DatasetValidationFailure {
            detail: "JSONL dataset contains 0 rows.".into(),
            errors: Vec::new(),
        });
    }

    let inferred_q: Option<Value> = shared_questions
        .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
        .cloned()
        .or_else(|| {
            parsed_lines
                .iter()
                .find_map(|(_, obj)| obj.get("questions").cloned())
        });
    let Some(questions_val) = inferred_q else {
        return Err(DatasetValidationFailure {
            detail: "Missing 'questions' schema (provide top-level 'questions' or per-row 'questions' in JSONL).".into(),
            errors: Vec::new(),
        });
    };

    let qset = QuestionSet::from_json(&questions_val).map_err(|e| DatasetValidationFailure {
        detail: format!("Invalid 'questions' schema: {e}"),
        errors: Vec::new(),
    })?;

    let mut class_counts = init_class_counts(&qset);
    let mut rows = Vec::with_capacity(parsed_lines.len());

    for (idx, (line_no, obj)) in parsed_lines.iter().enumerate() {
        let row_num = idx + 1;
        let top_img = obj.get("image").filter(|v| !v.is_null());
        let top_imgs = obj
            .get("images")
            .filter(|v| v.as_array().is_some_and(|a| !a.is_empty()));
        let merged_state_owned: Option<Value> = if top_img.is_some() || top_imgs.is_some() {
            let mut m = match obj.get("state") {
                Some(Value::Object(existing)) => existing.clone(),
                Some(Value::String(s)) if !s.trim().is_empty() => {
                    let mut tmp = Map::new();
                    tmp.insert("text".into(), Value::String(s.clone()));
                    tmp
                }
                Some(v) if !v.is_null() => {
                    let mut tmp = Map::new();
                    tmp.insert("context".into(), v.clone());
                    tmp
                }
                _ => Map::new(),
            };
            if let Some(im) = top_img {
                m.entry("image".to_string()).or_insert_with(|| im.clone());
            }
            if let Some(ims) = top_imgs {
                m.entry("images".to_string()).or_insert_with(|| ims.clone());
            }
            Some(Value::Object(m))
        } else {
            None
        };
        let st_raw = merged_state_owned
            .as_ref()
            .or_else(|| obj.get("state"))
            .unwrap_or(&Value::Null);
        let state_val = match validate_state_value(st_raw) {
            Ok(v) => v,
            Err(msg) => {
                errors.push(RowValidationError {
                    row: row_num,
                    line: *line_no,
                    question: None,
                    value: None,
                    message: format!("Row {row_num} (line {line_no}): {msg}"),
                    suggestion: None,
                    allowed: None,
                });
                Value::Null
            }
        };

        let nested_labels = obj
            .get("labels")
            .and_then(Value::as_object)
            .or_else(|| obj.get("expected").and_then(Value::as_object));
        let allow_float_score = obj.get("expected").is_some();

        let mut labels_map = Map::with_capacity(qset.items.len());
        for (qid, q) in &qset.items {
            let raw_label = nested_labels
                .and_then(|m| m.get(qid))
                .or_else(|| obj.get(qid));
            match validate_label_value(qid, q, raw_label, row_num, *line_no, allow_float_score) {
                Ok((norm_val, bucket_key)) => {
                    if let Some(qmap) = class_counts.get_mut(qid) {
                        *qmap.entry(bucket_key).or_insert(0) += 1;
                    }
                    labels_map.insert(qid.clone(), norm_val);
                }
                Err(err) => errors.push(err),
            }
        }

        if errors.is_empty() {
            rows.push(NormalizedRow {
                state: state_val,
                labels: labels_map,
            });
        }
    }

    if !errors.is_empty() {
        let first = errors[0].message.clone();
        return Err(DatasetValidationFailure {
            detail: format!("Dataset validation failed with {} error(s): {first}", errors.len()),
            errors,
        });
    }

    Ok(ValidatedDataset {
        format: "jsonl".into(),
        rows,
        questions: questions_val,
        class_counts,
    })
}

fn init_class_counts(qset: &QuestionSet) -> IndexMap<String, IndexMap<String, usize>> {
    let mut out = IndexMap::with_capacity(qset.items.len());
    for (qid, q) in &qset.items {
        let mut inner = IndexMap::new();
        match q {
            Question::Choice { options, .. } => {
                for (k, _) in options {
                    inner.insert(k.clone(), 0);
                }
            }
            Question::Score { levels, .. } => {
                for i in 0..levels.len() {
                    inner.insert(i.to_string(), 0);
                }
            }
            Question::Noul { .. } => {
                inner.insert("false".into(), 0);
                inner.insert("true".into(), 0);
            }
        }
        out.insert(qid.clone(), inner);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Template Generator (`POST /v1/admin/template`)
// ---------------------------------------------------------------------------------------------

pub fn build_dataset_template(questions_val: &Value, format: &str) -> Result<(String, String, Vec<String>)> {
    let qset = QuestionSet::from_json(questions_val)?;
    let fmt = format.trim().to_ascii_lowercase();
    if !matches!(fmt.as_str(), "" | "csv" | "jsonl") {
        return Err(LayaError::InvalidQuestion(format!(
            "unsupported template format '{format}' (expected 'csv' or 'jsonl')"
        )));
    }
    let is_jsonl = fmt == "jsonl";

    let example_states = [
        "Đơn hàng #4821 bị trừ tiền hai lần qua thẻ tín dụng, nhờ hỗ trợ kiểm tra giúp tôi.",
        "Cho mình hỏi thông tin hướng dẫn sử dụng cơ bản của gói dịch vụ hiện tại ạ?",
    ];

    let mut columns = vec!["state".to_string()];
    for (qid, _) in &qset.items {
        columns.push(qid.clone());
    }

    if is_jsonl {
        let mut lines = Vec::with_capacity(2);
        for (row_idx, sample_state) in example_states.iter().enumerate() {
            let mut labels = Map::new();
            for (qid, q) in &qset.items {
                let sample_val = match q {
                    Question::Choice { options, .. } => {
                        let pick = row_idx.min(options.len().saturating_sub(1));
                        json!(options[pick].0)
                    }
                    Question::Score { levels, .. } => {
                        let pick = if row_idx == 0 {
                            levels.len().saturating_sub(1).min(2)
                        } else {
                            0
                        };
                        json!(pick)
                    }
                    Question::Noul { .. } => json!(row_idx == 0),
                };
                labels.insert(qid.clone(), sample_val);
            }
            lines.push(serde_json::to_string(&json!({
                "state": sample_state,
                "labels": labels,
            }))?);
        }
        let mut content = lines.join("\n");
        content.push('\n');
        Ok(("laya_dataset_template.jsonl".into(), content, columns))
    } else {
        let mut out = String::from(UTF8_BOM);
        out.push_str(
            &columns
                .iter()
                .map(|c| csv_escape_field(c))
                .collect::<Vec<_>>()
                .join(","),
        );
        out.push('\n');

        for (row_idx, sample_state) in example_states.iter().enumerate() {
            let mut cells = vec![csv_escape_field(sample_state)];
            for (_, q) in &qset.items {
                let cell_str = match q {
                    Question::Choice { options, .. } => {
                        let pick = row_idx.min(options.len().saturating_sub(1));
                        options[pick].0.clone()
                    }
                    Question::Score { levels, .. } => {
                        let pick = if row_idx == 0 {
                            levels.len().saturating_sub(1).min(2)
                        } else {
                            0
                        };
                        pick.to_string()
                    }
                    Question::Noul { .. } => {
                        if row_idx == 0 { "true".into() } else { "false".into() }
                    }
                };
                cells.push(csv_escape_field(&cell_str));
            }
            out.push_str(&cells.join(","));
            out.push('\n');
        }
        Ok(("laya_dataset_template.csv".into(), out, columns))
    }
}

// ---------------------------------------------------------------------------------------------
// Pre-Label CSV Formatter (`POST /v1/admin/prelabel`)
// ---------------------------------------------------------------------------------------------

pub fn build_prelabel_payload(
    states: &[Value],
    batch_results: &[Value],
    questions_val: &Value,
    min_conf_threshold: f64,
) -> Result<Value> {
    let qset = QuestionSet::from_json(questions_val)?;
    let qids: Vec<String> = qset.items.iter().map(|(qid, _)| qid.clone()).collect();

    let mut rows: Vec<Value> = Vec::with_capacity(states.len());
    for (idx, (st, res)) in states.iter().zip(batch_results.iter()).enumerate() {
        let answers = res.get("answers").and_then(Value::as_object);
        let mut labels = Map::new();
        let mut confidences = Map::new();
        let mut row_min_conf = 1.0f64;
        let mut any_abstained = false;

        for (qid, q) in &qset.items {
            if let Some(ans_obj) = answers.and_then(|a| a.get(qid)).and_then(Value::as_object) {
                let conf = ans_obj
                    .get("answer_confidence")
                    .or_else(|| ans_obj.get("confidence"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let abstained = ans_obj
                    .get("abstention")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s == "abstained")
                    || conf < min_conf_threshold;
                if abstained {
                    any_abstained = true;
                }
                row_min_conf = row_min_conf.min(conf);
                confidences.insert(qid.clone(), json!(round4(conf)));

                let primary_label = match q {
                    Question::Choice { .. } => ans_obj
                        .get("choice")
                        .cloned()
                        .unwrap_or(Value::String(String::new())),
                    Question::Score { levels, .. } => {
                        let sc = ans_obj.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                        let idx_lbl = (sc.round() as usize).min(levels.len().saturating_sub(1));
                        json!(idx_lbl)
                    }
                    Question::Noul { .. } => {
                        let p = ans_obj.get("noul").and_then(Value::as_f64).unwrap_or(0.0);
                        Value::Bool(p >= 0.5)
                    }
                };
                labels.insert(qid.clone(), primary_label);
            }
        }
        if confidences.is_empty() {
            row_min_conf = 0.0;
            any_abstained = true;
        }

        rows.push(json!({
            "index": idx,
            "state": st,
            "labels": labels,
            "confidences": confidences,
            "min_confidence": round4(row_min_conf),
            "needs_review": any_abstained,
        }));
    }

    // Sort uncertain / low-confidence (`needs_review == true`, lowest `min_confidence`) items FIRST!
    rows.sort_by(|a, b| {
        let nr_a = a["needs_review"].as_bool().unwrap_or(false);
        let nr_b = b["needs_review"].as_bool().unwrap_or(false);
        let mc_a = a["min_confidence"].as_f64().unwrap_or(0.0);
        let mc_b = b["min_confidence"].as_f64().unwrap_or(0.0);
        let idx_a = a["index"].as_u64().unwrap_or(0);
        let idx_b = b["index"].as_u64().unwrap_or(0);
        nr_b.cmp(&nr_a)
            .then_with(|| mc_a.partial_cmp(&mc_b).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| idx_a.cmp(&idx_b))
    });

    let needs_review_count = rows
        .iter()
        .filter(|r| r["needs_review"].as_bool().unwrap_or(false))
        .count();

    let mut csv_out = String::from(UTF8_BOM);
    let mut header_cols = vec!["state".to_string()];
    header_cols.extend(qids.iter().cloned());
    header_cols.push("needs_review".into());
    header_cols.push("min_confidence".into());
    header_cols.push("source_row".into());
    csv_out.push_str(
        &header_cols
            .iter()
            .map(|c| csv_escape_field(c))
            .collect::<Vec<_>>()
            .join(","),
    );
    csv_out.push('\n');

    for item in &rows {
        let st_str = match &item["state"] {
            Value::String(s) => s.clone(),
            other => serde_json::to_string(other).unwrap_or_default(),
        };
        let mut cells = vec![csv_escape_field(&st_str)];
        for qid in &qids {
            let cell = match &item["labels"][qid] {
                Value::String(s) => s.clone(),
                Value::Bool(b) => if *b { "true".into() } else { "false".into() },
                Value::Number(n) => n.to_string(),
                _ => String::new(),
            };
            cells.push(csv_escape_field(&cell));
        }
        cells.push(if item["needs_review"].as_bool().unwrap_or(false) {
            "true".into()
        } else {
            "false".into()
        });
        cells.push(format!(
            "{:.4}",
            item["min_confidence"].as_f64().unwrap_or(0.0)
        ));
        cells.push((item["index"].as_u64().unwrap_or(0) + 1).to_string());
        csv_out.push_str(&cells.join(","));
        csv_out.push('\n');
    }

    Ok(json!({
        "total": rows.len(),
        "needs_review_count": needs_review_count,
        "min_confidence_threshold": min_conf_threshold,
        "rows": rows,
        "csv": csv_out,
    }))
}

// ---------------------------------------------------------------------------------------------
// Training & Feedback Job Manager
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EvalMetrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_acc: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_nll: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_ece: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_brier: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainJobRecord {
    pub job_id: String,
    pub status: String,
    pub base_model: String,
    pub adapter_name: String,
    pub target_model: String,
    pub mode: String,
    pub device: String,
    pub rank: usize,
    pub alpha: f32,
    pub epochs: usize,
    pub lr: f64,
    pub lang: Option<String>,
    pub auto_reload: bool,
    pub total_rows: usize,
    pub train_rows: Option<usize>,
    pub val_rows: Option<usize>,
    pub class_counts: IndexMap<String, IndexMap<String, usize>>,
    pub epoch: Option<usize>,
    pub step: Option<usize>,
    pub total_steps: Option<usize>,
    pub loss: Option<f64>,
    pub val_acc: Option<f64>,
    pub before: Option<EvalMetrics>,
    pub after: Option<EvalMetrics>,
    pub recommended_min_confidence: Option<f64>,
    pub passed_gate: Option<bool>,
    pub artifact_path: Option<String>,
    pub config_path: Option<String>,
    pub reloaded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reload_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub engine: String,
    pub created_at_ms: u64,
    pub finished_at_ms: Option<u64>,
    pub log_tail: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrainJobRequest {
    #[serde(default = "default_base_model")]
    pub base_model: String,
    pub adapter_name: String,
    #[serde(default = "default_train_mode")]
    pub mode: String,
    #[serde(default = "default_train_device")]
    pub device: String,
    pub questions: Option<Value>,
    pub csv: Option<String>,
    pub jsonl: Option<String>,
    pub dataset_name: Option<String>,
    #[serde(default = "default_rank")]
    pub rank: usize,
    #[serde(default = "default_alpha")]
    pub alpha: f32,
    #[serde(default = "default_epochs")]
    pub epochs: usize,
    #[serde(default = "default_lr")]
    pub lr: f64,
    pub lang: Option<String>,
    #[serde(default = "default_true")]
    pub auto_reload: bool,
}

fn default_base_model() -> String {
    "multilingual".into()
}
fn default_train_mode() -> String {
    "lora+calibrate".into()
}
fn default_train_device() -> String {
    "auto".into()
}
fn default_rank() -> usize {
    8
}
fn default_alpha() -> f32 {
    16.0
}
fn default_epochs() -> usize {
    3
}
fn default_lr() -> f64 {
    1e-4
}
fn default_true() -> bool {
    true
}

pub struct TrainingManager {
    pub datasets_dir: PathBuf,
    manager: Arc<ModelManager>,
    vision: Option<Arc<NativeVisionManager>>,
    feedback_lock: AsyncMutex<()>,
    jobs: RwLock<IndexMap<String, TrainJobRecord>>,
    next_job_seq: AtomicU64,
}

impl TrainingManager {
    pub fn new(
        datasets_dir: PathBuf,
        manager: Arc<ModelManager>,
        vision: Option<Arc<NativeVisionManager>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            datasets_dir,
            manager,
            vision,
            feedback_lock: AsyncMutex::new(()),
            jobs: RwLock::new(IndexMap::new()),
            next_job_seq: AtomicU64::new(1),
        })
    }

    pub async fn append_feedback(
        &self,
        state_val: Value,
        questions_val: Value,
        labels_val: Value,
        dataset_name: Option<&str>,
    ) -> std::result::Result<Value, DatasetValidationFailure> {
        let ds = dataset_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("feedback");
        if !is_safe_identifier(ds) {
            return Err(DatasetValidationFailure {
                detail: format!("Invalid dataset name '{ds}' (use ASCII letters, digits, '-', '_')."),
                errors: Vec::new(),
            });
        }

        let single_line = serde_json::to_string(&json!({
            "state": state_val,
            "questions": questions_val,
            "labels": labels_val,
        }))
        .unwrap_or_default();
        let validated = validate_jsonl_dataset(&single_line, Some(&questions_val))?;
        let norm_row = &validated.rows[0];

        let _guard = self.feedback_lock.lock().await;
        let _ = tokio::fs::create_dir_all(&self.datasets_dir).await;
        let ds_path = self.datasets_dir.join(format!("{ds}.jsonl"));

        let record = json!({
            "state": norm_row.state,
            "questions": validated.questions,
            "labels": norm_row.labels,
            "expected": norm_row.labels,
            "created_at_ms": now_epoch_ms(),
        });
        let mut line = serde_json::to_string(&record).unwrap_or_default();
        line.push('\n');

        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&ds_path)
            .await
            .map_err(|e| DatasetValidationFailure {
                detail: format!("Failed opening feedback dataset '{}': {e}", ds_path.display()),
                errors: Vec::new(),
            })?;
        file.write_all(line.as_bytes())
            .await
            .map_err(|e| DatasetValidationFailure {
                detail: format!("Failed writing feedback entry: {e}"),
                errors: Vec::new(),
            })?;
        file.flush().await.ok();

        let count = count_jsonl_lines(&ds_path).await;
        Ok(json!({
            "status": "saved",
            "dataset": ds,
            "path": ds_path.display().to_string(),
            "count": count,
            "entry": {
                "state": norm_row.state,
                "labels": norm_row.labels,
            }
        }))
    }

    pub async fn read_feedback_summary(&self, dataset_name: Option<&str>, limit: usize) -> Result<Value> {
        let ds = dataset_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("feedback");
        if !is_safe_identifier(ds) {
            return Err(LayaError::Config(format!("invalid dataset name '{ds}'")));
        }

        let ds_path = self.datasets_dir.join(format!("{ds}.jsonl"));
        let mut preview: Vec<Value> = Vec::new();
        let mut total = 0usize;

        if ds_path.is_file() {
            let text = tokio::fs::read_to_string(&ds_path).await?;
            let all_lines: Vec<&str> = text
                .strip_prefix(UTF8_BOM)
                .unwrap_or(&text)
                .lines()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            total = all_lines.len();
            let take_n = limit.clamp(1, 200);
            let start = total.saturating_sub(take_n);
            for line in &all_lines[start..] {
                if let Ok(v) = serde_json::from_str::<Value>(line) {
                    preview.push(v);
                }
            }
        }

        let mut datasets_list = Vec::new();
        if let Ok(mut rd) = tokio::fs::read_dir(&self.datasets_dir).await {
            while let Ok(Some(ent)) = rd.next_entry().await {
                let p = ent.path();
                if p.is_file()
                    && p.extension().and_then(|s| s.to_str()) == Some("jsonl")
                    && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                {
                    let c = count_jsonl_lines(&p).await;
                    datasets_list.push(json!({ "name": stem, "count": c }));
                }
            }
        }
        datasets_list.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));

        Ok(json!({
            "dataset": ds,
            "path": ds_path.display().to_string(),
            "count": total,
            "datasets": datasets_list,
            "preview": preview,
        }))
    }

    pub async fn list_jobs(&self) -> Vec<TrainJobRecord> {
        let guard = self.jobs.read().await;
        let mut list: Vec<TrainJobRecord> = guard.values().cloned().collect();
        list.reverse();
        list
    }

    pub async fn get_job(&self, job_id: &str) -> Option<TrainJobRecord> {
        self.jobs.read().await.get(job_id).cloned()
    }

    pub async fn submit_job(
        self: &Arc<Self>,
        req: TrainJobRequest,
    ) -> std::result::Result<TrainJobRecord, DatasetValidationFailure> {
        let mode = req.mode.trim().to_ascii_lowercase();
        if !matches!(
            mode.as_str(),
            "calibrate" | "lora" | "lora+calibrate" | "finetune"
        ) {
            return Err(DatasetValidationFailure {
                detail: format!(
                    "Invalid 'mode' '{}': expected 'calibrate', 'lora', 'lora+calibrate', or 'finetune'.",
                    req.mode
                ),
                errors: Vec::new(),
            });
        }

        let adapter_name = req.adapter_name.trim().to_string();
        if !is_safe_identifier(&adapter_name) {
            return Err(DatasetValidationFailure {
                detail: format!(
                    "Invalid 'adapter_name' '{}': use ASCII letters, digits, '-', or '_'.",
                    req.adapter_name
                ),
                errors: Vec::new(),
            });
        }

        let device = req.device.trim().to_ascii_lowercase();
        if !matches!(device.as_str(), "auto" | "cpu" | "cuda")
            && !device.starts_with("cuda:")
        {
            return Err(DatasetValidationFailure {
                detail: format!(
                    "Invalid 'device' '{}': expected 'auto', 'cuda:0', 'cuda:1', or 'cpu'.",
                    req.device
                ),
                errors: Vec::new(),
            });
        }

        if req.rank == 0 || req.rank > 128 {
            return Err(DatasetValidationFailure {
                detail: format!("Invalid 'rank' {}: expected 1..=128.", req.rank),
                errors: Vec::new(),
            });
        }
        if !req.alpha.is_finite() || req.alpha <= 0.0 {
            return Err(DatasetValidationFailure {
                detail: format!("Invalid 'alpha' {}: must be positive.", req.alpha),
                errors: Vec::new(),
            });
        }
        if req.epochs == 0 || req.epochs > 200 {
            return Err(DatasetValidationFailure {
                detail: format!("Invalid 'epochs' {}: expected 1..=200.", req.epochs),
                errors: Vec::new(),
            });
        }
        if !req.lr.is_finite() || req.lr <= 0.0 || req.lr > 1.0 {
            return Err(DatasetValidationFailure {
                detail: format!("Invalid 'lr' {}: expected finite learning rate in (0, 1].", req.lr),
                errors: Vec::new(),
            });
        }

        let is_vision = is_vision_base_alias(&req.base_model);
        let canonical_base = if is_vision {
            if self.vision.is_none() {
                return Err(DatasetValidationFailure {
                    detail: "Vision checkpoint is not configured on server (--vision-model / LAYA_VISION_MODEL).".into(),
                    errors: Vec::new(),
                });
            }
            if mode == "finetune" {
                return Err(DatasetValidationFailure {
                    detail: "Vision training supports 'calibrate', 'lora', and 'lora+calibrate' (use 'lora+calibrate' instead of 'finetune').".into(),
                    errors: Vec::new(),
                });
            }
            "vision".to_string()
        } else {
            let cb = normalise_builtin_model(&req.base_model)
                .unwrap_or(req.base_model.trim())
                .to_string();
            if self.manager.checkpoint_path(&cb).await.is_none() {
                return Err(DatasetValidationFailure {
                    detail: format!("Base model checkpoint '{cb}' not found on server."),
                    errors: Vec::new(),
                });
            }
            cb
        };

        // Load & strictly validate dataset immediately (returns 422 before queuing if malformed!)
        let validated = if let Some(ref csv_text) = req.csv {
            let Some(ref q_val) = req.questions else {
                return Err(DatasetValidationFailure {
                    detail: "'questions' JSON object is required when submitting CSV data.".into(),
                    errors: Vec::new(),
                });
            };
            validate_csv_dataset(csv_text, q_val)?
        } else if let Some(ref jsonl_text) = req.jsonl {
            validate_jsonl_dataset(jsonl_text, req.questions.as_ref())?
        } else if let Some(ref ds_name) = req.dataset_name {
            let clean_ds = ds_name.trim();
            if !is_safe_identifier(clean_ds) {
                return Err(DatasetValidationFailure {
                    detail: format!("Invalid 'dataset_name' '{clean_ds}'."),
                    errors: Vec::new(),
                });
            }
            let ds_path = self.datasets_dir.join(format!("{clean_ds}.jsonl"));
            let raw = tokio::fs::read_to_string(&ds_path)
                .await
                .map_err(|_| DatasetValidationFailure {
                    detail: format!("Dataset '{}' not found at '{}'.", clean_ds, ds_path.display()),
                    errors: Vec::new(),
                })?;
            validate_jsonl_dataset(&raw, req.questions.as_ref())?
        } else {
            return Err(DatasetValidationFailure {
                detail: "Provide one of 'csv', 'jsonl', or 'dataset_name'.".into(),
                errors: Vec::new(),
            });
        };

        let seq = self.next_job_seq.fetch_add(1, Ordering::Relaxed);
        let job_id = format!("job-{}-{seq:04}", now_epoch_ms());
        let job_dir = self.datasets_dir.join("jobs").join(&job_id);
        tokio::fs::create_dir_all(&job_dir)
            .await
            .map_err(|e| DatasetValidationFailure {
                detail: format!("Failed creating job directory '{}': {e}", job_dir.display()),
                errors: Vec::new(),
            })?;

        let train_jsonl_path = job_dir.join("train.jsonl");
        let questions_json_path = job_dir.join("questions.json");

        let mut normalized_buf = String::new();
        for row in &validated.rows {
            let line_obj = json!({
                "state": row.state,
                "questions": validated.questions,
                "labels": row.labels,
                "expected": row.labels,
            });
            normalized_buf.push_str(&serde_json::to_string(&line_obj).unwrap_or_default());
            normalized_buf.push('\n');
        }
        tokio::fs::write(&train_jsonl_path, normalized_buf.as_bytes())
            .await
            .map_err(|e| DatasetValidationFailure {
                detail: format!("Failed writing train.jsonl: {e}"),
                errors: Vec::new(),
            })?;
        tokio::fs::write(
            &questions_json_path,
            serde_json::to_vec_pretty(&validated.questions).unwrap_or_default(),
        )
        .await
        .map_err(|e| DatasetValidationFailure {
            detail: format!("Failed writing questions.json: {e}"),
            errors: Vec::new(),
        })?;

        let target_model = if mode == "finetune" {
            adapter_name.clone()
        } else {
            format!("{canonical_base}:{adapter_name}")
        };

        let record = TrainJobRecord {
            job_id: job_id.clone(),
            status: "queued".into(),
            base_model: canonical_base.clone(),
            adapter_name: adapter_name.clone(),
            target_model: target_model.clone(),
            mode: mode.clone(),
            device: device.clone(),
            rank: req.rank,
            alpha: req.alpha,
            epochs: req.epochs,
            lr: req.lr,
            lang: req.lang.clone(),
            auto_reload: req.auto_reload,
            total_rows: validated.rows.len(),
            train_rows: None,
            val_rows: None,
            class_counts: validated.class_counts.clone(),
            epoch: None,
            step: None,
            total_steps: None,
            loss: None,
            val_acc: None,
            before: None,
            after: None,
            recommended_min_confidence: None,
            passed_gate: None,
            artifact_path: None,
            config_path: None,
            reloaded: false,
            reload_error: None,
            error: None,
            engine: "pending".into(),
            created_at_ms: now_epoch_ms(),
            finished_at_ms: None,
            log_tail: Vec::new(),
        };

        self.jobs.write().await.insert(job_id.clone(), record.clone());

        let this = Arc::clone(self);
        tokio::spawn(async move {
            this.execute_job(
                job_id,
                canonical_base,
                adapter_name,
                target_model,
                mode,
                device,
                req.rank,
                req.alpha,
                req.epochs,
                req.lr,
                req.lang,
                req.auto_reload,
                train_jsonl_path,
                questions_json_path,
                validated,
            )
            .await;
        });

        Ok(record)
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_job(
        self: Arc<Self>,
        job_id: String,
        canonical_base: String,
        adapter_name: String,
        target_model: String,
        mode: String,
        device: String,
        rank: usize,
        alpha: f32,
        epochs: usize,
        lr: f64,
        lang: Option<String>,
        auto_reload: bool,
        train_jsonl_path: PathBuf,
        questions_json_path: PathBuf,
        validated: ValidatedDataset,
    ) {
        let is_vision = canonical_base == "vision";
        let base_ckpt_dir = if is_vision {
            let Some(ref vm) = self.vision else {
                self.fail_job(&job_id, "Vision manager not configured on server.".into())
                    .await;
                return;
            };
            vm.model_path().to_path_buf()
        } else {
            let Some(p) = self.manager.checkpoint_path(&canonical_base).await else {
                self.fail_job(&job_id, format!("Base checkpoint '{canonical_base}' missing."))
                    .await;
                return;
            };
            p
        };

        let output_dir = if is_vision {
            self.resolve_vision_lora_output_dir()
        } else if mode == "finetune" {
            self.manager
                .cfg
                .models_dir
                .clone()
                .unwrap_or_else(|| self.datasets_dir.join("checkpoints"))
                .join(&adapter_name)
        } else {
            self.resolve_lora_output_dir()
        };
        if let Err(e) = tokio::fs::create_dir_all(&output_dir).await {
            self.fail_job(&job_id, format!("Failed creating output dir '{}': {e}", output_dir.display()))
                .await;
            return;
        }

        if is_vision && mode == "calibrate" {
            self.run_native_rust_vision_calibration(
                &job_id,
                &adapter_name,
                &output_dir,
                lang.as_deref(),
                auto_reload,
                validated,
            )
            .await;
            return;
        }

        let ckpt_has_hf_tok = base_ckpt_dir.join("tokenizer/tokenizer.json").is_file()
            || base_ckpt_dir.join("tokenizer.json").is_file();
        let forced_script = std::env::var("LAYA_TRAIN_SCRIPT")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .is_some();
        let worker_pair = resolve_python_and_worker();

        let use_python_worker = if let Some((ref py, ref script)) = worker_pair {
            let _ = (py, script);
            is_vision || mode != "calibrate" || ckpt_has_hf_tok || forced_script
        } else {
            false
        };

        if use_python_worker {
            let (python_bin, script_path) = worker_pair.unwrap();
            self.run_python_worker_job(
                &job_id,
                &python_bin,
                &script_path,
                &base_ckpt_dir,
                &train_jsonl_path,
                &questions_json_path,
                &output_dir,
                &adapter_name,
                &target_model,
                is_vision,
                &mode,
                &device,
                rank,
                alpha,
                epochs,
                lr,
                lang.as_deref(),
                auto_reload,
            )
            .await;
        } else if mode == "calibrate" {
            self.run_native_rust_calibration(
                &job_id,
                &canonical_base,
                &adapter_name,
                &target_model,
                &output_dir,
                lang.as_deref(),
                auto_reload,
                validated,
            )
            .await;
        } else {
            self.fail_job(
                &job_id,
                format!(
                    "Training worker script not found for mode '{mode}' (checked LAYA_TRAIN_SCRIPT and scripts/laya_train_worker.py)."
                ),
            )
            .await;
        }
    }

    fn resolve_vision_lora_output_dir(&self) -> PathBuf {
        if let Some(ref vm) = self.vision
            && let Some(ld) = vm.loras_dir()
        {
            return ld.join("vision");
        }
        self.resolve_lora_output_dir().join("vision")
    }

    fn resolve_lora_output_dir(&self) -> PathBuf {
        if let Some(ref ld) = self.manager.cfg.loras_dir {
            return ld.clone();
        }
        if let Some(ref md) = self.manager.cfg.models_dir {
            return md.join("loras");
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(root) = exe.parent().and_then(|p| p.parent())
        {
            let sibling_loras = root.join("loras");
            if sibling_loras.is_dir() {
                return sibling_loras;
            }
        }
        self.datasets_dir.join("loras")
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_python_worker_job(
        &self,
        job_id: &str,
        python_bin: &Path,
        script_path: &Path,
        base_ckpt_dir: &Path,
        train_jsonl_path: &Path,
        questions_json_path: &Path,
        output_dir: &Path,
        adapter_name: &str,
        target_model: &str,
        is_vision: bool,
        mode: &str,
        device: &str,
        rank: usize,
        alpha: f32,
        epochs: usize,
        lr: f64,
        lang: Option<&str>,
        auto_reload: bool,
    ) {
        {
            let mut guard = self.jobs.write().await;
            if let Some(j) = guard.get_mut(job_id) {
                j.status = "running".into();
                j.engine = "python-worker".into();
            }
        }

        let mut cmd = tokio::process::Command::new(python_bin);
        cmd.arg(script_path)
            .arg("--base-model-dir")
            .arg(base_ckpt_dir)
            .arg("--dataset")
            .arg(train_jsonl_path)
            .arg("--questions-json")
            .arg(questions_json_path)
            .arg("--mode")
            .arg(mode)
            .arg("--device")
            .arg(device)
            .arg("--output-dir")
            .arg(output_dir)
            .arg("--adapter-name")
            .arg(adapter_name)
            .arg("--rank")
            .arg(rank.to_string())
            .arg("--alpha")
            .arg(alpha.to_string())
            .arg("--epochs")
            .arg(epochs.to_string())
            .arg("--lr")
            .arg(lr.to_string())
            .env("PYTHONUNBUFFERED", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(lg) = lang.filter(|s| !s.trim().is_empty()) {
            cmd.arg("--lang").arg(lg);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                self.fail_job(
                    job_id,
                    format!(
                        "Failed spawning '{}' '{}': {e}",
                        python_bin.display(),
                        script_path.display()
                    ),
                )
                .await;
                return;
            }
        };

        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();

        let stderr_handle = tokio::spawn(async move {
            let mut reader = BufReader::new(stderr).lines();
            let mut lines = Vec::new();
            while let Ok(Some(line)) = reader.next_line().await {
                if lines.len() >= 40 {
                    lines.remove(0);
                }
                lines.push(line);
            }
            lines
        });

        let mut stdout_reader = BufReader::new(stdout).lines();
        while let Ok(Some(raw_line)) = stdout_reader.next_line().await {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(ev) = serde_json::from_str::<Value>(trimmed)
                && let Some(kind) = ev.get("event").and_then(Value::as_str)
            {
                let mut guard = self.jobs.write().await;
                if let Some(j) = guard.get_mut(job_id) {
                    apply_worker_event(j, kind, &ev);
                }
            } else {
                let mut guard = self.jobs.write().await;
                if let Some(j) = guard.get_mut(job_id) {
                    push_log_tail(&mut j.log_tail, trimmed.to_string());
                }
            }
        }

        let stderr_tail = stderr_handle.await.unwrap_or_default();
        let exit_res = child.wait().await;
        match exit_res {
            Ok(status) if status.success() => {
                let mut reloaded = false;
                let mut reload_err = None;
                let should_reload = {
                    let guard = self.jobs.read().await;
                    guard.get(job_id).is_some_and(|j| {
                        auto_reload && j.passed_gate != Some(false) && !j.reloaded
                    })
                };
                if should_reload {
                    let explicit_path = if mode == "finetune" {
                        Some(output_dir.to_path_buf())
                    } else {
                        let st = output_dir.join(format!("{adapter_name}.safetensors"));
                        let cfg = output_dir.join(format!("{adapter_name}.adapter_config.json"));
                        if st.is_file() {
                            Some(st)
                        } else if cfg.is_file() {
                            Some(cfg)
                        } else {
                            None
                        }
                    };
                    if is_vision {
                        if let Some(ref vm) = self.vision {
                            match vm
                                .ensure_adapter_loaded(adapter_name, explicit_path.as_deref(), true)
                                .await
                            {
                                Ok(_) => reloaded = true,
                                Err(e) => reload_err = Some(e.to_string()),
                            }
                        } else {
                            reload_err = Some("vision manager unavailable for hot-reload".into());
                        }
                    } else {
                        match self
                            .manager
                            .load_or_reload_model(
                                target_model,
                                None,
                                None,
                                explicit_path.as_deref(),
                                true,
                            )
                            .await
                        {
                            Ok(_) => reloaded = true,
                            Err(e) => reload_err = Some(e.to_string()),
                        }
                    }
                }

                let mut guard = self.jobs.write().await;
                if let Some(j) = guard.get_mut(job_id) {
                    if reloaded {
                        j.reloaded = true;
                    }
                    if let Some(re) = reload_err {
                        j.reload_error = Some(re);
                    }
                    j.status = "completed".into();
                    j.finished_at_ms = Some(now_epoch_ms());
                }
            }
            Ok(status) => {
                let tail_msg = if !stderr_tail.is_empty() {
                    stderr_tail.join(" | ")
                } else {
                    format!("worker exited with status {status}")
                };
                self.fail_job(job_id, tail_msg).await;
            }
            Err(e) => {
                self.fail_job(job_id, format!("Failed waiting for worker process: {e}"))
                    .await;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_native_rust_calibration(
        &self,
        job_id: &str,
        canonical_base: &str,
        adapter_name: &str,
        target_model: &str,
        output_dir: &Path,
        lang: Option<&str>,
        auto_reload: bool,
        validated: ValidatedDataset,
    ) {
        {
            let mut guard = self.jobs.write().await;
            if let Some(j) = guard.get_mut(job_id) {
                j.status = "running".into();
                j.engine = "native-rust-calibrate".into();
                j.train_rows = Some(validated.rows.len());
                j.val_rows = Some(validated.rows.len());
                j.epochs = 1;
                j.epoch = Some(1);
            }
        }

        let ckpt = match self.manager.ensure_checkpoint_loaded(canonical_base).await {
            Ok(c) => c,
            Err(e) => {
                self.fail_job(job_id, format!("Failed loading checkpoint '{canonical_base}': {e}"))
                    .await;
                return;
            }
        };

        let slot_guard = ckpt.acquire_least_busy();
        let runner = Arc::clone(&slot_guard.slot().runner);
        let out_dir_buf = output_dir.to_path_buf();
        let ad_name_owned = adapter_name.to_string();
        let base_owned = canonical_base.to_string();
        let lang_owned = lang.map(str::to_string);

        let cal_res = tokio::task::spawn_blocking(move || {
            let r = calibrate_on_runner(
                &runner,
                &validated,
                &base_owned,
                &ad_name_owned,
                lang_owned.as_deref(),
                &out_dir_buf,
            );
            drop(slot_guard);
            r
        })
        .await;

        let cal_out = match cal_res {
            Ok(Ok(o)) => o,
            Ok(Err(e)) => {
                self.fail_job(job_id, format!("Native calibration failed: {e}"))
                    .await;
                return;
            }
            Err(e) => {
                self.fail_job(job_id, format!("Native calibration task panicked: {e}"))
                    .await;
                return;
            }
        };

        let mut reloaded = false;
        let mut reload_err = None;
        if auto_reload {
            match self
                .manager
                .load_or_reload_model(
                    target_model,
                    None,
                    None,
                    Some(&cal_out.st_path),
                    true,
                )
                .await
            {
                Ok(_) => reloaded = true,
                Err(e) => reload_err = Some(e.to_string()),
            }
        }

        let mut guard = self.jobs.write().await;
        if let Some(j) = guard.get_mut(job_id) {
            j.status = "completed".into();
            j.step = Some(1);
            j.total_steps = Some(1);
            j.loss = cal_out.after.val_nll;
            j.val_acc = cal_out.after.val_acc;
            j.before = Some(cal_out.before);
            j.after = Some(cal_out.after);
            j.recommended_min_confidence = Some(cal_out.recommended_min_confidence);
            j.passed_gate = Some(true);
            j.artifact_path = Some(cal_out.st_path.display().to_string());
            j.config_path = Some(cal_out.cfg_path.display().to_string());
            j.reloaded = reloaded;
            j.reload_error = reload_err;
            j.finished_at_ms = Some(now_epoch_ms());
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_native_rust_vision_calibration(
        &self,
        job_id: &str,
        adapter_name: &str,
        output_dir: &Path,
        lang: Option<&str>,
        auto_reload: bool,
        validated: ValidatedDataset,
    ) {
        {
            let mut guard = self.jobs.write().await;
            if let Some(j) = guard.get_mut(job_id) {
                j.status = "running".into();
                j.engine = "native-rust-vision-calibrate".into();
                j.train_rows = Some(validated.rows.len());
                j.val_rows = Some(validated.rows.len());
                j.epochs = 1;
                j.epoch = Some(1);
            }
        }

        let Some(ref vm) = self.vision else {
            self.fail_job(job_id, "Vision manager not configured on server.".into())
                .await;
            return;
        };

        let runner = match vm.ensure_loaded(None, None).await {
            Ok(r) => r,
            Err(e) => {
                self.fail_job(job_id, format!("Failed loading vision runner: {e}"))
                    .await;
                return;
            }
        };

        let out_dir_buf = output_dir.to_path_buf();
        let ad_name_owned = adapter_name.to_string();
        let lang_owned = lang.map(str::to_string);

        let cal_res = tokio::task::spawn_blocking(move || {
            calibrate_on_vision_runner(
                &runner,
                &validated,
                &ad_name_owned,
                lang_owned.as_deref(),
                &out_dir_buf,
            )
        })
        .await;

        let cal_out = match cal_res {
            Ok(Ok(o)) => o,
            Ok(Err(e)) => {
                self.fail_job(job_id, format!("Native vision calibration failed: {e}"))
                    .await;
                return;
            }
            Err(e) => {
                self.fail_job(job_id, format!("Native vision calibration panicked: {e}"))
                    .await;
                return;
            }
        };

        let mut reloaded = false;
        let mut reload_err = None;
        if auto_reload {
            match vm
                .ensure_adapter_loaded(adapter_name, Some(&cal_out.st_path), true)
                .await
            {
                Ok(_) => reloaded = true,
                Err(e) => reload_err = Some(e.to_string()),
            }
        }

        let mut guard = self.jobs.write().await;
        if let Some(j) = guard.get_mut(job_id) {
            j.status = "completed".into();
            j.step = Some(1);
            j.total_steps = Some(1);
            j.loss = cal_out.after.val_nll;
            j.val_acc = cal_out.after.val_acc;
            j.before = Some(cal_out.before);
            j.after = Some(cal_out.after);
            j.recommended_min_confidence = Some(cal_out.recommended_min_confidence);
            j.passed_gate = Some(true);
            j.artifact_path = Some(cal_out.st_path.display().to_string());
            j.config_path = Some(cal_out.cfg_path.display().to_string());
            j.reloaded = reloaded;
            j.reload_error = reload_err;
            j.finished_at_ms = Some(now_epoch_ms());
        }
    }

    async fn fail_job(&self, job_id: &str, err_msg: String) {
        let mut guard = self.jobs.write().await;
        if let Some(j) = guard.get_mut(job_id) {
            j.status = "failed".into();
            j.error = Some(err_msg.clone());
            push_log_tail(&mut j.log_tail, err_msg);
            j.finished_at_ms = Some(now_epoch_ms());
        }
    }
}

fn push_log_tail(tail: &mut Vec<String>, line: String) {
    if tail.len() >= 30 {
        tail.remove(0);
    }
    tail.push(line);
}

fn parse_eval_metrics(v: &Value) -> EvalMetrics {
    EvalMetrics {
        val_acc: v.get("val_acc").or_else(|| v.get("acc")).and_then(Value::as_f64),
        val_nll: v.get("val_nll").or_else(|| v.get("nll")).and_then(Value::as_f64),
        val_ece: v.get("val_ece").or_else(|| v.get("ece")).and_then(Value::as_f64),
        val_brier: v
            .get("val_brier")
            .or_else(|| v.get("brier"))
            .and_then(Value::as_f64),
    }
}

fn apply_worker_event(job: &mut TrainJobRecord, kind: &str, ev: &Value) {
    match kind {
        "validated" => {
            if let Some(t) = ev.get("total").and_then(Value::as_u64) {
                job.total_rows = t as usize;
            }
            job.train_rows = ev.get("train").and_then(Value::as_u64).map(|n| n as usize);
            job.val_rows = ev.get("val").and_then(Value::as_u64).map(|n| n as usize);
        }
        "baseline" => {
            let m = parse_eval_metrics(ev);
            if m.val_acc.is_some() {
                job.val_acc = m.val_acc;
            }
            job.before = Some(m);
        }
        "progress" => {
            job.epoch = ev.get("epoch").and_then(Value::as_u64).map(|n| n as usize);
            if let Some(ep) = ev.get("epochs").and_then(Value::as_u64) {
                job.epochs = ep as usize;
            }
            job.step = ev.get("step").and_then(Value::as_u64).map(|n| n as usize);
            job.total_steps = ev
                .get("total_steps")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            if let Some(l) = ev.get("loss").and_then(Value::as_f64) {
                job.loss = Some(l);
            }
            if let Some(va) = ev.get("val_acc").and_then(Value::as_f64) {
                job.val_acc = Some(va);
            }
        }
        "done" => {
            job.passed_gate = ev.get("passed_gate").and_then(Value::as_bool);
            if let Some(b) = ev.get("before") {
                job.before = Some(parse_eval_metrics(b));
            }
            if let Some(a) = ev.get("after") {
                let am = parse_eval_metrics(a);
                if am.val_acc.is_some() {
                    job.val_acc = am.val_acc;
                }
                if am.val_nll.is_some() && job.loss.is_none() {
                    job.loss = am.val_nll;
                }
                job.after = Some(am);
            }
            if let Some(mc) = ev.get("recommended_min_confidence").and_then(Value::as_f64) {
                job.recommended_min_confidence = Some(mc);
            }
            if let Some(ap) = ev.get("artifact_path").and_then(Value::as_str) {
                job.artifact_path = Some(ap.to_string());
            }
            if let Some(cp) = ev.get("config_path").and_then(Value::as_str) {
                job.config_path = Some(cp.to_string());
            }
            if let Some(rel) = ev.get("reloaded").and_then(Value::as_bool) {
                job.reloaded = rel;
            }
        }
        _ => {}
    }
}

async fn count_jsonl_lines(path: &Path) -> usize {
    let Ok(text) = tokio::fs::read_to_string(path).await else {
        return 0;
    };
    text.strip_prefix(UTF8_BOM)
        .unwrap_or(&text)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count()
}

fn resolve_python_and_worker() -> Option<(PathBuf, PathBuf)> {
    let script_candidates = {
        let mut v = Vec::new();
        if let Ok(s) = std::env::var("LAYA_TRAIN_SCRIPT")
            && !s.trim().is_empty()
        {
            v.push(PathBuf::from(s.trim()));
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(root) = exe.parent().and_then(|p| p.parent())
        {
            v.push(root.join("scripts/laya_train_worker.py"));
        }
        v.push(PathBuf::from("scripts/laya_train_worker.py"));
        v.push(PathBuf::from("../scripts/laya_train_worker.py"));
        v.push(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../../scripts/laya_train_worker.py"),
        );
        v
    };
    let script_path = script_candidates.into_iter().find(|p| p.is_file())?;

    let py_candidates = {
        let mut v = Vec::new();
        if let Ok(p) = std::env::var("LAYA_TRAIN_PYTHON")
            && !p.trim().is_empty()
        {
            v.push(PathBuf::from(p.trim()));
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(root) = exe.parent().and_then(|p| p.parent())
        {
            v.push(root.join(".venv/bin/python"));
        }
        v.push(PathBuf::from(".venv/bin/python"));
        v.push(PathBuf::from("/usr/bin/python3"));
        v
    };
    let py_path = py_candidates
        .into_iter()
        .find(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("python3"));
    Some((py_path, script_path))
}

// ---------------------------------------------------------------------------------------------
// Native Zero-Python Calibration Engine (`mode == "calibrate"` fallback)
// ---------------------------------------------------------------------------------------------

struct NativeCalibrateOutput {
    before: EvalMetrics,
    after: EvalMetrics,
    recommended_min_confidence: f64,
    st_path: PathBuf,
    cfg_path: PathBuf,
}

struct SampleLogits {
    qtype: QuestionType,
    bucket: String,
    logits: Vec<f32>,
    target_idx: usize,
    base_temp: f64,
}

fn calibrate_on_runner(
    runner: &laya_core::ModelRunner,
    validated: &ValidatedDataset,
    base_model: &str,
    adapter_name: &str,
    lang: Option<&str>,
    output_dir: &Path,
) -> Result<NativeCalibrateOutput> {
    let qset = QuestionSet::from_json(&validated.questions)?;
    let max_len = runner.config.agent.max_len.min(runner.backend.max_len());
    let head_max_len = runner.config.agent.head_max_len.min(max_len);

    let mut heads = Vec::with_capacity(qset.items.len());
    for (qid, q) in &qset.items {
        let head = SequenceBuilder::build_head(&*runner.tokenizer, q, head_max_len)?;
        heads.push((qid.as_str(), q, head));
    }

    let mask_tok = runner.tokenizer.special().mask_token.as_str();
    let state_texts: Vec<String> = validated
        .rows
        .iter()
        .map(|r| PythonJson::state(&r.state).replace(mask_tok, " "))
        .collect();
    let state_refs: Vec<&str> = state_texts.iter().map(String::as_str).collect();
    let encoded_states = runner.tokenizer.encode_batch(&state_refs)?;

    let sep_id = runner.tokenizer.special().sep_id;
    let pad_id = runner.tokenizer.special().pad_id;
    let mut samples: Vec<SampleLogits> = Vec::with_capacity(validated.rows.len() * heads.len());

    // Process in chunks of 32 states to stay within tiny memory bounds on any backend
    for chunk_start in (0..validated.rows.len()).step_by(32) {
        let chunk_end = (chunk_start + 32).min(validated.rows.len());
        let mut seqs = Vec::with_capacity((chunk_end - chunk_start) * heads.len());
        let mut metas = Vec::with_capacity((chunk_end - chunk_start) * heads.len());

        for r_idx in chunk_start..chunk_end {
            let row = &validated.rows[r_idx];
            let truncate_left = row.state.is_array();
            for &(qid, q, ref head) in &heads {
                seqs.push(SequenceBuilder::assemble_from_head(
                    sep_id,
                    head,
                    &encoded_states[r_idx],
                    q.question_type(),
                    max_len,
                    truncate_left,
                )?);
                let target_idx = extract_target_index(q, &row.labels[qid]);
                metas.push((q, target_idx));
            }
        }

        let collated = collate_sequences(&seqs, pad_id);
        let fwd_out = runner.backend.forward(&ForwardBatch {
            input_ids: &collated.input_ids,
            lens: &collated.lens,
            marker_pos: &collated.marker_pos,
            marker_mask: &collated.marker_mask,
            qtype: &collated.qtype,
            batch_size: collated.batch_size,
            seq_len: collated.seq_len,
            num_markers: collated.num_markers,
            adapter: None,
        })?;

        let num_k = collated.num_markers;
        for (i, (q, target_idx)) in metas.into_iter().enumerate() {
            let opt_k = q.option_count();
            let lg = fwd_out.logits[i * num_k..i * num_k + opt_k].to_vec();
            let base_t = runner
                .config
                .agent
                .resolve_temperature(q.question_type(), opt_k, lang);
            samples.push(SampleLogits {
                qtype: q.question_type(),
                bucket: temp_bucket(q.question_type(), opt_k),
                logits: lg,
                target_idx,
                base_temp: base_t,
            });
        }
    }

    let before = evaluate_samples(&samples, |s| s.base_temp);

    // Fit 1D NLL-optimal temperatures per question type and per bucket (>= 4 examples)
    let mut fitted_qtype = runner.config.agent.temperature;
    for qt in [QuestionType::Choice, QuestionType::Score, QuestionType::Noul] {
        let sub: Vec<&SampleLogits> = samples.iter().filter(|s| s.qtype == qt).collect();
        if !sub.is_empty() {
            fitted_qtype[qt as usize] = fit_optimal_temperature(&sub);
        }
    }

    let mut by_bucket: HashMap<String, Vec<&SampleLogits>> = HashMap::new();
    for s in &samples {
        by_bucket.entry(s.bucket.clone()).or_default().push(s);
    }
    let mut fitted_buckets: HashMap<String, f64> = HashMap::new();
    for (bkey, group) in by_bucket {
        if group.len() >= 4 {
            fitted_buckets.insert(bkey, fit_optimal_temperature(&group));
        }
    }

    let after = evaluate_samples(&samples, |s| {
        fitted_buckets
            .get(&s.bucket)
            .copied()
            .unwrap_or(fitted_qtype[s.qtype as usize])
    });
    let recommended_min_confidence = recommend_threshold(&samples, |s| {
        fitted_buckets
            .get(&s.bucket)
            .copied()
            .unwrap_or(fitted_qtype[s.qtype as usize])
    });

    let mut cfg_map = Map::new();
    cfg_map.insert("r".into(), json!(0));
    cfg_map.insert("lora_alpha".into(), json!(0.0));
    cfg_map.insert("base_model_name_or_path".into(), json!(base_model));
    cfg_map.insert("temperature".into(), json!(fitted_qtype));
    cfg_map.insert("temperature_by_options".into(), json!(fitted_buckets));
    if let Some(lg) = lang.map(str::trim).filter(|s| !s.is_empty()) {
        let mut lm = Map::new();
        lm.insert(
            lg.to_ascii_lowercase(),
            json!({
                "temperature": fitted_qtype,
                "temperature_by_options": fitted_buckets,
            }),
        );
        cfg_map.insert("lang_temperatures".into(), Value::Object(lm));
    }

    let cfg_val = Value::Object(cfg_map);
    let cfg_bytes = serde_json::to_vec_pretty(&cfg_val)?;
    let cfg_path = output_dir.join(format!("{adapter_name}.adapter_config.json"));
    std::fs::write(&cfg_path, &cfg_bytes)?;

    let mut st_meta = HashMap::new();
    st_meta.insert("calibration_only".to_string(), "true".to_string());
    st_meta.insert("base_model".to_string(), base_model.to_string());
    st_meta.insert("adapter_config".to_string(), serde_json::to_string(&cfg_val)?);
    let st_bytes = write_safetensors_bytes(&[], Some(&st_meta))?;
    let st_path = output_dir.join(format!("{adapter_name}.safetensors"));
    std::fs::write(&st_path, st_bytes)?;

    Ok(NativeCalibrateOutput {
        before,
        after,
        recommended_min_confidence,
        st_path,
        cfg_path,
    })
}

fn calibrate_on_vision_runner(
    runner: &VisionModelRunner,
    validated: &ValidatedDataset,
    adapter_name: &str,
    lang: Option<&str>,
    output_dir: &Path,
) -> Result<NativeCalibrateOutput> {
    let qset = QuestionSet::from_json(&validated.questions)?;
    let opts = PredictOptions {
        lang: lang.map(str::to_string),
        ..PredictOptions::default()
    };

    let mut samples: Vec<SampleLogits> = Vec::with_capacity(validated.rows.len() * qset.items.len());
    for row in &validated.rows {
        let (refs, state_text) = extract_vision_refs(Some(&row.state), None, None)?;
        let images = resolve_training_image_refs(&refs)?;
        let (row_qset, fwd_out) =
            runner.predict_raw_logits(&images, &state_text, &validated.questions, None, &opts)?;
        let max_k = fwd_out.max_k;
        for (q_idx, (qid, q)) in row_qset.items.iter().enumerate() {
            let opt_k = q.option_count();
            let lg = fwd_out.logits[q_idx * max_k..q_idx * max_k + opt_k].to_vec();
            let target_idx = extract_target_index(q, &row.labels[qid]);
            let base_t = runner.cfg.temperature_for(q.question_type(), opt_k);
            samples.push(SampleLogits {
                qtype: q.question_type(),
                bucket: temp_bucket(q.question_type(), opt_k),
                logits: lg,
                target_idx,
                base_temp: base_t,
            });
        }
    }

    let before = evaluate_samples(&samples, |s| s.base_temp);

    let mut fitted_qtype = runner.cfg.temperature;
    for qt in [QuestionType::Choice, QuestionType::Score, QuestionType::Noul] {
        let sub: Vec<&SampleLogits> = samples.iter().filter(|s| s.qtype == qt).collect();
        if !sub.is_empty() {
            fitted_qtype[qt as usize] = fit_optimal_temperature(&sub);
        }
    }

    let mut by_bucket: HashMap<String, Vec<&SampleLogits>> = HashMap::new();
    for s in &samples {
        by_bucket.entry(s.bucket.clone()).or_default().push(s);
    }
    let mut fitted_buckets: HashMap<String, f64> = HashMap::new();
    for (bkey, group) in by_bucket {
        if group.len() >= 4 {
            fitted_buckets.insert(bkey, fit_optimal_temperature(&group));
        }
    }

    let after = evaluate_samples(&samples, |s| {
        fitted_buckets
            .get(&s.bucket)
            .copied()
            .unwrap_or(fitted_qtype[s.qtype as usize])
    });
    let recommended_min_confidence = recommend_threshold(&samples, |s| {
        fitted_buckets
            .get(&s.bucket)
            .copied()
            .unwrap_or(fitted_qtype[s.qtype as usize])
    });

    let mut cfg_map = Map::new();
    cfg_map.insert("r".into(), json!(0));
    cfg_map.insert("lora_alpha".into(), json!(0.0));
    cfg_map.insert("base_model_name_or_path".into(), json!("vision"));
    cfg_map.insert("temperature".into(), json!(fitted_qtype));
    cfg_map.insert("temperature_by_options".into(), json!(fitted_buckets));
    if let Some(lg) = lang.map(str::trim).filter(|s| !s.is_empty()) {
        let mut lm = Map::new();
        lm.insert(
            lg.to_ascii_lowercase(),
            json!({
                "temperature": fitted_qtype,
                "temperature_by_options": fitted_buckets,
            }),
        );
        cfg_map.insert("lang_temperatures".into(), Value::Object(lm));
    }

    let cfg_val = Value::Object(cfg_map);
    let cfg_bytes = serde_json::to_vec_pretty(&cfg_val)?;
    let cfg_path = output_dir.join(format!("{adapter_name}.adapter_config.json"));
    std::fs::write(&cfg_path, &cfg_bytes)?;

    let mut st_meta = HashMap::new();
    st_meta.insert("calibration_only".to_string(), "true".to_string());
    st_meta.insert("base_model".to_string(), "vision".to_string());
    st_meta.insert("adapter_config".to_string(), serde_json::to_string(&cfg_val)?);
    let st_bytes = write_safetensors_bytes(&[], Some(&st_meta))?;
    let st_path = output_dir.join(format!("{adapter_name}.safetensors"));
    std::fs::write(&st_path, st_bytes)?;

    Ok(NativeCalibrateOutput {
        before,
        after,
        recommended_min_confidence,
        st_path,
        cfg_path,
    })
}

fn extract_target_index(q: &Question, label: &Value) -> usize {
    match q {
        Question::Choice { options, .. } => {
            let s = label.as_str().unwrap_or("");
            options.iter().position(|(k, _)| k == s).unwrap_or(0)
        }
        Question::Score { levels, .. } => label
            .as_u64()
            .map(|u| (u as usize).min(levels.len().saturating_sub(1)))
            .unwrap_or(0),
        Question::Noul { .. } => usize::from(label.as_bool().unwrap_or(false)),
    }
}

fn fit_optimal_temperature(samples: &[&SampleLogits]) -> f64 {
    let eval_nll = |temp: f64| -> f64 {
        let mut sum = 0.0f64;
        for s in samples {
            let probs = tempered_probabilities(&s.logits, s.logits.len(), temp);
            let p = probs.get(s.target_idx).copied().unwrap_or(1e-12).max(1e-12);
            sum -= p.ln();
        }
        sum / (samples.len().max(1) as f64)
    };

    let mut best_t = 1.0f64;
    let mut best_nll = eval_nll(1.0);
    // Coarse sweep [0.50, 5.00] step 0.05
    let mut step_idx = 0usize;
    while step_idx <= 90 {
        let t = 0.50 + (step_idx as f64) * 0.05;
        let nll = eval_nll(t);
        if nll < best_nll {
            best_nll = nll;
            best_t = t;
        }
        step_idx += 1;
    }
    // Fine polish +/- 0.06 around best_t in 0.002 increments
    let lo = (best_t - 0.06).max(0.50);
    let hi = (best_t + 0.06).min(5.00);
    let mut t = lo;
    while t <= hi + 1e-9 {
        let nll = eval_nll(t);
        if nll < best_nll {
            best_nll = nll;
            best_t = t;
        }
        t += 0.002;
    }
    round4(clamp_temperature(best_t))
}

fn evaluate_samples<F>(samples: &[SampleLogits], temp_fn: F) -> EvalMetrics
where
    F: Fn(&SampleLogits) -> f64,
{
    if samples.is_empty() {
        return EvalMetrics::default();
    }
    let n = samples.len() as f64;
    let mut correct = 0usize;
    let mut nll_sum = 0.0f64;
    let mut brier_sum = 0.0f64;
    let num_bins = 10usize;
    let mut bin_count = vec![0usize; num_bins];
    let mut bin_conf = vec![0.0f64; num_bins];
    let mut bin_acc = vec![0.0f64; num_bins];

    for s in samples {
        let t = temp_fn(s);
        let probs = tempered_probabilities(&s.logits, s.logits.len(), t);
        let mut pred_idx = 0usize;
        for i in 1..probs.len() {
            if probs[i] > probs[pred_idx] {
                pred_idx = i;
            }
        }
        let max_p = probs.get(pred_idx).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let is_ok = pred_idx == s.target_idx;
        if is_ok {
            correct += 1;
        }
        let p_true = probs.get(s.target_idx).copied().unwrap_or(1e-12).max(1e-12);
        nll_sum -= p_true.ln();

        let mut brier_row = 0.0f64;
        for (i, &p) in probs.iter().enumerate() {
            let y = if i == s.target_idx { 1.0 } else { 0.0 };
            brier_row += (p - y).powi(2);
        }
        brier_sum += brier_row / (probs.len().max(1) as f64);

        let b_idx = ((max_p * (num_bins as f64)).floor() as usize).min(num_bins - 1);
        bin_count[b_idx] += 1;
        bin_conf[b_idx] += max_p;
        if is_ok {
            bin_acc[b_idx] += 1.0;
        }
    }

    let mut ece = 0.0f64;
    for b in 0..num_bins {
        if bin_count[b] > 0 {
            let bc = bin_count[b] as f64;
            ece += (bc / n) * ((bin_acc[b] / bc) - (bin_conf[b] / bc)).abs();
        }
    }

    EvalMetrics {
        val_acc: Some(round4((correct as f64) / n)),
        val_nll: Some(round4(nll_sum / n)),
        val_ece: Some(round4(ece)),
        val_brier: Some(round4(brier_sum / n)),
    }
}

fn recommend_threshold<F>(samples: &[SampleLogits], temp_fn: F) -> f64
where
    F: Fn(&SampleLogits) -> f64,
{
    let scored: Vec<(f64, bool)> = samples
        .iter()
        .map(|s| {
            let probs = tempered_probabilities(&s.logits, s.logits.len(), temp_fn(s));
            let mut pred_idx = 0usize;
            for i in 1..probs.len() {
                if probs[i] > probs[pred_idx] {
                    pred_idx = i;
                }
            }
            let conf = probs.get(pred_idx).copied().unwrap_or(0.0);
            (conf, pred_idx == s.target_idx)
        })
        .collect();

    for step in 10..=19 {
        let thresh = (step as f64) * 0.05;
        let kept: Vec<&(f64, bool)> = scored.iter().filter(|(c, _)| *c >= thresh).collect();
        if kept.len() * 4 >= scored.len().max(1) {
            let prec =
                (kept.iter().filter(|(_, ok)| *ok).count() as f64) / (kept.len() as f64);
            if prec >= 0.90 {
                return round4(thresh);
            }
        }
    }
    0.85
}

pub fn parse_optional_min_conf(v: Option<&Value>, default_val: f64) -> Result<(f64, MinConfidenceSpec)> {
    match v {
        None | Some(Value::Null) => Ok((default_val, MinConfidenceSpec::Scalar(default_val))),
        Some(val) => {
            let spec = MinConfidenceSpec::from_json(val)?;
            let scalar = val.as_f64().unwrap_or(default_val);
            Ok((scalar, spec))
        }
    }
}
