//! `laya-server` library crate: unified CLI commands, lazy/selective `ArcSwap` Model & Multi-LoRA
//! Manager, worker-pull adaptive micro-batcher, and Axum HTTP + Playground server.

pub mod backends;
pub mod batcher;
pub mod commands;
pub mod http;
pub mod manager;
pub mod mcp;
pub mod ref_backend;
pub mod skill_export;
pub mod trainer;
pub mod vision;

pub use backends::{
    BackendSlotSpec, HostBackendsSummary, SimpleTestTokenizer, WgpuDeviceSummary,
    build_synthetic_micro_checkpoint, discover_host_backends, instantiate_backend_slots,
    select_recommended_device_and_quant,
};
pub use batcher::NativeBatcher;
pub use commands::{
    BenchmarkArgs, Cli, Commands, DoctorArgs, ExportArgs, ExportSkillArgs, McpArgs, PredictArgs,
    ServeArgs, run_benchmark, run_doctor, run_export, run_export_skill, run_mcp, run_predict,
    run_serve,
};
pub use http::{AppState, ServerHttpConfig, build_router};
pub use manager::{
    LoadedCheckpoint, ManagerConfig, ModelCatalogEntry, ModelManager, RunnerSlot, RunnerSlotGuard,
    discover_checkpoints, discover_loras,
};
pub use mcp::{
    McpOutcome, McpStdioTarget, handle_mcp_value, mcp_tool_definitions, normalize_remote_mcp_url,
    run_mcp_stdio_loop,
};
pub use ref_backend::RefBackend;
pub use skill_export::{build_skill_files, build_skill_zip_bytes, write_skill_export_to_disk};
pub use trainer::{
    DatasetValidationFailure, EvalMetrics, RowValidationError, TrainJobRecord, TrainJobRequest,
    TrainingManager, build_dataset_template, validate_csv_dataset, validate_jsonl_dataset,
};
pub use vision::{NativeVisionConfig, NativeVisionManager};
