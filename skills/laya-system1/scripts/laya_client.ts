/**
 * Zero-dependency TypeScript / ESM client for Laya System-1 (`laya-server`).
 *
 * Compatible out of the box with Node.js 18+, Bun, Deno, Cloudflare Workers, and Browsers.
 * Includes full REST API, Streamable HTTP MCP (`/mcp`), Bayesian gating helper, and
 * Browser WebGPU SDK (`LayaBrowserEngine` via `/sdk/laya-webgpu.{js,wasm}`) loader.
 */

export const DEFAULT_LAYA_URL = "http://127.0.0.1:7885";
export const MAX_BATCH_STATES = 64;

export interface ChoiceQuestion {
  type: "choice";
  instructions?: string;
  criteria: Record<string, string> | string[];
}

export interface ScoreQuestion {
  type: "score";
  instructions?: string;
  criteria: string[];
}

export interface NoulQuestion {
  type: "noul";
  instructions?: string;
  criteria?: { false?: string; true?: string };
  if_false?: string;
  if_true?: string;
}

export type QuestionSpec = ChoiceQuestion | ScoreQuestion | NoulQuestion;
export type QuestionMap = Record<string, QuestionSpec>;

export type MinConfidenceBucket =
  | "default"
  | `${"choice" | "score" | "noul"}:${"2" | "3-5" | "6-10" | "11+"}`;

export type MinConfidence = number | Partial<Record<MinConfidenceBucket, number>>;

export interface BaseAnswer {
  confidence: number;
  answer_confidence?: number;
  action?: { act_probability: number };
  abstention?: "passed" | "abstained";
  abstention_threshold?: number;
  low_confidence?: boolean;
}

export interface ChoiceAnswer extends BaseAnswer {
  type: "choice";
  choice: string;
  probabilities: Record<string, number>;
  x_jev_confidence?: number;
}

export interface ScoreAnswer extends BaseAnswer {
  type: "score";
  score: number;
  probabilities: Record<string, number>;
  legend: Record<string, string>;
  x_jev_confidence?: number;
}

export interface NoulAnswer extends BaseAnswer {
  type: "noul";
  noul: number;
}

export type AnswerValue = ChoiceAnswer | ScoreAnswer | NoulAnswer;

export interface RouteInfo {
  model: string;
  repo: string;
  reason: string;
  adapter?: string;
}

export interface DecideResponse {
  model: string;
  answers: Record<string, AnswerValue>;
  usage: {
    input_tokens: number;
    output_tokens: number;
    state_tokens?: number;
    state_tokens_dropped?: number;
    truncated?: boolean;
    truncated_questions?: string[];
  };
  routing?: RouteInfo;
  inferMs?: number;
  wallMs?: number;
}

export interface DecideOptions {
  model?: string;
  minConfidence?: MinConfidence;
  lang?: string;
  langGuess?: string;
  task?: string;
  maxLen?: number;
  headMaxLen?: number;
}

export interface ModelCatalogEntry {
  name: string;
  kind: "checkpoint" | "lora" | string;
  status: "loaded" | "unloaded" | string;
  device: string | null;
  quant: string | null;
  memory_mb: number;
  idle_secs: number | null;
  version: number | null;
  rank: number | null;
  path: string;
}

export interface AdminModelsResponse {
  models: ModelCatalogEntry[];
  preload: string;
  lazy_auto_load: boolean;
  max_loaded: number;
  idle_unload_secs: number;
  default_device: string;
  default_quant: string;
}

export interface TrainJobRequest {
  base_model: string;
  adapter_name: string;
  mode: "calibrate" | "lora" | "lora+calibrate" | "finetune";
  device?: "auto" | "cuda:0" | "cuda:1" | "cpu" | string;
  questions: QuestionMap;
  csv?: string;
  jsonl?: string;
  dataset_name?: string;
  rank?: number;
  alpha?: number;
  epochs?: number;
  lr?: number;
  lang?: string;
  auto_reload?: boolean;
}

export interface TrainMetrics {
  val_acc?: number;
  val_ece?: number;
  val_nll?: number;
  [key: string]: unknown;
}

export interface TrainJobStatus {
  job_id?: string;
  id?: string;
  status: "queued" | "running" | "completed" | "failed" | string;
  mode?: string;
  epoch?: number;
  epochs?: number;
  step?: number;
  total_steps?: number;
  loss?: number;
  val_acc?: number;
  before?: TrainMetrics;
  after?: TrainMetrics;
  recommended_min_confidence?: number;
  artifact_path?: string;
  reloaded?: boolean;
  error?: string;
}

export interface LayaClientConfig {
  baseUrl?: string;
  apiKey?: string;
  timeoutMs?: number;
}

/**
 * Calibrated Bayesian posterior update combining Laya's P(y=1|state) with a domain prior.
 */
export function bayesianGate(likelihoodProb: number, priorProb = 0.5, eps = 1e-6): number {
  const p = Math.min(Math.max(likelihoodProb, eps), 1 - eps);
  const pi = Math.min(Math.max(priorProb, eps), 1 - eps);
  const odds = (p / (1 - p)) * (pi / (1 - pi));
  return Math.round((odds / (1 + odds)) * 1e6) / 1e6;
}

function readEnv(key: string): string | undefined {
  const g = globalThis as Record<string, unknown>;
  const proc = g.process as { env?: Record<string, string | undefined> } | undefined;
  if (proc?.env && key in proc.env) return proc.env[key];
  const deno = g.Deno as { env?: { get?: (k: string) => string | undefined } } | undefined;
  if (deno?.env?.get) return deno.env.get(key);
  return undefined;
}

export class LayaClient {
  public readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly timeoutMs: number;

  constructor(cfg: LayaClientConfig = {}) {
    const raw = cfg.baseUrl ?? readEnv("LAYA_URL") ?? DEFAULT_LAYA_URL;
    this.baseUrl = raw.replace(/\/+$/, "");
    this.apiKey = cfg.apiKey ?? readEnv("LAYA_API_KEY");
    this.timeoutMs = cfg.timeoutMs ?? 60_000;
  }

  private buildHeaders(hasJsonBody: boolean): Record<string, string> {
    const h: Record<string, string> = { Accept: "application/json" };
    if (hasJsonBody) h["Content-Type"] = "application/json";
    if (this.apiKey) h["Authorization"] = `Bearer ${this.apiKey}`;
    return h;
  }

  private async requestJson<T>(
    method: string,
    path: string,
    body?: unknown,
    timeoutMs?: number,
  ): Promise<{ data: T; headers: Headers; wallMs: number }> {
    const url = `${this.baseUrl}${path.startsWith("/") ? path : `/${path}`}`;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs ?? this.timeoutMs);
    const t0 = performance.now();

    try {
      const resp = await fetch(url, {
        method,
        headers: this.buildHeaders(body !== undefined),
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });
      const wallMs = Math.round((performance.now() - t0) * 1000) / 1000;
      const text = await resp.text();
      const cleanText = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
      if (!resp.ok) {
        let detail = cleanText;
        try {
          const parsed = JSON.parse(cleanText) as { detail?: unknown };
          if (parsed && typeof parsed === "object" && "detail" in parsed) {
            detail = JSON.stringify(parsed.detail);
          }
        } catch {
          // keep raw error text
        }
        throw new Error(`HTTP ${resp.status} from ${url}: ${detail}`);
      }
      return { data: JSON.parse(cleanText) as T, headers: resp.headers, wallMs };
    } finally {
      clearTimeout(timer);
    }
  }

  async health(): Promise<Record<string, unknown>> {
    const { data, wallMs } = await this.requestJson<Record<string, unknown>>("GET", "/health");
    return { ...data, wallMs };
  }

  async models(): Promise<AdminModelsResponse> {
    const { data } = await this.requestJson<AdminModelsResponse>("GET", "/v1/admin/models");
    return data;
  }

  async loadModel(
    model: string,
    opts: { device?: string; quant?: "fp16" | "q8_0" | "q4_0" | "fp32"; path?: string } = {},
  ): Promise<Record<string, unknown>> {
    const { data } = await this.requestJson<Record<string, unknown>>(
      "POST",
      "/v1/admin/models/load",
      { model, ...opts },
      180_000,
    );
    return data;
  }

  async unloadModel(model: string): Promise<Record<string, unknown>> {
    const { data } = await this.requestJson<Record<string, unknown>>(
      "POST",
      "/v1/admin/models/unload",
      { model },
    );
    return data;
  }

  async reload(model?: string): Promise<Record<string, unknown>> {
    const { data } = await this.requestJson<Record<string, unknown>>(
      "POST",
      "/v1/admin/reload",
      model ? { model } : {},
      180_000,
    );
    return data;
  }

  async route(
    state: unknown,
    opts: { questions?: QuestionMap; model?: string; lang?: string; task?: string } = {},
  ): Promise<RouteInfo> {
    const { data } = await this.requestJson<RouteInfo>("POST", "/v1/route", { state, ...opts });
    return data;
  }

  async decide(
    state: unknown,
    questions: QuestionMap,
    opts: DecideOptions = {},
  ): Promise<DecideResponse> {
    const payload: Record<string, unknown> = { state, questions };
    if (opts.model !== undefined) payload.model = opts.model;
    if (opts.minConfidence !== undefined) payload.min_confidence = opts.minConfidence;
    if (opts.lang !== undefined) payload.lang = opts.lang;
    if (opts.langGuess !== undefined) payload.lang_guess = opts.langGuess;
    if (opts.task !== undefined) payload.task = opts.task;
    if (opts.maxLen !== undefined) payload.max_len = opts.maxLen;
    if (opts.headMaxLen !== undefined) payload.head_max_len = opts.headMaxLen;

    const { data, headers, wallMs } = await this.requestJson<DecideResponse>(
      "POST",
      "/v1/systemone",
      payload,
    );
    const inferHdr = headers.get("x-inference-time-ms");
    return {
      ...data,
      inferMs: inferHdr ? Number(inferHdr) : undefined,
      wallMs,
    };
  }

  async decideBatch(
    states: unknown[],
    questions: QuestionMap,
    opts: DecideOptions & { batchSize?: number } = {},
  ): Promise<{ results: DecideResponse[]; inferMs: number; wallMs: number }> {
    if (states.length === 0) return { results: [], inferMs: 0, wallMs: 0 };
    const step = Math.max(1, Math.min(opts.batchSize ?? MAX_BATCH_STATES, MAX_BATCH_STATES));
    const results: DecideResponse[] = [];
    let totalInfer = 0;
    let totalWall = 0;

    for (let i = 0; i < states.length; i += step) {
      const chunk = states.slice(i, i + step);
      const payload: Record<string, unknown> = { states: chunk, questions };
      if (opts.model !== undefined) payload.model = opts.model;
      if (opts.minConfidence !== undefined) payload.min_confidence = opts.minConfidence;
      if (opts.lang !== undefined) payload.lang = opts.lang;
      if (opts.maxLen !== undefined) payload.max_len = opts.maxLen;
      if (opts.headMaxLen !== undefined) payload.head_max_len = opts.headMaxLen;

      const { data, headers, wallMs } = await this.requestJson<{ results: DecideResponse[] }>(
        "POST",
        "/v1/systemone/batch",
        payload,
      );
      results.push(...data.results);
      totalWall += wallMs;
      const inferHdr = headers.get("x-inference-time-ms");
      if (inferHdr) totalInfer += Number(inferHdr);
    }

    return {
      results,
      inferMs: Math.round(totalInfer * 1000) / 1000,
      wallMs: Math.round(totalWall * 1000) / 1000,
    };
  }

  async feedback(
    state: unknown,
    questions: QuestionMap,
    labels: Record<string, unknown>,
    dataset = "feedback",
  ): Promise<Record<string, unknown>> {
    const { data } = await this.requestJson<Record<string, unknown>>("POST", "/v1/admin/feedback", {
      state,
      questions,
      labels,
      dataset,
    });
    return data;
  }

  async startTrain(req: TrainJobRequest): Promise<TrainJobStatus> {
    const { data } = await this.requestJson<TrainJobStatus>("POST", "/v1/admin/train", req, 120_000);
    return data;
  }

  async getTrainStatus(jobId: string): Promise<TrainJobStatus> {
    const { data } = await this.requestJson<TrainJobStatus>("GET", `/v1/admin/train/${jobId}`);
    return data;
  }

  async waitForTrain(
    jobId: string,
    pollMs = 1000,
    onProgress?: (status: TrainJobStatus) => void,
  ): Promise<TrainJobStatus> {
    for (;;) {
      const st = await this.getTrainStatus(jobId);
      onProgress?.(st);
      if (st.status === "completed" || st.status === "done") return st;
      if (st.status === "failed" || st.status === "error") {
        throw new Error(`Training job ${jobId} failed: ${st.error ?? JSON.stringify(st)}`);
      }
      await new Promise((r) => setTimeout(r, pollMs));
    }
  }

  async mcpListTools(): Promise<Record<string, unknown>> {
    const { data } = await this.requestJson<Record<string, unknown>>("POST", "/mcp", {
      jsonrpc: "2.0",
      id: 1,
      method: "tools/list",
      params: {},
    });
    return data;
  }

  async mcpCall(
    toolName: string,
    args: Record<string, unknown> = {},
  ): Promise<Record<string, unknown>> {
    const { data } = await this.requestJson<Record<string, unknown>>("POST", "/mcp", {
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: { name: toolName, arguments: args },
    });
    return data;
  }
}

// ---------------------------------------------------------------------------
// Browser WebGPU / WASM SIMD128 Offline SDK Helper (`LayaBrowserEngine`)
// ---------------------------------------------------------------------------

export interface LayaBrowserEngineLike {
  predict(
    stateJson: string,
    questionsJson: string,
    adapterName?: string | null,
    minConfidence?: number | null,
  ): Promise<DecideResponse>;
  loadLoraFromBytes(name: string, loraBytes: Uint8Array): void;
  backendInfo(): {
    backend: string;
    device: string;
    quant: string;
    max_len: number;
    memory_bytes: number;
    loaded_adapters: string[];
  };
}

export interface BrowserWebGpuLoadOptions {
  baseUrl?: string;
  modelName?: "multilingual" | "english" | "typed-decisions" | string;
  quant?: "q8_0" | "q4_0";
  loraName?: string;
  preferWebGpu?: boolean;
}

/**
 * Dynamically imports `/sdk/laya-webgpu.js` + `/sdk/laya-webgpu.wasm` in the browser and
 * initializes an offline `LayaBrowserEngine` (WebGPU WGSL with automatic WASM SIMD128 fallback).
 *
 * Example:
 * ```ts
 * const engine = await loadBrowserWebGpuEngine({ modelName: "multilingual", quant: "q8_0" });
 * const res = await engine.predict("Giao hàng chậm quá!", JSON.stringify(questions), null, 0.8);
 * ```
 */
export async function loadBrowserWebGpuEngine(
  opts: BrowserWebGpuLoadOptions = {},
): Promise<LayaBrowserEngineLike> {
  const base = (opts.baseUrl ?? DEFAULT_LAYA_URL).replace(/\/+$/, "");
  const model = opts.modelName ?? "multilingual";
  const quant = opts.quant ?? "q8_0";

  const wasmModule = (await import(/* @vite-ignore */ `${base}/sdk/laya-webgpu.js`)) as {
    default: (wasmUrl: string) => Promise<unknown>;
    LayaBrowserEngine: {
      loadFromUrls: (cfg: Record<string, unknown>) => Promise<LayaBrowserEngineLike>;
    };
  };

  await wasmModule.default(`${base}/sdk/laya-webgpu.wasm`);
  return wasmModule.LayaBrowserEngine.loadFromUrls({
    modelUrl: `${base}/sdk/models/${model}/model.${quant}.layaq`,
    tokenizerUrl: `${base}/sdk/models/${model}/tokenizer/tokenizer.json`,
    configUrl: `${base}/sdk/models/${model}/encoder/config.json`,
    agentConfigUrl: `${base}/sdk/models/${model}/rl_agent_config.json`,
    loraUrl: opts.loraName ? `${base}/sdk/loras/${opts.loraName}` : undefined,
    loraName: opts.loraName,
    preferWebGpu: opts.preferWebGpu ?? true,
  });
}
