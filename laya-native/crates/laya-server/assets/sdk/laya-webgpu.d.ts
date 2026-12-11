/* tslint:disable */
/* eslint-disable */

export class LayaBrowserEngine {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Return backend & adapter diagnostics `{ backend, device, quant, max_len, memory_bytes, loaded_adapters }`.
     */
    backendInfo(): any;
    /**
     * Load a Laya checkpoint directly from in-memory `Uint8Array` / string buffers (e.g. local
     * drag-and-drop `File` objects — 100% offline, zero network requests!).
     */
    static loadFromBytes(weights_bytes: Uint8Array | number[], tokenizer_json: string, config_json: string, agent_config_json: string, lora_bytes?: Uint8Array | number[] | null, prefer_web_gpu?: boolean | null, lora_config_json?: string | null): Promise<LayaBrowserEngine>;
    /**
     * Load a Laya checkpoint + optional LoRA / calibration adapter from remote/local HTTP URLs in
     * the browser (`loraUrl` + optional `loraConfigUrl`, or `loraConfigUrl` alone for 0-weight
     * calibration-only adapters).
     */
    static loadFromUrls(options: any): Promise<LayaBrowserEngine>;
    /**
     * Hot-load a named Multi-LoRA `.safetensors` adapter + optional `.adapter_config.json` (or
     * empty `loraBytes` + `configJson` for a 0-weight calibration-only adapter) into browser
     * memory without reloading the base model weights!
     */
    loadLoraFromBytes(name: string, lora_bytes?: Uint8Array | number[] | null, config_json?: string | null): void;
    /**
     * Hot-load a named Multi-LoRA `.safetensors` adapter and/or `.adapter_config.json` from HTTP
     * URLs at runtime without reloading the base model weights!
     */
    loadLoraFromUrls(name: string, lora_url?: string | null, config_url?: string | null): Promise<void>;
    /**
     * Run calibrated System-1 inference on `(stateJson, questionsJson)` with optional Multi-LoRA
     * `adapterName`, optional `minConfidence` abstention threshold, and optional `lang` code for
     * per-language temperature calibration (`lang_temperatures`).
     */
    predict(state_json: string, questions_json: string, adapter_name?: string | null, min_confidence?: number | null, lang?: string | null): Promise<any>;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_layabrowserengine_free: (a: number, b: number) => void;
    readonly layabrowserengine_backendInfo: (a: number, b: number) => void;
    readonly layabrowserengine_loadFromBytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number) => any;
    readonly layabrowserengine_loadFromUrls: (a: any) => any;
    readonly layabrowserengine_loadLoraFromBytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => void;
    readonly layabrowserengine_loadLoraFromUrls: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => any;
    readonly layabrowserengine_predict: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => any;
    readonly __wasm_bindgen_func_elem_1742: (a: number, b: number, c: number, d: any) => void;
    readonly __wasm_bindgen_func_elem_1759: (a: number, b: number, c: any, d: any) => void;
    readonly __wasm_bindgen_func_elem_549: (a: number, b: number, c: any) => void;
    readonly __wbindgen_export: (a: number, b: number) => number;
    readonly __wbindgen_export2: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_export3: (a: number, b: number, c: number) => void;
    readonly __wbindgen_export4: (a: number) => void;
    readonly __wbindgen_export5: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_export6: (a: number, b: number) => void;
    readonly __wbindgen_add_to_stack_pointer: (a: number) => number;
    readonly __wbindgen_export7: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
