/* global chrome, importScripts, CLVLayaCore */
"use strict";

importScripts("clv_core.js");

const STORAGE_KEY = "layaCopilotSettings";
const DEFAULT_TIMEOUT_MS = 8000;

let cachedCatalog = {
  serverUrl: "",
  fetchedAt: 0,
  models: [],
};

async function getSettings() {
  const res = await chrome.storage.local.get(STORAGE_KEY);
  const stored = res && res[STORAGE_KEY] && typeof res[STORAGE_KEY] === "object" ? res[STORAGE_KEY] : {};
  const merged = { ...CLVLayaCore.DEFAULT_SETTINGS, ...stored };
  merged.serverUrl = CLVLayaCore.normalizeServerUrl(merged.serverUrl);
  return merged;
}

async function saveSettings(partial) {
  const current = await getSettings();
  const next = { ...current, ...(partial || {}) };
  next.serverUrl = CLVLayaCore.normalizeServerUrl(next.serverUrl);
  await chrome.storage.local.set({ [STORAGE_KEY]: next });
  return next;
}

chrome.runtime.onInstalled.addListener(() => {
  getSettings()
    .then((merged) => chrome.storage.local.set({ [STORAGE_KEY]: merged }))
    .catch(() => {});
});

function buildHeaders(apiKey, isJson) {
  const headers = {};
  if (isJson) headers["Content-Type"] = "application/json";
  headers["Accept"] = "application/json";
  const key = String(apiKey || "").trim();
  if (key) {
    headers["Authorization"] = `Bearer ${key}`;
  }
  return headers;
}

async function fetchJson(url, options, timeoutMs = DEFAULT_TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const t0 = performance.now();
  try {
    const resp = await fetch(url, {
      ...options,
      signal: controller.signal,
      cache: "no-store",
    });
    const latencyMs = Math.round((performance.now() - t0) * 10) / 10;
    const infHeader = resp.headers.get("x-inference-time-ms");
    const inferenceMs = infHeader !== null ? Number.parseFloat(infHeader) : null;

    let data = null;
    const text = await resp.text();
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = { raw: text };
      }
    }

    if (!resp.ok) {
      const detail =
        (data && (data.detail || data.error || data.message)) ||
        `HTTP ${resp.status} ${resp.statusText || ""}`.trim();
      return {
        ok: false,
        status: resp.status,
        latencyMs,
        inferenceMs: Number.isFinite(inferenceMs) ? inferenceMs : null,
        data,
        error: String(detail),
      };
    }

    return {
      ok: true,
      status: resp.status,
      latencyMs,
      inferenceMs: Number.isFinite(inferenceMs) ? inferenceMs : null,
      data,
      error: null,
    };
  } catch (err) {
    const latencyMs = Math.round((performance.now() - t0) * 10) / 10;
    const isAbort = err && err.name === "AbortError";
    return {
      ok: false,
      status: 0,
      latencyMs,
      inferenceMs: null,
      data: null,
      error: isAbort
        ? `Quá thời gian chờ (${timeoutMs}ms) tới máy chủ Laya`
        : err?.message || "Không thể kết nối tới máy chủ Laya",
    };
  } finally {
    clearTimeout(timer);
  }
}

async function fetchJsonWithFallback(serverUrl, paths, options, timeoutMs = DEFAULT_TIMEOUT_MS) {
  let last = null;
  for (let i = 0; i < paths.length; i++) {
    const url = `${serverUrl}${paths[i]}`;
    const res = await fetchJson(url, options, timeoutMs);
    if (res.ok || res.status !== 404) {
      return { ...res, endpoint: paths[i] };
    }
    last = { ...res, endpoint: paths[i] };
  }
  return last || { ok: false, status: 404, latencyMs: 0, inferenceMs: null, data: null, error: "Endpoint không tồn tại" };
}

async function handleHealth(msg) {
  const settings = await getSettings();
  const serverUrl = CLVLayaCore.normalizeServerUrl(msg.serverUrl || settings.serverUrl);
  const apiKey = msg.apiKey !== undefined ? msg.apiKey : settings.apiKey;
  const res = await fetchJson(`${serverUrl}/health`, {
    method: "GET",
    headers: buildHeaders(apiKey, false),
  });
  return {
    ok: res.ok,
    status: res.status,
    latencyMs: res.latencyMs,
    serverUrl,
    data: res.data,
    error: res.error,
  };
}

async function handleModels(msg) {
  const settings = await getSettings();
  const serverUrl = CLVLayaCore.normalizeServerUrl(msg.serverUrl || settings.serverUrl);
  const apiKey = msg.apiKey !== undefined ? msg.apiKey : settings.apiKey;
  const effectiveSettings = {
    ...settings,
    ...(msg.policyModel !== undefined ? { policyModel: msg.policyModel } : {}),
    ...(msg.judgeModel !== undefined ? { judgeModel: msg.judgeModel } : {}),
  };

  const res = await fetchJsonWithFallback(
    serverUrl,
    ["/v1/admin/models", "/v1/models"],
    {
      method: "GET",
      headers: buildHeaders(apiKey, false),
    }
  );

  if (!res.ok) {
    return {
      ok: false,
      status: res.status,
      latencyMs: res.latencyMs,
      serverUrl,
      models: [],
      resolved: CLVLayaCore.resolveModels([], effectiveSettings),
      data: res.data,
      error: res.error,
    };
  }

  const resolved = CLVLayaCore.resolveModels(res.data, effectiveSettings);
  cachedCatalog = {
    serverUrl,
    fetchedAt: Date.now(),
    models: resolved.models,
  };

  return {
    ok: true,
    status: res.status,
    latencyMs: res.latencyMs,
    endpoint: res.endpoint,
    serverUrl,
    models: resolved.models,
    resolved: {
      policyModel: resolved.policyModel,
      judgeModel: resolved.judgeModel,
    },
    data: res.data,
    error: null,
  };
}

async function ensureCatalogForAuto(serverUrl, apiKey, settings) {
  const fresh =
    cachedCatalog.serverUrl === serverUrl &&
    Date.now() - cachedCatalog.fetchedAt < 30_000 &&
    cachedCatalog.models.length > 0;
  if (fresh) {
    return CLVLayaCore.resolveModels(cachedCatalog.models, settings);
  }
  const res = await handleModels({ serverUrl, apiKey, policyModel: settings.policyModel, judgeModel: settings.judgeModel });
  return {
    models: res.models || [],
    policyModel: res.resolved?.policyModel || "multilingual",
    judgeModel: res.resolved?.judgeModel || "multilingual",
  };
}

async function handleDecideCard(msg) {
  const settings = await getSettings();
  const serverUrl = CLVLayaCore.normalizeServerUrl(msg.serverUrl || settings.serverUrl);
  const apiKey = msg.apiKey !== undefined ? msg.apiKey : settings.apiKey;
  const runJudge = Boolean(msg.runJudge && msg.judgePayload);

  let policyPayload = msg.policyPayload ? { ...msg.policyPayload } : null;
  let judgePayload = runJudge && msg.judgePayload ? { ...msg.judgePayload } : null;

  const needsAutoResolve =
    (policyPayload && (!policyPayload.model || policyPayload.model === "auto")) ||
    (judgePayload && (!judgePayload.model || judgePayload.model === "auto"));

  if (needsAutoResolve) {
    const resolved = await ensureCatalogForAuto(serverUrl, apiKey, settings);
    if (policyPayload && (!policyPayload.model || policyPayload.model === "auto")) {
      policyPayload.model = resolved.policyModel;
    }
    if (judgePayload && (!judgePayload.model || judgePayload.model === "auto")) {
      judgePayload.model = resolved.judgeModel;
    }
  }

  const t0 = performance.now();
  const headers = buildHeaders(apiKey, true);

  const policyPromise = policyPayload
    ? fetchJsonWithFallback(
        serverUrl,
        ["/v1/systemone", "/v1/decide"],
        {
          method: "POST",
          headers,
          body: JSON.stringify(policyPayload),
        }
      )
    : Promise.resolve(null);

  const judgePromise = judgePayload
    ? fetchJsonWithFallback(
        serverUrl,
        ["/v1/systemone/batch", "/v1/decide/batch"],
        {
          method: "POST",
          headers,
          body: JSON.stringify(judgePayload),
        }
      )
    : Promise.resolve(null);

  const [policyRes, judgeRes] = await Promise.all([policyPromise, judgePromise]);
  const totalLatencyMs = Math.round((performance.now() - t0) * 10) / 10;

  if (policyPayload && (!policyRes || !policyRes.ok)) {
    return {
      ok: false,
      latencyMs: totalLatencyMs,
      policy: null,
      judge: judgeRes && judgeRes.ok ? judgeRes.data : null,
      policyModelUsed: policyPayload.model,
      judgeModelUsed: judgePayload ? judgePayload.model : null,
      error: policyRes?.error || "Yêu cầu quyết định Laya thất bại",
      judgeError: judgeRes && !judgeRes.ok ? judgeRes.error : null,
    };
  }

  return {
    ok: true,
    latencyMs: totalLatencyMs,
    policy: policyRes ? policyRes.data : null,
    policyLatencyMs: policyRes ? policyRes.latencyMs : 0,
    policyInferenceMs: policyRes ? policyRes.inferenceMs : null,
    policyModelUsed: policyPayload ? policyPayload.model : null,
    judge: judgeRes && judgeRes.ok ? judgeRes.data : null,
    judgeLatencyMs: judgeRes ? judgeRes.latencyMs : 0,
    judgeInferenceMs: judgeRes ? judgeRes.inferenceMs : null,
    judgeModelUsed: judgePayload ? judgePayload.model : null,
    judgeError: judgeRes && !judgeRes.ok ? judgeRes.error : null,
    error: null,
  };
}

async function handleFeedback(msg) {
  const settings = await getSettings();
  const serverUrl = CLVLayaCore.normalizeServerUrl(msg.serverUrl || settings.serverUrl);
  const apiKey = msg.apiKey !== undefined ? msg.apiKey : settings.apiKey;
  if (!msg.payload || typeof msg.payload !== "object") {
    return { ok: false, latencyMs: 0, data: null, error: "Thiếu dữ liệu phản hồi" };
  }

  const res = await fetchJson(`${serverUrl}/v1/admin/feedback`, {
    method: "POST",
    headers: buildHeaders(apiKey, true),
    body: JSON.stringify(msg.payload),
  });

  return {
    ok: res.ok,
    status: res.status,
    latencyMs: res.latencyMs,
    data: res.data,
    error: res.error,
  };
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || typeof message.type !== "string") return false;

  const dispatch = async () => {
    switch (message.type) {
      case "LAYA_GET_SETTINGS": {
        const settings = await getSettings();
        return { ok: true, settings };
      }
      case "LAYA_SAVE_SETTINGS": {
        const settings = await saveSettings(message.settings);
        return { ok: true, settings };
      }
      case "LAYA_HEALTH":
        return handleHealth(message);
      case "LAYA_MODELS":
        return handleModels(message);
      case "LAYA_DECIDE_CARD":
        return handleDecideCard(message);
      case "LAYA_FEEDBACK":
        return handleFeedback(message);
      default:
        return { ok: false, error: `Loại thông điệp không hỗ trợ: ${message.type}` };
    }
  };

  dispatch()
    .then((reply) => sendResponse(reply))
    .catch((err) => sendResponse({ ok: false, error: err?.message || String(err) }));

  return true; // Keep message channel open for async response
});
