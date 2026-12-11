/* global chrome, CLVLayaCore */
"use strict";

(function initPopup() {
  const $ = (id) => document.getElementById(id);

  const els = {
    statusDot: $("statusDot"),
    statusText: $("statusText"),
    latencyBadge: $("latencyBadge"),
    serverUrl: $("serverUrl"),
    apiKey: $("apiKey"),
    testBtn: $("testBtn"),
    diagBox: $("diagBox"),
    diagLine: $("diagLine"),
    modelChips: $("modelChips"),
    policyModel: $("policyModel"),
    judgeModel: $("judgeModel"),
    personaId: $("personaId"),
    customGoalWrap: $("customGoalWrap"),
    customGoal: $("customGoal"),
    judgeBadges: $("judgeBadges"),
    openGameBtn: $("openGameBtn"),
    openPlaygroundBtn: $("openPlaygroundBtn"),
  };

  let currentSettings = { ...CLVLayaCore.DEFAULT_SETTINGS };
  let catalogModels = [];

  function sendMessage(msg) {
    return new Promise((resolve) => {
      chrome.runtime.sendMessage(msg, (response) => {
        if (chrome.runtime.lastError) {
          resolve({ ok: false, error: chrome.runtime.lastError.message });
          return;
        }
        resolve(response || { ok: false, error: "Không nhận được phản hồi" });
      });
    });
  }

  function setStatus(state, label, latencyMs) {
    els.statusDot.className = "dot " + (state === "ok" ? "ok" : state === "err" ? "err" : state === "busy" ? "busy" : "");
    els.statusText.textContent = label;
    els.latencyBadge.textContent = Number.isFinite(latencyMs) ? `${latencyMs} ms` : "";
  }

  function populatePersonaOptions() {
    els.personaId.innerHTML = "";
    for (const preset of Object.values(CLVLayaCore.PERSONA_PRESETS)) {
      const opt = document.createElement("option");
      opt.value = preset.id;
      opt.textContent = preset.label;
      els.personaId.appendChild(opt);
    }
  }

  function populateModelSelect(selectEl, role, selectedVal, resolvedName) {
    selectEl.innerHTML = "";
    const autoOpt = document.createElement("option");
    autoOpt.value = "auto";
    autoOpt.textContent = resolvedName ? `Auto → ${resolvedName}` : "Auto (ưu tiên LoRA)";
    selectEl.appendChild(autoOpt);

    const namesSeen = new Set(["auto"]);
    for (const m of catalogModels) {
      if (namesSeen.has(m.name)) continue;
      namesSeen.add(m.name);
      const opt = document.createElement("option");
      opt.value = m.name;
      const tag = m.kind === "lora" ? "LoRA" : m.status === "loaded" ? "loaded" : "lazy";
      opt.textContent = `${m.name} (${tag})`;
      selectEl.appendChild(opt);
    }

    if (selectedVal && !namesSeen.has(selectedVal)) {
      const customOpt = document.createElement("option");
      customOpt.value = selectedVal;
      customOpt.textContent = `${selectedVal} (đã lưu)`;
      selectEl.appendChild(customOpt);
    }
    selectEl.value = selectedVal || "auto";
  }

  function renderModelChips(models) {
    els.modelChips.innerHTML = "";
    if (!models || models.length === 0) return;
    for (const m of models) {
      const chip = document.createElement("span");
      chip.className = "chip" + (m.kind === "lora" ? " lora" : "") + (m.status === "loaded" ? " loaded" : "");
      const statusTxt = m.status === "loaded" ? "●" : "○";
      chip.textContent = `${statusTxt} ${m.name}`;
      if (m.device || m.rank) {
        chip.title = [m.kind, m.status, m.device, m.rank ? `rank=${m.rank}` : ""].filter(Boolean).join(" · ");
      }
      els.modelChips.appendChild(chip);
    }
  }

  function syncFormFromSettings() {
    els.serverUrl.value = currentSettings.serverUrl;
    els.apiKey.value = currentSettings.apiKey || "";
    els.personaId.value = currentSettings.personaId || "prudent_virtuous";
    els.customGoal.value = currentSettings.customGoal || "";
    els.customGoalWrap.hidden = els.personaId.value !== "custom";
    els.judgeBadges.checked = Boolean(currentSettings.judgeBadges);

    const resolved = CLVLayaCore.resolveModels(catalogModels, currentSettings);
    populateModelSelect(els.policyModel, "policy", currentSettings.policyModel, resolved.policyModel);
    populateModelSelect(els.judgeModel, "judge", currentSettings.judgeModel, resolved.judgeModel);
  }

  async function persistPartial(partial) {
    const res = await sendMessage({ type: "LAYA_SAVE_SETTINGS", settings: partial });
    if (res.ok && res.settings) {
      currentSettings = res.settings;
    }
  }

  async function testConnection() {
    const serverUrl = CLVLayaCore.normalizeServerUrl(els.serverUrl.value);
    const apiKey = els.apiKey.value.trim();
    els.serverUrl.value = serverUrl;

    await persistPartial({ serverUrl, apiKey });
    els.testBtn.disabled = true;
    setStatus("busy", "Đang kiểm tra…");
    els.diagBox.classList.remove("diag-err");
    els.diagLine.textContent = `Đang kết nối tới ${serverUrl}…`;

    const [healthRes, modelsRes] = await Promise.all([
      sendMessage({ type: "LAYA_HEALTH", serverUrl, apiKey }),
      sendMessage({
        type: "LAYA_MODELS",
        serverUrl,
        apiKey,
        policyModel: currentSettings.policyModel,
        judgeModel: currentSettings.judgeModel,
      }),
    ]);

    els.testBtn.disabled = false;

    if (!healthRes.ok) {
      setStatus("err", "Mất kết nối", healthRes.latencyMs);
      els.diagBox.classList.add("diag-err");
      els.diagLine.textContent = `Lỗi: ${healthRes.error || "Không thể truy cập /health"}`;
      renderModelChips([]);
      return;
    }

    const device = healthRes.data?.device || "cpu";
    const loadedCount = Array.isArray(healthRes.data?.loaded) ? healthRes.data.loaded.length : 0;
    setStatus("ok", "Sẵn sàng", healthRes.latencyMs);

    if (modelsRes.ok) {
      catalogModels = modelsRes.models || [];
      const loraCount = catalogModels.filter((m) => m.kind === "lora").length;
      els.diagLine.textContent = `OK (${healthRes.latencyMs} ms) · Thiết bị: ${device} · ${loadedCount} loaded · ${loraCount} LoRA`;
      renderModelChips(catalogModels);
    } else {
      catalogModels = [];
      els.diagLine.textContent = `Health OK (${healthRes.latencyMs} ms · ${device}), nhưng /v1/admin/models báo lỗi: ${modelsRes.error}`;
      renderModelChips([]);
    }

    syncFormFromSettings();
  }

  async function openOrFocusUrl(url, matchPrefix) {
    try {
      const tabs = await chrome.tabs.query({});
      const existing = matchPrefix ? tabs.find((t) => t.url && t.url.startsWith(matchPrefix)) : null;
      if (existing && existing.id !== undefined) {
        await chrome.tabs.update(existing.id, { active: true });
        if (existing.windowId !== undefined) {
          await chrome.windows.update(existing.windowId, { focused: true });
        }
        return;
      }
    } catch {
      // Fallback to creating a new tab
    }
    await chrome.tabs.create({ url });
  }

  els.testBtn.addEventListener("click", () => {
    void testConnection();
  });

  els.serverUrl.addEventListener("change", () => {
    const serverUrl = CLVLayaCore.normalizeServerUrl(els.serverUrl.value);
    els.serverUrl.value = serverUrl;
    void persistPartial({ serverUrl });
  });

  els.apiKey.addEventListener("change", () => {
    void persistPartial({ apiKey: els.apiKey.value.trim() });
  });

  els.policyModel.addEventListener("change", () => {
    void persistPartial({ policyModel: els.policyModel.value });
  });

  els.judgeModel.addEventListener("change", () => {
    void persistPartial({ judgeModel: els.judgeModel.value });
  });

  els.personaId.addEventListener("change", () => {
    const personaId = els.personaId.value;
    els.customGoalWrap.hidden = personaId !== "custom";
    void persistPartial({ personaId });
  });

  els.customGoal.addEventListener("change", () => {
    void persistPartial({ customGoal: els.customGoal.value.trim() });
  });

  els.judgeBadges.addEventListener("change", () => {
    void persistPartial({ judgeBadges: els.judgeBadges.checked });
  });

  els.openGameBtn.addEventListener("click", () => {
    void openOrFocusUrl("https://clv.qxbao.dev/", "https://clv.qxbao.dev/");
  });

  els.openPlaygroundBtn.addEventListener("click", () => {
    const serverUrl = CLVLayaCore.normalizeServerUrl(els.serverUrl.value || currentSettings.serverUrl);
    void openOrFocusUrl(`${serverUrl}/playground`, `${serverUrl}/playground`);
  });

  async function boot() {
    populatePersonaOptions();
    const res = await sendMessage({ type: "LAYA_GET_SETTINGS" });
    if (res.ok && res.settings) {
      currentSettings = res.settings;
    }
    syncFormFromSettings();
    await testConnection();
  }

  void boot();
})();
