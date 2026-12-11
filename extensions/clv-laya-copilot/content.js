/* global chrome, CLVLayaCore */
"use strict";

(function initCLVLayaCopilot() {
  if (window.__CLV_LAYA_COPILOT_LOADED__) return;
  window.__CLV_LAYA_COPILOT_LOADED__ = true;

  const Core = window.CLVLayaCore;
  if (!Core) return;

  const STORAGE_KEY = "layaCopilotSettings";
  const CACHE_MAX = 40;
  const OBSERVER_DEBOUNCE_MS = 120;
  const ADVANCE_COOLDOWN_MS = 1500;
  const CLOCK_ACTION_COOLDOWN_MS = 1600;
  const CLICK_FLASH_MS = 140;
  const ACTIVITY_LOG_MAX = 10;
  const HEALTH_INTERVAL_MS = 25_000;

  // ---------------------------------------------------------------------------
  // Runtime State
  // ---------------------------------------------------------------------------

  let settings = { ...Core.DEFAULT_SETTINGS };
  let health = { ok: false, latencyMs: null, device: "", error: "Đang kết nối…", checked: false };
  let catalog = {
    models: [],
    resolved: { policyModel: "multilingual", judgeModel: "multilingual" },
  };
  let currentSnapshot = Core.extractGameSnapshot(document);
  let activeDecision = null;
  let activeTab = "decision"; // "decision" | "settings" | "telemetry"
  let toastMessage = "";
  let toastTimer = null;

  const decisionCache = new Map();
  let inFlightKey = null;
  let lastClickedFingerprint = null;
  let autoPausedAbstainFp = null;
  let spectatorPaused = false;
  let autoTimerId = null;
  let autoCountdownTimerId = null;
  let clickFlashTimerId = null;
  let autoTargetInfo = null; // { fingerprint, choiceIndex, executeAt, delayMs, clicking }
  let scrolledTargetKey = null;
  let lastAdvanceAt = 0;
  let lastAdvanceKey = "";
  let lastNativeAutoDisableAt = 0;
  let lastClockResumeAt = 0;
  let observerTimer = null;
  let suppressObserverDepth = 0;

  const activityLog = []; // Newest first, capped at ACTIVITY_LOG_MAX

  const telemetry = {
    cardsDecided: 0,
    countedFingerprints: new Set(),
    totalInferenceMs: 0,
    inferenceCount: 0,
    abstentions: 0,
    overridesSaved: 0,
    deedCounts: Object.fromEntries(Object.keys(Core.DEED_META).map((k) => [k, 0])),
    sessionRecords: [], // Array of record objects for JSONL/CSV export
    recordByFingerprint: new Map(),
  };

  // ---------------------------------------------------------------------------
  // Chrome Messaging & Storage Helpers
  // ---------------------------------------------------------------------------

  function sendBg(msg) {
    return new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage(msg, (response) => {
          if (chrome.runtime.lastError) {
            resolve({ ok: false, error: chrome.runtime.lastError.message });
            return;
          }
          resolve(response || { ok: false, error: "Không nhận được phản hồi từ background" });
        });
      } catch (err) {
        resolve({ ok: false, error: err?.message || "Extension context invalidated" });
      }
    });
  }

  async function saveSettingsPartial(partial) {
    settings = { ...settings, ...(partial || {}) };
    const res = await sendBg({ type: "LAYA_SAVE_SETTINGS", settings: partial });
    if (res.ok && res.settings) {
      settings = res.settings;
    }
    syncControlInputs();
    renderHud();
  }

  function showToast(msg, durationMs = 2400) {
    toastMessage = msg;
    if (toastTimer) clearTimeout(toastTimer);
    renderToast();
    toastTimer = setTimeout(() => {
      toastMessage = "";
      renderToast();
    }, durationMs);
  }

  // ---------------------------------------------------------------------------
  // React-Safe Inline Badges, Pre-Click Targeting Ring & Countdown Bar
  // ---------------------------------------------------------------------------

  function withoutObserver(fn) {
    suppressObserverDepth++;
    try {
      return fn();
    } finally {
      suppressObserverDepth = Math.max(0, suppressObserverDepth - 1);
    }
  }

  function clearAllInlineBadges() {
    withoutObserver(() => {
      document.querySelectorAll('[data-laya-ui="1"].laya-inline-strip').forEach((el) => el.remove());
      document.querySelectorAll("[data-laya-rank], [data-laya-targeting], .laya-clicking").forEach((el) => {
        el.removeAttribute("data-laya-rank");
        el.removeAttribute("data-laya-abstained");
        el.removeAttribute("data-laya-targeting");
        el.classList.remove("laya-clicking");
      });
    });
  }

  function formatCountdownLabel(info) {
    if (!info) return "";
    if (info.clicking) return "⚡ Đang chọn…";
    const remSec = Math.max(0.1, (info.executeAt - Date.now()) / 1000);
    return `⚡ Laya chọn sau ${remSec.toFixed(1)}s…`;
  }

  function updateInlineCountdownLabelOnly() {
    if (!autoTargetInfo) return;
    withoutObserver(() => {
      const labelEl = document.querySelector('[data-laya-ui="1"] .laya-pill-targeting');
      if (labelEl) {
        labelEl.textContent = formatCountdownLabel(autoTargetInfo);
      }
    });
  }

  function syncInlineBadges(snapshot, decision) {
    withoutObserver(() => {
      if (!snapshot || snapshot.screenState !== "decision" || !snapshot.card) {
        clearAllInlineBadges();
        return;
      }

      const card = snapshot.card;
      const validButtons = new Set(card.choices.map((c) => c.element).filter(Boolean));

      // Clean stale attributes on any other buttons
      document.querySelectorAll("[data-laya-rank], [data-laya-targeting], .laya-clicking").forEach((el) => {
        if (!validButtons.has(el)) {
          el.removeAttribute("data-laya-rank");
          el.removeAttribute("data-laya-abstained");
          el.removeAttribute("data-laya-targeting");
          el.classList.remove("laya-clicking");
        }
      });

      const showBadges = Boolean(settings.inlineBadges);
      const hasTargeting = Boolean(autoTargetInfo && autoTargetInfo.fingerprint === card.fingerprint);

      if (!showBadges && !hasTargeting) {
        clearAllInlineBadges();
        return;
      }

      if (!decision || decision.fingerprint !== card.fingerprint || !decision.policyResult) {
        for (const ch of card.choices) {
          if (!ch.element) continue;
          ch.element.removeAttribute("data-laya-rank");
          ch.element.removeAttribute("data-laya-abstained");
          ch.element.removeAttribute("data-laya-targeting");
          ch.element.classList.remove("laya-clicking");
          ch.element.querySelectorAll('[data-laya-ui="1"].laya-inline-strip').forEach((s) => s.remove());
        }
        return;
      }

      const policy = decision.policyResult;
      const judgeMap = decision.judgeResult || {};

      for (const ch of card.choices) {
        const btn = ch.element;
        if (!btn || !btn.isConnected) continue;

        const isTop = policy.topChoiceIndex === ch.index && !ch.disabled;
        const isTargeted =
          hasTargeting && autoTargetInfo.choiceIndex === ch.index && !ch.disabled;
        const isClicking = isTargeted && Boolean(autoTargetInfo.clicking);
        const rankedEntry = policy.byChoiceIndex?.[ch.index];
        const judge = settings.judgeBadges ? judgeMap[ch.index] : null;

        if (showBadges || isTargeted) {
          if (isTop) {
            btn.setAttribute("data-laya-rank", "top");
            if (policy.abstained) btn.setAttribute("data-laya-abstained", "true");
            else btn.removeAttribute("data-laya-abstained");
          } else {
            btn.setAttribute("data-laya-rank", "alt");
            btn.removeAttribute("data-laya-abstained");
          }
        } else {
          btn.removeAttribute("data-laya-rank");
          btn.removeAttribute("data-laya-abstained");
        }

        if (isTargeted) {
          btn.setAttribute("data-laya-targeting", "true");
        } else {
          btn.removeAttribute("data-laya-targeting");
        }
        btn.classList.toggle("laya-clicking", isClicking);

        const host = btn.querySelector(".decision-option-body") || btn;
        let strip = host.querySelector(':scope > [data-laya-ui="1"].laya-inline-strip');
        if (!strip) {
          strip = document.createElement("span");
          strip.className = "laya-inline-strip";
          strip.setAttribute("data-laya-ui", "1");
          host.appendChild(strip);
        }

        const pills = [];
        if (showBadges) {
          if (ch.disabled) {
            pills.push({ cls: "laya-pill laya-pill-alt", text: "Đang khóa" });
          } else if (rankedEntry && rankedEntry.prob !== null) {
            const pct = Math.round(rankedEntry.prob * 100);
            if (isTop) {
              if (policy.abstained) {
                pills.push({ cls: "laya-pill laya-pill-abstain", text: `⚠ Laya ${pct}% · Nghi ngờ` });
              } else {
                pills.push({ cls: "laya-pill laya-pill-top", text: `★ Laya ${pct}%` });
              }
            } else {
              pills.push({ cls: "laya-pill laya-pill-alt", text: `Laya ${pct}%` });
            }
          }

          if (judge) {
            const parts = [judge.deedLabel, judge.riskLabel];
            if (judge.isDarkHeat) parts.push("Hiềm nghi!");
            const toneCls = judge.isDarkHeat
              ? "laya-pill-danger"
              : judge.deedTone === "virtue"
                ? "laya-pill-virtue"
                : judge.deedTone === "commerce"
                  ? "laya-pill-commerce"
                  : judge.deedTone === "dark" || judge.deedTone === "danger"
                    ? "laya-pill-dark"
                    : "laya-pill-neutral";
            pills.push({ cls: `laya-pill ${toneCls}`, text: parts.join(" · ") });
          }
        }

        if (isTargeted) {
          pills.push({
            cls: "laya-pill laya-pill-targeting",
            text: formatCountdownLabel(autoTargetInfo),
            isCountdown: true,
          });
        }

        // Preserve smooth CSS animation on .laya-countdown-fill by only rebuilding when
        // static pills or target-arm key change (NOT on 100ms countdown ticks).
        const targetSig = isTargeted
          ? `T:${autoTargetInfo.executeAt}:${autoTargetInfo.delayMs}:${isClicking ? 1 : 0}`
          : "T:0";
        const signature =
          pills
            .filter((p) => !p.isCountdown)
            .map((p) => `${p.cls}|${p.text}`)
            .join(";;") +
          "##" +
          targetSig;

        if (strip.dataset.sig !== signature) {
          strip.dataset.sig = signature;
          strip.textContent = "";
          for (const p of pills) {
            const span = document.createElement("span");
            span.className = p.cls;
            span.textContent = p.text;
            strip.appendChild(span);
          }
          if (isTargeted && !isClicking) {
            const track = document.createElement("span");
            track.className = "laya-countdown-track";
            const fill = document.createElement("span");
            fill.className = "laya-countdown-fill";
            const remaining = Math.max(80, autoTargetInfo.executeAt - Date.now());
            fill.style.setProperty("--laya-delay-ms", `${remaining}ms`);
            track.appendChild(fill);
            strip.appendChild(track);
          }
        } else if (isTargeted) {
          const cdEl = strip.querySelector(".laya-pill-targeting");
          if (cdEl) cdEl.textContent = formatCountdownLabel(autoTargetInfo);
        }
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Server Health, Models & Card Inference Pipeline
  // ---------------------------------------------------------------------------

  async function refreshHealthAndModels(silent = true) {
    const [hRes, mRes] = await Promise.all([
      sendBg({ type: "LAYA_HEALTH" }),
      sendBg({
        type: "LAYA_MODELS",
        policyModel: settings.policyModel,
        judgeModel: settings.judgeModel,
      }),
    ]);

    health = {
      ok: Boolean(hRes.ok),
      latencyMs: hRes.latencyMs ?? null,
      device: hRes.data?.device || "",
      error: hRes.ok ? "" : hRes.error || "Mất kết nối Laya",
      checked: true,
    };

    if (mRes.ok) {
      catalog = {
        models: mRes.models || [],
        resolved: mRes.resolved || { policyModel: "multilingual", judgeModel: "multilingual" },
      };
      populateModelSelects();
    }

    if (!silent) {
      showToast(health.ok ? `Đã làm mới mô hình (${health.latencyMs} ms)` : `Lỗi Laya: ${health.error}`);
    }
    renderHud();
  }

  function makeDecisionCacheKey(card) {
    const resolved = Core.resolveModels(catalog.models, settings);
    const goalKey = settings.personaId === "custom" ? `${settings.personaId}:${settings.customGoal}` : settings.personaId;
    return [
      card.fingerprint,
      goalKey,
      resolved.policyModel,
      resolved.judgeModel,
      settings.judgeBadges ? "J1" : "J0",
      settings.shuffleOptions ? "S1" : "S0",
    ].join("|");
  }

  function pushActivityEntry(card, life, policyResult, judgeResult, chosenChoiceIndex, inferenceMs, source) {
    const choice = card.choices.find((c) => c.index === chosenChoiceIndex);
    if (!choice) return;
    const judge = judgeResult?.[chosenChoiceIndex] || null;
    const prob = policyResult?.byChoiceIndex?.[chosenChoiceIndex]?.prob ?? policyResult?.answerConfidence ?? null;

    const entry = {
      id: `${card.fingerprint}:${Date.now()}`,
      fingerprint: card.fingerprint,
      year: card.kickerYear ?? life?.year ?? null,
      age: card.kickerAge ?? life?.age ?? null,
      realmYear: life?.realmYear ?? null,
      inAfterlife: Boolean(life?.inAfterlife),
      title: card.title || "Thẻ quyết định",
      chosenIndex: chosenChoiceIndex,
      chosenLabel: choice.label,
      confidence: prob,
      deedLabel: judge?.deedLabel || "",
      deedTone: judge?.deedTone || "neutral",
      riskLabel: judge?.riskLabel || choice.riskHint || "",
      isDarkHeat: Boolean(judge?.isDarkHeat),
      inferenceMs: Number.isFinite(Number(inferenceMs)) ? Number(inferenceMs) : null,
      source: source || "autopilot",
    };

    // Deduplicate if the same card fingerprint was just logged
    const dupIdx = activityLog.findIndex((e) => e.fingerprint === card.fingerprint);
    if (dupIdx >= 0) {
      activityLog.splice(dupIdx, 1);
    }
    activityLog.unshift(entry);
    if (activityLog.length > ACTIVITY_LOG_MAX) {
      activityLog.length = ACTIVITY_LOG_MAX;
    }
  }

  function upsertSessionRecord(card, policyReq, policyResult, judgeResult, chosenChoiceIndex, source) {
    const choice = card.choices.find((c) => c.index === chosenChoiceIndex);
    const chosenOptKey = policyReq?.choiceIndexToOptKey?.[chosenChoiceIndex] || null;
    const judge = judgeResult?.[chosenChoiceIndex] || null;
    const judgeState = choice ? Core.buildJudgeStateText(card, choice) : "";

    const record = {
      fingerprint: card.fingerprint,
      title: card.title,
      state: policyReq?.stateText || "",
      questions: policyReq?.questions || null,
      chosenChoiceIndex,
      chosenOptKey,
      chosenLabel: choice?.label || "",
      confidence: policyResult?.byChoiceIndex?.[chosenChoiceIndex]?.prob ?? policyResult?.answerConfidence ?? null,
      abstained: Boolean(policyResult?.abstained),
      deed: judge?.deed || "doi_thuong",
      riskBucket: judge?.riskBucket ?? 0,
      isDarkHeat: Boolean(judge?.isDarkHeat),
      judgeState,
      source: source || "policy",
      timestamp: new Date().toISOString(),
    };

    const existingIdx = telemetry.recordByFingerprint.get(card.fingerprint);
    if (existingIdx !== undefined) {
      telemetry.sessionRecords[existingIdx] = record;
    } else {
      telemetry.recordByFingerprint.set(card.fingerprint, telemetry.sessionRecords.length);
      telemetry.sessionRecords.push(record);
    }
    return record;
  }

  function recordTelemetryOnce(card, policyReq, policyResult, judgeResult, inferenceMs) {
    if (telemetry.countedFingerprints.has(card.fingerprint)) return;
    telemetry.countedFingerprints.add(card.fingerprint);
    telemetry.cardsDecided += 1;
    if (Number.isFinite(inferenceMs) && inferenceMs > 0) {
      telemetry.totalInferenceMs += inferenceMs;
      telemetry.inferenceCount += 1;
    }
    if (policyResult.abstained) {
      telemetry.abstentions += 1;
    }

    const topJudge = judgeResult?.[policyResult.topChoiceIndex];
    if (topJudge && Object.prototype.hasOwnProperty.call(telemetry.deedCounts, topJudge.deed)) {
      telemetry.deedCounts[topJudge.deed] += 1;
    }

    if (policyResult.topChoiceIndex !== null) {
      upsertSessionRecord(card, policyReq, policyResult, judgeResult, policyResult.topChoiceIndex, "policy");
    }
  }

  async function evaluateCurrentCard(snapshot, forceRefresh = false) {
    const card = snapshot?.card;
    if (!card || card.clickableCount === 0 || card.anyPressed) return;

    const cacheKey = makeDecisionCacheKey(card);
    if (!forceRefresh && decisionCache.has(cacheKey)) {
      const cached = decisionCache.get(cacheKey);
      if (cached.policyResult && !cached.policyResult.singleChoice) {
        const thresh = Number(settings.minConfidence) || 0;
        cached.policyResult.abstentionThreshold = thresh;
        cached.policyResult.abstained = thresh > 0 && cached.policyResult.answerConfidence < thresh;
      }
      activeDecision = { ...cached, card, life: snapshot.life };
      syncInlineBadges(snapshot, activeDecision);
      renderHud();
      maybeScheduleAutoPilot(snapshot, activeDecision);
      return;
    }

    if (inFlightKey === cacheKey) return;
    inFlightKey = cacheKey;

    const resolved = Core.resolveModels(catalog.models, settings);
    const policyReq = Core.buildPolicyRequest(snapshot, settings, resolved.policyModel);
    const judgeReq = settings.judgeBadges ? Core.buildJudgeRequest(snapshot, resolved.judgeModel) : null;

    if (!policyReq.playable) {
      inFlightKey = null;
      return;
    }

    activeDecision = {
      fingerprint: card.fingerprint,
      cacheKey,
      card,
      life: snapshot.life,
      policyReq,
      judgeReq,
      policyResult: null,
      judgeResult: null,
      latencyMs: null,
      policyModelUsed: resolved.policyModel,
      judgeModelUsed: resolved.judgeModel,
      error: null,
      pending: true,
    };
    renderHud();

    try {
      let policyResult = null;
      let judgeResult = null;
      let latencyMs = 0;
      let policyInferenceMs = null;
      let policyModelUsed = resolved.policyModel;
      let judgeModelUsed = resolved.judgeModel;
      let judgeError = null;

      if (policyReq.singleChoice && !judgeReq) {
        policyResult = Core.mapPolicyResponse(null, policyReq, card, settings.minConfidence, 0);
      } else {
        const res = await sendBg({
          type: "LAYA_DECIDE_CARD",
          policyPayload: policyReq.singleChoice ? null : policyReq.payload,
          judgePayload: judgeReq ? judgeReq.payload : null,
          runJudge: Boolean(judgeReq),
        });

        if (!res.ok) {
          health = { ...health, ok: false, error: res.error || "Lỗi suy luận Laya", checked: true };
          activeDecision = {
            ...activeDecision,
            pending: false,
            error: res.error || "Không thể gọi máy chủ Laya",
          };
          renderHud();
          return;
        }

        latencyMs = res.latencyMs ?? 0;
        policyInferenceMs = res.policyInferenceMs ?? res.policyLatencyMs ?? latencyMs;
        policyModelUsed = res.policyModelUsed || policyModelUsed;
        judgeModelUsed = res.judgeModelUsed || judgeModelUsed;
        judgeError = res.judgeError || null;

        health = { ...health, ok: true, latencyMs: res.policyLatencyMs || latencyMs, error: "", checked: true };

        policyResult = Core.mapPolicyResponse(
          res.policy,
          policyReq,
          card,
          settings.minConfidence,
          policyInferenceMs
        );
        if (res.judge && judgeReq) {
          judgeResult = Core.mapJudgeBatchResponse(res.judge, judgeReq.choiceIndices);
        }
      }

      const completed = {
        fingerprint: card.fingerprint,
        cacheKey,
        card,
        life: snapshot.life,
        policyReq,
        judgeReq,
        policyResult,
        judgeResult,
        latencyMs,
        policyInferenceMs,
        policyModelUsed,
        judgeModelUsed,
        judgeError,
        error: null,
        pending: false,
      };

      if (decisionCache.size >= CACHE_MAX) {
        const oldestKey = decisionCache.keys().next().value;
        decisionCache.delete(oldestKey);
      }
      decisionCache.set(cacheKey, completed);

      recordTelemetryOnce(card, policyReq, policyResult, judgeResult, policyInferenceMs ?? latencyMs);

      const freshSnap = Core.extractGameSnapshot(document);
      currentSnapshot = freshSnap;
      if (freshSnap.screenState === "decision" && freshSnap.card?.fingerprint === card.fingerprint) {
        activeDecision = { ...completed, card: freshSnap.card, life: freshSnap.life };
        syncInlineBadges(freshSnap, activeDecision);
        renderHud();
        maybeScheduleAutoPilot(freshSnap, activeDecision);
      }
    } finally {
      if (inFlightKey === cacheKey) inFlightKey = null;
    }
  }

  // ---------------------------------------------------------------------------
  // Live Spectate Engine: Pre-Click Scroll, Flash, Continuous Clock & Step
  // ---------------------------------------------------------------------------

  function cancelAutoTimer() {
    if (autoTimerId) {
      clearTimeout(autoTimerId);
      autoTimerId = null;
    }
    if (autoCountdownTimerId) {
      clearInterval(autoCountdownTimerId);
      autoCountdownTimerId = null;
    }
    if (clickFlashTimerId) {
      clearTimeout(clickFlashTimerId);
      clickFlashTimerId = null;
    }
    const hadTarget = Boolean(autoTargetInfo);
    autoTargetInfo = null;
    if (hadTarget && currentSnapshot?.screenState === "decision") {
      syncInlineBadges(currentSnapshot, activeDecision);
    }
  }

  function scrollTargetIntoView(btn, key) {
    if (!btn || !btn.isConnected || scrolledTargetKey === key) return;
    scrolledTargetKey = key;
    try {
      btn.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
    } catch {
      try {
        btn.scrollIntoView({ block: "nearest" });
      } catch {
        // Ignore in minimal environments
      }
    }
  }

  function executeSafeClick(choiceIndex, expectedFingerprint, source) {
    const snap = Core.extractGameSnapshot(document);
    if (snap.screenState !== "decision" || !snap.card) return false;
    if (expectedFingerprint && snap.card.fingerprint !== expectedFingerprint) return false;
    if (snap.card.anyPressed) return false;

    const target = snap.card.choices.find((c) => c.index === choiceIndex);
    if (!target || target.disabled || !target.element || !target.element.isConnected) {
      return false;
    }

    lastClickedFingerprint = snap.card.fingerprint;
    if (activeDecision && activeDecision.fingerprint === snap.card.fingerprint) {
      upsertSessionRecord(
        snap.card,
        activeDecision.policyReq,
        activeDecision.policyResult,
        activeDecision.judgeResult,
        choiceIndex,
        source
      );
      pushActivityEntry(
        snap.card,
        snap.life,
        activeDecision.policyResult,
        activeDecision.judgeResult,
        choiceIndex,
        activeDecision.policyInferenceMs ?? activeDecision.latencyMs,
        source
      );
    }
    target.element.click();
    return true;
  }

  function triggerFlashAndClick(choiceIndex, expectedFingerprint, source) {
    const snap = Core.extractGameSnapshot(document);
    if (snap.screenState !== "decision" || !snap.card) return false;
    if (expectedFingerprint && snap.card.fingerprint !== expectedFingerprint) return false;
    if (snap.card.anyPressed) return false;

    const target = snap.card.choices.find((c) => c.index === choiceIndex);
    if (!target || target.disabled || !target.element || !target.element.isConnected) {
      return false;
    }

    cancelAutoTimer();
    scrollTargetIntoView(target.element, `${snap.card.fingerprint}:${choiceIndex}`);

    // Brief 140ms tactile .laya-clicking flash so the spectator sees the exact button press
    autoTargetInfo = {
      fingerprint: snap.card.fingerprint,
      choiceIndex,
      executeAt: Date.now() + CLICK_FLASH_MS,
      delayMs: CLICK_FLASH_MS,
      clicking: true,
    };
    syncInlineBadges(snap, activeDecision);
    renderHud();

    const fp = snap.card.fingerprint;
    clickFlashTimerId = setTimeout(() => {
      clickFlashTimerId = null;
      const stillAllowed =
        source !== "autopilot" || (settings.mode === "autopilot" && !spectatorPaused);
      autoTargetInfo = null;
      withoutObserver(() => {
        if (target.element?.isConnected) {
          target.element.classList.remove("laya-clicking");
          target.element.removeAttribute("data-laya-targeting");
        }
      });
      if (!stillAllowed) {
        renderHud();
        return;
      }
      executeSafeClick(choiceIndex, fp, source);
      renderHud();
    }, CLICK_FLASH_MS);

    return true;
  }

  function reconcileGameClockAndNativeAuto(snapshot) {
    if (settings.mode !== "autopilot" || !snapshot?.life) return;
    const now = Date.now();

    // 1. Auto-disable game's built-in uniform-random Auto so Laya (not random) controls choices
    if (snapshot.life.nativeAutoActive && snapshot.life.nativeAutoButton) {
      if (now - lastNativeAutoDisableAt > CLOCK_ACTION_COOLDOWN_MS) {
        lastNativeAutoDisableAt = now;
        snapshot.life.nativeAutoButton.click();
        showToast("Đã tắt Tự động ngẫu nhiên gốc — Laya Auto-Pilot đang điều khiển!", 2800);
      }
      return;
    }

    // 2. Keep year timeline ticking continuously between cards when not spectator-paused
    if (
      !spectatorPaused &&
      settings.continuousClock !== false &&
      snapshot.screenState === "play_idle" &&
      snapshot.life.paused &&
      snapshot.life.pauseButton
    ) {
      if (now - lastClockResumeAt > CLOCK_ACTION_COOLDOWN_MS) {
        lastClockResumeAt = now;
        setTimeout(() => {
          if (settings.mode !== "autopilot" || spectatorPaused || settings.continuousClock === false) return;
          const fresh = Core.extractGameSnapshot(document);
          if (fresh.screenState === "play_idle" && fresh.life?.paused && fresh.life.pauseButton?.isConnected) {
            fresh.life.pauseButton.click();
          }
        }, 380);
      }
    }
  }

  function maybeScheduleAutoPilot(snapshot, decision) {
    if (settings.mode !== "autopilot" || spectatorPaused) {
      cancelAutoTimer();
      return;
    }
    if (!snapshot || snapshot.screenState !== "decision" || !snapshot.card) {
      cancelAutoTimer();
      return;
    }
    if (snapshot.life?.nativeAutoActive) {
      reconcileGameClockAndNativeAuto(snapshot);
      cancelAutoTimer();
      return;
    }
    if (!decision || decision.pending || decision.error || !decision.policyResult) {
      return;
    }

    const card = snapshot.card;
    if (decision.fingerprint !== card.fingerprint) return;
    if (card.anyPressed || lastClickedFingerprint === card.fingerprint) return;

    const policy = decision.policyResult;
    if (policy.topChoiceIndex === null) return;

    if (policy.abstained && settings.pauseOnAbstain) {
      cancelAutoTimer();
      if (autoPausedAbstainFp !== card.fingerprint) {
        autoPausedAbstainFp = card.fingerprint;
        const pct = Math.round(policy.answerConfidence * 100);
        showToast(`Tạm dừng Auto-Pilot: Laya chưa chắc (${pct}%)`, 3500);
      }
      renderHud();
      return;
    }

    if (
      autoTargetInfo &&
      autoTargetInfo.fingerprint === card.fingerprint &&
      autoTargetInfo.choiceIndex === policy.topChoiceIndex
    ) {
      return;
    }

    cancelAutoTimer();
    const delayMs = Math.max(300, Math.min(3000, Number(settings.delayMs) || 1200));
    const waitMs = Math.max(160, delayMs - CLICK_FLASH_MS);
    const targetChoiceIdx = policy.topChoiceIndex;
    const fp = card.fingerprint;

    const targetChoice = card.choices.find((c) => c.index === targetChoiceIdx);
    if (targetChoice?.element) {
      scrollTargetIntoView(targetChoice.element, `${fp}:${targetChoiceIdx}`);
    }

    autoTargetInfo = {
      fingerprint: fp,
      choiceIndex: targetChoiceIdx,
      executeAt: Date.now() + delayMs,
      delayMs,
      clicking: false,
    };

    // Immediately show targeting ring + countdown bar on the chosen button
    syncInlineBadges(snapshot, decision);

    autoTimerId = setTimeout(() => {
      autoTimerId = null;
      if (autoCountdownTimerId) {
        clearInterval(autoCountdownTimerId);
        autoCountdownTimerId = null;
      }
      if (settings.mode !== "autopilot" || spectatorPaused) {
        cancelAutoTimer();
        renderHud();
        return;
      }
      triggerFlashAndClick(targetChoiceIdx, fp, "autopilot");
    }, waitMs);

    autoCountdownTimerId = setInterval(() => {
      if (!autoTargetInfo) {
        clearInterval(autoCountdownTimerId);
        autoCountdownTimerId = null;
        return;
      }
      renderAutoCountdown();
      updateInlineCountdownLabelOnly();
    }, 100);

    renderHud();
  }

  function handleSpectatorStep() {
    if (currentSnapshot.screenState !== "decision" || !currentSnapshot.card) {
      if (currentSnapshot.life?.canSkipToDecision && currentSnapshot.life.skipButton) {
        currentSnapshot.life.skipButton.click();
        showToast("Đang tua tới thẻ quyết định tiếp theo…");
      } else if (currentSnapshot.advanceTarget?.element) {
        currentSnapshot.advanceTarget.element.click();
      } else {
        showToast("Chưa có thẻ quyết định nào để bước tiếp");
      }
      return;
    }
    if (!activeDecision || activeDecision.pending || !activeDecision.policyResult) {
      showToast("Đang chờ Laya phân tích thẻ…");
      return;
    }
    const topIdx = activeDecision.policyResult.topChoiceIndex;
    if (topIdx === null) {
      showToast("Không có lựa chọn khả dụng");
      return;
    }
    triggerFlashAndClick(topIdx, currentSnapshot.card.fingerprint, "step");
  }

  function maybeAutoAdvanceNonDecision(snapshot) {
    if (settings.mode !== "autopilot" || spectatorPaused || !settings.autoAdvance) return;
    if (!snapshot || !snapshot.advanceTarget || !snapshot.advanceTarget.element) return;
    if (snapshot.screenState !== "birth" && snapshot.screenState !== "death") return;

    const target = snapshot.advanceTarget;
    const now = Date.now();
    const key = `${snapshot.screenState}:${target.kind}:${target.label}`;
    if (now - lastAdvanceAt < ADVANCE_COOLDOWN_MS && key === lastAdvanceKey) return;

    lastAdvanceAt = now;
    lastAdvanceKey = key;
    const delay = Math.max(400, Math.min(1800, Number(settings.delayMs) || 1200));
    setTimeout(() => {
      if (settings.mode !== "autopilot" || spectatorPaused || !settings.autoAdvance) return;
      const fresh = Core.extractGameSnapshot(document);
      if (fresh.screenState !== snapshot.screenState || !fresh.advanceTarget?.element) return;
      if (!fresh.advanceTarget.element.isConnected) return;
      fresh.advanceTarget.element.click();
    }, delay);
  }

  // ---------------------------------------------------------------------------
  // "Dạy Laya" Override Feedback & Dataset Downloads
  // ---------------------------------------------------------------------------

  async function teachLayaChoice(choiceIndex) {
    if (!activeDecision || !activeDecision.card || !activeDecision.policyReq) {
      showToast("Không có thẻ quyết định đang mở để dạy Laya");
      return;
    }

    const card = activeDecision.card;
    const rec = upsertSessionRecord(
      card,
      activeDecision.policyReq,
      activeDecision.policyResult,
      activeDecision.judgeResult,
      choiceIndex,
      "user_override"
    );

    const payload = Core.buildFeedbackPayload(rec, settings.feedbackDataset);
    if (!payload) {
      telemetry.overridesSaved += 1;
      showToast("Đã lưu vào phiên cục bộ (thẻ 1 lựa chọn không gửi server)");
      renderHud();
      return;
    }

    const res = await sendBg({ type: "LAYA_FEEDBACK", payload });
    telemetry.overridesSaved += 1;
    if (res.ok) {
      showToast(`Đã dạy Laya (${res.latencyMs} ms) & lưu vào phiên!`);
    } else {
      showToast(`Đã lưu cục bộ (lỗi gửi server: ${res.error || "offline"})`, 3200);
    }
    renderHud();
  }

  function downloadTextFile(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      a.remove();
      URL.revokeObjectURL(url);
    }, 300);
  }

  function timestampSlug() {
    const d = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}`;
  }

  function handleExportJsonl() {
    const jsonl = Core.exportSessionJsonl(telemetry.sessionRecords);
    if (!jsonl) {
      showToast("Chưa có thẻ đa lựa chọn nào trong phiên để xuất JSONL");
      return;
    }
    const rows = jsonl.trim().split("\n").length;
    downloadTextFile(`clv-laya-policy-${timestampSlug()}.jsonl`, jsonl, "application/x-ndjson;charset=utf-8");
    showToast(`Đã xuất ${rows} dòng JSONL chuẩn laya_train_worker.py`);
  }

  function handleExportCsv() {
    if (telemetry.sessionRecords.length === 0) {
      showToast("Chưa có dữ liệu phiên nào để xuất CSV");
      return;
    }
    const csv = Core.exportSessionCsv(telemetry.sessionRecords);
    downloadTextFile(`clv-laya-session-${timestampSlug()}.csv`, csv, "text/csv;charset=utf-8");
    showToast(`Đã xuất ${telemetry.sessionRecords.length} dòng CSV (UTF-8 BOM)`);
  }

  // ---------------------------------------------------------------------------
  // Shadow-DOM Floating HUD (Sơn mài Lacquer & Vermilion-Gold Spectator Deck)
  // ---------------------------------------------------------------------------

  const HUD_CSS = `
    :host {
      all: initial;
      position: fixed;
      z-index: 2147483640;
      font-family: "Be Vietnam Pro", -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
      color: #ece3cf;
      -webkit-font-smoothing: antialiased;
    }
    *, *::before, *::after { box-sizing: border-box; }
    .hud-shell {
      width: 356px;
      max-width: calc(100vw - 20px);
      max-height: calc(100vh - 24px);
      display: flex;
      flex-direction: column;
      background: linear-gradient(168deg, rgba(31, 22, 16, 0.97) 0%, rgba(18, 13, 10, 0.98) 100%);
      border: 1px solid rgba(201, 162, 76, 0.52);
      border-radius: 14px;
      box-shadow: 0 18px 44px rgba(0, 0, 0, 0.62), 0 0 0 1px rgba(19, 14, 11, 0.9), inset 0 1px 0 rgba(240, 210, 132, 0.16);
      overflow: hidden;
      backdrop-filter: blur(10px);
    }
    .hud-shell.minimized {
      width: auto;
      border-radius: 999px;
      cursor: grab;
    }
    .hud-header {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 9px 11px;
      background: linear-gradient(90deg, rgba(174, 43, 31, 0.28) 0%, rgba(32, 23, 15, 0.92) 55%, rgba(201, 162, 76, 0.14) 100%);
      border-bottom: 1px solid #3a2c1f;
      cursor: grab;
      user-select: none;
      touch-action: none;
    }
    .hud-header:active { cursor: grabbing; }
    .hud-shell.minimized .hud-header { border-bottom: none; padding: 7px 12px; }
    .seal {
      width: 22px;
      height: 22px;
      border-radius: 6px;
      background: linear-gradient(135deg, #c74734 0%, #8f2016 100%);
      border: 1px solid #c9a24c;
      display: grid;
      place-items: center;
      font-family: "Alegreya", Georgia, serif;
      font-weight: 800;
      font-size: 13px;
      color: #f7e7ba;
      flex: none;
    }
    .title-col { flex: 1; min-width: 0; }
    .title-row {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .brand {
      font-family: "Alegreya", Georgia, serif;
      font-size: 14.5px;
      font-weight: 700;
      color: #f0d284;
      white-space: nowrap;
    }
    .dot {
      width: 7px;
      height: 7px;
      border-radius: 999px;
      background: #a99a82;
      flex: none;
    }
    .dot.ok { background: #6ca358; box-shadow: 0 0 8px rgba(108, 163, 88, 0.8); }
    .dot.err { background: #d95a46; box-shadow: 0 0 8px rgba(217, 90, 70, 0.85); }
    .sub-status {
      font-size: 10.5px;
      color: #a99a82;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .screen-pill {
      font-size: 10px;
      font-weight: 600;
      padding: 2px 7px;
      border-radius: 999px;
      background: rgba(201, 162, 76, 0.14);
      border: 1px solid rgba(201, 162, 76, 0.36);
      color: #e8c776;
      white-space: nowrap;
    }
    .icon-btn {
      appearance: none;
      background: rgba(19, 14, 11, 0.6);
      color: #ece3cf;
      border: 1px solid #3a2c1f;
      border-radius: 6px;
      width: 24px;
      height: 24px;
      display: grid;
      place-items: center;
      cursor: pointer;
      font-size: 13px;
      line-height: 1;
      flex: none;
    }
    .icon-btn:hover { border-color: #c9a24c; color: #f0d284; }

    .tabs {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      background: #140f0c;
      border-bottom: 1px solid #3a2c1f;
    }
    .tab-btn {
      appearance: none;
      background: transparent;
      border: none;
      border-bottom: 2px solid transparent;
      color: #a99a82;
      padding: 7px 6px;
      font: inherit;
      font-size: 11.5px;
      font-weight: 600;
      cursor: pointer;
      transition: color 120ms, border-color 120ms, background 120ms;
    }
    .tab-btn:hover { color: #ece3cf; }
    .tab-btn.active {
      color: #f0d284;
      border-bottom-color: #c9a24c;
      background: rgba(201, 162, 76, 0.08);
    }

    .body {
      padding: 10px 11px 11px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 8px;
      font-size: 12px;
      line-height: 1.4;
    }
    .hud-shell.minimized .tabs,
    .hud-shell.minimized .body,
    .hud-shell.minimized .toast { display: none !important; }

    .mode-switch {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 4px;
      padding: 3px;
      border-radius: 10px;
      background: #120d0a;
      border: 1px solid #3a2c1f;
    }
    .mode-btn {
      appearance: none;
      border: 1px solid transparent;
      border-radius: 7px;
      padding: 6px 8px;
      background: transparent;
      color: #a99a82;
      font: inherit;
      font-size: 11.5px;
      font-weight: 600;
      cursor: pointer;
      transition: all 140ms ease;
    }
    .mode-btn.active-advisor {
      background: rgba(201, 162, 76, 0.18);
      border-color: rgba(201, 162, 76, 0.65);
      color: #f4d98d;
    }
    .mode-btn.active-autopilot {
      background: linear-gradient(135deg, rgba(199, 71, 52, 0.92), rgba(152, 34, 24, 0.95));
      border-color: #e3705e;
      color: #fff6ec;
      box-shadow: 0 0 12px rgba(192, 65, 47, 0.45);
    }

    .spectator-bar {
      display: flex;
      align-items: center;
      gap: 5px;
    }
    .spec-btn {
      appearance: none;
      flex: 1;
      border: 1px solid #443425;
      background: #221912;
      color: #ece3cf;
      border-radius: 8px;
      padding: 5px 8px;
      font: inherit;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      transition: border-color 120ms, background 120ms;
    }
    .spec-btn:hover:not(:disabled) { border-color: #c9a24c; color: #f4d98d; }
    .spec-btn.paused {
      border-color: rgba(226, 169, 59, 0.72);
      background: rgba(226, 169, 59, 0.18);
      color: #f7d58b;
    }
    .spec-btn.step {
      border-color: rgba(201, 162, 76, 0.55);
      background: rgba(201, 162, 76, 0.14);
      color: #f0d284;
    }
    .clock-chip {
      appearance: none;
      border: 1px solid #3a2c1f;
      background: #140f0c;
      color: #cfc2ad;
      border-radius: 8px;
      padding: 5px 7px;
      font: inherit;
      font-size: 10.5px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
    }
    .clock-chip.paused {
      border-color: rgba(226, 169, 59, 0.55);
      color: #f6c768;
    }
    .clock-chip:hover { border-color: #c9a24c; }

    .banner {
      padding: 7px 9px;
      border-radius: 8px;
      font-size: 11.5px;
      line-height: 1.38;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .banner-warn {
      background: rgba(226, 169, 59, 0.14);
      border: 1px solid rgba(226, 169, 59, 0.55);
      color: #f7d58b;
    }
    .banner-err {
      background: rgba(192, 65, 47, 0.18);
      border: 1px solid rgba(217, 90, 70, 0.65);
      color: #ffc3ba;
    }
    .banner-auto {
      background: rgba(174, 43, 31, 0.22);
      border: 1px solid rgba(201, 162, 76, 0.65);
      color: #f4d98d;
    }

    .field {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .field-label {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 11px;
      color: #a99a82;
    }
    select, textarea, input[type="text"] {
      width: 100%;
      background: #120d0a;
      color: #ece3cf;
      border: 1px solid #3a2c1f;
      border-radius: 8px;
      padding: 6px 8px;
      font: inherit;
      font-size: 12px;
      outline: none;
    }
    select:focus, textarea:focus { border-color: #c9a24c; }
    textarea { resize: vertical; min-height: 48px; }
    input[type="range"] { width: 100%; accent-color: #c9a24c; cursor: pointer; margin: 2px 0; }

    .life-ribbon {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 5px;
      padding: 6px 8px;
      border-radius: 9px;
      background: rgba(18, 13, 10, 0.78);
      border: 1px solid #32261b;
      font-size: 11px;
      color: #cfc2ad;
    }
    .stat-tag {
      padding: 1px 6px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(169, 154, 130, 0.25);
      font-size: 10.5px;
      white-space: nowrap;
    }
    .stat-tag.heat {
      border-color: rgba(217, 90, 70, 0.6);
      color: #ffb8ad;
      background: rgba(192, 65, 47, 0.16);
    }

    .card-box {
      background: rgba(25, 18, 13, 0.92);
      border: 1px solid #3a2c1f;
      border-radius: 10px;
      padding: 9px;
      display: flex;
      flex-direction: column;
      gap: 7px;
    }
    .card-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 6px;
    }
    .card-title {
      font-family: "Alegreya", Georgia, serif;
      font-size: 14px;
      font-weight: 700;
      color: #f0d284;
      line-height: 1.25;
    }
    .meta-badge {
      font-size: 10px;
      color: #a99a82;
      white-space: nowrap;
      padding: 2px 6px;
      border-radius: 999px;
      background: #140f0c;
      border: 1px solid #3a2c1f;
    }

    .choice-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .choice-item {
      border: 1px solid #35281c;
      border-radius: 9px;
      padding: 7px 8px;
      background: rgba(17, 12, 9, 0.85);
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    .choice-item.top {
      border-color: rgba(201, 162, 76, 0.78);
      background: linear-gradient(180deg, rgba(201, 162, 76, 0.12), rgba(17, 12, 9, 0.92));
    }
    .choice-item.disabled { opacity: 0.52; }
    .choice-top {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 6px;
    }
    .choice-label {
      font-size: 11.8px;
      font-weight: 600;
      color: #ece3cf;
      line-height: 1.3;
      flex: 1;
    }
    .choice-pct {
      font-size: 11.5px;
      font-weight: 700;
      color: #f0d284;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }
    .bar-track {
      height: 4px;
      border-radius: 999px;
      background: #2b2017;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, #9d7728, #e8c776);
      transition: width 220ms ease;
    }
    .choice-item.top.abstained .bar-fill {
      background: linear-gradient(90deg, #b87b1e, #f6c768);
    }
    .choice-foot {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      flex-wrap: wrap;
    }
    .judge-tags {
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
    }
    .jtag {
      font-size: 10px;
      font-weight: 600;
      padding: 1px 6px;
      border-radius: 999px;
      border: 1px solid #3a2c1f;
      background: #201711;
      color: #cfc2ad;
    }
    .jtag.virtue { border-color: rgba(108, 163, 88, 0.6); color: #b9e6a8; background: rgba(40, 74, 32, 0.35); }
    .jtag.commerce { border-color: rgba(201, 162, 76, 0.6); color: #f0d284; background: rgba(94, 70, 22, 0.32); }
    .jtag.dark, .jtag.danger { border-color: rgba(217, 90, 70, 0.72); color: #ffc8bf; background: rgba(122, 29, 21, 0.42); }
    .jtag.gold { border-color: rgba(201, 162, 76, 0.65); color: #f4d98d; background: rgba(201, 162, 76, 0.14); }
    .choice-actions {
      display: flex;
      gap: 4px;
      margin-left: auto;
    }
    .mini-btn {
      appearance: none;
      border: 1px solid #443425;
      background: #241b13;
      color: #ece3cf;
      border-radius: 6px;
      padding: 3px 7px;
      font: inherit;
      font-size: 10.5px;
      font-weight: 600;
      cursor: pointer;
    }
    .mini-btn:hover:not(:disabled) { border-color: #c9a24c; color: #f0d284; }
    .mini-btn.gold {
      background: rgba(201, 162, 76, 0.22);
      border-color: rgba(201, 162, 76, 0.68);
      color: #f4d98d;
    }
    .mini-btn:disabled { opacity: 0.45; cursor: default; }

    /* Live Activity Log ("Nhật ký trực tiếp") */
    .log-box {
      background: rgba(18, 13, 10, 0.88);
      border: 1px solid #35281c;
      border-radius: 10px;
      padding: 8px 9px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .log-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 11px;
      font-weight: 700;
      color: #c9a24c;
      letter-spacing: 0.02em;
    }
    .log-list {
      max-height: 158px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 5px;
      padding-right: 2px;
    }
    .log-item {
      border-left: 2px solid rgba(201, 162, 76, 0.65);
      background: rgba(28, 20, 14, 0.72);
      border-radius: 0 7px 7px 0;
      padding: 5px 7px;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .log-item.danger { border-left-color: #d95a46; }
    .log-item.virtue { border-left-color: #6ca358; }
    .log-row1 {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 6px;
      font-size: 10.5px;
    }
    .log-when { color: #e8c776; font-weight: 600; white-space: nowrap; }
    .log-title {
      color: #ece3cf;
      font-weight: 600;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      flex: 1;
    }
    .log-ms { color: #a99a82; font-variant-numeric: tabular-nums; white-space: nowrap; font-size: 10px; }
    .log-choice {
      font-size: 11px;
      color: #d8cdb8;
      line-height: 1.3;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .log-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
      align-items: center;
    }

    .btn-row {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }
    .btn {
      appearance: none;
      flex: 1;
      border: 1px solid #443425;
      background: #261c14;
      color: #ece3cf;
      border-radius: 8px;
      padding: 6px 9px;
      font: inherit;
      font-size: 11.5px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
    }
    .btn:hover:not(:disabled) { border-color: #c9a24c; color: #f4d98d; }
    .btn-gold {
      background: linear-gradient(135deg, #d7b15b 0%, #b1842d 100%);
      color: #16100b;
      border-color: #e4c171;
    }
    .btn-gold:hover:not(:disabled) { color: #16100b; filter: brightness(1.06); }

    .toggle-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 11.5px;
      color: #e3d8c4;
      cursor: pointer;
    }
    .toggle-row input { accent-color: #c9a24c; cursor: pointer; }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 6px;
    }
    .kpi {
      background: rgba(18, 13, 10, 0.85);
      border: 1px solid #35281c;
      border-radius: 9px;
      padding: 7px 9px;
    }
    .kpi-val {
      font-family: "Alegreya", Georgia, serif;
      font-size: 18px;
      font-weight: 700;
      color: #f0d284;
      line-height: 1.1;
    }
    .kpi-lbl { font-size: 10.5px; color: #a99a82; margin-top: 2px; }

    .deed-grid {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .deed-row {
      display: grid;
      grid-template-columns: 92px 1fr 26px;
      align-items: center;
      gap: 6px;
      font-size: 11px;
    }
    .deed-bar {
      height: 6px;
      border-radius: 999px;
      background: #271d15;
      overflow: hidden;
    }
    .deed-fill {
      height: 100%;
      border-radius: 999px;
      background: #c9a24c;
    }
    .deed-fill.virtue { background: #6ca358; }
    .deed-fill.dark, .deed-fill.danger { background: #c0412f; }

    .muted { color: #a99a82; font-size: 11.5px; }
    .toast {
      padding: 6px 10px;
      background: rgba(201, 162, 76, 0.18);
      border-top: 1px solid rgba(201, 162, 76, 0.45);
      color: #f4d98d;
      font-size: 11px;
      font-weight: 600;
      text-align: center;
    }
    .toast[hidden] { display: none; }
  `;

  let hostEl = null;
  let shadow = null;
  let ui = {};

  function mountHud() {
    if (hostEl && hostEl.isConnected) return;
    hostEl = document.createElement("div");
    hostEl.id = "laya-copilot-root";
    hostEl.setAttribute("data-laya-ui", "1");
    hostEl.style.right = "14px";
    hostEl.style.bottom = "14px";

    shadow = hostEl.attachShadow({ mode: "open" });

    const style = document.createElement("style");
    style.textContent = HUD_CSS;
    shadow.appendChild(style);

    const shell = document.createElement("div");
    shell.className = "hud-shell";
    shell.innerHTML = `
      <div class="hud-header" id="hudHeader" title="Kéo để di chuyển · Alt+L bật/tắt Auto-Pilot">
        <div class="seal">L</div>
        <div class="title-col">
          <div class="title-row">
            <span class="brand">Laya Copilot</span>
            <span class="dot" id="connDot"></span>
          </div>
          <div class="sub-status" id="subStatus">Đang kết nối Laya…</div>
        </div>
        <span class="screen-pill" id="screenPill">Chờ</span>
        <button type="button" class="icon-btn" id="minBtn" title="Thu gọn / Mở rộng">−</button>
      </div>

      <div class="tabs" id="tabBar">
        <button type="button" class="tab-btn active" data-tab="decision">Quyết định</button>
        <button type="button" class="tab-btn" data-tab="settings">Cài đặt</button>
        <button type="button" class="tab-btn" data-tab="telemetry">Thống kê</button>
      </div>

      <div class="body" id="panelDecision">
        <div class="mode-switch">
          <button type="button" class="mode-btn" id="modeAdvisor">Advisor (Gợi ý)</button>
          <button type="button" class="mode-btn" id="modeAuto">Auto-Pilot (Tự chơi)</button>
        </div>

        <div class="spectator-bar">
          <button type="button" class="spec-btn" id="spectatorPauseBtn" title="Tạm dừng hoặc tiếp tục Auto-Pilot">⏸ Tạm dừng</button>
          <button type="button" class="spec-btn step" id="spectatorStepBtn" title="Thực hiện 1 quyết định Laya ngay lập tức">⏭ Bước tiếp</button>
          <button type="button" class="clock-chip" id="clockChipBtn" title="Bật / tắt đồng hồ năm của game (Space)" hidden>▶ 1×</button>
        </div>

        <div class="banner banner-warn" id="nativeAutoBanner" hidden>
          <span>Chế độ <b>Tự động ngẫu nhiên</b> gốc đang bật.</span>
          <button type="button" class="mini-btn" id="stopNativeAutoBtn">Tắt ngay</button>
        </div>

        <div class="field">
          <div class="field-label">
            <span>Nhân cách (Mục tiêu CLV-Policy)</span>
            <span id="hotkeyHint">Alt+L</span>
          </div>
          <select id="personaSelect"></select>
        </div>
        <div class="field" id="customGoalField" hidden>
          <textarea id="customGoalInput" placeholder="Nhập mục tiêu tiếng Việt cho nhân vật…"></textarea>
        </div>

        <div class="life-ribbon" id="lifeRibbon" hidden></div>
        <div class="banner banner-auto" id="autoCountdownBanner" hidden>
          <span id="autoCountdownText"></span>
          <button type="button" class="mini-btn" id="cancelAutoBtn">Hủy</button>
        </div>
        <div id="decisionMount"></div>

        <div class="log-box" id="activityLogBox">
          <div class="log-head">
            <span>Nhật ký trực tiếp</span>
            <span class="meta-badge" id="activityLogCount">0/${ACTIVITY_LOG_MAX}</span>
          </div>
          <div class="log-list" id="activityLogList"></div>
        </div>
      </div>

      <div class="body" id="panelSettings" hidden>
        <div class="field">
          <div class="field-label">
            <span>Policy Model</span>
            <button type="button" class="mini-btn" id="refreshModelsBtn">↻ Làm mới</button>
          </div>
          <select id="policyModelSelect"></select>
        </div>
        <div class="field">
          <div class="field-label"><span>Judge Model (Deed · Risk · Hiềm nghi)</span></div>
          <select id="judgeModelSelect"></select>
        </div>
        <div class="field">
          <div class="field-label">
            <span>Độ trễ xem trực tiếp (Auto-Pilot)</span>
            <span id="delayReadout">1200 ms</span>
          </div>
          <input type="range" id="delaySlider" min="300" max="3000" step="100" />
        </div>
        <div class="field">
          <div class="field-label">
            <span>Ngưỡng tin cậy (min_confidence)</span>
            <span id="confReadout">55%</span>
          </div>
          <input type="range" id="confSlider" min="0" max="0.90" step="0.05" />
        </div>
        <label class="toggle-row">
          <span>Tạm dừng Auto-Pilot khi không chắc</span>
          <input type="checkbox" id="pauseAbstainToggle" />
        </label>
        <label class="toggle-row">
          <span>Tự chạy tiếp đồng hồ năm khi Auto-Pilot</span>
          <input type="checkbox" id="continuousClockToggle" />
        </label>
        <label class="toggle-row">
          <span>Tự qua màn phụ (Đầu thai / Kết thúc Kiếp)</span>
          <input type="checkbox" id="autoAdvanceToggle" />
        </label>
        <label class="toggle-row">
          <span>Bật nhãn CLV-Judge (Hành vi · Rủi ro)</span>
          <input type="checkbox" id="judgeBadgesToggle" />
        </label>
        <label class="toggle-row">
          <span>Hiện nhãn trực tiếp trên nút chọn</span>
          <input type="checkbox" id="inlineBadgesToggle" />
        </label>
        <label class="toggle-row">
          <span>Xáo vị trí lựa chọn chống lệch (Shuffle)</span>
          <input type="checkbox" id="shuffleToggle" />
        </label>
        <div class="muted" id="serverFoot"></div>
      </div>

      <div class="body" id="panelTelemetry" hidden>
        <div class="kpi-grid" id="kpiGrid"></div>
        <div class="card-box">
          <div class="field-label"><span>Phân bố Hành vi (CLV-Judge)</span></div>
          <div class="deed-grid" id="deedGrid"></div>
        </div>
        <div class="btn-row">
          <button type="button" class="btn btn-gold" id="exportJsonlBtn">Export JSONL</button>
          <button type="button" class="btn" id="exportCsvBtn">Export CSV (BOM)</button>
        </div>
        <div class="btn-row">
          <button type="button" class="btn" id="clearSessionBtn">Xóa dữ liệu phiên</button>
        </div>
      </div>

      <div class="toast" id="toastBar" hidden></div>
    `;
    shadow.appendChild(shell);

    const $ = (id) => shadow.getElementById(id);
    ui = {
      shell,
      hudHeader: $("hudHeader"),
      connDot: $("connDot"),
      subStatus: $("subStatus"),
      screenPill: $("screenPill"),
      minBtn: $("minBtn"),
      tabBar: $("tabBar"),
      panelDecision: $("panelDecision"),
      panelSettings: $("panelSettings"),
      panelTelemetry: $("panelTelemetry"),
      modeAdvisor: $("modeAdvisor"),
      modeAuto: $("modeAuto"),
      spectatorPauseBtn: $("spectatorPauseBtn"),
      spectatorStepBtn: $("spectatorStepBtn"),
      clockChipBtn: $("clockChipBtn"),
      nativeAutoBanner: $("nativeAutoBanner"),
      stopNativeAutoBtn: $("stopNativeAutoBtn"),
      personaSelect: $("personaSelect"),
      customGoalField: $("customGoalField"),
      customGoalInput: $("customGoalInput"),
      lifeRibbon: $("lifeRibbon"),
      autoCountdownBanner: $("autoCountdownBanner"),
      autoCountdownText: $("autoCountdownText"),
      cancelAutoBtn: $("cancelAutoBtn"),
      decisionMount: $("decisionMount"),
      activityLogBox: $("activityLogBox"),
      activityLogCount: $("activityLogCount"),
      activityLogList: $("activityLogList"),
      policyModelSelect: $("policyModelSelect"),
      judgeModelSelect: $("judgeModelSelect"),
      refreshModelsBtn: $("refreshModelsBtn"),
      delaySlider: $("delaySlider"),
      delayReadout: $("delayReadout"),
      confSlider: $("confSlider"),
      confReadout: $("confReadout"),
      pauseAbstainToggle: $("pauseAbstainToggle"),
      continuousClockToggle: $("continuousClockToggle"),
      autoAdvanceToggle: $("autoAdvanceToggle"),
      judgeBadgesToggle: $("judgeBadgesToggle"),
      inlineBadgesToggle: $("inlineBadgesToggle"),
      shuffleToggle: $("shuffleToggle"),
      serverFoot: $("serverFoot"),
      kpiGrid: $("kpiGrid"),
      deedGrid: $("deedGrid"),
      exportJsonlBtn: $("exportJsonlBtn"),
      exportCsvBtn: $("exportCsvBtn"),
      clearSessionBtn: $("clearSessionBtn"),
      toastBar: $("toastBar"),
    };

    for (const p of Object.values(Core.PERSONA_PRESETS)) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.label;
      ui.personaSelect.appendChild(opt);
    }

    wireHudEvents();
    wireDragEvents();

    withoutObserver(() => {
      document.documentElement.appendChild(hostEl);
    });
  }

  function applyHudPosition() {
    if (!hostEl) return;
    if (settings.hudPos && Number.isFinite(settings.hudPos.left) && Number.isFinite(settings.hudPos.top)) {
      const maxL = Math.max(8, window.innerWidth - 120);
      const maxT = Math.max(8, window.innerHeight - 48);
      const left = Math.min(maxL, Math.max(8, settings.hudPos.left));
      const top = Math.min(maxT, Math.max(8, settings.hudPos.top));
      hostEl.style.left = `${left}px`;
      hostEl.style.top = `${top}px`;
      hostEl.style.right = "auto";
      hostEl.style.bottom = "auto";
    } else {
      hostEl.style.left = "auto";
      hostEl.style.top = "auto";
      hostEl.style.right = "14px";
      hostEl.style.bottom = "14px";
    }
  }

  function wireDragEvents() {
    let dragging = false;
    let moved = false;
    let startX = 0;
    let startY = 0;
    let originLeft = 0;
    let originTop = 0;

    ui.hudHeader.addEventListener("pointerdown", (e) => {
      if (e.target.closest("button")) return;
      dragging = true;
      moved = false;
      const rect = hostEl.getBoundingClientRect();
      startX = e.clientX;
      startY = e.clientY;
      originLeft = rect.left;
      originTop = rect.top;
      ui.hudHeader.setPointerCapture(e.pointerId);
    });

    ui.hudHeader.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) moved = true;
      if (!moved) return;
      const rect = hostEl.getBoundingClientRect();
      const maxLeft = Math.max(8, window.innerWidth - Math.min(rect.width, 356) - 8);
      const maxTop = Math.max(8, window.innerHeight - 48);
      const left = Math.min(maxLeft, Math.max(8, originLeft + dx));
      const top = Math.min(maxTop, Math.max(8, originTop + dy));
      hostEl.style.left = `${left}px`;
      hostEl.style.top = `${top}px`;
      hostEl.style.right = "auto";
      hostEl.style.bottom = "auto";
    });

    const endDrag = () => {
      if (!dragging) return;
      dragging = false;
      if (moved) {
        const rect = hostEl.getBoundingClientRect();
        void saveSettingsPartial({ hudPos: { left: Math.round(rect.left), top: Math.round(rect.top) } });
      }
    };
    ui.hudHeader.addEventListener("pointerup", endDrag);
    ui.hudHeader.addEventListener("pointercancel", endDrag);
  }

  function wireHudEvents() {
    ui.minBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      void saveSettingsPartial({ hudMinimized: !settings.hudMinimized });
    });

    ui.tabBar.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-tab]");
      if (!btn) return;
      activeTab = btn.dataset.tab;
      renderHud();
    });

    ui.modeAdvisor.addEventListener("click", () => {
      spectatorPaused = false;
      cancelAutoTimer();
      void saveSettingsPartial({ mode: "advisor" });
      showToast("Chế độ Advisor (Gợi ý)");
    });

    ui.modeAuto.addEventListener("click", () => {
      spectatorPaused = false;
      autoPausedAbstainFp = null;
      void saveSettingsPartial({ mode: "autopilot" }).then(() => {
        showToast("Đã bật Auto-Pilot — Xem trực tiếp (Alt+L để dừng)");
        reconcileGameClockAndNativeAuto(currentSnapshot);
        if (currentSnapshot.screenState === "decision") {
          maybeScheduleAutoPilot(currentSnapshot, activeDecision);
        } else {
          maybeAutoAdvanceNonDecision(currentSnapshot);
        }
      });
    });

    ui.spectatorPauseBtn.addEventListener("click", () => {
      if (settings.mode !== "autopilot") {
        spectatorPaused = false;
        autoPausedAbstainFp = null;
        void saveSettingsPartial({ mode: "autopilot" }).then(() => {
          reconcileGameClockAndNativeAuto(currentSnapshot);
          if (currentSnapshot.screenState === "decision") {
            maybeScheduleAutoPilot(currentSnapshot, activeDecision);
          }
        });
        showToast("Đã bắt đầu Auto-Pilot trực tiếp");
        return;
      }
      spectatorPaused = !spectatorPaused;
      if (spectatorPaused) {
        cancelAutoTimer();
        showToast("Đã tạm dừng Auto-Pilot — bấm Bước tiếp hoặc Tiếp tục");
      } else {
        autoPausedAbstainFp = null;
        showToast("Tiếp tục Auto-Pilot trực tiếp");
        reconcileGameClockAndNativeAuto(currentSnapshot);
        if (currentSnapshot.screenState === "decision") {
          maybeScheduleAutoPilot(currentSnapshot, activeDecision);
        } else {
          maybeAutoAdvanceNonDecision(currentSnapshot);
        }
      }
      renderHud();
    });

    ui.spectatorStepBtn.addEventListener("click", handleSpectatorStep);

    ui.clockChipBtn.addEventListener("click", () => {
      if (currentSnapshot.life?.pauseButton?.isConnected) {
        currentSnapshot.life.pauseButton.click();
      }
    });

    ui.stopNativeAutoBtn.addEventListener("click", () => {
      if (currentSnapshot.life?.nativeAutoButton?.isConnected) {
        currentSnapshot.life.nativeAutoButton.click();
        showToast("Đã tắt chế độ Tự động ngẫu nhiên gốc");
      }
    });

    ui.personaSelect.addEventListener("change", () => {
      const personaId = ui.personaSelect.value;
      void saveSettingsPartial({ personaId }).then(() => {
        if (currentSnapshot.screenState === "decision") {
          void evaluateCurrentCard(currentSnapshot, true);
        }
      });
    });

    ui.customGoalInput.addEventListener("change", () => {
      const customGoal = ui.customGoalInput.value.trim();
      void saveSettingsPartial({ customGoal }).then(() => {
        if (currentSnapshot.screenState === "decision") {
          void evaluateCurrentCard(currentSnapshot, true);
        }
      });
    });

    ui.cancelAutoBtn.addEventListener("click", () => {
      spectatorPaused = true;
      cancelAutoTimer();
      renderHud();
      showToast("Đã hủy đếm ngược (tạm dừng Auto-Pilot)");
    });

    ui.policyModelSelect.addEventListener("change", () => {
      void saveSettingsPartial({ policyModel: ui.policyModelSelect.value }).then(() => {
        if (currentSnapshot.screenState === "decision") {
          void evaluateCurrentCard(currentSnapshot, true);
        }
      });
    });

    ui.judgeModelSelect.addEventListener("change", () => {
      void saveSettingsPartial({ judgeModel: ui.judgeModelSelect.value }).then(() => {
        if (currentSnapshot.screenState === "decision") {
          void evaluateCurrentCard(currentSnapshot, true);
        }
      });
    });

    ui.refreshModelsBtn.addEventListener("click", () => {
      void refreshHealthAndModels(false);
    });

    ui.delaySlider.addEventListener("input", () => {
      ui.delayReadout.textContent = `${ui.delaySlider.value} ms`;
    });
    ui.delaySlider.addEventListener("change", () => {
      void saveSettingsPartial({ delayMs: Number(ui.delaySlider.value) });
    });

    ui.confSlider.addEventListener("input", () => {
      ui.confReadout.textContent = `${Math.round(Number(ui.confSlider.value) * 100)}%`;
    });
    ui.confSlider.addEventListener("change", () => {
      const minConfidence = Number(ui.confSlider.value);
      void saveSettingsPartial({ minConfidence }).then(() => {
        if (currentSnapshot.screenState === "decision") {
          void evaluateCurrentCard(currentSnapshot, false);
        }
      });
    });

    ui.pauseAbstainToggle.addEventListener("change", () => {
      void saveSettingsPartial({ pauseOnAbstain: ui.pauseAbstainToggle.checked });
    });

    ui.continuousClockToggle.addEventListener("change", () => {
      void saveSettingsPartial({ continuousClock: ui.continuousClockToggle.checked });
    });

    ui.autoAdvanceToggle.addEventListener("change", () => {
      void saveSettingsPartial({ autoAdvance: ui.autoAdvanceToggle.checked });
    });

    ui.judgeBadgesToggle.addEventListener("change", () => {
      void saveSettingsPartial({ judgeBadges: ui.judgeBadgesToggle.checked }).then(() => {
        if (currentSnapshot.screenState === "decision") {
          void evaluateCurrentCard(currentSnapshot, false);
        }
      });
    });

    ui.inlineBadgesToggle.addEventListener("change", () => {
      void saveSettingsPartial({ inlineBadges: ui.inlineBadgesToggle.checked }).then(() => {
        syncInlineBadges(currentSnapshot, activeDecision);
      });
    });

    ui.shuffleToggle.addEventListener("change", () => {
      void saveSettingsPartial({ shuffleOptions: ui.shuffleToggle.checked }).then(() => {
        if (currentSnapshot.screenState === "decision") {
          void evaluateCurrentCard(currentSnapshot, true);
        }
      });
    });

    ui.exportJsonlBtn.addEventListener("click", handleExportJsonl);
    ui.exportCsvBtn.addEventListener("click", handleExportCsv);
    ui.clearSessionBtn.addEventListener("click", () => {
      telemetry.cardsDecided = 0;
      telemetry.countedFingerprints.clear();
      telemetry.totalInferenceMs = 0;
      telemetry.inferenceCount = 0;
      telemetry.abstentions = 0;
      telemetry.overridesSaved = 0;
      for (const k of Object.keys(telemetry.deedCounts)) telemetry.deedCounts[k] = 0;
      telemetry.sessionRecords = [];
      telemetry.recordByFingerprint.clear();
      activityLog.length = 0;
      showToast("Đã xóa thống kê & nhật ký phiên hiện tại");
      renderHud();
    });
  }

  function populateModelSelects() {
    if (!ui.policyModelSelect) return;
    const resolved = Core.resolveModels(catalog.models, settings);
    const fill = (selectEl, selectedVal, autoResolved) => {
      selectEl.textContent = "";
      const autoOpt = document.createElement("option");
      autoOpt.value = "auto";
      autoOpt.textContent = `Auto → ${autoResolved}`;
      selectEl.appendChild(autoOpt);

      const seen = new Set(["auto"]);
      for (const m of catalog.models) {
        if (seen.has(m.name)) continue;
        seen.add(m.name);
        const opt = document.createElement("option");
        opt.value = m.name;
        const badge = m.kind === "lora" ? "LoRA" : m.status === "loaded" ? "loaded" : "lazy";
        opt.textContent = `${m.name} (${badge})`;
        selectEl.appendChild(opt);
      }
      if (selectedVal && !seen.has(selectedVal)) {
        const opt = document.createElement("option");
        opt.value = selectedVal;
        opt.textContent = selectedVal;
        selectEl.appendChild(opt);
      }
      selectEl.value = selectedVal || "auto";
    };
    fill(ui.policyModelSelect, settings.policyModel, resolved.policyModel);
    fill(ui.judgeModelSelect, settings.judgeModel, resolved.judgeModel);
  }

  function syncControlInputs() {
    if (!ui.shell) return;
    ui.shell.classList.toggle("minimized", Boolean(settings.hudMinimized));
    ui.minBtn.textContent = settings.hudMinimized ? "+" : "−";
    applyHudPosition();

    if (shadow.activeElement !== ui.personaSelect) {
      ui.personaSelect.value = settings.personaId || "prudent_virtuous";
    }
    ui.customGoalField.hidden = (settings.personaId || "prudent_virtuous") !== "custom";
    if (shadow.activeElement !== ui.customGoalInput) {
      ui.customGoalInput.value = settings.customGoal || "";
    }

    if (shadow.activeElement !== ui.delaySlider) {
      ui.delaySlider.value = String(settings.delayMs ?? 1200);
      ui.delayReadout.textContent = `${settings.delayMs ?? 1200} ms`;
    }
    if (shadow.activeElement !== ui.confSlider) {
      ui.confSlider.value = String(settings.minConfidence ?? 0.55);
      ui.confReadout.textContent = `${Math.round((settings.minConfidence ?? 0.55) * 100)}%`;
    }
    ui.pauseAbstainToggle.checked = Boolean(settings.pauseOnAbstain);
    ui.continuousClockToggle.checked = settings.continuousClock !== false;
    ui.autoAdvanceToggle.checked = Boolean(settings.autoAdvance);
    ui.judgeBadgesToggle.checked = Boolean(settings.judgeBadges);
    ui.inlineBadgesToggle.checked = Boolean(settings.inlineBadges);
    ui.shuffleToggle.checked = settings.shuffleOptions !== false;
    populateModelSelects();
    ui.serverFoot.textContent = `Máy chủ: ${settings.serverUrl} (đổi URL tại biểu tượng tiện ích)`;
  }

  function renderToast() {
    if (!ui.toastBar) return;
    ui.toastBar.hidden = !toastMessage;
    ui.toastBar.textContent = toastMessage;
  }

  function renderAutoCountdown() {
    if (!ui.autoCountdownBanner) return;
    if (!autoTargetInfo) {
      ui.autoCountdownBanner.hidden = true;
      return;
    }
    ui.autoCountdownBanner.hidden = false;
    if (autoTargetInfo.clicking) {
      ui.autoCountdownText.textContent = `⚡ Đang bấm lựa chọn #${autoTargetInfo.choiceIndex + 1}…`;
    } else {
      const remMs = Math.max(0, autoTargetInfo.executeAt - Date.now());
      ui.autoCountdownText.textContent = `⚡ Laya chọn #${autoTargetInfo.choiceIndex + 1} sau ${(remMs / 1000).toFixed(1)}s…`;
    }
  }

  function renderSpectatorBar() {
    if (settings.mode === "autopilot") {
      if (spectatorPaused) {
        ui.spectatorPauseBtn.textContent = "▶ Tiếp tục";
        ui.spectatorPauseBtn.className = "spec-btn paused";
      } else {
        ui.spectatorPauseBtn.textContent = "⏸ Tạm dừng";
        ui.spectatorPauseBtn.className = "spec-btn";
      }
    } else {
      ui.spectatorPauseBtn.textContent = "▶ Tự chạy";
      ui.spectatorPauseBtn.className = "spec-btn";
    }

    const canStep =
      (currentSnapshot.screenState === "decision" && Boolean(activeDecision?.policyResult && !activeDecision.pending)) ||
      Boolean(currentSnapshot.life?.canSkipToDecision) ||
      Boolean(currentSnapshot.advanceTarget);
    ui.spectatorStepBtn.disabled = !canStep;

    const life = currentSnapshot.life;
    if (life && life.pauseButton) {
      ui.clockChipBtn.hidden = false;
      const spd = life.currentSpeed || "1×";
      ui.clockChipBtn.className = "clock-chip" + (life.paused ? " paused" : "");
      ui.clockChipBtn.textContent = life.paused ? `⏸ ${spd}` : `▶ ${spd}`;
    } else {
      ui.clockChipBtn.hidden = true;
    }
  }

  function renderLifeRibbon() {
    const life = currentSnapshot.life;
    const hasMeta =
      life &&
      (life.age !== null ||
        life.realmYear !== null ||
        life.year !== null ||
        life.territory ||
        life.realmName ||
        Object.keys(life.stats || {}).length > 0);
    if (!hasMeta) {
      ui.lifeRibbon.hidden = true;
      return;
    }
    ui.lifeRibbon.hidden = false;
    ui.lifeRibbon.textContent = "";

    const headParts = [];
    if (life.inAfterlife) {
      if (life.realmName) headParts.push(life.realmName);
      if (life.realmYear !== null) headParts.push(`Năm ${life.realmYear}`);
    } else {
      if (life.age !== null) headParts.push(`${life.age} tuổi`);
      if (life.year !== null) headParts.push(`${life.year}`);
      if (life.territory) headParts.push(life.territory);
    }
    if (headParts.length > 0) {
      const span = document.createElement("span");
      span.style.fontWeight = "600";
      span.style.color = "#f0d284";
      span.textContent = headParts.join(" · ");
      ui.lifeRibbon.appendChild(span);
    }

    const statLabels = [
      ["health", "SK"],
      ["happiness", "HP"],
      ["knowledge", "TT"],
      ["relations", "QH"],
      ["power", "QL"],
      ["renown", "TD"],
      ["heat", "HN"],
    ];
    for (const [k, shortName] of statLabels) {
      if (life.stats && life.stats[k] !== undefined) {
        const tag = document.createElement("span");
        tag.className = "stat-tag" + (k === "heat" && life.stats[k] > 0 ? " heat" : "");
        tag.textContent = `${shortName} ${life.stats[k]}`;
        ui.lifeRibbon.appendChild(tag);
      }
    }
  }

  function renderActivityLog() {
    if (!ui.activityLogList) return;
    ui.activityLogCount.textContent = `${activityLog.length}/${ACTIVITY_LOG_MAX}`;
    ui.activityLogList.textContent = "";

    if (activityLog.length === 0) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = "Chưa có quyết định nào được thực hiện. Khi Laya hoặc bạn chọn, nhật ký trực tiếp sẽ hiện tại đây.";
      ui.activityLogList.appendChild(empty);
      return;
    }

    for (const item of activityLog) {
      const el = document.createElement("div");
      el.className =
        "log-item" +
        (item.isDarkHeat ? " danger" : item.deedTone === "virtue" ? " virtue" : "");

      const r1 = document.createElement("div");
      r1.className = "log-row1";

      const when = document.createElement("span");
      when.className = "log-when";
      if (item.inAfterlife) {
        when.textContent = item.realmYear != null ? `Cõi sau · N${item.realmYear}` : "Hậu kiếp";
      } else {
        const parts = [];
        if (item.year != null) parts.push(String(item.year));
        if (item.age != null) parts.push(`${item.age}t`);
        when.textContent = parts.length ? parts.join(" · ") : "Sự kiện";
      }
      r1.appendChild(when);

      const title = document.createElement("span");
      title.className = "log-title";
      title.textContent = item.title;
      title.title = item.title;
      r1.appendChild(title);

      if (item.inferenceMs != null) {
        const ms = document.createElement("span");
        ms.className = "log-ms";
        ms.textContent = `${item.inferenceMs.toFixed(1)}ms`;
        r1.appendChild(ms);
      }
      el.appendChild(r1);

      const ch = document.createElement("div");
      ch.className = "log-choice";
      ch.textContent = `→ #${item.chosenIndex + 1} ${item.chosenLabel}`;
      ch.title = item.chosenLabel;
      el.appendChild(ch);

      const pills = document.createElement("div");
      pills.className = "log-pills";

      if (item.confidence != null) {
        const confTag = document.createElement("span");
        confTag.className = "jtag gold";
        confTag.textContent = `${Math.round(item.confidence * 100)}%`;
        pills.appendChild(confTag);
      }

      if (item.deedLabel || item.riskLabel) {
        const judgeTag = document.createElement("span");
        judgeTag.className = `jtag ${item.isDarkHeat ? "danger" : item.deedTone}`;
        const jParts = [item.deedLabel, item.riskLabel].filter(Boolean);
        if (item.isDarkHeat) jParts.push("Hiềm nghi!");
        judgeTag.textContent = jParts.join(" · ");
        pills.appendChild(judgeTag);
      }

      const srcTag = document.createElement("span");
      srcTag.className = "jtag";
      srcTag.textContent =
        item.source === "autopilot"
          ? "AUTO"
          : item.source === "step"
            ? "STEP"
            : item.source === "user_click"
              ? "BẠN"
              : "HUD";
      pills.appendChild(srcTag);

      el.appendChild(pills);
      ui.activityLogList.appendChild(el);
    }
  }

  function renderDecisionInspector() {
    const mount = ui.decisionMount;
    mount.textContent = "";

    if (currentSnapshot.screenState === "decision" && currentSnapshot.card) {
      const card = currentSnapshot.card;
      const box = document.createElement("div");
      box.className = "card-box";

      const head = document.createElement("div");
      head.className = "card-head";
      const titleEl = document.createElement("div");
      titleEl.className = "card-title";
      titleEl.textContent = card.title || "Thẻ quyết định";
      head.appendChild(titleEl);

      const meta = document.createElement("span");
      meta.className = "meta-badge";
      if (activeDecision?.pending) {
        meta.textContent = "Đang hỏi Laya…";
      } else if (activeDecision?.policyResult) {
        const ms = activeDecision.policyInferenceMs ?? activeDecision.latencyMs;
        const mShort = (activeDecision.policyModelUsed || "laya").split(":").pop();
        meta.textContent = ms != null ? `${mShort} · ${Number(ms).toFixed(1)}ms` : mShort;
      } else {
        meta.textContent = `${card.choices.length} lựa chọn`;
      }
      head.appendChild(meta);
      box.appendChild(head);

      if (activeDecision?.error) {
        const err = document.createElement("div");
        err.className = "banner banner-err";
        const span = document.createElement("span");
        span.textContent = activeDecision.error;
        const retryBtn = document.createElement("button");
        retryBtn.type = "button";
        retryBtn.className = "mini-btn";
        retryBtn.textContent = "Thử lại";
        retryBtn.addEventListener("click", () => void evaluateCurrentCard(currentSnapshot, true));
        err.appendChild(span);
        err.appendChild(retryBtn);
        box.appendChild(err);
      } else if (activeDecision?.policyResult && activeDecision.fingerprint === card.fingerprint) {
        const policy = activeDecision.policyResult;
        const judgeMap = activeDecision.judgeResult || {};

        if (policy.abstained) {
          const warn = document.createElement("div");
          warn.className = "banner banner-warn";
          warn.textContent = `⚠ Laya không chắc (${Math.round(policy.answerConfidence * 100)}% < ${Math.round(
            (policy.abstentionThreshold || settings.minConfidence) * 100
          )}%) — mời bạn chọn hoặc bấm Dạy Laya.`;
          box.appendChild(warn);
        }

        const list = document.createElement("div");
        list.className = "choice-list";

        for (const item of policy.ranked) {
          const isTop = item.choiceIndex === policy.topChoiceIndex && !item.disabled;
          const judge = settings.judgeBadges ? judgeMap[item.choiceIndex] : null;
          const pct = item.prob !== null ? Math.round(item.prob * 100) : null;

          const row = document.createElement("div");
          row.className =
            "choice-item" +
            (isTop ? " top" : "") +
            (isTop && policy.abstained ? " abstained" : "") +
            (item.disabled ? " disabled" : "");

          const top = document.createElement("div");
          top.className = "choice-top";

          const lbl = document.createElement("div");
          lbl.className = "choice-label";
          lbl.textContent = `${isTop ? "★ " : ""}#${item.choiceIndex + 1} ${item.label}`;
          top.appendChild(lbl);

          const pctEl = document.createElement("div");
          pctEl.className = "choice-pct";
          pctEl.textContent = item.disabled ? "Khóa" : pct !== null ? `${pct}%` : "—";
          top.appendChild(pctEl);
          row.appendChild(top);

          if (!item.disabled && pct !== null) {
            const track = document.createElement("div");
            track.className = "bar-track";
            const fill = document.createElement("div");
            fill.className = "bar-fill";
            fill.style.width = `${Math.max(2, pct)}%`;
            track.appendChild(fill);
            row.appendChild(track);
          }

          const foot = document.createElement("div");
          foot.className = "choice-foot";

          const tags = document.createElement("div");
          tags.className = "judge-tags";
          if (judge) {
            const j1 = document.createElement("span");
            j1.className = `jtag ${judge.isDarkHeat ? "danger" : judge.deedTone}`;
            j1.textContent = `${judge.deedLabel} · ${judge.riskLabel}`;
            tags.appendChild(j1);
            if (judge.isDarkHeat) {
              const j2 = document.createElement("span");
              j2.className = "jtag danger";
              j2.textContent = "Hiềm nghi!";
              tags.appendChild(j2);
            }
          } else if (item.riskHint) {
            const jR = document.createElement("span");
            jR.className = `jtag ${item.riskLevel === "reckless" || item.riskLevel === "high" ? "danger" : ""}`;
            jR.textContent = item.riskHint;
            tags.appendChild(jR);
          }
          foot.appendChild(tags);

          const actions = document.createElement("div");
          actions.className = "choice-actions";

          const pickBtn = document.createElement("button");
          pickBtn.type = "button";
          pickBtn.className = "mini-btn" + (isTop ? " gold" : "");
          pickBtn.textContent = "Chọn";
          pickBtn.disabled = item.disabled || card.anyPressed;
          pickBtn.addEventListener("click", () => {
            triggerFlashAndClick(item.choiceIndex, card.fingerprint, "hud_click");
          });
          actions.appendChild(pickBtn);

          const teachBtn = document.createElement("button");
          teachBtn.type = "button";
          teachBtn.className = "mini-btn";
          teachBtn.textContent = "Dạy Laya";
          teachBtn.title = "Lưu lựa chọn này làm đáp án chuẩn (POST /v1/admin/feedback + tập dữ liệu phiên)";
          teachBtn.disabled = item.disabled;
          teachBtn.addEventListener("click", () => {
            void teachLayaChoice(item.choiceIndex);
          });
          actions.appendChild(teachBtn);

          foot.appendChild(actions);
          row.appendChild(foot);
          list.appendChild(row);
        }

        box.appendChild(list);
      } else {
        const loading = document.createElement("div");
        loading.className = "muted";
        loading.textContent = card.anyPressed ? "Đang gửi lựa chọn tới máy chủ game…" : "Đang phân tích thẻ quyết định…";
        box.appendChild(loading);
      }

      mount.appendChild(box);
      return;
    }

    const box = document.createElement("div");
    box.className = "card-box";
    const info = document.createElement("div");
    info.className = "muted";

    if (currentSnapshot.screenState === "aside") {
      info.textContent = "Có một thẻ quyết định đang được đặt sang bên (“Để sau”).";
      box.appendChild(info);
      if (currentSnapshot.asideButton) {
        const reopen = document.createElement("button");
        reopen.type = "button";
        reopen.className = "btn btn-gold";
        reopen.textContent = "Mở lại thẻ quyết định";
        reopen.addEventListener("click", () => currentSnapshot.asideButton?.click());
        box.appendChild(reopen);
      }
    } else if (currentSnapshot.screenState === "play_idle") {
      const spd = currentSnapshot.life?.currentSpeed || "1×";
      if (currentSnapshot.life?.paused) {
        info.textContent =
          settings.mode === "autopilot" && !spectatorPaused && settings.continuousClock !== false
            ? "Đồng hồ năm đang tạm dừng — Laya sẽ tiếp tục chạy dòng thời gian…"
            : "Đồng hồ năm đang tạm dừng. Bấm nút bên dưới để dòng thời gian trôi tiếp.";
        box.appendChild(info);
        if (currentSnapshot.life.pauseButton) {
          const resumeClockBtn = document.createElement("button");
          resumeClockBtn.type = "button";
          resumeClockBtn.className = "btn btn-gold";
          resumeClockBtn.textContent = "▶ Tiếp tục đồng hồ năm (Space)";
          resumeClockBtn.addEventListener("click", () => currentSnapshot.life.pauseButton?.click());
          box.appendChild(resumeClockBtn);
        }
      } else {
        info.textContent = `Cuộc đời đang trôi ở tốc độ ${spd}… Laya sẽ tự phân tích (~5ms) ngay khi thẻ quyết định xuất hiện.`;
        box.appendChild(info);
      }
      if (currentSnapshot.life?.canSkipToDecision && currentSnapshot.life.skipButton) {
        const skip = document.createElement("button");
        skip.type = "button";
        skip.className = "btn";
        skip.textContent = "Tua tới quyết định tiếp theo (N)";
        skip.addEventListener("click", () => currentSnapshot.life.skipButton?.click());
        box.appendChild(skip);
      }
    } else if (currentSnapshot.screenState === "birth" || currentSnapshot.screenState === "death") {
      info.textContent = `Đang ở màn ${currentSnapshot.screenLabel}.${
        settings.mode === "autopilot" && !spectatorPaused && settings.autoAdvance
          ? " Auto-Advance đang bật."
          : " Bật “Tự qua màn phụ” trong Cài đặt nếu muốn tự động qua màn này."
      }`;
      box.appendChild(info);
      if (currentSnapshot.advanceTarget) {
        const adv = document.createElement("button");
        adv.type = "button";
        adv.className = "btn btn-gold";
        adv.textContent = currentSnapshot.advanceTarget.label;
        adv.addEventListener("click", () => currentSnapshot.advanceTarget.element?.click());
        box.appendChild(adv);
      }
    } else {
      info.textContent = `Trạng thái hiện tại: ${currentSnapshot.screenLabel}. Bắt đầu hoặc tiếp tục một Kiếp để xem Laya chạy trực tiếp.`;
      box.appendChild(info);
    }

    mount.appendChild(box);
  }

  function renderTelemetryPanel() {
    const avgMs =
      telemetry.inferenceCount > 0
        ? (telemetry.totalInferenceMs / telemetry.inferenceCount).toFixed(1)
        : "—";

    const kpis = [
      { val: String(telemetry.cardsDecided), lbl: "Thẻ đã phân tích" },
      { val: avgMs === "—" ? "—" : `${avgMs} ms`, lbl: "TB suy luận Laya" },
      { val: String(telemetry.abstentions), lbl: "Lần nghi ngờ (Abstain)" },
      { val: String(telemetry.overridesSaved), lbl: "Lần đã dạy Laya" },
    ];
    ui.kpiGrid.textContent = "";
    for (const k of kpis) {
      const div = document.createElement("div");
      div.className = "kpi";
      div.innerHTML = `<div class="kpi-val"></div><div class="kpi-lbl"></div>`;
      div.firstChild.textContent = k.val;
      div.lastChild.textContent = k.lbl;
      ui.kpiGrid.appendChild(div);
    }

    const totalDeeds = Object.values(telemetry.deedCounts).reduce((a, b) => a + b, 0);
    ui.deedGrid.textContent = "";
    for (const [key, meta] of Object.entries(Core.DEED_META)) {
      const count = telemetry.deedCounts[key] || 0;
      const pct = totalDeeds > 0 ? Math.round((count / totalDeeds) * 100) : 0;
      const row = document.createElement("div");
      row.className = "deed-row";
      const lbl = document.createElement("span");
      lbl.textContent = meta.label;
      const bar = document.createElement("div");
      bar.className = "deed-bar";
      const fill = document.createElement("div");
      fill.className = `deed-fill ${meta.tone}`;
      fill.style.width = `${pct}%`;
      bar.appendChild(fill);
      const num = document.createElement("span");
      num.style.textAlign = "right";
      num.style.color = "#a99a82";
      num.textContent = String(count);
      row.appendChild(lbl);
      row.appendChild(bar);
      row.appendChild(num);
      ui.deedGrid.appendChild(row);
    }
  }

  function renderHud() {
    if (!ui.shell) return;

    ui.connDot.className = "dot " + (health.ok ? "ok" : health.checked ? "err" : "");
    const resolved = Core.resolveModels(catalog.models, settings);
    const shortPolicy = resolved.policyModel.split(":").pop();
    const modeTag =
      settings.mode === "autopilot"
        ? spectatorPaused
          ? "AUTO (Tạm dừng)"
          : "AUTO TRỰC TIẾP"
        : "Advisor";
    if (health.ok) {
      const msTxt = health.latencyMs != null ? `${health.latencyMs}ms` : "OK";
      ui.subStatus.textContent = `${modeTag} · ${shortPolicy} · ${msTxt}`;
    } else {
      ui.subStatus.textContent = health.error || "Chưa kết nối Laya";
    }
    ui.screenPill.textContent = currentSnapshot.screenLabel || "Chờ";

    ui.tabBar.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === activeTab);
    });
    ui.panelDecision.hidden = activeTab !== "decision";
    ui.panelSettings.hidden = activeTab !== "settings";
    ui.panelTelemetry.hidden = activeTab !== "telemetry";

    ui.modeAdvisor.className = "mode-btn" + (settings.mode === "advisor" ? " active-advisor" : "");
    ui.modeAuto.className = "mode-btn" + (settings.mode === "autopilot" ? " active-autopilot" : "");
    ui.nativeAutoBanner.hidden = !currentSnapshot.life?.nativeAutoActive;

    renderSpectatorBar();
    renderLifeRibbon();
    renderAutoCountdown();
    if (activeTab === "decision") {
      renderDecisionInspector();
      renderActivityLog();
    }
    if (activeTab === "telemetry") renderTelemetryPanel();
  }

  // ---------------------------------------------------------------------------
  // Debounced DOM Observer, Manual Click Capture & Hotkey
  // ---------------------------------------------------------------------------

  function onDomScan() {
    const snap = Core.extractGameSnapshot(document);
    const prevFp = currentSnapshot?.card?.fingerprint || null;
    const nextFp = snap.card?.fingerprint || null;
    currentSnapshot = snap;

    if (prevFp !== nextFp) {
      cancelAutoTimer();
      autoPausedAbstainFp = null;
      scrolledTargetKey = null;
      if (nextFp !== lastClickedFingerprint) {
        lastClickedFingerprint = null;
      }
      if (!nextFp) {
        activeDecision = null;
        clearAllInlineBadges();
      }
    }

    reconcileGameClockAndNativeAuto(snap);

    if (snap.screenState === "decision" && snap.card) {
      if (!activeDecision || activeDecision.fingerprint !== snap.card.fingerprint) {
        void evaluateCurrentCard(snap, false);
      } else {
        activeDecision.card = snap.card;
        activeDecision.life = snap.life;
        syncInlineBadges(snap, activeDecision);
        maybeScheduleAutoPilot(snap, activeDecision);
      }
    } else {
      maybeAutoAdvanceNonDecision(snap);
    }

    renderHud();
  }

  function scheduleDomScan() {
    if (suppressObserverDepth > 0) return;
    if (observerTimer) clearTimeout(observerTimer);
    observerTimer = setTimeout(() => {
      observerTimer = null;
      onDomScan();
    }, OBSERVER_DEBOUNCE_MS);
  }

  document.addEventListener(
    "click",
    (event) => {
      const btn = event.target?.closest?.("button.decision-option");
      if (!btn || !Core.isLiveElement(btn)) return;
      if (currentSnapshot.screenState !== "decision" || !currentSnapshot.card) return;
      const match = currentSnapshot.card.choices.find((c) => c.element === btn);
      if (!match) return;

      if (event.isTrusted) {
        cancelAutoTimer();
        lastClickedFingerprint = currentSnapshot.card.fingerprint;
        if (activeDecision && activeDecision.fingerprint === currentSnapshot.card.fingerprint) {
          upsertSessionRecord(
            currentSnapshot.card,
            activeDecision.policyReq,
            activeDecision.policyResult,
            activeDecision.judgeResult,
            match.index,
            "user_click"
          );
          pushActivityEntry(
            currentSnapshot.card,
            currentSnapshot.life,
            activeDecision.policyResult,
            activeDecision.judgeResult,
            match.index,
            activeDecision.policyInferenceMs ?? activeDecision.latencyMs,
            "user_click"
          );
          renderHud();
        }
      }
    },
    true
  );

  // Global Alt+L hotkey to toggle Advisor <-> Auto-Pilot
  window.addEventListener(
    "keydown",
    (event) => {
      if (event.altKey && !event.ctrlKey && !event.metaKey && event.key.toLowerCase() === "l") {
        event.preventDefault();
        event.stopPropagation();
        const nextMode = settings.mode === "autopilot" ? "advisor" : "autopilot";
        spectatorPaused = false;
        if (nextMode === "advisor") cancelAutoTimer();
        autoPausedAbstainFp = null;
        void saveSettingsPartial({ mode: nextMode }).then(() => {
          showToast(nextMode === "autopilot" ? "Auto-Pilot: BẬT (Alt+L)" : "Auto-Pilot: TẮT — Advisor");
          if (nextMode === "autopilot") {
            reconcileGameClockAndNativeAuto(currentSnapshot);
            if (currentSnapshot.screenState === "decision") {
              maybeScheduleAutoPilot(currentSnapshot, activeDecision);
            } else {
              maybeAutoAdvanceNonDecision(currentSnapshot);
            }
          }
        });
      }
    },
    true
  );

  if (chrome?.storage?.onChanged) {
    chrome.storage.onChanged.addListener((changes, area) => {
      if (area !== "local" || !changes[STORAGE_KEY]?.newValue) return;
      const prevUrl = settings.serverUrl;
      const prevPersona = settings.personaId;
      const prevGoal = settings.customGoal;
      const prevPolicy = settings.policyModel;
      const prevJudge = settings.judgeModel;
      settings = { ...Core.DEFAULT_SETTINGS, ...changes[STORAGE_KEY].newValue };
      syncControlInputs();
      if (prevUrl !== settings.serverUrl) {
        decisionCache.clear();
        void refreshHealthAndModels(true);
      }
      if (
        prevPersona !== settings.personaId ||
        prevGoal !== settings.customGoal ||
        prevPolicy !== settings.policyModel ||
        prevJudge !== settings.judgeModel
      ) {
        if (currentSnapshot.screenState === "decision") {
          void evaluateCurrentCard(currentSnapshot, true);
        }
      }
      renderHud();
    });
  }

  window.addEventListener("resize", applyHudPosition);

  // ---------------------------------------------------------------------------
  // Bootstrap
  // ---------------------------------------------------------------------------

  async function boot() {
    mountHud();

    const res = await sendBg({ type: "LAYA_GET_SETTINGS" });
    if (res.ok && res.settings) {
      settings = { ...Core.DEFAULT_SETTINGS, ...res.settings };
    }
    syncControlInputs();

    const observer = new MutationObserver((mutations) => {
      if (suppressObserverDepth > 0) return;
      for (const m of mutations) {
        if (m.target && (m.target === hostEl || m.target.closest?.('[data-laya-ui="1"]'))) {
          continue;
        }
        scheduleDomScan();
        return;
      }
    });
    observer.observe(document.body || document.documentElement, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["class", "disabled", "data-skin", "data-pressed", "aria-label", "aria-pressed", "open", "aria-hidden", "inert"],
    });

    await refreshHealthAndModels(true);
    onDomScan();

    setInterval(() => {
      void refreshHealthAndModels(true);
    }, HEALTH_INTERVAL_MS);
  }

  void boot();
})();
