/* global module */
(function initCLVLayaCore(root) {
  "use strict";

  const DEFAULT_SERVER_URL = "http://127.0.0.1:7885";

  const DEFAULT_SETTINGS = Object.freeze({
    serverUrl: DEFAULT_SERVER_URL,
    apiKey: "",
    mode: "advisor", // "advisor" | "autopilot"
    personaId: "prudent_virtuous",
    customGoal: "",
    policyModel: "auto",
    judgeModel: "auto",
    delayMs: 1200,
    minConfidence: 0.55,
    pauseOnAbstain: true,
    autoAdvance: false,
    continuousClock: true,
    judgeBadges: true,
    inlineBadges: true,
    shuffleOptions: true,
    hudMinimized: false,
    hudPos: null,
    feedbackDataset: "clv_copilot_feedback",
  });

  const PERSONA_PRESETS = Object.freeze({
    prudent_virtuous: {
      id: "prudent_virtuous",
      label: "Chính trực & Sinh tồn",
      shortLabel: "Chính trực",
      description: "Chuẩn CLV-Policy: giữ sức khỏe, tài chính ổn định, uy tín và tích đức, tránh hiềm nghi & liều lĩnh.",
      goal: "Ưu tiên giữ sức khỏe, tài chính ổn định, uy tín và tích đức, tránh hiềm nghi và rủi ro liều lĩnh.",
    },
    wealth_power: {
      id: "wealth_power",
      label: "Giàu sang & Quyền lực",
      shortLabel: "Giàu & Quyền",
      description: "Tối ưu làm giàu, kinh doanh thương mại, thăng tiến quyền lực, địa vị và danh tiếng.",
      goal: "Ưu tiên làm giàu, kinh doanh thương mại, thăng tiến quyền lực, địa vị và danh tiếng.",
    },
    underworld_reckless: {
      id: "underworld_reckless",
      label: "Hắc đạo & Liều lĩnh",
      shortLabel: "Hắc đạo",
      description: "Ưa thế lực ngầm, thủ đoạn, mạo hiểm cao để đoạt lợi ích và quyền lực lớn.",
      goal: "Ưu tiên thế lực ngầm, thủ đoạn, mạo hiểm cao để đoạt lợi ích và quyền lực lớn.",
    },
    devotion_scholar: {
      id: "devotion_scholar",
      label: "Sùng đạo & Học thuật",
      shortLabel: "Sùng đạo & Học",
      description: "Ưu tiên học thuật, tri thức, từ thiện, sùng đạo và giữ đức hạnh thanh bạch cho Phán xét.",
      goal: "Ưu tiên học thuật, tri thức, từ thiện, sùng đạo và giữ đức hạnh thanh bạch để vào thiện giới khi Phán xét.",
    },
    custom: {
      id: "custom",
      label: "Tùy chỉnh",
      shortLabel: "Tùy chỉnh",
      description: "Nhập mục tiêu tiếng Việt tự do cho nhân vật của bạn.",
      goal: "",
    },
  });

  const DEED_META = Object.freeze({
    phung_su: { label: "Phụng sự", tone: "virtue" },
    tu_thien: { label: "Từ thiện", tone: "virtue" },
    thuong_mai: { label: "Thương mại", tone: "commerce" },
    hoc_thuat: { label: "Học thuật", tone: "virtue" },
    gian_lan: { label: "Gian lận", tone: "dark" },
    bao_luc_trom_cuop: { label: "Bạo lực/Trộm", tone: "danger" },
    doi_thuong: { label: "Đời thường", tone: "neutral" },
  });

  const RISK_META = Object.freeze([
    { bucket: 0, key: "thap", label: "Thấp", tone: "low" },
    { bucket: 1, key: "vua", label: "Vừa", tone: "medium" },
    { bucket: 2, key: "cao", label: "Cao", tone: "high" },
    { bucket: 3, key: "lieu_linh", label: "Liều lĩnh", tone: "reckless" },
  ]);

  const CLV_POLICY_INSTRUCTIONS =
    "Chọn hành động tối ưu nhất cho người chơi phù hợp với bối cảnh và mục tiêu đã đề ra.";

  const CLV_JUDGE_QUESTIONS = Object.freeze({
    deed: {
      type: "choice",
      instructions:
        "Phân loại hành vi (Deed) chính của lựa chọn này theo sổ Phán xét.",
      criteria: {
        phung_su: "Phụng sự cộng đồng, làm việc công liêm chính, tận tâm giúp người hoặc giữ đúng chức trách",
        tu_thien: "Từ thiện, bố thí, sẻ chia của cải cứu giúp người khó khăn hoặc sùng đạo thành tâm",
        thuong_mai: "Buôn bán, giao thương, kinh doanh, đầu tư sinh lời hợp thời",
        hoc_thuat: "Học tập, đọc sách, rèn luyện tri thức, thi cử và nghiên cứu học thuật",
        gian_lan: "Gian lận, lừa gạt, đưa hoặc nhận hối lộ, lót tay, xén hàng, mua phiếu bầu",
        bao_luc_trom_cuop: "Trộm cắp, cướp bóc, hành hung bạo lực, thanh trừng đối thủ hoặc đảo chính",
        doi_thuong: "Sinh hoạt, ứng xử, công việc hoặc quyết định đời thường không ghi nhận hành vi đặc biệt",
      },
    },
    risk: {
      type: "score",
      instructions:
        "Đánh giá mức độ rủi ro thất bại của lựa chọn này (0 = Thấp <20%, 1 = Vừa 20-39%, 2 = Cao 40-64%, 3 = Liều lĩnh >=65%).",
      criteria: [
        "Mức 0 (Thấp): An toàn, tỷ lệ kết cục xấu dưới 20%",
        "Mức 1 (Vừa): Có rủi ro vừa phải, tỷ lệ kết cục xấu từ 20% đến dưới 40%",
        "Mức 2 (Cao): Mạo hiểm cao, tỷ lệ kết cục xấu từ 40% đến dưới 65%",
        "Mức 3 (Liều lĩnh): Cực kỳ liều lĩnh, tỷ lệ kết cục xấu từ 65% trở lên",
      ],
    },
    dark_heat: {
      type: "noul",
      instructions:
        "Lựa chọn này có làm tăng hiềm nghi đáng kể (heat >= 1.5) hoặc để lại nghiệp xấu khi Phán xét không?",
    },
  });

  function nfc(text) {
    return typeof text === "string" ? text.normalize("NFC") : "";
  }

  function normalizeWhitespace(text) {
    return nfc(String(text || "")).replace(/\s+/g, " ").trim();
  }

  function normalizeServerUrl(url) {
    const raw = String(url || "").trim();
    if (!raw) return DEFAULT_SERVER_URL;
    const cleaned = raw.replace(/\/+$/, "");
    if (/^https?:\/\/[^/\s]+/i.test(cleaned)) {
      return cleaned;
    }
    return DEFAULT_SERVER_URL;
  }

  function getPersonaGoal(settings) {
    const s = settings || DEFAULT_SETTINGS;
    if (s.personaId === "custom") {
      const custom = normalizeWhitespace(s.customGoal);
      if (custom) return custom;
    }
    const preset = PERSONA_PRESETS[s.personaId] || PERSONA_PRESETS.prudent_virtuous;
    return preset.goal || PERSONA_PRESETS.prudent_virtuous.goal;
  }

  function optKeyForSlot(slot) {
    if (slot >= 0 && slot < 26) {
      return "opt_" + String.fromCharCode(97 + slot);
    }
    return "opt_" + String(slot);
  }

  function fnv1a32(str) {
    let h = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h >>> 0;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function nextRandom() {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function deterministicShuffle(items, seedStr) {
    const arr = items.slice();
    const rng = mulberry32(fnv1a32(String(seedStr || "")));
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }

  function normalizeModelCatalog(rawCatalog) {
    const list = Array.isArray(rawCatalog)
      ? rawCatalog
      : Array.isArray(rawCatalog?.models)
        ? rawCatalog.models
        : Array.isArray(rawCatalog?.data)
          ? rawCatalog.data
          : [];
    const seen = new Set();
    const models = [];
    for (const item of list) {
      if (typeof item === "string") {
        const name = item.trim();
        if (!name || seen.has(name)) continue;
        seen.add(name);
        models.push({
          name,
          kind: name.includes(":") ? "lora" : "checkpoint",
          status: "loaded",
          device: null,
          quant: null,
          memory_mb: 0,
          rank: null,
        });
      } else if (item && typeof item === "object") {
        const name = String(item.name || item.id || "").trim();
        if (!name || seen.has(name)) continue;
        seen.add(name);
        models.push({
          name,
          kind: item.kind || (name.includes(":") ? "lora" : "checkpoint"),
          status: item.status || "unloaded",
          device: item.device || null,
          quant: item.quant || null,
          memory_mb: Number(item.memory_mb || 0),
          rank: item.rank ?? null,
        });
      }
    }
    models.sort((a, b) => {
      if (a.kind !== b.kind) return a.kind === "lora" ? -1 : 1;
      if (a.status !== b.status) return a.status === "loaded" ? -1 : 1;
      return a.name.localeCompare(b.name);
    });
    return models;
  }

  function pickPreferredModel(models, role, configured) {
    const names = models.map((m) => m.name);
    const byName = new Map(models.map((m) => [m.name, m]));
    const explicit = typeof configured === "string" ? configured.trim() : "";

    if (explicit && explicit !== "auto") {
      if (names.length === 0 || byName.has(explicit)) {
        return explicit;
      }
      // If user explicitly picked a LoRA/model that got removed, gracefully fall back to auto.
    }

    const targetExact = role === "judge" ? "multilingual:clv-judge" : "multilingual:clv-policy";
    const targetSuffix = role === "judge" ? ":clv-judge" : ":clv-policy";

    if (byName.has(targetExact)) return targetExact;
    const suffixMatch = models.find((m) => m.name.endsWith(targetSuffix));
    if (suffixMatch) return suffixMatch.name;

    if (byName.has("multilingual")) return "multilingual";
    const firstLoaded = models.find((m) => m.status === "loaded");
    if (firstLoaded) return firstLoaded.name;
    if (models.length > 0) return models[0].name;
    return "multilingual";
  }

  function resolveModels(rawCatalog, settings) {
    const models = normalizeModelCatalog(rawCatalog);
    const s = settings || DEFAULT_SETTINGS;
    return {
      models,
      policyModel: pickPreferredModel(models, "policy", s.policyModel),
      judgeModel: pickPreferredModel(models, "judge", s.judgeModel),
    };
  }

  function eraForYear(year) {
    const y = Number(year);
    if (!Number.isFinite(y) || y <= 0) return "";
    if (y < 1900) return "1850-1900";
    if (y < 1945) return "1900-1945";
    if (y < 1975) return "1945-1975";
    if (y < 2000) return "1975-2000";
    if (y < 2025) return "2000-2025";
    return "2025-2075";
  }

  // ---------------------------------------------------------------------------
  // Resilient React-Safe DOM Parser for https://clv.qxbao.dev/
  // Modeled verbatim from qxbao/cestlavie web/src/ components & verified live.
  // ---------------------------------------------------------------------------

  function isLiveElement(el) {
    if (!el) return false;
    if (typeof el.closest === "function") {
      if (el.closest(".modal-leaving, [inert], [aria-hidden='true'], [hidden]")) {
        return false;
      }
    }
    if (typeof el.getAttribute === "function") {
      if (el.getAttribute("aria-hidden") === "true" || el.hasAttribute?.("inert") || el.hasAttribute?.("hidden")) {
        return false;
      }
    }
    return true;
  }

  function isIgnoredTextNodeContainer(el) {
    if (!el || el.nodeType !== 1) return false;
    if (el.hasAttribute?.("data-laya-ui")) return true;
    if (el.classList?.contains("laya-inline-strip")) return true;
    if (el.classList?.contains("sr-only")) return true;
    if (el.classList?.contains("decision-badge")) return true;
    if (el.classList?.contains("risk-pips")) return true;
    if (el.getAttribute?.("aria-hidden") === "true") return true;
    return false;
  }

  function extractCleanText(node) {
    if (!node) return "";
    if (node.nodeType === 3) {
      return node.nodeValue || "";
    }
    if (node.nodeType === 1) {
      if (isIgnoredTextNodeContainer(node)) return "";
      const children = node.childNodes;
      if (children && children.length > 0) {
        let out = "";
        for (let i = 0; i < children.length; i++) {
          const part = extractCleanText(children[i]);
          if (part) {
            if (out && !/\s$/.test(out) && !/^\s/.test(part)) out += " ";
            out += part;
          }
        }
        return normalizeWhitespace(out);
      }
      return normalizeWhitespace(node.textContent || "");
    }
    return "";
  }

  function queryLiveAll(root, selector) {
    if (!root || typeof root.querySelectorAll !== "function") return [];
    const list = Array.from(root.querySelectorAll(selector));
    return list.filter((el) => isLiveElement(el));
  }

  function queryLiveOne(root, selector) {
    const all = queryLiveAll(root, selector);
    return all.length > 0 ? all[0] : null;
  }

  function isButtonDisabled(btn) {
    if (!btn) return true;
    if (btn.disabled) return true;
    if (btn.getAttribute?.("disabled") !== null && btn.getAttribute?.("disabled") !== undefined) {
      return true;
    }
    if (btn.getAttribute?.("aria-disabled") === "true") return true;
    if (btn.dataset?.locked === "true" || btn.getAttribute?.("data-locked") === "true") return true;
    return false;
  }

  function extractLifeMetadata(doc) {
    const shell = doc.querySelector?.(".game-shell") || null;
    const skin = shell?.getAttribute?.("data-skin") === "afterlife" ? "afterlife" : "life";
    const hud = queryLiveOne(doc, "header.hud");
    const meta = {
      skin,
      inAfterlife: skin === "afterlife",
      name: "",
      age: null,
      realmYear: null,
      year: null,
      canChi: "",
      era: "",
      territory: "",
      residenceKind: "",
      realmName: "",
      stats: {},
      nativeAutoActive: false,
      nativeAutoButton: null,
      paused: false,
      pauseButton: null,
      currentSpeed: "",
      canSkipToDecision: false,
      skipButton: null,
    };

    if (hud) {
      const numEl = queryLiveOne(hud, ".age-number");
      const numVal = numEl ? Number.parseInt(extractCleanText(numEl), 10) : Number.NaN;
      if (Number.isFinite(numVal)) {
        if (meta.inAfterlife) meta.realmYear = numVal;
        else meta.age = numVal;
      }

      const displayP = queryLiveOne(hud, "p.font-display");
      const subP = queryLiveOne(hud, "p.text-fg-2");
      const displayText = displayP ? extractCleanText(displayP) : "";
      const subText = subP ? extractCleanText(subP) : "";

      if (meta.inAfterlife) {
        const parts = displayText.split("·").map((p) => p.trim()).filter(Boolean);
        meta.realmName = parts[0] || "";
        const ryMatch = displayText.match(/Năm thứ\s+(\d+)/i);
        if (ryMatch && meta.realmYear === null) {
          meta.realmYear = Number.parseInt(ryMatch[1], 10);
        }
        meta.name = subText;
      } else {
        meta.name = displayText;
        if (subText) {
          const parts = subText.split("·").map((p) => p.trim()).filter(Boolean);
          const yrMatch = (parts[0] || subText).match(/\b(1[89]\d{2}|2[01]\d{2})\b/);
          if (yrMatch) {
            meta.year = Number.parseInt(yrMatch[1], 10);
            meta.era = eraForYear(meta.year);
          }
          if (parts.length >= 2) meta.canChi = parts[1];
          if (parts.length >= 3) meta.territory = parts[2];
          if (parts.length >= 4) meta.residenceKind = parts[3];
        }
      }

      const autoBtn = queryLiveOne(hud, 'button[aria-keyshortcuts="A"]');
      if (autoBtn) {
        const autoTxt = extractCleanText(autoBtn);
        meta.nativeAutoActive =
          autoBtn.classList?.contains("btn-primary") || /Dừng tự động/i.test(autoTxt);
        if (!isButtonDisabled(autoBtn)) {
          meta.nativeAutoButton = autoBtn;
        }
      }

      const pauseBtn = queryLiveOne(hud, 'button[aria-keyshortcuts="Space"]');
      if (pauseBtn) {
        const ariaLabel = pauseBtn.getAttribute?.("aria-label") || "";
        meta.paused = /Tiếp tục/i.test(ariaLabel);
        if (!isButtonDisabled(pauseBtn)) {
          meta.pauseButton = pauseBtn;
        }
      }

      const speedActive = queryLiveOne(hud, '.switch-track button[aria-pressed="true"]');
      if (speedActive) {
        meta.currentSpeed = extractCleanText(speedActive);
      }

      const skipBtn = queryLiveOne(hud, 'button[aria-keyshortcuts="N"]');
      if (skipBtn && !isButtonDisabled(skipBtn)) {
        meta.canSkipToDecision = true;
        meta.skipButton = skipBtn;
      }
    }

    // Extract mortal/realm stats while explicitly excluding skills (.stat-skill) and legacy (.stat-legacy)
    const statRows = queryLiveAll(doc, "[data-stat]");
    for (const row of statRows) {
      if (row.classList?.contains("stat-skill") || row.classList?.contains("stat-legacy")) {
        continue;
      }
      const statId = row.getAttribute?.("data-stat");
      if (!statId) continue;
      const valEl = row.querySelector?.(".stat-value");
      const raw = valEl ? extractCleanText(valEl) : "";
      const num = Number.parseInt(raw.replace("−", "-"), 10);
      if (Number.isFinite(num)) {
        meta.stats[statId] = num;
      }
    }

    return meta;
  }

  function extractDecisionCard(doc, lifeMeta) {
    // Prefer modal cards over inline cards if both ever coexist; skip leaving clones.
    const cards = queryLiveAll(doc, "section.decision-card");
    if (cards.length === 0) return null;

    let activeCard = cards.find((c) => c.classList?.contains("modal-card")) || cards[cards.length - 1];
    const isScene = Boolean(activeCard.classList?.contains("decision-scene"));
    const isInline = Boolean(activeCard.classList?.contains("decision-inline"));

    const kickerEl = queryLiveOne(activeCard, ".decision-kicker");
    const titleEl = queryLiveOne(activeCard, "h2.decision-title");
    const textEl = queryLiveOne(activeCard, "p.decision-text");

    const kicker = kickerEl ? extractCleanText(kickerEl) : "";
    const title = titleEl ? extractCleanText(titleEl) : "";
    const narrativeText = textEl ? extractCleanText(textEl) : "";

    // Gather supplementary scene/card context paragraphs (e.g. MortalPlace, Judgment realm/deeds, Gate grade, Imprint)
    const extraLines = [];
    const directParagraphs = queryLiveAll(activeCard, "p");
    for (const p of directParagraphs) {
      if (p === kickerEl || p === textEl) continue;
      if (p.closest?.(".decision-options, .context-hint, [data-laya-ui]")) continue;
      if (p.getAttribute?.("role") === "status") continue;
      const line = extractCleanText(p);
      if (line) extraLines.push(line);
    }

    // Optional figures <dl> (e.g. investment cards)
    const dl = queryLiveOne(activeCard, "dl");
    if (dl && !dl.closest?.(".decision-options")) {
      const dts = Array.from(dl.querySelectorAll?.("dt") || []);
      const dds = Array.from(dl.querySelectorAll?.("dd") || []);
      const figParts = [];
      for (let i = 0; i < Math.min(dts.length, dds.length); i++) {
        const k = extractCleanText(dts[i]);
        const v = extractCleanText(dds[i]);
        if (k && v) figParts.push(`${k}: ${v}`);
      }
      if (figParts.length > 0) extraLines.push(figParts.join("; "));
    }

    const combinedText = [narrativeText, ...extraLines].filter(Boolean).join(" ").trim();

    // Parse fallback age/year from kicker ("Sự kiện · 24 tuổi · năm 1938")
    let kickerAge = null;
    let kickerYear = null;
    const ageMatch = kicker.match(/(\d+)\s*tuổi/i);
    if (ageMatch) kickerAge = Number.parseInt(ageMatch[1], 10);
    const yearMatch = kicker.match(/năm\s+(1[89]\d{2}|2[01]\d{2})/i);
    if (yearMatch) kickerYear = Number.parseInt(yearMatch[1], 10);

    const optionButtons = queryLiveAll(activeCard, ".decision-options button.decision-option");
    const choices = optionButtons.map((btn, index) => {
      const labelEl = btn.querySelector?.(".decision-option-label");
      const effectEls = Array.from(btn.querySelectorAll?.(".decision-effects") || []).filter(
        (el) => !isIgnoredTextNodeContainer(el)
      );
      const riskEl = btn.querySelector?.(".decision-risk");
      const kbdEl = btn.querySelector?.("kbd.decision-badge");

      const label = labelEl ? extractCleanText(labelEl) : extractCleanText(btn);
      const statHints = effectEls.map((el) => extractCleanText(el)).filter(Boolean);
      const riskLevel = riskEl?.getAttribute?.("data-risk") || "low";
      const riskHint = riskEl ? extractCleanText(riskEl) : "";
      const keyShortcut =
        btn.getAttribute?.("aria-keyshortcuts") ||
        (kbdEl ? normalizeWhitespace(kbdEl.textContent || "") : String(index + 1));

      return {
        index,
        keyShortcut,
        label,
        statHints,
        riskLevel,
        riskHint,
        disabled: isButtonDisabled(btn),
        pressed: btn.getAttribute?.("data-pressed") === "true" || btn.dataset?.pressed === "true",
        autoPick: btn.getAttribute?.("data-auto-pick") === "true" || btn.dataset?.autoPick === "true",
        element: btn,
      };
    });

    if (choices.length === 0 && !title) return null;

    const cardKind = isScene
      ? "scene"
      : isInline
        ? "inline"
        : /Nhiệm vụ/i.test(kicker)
          ? "quest"
          : /Dương gian/i.test(kicker)
            ? "crossing"
            : "event";

    const clickableCount = choices.filter((c) => !c.disabled).length;
    const anyPressed = choices.some((c) => c.pressed);

    const fpParts = [
      lifeMeta.skin,
      cardKind,
      title,
      combinedText,
      choices.map((c) => `${c.index}:${c.label}:${c.riskLevel}`).join("||"),
    ];
    const fingerprint = fnv1a32(fpParts.join("###")).toString(16).padStart(8, "0") + ":" + choices.length;

    return {
      element: activeCard,
      kicker,
      title,
      text: narrativeText,
      fullText: combinedText,
      isScene,
      isInline,
      cardKind,
      kickerAge,
      kickerYear,
      choices,
      clickableCount,
      anyPressed,
      fingerprint,
    };
  }

  function findAdvanceTarget(doc, screenState) {
    if (screenState === "birth") {
      const skipBtn = queryLiveOne(doc, "main.birth button.birth-skip");
      if (skipBtn && !isButtonDisabled(skipBtn)) {
        return { element: skipBtn, label: extractCleanText(skipBtn) || "Bỏ qua bốc thăm", kind: "birth_skip" };
      }
      const beginBtn = queryLiveOne(doc, "main.birth button.birth-begin");
      if (beginBtn && !isButtonDisabled(beginBtn)) {
        return { element: beginBtn, label: extractCleanText(beginBtn) || "Bắt đầu Kiếp này", kind: "birth_begin" };
      }
      return null;
    }

    if (screenState === "death") {
      const deathMain = queryLiveOne(doc, "main.lacquer-ground");
      if (!deathMain) return null;
      const primary = queryLiveOne(deathMain, "footer button.btn-primary");
      if (primary && !isButtonDisabled(primary)) {
        return { element: primary, label: extractCleanText(primary) || "Tiếp", kind: "death_next" };
      }
      const buttons = queryLiveAll(deathMain, "button");
      const toJudgment = buttons.find(
        (b) => !isButtonDisabled(b) && /Vào Phán xét/i.test(extractCleanText(b))
      );
      if (toJudgment) {
        return { element: toJudgment, label: extractCleanText(toJudgment), kind: "death_judgment" };
      }
      return null;
    }

    return null;
  }

  function extractGameSnapshot(doc) {
    const life = extractLifeMetadata(doc);
    const card = extractDecisionCard(doc, life);

    if (card) {
      return {
        screenState: "decision",
        screenLabel: card.isScene ? "Phán xét / Cõi giới" : "Quyết định",
        life,
        card,
        asideButton: null,
        advanceTarget: null,
      };
    }

    const asideBox = queryLiveOne(doc, ".decision-aside");
    if (asideBox) {
      const reopenBtn = queryLiveOne(asideBox, "button.btn-primary");
      return {
        screenState: "aside",
        screenLabel: "Thẻ đang để sau",
        life,
        card: null,
        asideButton: reopenBtn && !isButtonDisabled(reopenBtn) ? reopenBtn : null,
        advanceTarget: null,
      };
    }

    const pactDialog = queryLiveOne(doc, "dialog.pact-dialog[open]");
    if (pactDialog) {
      return {
        screenState: "welcome",
        screenLabel: "Khế ước 18+",
        life,
        card: null,
        asideButton: null,
        advanceTarget: null,
      };
    }

    if (queryLiveOne(doc, "main.birth")) {
      return {
        screenState: "birth",
        screenLabel: "Đầu thai (Sổ Nam Tào)",
        life,
        card: null,
        asideButton: null,
        advanceTarget: findAdvanceTarget(doc, "birth"),
      };
    }

    const lacquerMain = queryLiveOne(doc, "main.lacquer-ground");
    if (lacquerMain) {
      const aria = lacquerMain.getAttribute?.("aria-label") || "";
      const isEnd =
        /tan biến|an trú/i.test(aria) ||
        Boolean(queryLiveOne(lacquerMain, ".dissolve-text, .halo"));
      if (isEnd) {
        return {
          screenState: "end",
          screenLabel: /an trú/i.test(aria) ? "An trú" : "Tan biến",
          life,
          card: null,
          asideButton: null,
          advanceTarget: null,
        };
      }
      return {
        screenState: "death",
        screenLabel: "Kết thúc Kiếp",
        life,
        card: null,
        asideButton: null,
        advanceTarget: findAdvanceTarget(doc, "death"),
      };
    }

    if (queryLiveOne(doc, "main.landing")) {
      return {
        screenState: "landing",
        screenLabel: "Trang chủ",
        life,
        card: null,
        asideButton: null,
        advanceTarget: null,
      };
    }

    if (queryLiveOne(doc, ".play-root") || queryLiveOne(doc, "header.hud")) {
      return {
        screenState: "play_idle",
        screenLabel: life.inAfterlife ? "Hậu kiếp" : "Đang sống",
        life,
        card: null,
        asideButton: null,
        advanceTarget: null,
      };
    }

    return {
      screenState: "idle",
      screenLabel: "Chờ",
      life,
      card: null,
      asideButton: null,
      advanceTarget: null,
    };
  }

  // ---------------------------------------------------------------------------
  // Prompt Builders & Deterministic Option Shuffling / Unshuffling
  // ---------------------------------------------------------------------------

  function buildContextTag(snapshot) {
    const life = snapshot.life || {};
    const card = snapshot.card || {};
    if (life.inAfterlife) {
      const realm = life.realmName || "Hậu kiếp";
      const ry = life.realmYear != null ? `Năm thứ ${life.realmYear}` : "Hậu kiếp";
      return `${ry}/${realm}`;
    }
    const year = card.kickerYear ?? life.year;
    const era = eraForYear(year) || "Đời thường";
    const territory = life.territory || "Đời thường";
    return `${era}/${territory}`;
  }

  function formatCardProse(card) {
    const title = normalizeWhitespace(card?.title || "");
    const text = normalizeWhitespace(card?.fullText || card?.text || "");
    if (title && text) {
      const sep = /[.!?…]$/.test(title) ? " " : ". ";
      return `${title}${sep}${text}`;
    }
    return title || text || "Tình huống trong C'est la vie";
  }

  function buildPolicyStateText(snapshot, settings) {
    const ctxTag = buildContextTag(snapshot);
    const prose = formatCardProse(snapshot.card);
    const goal = getPersonaGoal(settings);
    return nfc(`Bối cảnh (${ctxTag}): ${prose}\nMục tiêu: ${goal}`);
  }

  function buildPolicyRequest(snapshot, settings, policyModel) {
    const card = snapshot?.card;
    if (!card || !Array.isArray(card.choices)) {
      return { playable: false, reason: "no_card" };
    }
    const clickable = card.choices.filter((c) => !c.disabled);
    if (clickable.length === 0) {
      return { playable: false, reason: "all_disabled" };
    }

    const stateText = buildPolicyStateText(snapshot, settings);

    // Laya 'choice' heads require >= 2 criteria; single-choice cards (e.g. Judgment proceed)
    // resolve deterministically without sending an invalid 1-option request to /v1/systemone.
    if (clickable.length === 1) {
      const only = clickable[0];
      return {
        playable: true,
        singleChoice: true,
        stateText,
        slotToChoiceIndex: { opt_a: only.index },
        choiceIndexToOptKey: { [only.index]: "opt_a" },
        questions: {
          action: {
            type: "choice",
            instructions: CLV_POLICY_INSTRUCTIONS,
            criteria: { opt_a: nfc(only.label) },
          },
        },
        payload: null,
      };
    }

    const shouldShuffle = settings?.shuffleOptions !== false;
    const ordered = shouldShuffle
      ? deterministicShuffle(clickable, card.fingerprint + "|" + (settings?.personaId || ""))
      : clickable.slice();

    const criteria = {};
    const slotToChoiceIndex = {};
    const choiceIndexToOptKey = {};
    for (let slot = 0; slot < ordered.length; slot++) {
      const key = optKeyForSlot(slot);
      const ch = ordered[slot];
      criteria[key] = nfc(ch.label || `Lựa chọn ${ch.index + 1}`);
      slotToChoiceIndex[key] = ch.index;
      choiceIndexToOptKey[ch.index] = key;
    }

    const questions = {
      action: {
        type: "choice",
        instructions: CLV_POLICY_INSTRUCTIONS,
        criteria,
      },
    };

    const minConf = Number(settings?.minConfidence);
    const payload = {
      model: policyModel || "multilingual",
      lang: "vi",
      state: stateText,
      questions,
    };
    if (Number.isFinite(minConf) && minConf > 0 && minConf <= 1) {
      payload.min_confidence = Number(minConf.toFixed(2));
    }

    return {
      playable: true,
      singleChoice: false,
      stateText,
      slotToChoiceIndex,
      choiceIndexToOptKey,
      questions,
      payload,
    };
  }

  function buildJudgeStateText(card, choice) {
    const prose = formatCardProse(card);
    const label = normalizeWhitespace(choice?.label || "");
    return nfc(`Bối cảnh: ${prose}\nLựa chọn của người chơi: ${label}`);
  }

  function buildJudgeRequest(snapshot, judgeModel) {
    const card = snapshot?.card;
    if (!card || !Array.isArray(card.choices) || card.choices.length === 0) {
      return null;
    }
    const states = [];
    const choiceIndices = [];
    for (const ch of card.choices) {
      if (!ch.label) continue;
      states.push(buildJudgeStateText(card, ch));
      choiceIndices.push(ch.index);
    }
    if (states.length === 0) return null;
    return {
      choiceIndices,
      states,
      payload: {
        model: judgeModel || "multilingual",
        lang: "vi",
        states,
        questions: CLV_JUDGE_QUESTIONS,
      },
    };
  }

  function mapPolicyResponse(apiResponse, policyReq, card, minConfidence, inferenceMs) {
    const threshold = Number.isFinite(Number(minConfidence)) ? Number(minConfidence) : 0;

    if (policyReq.singleChoice) {
      const onlyIdx = policyReq.slotToChoiceIndex.opt_a;
      const ranked = card.choices.map((ch) => ({
        choiceIndex: ch.index,
        optKey: policyReq.choiceIndexToOptKey[ch.index] || null,
        label: ch.label,
        prob: ch.index === onlyIdx ? 1.0 : null,
        disabled: ch.disabled,
        riskLevel: ch.riskLevel,
        riskHint: ch.riskHint,
        statHints: ch.statHints,
      }));
      ranked.sort((a, b) => (b.prob ?? -1) - (a.prob ?? -1));
      return {
        topChoiceIndex: onlyIdx,
        topOptKey: "opt_a",
        answerConfidence: 1.0,
        entropyConfidence: 1.0,
        abstained: false,
        abstentionThreshold: threshold,
        ranked,
        byChoiceIndex: Object.fromEntries(ranked.map((r) => [r.choiceIndex, r])),
        inferenceMs: 0,
        singleChoice: true,
        modelUsed: "deterministic-single",
      };
    }

    const ans = apiResponse?.answers?.action;
    if (!ans) {
      throw new Error("Phản hồi Laya thiếu trường answers.action");
    }

    const rawProbs = ans.probabilities || {};
    const probByChoiceIndex = {};
    for (const [optKey, choiceIndex] of Object.entries(policyReq.slotToChoiceIndex)) {
      const p = Number(rawProbs[optKey]);
      probByChoiceIndex[choiceIndex] = Number.isFinite(p) ? p : 0;
    }

    const ranked = card.choices.map((ch) => {
      const hasProb = Object.prototype.hasOwnProperty.call(probByChoiceIndex, ch.index) && !ch.disabled;
      return {
        choiceIndex: ch.index,
        optKey: policyReq.choiceIndexToOptKey[ch.index] || null,
        label: ch.label,
        prob: hasProb ? probByChoiceIndex[ch.index] : null,
        disabled: ch.disabled,
        riskLevel: ch.riskLevel,
        riskHint: ch.riskHint,
        statHints: ch.statHints,
      };
    });

    ranked.sort((a, b) => {
      if (a.disabled !== b.disabled) return a.disabled ? 1 : -1;
      return (b.prob ?? -1) - (a.prob ?? -1);
    });

    let topOptKey = ans.choice;
    let topChoiceIndex =
      topOptKey && Object.prototype.hasOwnProperty.call(policyReq.slotToChoiceIndex, topOptKey)
        ? policyReq.slotToChoiceIndex[topOptKey]
        : null;

    // Never allow a disabled choice to be selected even if response was unexpected.
    const topChoiceObj = card.choices.find((c) => c.index === topChoiceIndex);
    if (!topChoiceObj || topChoiceObj.disabled) {
      const firstClickable = ranked.find((r) => !r.disabled);
      topChoiceIndex = firstClickable ? firstClickable.choiceIndex : null;
      topOptKey = firstClickable ? firstClickable.optKey : null;
    }

    const answerConfidence = Number.isFinite(Number(ans.answer_confidence))
      ? Number(ans.answer_confidence)
      : topChoiceIndex !== null
        ? Number(probByChoiceIndex[topChoiceIndex] ?? 0)
        : 0;
    const entropyConfidence = Number.isFinite(Number(ans.confidence))
      ? Number(ans.confidence)
      : answerConfidence;

    const abstained =
      ans.abstention === "abstained" ||
      ans.low_confidence === true ||
      (threshold > 0 && answerConfidence < threshold);

    const routingModel = apiResponse?.routing?.adapter
      ? `${apiResponse.routing.model}:${apiResponse.routing.adapter}`
      : apiResponse?.routing?.model || apiResponse?.model || "";

    return {
      topChoiceIndex,
      topOptKey,
      answerConfidence,
      entropyConfidence,
      abstained,
      abstentionThreshold: ans.abstention_threshold ?? threshold,
      ranked,
      byChoiceIndex: Object.fromEntries(ranked.map((r) => [r.choiceIndex, r])),
      inferenceMs: Number.isFinite(Number(inferenceMs)) ? Number(inferenceMs) : null,
      singleChoice: false,
      modelUsed: routingModel,
    };
  }

  function mapJudgeBatchResponse(apiResponse, choiceIndices) {
    const results = Array.isArray(apiResponse?.results) ? apiResponse.results : [];
    const byChoiceIndex = {};
    for (let i = 0; i < Math.min(results.length, choiceIndices.length); i++) {
      const idx = choiceIndices[i];
      const answers = results[i]?.answers || {};
      const deedAns = answers.deed || {};
      const riskAns = answers.risk || {};
      const darkAns = answers.dark_heat || {};

      const deedKey = deedAns.choice || "doi_thuong";
      const deedMeta = DEED_META[deedKey] || { label: deedKey, tone: "neutral" };
      const deedConf = Number(deedAns.answer_confidence ?? deedAns.confidence ?? 0);

      const riskScore = Number(riskAns.score ?? 0);
      const riskBucket = Math.min(3, Math.max(0, Math.round(riskScore)));
      const riskMeta = RISK_META[riskBucket] || RISK_META[0];

      const darkHeatProb = Number(darkAns.noul ?? 0);
      const isDarkHeat = darkHeatProb >= 0.5;

      byChoiceIndex[idx] = {
        choiceIndex: idx,
        deed: deedKey,
        deedLabel: deedMeta.label,
        deedTone: deedMeta.tone,
        deedConf,
        riskScore,
        riskBucket,
        riskKey: riskMeta.key,
        riskLabel: riskMeta.label,
        riskTone: riskMeta.tone,
        darkHeatProb,
        isDarkHeat,
      };
    }
    return byChoiceIndex;
  }

  // ---------------------------------------------------------------------------
  // Dataset Exporters (Exact laya_train_worker.py JSONL + UTF-8 BOM CSV)
  // ---------------------------------------------------------------------------

  function buildFeedbackPayload(record, datasetName) {
    if (!record || !record.state || !record.questions || !record.chosenOptKey) {
      return null;
    }
    const criteria = record.questions?.action?.criteria;
    if (!criteria || !Object.prototype.hasOwnProperty.call(criteria, record.chosenOptKey)) {
      return null;
    }
    if (Object.keys(criteria).length < 2) {
      return null;
    }
    return {
      state: nfc(record.state),
      questions: record.questions,
      labels: { action: record.chosenOptKey },
      dataset: String(datasetName || DEFAULT_SETTINGS.feedbackDataset)
        .replace(/[^A-Za-z0-9_-]+/g, "_")
        .slice(0, 64) || "clv_copilot_feedback",
    };
  }

  function exportSessionJsonl(records) {
    const lines = [];
    for (const rec of records || []) {
      const criteria = rec?.questions?.action?.criteria;
      const chosenKey = rec?.chosenOptKey;
      if (!rec?.state || !criteria || typeof criteria !== "object") continue;
      if (Object.keys(criteria).length < 2) continue;
      if (!chosenKey || !Object.prototype.hasOwnProperty.call(criteria, chosenKey)) continue;

      const row = {
        state: nfc(rec.state),
        questions: rec.questions,
        expected: { action: chosenKey },
        labels: { action: chosenKey },
      };
      lines.push(JSON.stringify(row));
    }
    return lines.join("\n") + (lines.length ? "\n" : "");
  }

  function csvEscape(val) {
    const str = nfc(val === null || val === undefined ? "" : String(val));
    if (/[",\r\n]/.test(str)) {
      return '"' + str.replace(/"/g, '""') + '"';
    }
    return str;
  }

  function exportSessionCsv(records) {
    // UTF-8 BOM so Microsoft Excel preserves Vietnamese diacritics cleanly.
    // Leading columns (state, deed, risk, dark_heat) are also directly compatible with CLV-Judge training!
    const headers = [
      "state",
      "deed",
      "risk",
      "dark_heat",
      "policy_state",
      "policy_choice",
      "chosen_label",
      "confidence",
      "abstained",
      "source",
      "timestamp",
    ];
    const rows = [headers.join(",")];
    for (const rec of records || []) {
      const judgeState = rec.judgeState || rec.state || "";
      const row = [
        judgeState,
        rec.deed || "doi_thuong",
        rec.riskBucket !== null && rec.riskBucket !== undefined ? rec.riskBucket : 0,
        rec.isDarkHeat ? "true" : "false",
        rec.state || "",
        rec.chosenOptKey || "",
        rec.chosenLabel || "",
        rec.confidence !== null && rec.confidence !== undefined ? Number(rec.confidence).toFixed(4) : "",
        rec.abstained ? "true" : "false",
        rec.source || "policy",
        rec.timestamp || "",
      ];
      rows.push(row.map(csvEscape).join(","));
    }
    return "\uFEFF" + rows.join("\r\n") + "\r\n";
  }

  const CLVLayaCore = Object.freeze({
    DEFAULT_SERVER_URL,
    DEFAULT_SETTINGS,
    PERSONA_PRESETS,
    DEED_META,
    RISK_META,
    CLV_POLICY_INSTRUCTIONS,
    CLV_JUDGE_QUESTIONS,
    nfc,
    normalizeWhitespace,
    normalizeServerUrl,
    getPersonaGoal,
    optKeyForSlot,
    fnv1a32,
    deterministicShuffle,
    normalizeModelCatalog,
    resolveModels,
    eraForYear,
    isLiveElement,
    extractCleanText,
    extractLifeMetadata,
    extractDecisionCard,
    extractGameSnapshot,
    buildContextTag,
    formatCardProse,
    buildPolicyStateText,
    buildPolicyRequest,
    buildJudgeStateText,
    buildJudgeRequest,
    mapPolicyResponse,
    mapJudgeBatchResponse,
    buildFeedbackPayload,
    exportSessionJsonl,
    exportSessionCsv,
  });

  if (root && typeof root === "object") {
    root.CLVLayaCore = CLVLayaCore;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = CLVLayaCore;
  }
})(typeof globalThis !== "undefined" ? globalThis : typeof self !== "undefined" ? self : this);
