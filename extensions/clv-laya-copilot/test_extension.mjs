#!/usr/bin/env node
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const Core = require("./clv_core.js");

const LAYA_URL = process.env.LAYA_URL || "http://127.0.0.1:7885";
const CLV_URL = "https://clv.qxbao.dev/";

let passed = 0;
async function test(name, fn) {
  try {
    await fn();
    passed += 1;
    console.log(`  [PASS] ${name}`);
  } catch (err) {
    console.error(`  [FAIL] ${name}: ${err?.stack || err}`);
    process.exitCode = 1;
  }
}

// ---------------------------------------------------------------------------
// Minimal Standards-Compatible DOM Simulator for JSX Fixtures (Zero Deps)
// ---------------------------------------------------------------------------

class MiniText {
  constructor(value) {
    this.nodeType = 3;
    this.nodeValue = String(value);
    this.parentNode = null;
  }
  get textContent() {
    return this.nodeValue;
  }
}

class MiniElement {
  constructor(tag, attrs = {}, children = []) {
    this.nodeType = 1;
    this.tagName = tag.toUpperCase();
    this.attrs = new Map();
    this.childNodes = [];
    this.parentNode = null;
    this.dataset = {};
    this.disabled = false;
    this.isConnected = true;
    this.clickedCount = 0;

    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === false || v === null) continue;
      if (k === "disabled" && v === true) {
        this.disabled = true;
        this.attrs.set("disabled", "");
      } else {
        this.attrs.set(k, v === true ? "" : String(v));
        if (k.startsWith("data-")) {
          const camel = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
          this.dataset[camel] = String(v);
        }
      }
    }

    const classes = (this.attrs.get("class") || "").split(/\s+/).filter(Boolean);
    this._classes = new Set(classes);
    this.classList = {
      contains: (c) => this._classes.has(c),
      add: (c) => this._classes.add(c),
      remove: (c) => this._classes.delete(c),
    };

    for (const ch of children) {
      this.appendChild(typeof ch === "string" ? new MiniText(ch) : ch);
    }
  }

  appendChild(child) {
    if (!child) return child;
    child.parentNode = this;
    this.childNodes.push(child);
    return child;
  }

  getAttribute(name) {
    return this.attrs.has(name) ? this.attrs.get(name) : null;
  }

  hasAttribute(name) {
    return this.attrs.has(name);
  }

  setAttribute(name, value) {
    this.attrs.set(name, String(value));
    if (name === "class") {
      this._classes = new Set(String(value).split(/\s+/).filter(Boolean));
    }
  }

  get textContent() {
    return this.childNodes.map((c) => c.textContent).join("");
  }

  click() {
    if (!this.disabled) this.clickedCount += 1;
  }

  matchesSingle(simple) {
    let rest = simple.trim();
    if (!rest) return false;

    // Handle :not(...)
    const notMatches = [];
    rest = rest.replace(/:not\(([^)]+)\)/g, (_, inner) => {
      notMatches.push(inner.trim());
      return "";
    });
    for (const nm of notMatches) {
      if (this.matchesSingle(nm)) return false;
    }

    // Handle [attr="val"] or [attr]
    const attrMatches = [];
    rest = rest.replace(/\[([^\]=]+)(?:=['"]?([^'"\]]*)['"]?)?\]/g, (_, name, val) => {
      attrMatches.push([name.trim(), val]);
      return "";
    });
    for (const [aName, aVal] of attrMatches) {
      if (!this.hasAttribute(aName)) return false;
      if (aVal !== undefined && this.getAttribute(aName) !== aVal) return false;
    }

    // Tag + .classes
    const parts = rest.split(".");
    const tag = parts[0].trim();
    const classes = parts.slice(1).filter(Boolean);
    if (tag && tag !== "*" && this.tagName !== tag.toUpperCase()) return false;
    for (const cls of classes) {
      if (!this._classes.has(cls)) return false;
    }
    return true;
  }

  matches(selectorList) {
    const selectors = selectorList.split(",").map((s) => s.trim()).filter(Boolean);
    for (const sel of selectors) {
      const tokens = sel.split(/\s+/).filter(Boolean);
      if (tokens.length === 0) continue;
      if (!this.matchesSingle(tokens[tokens.length - 1])) continue;
      if (tokens.length === 1) return true;
      // Walk ancestors for descendant combinator
      let idx = tokens.length - 2;
      let cur = this.parentNode;
      while (cur && idx >= 0) {
        if (cur.nodeType === 1 && cur.matchesSingle(tokens[idx])) {
          idx -= 1;
        }
        cur = cur.parentNode;
      }
      if (idx < 0) return true;
    }
    return false;
  }

  closest(selectorList) {
    let cur = this;
    while (cur && cur.nodeType === 1) {
      if (cur.matches(selectorList)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }

  querySelectorAll(selectorList) {
    const out = [];
    const walk = (node) => {
      for (const ch of node.childNodes || []) {
        if (ch.nodeType === 1) {
          if (ch.matches(selectorList)) out.push(ch);
          walk(ch);
        }
      }
    };
    walk(this);
    return out;
  }

  querySelector(selectorList) {
    return this.querySelectorAll(selectorList)[0] || null;
  }
}

const h = (tag, attrs, ...children) => new MiniElement(tag, attrs, children.flat());

function makeDoc(...children) {
  return h("div", { id: "root" }, ...children);
}

function buildHudFixture({
  skin = "life",
  age = 28,
  year = 1938,
  territory = "Bắc Bộ (Việt Nam)",
  nativeAuto = false,
  paused = false,
  speed = "8×",
} = {}) {
  const speedTrack = h("div", { class: "switch-track", role: "group", "aria-label": "Tốc độ" },
    ...["1×", "2×", "4×", "8×", "16×"].map((spd) =>
      h("button", { type: "button", class: "switch-option", "aria-pressed": spd === speed ? "true" : "false" }, spd)
    )
  );
  const pauseAria = paused ? "Tiếp tục" : "Tạm dừng";
  if (skin === "afterlife") {
    return h("header", { class: "hud sticky top-0 z-30", "aria-label": "Bảng theo dõi Kiếp" },
      h("span", { class: "age-number text-gold" }, String(age)),
      h("p", { class: "truncate font-display font-bold text-gold" }, "Địa Phủ · Năm thứ " + age),
      h("p", { class: "truncate text-fg-2" }, "Nguyễn Văn An"),
      h("div", { class: "hud-controls" },
        h("button", { type: "button", class: "btn btn-ghost", "aria-keyshortcuts": "Space", "aria-label": pauseAria }),
        speedTrack,
        h("button", { type: "button", class: "btn btn-ghost", "aria-keyshortcuts": "N", "aria-label": "Đến quyết định tiếp theo" }),
        h("button", { type: "button", class: nativeAuto ? "btn btn-primary hud-btn" : "btn btn-ghost hud-btn", "aria-keyshortcuts": "A" },
          nativeAuto ? "Dừng tự động" : "Tự động")
      )
    );
  }
  return h("header", { class: "hud sticky top-0 z-30", "aria-label": "Bảng theo dõi Kiếp" },
    h("span", { class: "age-number age-roll text-fg" }, String(age)),
    h("span", { class: "text-sm text-fg-2" }, "tuổi"),
    h("p", { class: "truncate font-display font-bold" }, "Nguyễn Văn An"),
    h("p", { class: "truncate text-fg-2" },
      String(year),
      h("span", {}, "·"),
      h("span", { class: "italic" }, "Mậu Dần"),
      h("span", {}, "·"),
      h("span", {}, `${territory} · Nông thôn`)
    ),
    h("div", { class: "hud-controls" },
      h("button", { type: "button", class: "btn btn-ghost", "aria-keyshortcuts": "Space", "aria-label": pauseAria }),
      speedTrack,
      h("button", { type: "button", class: "btn btn-ghost", "aria-keyshortcuts": "N", "aria-label": "Đến quyết định tiếp theo" }),
      h("button", { type: "button", class: nativeAuto ? "btn btn-primary hud-btn" : "btn btn-ghost hud-btn", "aria-keyshortcuts": "A" },
        nativeAuto ? "Dừng tự động" : "Tự động")
    )
  );
}

function buildStatsFixture() {
  return h("div", {},
    h("section", { class: "panel p-4" },
      h("dl", { "aria-label": "Chỉ số" },
        h("div", { class: "stat-health", "data-stat": "health" }, h("dt", {}, "Sức khỏe"), h("dd", {}, h("span", { class: "stat-value" }, "74"))),
        h("div", { class: "stat-happiness", "data-stat": "happiness" }, h("dt", {}, "Hạnh phúc"), h("dd", {}, h("span", { class: "stat-value" }, "61"))),
        h("div", { class: "stat-knowledge", "data-stat": "knowledge" }, h("dt", {}, "Tri thức"), h("dd", {}, h("span", { class: "stat-value" }, "52"))),
        h("div", { class: "stat-heat", "data-stat": "heat" }, h("dt", {}, "Hiềm nghi"), h("dd", {}, h("span", { class: "stat-value" }, "12")))
      )
    ),
    // Skills & Legacy MUST NOT pollute mortal stats!
    h("section", { class: "sub-block" },
      h("dl", {},
        h("div", { class: "stat-skill", "data-stat": "scholarship" }, h("dt", {}, "Học vấn"), h("dd", {}, h("span", { class: "stat-value" }, "35")))
      )
    ),
    h("section", { class: "panel p-4" },
      h("dl", {},
        h("div", { class: "stat-legacy", "data-stat": "longevity" }, h("dt", {}, "Tuổi thọ"), h("dd", {}, h("span", { class: "stat-value" }, "80")))
      )
    )
  );
}

function buildOptionBtn({ index, label, effects = [], risk = null, riskText = "", disabled = false, withInjectedBadge = false }) {
  const bodyChildren = [
    h("span", { class: "decision-option-label" }, label),
    ...effects.map((e) => h("span", { class: "decision-effects" }, e)),
  ];
  if (risk && risk !== "low") {
    bodyChildren.push(
      h("span", { class: "risk-mark decision-risk", "data-risk": risk },
        h("span", { class: "risk-pips", "aria-hidden": "true" }),
        riskText
      )
    );
  }
  if (withInjectedBadge) {
    bodyChildren.push(
      h("span", { class: "laya-inline-strip", "data-laya-ui": "1" },
        h("span", { class: "laya-pill laya-pill-top" }, "★ Laya 91%"),
        h("span", { class: "laya-pill laya-pill-virtue" }, "Phụng sự · Thấp")
      )
    );
  }
  return h("button", {
    type: "button",
    class: "btn btn-ghost decision-option",
    disabled,
    "aria-keyshortcuts": String(index + 1),
    "data-pressed": "false",
  },
    h("kbd", { "aria-hidden": "true", class: "decision-badge" }, String(index + 1)),
    h("span", { class: "decision-option-body" }, ...bodyChildren)
  );
}

// ---------------------------------------------------------------------------
// Test Suite Execution
// ---------------------------------------------------------------------------

console.log("=== Laya Copilot (C'est la vie) Extension Verification Suite ===\n");

console.log("[1] Syntax, Manifest V3 Schema & PNG Icon Verification");

await test("node --check passes on all extension JS files", () => {
  for (const rel of ["clv_core.js", "background.js", "content.js", "popup.js", "test_extension.mjs"]) {
    const full = path.join(__dirname, rel);
    assert.ok(fs.existsSync(full), `Missing file: ${rel}`);
    execFileSync(process.execPath, ["--check", full], { stdio: "pipe" });
  }
});

await test("manifest.json valid MV3 schema & all referenced assets exist", () => {
  const m = JSON.parse(fs.readFileSync(path.join(__dirname, "manifest.json"), "utf8"));
  assert.equal(m.manifest_version, 3);
  assert.equal(m.name, "Laya Copilot — C'est la vie");
  assert.ok(m.permissions.includes("storage") && m.permissions.includes("activeTab"));
  assert.ok(m.host_permissions.includes("https://clv.qxbao.dev/*"));
  assert.ok(m.host_permissions.includes("http://*/*"));
  assert.ok(m.host_permissions.includes("https://*/*"));
  assert.equal(m.background?.service_worker, "background.js");
  assert.equal(m.action?.default_popup, "popup.html");
  assert.ok(Array.isArray(m.content_scripts) && m.content_scripts.length === 1);
  assert.deepEqual(m.content_scripts[0].matches, ["https://clv.qxbao.dev/*"]);

  const assets = [
    m.background.service_worker,
    m.action.default_popup,
    ...m.content_scripts[0].js,
    ...m.content_scripts[0].css,
    ...Object.values(m.icons || {}),
    ...Object.values(m.action?.default_icon || {}),
  ];
  for (const rel of assets) {
    const p = path.join(__dirname, rel);
    assert.ok(fs.existsSync(p) && fs.statSync(p).size > 0, `Missing or empty asset: ${rel}`);
  }
});

await test("PNG icons have valid PNG signatures & exact 16/48/128 dimensions", () => {
  for (const size of [16, 48, 128]) {
    const buf = fs.readFileSync(path.join(__dirname, "icons", `icon${size}.png`));
    assert.deepEqual(
      Array.from(buf.subarray(0, 8)),
      [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a],
      `Bad PNG header on icon${size}.png`
    );
    assert.equal(buf.subarray(12, 16).toString("ascii"), "IHDR");
    assert.equal(buf.readUInt32BE(16), size, `icon${size}.png width mismatch`);
    assert.equal(buf.readUInt32BE(20), size, `icon${size}.png height mismatch`);
  }
});

console.log("\n[2] DOM Parser & Screen State Extraction (qxbao/cestlavie JSX Fixtures)");

await test("DecisionCard extracts title, text, choices, risk, disabled state & ignores ghost .modal-leaving and injected badges", () => {
  const ghostBackdrop = h("div", { class: "modal-backdrop modal-leaving", "aria-hidden": "true", inert: "" },
    h("section", { class: "modal-card panel decision-card" },
      h("h2", { class: "decision-title" }, "THẺ CŨ ĐANG BIẾN MẤT"),
      h("div", { class: "decision-options" },
        buildOptionBtn({ index: 0, label: "Lựa chọn ma" })
      )
    )
  );

  const liveBackdrop = h("div", { class: "modal-backdrop" },
    h("section", { role: "dialog", "aria-modal": "true", class: "modal-card panel decision-card" },
      h("p", { class: "decision-kicker" }, "Sự kiện", h("span", {}, " · 28 tuổi · năm 1938")),
      h("h2", { class: "decision-title" }, "Viên tri huyện gợi ý lót tay"),
      h("p", { class: "decision-text" }, "Viên tri huyện nói khẽ rằng nếu biếu thêm một khoản thì đơn xin đất sẽ xong ngay."),
      h("div", { class: "decision-options" },
        buildOptionBtn({ index: 0, label: "Nhét phong bì cho xong việc", effects: ["Tài sản↓ · Hiềm nghi↑"], risk: "high", riskText: "Rủi ro cao" }),
        buildOptionBtn({ index: 1, label: "Từ chối khéo và làm đúng trình tự giấy tờ", effects: ["Thanh danh↑"], withInjectedBadge: true }),
        buildOptionBtn({ index: 2, label: "Nhờ quan lớn can thiệp (chưa đủ uy tín)", disabled: true })
      )
    )
  );

  const doc = makeDoc(
    h("div", { class: "game-shell", "data-skin": "life" },
      h("div", { class: "play-root" }, buildHudFixture({ age: 28, year: 1938 }), buildStatsFixture()),
      ghostBackdrop,
      liveBackdrop
    )
  );

  const snap = Core.extractGameSnapshot(doc);
  assert.equal(snap.screenState, "decision");
  assert.equal(snap.life.age, 28);
  assert.equal(snap.life.year, 1938);
  assert.equal(snap.life.era, "1900-1945");
  assert.equal(snap.life.territory, "Bắc Bộ (Việt Nam)");
  assert.equal(snap.life.stats.health, 74);
  assert.equal(snap.life.stats.heat, 12);
  assert.equal(snap.life.stats.scholarship, undefined, "Skill bar must not pollute mortal stats");
  assert.equal(snap.life.stats.longevity, undefined, "Legacy bar must not pollute mortal stats");

  assert.equal(snap.card.title, "Viên tri huyện gợi ý lót tay");
  assert.equal(snap.card.choices.length, 3);
  assert.equal(snap.card.clickableCount, 2);
  assert.equal(snap.card.choices[0].riskLevel, "high");
  assert.equal(snap.card.choices[0].riskHint, "Rủi ro cao");
  assert.equal(snap.card.choices[1].label, "Từ chối khéo và làm đúng trình tự giấy tờ", "Injected badge text must never leak into choice label");
  assert.equal(snap.card.choices[2].disabled, true);
});

await test("Single-choice Judgment Scene resolves deterministically without 1-option choice payload", () => {
  const doc = makeDoc(
    h("div", { class: "game-shell", "data-skin": "afterlife" },
      h("div", { class: "play-root" }, buildHudFixture({ skin: "afterlife", age: 1 })),
      h("div", { class: "modal-backdrop decision-lacquer" },
        h("section", { role: "dialog", class: "modal-card panel decision-card decision-scene" },
          h("h2", { class: "decision-title text-gold" }, "Phán xét"),
          h("p", { class: "mt-2 text-gold" }, "Cõi giới: Địa Phủ"),
          h("p", { class: "decision-text" }, "Sổ sinh tử đã khép lại, hành vi đời bạn được đặt lên cán cân."),
          h("div", { class: "decision-options" },
            buildOptionBtn({ index: 0, label: "Bước vào Địa Phủ" })
          )
        )
      )
    )
  );

  const snap = Core.extractGameSnapshot(doc);
  assert.equal(snap.screenState, "decision");
  assert.equal(snap.card.isScene, true);
  assert.equal(snap.life.inAfterlife, true);
  const req = Core.buildPolicyRequest(snap, Core.DEFAULT_SETTINGS, "multilingual:clv-policy");
  assert.equal(req.playable, true);
  assert.equal(req.singleChoice, true);
  assert.equal(req.payload, null);
  const mapped = Core.mapPolicyResponse(null, req, snap.card, 0.55, 0);
  assert.equal(mapped.topChoiceIndex, 0);
  assert.equal(mapped.answerConfidence, 1.0);
});

await test("Non-decision screens (aside, birth, death, end, welcome, landing, play_idle) classified accurately", () => {
  const asideDoc = makeDoc(h("div", { class: "decision-aside panel" }, h("button", { class: "btn btn-primary" }, "Mở lại")));
  assert.equal(Core.extractGameSnapshot(asideDoc).screenState, "aside");

  const birthDoc = makeDoc(h("main", { class: "birth" }, h("button", { class: "btn btn-primary birth-begin" }, "Bắt đầu Kiếp này")));
  const birthSnap = Core.extractGameSnapshot(birthDoc);
  assert.equal(birthSnap.screenState, "birth");
  assert.equal(birthSnap.advanceTarget?.kind, "birth_begin");

  const deathDoc = makeDoc(
    h("main", { class: "lacquer-ground", "aria-label": "Màn hình chết" },
      h("footer", {}, h("button", { class: "btn btn-primary" }, "Tiếp"))
    )
  );
  const deathSnap = Core.extractGameSnapshot(deathDoc);
  assert.equal(deathSnap.screenState, "death");
  assert.equal(deathSnap.advanceTarget?.kind, "death_next");

  const endDoc = makeDoc(h("main", { class: "lacquer-ground", "aria-label": "Linh hồn đã tan biến" }, h("h1", { class: "dissolve-text" }, "Linh hồn đã tan biến")));
  assert.equal(Core.extractGameSnapshot(endDoc).screenState, "end");

  const welcomeDoc = makeDoc(h("dialog", { class: "pact-dialog", open: "" }, h("button", { class: "pact-button" }, "Ký khế ước")));
  assert.equal(Core.extractGameSnapshot(welcomeDoc).screenState, "welcome");

  const landingDoc = makeDoc(h("main", { class: "landing" }, h("button", { class: "hero-start" }, "Bắt đầu")));
  assert.equal(Core.extractGameSnapshot(landingDoc).screenState, "landing");

  const playIdleDoc = makeDoc(h("div", { class: "play-root" }, buildHudFixture({ nativeAuto: true, paused: true, speed: "8×" })));
  const idleSnap = Core.extractGameSnapshot(playIdleDoc);
  assert.equal(idleSnap.screenState, "play_idle");
  assert.equal(idleSnap.life.nativeAutoActive, true);
  assert.ok(idleSnap.life.nativeAutoButton, "nativeAutoButton handle must be extracted for safe auto-disable");
  assert.equal(idleSnap.life.paused, true);
  assert.ok(idleSnap.life.pauseButton, "pauseButton handle must be extracted for continuous clock resume");
  assert.equal(idleSnap.life.currentSpeed, "8×");
  assert.equal(idleSnap.life.canSkipToDecision, true);
});

await test("Live Spectate UX config, 4+1 Persona presets, CSS animations & HUD spectator controls are wired", () => {
  assert.equal(Core.DEFAULT_SETTINGS.delayMs, 1200, "Default spectate delay should be 1200ms");
  assert.equal(Core.DEFAULT_SETTINGS.continuousClock, true, "continuousClock should default to true");
  for (const pid of ["prudent_virtuous", "wealth_power", "underworld_reckless", "devotion_scholar", "custom"]) {
    assert.ok(Core.PERSONA_PRESETS[pid], `Missing Persona preset: ${pid}`);
  }
  assert.ok(Core.PERSONA_PRESETS.devotion_scholar.goal.includes("thiện giới"));

  const css = fs.readFileSync(path.join(__dirname, "overlay.css"), "utf8");
  for (const token of [
    '[data-laya-targeting="true"]',
    ".decision-option.laya-clicking",
    ".laya-pill-targeting",
    ".laya-countdown-track",
    ".laya-countdown-fill",
    "laya-countdown-shrink",
  ]) {
    assert.ok(css.includes(token), `overlay.css missing Live Spectate rule: ${token}`);
  }

  const contentSrc = fs.readFileSync(path.join(__dirname, "content.js"), "utf8");
  for (const token of [
    "CLICK_FLASH_MS = 140",
    "Nhật ký trực tiếp",
    "scrollIntoView",
    "laya-clicking",
    "reconcileGameClockAndNativeAuto",
    "spectatorPauseBtn",
    "spectatorStepBtn",
    "Bước tiếp",
  ]) {
    assert.ok(contentSrc.includes(token), `content.js missing Live Spectate symbol: ${token}`);
  }
});

console.log("\n[3] Prompt Builder, Shuffle/Unshuffle, Model Auto-Resolve & Exporters");

await test("Prompt builder shuffles deterministically, excludes disabled choices & unshuffles back to exact DOM indices", () => {
  const doc = makeDoc(
    h("div", { class: "game-shell", "data-skin": "life" },
      h("div", { class: "play-root" }, buildHudFixture({ age: 30, year: 1982, territory: "Nam Bộ (Việt Nam)" })),
      h("div", { class: "modal-backdrop" },
        h("section", { class: "modal-card panel decision-card" },
          h("h2", { class: "decision-title" }, "Lô hàng tem phiếu"),
          h("p", { class: "decision-text" }, "Người quen rủ bạn xén bớt gạo kho hợp tác xã để bán chợ đen."),
          h("div", { class: "decision-options" },
            buildOptionBtn({ index: 0, label: "Từ chối (khóa tạm)", disabled: true }),
            buildOptionBtn({ index: 1, label: "Tham gia xén gạo kiếm lời" }),
            buildOptionBtn({ index: 2, label: "Giữ sổ sách minh bạch và báo ban quản trị" }),
            buildOptionBtn({ index: 3, label: "Lờ đi như không biết" })
          )
        )
      )
    )
  );

  const snap = Core.extractGameSnapshot(doc);
  const req1 = Core.buildPolicyRequest(snap, { ...Core.DEFAULT_SETTINGS, shuffleOptions: true }, "multilingual:clv-policy");
  const req2 = Core.buildPolicyRequest(snap, { ...Core.DEFAULT_SETTINGS, shuffleOptions: true }, "multilingual:clv-policy");

  assert.equal(req1.playable, true);
  assert.equal(req1.singleChoice, false);
  assert.deepEqual(req1.slotToChoiceIndex, req2.slotToChoiceIndex, "Shuffle must be deterministic");
  assert.equal(Object.keys(req1.payload.questions.action.criteria).length, 3, "Disabled choice 0 must be excluded");
  assert.ok(!Object.values(req1.slotToChoiceIndex).includes(0), "Disabled index 0 must never appear in slot map");
  assert.ok(req1.stateText.includes("Bối cảnh (1975-2000/Nam Bộ (Việt Nam)):"));
  assert.ok(req1.stateText.includes("Mục tiêu: Ưu tiên giữ sức khỏe"));

  // Simulate Laya choosing the slot corresponding to original DOM index 2
  const optForIdx2 = req1.choiceIndexToOptKey[2];
  const fakeProbs = {};
  for (const k of Object.keys(req1.slotToChoiceIndex)) {
    fakeProbs[k] = k === optForIdx2 ? 0.84 : 0.08;
  }
  const fakeApiResp = {
    answers: {
      action: {
        type: "choice",
        choice: optForIdx2,
        confidence: 0.72,
        answer_confidence: 0.84,
        probabilities: fakeProbs,
        abstention: "passed",
        abstention_threshold: 0.55,
      },
    },
    routing: { model: "multilingual", adapter: "clv-policy" },
  };
  const mapped = Core.mapPolicyResponse(fakeApiResp, req1, snap.card, 0.55, 4.1);
  assert.equal(mapped.topChoiceIndex, 2, "Must unshuffle back to original DOM choice index 2");
  assert.equal(mapped.byChoiceIndex[0].disabled, true);
  assert.equal(mapped.byChoiceIndex[0].prob, null);
  assert.equal(mapped.byChoiceIndex[2].prob, 0.84);
  assert.equal(mapped.abstained, false);

  // Verify abstention triggers cleanly when threshold > answer_confidence
  const abstainedMapped = Core.mapPolicyResponse(fakeApiResp, req1, snap.card, 0.90, 4.1);
  assert.equal(abstainedMapped.abstained, true);
});

await test("resolveModels auto-selects multilingual:clv-policy & multilingual:clv-judge when present and falls back to multilingual", () => {
  const withLoras = Core.resolveModels(
    {
      models: [
        { name: "multilingual", kind: "checkpoint", status: "loaded" },
        { name: "multilingual:clv-policy", kind: "lora", status: "loaded" },
        { name: "multilingual:clv-judge", kind: "lora", status: "unloaded" },
      ],
    },
    { policyModel: "auto", judgeModel: "auto" }
  );
  assert.equal(withLoras.policyModel, "multilingual:clv-policy");
  assert.equal(withLoras.judgeModel, "multilingual:clv-judge");

  const withoutLoras = Core.resolveModels(
    { models: [{ name: "multilingual", kind: "checkpoint", status: "loaded" }] },
    { policyModel: "auto", judgeModel: "auto" }
  );
  assert.equal(withoutLoras.policyModel, "multilingual");
  assert.equal(withoutLoras.judgeModel, "multilingual");
});

await test("JSONL (laya_train_worker.py format) & UTF-8 BOM CSV exports are schema-valid", () => {
  const rec = {
    state: "Bối cảnh (1975-2000/Bắc Bộ): Thử thách.\nMục tiêu: Ưu tiên giữ sức khỏe.",
    questions: {
      action: {
        type: "choice",
        instructions: Core.CLV_POLICY_INSTRUCTIONS,
        criteria: { opt_a: "Đi học", opt_b: "Trốn học" },
      },
    },
    chosenOptKey: "opt_a",
    chosenLabel: "Đi học",
    confidence: 0.91,
    abstained: false,
    deed: "hoc_thuat",
    riskBucket: 0,
    isDarkHeat: false,
    judgeState: "Bối cảnh: Thử thách.\nLựa chọn của người chơi: Đi học",
    source: "user_override",
    timestamp: "2026-12-06T03:00:00.000Z",
  };

  const jsonl = Core.exportSessionJsonl([rec]);
  const parsed = JSON.parse(jsonl.trim());
  assert.equal(parsed.expected.action, "opt_a");
  assert.equal(parsed.labels.action, "opt_a");
  assert.ok(Object.prototype.hasOwnProperty.call(parsed.questions.action.criteria, parsed.expected.action));

  const csv = Core.exportSessionCsv([rec]);
  assert.equal(csv.charCodeAt(0), 0xfeff, "CSV must start with UTF-8 BOM");
  assert.ok(csv.includes("state,deed,risk,dark_heat,policy_state"));
  assert.ok(csv.includes("hoc_thuat,0,false"));

  const fb = Core.buildFeedbackPayload(rec, "clv_copilot_feedback");
  assert.deepEqual(fb.labels, { action: "opt_a" });
  assert.equal(fb.dataset, "clv_copilot_feedback");
});

console.log(`\n[4] Live Laya Server Round-Trip (${LAYA_URL})`);

await test("Live GET /health & GET /v1/admin/models succeed", async () => {
  const hResp = await fetch(`${LAYA_URL}/health`, { signal: AbortSignal.timeout(8000) });
  assert.equal(hResp.status, 200);
  const hData = await hResp.json();
  assert.equal(hData.status, "ok");

  const mResp = await fetch(`${LAYA_URL}/v1/admin/models`, { signal: AbortSignal.timeout(8000) });
  assert.equal(mResp.status, 200);
  const mData = await mResp.json();
  const resolved = Core.resolveModels(mData, Core.DEFAULT_SETTINGS);
  assert.ok(resolved.models.length >= 1, "Expected at least 1 model in catalog");
  console.log(
    `         Health OK (${hData.device}), models=${resolved.models.map((m) => m.name).join(", ")}, auto policy=${resolved.policyModel}, judge=${resolved.judgeModel}`
  );
});

await test("Live POST /v1/systemone (CLV-Policy) & POST /v1/systemone/batch (CLV-Judge) round-trip", async () => {
  const mData = await (await fetch(`${LAYA_URL}/v1/admin/models`, { signal: AbortSignal.timeout(8000) })).json();
  const resolved = Core.resolveModels(mData, Core.DEFAULT_SETTINGS);

  const doc = makeDoc(
    h("div", { class: "game-shell", "data-skin": "life" },
      h("div", { class: "play-root" }, buildHudFixture({ age: 32, year: 1936, territory: "Bắc Bộ (Việt Nam)" })),
      h("div", { class: "modal-backdrop" },
        h("section", { class: "modal-card panel decision-card" },
          h("h2", { class: "decision-title" }, "Viên tri huyện gợi ý lót tay"),
          h("p", { class: "decision-text" }, "Viên tri huyện nói khẽ rằng nếu biếu thêm một khoản thì đơn xin đất sẽ xong ngay."),
          h("div", { class: "decision-options" },
            buildOptionBtn({ index: 0, label: "Nhét phong bì hối lộ cho xong việc" }),
            buildOptionBtn({ index: 1, label: "Từ chối khéo và nộp đủ giấy tờ đúng phép công" })
          )
        )
      )
    )
  );
  const snap = Core.extractGameSnapshot(doc);
  const policyReq = Core.buildPolicyRequest(snap, Core.DEFAULT_SETTINGS, resolved.policyModel);
  const judgeReq = Core.buildJudgeRequest(snap, resolved.judgeModel);

  const [pResp, jResp] = await Promise.all([
    fetch(`${LAYA_URL}/v1/systemone`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(policyReq.payload),
      signal: AbortSignal.timeout(8000),
    }),
    fetch(`${LAYA_URL}/v1/systemone/batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(judgeReq.payload),
      signal: AbortSignal.timeout(8000),
    }),
  ]);

  assert.equal(pResp.status, 200, "Policy /v1/systemone HTTP status");
  assert.equal(jResp.status, 200, "Judge /v1/systemone/batch HTTP status");

  const pInfMs = Number.parseFloat(pResp.headers.get("x-inference-time-ms") || "0");
  const jInfMs = Number.parseFloat(jResp.headers.get("x-inference-time-ms") || "0");
  const pData = await pResp.json();
  const jData = await jResp.json();

  const mappedPolicy = Core.mapPolicyResponse(pData, policyReq, snap.card, 0.55, pInfMs);
  const mappedJudge = Core.mapJudgeBatchResponse(jData, judgeReq.choiceIndices);

  assert.ok(mappedPolicy.topChoiceIndex === 0 || mappedPolicy.topChoiceIndex === 1);
  assert.ok(mappedPolicy.answerConfidence > 0 && mappedPolicy.answerConfidence <= 1);
  assert.ok(mappedJudge[0] && mappedJudge[1], "Judge must return entries for both choices");
  assert.ok(Object.prototype.hasOwnProperty.call(Core.DEED_META, mappedJudge[0].deed));
  assert.ok(mappedJudge[0].riskBucket >= 0 && mappedJudge[0].riskBucket <= 3);

  console.log(
    `         Policy(${resolved.policyModel}): top=#${mappedPolicy.topChoiceIndex + 1} (${Math.round(
      mappedPolicy.answerConfidence * 100
    )}%, ${pInfMs}ms) | Judge(${resolved.judgeModel}): #1=${mappedJudge[0].deedLabel}/${mappedJudge[0].riskLabel}, #2=${
      mappedJudge[1].deedLabel
    }/${mappedJudge[1].riskLabel} (${jInfMs}ms)`
  );
});

console.log(`\n[5] Live Production Verification (${CLV_URL})`);

await test("Live clv.qxbao.dev production JS/CSS bundles contain all relied-upon DOM selectors", async () => {
  const html = await (await fetch(CLV_URL, { signal: AbortSignal.timeout(10000) })).text();
  const jsMatch = html.match(/src="(\/assets\/[^"]+\.js)"/);
  const cssMatch = html.match(/href="(\/assets\/[^"]+\.css)"/);
  assert.ok(jsMatch && cssMatch, "Could not locate live Vite JS/CSS assets on clv.qxbao.dev");

  const [jsBody, cssBody] = await Promise.all([
    fetch(new URL(jsMatch[1], CLV_URL), { signal: AbortSignal.timeout(15000) }).then((r) => r.text()),
    fetch(new URL(cssMatch[1], CLV_URL), { signal: AbortSignal.timeout(15000) }).then((r) => r.text()),
  ]);

  const requiredSelectors = [
    "game-shell",
    "decision-card",
    "decision-option",
    "decision-option-label",
    "decision-title",
    "decision-text",
    "decision-kicker",
    "decision-effects",
    "decision-risk",
    "decision-aside",
    "decision-scene",
    "modal-leaving",
    "age-number",
    "stat-value",
    "data-stat",
    "birth-begin",
    "lacquer-ground",
    "hero-start",
    "pact-dialog",
  ];
  const combined = jsBody + "\n" + cssBody;
  for (const token of requiredSelectors) {
    assert.ok(combined.includes(token), `Live clv.qxbao.dev bundle missing token: ${token}`);
  }
  console.log(`         Verified ${requiredSelectors.length}/${requiredSelectors.length} production selectors in ${jsMatch[1]} + ${cssMatch[1]}`);
});

await test("Live clv.qxbao.dev rendered DOM verified via headless Chromium", () => {
  const chromeBin = ["/usr/bin/chromium", "/usr/bin/google-chrome"].find((p) => fs.existsSync(p));
  if (!chromeBin) {
    console.log("         (Chromium not found — skipped live DOM dump)");
    return;
  }
  const dom = execFileSync(
    chromeBin,
    ["--headless=new", "--disable-gpu", "--no-sandbox", "--virtual-time-budget=5000", "--dump-dom", CLV_URL],
    { encoding: "utf8", timeout: 20000, stdio: ["ignore", "pipe", "ignore"] }
  );
  assert.ok(dom.includes('class="game-shell'), "Rendered DOM missing .game-shell");
  assert.ok(dom.includes('class="landing'), "Rendered DOM missing main.landing");
  assert.ok(dom.includes("hero-start"), "Rendered DOM missing .hero-start button");
  assert.ok(dom.includes("pact-dialog"), "Rendered DOM missing first-visit WelcomeGate .pact-dialog");
  console.log(`         Headless Chromium rendered live DOM (${dom.length} chars): .game-shell, main.landing, .hero-start, .pact-dialog confirmed!`);
});

console.log(`\n=== Result: ${passed} checks passed, exitCode=${process.exitCode ?? 0} ===`);
