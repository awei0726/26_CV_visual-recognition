"use strict";

const el = id => document.getElementById(id);
const video = el("video");
const canvas = document.createElement("canvas");
const context = canvas.getContext("2d", {alpha: false});
const PREVIEW = 0xffffffff;
const boundaries = [470, 780, 1070, 1240, 1490, 1850, 2340];

let socket, slots, stream, phrase = [], historyRows = [], letterBag = [];
let mode = "guided", phase = "off", seq = 0, connected = false;
let frameHandle, clockHandle, autoTimer, goodFrames = 0, lastSeen = 0;
let inflight = 0, encoding = null, lastSlot = -1, recordStart, duration, sampleText = "";
let saving = false, autoPending = false, restoreMode = "guided", frameClock = null;
let mirrored = true;
let sessionSummary = null;
let lastResultMeta = null;
let smoothBox = null;
let lastBright = null;

const ADAPT_LABELS = {
  idle: "Base 基线",
  collecting: "收集样本",
  adapting: "后台适配中",
  validating: "验证中",
  active: "Few-Shot 已激活",
  fallback: "已保护回退"
};

const training = () => mode === "guided";
const pending = () => ["feedback", "retry"].includes(phase);
const working = () => ["opening", "count", "recording", "processing"].includes(phase);

function send(op, extra = {}) {
  if (socket?.readyState === WebSocket.OPEN)
    socket.send(JSON.stringify({op, seq, ...extra}));
}

function selectMode(next) {
  mode = next;
  seq++;
  inflight = goodFrames = 0;
  lastSeen = 0;
  autoPending = false;
  lastSlot = -1;
  hideOverlays();
  send("mode", {mode});
}

function notice(message = "") {
  el("notice").textContent = message;
  el("notice").hidden = !message;
}

function button(id, icon, text, disabled = false) {
  const node = el(id);
  node.hidden = !text;
  node.disabled = disabled;
  node.textContent = text;
  if (icon) {
    const glyph = document.createElement("span");
    glyph.setAttribute("aria-hidden", "true");
    glyph.textContent = ({camera:"↗", play:"→", next:"→", retryIcon:"↺", close:"×", stop:"■"})[icon];
    node.append(glyph);
  }
}

function status(label, hint, indicator = "") {
  el("badge").className = "badge " + indicator;
  el("cameraStatus").textContent = label;
  el("hint").textContent = hint;
}

function hideOverlays() {
  el("mouthBox").hidden = true;
  el("guideFrame").hidden = true;
  smoothBox = null;
  lastBright = null;
}

function renderAdaptBadge(summary) {
  const pill = el("adaptPill");
  if (!pill) return;
  const state = summary?.adapt_state || (summary?.adapted ? "active" : "idle");
  const shots = summary?.shots ?? 0;
  const minShots = summary?.min_shots ?? 3;
  pill.dataset.state = state;
  if (state === "active") pill.textContent = "Few-Shot 已激活 (" + shots + " 句)";
  else if (state === "collecting") pill.textContent = "收集样本 " + shots + "/" + minShots;
  else if (state === "adapting") pill.textContent = "后台适配中…";
  else if (state === "validating") pill.textContent = "验证 Few-Shot…";
  else if (state === "fallback") pill.textContent = "Base 保护回退";
  else pill.textContent = ADAPT_LABELS[state] || "Base 基线";
}

function setCue(id, level, text) {
  const node = el(id);
  if (!node) return;
  node.className = "cue " + level;
  node.querySelector("b").textContent = text;
}

function renderQuality(msg) {
  const live = !!stream && mode !== "sample" && ["preview", "count", "recording", "free"].includes(phase);
  el("readiness").hidden = !live;
  if (!live) {
    hideOverlays();
    return;
  }
  const q = msg?.quality;
  const issues = new Set(q?.issues || []);
  const face = !!msg?.face;

  // 1. Face & distance cue
  if (!face || issues.has("no_face") || issues.has("no_frame")) setCue("qFace", "bad", "未检测到人脸");
  else if (issues.has("mouth_edge")) setCue("qFace", "bad", "嘴部偏边");
  else if (issues.has("too_far")) setCue("qFace", "warn", "请靠近镜头");
  else if (issues.has("high_res")) setCue("qFace", "warn", "分辨率偏高");
  else setCue("qFace", "ok", "位置佳");

  // 2. Head pose cue
  if (!face) setCue("qPose", "", "角度待检");
  else if (issues.has("yaw")) setCue("qPose", "warn", "请正对镜头");
  else if (issues.has("roll")) setCue("qPose", "warn", "头部略倾");
  else setCue("qPose", "ok", "正脸佳");

  // 3. Lighting & auto-exposure stability cue
  const bright = typeof q?.brightness === "number" ? q.brightness : null;
  const aeJump = bright !== null && lastBright !== null && Math.abs(bright - lastBright) > 18;
  if (bright !== null) lastBright = lastBright === null ? bright : lastBright * 0.7 + bright * 0.3;
  if (!face) setCue("qLight", "", "光线待检");
  else if (issues.has("too_dark")) setCue("qLight", "warn", "偏暗·请补光");
  else if (issues.has("too_bright")) setCue("qLight", "warn", "过曝·避背光");
  else if (issues.has("low_contrast")) setCue("qLight", "warn", "对比偏低");
  else if (aeJump) setCue("qLight", "warn", "光线波动");
  else setCue("qLight", "ok", "光线稳定");

  // 4. Sharpness cue
  if (!face) setCue("qSharp", "", "清晰度待检");
  else if (issues.has("blurry")) setCue("qSharp", "warn", "略模糊·稳住头部");
  else setCue("qSharp", "ok", "清晰");

  // Subtle framing oval guide only in preview when face is missing or misaligned
  const needGuide = phase === "preview" && (!face || issues.has("too_far") || issues.has("mouth_edge"));
  el("guideFrame").hidden = !needGuide;

  // Calm EMA-smoothed live mouth ROI bounding box mapped onto object-fit:contain video rect
  const box = q?.mouth_box;
  const mouthEl = el("mouthBox");
  if (!box || box.length !== 4 || !video.videoWidth || !video.videoHeight) {
    mouthEl.hidden = true;
    smoothBox = null;
    return;
  }
  const film = el("film");
  const cw = film.clientWidth;
  const ch = film.clientHeight;
  if (!cw || !ch) { mouthEl.hidden = true; return; }
  const alpha = phase === "recording" ? 0.25 : 0.4;
  smoothBox = smoothBox
    ? smoothBox.map((v, i) => v * (1 - alpha) + box[i] * alpha)
    : box.slice();
  const scale = Math.min(cw / video.videoWidth, ch / video.videoHeight);
  const drawW = video.videoWidth * scale;
  const drawH = video.videoHeight * scale;
  const offX = (cw - drawW) / 2;
  const offY = (ch - drawH) / 2;
  const [x, y, w, h] = smoothBox;
  const isMirrored = mode !== "sample" && mirrored;
  const mx = isMirrored ? Math.max(0, 1 - x - w) : x;
  mouthEl.style.left = (offX + mx * drawW).toFixed(1) + "px";
  mouthEl.style.top = (offY + y * drawH).toFixed(1) + "px";
  mouthEl.style.width = Math.max(12, w * drawW).toFixed(1) + "px";
  mouthEl.style.height = Math.max(10, h * drawH).toFixed(1) + "px";
  mouthEl.className = "mouthBox" + (phase === "recording" ? " recording" : q?.ok === false ? " warn" : "");
  mouthEl.hidden = false;
}

function showPhase(next) {
  phase = next;
  const sample = mode === "sample";
  const guided = training();
  const busy = working() || saving;
  const paused = !stream && !sample;
  const locked = busy || pending();
  el("guidedArea").hidden = !guided;
  el("freeArea").hidden = guided;
  el("guidedTab").setAttribute("aria-pressed", guided || sample && restoreMode === "guided");
  el("freeTab").setAttribute("aria-pressed", mode === "free" || sample && restoreMode === "free");
  el("guidedTab").disabled = el("freeTab").disabled = saving || pending() || working();
  el("stats").hidden = !guided;
  el("dictionary").hidden = mode !== "free";
  el("prefs").hidden = !guided;
  el("shuffleBtn").disabled = locked || !connected;
  el("tempo").disabled = locked;
  el("auto").disabled = saving;
  el("helpBtn").disabled = el("werHelp").disabled = busy;
  el("mirrorBtn").hidden = !stream || sample;
  el("mirrorBtn").setAttribute("aria-pressed", String(mirrored));
  el("stopBtn").hidden = (paused && phase !== "opening") || phase === "sampleDone";
  el("stopBtn").disabled = saving;
  el("stopBtn").querySelector("span").textContent = sample ? "结束示例" : "关闭镜头";
  el("example").hidden = !paused || !connected || locked;
  el("plate").textContent = sample ? "Fig. 01 · 示例" : stream ? "Live · 彩色" : document.querySelector(".still img") ? "Fig. 01 · 示例" : "GRID";
  el("countdown").hidden = phase !== "count";
  el("timeline").hidden = phase !== "recording";
  if (!stream || sample || !["preview", "count", "recording", "free"].includes(phase)) {
    el("readiness").hidden = true;
    hideOverlays();
  }
  el("freeTitle").textContent = sample ? "示例回放" : "自由识别";
  el("freeInfo").textContent = sample
    ? "播放本机的无声视频，识别结果会在播放结束后保留。"
    : "按下方词表的顺序，每列选一个词，连起来读成一句英文指令。读完停顿一秒。";
  const secondary = (text, icon = "") => button("secondary", icon, text, saving);
  const primary = (text, icon = "", disabled = false) => button("primary", icon, text, disabled || saving);
  secondary("");
  if (!connected) {
    if (socket?.readyState === WebSocket.CONNECTING) primary("正在连接", "", true);
    else primary("重新连接", "retryIcon");
  } else if (saving) primary("正在更新记录", "", true);
  else if (phase === "off") primary("开启摄像头", "camera");
  else if (phase === "opening") primary("正在打开画面", "", true);
  else if (phase === "preview") primary(goodFrames < 2 ? "等待正脸" : "开始跟读", "play", goodFrames < 2);
  else if (phase === "count") primary("取消倒计时", "close");
  else if (phase === "recording") primary("中止跟读", "stop");
  else if (phase === "processing") primary("正在识别", "", true);
  else if (phase === "feedback") {
    secondary("我读错了，重读");
    primary(stream ? "记分并下一句" : "确认记分", "next");
  } else if (phase === "retry") {
    secondary("记为漏识别");
    primary("重新跟读", "retryIcon");
  } else if (phase === "free") primary("结束识别", "stop");
  else if (phase === "sample") primary("结束示例", "stop");
  else if (phase === "sampleDone") {
    secondary("再播一次", "retryIcon");
    primary("返回" + (restoreMode === "guided" ? "练习" : "自由识别"), "next");
  }
  el("undo").disabled = !connected || locked || !historyRows.length;
  el("export").disabled = !historyRows.length || saving;
  el("reset").disabled = locked || !historyRows.length;
}

function choose(array) {
  return array[Math.floor(Math.random() * array.length)];
}

function newPrompt() {
  if (!slots) return;
  const previous = phrase.join(" ");
  do {
    if (!letterBag.length) letterBag = slots[3].slice();
    phrase = slots.map(choose);
    phrase[3] = letterBag.splice(Math.floor(Math.random() * letterBag.length), 1)[0];
  } while (phrase.join(" ") === previous || historyRows.some(row => row.reference === phrase.join(" ")));
  el("promptTitle").textContent = "跟读  /  " + String(historyRows.length + 1).padStart(2, "0");
  el("prompt").replaceChildren(...phrase.map(word => {
    const span = document.createElement("span");
    span.textContent = word;
    return span;
  }));
  resetPrompt();
}

function resetPrompt() {
  lastResultMeta = null;
  el("match").textContent = "";
  el("match").className = "";
  el("latencyTag").hidden = true;
  el("prediction").className = "placeholder";
  el("prediction").textContent = "跟随高亮朗读，结束后查看 Base 与 Few-Shot 对比";
  el("baseCompare").hidden = true;
  el("basePrediction").replaceChildren();
  el("clipDelta").textContent = "";
  for (const word of el("prompt").children) word.className = "";
}

function wordErrors(refWords, hypWords) {
  // Exact Levenshtein distance matching backend edit_distance
  const n = refWords.length, m = hypWords.length;
  const dp = Array.from({length: m + 1}, (_, j) => j);
  for (let i = 1; i <= n; i++) {
    let prev = dp[0];
    dp[0] = i;
    for (let j = 1; j <= m; j++) {
      const temp = dp[j];
      dp[j] = refWords[i - 1] === hypWords[j - 1]
        ? prev
        : 1 + Math.min(prev, dp[j], dp[j - 1]);
      prev = temp;
    }
  }
  return dp[m];
}

function result(msg) {
  const text = msg.text || "";
  const baseText = msg.base_text ?? text;
  const adapted = !!msg.adapted;
  lastResultMeta = msg;

  const words = text ? text.split(" ") : [];
  const baseWords = baseText ? baseText.split(" ") : [];
  const target = el("prediction");
  target.replaceChildren();
  target.className = "";

  el("predTitle").textContent = adapted ? "Few-Shot 识别" : "当前识别（Base）";
  if (typeof msg.latency_ms === "number") {
    el("latencyTag").textContent = Math.round(msg.latency_ms) + " ms";
    el("latencyTag").hidden = false;
  } else {
    el("latencyTag").hidden = true;
  }

  words.forEach((word, i) => {
    const same = phrase[i] === word;
    const baseWrong = baseWords[i] !== phrase[i];
    const fixedByFewShot = adapted && same && baseWrong;
    const item = document.createElement(same ? "span" : "b");
    if (fixedByFewShot) item.className = "fixed";
    item.textContent = word;
    target.append(item, " ");
    if (el("prompt").children[i]) {
      el("prompt").children[i].className = fixedByFewShot ? "fixed" : same ? "done" : "wrong";
    }
  });

  const fsErr = wordErrors(phrase, words);
  const baseErr = wordErrors(phrase, baseWords);
  const fsWer = (fsErr * 100 / phrase.length).toFixed(1);
  const baseWer = (baseErr * 100 / phrase.length).toFixed(1);

  if (adapted) {
    el("match").textContent = "本句 WER " + fsWer + "%（Base " + baseWer + "%）";
    el("match").className = fsErr < baseErr ? "good" : fsErr > 0 ? "warn" : "";
  } else {
    el("match").textContent = "本句 WER " + fsWer + "%（错 " + fsErr + "/" + phrase.length + " 词）";
    el("match").className = fsErr > 0 ? "warn" : "";
  }

  // Render Base model comparison box right below prediction
  const baseEl = el("basePrediction");
  baseEl.replaceChildren();
  baseWords.forEach((word, i) => {
    const same = phrase[i] === word;
    const item = document.createElement(same ? "span" : "b");
    item.textContent = word;
    baseEl.append(item, " ");
  });
  const deltaEl = el("clipDelta");
  if (!adapted) {
    deltaEl.textContent = "Few-Shot 尚未激活（结果同 Base）";
    deltaEl.className = "clipDelta same";
  } else if (fsErr < baseErr) {
    deltaEl.textContent = "Few-Shot 少错 " + (baseErr - fsErr) + " 词";
    deltaEl.className = "clipDelta improved";
  } else if (fsErr > baseErr) {
    deltaEl.textContent = "Base 少错 " + (fsErr - baseErr) + " 词";
    deltaEl.className = "clipDelta regressed";
  } else {
    deltaEl.textContent = "两模型错词数相同";
    deltaEl.className = "clipDelta same";
  }
  el("baseCompare").hidden = false;

  if (msg.adapt_state) {
    renderAdaptBadge({
      ...(sessionSummary || {}),
      adapted,
      shots: msg.shots ?? sessionSummary?.shots ?? 0,
      adapt_state: msg.adapt_state
    });
  }

  status("本句结束", "朗读无误请记分，自动更新总体 WER", "ready");
  showPhase("feedback");
  autoAdvance();
}

function autoAdvance() {
  clearInterval(autoTimer);
  if (phase !== "feedback" || !stream || saving) return;
  if (!el("auto").checked) { showPhase(phase); return; }
  let left = 5;
  const update = () => button("primary", "next", "记分并下一句 " + left);
  update();
  autoTimer = setInterval(() => {
    if (phase !== "feedback" || !el("auto").checked || !stream || saving) clearInterval(autoTimer);
    else if (--left === 0) confirmRow();
    else update();
  }, 1000);
}

function confirmRow() {
  if (!pending() || saving) return;
  clearInterval(autoTimer);
  saving = true;
  send(phase === "retry" ? "miss" : "accept", {label: phrase.join(" ")});
  showPhase(phase);
}

function computeSummary() {
  if (sessionSummary && sessionSummary.count === historyRows.length) {
    return sessionSummary;
  }
  const count = historyRows.length;
  const total_words = historyRows.reduce((s, r) => s + (r.words || r.reference.split(" ").length), 0);
  const fewshot_errors = historyRows.reduce((s, r) => s + (r.errors ?? 0), 0);
  const base_errors = historyRows.reduce((s, r) => s + (r.base_errors ?? r.errors ?? 0), 0);
  const base_wer = total_words ? base_errors * 100 / total_words : null;
  const fewshot_wer = total_words ? fewshot_errors * 100 / total_words : null;
  const delta_wer = total_words ? fewshot_wer - base_wer : null;
  return {
    count,
    total_words,
    base_errors,
    fewshot_errors,
    base_wer,
    fewshot_wer,
    delta_wer,
    adapted: sessionSummary?.adapted ?? false,
    shots: sessionSummary?.shots ?? 0,
    adapt_state: sessionSummary?.adapt_state ?? "idle",
    min_shots: sessionSummary?.min_shots ?? 3
  };
}

function renderStats() {
  const s = computeSummary();
  const hasWords = s.total_words > 0;
  renderAdaptBadge(s);

  el("baseWer").textContent = hasWords ? s.base_wer.toFixed(2) + "%" : "—";
  el("baseErrorCount").textContent = s.base_errors + " 个错词 / " + s.total_words + " 词";

  el("wer").textContent = hasWords ? s.fewshot_wer.toFixed(2) + "%" : "—";
  el("errorCount").textContent = s.fewshot_errors + " 个错词 / " + s.total_words + " 词";

  const deltaEl = el("werDelta");
  if (!hasWords) {
    deltaEl.textContent = "—";
    deltaEl.className = "";
    el("adaptStatus").textContent = "等待首句计分";
  } else {
    const d = s.delta_wer;
    const sign = d > 0.004 ? "+" : d < -0.004 ? "−" : "";
    const unit = document.createElement("small");
    unit.textContent = " pp";
    deltaEl.replaceChildren(sign + Math.abs(d).toFixed(2), unit);
    deltaEl.className = d < -0.004 ? "improved" : d > 0.004 ? "regressed" : "";
    if (d < -0.004) {
      const rel = s.base_wer > 0 ? "（降幅 " + (Math.abs(d) * 100 / s.base_wer).toFixed(0) + "%）" : "";
      el("adaptStatus").textContent = "Few-Shot 更优" + rel;
    } else if (d > 0.004) {
      el("adaptStatus").textContent = "暂高于 Base（自动监控中）";
    } else if (s.adapted) {
      el("adaptStatus").textContent = "Few-Shot 与 Base 持平";
    } else {
      const need = Math.max(0, (s.min_shots ?? 3) - (s.shots ?? 0));
      el("adaptStatus").textContent = need > 0 ? "再录 " + need + " 句启动 Few-Shot" : (ADAPT_LABELS[s.adapt_state] || "准备适配中");
    }
  }

  el("count").textContent = s.count;
  el("sampleInfo").textContent = "共 " + s.total_words + " 词 · " + (s.shots ?? 0) + " 句适配样本";

  // Update visual comparison bar strip
  const scaleMax = hasWords ? Math.max(25, s.base_wer, s.fewshot_wer) : 25;
  el("baseBar").style.width = hasWords ? Math.min(100, s.base_wer * 100 / scaleMax).toFixed(1) + "%" : "0%";
  el("fewshotBar").style.width = hasWords ? Math.min(100, s.fewshot_wer * 100 / scaleMax).toFixed(1) + "%" : "0%";
  el("fewshotBar").className = "barFewshot" + (hasWords && s.delta_wer > 0.004 ? " worse" : "");
  el("baseBarVal").textContent = hasWords ? s.base_wer.toFixed(2) + "%" : "—";
  el("fewshotBarVal").textContent = hasWords ? s.fewshot_wer.toFixed(2) + "%" : "—";

  const note = el("adaptSummary");
  if (!hasWords) {
    note.textContent = "开始跟读计分后，系统累计计算总体平均 WER（总错词数 ÷ 总参考词数），实时对比 Base 基线与 Few-Shot 性能。";
  } else if (s.delta_wer < -0.004) {
    note.replaceChildren(
      "总体平均 WER：Few-Shot 较 Base 降低 ",
      Object.assign(document.createElement("b"), {className: "improved", textContent: Math.abs(s.delta_wer).toFixed(2) + " pp"}),
      "（少错 " + (s.base_errors - s.fewshot_errors) + " 词 / 共 " + s.total_words + " 词）。"
    );
  } else if (s.adapted) {
    note.textContent = "Few-Shot 模型已激活（基于 " + s.shots + " 句样本），当前总体平均 WER 与 Base 对比持续更新中。";
  } else {
    const need = Math.max(0, (s.min_shots ?? 3) - (s.shots ?? 0));
    note.textContent = need > 0
      ? "当前处于 Base 基线与样本收集阶段（" + (s.shots ?? 0) + "/" + (s.min_shots ?? 3) + "），再完成 " + need + " 句有效跟读将自动拟合 Few-Shot 模型。"
      : "已收集 " + (s.shots ?? 0) + " 句样本（状态：" + (ADAPT_LABELS[s.adapt_state] || s.adapt_state) + "），验证优于 Base 后自动生效。";
  }

  if (el("history").hidden) return;
  const list = el("records");
  list.replaceChildren();
  if (!s.count) {
    const p = document.createElement("p");
    p.textContent = "记分后，这里会列出每句的参考指令、Base 识别结果、Few-Shot 识别结果与错词对比。";
    list.append(p);
    return;
  }
  function add(cells, head = false, cls = {}) {
    const row = document.createElement("div");
    row.className = "record" + (head ? " head" : "");
    cells.forEach((v, i) => {
      const cell = document.createElement("span");
      cell.textContent = v;
      if (cls[i]) cell.className = cls[i];
      row.append(cell);
    });
    list.append(row);
  }
  add(["序号", "参考指令", "Base 识别", "Few-Shot 识别", "错词 (Base→FS)"], true);
  for (let i = historyRows.length - 1; i >= 0; i--) {
    const r = historyRows[i];
    const bErr = r.base_errors ?? r.errors;
    const fErr = r.errors;
    const baseText = r.missed || !r.text ? "漏识别" : (r.base_text ?? r.text);
    const fsText = r.missed || !r.text ? "漏识别" : r.text;
    const cmp = bErr + " → " + fErr + (fErr < bErr ? " ↓" : fErr > bErr ? " ↑" : "");
    add(
      [i + 1, r.reference, baseText, fsText, cmp],
      false,
      {
        2: bErr ? "wrong" : "",
        3: fErr < bErr ? "improved" : fErr ? "wrong" : "",
        4: fErr < bErr ? "improved" : fErr > bErr ? "wrong" : ""
      }
    );
  }
}

function exportRows() {
  const csv = [[
    "序号", "参考指令", "Base 识别", "Base 错词数",
    "Few-Shot 识别", "Few-Shot 错词数", "参考词数",
    "Base 本句 WER", "Few-Shot 本句 WER", "Few-Shot 已激活"
  ]];
  historyRows.forEach((r, i) => {
    const n = r.words || r.reference.split(" ").length;
    const bErr = r.base_errors ?? r.errors;
    const fErr = r.errors;
    const missed = r.missed || !r.text;
    csv.push([
      i + 1,
      r.reference,
      missed ? "漏识别" : (r.base_text ?? r.text),
      bErr,
      missed ? "漏识别" : r.text,
      fErr,
      n,
      (bErr * 100 / n).toFixed(2) + "%",
      (fErr * 100 / n).toFixed(2) + "%",
      r.adapted ? "是" : "否"
    ]);
  });
  const s = computeSummary();
  if (s.total_words > 0) {
    csv.push([
      "总体平均", "", "", s.base_errors, "", s.fewshot_errors, s.total_words,
      s.base_wer.toFixed(2) + "%", s.fewshot_wer.toFixed(2) + "%",
      (s.delta_wer >= 0 ? "+" : "") + s.delta_wer.toFixed(2) + "pp"
    ]);
  }
  const file = new Blob(["\ufeff", csv.map(row => row.join(",")).join("\r\n")], {type:"text/csv;charset=utf-8"});
  const link = document.createElement("a");
  link.download = "GRID-wer-comparison-" + Date.now() + ".csv";
  link.href = URL.createObjectURL(file);
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function renderSlots() {
  const labels = ["动作", "颜色", "介词", "字母", "数字", "副词"];
  el("slots").replaceChildren(...slots.map((words, i) => {
    const item = document.createElement("div");
    const h = document.createElement("h3");
    h.textContent = (i + 1) + " · " + labels[i];
    const p = document.createElement("p");
    p.textContent = words.join(" ");
    item.append(h, p);
    return item;
  }));
}

// Keep one JPEG encoder in flight and bound the number of unacknowledged frames.
// Times come from presented video frames, not from JPEG completion or server arrival.
function pump() {
  const loop = (now, meta) => {
    if (!stream && mode !== "sample") return;
    if (video.requestVideoFrameCallback) frameHandle = video.requestVideoFrameCallback(loop);
    else frameHandle = requestAnimationFrame(loop);
    if (!connected || !video.videoWidth || video.readyState < 2) return;
    const task = phase;
    const preview = task === "preview" || task === "count";
    if (!preview && !["recording", "free", "sample"].includes(task)) return;
    const presented = meta?.expectedDisplayTime ?? now;
    const mediaMs = (meta?.mediaTime ?? video.currentTime) * 1000;
    let time = preview ? presented : mediaMs;
    if (task === "recording") {
      if (frameClock === null) frameClock = mediaMs - Math.max(0, presented - recordStart);
      time = mediaMs - frameClock;
    }
    if (time < 0 || task === "recording" && time >= duration) return;
    const slot = Math.round(time / (preview ? 115 : 40));
    if (slot <= lastSlot || inflight >= 5 || encoding || socket.bufferedAmount > 400000) return;
    lastSlot = slot;
    const id = seq;
    const ms = preview ? PREVIEW : Math.min(Math.round(time), task === "recording" ? duration - 1 : PREVIEW - 1);
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    const data = new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", .92));
    encoding = data;
    data.then(blob => {
      if (encoding === data) encoding = null;
      if (!blob || id !== seq || !connected || preview && phase === "recording") return;
      const header = new ArrayBuffer(4);
      new DataView(header).setUint32(0, ms, true);
      socket.send(new Blob([header, blob]));
      inflight++;
    });
  };
  if (video.requestVideoFrameCallback) frameHandle = video.requestVideoFrameCallback(loop);
  else frameHandle = requestAnimationFrame(loop);
}

function stopPump() {
  if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frameHandle);
  else cancelAnimationFrame(frameHandle);
  encoding = null;
}

function clearMedia() {
  cancelAnimationFrame(clockHandle);
  clearInterval(autoTimer);
  stopPump();
  hideOverlays();
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  video.onended = video.onerror = null;
  video.pause();
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  el("view").classList.remove("playing", "sample");
}

function closeCamera(keepResult = true) {
  if (saving && connected) { clearMedia(); return; }
  clearMedia();
  if (pending() && keepResult && connected) {
    showPhase(phase);
    status("摄像头已关闭", phase === "feedback" ? "请确认本次跟读" : "本句尚未计分");
    return;
  }
  if (mode === "sample") clearFree();
  selectMode(mode === "sample" ? restoreMode : mode);
  if (training()) resetPrompt();
  status("摄像头已关闭", "正对镜头，保持嘴部清晰可见");
  showPhase("off");
}

function clearFree() {
  el("freePrediction").className = "placeholder";
  el("freePrediction").textContent = "等待完整的口型";
  el("freeLatency").textContent = "";
}

async function openMedia(sample = false) {
  notice();
  if (mode === "sample") clearMedia();
  if (sample && mode !== "sample") restoreMode = mode;
  selectMode(sample ? "sample" : mode);
  const id = seq;
  clearFree();
  showPhase("opening");
  status(sample ? "载入示例" : "正在开启", sample ? "正在准备本地示例" : "请允许浏览器使用摄像头");
  try {
    if (sample) {
      video.src = "/sample.mp4";
      video.onended = async () => {
        if (encoding) await encoding;
        if (id !== seq) return;
        stopPump();
        send("flush");
      };
      sampleText = "";
    } else {
      const media = await navigator.mediaDevices.getUserMedia({
        video:{width:{ideal:640}, height:{ideal:480}, frameRate:{ideal:25, max:30}, facingMode:"user"},
        audio:false
      });
      if (id !== seq) { media.getTracks().forEach(t => t.stop()); return; }
      stream = media;
      stream.getVideoTracks()[0].onended = () => {
        if (!stream || stream !== media) return;
        closeCamera();
        notice("摄像头已断开，请重新连接。");
      };
      video.srcObject = stream;
    }
    el("view").classList.add("playing");
    el("view").classList.toggle("sample", sample);
    el("view").classList.toggle("unmirrored", !sample && !mirrored);
    let timeout;
    try {
      await Promise.race([video.play(), new Promise((_, fail) => {
        timeout = setTimeout(() => fail(new Error("Media start timeout")), 8000);
      })]);
    } finally {
      clearTimeout(timeout);
    }
    if (id !== seq) return;
    const scale = Math.min(1, 720 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    showPhase(sample ? "sample" : training() ? "preview" : "free");
    status(sample ? "播放示例" : "彩色画面已开启", sample ? "正在读取口型" : "请正对镜头");
    pump();
  } catch (err) {
    if (id !== seq) return;
    closeCamera(false);
    const reason = {
      NotAllowedError:"摄像头权限未开启。请在浏览器地址栏允许使用摄像头，然后重试。",
      NotFoundError:"未找到摄像头，请检查设备连接。",
      NotReadableError:"摄像头可能正在被其他应用使用，请关闭占用它的应用再试。"
    };
    notice(sample ? "未能播放本地示例，请检查视频文件。" :
      reason[err.name] || "无法打开摄像头，请用本机 Chrome 或 Edge 检查设备和权限。");
  }
}

function preview() {
  lastSlot = -1;
  goodFrames = 0;
  autoPending = false;
  resetPrompt();
  status(stream ? "彩色画面已开启" : "摄像头已关闭", stream ? "请正对镜头" : "正对镜头，保持嘴部清晰可见");
  showPhase(stream ? "preview" : "off");
}

function discard() {
  clearInterval(autoTimer);
  cancelAnimationFrame(clockHandle);
  selectMode("guided");
  preview();
}

function countdown() {
  if (!stream || !training() || phase !== "preview") return;
  if (performance.now() - lastSeen > 650) {
    goodFrames = 0;
    preview();
    return;
  }
  notice();
  autoPending = false;
  resetPrompt();
  duration = Number(el("tempo").value);
  const id = seq;
  const start = performance.now();
  status("准备跟读", "倒计时结束后，跟随红色提示朗读", "ready");
  showPhase("count");
  function step(now) {
    if (id !== seq || phase !== "count") return;
    const left = Math.ceil((start + 3000 - now) / 1000);
    if (left > 0) {
      el("countdown").textContent = left;
      clockHandle = requestAnimationFrame(step);
      return;
    }
    if (performance.now() - lastSeen > 650) {
      discard();
      notice("画面中没有检测到正脸，请调整位置后重试。");
      return;
    }
    lastSlot = -1;
    frameClock = null;
    recordStart = performance.now();
    send("begin", {duration});
    showPhase("recording");
    status("跟读中", "准备", "recording");
    el("timeline").firstElementChild.style.transform = "scaleX(0)";
    clockHandle = requestAnimationFrame(highlight);
  }
  step(start);
}

async function highlight(now) {
  if (phase !== "recording") return;
  const elapsed = Math.max(0, now - recordStart);
  const ref = elapsed * 3000 / duration;
  const words = el("prompt").children;
  for (let i = 0; i < words.length; i++)
    words[i].className = ref < boundaries[i] ? "" : ref < boundaries[i+1] ? "now" : "done";
  el("timeline").firstElementChild.style.transform = "scaleX(" + Math.min(1, elapsed / duration) + ")";
  el("hint").textContent = ref < boundaries[0] ? "准备" : ref < boundaries[6] ? "跟随高亮朗读" : "停，请保持正脸";
  if (elapsed < duration) {
    clockHandle = requestAnimationFrame(highlight);
    return;
  }
  const id = seq;
  showPhase("processing");
  status("朗读结束", "正在同步推理 Base 与 Few-Shot…");
  if (encoding) await encoding;
  if (seq === id && phase === "processing") send("end");
}

function onFrame(msg) {
  inflight = Math.max(0, inflight - 1);
  const now = performance.now();
  if (msg.face) lastSeen = now;
  renderQuality(msg);
  const qOk = msg.quality ? msg.quality.ok : msg.face;
  if (phase === "preview") {
    const readyBefore = goodFrames >= 2;
    if (msg.face) {
      goodFrames = Math.min(3, goodFrames + 1);
    } else if (now - lastSeen > 450) {
      goodFrames = 0;
    } else {
      goodFrames = Math.max(0, goodFrames - 1);
    }
    if (readyBefore !== (goodFrames >= 2)) showPhase(phase);
    const label = goodFrames >= 2 ? (qOk ? "准备就绪" : "可开始（建议微调）") : "调整位置";
    const indicator = goodFrames >= 2 ? (qOk ? "ready" : "warn") : "";
    status(label, msg.hint || "点击开始（或按空格），倒计时后跟读", indicator);
    if (goodFrames >= 2 && autoPending && el("auto").checked && !document.hidden && !saving) countdown();
  } else if (phase === "free" || phase === "sample") {
    const sample = phase === "sample";
    const hint = msg.speaking ? "读完请稍作停顿" : sample ? "正在播放本地示例" : "请读出一句指令";
    status(sample ? "播放示例" : msg.speaking ? "识别中" : "等待朗读", msg.hint || hint, msg.speaking ? "recording" : "ready");
  }
}

function receive(msg) {
  if (msg.type === "ready") {
    connected = true;
    slots = msg.slots;
    sessionSummary = msg.summary || null;
    selectMode(mode);
    renderSlots();
    newPrompt();
    renderStats();
    showPhase("off");
    notice();
    return;
  }
  if (msg.type === "adapt") {
    if (msg.summary) {
      sessionSummary = msg.summary;
      renderStats();
    }
    return;
  }
  if (msg.seq !== seq) return;
  if (msg.type === "frame") return onFrame(msg);
  if (msg.type === "result") {
    if (training()) result(msg);
    else {
      el("freePrediction").textContent = msg.text;
      el("freePrediction").className = "";
      el("freeLatency").textContent = typeof msg.latency_ms === "number" ? Math.round(msg.latency_ms) + " ms" : "";
      if (mode === "sample") sampleText = msg.text;
    }
  } else if (msg.type === "finished") {
    showPhase("sampleDone");
    status("示例结束", sampleText ? "示例不计入练习记录" : "未检测到完整口型，请再播一次");
    if (!sampleText) el("freePrediction").textContent = "未识别到完整指令";
  } else if (msg.type === "retry" && training()) {
    resetPrompt();
    status("请重试", msg.message, "warn");
    el("prediction").textContent = "本次未计分。可以重读，或将本句记为漏识别。";
    showPhase("retry");
  } else if (msg.type === "accepted") {
    saving = false;
    historyRows.push(msg.row);
    sessionSummary = msg.summary || null;
    renderStats();
    newPrompt();
    preview();
    autoPending = !!stream && el("auto").checked && !document.hidden;
  } else if (msg.type === "undone" || msg.type === "cleared") {
    saving = false;
    if (msg.type === "undone") historyRows.pop();
    else historyRows = [];
    sessionSummary = msg.summary || null;
    letterBag = [];
    newPrompt();
    renderStats();
    preview();
  }
}

function connect() {
  socket = new WebSocket("ws://" + location.host + "/guided");
  showPhase("off");
  socket.onmessage = e => receive(JSON.parse(e.data));
  socket.onclose = () => {
    connected = saving = false;
    closeCamera(false);
    notice("本机服务已断开。可先导出记录，重新连接会开启新练习。");
  };
}

function switchTab(next) {
  if (mode === next || working() || saving || pending()) return;
  clearMedia();
  selectMode(next);
  clearFree();
  notice();
  preview();
}

el("guidedTab").onclick = () => switchTab("guided");
el("freeTab").onclick = () => switchTab("free");
el("example").onclick = () => openMedia(true);
el("stopBtn").onclick = () => closeCamera();
el("mirrorBtn").onclick = () => {
  mirrored = !mirrored;
  el("view").classList.toggle("unmirrored", !mirrored);
  el("mirrorBtn").setAttribute("aria-pressed", String(mirrored));
};
el("shuffleBtn").onclick = () => { autoPending = false; newPrompt(); };
el("auto").onchange = () => { autoPending = false; autoAdvance(); };
el("primary").onclick = () => {
  if (!connected) {
    if (historyRows.length) el("confirmClear").showModal();
    else connect();
  } else if (phase === "off") openMedia();
  else if (phase === "preview") countdown();
  else if (phase === "feedback") confirmRow();
  else if (phase === "retry" || phase === "count" || phase === "recording") discard();
  else if (phase === "sample" || phase === "sampleDone" || phase === "free") closeCamera();
};
el("secondary").onclick = () => {
  if (phase === "sampleDone") openMedia(true);
  else if (phase === "feedback") discard();
  else if (phase === "retry") confirmRow();
};
el("showHistory").onclick = () => {
  el("history").hidden = !el("history").hidden;
  el("showHistory").setAttribute("aria-expanded", !el("history").hidden);
  renderStats();
};
el("export").onclick = exportRows;
el("undo").onclick = () => {
  saving = true;
  showPhase(phase);
  send("undo");
};
el("reset").onclick = () => el("confirmClear").showModal();
el("cancelClear").onclick = () => el("confirmClear").close();
el("doClear").onclick = () => {
  el("confirmClear").close();
  if (!connected) {
    historyRows = [];
    sessionSummary = null;
    renderStats();
    connect();
  } else {
    saving = true;
    showPhase(phase);
    send("reset");
  }
};
el("helpBtn").onclick = el("werHelp").onclick = () => {
  clearInterval(autoTimer);
  autoPending = false;
  el("guide").showModal();
};
el("dismiss").onclick = () => el("guide").close();
el("guide").onclose = autoAdvance;

// Classroom presenter keyboard shortcuts (Space: primary, R: retry, N: shuffle)
document.addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (el("guide").open || el("confirmClear").open) return;
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (e.code === "Space" && !el("primary").disabled && tag !== "BUTTON") {
    e.preventDefault();
    el("primary").click();
  } else if ((e.key === "r" || e.key === "R") && !el("secondary").hidden && !el("secondary").disabled && phase === "feedback") {
    e.preventDefault();
    el("secondary").click();
  } else if ((e.key === "n" || e.key === "N") && training() && !el("shuffleBtn").disabled) {
    e.preventDefault();
    el("shuffleBtn").click();
  }
});

document.addEventListener("visibilitychange", () => {
  if (!document.hidden) return;
  if (saving) clearMedia();
  else if (stream || working() || mode === "sample") closeCamera();
});
window.addEventListener("pagehide", () => {
  clearMedia();
  socket.close();
});
renderStats();
connect();
