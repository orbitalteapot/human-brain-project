// The owner's console (brain/console). It runs nothing itself: it reads the console's manager
// (JSON, with the console token) and asks it for the fixed actions it knows (actions.py), each
// proposed, shown and confirmed. Everything a machine or the life wrote is inserted as text.
"use strict";

const TOKEN = "hbp-console-token";
const THEME = "hbp-console-theme";
const SECTIONS = ["talk", "mind", "machines", "scale", "nights", "data", "research"];
const ROLE_ORDER = ["brain", "teacher", "senses", "world", "asr", "people", "gateway", "shard"];
const ROLE_NAME = { brain: "the life (brain)", teacher: "teacher", senses: "senses", world: "world",
                    asr: "speech recogniser", people: "household's models", gateway: "web gateway", shard: "core shard",
                    advisor: "advisor" };
const MODE_WORDS = { resident: "resident on the card", offload: "in RAM, heaviest layers on the card", cpu: "in RAM, CPU alone" };
const PHASES = ["diary", "relive", "consolidate", "practice", "connect", "tune", "improve", "measure"];
const NS = "http://www.w3.org/2000/svg";

const $ = (id) => document.getElementById(id);
const WORLD_SHARE_PORT = 8801;          // hbp's WORLD_SHARE_PORT: the door's port for the world's share page
const state = { info: null, section: "", machines: null, whatifs: { with: [], without: [] }, scale: null,
                timers: {}, numbers: false, job: null };

// ---------------------------------------------------------------- small helpers
function h(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "text") node.textContent = value;
    else if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return node;
}
function s(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}
function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); return node; }
function css(name) { return getComputedStyle($("root")).getPropertyValue(name).trim(); }
function roleColor(role) { const i = ROLE_ORDER.indexOf(role); return css(`--s${(i < 0 ? 0 : i) + 1}`); }
const gb = (v, d = 1) => (v === null || v === undefined || Number.isNaN(+v)) ? "–" : `${(+v).toFixed(d)} GB`;
const secs = (v) => (v === null || v === undefined) ? "–" : (v < 0.1 ? `${(+v).toFixed(3)} s` : v < 10 ? `${(+v).toFixed(2)} s` : `${(+v).toFixed(0)} s`);
// A moment's seconds span a GPU's hundredths to a CPU's tens: on a log scale, a tick of the world
// (0.2 s: real time) between them.
const LOG = { min: 0.02, max: 50, ticks: [0.05, 0.2, 1, 5, 20] };
const logShare = (v) => (Math.log10(Math.max(LOG.min, Math.min(LOG.max, v))) - Math.log10(LOG.min)) / (Math.log10(LOG.max) - Math.log10(LOG.min));
function slower(moment, budget) {
  const times = moment / budget;
  return `${times < 10 ? times.toFixed(1) : Math.round(times)}x slower than real time`;
}
function paceWords(moment, budget) {
  if (moment === null || moment === undefined) return "";
  return moment <= budget ? "real time: within a tick of the world" : `${slower(moment, budget)}: the world waits for it`;
}
function howWord(how) {
  const text = String(how || "");
  return /^measured/.test(text) ? "measured" : /^extrapolated/.test(text) ? "extrapolated" : "estimated";
}
const pct = (v) => (v === null || v === undefined) ? "–" : `${Math.round(v)}%`;
function when(t) {
  if (!t) return "never";
  const d = new Date(typeof t === "number" ? t * 1000 : t);
  return Number.isNaN(d.getTime()) ? String(t) : d.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
}
function ago(t) {
  if (!t) return "never";
  const secondsAgo = Math.max(0, Date.now() / 1000 - (typeof t === "number" ? t : Date.parse(t) / 1000));
  if (secondsAgo < 90) return "just now";
  if (secondsAgo < 5400) return `${Math.round(secondsAgo / 60)} min ago`;
  if (secondsAgo < 129600) return `${Math.round(secondsAgo / 3600)} h ago`;
  const days = Math.round(secondsAgo / 86400);
  return `${days} day${days === 1 ? "" : "s"} ago`;
}
function status(kind, text) {
  return h("span", { class: `status ${kind}` }, h("span", { class: "dot", "aria-hidden": "true" }), text);
}
function swatch(role) { return h("span", { class: `sw r-${role}`, "aria-hidden": "true" }); }
function card(cls, title, sub, ...kids) {
  return h("section", { class: `card ${cls || ""}` }, title ? h("h2", { text: title }) : null,
           sub ? h("p", { class: "sub", text: sub }) : null, ...kids);
}
function notice(text, kind = "") { return h("div", { class: `notice ${kind}`, text }); }
function placeWords(where) {
  if (!where) return "nowhere";
  return where.card === null || where.card === undefined ? `${where.machine}'s CPU` : `${where.machine}, card ${where.card}`;
}

// ---------------------------------------------------------------- tooltip
function showTip(evt, value, label) {
  const tip = $("tooltip");
  clear(tip).append(h("strong", { text: value }), h("span", { text: label }));
  tip.hidden = false;
  const box = evt.currentTarget && evt.currentTarget.getBoundingClientRect ? evt.currentTarget.getBoundingClientRect() : null;
  const x = evt.clientX || (box ? box.left + box.width / 2 : 0), y = evt.clientY || (box ? box.top : 0);
  tip.style.left = Math.max(8, Math.min(x + 14, window.innerWidth - 270)) + "px";
  tip.style.top = Math.min(y + 14, window.innerHeight - 70) + "px";
}
function hideTip() { $("tooltip").hidden = true; }
function hoverable(node, value, label) {
  node.setAttribute("tabindex", "0");
  node.addEventListener("pointermove", (e) => showTip(e, value(), label()));
  node.addEventListener("focus", (e) => showTip(e, value(), label()));
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("blur", hideTip);
}

// ---------------------------------------------------------------- the manager
const token = () => sessionStorage.getItem(TOKEN) || "";
let asking = null;
function askToken(why) {
  if (asking) return asking;
  $("gate").hidden = false;
  if (why) $("gate-why").textContent = why;
  $("gate-input").focus();
  asking = new Promise((resolve) => {
    $("gate-form").onsubmit = (e) => {
      e.preventDefault();
      sessionStorage.setItem(TOKEN, $("gate-input").value.trim());
      $("gate-input").value = "";
      $("gate").hidden = true;
      asking = null;
      resolve();
    };
  });
  return asking;
}
async function upload(kind, file) {
  // A file an action takes (a voice's recording, a face's photo), sent as itself: the manager checks it is what it
  // says, keeps it owner-only for an hour and answers its id, which the action then names.
  for (let attempt = 0; attempt < 3; attempt++) {
    const res = await fetch(`/api/upload?kind=${encodeURIComponent(kind)}`, {
      method: "POST", cache: "no-store", body: file,
      headers: { Authorization: "Bearer " + token(), "Content-Type": file.type || (kind === "voice" ? "audio/wav" : "image/jpeg") } });
    if (res.status === 401) {
      sessionStorage.removeItem(TOKEN);
      await askToken("The token was refused: give the console token (~/.config/hbp/console-token).");
      continue;
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `refused (${res.status})`);
    return data;
  }
  throw new Error("no console token");
}
async function api(path, body) {
  for (let attempt = 0; attempt < 3; attempt++) {
    const options = { headers: { Authorization: "Bearer " + token() }, cache: "no-store" };
    if (body !== undefined) {
      options.method = "POST";
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    const res = await fetch(path, options);
    if (res.status === 401) {
      sessionStorage.removeItem(TOKEN);
      await askToken("The token was refused: give the console token (~/.config/hbp/console-token).");
      continue;
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `refused (${res.status})`);
    return data;
  }
  throw new Error("no console token");
}

// ---------------------------------------------------------------- theme
function themeNow() { return localStorage.getItem(THEME) || "auto"; }
function isDark() {
  const t = themeNow();
  return t === "dark" || (t === "auto" && matchMedia("(prefers-color-scheme: dark)").matches);
}
function applyTheme() {
  const t = themeNow();
  if (t === "auto") delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = t;
  $("theme").textContent = `Theme: ${t}`;
  for (const id of ["talk-frame", "mind-frame"]) tellFrame($(id), { type: "hbp-theme", theme: isDark() ? "dark" : "light" });
  redraw();
}
$("theme").addEventListener("click", () => {
  const next = { auto: "light", light: "dark", dark: "auto" }[themeNow()];
  localStorage.setItem(THEME, next);
  applyTheme();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => themeNow() === "auto" && applyTheme());

// ---------------------------------------------------------------- dialogs
function dialog(title, build) {
  const root = $("dialog-root");
  const box = h("div", { class: "dialog", role: "dialog", "aria-modal": "true", "aria-label": title });
  const back = h("div", { class: "dialog-back" }, box);
  const close = () => { back.remove(); document.removeEventListener("keydown", onKey); };
  const onKey = (e) => { if (e.key === "Escape") close(); };
  back.addEventListener("pointerdown", (e) => { if (e.target === back) close(); });
  document.addEventListener("keydown", onKey);
  box.append(h("h2", { text: title }));
  root.append(back);
  build(box, close);
  const first = box.querySelector("input, select, button.primary, button");
  if (first) first.focus();
  return close;
}

// ---------------------------------------------------------------- actions: propose, confirm, follow
async function act(action, args, intro, title) {
  let proposal;
  try {
    proposal = await api("/api/propose", { action, args });
  } catch (error) {
    dialog("Not possible", (box, close) => {
      box.append(notice(error.message, "bad"), h("div", { class: "actions" }, h("button", { onclick: close, text: "Close" })));
    });
    return;
  }
  const words = proposal.words.replace(/ \(\.\/hbp.*\)$/, "");
  dialog(title || words.charAt(0).toUpperCase() + words.slice(1), (box, close) => {
    if (intro) box.append(intro(proposal));
    box.append(h("h3", { text: "The command the manager runs, as you" }), h("pre", { text: proposal.command }));
    if (proposal.takes_back) box.append(h("p", { class: "secondary", text: proposal.takes_back }));
    let typed = null;
    if (proposal.typed) {
      typed = h("input", { type: "text", autocomplete: "off", "aria-label": `Type ${proposal.typed} to confirm` });
      box.append(h("label", { text: `To go ahead, type: ${proposal.typed}` }), typed);
    }
    const go = h("button", { class: "primary", text: "Confirm" });
    const out = h("div");
    go.addEventListener("click", async () => {
      go.disabled = true;
      try {
        const job = await api("/api/confirm", { id: proposal.id, typed: typed ? typed.value : "" });
        close();
        follow(job);
      } catch (error) {
        clear(out).append(notice(error.message, "bad"));
        go.disabled = false;
      }
    });
    box.append(out, h("div", { class: "actions" }, h("button", { onclick: close, text: "Cancel" }), go));
  });
}
function follow(job) {
  state.job = job;
  $("drawer").hidden = false;
  drawJob(job);
  clearInterval(state.timers.job);
  state.timers.job = setInterval(async () => {
    try {
      const now = await api(`/api/job?id=${encodeURIComponent(job.id)}`);
      drawJob(now);
      if (!now.running) {
        clearInterval(state.timers.job);
        load(state.section, true);
        if (now.action === "add_machine" && now.ok) joinDialog(now);
        if (now.action === "main") {
          mainDone(now);
          state.info = await api("/api/info").catch(() => state.info);
          $("where").textContent = state.info.machine ? `console · ${state.info.machine}` : "console";
        }
      }
    } catch (error) {
      // Keep the last lines on the screen. After a handover from here this console's door goes away: say where it is.
      const last = state.job || {};
      if (last.action === "main" && !state.toldMoved && (last.lines || []).some((l) => l.startsWith("[main] start:"))) {
        state.toldMoved = true;
        clearInterval(state.timers.job);
        mainDone(Object.assign({}, last, { ok: true, lines: [...(last.lines || []), `[main] done: ${((last.command || "").split(" ")[2] || "").split(":")[0]} is the main machine`] }));
      }
    }
  }, 1000);
}
function drawJob(job) {
  state.job = job;
  $("drawer-title").textContent = job.command || job.action;
  clear($("drawer-state")).append(job.running ? status("warn", "running") : job.ok ? status("good", "done") : status("bad", `failed (${job.code})`));
  const out = $("drawer-out");
  const atEnd = out.scrollTop + out.clientHeight >= out.scrollHeight - 8;
  out.textContent = [...(job.lines || []), ...(job.recorded || []).map((r) => `[record] ${r}`)].join("\n");
  if (atEnd) out.scrollTop = out.scrollHeight;
  const chip = $("job-chip");
  chip.hidden = false;
  clear(chip).append(job.running ? status("warn", `${job.action} running`) : job.ok ? status("good", `${job.action} done`)
    : status("bad", `${job.action} failed`));
}
$("drawer-close").addEventListener("click", () => { $("drawer").hidden = true; });
$("job-chip").addEventListener("click", () => { $("drawer").hidden = !$("drawer").hidden; });

// ---------------------------------------------------------------- Talk and Mind: the life's own pages
function lifeOrigin() {
  const host = location.hostname.includes(":") ? `[${location.hostname}]` : location.hostname;
  return `${location.protocol}//${host}:${state.info ? state.info.life_port : 8080}`;
}
function tellFrame(frame, message) {
  if (frame && frame.contentWindow && frame.dataset.loaded) frame.contentWindow.postMessage(message, lifeOrigin());
}
let pageToken = null;
window.addEventListener("message", async (e) => {
  if (e.origin !== lifeOrigin()) return;
  const frame = [$("talk-frame"), $("mind-frame")].find((f) => f.contentWindow === e.source);
  if (!frame || !e.data || e.data.type !== "hbp-page-ready") return;
  frame.dataset.loaded = "1";
  $(frame.id.replace("frame", "note")).hidden = true;
  if (pageToken === null) {
    try { pageToken = (await api("/api/page-token")).token || ""; } catch (error) { pageToken = ""; }
  }
  e.source.postMessage({ type: "hbp-theme", theme: isDark() ? "dark" : "light" }, lifeOrigin());
  if (pageToken) e.source.postMessage({ type: "hbp-page-token", token: pageToken }, lifeOrigin());
});
function openFrame(name) {
  const frame = $(`${name}-frame`);
  const path = name === "talk" ? "/" : "/mind";
  if (!frame.src) {
    frame.src = lifeOrigin() + path;
    clearTimeout(state.timers[name]);
    state.timers[name] = setTimeout(() => {
      if (!frame.dataset.loaded) {
        const note = $(`${name}-note`);
        note.hidden = false;
        note.textContent = `The life's page (${lifeOrigin()}${path}) has not answered yet. If it stays empty: is the life up (./hbp status on the main machine)?`;
      }
    }, 7000);
  }
}

// ---------------------------------------------------------------- Machines
function blockButton(block, extra) {
  const label = h("span", { text: ROLE_NAME[block.role] || block.role });
  if (block.fixed) {
    // A part that cannot be moved from here now: not draggable; it says why.
    const node = h("button", { class: `block fixed r-${block.role}`, type: "button", "data-role": block.role, "data-fixed": "1",
                               title: block.fixed, "aria-label": `${block.words}, on ${placeWords(block)}. It cannot be moved now: ${block.fixed}` },
                   swatch(block.role), label, block.mode ? h("span", { class: "mode", text: block.mode }) : null,
                   h("span", { class: "mode", text: "fixed" }), extra || null);
    node.addEventListener("click", () => dialog(`${ROLE_NAME[block.role] || block.role} stays where it is`, (box, close) => {
      box.append(notice(block.fixed), h("div", { class: "actions" }, h("button", { onclick: close, text: "Close" })));
    }));
    return node;
  }
  const node = h("button", { class: `block r-${block.role}`, type: "button", "data-role": block.role,
                             "aria-label": `${block.words}, on ${placeWords(block)}. Move it` },
                 swatch(block.role), label,
                 block.mode ? h("span", { class: "mode", text: block.mode }) : null, extra || null);
  dragSource(node, block);
  return node;
}
function tickLine(tick) {
  // The life's tick as it measures it (./hbp life latency): the brain's and the world's share, against real time.
  const brain = +tick.brain_share || 0, world = +tick.world_share || 0;
  const seg = h("div", { class: "seg tick", role: "img",
                         "aria-label": `A tick: ${Math.round(tick.tick_ms)} ms, the brain ${Math.round(brain * 100)}%, the world ${Math.round(world * 100)}%` });
  for (const [role, share, ms, who] of [["brain", brain, tick.brain_ms, "the brain"], ["world", world, tick.world_ms, "the world"]]) {
    if (!(share > 0)) continue;
    const span = h("span", { class: `part r-${role}` });
    span.style.flexGrow = String(share);
    hoverable(span, () => `${Math.round(ms)} ms`, () => `${who}'s part of a tick (${Math.round(share * 100)}%)`);
    seg.append(span);
  }
  const pace = tick.real_time ? "within a tick of real time" : `${(tick.tick_ms / (tick.budget_ms || 200)).toFixed(1)}x a tick of real time${tick.lockstep ? ": the world waits for it" : ""}`;
  return h("div", { class: "tickline" },
           h("div", { class: "facts", text: `A tick: ${Math.round(tick.tick_ms)} ms · the brain ${Math.round(brain * 100)}%, the world ${Math.round(world * 100)}% · ${pace} (over ${Number(tick.ticks).toLocaleString()} ticks)` }),
           seg, h("div", { class: "legend" }, h("span", {}, swatch("brain"), "the brain"), h("span", {}, swatch("world"), "the world")));
}
function laneNode(machine, index, cardInfo, blocks) {
  const isCpu = index === null;
  const lane = h("div", { class: "lane", "data-machine": machine.name, "data-card": isCpu ? "cpu" : String(index) });
  const head = h("div", { class: "lhead" });
  if (isCpu) {
    head.append(h("strong", { text: "CPU & RAM" }),
                h("span", { class: "lmeta", text: `${machine.ram_gb ? machine.ram_gb.toFixed(0) + " GB" : "memory not known"} · parts that run without a card` }));
  } else {
    const arch = cardInfo.architecture ? `${cardInfo.architecture} ${cardInfo.capability}` : (cardInfo.capability || "capability not said");
    const image = cardInfo.image === "pascal" ? "helpers' image, fp32" : cardInfo.image === "gpu" ? (cardInfo.trains ? "trains in bf16" : "main image") : cardInfo.image === "" && cardInfo.architecture ? "no image runs on it" : "";
    head.append(h("strong", { text: `card ${index}` }), h("span", { text: cardInfo.name || "GPU" }),
                h("span", { class: "lmeta", text: `${cardInfo.memory_gb} GB · ${arch}${image ? " · " + image : ""}` }));
  }
  lane.append(head);
  const parts = isCpu ? (machine.cpu_parts_gb || []) : (cardInfo.parts_gb || []);
  if (isCpu && machine.ram_gb && parts.some((p) => +p.gb > 0)) cardInfo = { usable_gb: machine.ram_gb * 0.9 };
  if (cardInfo && cardInfo.usable_gb) {
    const used = parts.reduce((a, p) => a + (+p.gb || 0), 0);
    const total = Math.max(cardInfo.usable_gb, used);
    const seg = h("div", { class: "seg", role: "img",
                           "aria-label": `${used.toFixed(1)} of ${cardInfo.usable_gb.toFixed(1)} GB usable taken by its parts (estimates)` });
    for (const p of parts) {
      if (!(+p.gb > 0)) continue;
      const span = h("span", { class: `part r-${p.role}` });
      span.style.flexGrow = String(p.gb / total);
      hoverable(span, () => gb(p.gb), () => `${ROLE_NAME[p.role]} on ${isCpu ? "its RAM" : "card " + index} (an estimate)`);
      seg.append(span);
    }
    const free = cardInfo.usable_gb - used;
    if (free > 0.05) {
      const span = h("span", { class: "free" });
      span.style.flexGrow = String(free / total);
      hoverable(span, () => gb(free), () => `free of ${gb(cardInfo.usable_gb)} usable on ${isCpu ? "its RAM" : "card " + index}`);
      seg.append(span);
    }
    lane.append(seg);
    const now = cardInfo.used_gb !== null && cardInfo.used_gb !== undefined
      ? ` · now ${gb(cardInfo.used_gb)} in use${cardInfo.busy !== null && cardInfo.busy !== undefined ? `, ${pct(cardInfo.busy)} busy` : ""}` : "";
    lane.append(h("div", { class: "lmeta", text: `${used.toFixed(1)} of ${cardInfo.usable_gb.toFixed(1)} GB ${isCpu ? "of its RAM " : ""}usable by estimate${now}` }));
  }
  const holder = h("div", { class: "blocks" });
  for (const b of blocks) holder.append(blockButton(b));
  if (!blocks.length) holder.append(h("span", { class: "empty", text: isCpu ? "nothing on the CPU alone" : "free" }));
  lane.append(holder);
  return lane;
}
function machineCard(m, blocks) {
  const kind = { spark: "DGX Spark", gpu: m.cards.length ? "PC with cards" : "PC", cpu: "PC, no GPU", cloud: "rented" }[m.kind] || m.kind;
  const health = { ok: status("good", "reporting"), unwell: status("bad", "not well"), silent: status("warn", "not reporting"),
                   absent: status("off", "absent") }[m.health] || status("off", m.health);
  const node = h("article", { class: `card machine${m.counted ? "" : " absent"}`, "aria-label": `Machine ${m.name}` });
  node.append(h("div", { class: "head" }, h("strong", { text: m.name }), h("span", { class: "badge", text: kind }),
                m.here ? h("span", { class: "badge", text: "main machine" }) : null, h("span", { class: "spacer" }), health));
  const cpu = m.cpu || {};
  const facts = [];
  if (cpu.model || cpu.cores) facts.push(`${cpu.model || "CPU"}${cpu.cores ? ` · ${cpu.cores} cores${cpu.ghz ? ` at ${cpu.ghz} GHz` : ""}` : ""}`);
  if (m.ram_gb) facts.push(`${m.ram_gb.toFixed(0)} GB RAM`);
  facts.push(m.here ? "this machine, now" : m.counted ? `last report ${m.reported_words}` : `last report: ${m.reported_words}`);
  node.append(h("div", { class: "facts", text: facts.join(" · ") }));
  if (!m.counted) node.append(h("div", { class: "facts", text: m.why }));
  if (m.agent && m.counted) {
    const applied = m.agent.applied || {};
    const followed = m.agent.followed || {};
    node.append(h("div", { class: "facts" }, m.agent.connected ? status("good", "its agent is connected") : status("warn", "its agent is not connected"),
                  applied.ok === false ? h("span", { text: ` · it refused its last part: ${(applied.problems || []).join("; ")}` }) : null,
                  followed.t ? h("span", { text: ` · found the main machine again ${ago(followed.t)}` }) : null,
                  !m.agent.connected ? h("span", { text: ` · on ${m.name}: ./hbp up starts it; it finds the main machine by itself` }) : null));
  }
  const lat = m.latency || {};
  if (lat.p95_ms !== undefined) {
    // Its live senses' round trips as the life measured them, against a live moment's deadline.
    const kind = { good: "good", slow: "warn", late: "bad" }[lat.verdict] || "off";
    const said = lat.verdict === "late" ? "past the moment's deadline: put it on a wire, or give it the night's work"
      : lat.verdict === "slow" ? "within the moment's deadline, with little to spare" : "well within a moment";
    node.append(h("div", { class: "facts" }, status(kind, `live senses: ${Math.round(lat.median_ms)} ms typical, ${Math.round(lat.p95_ms)} ms at worst (95%)`),
                  h("span", { text: ` · ${said}${lat.late ? ` · ${lat.late} came late` : ""}` })));
  }
  const load = m.load || {};
  if (load.cpu !== undefined && load.cpu !== null) {
    const queued = load.cpu > 1;
    node.append(meterLine("CPU", Math.min(load.cpu, 1) * 100, queued ? "100%, work queued" : `${Math.round(load.cpu * 100)}% load`,
                          queued ? "bad" : load.cpu > 0.85 ? "warn" : ""));
  }
  if (load.ram_gib) {
    const used = load.ram_gib - (load.ram_free_gib || 0);
    const share = used / load.ram_gib;
    node.append(meterLine("RAM", share * 100, `${used.toFixed(0)} of ${load.ram_gib.toFixed(0)} GB`, share > 0.92 ? "bad" : share > 0.8 ? "warn" : ""));
  }
  if (m.life) node.append(h("div", { class: "facts", text: [m.life.name, m.life.how].filter(Boolean).join(" · ") }));   // /name, /how
  if (m.tick && m.tick.ticks) node.append(tickLine(m.tick));          // the life's tick, where it is held
  for (const problem of m.problems || []) node.append(notice(problem, "bad"));
  if (m.by_night) node.append(h("div", { class: "facts", text: m.by_night }));   // its teacher by night
  m.cards.forEach((c) => node.append(laneNode(m, c.index, c, blocks.filter((b) => b.machine === m.name && b.card === c.index))));
  if (m.counted) node.append(laneNode(m, null, null, blocks.filter((b) => b.machine === m.name && (b.card === null || b.card === undefined))));
  if (!m.here) {
    // The machine itself: the main role handed to it, or the machine taken out of the house.
    const mainOk = m.agent && m.agent.connected && m.counted;
    node.append(h("div", { class: "row machine-do" },
      h("button", { text: "Make it the main machine", disabled: mainOk ? null : true,
                    title: mainOk ? `The life, its record and the console go to ${m.name}; every other machine follows` : `${m.name}'s agent is not connected`,
                    onclick: () => makeMain(m, blocks) }),
      h("span", { class: "spacer" }),
      h("button", { class: "danger quiet", text: "Remove", onclick: () => removeMachine(m, blocks) })));
  }
  return node;
}

// ---------------------------------------------------------------- the main machine: handed over, found again
function mainBanner(view) {
  // Since the main role came here (a handover, or a restore on a new machine): each other machine as it finds it.
  const main = view.main || {};
  if (!main.here || !main.from) return null;
  const rows = main.machines || [];
  const waiting = rows.filter((r) => !r.back);
  if (!waiting.length && main.t && Date.now() / 1000 - main.t > 86400) return null;
  const box = h("div", { class: `notice ${waiting.length ? "" : "good"}`, role: "status", "aria-live": "polite" });
  box.append(h("div", { text: `${main.name} has been the main machine since ${when(main.t)}, from ${main.from}${main.restored ? " (restored here)" : ""}: ` +
                                (waiting.length ? `${rows.length - waiting.length} of ${rows.length} machines have found it again.` : "every machine has found it again.") }));
  const list = h("div", { class: "row found" });
  for (const r of rows) {
    list.append(r.back ? status("good", `${r.name}${r.when ? " · " + r.when : ""}`)
      : status("warn", `${r.name}: not yet (off or asleep: it finds it when it starts)`));
  }
  box.append(list);
  return box;
}
function steppedDown() {
  // This console's machine handed the main role over: the console is on the new main machine now.
  const main = (state.info && state.info.main) || {};
  if (main.here !== false) return null;
  return h("div", { class: "notice bad" }, `This machine is no longer the main one: ${main.name} is, since ${main.since || "the handover"}. Its console: `,
           h("a", { href: main.console, text: main.console }), " (the same console token). Nothing is done from here.");
}
async function makeMain(m, blocks) {
  // Choose where the life is held there (a card, or the CPU), then the proposal: its preview, its typed word.
  const choices = [...m.cards.map((c) => ({ card: c.index, words: `card ${c.index}: ${c.name} (${c.memory_gb} GB)` })),
                   { card: null, words: "its CPU and RAM alone" }];
  dialog(`Make ${m.name} the main machine`, (box, close) => {
    const pick = h("select", { "aria-label": "Where the brain is held there" }, ...choices.map((c, i) => h("option", { value: String(i), text: c.words })));
    const out = h("div");
    const go = h("button", { class: "primary", text: "Continue" });
    box.append(h("p", { class: "secondary", text: `The life with everything it keeps, the console with its token and every machine's key, the placement plan and the machines' list go to ${m.name}, at a quiet moment (never in its night). Every other machine finds it by itself, with the keys it has: nothing is paired again.` }),
               h("label", { text: "Where the brain is held there" }), pick, out,
               h("div", { class: "actions" }, h("button", { onclick: close, text: "Cancel" }), go));
    go.addEventListener("click", async () => {
      const chosen = choices[Number(pick.value)];
      let p;
      try {
        p = await api("/api/preview", { role: "brain", machine: m.name, card: chosen.card });
      } catch (error) { clear(out).append(notice(error.message, "bad")); return; }
      if (!p.allowed && p.why !== "it is there already") { clear(out).append(notice(p.why, "bad")); return; }
      close();
      act("main", { machine: m.name, card: chosen.card, ...(p.to && p.to.mode ? { mode: p.to.mode } : {}) },
          (proposal) => mainIntro(proposal.preview || p), `Make ${m.name} the main machine`);
    });
  });
}
function mainIntro(p) {
  const main = p.main || {};
  const out = moveIntro(p);
  for (const said of out.querySelectorAll(".notice")) said.remove();      // said below, for the whole main role
  out.append(h("h3", { text: "What happens" }),
             h("ol", { class: "steps" }, ...["It checks: a quiet moment, its room, its own address; it builds the life's image there first if it is missing.",
                                              "The life pauses here (it saves as it stops); its volumes and your settings, keys included, are packed with every file's digest.",
                                              `They go to ${main.to} over its own encrypted link, are landed and checked there: every file, the record's chain, the checkpoint loading.`,
                                              `${main.to} takes the main role and starts the life and the console (the same console token).`,
                                              "Every other machine is told the new address; one that is off finds it by itself when it starts."].map((x) => h("li", { text: x }))));
  if ((main.stays || []).length) out.append(h("p", { class: "secondary", text: `Stays on ${main.from}: ${main.stays.join(", ")}. ${main.from} becomes an ordinary machine of the house, its copy of the life kept there, stopped.` }));
  for (const n of main.notes || []) out.append(h("p", { class: "secondary", text: n }));
  if ((main.follow || []).length) out.append(h("p", { class: "secondary", text: `They find it by themselves: ${main.follow.join(", ")}.` }));
  out.append(notice(`Any failure before the life runs on ${main.to} leaves everything here exactly as it was. Afterwards the console is at ${main.console} (this page tells you).`));
  return out;
}
function mainDone(job) {
  // The handover's last lines say where the console is now.
  const text = (job.lines || []).join("\n");
  const url = (text.match(/the console is (http:\/\/\S+?\/)[;,. ]/) || text.match(/its console: (http:\/\/\S+?\/)/) || [])[1] || "";
  const name = (text.match(/\[main\] done: (\S+) is the main machine/) || [])[1] || "";
  if (!job.ok || !name) return;
  dialog(`${name} is the main machine now`, (box, close) => {
    box.append(h("p", { text: `The life runs on ${name}, with everything it keeps. Its console is on ${name}, with the same console token; every other machine finds it by itself.` }),
               url ? h("p", {}, h("a", { href: url, text: url })) : null,
               state.info && state.info.demo ? h("p", { class: "secondary", text: "In this demonstration the same page goes on as its console: Machines shows each machine as it comes back." }) : null,
               h("div", { class: "actions" }, h("button", { class: "primary", text: "Close", onclick: close })));
  });
}
function removeMachine(m, blocks) {
  const parts = blocks.filter((b) => b.machine === m.name);
  const kept = parts.filter((b) => b.stateful);
  if (kept.length) {
    dialog(`Remove ${m.name}`, (box, close) => {
      box.append(notice(`${m.name} holds ${kept.map((b) => b.words).join(" and ")}: move ${kept.length > 1 ? "them" : "it"} to another machine first, with what ${kept.length > 1 ? "they keep" : "it keeps"} (drag it, or make another machine the main one), then remove ${m.name}.`, "bad"),
                 h("div", { class: "actions" }, h("button", { onclick: close, text: "Close" })));
    });
    return;
  }
  dialog(`Remove ${m.name} from the house`, (box, close) => {
    const fit = h("input", { type: "radio", name: "parts", value: "fit", checked: true });
    const none = h("input", { type: "radio", name: "parts", value: "none" });
    box.append(h("p", { class: "secondary", text: parts.length ? `It runs ${parts.map((b) => b.words).join(", ")}.` : "It runs no part now." }),
               parts.length ? h("div", { class: "checks" }, h("label", { class: "check" }, fit, "place its parts as fit would, on the machines that stay"),
                                h("label", { class: "check" }, none, "place them nowhere for now (I place them myself)")) : null,
               h("p", { class: "secondary", text: `Its device and its agent's key are revoked and it leaves the list: it can be added again later (paired anew). Its own data there is not touched.` }),
               h("div", { class: "actions" }, h("button", { onclick: close, text: "Cancel" }),
                 h("button", { class: "primary danger", text: "Continue", onclick: () => {
                   close();
                   act("remove_machine", { name: m.name, parts: none.checked ? "none" : "fit" }, null, `Remove ${m.name}`);
                 } })));
  });
}
function meterLine(what, percent, words, level) {
  const bar = h("span");
  bar.style.width = `${Math.max(0, Math.min(100, percent)).toFixed(1)}%`;
  return h("div", { class: "meterline" }, h("span", { class: "what", text: what }),
           h("div", { class: `meter ${level || ""}`, role: "meter", "aria-valuemin": "0", "aria-valuemax": "100",
                      "aria-valuenow": String(Math.round(percent)), "aria-label": `${what}: ${words}` }, bar),
           h("span", { class: "num", text: words }));
}
function drawMachines(view) {
  const body = clear($("machines-body"));
  if (view.error) { body.append(notice(`./hbp status says: ${view.error}`, "bad")); return; }
  const trip = view.trip || {};
  if (trip.where === "away") body.append(notice(`The life is away on a training trip to ${trip.host}: the machines at home wait. Moves wait until it is home.`));
  const plan = view.plan || {};
  const down = steppedDown();
  if (down) body.append(down);
  const banner = mainBanner(view);
  if (banner) body.append(banner);
  const top = h("div", { class: "row" });
  const online = view.machines.filter((m) => m.online && m.counted).length;
  top.append(h("span", { class: "secondary", text: `${view.machines.length} machine${view.machines.length === 1 ? "" : "s"}, ${online} reporting. ` +
                         (plan.saved ? `The placement was written ${when(plan.written)} by ${plan.by || "./hbp"}.` : "The placement shown is what ./hbp fit places: not saved as your plan yet.") }),
             h("span", { class: "spacer" }));
  if (!plan.saved) top.append(h("button", { text: "Keep this placement", onclick: () => act("place_auto", {}) }));
  top.append(h("button", { class: "primary", text: "Add a machine", onclick: addMachine }));
  body.append(top, h("div", { class: "legend", "aria-label": "The parts" },
                       ...ROLE_ORDER.filter((r) => r !== "shard" || (view.shards || []).length).map((r) => h("span", {}, swatch(r), ROLE_NAME[r]))));
  body.lastChild.style.margin = "10px 2px 12px";
  const grid = h("div", { class: "machines" });
  for (const m of view.machines) grid.append(machineCard(m, view.blocks));
  body.append(grid);
  if ((view.unplaced || []).length) {
    const tray = h("div", { class: "tray" });
    for (const u of view.unplaced) {
      tray.append(blockButton({ role: u.role, words: u.words, machine: null, card: null }),
                  h("span", { class: "secondary", text: u.why || "no machine here runs it yet" }));
    }
    body.append(h("div", { class: "grid" }, card("c12", "Not on a machine here", "Parts no machine of these runs now. Drag one onto a card to place it.", tray)));
  }
  body.append(houseCards(view));
}

// ---------------------------------------------------------------- the house: its world, its anchors, everything here
const KEPT_FROM = { file: "restored from its file", prev: "restored from the one before it", fresh: "a fresh house" };

// When the world last kept the house it keeps across restarts: its /api/house, asked through the manager.
async function houseKept(el) {
  try {
    const house = await api("/api/house");
    if (house.state === "on" && house.saved_at) {
      el.textContent = `The house was last kept ${new Date(house.saved_at * 1000).toLocaleString()}, every ${Math.round(house.every)} s; at the world's start, ${KEPT_FROM[house.restored_from] || house.restored_from}.`;
    } else if (house.state === "on") {
      el.textContent = `The house is kept every ${Math.round(house.every)} s across restarts: not yet since the world started (${KEPT_FROM[house.restored_from] || house.restored_from}).`;
    } else if (house.state === "off") {
      el.textContent = house.why ? `The world keeps no house: ${house.why}.` : "The world keeps no house across restarts (it runs without --house-state).";
    } else {
      el.textContent = `When the house was last kept: ${house.error || "the world did not answer"}.`;
    }
    if (house.state === "on" && house.same_house === false) {
      el.textContent += " It was kept in another house (the world started with another --home): the things, the doors, the lamps and where everyone was are as this house has them, and that house's file is set aside in the world's volume, renamed, never deleted.";
    }
  } catch (e) {
    el.textContent = "When the house was last kept: the world did not answer.";
  }
}

function houseCards(view) {
  const grid = h("div", { class: "grid house" });
  const set = state.settings || {};
  const world = set.world || {}, anchors = set.anchors || {}, people = set.people || {};
  const wc = card("c4", "The world", "Its library and the household acting on their own (the person-runner): set here, applied by Start.");
  if (!world.here) {
    wc.append(h("p", { class: "secondary", text: "The world runs on another machine: its library and its person-runner are set there (./hbp setup world)." }));
  } else {
    const lib = h("input", { type: "text", placeholder: "/srv/media", value: world.library || "", "aria-label": "Your library folder on this machine" });
    const runner = h("select", { "aria-label": "The person-runner" }, h("option", { value: "", text: `as it is (${world.people ? "on" : "off"})` }),
                     h("option", { value: "on", text: "on: they act on their own" }), h("option", { value: "off", text: "off" }));
    wc.append(h("label", { class: "secondary", text: "Library (films, books, music), an absolute folder" }), h("div", { class: "row" }, lib),
              h("label", { class: "secondary", text: "The person-runner" }), h("div", { class: "row" }, runner),
              h("div", { class: "row" }, h("span", { class: "spacer" }),
                world.library ? h("button", { class: "quiet", text: "No library", onclick: () => act("world_settings", { no_library: true }) }) : null,
                h("button", { text: "Save", onclick: () => act("world_settings", { ...(lib.value.trim() && lib.value.trim() !== world.library ? { library: lib.value.trim() } : {}), ...(runner.value ? { people: runner.value } : {}) },
                  () => notice("Saved in this machine's settings; Start (./hbp up) applies it: the world starts again.")) })));
  }
  wc.append(h("p", { class: "secondary", text: people.url ? `Each person's mind: ${people.url} (the household's models on ${people.machine}).` : "The household's models are placed nowhere: the people talk with templates, or through your phones." }),
            h("div", { class: "row" }, h("button", { text: "Visitors file again", title: "Written from the registry and given to the world, here or on the world PC through its agent",
                                                     onclick: () => act("visitors", {}) })));
  // The house kept across restarts (world/realistic/scripts/house_state.gd): when it was last kept, and where
  // the world runs, a fresh one behind a typed confirmation.
  const kept = h("p", { class: "secondary", text: "The house kept across restarts: asking the world ..." });
  wc.append(kept);
  houseKept(kept);
  if (world.here && world.kind !== "reference") {      // the reference world keeps no house to start fresh
    wc.append(h("div", { class: "row" }, h("button", { class: "danger", text: "Start the house fresh",
      title: "The world sets the house it kept aside (renamed, never deleted) and starts again with a fresh one",
      onclick: () => act("world_fresh", {}, () => h("p", { text: "The garden as new, every thing where the house puts it, the doors and lamps as they are built, the people where their day has them; the being's body comes back when the life joins. The house kept until now is renamed in the world's volume, not deleted." }), "Start the house fresh") })));
  }
  grid.append(wc);
  const ac = card("c4", "The anchors", "Another machine of the house that keeps the record's daily fingerprint, so a rewritten history shows.");
  const host = h("input", { type: "text", placeholder: "nas.lan", value: anchors.target || "", "aria-label": "The anchors' machine" });
  ac.append(h("div", { class: "row" }, host, h("button", { text: "Save", onclick: () => host.value.trim() && act("anchors", { host: host.value.trim() },
              () => notice("Then let its key in there, once (below), and Start (./hbp up) here.")) })));
  if (anchors.key) {
    const line = `./hbp setup anchors --key '${anchors.key}'`;
    const copy = h("button", { text: "Copy" });
    copy.addEventListener("click", () => copyText(line, copy));
    ac.append(h("p", { class: "secondary", text: `On ${anchors.target || "the anchors' machine"}, once:` }), h("pre", { text: line }), h("div", { class: "row" }, copy));
  }
  grid.append(ac);
  const ec = card("c4", "Everything here", `${view.here || "This machine"}: start, stop, or take in your new commit.`);
  ec.append(h("div", { class: "row" },
    h("button", { class: "primary", text: "Start", onclick: () => act("start", {}) }),
    h("button", { text: "Update", title: "Your new commit into the images and the life's own clone (./hbp update)", onclick: () => act("update", {}) }),
    h("button", { class: "danger", text: "Stop", onclick: () => act("stop", {}) })));
  ec.append(h("p", { class: "secondary", text: "Stop saves the life and stops everything here; its volumes are kept. Update builds the images again first." }));
  grid.append(ec);
  return grid;
}

// drag (mouse, pen, touch) and tap: a block moves to the lane it is dropped on; a tap opens the chooser
let drag = null;
function dragSource(node, block) {
  node.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    drag = { block, node, x: e.clientX, y: e.clientY, moved: false, ghost: null, over: null, id: e.pointerId };
    node.setPointerCapture(e.pointerId);
  });
  node.addEventListener("pointermove", (e) => {
    if (!drag || drag.node !== node) return;
    if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 6) return;
    if (!drag.moved) {
      drag.moved = true;
      node.classList.add("dragging");
      drag.ghost = node.cloneNode(true);
      drag.ghost.classList.add("ghost");
      document.body.append(drag.ghost);
    }
    drag.ghost.style.left = `${e.clientX + 8}px`;
    drag.ghost.style.top = `${e.clientY + 8}px`;
    const under = document.elementFromPoint(e.clientX, e.clientY);
    const lane = under ? under.closest(".lane") : null;
    if (drag.over && drag.over !== lane) drag.over.classList.remove("drop-ok");
    if (lane) lane.classList.add("drop-ok");
    drag.over = lane;
  });
  const end = (e, cancelled) => {
    if (!drag || drag.node !== node) return;
    const { moved, over, ghost } = drag;
    node.classList.remove("dragging");
    if (ghost) ghost.remove();
    if (over) over.classList.remove("drop-ok");
    drag = null;
    if (cancelled) return;
    if (!moved) { chooser(block); return; }
    if (over) {
      const card = over.dataset.card === "cpu" ? null : Number(over.dataset.card);
      openMove(block, over.dataset.machine, card);
    }
  };
  node.addEventListener("pointerup", (e) => end(e, false));
  node.addEventListener("pointercancel", (e) => end(e, true));
  node.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); chooser(block); } });
  node.addEventListener("click", (e) => { if (e.detail === 0) chooser(block); });     // a keyboard's click
}
function lanesOf(view) {
  const out = [];
  for (const m of view.machines) {
    if (!m.counted) continue;
    m.cards.forEach((c) => out.push({ machine: m.name, card: c.index, words: `${m.name} · card ${c.index} · ${c.name}` }));
    out.push({ machine: m.name, card: null, words: `${m.name} · CPU & RAM` });
  }
  return out;
}
function chooser(block) {
  const view = state.machines;
  if (!view) return;
  dialog(`Move ${ROLE_NAME[block.role] || block.role}`, (box, close) => {
    box.append(h("p", { class: "secondary", text: `Now: ${placeWords(block.machine ? block : null)}. Choose where it goes; you see the preview before anything moves.` }));
    if (block.role === "brain") {
      const mode = h("select", { "aria-label": "How the brain is held" },
                     ...["", "resident", "offload", "cpu"].map((m) => h("option", { value: m, text: m ? `${m}: ${MODE_WORDS[m]}` : "how the brain is held: keep or choose for the card" })));
      box.append(h("label", { text: "How the brain is held (your order: resident, then offload, then CPU)" }), mode);
      box.dataset.mode = "";
      mode.addEventListener("change", () => { box.dataset.mode = mode.value; });
    }
    const list = h("div", { class: "choices", role: "list" });
    for (const lane of lanesOf(view)) {
      if (lane.machine === block.machine && lane.card === block.card && block.role !== "brain") continue;
      const why = h("span", { class: "why", text: "…" });
      const b = h("button", { class: "choice", type: "button", role: "listitem" }, h("span", { text: lane.words }), why);
      b.addEventListener("click", () => { close(); openMove(block, lane.machine, lane.card, box.dataset.mode || ""); });
      list.append(b);
      api("/api/preview", { role: block.role, machine: lane.machine, card: lane.card, mode: "" })
        .then((p) => { clear(why).append(p.allowed ? status("good", "fits") : status(p.why === "it is there already" ? "off" : "bad", p.why)); })
        .catch(() => { why.textContent = ""; });
    }
    box.append(list, h("div", { class: "actions" }, h("button", { onclick: close, text: "Cancel" })));
  });
}
function memoryBar(memory, role) {
  const parts = memory.parts || [];
  const total = Math.max(memory.usable_gb, memory.holds_gb + memory.need_gb, 0.1);
  const seg = h("div", { class: "seg tall", role: "img",
                         "aria-label": `${memory.on}: ${gb(memory.holds_gb)} held, ${gb(memory.need_gb)} for this part, ${gb(memory.usable_gb)} usable` });
  const add = (cls, value, label, text) => {
    if (!(value > 0)) return;
    const span = h("span", { class: cls });
    span.style.flexGrow = String(value / total);
    if (text && value / total > 0.16) {
      span.textContent = text;
      span.style.color = cls.includes("r-world") || cls.includes("r-teacher") ? "#0b0b0b" : "#ffffff";
    }
    hoverable(span, () => gb(value), () => label);
    seg.append(span);
  };
  for (const p of parts) add(`part r-${p.role}`, p.gb, `${ROLE_NAME[p.role]}, there already`, gb(p.gb, 1));
  add(`part r-${role}`, memory.need_gb, `${ROLE_NAME[role]}, moving here`, gb(memory.need_gb, 1));
  const free = memory.usable_gb - memory.holds_gb - memory.need_gb;
  if (free > 0) add("free", free, "left free", "");
  else if (free < 0) add("over", -free, "over what is usable", gb(-free));
  const legend = h("div", { class: "legend" },
                   ...parts.map((p) => h("span", {}, swatch(p.role), `${ROLE_NAME[p.role]} (there)`)),
                   h("span", {}, swatch(role), `${ROLE_NAME[role]} (moving)`),
                   h("span", {}, h("span", { class: "sw" }), free >= 0 ? "free" : `over what is usable by ${gb(-free)}`));
  legend.lastChild.firstChild.style.background = free >= 0 ? css("--grid") : css("--critical");
  return [seg, legend];
}
function speedChart(preferred, chosen, budget) {
  // One series, a dot a path (seconds a moment, log scale); a tick of the world is a dashed reference
  // line with its name and number. A path that cannot be says why.
  const rows = preferred || [];
  // Drawn at the width it is shown at (a phone's dialog is narrow), so its words stay their size.
  const W = Math.round(Math.min(600, Math.max(300, window.innerWidth - 90))), L = W < 460 ? 100 : 150, R = 60;
  const row = 34, H = rows.length * row + 26;
  const svgNode = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Seconds a moment, by how the brain is held (log scale)" });
  svgNode.style.width = "100%";
  const X = (v) => L + logShare(v) * (W - L - R);
  const base = rows.length * row + 4;
  s("line", { x1: L, y1: base, x2: W - R, y2: base, stroke: css("--axis") }, svgNode);
  const bx = X(budget);
  // The tick's name and number under its line; another tick's number only where it does not meet it.
  const named = `${budget} s: a tick`, half = named.length * 3.2 + 10;
  for (const t of LOG.ticks) {
    s("line", { x1: X(t), y1: base, x2: X(t), y2: base + 4, stroke: css("--axis") }, svgNode);
    if (t !== budget && Math.abs(X(t) - bx) < half + String(t).length * 3.2) continue;
    const label = s("text", { x: X(t), y: base + 16, "text-anchor": "middle", fill: css("--text-secondary"), "font-size": 11 }, svgNode);
    label.textContent = t === budget ? named : `${t}`;
  }
  s("line", { x1: bx, y1: 2, x2: bx, y2: base, stroke: css("--text-secondary"), "stroke-width": 1.5, "stroke-dasharray": "6 4" }, svgNode);
  rows.forEach((r, i) => {
    const y = 6 + i * row;
    const t = s("text", { x: 0, y: y + 15, fill: css("--text-primary"), "font-size": 12.5, "font-weight": r.mode === chosen ? 700 : 400 }, svgNode);
    t.textContent = `${i + 1}. ${r.mode}${r.mode === chosen ? (W < 460 ? " (this)" : " (this move)") : ""}`;
    const g = s("g", { class: "bar" }, svgNode);
    s("rect", { x: L, y: y - 4, width: W - L, height: row, class: "hit" }, g);
    const v = r.speed && r.speed.moment;
    if (v === null || v === undefined) {
      const n = s("text", { x: bx - L < 110 ? bx + 6 : L + 6, y: y + 15, fill: css("--text-secondary"), "font-size": 12 }, g);
      n.textContent = r.why ? "cannot be here" : "no estimate";
    } else {
      const x1 = X(v);
      s("circle", { cx: x1, cy: y + 10, r: 6, fill: css("--s1"), stroke: css("--surface-1"), "stroke-width": 2,
                    opacity: r.mode === chosen ? 1 : 0.6 }, g);
      // The value past the dot, and past the tick's line where the two are close.
      const n = s("text", { x: (Math.abs(x1 - bx) < 48 ? Math.max(x1, bx) : x1) + 10, y: y + 14, fill: css("--text-primary"),
                            "font-size": 12, class: "num" }, g);
      n.textContent = secs(v);
    }
    hoverable(g, () => v === null || v === undefined ? (r.why ? "cannot be here" : "no estimate") : secs(v),
              () => r.why || `${MODE_WORDS[r.mode]}${r.speed && r.speed.how ? " · " + r.speed.how : ""}`);
  });
  return svgNode;
}
function learningLine(learned) {
  if (!learned) return "";
  return `It learns ${learned.day.toFixed(2)} h of world time an hour by day, ${learned.infancy.toFixed(2)} h in its accelerated infancy, ` +
         `and its nights train ${Number(learned.night).toLocaleString()} windows an hour (${howWord(learned.how)}).`;
}
function moveIntro(p) {
  const out = h("div");
  out.append(h("p", { class: "secondary", text: `From ${placeWords(p.from)} to ${placeWords(p.to)}${p.to.mode ? ", " + MODE_WORDS[p.to.mode] : ""}.` }));
  if (p.warning) out.append(notice(p.warning, "warn"));
  if (p.memory) {
    out.append(h("h3", { text: `Memory on ${p.memory.on}` }), ...memoryBar(p.memory, p.role),
               h("p", { class: "secondary", text: `It needs ${gb(p.memory.need_gb)}; what is there holds ${gb(p.memory.holds_gb)}; ${gb(p.memory.usable_gb)} is usable (all of it less its headroom). ` +
                        (p.memory.brain_card_streams ? "On the offload path the card computes the heaviest layers from RAM: the brain's memory is the machine's RAM." : "") }));
  }
  if (p.speed) {
    out.append(h("h3", { text: "How fast it thinks: a moment, against a tick of the world (0.2 s)" }),
               speedChart(p.preferred, p.speed.mode, p.speed.budget));
    const sp = p.speed;
    const said = sp.moment === null ? "No estimate for this path yet (./hbp fit --measure times it on the machine)" :
      `${secs(sp.moment)} a moment (${howWord(sp.how)}): ${paceWords(sp.moment, sp.budget)}`;
    out.append(h("p", { class: "secondary", text: `${said}. Your order: resident on a large card, then offload, then the CPU: this is ${sp.rank} of ${sp.of}.` }));
    for (const r of (p.preferred || []).filter((r) => r.why && r.mode !== sp.mode)) {
      out.append(h("p", { class: "secondary", text: `${r.mode[0].toUpperCase()}${r.mode.slice(1)} cannot be here: ${r.why}.` }));
    }
    if (sp.learning) out.append(h("p", { class: "secondary", text: learningLine(sp.learning) }));
  }
  if (p.senses_speed && p.senses_speed.before && p.senses_speed.after) {
    // A move of the senses changes the brain's moment: their encoders' time counts where they run.
    const before = p.senses_speed.before.moment, after = p.senses_speed.after.moment;
    if (before !== null && before !== undefined && after !== null && after !== undefined) {
      out.append(h("h3", { text: "How fast it thinks, with its senses there" }),
                 h("p", { class: "secondary", text: `A moment: ${secs(before)} now, ${secs(after)} with its senses there (${paceWords(after, p.senses_speed.after.budget)}).` }));
    }
  }
  if ((p.restarts || []).length) {
    out.append(h("h3", { text: "What restarts" }),
               h("ul", { class: "restarts" }, ...p.restarts.map((r) => h("li", {}, h("b", { text: r.machine || "?" }), `: ${r.what}`,
                                                                    r.services && r.services.length ? h("span", { class: "secondary", text: ` (${r.services.join(", ")})` }) : null))));
  }
  if (p.stateful && p.from && p.to && p.from.machine !== p.to.machine) {
    out.append(notice("It moves with everything it keeps: it pauses at a quiet moment (never in its night), its data is packed, sent, landed and checked whole on the new machine, then it starts there. The old machine keeps its copy until the new one runs. Any failure leaves it running where it was."));
  }
  return out;
}
async function openMove(block, machine, card, mode = "") {
  let p;
  try {
    p = await api("/api/preview", { role: block.role, machine, card, mode });
  } catch (error) {
    dialog("Not possible", (box, close) => box.append(notice(error.message, "bad"), h("div", { class: "actions" }, h("button", { onclick: close, text: "Close" }))));
    return;
  }
  if (!p.allowed) {
    dialog(`Move ${ROLE_NAME[block.role]} to ${placeWords({ machine, card })}`, (box, close) => {
      box.append(notice(p.why, p.why === "it is there already" ? "" : "bad"));
      if (p.memory) box.append(moveIntro(p));
      box.append(h("div", { class: "actions" }, h("button", { onclick: close, text: "Close" })));
    });
    return;
  }
  const crossing = p.stateful && p.from && p.from.machine && p.from.machine !== machine;
  if (crossing && block.role === "brain") {
    // The life goes to another machine with the main role: the console, the plan and every key with it.
    act("main", { machine, card, ...(p.to.mode ? { mode: p.to.mode } : {}) }, (proposal) => mainIntro(proposal.preview || p),
        `Make ${machine} the main machine`);
    return;
  }
  act(crossing ? "move" : "place", { role: block.role, machine, card, ...(p.to.mode ? { mode: p.to.mode } : {}) },
      (proposal) => moveIntro(proposal.preview || p),
      `Move ${ROLE_NAME[block.role] || block.role} to ${placeWords({ machine, card })}${crossing ? ", with all it keeps" : ""}`);
}
function addMachine() {
  const roles = ["encoders", "teacher", "asr", "people", "aux", "gateway", "core"];
  dialog("Add a machine", (box, close) => {
    const name = h("input", { type: "text", placeholder: "laptop", autocomplete: "off", "aria-label": "Its name" });
    const cardPlan = h("select", { "aria-label": "Its card" }, h("option", { value: "", text: "it reads its own card when it joins" }),
                       ...["32gb", "16gb", "12gb", "8gb-pascal"].map((c) => h("option", { value: c, text: c })));
    const boxes = roles.map((r) => h("label", { class: "check" }, h("input", { type: "checkbox", value: r }), r));
    box.append(h("p", { class: "secondary", text: "The main machine pairs it and shows one line to run on the new machine, once, with a Copy button. When it has joined it appears here, and its parts are moved onto it from this page." }),
               h("label", { text: "Its name on the home network" }), name,
               h("label", { text: "Its card's plan (optional)" }), cardPlan,
               h("label", { text: "What it may run (optional: otherwise it takes what its card can run, never the gateway or a core shard)" }), h("div", { class: "checks" }, ...boxes),
               h("h3", { text: "On the new machine, once" }),
               h("pre", { text: bootstrap() }),
               h("div", { class: "actions" }, h("button", { onclick: close, text: "Cancel" }),
                 h("button", { class: "primary", text: "Pair it", onclick: () => {
                   const chosen = boxes.map((b) => b.firstChild).filter((c) => c.checked).map((c) => c.value);
                   close();
                   act("add_machine", { name: name.value.trim(), ...(chosen.length ? { roles: chosen } : {}), ...(cardPlan.value ? { card: cardPlan.value } : {}) },
                       () => h("p", { class: "secondary", text: "The join code is a password for that machine until it is revoked; it is shown once, in the output below." }));
                 } })));
  });
}
function bootstrap() {
  // What a new machine runs once, as the manager says it (its repository's address included).
  return ((state.info && state.info.bootstrap) || []).join("\n");
}
function joinDialog(job) {
  // After Pair it: the one line ./hbp add printed, to run on the new machine, and its join followed here
  // until its agent connects. The line holds the join code, shown once: it is never kept by the page.
  const lines = job.lines || [];
  const line = (lines.find((l) => l.trim().startsWith("./hbp add --join")) || "").trim();
  const name = ((lines.join("\n").match(/Enrolled (\S+?)\./) || [])[1]) || "the new machine";
  if (!line) return;
  let timer = null;
  const close = dialog(`Run this once on ${name}`, (box, done) => {
    const copy = h("button", { class: "primary", text: "Copy" });
    copy.addEventListener("click", () => copyText(line, copy));
    const waiting = h("p", {}, status("warn", `Waiting for ${name} to join…`));
    const then = h("div");
    box.append(h("p", { class: "secondary", text: `In ${name}'s copy of this repository, as you. It joins, sets up what its card can run, fetches the models those need, starts, and connects its agent. Nothing else needs typing there.` }),
               h("pre", { text: line }),
               h("div", { class: "actions" }, copy),
               h("details", {}, h("summary", { text: `First time on ${name}: Docker, its driver, this repository` }), h("pre", { text: bootstrap() })),
               waiting, then,
               h("div", { class: "actions" }, h("button", { text: "Close", onclick: () => { clearInterval(timer); done(); } })));
    timer = setInterval(async () => {
      if (!box.isConnected) { clearInterval(timer); return; }
      try {
        const view = await api("/api/machines");
        const m = (view.machines || []).find((x) => x.name === name);
        if (!m || !m.agent || !m.agent.connected) return;
        clearInterval(timer);
        clear(waiting).append(status("good", `${name} has joined: its agent is connected.`));
        clear(then).append(h("p", { class: "secondary", text: "Move parts onto it in Machines, or let fit place every part across the machines there are now." }),
                           h("div", { class: "actions" }, h("button", { class: "primary", text: "Place every part as fit would",
                             onclick: () => { done(); act("place_auto", {}); } })));
      } catch (error) { /* keep waiting */ }
    }, 3000);
  });
  return close;
}
async function copyText(text, button) {
  // The clipboard API needs a secure page; the console on the home network is plain http, so a hidden
  // field is selected and copied the older way, and failing that the owner is asked to copy it.
  const said = (word) => { button.textContent = word; setTimeout(() => { button.textContent = "Copy"; }, 1800); };
  try {
    await navigator.clipboard.writeText(text);
    said("Copied");
    return;
  } catch (error) { /* not a secure page: below */ }
  const area = h("textarea", { readonly: true, "aria-hidden": "true", style: "position:fixed;opacity:0;left:0;top:0" });
  area.value = text;
  document.body.append(area);
  area.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch (error) { ok = false; }
  area.remove();
  said(ok ? "Copied" : "Select it and copy");
}

// ---------------------------------------------------------------- Scale
function whatIfRow(view) {
  const row = h("div", { class: "whatif", role: "group", "aria-label": "What if" });
  const chips = [...state.whatifs.with.map((w) => ["with", w]), ...state.whatifs.without.map((w) => ["without", w])];
  for (const [kind, w] of chips) {
    row.append(h("span", { class: "chip" }, `${kind === "with" ? "+" : "−"} ${w}`,
                 h("button", { "aria-label": `Remove ${w}`, text: "×", onclick: () => { state.whatifs[kind] = state.whatifs[kind].filter((x) => x !== w); loadScale(); } })));
  }
  const machines = (view && view.machines) || [];
  const named = machines.filter((m) => m.source !== "with" && m.counted);
  const what = h("select", { "aria-label": "What if" },
                 h("option", { value: "", text: "What if…" }),
                 ...named.filter((m) => m.kind !== "spark" && m.kind !== "cloud").map((m) => h("option", { value: `ram:${m.name}`, text: `${m.name} had twice the RAM` })),
                 ...named.filter((m) => m.kind !== "spark").flatMap((m) => ["3090", "4090", "5090"].map((c) => h("option", { value: `card:${m.name}:${c}`, text: `${m.name} had an RTX ${c} too` }))),
                 ...[["gpu:16gb", "another PC with a 16 GB card"], ["gpu:32gb", "another PC with a 32 GB card"], ["1080", "another PC with a GTX 1080"],
                     ["spark", "a DGX Spark"], ["cloud:h100-80gb", "a rented H100 (a trip)"]].map(([v, t]) => h("option", { value: `with:${v}`, text: t })),
                 ...named.map((m) => h("option", { value: `without:${m.name}`, text: `without ${m.name}` })));
  what.addEventListener("change", () => {
    const v = what.value;
    if (!v) return;
    const [kind, a, b] = v.split(":");
    const m = machines.find((x) => x.name === a);
    if (kind === "ram" && m) state.whatifs.with.push(describe(m, { ram: m.memory * 2 }));
    else if (kind === "card" && m) state.whatifs.with.push(describe(m, { card: b }));
    else if (kind === "with") state.whatifs.with.push(v.slice(5));
    else if (kind === "without") state.whatifs.without.push(a);
    loadScale();
  });
  row.append(what);
  if (chips.length) row.append(h("button", { class: "quiet", text: "As they are", onclick: () => { state.whatifs = { with: [], without: [] }; loadScale(); } }));
  return row;
}
function describe(m, change) {
  // A machine described anew for ./hbp fit --with: NAME=cpu:RAMgb+CARD+CARD:CORESxGHZvec.
  const names = { "GeForce GTX 1080": "1080", "GeForce GTX 1070": "1070", "GeForce RTX 2060": "2060", "GeForce GTX 1080 Ti": "1080ti",
                  "GeForce RTX 3090": "3090", "GeForce RTX 4090": "4090", "GeForce RTX 5090": "5090", "GeForce RTX 5080": "5080" };
  const cards = (m.cards || []).map((c) => names[c.name] || `${Math.round(c.memory / 2 ** 30)}gb`);
  if (change.card) cards.push(change.card);
  const ram = Math.round((change.ram || m.memory) / 2 ** 30);
  const cpu = m.cpu || {};
  const vec = { 64: "avx512", 32: "avx2", 16: "avx" }[cpu.flops_per_cycle] || "";
  const tail = cpu.cores && cpu.ghz ? `:${cpu.cores}x${cpu.ghz}${vec}` : "";
  return `${m.name}=cpu:${ram}gb${cards.map((c) => "+" + c).join("")}${tail}`;
}
async function loadScale() {
  const q = new URLSearchParams();
  state.whatifs.with.forEach((w) => q.append("with", w));
  state.whatifs.without.forEach((w) => q.append("without", w));
  const body = $("scale-body");
  if (body.firstChild) body.classList.add("counting");
  let answer;
  try {
    answer = await api(`/api/scale?${q}`);
  } catch (error) {
    body.classList.remove("counting");
    clear(body).append(notice(error.message, "bad"));
    return;
  }
  if (answer.state === "counting") {
    if (!body.firstChild) body.append(notice("Counting the sizes (about half a minute)…"));
    clearTimeout(state.timers.scale);
    state.timers.scale = setTimeout(loadScale, 2000);
    return;
  }
  body.classList.remove("counting");
  state.scale = answer;
  drawScale(answer);
}
function drawScale(answer) {
  const body = clear($("scale-body"));
  if (answer.state === "failed") { body.append(whatIfRow(null), notice(`./hbp fit could not answer: ${answer.why}`, "bad")); return; }
  const r = answer.result || {};
  body.append(whatIfRow(r));
  const sized = r.sizes || {};
  const rows = sized.rows || [];
  if (!rows.length) { body.append(notice(r.sizes_why || "Nothing counted."), card("", "Where each part runs", "", h("pre", { text: JSON.stringify(r.placement || {}, null, 1) }))); return; }
  const place = r.placement || {};
  const core = place.core;
  const brain = sized.brain;
  const grid = h("div", { class: "grid" });
  const best = rows.find((x) => x.preset === sized.recommended);
  grid.append(card("c3 tile", "", "", h("div", { class: "label", text: "Recommended for a new brain" }),
                   h("div", { class: "value", text: sized.recommended || "none fits" }),
                   h("div", { class: "note", text: best ? `${best.trainable_b.toFixed(2)}B trainable · ${best.language ? "understands language" : "no language of its own"}` : "" })));
  grid.append(card("c3 tile", "", "", h("div", { class: "label", text: "Largest that fits" }), h("div", { class: "value", text: sized.largest || "none" }),
                   h("div", { class: "note", text: sized.grown ? `./hbp grow reaches ${sized.grown.trainable_b.toFixed(2)}B from it` : "" })));
  const speed = best && best.speed;
  grid.append(card("c3 tile", "", "", h("div", { class: "label", text: "Its moment (recommended)" }), h("div", { class: "value", text: speed ? secs(speed.moment) : "–" }),
                   h("div", { class: "note", text: speed ? `${speed.moment <= state.info.budget ? "real time" : slower(speed.moment, state.info.budget)} · ${(speed.night_windows || 0).toLocaleString()} windows a night · ${howWord(speed.how)}` : "no estimate for its card yet" })));
  grid.append(card("c3 tile", "", "", h("div", { class: "label", text: "Held on" }), h("div", { class: "value", text: core || "–" }),
                   h("div", { class: "note", text: sized.path ? `${sized.path}${place.brain_card ? ", card " + place.brain_card.split(":")[1] : ""}` : (place.trip ? "a training trip" : "") })));
  body.append(grid);
  const chart = card("c12", `Brain sizes on ${core}`, "Each size: memory by day and by night against what the machine has, whether it fits, and how long a moment takes against a tick of the world (0.2 s: real time). Recommended and largest are marked.");
  chart.append(h("div", { class: "legend" }, h("span", {}, h("span", { class: "sw r-brain" }), "by day"),
                 h("span", {}, h("span", { class: "sw r-teacher" }), "by night"),
                 h("span", { text: "- - - what it has (memory) · a tick, 0.2 s (a moment, log scale)" }),
                 h("span", { class: "spacer" }),
                 h("button", { class: "toggle", "aria-pressed": String(state.numbers), text: state.numbers ? "Hide the numbers" : "Show the numbers",
                               onclick: () => { state.numbers = !state.numbers; drawScale(answer); } })));
  chart.append(sizesTable(rows, sized, brain));
  if (state.numbers) chart.append(numbersTable(rows));
  const g2 = h("div", { class: "grid" }, chart);
  if ((sized.learning || []).length) g2.append(learningCard(sized.learning));
  body.append(g2);
  const verdict = card("c6", "What fit says", "");
  for (const line of (r.verdict || []).length ? r.verdict : verdictLines(sized)) verdict.append(h("p", { text: line }));
  verdict.append(h("div", { class: "row" }, h("span", { class: "spacer" }),
    h("button", { text: "Measure here", title: "./hbp fit --measure: each path timed on this machine, random weights; the life stopped first",
                  onclick: () => act("fit_measure", {}, () => notice("Stop the life first (Machines: Stop): it times the brain here on each path, with random weights; an hour or so. Born as / Keep this placement then take the fastest.")) })));
  const grow = card("c6", "Grow the living brain", "./hbp grow --plan: the largest it now has room for, reached over the next nights in steps.");
  const growBody = h("div", { text: "…" });
  grow.append(growBody);
  api("/api/grow").then((g) => {
    clear(growBody).append(h("pre", { text: (g.lines || []).join("\n") || "no plan" }));
    growBody.append(h("div", { class: "row" }, h("span", { class: "spacer" }),
                      h("button", { class: "primary", text: "Grow", disabled: brain && brain.grow ? null : true, onclick: () => act("grow", { per_night: 1 }) })));
  }).catch((e) => { growBody.textContent = e.message; });
  body.append(h("div", { class: "grid" }, verdict, grow));
}
function verdictLines(sized) {
  const out = [];
  if (sized.recommended) out.push(`Recommended: ${sized.recommended}${sized.recommended_roomy ? ", with room to spare." : ", at the edge of the estimates."}`);
  if (!sized.language_fits) out.push("Nothing that understands language fits these machines whole.");
  if (sized.brain) out.push(`The living brain keeps its own size (${sized.brain.trainable_b.toFixed(2)}B): it is never cut down; its nights train what fits.`);
  return out;
}
function sizesTable(rows, sized, brain) {
  const memMax = Math.max(...rows.map((r) => Math.max(r.day_gb || 0, r.night_gb || 0, r.device_gb || 0))) * 1.06;
  const budget = state.info.budget;
  const table = h("table", { class: "sizes" });
  table.append(h("colgroup", {}, h("col"), h("col", { class: "c-mem" }), h("col"), h("col", { class: "c-spd" }), h("col")));
  table.append(h("thead", {}, h("tr", {}, h("th", { text: "Size" }), h("th", { text: "Memory: day and night (GB)" }), h("th", { text: "Fits" }),
                                   h("th", { text: "A moment (s, log scale)" }), h("th", { text: "Its nights" }))));
  const tbody = h("tbody");
  tbody.append(h("tr", { class: "axisrow" }, h("td"), h("td", { class: "axis" }, axis(memMax, [0, 32, 64, 96, 128, 192, 256, 384, 512].filter((v) => v <= memMax / 1.04))),
                  h("td"), h("td", { class: "axis" }, logAxis()), h("td")));
  for (const r of rows) {
    const marks = [];
    if (r.preset === sized.recommended) marks.push("recommended");
    if (r.preset === sized.largest) marks.push("largest that fits");
    const tr = h("tr", { class: marks.length ? "mark" : "" });
    tr.append(h("td", {}, h("div", { class: "pname", text: r.preset }),
                h("div", { class: "pmeta", text: `${r.trainable_b.toFixed(2)}B · ${r.language ? "language" : "no language"}${r.path && r.path !== "spark" && r.path !== "card" ? " · " + r.path : ""}` }),
                marks.length ? h("div", { class: "marks" }, ...marks.map((m) => h("span", { class: "badge", text: m }))) : null));
    tr.append(h("td", { "data-label": "Memory by day and by night, against what it has (GB)" }, memBars(r, memMax)));
    const fit = r.fits ? status("good", "fits") : r.lives ? status("warn", "by day only") : status("bad", "no");
    tr.append(h("td", {}, fit));
    tr.append(h("td", { "data-label": `A moment, log scale (a tick: ${budget} s)` }, speedBar(r, budget)));
    const nightWords = nightsWords(r);
    tr.append(h("td", { class: "nightw", text: nightWords }));
    if (!brain) {
      const born = h("button", { class: "quiet", text: "Born as this", disabled: r.fits ? null : true,
                                 onclick: () => act("fit_apply", { preset: r.preset }) });
      tr.lastChild.append(h("div", {}, born));
    }
    tbody.append(tr);
  }
  table.append(tbody);
  return h("div", { class: "scrollx" }, table);
}
function nightsWords(r) {
  const n = r.night || {};
  if (n.mode === "partial") return `${(n.layers || []).length} of its ${n.total} layers a night, every layer in ${n.every} nights`;
  if (n.mode === "rest") return "rests: not one layer fits";
  if (n.mode === "across") return "whole, across the core shards";
  return "whole";
}
// The size table's bars are HTML, placed by percent of one shared scale per column, so every row,
// its reference line and the axis above line up at any width.
const SPEED_SPAN = 82;            // per cent of the speed column the scale spans (the rest is for the value)
function axis(max, ticks, span = 100) {
  const node = h("div", { class: "axisx", "aria-hidden": "true" });
  for (const t of ticks) {
    const tick = h("span", { text: String(t) });
    tick.style.left = `${t / max * span}%`;
    node.append(tick);
  }
  return node;
}
function hbar(left, width, cls, top) {
  const node = h("span", { class: `b ${cls || ""}` });
  node.style.left = `${left}%`;
  node.style.width = `${Math.max(width, 0.4)}%`;
  if (top !== undefined) node.style.top = `${top}px`;
  return node;
}
function refLine(at) {
  const node = h("span", { class: "ref", "aria-hidden": "true" });
  node.style.left = `${at}%`;
  return node;
}
function memBars(r, max) {
  const node = h("div", { class: "hbar", role: "img",
                          "aria-label": `${r.preset}: ${gb(r.day_gb, 0)} by day, ${gb(r.night_gb, 0)} by night, of ${gb(r.device_gb, 0)}` });
  node.append(h("span", { class: "base" }));
  for (const [value, role, top, label] of [[r.day_gb || 0, "brain", 5, "by day"], [r.night_gb || 0, "teacher", 19, "by night (training)"]]) {
    const b = hbar(0, value / max * 100, `r-${role}`, top);
    b.style.background = roleColor(role);
    hoverable(b, () => gb(value, 0), () => `${r.preset} · ${label} · of ${gb(r.device_gb, 0)} it has`);
    node.append(b);
  }
  node.append(refLine((r.device_gb || 0) / max * 100));
  return node;
}
function logAxis() {
  const node = h("div", { class: "axisx", "aria-hidden": "true" });
  for (const t of LOG.ticks) {
    const tick = h("span", { text: String(t) });
    tick.style.left = `${logShare(t) * SPEED_SPAN}%`;
    node.append(tick);
  }
  return node;
}
function speedBar(r, budget) {
  // A dot at the moment's seconds (log scale), the tick of the world a dashed line.
  const v = r.speed && r.speed.moment;
  const node = h("div", { class: "hbar", role: "img",
                          "aria-label": v === null || v === undefined ? `${r.preset}: no estimate` : `${r.preset}: ${secs(v)} a moment` });
  node.append(h("span", { class: "base" }));
  const ref = logShare(budget) * SPEED_SPAN;
  node.append(refLine(ref));
  if (v === null || v === undefined) {
    const n = h("span", { class: "v quiet", text: "no estimate for this card" });
    n.style.left = `calc(${ref}% + 6px)`;
    node.append(n);
  } else {
    const at = logShare(v) * SPEED_SPAN;
    const dot = h("span", { class: "dot" });
    dot.style.left = `${at}%`;
    hoverable(dot, () => secs(v), () => `${r.preset} · ${paceWords(v, budget)} · ${howWord(r.speed.how)}; ${(r.speed.night_windows || 0).toLocaleString()} windows a night`);
    const label = h("span", { class: "v", text: secs(v) });
    // The value past the dot, and past the tick's line where the two are close.
    label.style.left = `calc(${Math.abs(at - ref) < 9 ? Math.max(at, ref) : at}% + 10px)`;
    node.append(dot, label);
  }
  return node;
}
function learningCard(learning) {
  // How fast each brain learns on each path: three different measures, so numbers in a table, one a cell.
  const c = card("c12", "How fast it learns", "Hours of world time it lives in an hour of ours, by day (real time is 1.00) and in its accelerated infancy, and the 2 s windows its nights train in an hour: brain/growth/speed.py's figures for each path, estimated until ./hbp fit --measure times them here.");
  const t = h("table", { class: "plain learning" });
  t.append(h("thead", {}, h("tr", {}, ...["Brain", "Where", "A moment", "By day (h an hour)", "Infancy (h an hour)", "Night (windows an hour)", ""]
    .map((x, i) => h("th", { text: x, class: i >= 2 && i <= 5 ? "n" : "" })))));
  const tb = h("tbody");
  for (const brain of learning) {
    (brain.paths || []).forEach((p, i) => {
      // On a phone each path is a block of four figures, each with its name (data-label).
      tb.append(h("tr", { class: i === 0 ? "first" : "" }, h("td", { class: "brain", text: i === 0 ? brain.preset : "" }),
                  h("td", { class: "where", text: p.label }),
                  h("td", { class: "n", "data-label": "a moment", text: p.moment !== undefined ? secs(p.moment) : "–" }),
                  h("td", { class: "n", "data-label": "by day", text: (+p.day).toFixed(2) }),
                  h("td", { class: "n", "data-label": "infancy", text: (+p.infancy).toFixed(2) }),
                  h("td", { class: "n", "data-label": "night", text: Number(p.night).toLocaleString() }),
                  h("td", { class: "secondary how", text: howWord(p.how) })));
    });
  }
  t.append(tb);
  c.append(h("div", { class: "scrollx" }, t));
  return c;
}
function numbersTable(rows) {
  const t = h("table", { class: "plain" });
  t.append(h("thead", {}, h("tr", {}, ...["preset", "trainable", "language", "day GB", "night GB", "has GB", "fits", "path", "s a moment", "windows a night", "its nights"].map((x) => h("th", { text: x })))));
  const tb = h("tbody");
  for (const r of rows) {
    tb.append(h("tr", {}, h("td", { text: r.preset }), h("td", { class: "n", text: `${r.trainable_b.toFixed(2)}B` }), h("td", { text: r.language_words }),
                h("td", { class: "n", text: (r.day_gb || 0).toFixed(1) }), h("td", { class: "n", text: (r.night_gb || 0).toFixed(1) }),
                h("td", { class: "n", text: (r.device_gb || 0).toFixed(0) }), h("td", { text: r.fits ? "yes" : r.lives ? "by day" : "no" }),
                h("td", { text: r.path || "" }), h("td", { class: "n", text: r.speed ? secs(r.speed.moment) : "–" }),
                h("td", { class: "n", text: r.speed ? (r.speed.night_windows || 0).toLocaleString() : "–" }), h("td", { text: nightsWords(r) })));
  }
  t.append(tb);
  return h("div", { class: "scrollx" }, h("h3", { text: "The numbers" }), t);
}

// ---------------------------------------------------------------- Nights
function phaseColor(name, i) { const k = PHASES.indexOf(name); return css(`--s${((k < 0 ? i : k) % 8) + 1}`); }
function drawNights(data) {
  const body = clear($("nights-body"));
  const night = data.night || {};
  const grid = h("div", { class: "grid" });
  if (!night.phases) {
    grid.append(card("c12", "Last night", data.error ? `The record could not be read: ${data.error}` : "No night in the record yet: the first comes at 01:00 on the house's clock."));
  } else {
    const kept = night.abandoned ? status("bad", `abandoned in ${night.abandoned}: nothing of it saved`) : night.saved === false ? status("warn", "not saved") : night.kept ? status("good", "changes kept and saved") : status("off", "nothing changed the brain");
    const c = card("c12", `Last night${night.window ? ", " + night.window : ""}`, `${night.began ? "Slept " + night.began + " to " + (night.ended || "…") : ""}`);
    c.append(h("div", { class: "row" }, kept));
    const total = night.phases.reduce((a, p) => a + (+p.minutes || 0), 0) || 1;
    const seg = h("div", { class: "seg tall", role: "img", "aria-label": `The night's phases: ${night.phases.map((p) => `${p.phase} ${Math.round(p.minutes)} min`).join(", ")}` });
    seg.style.margin = "10px 0 6px";
    night.phases.forEach((p, i) => {
      const span = h("span", {});
      const color = phaseColor(p.phase, i);
      span.style.background = color;
      span.style.flexGrow = String((+p.minutes || 0.2) / total);
      if ((+p.minutes || 0) / total > 0.09) {
        span.textContent = `${Math.round(p.minutes)} min`;
        span.style.color = ["consolidate", "relive"].includes(p.phase) && !isDark() ? "#ffffff" : inkOn(color);
      }
      hoverable(span, () => `${Math.round(p.minutes)} min`, () => `${p.phase}: ${p.summary || ""}`);
      seg.append(span);
    });
    c.append(seg, h("div", { class: "legend" }, ...night.phases.map((p, i) => {
      const sw = h("span", { class: "sw" }); sw.style.background = phaseColor(p.phase, i);
      return h("span", {}, sw, p.phase);
    })));
    const t = h("table", { class: "plain" });
    t.style.marginTop = "12px";
    t.append(h("thead", {}, h("tr", {}, ...["Phase", "Minutes", "What it did", "Kept"].map((x) => h("th", { text: x })))));
    const tb = h("tbody");
    for (const p of night.phases) {
      const k = p.kept === true ? status("good", "kept") : p.kept === false ? status("warn", "undone") : status("off", "–");
      tb.append(h("tr", {}, h("td", { text: p.phase }), h("td", { class: "n", text: (+p.minutes || 0).toFixed(1) }),
                  h("td", {}, p.summary || "", p.cut_short ? h("div", { class: "secondary", text: `cut short: ${p.cut_short}` }) : null), h("td", {}, k)));
    }
    t.append(tb);
    c.append(h("div", { class: "scrollx" }, t));
    const taught = night.teacher;                 // its teacher by night (brain/night_teacher.py)
    if (taught) {
      c.append(h("div", { class: "secondary", text: `Its teacher by night: asked for ${taught.asked} steps, not for ${taught.skipped}` +
        ` (${taught.over_limit || 0} past its limit); it cost ${Math.round((taught.cost || 0) * 100)}% of the night's training time,` +
        ` its limit ${Math.round((taught.limit || 0) * 100)}%.` }));
    }
    if (night.trained) c.append(h("p", { text: night.trained }));
    for (const g of night.growth || []) c.append(h("p", { class: "secondary", text: `growth: ${g.summary || g.words || JSON.stringify(g)}` }));
    grid.append(c);
    grid.append(rotationCard(night, data.brain));
  }
  grid.append(changesCard(data.changes || {}, night.changes || []));
  body.append(grid);
  body.append(h("div", { class: "grid" }, nightTeacherCard(data), writerCard(data.settings || {})));
}
function nightTeacherCard(data) {
  // Its teacher by night (brain/night_teacher.py): the advisor's model beside the advisor, on a card or its CPU, or off.
  const view = state.machines || {};
  const night = view.night_teacher || {};
  const c = card("c6", "Its teacher by night", "The advisor's model teaching its nights, beside the advisor: on one of that machine's cards, its CPU, or off.");
  c.append(h("p", { text: night.words || "None placed." }));
  const advisor = (view.blocks || []).find((b) => b.role === "advisor");
  if (!advisor) {
    c.append(h("p", { class: "secondary", text: "No advisor is placed: its teacher by night runs beside it (Machines)." }));
    return c;
  }
  const m = (view.machines || []).find((x) => x.name === advisor.machine) || { cards: [] };
  const where = h("select", { "aria-label": "Where its teacher by night runs" },
                  ...m.cards.map((cd) => h("option", { value: String(cd.index), text: `${m.name} · card ${cd.index} · ${cd.name}` })),
                  h("option", { value: "cpu", text: `${advisor.machine} · CPU & RAM` }), h("option", { value: "off", text: "off" }));
  c.append(h("div", { class: "row" }, where, h("button", { text: "Place it", onclick: () => act("night_teacher",
    where.value === "off" ? { machine: "off" } : { machine: advisor.machine, ...(where.value === "cpu" ? {} : { card: Number(where.value) }) }) })));
  return c;
}
function writerCard(set) {
  // Who writes its code changes at night (./hbp code-writer): the code writer's model and budget, its home advisor.
  const w = set.writer || {};
  const c = card("c6", "Who writes its code changes", "Each change goes through the gate: the whole test suite, contained, before it is kept.");
  const kind = w.writes === "claude" ? "good" : w.writes === "advisor" ? "warn" : "bad";
  c.append(h("div", { class: "row" }, status(kind, w.writes === "claude" ? "the code writer" : w.writes === "advisor" ? "its home advisor" : "self-change is off")),
           h("p", { text: w.words || "Not known yet." }));
  const model = h("input", { type: "text", placeholder: "the Claude model you chose", value: w.model || "", "aria-label": "The code writer's model" });
  const requests = h("input", { type: "number", min: "1", max: "50", step: "1", value: String(w.requests || 5), "aria-label": "Requests a night" });
  const tin = h("input", { type: "number", min: "1000", step: "1000", value: String(w.input_tokens || 250000), "aria-label": "Input tokens a night" });
  const tout = h("input", { type: "number", min: "1000", step: "1000", value: String(w.output_tokens || 60000), "aria-label": "Output tokens a night" });
  const budget = () => ({ requests: Number(requests.value), input_tokens: Number(tin.value), output_tokens: Number(tout.value) });
  c.append(h("label", { class: "secondary", text: "Its model" }), h("div", { class: "row" }, model),
           h("label", { class: "secondary", text: "Its budget a night: requests, input and output tokens" }), h("div", { class: "row" }, requests, tin, tout),
           h("p", { class: "secondary", text: w.cost ? `At the cap: ${w.cost}.` : "" }),
           h("div", { class: "row" },
             h("button", { class: "primary", text: w.enabled ? "Save" : "Turn it on", onclick: () => model.value.trim() && act("code_writer", { on: true, model: model.value.trim(), ...budget() },
               () => notice(`It costs money each night it writes (up to the budget). Your API key stays a terminal step: ${w.key_here ? "it is here" : "on the main machine, ./hbp code-writer --key-file PATH"}.`, w.key_here ? "" : "warn")) }),
             w.enabled ? h("button", { class: "danger", text: "Turn it off", onclick: () => act("code_writer", { off: true }) }) : null,
             h("span", { class: "spacer" }),
             w.home_possible ? h("button", { class: "quiet", text: w.home_chosen ? "Turn its home advisor off" : "Turn its home advisor on",
                                              onclick: () => act("code_writer", { home: w.home_chosen ? "off" : "on" }) }) : null));
  if (!w.key_here && w.gateway) c.append(h("p", { class: "secondary", text: "Your API key is never given through this page: at the main machine's terminal, ./hbp code-writer --key-file PATH (a file only you read, 0600). It goes with the gateway to the machine that runs it." }));
  return c;
}
function inkOn(hex) {
  const n = parseInt(String(hex).replace("#", ""), 16);
  const r = n >> 16, g = (n >> 8) & 255, b = n & 255;
  return (0.2126 * r + 0.7152 * g + 0.0722 * b) > 150 ? "#0b0b0b" : "#ffffff";
}
function rotationCard(night, brain) {
  const plan = night.plan || (brain && brain.night) || null;
  const c = card("c8", "The next nights", plan && plan.mode === "partial"
    ? `A partial night trains some of the workspace's ${plan.total} layers, the others frozen with their optimizer moments kept on disk; in turn, every layer trains.`
    : "Its nights train the whole brain: no rotation.");
  if (!plan || plan.mode !== "partial") {
    if (brain && brain.night) c.append(h("p", { class: "secondary", text: brain.night.words || "" }));
    return c;
  }
  const total = plan.total;
  const rows = [{ night: "last night", layers: plan.layers || [] }, ...(night.rotation || []).map((r) => ({ night: r.night === 1 ? "tonight" : `night +${r.night - 1}`, layers: r.layers }))];
  const t = h("table", { class: "rot", "aria-label": "Which workspace layers each night trains" });
  const head = h("tr", {}, h("th"));
  for (let i = 0; i < total; i++) head.append(h("th", { text: i % 4 === 0 ? String(i) : "" }));
  t.append(h("thead", {}, head));
  const tb = h("tbody");
  for (const r of rows) {
    const tr = h("tr", {}, h("th", { text: r.night }));
    const on = new Set(r.layers);
    for (let i = 0; i < total; i++) {
      const td = h("td", { class: on.has(i) ? "on" : "" });
      hoverable(td, () => `layer ${i}`, () => `${r.night}: ${on.has(i) ? "trains" : "frozen"}`);
      tr.append(td);
    }
    tb.append(tr);
  }
  t.append(tb);
  c.append(h("div", { class: "scrollx" }, t),
           h("div", { class: "legend" }, h("span", {}, h("span", { class: "sw r-brain" }), "trains that night"),
             h("span", {}, (() => { const x = h("span", { class: "sw" }); x.style.background = css("--grid"); return x; })(), "frozen, its moments kept on disk")));
  return c;
}
function changesCard(changes, tonight) {
  const c = card("c4", "Its changes to its own code", "Kept by the gate only when every test passed; undone if the next night measures it worse. Those waiting are yours to approve.");
  for (const ch of tonight) {
    const st = /kept|applied/.test(ch.status || "") ? status("good", ch.status) : /undone|refused|failed/.test(ch.status || "") ? status("warn", ch.status) : status("off", ch.status || "?");
    c.append(h("div", { class: "row" }, h("code", { text: ch.id || "?" }), st, h("span", { class: "secondary", text: ch.reason || "" })));
  }
  c.append(h("pre", { class: "mono", text: (changes.lines || []).join("\n") || "none" }));
  const id = h("select", { "aria-label": "A change" }, h("option", { value: "", text: "a change…" }), ...(changes.ids || []).map((x) => h("option", { value: x, text: x })));
  c.append(h("div", { class: "row" }, id,
             h("button", { text: "Approve", onclick: () => id.value && act("changes_approve", { id: id.value }) }),
             h("button", { class: "danger", text: "Undo", onclick: () => id.value && act("changes_undo", { id: id.value }) })));
  return c;
}

// ---------------------------------------------------------------- Data
function drawData(d) {
  const body = clear($("data-body"));
  const b = d.backup || {}, disk = d.disk || {}, trip = d.trip || {};
  const grid = h("div", { class: "grid" });
  const good = b.last_good;
  const bstat = !b.set_up ? status("warn", "nightly backups not set up") : b.failed ? status("bad", "the last try failed") : b.stale ? status("warn", "older than 36 h") : status("good", "backed up and checked");
  grid.append(card("c4 tile", "", "", h("div", { class: "label", text: "Last good backup" }),
                   h("div", { class: "value", text: good ? ago(good.t) : "none yet" }),
                   h("div", { class: "note" }, bstat), h("div", { class: "note", text: good ? `the night of ${good.night} · ${gb((good.bytes || 0) / 1e9, 0)} · ${gb((good.sent || 0) / 1e9)} new · to ${b.to}` : (b.to ? `to ${b.to}` : "./hbp backup --schedule nightly --to USER@HOST:PATH") })));
  const days = disk.days_left;
  grid.append(card("c4 tile", "", "", h("div", { class: "label", text: "Disk: days left" }),
                   h("div", { class: "value", text: days === null || days === undefined ? "–" : `${Math.round(days)} days` }),
                   h("div", { class: "note" }, days === null || days === undefined ? status("off", "not measured yet") : disk.warn ? status("bad", "under 30 days") : status("good", "room for now")),
                   h("div", { class: "note", text: disk.free ? `${gb(disk.free / 1e9, 0)} free of ${gb(disk.total / 1e9, 0)}${disk.rate_per_day ? ` · fills ${gb(disk.rate_per_day / 1e9)} a day` : ""}` : "" })));
  grid.append(card("c4 tile", "", "", h("div", { class: "label", text: "Where the life is" }),
                   h("div", { class: "value", text: trip.away ? (trip.infancy ? "growing up away" : "away") : trip.newborn ? "home, a newborn" : "home" }),
                   h("div", { class: "note" }, trip.away ? status("warn", `training on ${trip.host}`) : status("good", "at home")),
                   h("div", { class: "note", text: trip.away ? `since ${trip.since || "?"}${trip.until ? ", until " + trip.until : ", until you bring it home"}` : trip.growing ? trip.growing : trip.newborn ? "its infancy is ahead of it: here, or on a rented GPU" : trip.last ? `last trip: ${trip.last.host}, ${trip.last.left} to ${trip.last.returned}` : "it has never left" })));
  body.append(grid);
  const down = steppedDown();
  if (down) body.insertBefore(down, body.firstChild);
  if (b.restored) {
    body.insertBefore(h("div", { class: "notice bad", role: "status" },
      h("div", { text: `Restored from ${b.restored.from} (${when(b.restored.t)}): the life has not started again. Before it does, run again every withdrawal made since that backup (the forgotten are back in it), and re-baseline the anchors (docs/operations.md, section 9).` }),
      h("div", { class: "row" }, h("span", { class: "spacer" }), h("button", { class: "primary", text: "Start it",
        onclick: () => act("start", {}, () => notice("Everything this machine runs starts again, the life on the restored copy. Only once the withdrawals made since the backup are run again.")) }))),
      body.firstChild);
  }
  const g2 = h("div", { class: "grid" });
  const points = card("c8", "Nights you can go back to", "Each night's backup, whole and checked; the newest marked. Choose one to bring the life back to it.");
  const nights = b.nights || [];
  if (nights.length) {
    const strip = h("div", { class: "nights-strip", role: "list" });
    nights.forEach((n, i) => {
      const sq = h("button", { class: `night${i === nights.length - 1 ? " last" : ""}`, type: "button", role: "listitem",
                               "aria-label": `the night of ${n}: bring it back`, onclick: () => restoreDialog({ night: n, words: `the night of ${n}`, t: Date.parse(n.split(".")[0]) / 1000 + 86400 + 5 * 3600, keys: false }) });
      hoverable(sq, () => n, () => i === nights.length - 1 ? "the newest restore point: choose to bring it back" : "a restore point: choose to bring it back");
      strip.append(sq);
    });
    points.append(strip, h("p", { class: "secondary", text: `${nights.length} nights, ${nights[0]} to ${nights[nights.length - 1]}` }));
  } else points.append(h("p", { class: "empty", text: "None yet." }));
  const fulls = (state.backups && state.backups.folder) || {};
  points.append(h("h2", { class: "gap", text: "Full backups, the keys included" }),
                h("p", { class: "sub", text: fulls.path ? `In ${fulls.path}. Each holds every volume and your settings with every machine's key: restored on a new machine, no machine is paired again.` : "No folder for them yet (below: where backups go)." }));
  if ((fulls.backups || []).length) {
    const table = h("table", { class: "plain" }, h("thead", {}, h("tr", {}, ...["Made", "Size", "Holds", ""].map((x) => h("th", { text: x })))));
    const rows = h("tbody");
    for (const f of fulls.backups.slice().reverse()) {
      rows.append(h("tr", {}, h("td", { text: `${f.name} · ${ago(f.t)}` }), h("td", { class: "n", text: gb(f.bytes / 1e9, 0) }),
                    h("td", { text: `${f.volumes.length} volumes${f.settings ? " + settings and keys" : ""}` }),
                    h("td", {}, h("button", { text: "Restore…", onclick: () => restoreDialog({ backup: f.name, words: f.name, t: f.t, keys: f.settings }) }))));
    }
    table.append(rows);
    points.append(h("div", { class: "scrollx" }, table));
  } else if (fulls.path) points.append(h("p", { class: "empty", text: "None there yet." }));
  const others = Object.entries((state.backups && state.backups.machines) || {});
  if (others.length) {
    points.append(h("h2", { class: "gap", text: "The world on a machine of its own" }),
                  h("p", { class: "sub", text: "Each machine that keeps the world backs it up itself every night, to the same backup machine, in a folder of its own there, checked; the last nights kept." }));
    for (const [name, m] of others) {
      const good = m.last_good, tried = m.last_try || {};
      const said = good ? `last good backup ${ago(good.t)} (the night of ${good.night})` : "no good backup yet";
      points.append(h("div", { class: "row" }, (tried.ok === false || !good) ? status(good ? "bad" : "warn", tried.ok === false ? "the last try failed" : "none yet") : status("good", "backed up and checked"),
                      h("span", { text: ` ${name}: ${said} · to ${m.to}${tried.ok === false && tried.problem ? ` · ${tried.problem}` : ""}` })));
      if (!good && m.public) points.append(h("p", { class: "secondary", text: `Let ${name}'s key in on the backup machine, once: echo '${m.address ? `from="${m.address}",` : ""}restrict ${m.public}' >> ~/.ssh/authorized_keys` }));
    }
  }
  const replaced = (state.backups && state.backups.replaced) || [];
  if (replaced.length) {
    points.append(h("h2", { class: "gap", text: "What restores replaced, kept aside" }),
                  h("p", { class: "sub", text: "A restore over a living life copies what it replaces aside first and seals the record's rows lived since the backup. Only you remove a copy: ./hbp moved --remove-replaced ID." }));
    for (const r of replaced.slice().reverse()) {
      const since = r.record_since || {};
      points.append(h("p", { text: `${r.id} · replaced by ${r.from} · ${gb((r.bytes || 0) / 1e9)} · ${r.kept === "folder" ? `in ${r.folder}` : `in Docker volumes ${Object.values(r.volumes || {}).map((v) => v.name).join(", ")}`}${since.path ? ` · the record's ${since.rows} rows since, sealed in ${since.path}` : ""}` }));
    }
  }
  if (disk.total) {
    const used = disk.total - (disk.free || 0);
    points.append(h("h2", { text: "The disk the life is on" }), meterLine("Used", used / disk.total * 100, `${gb(used / 1e9, 0)} of ${gb(disk.total / 1e9, 0)}`, disk.warn ? "bad" : used / disk.total > 0.85 ? "warn" : ""));
  }
  g2.append(points);
  const doing = card("c4", "Do", "Each asks before it does anything, and is written to the record.");
  doing.append(h("div", { class: "row" }, h("button", { class: "primary", text: "Back up now", disabled: (state.info.unable || {}).backup_now || !b.to ? true : null,
                                                       title: (state.info.unable || {}).backup_now || (!b.to ? "no nightly backup set: below" : null), onclick: () => act("backup_now", {}) }),
                                          h("button", { text: "Full backup now", disabled: fulls.path ? null : true, title: fulls.path ? "into " + fulls.path : "no folder set: below",
                                                        onclick: () => act("backup_folder_now", {}, () => notice("The life pauses at this quiet moment (never in its night) while every volume and your settings, the keys among them, are written; then it runs again.")) })));
  if ((state.info.unable || {}).backup_now) doing.append(h("p", { class: "secondary", text: state.info.unable.backup_now }));
  doing.append(backupWhere(b, fulls));
  if (trip.away) {
    doing.append(h("div", { class: "row" }, h("button", { text: "Bring it home", onclick: () => act("trip_home", {}) })));
  } else if (trip.newborn) {
    // A newborn: its accelerated infancy on a rented GPU, at that card's speed, then home (./hbp trip out --infancy).
    const host = h("input", { type: "text", placeholder: "me@rented-gpu", "aria-label": "The rented machine (USER@HOST)" });
    const days = h("input", { type: "number", min: "1", max: "14", step: "1", value: "2", "aria-label": "Its accelerated days there" });
    doing.append(h("h2", { class: "gap", text: "Grow up on a rented GPU" }),
                 h("p", { class: "sub", text: "It has no brain yet: its accelerated infancy can be lived on a rented card, many times faster than here, then it comes home and lives on." }),
                 h("div", { class: "row" }, host, days, h("span", { class: "secondary", text: "days" }),
                   h("button", { class: "primary", text: "Grow up there", onclick: () => act("trip_out", { host: host.value.trim(), infancy: true, days: Number(days.value) || 2 },
                     () => notice("A newborn goes whole: it lives its accelerated days there, at the rented card's speed, then waits to come home; research pauses; everyone whose consent does not cover trips keeps their voice and face at home.")) })));
  } else {
    const host = h("input", { type: "text", placeholder: "me@rented-gpu", "aria-label": "The rented machine (USER@HOST)" });
    const hours = h("input", { type: "number", min: "0.5", max: "720", step: "0.5", placeholder: "hours", "aria-label": "Hours to train there" });
    doing.append(h("h2", { class: "gap", text: "A training trip" }),
                 h("p", { class: "sub", text: "The whole life on a rented machine you reach with your ssh key, for a while; then home." }),
                 h("div", { class: "row" }, host, hours,
                   h("button", { text: "Send away", onclick: () => act("trip_out", { host: host.value.trim(), ...(hours.value ? { hours: Number(hours.value) } : {}) },
                     () => notice("The whole life goes: it pauses at a quiet moment, never in its night; research pauses; everyone whose consent does not cover trips keeps their voice and face at home.")) })));
  }
  g2.append(doing);
  body.append(g2);
}

function backupWhere(b, fulls) {
  // Where the backups go: the nightly backup's machine (USER@HOST:PATH, on the home network), and the folder for full ones.
  const out = h("div");
  const to = h("input", { type: "text", placeholder: "me@nas.lan:/volume1/hbp", value: b.to || "", "aria-label": "The nightly backup's machine and folder (USER@HOST:PATH)" });
  const folder = h("input", { type: "text", placeholder: "/mnt/backup/hbp", value: fulls.path || "", "aria-label": "The folder for full backups (absolute)" });
  out.append(h("h2", { class: "gap", text: "Where backups go" }),
             h("p", { class: "sub", text: "Every night, after the night: another machine of the house (no keys in it). Full backups, the keys included: a folder of yours on the main machine (a disk, a NAS mounted there)." }),
             h("label", { class: "secondary", text: "Nightly, to" }), h("div", { class: "row" }, to,
               h("button", { text: "Save", onclick: () => to.value.trim() && act("backup_nightly", { to: to.value.trim() },
                 () => notice("It makes the backup's own key and shows the one line to let it in on that machine, once.")) }),
               b.to ? h("button", { class: "quiet", text: "Off", onclick: () => act("backup_nightly", { off: true }) }) : null),
             h("label", { class: "secondary", text: "Full backups, into" }), h("div", { class: "row" }, folder,
               h("button", { text: "Save", onclick: () => folder.value.trim() && act("backup_folder", { folder: folder.value.trim() }) })));
  return out;
}
function restoreDialog(chosen) {
  // A restore: what it brings back, what it replaces (kept aside, never lost), refused over the life here unless replaced.
  dialog(`Bring the life back to ${chosen.words}`, (box, close) => {
    const replace = h("input", { type: "checkbox" });
    box.append(notice(`The life goes back to ${chosen.t ? when(chosen.t) : chosen.words}: what it lived since (its memories, what it learned, what it said and saw, the record's rows since) is no longer the living life's. It is not deleted: over a life that is here, each volume is copied aside first and the record's rows since are sealed, kept until you remove them (below, and ./hbp moved).`, "bad"),
               h("p", { class: "secondary", text: chosen.keys ? "It holds your settings and every machine's key: on this machine they stay as they are." : "A night holds no keys: the ones here stay as they are, so no machine is paired again." }),
               h("p", { class: "secondary", text: "Everyone forgotten since is in it again: before the life starts, run every withdrawal made since again (this page then offers Start)." }),
               h("label", { class: "check" }, replace, "There is a life here now: replace it (refused without this)"),
               h("div", { class: "actions" }, h("button", { onclick: close, text: "Cancel" }),
                 h("button", { class: "primary danger", text: "Continue", onclick: () => {
                   close();
                   act("restore", { ...(chosen.backup ? { backup: chosen.backup } : { night: chosen.night }), ...(replace.checked ? { replace: true } : {}) },
                       () => notice(replace.checked ? `It replaces the life that is here with ${chosen.words}: what it lived since is copied aside first (refused, before anything stops, where there is no room), not lost.` : `Refused, before anything stops, if a life is here (then check "replace it").`, replace.checked ? "bad" : ""),
                       `Restore ${chosen.words}`);
                 } })));
  });
}

// ---------------------------------------------------------------- Research
function drawResearch(r, log, people) {
  const body = clear($("research-body"));
  const grid = h("div", { class: "grid" });
  const w = r.writer || {};
  const rec = card("c6", "The record", r.error ? `The record's writer could not be asked: ${r.error}` : "As its writer says (it alone writes the record; every row chained by hash).");
  if (r.writer) {
    const head = w.head || {};
    const dl = h("dl", { class: "kv" });
    const add = (k, v) => dl.append(h("dt", { text: k }), h("dd", { text: v }));
    add("rows", head.seq !== undefined ? (head.seq + 1).toLocaleString() : "–");
    add("today", head.day || "–");
    add("the chain when it started", String(w["chain when it started"] || "–"));
    add("research", w.paused ? `paused: ${w.paused.why || w.paused.reason || "welfare"}` : "open");
    add("sessions open", String((w.open_sessions || []).length));
    add("welfare", w.welfare ? "watched by the writer" : "not watched");
    rec.append(dl);
    if (w.paused) {
      // The welfare pause: lifted only with your reason, kept in the record (./hbp resume).
      const reason = h("input", { type: "text", placeholder: "why research may begin again", "aria-label": "Your reason" });
      rec.append(notice(`Research is paused: ${w.paused.why || w.paused.reason || "a welfare rule"}.`, "warn"),
                 h("div", { class: "row" }, reason, h("button", { class: "primary", text: "Resume research…",
                   onclick: () => act("resume", { reason: reason.value.trim() }, () => notice("Your reason goes into the record with the pause it lifts.")) })));
    }
  }
  grid.append(rec);
  const port = r.research_port || 8090;
  const base = `${location.protocol}//${location.hostname.includes(":") ? `[${location.hostname}]` : location.hostname}:${port}`;
  const links = h("div", { class: "links" },
                  h("a", { class: "card", href: `${base}/`, target: "_blank", rel: "noopener noreferrer" }, h("h2", { text: "The research page" }),
                    h("p", { class: "sub", text: "Sessions, their reports and exports, the chain's verdict. Opens in a new tab; asks for the research token." })),
                  h("a", { class: "card", href: `${base}/coding`, target: "_blank", rel: "noopener noreferrer" }, h("h2", { text: "Blind coding" }),
                    h("p", { class: "sub", text: "Judging segments blind, and the coders' agreement." })));
  grid.append(card("c6", "Pages", "", links));
  const lt = h("table", { class: "plain" });
  lt.append(h("thead", {}, h("tr", {}, ...["When", "Step", "Action", ""].map((x) => h("th", { text: x })))));
  const tb = h("tbody");
  for (const l of (log.lines || []).slice().reverse().slice(0, 40)) {
    tb.append(h("tr", {}, h("td", { class: "num", text: when(l.t) }), h("td", { text: l.step }), h("td", { text: l.action || l.id || "" }),
                h("td", { class: "secondary", text: l.command || l.result || l.why || (l.code !== undefined ? `exit ${l.code}` : "") })));
  }
  lt.append(tb);
  if (!tb.firstChild) tb.append(h("tr", {}, h("td", { colspan: "4", class: "secondary", text: "Nothing yet: each action you confirm is listed here." })));
  body.append(grid, h("div", { class: "grid" }, participantsCard(people || {}), enrolCard(), lifeCard()),
              h("div", { class: "grid" }, card("c12", "What the console did", "Its own log (~/.config/hbp/console/actions.jsonl); each action's decision and outcome is in the record as yours.", h("div", { class: "scrollx" }, lt))));
}
function participantsCard(people) {
  // The research registry (./hbp participants): who is registered, and the owner's steps with them.
  const c = card("c6", "Researchers and guests", "Registered under the consent they read and signed; a join token each, given by you.");
  c.append(h("pre", { class: "mono", text: (people.lines || []).join("\n") || "none registered" }));
  const name = h("input", { type: "text", placeholder: "their name", "aria-label": "Their name as the world knows them" });
  const role = h("select", { "aria-label": "Their role" }, h("option", { value: "researcher", text: "researcher" }), h("option", { value: "guest", text: "guest" }));
  const version = h("input", { type: "text", placeholder: "consent version", value: "2", "aria-label": "The consent version they signed" });
  const recorded = ["words", "voice", "face", "movement"].map((r) => h("label", { class: "check" }, h("input", { type: "checkbox", value: r, checked: true }), r));
  c.append(h("h2", { class: "gap", text: "Register someone" }), h("div", { class: "row" }, name, role, version), h("div", { class: "row checks" }, ...recorded),
           h("div", { class: "row" }, h("span", { class: "spacer" }), h("button", { text: "Register…", onclick: () => {
             const chosen = recorded.map((l) => l.firstChild).filter((x) => x.checked).map((x) => x.value);
             act("participant_add", { name: name.value.trim(), role: role.value, consent_version: version.value.trim(), ...(chosen.length < 4 ? { recorded: chosen } : {}) },
                 () => notice("Only with their signed consent of that version: type their name to confirm."));
           } })));
  const who = h("input", { type: "text", placeholder: "a name or a pseudonym (R01)", "aria-label": "Who" });
  c.append(h("h2", { class: "gap", text: "Someone registered" }), h("div", { class: "row" }, who),
           h("div", { class: "row" },
             h("button", { text: "Their files", title: "Their join token and the research token into ~/hbp-handover on the main machine", onclick: () => who.value.trim() && act("participant_handover", { who: who.value.trim() }) }),
             h("button", { text: "Consent again", onclick: () => who.value.trim() && act("participant_consent", { who: who.value.trim(), consent_version: version.value.trim() }) }),
             h("span", { class: "spacer" }),
             h("button", { class: "danger", text: "Forget them…", onclick: () => who.value.trim() && act("participant_withdraw", { who: who.value.trim() },
               () => notice("Everywhere: the record, its memories of them, its nights' corpora. Stop the life first (Machines: Stop).", "bad")) })));
  return c;
}
function enrolCard() {
  // You (or someone registered) into its people memory: a recording and a photo, uploaded, checked, then ./hbp enrol.
  const c = card("c3", "Its people memory", "Your voice (10-30 s, WAV) and your face (a photo), so it knows you; or someone registered.");
  const voice = h("input", { type: "file", accept: ".wav,audio/wav,audio/x-wav", "aria-label": "A recording of the voice (WAV)" });
  const face = h("input", { type: "file", accept: "image/jpeg,image/png", "aria-label": "A photo of the face" });
  const name = h("input", { type: "text", placeholder: "whose (default: yours)", "aria-label": "Whose" });
  const role = h("select", { "aria-label": "Who they are" }, ...["owner", "researcher", "guest"].map((r) => h("option", { value: r, text: r })));
  const out = h("div");
  c.append(h("label", { class: "secondary", text: "Voice (WAV)" }), voice, h("label", { class: "secondary", text: "Face (JPEG or PNG)" }), face,
           h("div", { class: "row" }, name, role), out,
           h("div", { class: "row" }, h("span", { class: "spacer" }), h("button", { class: "primary", text: "Enrol…", onclick: async () => {
             clear(out);
             try {
               const args = { role: role.value, ...(name.value.trim() ? { name: name.value.trim() } : {}) };
               if (voice.files[0]) { const v = await upload("voice", voice.files[0]); args.voice = v.id; out.append(h("p", { class: "secondary", text: `voice: ${v.seconds} s at ${v.rate} Hz, checked` })); }
               if (face.files[0]) { const f = await upload("face", face.files[0]); args.face = f.id; out.append(h("p", { class: "secondary", text: `face: ${f.width}x${f.height} ${f.format}, checked` })); }
               act("enrol", args, () => notice("The life pauses while it is enrolled (it saves as it stops), then starts again."));
             } catch (error) { out.append(notice(error.message, "bad")); }
           } })));
  return c;
}
function lifeCard() {
  // What its terminal's typed lines say, from its page (./hbp life): how it is, its name, its tick, the embodied measures.
  const c = card("c3", "Ask the life", "What a terminal's typed lines say: its tick (Machines), and the embodied measures, run and recorded.");
  const tick = (state.settings || {}).tick || {};
  if (tick.ticks) c.append(h("p", { class: "secondary", text: `A tick: ${Math.round(tick.tick_ms)} ms; the brain ${Math.round((tick.brain_share || 0) * 100)}%, the world ${Math.round((tick.world_share || 0) * 100)}%.` }));
  c.append(h("div", { class: "row" }, h("button", { text: "Embodied measures", onclick: () => act("life_embodied", {}, () => notice("In held-out rooms (mirror mark, contingency, agency, ownership): a few minutes; recorded as a measure.")) })));
  return c;
}

// ---------------------------------------------------------------- sections
const drawn = {};
function redraw() {
  if (state.section === "machines" && state.machines) drawMachines(state.machines);
  if (state.section === "scale" && state.scale) drawScale(state.scale);
  if (state.section === "nights" && drawn.nights) drawNights(drawn.nights);
  if (state.section === "data" && drawn.data) drawData(drawn.data);
}
async function load(section, quiet) {
  try {
    if (section === "talk" || section === "mind") { openFrame(section); return; }
    if (section === "machines") {
      [state.machines, state.settings] = await Promise.all([api("/api/machines"), api("/api/settings").catch(() => state.settings || {})]);
      drawMachines(state.machines);
    }
    if (section === "scale") await loadScale();
    if (section === "nights") {
      const [nights, settings, machines] = await Promise.all([api("/api/nights"), api("/api/settings").catch(() => ({})),
                                                             api("/api/machines").catch(() => state.machines || {})]);
      drawn.nights = Object.assign(nights, { settings });
      state.machines = machines;
      drawNights(drawn.nights);
    }
    if (section === "data") {
      [drawn.data, state.backups] = await Promise.all([api("/api/data"), api("/api/backups").catch(() => ({}))]);
      drawData(drawn.data);
    }
    if (section === "research") {
      const [r, log, people, settings] = await Promise.all([api("/api/research"), api("/api/log"), api("/api/participants").catch(() => ({})),
                                                           api("/api/settings").catch(() => state.settings || {})]);
      state.settings = settings;
      drawResearch(r, log, people);
    }
  } catch (error) {
    if (!quiet) clear($(`${section}-body`)).append(notice(error.message, "bad"));
  }
}
function show() {
  const name = (location.hash || "#machines").slice(1);
  const section = SECTIONS.includes(name) ? name : "machines";
  state.section = section;
  for (const s2 of SECTIONS) $(`s-${s2}`).hidden = s2 !== section;
  for (const a of document.querySelectorAll("nav#nav a")) {
    if (a.getAttribute("href") === `#${section}`) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  load(section);
  clearInterval(state.timers.refresh);
  if (section === "machines") state.timers.refresh = setInterval(() => load("machines", true), 15000);
}
window.addEventListener("hashchange", show);
// The world's share page (world/screen_share.py), served over TLS by this machine's door (./hbp door_conf).
$("share-link").href = `https://${location.hostname}:${WORLD_SHARE_PORT}/share`;
// The world's call page (world/video_call.py), through the same door; and the being's ring, said here
// (the manager asks the world's /api/call: who rings and since when, nothing else).
$("call-link").href = `https://${location.hostname}:${WORLD_SHARE_PORT}/call`;
$("call-answer").href = `https://${location.hostname}:${WORLD_SHARE_PORT}/call#answer`;
async function ringing() {
  try {
    const call = await api("/api/call");
    $("call-ring").hidden = !call.ringing;
  } catch (e) { /* the world is away: nothing rings */ }
}
setInterval(ringing, 8000);

(async () => {
  if (!token()) await askToken();
  try {
    state.info = await api("/api/info");
  } catch (error) {
    clear($("main")).append(notice(`The console's manager did not answer: ${error.message}`, "bad"));
    return;
  }
  $("where").textContent = state.info.machine ? `console · ${state.info.machine}` : "console";
  $("demo").hidden = !state.info.demo;
  applyTheme();
  show();
})();
