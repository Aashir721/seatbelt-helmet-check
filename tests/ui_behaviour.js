"use strict";
// Runs static/app.js against a minimal DOM and server stub (no packages).
// Started by tests/test_ui.py; also: node tests/ui_behaviour.js
const fs = require("fs");
const path = require("path");
const assert = require("assert");
const root = path.join(__dirname, "..", "static") + path.sep;
const html = fs.readFileSync(root + "index.html", "utf8");

let active = null;
const owners = new Set(); // elements whose HTML was set
class El {
  constructor(tag, id) {
    this.tag = tag; this.id = id; this.children = []; this.attrs = {}; this.listeners = {};
    this.dataset = {}; this.hidden = false; this.value = ""; this.className = ""; this._text = "";
    this.writes = 0; this._inner = ""; this.parent = null; this.buttons = []; this.returnValue = "";
    this.classList = { add() {}, remove() {}, toggle() {} };
  }
  set textContent(v) { this._text = String(v); } get textContent() { return this._text; }
  set innerHTML(v) {
    this._inner = v; this.writes++;
    this.buttons = [...v.matchAll(/data-act="(\w+)" data-id="(\d+)"/g)].map((m) => {
      const b = new El("button"); b.dataset = { act: m[1], id: m[2] }; b.parent = this; return b;
    });
    this.reviews = [...v.matchAll(/data-review="(\d+)"/g)].map((m) => {
      const b = new El("button"); b.dataset = { review: m[1] }; b.parent = this; return b;
    });
    owners.add(this);
  }
  querySelector() { return this.first ||= new El("button"); }
  get innerHTML() { return this._inner; }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  set src(v) { this.attrs.src = v; } get src() { return this.attrs.src || ""; }
  addEventListener(t, f) { (this.listeners[t] ||= []).push(f); }
  emit(t, e = {}) { for (const f of this.listeners[t] || []) f({ target: this, preventDefault() {}, ...e }); }
  appendChild(c) { return this.insertBefore(c, null); }
  insertBefore(c, ref) {
    if (c.parent) c.remove();
    c.parent = this;
    this.children.splice(ref ? this.children.indexOf(ref) : this.children.length, 0, c);
    return c;
  }
  remove() { this.parent.children.splice(this.parent.children.indexOf(this), 1); this.parent = null; }
  contains(o) { for (; o; o = o.parent) if (o === this) return true; return false; }
  querySelectorAll() { return this.buttons; }
  closest(sel) {
    if (sel === "[data-act]") return this.dataset.act ? this : null;
    if (sel === "[data-review]") return this.dataset.review ? this : null;
    return sel.split(", ").includes(this.tag) ? this : null;
  }
  focus() { active = this; } blur() { active = null; } click() { this.emit("click"); }
  showModal() { this.open = true; } close(v) { this.open = false; this.returnValue = v; this.emit("close"); }
  scrollIntoView() {}
  matches() { return this.hovered === true; }
  getBoundingClientRect() { return this.rect || { left: 0, right: 0, top: 0, bottom: 0, width: 0 }; }
}

const byId = {};
for (const m of html.matchAll(/<(\w+)[^>]*?\bid="([^"]+)"/g)) byId[m[2]] = new El(m[1], m[2]);
const docListeners = {};
let checkValue = "seat_belt";
global.document = {
  getElementById: (id) => byId[id] || null,
  createElement: (tag) => new El(tag),
  documentElement: new El("html"),
  querySelector: (s) => {
    if (s === 'input[name="check"]:checked') return { value: checkValue };
    return s === "dialog[open]" && (byId.ask.open || byId.lightbox.open) ? byId.ask : null;
  },
  querySelectorAll: (s) => (s === "[data-review]" ? [...owners].flatMap((el) => el.reviews) : []),
  addEventListener: (t, f) => (docListeners[t] ||= []).push(f),
  get activeElement() { return active; },
};
global.window = { addEventListener() {}, matchMedia: () => ({ matches: true }), innerHeight: 768 };
URL.createObjectURL = () => "blob:photo";
URL.revokeObjectURL = () => {};
global.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
global.location = { hostname: "127.0.0.1" };
global.setInterval = () => 0;
let timers = [];
global.setTimeout = (f, ms) => timers.push([f, ms]);
const fire = (ms) => { const due = timers.filter((t) => t[1] === ms); timers = timers.filter((t) => t[1] !== ms); due.forEach(([f]) => f()); };
global.clearTimeout = () => {};

const row = (id, extra) => ({ id, status: "needs_review", processed: 0, plate_number: "ABC" + id,
  plate_confidence: 0.8, violation_type: "no_seatbelt", check_type: "seat_belt", source: "image",
  video_time: null, image_path: "x.jpg", timestamp: "2026-12-2" + id + "T10:00:00", ...extra });
let db = [row(5, { status: "dismissed", processed: 1 }), row(4, { status: "violation", processed: 1 }),
  row(3, { plate_number: '<img src=x onerror="a">' }), row(2, { status: "violation" }), row(1)];
const patches = [];
const sent = [];
let video = null;
let hold = null; // set to a list to keep answers back
global.fetch = async (url, opts = {}) => {
  sent.push((opts.method || "GET") + " " + url);
  let data = {};
  if (url.startsWith("/violations?")) {
    const status = new URLSearchParams(url.split("?")[1]).get("status");
    data = { violations: JSON.parse(JSON.stringify(db.filter((r) => !status || r.status === status))) };
  }
  else if (url === "/videos") data = { job_id: "j1" };
  else if (url === "/videos/j1") data = video;
  else if (opts.method === "PATCH") {
    const id = Number(url.split("/")[2]), { status, processed } = JSON.parse(opts.body);
    patches.push([id, status, processed]);
    Object.assign(db.find((r) => r.id === id), { status, processed: processed ? 1 : 0 });
  } else if (opts.method === "DELETE") { db = []; data = { cleared: 5 }; }
  else if (url === "/stats") data = { analyses: 1, violations: 2, plates_read: 5, avg_time: 1.44, engine: "cpu", uptime: 61 };
  else if (url === "/checks") data = { helmet: { available: false, reason: "no file" } };
  const answer = { ok: true, status: 200, json: async () => data };
  if (hold) return new Promise((resolve) => hold.push((body) => {
    if (body) data = body;
    resolve(answer);
  }));
  return answer;
};

const tick = () => new Promise((r) => setImmediate(r));
const settle = async () => { for (let i = 0; i < 20; i++) await tick(); };
const $ = (id) => byId[id];
const loaded = () => $("case-img").emit("load");
let prevented = false;
const key = async (k, extra = {}) => {
  prevented = false;
  const event = { key: k, target: new El("body"), preventDefault() { prevented = true; }, ...extra };
  for (const f of docListeners.keydown) f(event);
  await settle();
};
const choose = async (name, type) => {
  $("file-input").emit("change", { target: { files: [{ name, type }] } });
  await settle();
};
const inView = { left: 0, right: 900, top: 100, bottom: 600, width: 900 };

(async () => {
  eval(fs.readFileSync(root + "app.js", "utf8"));
  $("desk-case").rect = inView;
  await settle();
  assert.equal($("waiting-title").textContent, "Waiting for your decision (3)");
  assert.equal($("case-title").textContent, "Case 1", "oldest first");
  assert.equal($("case-position").textContent, "1 of 3");
  assert.equal($("app-status").textContent, "Ready, running on CPU");
  // no percentage: it only says how sure the app is that it found a plate
  assert.equal($("case-conf").textContent, "Read by the app. Compare it with the picture.");
  assert.equal($("case-found").textContent,
    "The driver or a passenger may have no seat belt. Please check the picture.");
  assert.equal($("theme-toggle").textContent, "Light theme", "follows prefers-color-scheme");
  assert.equal($("check-helmet").disabled, true);
  assert.equal($("check-note").textContent, "Helmet check is off. no file");
  assert.match($("summary").textContent, /^1 photo check since.*2 violations, 3 waiting, 5 plates read, 1\.4 s/);

  await key("c");
  assert.equal(patches.length, 0, "no decision while the picture is loading");
  loaded();
  for (const extra of [{ ctrlKey: true }, { metaKey: true }, { altKey: true }, { shiftKey: true },
    { repeat: true }, { target: new El("input") }, { target: new El("button") }, { target: new El("select") }]) {
    await key("c", extra);
  }
  $("ask").open = true; await key("c"); $("ask").open = false;
  await key("toString");
  $("desk-case").rect = { ...inView, top: -900, bottom: -10 }; await key("c"); await key("d");
  $("desk-case").rect = { ...inView, top: 800, bottom: 1300 }; await key("c");
  $("desk-case").rect = inView;
  assert.equal(patches.length, 0, "keyboard guard");

  // a held Enter or Space clicks a button once
  for (const k of ["Enter", " "]) {
    await key(k, { target: new El("button"), repeat: true });
    assert.equal(prevented, true);
    await key(k, { target: new El("button") });
    assert.equal(prevented, false);
  }
  await key("Enter", { target: new El("input"), repeat: true });
  assert.equal(prevented, false);
  // a mouse click leaves the button, so the keys keep working
  for (const id of ["prev-btn", "next-btn"]) {
    active = $(id); $(id).emit("click", { detail: 1 }); assert.equal(active, null);
    active = $(id); $(id).emit("click", { detail: 0 }); assert.equal(active, $(id));
  }
  active = null; await key("ArrowLeft"); await key("ArrowLeft");

  await key("ArrowRight");
  assert.equal($("case-title").textContent, "Case 2");
  await key("ArrowLeft"); await key("ArrowLeft");
  assert.equal($("case-title").textContent, "Case 1");

  // a refresh keeps the current case and does not rebuild rows
  await key("ArrowRight");
  const rows = $("history-body").children;
  const first = rows[0], actions = first.cells_.actions, writes = first.cells_.plate.writes;
  active = actions.buttons[0];
  db.unshift(row(6));
  $("refresh-btn").emit("click"); await settle();
  assert.equal($("case-title").textContent, "Case 2");
  assert.equal($("case-position").textContent, "2 of 4");
  assert.equal(rows[1], first);
  assert.equal(actions.writes, 1);
  assert.equal(first.cells_.plate.writes, writes);
  assert.equal(active, actions.buttons[0]);
  db.shift(); $("refresh-btn").emit("click"); await settle();
  assert.equal(rows.length, 5);

  // escaping
  const all = rows.map((tr) => tr.cells_.plate.innerHTML + tr.cells_.found.innerHTML).join("");
  assert(!all.includes("<img") && all.includes("&lt;img src=x onerror=&quot;a&quot;&gt;"));

  // confirm, next case, Undo of an unconfirmed violation goes to needs_review
  loaded(); await key("c");
  assert.deepEqual(patches.pop(), [2, "violation", true]);
  assert.equal($("case-title").textContent, "Case 3");
  assert.equal($("toast-text").textContent, "Case 2 confirmed");
  // the message stays while hovered or focused, then goes after 8 s; it is announced
  fire(100);
  assert.equal($("announce").textContent, "Case 2 confirmed. Undo is available.");
  $("toast").hovered = true; fire(8000); assert.equal($("toast").hidden, false);
  $("toast").hovered = false; active = $("toast"); fire(2000); assert.equal($("toast").hidden, false);
  active = null; fire(2000); assert.equal($("toast").hidden, true);
  // it moves to the top rather than cover a button
  const box = (top) => ({ left: 0, right: 300, top, bottom: top + 60, width: 300 });
  let onTop = false;
  $("toast").classList = { add: () => { onTop = true; }, remove: () => { onTop = false; } };
  $("toast").rect = box(700); $("confirm-btn").rect = box(720);
  $("toast-undo").emit("click"); await settle();
  assert.deepEqual(patches.pop(), [2, "violation", false]);
  assert.equal($("case-title").textContent, "Case 2");
  assert.equal($("toast-text").textContent, "Case 2 is waiting again");
  assert.equal(onTop, true);
  $("confirm-btn").rect = box(100); $("toast").emit("x"); loaded();
  assert.equal(onTop, false);

  // dismiss a needs_review case, Undo restores the status
  await key("ArrowLeft"); loaded(); await key("d");
  assert.deepEqual(patches.pop(), [1, "dismissed", true]);
  $("toast-undo").emit("click"); await settle();
  assert.deepEqual(patches.pop(), [1, "needs_review", false]);

  // table decision on a confirmed case, Undo is exact; the decided button is inert
  const press = async (id, act) => {
    const tr = rows.find((r) => r.cells_.actions.buttons[0].dataset.id === String(id));
    $("history-body").emit("click", { target: tr.cells_.actions.buttons.find((b) => b.dataset.act === act) });
    await settle();
  };
  await press(4, "violation");
  assert.equal(patches.length, 0);
  await press(4, "dismissed");
  assert.deepEqual(patches.pop(), [4, "dismissed", true]);
  $("toast-undo").emit("click"); await settle();
  assert.deepEqual(patches.pop(), [4, "violation", true]);

  // an Undo that fails says so and can be tried again
  await press(4, "dismissed");
  patches.pop();
  const online = global.fetch;
  global.fetch = async () => { throw new TypeError("offline"); };
  $("toast-undo").emit("click"); await settle();
  assert.match($("toast-text").textContent, /^Case 4 was not undone\. /);
  assert.equal($("toast-undo").hidden, false);
  assert.equal(patches.length, 0);
  global.fetch = online;
  $("toast-undo").emit("click"); await settle();
  assert.deepEqual(patches.pop(), [4, "violation", true]);

  // Undo leaves a case alone that changed after this page's decision
  await press(4, "dismissed");
  patches.pop();
  Object.assign(db.find((r) => r.id === 4), { status: "violation" }); // someone else
  $("toast-undo").emit("click"); await settle();
  assert.equal(patches.length, 0);
  assert.equal($("toast-text").textContent, "Case 4 was changed meanwhile, so it was not undone");

  // double click does not decide the next case
  loaded(); $("confirm-btn").emit("click", { detail: 2 }); await settle();
  assert.equal(patches.length, 0);

  // filters
  $("status-filter").value = "dismissed"; $("status-filter").emit("change");
  assert.equal($("history-count").textContent, "1 of 5 shown");

  // clear all: states the count, Escape cancels, then deletes
  $("history-clear").emit("click"); await settle();
  assert.equal($("ask-title").textContent, "Delete all 5 cases?");
  $("ask").close(""); await settle();
  assert.equal(db.length, 5);
  // a second delete while one is being asked about or sent is ignored
  sent.length = 0;
  $("history-clear").emit("click"); await settle();
  $("history-clear").emit("click"); await settle();
  await press(4, "delete");
  hold = [];
  $("ask").close("ok"); await settle();
  $("history-clear").emit("click"); await settle();
  assert.equal(sent.filter((s) => s.startsWith("DELETE")).length, 1);
  assert.equal(sent.filter((s) => s.startsWith("GET /violations?")).length, 1);
  const answers = hold; hold = null; answers.forEach((answer) => answer()); await settle();
  assert.equal(db.length, 0);
  assert.equal($("desk-case").hidden, true);
  assert.match($("desk-empty").textContent, /^Nothing is waiting/);
  // a full answer: waiting cases older than the newest 1000 are still fetched
  const many = Array.from({ length: 1000 }, (_, i) => row(5000 - i, { status: "dismissed", processed: 1,
    timestamp: "2026-12-20T00:00:00" }));
  const old = row(7, { timestamp: "2020-01-01T00:00:00" });
  const realFetch = global.fetch;
  let violations = [];
  global.fetch = async (url, opts) => {
    if (!url.startsWith("/violations?")) return realFetch(url, opts);
    const list = url.includes("needs_review") ? [old] : url.includes("status=violation") ? violations : many;
    return { ok: true, status: 200, json: async () => ({ violations: list }) };
  };
  $("status-filter").value = ""; $("refresh-btn").emit("click"); await settle();
  assert.equal($("case-title").textContent, "Case 7");
  assert.equal($("queue-note").hidden, true);
  violations = many; $("refresh-btn").emit("click"); await settle();
  assert.equal($("queue-note").hidden, false);
  assert.match($("queue-note").textContent, /violation cases/);
  assert.match($("summary").textContent, /1 or more waiting/);
  // with cases possibly unread, the page never says that nothing is waiting
  old.status = "dismissed"; $("refresh-btn").emit("click"); await settle();
  assert.equal($("waiting-title").textContent, "Waiting for your decision");
  assert.doesNotMatch($("desk-empty").textContent, /Nothing is waiting/);
  assert.match($("summary").textContent, /more may be waiting/);
  global.fetch = realFetch;

  // an older answer that arrives late is dropped
  hold = [];
  $("refresh-btn").emit("click"); $("refresh-btn").emit("click"); await settle();
  const [stats1, list1, stats2, list2] = hold; // each refresh asks for /stats, then cases
  hold = null;
  list2({ violations: [row(8)] }); await settle();
  list1({ violations: [row(9)] }); stats1(); stats2(); await settle();
  assert.equal($("case-title").textContent, "Case 8");

  // "Both" on a photo is refused and nothing is sent
  sent.length = 0; checkValue = "both";
  await choose("a.png", "image/png");
  assert.match($("check-note").textContent, /only for video/);
  assert.equal(sent.length, 0);

  // only the newest choice of photo may change the page
  checkValue = "seat_belt"; hold = [];
  await choose("a.png", "image/png");
  await choose("b.png", "image/png");
  const [older, newer] = hold; hold = null;
  const answer = (verdict) => ({ check: "seat_belt", verdict, reason: null, processing_time: 1 });
  newer(answer("belt_found")); await settle();
  older(answer("no_vehicle")); await settle();
  assert.equal($("verdict-title").textContent, "Belt seen");
  assert.equal($("verdict").className, "verdict plain");
  fire(100);
  assert.equal($("announce").textContent,
    "Result: Belt seen. This answer is often wrong on road cameras, so do not rely on it");

  // the caveat for motorcycle cards, once, only when the verdict does not say it
  const bikes = (verdict) => ({ check: "helmet", verdict, reason: null, processing_time: 1,
    motorcycles: [{ n: 1, riders: 1, verdict: "helmet_found" },
      { n: 2, riders: 1, verdict: "needs_review", violation_id: 8 }] });
  checkValue = "helmet";
  for (const [verdict, hidden] of [["needs_review", false], ["helmet_found", true]]) {
    hold = []; await choose("c.png", "image/png");
    const [reply] = hold; hold = null; reply(bikes(verdict)); await settle();
    assert.equal($("moto-found").hidden, hidden);
  }
  assert(!$("moto-grid").innerHTML.includes("No picture") && !$("moto-grid").innerHTML.includes("<img"));
  assert($("moto-grid").innerHTML.includes("Plate not read"));

  // one card for each car of a seat belt photo, and the note
  checkValue = "seat_belt";
  hold = []; await choose("d.png", "image/png");
  const [reply] = hold; hold = null;
  reply({ check: undefined, verdict: "needs_review", reason: "no_seatbelt", processing_time: 1,
    note: "1 vehicle was too far away to check",
    vehicles: [{ n: 1, verdict: "needs_review", reason: "no_seatbelt", violation_id: 8,
      annotated_image: "output/a.jpg", warning: "w1" }, { n: 2, verdict: "belt_found", reason: null }] });
  await settle();
  const carCards = $("moto-grid").innerHTML;
  assert(carCards.includes("<p>Vehicle 1, case 8</p>") && carCards.includes("<p>Vehicle 2</p>"));
  assert(carCards.includes('src="/annotated/8"') && carCards.includes("Belt may be missing"));
  assert(!carCards.includes("riders") && !carCards.includes("Motorcycle"));
  assert.equal($("result-saved").textContent, "Vehicles: 2, checked in 1 s");
  assert.equal($("moto-note").textContent, "1 vehicle was too far away to check");
  assert.equal($("result-warning").textContent, "w1");
  assert.equal($("result-plate").hidden, true);
  assert.equal($("moto-found").hidden, false);

  // a plate that may not be stored says so without blaming the format
  hold = []; await choose("e.png", "image/png");
  const [shown] = hold; hold = null;
  shown({ verdict: "needs_review", reason: "no_seatbelt", processing_time: 1, violation_id: 8,
    license_plate: { number: "135", confidence: 0.9, is_valid_format: false } });
  await settle();
  assert($("result-plate").innerHTML.includes("Not certain, so not stored"));
  assert(!$("result-plate").innerHTML.includes("90"));

  // video cards: escaped, plate wording, and kept over a refresh
  const vehicle = (n, extra) => ({ n, time: n, check: "helmet", verdict: "helmet_found", reason: null,
    image: "/videos/j1/vehicles/" + n + ".jpg", plate: null, plate_valid: false, violation_id: null,
    riders: 1, ...extra });
  video = { state: "done", progress: 1, vehicles: [vehicle(1),
    vehicle(2, { verdict: "needs_review", violation_id: 8 }),
    vehicle(3, { plate: "<b>x</b>", warning: '<img onerror="a">' })] };
  await choose("road.mp4", "video/mp4");
  const cards = [...$("vehicle-grid").children];
  assert.equal(cards.length, 3);
  assert(cards[1].innerHTML.includes("Plate not checked"));
  assert(cards[0].innerHTML.includes("Plate not read"));
  assert(!cards[2].innerHTML.includes("<b>") && !cards[2].innerHTML.includes("<img onerror"));
  assert(cards.every((li) => li.innerHTML.includes('loading="lazy"')));
  // the ones that need a check come first, each group by time, with both counts
  assert.equal($("video-total").textContent, "Vehicles tracked: 3. Need your check: 1. Others: 2.");
  assert.equal($("video-status").textContent, "Video done.", "the count is not said twice");
  assert.equal($("video-more").hidden, true);
  assert.deepEqual(cards.map((li) => li.innerHTML.match(/vehicles\/(\d)\.jpg/)[1]), ["2", "1", "3"]);
  // a flagged card opens its case in the review desk, while the case waits
  db = [row(8, { violation_type: "no_helmet", check_type: "helmet" }), row(9)];
  $("refresh-btn").emit("click"); await settle();
  const review = () => cards[0].reviews[0];
  assert.equal(cards[0].reviews.length, 1);
  assert.equal(cards[1].reviews.length, 0, "nothing to review on an unflagged card");
  assert($("history-body").children.some((tr) => tr.cells_.found.innerHTML === "Helmet: Helmet may be missing"));
  assert.equal(review().getAttribute("aria-disabled"), "false");
  const click = async (target) => {
    for (const f of docListeners.click) f({ target });
    await settle();
  };
  $("case-title").textContent = "";
  await key("ArrowRight");
  await click(review());
  assert.equal($("case-title").textContent, "Case 8");
  assert.equal(active, $("case-title"));
  db[0].status = "dismissed"; db[0].processed = 1;
  $("refresh-btn").emit("click"); await settle();
  assert.equal(review().getAttribute("aria-disabled"), "true");
  await key("ArrowRight");
  const open = $("case-title").textContent;
  await click(review());
  assert.equal($("case-title").textContent, open, "a decided case cannot be reviewed");

  // a photo with several vehicles: each is boxed and numbered over the picture
  checkValue = "seat_belt";
  Object.assign($("result-img"), { naturalWidth: 640, naturalHeight: 480, clientWidth: 320, clientHeight: 240 });
  hold = []; await choose("f.png", "image/png");
  const [marked] = hold; hold = null;
  marked({ verdict: "needs_review", reason: "no_seatbelt", processing_time: 1, vehicles: [
    { n: 1, verdict: "needs_review", reason: "no_seatbelt", box: [10, 20, 110, 90], violation_id: 9 },
    { n: 2, verdict: "belt_found", reason: null, box: [200, 30, 300, 100] }] });
  await settle();
  $("result-img").emit("load");
  const marks = $("result-marks").innerHTML;
  assert.equal($("result-marks").hidden, false);
  assert(marks.includes('viewBox="0 0 640 480"'));
  assert(marks.includes('class="mark yellow"') && marks.includes('class="mark plain"'));
  assert(marks.includes('x="10" y="20" width="100" height="70"'));
  assert(marks.includes(">1</text>") && marks.includes(">2</text>"));
  // a result without vehicles has none
  hold = []; await choose("g.png", "image/png");
  const [bare] = hold; hold = null;
  bare({ verdict: "no_vehicle", reason: null, processing_time: 1 });
  await settle();
  $("result-img").emit("load");
  assert.equal($("result-marks").hidden, true);
  assert.equal($("result-marks").innerHTML, "");

  // Undo waits while another decision is being saved
  db = [row(1), row(2)];
  $("refresh-btn").emit("click"); await settle(); loaded();
  await key("c");
  patches.pop();
  const undoFirst = () => $("toast-undo").emit("click");
  loaded();
  hold = []; await key("d"); // still on its way
  undoFirst(); await settle();
  assert.match($("toast-text").textContent, /Undo again/);
  assert.equal(patches.filter((p) => p[2] === false).length, 0);
  const waiting_ = hold; hold = null; waiting_.forEach((a) => a()); await settle();
  patches.length = 0;

  // an Undo whose answer was lost: trying again knows the change was its own
  db = [row(3)];
  $("refresh-btn").emit("click"); await settle(); loaded();
  await key("c"); patches.pop();
  const real = global.fetch;
  global.fetch = async (url, opts = {}) => {
    const answer = await real(url, opts);
    if (opts.method === "PATCH") throw new TypeError("the answer was lost");
    return answer;
  };
  $("toast-undo").emit("click"); await settle();
  assert.match($("toast-text").textContent, /^Case 3 was not undone/);
  global.fetch = real;
  $("toast-undo").emit("click"); await settle();
  assert.equal($("toast-text").textContent, "Case 3 is waiting again");
  patches.length = 0;

  // the focus is not lost when the message goes
  loaded(); await key("c"); patches.pop();
  $("toast-undo").parent = $("toast");
  $("toast").emit("focusin", { relatedTarget: $("refresh-btn") });
  active = $("toast-undo"); $("toast-undo").emit("click"); await settle();
  assert.equal(active, $("refresh-btn"));
  patches.length = 0;

  // many video vehicles: the first 60 of each group, and a button for the rest
  video = { state: "done", progress: 1, vehicles: [
    ...Array.from({ length: 70 }, (_, i) => vehicle(i + 1, { verdict: "needs_review" })),
    ...Array.from({ length: 65 }, (_, i) => vehicle(i + 101))] };
  await choose("road.mp4", "video/mp4");
  assert.equal($("vehicle-grid").children.length, 120);
  assert.equal($("video-more").hidden, false);
  assert.equal($("video-more").textContent, "Show all 135 vehicles");
  $("video-more").emit("click"); await settle();
  assert.equal($("vehicle-grid").children.length, 135);
  assert.equal($("video-more").hidden, true);
  assert.equal(active && active.tag, "button", "the focus goes to the first new card");
  assert.equal($("video-total").textContent, "Vehicles tracked: 135. Need your check: 70. Others: 65.");

  // the first load of the cases fails: say so and offer Refresh
  const up = global.fetch;
  global.fetch = async (url, opts) => {
    if (url.startsWith("/violations?")) throw new TypeError("offline");
    return up(url, opts);
  };
  $("desk-empty").textContent = "Loading cases…"; $("desk-refresh").hidden = true;
  eval(fs.readFileSync(root + "app.js", "utf8"));
  await settle();
  assert.equal($("desk-empty").textContent, "The cases could not be loaded.");
  assert.equal($("desk-refresh").hidden, false);
  global.fetch = up; db = [];
  $("desk-refresh").emit("click"); await settle();
  assert.equal($("desk-refresh").hidden, true);
  assert.match($("desk-empty").textContent, /^Nothing is waiting/);

  console.log("behaviour checks passed");
})().catch((e) => { console.error(e); process.exit(1); });
