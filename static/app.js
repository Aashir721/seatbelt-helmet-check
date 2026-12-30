"use strict";

const $ = (id) => document.getElementById(id);

const HTML_ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => HTML_ESCAPES[c]);

const TYPE_NAMES = { seat_belt: "Seat belt", helmet: "Helmet" };
/* reason: [short, one sentence] */
const REASONS = {
  no_seatbelt: ["Belt may be missing", "The driver or a passenger may have no seat belt. Please check the picture."],
  low_confidence: ["Not sure", "The app is not sure what it saw. Please check the picture."],
  belt_not_visible: ["Belt not seen", "No seat belt could be seen. Please check the picture."],
  no_helmet: ["Helmet may be missing", "A rider may have no helmet. Please check the picture."],
  helmet_not_visible: ["Helmet not seen", "A rider's helmet could not be seen. Please check the picture."],
};
const reasonText = (reason, long) => (REASONS[reason] ? REASONS[reason][long ? 1 : 0] : reason || "");

/* Text only changes when it differs, so a refresh leaves the page alone. */
function setText(id, text) {
  const el = $(id);
  if (el.textContent !== String(text)) el.textContent = text;
}
function setHtml(el, html) {
  if (el._html !== html) el.innerHTML = el._html = html;
}
function show(id, visible) { $(id).hidden = !visible; }
function showText(id, text) { setText(id, text || ""); show(id, Boolean(text)); }

async function api(url, options) {
  let res;
  try {
    res = await fetch(url, options);
  } catch (_) {
    throw new Error("The app did not answer. Check that it is still running, then try again.");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const error = new Error(typeof data.detail === "string" ? data.detail : "Server error " + res.status);
    error.status = res.status;
    throw error;
  }
  return data;
}

/* ---------- formatting ---------- */

function fmtTime(iso) {
  const d = new Date(iso);
  if (isNaN(d)) return iso;
  return d.toLocaleString(undefined, {
    year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  });
}

function timeAgo(iso) {
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (isNaN(s)) return "";
  if (s < 60) return "just now";
  if (s < 3600) return Math.floor(s / 60) + " min ago";
  if (s < 86400) return Math.floor(s / 3600) + " h ago";
  return Math.floor(s / 86400) + " d ago";
}

function clock(seconds) {
  const s = Math.floor(seconds || 0);
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}

const sourceText = (row) => (row.source === "video" ? "Video at " + clock(row.video_time) : "Photo");

/* The number plate. Without a number it is an empty, dashed plate. */
function plateHtml(number, { large, valid = true, empty = "Not read" } = {}) {
  const size = large ? " large" : "";
  if (!number) return '<span class="plate unread' + size + '">' + esc(empty) + "</span>";
  return '<span class="plate' + size + '">' + esc(number) + "</span>" +
    (valid ? "" : '<span class="plate-remark">Not certain, so not stored</span>');
}

/* What the model saw in a picture or video vehicle. */
function verdictView(verdict, check) {
  if (verdict === "violation") return ["red", "Possible violation"];
  if (verdict === "belt_found") return ["plain", "Belt seen"]; // often wrong, see BELT_SEEN
  if (verdict === "helmet_found") return ["green", "Helmet found"];
  if (verdict === "no_vehicle") {
    return ["plain", check === "helmet" ? "No rider to check" : "Nothing to check"];
  }
  return ["yellow", "Needs your check"];
}

/* Where a stored case stands. */
function caseStatus(row) {
  if (row.status === "dismissed") return ["plain", "Dismissed"];
  if (row.status === "violation") {
    return ["red", row.processed ? "Violation confirmed" : "Violation seen, not confirmed"];
  }
  return ["yellow", "Needs your check"];
}
const chip = ([colour, text]) => '<span class="status ' + colour + '">' + text + "</span>";

/* A video merge can replace a case's picture, so its address carries what changed. */
const pictureUrl = (row) => "/annotated/" + row.id + "?t=" +
  encodeURIComponent(row.violation_type + "_" + row.video_time);

const BELT_SEEN = "This answer is often wrong on road cameras, so do not rely on it.";

/* ---------- theme ---------- */

const THEME_KEY = "seatbelt-detection-theme";

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  setText("theme-toggle", theme === "dark" ? "Light theme" : "Dark theme");
}

let savedTheme = null;
try { savedTheme = localStorage.getItem(THEME_KEY); } catch (_) {}
applyTheme(savedTheme || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));

$("theme-toggle").addEventListener("click", () => {
  const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
  applyTheme(next);
  try { localStorage.setItem(THEME_KEY, next); } catch (_) {}
});

/* ---------- toast and dialogs ---------- */

let toastTimer = null;
let undoAction = null;

const TOAST_MS = 8000;
/* the message must never sit on these */
const KEEP_CLEAR = ["confirm-btn", "dismiss-btn", "dropzone", "remove-btn", "video-cancel", "video-show"];

/* Bottom of the window, or the top if it would cover a button there. */
function placeToast() {
  const el = $("toast");
  if (el.hidden) return;
  el.classList.remove("top");
  const box = el.getBoundingClientRect();
  const covers = KEEP_CLEAR.some((id) => {
    const b = $(id).getBoundingClientRect();
    return b.width > 0 && b.left < box.right && b.right > box.left &&
      b.top < box.bottom + 12 && b.bottom > box.top - 12; // 12: it slides in
  });
  if (covers) el.classList.add("top");
}
window.addEventListener("scroll", placeToast, { passive: true });
window.addEventListener("resize", placeToast);

/* The one live element that is always on the page: text put into a box that was
   hidden a moment ago is often not read out. */
function announce(message) {
  setText("announce", ""); // emptied first, so that the same message twice is read twice
  setTimeout(() => setText("announce", message), 100);
}

/* Hiding what has the focus would drop it: give it back to where it came from. */
let beforeToast = null;
$("toast").addEventListener("focusin", (e) => {
  if (e.relatedTarget && !$("toast").contains(e.relatedTarget)) beforeToast = e.relatedTarget;
});
function leaveToast() {
  if (beforeToast) beforeToast.focus({ preventScroll: true });
  if (!beforeToast || document.activeElement !== beforeToast) $("main").focus({ preventScroll: true });
}

function toast(message, { error = false, undo = null } = {}) {
  const el = $("toast");
  if (!undo && document.activeElement === $("toast-undo")) leaveToast();
  undoAction = undo;
  el.hidden = false;
  el.className = "toast" + (error ? " error" : "");
  setText("toast-text", message);
  show("toast-undo", Boolean(undo));
  placeToast();
  announce(message + (undo ? ". Undo is available." : ""));
  clearTimeout(toastTimer);
  const hide = () => {
    if (el.contains(document.activeElement) || el.matches(":hover")) toastTimer = setTimeout(hide, 2000);
    else el.hidden = true;
  };
  toastTimer = setTimeout(hide, TOAST_MS);
}

$("toast-undo").addEventListener("click", () => {
  const action = undoAction;
  undoAction = null;
  if ($("toast").contains(document.activeElement)) leaveToast();
  $("toast").hidden = true;
  if (action) action();
});

window.addEventListener("error", (e) => {
  toast("Something went wrong on this page (" + e.message + "). Reload the page.", { error: true });
});

/* Resolves true only if the person presses the action button. */
function ask(title, text, action) {
  const dialog = $("ask");
  setText("ask-title", title);
  setText("ask-text", text);
  setText("ask-ok", action);
  dialog.returnValue = ""; // Escape keeps the old value
  dialog.showModal();
  return new Promise((resolve) => dialog.addEventListener("close",
    () => resolve(dialog.returnValue === "ok"), { once: true }));
}

let zoomOpener = null;

document.addEventListener("click", (e) => {
  const button = e.target.closest("[data-zoom]");
  const img = button && button.querySelector("img");
  if (!img || !img.getAttribute("src")) return;
  zoomOpener = button;
  $("lb-img").src = img.src;
  $("lb-img").alt = img.alt;
  $("lightbox").showModal();
});
$("lightbox").addEventListener("click", (e) => {
  if (e.target === $("lightbox") || e.target === $("lb-img")) $("lightbox").close();
});
$("lightbox").addEventListener("close", () => {
  if (zoomOpener && zoomOpener.isConnected) zoomOpener.focus();
});

/* ---------- the cases ---------- */

const MAX_ROWS = 1000; // the most /violations returns
let cases = []; // newest first
let casesLoaded = false;
let casesRequest = 0;
let stats = null;

/* Not yet decided by a person. Oldest first, so new cases join at the end. */
const isWaiting = (row) => row.status === "needs_review" ||
  (row.status === "violation" && !row.processed);
const queue = () => cases.filter(isWaiting).reverse();

function renderCases() {
  renderDesk();
  renderTable();
  renderSummary();
  syncReview();
  placeToast(); // the buttons may have moved
}

const fetchCases = async (filter = "") =>
  (await api("/violations?limit=" + MAX_ROWS + filter)).violations || [];

/* The newest cases, plus older waiting ones once there are more than one answer holds.
   There is no paging, so say so when even the filtered lists are full. */
async function fetchAllCases() {
  const newest = await fetchCases();
  if (newest.length < MAX_ROWS) return [newest, ""];
  const [review, violation] = await Promise.all(
    ["needs_review", "violation"].map((status) => fetchCases("&status=" + status)));
  const byId = new Map([...newest, ...review, ...violation].map((row) => [row.id, row]));
  const rows = [...byId.values()].sort((a, b) =>
    String(b.timestamp || "").localeCompare(String(a.timestamp || "")) || b.id - a.id);
  const notes = [];
  if (review.length === MAX_ROWS) {
    notes.push("Only the newest " + MAX_ROWS + " cases that need your check are listed. " +
      "Older ones appear as you decide these.");
  }
  if (violation.length === MAX_ROWS) {
    notes.push("Only the newest " + MAX_ROWS + " violation cases are read, so an older one " +
      "that nobody confirmed may be missing here. Export the cases to see all of them.");
  }
  return [rows, notes.join(" ")];
}

async function loadCases() {
  const request = ++casesRequest;
  try {
    const [rows, note] = await fetchAllCases();
    if (request !== casesRequest) return; // a newer answer is on its way
    cases = rows;
    casesLoaded = true;
    show("desk-refresh", false);
    showText("queue-note", note);
    showText("list-error", "");
    renderCases();
  } catch (err) {
    if (request !== casesRequest) return;
    showText("list-error", "The case list could not be loaded. " + err.message);
    if (!casesLoaded) { // the desk would say "Loading" for ever
      setText("desk-empty", "The cases could not be loaded.");
      show("desk-refresh", true);
    }
  }
}

function renderSummary() {
  if (!stats) return;
  const waiting = cases.filter(isWaiting).length;
  const count = (n, word) => n + " " + word + (n === 1 ? "" : "s");
  const waitingText = $("queue-note").hidden ? waiting + " waiting"
    : waiting ? waiting + " or more waiting" : "more may be waiting";
  setText("summary", count(stats.analyses, "photo check") + " since the app started, " +
    count(stats.violations, "violation") + ", " + waitingText + ", " +
    count(stats.plates_read, "plate") + " read" +
    (stats.avg_time === null ? "" : ", " + stats.avg_time.toFixed(1) + " s on average"));
}

/* ---------- review desk ---------- */

let currentId = null;
let currentPlace = 0;
let shownId = null; // the case on screen, to animate only a real change
let deciding = false;

function renderDesk() {
  if (!casesLoaded) return;
  const waiting = queue();
  const partial = !$("queue-note").hidden; // some waiting cases may not have been read
  setText("waiting-title", "Waiting for your decision" +
    (!partial ? " (" + waiting.length + ")" : waiting.length ? " (" + waiting.length + " or more)" : ""));
  if (!waiting.length) {
    currentId = shownId = null;
    const hadFocus = $("desk-case").contains(document.activeElement);
    show("desk-case", false);
    showText("desk-empty", partial ? "None of the cases read here is waiting, but others may be."
      : "Nothing is waiting. Check a photo or video to add cases.");
    if (hadFocus) $("desk-empty").focus();
    return;
  }
  let place = waiting.findIndex((row) => row.id === currentId);
  if (place < 0) place = Math.min(currentPlace, waiting.length - 1);
  const row = waiting[place];
  const changed = row.id !== shownId;
  shownId = row.id;
  currentId = row.id;
  currentPlace = place;

  show("desk-empty", false);
  show("desk-case", true);
  setText("case-title", "Case " + row.id);
  setText("case-position", place + 1 + " of " + waiting.length);
  $("prev-btn").setAttribute("aria-disabled", String(place === 0));
  $("next-btn").setAttribute("aria-disabled", String(place === waiting.length - 1));
  setHtml($("case-plate"), plateHtml(row.plate_number, { large: true }));
  // plate_confidence is only about finding the plate, so no percentage is shown
  setText("case-conf", row.plate_number ? "Read by the app. Compare it with the picture." : "");
  setText("case-found", reasonText(row.violation_type, true));
  setText("case-check", TYPE_NAMES[row.check_type] || row.check_type);
  setText("case-source", sourceText(row));
  setText("case-when", fmtTime(row.timestamp) + " (" + timeAgo(row.timestamp) + ")");

  const img = $("case-img");
  const url = row.image_path ? pictureUrl(row) : "";
  if (img.getAttribute("src") !== url) {
    img.alt = "Evidence picture for case " + row.id + ": " + reasonText(row.violation_type);
    img.className = url ? "pending" : ""; // never show the previous case's picture
    img.setAttribute("src", url);
    show("case-shot", Boolean(url));
    show("case-nopicture", !url);
  }
  if (changed) {
    const box = $("case");
    box.classList.remove("enter");
    void box.offsetWidth; // restart the animation
    box.classList.add("enter");
  }
}

$("case-img").addEventListener("load", () => {
  $("case-img").className = "";
  placeToast(); // on a phone the buttons move with the picture's height
});
$("case-img").addEventListener("error", () => {
  $("case-img").className = "";
  if (!$("case-img").getAttribute("src")) return;
  show("case-shot", false);
  show("case-nopicture", true);
});

function step(by) {
  const waiting = queue();
  const next = waiting[waiting.findIndex((row) => row.id === currentId) + by];
  if (!next) return;
  currentId = next.id;
  renderDesk();
}

async function setStatus(id, status, processed = true) {
  await api("/violations/" + id, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status, processed }),
  });
  casesRequest++; // an answer asked for before this is out of date
  const row = cases.find((c) => c.id === id);
  if (row) Object.assign(row, { status, processed: processed ? 1 : 0 });
}

const saveFailed = (id, err) => toast(err.status === 404
  ? "Case " + id + " no longer exists. It may have been deleted."
  : "The decision for case " + id + " was not saved. " + err.message, { error: true });

/* Confirm or dismiss, from the desk or the table. */
async function decide(id, status) {
  const row = cases.find((c) => c.id === id);
  if (!row || deciding) return;
  deciding = true;
  const before = { status: row.status, processed: row.processed };
  try {
    const waiting = queue();
    const place = waiting.findIndex((c) => c.id === id);
    await setStatus(id, status);
    if (id === currentId) {
      const next = waiting[place + 1] || waiting.find((c) => c.id !== id);
      currentId = next ? next.id : null;
      // after the last one, start again at the front
      currentPlace = next ? queue().findIndex((c) => c.id === next.id) : 0;
    }
    renderCases(); // first, so the message is placed around the new buttons
    toast("Case " + id + (status === "violation" ? " confirmed" : " dismissed"),
      { undo: () => undo(id, before, status) });
  } catch (err) {
    saveFailed(id, err);
  }
  deciding = false;
  loadCases();
  refreshStats();
}

/* Puts back both the status and whether a person had reviewed the case, but only if
   the case is still as this page's decision left it. */
async function undo(id, before, decided, retry = false) {
  if (deciding) {
    toast("A decision is still being saved. Then press Undo again.",
      { undo: () => undo(id, before, decided, retry) });
    return;
  }
  deciding = true;
  try {
    const list = await fetchCases("&status=" + decided);
    const now = list.find((c) => c.id === id);
    let undone = Boolean(now && now.processed);
    if (undone) {
      await setStatus(id, before.status, Boolean(before.processed));
    } else if (retry) { // only the answer to our own request may have been lost
      const was = (before.status === decided ? list
        : await fetchCases("&status=" + before.status)).find((c) => c.id === id);
      undone = Boolean(was) && Boolean(was.processed) === Boolean(before.processed);
      if (undone) {
        casesRequest++;
        Object.assign(cases.find((c) => c.id === id) || {}, was);
      }
    }
    if (!undone) {
      toast("Case " + id + (!now && list.length === MAX_ROWS
        ? " could not be checked" : " was changed meanwhile") + ", so it was not undone",
        { error: true });
    } else {
      const row = cases.find((c) => c.id === id);
      if (row && isWaiting(row)) currentId = id;
      renderCases();
      toast(isWaiting(before)
        ? "Case " + id + " is waiting again"
        : "Case " + id + " is back to “" + caseStatus(before)[1] + "”");
    }
  } catch (err) {
    if (err.status === 404) saveFailed(id, err);
    else toast("Case " + id + " was not undone. " + err.message,
      { error: true, undo: () => undo(id, before, decided, true) }); // so it can be tried again
  }
  deciding = false;
  loadCases();
  refreshStats();
}

function decideCurrent(status) {
  // not while the picture of this case is still on its way
  if (currentId !== null && $("case-img").className !== "pending") decide(currentId, status);
}

[["confirm-btn", "violation"], ["dismiss-btn", "dismissed"]].forEach(([id, status]) =>
  $(id).addEventListener("click", (e) => {
    if (e.detail > 1) return; // a double click must not decide the next case too
    decideCurrent(status);
  }));
$("prev-btn").addEventListener("click", () => step(-1));
$("next-btn").addEventListener("click", () => step(1));
// after a mouse click the C, D and arrow keys keep working
["confirm-btn", "dismiss-btn", "prev-btn", "next-btn"].forEach((id) =>
  $(id).addEventListener("click", (e) => { if (e.detail) $(id).blur(); }));

/* One press, one action: a held Enter or Space would click a button over and over,
   in the review desk, the table and the dialog alike. */
document.addEventListener("keydown", (e) => {
  if (e.repeat && (e.key === "Enter" || e.key === " ") && e.target.closest("button")) e.preventDefault();
}, true);

/* C and D must not decide a case that nobody can see. */
function deskInView() {
  const box = $("desk-case").getBoundingClientRect();
  return box.bottom > 0 && box.top < window.innerHeight;
}

const CONTROLS = "input, select, textarea, button, a, summary, label, dialog, [role=button], [contenteditable]";
const KEYS = {
  c: () => decideCurrent("violation"),
  d: () => decideCurrent("dismissed"),
  arrowleft: () => step(-1),
  arrowright: () => step(1),
};

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || e.repeat || e.defaultPrevented) return;
  const key = e.key.toLowerCase();
  if (!Object.hasOwn(KEYS, key) || currentId === null) return;
  if ((e.target.closest && e.target.closest(CONTROLS)) || document.querySelector("dialog[open]")) return;
  if ((key === "c" || key === "d") && !deskInView()) return;
  e.preventDefault();
  KEYS[key]();
});

/* ---------- all cases ---------- */

const COLUMNS = ["picture", "plate", "found", "status", "time", "actions"];
const tableRows = new Map(); // case id -> <tr>, kept so that focus survives a refresh

function makeRow(id) {
  const tr = document.createElement("tr");
  tr.cells_ = {};
  COLUMNS.forEach((name) => {
    const td = document.createElement("td");
    td.className = "col-" + name;
    tr.appendChild(td);
    tr.cells_[name] = td;
  });
  const button = (act, label, extra) => '<button type="button" class="btn small' + extra +
    '" data-act="' + act + '" data-id="' + id + '" aria-label="' + label + " case " + id + '">' +
    label + "</button>";
  tr.cells_.actions.innerHTML = '<div class="actions">' + button("violation", "Confirm", "") +
    button("dismissed", "Dismiss", "") + button("delete", "Delete", " danger") + "</div>";
  return tr;
}

function fillRow(tr, row) {
  const cell = tr.cells_;
  setHtml(cell.picture, row.image_path
    ? '<button type="button" class="shot" data-zoom aria-label="Enlarge picture of case ' + row.id +
      '"><img src="' + esc(pictureUrl(row)) + '" alt="Evidence picture for case ' + row.id +
      '" loading="lazy"></button>'
    : '<span class="muted">No picture</span>');
  setHtml(cell.plate, plateHtml(row.plate_number));
  setHtml(cell.found, esc(TYPE_NAMES[row.check_type] || row.check_type) + ": " +
    esc(reasonText(row.violation_type)));
  setHtml(cell.status, chip(caseStatus(row)));
  setHtml(cell.time, "Case " + row.id + ", " + esc(sourceText(row).toLowerCase()) + "<br>" +
    '<span class="muted">' + esc(fmtTime(row.timestamp)) + "</span>");
  // the decision already made cannot be made again
  const buttons = cell.actions.querySelectorAll("[data-act]");
  buttons.forEach((b) => {
    if (b.dataset.act !== "delete") {
      b.setAttribute("aria-disabled", String(Boolean(row.processed) && b.dataset.act === row.status));
    }
  });
}

function renderTable() {
  if (!casesLoaded) return;
  const body = $("history-body");
  const ids = new Set(cases.map((row) => row.id));
  tableRows.forEach((tr, id) => {
    if (!ids.has(id)) {
      tr.remove();
      tableRows.delete(id);
    }
  });
  const status = $("status-filter").value;
  const type = $("type-filter").value;
  const plate = $("history-search").value.trim().toLowerCase();
  let shown = 0;
  cases.forEach((row, i) => {
    let tr = tableRows.get(row.id);
    if (!tr) tableRows.set(row.id, (tr = makeRow(row.id)));
    fillRow(tr, row);
    tr.hidden = !((!status || row.status === status) && (!type || row.check_type === type) &&
      (!plate || (row.plate_number || "").toLowerCase().includes(plate)));
    if (!tr.hidden) shown++;
    if (body.children[i] !== tr) body.insertBefore(tr, body.children[i] || null);
  });
  setText("history-count", shown + " of " + cases.length + " shown" +
    (cases.length >= MAX_ROWS ? " (the newest " + MAX_ROWS + " and older waiting cases are listed)" : ""));
  show("history-table", shown > 0);
  showText("history-empty", shown ? "" : cases.length ? "No cases match the search and filters."
    : "No cases recorded yet.");
}

["status-filter", "type-filter"].forEach((id) => $(id).addEventListener("change", renderTable));
$("history-search").addEventListener("input", renderTable);

function refreshAll() {
  refreshStats();
  loadCases();
}

function afterDelete() {
  refreshAll();
  if (videoJob) pollVideo(videoJob); // the video cards say "case deleted"
}

/* While a delete is being asked about or sent, another one is ignored. */
let removing = false;
const oneAtATime = (action) => async (...args) => {
  if (removing) return;
  removing = true;
  try {
    await action(...args);
  } finally {
    removing = false;
  }
};

const deleteCase = oneAtATime(async (id) => {
  if (!await ask("Delete case " + id + "?", "The case and its picture are deleted for good.", "Delete case")) return;
  try {
    await api("/violations/" + id, { method: "DELETE" });
    toast("Case " + id + " deleted");
  } catch (err) {
    toast("Case " + id + " was not deleted. " + err.message, { error: true });
  }
  afterDelete();
});

$("history-body").addEventListener("click", (e) => {
  const button = e.target.closest("[data-act]");
  if (!button || e.detail > 1 || button.getAttribute("aria-disabled") === "true") return;
  const id = Number(button.dataset.id);
  if (button.dataset.act === "delete") deleteCase(id);
  else decide(id, button.dataset.act);
});

$("history-clear").addEventListener("click", oneAtATime(async () => {
  await loadCases(); // so the number asked about is current
  if (!cases.length) { toast("There are no cases to delete."); return; }
  const count = cases.length >= MAX_ROWS ? "all cases (" + MAX_ROWS + " or more)"
    : cases.length === 1 ? "1 case" : "all " + cases.length + " cases";
  if (!await ask("Delete " + count + "?",
    "Every case, whatever its status, and every picture is deleted for good.", "Delete everything")) return;
  try {
    const data = await api("/violations", { method: "DELETE" });
    toast("Deleted " + data.cleared + (data.cleared === 1 ? " case" : " cases"));
  } catch (err) {
    toast("The cases were not deleted. " + err.message, { error: true });
  }
  afterDelete();
}));

$("refresh-btn").addEventListener("click", refreshAll);
$("desk-refresh").addEventListener("click", refreshAll);

/* ---------- status line and footer ---------- */

let serverStart = null; // from /stats; the browser only counts on from it

function renderUptime() {
  if (serverStart === null) return;
  const s = Math.max(0, Math.floor((Date.now() - serverStart) / 1000));
  setText("uptime", [s / 3600, (s % 3600) / 60, s % 60]
    .map((n) => String(Math.floor(n)).padStart(2, "0")).join(":"));
}

async function refreshStats() {
  try {
    stats = await api("/stats");
    setText("app-status", "Ready, running on " + (stats.engine === "gpu" ? "GPU" : "CPU"));
    serverStart = Date.now() - stats.uptime * 1000;
    renderUptime();
    renderSummary();
  } catch (_) {
    setText("app-status", "Not connected to the app");
  }
}

/* Opened from another device, "this computer" would be the wrong one. */
if (!["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)) {
  setText("privacy", "Files are checked by the computer that runs this app and are not sent anywhere else.");
}

/* ---------- choosing a file ---------- */

const VIDEO_NAME = /\.(mp4|m4v|mov|avi|mkv|webm)$/i;
let helmetOff = ""; // why the helmet check cannot run; "" if it can
let latest = null; // which result is shown: "photo" or "video"
let checkNumber = 0; // only the newest choice of file may change the page

const chosenCheck = () => (document.querySelector('input[name="check"]:checked') || {}).value || "seat_belt";
const showCheckNote = (text) => showText("check-note", text || helmetOff);

async function loadChecks() {
  try {
    const { helmet } = await api("/checks");
    helmetOff = helmet.available ? "" : "Helmet check is off. " + helmet.reason;
    $("check-helmet").disabled = $("check-both").disabled = !helmet.available;
    showCheckNote();
  } catch (_) { /* the server answers 503 if it is off */ }
}

document.querySelectorAll('input[name="check"]').forEach((radio) =>
  radio.addEventListener("change", () => {
    showCheckNote();
    $("file-input").value = ""; // so the same file can be chosen again
  }));

function setFile(file) {
  if (!file) return;
  const isVideo = file.type.startsWith("video/") || VIDEO_NAME.test(file.name);
  showText("check-error", "");
  if (!isVideo && !file.type.startsWith("image/")) {
    showText("check-error", "That is not a photo or a video. Choose a JPG, PNG or video file.");
    return;
  }
  if (!isVideo && chosenCheck() === "both") {
    showCheckNote("“Both” is only for video. For a photo, choose Seat belt or Helmet.");
    $("file-input").value = "";
    return;
  }
  showCheckNote();
  setText("chosen-name", file.name);
  show("chosen", true);
  const number = ++checkNumber;
  if (isVideo) uploadVideo(file, number);
  else checkPhoto(file, number);
}

$("choose-btn").addEventListener("click", () => $("file-input").click());
$("file-input").addEventListener("change", (e) => setFile(e.target.files[0]));
$("remove-btn").addEventListener("click", () => {
  show("chosen", false);
  $("file-input").value = "";
});

const dropzone = $("dropzone");
["dragenter", "dragover", "dragleave", "drop"].forEach((type) =>
  dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    dropzone.classList.toggle("drag", type === "dragenter" || type === "dragover");
    if (type === "drop") setFile(e.dataTransfer.files[0]);
  }));

function busy(text) {
  setText("busy-text", text);
  show("busy", Boolean(text));
}

function upload(url, file) {
  const form = new FormData();
  form.append("file", file);
  form.append("check", chosenCheck());
  return api(url, { method: "POST", body: form });
}

function showResult(kind) {
  latest = kind;
  show("result", kind !== null);
  show("photo-result", kind === "photo");
  if (kind === "photo") drawMarks(); // the picture has a size only while it shows
  show("video-result", kind === "video");
  show("video-show", kind !== "video" && videoJob !== null);
}

/* ---------- photo result ---------- */

let photoUrl = null; // the person's own photo, for results without an evidence image
let photoMarks = []; // the vehicles to box on it
let photoCase = null;

async function checkPhoto(file, number) {
  busy("Checking the photo…");
  showResult(null);
  try {
    const data = await upload("/detect", file);
    if (number !== checkNumber) return;
    renderPhoto(data, file);
    showResult("photo");
    refreshAll();
  } catch (err) {
    if (number !== checkNumber) return;
    showText("check-error", "The photo could not be checked. " + err.message);
  }
  busy("");
}

function renderPhoto(d, file) {
  const helmet = d.check === "helmet";
  const [colour, title] = verdictView(d.verdict, d.check);
  $("verdict").className = "verdict " + colour;
  setText("verdict-title", title);
  const found = d.verdict === "belt_found" || d.verdict === "helmet_found";
  setText("verdict-text", d.verdict === "belt_found" ? BELT_SEEN
    : found ? "The app saw one. It can be wrong." : reasonText(d.reason, true));

  const oldUrl = photoUrl;
  photoUrl = null;
  const img = $("result-img");
  // the evidence image shows where to look; otherwise the person's own photo
  const evidence = !helmet && d.violation_id && d.annotated_image &&
    (d.verdict === "violation" || d.verdict === "needs_review");
  img.src = evidence ? "/annotated/" + d.violation_id : (photoUrl = URL.createObjectURL(file));
  img.alt = (evidence ? "Evidence picture: " : "Your photo: ") + title;
  if (oldUrl) URL.revokeObjectURL(oldUrl);

  const plate = d.license_plate;
  photoCase = d.violation_id || null;
  show("result-plate", Boolean(photoCase));
  $("result-plate").innerHTML = photoCase
    ? plateHtml(plate && plate.number, { large: true, valid: !plate || plate.is_valid_format }) : "";
  $("copy-plate").value = plate ? plate.number : "";
  show("copy-plate", Boolean(plate));
  show("result-review", Boolean(photoCase));
  const items = d.motorcycles || d.vehicles || []; // each has its own card
  photoMarks = evidence ? [] : items.filter((m) => m.box).map((m) =>
    ({ n: m.n, box: m.box, colour: verdictView(m.verdict, d.check)[0] }));
  drawMarks();
  setText("result-saved", [
    helmet ? "Motorcycles: " + items.length : d.vehicles ? "Vehicles: " + items.length
      : photoCase ? "Saved as case " + photoCase : "Not saved as a case",
    "checked in " + d.processing_time + " s",
  ].join(", "));
  showText("result-warning", [d.warning, ...items.map((m) => m.warning)].filter(Boolean).join(". "));
  showText("moto-note", d.note);
  show("moto-found", !found && items.some((m) => /_found$/.test(m.verdict)));
  setText("moto-found", helmet ? "Found means the app saw one. It can be wrong."
    : "“Belt seen” is often wrong on road cameras, so do not rely on it.");
  announce("Result: " + [title, $("verdict-text").textContent, $("result-warning").textContent, d.note]
    .filter(Boolean).map((s) => s.replace(/\.$/, "")).join(". "));
  $("moto-grid").setAttribute("aria-label", "Result for each " + (helmet ? "motorcycle" : "vehicle"));
  $("moto-grid").innerHTML = items.map((m) => photoCard(m, helmet)).join("");
  syncReview();
}

/* Numbered boxes over the photo, the numbers of the cards. An SVG with the
   picture's own pixel sizes is fitted to it just as the picture is. */
function drawMarks() {
  const img = $("result-img");
  const width = img.naturalWidth, height = img.naturalHeight;
  const on = Boolean(photoMarks.length && width && height);
  show("result-marks", on);
  // one screen pixel, in pixels of the picture
  const px = on ? 1 / (Math.min(img.clientWidth / width, img.clientHeight / height) || 1) : 1;
  setHtml($("result-marks"), on ? '<svg viewBox="0 0 ' + width + " " + height + '">' +
    photoMarks.map(({ n, box: [x1, y1, x2, y2], colour }) =>
      '<g class="mark ' + colour + '"><rect x="' + x1 + '" y="' + y1 + '" width="' + (x2 - x1) +
      '" height="' + (y2 - y1) + '"/><rect class="tag" x="' + x1 + '" y="' + y1 + '" width="' +
      22 * px + '" height="' + 18 * px + '"/><text x="' + (x1 + 11 * px) + '" y="' + (y1 + 14 * px) +
      '" font-size="' + 14 * px + '">' + Number(n) + "</text></g>").join("") + "</svg>" : "");
}
$("result-img").addEventListener("load", drawMarks);
window.addEventListener("resize", drawMarks);

$("copy-plate").addEventListener("click", () => {
  navigator.clipboard.writeText($("copy-plate").value)
    .then(() => toast("Plate copied"))
    .catch(() => toast("The plate could not be copied. Select it and copy it by hand.", { error: true }));
});

function reviewCase(id) {
  if (!cases.some((c) => c.id === id && isWaiting(c))) {
    toast("Case " + id + " is not waiting for a decision.");
    return;
  }
  currentId = id;
  renderDesk();
  $("waiting").scrollIntoView({ block: "start" });
  $("case-title").focus({ preventScroll: true }); // not a button: nothing is decided by Enter
}
$("result-review").addEventListener("click", () => reviewCase(photoCase));

/* ---------- vehicle cards ---------- */

const reviewHtml = (id) => (id ? '<p><button type="button" class="btn small" data-review="' +
  Number(id) + '" aria-label="Review case ' + Number(id) + '">Review</button></p>' : "");

/* A card's button works only while its case waits for a decision. */
function syncReview() {
  document.querySelectorAll("[data-review]").forEach((button) => {
    const id = Number(button.dataset.review);
    button.setAttribute("aria-disabled", String(!cases.some((c) => c.id === id && isWaiting(c))));
  });
}
document.addEventListener("click", (e) => {
  const button = e.target.closest("[data-review]");
  if (button && button.getAttribute("aria-disabled") !== "true") reviewCase(Number(button.dataset.review));
});

const shotHtml = (src, alt) => '<button type="button" class="shot" data-zoom aria-label="Enlarge: ' +
  alt + '"><img src="' + esc(src) + '" alt="' + alt + '" loading="lazy"></button>';

/* One card of a photo result: a motorcycle (helmet) or a car, bus or truck. */
function photoCard(m, helmet) {
  const plate = m.license_plate;
  const name = (helmet ? "Motorcycle " : "Vehicle ") + Number(m.n);
  return '<li class="vehicle">' +
    (m.annotated_image ? shotHtml("/annotated/" + m.violation_id, name.toLowerCase()) : "") +
    "<p>" + name + (helmet ? ", riders: " + Number(m.riders) : "") +
      (m.violation_id ? ", case " + Number(m.violation_id) : "") + "</p>" +
    "<p>" + chip(verdictView(m.verdict, helmet ? "helmet" : "seat_belt")) + "</p>" +
    (m.reason ? "<p>" + esc(reasonText(m.reason)) + "</p>" : "") +
    (m.violation_id
      ? "<p>" + plateHtml(plate && plate.number,
        { valid: !plate || plate.is_valid_format, empty: "Plate not read" }) + "</p>" : "") +
    (m.warning ? '<p class="note">' + esc(m.warning) + "</p>" : "") +
    reviewHtml(m.violation_id) +
    "</li>";
}

function vehicleCard(v) {
  return shotHtml(v.image, "vehicle " + Number(v.n) + " at " + clock(v.time)) +
    "<p>" + esc(TYPE_NAMES[v.check] || v.check) + (v.riders ? ", riders: " + Number(v.riders) : "") +
      ", at " + clock(v.time) + (v.violation_id ? ", case " + Number(v.violation_id) : "") +
      (v.case_deleted ? ", case deleted" : "") + "</p>" +
    "<p>" + chip(verdictView(v.verdict, v.check)) + "</p>" +
    (v.reason ? "<p>" + esc(reasonText(v.reason)) + "</p>" : "") +
    "<p>" + plateHtml(v.plate, {
      valid: v.plate_valid,
      empty: v.violation_id || v.case_deleted ? "Plate not read" : "Plate not checked",
    }) + "</p>" +
    (v.warning ? '<p class="note">' + esc(v.warning) + "</p>" : "") +
    reviewHtml(v.violation_id);
}

/* ---------- video ---------- */

const VIDEO_KEY = "seatbelt-detection-video-job";
let videoJob = null;
let videoTimer = null;
let videoShown = "";
const videoCards = new Map(); // vehicle number -> <li>
const FIRST_CARDS = 60; // of each group, until "Show all" is pressed
let showAllCards = false;
let lastJob = null;

function rememberVideo(id) {
  try {
    if (id) localStorage.setItem(VIDEO_KEY, id);
    else localStorage.removeItem(VIDEO_KEY);
  } catch (_) {}
}

async function uploadVideo(file, number) {
  busy("Uploading the video…");
  try {
    const data = await upload("/videos", file);
    followVideo(data.job_id);
    if (number === checkNumber) showResult("video");
  } catch (err) {
    if (number === checkNumber) showText("check-error", "The video was not accepted. " + err.message);
  }
  if (number === checkNumber) busy("");
}

function followVideo(id) {
  clearTimeout(videoTimer);
  videoJob = id;
  videoShown = "";
  showAllCards = false;
  rememberVideo(id);
  videoCards.clear();
  $("vehicle-grid").innerHTML = "";
  renderVideo({ state: "queued", progress: 0, vehicles: [] });
  pollVideo(id);
}

async function pollVideo(id) {
  let again = true;
  try {
    const job = await api("/videos/" + id);
    if (id !== videoJob) return; // a newer video replaced this one
    again = job.state === "queued" || job.state === "running";
    renderVideo(job);
  } catch (err) {
    if (id !== videoJob) return;
    if (err.status === 404) { // the server was restarted
      videoJob = null;
      rememberVideo(null);
      show("video-panel", false);
      if (latest === "video") showResult(null);
      return;
    }
  }
  if (again) {
    clearTimeout(videoTimer);
    videoTimer = setTimeout(() => pollVideo(id), 1000);
  }
}

function renderVideo(job) {
  lastJob = job;
  const active = job.state === "queued" || job.state === "running";
  const percent = Math.round((job.progress || 0) * 100);
  const messages = {
    queued: "Waiting to start…",
    running: "Checking the video… " + percent + "%",
    done: job.vehicles.length ? "Video done."
      : job.note ? "Video done. No vehicles were checked." : "Video done. No vehicles were found.",
    failed: "The video check failed: " + (job.error || "unknown error") + ". Try again.",
    cancelled: "Video cancelled. Cases already saved stay in the list.",
  };
  show("video-panel", true);
  show("video-show", latest !== "video");
  setText("video-status", (messages[job.state] || job.state) + (job.note ? " " + job.note : ""));
  $("video-progress").value = percent;
  show("video-progress", active);
  show("video-cancel", active);
  if (job.state === "queued") $("video-cancel").disabled = false;
  const flagged = (v) => v.verdict === "needs_review" || v.verdict === "violation";
  const waiting = job.vehicles.filter(flagged).length;
  setText("video-total", "Vehicles tracked: " + job.vehicles.length + ". Need your check: " +
    waiting + ". Others: " + (job.vehicles.length - waiting) + ".");

  const shown = JSON.stringify(job.vehicles);
  if (shown === videoShown) return;
  videoShown = shown;
  const grid = $("vehicle-grid");
  const order = (a, b) => flagged(b) - flagged(a) || a.time - b.time;
  const sorted = job.vehicles.slice().sort(order);
  const counts = [0, 0];
  const visible = showAllCards ? sorted
    : sorted.filter((v) => ++counts[flagged(v) ? 0 : 1] <= FIRST_CARDS);
  show("video-more", visible.length < sorted.length);
  setText("video-more", "Show all " + sorted.length + " vehicles");
  visible.forEach((v, i) => {
    let li = videoCards.get(v.n);
    if (!li) {
      videoCards.set(v.n, (li = document.createElement("li")));
      li.className = "vehicle";
    }
    const hadFocus = li.contains(document.activeElement);
    setHtml(li, vehicleCard(v));
    if (grid.children[i] !== li) grid.insertBefore(li, grid.children[i] || null);
    if (hadFocus && !li.contains(document.activeElement)) li.querySelector("button").focus();
  });
  while (grid.children.length > visible.length) grid.children[grid.children.length - 1].remove();
  syncReview();
  refreshAll();
}

$("video-cancel").addEventListener("click", async () => {
  if (!videoJob) return;
  $("video-cancel").disabled = true;
  try {
    await api("/videos/" + videoJob, { method: "DELETE" });
  } catch (err) {
    $("video-cancel").disabled = false;
    toast("The video was not cancelled. " + err.message, { error: true });
  }
});

$("video-more").addEventListener("click", () => {
  const before = new Set($("vehicle-grid").children);
  showAllCards = true;
  videoShown = "";
  renderVideo(lastJob);
  // the button is gone now, so the focus goes to the first card it brought
  const added = [...$("vehicle-grid").children].find((li) => !before.has(li));
  if (added) added.querySelector("button").focus();
});

$("video-show").addEventListener("click", () => {
  showResult("video");
  $("result").scrollIntoView({ block: "start" });
});

/* ---------- start ---------- */

loadChecks();
refreshAll();
setInterval(renderUptime, 1000);
setInterval(refreshAll, 10000);
/* After a reload, show the last video again (running or finished). */
try {
  const lastVideo = localStorage.getItem(VIDEO_KEY);
  if (lastVideo) {
    followVideo(lastVideo);
    showResult("video");
  }
} catch (_) {}
