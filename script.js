"use strict";

/* =========================================================
   Scientific Discovery AI — frontend logic
   Talks to the FastAPI backend:
     POST /upload-papers   (multipart, field name "files")
     POST /ask             ({ question, k })
     GET  /health
   ========================================================= */

/* ---------- Constants (mirror the backend limits) ---------- */
const MAX_FILE_SIZE = 25 * 1024 * 1024; // 25 MB per PDF
const MAX_FILES = 10;
const MIN_QUESTION = 3;
const MAX_QUESTION = 2000;
const HEALTH_INTERVAL_MS = 15000;

// If this page is served by FastAPI on port 8000, use the same origin.
// Otherwise default to the usual local uvicorn address (changeable in settings).
const DEFAULT_API =
  location.protocol.startsWith("http") && location.port === "8000"
    ? location.origin
    : "http://127.0.0.1:8000";

/* ---------- Tiny helpers ---------- */
const $ = (sel, root = document) => root.querySelector(sel);

const storage = {
  get(key, fallback) {
    try {
      const v = localStorage.getItem("sdai:" + key);
      return v === null ? fallback : v;
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try { localStorage.setItem("sdai:" + key, value); } catch { /* ignore */ }
  },
};

/** Create a DOM element: h("div", { class: "x", onclick: fn }, child, ...) */
function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "dataset") Object.assign(el.dataset, value);
    else if (key.startsWith("on") && typeof value === "function") el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return el;
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

/* ---------- Icons (Feather-style, inline SVG) ---------- */
const ICONS = {
  menu: '<line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="18" x2="21" y2="18"/>',
  flask: '<path d="M9 3h6"/><path d="M10 3v6L4.5 19a2 2 0 0 0 1.8 3h11.4a2 2 0 0 0 1.8-3L14 9V3"/><path d="M7.5 15h9"/>',
  sliders: '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
  moon: '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
  sun: '<circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/>',
  upload: '<polyline points="16 16 12 12 8 16"/><line x1="12" y1="12" x2="12" y2="21"/><path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/>',
  file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>',
  x: '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>',
  refresh: '<polyline points="23 4 23 10 17 10"/><polyline points="1 20 1 14 7 14"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/>',
  trash: '<polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6M14 11v6M9 6V4h6v2"/>',
  send: '<line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/>',
  copy: '<rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
  check: '<polyline points="20 6 9 17 4 12"/>',
};

function svg(name, size = 18) {
  const paths = ICONS[name] || "";
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;
}

function icon(name, size = 18) {
  const span = document.createElement("span");
  span.className = "icon";
  span.innerHTML = svg(name, size);
  return span;
}

function hydrateIcons(root = document) {
  root.querySelectorAll("[data-icon]").forEach((el) => {
    el.innerHTML = svg(el.dataset.icon, Number(el.dataset.size) || 18);
  });
}

/* ---------- Element references ---------- */
const els = {
  menuBtn: $("#menuBtn"),
  sidebar: $("#sidebar"),
  backdrop: $("#backdrop"),
  status: $("#status"),
  statusText: $("#statusText"),
  themeBtn: $("#themeBtn"),
  settingsBtn: $("#settingsBtn"),
  settingsDialog: $("#settingsDialog"),
  settingsForm: $("#settingsForm"),
  apiInput: $("#apiInput"),
  apiError: $("#apiError"),
  apiResetBtn: $("#apiResetBtn"),
  apiCancelBtn: $("#apiCancelBtn"),

  dropzone: $("#dropzone"),
  fileInput: $("#fileInput"),
  fileList: $("#fileList"),
  progress: $("#progress"),
  progressBar: $("#progressBar"),
  progressText: $("#progressText"),
  uploadBtn: $("#uploadBtn"),
  clearFilesBtn: $("#clearFilesBtn"),
  uploadResult: $("#uploadResult"),

  refreshBtn: $("#refreshBtn"),
  statVectors: $("#statVectors"),
  statServer: $("#statServer"),
  statHint: $("#statHint"),
  kRange: $("#kRange"),
  kValue: $("#kValue"),

  messages: $("#messages"),
  messagesInner: $("#messagesInner"),
  welcome: $("#welcome"),
  clearChatBtn: $("#clearChatBtn"),
  askForm: $("#askForm"),
  question: $("#questionInput"),
  sendBtn: $("#sendBtn"),
  charCount: $("#charCount"),
  toasts: $("#toasts"),
};

/* ---------- App state ---------- */
const state = {
  apiBase: storage.get("apiBase", DEFAULT_API),
  files: [],
  uploading: false,
  asking: false,
  k: Math.min(10, Math.max(1, parseInt(storage.get("k", "5"), 10) || 5)),
  messageCount: 0,
  answers: new Map(), // message id -> raw answer text (for copying)
};

/* =========================================================
   Theme
   ========================================================= */
function currentTheme() {
  return (
    document.documentElement.dataset.theme ||
    (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")
  );
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  // Show the icon for the theme you would switch TO.
  els.themeBtn.innerHTML = svg(theme === "dark" ? "sun" : "moon", 18);
}

els.themeBtn.addEventListener("click", () => {
  const next = currentTheme() === "dark" ? "light" : "dark";
  applyTheme(next);
  storage.set("theme", next);
});

/* =========================================================
   Toasts
   ========================================================= */
function toast(message, type = "info", duration = 5000) {
  const el = h("div", { class: `toast ${type}`, role: type === "error" ? "alert" : "status" }, message);
  els.toasts.append(el);
  const remove = () => {
    el.classList.add("leaving");
    setTimeout(() => el.remove(), 220);
  };
  el.addEventListener("click", remove);
  setTimeout(remove, duration);
}

/* =========================================================
   API layer
   ========================================================= */
function apiUrl(path) {
  return state.apiBase.replace(/\/+$/, "") + path;
}

function unreachableMessage() {
  return `Cannot reach the server at ${state.apiBase}. Make sure the backend is running and, if this page is hosted elsewhere, that CORS is enabled.`;
}

/** Turn FastAPI's various `detail` shapes into a readable string. */
function formatDetail(detail) {
  if (detail === null || detail === undefined || detail === "") return "";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => {
        if (d && d.msg) {
          const where = Array.isArray(d.loc) ? d.loc.slice(1).join(".") : "";
          return where ? `${where}: ${d.msg}` : d.msg;
        }
        return typeof d === "string" ? d : JSON.stringify(d);
      })
      .join("; ");
  }
  if (typeof detail === "object") {
    let msg = detail.message || "Request failed.";
    if (Array.isArray(detail.failed_files) && detail.failed_files.length) {
      msg += " " + detail.failed_files.map((f) => `${f.filename}: ${f.error}`).join("; ");
    }
    return msg;
  }
  return String(detail);
}

async function requestJSON(path, options = {}) {
  let res;
  try {
    res = await fetch(apiUrl(path), options);
  } catch {
    throw new Error(unreachableMessage());
  }

  let data = null;
  try { data = await res.json(); } catch { /* non-JSON body */ }

  if (!res.ok) {
    const err = new Error(formatDetail(data && data.detail) || `Request failed (HTTP ${res.status}).`);
    err.status = res.status;
    err.detail = data ? data.detail : null;
    throw err;
  }
  return data;
}

/** Upload with progress events (fetch cannot report upload progress). */
function xhrUpload(path, formData, { onProgress, onSent } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", apiUrl(path));

    xhr.upload.addEventListener("progress", (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total);
    });
    xhr.upload.addEventListener("load", () => { if (onSent) onSent(); });

    xhr.addEventListener("load", () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { /* non-JSON body */ }
      resolve({ ok: xhr.status >= 200 && xhr.status < 300, status: xhr.status, data });
    });
    xhr.addEventListener("error", () => reject(new Error(unreachableMessage())));
    xhr.addEventListener("abort", () => reject(new Error("Upload was cancelled.")));

    xhr.send(formData);
  });
}

/* =========================================================
   Health / status
   ========================================================= */
function setStatus(stateName, text) {
  els.status.dataset.state = stateName;
  els.statusText.textContent = text;
}

async function checkHealth() {
  try {
    const data = await requestJSON("/health");
    setStatus("online", "Server online");
    els.statServer.textContent = "Online";
    if (data.vector_store_loaded) {
      els.statVectors.textContent = Number(data.total_vectors || 0).toLocaleString();
      els.statHint.textContent =
        data.total_vectors > 0
          ? "Ready — ask a question about your papers."
          : "The index is empty. Upload papers to get started.";
    } else {
      els.statVectors.textContent = "—";
      els.statHint.textContent = "The index is loaded on the first upload or question.";
    }
  } catch {
    setStatus("offline", "Server offline");
    els.statServer.textContent = "Offline";
    els.statVectors.textContent = "—";
    els.statHint.textContent = `Could not reach ${state.apiBase}`;
  }
}

/* =========================================================
   Settings dialog
   ========================================================= */
function openSettings() {
  els.apiInput.value = state.apiBase;
  els.apiError.hidden = true;
  els.settingsDialog.showModal();
  els.apiInput.focus();
  els.apiInput.select();
}

els.settingsBtn.addEventListener("click", openSettings);
els.apiCancelBtn.addEventListener("click", () => els.settingsDialog.close());
els.apiResetBtn.addEventListener("click", () => { els.apiInput.value = DEFAULT_API; });

els.settingsForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const raw = els.apiInput.value.trim().replace(/\/+$/, "");
  try {
    const url = new URL(raw);
    if (!/^https?:$/.test(url.protocol)) throw new Error("bad protocol");
  } catch {
    els.apiError.textContent = "Please enter a valid http:// or https:// URL.";
    els.apiError.hidden = false;
    return;
  }
  state.apiBase = raw;
  storage.set("apiBase", raw);
  els.settingsDialog.close();
  setStatus("checking", "Connecting…");
  checkHealth();
  toast("Backend URL saved.", "success", 2500);
});

els.settingsDialog.addEventListener("click", (e) => {
  if (e.target === els.settingsDialog) els.settingsDialog.close(); // click on backdrop
});

/* =========================================================
   Sidebar (mobile drawer)
   ========================================================= */
function setSidebar(open) {
  els.sidebar.classList.toggle("open", open);
  els.backdrop.hidden = !open;
  els.menuBtn.setAttribute("aria-expanded", String(open));
}

els.menuBtn.addEventListener("click", () => setSidebar(!els.sidebar.classList.contains("open")));
els.backdrop.addEventListener("click", () => setSidebar(false));

/* =========================================================
   File selection & upload
   ========================================================= */
function addFiles(fileList) {
  const rejected = [];

  for (const file of fileList) {
    const isPdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
    if (!isPdf) { rejected.push(`${file.name}: only PDF files are supported`); continue; }
    if (file.size === 0) { rejected.push(`${file.name}: file is empty`); continue; }
    if (file.size > MAX_FILE_SIZE) { rejected.push(`${file.name}: exceeds the 25 MB limit`); continue; }

    const duplicate = state.files.some(
      (f) => f.name === file.name && f.size === file.size && f.lastModified === file.lastModified
    );
    if (duplicate) continue;

    if (state.files.length >= MAX_FILES) {
      rejected.push(`${file.name}: maximum of ${MAX_FILES} files per upload`);
      continue;
    }
    state.files.push(file);
  }

  renderFileList();
  if (rejected.length) toast(rejected.join("\n"), "warn", 7000);
}

function removeFile(index) {
  state.files.splice(index, 1);
  renderFileList();
}

function renderFileList() {
  els.fileList.replaceChildren(
    ...state.files.map((file, i) =>
      h("li", { class: "file-item" },
        icon("file", 18),
        h("div", { class: "file-info" },
          h("div", { class: "file-name", title: file.name }, file.name),
          h("div", { class: "file-size" }, formatBytes(file.size))
        ),
        h("button", {
          class: "icon-btn small",
          type: "button",
          "aria-label": `Remove ${file.name}`,
          disabled: state.uploading,
          onclick: () => removeFile(i),
        }, icon("x", 16))
      )
    )
  );
  els.fileList.hidden = state.files.length === 0;
  syncUploadUI();
}

function syncUploadUI() {
  els.uploadBtn.disabled = state.files.length === 0 || state.uploading;
  els.clearFilesBtn.disabled = state.files.length === 0 || state.uploading;
  els.uploadBtn.textContent = state.uploading
    ? "Indexing…"
    : state.files.length > 1
      ? `Upload & index ${state.files.length} papers`
      : "Upload & index";
  els.dropzone.classList.toggle("disabled", state.uploading);
  els.fileList.querySelectorAll("button").forEach((b) => { b.disabled = state.uploading; });
}

function showProgress(fraction, text) {
  els.progress.hidden = false;
  els.progressText.textContent = text;
  if (fraction === null) {
    els.progressBar.classList.add("indeterminate");
    els.progressBar.style.width = "";
  } else {
    els.progressBar.classList.remove("indeterminate");
    els.progressBar.style.width = `${Math.round(fraction * 100)}%`;
  }
}

function hideProgress() {
  els.progress.hidden = true;
  els.progressBar.classList.remove("indeterminate");
  els.progressBar.style.width = "0";
}

function pill(kind, text) {
  return h("span", { class: `pill ${kind}` }, text);
}

function renderUploadResult(data) {
  const uploaded = data.uploaded_files || [];
  const skipped = data.skipped_files || [];
  const failed = data.failed_files || [];

  const items = [
    h("div", { class: "result-pills" },
      pill("success", `${uploaded.length} added`),
      skipped.length > 0 && pill("info", `${skipped.length} skipped`),
      failed.length > 0 && pill("danger", `${failed.length} failed`),
      uploaded.length > 0 && pill("muted", `${data.total_chunks_stored ?? 0} chunks stored`)
    ),
  ];

  for (const f of uploaded) {
    const sections = (f.sections_found || []).filter(Boolean);
    items.push(
      h("div", { class: "result-item success" },
        h("div", { class: "result-title" }, f.title || f.filename),
        h("div", { class: "result-sub" },
          [f.filename, f.total_pages ? `${f.total_pages} pages` : null, `${f.total_chunks} chunks`]
            .filter(Boolean).join(" · ")
        ),
        sections.length > 0 && h("div", { class: "tag-row" }, sections.map((s) => h("span", { class: "tag" }, s)))
      )
    );
  }

  for (const name of skipped) {
    items.push(
      h("div", { class: "result-item info" },
        h("div", { class: "result-title" }, name),
        h("div", { class: "result-sub" }, "Already in the index — skipped.")
      )
    );
  }

  for (const f of failed) {
    items.push(
      h("div", { class: "result-item danger" },
        h("div", { class: "result-title" }, f.filename),
        h("div", { class: "result-sub" }, f.error)
      )
    );
  }

  els.uploadResult.replaceChildren(...items);
  els.uploadResult.hidden = false;
}

async function uploadFiles() {
  if (!state.files.length || state.uploading) return;

  const formData = new FormData();
  state.files.forEach((file) => formData.append("files", file, file.name)); // backend field: "files"

  state.uploading = true;
  els.uploadResult.hidden = true;
  renderFileList();
  showProgress(0, "Uploading… 0%");

  try {
    const res = await xhrUpload("/upload-papers", formData, {
      onProgress: (p) => showProgress(p, `Uploading… ${Math.round(p * 100)}%`),
      onSent: () => showProgress(null, "Extracting text and building embeddings… this can take a minute."),
    });

    if (res.ok) {
      renderUploadResult(res.data);
      const added = res.data.total_uploaded || 0;
      if (added > 0) toast(`Indexed ${added} paper${added === 1 ? "" : "s"}.`, "success");
      else toast("Nothing new to index.", "info");
      state.files = [];
    } else {
      const detail = res.data && res.data.detail;
      const isObject = detail && typeof detail === "object" && !Array.isArray(detail);
      if (isObject && Array.isArray(detail.failed_files)) {
        renderUploadResult({ uploaded_files: [], skipped_files: [], failed_files: detail.failed_files });
      }
      toast(
        (isObject && detail.message) || formatDetail(detail) || `Upload failed (HTTP ${res.status}).`,
        "error",
        8000
      );
    }
  } catch (err) {
    toast(err.message, "error", 8000);
  } finally {
    state.uploading = false;
    hideProgress();
    renderFileList();
    checkHealth();
  }
}

/* Dropzone & file input events */
els.fileInput.addEventListener("change", () => {
  addFiles(els.fileInput.files);
  els.fileInput.value = ""; // allow re-selecting the same file
});

["dragenter", "dragover"].forEach((type) =>
  els.dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    els.dropzone.classList.add("drag");
  })
);
["dragleave", "dragend"].forEach((type) =>
  els.dropzone.addEventListener(type, () => els.dropzone.classList.remove("drag"))
);
els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("drag");
  if (e.dataTransfer && e.dataTransfer.files.length) addFiles(e.dataTransfer.files);
});

// Stop the browser from opening a PDF if it is dropped outside the dropzone.
["dragover", "drop"].forEach((type) => window.addEventListener(type, (e) => e.preventDefault()));

els.uploadBtn.addEventListener("click", uploadFiles);
els.clearFilesBtn.addEventListener("click", () => { state.files = []; renderFileList(); });
els.refreshBtn.addEventListener("click", () => { setStatus("checking", "Connecting…"); checkHealth(); });

/* Retrieval depth (k) */
els.kRange.value = String(state.k);
els.kValue.textContent = String(state.k);
els.kRange.addEventListener("input", () => {
  state.k = Number(els.kRange.value);
  els.kValue.textContent = String(state.k);
  storage.set("k", String(state.k));
});

/* =========================================================
   Markdown rendering (small, safe subset)
   Input is HTML-escaped first, so nothing from the model or
   the PDFs can inject markup.
   ========================================================= */
function renderMarkdown(raw, msgId) {
  const lines = escapeHtml(raw).replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let i = 0;

  const inline = (text) => {
    const codes = [];
    let s = text.replace(/`([^`\n]+)`/g, (_, code) => {
      codes.push(code);
      return `\u0000${codes.length - 1}\u0000`;
    });
    s = s.replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*\w])\*([^*\s][^*\n]*?)\*(?![*\w])/g, "$1<em>$2</em>");
    // Citations: [S1], [S1, S2], [S1; S3]
    s = s.replace(/\[(S\d+(?:\s*[,;]\s*S\d+)*)\]/g, (_, group) =>
      group
        .split(/\s*[,;]\s*/)
        .map((id) => `<button type="button" class="cite" data-source="${id}" title="Show source ${id}">${id}</button>`)
        .join("")
    );
    return s.replace(/\u0000(\d+)\u0000/g, (_, n) => `<code>${codes[Number(n)]}</code>`);
  };

  const isFence = (l) => /^\s*```/.test(l);
  const heading = (l) => l.match(/^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$/);
  const ulItem = (l) => l.match(/^(\s*)([-*+])\s+(.*)$/);
  const olItem = (l) => l.match(/^(\s*)(\d+)[.)]\s+(.*)$/);
  const isHr = (l) => /^\s*([-*_])(\s*\1){2,}\s*$/.test(l);
  const isQuote = (l) => /^\s*&gt;/.test(l);
  const isTableSep = (l) => /^\s*\|?(\s*:?-{3,}:?\s*\|)+(\s*:?-{3,}:?\s*)?\s*$/.test(l);
  const splitRow = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  const startsTable = (idx) => lines[idx].includes("|") && idx + 1 < lines.length && isTableSep(lines[idx + 1]);
  const isBlockStart = (idx) => {
    const l = lines[idx];
    return isFence(l) || heading(l) || isHr(l) || isQuote(l) || ulItem(l) || olItem(l) || startsTable(idx);
  };

  while (i < lines.length) {
    const line = lines[i];

    if (!line.trim()) { i++; continue; }

    // Fenced code block
    if (isFence(line)) {
      const buf = [];
      i++;
      while (i < lines.length && !isFence(lines[i])) buf.push(lines[i++]);
      i++; // closing fence
      out.push(`<pre><code>${buf.join("\n")}</code></pre>`);
      continue;
    }

    // Heading
    const hm = heading(line);
    if (hm) {
      const level = Math.min(hm[1].length + 2, 6); // keep headings compact: # -> h3
      out.push(`<h${level}>${inline(hm[2])}</h${level}>`);
      i++;
      continue;
    }

    // Horizontal rule
    if (isHr(line)) { out.push("<hr>"); i++; continue; }

    // Table
    if (startsTable(i)) {
      const head = splitRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) rows.push(splitRow(lines[i++]));
      out.push(
        '<div class="table-wrap"><table><thead><tr>' +
          head.map((c) => `<th>${inline(c)}</th>`).join("") +
          "</tr></thead><tbody>" +
          rows.map((r) => "<tr>" + r.map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>").join("") +
          "</tbody></table></div>"
      );
      continue;
    }

    // Blockquote
    if (isQuote(line)) {
      const buf = [];
      while (i < lines.length && isQuote(lines[i])) buf.push(lines[i++].replace(/^\s*&gt;\s?/, ""));
      out.push(`<blockquote>${inline(buf.join("<br>"))}</blockquote>`);
      continue;
    }

    // Lists
    if (ulItem(line) || olItem(line)) {
      const ordered = !ulItem(line);
      const matcher = ordered ? olItem : ulItem;
      const items = [];
      let start = null;
      while (i < lines.length) {
        const m = matcher(lines[i]);
        if (!m) break;
        if (ordered && start === null) start = Number(m[2]);
        const indent = m[1].replace(/\t/g, "  ").length;
        items.push({ level: Math.min(Math.floor(indent / 2), 4), text: m[3] });
        i++;
      }
      const tag = ordered ? "ol" : "ul";
      const startAttr = ordered && start !== null && start !== 1 ? ` start="${start}"` : "";
      out.push(
        `<${tag}${startAttr}>` +
          items.map((it) => `<li style="margin-left:${it.level * 18}px">${inline(it.text)}</li>`).join("") +
          `</${tag}>`
      );
      continue;
    }

    // Paragraph
    const buf = [line];
    i++;
    while (i < lines.length && lines[i].trim() && !isBlockStart(i)) buf.push(lines[i++]);
    out.push(`<p>${inline(buf.join("<br>"))}</p>`);
  }

  return out.join("\n");
}

/* =========================================================
   Chat
   ========================================================= */
function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

function removeWelcome() {
  if (els.welcome.isConnected) els.welcome.remove();
}

function addUserMessage(text) {
  const el = h("article", { class: "msg user" }, h("div", { class: "bubble" }, text));
  els.messagesInner.append(el);
  scrollToBottom();
}

function addAssistantPlaceholder() {
  const id = `m${++state.messageCount}`;
  const bubble = h("div", { class: "bubble" },
    h("div", { class: "typing", "aria-label": "Searching the papers and writing an answer" },
      h("span"), h("span"), h("span"))
  );
  const el = h("article", { class: "msg assistant", id },
    h("div", { class: "avatar" }, icon("flask", 18)),
    bubble
  );
  els.messagesInner.append(el);
  scrollToBottom();
  return { id, el, bubble };
}

function sourceCard(source, msgId) {
  const score = typeof source.similarity_score === "number" ? source.similarity_score : null;
  const showBar = score !== null && score >= 0 && score <= 1;
  const metaTags = [
    source.filename,
    source.section,
    source.page_number !== null && source.page_number !== undefined ? `Page ${source.page_number}` : null,
  ].filter(Boolean);

  return h("div", {
    class: "source",
    id: `src-${msgId}-${source.source_id}`,
    dataset: { sourceId: source.source_id },
  },
    h("div", { class: "source-head" },
      h("span", { class: "source-id" }, source.source_id),
      h("span", { class: "source-title" }, source.paper_title || source.filename || "Untitled paper")
    ),
    metaTags.length > 0 && h("div", { class: "source-meta" }, metaTags.map((t) => h("span", { class: "tag" }, t))),
    score !== null && h("div", { class: "score", title: "Similarity score" },
      showBar && h("div", { class: "score-bar" }, h("span", { style: `width:${(score * 100).toFixed(1)}%` })),
      h("span", { class: "score-val" }, `score ${score.toFixed(3)}`)
    )
  );
}

function fillAssistantMessage(m, data) {
  const answer = data.answer || "";
  state.answers.set(m.id, answer);

  const answerEl = h("div", { class: "answer" });
  answerEl.innerHTML = renderMarkdown(answer, m.id);

  const copyBtn = h("button", { class: "copy-btn", type: "button", onclick: () => copyAnswer(m.id, copyBtn) },
    icon("copy", 14), "Copy");

  const sources = data.sources || [];
  const parts = [
    answerEl,
    h("div", { class: "meta" },
      h("span", {}, [
        data.model,
        typeof data.retrieved_chunks === "number" ? `${data.retrieved_chunks} chunk${data.retrieved_chunks === 1 ? "" : "s"} retrieved` : null,
      ].filter(Boolean).join(" · ")),
      copyBtn
    ),
  ];

  if (sources.length > 0) {
    parts.push(
      h("details", { class: "sources" },
        h("summary", {}, `Sources (${sources.length})`),
        h("div", { class: "source-list" }, sources.map((s) => sourceCard(s, m.id)))
      )
    );
  }

  m.bubble.replaceChildren(...parts);
  m.el.scrollIntoView({ behavior: "smooth", block: "start" });
}

function fillAssistantError(m, message) {
  m.el.classList.add("error");
  m.bubble.replaceChildren(
    h("div", { class: "error-title" }, "Something went wrong"),
    h("div", {}, message)
  );
  scrollToBottom();
}

async function copyAnswer(id, button) {
  const text = state.answers.get(id) || "";
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = h("textarea", { style: "position:fixed;opacity:0" });
    ta.value = text;
    document.body.append(ta);
    ta.select();
    try { document.execCommand("copy"); } catch { /* ignore */ }
    ta.remove();
  }
  button.replaceChildren(icon("check", 14), "Copied");
  setTimeout(() => button.replaceChildren(icon("copy", 14), "Copy"), 1800);
}

/* Clicking a citation chip opens and highlights the matching source card */
els.messagesInner.addEventListener("click", (e) => {
  const cite = e.target.closest(".cite");
  if (!cite) return;

  const msg = cite.closest(".msg");
  if (!msg) return;

  const card = msg.querySelector(`.source[data-source-id="${cite.dataset.source}"]`);
  if (!card) {
    toast(`Source ${cite.dataset.source} is not in this answer's source list.`, "warn", 3000);
    return;
  }

  const details = msg.querySelector("details.sources");
  if (details) details.open = true;

  card.scrollIntoView({ behavior: "smooth", block: "center" });
  card.classList.remove("flash");
  void card.offsetWidth; // restart the animation
  card.classList.add("flash");
});

/* Ask a question */
function setAsking(busy) {
  state.asking = busy;
  els.sendBtn.disabled = busy;
  els.askForm.setAttribute("aria-busy", String(busy));
}

async function ask(rawQuestion) {
  if (state.asking) return;

  const question = rawQuestion.trim();
  if (question.length < MIN_QUESTION) {
    toast(`Please enter at least ${MIN_QUESTION} characters.`, "warn", 3000);
    return;
  }
  if (question.length > MAX_QUESTION) {
    toast(`Questions are limited to ${MAX_QUESTION} characters.`, "warn", 3000);
    return;
  }

  setAsking(true);
  setSidebar(false);
  removeWelcome();
  addUserMessage(question);
  els.question.value = "";
  autoResize();
  updateCharCount();

  const placeholder = addAssistantPlaceholder();

  try {
    const data = await requestJSON("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, k: state.k }),
    });
    fillAssistantMessage(placeholder, data);
  } catch (err) {
    fillAssistantError(placeholder, err.message);
    if (!els.question.value) { // give the question back so it can be edited / resent
      els.question.value = question;
      autoResize();
      updateCharCount();
    }
  } finally {
    setAsking(false);
    els.question.focus();
    checkHealth();
  }
}

/* Composer behaviour */
function autoResize() {
  els.question.style.height = "auto";
  els.question.style.height = Math.min(els.question.scrollHeight, 200) + "px";
}

function updateCharCount() {
  const len = els.question.value.length;
  els.charCount.textContent = `${len} / ${MAX_QUESTION}`;
  els.charCount.classList.toggle("over", len > MAX_QUESTION);
}

els.question.addEventListener("input", () => { autoResize(); updateCharCount(); });

els.question.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    els.askForm.requestSubmit();
  }
});

els.askForm.addEventListener("submit", (e) => {
  e.preventDefault();
  ask(els.question.value);
});

/* Suggested prompts */
els.welcome.addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (chip) ask(chip.dataset.prompt);
});

/* Clear chat */
els.clearChatBtn.addEventListener("click", () => {
  if (state.asking) return;
  state.answers.clear();
  els.messagesInner.replaceChildren(els.welcome);
});

/* =========================================================
   Init
   ========================================================= */
(function init() {
  hydrateIcons();

  const savedTheme = storage.get("theme", null);
  if (savedTheme === "light" || savedTheme === "dark") document.documentElement.dataset.theme = savedTheme;
  applyTheme(currentTheme());

  renderFileList();
  updateCharCount();
  checkHealth();
  setInterval(() => { if (!document.hidden) checkHealth(); }, HEALTH_INTERVAL_MS);
})();
