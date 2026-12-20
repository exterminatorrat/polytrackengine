(() => {
  const MSG_SOURCE = "pt-replay-grabber";
  const STORAGE_KEY = "pt_captured_replays";
  const MAX_ITEMS = 50;

  let overlayRoot = null;
  let listEl = null;
  let badgeEl = null;
  let expanded = true;
  let localItems = [];

  function sanitizeFilename(s) {
    return String(s || "ghost")
      .replace(/[^a-zA-Z0-9._-]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .slice(0, 40) || "ghost";
  }

  function formatTime(frames) {
    if (typeof frames !== "number" || !Number.isFinite(frames)) return "unknown";
    return (frames / 1000).toFixed(3) + "s";
  }

  function makeFilename(item) {
    const nick = sanitizeFilename(item.nickname);
    const t = typeof item.frames === "number" ? (item.frames / 1000).toFixed(3) + "s" : item.id;
    return `polytrack_${nick}_${t}.replay`;
  }

  function downloadReplay(item) {
    const blob = new Blob([item.recording], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = makeFilename(item);
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function ensureOverlay() {
    if (overlayRoot || !document.body) return;
    const host = document.createElement("div");
    host.id = "pt-replay-grabber-host";
    host.style.cssText =
      "position:fixed;right:12px;bottom:12px;z-index:2147483647;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;";
    const shadow = host.attachShadow({ mode: "open" });

    shadow.innerHTML = `
      <style>
        .box {
          background: rgba(15, 23, 42, 0.92);
          color: #f8fafc;
          border: 1px solid rgba(148, 163, 184, 0.35);
          border-radius: 10px;
          box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
          width: 290px;
          font-size: 12px;
          overflow: hidden;
          backdrop-filter: blur(8px);
        }
        .hdr {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 8px 10px;
          background: rgba(30, 41, 59, 0.95);
          cursor: pointer;
          user-select: none;
        }
        .title { font-weight: 700; color: #38bdf8; display: flex; align-items: center; gap: 6px; }
        .badge {
          background: #0ea5e9;
          color: #0f172a;
          border-radius: 999px;
          padding: 1px 6px;
          font-size: 11px;
          font-weight: 700;
        }
        .list { max-height: 240px; overflow-y: auto; padding: 6px; display: flex; flex-direction: column; gap: 6px; }
        .row {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 6px;
          background: rgba(30, 41, 59, 0.7);
          border-radius: 6px;
          padding: 6px 8px;
        }
        .meta { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .nick { font-weight: 600; color: #f1f5f9; }
        .time { color: #34d399; font-size: 11px; }
        .btns { display: flex; gap: 4px; flex-shrink: 0; }
        button {
          background: #0284c7;
          color: #fff;
          border: none;
          border-radius: 5px;
          padding: 4px 7px;
          font-size: 11px;
          font-weight: 600;
          cursor: pointer;
          font-family: inherit;
        }
        button:hover { background: #0369a1; }
        button.copy { background: #334155; }
        button.copy:hover { background: #475569; }
      </style>
      <div class="box">
        <div class="hdr" id="hdr">
          <div class="title"><span>.replay Grabber</span><span class="badge" id="badge">0</span></div>
          <span id="toggle">▾</span>
        </div>
        <div class="list" id="list"></div>
      </div>
    `;

    document.body.appendChild(host);
    overlayRoot = host;
    listEl = shadow.getElementById("list");
    badgeEl = shadow.getElementById("badge");
    const toggleEl = shadow.getElementById("toggle");

    shadow.getElementById("hdr").addEventListener("click", () => {
      expanded = !expanded;
      listEl.style.display = expanded ? "flex" : "none";
      toggleEl.textContent = expanded ? "▾" : "▸";
    });
  }

  function renderOverlay() {
    if (localItems.length === 0) return;
    ensureOverlay();
    if (!listEl || !badgeEl) return;
    badgeEl.textContent = String(localItems.length);
    listEl.innerHTML = "";
    for (const item of localItems.slice(0, 12)) {
      const row = document.createElement("div");
      row.className = "row";

      const meta = document.createElement("div");
      meta.className = "meta";
      meta.innerHTML = `<div class="nick"></div><div class="time"></div>`;
      meta.querySelector(".nick").textContent = item.nickname;
      meta.querySelector(".time").textContent = `${formatTime(item.frames)} · ${item.recording.length}B`;

      const btns = document.createElement("div");
      btns.className = "btns";

      const dlBtn = document.createElement("button");
      dlBtn.textContent = "Save";
      dlBtn.addEventListener("click", () => downloadReplay(item));

      const cpBtn = document.createElement("button");
      cpBtn.className = "copy";
      cpBtn.textContent = "Copy";
      cpBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(item.recording);
          cpBtn.textContent = "✓";
          setTimeout(() => (cpBtn.textContent = "Copy"), 1000);
        } catch {
          cpBtn.textContent = "Err";
        }
      });

      btns.appendChild(dlBtn);
      btns.appendChild(cpBtn);
      row.appendChild(meta);
      row.appendChild(btns);
      listEl.appendChild(row);
    }
  }

  function saveItems(newItems) {
    chrome.storage.local.get([STORAGE_KEY], (res) => {
      const existing = Array.isArray(res[STORAGE_KEY]) ? res[STORAGE_KEY] : [];
      const byRecording = new Map();
      for (const it of [...newItems, ...existing]) {
        if (!byRecording.has(it.recording)) byRecording.set(it.recording, it);
      }
      const merged = [...byRecording.values()].slice(0, MAX_ITEMS);
      localItems = merged;
      chrome.storage.local.set({ [STORAGE_KEY]: merged });
      renderOverlay();
    });
  }

  window.addEventListener("message", (ev) => {
    if (ev.source !== window) return;
    const msg = ev.data;
    if (!msg || msg.source !== MSG_SOURCE || msg.type !== "recordings") return;
    if (Array.isArray(msg.items) && msg.items.length > 0) {
      saveItems(msg.items);
    }
  });
})();
