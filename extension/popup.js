const STORAGE_KEY = "pt_captured_replays";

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

function render(items) {
  const root = document.getElementById("root");
  root.innerHTML = "";
  if (!items || items.length === 0) {
    root.innerHTML = `<div class="empty">No replays captured yet.<br/>Open a PolyTrack leaderboard and click <b>Watch</b> or <b>Race</b> on any ghost to capture its exact 1:1 <code>.replay</code> file.</div>`;
    return;
  }
  const list = document.createElement("div");
  list.className = "list";
  for (const item of items) {
    const row = document.createElement("div");
    row.className = "row";

    const meta = document.createElement("div");
    meta.className = "meta";
    meta.innerHTML = `<div class="nick"></div><div class="sub"></div>`;
    meta.querySelector(".nick").textContent = item.nickname;
    meta.querySelector(".sub").textContent = `${formatTime(item.frames)} · ${item.recording.length} chars`;

    const btns = document.createElement("div");
    btns.className = "btns";

    const dl = document.createElement("button");
    dl.textContent = "Download";
    dl.addEventListener("click", () => downloadReplay(item));

    const cp = document.createElement("button");
    cp.className = "sec";
    cp.textContent = "Copy";
    cp.addEventListener("click", async () => {
      await navigator.clipboard.writeText(item.recording);
      cp.textContent = "Copied";
      setTimeout(() => (cp.textContent = "Copy"), 1000);
    });

    btns.appendChild(dl);
    btns.appendChild(cp);
    row.appendChild(meta);
    row.appendChild(btns);
    list.appendChild(row);
  }
  root.appendChild(list);
}

chrome.storage.local.get([STORAGE_KEY], (res) => {
  render(Array.isArray(res[STORAGE_KEY]) ? res[STORAGE_KEY] : []);
});

document.getElementById("clearBtn").addEventListener("click", () => {
  chrome.storage.local.set({ [STORAGE_KEY]: [] }, () => render([]));
});
