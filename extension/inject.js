(() => {
  if (window.__ptReplayGrabberInstalled) return;
  window.__ptReplayGrabberInstalled = true;

  const MSG_SOURCE = "pt-replay-grabber";
  // Map recordingId (string) -> { id, nickname, frames, trackId }
  const leaderboardMeta = new Map();

  function parseQueryParam(urlStr, key) {
    try {
      const u = new URL(urlStr, window.location.href);
      return u.searchParams.get(key);
    } catch {
      return null;
    }
  }

  function handleLeaderboardPayload(urlStr, text) {
    try {
      const data = JSON.parse(text);
      if (!data || typeof data !== "object") return;
      const trackId = parseQueryParam(urlStr, "trackId") || "";
      const list = Array.isArray(data.entries)
        ? data.entries
        : Array.isArray(data.leaderboard)
        ? data.leaderboard
        : Array.isArray(data)
        ? data
        : [];
      for (const item of list) {
        if (!item || typeof item !== "object" || item.id == null) continue;
        leaderboardMeta.set(String(item.id), {
          id: String(item.id),
          nickname: String(item.name || item.nickname || "player"),
          frames: typeof item.frames === "number" ? item.frames : null,
          trackId,
        });
      }
      if (data.userEntry && data.userEntry.id != null) {
        const u = data.userEntry;
        leaderboardMeta.set(String(u.id), {
          id: String(u.id),
          nickname: String(u.name || u.nickname || "self"),
          frames: typeof u.frames === "number" ? u.frames : null,
          trackId,
        });
      }
    } catch {
      // ignore non-JSON
    }
  }

  function handleRecordingsPayload(urlStr, text) {
    try {
      const data = JSON.parse(text);
      if (!Array.isArray(data)) return;
      const idsParam = parseQueryParam(urlStr, "ids") || "";
      const ids = idsParam ? idsParam.split(",").map((s) => s.trim()) : [];
      const version = parseQueryParam(urlStr, "version") || "0.6.3";

      const captured = [];
      for (let i = 0; i < data.length; i++) {
        const item = data[i];
        if (!item || typeof item !== "object" || typeof item.recording !== "string") continue;
        const id = ids[i] || String(item.id || `rec_${Date.now()}_${i}`);
        const meta = leaderboardMeta.get(id) || {};
        captured.push({
          id,
          nickname: meta.nickname || item.name || item.nickname || `ghost_${id}`,
          frames: typeof item.frames === "number" ? item.frames : meta.frames ?? null,
          trackId: meta.trackId || "",
          version,
          recording: item.recording,
          capturedAt: Date.now(),
        });
      }

      if (captured.length > 0) {
        window.postMessage({ source: MSG_SOURCE, type: "recordings", items: captured }, "*");
      }
    } catch {
      // ignore parse errors
    }
  }

  function inspectResponse(urlStr, text) {
    if (!urlStr || typeof text !== "string") return;
    if (urlStr.includes("/leaderboard")) {
      handleLeaderboardPayload(urlStr, text);
    } else if (urlStr.includes("/recordings")) {
      handleRecordingsPayload(urlStr, text);
    }
  }

  // Passive XMLHttpRequest hook (PolyTrack uses XHR for leaderboard & recordings)
  const origOpen = XMLHttpRequest.prototype.open;
  const origSend = XMLHttpRequest.prototype.send;

  XMLHttpRequest.prototype.open = function (method, url, ...rest) {
    this.__ptUrl = typeof url === "string" ? url : String(url);
    return origOpen.call(this, method, url, ...rest);
  };

  XMLHttpRequest.prototype.send = function (...args) {
    this.addEventListener("load", function () {
      if (this.status === 200 && this.__ptUrl) {
        try {
          inspectResponse(this.__ptUrl, this.responseText);
        } catch {
          // ignore
        }
      }
    });
    return origSend.apply(this, args);
  };

  // Passive fetch hook (future-proofing)
  const origFetch = window.fetch;
  if (typeof origFetch === "function") {
    window.fetch = function (input, init) {
      const urlStr = typeof input === "string" ? input : input?.url || "";
      return origFetch.call(this, input, init).then((resp) => {
        if (resp && resp.ok && (urlStr.includes("/leaderboard") || urlStr.includes("/recordings"))) {
          resp
            .clone()
            .text()
            .then((txt) => inspectResponse(urlStr, txt))
            .catch(() => {});
        }
        return resp;
      });
    };
  }
})();
