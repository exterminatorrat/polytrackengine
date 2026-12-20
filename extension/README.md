# PolyTrack 1:1 Replay Grabber (Chrome / Arc / Brave Extension)

Passively captures the exact 1:1 `.replay` input strings that PolyTrack already loads into your browser when you watch or race leaderboard ghosts.

## Install (30 seconds)

1. Open `chrome://extensions` (or `arc://extensions` / `brave://extensions`).
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select this `extension/` folder.

## Usage

1. Open PolyTrack (`https://www.kodub.com/apps/polytrack` or your local build).
2. Open any track's leaderboard and click **Watch** or **Race** on any ghost(s).
3. A small `.replay Grabber` overlay appears in the bottom-right corner (and you can also click the extension icon in your toolbar).
4. Click **Save / Download** to save the exact 1:1 `<name>_<time>s.replay` file — compatible directly with `polytrackengine`'s `ReplayRecorder.deserialize()` and `sim/engine.mjs`.
