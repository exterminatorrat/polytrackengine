# Replay theatre

Static gallery of every replay in `../replays/`, played back with the game's own physics.

## Layout

The workbench mirrors the Paper design "Polytrack Engine": a paper-white rail (tracks, replays,
solver, splits) against an asphalt canvas with a top-down track map, chase camera and ghost, a
live speed readout, and a per-channel input timeline underneath.

## Replay encodings

`scripts/build_site.mjs` reads PolyTrack's delta-framed toggles and, when a file fails to reach a
single checkpoint, retries it as the older absolute-frame encoding (`ReplayRecorder.deserializeLegacy`).
The run is labelled with whichever encoding worked.

## Publishing

The build needs the vendored PolyTrack assets and, on a cold cache, headless Chrome to extract
`init_payload.bin`, so it runs locally and the output is committed:

```sh
node scripts/build_site.mjs   # requires vendor/ (run scripts/fetch_polytrack.mjs if missing)
git add site/data && git commit -m "site: rebuild replay data"
```

Vercel then deploys `site/` as-is on every push to `main` — no build step, no serverless wasm.

## Adding a run

1. Drop the replay in `replays/` (`<track>_<kind>_<time>s.replay`).
2. Optionally annotate it in `replays/manifest.json` (`file`, `track`, `timeMs`, `kind`, `campaign`, `notes`).
3. Rebuild the data and commit.

## Local preview

```sh
node scripts/build_site.mjs && npx --yes serve site -l 4180
```
