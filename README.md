# 🏋️ Burpee Coach — real-time 3D pose tracking

A browser app that uses your webcam to track a human in **3D**, count **burpees**, tell
**FULL** apart from **HALF**, and score your **form** live. It runs **entirely on your
device** — no video ever leaves the machine, no backend server, works on modest laptops,
Chromebooks and phones.

- **3D pose:** Google MediaPipe *Pose Landmarker* (33 landmarks, world coordinates in metres), GPU-accelerated via WebGL/WebAssembly.
- **FULL vs HALF:** `FULL = squat → plank → push-up → stand → jump`, `HALF = same but no push-up`. A push-up (elbow flexion at the bottom) is the divider.
- **Form score (0–100) + live cues:** plank straightness, depth, push-up depth, jump, tempo.

## Run it

The webcam API needs a *secure context*, so open the app over `http://localhost`
(not by double-clicking the file). Pick any one:

**Python** (already on most machines):
```powershell
python serve.py        # no-cache dev server on http://localhost:8000
```
then open <http://localhost:8000> in **Chrome or Edge**.

**Node:**
```powershell
npx serve .
```

**VS Code:** install the *Live Server* extension → right-click `index.html` → *Open with Live Server*.

Then: **Start** → allow the camera → stand back so your whole body is in frame and start doing burpees.

> **Sample video:** the app auto-loads a local clip named in `SAMPLE_VIDEO` (in `pose.js`). Sample `.mp4` files are **not committed** (see `.gitignore`), so on a fresh clone choose **Webcam** or **Upload** in the Source selector, or drop your own clip in and point `SAMPLE_VIDEO` at it.

> First load downloads the model (~5–10 MB) from the MediaPipe CDN. After that the browser caches it. See *Fully offline* below to remove the CDN entirely.

## How to stand

- **Side-on** to the camera gives the best burpee read (plank line, push-up, jump are all visible).
- Whole body in frame, ~2–3 m away, decent lighting.
- One person at a time.

## Controls

| Control | What it does |
|---|---|
| **Start / Pause** | Start camera + tracking (Space also works) |
| **Reset** | Zero the counters (R also works) |
| **Camera** | Switch between connected webcams |
| **Model** | `Lite` = fastest / low-power (default), `Full` = more accurate |
| **Strictness** | Easy / Normal / Strict — how demanding the push-up, plank and jump thresholds are |
| **Debug overlay** | Shows live signals (state, torso verticality, elbow angle, plank deviation) — use this to tune |

## Files

| File | Role |
|---|---|
| `index.html` | UI / scoreboard layout |
| `style.css` | styling |
| `pose.js` | webcam, MediaPipe setup, render loop, HUD glue |
| `burpee.js` | the brain: state machine that counts reps and scores form |

## Tuning

All thresholds live at the top of `burpee.js` in `DEFAULTS` (and per-level overrides in
`STRICTNESS`). Turn on the **Debug overlay** to watch the live values, then adjust. The
most useful knobs:

- `pushupElbow` — min elbow angle that counts as a push-up (decides FULL vs HALF).
- `plankBadRatio` — how much hip sag/pike is tolerated before the plank score drops.
- `jumpGoodRatio` — how high the hips must rise for a full-credit jump.
- `standVerticality` / `groundVerticality` — the torso angles that define "standing" vs "on the floor".

## Fully offline (no CDN)

1. Download the `wasm` folder from `@mediapipe/tasks-vision` and the `.task` model files.
2. In `pose.js`, point `VISION_WASM` and `MODELS` at your local copies.
3. Serve the folder locally as above — now it needs no internet at all.

## Limitations

- Pose estimate degrades if the body is heavily occluded or the camera angle is extreme; the app pauses scoring when joint confidence is too low ("Step fully into frame").
- Detecting feet-off-the-ground precisely is hard, so the jump is judged from hip rise + overhead reach rather than true airtime.
- It's a coaching aid, not a certified judge — calibrate strictness to your standard.
