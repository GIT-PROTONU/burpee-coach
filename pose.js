// pose.js — webcam + MediaPipe 3D pose + render loop + HUD glue.
// Everything runs client-side in the browser. No server, no upload.

import {
  PoseLandmarker,
  FilesetResolver,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18";

import { BurpeeAnalyzer } from "./burpee.js";

const VISION_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const MODELS = {
  lite: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
  full: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
};
const SAMPLE_VIDEO = "WIN_20260522_01_42_30_Pro.mp4"; // auto-loaded on startup

// ---- DOM ----
const $ = (id) => document.getElementById(id);
const video = $("cam");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const els = {
  full: $("full"), half: $("half"), total: $("total"), avg: $("avg"),
  jumps: $("jumps"), jumpCm: $("jumpCm"), jumpMax: $("jumpMax"),
  lastType: $("lastType"), lastScore: $("lastScore"), cues: $("cues"),
  banner: $("banner"), status: $("status"), fps: $("fps"),
  startBtn: $("startBtn"), resetBtn: $("resetBtn"),
  srcSel: $("srcSel"), fileInput: $("fileInput"),
  camSel: $("camSel"), modelSel: $("modelSel"), strictSel: $("strictSel"),
  debugChk: $("debugChk"), soundChk: $("soundChk"), debug: $("debug"),
  stage: $("stage"),
};

const analyzer = new BurpeeAnalyzer();
const drawer = new DrawingUtils(ctx); // skeleton renderer
let poseLandmarker = null;
let vision = null;
let cameraReady = false; // camera + model live -> keep drawing the pose
let running = false;     // counting / scoring on (independent of drawing)
let lastVideoTime = -1;
let lastFpsT = performance.now();
let frames = 0;
let lastRepRef = null;
let delegateInUse = "GPU";
let posesSeen = 0;          // how many frames returned a pose since (re)start
let detectStart = 0;        // when we started looking for poses
let cpuFallbackTried = false;
let sourceKind = "sample";  // "sample" | "file" | "webcam"

// surface any uncaught error to the status line so failures are never silent
window.addEventListener("error", (e) => setStatus("JS error: " + (e.message || e.error)));
window.addEventListener("unhandledrejection", (e) =>
  setStatus("Load error: " + (e.reason?.message || e.reason)));

// ---------------------------------------------------------------- model setup
async function createLandmarker(delegate, model) {
  return PoseLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: MODELS[model] || MODELS.lite, delegate },
    runningMode: "VIDEO",
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
}

async function loadModel(model, forceDelegate) {
  setStatus("Loading pose model…");
  if (poseLandmarker) { poseLandmarker.close(); poseLandmarker = null; }
  if (!vision) vision = await FilesetResolver.forVisionTasks(VISION_WASM);
  const order = forceDelegate ? [forceDelegate] : ["GPU", "CPU"];
  let lastErr;
  for (const d of order) {
    try {
      poseLandmarker = await createLandmarker(d, model);
      delegateInUse = d;
      console.log("Pose model loaded with delegate:", d);
      setStatus("Model ready (" + d + ")");
      return;
    } catch (e) {
      lastErr = e;
      console.warn(d + " delegate failed to create:", e);
    }
  }
  throw lastErr || new Error("Could not create pose landmarker");
}

// GPU can load yet silently return no poses on some devices -> retry on CPU once
async function fallbackToCpu(model) {
  cpuFallbackTried = true;
  setStatus("No pose detected on GPU — retrying on CPU…");
  await loadModel(model, "CPU");
  detectStart = performance.now();
  posesSeen = 0;
}

// ---------------------------------------------------------------- camera
async function listCameras() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    els.camSel.innerHTML = "";
    cams.forEach((c, i) => {
      const o = document.createElement("option");
      o.value = c.deviceId;
      o.textContent = c.label || `Camera ${i + 1}`;
      els.camSel.appendChild(o);
    });
  } catch (e) { /* labels need permission first */ }
}

function stopStream() {
  if (video.srcObject) { video.srcObject.getTracks().forEach((t) => t.stop()); video.srcObject = null; }
}

function setMirror(on) { els.stage.classList.toggle("mirror", on); }

// ---- input sources ----
async function useWebcam(deviceId) {
  sourceKind = "webcam";
  video.removeAttribute("src");
  video.loop = false;
  const constraints = {
    audio: false,
    video: deviceId
      ? { deviceId: { exact: deviceId } }
      : { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
  };
  const stream = await navigator.mediaDevices.getUserMedia(constraints);
  video.srcObject = stream;
  await video.play();
  await listCameras();   // labels become available once permission is granted
  setMirror(true);       // selfie view: mirror so left/right feel natural
}

async function usePlayback(src, kind) {
  sourceKind = kind;
  stopStream();
  video.loop = true;     // sample/file loops; rep count resets each loop
  video.muted = true;
  video.src = src;
  setMirror(false);      // a recording is already correctly oriented
  await video.play();
}

const useSample = () => usePlayback(SAMPLE_VIDEO, "sample");
const useUpload = (file) => usePlayback(URL.createObjectURL(file), "file");

// keep the overlay canvas pixel-for-pixel matched to the camera frame
function syncCanvasSize() {
  if (video.videoWidth && (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight)) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }
}

// ---------------------------------------------------------------- render loop
function loop() {
  // Draw the pose on EVERY new camera frame while the camera is live — even when
  // counting is paused — so the skeleton is always overlaid on the person.
  if (cameraReady && poseLandmarker && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    // looped playback restarted -> count each pass through the clip fresh
    if (sourceKind !== "webcam" && video.currentTime + 0.4 < lastVideoTime) {
      analyzer.reset();
      lastRepRef = null;
    }
    lastVideoTime = video.currentTime;
    const now = performance.now();
    try {
      syncCanvasSize();
      const res = poseLandmarker.detectForVideo(video, now);

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const hasPose = res.landmarks && res.landmarks.length > 0;
      if (hasPose) {
        if (posesSeen === 0) console.log("First pose detected:", res.landmarks[0].length, "landmarks");
        posesSeen++;
        drawSkeleton(res.landmarks[0]); // always drawn, on top of the person
      } else if (delegateInUse === "GPU" && !cpuFallbackTried && now - detectStart > 2500) {
        // GPU loaded but no detections -> try CPU once (fire and forget)
        fallbackToCpu(els.modelSel.value);
      }

      if (running) {
        analyzer.update(
          hasPose ? res.landmarks[0] : null,
          hasPose ? res.worldLandmarks[0] : null,
          video.videoWidth, video.videoHeight, now
        );
      }
      updateHUD(analyzer.snapshot());

      // fps
      frames++;
      if (now - lastFpsT > 500) {
        els.fps.textContent = Math.round((frames * 1000) / (now - lastFpsT));
        frames = 0; lastFpsT = now;
      }
    } catch (err) {
      console.error("detect/draw error:", err);
      setStatus("Detect error: " + err.message);
    }
  }
  requestAnimationFrame(loop);
}

function drawSkeleton(lm) {
  // dark halo first for contrast on any background, then bright skeleton + joints
  drawer.drawConnectors(lm, PoseLandmarker.POSE_CONNECTIONS, { color: "rgba(0,0,0,0.55)", lineWidth: 8 });
  drawer.drawConnectors(lm, PoseLandmarker.POSE_CONNECTIONS, { color: "#19f0ff", lineWidth: 4 });
  drawer.drawLandmarks(lm, { color: "#ffffff", fillColor: "#ff3b6b", radius: 4, lineWidth: 1 });
}

// ---------------------------------------------------------------- HUD
function updateHUD(s) {
  els.full.textContent = s.full;
  els.half.textContent = s.half;
  els.total.textContent = s.total;
  els.avg.textContent = s.avg || "–";
  els.jumps.textContent = s.jumps;
  els.jumpCm.textContent = s.lastJumpCm ? s.lastJumpCm + " cm" : "–";
  els.jumpMax.textContent = s.maxJumpCm ? s.maxJumpCm + " cm" : "–";

  // live banner
  if (!running) {
    els.banner.textContent = "⏸ Paused — pose still tracking";
    els.banner.classList.remove("warn");
  } else {
    els.banner.textContent = s.tracked ? s.live.cue : "⚠ " + s.live.cue;
    els.banner.classList.toggle("warn", !s.tracked);
  }

  // last rep card (flash + sound when a new rep lands)
  if (s.lastRep && s.lastRep !== lastRepRef) {
    lastRepRef = s.lastRep;
    showRep(s.lastRep);
    if (els.soundChk.checked) beep(s.lastRep.score);
  }

  // debug
  if (els.debugChk.checked) {
    els.debug.hidden = false;
    els.debug.textContent =
      `state=${s.state}  vert=${s.live.vert}  elbow=${s.live.elbow}°  plankDev=${s.live.plankDev}  ` +
      `legsVis=${s.live.legsVis}  armsVis=${s.live.armsVis}  tracked=${s.tracked}`;
  } else {
    els.debug.hidden = true;
  }
}

function showRep(rep) {
  els.lastType.textContent = rep.type;
  els.lastType.className = "badge " + (rep.type === "FULL" ? "full" : "half");
  els.lastScore.textContent = rep.score;
  els.lastScore.className = "score " + (rep.score >= 80 ? "good" : rep.score >= 60 ? "ok" : "bad");
  els.cues.innerHTML = "";
  rep.cues.forEach((c) => {
    const li = document.createElement("li");
    li.textContent = (c.ok ? "✓ " : "✗ ") + c.text;
    li.className = c.ok ? "ok" : "no";
    els.cues.appendChild(li);
  });
  const card = $("lastCard");
  card.classList.remove("flash"); void card.offsetWidth; card.classList.add("flash");
}

// short WebAudio "ding" pitched by score
let audioCtx;
function beep(score) {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const o = audioCtx.createOscillator();
    const g = audioCtx.createGain();
    o.frequency.value = 440 + score * 4;
    o.connect(g); g.connect(audioCtx.destination);
    g.gain.setValueAtTime(0.001, audioCtx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.2, audioCtx.currentTime + 0.01);
    g.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.18);
    o.start(); o.stop(audioCtx.currentTime + 0.2);
  } catch (e) {}
}

function setStatus(t) { els.status.textContent = t; }

// ---------------------------------------------------------------- controls
// Start (or switch) the input source, then count + score from it.
async function startSource(kind, arg) {
  try {
    els.startBtn.disabled = true;
    setStatus(kind === "webcam" ? "Requesting camera…" : "Loading video…");
    if (!poseLandmarker) await loadModel(els.modelSel.value);
    if (kind === "webcam") await useWebcam(arg);
    else if (kind === "file") await useUpload(arg);
    else await useSample();

    cameraReady = true; // pose now draws every frame
    running = true;
    detectStart = performance.now();
    posesSeen = 0;
    cpuFallbackTried = false;
    analyzer.reset();
    lastRepRef = null;
    els.startBtn.textContent = "⏸ Pause";
    els.startBtn.disabled = false;
    setStatus(`Counting (${delegateInUse}) · ${kind}`);
  } catch (e) {
    console.error(e);
    setStatus("Error: " + e.message);
    els.startBtn.disabled = false;
  }
}

function togglePause() {
  if (!cameraReady) return startSource(els.srcSel.value);
  running = !running; // only counting pauses; the pose keeps drawing
  if (sourceKind !== "webcam") running ? video.play() : video.pause();
  els.startBtn.textContent = running ? "⏸ Pause" : "▶ Resume";
  setStatus(running ? "Counting" : "Paused (pose live)");
}

// ---- wire up UI ----
els.startBtn.addEventListener("click", () => (cameraReady ? togglePause() : startSource(els.srcSel.value)));
els.resetBtn.addEventListener("click", () => { analyzer.reset(); lastRepRef = null; updateHUD(analyzer.snapshot()); });
els.strictSel.addEventListener("change", () => analyzer.setStrictness(els.strictSel.value));
els.srcSel.addEventListener("change", () => startSource(els.srcSel.value, els.camSel.value || undefined));
els.fileInput.addEventListener("change", (e) => {
  if (e.target.files[0]) startSource("file", e.target.files[0]);
});
els.camSel.addEventListener("change", () => sourceKind === "webcam" && startSource("webcam", els.camSel.value));
els.modelSel.addEventListener("change", async () => { await loadModel(els.modelSel.value); });
document.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); cameraReady ? togglePause() : startSource(els.srcSel.value); }
  if (e.key.toLowerCase() === "r") { analyzer.reset(); lastRepRef = null; updateHUD(analyzer.snapshot()); }
});

analyzer.setStrictness("normal");
loop();
// auto-load the sample clip so the app demos itself with no clicks
startSource("sample");
