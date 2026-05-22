// burpee.js
// 3D burpee analyzer: state machine that counts FULL vs HALF burpees and scores form.
//
// Rep definitions (per user spec):
//   FULL = squat -> plank -> PUSH-UP (chest to floor) -> stand -> JUMP up
//   HALF = squat -> plank -> stand -> JUMP up   (no push-up)
// The presence of a push-up (elbow flexion at the bottom) is what separates FULL from HALF.
// The jump is expected in BOTH; a missing jump is a form deduction, not a rep-type change.
//
// All angles are computed from MediaPipe *world* landmarks (meters, view-robust).
// Heights / on-screen positions use *image* landmarks scaled to video pixels.

// ---- BlazePose 33-point landmark indices ----
export const LM = {
  NOSE: 0,
  L_SHOULDER: 11, R_SHOULDER: 12,
  L_ELBOW: 13, R_ELBOW: 14,
  L_WRIST: 15, R_WRIST: 16,
  L_HIP: 23, R_HIP: 24,
  L_KNEE: 25, R_KNEE: 26,
  L_ANKLE: 27, R_ANKLE: 28,
};

// ---- small geometry helpers ----
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: ((a.z || 0) + (b.z || 0)) / 2 });
const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: (a.z || 0) - (b.z || 0) });
const len2 = (v) => Math.hypot(v.x, v.y);
const len3 = (v) => Math.hypot(v.x, v.y, v.z || 0);
const dot3 = (a, b) => a.x * b.x + a.y * b.y + (a.z || 0) * (b.z || 0);
const clamp01 = (x) => Math.max(0, Math.min(1, x));
const ema = (prev, val, a) => (prev == null ? val : prev * (1 - a) + val * a);

// angle (degrees) at vertex b for points a-b-c, in 3D
function angleAt(a, b, c) {
  const u = sub(a, b), v = sub(c, b);
  const d = dot3(u, v) / (len3(u) * len3(v) + 1e-9);
  return (Math.acos(Math.max(-1, Math.min(1, d))) * 180) / Math.PI;
}

// ---- tunable thresholds (see setStrictness) ----
const DEFAULTS = {
  standVerticality: 0.80,  // torso considered "standing/vertical" above this (1=vertical, 0=flat)
  groundVerticality: 0.55, // torso considered "on the ground/plank" below this
  reachedPlank: 0.50,      // must dip below this to count as a real rep
  pushupElbow: 115,        // min elbow angle below this during plank => push-up => FULL
  shallowElbow: 150,       // elbow angle above this => no push-up at all
  plankBadRatio: 0.14,     // hip deviation / body-length above this = poor plank line
  jumpGoodRatio: 0.14,     // hip rise / torso-length for a full-credit jump
  jumpWindowMs: 900,       // how long we watch for the jump peak after standing up
  minGroundMs: 250,        // plank must persist this long (rejects single-frame noise)
  minRepMs: 600,           // total rep must last at least this
  minVisibility: 0.40,     // average key-joint visibility required to analyze
};

const STRICTNESS = {
  easy:   { pushupElbow: 130, plankBadRatio: 0.20, jumpGoodRatio: 0.10 },
  normal: {},
  strict: { pushupElbow: 105, plankBadRatio: 0.10, jumpGoodRatio: 0.18 },
};

export class BurpeeAnalyzer {
  constructor() {
    this.onRep = null;     // callback(lastRep) fired when a rep is committed
    this.cfg = { ...DEFAULTS };
    this.reset();
  }

  setStrictness(level) {
    this.cfg = { ...DEFAULTS, ...(STRICTNESS[level] || {}) };
  }

  reset() {
    this.state = 'STANDING';
    this.full = 0;
    this.half = 0;
    this.jumps = 0;               // number of jumps detected
    this.lastJumpCm = 0;          // height of the most recent jump (cm)
    this.maxJumpCm = 0;           // best jump this session (cm)
    this.scores = [];
    this.lastRep = null;
    this.tracked = false;
    this.baselineHipY = null;      // standing hip height (px), used to measure jump
    this.baselineTorsoLen = null;  // standing torso length (px), jump normalizer
    this.baselineTorsoLenM = null; // standing torso length (m, from world landmarks) -> px↔cm scale
    this.live = { phase: 'STANDING', cue: 'Stand in frame to begin', vert: 1, elbow: 180, plankDev: 0 };
    this._sm = {};                // smoothed scalar signals
    this._rep = null;             // features accumulated for the current rep
    this._topStart = 0;
  }

  /**
   * Feed one frame.
   * @param lm   image landmarks [{x,y,z,visibility}] normalized 0..1, or null if no person
   * @param wlm  world landmarks [{x,y,z,visibility}] in meters
   * @param w,h  video pixel dimensions
   * @param t    timestamp in ms (performance.now())
   */
  update(lm, wlm, w, h, t) {
    if (!lm || !wlm) { this.tracked = false; this.live.cue = 'No person detected'; return this.snapshot(); }

    const P = (i) => ({ x: lm[i].x * w, y: lm[i].y * h });   // image -> pixels
    const W = (i) => wlm[i];                                  // world meters

    // visibility helper (undefined on some model/version combos -> treat as present)
    const vis = (i) => (lm[i].visibility == null ? 1 : lm[i].visibility);
    const avgVisOf = (arr) => arr.reduce((s, i) => s + vis(i), 0) / arr.length;

    // Only the torso core (shoulders + hips) is truly required. Legs and head
    // routinely leave the frame during a plank/push-up, so we degrade gracefully
    // from whatever joints remain instead of freezing the whole analyzer.
    const mv = this.cfg.minVisibility;
    const coreVis = avgVisOf([LM.L_SHOULDER, LM.R_SHOULDER, LM.L_HIP, LM.R_HIP]);
    const armsVis = avgVisOf([LM.L_ELBOW, LM.R_ELBOW, LM.L_WRIST, LM.R_WRIST]);
    const legsVis = avgVisOf([LM.L_KNEE, LM.R_KNEE, LM.L_ANKLE, LM.R_ANKLE]);
    const ankVis = avgVisOf([LM.L_ANKLE, LM.R_ANKLE]);
    const kneeVis = avgVisOf([LM.L_KNEE, LM.R_KNEE]);
    const armsOk = armsVis >= mv;
    this.tracked = coreVis >= mv;
    if (!this.tracked) {
      this.live = { phase: this.state, cue: 'Step into frame (torso must be visible)',
        vert: 1, elbow: 180, plankDev: 0, legsVis, armsVis };
      return this.snapshot();
    }

    // ---- core per-frame signals ----
    const shoulder = mid(P(LM.L_SHOULDER), P(LM.R_SHOULDER));
    const hip = mid(P(LM.L_HIP), P(LM.R_HIP));
    const torso = sub(shoulder, hip);
    const torsoLen = len2(torso) + 1e-6;

    // verticality: 1 = torso upright (standing), 0 = torso horizontal (plank)
    let verticality = Math.abs(torso.y) / torsoLen;
    verticality = this._sm.vert = ema(this._sm.vert, verticality, 0.5);
    const hipY = this._sm.hipY = ema(this._sm.hipY, hip.y, 0.5);

    // elbow flexion (push-up) — only trustworthy when the arms are in frame
    const elbow = armsOk ? Math.min(
      angleAt(W(LM.L_SHOULDER), W(LM.L_ELBOW), W(LM.L_WRIST)),
      angleAt(W(LM.R_SHOULDER), W(LM.R_ELBOW), W(LM.R_WRIST))
    ) : 180;

    // plank straightness: hip deviation from the shoulder->lower-anchor line.
    // Use the lowest body point that is actually visible (ankle, else knee).
    const wsh = mid(W(LM.L_SHOULDER), W(LM.R_SHOULDER));
    const whip = mid(W(LM.L_HIP), W(LM.R_HIP));
    const torsoLenM = len3(sub(wsh, whip)) + 1e-9; // true torso length in metres (scale ref)
    let lowerW = null, lowerPx = null;
    if (ankVis >= mv) { lowerW = mid(W(LM.L_ANKLE), W(LM.R_ANKLE)); lowerPx = mid(P(LM.L_ANKLE), P(LM.R_ANKLE)); }
    else if (kneeVis >= mv) { lowerW = mid(W(LM.L_KNEE), W(LM.R_KNEE)); lowerPx = mid(P(LM.L_KNEE), P(LM.R_KNEE)); }
    let plankDev = 0, plankValid = false, sagging = false;
    if (lowerW) {
      const line = sub(lowerW, wsh);
      const lineLen = len3(line) + 1e-9;
      const tt = dot3(sub(whip, wsh), line) / (lineLen * lineLen);
      const proj = { x: wsh.x + line.x * tt, y: wsh.y + line.y * tt, z: wsh.z + line.z * tt };
      plankDev = len3(sub(whip, proj)) / lineLen;
      plankValid = true;
      const dx = lowerPx.x - shoulder.x; // sag vs pike (image space)
      const lineYatHip = Math.abs(dx) < 1 ? shoulder.y
        : shoulder.y + (hip.x - shoulder.x) * (lowerPx.y - shoulder.y) / dx;
      sagging = hip.y > lineYatHip; // hips below the line = sagging toward floor
    }

    // jump: wrists above head (needs arms + head visible)
    const overhead = (armsOk && vis(LM.NOSE) >= mv)
      ? (P(LM.NOSE).y - Math.min(P(LM.L_WRIST).y, P(LM.R_WRIST).y)) / torsoLen : 0;

    // hands near floor (needs wrists + ankles visible)
    let handsDown = false;
    if (armsOk && ankVis >= mv) {
      const wristLow = Math.max(P(LM.L_WRIST).y, P(LM.R_WRIST).y);
      const ankleLow = Math.max(P(LM.L_ANKLE).y, P(LM.R_ANKLE).y);
      handsDown = ankleLow - wristLow < 0.40 * torsoLen;
    }

    const C = this.cfg;
    const isStand = verticality > C.standVerticality;
    const isGround = verticality < C.groundVerticality || handsDown;

    // ---- state machine ----
    switch (this.state) {
      case 'STANDING': {
        // keep a stable standing reference for jump measurement
        this.baselineHipY = ema(this.baselineHipY, hipY, 0.05);
        this.baselineTorsoLen = ema(this.baselineTorsoLen, torsoLen, 0.05);
        this.baselineTorsoLenM = ema(this.baselineTorsoLenM, torsoLenM, 0.05);
        if (isGround) {
          this.state = 'GROUND';
          this._rep = {
            tStart: t, minElbow: 180, minVert: verticality,
            maxPlankDev: 0, plankSamples: 0, armSamples: 0,
            sagSamples: 0, sagCount: 0, handsDown: false,
          };
        }
        break;
      }
      case 'GROUND': {
        const r = this._rep;
        r.minVert = Math.min(r.minVert, verticality);
        if (handsDown) r.handsDown = true;
        if (armsOk) { r.minElbow = Math.min(r.minElbow, elbow); r.armSamples++; }
        if (verticality < 0.5 && plankValid) { // judge plank only when horizontal AND legs visible
          r.maxPlankDev = Math.max(r.maxPlankDev, plankDev);
          r.plankSamples++; r.sagSamples++; if (sagging) r.sagCount++;
        }
        if (isStand && t - r.tStart > C.minGroundMs) {
          this.state = 'TOP';
          this._topStart = t;
          r.minHipYTop = hipY;     // smallest y = peak of jump
          r.maxOverhead = overhead;
        }
        break;
      }
      case 'TOP': {
        const r = this._rep;
        r.minHipYTop = Math.min(r.minHipYTop, hipY);
        r.maxOverhead = Math.max(r.maxOverhead, overhead);
        if (t - this._topStart > C.jumpWindowMs) {
          this._finalize(t);
          this.state = 'STANDING';
        }
        break;
      }
    }

    this._setLive(verticality, elbow, plankDev, plankValid, sagging, handsDown, overhead, legsVis, armsVis);
    return this.snapshot();
  }

  _finalize(t) {
    const r = this._rep;
    const C = this.cfg;
    this._rep = null;
    const dur = t - r.tStart;

    // reject noise: must have actually reached the ground and lasted long enough
    if (dur < C.minRepMs) return;
    if (!(r.minVert < C.reachedPlank || r.handsDown)) return;

    // FULL needs the arms to have been visible AND flexed enough
    const armsSeen = r.armSamples > 0;
    const isFull = armsSeen && r.minElbow < C.pushupElbow;
    const type = isFull ? 'FULL' : 'HALF';

    // ---- component scores (0..1) + whether each is actually measurable ----
    const plankMeasured = r.plankSamples > 0;
    const plank = clamp01(1 - r.maxPlankDev / C.plankBadRatio);
    let depth = clamp01(1 - r.minVert / C.groundVerticality);
    if (!r.handsDown) depth = Math.min(depth, 0.6);
    const pushup = clamp01((C.shallowElbow - r.minElbow) / (C.shallowElbow - 90));
    const jumpMeasured = this.baselineHipY != null;
    const jumpRisePx = jumpMeasured ? Math.max(0, this.baselineHipY - r.minHipYTop) : 0;
    const jumpRise = jumpRisePx / (this.baselineTorsoLen || 1);
    const jump = clamp01(Math.max(jumpRise / C.jumpGoodRatio, r.maxOverhead / 0.30));
    // convert the pixel rise to cm using torso length (px) <-> torso length (m)
    let jumpCm = (this.baselineTorsoLen && this.baselineTorsoLenM)
      ? (jumpRisePx * this.baselineTorsoLenM / this.baselineTorsoLen) * 100 : 0;
    jumpCm = Math.round(Math.max(0, jumpCm));
    const didJump = jumpMeasured && jumpCm >= 3; // ignore tiny noise
    const tempo = dur < 800 ? clamp01(dur / 800) : dur > 6000 ? 0.6 : 1;

    // weights; components we couldn't see are dropped and the rest renormalised
    const w = isFull
      ? { plank: 0.25, depth: 0.15, pushup: 0.25, jump: 0.25, tempo: 0.10 }
      : { plank: 0.30, depth: 0.25, jump: 0.35, tempo: 0.10 };
    const comps = [
      [w.plank, plank, plankMeasured],
      [w.depth, depth, true],
      [w.pushup || 0, pushup, isFull && armsSeen],
      [w.jump, jump, jumpMeasured],
      [w.tempo, tempo, true],
    ].filter((c) => c[2] && c[0] > 0);
    const sumW = comps.reduce((s, c) => s + c[0], 0) || 1;
    const score = Math.round(100 * comps.reduce((s, c) => s + c[0] * c[1], 0) / sumW);

    // ---- coaching cues (only for things we could actually measure) ----
    const cues = [];
    if (plankMeasured) cues.push(plank < 0.6
      ? { ok: false, text: r.sagCount > r.sagSamples / 2 ? 'Hips sagging in plank' : 'Keep body straight in plank' }
      : { ok: true, text: 'Solid plank line' });
    else cues.push({ ok: false, text: 'Legs out of frame — plank not scored' });
    if (depth < 0.6) cues.push({ ok: false, text: 'Get all the way down to plank' });
    if (isFull) cues.push(pushup < 0.6 ? { ok: false, text: 'Push-up too shallow' } : { ok: true, text: 'Full push-up depth' });
    else if (!armsSeen) cues.push({ ok: false, text: 'Arms out of frame — push-up not detected' });
    if (jumpMeasured) cues.push(jump < 0.5
      ? { ok: false, text: 'No jump — explode up at the top' }
      : { ok: true, text: `Good jump · ~${jumpCm} cm` });
    if (dur < 800) cues.push({ ok: false, text: 'Too fast — control the rep' });
    if (score >= 85) cues.push({ ok: true, text: 'Great rep! 💪' });

    if (isFull) this.full++; else this.half++;
    if (didJump) {
      this.jumps++;
      this.lastJumpCm = jumpCm;
      this.maxJumpCm = Math.max(this.maxJumpCm, jumpCm);
    }
    this.scores.push(score);
    this.lastRep = { type, score, cues, dur: Math.round(dur), jumpCm: didJump ? jumpCm : 0,
      parts: { plank, depth, pushup, jump, tempo }, partial: !plankMeasured || !armsSeen };
    if (this.onRep) this.onRep(this.lastRep);
  }

  _setLive(vert, elbow, plankDev, plankValid, sagging, handsDown, overhead, legsVis, armsVis) {
    const mv = this.cfg.minVisibility;
    let cue;
    if (this.state === 'STANDING') cue = 'Ready — drop down to start a rep';
    else if (this.state === 'GROUND') {
      if (vert > 0.5 && !handsDown) cue = 'Lower into plank';
      else if (plankValid && plankDev > this.cfg.plankBadRatio) cue = sagging ? 'Lift your hips!' : 'Drop hips — stay straight';
      else if (armsVis >= mv && elbow < this.cfg.shallowElbow) cue = 'Push-up — chest to floor';
      else cue = 'Plank set — now stand & jump';
    } else { // TOP
      cue = overhead > 0.1 ? 'Jump! reaching up' : 'Jump & reach overhead';
    }
    if (legsVis < 0.3) cue += ' · legs out of frame';
    this.live = {
      phase: this.state, cue,
      vert: +vert.toFixed(2), elbow: Math.round(elbow), plankDev: +plankDev.toFixed(3),
      legsVis: +legsVis.toFixed(2), armsVis: +armsVis.toFixed(2),
    };
  }

  snapshot() {
    const total = this.full + this.half;
    const avg = this.scores.length
      ? Math.round(this.scores.reduce((a, b) => a + b, 0) / this.scores.length) : 0;
    return {
      state: this.state, tracked: this.tracked,
      full: this.full, half: this.half, total, avg,
      jumps: this.jumps, lastJumpCm: this.lastJumpCm, maxJumpCm: this.maxJumpCm,
      lastRep: this.lastRep, live: this.live,
    };
  }
}
