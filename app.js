import {
  FilesetResolver,
  ImageSegmenter,
} from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm';

const particleCanvas = document.getElementById('particleCanvas');
const ctx = particleCanvas.getContext('2d');
const video = document.getElementById('camera');
const silhouetteCanvas = document.getElementById('silhouetteCanvas');
const silhouetteCtx = silhouetteCanvas.getContext('2d');
const motionCanvas = document.getElementById('motionCanvas');
const motionCtx = motionCanvas.getContext('2d', { willReadFrequently: true });
const overlay = document.getElementById('overlay');
const hud = document.getElementById('hud');
const motionBar = document.getElementById('motionBar');
const modeTag = document.getElementById('modeTag');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const envWarning = document.getElementById('envWarning');
const statusMsg = document.getElementById('statusMsg');

const PREVIEW_W = 160;
const PREVIEW_H = 120;
const SAMPLE = 2;
const MAX_PARTICLES = 5000;
const EDGE_TARGET = 100;
const PROC_MAX_W = 640;
const CONFIDENCE_THRESHOLD = 0.48;
const FLOAT_TEMPORAL_BLEND = 0.4;
const SIGMOID_K = 14;

const COLORS = [
  [255, 77, 141],
  [155, 77, 255],
  [77, 159, 255],
  [255, 200, 77],
  [77, 255, 200],
  [255, 120, 200],
  [255, 255, 255],
];

let particles = [];
let imageSegmenter = null;
let segmentationMode = 'loading';
let prevMask = null;
let smoothConfidence = null;
let lastConfidence = null;
let lastConfW = 0;
let lastConfH = 0;
let backgroundFrame = null;
let bgLearnFrames = 0;
let procW = 0;
let procH = 0;
let motionLevel = 0;
let moveVx = 0;
let moveVy = 0;
let running = false;
let stream = null;
let lastVideoTime = -1;
let prevCentroid = null;
let videoRect = { dx: 0, dy: 0, dw: 0, dh: 0 };

const personPixels = [];
const edgePixels = [];
const motionPixels = [];

function resize() {
  particleCanvas.width = window.innerWidth;
  particleCanvas.height = window.innerHeight;
  updateVideoRect();
}

function updateVideoRect() {
  const vw = video.videoWidth || 640;
  const vh = video.videoHeight || 480;
  const cw = particleCanvas.width;
  const ch = particleCanvas.height;
  const videoAspect = vw / vh;
  const canvasAspect = cw / ch;

  if (videoAspect > canvasAspect) {
    videoRect.dw = cw;
    videoRect.dh = cw / videoAspect;
    videoRect.dx = 0;
    videoRect.dy = (ch - videoRect.dh) / 2;
  } else {
    videoRect.dh = ch;
    videoRect.dw = ch * videoAspect;
    videoRect.dx = (cw - videoRect.dw) / 2;
    videoRect.dy = 0;
  }
}

window.addEventListener('resize', resize);
resize();

function maskPixelToScreen(mx, my, maskW, maskH) {
  const nx = mx / maskW;
  const ny = my / maskH;
  return {
    x: videoRect.dx + (1 - nx) * videoRect.dw,
    y: videoRect.dy + ny * videoRect.dh,
  };
}

class Particle {
  constructor(x, y, intensity, opts = {}) {
    const {
      dirX = (Math.random() - 0.5) * 2,
      dirY = (Math.random() - 0.5) * 2,
      kind = 'burst',
      color = COLORS[Math.floor(Math.random() * COLORS.length)],
    } = opts;

    const len = Math.hypot(dirX, dirY) || 1;
    const nx = dirX / len;
    const ny = dirY / len;
    const spread = kind === 'edge' ? 0.25 : 1;
    const jitter = (Math.random() - 0.5) * Math.PI * spread;
    const cos = Math.cos(jitter);
    const sin = Math.sin(jitter);
    const bx = nx * cos - ny * sin;
    const by = nx * sin + ny * cos;
    const speed =
      kind === 'edge'
        ? (1 + Math.random() * 2.5) * (0.25 + intensity * 0.5)
        : (kind === 'trail' ? 1.5 : 3 + Math.random() * 10) * (0.4 + intensity * 2.2);

    this.x = x;
    this.y = y;
    this.vx = bx * speed + moveVx * 0.15;
    this.vy = by * speed + moveVy * 0.15;
    this.life = kind === 'edge' ? 0.45 + Math.random() * 0.35 : 1;
    this.decay = kind === 'edge' ? 0.018 + Math.random() * 0.012 : 0.006 + Math.random() * 0.01;
    this.size =
      kind === 'edge'
        ? 0.6 + Math.random() * 1.4
        : (kind === 'spark' ? 0.8 : 1.2 + Math.random() * 2.5) * (0.4 + intensity * 0.8);
    this.color = color;
    this.gravity = kind === 'edge' ? 0.01 : kind === 'trail' ? 0.02 : 0.05 + intensity * 0.05;
    this.friction = kind === 'edge' ? 0.96 : 0.975;
  }

  update() {
    this.vx *= this.friction;
    this.vy *= this.friction;
    this.vy += this.gravity;
    this.x += this.vx;
    this.y += this.vy;
    this.life -= this.decay;
    this.size *= 0.992;
  }

  draw(c) {
    if (this.life <= 0) return;
    const [r, g, b] = this.color;
    const alpha = Math.min(1, this.life);
    c.beginPath();
    c.arc(this.x, this.y, this.size, 0, Math.PI * 2);
    c.fillStyle = `rgba(${r},${g},${b},${alpha * 0.85})`;
    c.fill();
    if (this.size > 1.2) {
      c.beginPath();
      c.arc(this.x, this.y, this.size * 1.3, 0, Math.PI * 2);
      c.fillStyle = `rgba(${r},${g},${b},${alpha * 0.08})`;
      c.fill();
    }
  }
}

function spawnParticle(x, y, intensity, opts) {
  if (particles.length >= MAX_PARTICLES) return;
  particles.push(new Particle(x, y, intensity, opts));
}

function clearLists() {
  personPixels.length = 0;
  edgePixels.length = 0;
  motionPixels.length = 0;
}

function isPerson(mask, i) {
  return mask[i] >= 128;
}

function sigmoid(v) {
  return 1 / (1 + Math.exp(-SIGMOID_K * (v - CONFIDENCE_THRESHOLD)));
}

function gaussianBlurFloat(src, w, h) {
  const tmp = new Float32Array(src.length);
  const out = new Float32Array(src.length);
  const k = [0.054, 0.242, 0.383, 0.242, 0.054];

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let sum = 0;
      for (let o = -2; o <= 2; o++) {
        sum += src[y * w + Math.min(w - 1, Math.max(0, x + o))] * k[o + 2];
      }
      tmp[y * w + x] = sum;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let sum = 0;
      for (let o = -2; o <= 2; o++) {
        sum += tmp[Math.min(h - 1, Math.max(0, y + o)) * w + x] * k[o + 2];
      }
      out[y * w + x] = sum;
    }
  }
  return out;
}

function downscaleFloats(src, sw, sh, dw, dh) {
  const out = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.round((x / dw) * sw));
      const sy = Math.min(sh - 1, Math.round((y / dh) * sh));
      out[y * dw + x] = src[sy * sw + sx];
    }
  }
  return out;
}

function upscaleBinary(src, sw, sh, dw, dh) {
  const out = new Uint8Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.round((x / dw) * sw));
      const sy = Math.min(sh - 1, Math.round((y / dh) * sh));
      out[y * dw + x] = src[sy * sw + sx];
    }
  }
  return out;
}

function upscaleFloats(src, sw, sh, dw, dh) {
  const out = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.round((x / dw) * sw));
      const sy = Math.min(sh - 1, Math.round((y / dh) * sh));
      out[y * dw + x] = src[sy * sw + sx];
    }
  }
  return out;
}

function getVideoRgb(w, h) {
  motionCanvas.width = w;
  motionCanvas.height = h;
  motionCtx.drawImage(video, 0, 0, w, h);
  const frame = motionCtx.getImageData(0, 0, w, h);
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < frame.data.length; i += 4, j += 3) {
    rgb[j] = frame.data[i];
    rgb[j + 1] = frame.data[i + 1];
    rgb[j + 2] = frame.data[i + 2];
  }
  return rgb;
}

function edgeAwareSmooth(conf, rgb, w, h) {
  const out = new Float32Array(conf);
  for (let y = 2; y < h - 2; y++) {
    for (let x = 2; x < w - 2; x++) {
      const i = y * w + x;
      const ji = i * 3;
      let sum = 0;
      let wsum = 0;
      const cr = rgb[ji];
      const cg = rgb[ji + 1];
      const cb = rgb[ji + 2];
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const ni = (y + dy) * w + (x + dx);
          const nji = ni * 3;
          const colorDiff =
            Math.abs(cr - rgb[nji]) +
            Math.abs(cg - rgb[nji + 1]) +
            Math.abs(cb - rgb[nji + 2]);
          const weight = Math.exp(-(dx * dx + dy * dy) / 4) * Math.exp(-colorDiff / 40);
          sum += conf[ni] * weight;
          wsum += weight;
        }
      }
      out[i] = wsum > 0 ? sum / wsum : conf[i];
    }
  }
  return out;
}

function keepLargestComponent(binary, w, h) {
  const visited = new Uint8Array(binary.length);
  const out = new Uint8Array(binary.length);
  let bestArea = 0;
  let bestPixels = null;

  for (let start = 0; start < binary.length; start++) {
    if (binary[start] < 128 || visited[start]) continue;
    const queue = [start];
    const component = [];
    visited[start] = 1;
    const tryPush = (ni) => {
      if (visited[ni] || binary[ni] < 128) return;
      visited[ni] = 1;
      queue.push(ni);
    };
    while (queue.length) {
      const idx = queue.pop();
      component.push(idx);
      const x = idx % w;
      const y = (idx / w) | 0;
      if (x > 0) tryPush(idx - 1);
      if (x < w - 1) tryPush(idx + 1);
      if (y > 0) tryPush(idx - w);
      if (y < h - 1) tryPush(idx + w);
    }
    if (component.length > bestArea) {
      bestArea = component.length;
      bestPixels = component;
    }
  }
  if (bestPixels) {
    for (const idx of bestPixels) out[idx] = 255;
  }
  return out;
}

function morphCleanup(binary, w, h) {
  const out = new Uint8Array(binary);
  const copy = new Uint8Array(binary);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (copy[i] > 0) continue;
      let n = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (copy[(y + dy) * w + (x + dx)] > 0) n++;
        }
      }
      if (n >= 7) out[i] = 255;
    }
  }
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (out[i] === 0) continue;
      let n = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (out[(y + dy) * w + (x + dx)] > 0) n++;
        }
      }
      if (n <= 3) out[i] = 0;
    }
  }
  return out;
}

function processConfidenceMask(floats, srcW, srcH) {
  const targetW = video.videoWidth || srcW;
  const targetH = video.videoHeight || srcH;
  let pw = srcW;
  let ph = srcH;
  let conf = floats;

  if (srcW !== targetW || srcH !== targetH) {
    conf = downscaleFloats(floats, srcW, srcH, targetW, targetH);
    pw = targetW;
    ph = targetH;
  }
  if (pw > PROC_MAX_W) {
    const dw = PROC_MAX_W;
    const dh = Math.round(ph * (PROC_MAX_W / pw));
    conf = downscaleFloats(conf, pw, ph, dw, dh);
    pw = dw;
    ph = dh;
  }

  if (!smoothConfidence || smoothConfidence.length !== conf.length) {
    smoothConfidence = new Float32Array(conf);
  } else {
    for (let i = 0; i < conf.length; i++) {
      smoothConfidence[i] =
        smoothConfidence[i] * (1 - FLOAT_TEMPORAL_BLEND) + conf[i] * FLOAT_TEMPORAL_BLEND;
    }
  }

  let processed = gaussianBlurFloat(smoothConfidence, pw, ph);
  processed = edgeAwareSmooth(processed, getVideoRgb(pw, ph), pw, ph);
  processed = gaussianBlurFloat(processed, pw, ph);

  const binary = new Uint8Array(pw * ph);
  for (let i = 0; i < processed.length; i++) {
    binary[i] = sigmoid(processed[i]) >= 0.5 ? 255 : 0;
  }

  let mask = keepLargestComponent(binary, pw, ph);
  mask = morphCleanup(mask, pw, ph);

  if (pw !== targetW || ph !== targetH) {
    lastConfidence = upscaleFloats(processed, pw, ph, targetW, targetH);
    mask = upscaleBinary(mask, pw, ph, targetW, targetH);
    pw = targetW;
    ph = targetH;
  } else {
    lastConfidence = processed;
  }

  lastConfW = pw;
  lastConfH = ph;
  return { mask, w: pw, h: ph };
}

function refineEdgePoint(x, y, maskW, maskH) {
  if (!lastConfidence || lastConfW !== maskW || lastConfH !== maskH) {
    return { x, y };
  }
  const px = Math.round(x);
  const py = Math.round(y);
  if (px <= 0 || py <= 0 || px >= maskW - 1 || py >= maskH - 1) {
    return { x, y };
  }
  const i = py * maskW + px;
  const gx = lastConfidence[i + 1] - lastConfidence[i - 1];
  const gy = lastConfidence[i + maskW] - lastConfidence[i - maskW];
  const mag = Math.hypot(gx, gy) || 1;
  const shift = (lastConfidence[i] - CONFIDENCE_THRESHOLD) * 1.5;
  return { x: x - (gx / mag) * shift, y: y - (gy / mag) * shift };
}

function extractEdges(mask, maskW, maskH) {
  const edges = [];
  for (let y = 1; y < maskH - 1; y++) {
    for (let x = 1; x < maskW - 1; x++) {
      const i = y * maskW + x;
      if (!isPerson(mask, i)) continue;
      const edge =
        !isPerson(mask, i - 1) ||
        !isPerson(mask, i + 1) ||
        !isPerson(mask, i - maskW) ||
        !isPerson(mask, i + maskW) ||
        !isPerson(mask, i - maskW - 1) ||
        !isPerson(mask, i - maskW + 1) ||
        !isPerson(mask, i + maskW - 1) ||
        !isPerson(mask, i + maskW + 1);
      if (edge) {
        const refined = refineEdgePoint(x, y, maskW, maskH);
        edges.push(refined);
      }
    }
  }
  return edges;
}

function refineMask(rawMask, maskW, maskH) {
  return morphCleanup(keepLargestComponent(rawMask, maskW, maskH), maskW, maskH);
}

function buildSilhouetteData(mask, maskW, maskH) {
  clearLists();
  const allEdges = extractEdges(mask, maskW, maskH);
  let sumX = 0;
  let sumY = 0;
  let personCount = 0;

  for (let y = 0; y < maskH; y += SAMPLE) {
    for (let x = 0; x < maskW; x += SAMPLE) {
      const i = y * maskW + x;
      if (!isPerson(mask, i)) {
        if (prevMask && prevMask[i] >= 128) motionPixels.push({ x, y });
        continue;
      }
      personPixels.push({ x, y });
      sumX += x;
      sumY += y;
      personCount++;
      if (prevMask && (prevMask[i] < 128)) motionPixels.push({ x, y });
    }
  }

  const edgeStep = Math.max(1, Math.floor(allEdges.length / (EDGE_TARGET * 2)));
  for (let i = 0; i < allEdges.length; i += edgeStep) {
    edgePixels.push(allEdges[i]);
  }

  if (prevMask) {
    for (let i = 0; i < allEdges.length; i += edgeStep * 2) {
      const p = allEdges[i];
      const pi = (Math.round(p.y) * maskW + Math.round(p.x));
      if (pi < 0 || pi >= mask.length) continue;
      const changed = isPerson(mask, pi) !== (prevMask[pi] >= 128);
      if (changed) motionPixels.push(p);
    }
  }

  const area = personCount / ((maskW / SAMPLE) * (maskH / SAMPLE));
  const motionArea = motionPixels.length / Math.max(1, personCount);
  const level = Math.min(1, motionArea * 4 + area * 0.12);

  let cx = maskW / 2;
  let cy = maskH / 2;
  if (personCount > 0) {
    cx = sumX / personCount;
    cy = sumY / personCount;
  }

  if (personCount > 0 && prevCentroid) {
    const cur = maskPixelToScreen(cx, cy, maskW, maskH);
    const prev = maskPixelToScreen(prevCentroid.x, prevCentroid.y, maskW, maskH);
    moveVx = (cur.x - prev.x) * 0.7;
    moveVy = (cur.y - prev.y) * 0.7;
  } else {
    moveVx *= 0.85;
    moveVy *= 0.85;
  }
  prevCentroid = personCount > 0 ? { x: cx, y: cy } : prevCentroid;

  return { level, area, cx, cy, personCount, maskW, maskH };
}

function drawSilhouettePreview(mask, maskW, maskH) {
  silhouetteCtx.clearRect(0, 0, PREVIEW_W, PREVIEW_H);
  silhouetteCtx.drawImage(video, 0, 0, PREVIEW_W, PREVIEW_H);
  silhouetteCtx.fillStyle = 'rgba(0,0,0,0.55)';
  silhouetteCtx.fillRect(0, 0, PREVIEW_W, PREVIEW_H);

  const edges = extractEdges(mask, maskW, maskH);
  silhouetteCtx.fillStyle = 'rgba(180, 140, 255, 0.95)';
  for (const p of edges) {
    const px = (p.x / maskW) * PREVIEW_W;
    const py = (p.y / maskH) * PREVIEW_H;
    silhouetteCtx.fillRect(px, py, 1.3, 1.3);
  }

  silhouetteCtx.strokeStyle = 'rgba(155, 77, 255, 0.8)';
  silhouetteCtx.lineWidth = 1.5;
  silhouetteCtx.strokeRect(0.5, 0.5, PREVIEW_W - 1, PREVIEW_H - 1);
}

function spawnFromSilhouette(info) {
  const { level, cx, cy, maskW, maskH } = info;
  if (edgePixels.length === 0) return;

  const targetPoints = EDGE_TARGET + Math.floor(level * 25);
  const edgeStep = Math.max(1, Math.floor(edgePixels.length / targetPoints));

  for (let i = 0; i < edgePixels.length; i += edgeStep) {
    const p = edgePixels[i];
    const screen = maskPixelToScreen(p.x, p.y, maskW, maskH);
    spawnParticle(
      screen.x + (Math.random() - 0.5) * 2,
      screen.y + (Math.random() - 0.5) * 2,
      0.25 + level * 0.35,
      { kind: 'edge', dirX: p.x - cx, dirY: p.y - cy }
    );
  }

  if (level > 0.03 && motionPixels.length > 0) {
    const edgeSet = new Set(edgePixels.map((e) => `${Math.round(e.x)},${Math.round(e.y)}`));
    const motionStep = Math.max(1, Math.floor(motionPixels.length / 25));
    for (let i = 0; i < motionPixels.length; i += motionStep) {
      const p = motionPixels[i];
      const key = `${Math.round(p.x)},${Math.round(p.y)}`;
      if (!edgeSet.has(key)) continue;
      const rp = refineEdgePoint(p.x, p.y, maskW, maskH);
      const screen = maskPixelToScreen(rp.x, rp.y, maskW, maskH);
      spawnParticle(screen.x, screen.y, level * 0.55, {
        kind: 'edge',
        dirX: rp.x - cx + moveVx * 0.05,
        dirY: rp.y - cy + moveVy * 0.05,
      });
    }
  }
}

function subtractBackground() {
  const vw = video.videoWidth || 640;
  const vh = video.videoHeight || 480;
  procW = 320;
  procH = Math.round(320 * (vh / vw));
  motionCanvas.width = procW;
  motionCanvas.height = procH;
  motionCtx.drawImage(video, 0, 0, procW, procH);
  const frame = motionCtx.getImageData(0, 0, procW, procH);
  const data = frame.data;

  if (bgLearnFrames < 45) {
    if (!backgroundFrame) {
      backgroundFrame = new Float32Array(procW * procH * 3);
      for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
        backgroundFrame[j] = data[i];
        backgroundFrame[j + 1] = data[i + 1];
        backgroundFrame[j + 2] = data[i + 2];
      }
    } else {
      for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
        backgroundFrame[j] = backgroundFrame[j] * 0.92 + data[i] * 0.08;
        backgroundFrame[j + 1] = backgroundFrame[j + 1] * 0.92 + data[i + 1] * 0.08;
        backgroundFrame[j + 2] = backgroundFrame[j + 2] * 0.92 + data[i + 2] * 0.08;
      }
    }
    bgLearnFrames++;
  }

  const raw = new Uint8Array(procW * procH);
  if (!backgroundFrame) return { mask: raw, w: procW, h: procH };

  for (let y = 0; y < procH; y++) {
    for (let x = 0; x < procW; x++) {
      const i = (y * procW + x) * 4;
      const j = (y * procW + x) * 3;
      const diff =
        (Math.abs(data[i] - backgroundFrame[j]) +
          Math.abs(data[i + 1] - backgroundFrame[j + 1]) +
          Math.abs(data[i + 2] - backgroundFrame[j + 2])) /
        3;
      raw[y * procW + x] = diff > 32 ? 255 : 0;
    }
  }

  return { mask: refineMask(raw, procW, procH), w: procW, h: procH };
}

function extractConfidence(result) {
  const masks = result.confidenceMasks;
  if (masks && masks.length > 1) {
    const w = masks[0].width;
    const h = masks[0].height;
    const combined = new Float32Array(w * h);
    for (let m = 1; m < masks.length; m++) {
      const floats = masks[m].getAsFloat32Array();
      for (let i = 0; i < combined.length; i++) {
        combined[i] = Math.max(combined[i], floats[i]);
      }
    }
    return { floats: combined, w, h };
  }

  const personMask = masks?.[1] ?? masks?.[0];
  if (personMask) {
    return {
      floats: personMask.getAsFloat32Array(),
      w: personMask.width,
      h: personMask.height,
    };
  }

  const cat = result.categoryMask;
  const data = cat.getAsUint8Array();
  const w = cat.width;
  const h = cat.height;
  const floats = new Float32Array(w * h);
  for (let i = 0; i < data.length; i++) floats[i] = data[i] > 0 ? 1 : 0;
  return { floats, w, h };
}

function getPersonMask() {
  if (segmentationMode === 'mediapipe' && imageSegmenter) {
    if (video.currentTime === lastVideoTime && prevMask) {
      return { mask: prevMask, w: procW, h: procH };
    }
    lastVideoTime = video.currentTime;
    const result = imageSegmenter.segmentForVideo(video, performance.now());
    const { floats, w, h } = extractConfidence(result);
    const { mask, w: outW, h: outH } = processConfidenceMask(floats, w, h);
    procW = outW;
    procH = outH;
    return { mask, w: outW, h: outH };
  }

  return subtractBackground();
}

function drawBackground(intensity, cx, cy, maskW, maskH) {
  const w = particleCanvas.width;
  const h = particleCanvas.height;
  const center = maskPixelToScreen(cx, cy, maskW, maskH);
  const radius = Math.max(videoRect.dw, videoRect.dh) * (0.35 + intensity * 0.45);

  ctx.fillStyle = '#050508';
  ctx.fillRect(0, 0, w, h);

  const grad = ctx.createRadialGradient(center.x, center.y, 0, center.x, center.y, radius);
  grad.addColorStop(0, `rgba(90, 40, 140, ${0.1 + intensity * 0.18})`);
  grad.addColorStop(0.5, `rgba(40, 20, 80, ${0.05 + intensity * 0.08})`);
  grad.addColorStop(1, 'rgba(5, 5, 8, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);
}

function animate() {
  if (!running) return;

  updateVideoRect();
  const maskResult = getPersonMask();
  if (!maskResult) {
    requestAnimationFrame(animate);
    return;
  }

  const { mask, w: maskW, h: maskH } = maskResult;
  const info = buildSilhouetteData(mask, maskW, maskH);
  motionLevel += (info.level - motionLevel) * 0.3;
  motionBar.style.width = `${Math.min(100, motionLevel * 100)}%`;

  drawBackground(motionLevel, info.cx, info.cy, maskW, maskH);
  drawSilhouettePreview(mask, maskW, maskH);
  spawnFromSilhouette(info);

  prevMask = new Uint8Array(mask);

  ctx.globalCompositeOperation = 'lighter';
  particles = particles.filter((p) => p.life > 0);
  if (particles.length > MAX_PARTICLES) {
    particles = particles.slice(-Math.floor(MAX_PARTICLES * 0.75));
  }
  for (const p of particles) {
    p.update();
    p.draw(ctx);
  }
  ctx.globalCompositeOperation = 'source-over';

  requestAnimationFrame(animate);
}

async function initSegmenter() {
  const vision = await FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm'
  );

  const aspect = (video.videoWidth || 640) / (video.videoHeight || 480);
  const models = [
    {
      path: 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float16/latest/selfie_multiclass_256x256.tflite',
      label: 'AI 精细轮廓',
    },
    {
      path: 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite',
      label: 'AI 横屏',
      when: () => aspect >= 1.0,
    },
    {
      path: 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite',
      label: 'AI 方形',
      when: () => aspect < 1.0,
    },
  ];

  const ordered = [models[0], ...models.slice(1).sort((a, b) => (b.when?.() ? 1 : 0) - (a.when?.() ? 1 : 0))];

  for (const model of ordered) {
    for (const delegate of ['GPU', 'CPU']) {
      try {
        setStatus(`正在加载 ${model.label} 模型…`);
        imageSegmenter = await ImageSegmenter.createFromOptions(vision, {
          baseOptions: { modelAssetPath: model.path, delegate },
          runningMode: 'VIDEO',
          outputConfidenceMasks: true,
          outputCategoryMask: false,
        });
        segmentationMode = 'mediapipe';
        modeTag.textContent = model.label;
        setStatus('');
        return;
      } catch (err) {
        console.warn(`${model.label} (${delegate}) failed`, err);
      }
    }
  }

  segmentationMode = 'background';
  modeTag.textContent = '背景差分';
  setStatus('AI 模型加载失败，已切换备用模式', true);
}

function setStatus(text, isError = false) {
  statusMsg.textContent = text;
  statusMsg.style.color = isError ? '#ffb4b4' : 'rgba(232, 232, 240, 0.6)';
}

function checkEnvironment() {
  const issues = [];
  const hint = document.getElementById('accessHint');

  if (!window.isSecureContext) {
    issues.push('当前不是安全环境（file:// 无法调用摄像头）。请通过 https 链接或本地服务器访问。');
    if (hint) hint.textContent = '请通过 https 链接访问，或直接双击 start.bat 启动本地服务器';
  } else if (hint) {
    hint.textContent = '已处于安全环境，点击按钮即可开启摄像头';
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    issues.push('请使用 Chrome、Edge 或 Firefox 最新版。');
  }
  if (issues.length) {
    envWarning.textContent = issues.join('\n\n');
    envWarning.classList.remove('hidden');
    startBtn.disabled = !navigator.mediaDevices?.getUserMedia;
    return false;
  }
  envWarning.classList.add('hidden');
  startBtn.disabled = false;
  return true;
}

async function requestCameraStream() {
  const attempts = [
    { video: { facingMode: { ideal: 'user' }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false },
    { video: { facingMode: { ideal: 'user' }, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false },
    { video: true, audio: false },
  ];

  let lastError;
  for (const constraints of attempts) {
    try {
      return await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err) {
      lastError = err;
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') throw err;
    }
  }
  throw lastError || new Error('无法获取摄像头');
}

function waitForVideoReady() {
  return new Promise((resolve, reject) => {
    if (video.readyState >= 2 && video.videoWidth > 0) {
      resolve();
      return;
    }
    const onReady = () => { cleanup(); resolve(); };
    const onError = () => { cleanup(); reject(new Error('视频流加载失败')); };
    const timeout = setTimeout(() => { cleanup(); reject(new Error('摄像头启动超时')); }, 15000);
    function cleanup() {
      video.removeEventListener('loadedmetadata', onReady);
      video.removeEventListener('loadeddata', onReady);
      video.removeEventListener('error', onError);
      clearTimeout(timeout);
    }
    video.addEventListener('loadedmetadata', onReady);
    video.addEventListener('loadeddata', onReady);
    video.addEventListener('error', onError);
  });
}

function describeCameraError(err) {
  switch (err.name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
      return '摄像头权限被拒绝，请在浏览器中允许访问。';
    case 'NotFoundError':
      return '未检测到摄像头设备。';
    case 'NotReadableError':
      return '摄像头被其他程序占用。';
    case 'SecurityError':
      return '请通过 http://localhost:3456 访问。';
    default:
      return err.message || '未知错误，请刷新后重试。';
  }
}

async function startCamera() {
  if (!checkEnvironment()) {
    setStatus('请先通过本地服务器打开页面。', true);
    return;
  }

  startBtn.disabled = true;
  setStatus('正在请求摄像头权限…');

  try {
    stream = await requestCameraStream();
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;

    await waitForVideoReady();
    await video.play();
    updateVideoRect();

    if (segmentationMode === 'loading') await initSegmenter();

    prevMask = null;
    smoothConfidence = null;
    lastConfidence = null;
    backgroundFrame = null;
    bgLearnFrames = 0;
    prevCentroid = null;
    lastVideoTime = -1;
    particles = [];
    running = true;
    setStatus('请正对摄像头，保持静止 2 秒以获得准确轮廓');
    setTimeout(() => { if (running) setStatus(''); }, 2500);

    overlay.classList.add('hidden');
    hud.classList.remove('hidden');
    animate();
  } catch (err) {
    console.error(err);
    setStatus(describeCameraError(err), true);
  } finally {
    startBtn.disabled = false;
  }
}

function stopCamera() {
  running = false;
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  video.srcObject = null;
  prevMask = null;
  smoothConfidence = null;
  lastConfidence = null;
  backgroundFrame = null;
  prevCentroid = null;
  particles = [];
  motionLevel = 0;
  overlay.classList.remove('hidden');
  hud.classList.add('hidden');
  silhouetteCtx.clearRect(0, 0, PREVIEW_W, PREVIEW_H);
  ctx.fillStyle = '#050508';
  ctx.fillRect(0, 0, particleCanvas.width, particleCanvas.height);
}

startBtn.addEventListener('click', startCamera);
stopBtn.addEventListener('click', stopCamera);
checkEnvironment();

ctx.fillStyle = '#050508';
ctx.fillRect(0, 0, particleCanvas.width, particleCanvas.height);
