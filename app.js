// KITTI LiDAR + camera viewer. Data: scripts/export_web_viewer.py -> data/manifest.json + chunk files.
// World mode: live scans placed with per-frame (ICP-refined OXTS) poses on top of a static map that is
// revealed frame by frame. Sensor mode: the current scan with the car fixed at the origin.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

(async function main() {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const small = window.matchMedia('(max-width: 700px)').matches || (navigator.hardwareConcurrency || 8) <= 4;
  const landscapeQ = window.matchMedia('(orientation: landscape) and (max-height: 520px)');
  const MAP_BUDGET = small ? 500000 : 1500000; // map points per clip kept on the GPU

  // ---------- colour helpers ----------
  const clamp01 = (t) => (t < 0 ? 0 : t > 1 ? 1 : t);
  function turbo(t, out) { // Google Turbo polynomial approximation, t in [0,1]
    t = clamp01(t);
    out[0] = clamp01(0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943)))));
    out[1] = clamp01(0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604)))));
    out[2] = clamp01(0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973)))));
    return out;
  }
  const HSTOPS = [[0.16, 0.22, 0.42], [0.2, 0.55, 0.78], [0.55, 0.85, 0.75], [0.96, 0.93, 0.62]];
  function heightColor(z, out) { // z in metres above the sensor's ground (~ -1.73 in the Velodyne frame)
    const t = clamp01((z + 2.0) / 3.6) * (HSTOPS.length - 1);
    const i = Math.min(HSTOPS.length - 2, Math.floor(t)), f = t - i;
    for (let k = 0; k < 3; k++) out[k] = HSTOPS[i][k] * (1 - f) + HSTOPS[i + 1][k] * f;
    return out;
  }
  const hex = (h) => [parseInt(h.slice(1, 3), 16) / 255, parseInt(h.slice(3, 5), 16) / 255, parseInt(h.slice(5, 7), 16) / 255];
  const srgbToLin = new Float32Array(256);
  for (let i = 0; i < 256; i++) { const c = i / 255; srgbToLin[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
  // Camera colours are lifted a little so a dark photo still reads on the dark 3D background.
  const LIFT = new Float32Array(256);
  for (let i = 0; i < 256; i++) LIFT[i] = Math.min(1, srgbToLin[Math.min(255, Math.round(40 + i * 0.95))] * 1.15);
  const lin = (a) => a.map((c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)));
  const CLUSTER_HEX = ['#ffb020', '#4cc2ff', '#ff5fa2', '#7ee081', '#c792ff', '#ff8a4c', '#3dd6c6', '#f2e14c'];
  const L_PAL = CLUSTER_HEX.map(hex).map(lin);
  const L_GROUND = lin(hex('#4b5262')), L_NOISE = lin(hex('#a3acba'));
  const CLS_COLOR = { car: '#ffb020', truck: '#ffb020', bus: '#ffb020', person: '#ff5fa2', bicycle: '#c792ff', motorcycle: '#c792ff' };
  const C_BOX_UNMATCHED = '#3f9fd6';
  const C_TRAIL = 0x4cb3ff;
  const clsColor = (c) => CLS_COLOR[c] || '#7ee081';

  // ---------- UI refs ----------
  const app = $('app'), view = $('view3d'), labelsEl = $('labels'), loadingEl = $('loading');
  const slider = $('slider'), frameLabel = $('frame-label'), clipSel = $('clip'), speedSel = $('speed');
  const btnPlay = $('btn-play'), icoPlay = $('ico-play'), icoPause = $('ico-pause');
  const overlay = $('overlay'), octx = overlay.getContext('2d');

  function setLoading(text, frac) {
    $('loading-text').textContent = text;
    if (frac != null) {
      const p = Math.round(clamp01(frac) * 100);
      $('loading-fill').style.width = p + '%';
      $('loading-bar').setAttribute('aria-valuenow', String(p));
    }
  }
  function fail(msg) { loadingEl.hidden = false; loadingEl.classList.remove('mini'); setLoading(msg, 0); }

  // ---------- manifest ----------
  let manifest;
  try {
    const r = await fetch('data/manifest.json');
    if (!r.ok) throw new Error('HTTP ' + r.status);
    manifest = await r.json();
  } catch (e) {
    fail('Could not load data/manifest.json (' + e.message + '). Run scripts/export_web_viewer.py first.');
    return;
  }
  const clips = (manifest && Array.isArray(manifest.clips) ? manifest.clips : [])
    .filter((c) => c && Array.isArray(c.frames) && c.frames.length && Array.isArray(c.chunks) && c.chunks.length && c.calib && c.jpeg);
  if (!clips.length) { fail('The manifest has no clips.'); return; }
  const hasWorld = (c) => !!(c.map && c.frames[0].pose);

  // ---------- renderer / scene ----------
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ antialias: !small }); } catch (e) { fail('WebGL is not available in this browser.'); return; }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, small ? 1.5 : 2));
  renderer.setClearColor(0x0b0d12, 1);
  renderer.domElement.tabIndex = 0;
  renderer.domElement.setAttribute('aria-label', '3D point cloud. Drag to orbit, scroll or pinch to zoom.');
  view.prepend(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(55, 1, 0.1, 900);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = !reduceMotion;
  controls.dampingFactor = 0.12;
  controls.maxDistance = 300;
  controls.screenSpacePanning = false;
  controls.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };

  const GROUND_Z = -1.73;
  const gzOf = (c) => (c && c.ground_z != null ? c.ground_z : GROUND_Z); // per-clip ground height in the sensor frame
  const grid = new THREE.GridHelper(200, 40, 0x2a3140, 0x1b202a);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = GROUND_Z - 0.03;
  scene.add(grid);

  // Everything attached to the car lives in egoGroup; its matrix is the frame's pose (identity in Sensor mode).
  const egoGroup = new THREE.Group();
  egoGroup.matrixAutoUpdate = false;
  scene.add(egoGroup);

  const ringMat = new THREE.LineBasicMaterial({ color: 0x3a4456, transparent: true, opacity: 0.8 });
  const rings = new THREE.Group(); egoGroup.add(rings);
  const ringLabels = [];
  for (let r = 10; r <= 50; r += 10) {
    const pts = [];
    for (let k = 0; k <= 128; k++) { const a = (k / 128) * Math.PI * 2; pts.push(new THREE.Vector3(r * Math.cos(a), r * Math.sin(a), GROUND_Z)); }
    rings.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), ringMat));
    ringLabels.push({ pos: new THREE.Vector3(r * Math.cos(0.38), r * Math.sin(0.38), GROUND_Z), text: r + ' m', cls: 'ring' });
  }
  // Ego car (KITTI VW Passat, about 4.6 x 1.8 x 1.5 m, Velodyne roughly above the middle).
  const ego = new THREE.Group();
  const egoGeo = new THREE.BoxGeometry(4.6, 1.8, 1.5);
  ego.add(new THREE.Mesh(egoGeo, new THREE.MeshBasicMaterial({ color: 0xdfe6f0, transparent: true, opacity: 0.22, depthWrite: false })));
  ego.add(new THREE.LineSegments(new THREE.EdgesGeometry(egoGeo), new THREE.LineBasicMaterial({ color: 0xdfe6f0 })));
  ego.position.set(-0.3, 0, GROUND_Z + 0.75);
  egoGroup.add(ego);
  const axes = new THREE.AxesHelper(1.2); axes.position.set(0, 0, 0.05); egoGroup.add(axes);

  // Live scan points
  let maxN = 1;
  for (const c of clips) for (const f of c.frames) maxN = Math.max(maxN, f.n | 0);
  const posArr = new Float32Array(maxN * 3), colArr = new Float32Array(maxN * 3);
  const pgeo = new THREE.BufferGeometry();
  pgeo.setAttribute('position', new THREE.BufferAttribute(posArr, 3).setUsage(THREE.DynamicDrawUsage));
  pgeo.setAttribute('color', new THREE.BufferAttribute(colArr, 3).setUsage(THREE.DynamicDrawUsage));
  pgeo.setDrawRange(0, 0);
  const minPx = small ? 1.6 : 2.0;
  const pmat = new THREE.PointsMaterial({ size: 0.1, sizeAttenuation: true, vertexColors: true });
  pmat.onBeforeCompile = (sh) => {
    sh.vertexShader = sh.vertexShader.replace('#include <fog_vertex>', `gl_PointSize = clamp(gl_PointSize, ${minPx.toFixed(1)}, 9.0);\n#include <fog_vertex>`);
  };
  const points = new THREE.Points(pgeo, pmat);
  points.frustumCulled = false;
  points.renderOrder = 1;
  egoGroup.add(points);

  // Boxes
  const boxLines = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ vertexColors: true }));
  boxLines.frustumCulled = false;
  egoGroup.add(boxLines);
  const fillGroup = new THREE.Group(); egoGroup.add(fillGroup);
  const unitBox = new THREE.BoxGeometry(1, 1, 1);
  const fillPool = [];

  // Camera frustum + photo plane
  const frustum = new THREE.Group(); egoGroup.add(frustum);
  const imgCanvas = document.createElement('canvas');
  const imgCtx = imgCanvas.getContext('2d', { willReadFrequently: true });
  const imgTex = new THREE.CanvasTexture(imgCanvas);
  imgTex.colorSpace = THREE.SRGBColorSpace;
  imgTex.minFilter = THREE.LinearFilter;
  const imgMat = new THREE.MeshBasicMaterial({ map: imgTex, transparent: true, opacity: 0.85, side: THREE.DoubleSide, depthWrite: false, toneMapped: false });
  const FRUSTUM_D = 3.5;
  let camLocal = null; // camera pose in the ego (Velodyne) frame

  function buildFrustum(clip) {
    while (frustum.children.length) { const o = frustum.children.pop(); if (o.geometry) o.geometry.dispose(); }
    const cal = clip.calib;
    if (!cal || !cal.cam_to_velo) { camLocal = null; return; }
    const m = cal.cam_to_velo, T = new THREE.Matrix4();
    T.set(m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2], m[1][3], m[2][0], m[2][1], m[2][2], m[2][3], 0, 0, 0, 1);
    const toV = (x, y, z) => new THREE.Vector3(x, y, z).applyMatrix4(T);
    const d = FRUSTUM_D, W = cal.w, H = cal.h;
    const c = (u, v) => toV(((u - cal.cx) / cal.fx) * d, ((v - cal.cy) / cal.fy) * d, d);
    const o = toV(0, 0, 0), tl = c(0, 0), tr = c(W, 0), br = c(W, H), bl = c(0, H);
    const lineGeo = new THREE.BufferGeometry().setFromPoints([o, tl, o, tr, o, br, o, bl, tl, tr, tr, br, br, bl, bl, tl]);
    const lines = new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ color: 0xf1f3f6, transparent: true, opacity: 0.75 }));
    lines.name = 'frustumlines';
    frustum.add(lines);
    const pg = new THREE.BufferGeometry();
    pg.setAttribute('position', new THREE.Float32BufferAttribute([...tl.toArray(), ...tr.toArray(), ...br.toArray(), ...bl.toArray()], 3));
    pg.setAttribute('uv', new THREE.Float32BufferAttribute([0, 1, 1, 1, 1, 0, 0, 0], 2));
    pg.setIndex([0, 2, 1, 0, 3, 2]);
    const plane = new THREE.Mesh(pg, imgMat);
    plane.name = 'imgplane';
    plane.renderOrder = 3;
    plane.visible = state.showImage;
    frustum.add(plane);
    camLocal = {
      pos: o, fwd: toV(0, 0, 1).sub(o).normalize(),
      fovH: 2 * Math.atan(W / 2 / cal.fx) * 180 / Math.PI,
      fovV: 2 * Math.atan(H / 2 / cal.fy) * 180 / Math.PI,
    };
    applyViewVisibility();
  }

  // ---------- per-clip world data: poses, trail, static map ----------
  const mapUniform = { value: 0 };
  const rt = clips.map((clip) => {
    const poses = clip.frames.map((f) => {
      const M = new THREE.Matrix4();
      const p = Array.isArray(f.pose) && f.pose.length === 12 ? f.pose : [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
      M.set(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], 0, 0, 0, 1);
      return M;
    });
    const trailPts = poses.map((M) => new THREE.Vector3(0, 0, gzOf(clip) + 0.05).applyMatrix4(M));
    const trail = new THREE.Line(new THREE.BufferGeometry().setFromPoints(trailPts), new THREE.LineBasicMaterial({ color: C_TRAIL }));
    trail.frustumCulled = false; trail.visible = false; scene.add(trail);
    return { poses, trail, map: null, mapStride: 1, loadedChunks: new Set(), mapHi: 0 };
  });

  function ensureMap(ci) {
    const r = rt[ci], clip = clips[ci];
    if (r.map || !hasWorld(clip)) return r.map;
    const n = clip.map.n | 0;
    r.mapStride = Math.max(1, Math.ceil(n / MAP_BUDGET));
    const cap = Math.ceil(n / r.mapStride);
    const g = new THREE.BufferGeometry();
    r.mPos = new Float32Array(cap * 3); r.mCol = new Float32Array(cap * 3); r.mRev = new Float32Array(cap);
    r.mRGB = new Uint8Array(cap * 3); r.mFlag = new Uint8Array(cap);
    g.setAttribute('position', new THREE.BufferAttribute(r.mPos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(r.mCol, 3));
    g.setAttribute('rev', new THREE.BufferAttribute(r.mRev, 1));
    g.setDrawRange(0, 0);
    const mat = new THREE.PointsMaterial({ size: small ? 0.09 : 0.08, sizeAttenuation: true, vertexColors: true });
    mat.onBeforeCompile = (sh) => {
      sh.uniforms.uFrame = mapUniform;
      sh.vertexShader = 'attribute float rev;\nuniform float uFrame;\n' + sh.vertexShader
        .replace('#include <color_vertex>', '#include <color_vertex>\n  vColor.rgb *= mix(0.42, 1.0, exp(-max(uFrame - rev, 0.0) / 45.0));')
        .replace('#include <fog_vertex>', `gl_PointSize = clamp(gl_PointSize, ${(minPx - 0.6).toFixed(1)}, 5.0);\n#include <fog_vertex>`);
    };
    r.map = new THREE.Points(g, mat);
    r.map.frustumCulled = false;
    r.map.visible = false;
    scene.add(r.map);
    // reveal frame for each global map index range
    r.frameOfIdx = (gi) => { // binary search over frames' cumulative counts
      let lo = 0, hi = clip.frames.length - 1;
      while (lo < hi) { const mid = (lo + hi) >> 1; if ((clip.frames[mid].mo | 0) > gi) hi = mid; else lo = mid + 1; }
      return lo;
    };
    return r.map;
  }

  function decodeMapChunk(ci, k, buf) {
    const clip = clips[ci], ch = clip.chunks[k], r = rt[ci];
    if (!buf || !ensureMap(ci)) return;
    const lo = ch.map_lo | 0, hi = ch.map_hi | 0, n = hi - lo;
    if (n <= 0 || buf.byteLength < n * 10) { r.loadedChunks.add(k); updateMapHi(ci); return; }
    const q = new Int16Array(buf, 0, n * 3), rgb = new Uint8Array(buf, n * 6, n * 3), fl = new Uint8Array(buf, n * 9, n);
    const s = clip.map.scale || 0.02, [ox, oy, oz] = clip.map.origin || [0, 0, 0], st = r.mapStride;
    let f = r.frameOfIdx(lo);
    for (let j = 0; j < n; j++) {
      const gi = lo + j;
      if (gi % st) continue;
      const li = gi / st;
      while (f < clip.frames.length - 1 && (clip.frames[f].mo | 0) <= gi) f++;
      r.mPos[3 * li] = q[3 * j] * s + ox; r.mPos[3 * li + 1] = q[3 * j + 1] * s + oy; r.mPos[3 * li + 2] = q[3 * j + 2] * s + oz;
      r.mRGB[3 * li] = rgb[3 * j]; r.mRGB[3 * li + 1] = rgb[3 * j + 1]; r.mRGB[3 * li + 2] = rgb[3 * j + 2];
      r.mFlag[li] = fl[j]; r.mRev[li] = f;
    }
    colorMap(ci, Math.ceil(lo / st), Math.ceil(hi / st));
    const g = r.map.geometry;
    g.attributes.position.needsUpdate = true; g.attributes.rev.needsUpdate = true;
    r.loadedChunks.add(k);
    updateMapHi(ci);
  }
  function updateMapHi(ci) {
    const clip = clips[ci], r = rt[ci];
    let hi = 0;
    for (let k = 0; k < clip.chunks.length; k++) { if (!r.loadedChunks.has(k)) break; hi = clip.chunks[k].map_hi | 0; }
    r.mapHi = hi;
    if (ci === state.ci) updateMapRange();
  }
  function updateMapRange() {
    const r = rt[state.ci], clip = clips[state.ci];
    if (!r.map) return;
    const mo = Math.min(clip.frames[state.fi].mo | 0, r.mapHi);
    r.map.geometry.setDrawRange(0, Math.ceil(mo / r.mapStride));
    mapUniform.value = state.fi;
  }
  function colorMap(ci, a, b) {
    const r = rt[ci];
    if (!r.map) return;
    const tmp = [0, 0, 0];
    for (let i = a; i < b; i++) {
      const fl = r.mFlag[i], z = r.mPos[3 * i + 2];
      let cr, cg, cb;
      if (state.mode === 'camera' && (fl & 1)) { cr = LIFT[r.mRGB[3 * i]]; cg = LIFT[r.mRGB[3 * i + 1]]; cb = LIFT[r.mRGB[3 * i + 2]]; }
      else if (state.mode === 'class') { const c = fl & 2 ? L_GROUND : L_NOISE; cr = c[0]; cg = c[1]; cb = c[2]; }
      else {
        heightColor(z, tmp);
        const k = state.mode === 'camera' ? 0.45 : 1;
        cr = tmp[0] * tmp[0] * k; cg = tmp[1] * tmp[1] * k; cb = tmp[2] * tmp[2] * k;
      }
      r.mCol[3 * i] = cr; r.mCol[3 * i + 1] = cg; r.mCol[3 * i + 2] = cb;
    }
    r.map.geometry.attributes.color.needsUpdate = true;
  }

  // ---------- labels (DOM) ----------
  const labelPool = [];
  let activeLabels = []; // {pos (ego frame), text, color, cls}
  function syncLabelDom() {
    while (labelPool.length < activeLabels.length) {
      const el = document.createElement('div'); el.className = 'lbl'; labelsEl.appendChild(el); labelPool.push(el);
    }
    labelPool.forEach((el, i) => {
      const L = activeLabels[i];
      if (!L) { el.style.display = 'none'; return; }
      el.style.display = '';
      el.className = 'lbl' + (L.cls ? ' ' + L.cls : '');
      if (el.textContent !== L.text) el.textContent = L.text;
      if (L.color) el.style.setProperty('--c', L.color);
    });
  }
  const tmpV = new THREE.Vector3(), camDir = new THREE.Vector3(), rel = new THREE.Vector3();
  function placeLabels() {
    const w = view.clientWidth, h = view.clientHeight;
    camera.getWorldDirection(camDir);
    const hideRings = state.view === 'driver';
    for (let i = 0; i < activeLabels.length; i++) {
      const el = labelPool[i], L = activeLabels[i];
      tmpV.copy(L.pos).applyMatrix4(egoGroup.matrix);
      rel.copy(tmpV).sub(camera.position);
      const behind = rel.dot(camDir) < 0.1;
      tmpV.project(camera);
      const vis = !behind && Math.abs(tmpV.x) < 1.05 && Math.abs(tmpV.y) < 1.05 && !(hideRings && L.cls === 'ring');
      if (!vis) { el.style.visibility = 'hidden'; continue; }
      el.style.visibility = 'visible';
      el.style.transform = `translate(${((tmpV.x * 0.5 + 0.5) * w).toFixed(1)}px, ${((-tmpV.y * 0.5 + 0.5) * h).toFixed(1)}px) translate(-50%, -100%)`;
    }
  }

  // ---------- data loading with byte progress ----------
  const chunkBytes = (k) => (k.pts_bytes || 0) + (k.jpg_bytes || 0) + (k.map_bytes || 0);
  const totalBytes = clips.reduce((s, c) => s + c.chunks.reduce((t, k) => t + chunkBytes(k), 0), 0);
  const totalChunks = clips.reduce((s, c) => s + c.chunks.length, 0);
  let receivedBytes = 0;
  const chunkStore = new Map();
  const chunkDone = new Set();
  const fmtMB = (b) => (b / 1048576).toFixed(1);
  function updateProgress() {
    const frac = totalBytes ? receivedBytes / totalBytes : chunkDone.size / totalChunks;
    setLoading(`Loading LiDAR, map and camera data: ${fmtMB(Math.min(receivedBytes, totalBytes))} of ${fmtMB(totalBytes)} MB`, frac);
    if (chunkDone.size === totalChunks) loadingEl.hidden = true;
  }
  // Chunks are published as base64 text (.b64.txt) because the host doesn't serve .bin; decode after download.
  function b64ToBuffer(buf) {
    const s = new TextDecoder().decode(buf).trim();
    if (Uint8Array.fromBase64) return Uint8Array.fromBase64(s).buffer;
    const bin = atob(s); const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out.buffer;
  }
  async function fetchBytes(url) {
    const raw = await fetchRaw(url);
    return url.endsWith('.txt') ? b64ToBuffer(raw) : raw;
  }
  async function fetchRaw(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(url + ': HTTP ' + r.status);
    if (!r.body || !r.body.getReader) { const b = await r.arrayBuffer(); receivedBytes += b.byteLength; updateProgress(); return b; }
    const reader = r.body.getReader();
    const parts = []; let n = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); n += value.byteLength; receivedBytes += value.byteLength; updateProgress();
    }
    const out = new Uint8Array(n); let o = 0;
    for (const p of parts) { out.set(p, o); o += p.byteLength; }
    return out.buffer;
  }
  function loadChunk(ci, k) {
    const key = ci + ':' + k;
    if (!chunkStore.has(key)) {
      const ch = clips[ci].chunks[k];
      const p = Promise.all([fetchBytes('data/' + ch.pts), fetchBytes('data/' + ch.jpg), ch.map ? fetchBytes('data/' + ch.map) : Promise.resolve(null)])
        .then(([pts, jpg, map]) => {
          chunkDone.add(key);
          try { decodeMapChunk(ci, k, map); } catch (e) { console.warn('map chunk', e); }
          updateProgress();
          return { pts, jpg };
        });
      p.catch(() => {});
      chunkStore.set(key, p);
    }
    return chunkStore.get(key);
  }
  async function loadAllInBackground(firstCi) {
    const order = [];
    clips[firstCi].chunks.forEach((_, k) => order.push([firstCi, k]));
    clips.forEach((c, ci) => { if (ci !== firstCi) c.chunks.forEach((_, k) => order.push([ci, k])); });
    for (const [ci, k] of order) { try { await loadChunk(ci, k); } catch (e) { console.warn(e); } }
  }

  // ---------- image decode cache ----------
  const bmpCache = new Map(); const BMP_MAX = small ? 12 : 24;
  async function getBitmap(ci, fi) {
    const key = ci + ':' + fi;
    if (bmpCache.has(key)) { const b = bmpCache.get(key); bmpCache.delete(key); bmpCache.set(key, b); return b; }
    const f = clips[ci].frames[fi];
    const ch = await loadChunk(ci, f.chunk);
    const bmp = await createImageBitmap(new Blob([new Uint8Array(ch.jpg, f.jo, f.jl)], { type: 'image/jpeg' }));
    bmpCache.set(key, bmp);
    while (bmpCache.size > BMP_MAX) {
      const k0 = bmpCache.keys().next().value; const b0 = bmpCache.get(k0); bmpCache.delete(k0);
      if (b0 && b0.close) b0.close();
    }
    return bmp;
  }

  // ---------- state ----------
  const state = { ci: 0, fi: 0, playing: false, mode: 'camera', space: 'world', showImage: true, showDots: true, view: 'chase' };
  let cur = null;
  let token = 0;

  function project(cal, x, y, z, out) {
    const M = cal.velo_to_image;
    const w = M[2][0] * x + M[2][1] * y + M[2][2] * z + M[2][3];
    if (w <= 0.5) return false;
    const u = (M[0][0] * x + M[0][1] * y + M[0][2] * z + M[0][3]) / w;
    const v = (M[1][0] * x + M[1][1] * y + M[1][2] * z + M[1][3]) / w;
    if (u < 0 || v < 0 || u >= cal.w || v >= cal.h) return false;
    out[0] = u; out[1] = v; out[2] = w;
    return true;
  }

  function decodeFrame(ci, fi, chunk, bmp) {
    const clip = clips[ci], f = clip.frames[fi], cal = clip.calib;
    const n = f.n | 0;
    const xyz = new Int16Array(chunk.pts, f.off, n * 3);
    const cls = new Uint8Array(chunk.pts, f.off + n * 6, n);
    const cid = new Uint8Array(chunk.pts, f.off + n * 7, n);
    const jw = clip.jpeg.w, jh = clip.jpeg.h;
    if (imgCanvas.width !== jw || imgCanvas.height !== jh) { imgCanvas.width = jw; imgCanvas.height = jh; imgTex.dispose(); }
    imgCtx.drawImage(bmp, 0, 0, jw, jh);
    let pix = null;
    try { pix = imgCtx.getImageData(0, 0, jw, jh).data; } catch (e) { pix = null; }
    imgTex.needsUpdate = true;
    const uvd = new Float32Array(n * 3);
    const sx = jw / cal.w, sy = jh / cal.h, o = [0, 0, 0];
    const pos = new Float32Array(n * 3);
    const rgb = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) {
      const x = xyz[3 * i] / 100, y = xyz[3 * i + 1] / 100, z = xyz[3 * i + 2] / 100;
      pos[3 * i] = x; pos[3 * i + 1] = y; pos[3 * i + 2] = z;
      if (cal.velo_to_image && project(cal, x, y, z, o)) {
        const u = o[0] * sx, v = o[1] * sy;
        uvd[3 * i] = u; uvd[3 * i + 1] = v; uvd[3 * i + 2] = o[2];
        if (pix) {
          const p = ((Math.min(jh - 1, v | 0) * jw) + Math.min(jw - 1, u | 0)) * 4;
          rgb[3 * i] = pix[p]; rgb[3 * i + 1] = pix[p + 1]; rgb[3 * i + 2] = pix[p + 2];
        }
      }
    }
    return { ci, fi, n, pos, cls, cid, uvd, rgb, hasPix: !!pix, bmp };
  }

  function colorPoints() {
    if (!cur) return;
    const { n, pos, cls, cid, uvd, rgb, hasPix } = cur;
    const tmp = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      let r, g, b;
      if (state.mode === 'camera') {
        if (uvd[3 * i + 2] > 0 && hasPix) { r = LIFT[rgb[3 * i]]; g = LIFT[rgb[3 * i + 1]]; b = LIFT[rgb[3 * i + 2]]; }
        else { heightColor(pos[3 * i + 2], tmp); r = tmp[0] * tmp[0] * 0.55; g = tmp[1] * tmp[1] * 0.55; b = tmp[2] * tmp[2] * 0.55; }
      } else if (state.mode === 'class') {
        const c = cls[i];
        const col = c === 0 ? L_GROUND : c === 1 ? L_NOISE : L_PAL[(cid[i] === 255 ? 0 : cid[i]) % L_PAL.length];
        r = col[0]; g = col[1]; b = col[2];
      } else {
        heightColor(pos[3 * i + 2], tmp); r = tmp[0] * tmp[0]; g = tmp[1] * tmp[1]; b = tmp[2] * tmp[2];
      }
      colArr[3 * i] = r; colArr[3 * i + 1] = g; colArr[3 * i + 2] = b;
    }
    pgeo.attributes.color.needsUpdate = true;
  }

  function boxCorners(bx) {
    const [cx, cy, cz] = bx.c, [l, w, h] = bx.e, cs = Math.cos(bx.yaw), sn = Math.sin(bx.yaw);
    const out = [];
    for (const zz of [cz - h / 2, cz + h / 2]) {
      for (const [a, b] of [[l / 2, w / 2], [-l / 2, w / 2], [-l / 2, -w / 2], [l / 2, -w / 2]]) out.push([cx + a * cs - b * sn, cy + a * sn + b * cs, zz]);
    }
    return out;
  }
  const EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];

  function updateBoxes(f) {
    const boxes = Array.isArray(f.boxes) ? f.boxes : [];
    const P = [], C = [], labels = [];
    let fillN = 0;
    for (const bx of boxes) {
      if (!bx || !bx.c || !bx.e) continue;
      const matched = !!bx.cls;
      const col = new THREE.Color(matched ? clsColor(bx.cls) : C_BOX_UNMATCHED);
      const cs = boxCorners(bx);
      for (const [a, b] of EDGES) { P.push(...cs[a], ...cs[b]); C.push(col.r, col.g, col.b, col.r, col.g, col.b); }
      if (matched) {
        let m = fillPool[fillN];
        if (!m) { m = new THREE.Mesh(unitBox, new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.16, depthWrite: false })); fillPool.push(m); fillGroup.add(m); }
        m.visible = true; m.material.color.copy(col);
        m.position.set(bx.c[0], bx.c[1], bx.c[2]);
        m.scale.set(Math.max(bx.e[0], 0.05), Math.max(bx.e[1], 0.05), Math.max(bx.e[2], 0.05));
        m.rotation.set(0, 0, bx.yaw);
        fillN++;
        const d = bx.dist != null ? bx.dist : bx.r;
        labels.push({ pos: new THREE.Vector3(bx.c[0], bx.c[1], bx.c[2] + bx.e[2] / 2 + 0.25), text: `${bx.cls} ${d != null ? d.toFixed(1) + ' m' : ''}`, color: clsColor(bx.cls) });
      }
    }
    for (let i = fillN; i < fillPool.length; i++) fillPool[i].visible = false;
    const g = boxLines.geometry;
    g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute(C, 3));
    g.computeBoundingSphere();
    activeLabels = labels.concat(ringLabels);
    syncLabelDom();
  }

  // ---------- camera overlay (2D) ----------
  function drawOverlay() {
    const wrap = $('cam-wrap');
    const cw = wrap.clientWidth, ch = wrap.clientHeight;
    if (!cw || !ch) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.round(cw * dpr), H = Math.round(ch * dpr);
    if (overlay.width !== W || overlay.height !== H) { overlay.width = W; overlay.height = H; }
    octx.fillStyle = '#0b0d12'; octx.fillRect(0, 0, W, H);
    if (!cur) return;
    const clip = clips[cur.ci], f = clip.frames[cur.fi], cal = clip.calib;
    octx.drawImage(cur.bmp, 0, 0, W, H);
    const kx = W / clip.jpeg.w, ky = H / clip.jpeg.h;
    if (state.showDots) {
      const tmp = [0, 0, 0];
      const rad = Math.max(1.2, Math.min(2.6, 1.6 * (W / 900)));
      for (let i = 0; i < cur.n; i++) {
        const d = cur.uvd[3 * i + 2];
        if (d <= 0) continue;
        turbo(1 - clamp01((d - 3) / 47), tmp);
        octx.fillStyle = `rgb(${(tmp[0] * 255) | 0},${(tmp[1] * 255) | 0},${(tmp[2] * 255) | 0})`;
        octx.fillRect(cur.uvd[3 * i] * kx - rad / 2, cur.uvd[3 * i + 1] * ky - rad / 2, rad, rad);
      }
    }
    const ox = W / cal.w, oy = H / cal.h;
    const fs = Math.round(Math.max(cw < 500 ? 7.5 : 10, Math.min(14, cw / 60)) * dpr);
    octx.font = `600 ${fs}px Inter, system-ui, sans-serif`;
    octx.textBaseline = 'top';
    for (const d of (Array.isArray(f.dets) ? f.dets : [])) {
      if (!d || !d.xyxy) continue;
      const [x1, y1, x2, y2] = d.xyxy;
      const col = clsColor(d.cls);
      octx.lineWidth = Math.max(1.5, 2 * dpr * Math.min(1, cw / 600)); octx.strokeStyle = col;
      octx.strokeRect(x1 * ox, y1 * oy, (x2 - x1) * ox, (y2 - y1) * oy);
      const t = `${d.cls} ${d.dist != null ? d.dist.toFixed(1) + ' m' : 'no pts'}`;
      const tw = octx.measureText(t).width + 8 * dpr, th = fs + 6 * dpr;
      let ty = y1 * oy - th; if (ty < 0) ty = y1 * oy;
      octx.fillStyle = 'rgba(11,13,18,0.82)'; octx.fillRect(x1 * ox, ty, tw, th);
      octx.fillStyle = col; octx.fillRect(x1 * ox, ty, 3 * dpr, th);
      octx.fillStyle = '#f1f3f6'; octx.fillText(t, x1 * ox + 5 * dpr, ty + 3 * dpr);
    }
  }

  // ---------- stats ----------
  const STAGES = [['ground', 'Ground'], ['cluster', 'Clustering'], ['project', 'Projection'], ['yolo', 'YOLO'], ['distance', 'Distances'], ['costgrid', 'Cost grid'], ['total', 'Total']];
  const clipMeans = new Map();
  function meansFor(ci) {
    if (clipMeans.has(ci)) return clipMeans.get(ci);
    const m = {};
    for (const [k] of [...STAGES, ['icp']]) {
      const v = clips[ci].frames.map((f) => f.ms && f.ms[k]).filter((x) => typeof x === 'number');
      m[k] = v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
    }
    clipMeans.set(ci, m); return m;
  }
  const nf = new Intl.NumberFormat('en-US');
  function updateStats(f, ci) {
    const c = f.counts || {};
    const items = [['Points', c.points], ['Ground', c.ground], ['Shown live', c.exported], ['Clusters', c.clusters], ['Detections', c.dets], ['With distance', c.dets_with_dist]];
    const dl = $('counts'); dl.innerHTML = '';
    for (const [k, v] of items) {
      const d = document.createElement('div');
      const dt = document.createElement('dt'); dt.textContent = k;
      const dd = document.createElement('dd'); dd.textContent = v != null ? nf.format(v) : '-';
      d.append(dt, dd); dl.append(d);
    }
    const clip = clips[ci], icp = clip.icp, mean = meansFor(ci);
    let poseTxt = '';
    if (hasWorld(clip)) {
      const r = rt[ci], p = r.poses[state.fi], p0 = r.poses[0];
      const dist = new THREE.Vector3().setFromMatrixPosition(p).distanceTo(new THREE.Vector3().setFromMatrixPosition(p0));
      if (clip.pose_source) {
        poseTxt = `Pose: ${clip.pose_source}. ${dist.toFixed(1)} m from the clip start.`;
        if (icp && icp.end_offset_vs_oxts_m != null) poseTxt += ` The ICP-only chain drifted ${icp.end_offset_vs_oxts_m} m / ${icp.end_offset_vs_oxts_deg}° from GPS over ${icp.path_m} m.`;
      } else {
        poseTxt = `Pose: OXTS GPS/IMU refined by point-to-plane ICP (${f.pose_src || 'n/a'} this frame). ${dist.toFixed(1)} m from the clip start.`;
        if (icp && icp.steps) poseTxt += ` ICP correction to OXTS per step: median ${icp.corr_cm_median} cm / ${icp.corr_deg_median}°, ${icp.accepted} of ${icp.steps} accepted.`;
      }
      if (f.ms && f.ms.icp != null) poseTxt += ` ICP ${f.ms.icp.toFixed(0)} ms (export only).`;
      poseTxt += ` Map: ${nf.format(Math.min(f.mo | 0, r.mapHi))} points revealed${r.mapStride > 1 ? ` (every ${r.mapStride}th shown on this device)` : ''}.`;
    }
    $('pose').textContent = poseTxt;
    const gz = gzOf(clip);
    rings.position.z = gz - GROUND_Z; for (const L of ringLabels) L.pos.z = gz;
    if (clip.ego_size === null) ego.visible = false;
    else { const es = clip.ego_size || [4.6, 1.8, 1.5]; ego.visible = true; ego.scale.set(es[0] / 4.6, es[1] / 1.8, es[2] / 1.5); ego.position.set(clip.ego_size ? 0 : -0.3, 0, gz + es[2] / 2); }
    const ms = f.ms || {};
    const tot = ms.total || 1;
    const tb = $('timing').tBodies[0]; tb.innerHTML = '';
    for (const [k, name] of STAGES) {
      if (ms[k] == null && mean[k] == null) continue;
      const tr = document.createElement('tr'); if (k === 'total') tr.className = 'total';
      const td0 = document.createElement('td'); td0.textContent = name;
      const td1 = document.createElement('td'); td1.className = 'num'; td1.textContent = ms[k] != null ? ms[k].toFixed(1) : '-';
      const td2 = document.createElement('td'); td2.className = 'num muted'; td2.textContent = mean[k] != null ? mean[k].toFixed(1) : '-';
      const td3 = document.createElement('td');
      if (k !== 'total' && ms[k] != null) { const b = document.createElement('div'); b.className = 'b'; b.style.width = Math.max(1, (ms[k] / tot) * 100).toFixed(1) + '%'; td3.append(b); }
      tr.append(td0, td1, td2, td3); tb.append(tr);
    }
    const yolo = manifest.params && manifest.params.yolo;
    $('timing-note').textContent = yolo ? '(YOLO ' + String(yolo).replace(/\.pt/, '') + ')' : '';
    const ul = $('dets'); ul.innerHTML = '';
    const dets = Array.isArray(f.dets) ? f.dets.slice().sort((a, b) => (a.dist ?? 1e9) - (b.dist ?? 1e9)) : [];
    if (!dets.length) { const li = document.createElement('li'); li.className = 'empty'; li.textContent = 'No detections in this frame.'; ul.append(li); }
    for (const d of dets) {
      const li = document.createElement('li');
      const sw = document.createElement('i'); sw.style.background = clsColor(d.cls);
      const t = document.createElement('span'); t.textContent = `${d.cls} ${(d.conf * 100).toFixed(0)}%`;
      const ds = document.createElement('span'); ds.className = 'd'; ds.textContent = d.dist != null ? d.dist.toFixed(1) + ' m' : 'no LiDAR points';
      li.append(sw, t, ds); ul.append(li);
    }
  }

  function updateLegend() {
    const L = $('legend');
    const world = state.space === 'world' && hasWorld(clips[state.ci]);
    const items = state.mode === 'class'
      ? [['#4b5262', 'Ground'], ['#a3acba', 'Unclustered'], ['#ffb020', 'Clusters']]
      : state.mode === 'height'
        ? [['#29386b', 'Low'], ['#8cd9bf', ''], ['#f5ed9e', 'High']]
        : [['#9aa3b2', 'Camera colour where seen by the camera']];
    if (world) items.push(['#4cb3ff', 'Trajectory'], ['#5a6372', 'Map: older points dimmer']);
    const boxes = [['#ffb020', 'Car / truck'], ['#ff5fa2', 'Person'], ['#c792ff', 'Cyclist'], [C_BOX_UNMATCHED, 'Cluster, no detection']];
    L.innerHTML = '';
    for (const [c, t] of items) addLegend(L, c, t, true);
    for (const [c, t] of boxes) addLegend(L, c, t, false);
  }
  function addLegend(L, c, t, isMode) {
    const s = document.createElement('span'); if (isMode) s.className = 'lm';
    const i = document.createElement('i'); i.style.background = c; s.append(i);
    if (t) s.append(document.createTextNode(t));
    L.append(s);
  }

  // ---------- ego pose + follow camera ----------
  const IDENT = new THREE.Matrix4();
  const targetPose = { pos: new THREE.Vector3(), quat: new THREE.Quaternion() };
  const smooth = { pos: new THREE.Vector3(), quat: new THREE.Quaternion(), yaw: 0, init: false };
  const smoothMat = new THREE.Matrix4();
  const ONE = new THREE.Vector3(1, 1, 1);
  function currentPose() {
    const clip = clips[state.ci];
    return state.space === 'world' && hasWorld(clip) ? rt[state.ci].poses[state.fi] : IDENT;
  }
  function yawOf(q) { const v = new THREE.Vector3(1, 0, 0).applyQuaternion(q); return Math.atan2(v.y, v.x); }
  function setEgoPose(snap) {
    const M = currentPose();
    egoGroup.matrix.copy(M);
    egoGroup.matrixWorldNeedsUpdate = true;
    const s = new THREE.Vector3();
    M.decompose(targetPose.pos, targetPose.quat, s);
    if (snap || !smooth.init || smooth.pos.distanceTo(targetPose.pos) > 12) {
      // keep the camera's offset when jumping
      const d = targetPose.pos.clone().sub(smooth.pos);
      if (smooth.init && state.view !== 'free') { camera.position.add(d); controls.target.add(d); }
      smooth.pos.copy(targetPose.pos); smooth.quat.copy(targetPose.quat); smooth.yaw = yawOf(smooth.quat); smooth.init = true;
    }
    const p = new THREE.Vector3().setFromMatrixPosition(M);
    grid.position.set(Math.round(p.x / 5) * 5, Math.round(p.y / 5) * 5, p.z + gzOf(clips[state.ci]) - 0.03);
  }
  function viewTarget(name) {
    smoothMat.compose(smooth.pos, smooth.quat, ONE);
    const at = (x, y, z) => new THREE.Vector3(x, y, z).applyMatrix4(smoothMat);
    if (name === 'top') {
      const t = at(14, 0, 0);
      const fwd = new THREE.Vector3(1, 0, 0).applyQuaternion(smooth.quat); fwd.z = 0; fwd.normalize();
      return { p: t.clone().addScaledVector(fwd, -0.05).add(new THREE.Vector3(0, 0, 62)), t, f: 55 };
    }
    if (name === 'driver' && camLocal) {
      const p = camLocal.pos.clone().applyMatrix4(smoothMat);
      const t = camLocal.pos.clone().addScaledVector(camLocal.fwd, 20).applyMatrix4(smoothMat);
      return { p, t, f: driverFov() };
    }
    // chase: behind, left and above, looking ahead; offsets in the ego frame but height in world z
    const p = at(-11, -4, 0); p.z = smooth.pos.z + 7;
    const t = at(13, 0, 0); t.z = smooth.pos.z - 1.2;
    return { p, t, f: 55 };
  }
  function driverFov() {
    if (!camLocal) return 55;
    const a = camera.aspect || 1;
    const vFromH = 2 * Math.atan(Math.tan(camLocal.fovH * Math.PI / 360) / a) * 180 / Math.PI;
    return Math.max(camLocal.fovV, vFromH) * 1.02;
  }
  const anim = { t0: 0, dur: 0, name: 'chase', fromP: new THREE.Vector3(), fromT: new THREE.Vector3(), fromF: 55 };
  function applyViewVisibility() {
    const drv = state.view === 'driver';
    imgMat.opacity = drv ? 0.55 : 0.85;
    pmat.size = drv ? 0.05 : 0.1;
    ego.visible = !drv; axes.visible = !drv;
    const fl = frustum.getObjectByName('frustumlines'); if (fl) fl.visible = !drv;
  }
  function setView(name, instant) {
    state.view = name;
    document.querySelectorAll('[data-view]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === name)));
    applyViewVisibility();
    if (name === 'free') { anim.dur = 0; if (camera.fov !== 55) { camera.fov = 55; camera.updateProjectionMatrix(); } return; }
    const v = viewTarget(name);
    if (instant || reduceMotion) {
      camera.position.copy(v.p); controls.target.copy(v.t); camera.fov = v.f; camera.updateProjectionMatrix(); anim.dur = 0; return;
    }
    anim.name = name;
    anim.fromP.copy(camera.position).sub(smooth.pos); anim.fromT.copy(controls.target).sub(smooth.pos); anim.fromF = camera.fov;
    anim.t0 = performance.now(); anim.dur = 750;
  }
  const prevSmooth = { pos: new THREE.Vector3(), yaw: 0 };
  const zAxis = new THREE.Vector3(0, 0, 1);
  function followTick(now, dt) {
    prevSmooth.pos.copy(smooth.pos); prevSmooth.yaw = smooth.yaw;
    const a = reduceMotion ? 1 : 1 - Math.exp(-dt * 7);
    smooth.pos.lerp(targetPose.pos, a);
    smooth.quat.slerp(targetPose.quat, a);
    smooth.yaw = yawOf(smooth.quat);
    if (anim.dur) {
      let t = (now - anim.t0) / anim.dur; if (t >= 1) { t = 1; anim.dur = 0; }
      const e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      const v = viewTarget(anim.name);
      camera.position.copy(smooth.pos).add(anim.fromP.clone().lerp(v.p.clone().sub(smooth.pos), e));
      controls.target.copy(smooth.pos).add(anim.fromT.clone().lerp(v.t.clone().sub(smooth.pos), e));
      camera.fov = anim.fromF + (v.f - anim.fromF) * e; camera.updateProjectionMatrix();
      return;
    }
    if (state.view === 'driver') {
      const v = viewTarget('driver');
      camera.position.copy(v.p); controls.target.copy(v.t);
      return;
    }
    if (state.view === 'free') return;
    const d = smooth.pos.clone().sub(prevSmooth.pos);
    camera.position.add(d); controls.target.add(d);
    if (state.view === 'chase') {
      let dy = smooth.yaw - prevSmooth.yaw;
      if (dy > Math.PI) dy -= 2 * Math.PI; if (dy < -Math.PI) dy += 2 * Math.PI;
      if (Math.abs(dy) > 1e-6) {
        camera.position.sub(smooth.pos).applyAxisAngle(zAxis, dy).add(smooth.pos);
        controls.target.sub(smooth.pos).applyAxisAngle(zAxis, dy).add(smooth.pos);
      }
    }
  }
  controls.addEventListener('start', () => {
    anim.dur = 0;
    if (state.view === 'driver') setView('free', true);
  });

  function applySpace() {
    const world = state.space === 'world' && hasWorld(clips[state.ci]);
    if (world) ensureMap(state.ci);
    rt.forEach((r, i) => {
      if (r.map) r.map.visible = world && i === state.ci;
      r.trail.visible = world && i === state.ci;
    });
    setEgoPose(false);
    updateLegend();
  }

  // ---------- show a frame ----------
  async function showFrame(ci, fi) {
    const clip = clips[ci];
    fi = Math.max(0, Math.min(clip.frames.length - 1, fi | 0));
    state.ci = ci; state.fi = fi;
    slider.value = String(fi);
    frameLabel.textContent = `${fi + 1} / ${clip.frames.length}`;
    const my = ++token;
    const f = clip.frames[fi];
    let chunk, bmp;
    try {
      chunk = await loadChunk(ci, f.chunk);
      bmp = await getBitmap(ci, fi);
    } catch (e) { console.warn(e); fail('Could not load frame data: ' + e.message); return; }
    if (my !== token) return;
    cur = decodeFrame(ci, fi, chunk, bmp);
    posArr.set(cur.pos);
    pgeo.attributes.position.needsUpdate = true;
    pgeo.setDrawRange(0, cur.n);
    colorPoints();
    updateBoxes(f);
    setEgoPose(false);
    const r = rt[ci];
    r.trail.geometry.setDrawRange(0, fi + 1);
    updateMapRange();
    drawOverlay();
    updateStats(f, ci);
    $('subtitle').textContent = `${clip.label || clip.drive}: frame ${f.i}, ${clip.fps ? clip.fps + ' Hz at 1x' : ''}. ${state.space === 'world' ? 'World frame: scans stitched along the trajectory.' : 'Sensor frame.'}`;
  }

  // ---------- layout ----------
  function resize() {
    const w = view.clientWidth, h = view.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    if (state.view === 'driver' && !anim.dur) camera.fov = driverFov();
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(view);
  new ResizeObserver(() => drawOverlay()).observe($('cam-wrap'));

  // ---------- playback / render loop ----------
  let acc = 0, last = performance.now(), busy = false, running = false;
  function setPlaying(p) {
    state.playing = p;
    icoPlay.style.display = p ? 'none' : ''; icoPause.style.display = p ? '' : 'none';
    btnPlay.setAttribute('aria-label', p ? 'Pause' : 'Play');
    acc = 0;
  }
  function tick(now) {
    if (document.hidden) { running = false; return; } // resumes on visibilitychange
    const dt = Math.min(0.25, (now - last) / 1000); last = now;
    if (state.playing && !busy) {
      const clip = clips[state.ci];
      acc += dt * (clip.fps || 5) * parseFloat(speedSel.value || '1');
      if (acc >= 1) {
        acc = Math.min(acc - 1, 1);
        const next = (state.fi + 1) % clip.frames.length;
        if (chunkDone.has(state.ci + ':' + clip.frames[next].chunk)) {
          busy = true;
          if (next === 0) smooth.init = false; // loop back: snap instead of flying across the map
          showFrame(state.ci, next).finally(() => { busy = false; });
        }
      }
    }
    followTick(now, dt);
    controls.update();
    placeLabels();
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }
  function startLoop() { if (!running) { running = true; last = performance.now(); requestAnimationFrame(tick); } }
  document.addEventListener('visibilitychange', () => { if (!document.hidden) startLoop(); });

  // ---------- wire UI ----------
  clips.forEach((c, i) => { const o = document.createElement('option'); o.value = String(i); o.textContent = `${c.label || c.drive} (${c.frames.length} frames)`; clipSel.append(o); });
  clipSel.addEventListener('change', async () => {
    const ci = parseInt(clipSel.value, 10) || 0;
    slider.max = String(clips[ci].frames.length - 1);
    state.ci = ci; state.fi = 0;
    buildFrustum(clips[ci]);
    applySpace();
    smooth.init = false;
    await showFrame(ci, 0);
    setEgoPose(true);
    setView(state.view === 'free' ? 'chase' : state.view, true);
  });
  slider.addEventListener('input', () => { setPlaying(false); showFrame(state.ci, parseInt(slider.value, 10) || 0); });
  btnPlay.addEventListener('click', () => setPlaying(!state.playing));
  $('btn-prev').addEventListener('click', () => { setPlaying(false); step(-1); });
  $('btn-next').addEventListener('click', () => { setPlaying(false); step(1); });
  function step(d) { const n = clips[state.ci].frames.length; showFrame(state.ci, (state.fi + d + n) % n); }
  document.querySelectorAll('input[name="cmode"]').forEach((r) => r.addEventListener('change', () => {
    state.mode = r.value; colorPoints(); updateLegend();
    rt.forEach((x, i) => { if (x.map) colorMap(i, 0, Math.ceil((clips[i].map.n | 0) / x.mapStride)); });
  }));
  document.querySelectorAll('input[name="space"]').forEach((r) => r.addEventListener('change', () => {
    state.space = r.value; applySpace();
    if (state.view !== 'free') setView(state.view);
    if (cur) showFrame(state.ci, state.fi);
  }));
  $('tg-image').addEventListener('change', (e) => { state.showImage = e.target.checked; const p = frustum.getObjectByName('imgplane'); if (p) p.visible = state.showImage; });
  $('tg-dots').addEventListener('change', (e) => { state.showDots = e.target.checked; drawOverlay(); });
  document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => setView(b.dataset.view)));
  const toggleSwap = () => { app.classList.toggle('swapped'); requestAnimationFrame(() => { resize(); drawOverlay(); }); };
  $('btn-swap').addEventListener('click', toggleSwap);
  $('cam').addEventListener('click', () => { if (landscapeQ.matches && !app.classList.contains('swapped')) toggleSwap(); });
  landscapeQ.addEventListener('change', () => { if (!landscapeQ.matches) app.classList.remove('swapped'); requestAnimationFrame(() => { resize(); drawOverlay(); }); });
  document.addEventListener('keydown', (e) => {
    const t = e.target, tag = t && t.tagName;
    if (tag === 'SELECT' || tag === 'TEXTAREA' || (tag === 'INPUT' && !['range', 'radio', 'checkbox'].includes(t.type))) return;
    if (e.key === ' ' || e.code === 'Space') {
      if (tag === 'BUTTON') return;
      e.preventDefault(); setPlaying(!state.playing);
    } else if ((e.key === 'ArrowRight' || e.key === 'ArrowLeft') && t.type !== 'range' && t.type !== 'radio') {
      e.preventDefault(); setPlaying(false); step(e.key === 'ArrowRight' ? 1 : -1);
    }
  });

  // ---------- start ----------
  updateProgress();
  slider.max = String(clips[0].frames.length - 1);
  buildFrustum(clips[0]);
  if (!hasWorld(clips[0])) { state.space = 'sensor'; const s = document.querySelector('input[name="space"][value="sensor"]'); if (s) s.checked = true; }
  applySpace();
  resize();
  setEgoPose(true);
  setView('chase', true);
  startLoop();
  loadAllInBackground(0);
  try { await showFrame(0, 0); } catch (e) { console.warn(e); }
  if (chunkDone.size < totalChunks) loadingEl.classList.add('mini');
  if (!reduceMotion) setPlaying(true);
  window.__viewer = { state, showFrame, setView, setPlaying, clips, rt, setEgoPose, chunkDone, totalChunks, camera, controls };
})().catch((e) => {
  console.error(e);
  const el = document.getElementById('loading-text');
  if (el) el.textContent = 'Viewer error: ' + (e && e.message ? e.message : e);
});
