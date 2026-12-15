// Browser preview of an articulated character. Same maths as layered_engine/render/articulated.py and motion/spline.py.
(function () {
  "use strict";
  const R = window.RIG;
  const canvas = document.getElementById("stage");
  const ctx = canvas.getContext("2d");
  canvas.width = R.size[0]; canvas.height = R.size[1];
  document.getElementById("fps").textContent = R.fps;
  const scrub = document.getElementById("scrub");
  scrub.max = R.durationFrames - 1;

  // ---- splines: cubic Hermite with one tangent per key, so velocity is continuous at every key ----
  function tangents(keys, interp) {
    const n = keys.length, m = new Array(n).fill(0);
    if (interp === "cubic-bezier") return keys.map(k => k.t);
    if (n < 2) return m;
    m[0] = (keys[1].v - keys[0].v) / (keys[1].f - keys[0].f);
    m[n - 1] = (keys[n - 1].v - keys[n - 2].v) / (keys[n - 1].f - keys[n - 2].f);
    for (let i = 1; i < n - 1; i++) m[i] = (keys[i + 1].v - keys[i - 1].v) / (keys[i + 1].f - keys[i - 1].f);
    return m;
  }
  const cache = new Map();
  function evaluate(name, frame) {
    const ch = R.channels[name], keys = ch.keys;
    if (keys.length === 1) return keys[0].v;
    if (!cache.has(name)) cache.set(name, tangents(keys, ch.interpolation));
    const m = cache.get(name);
    let at = Math.min(Math.max(frame, keys[0].f), keys[keys.length - 1].f);
    for (const [a, b] of ch.hold_frames || []) if (frame >= a && frame <= b) at = a;
    let i = 0;
    while (i < keys.length - 2 && keys[i + 1].f <= at) i++;
    const h = keys[i + 1].f - keys[i].f, s = (at - keys[i].f) / h, s2 = s * s, s3 = s2 * s;
    return (2 * s3 - 3 * s2 + 1) * keys[i].v + (s3 - 2 * s2 + s) * h * m[i]
         + (-2 * s3 + 3 * s2) * keys[i + 1].v + (s3 - s2) * h * m[i + 1];
  }
  const wrap180 = d => ((d + 180) % 360 + 360) % 360 - 180;

  // ---- kinematics: matrices as [a, b, c, d, e, f] (canvas order: x' = a x + c y + e, y' = b x + d y + f) ----
  const mul = (p, q) => [p[0] * q[0] + p[2] * q[1], p[1] * q[0] + p[3] * q[1],
                         p[0] * q[2] + p[2] * q[3], p[1] * q[2] + p[3] * q[3],
                         p[0] * q[4] + p[2] * q[5] + p[4], p[1] * q[4] + p[3] * q[5] + p[5]];
  function rotAbout(pivot, deg) {
    const c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180);
    return [c, s, -s, c, pivot[0] - c * pivot[0] + s * pivot[1], pivot[1] - s * pivot[0] - c * pivot[1]];
  }
  function poseMatrices(frame) {
    const out = {};
    const hasRoot = R.channels.root_x && R.channels.root_y;
    const off = hasRoot ? [(evaluate("root_x", frame) - R.restRoot[0]) * R.size[0],
                           (evaluate("root_y", frame) - R.restRoot[1]) * R.size[1]] : [0, 0];
    const pending = Object.keys(R.parts);
    while (pending.length) {
      for (let k = pending.length - 1; k >= 0; k--) {
        const name = pending[k], part = R.parts[name];
        if (part.parent && !out[part.parent]) continue;
        const delta = R.channels[name] ? wrap180(evaluate(name, frame) - part.rest_angle_deg) : 0;
        const base = part.parent ? out[part.parent] : [1, 0, 0, 1, off[0], off[1]];
        out[name] = mul(base, rotAbout(part.pivot_xy, delta));
        pending.splice(k, 1);
      }
    }
    return out;
  }

  // ---- drawing ----
  const images = {};
  let loading = 0;
  function load(key, src) {
    loading++;
    const img = new Image();
    img.onload = () => { if (--loading === 0) start(); };
    img.src = src; images[key] = img;
  }
  if (R.background) load("__bg", R.background);
  for (const p of Object.keys(R.parts)) load(p, R.parts[p].file);

  const showJoints = document.getElementById("joints");
  function draw(frame) {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (images.__bg) ctx.drawImage(images.__bg, 0, 0);
    const mats = poseMatrices(frame);
    for (const p of R.zOrder) {
      ctx.setTransform(...mats[p]);
      ctx.drawImage(images[p], 0, 0);
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    if (showJoints.checked) {
      for (const p of R.zOrder) {
        const m = mats[p], [x, y] = R.parts[p].pivot_xy;
        ctx.fillStyle = "#f33";
        ctx.beginPath(); ctx.arc(m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5], 4, 0, 7); ctx.fill();
      }
    }
    document.getElementById("frame").textContent = "frame " + Math.round(frame) + " / " + (R.durationFrames - 1);
    scrub.value = Math.round(frame);
  }
  window.rigPose = poseMatrices;          // for tests: matrices of every part at a frame
  window.rigDraw = draw;

  // ---- playback: fixed 24 fps time step, frames are skipped (not slowed) on a slow machine ----
  let playing = true, startTime = 0, base = 0;
  const speed = document.getElementById("speed");
  function tick(now) {
    if (playing) {
      const f = (base + (now - startTime) / 1000 * R.fps * parseFloat(speed.value)) % R.durationFrames;
      draw(Math.floor(f));
    }
    requestAnimationFrame(tick);
  }
  document.getElementById("play").onclick = e => {
    playing = !playing; e.target.textContent = playing ? "Pause" : "Play";
    if (playing) { base = parseInt(scrub.value, 10); startTime = performance.now(); }
  };
  scrub.oninput = () => { playing = false; document.getElementById("play").textContent = "Play"; draw(parseInt(scrub.value, 10)); };
  showJoints.onchange = () => draw(parseInt(scrub.value, 10));
  function start() { startTime = performance.now(); draw(0); requestAnimationFrame(tick); }
  if (loading === 0) start();
})();
