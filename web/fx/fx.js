// Layer 3c renderer page (task TASK-029). Spec: wiki concepts/layer-3c-procedural-fx, patterns/rendering/shader-fx-petals-glow.
//
// Plain WebGL2, no library. layered_engine/render/fx_runner.py plans everything and hands this page a spec; the page draws
// one transparent pass per FX layer per frame and returns it as a PNG data URL:
//   petals  falling petals. STATELESS: a petal's place at time t is a closed-form function of (seed, petal id, t), computed in
//           the vertex shader from an integer hash, so frame 40 is the same picture whether it is rendered first or last,
//           and the same seed gives the same pass. Each petal has a depth_z and is projected with the multiplane camera's
//           own formula (render/camera.py plane_matrix), so petals parallax like planes at that depth.
//   glow    lamp / light passes. Python gives the page, per frame, each light's screen position, radius and strength (the
//           flicker is planned there from the seed); the page draws the soft halo and hot core.
// Colour is straight alpha out (the canvas is premultiplied; toDataURL un-premultiplies). Glow is a light-coloured veil
// (alpha = strength) so that it composites with a plain "over" like every other pass.
'use strict';

const lve = { ready: false, error: null };
window.lve = lve;

const PETAL_VS = `#version 300 es
precision highp float;
precision highp int;
uniform vec2 uSize;        // frame width, height in px
uniform vec2 uCtr;         // frame centre in pixel-index coordinates
uniform float uZref;
uniform vec4 uCam;         // cam_x, cam_y, cam_z, zoom
uniform float uRoll;       // radians
uniform float uT;          // seconds since the first frame of the shot
uniform uint uSeed;
uniform int uTotal;
uniform vec4 uDomain;      // x0, y0, w, h of the region (plane px) petals live in; it wraps
uniform vec2 uDepth;       // nearest, farthest depth_z
uniform vec2 uSizeR;       // petal length px at the reference depth
uniform vec2 uFallR;       // px/s at the reference depth
uniform vec2 uSwayR;       // sideways sway amplitude px
uniform float uWind;       // px/s, sign = direction
uniform float uFlutter;    // 0 = petals keep their pose, 1 = they spin and tumble
uniform vec3 uPal[6];
uniform int uPalN;
out vec2 vUV;
out float vLight;
flat out vec3 vColor;

uint pcg(uint v) {
  uint s = v * 747796405u + 2891336053u;
  uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
float rnd(uint id, uint k) {                       // [0, 1), exact in float
  uint h = pcg(uSeed ^ pcg(id * 2654435761u + k * 40503u + 1u));
  return float(h >> 8u) / 16777216.0;
}

void main() {
  uint id = uint(gl_InstanceID);
  float u = (float(id) + rnd(id, 0u)) / float(uTotal);
  float z = mix(uDepth.y, uDepth.x, u);            // far petals first: drawing order is depth order
  float kz = uZref / z;                            // how big / fast a real petal looks at this depth
  float sz = mix(uSizeR.x, uSizeR.y, rnd(id, 1u)) * kz;
  float fall = mix(uFallR.x, uFallR.y, rnd(id, 2u)) * kz;
  float swayA = mix(uSwayR.x, uSwayR.y, rnd(id, 3u)) * kz;
  float swayHz = mix(0.25, 0.7, rnd(id, 4u));
  float phase = rnd(id, 5u) * 6.2831853;
  float spin = (rnd(id, 6u) - 0.5) * 3.0 * uFlutter;
  float flipHz = mix(0.4, 1.2, rnd(id, 7u));
  float x0 = uDomain.x + rnd(id, 8u) * uDomain.z;
  float y0 = uDomain.y + rnd(id, 9u) * uDomain.w;
  int ci = int(floor(rnd(id, 10u) * float(uPalN)));
  vColor = uPal[min(ci, uPalN - 1)] * (0.9 + 0.2 * rnd(id, 11u));

  float t = uT;
  float x = uDomain.x + mod(x0 - uDomain.x + uWind * kz * t + swayA * sin(6.2831853 * swayHz * t + phase), uDomain.z);
  float y = uDomain.y + mod(y0 - uDomain.y + fall * t, uDomain.w);

  float flip = cos(6.2831853 * flipHz * t + phase);
  float fx = mix(1.0, mix(0.3, 1.0, abs(flip)), uFlutter);   // a tumbling petal is sometimes edge-on
  vLight = mix(0.75, 0.5 + 0.5 * flip, uFlutter);
  float ang = phase + spin * t;
  vec2 corner = vec2(float(gl_VertexID & 1) * 2.0 - 1.0, float(gl_VertexID >> 1) * 2.0 - 1.0);
  vUV = corner;
  vec2 loc = vec2(corner.x * fx * 0.72, corner.y) * (sz * 0.5);
  float ca = cos(ang), sa = sin(ang);
  vec2 p = vec2(x, y) + vec2(ca * loc.x - sa * loc.y, sa * loc.x + ca * loc.y);

  // the multiplane camera: render/camera.py plane_matrix with a zero plane offset
  float den = z - uCam.z;
  float s = uCam.w * z / den;
  vec2 shift = uCam.xy * uCam.w * uZref / den;
  vec2 q = s * (p - uCtr) - shift;
  float c = cos(uRoll), sn = sin(uRoll);
  vec2 scr = vec2(c * q.x - sn * q.y, sn * q.x + c * q.y) + uCtr;
  gl_Position = vec4((scr.x + 0.5) / uSize.x * 2.0 - 1.0, 1.0 - (scr.y + 0.5) / uSize.y * 2.0, 0.0, 1.0);
}`;

const PETAL_FS = `#version 300 es
precision highp float;
uniform float uOpacity;
in vec2 vUV;
in float vLight;
flat in vec3 vColor;
out vec4 outColor;
void main() {
  vec2 q = vUV;                                    // long axis along y, tip at y = +1
  float half_w = 0.62 * (1.0 - 0.38 * max(q.y, 0.0));
  float d = length(vec2(q.x / half_w, q.y / 0.95)) - 1.0;
  d += 0.32 * (1.0 - smoothstep(0.0, 0.2, abs(q.x))) * smoothstep(0.5, 0.95, q.y);   // the notch at the tip
  float aa = max(fwidth(d), 1e-4);
  float a = 1.0 - smoothstep(-aa, aa, d);
  vec3 col = vColor * (0.7 + 0.3 * vLight) * (1.0 - 0.16 * abs(q.x));
  col += 0.10 * smoothstep(-0.2, 0.7, q.y) * (1.0 - vColor);                          // paler towards the tip
  a *= uOpacity;
  outColor = vec4(col * a, a);
}`;

const FULL_VS = `#version 300 es
void main() {
  vec2 p = vec2(float(gl_VertexID & 1) * 2.0 - 1.0, float(gl_VertexID >> 1) * 2.0 - 1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const GLOW_FS = `#version 300 es
precision highp float;
uniform vec2 uSize;
uniform int uN;
uniform vec4 uL[16];       // screen x, y (pixel index), radius px, strength
uniform vec3 uC[16];       // colour 0..1
out vec4 outColor;
void main() {
  vec2 px = vec2(gl_FragCoord.x - 0.5, uSize.y - gl_FragCoord.y - 0.5);
  vec3 acc = vec3(0.0);
  float alpha = 0.0;
  for (int i = 0; i < 16; i++) {
    if (i >= uN) break;
    vec2 dl = px - uL[i].xy;
    float d2 = dot(dl, dl) / (uL[i].z * uL[i].z);
    float halo = exp(-d2 * 2.4);
    float core = exp(-d2 * 30.0);
    float k = uL[i].w;
    float a = clamp(k * (0.62 * halo + 0.95 * core), 0.0, 1.0);
    vec3 c = mix(uC[i], vec3(1.0), clamp(core * k, 0.0, 1.0) * 0.75);                 // the hot centre goes white
    acc = c * a + acc * (1.0 - a);
    alpha = a + alpha * (1.0 - a);
  }
  outColor = vec4(acc, alpha);
}`;

function compile(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error('shader: ' + gl.getShaderInfoLog(sh));
  return sh;
}

function program(gl, vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('link: ' + gl.getProgramInfoLog(p));
  const u = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const info = gl.getActiveUniform(p, i);
    const name = info.name.replace(/\[0\]$/, '');
    u[name] = gl.getUniformLocation(p, info.name);
  }
  return { p, u };
}

lve.init = function (spec) {
  try {
    const W = spec.width, H = spec.height;
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    document.body.appendChild(canvas);
    const gl = canvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error('WebGL2 context could not be created');
    const petal = program(gl, PETAL_VS, PETAL_FS);
    const glow = program(gl, FULL_VS, GLOW_FS);
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.viewport(0, 0, W, H);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);          // premultiplied "over"
    gl.disable(gl.DEPTH_TEST);
    lve.ctx = { W, H, gl, canvas, petal, glow, spec };
    lve.renderer = gl.getParameter(gl.VERSION);
    lve.ready = true;
  } catch (e) {
    lve.error = String(e && e.stack || e);
    throw e;
  }
};

function drawPetals(c, layer, i) {
  const { gl, spec, petal } = c;
  const cam = spec.cameras[i];
  const u = petal.u;
  gl.useProgram(petal.p);
  gl.uniform2f(u.uSize, c.W, c.H);
  gl.uniform2f(u.uCtr, (c.W - 1) / 2, (c.H - 1) / 2);
  gl.uniform1f(u.uZref, spec.z_ref);
  gl.uniform4f(u.uCam, cam.cam_x, cam.cam_y, cam.cam_z, cam.zoom);
  gl.uniform1f(u.uRoll, cam.roll_deg * Math.PI / 180);
  gl.uniform1f(u.uT, i / spec.fps);
  gl.uniform1ui(u.uSeed, layer.seed >>> 0);
  gl.uniform1i(u.uTotal, layer.total);
  gl.uniform4f(u.uDomain, layer.domain[0], layer.domain[1], layer.domain[2], layer.domain[3]);
  gl.uniform2f(u.uDepth, layer.depth[0], layer.depth[1]);
  gl.uniform2f(u.uSizeR, layer.size[0], layer.size[1]);
  gl.uniform2f(u.uFallR, layer.fall[0], layer.fall[1]);
  gl.uniform2f(u.uSwayR, layer.sway[0], layer.sway[1]);
  gl.uniform1f(u.uWind, layer.wind);
  gl.uniform1f(u.uFlutter, layer.flutter);
  const pal = new Float32Array(18);
  layer.palette.forEach((col, k) => { pal[k * 3] = col[0] / 255; pal[k * 3 + 1] = col[1] / 255; pal[k * 3 + 2] = col[2] / 255; });
  gl.uniform3fv(u.uPal, pal);
  gl.uniform1i(u.uPalN, layer.palette.length);
  gl.uniform1f(petal.u.uOpacity, layer.opacity);
  gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, layer.total);
}

function drawGlow(c, layer, i) {
  const { gl, glow } = c;
  const lights = layer.frames[i];
  const u = glow.u;
  gl.useProgram(glow.p);
  gl.uniform2f(u.uSize, c.W, c.H);
  const L = new Float32Array(64), C = new Float32Array(48);
  lights.forEach((l, k) => {
    L.set([l.x, l.y, Math.max(l.r, 0.5), l.k], k * 4);
    C.set([l.color[0] / 255, l.color[1] / 255, l.color[2] / 255], k * 3);
  });
  gl.uniform1i(u.uN, lights.length);
  gl.uniform4fv(u.uL, L);
  gl.uniform3fv(u.uC, C);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

lve.frame = function (i) {
  const c = lve.ctx;
  const out = { layers: {} };
  for (const layer of c.spec.layers) {
    c.gl.clearColor(0, 0, 0, 0);
    c.gl.clear(c.gl.COLOR_BUFFER_BIT);
    if (layer.kind === 'petals') drawPetals(c, layer, i);
    else if (layer.kind === 'glow') drawGlow(c, layer, i);
    out.layers[layer.id] = c.canvas.toDataURL('image/png');
  }
  return out;
};
