// Layer 3b renderer page (task TASK-028). Spec: wiki concepts/layer-3b-3d-props, patterns/contracts/timeline-json.
//
// The Python side (layered_engine/render/three_runner.py) does all the planning and hands this page a *replay table*:
// per frame, the camera (position, field of view, roll) and each prop's transform, already in this page's units. The page
// only builds the scene, renders two passes per frame and reads them back:
//   prop   - the rigid prop alone, transparent background       (3d_<id>_####.png)
//   shadow - the ground's shadow alone, black with alpha = shadow strength (tinted and softened in Python)
//
// Units: x and y are pixels of the reference depth, depth is `t` (distance along the camera axis, scaled so that a point at
// distance t = f_px appears at 1:1). The whole world sits inside `world`, which is pitched about the x axis so that the
// ground's vanishing line lands on the scene's horizon row without a lens shift (so props scale about the frame centre
// exactly like the 2D planes do).
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const lve = { ready: false, error: null };
window.lve = lve;

function box(w, h, d, color, x = 0, y = 0, z = 0) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), new THREE.MeshLambertMaterial({ color }));
  m.position.set(x, y + h / 2, z);
  m.castShadow = true;
  return m;
}

// Built-in stand-ins so a scene can be tried without a model file. Base on y = 0, centred on x and z, 1 unit ~ 1 metre.
function procedural(name) {
  const g = new THREE.Group();
  if (name === 'train') {
    g.add(box(6.0, 1.3, 1.3, 0xc8553d, 0, 0.35, 0));          // body
    g.add(box(1.4, 0.5, 1.2, 0x2f2f3a, 2.2, 1.65, 0));        // cab roof
    for (let i = -2; i <= 2; i++) g.add(box(0.5, 0.4, 1.4, 0xf2e8cf, i * 1.1, 0.75, 0));   // windows (proud of the body)
    for (let i = -2; i <= 2; i++) g.add(box(0.5, 0.35, 1.5, 0x222222, i * 1.1, 0, 0));      // wheels
  } else if (name === 'box') {
    g.add(box(1, 1, 1, 0xd9a441));
  } else {
    throw new Error(`unknown built-in model ${name}`);
  }
  return g;
}

async function loadModel(spec, base) {
  if (spec.kind === 'procedural') return procedural(spec.name);
  if (spec.kind === 'glb') {
    const gltf = await new GLTFLoader().loadAsync(`${base}${encodeURIComponent(spec.file)}`);
    const root = gltf.scene;
    root.traverse(o => { if (o.isMesh) { o.castShadow = true; } });
    const holder = new THREE.Group();
    holder.add(root);
    return holder;
  }
  throw new Error(`unknown model kind ${spec.kind}`);
}

// Put the model's base centre on the origin and give it the wanted size.
function normalise(group, p) {
  const box3 = new THREE.Box3().setFromObject(group);
  const size = box3.getSize(new THREE.Vector3());
  const centre = box3.getCenter(new THREE.Vector3());
  const s = p.height_px ? p.height_px / (size.y || 1) : p.scale;
  group.children.forEach(c => c.position.set(c.position.x - centre.x, c.position.y - box3.min.y, c.position.z - centre.z));
  const wrap = new THREE.Group();
  wrap.add(group);
  wrap.scale.setScalar(s);
  const holder = new THREE.Group();
  holder.add(wrap);
  holder.userData.radius = 0.5 * Math.hypot(size.x, size.y, size.z) * s;
  return holder;
}

lve.init = async function (spec) {
  try {
    const W = spec.width, H = spec.height;
    const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, preserveDrawingBuffer: true, premultipliedAlpha: true });
    renderer.setPixelRatio(1);
    renderer.setSize(W, H, false);
    renderer.setClearColor(0x000000, 0);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    document.body.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const world = new THREE.Group();
    world.rotation.x = THREE.MathUtils.degToRad(spec.pitch_deg);
    scene.add(world);

    const ground = new THREE.Mesh(new THREE.PlaneGeometry(1e6, 1e6), new THREE.ShadowMaterial({ opacity: 1.0 }));
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = spec.ground_y;
    ground.receiveShadow = true;
    world.add(ground);

    const amb = spec.light.ambient;
    world.add(new THREE.AmbientLight(new THREE.Color(amb.color[0] / 255, amb.color[1] / 255, amb.color[2] / 255), amb.intensity));
    const key = spec.light.key;
    const sun = new THREE.DirectionalLight(new THREE.Color(key.color[0] / 255, key.color[1] / 255, key.color[2] / 255), key.intensity);
    sun.castShadow = true;
    sun.shadow.mapSize.set(spec.shadow_map, spec.shadow_map);
    sun.shadow.radius = spec.shadow_radius;
    sun.shadow.bias = -0.0005;
    world.add(sun, sun.target);
    const dir = new THREE.Vector3(...key.direction).normalize();

    const props = [];
    for (const p of spec.props) {
      const model = normalise(await loadModel(p.model, spec.model_base), p);
      world.add(model);
      props.push({ id: p.id, obj: model, frames: p.frames, radius: model.userData.radius, materials: [] });
      model.traverse(o => { if (o.isMesh) props[props.length - 1].materials.push(o.material); });
    }
    const camera = new THREE.PerspectiveCamera(50, W / H, 1, 1e7);
    lve.ctx = { W, H, renderer, scene, world, ground, sun, dir, props, camera, cams: spec.cameras };
    lve.renderer = renderer.getContext().getParameter(renderer.getContext().VERSION);
    lve.ready = true;
  } catch (e) {
    lve.error = String(e && e.stack || e);
    throw e;
  }
};

function place(c, i) {
  const { camera, W, H } = c;
  const k = c.cams[i];
  camera.fov = k.fov_deg;
  camera.aspect = W / H;
  camera.position.set(k.x, k.y, k.z);
  camera.rotation.set(0, 0, THREE.MathUtils.degToRad(k.roll_deg));
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);
}

lve.frame = function (i) {
  const c = lve.ctx;
  place(c, i);
  const centre = new THREE.Vector3();
  let radius = 1;
  for (const p of c.props) {
    const f = p.frames[i];
    p.obj.visible = !!f.visible;
    p.obj.position.set(f.x, f.y, f.z);
    p.obj.rotation.set(0, THREE.MathUtils.degToRad(f.yaw_deg), 0);
  }
  c.world.updateMatrixWorld(true);
  const shown = c.props.filter(p => p.obj.visible);
  if (shown.length) {
    const box3 = new THREE.Box3();
    shown.forEach(p => box3.expandByObject(p.obj));
    box3.getCenter(centre);
    radius = Math.max(box3.getSize(new THREE.Vector3()).length() / 2, 1);
  }
  // the shadow camera follows the props: a tight, fixed-size window keeps the shadow map sharp and the result repeatable
  c.sun.target.position.copy(centre);
  c.sun.position.copy(centre).addScaledVector(c.dir, radius * 6);
  const s = c.sun.shadow.camera;
  s.left = -radius * 2.2; s.right = radius * 2.2; s.top = radius * 2.2; s.bottom = -radius * 2.2;
  s.near = 0.1; s.far = radius * 14;
  s.updateProjectionMatrix();
  c.sun.updateMatrixWorld(true);
  c.sun.target.updateMatrixWorld(true);

  const out = { anchors: {}, depth: {} };
  // pass 1: the prop alone
  c.ground.visible = false;
  c.renderer.render(c.scene, c.camera);
  out.prop = c.renderer.domElement.toDataURL('image/png');
  // pass 2: the shadow alone (props still cast it but draw nothing, and do not hide the ground)
  c.ground.visible = true;
  for (const p of c.props) for (const m of p.materials) { m.colorWrite = false; m.depthWrite = false; }
  c.renderer.render(c.scene, c.camera);
  out.shadow = c.renderer.domElement.toDataURL('image/png');
  for (const p of c.props) for (const m of p.materials) { m.colorWrite = true; m.depthWrite = true; }
  for (const p of c.props) {
    const v = new THREE.Vector3();
    p.obj.getWorldPosition(v);
    v.project(c.camera);
    out.anchors[p.id] = [(v.x * 0.5 + 0.5) * c.W, (-v.y * 0.5 + 0.5) * c.H];
  }
  return out;
};
