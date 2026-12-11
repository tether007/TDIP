import * as THREE from "three";
import { INFERNO } from "./inferno.js";
import { imageTextures } from "./imageAssets.js";

/**
 * Radiometric approximation, not a validated heat-transfer solver:
 *   eps_eff  = eps * mix(0.55, 1, |cos(view angle)|)      emissivity falls off at grazing angles
 *   T_app    = eps_eff * T_obj + (1 - eps_eff) * T_ambient  reflected ambient
 *   T_sensor = tau * T_app + (1 - tau) * T_ambient          tau = exp(-k * distance)
 * T_obj = temp + gradient * (height fraction - 0.5), height measured along world Y per object.
 */

export const THERMAL_LAYER = 1;

const vertexShader = /* glsl */ `
  varying vec3 vNormalV;
  varying vec3 vViewPos;
  varying float vWorldY;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldY = wp.y;
    vec4 mv = viewMatrix * wp;
    vViewPos = mv.xyz;
    vNormalV = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * mv;
  }
`;

const fragmentShader = /* glsl */ `
  uniform float uTemp, uGrad, uEmis, uAmb, uAtm, uHmin, uHmax;
  uniform int uMode;
  uniform vec2 uRange;
  uniform sampler2D uLut;
  varying vec3 vNormalV;
  varying vec3 vViewPos;
  varying float vWorldY;
  void main() {
    vec3 n = normalize(vNormalV);
    vec3 v = normalize(-vViewPos);
    float c = abs(dot(n, v));
    float eps = clamp(uEmis, 0.0, 1.0) * mix(0.55, 1.0, c);
    float span = uHmax - uHmin;
    float h = span > 1e-3 ? clamp((vWorldY - uHmin) / span, 0.0, 1.0) : 0.5;
    float t = uTemp + uGrad * (h - 0.5);
    float ta = eps * t + (1.0 - eps) * uAmb;
    float tau = exp(-uAtm * length(vViewPos));
    float tf = tau * ta + (1.0 - tau) * uAmb;
    if (uMode == 0) {
      gl_FragColor = vec4(tf, 0.0, 0.0, 1.0);
    } else {
      float k = clamp((tf - uRange.x) / max(uRange.y - uRange.x, 1e-3), 0.0, 1.0);
      gl_FragColor = vec4(texture2D(uLut, vec2(k, 0.5)).rgb, 1.0);
    }
  }
`;

let lutTexture;
export function getLut() {
  if (!lutTexture) {
    const data = new Uint8Array(256 * 4);
    for (let i = 0; i < 256; i++) {
      data[i * 4] = INFERNO[i * 3];
      data[i * 4 + 1] = INFERNO[i * 3 + 1];
      data[i * 4 + 2] = INFERNO[i * 3 + 2];
      data[i * 4 + 3] = 255;
    }
    lutTexture = new THREE.DataTexture(data, 256, 1, THREE.RGBAFormat);
    lutTexture.minFilter = lutTexture.magFilter = THREE.LinearFilter;
    lutTexture.needsUpdate = true;
  }
  return lutTexture;
}

export function makeThermalMaterial(mode = 0) {
  return new THREE.ShaderMaterial({
    vertexShader,
    fragmentShader,
    side: THREE.DoubleSide,
    uniforms: {
      uTemp: { value: 22 },
      uGrad: { value: 0 },
      uEmis: { value: 0.9 },
      uAmb: { value: 22 },
      uAtm: { value: 0.01 },
      uHmin: { value: 0 },
      uHmax: { value: 1 },
      uMode: { value: mode },
      uRange: { value: new THREE.Vector2(0, 100) },
      uLut: { value: getLut() },
    },
  });
}

/**
 * Material for an image panel. Pixel value v in [0, 1] maps linearly to uLo..uHi degrees C, then
 * the same air attenuation as other objects is applied. The panel is treated as emissivity 1.
 * uMode 0: temperature in the red channel (render target), 1: inferno colour, 2: plain grayscale.
 */
const imageFragmentShader = /* glsl */ `
  uniform sampler2D uTex;
  uniform float uLo, uHi, uAmb, uAtm;
  uniform int uMode;
  uniform vec2 uRange;
  uniform sampler2D uLut;
  varying vec2 vUv;
  varying vec3 vViewPos;
  void main() {
    float v = texture2D(uTex, vUv).r;
    if (uMode == 2) {
      gl_FragColor = vec4(vec3(v), 1.0);
      return;
    }
    float t = mix(uLo, uHi, v);
    float tau = exp(-uAtm * length(vViewPos));
    float tf = tau * t + (1.0 - tau) * uAmb;
    if (uMode == 0) {
      gl_FragColor = vec4(tf, 0.0, 0.0, 1.0);
    } else {
      float k = clamp((tf - uRange.x) / max(uRange.y - uRange.x, 1e-3), 0.0, 1.0);
      gl_FragColor = vec4(texture2D(uLut, vec2(k, 0.5)).rgb, 1.0);
    }
  }
`;

const imageVertexShader = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vViewPos;
  void main() {
    vUv = uv;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vViewPos = mv.xyz;
    gl_Position = projectionMatrix * mv;
  }
`;

export function makeImageMaterial(mode, texture) {
  return new THREE.ShaderMaterial({
    vertexShader: imageVertexShader,
    fragmentShader: imageFragmentShader,
    side: THREE.DoubleSide,
    uniforms: {
      uTex: { value: texture },
      uLo: { value: 20 },
      uHi: { value: 60 },
      uAmb: { value: 22 },
      uAtm: { value: 0.01 },
      uMode: { value: mode },
      uRange: { value: new THREE.Vector2(0, 100) },
      uLut: { value: getLut() },
    },
  });
}

export function setImageMaterialProps(mat, obj, env, range) {
  const u = mat.uniforms;
  u.uLo.value = obj.image.lo;
  u.uHi.value = obj.image.hi;
  u.uAmb.value = env.ambient;
  u.uAtm.value = env.atm;
  if (range) u.uRange.value.set(range[0], range[1]);
}

export function setMaterialProps(mat, thermal, env, bounds, range) {
  const u = mat.uniforms;
  u.uTemp.value = thermal.temp;
  u.uGrad.value = thermal.grad;
  u.uEmis.value = thermal.emis;
  u.uAmb.value = env.ambient;
  u.uAtm.value = env.atm;
  u.uHmin.value = bounds.min.y;
  u.uHmax.value = bounds.max.y;
  if (range) u.uRange.value.set(range[0], range[1]);
}

/** Collect the simulator roots (groups tagged with userData.simId) from a scene. */
function collectRoots(scene) {
  const roots = [];
  scene.traverse((o) => {
    if (o.userData && o.userData.simId && o.userData.simKind !== "camera") roots.push(o);
  });
  return roots;
}

export function sceneTempRange(objects, env) {
  let lo = env.ambient;
  let hi = env.ambient;
  for (const o of objects) {
    if (o.kind === "camera" || !o.visible) continue;
    if (o.kind === "image") {
      lo = Math.min(lo, o.image.lo);
      hi = Math.max(hi, o.image.hi);
      continue;
    }
    const g = Math.abs(o.thermal.grad) / 2;
    lo = Math.min(lo, o.thermal.temp - g);
    hi = Math.max(hi, o.thermal.temp + g);
  }
  if (hi - lo < 4) hi = lo + 4;
  return [lo, hi];
}

export function buildThermalCamera(camObj) {
  const { width, height, hfov } = camObj.sensor;
  const aspect = width / height;
  const vfov = (2 * Math.atan(Math.tan((hfov * Math.PI) / 360) / aspect) * 180) / Math.PI;
  const cam = new THREE.PerspectiveCamera(vfov, aspect, 0.05, 300);
  cam.position.set(...camObj.position);
  cam.rotation.set(...camObj.rotation);
  cam.layers.set(THERMAL_LAYER);
  cam.updateMatrixWorld(true);
  return cam;
}

const targets = new Map(); // "w x h" -> render target
function getTarget(gl, w, h) {
  const key = `${w}x${h}`;
  let rt = targets.get(key);
  if (!rt) {
    rt = new THREE.WebGLRenderTarget(w, h, {
      type: THREE.FloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: true,
      samples: Math.min(4, gl.capabilities.maxSamples || 0),
    });
    targets.set(key, rt);
    if (targets.size > 6) {
      const first = targets.keys().next().value;
      targets.get(first).dispose();
      targets.delete(first);
    }
  }
  return rt;
}

const passMaterials = new Map(); // simId -> material (mode 0)

/**
 * Render the scene from `camObj` into a float target and return temperatures in degrees C,
 * row-major, top row first. `w`/`h` may differ from the camera's native resolution (live view).
 */
export function renderThermalFrame(gl, scene, objects, env, camObj, w, h) {
  const cam = buildThermalCamera(camObj);
  const rt = getTarget(gl, w, h);
  const byId = new Map(objects.map((o) => [o.id, o]));
  const swapped = [];

  for (const root of collectRoots(scene)) {
    const obj = byId.get(root.userData.simId);
    if (!obj || !obj.visible) continue;
    const tex = obj.kind === "image" ? imageTextures.get(obj.id) : null;
    if (obj.kind === "image" && !tex) continue;
    let mat = passMaterials.get(obj.id);
    if (!mat) {
      mat = tex ? makeImageMaterial(0, tex) : makeThermalMaterial(0);
      passMaterials.set(obj.id, mat);
    }
    if (tex) {
      setImageMaterialProps(mat, obj, env, null);
    } else {
      setMaterialProps(mat, obj.thermal, env, new THREE.Box3().setFromObject(root), null);
    }
    root.traverse((m) => {
      if (m.isMesh && m.layers.isEnabled(THERMAL_LAYER)) {
        swapped.push([m, m.material]);
        m.material = mat;
      }
    });
  }

  const prevTarget = gl.getRenderTarget();
  const prevClear = new THREE.Color();
  gl.getClearColor(prevClear);
  const prevAlpha = gl.getClearAlpha();
  const prevBg = scene.background;
  const prevAuto = gl.autoClear;
  try {
    scene.background = null;
    gl.autoClear = true;
    gl.setRenderTarget(rt);
    gl.setClearColor(new THREE.Color().setRGB(env.ambient, 0, 0, THREE.LinearSRGBColorSpace), 1);
    gl.clear(true, true, true);
    gl.render(scene, cam);
    const buf = new Float32Array(w * h * 4);
    gl.readRenderTargetPixels(rt, 0, 0, w, h, buf);
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const srcRow = (h - 1 - y) * w * 4;
      for (let x = 0; x < w; x++) out[y * w + x] = buf[srcRow + x * 4];
    }
    return out;
  } finally {
    for (const [m, orig] of swapped) m.material = orig;
    gl.setRenderTarget(prevTarget);
    gl.setClearColor(prevClear, prevAlpha);
    gl.autoClear = prevAuto;
    scene.background = prevBg;
  }
}

/** Paint a temperature frame into a canvas using the inferno LUT and auto range. */
export function paintFrame(canvas, frame, w, h) {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < frame.length; i++) {
    const v = frame[i];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(w, h);
  const span = Math.max(hi - lo, 1e-3);
  for (let i = 0; i < frame.length; i++) {
    const k = Math.min(255, Math.max(0, Math.round(((frame[i] - lo) / span) * 255)));
    img.data[i * 4] = INFERNO[k * 3];
    img.data[i * 4 + 1] = INFERNO[k * 3 + 1];
    img.data[i * 4 + 2] = INFERNO[k * 3 + 2];
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return { lo, hi, center: frame[Math.floor(h / 2) * w + Math.floor(w / 2)] };
}
