import * as THREE from "three";

export const CAMERA_PRESETS = [
  { id: "cooled640", label: "Cooled MWIR - 640x512", width: 640, height: 512, hfov: 32, netd: 20, fpn: 5, dead: 0.01, blur: 0.5, bits: 14, rmin: -20, rmax: 150 },
  { id: "uncooled640", label: "Uncooled LWIR - 640x512", width: 640, height: 512, hfov: 32, netd: 50, fpn: 30, dead: 0.05, blur: 0.7, bits: 14, rmin: -20, rmax: 150 },
  { id: "uncooled320", label: "Uncooled LWIR - 320x240", width: 320, height: 240, hfov: 45, netd: 60, fpn: 40, dead: 0.05, blur: 0.7, bits: 14, rmin: -20, rmax: 150 },
  { id: "entry160", label: "Entry-level core - 160x120", width: 160, height: 120, hfov: 57, netd: 150, fpn: 80, dead: 0.1, blur: 0.8, bits: 14, rmin: -20, rmax: 150 },
  { id: "degraded320", label: "Degraded sensor - 320x240", width: 320, height: 240, hfov: 45, netd: 600, fpn: 150, dead: 0.2, blur: 0.8, bits: 14, rmin: -20, rmax: 150 },
  { id: "stress320", label: "Stress test - 320x240", width: 320, height: 240, hfov: 45, netd: 2500, fpn: 400, dead: 1, blur: 0.8, bits: 12, rmin: -20, rmax: 150 },
];

export const RESOLUTIONS = [
  [160, 120],
  [320, 240],
  [640, 512],
];

export const MATERIAL_PRESETS = [
  { id: "wall", label: "Wall / ambient surface", temp: 22, grad: 2, emis: 0.93 },
  { id: "concrete", label: "Concrete floor", temp: 21, grad: 0, emis: 0.92 },
  { id: "skin", label: "Human skin", temp: 34, grad: 3, emis: 0.98 },
  { id: "engine", label: "Engine / motor housing", temp: 85, grad: 15, emis: 0.85 },
  { id: "pipe", label: "Hot steam pipe", temp: 80, grad: 10, emis: 0.8 },
  { id: "polished", label: "Polished metal", temp: 55, grad: 5, emis: 0.08 },
  { id: "painted", label: "Painted metal", temp: 50, grad: 5, emis: 0.9 },
  { id: "water", label: "Water tank", temp: 14, grad: 6, emis: 0.96 },
  { id: "pcb", label: "Electronics board", temp: 60, grad: 12, emis: 0.9 },
];

export const DEFAULT_ENGINE = {
  model: "skip_plus",
  iterations: "",
  selection: "auto",
  warm: false,
};

export function sensorFromPreset(id) {
  const p = CAMERA_PRESETS.find((c) => c.id === id) || CAMERA_PRESETS[4];
  const { label, ...rest } = p;
  return { ...rest, preset: p.id };
}

export function aimRotation(position, target) {
  const cam = new THREE.PerspectiveCamera();
  cam.position.set(...position);
  cam.lookAt(new THREE.Vector3(...target));
  return [cam.rotation.x, cam.rotation.y, cam.rotation.z];
}

let counter = 0;
export const newId = () => `o${Date.now().toString(36)}${(counter++).toString(36)}`;

export const PRIMITIVES = {
  box: { label: "Box", name: "Box", scale: [1, 1, 1], lift: 0.5 },
  cylinder: { label: "Cylinder", name: "Cylinder", scale: [1, 1, 1], lift: 0.5 },
  sphere: { label: "Sphere", name: "Sphere", scale: [1, 1, 1], lift: 0.5 },
  cone: { label: "Cone", name: "Cone", scale: [1, 1, 1], lift: 0.5 },
  torus: { label: "Torus", name: "Torus", scale: [1, 1, 1], lift: 0.5 },
  plane: { label: "Plane", name: "Plane", scale: [2, 2, 1], lift: 1 },
};

export function makeTarget(kind, overrides = {}) {
  const def = PRIMITIVES[kind] || { name: "Object", scale: [1, 1, 1], lift: 0 };
  return {
    id: newId(),
    kind,
    name: def.name,
    position: [0, def.lift, 0],
    rotation: [0, 0, 0],
    scale: [...def.scale],
    visible: true,
    thermal: { temp: 60, grad: 0, emis: 0.9 },
    ...overrides,
  };
}

/** Thermal image panel. `image` holds the mapping from pixel value (0..1) to degrees C. */
export function makeImagePanel({ name, width, height, widthM = 2.4, ...rest }) {
  return makeTarget("image", {
    name,
    position: [0, (widthM * height) / width / 2 + 0.02, -1.5],
    scale: [widthM, (widthM * height) / width, 1],
    image: { width, height, lo: 20, hi: 60, capture: "original", ...rest },
  });
}

export function makeCamera(overrides = {}) {
  const position = overrides.position || [0.5, 1.6, 5];
  return {
    id: newId(),
    kind: "camera",
    name: "Thermal Camera",
    position,
    rotation: aimRotation(position, [0, 0.8, -1]),
    scale: [1, 1, 1],
    visible: true,
    sensor: sensorFromPreset("degraded320"),
    engine: { ...DEFAULT_ENGINE },
    ...overrides,
  };
}

export function defaultScene() {
  const d = Math.PI / 180;
  const wall = makeTarget("plane", {
    name: "Back wall",
    position: [0, 2, -3],
    scale: [12, 4, 1],
    thermal: { temp: 22, grad: 2, emis: 0.93 },
  });
  const floor = makeTarget("plane", {
    name: "Floor",
    position: [0, 0, 0],
    rotation: [-90 * d, 0, 0],
    scale: [12, 10, 1],
    thermal: { temp: 20, grad: 0, emis: 0.92 },
  });
  const pipe = makeTarget("cylinder", {
    name: "Steam pipe",
    position: [-1.2, 1.2, -1.8],
    rotation: [0, 0, 90 * d],
    scale: [0.3, 3.4, 0.3],
    thermal: { temp: 82, grad: 14, emis: 0.8 },
  });
  const motor = makeTarget("box", {
    name: "Motor housing",
    position: [1.6, 0.45, -1.2],
    scale: [1.2, 0.9, 0.9],
    thermal: { temp: 64, grad: 14, emis: 0.85 },
  });
  const tank = makeTarget("sphere", {
    name: "Steel tank (shiny)",
    position: [-0.6, 0.6, 0.2],
    scale: [1.2, 1.2, 1.2],
    thermal: { temp: 52, grad: 6, emis: 0.25 },
  });
  const person = makeTarget("cylinder", {
    name: "Operator",
    position: [2.5, 0.85, 0.6],
    scale: [0.45, 1.7, 0.45],
    thermal: { temp: 33, grad: 3, emis: 0.98 },
  });
  return [wall, floor, pipe, motor, tank, person, makeCamera()];
}
