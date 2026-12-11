import { createCapture, createUploadJob } from "./api.js";
import { activeCamera, useStore } from "./store.js";
import { bridge } from "./sim/bridge.js";
import { buildThermalCamera, renderThermalFrame } from "./sim/thermal.js";
import { imageFiles } from "./sim/imageAssets.js";
import * as THREE from "three";

/**
 * The image panel (capture mode "original") that the active camera is aimed at, if any.
 * "Aimed at" means the panel's centre is inside the camera's field of view. When several
 * qualify, the one closest to the image centre wins.
 */
function framedImagePanel(s, cam) {
  const view = buildThermalCamera(cam);
  let best = null;
  for (const o of s.objects) {
    if (o.kind !== "image" || !o.visible || o.image.capture !== "original" || !imageFiles.has(o.id)) continue;
    const p = new THREE.Vector3(...o.position).project(view);
    if (p.z > 1 || Math.abs(p.x) > 1 || Math.abs(p.y) > 1) continue;
    const d = Math.hypot(p.x, p.y);
    if (!best || d < best.d) best = { obj: o, d };
  }
  return best ? best.obj : null;
}

/** Render the active thermal camera and send the frame through the sensor model and DIP. */
export async function runCapture() {
  const s = useStore.getState();
  const cam = activeCamera(s);
  if (!cam) throw new Error("Add a thermal camera first.");
  if (!bridge.gl || !bridge.scene) throw new Error("The 3D view is not ready yet.");

  // Camera aimed at an image panel: denoise the original image itself (no extra sensor noise).
  const panel = framedImagePanel(s, cam);
  if (panel) {
    s.setNotice(`Denoising the original image "${panel.name}" (the camera is aimed at it).`);
    return runImageImport(imageFiles.get(panel.id));
  }

  const { width, height } = cam.sensor;
  const frame = renderThermalFrame(bridge.gl, bridge.scene, s.objects, s.env, cam, width, height);

  let lo = Infinity;
  let hi = -Infinity;
  for (const v of frame) {
    if (!Number.isFinite(v)) throw new Error("The render produced invalid values.");
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (hi - lo < 0.5) {
    throw new Error("The camera sees almost no temperature contrast. Aim it at the objects.");
  }
  if (lo < cam.sensor.rmin || hi > cam.sensor.rmax) {
    s.setNotice(
      `Scene spans ${lo.toFixed(0)} to ${hi.toFixed(0)} C but the camera range is ` +
        `${cam.sensor.rmin} to ${cam.sensor.rmax} C. Values outside it are clipped.`
    );
  } else {
    s.setNotice("");
  }

  const sn = cam.sensor;
  const en = cam.engine;
  const job = await createCapture(frame, {
    width,
    height,
    model: en.model,
    iterations: en.iterations ? Number(en.iterations) : null,
    selection: en.selection,
    warm_start: en.warm,
    sensor: {
      netd_mk: sn.netd,
      fpn_mk: sn.fpn,
      dead_pct: sn.dead,
      blur_px: sn.blur,
      bits: sn.bits,
      range_min: sn.rmin,
      range_max: sn.rmax,
    },
  });
  s.setJob({ ...job, cameraName: cam.name });
  return job;
}

/** Denoise an external thermal image file (no 3D scene involved). */
export async function runImageImport(file) {
  const s = useStore.getState();
  const cam = activeCamera(s);
  const en = cam ? cam.engine : { model: s.models[0]?.id, iterations: "", selection: "auto", warm: false };
  const job = await createUploadJob({
    file,
    model: en.model,
    iterations: en.iterations ? Number(en.iterations) : null,
    warmStart: en.warm,
    selection: en.selection === "reference" && !(s.uploadNoise > 0) ? "auto" : en.selection,
    noiseStd: s.uploadNoise,
  });
  s.setJob({ ...job, cameraName: file.name });
  return job;
}
