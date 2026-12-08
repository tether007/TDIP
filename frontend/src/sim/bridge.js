/** Handles that non-React code (capture, view buttons) needs from inside the Canvas. */
export const bridge = {
  gl: null,
  scene: null,
  controls: null,
  camera: null,
  size: { width: 1, height: 1 },
  pose: { dir: [1, 0.75, 1], dist: 11 }, // camera direction from target and distance
  target: [0, 0.8, 0],
};

/** The live-view canvas and a stats callback, registered by <LiveView/>. */
if (import.meta.env.DEV && typeof window !== "undefined") window.__sim = { bridge };

export const liveSink = { canvas: null, onStats: null };

/** Per-object Object3D registry so TransformControls can attach to the right group. */
export const objectRefs = new Map();

export const VIEWS = {
  iso: [1, 0.75, 1],
  front: [0, 0, 1],
  back: [0, 0, -1],
  right: [1, 0, 0],
  left: [-1, 0, 0],
  top: [0, 1, 0.0001],
  bottom: [0, -1, 0.0001],
};

export function setView(name) {
  const dir = VIEWS[name];
  const { camera, controls } = bridge;
  if (!dir || !camera || !controls) return;
  const d = bridge.pose.dist;
  const len = Math.hypot(...dir);
  controls.target.set(...bridge.target);
  if (camera.isOrthographicCamera) {
    camera.position.set(
      bridge.target[0] + (dir[0] / len) * 40,
      bridge.target[1] + (dir[1] / len) * 40,
      bridge.target[2] + (dir[2] / len) * 40
    );
  } else {
    camera.position.set(
      bridge.target[0] + (dir[0] / len) * d,
      bridge.target[1] + (dir[1] / len) * d,
      bridge.target[2] + (dir[2] / len) * d
    );
  }
  camera.lookAt(...bridge.target);
  controls.update();
}
