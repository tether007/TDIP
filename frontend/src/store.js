import { create } from "zustand";
import { defaultScene, makeCamera, makeTarget, newId } from "./sim/presets.js";
import { copyImageAssets } from "./sim/imageAssets.js";

const KEY = "thermal-sim-scene-v1";

function loadSaved() {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const s = JSON.parse(raw);
    if (!Array.isArray(s.objects) || !s.objects.some((o) => o.kind === "camera")) return null;
    return s;
  } catch {
    return null;
  }
}

const saved = loadSaved();

export const useStore = create((set, get) => ({
  objects: saved?.objects ?? defaultScene(),
  env: saved?.env ?? { ambient: 22, atm: 0.01 },
  selectedId: null,
  tool: "translate", // select | translate | rotate | scale
  snap: false,
  display: "shaded", // shaded | wireframe | thermal
  ortho: false,
  liveView: true,

  models: [],
  device: "",
  backendError: "",

  job: null, // latest job state from the backend
  dockOpen: true,
  notice: "",
  inpaintOpen: false,
  setInpaintOpen: (inpaintOpen) => set({ inpaintOpen }),
  uploadNoise: 0, // > 0: treat an uploaded image as clean and add Gaussian noise (enables PSNR/SSIM)
  setUploadNoise: (uploadNoise) => set({ uploadNoise }),

  // ---- scene editing ----
  activeCameraId: null, // the camera used by Capture and the live view
  select: (id) =>
    set((s) => {
      const o = s.objects.find((x) => x.id === id);
      return o && o.kind === "camera" ? { selectedId: id, activeCameraId: id } : { selectedId: id };
    }),
  setTool: (tool) => set({ tool }),
  setSnap: (snap) => set({ snap }),
  setDisplay: (display) => set({ display }),
  setOrtho: (ortho) => set({ ortho }),
  setLiveView: (liveView) => set({ liveView }),
  setEnv: (patch) => set((s) => ({ env: { ...s.env, ...patch } })),
  setNotice: (notice) => set({ notice }),
  panels: { tree: true, props: true },
  setPanels: (patch) => set((s) => ({ panels: { ...s.panels, ...patch } })),

  addTarget: (kind, extra = {}) => {
    const obj = makeTarget(kind, extra);
    set((s) => ({ objects: [...s.objects, obj], selectedId: obj.id }));
    return obj.id;
  },
  addCamera: () => {
    const n = get().objects.filter((o) => o.kind === "camera").length;
    const cam = makeCamera({ name: `Thermal Camera ${n + 1}`, position: [0.5 + n, 1.6, 5] });
    set((s) => ({ objects: [...s.objects, cam], selectedId: cam.id }));
  },
  update: (id, patch) =>
    set((s) => ({ objects: s.objects.map((o) => (o.id === id ? { ...o, ...patch } : o)) })),
  updateIn: (id, key, patch) =>
    set((s) => ({
      objects: s.objects.map((o) => (o.id === id ? { ...o, [key]: { ...o[key], ...patch } } : o)),
    })),
  remove: (id) =>
    set((s) => {
      const target = s.objects.find((o) => o.id === id);
      if (!target) return {};
      if (target.kind === "camera" && s.objects.filter((o) => o.kind === "camera").length === 1) {
        return { notice: "At least one thermal camera is needed." };
      }
      return {
        objects: s.objects.filter((o) => o.id !== id),
        selectedId: s.selectedId === id ? null : s.selectedId,
      };
    }),
  duplicate: (id) => {
    const o = get().objects.find((x) => x.id === id);
    if (!o) return;
    const copy = JSON.parse(JSON.stringify(o));
    copy.id = newId();
    copy.name = `${o.name} copy`;
    copy.position = [o.position[0] + 0.5, o.position[1], o.position[2] + 0.5];
    if (o.kind === "image") copyImageAssets(o.id, copy.id);
    set((s) => ({ objects: [...s.objects, copy], selectedId: copy.id }));
  },
  resetScene: () => {
    localStorage.removeItem(KEY);
    set({ objects: defaultScene(), env: { ambient: 22, atm: 0.01 }, selectedId: null });
  },

  // ---- backend ----
  setModels: (models, device) => set({ models, device, backendError: "" }),
  setBackendError: (backendError) => set({ backendError }),
  setJob: (job) => set({ job, dockOpen: true }),
  setDockOpen: (dockOpen) => set({ dockOpen }),
}));

// Autosave (imported 3D files and image panels cannot be serialised, so they are skipped).
let timer;
useStore.subscribe((s) => {
  clearTimeout(timer);
  timer = setTimeout(() => {
    try {
      localStorage.setItem(
        KEY,
        JSON.stringify({ objects: s.objects.filter((o) => o.kind !== "import" && o.kind !== "image"), env: s.env })
      );
    } catch {
      /* storage full or unavailable */
    }
  }, 300);
});

export const activeCamera = (s) =>
  s.objects.find((o) => o.id === s.activeCameraId && o.kind === "camera") ||
  s.objects.find((o) => o.kind === "camera") ||
  null;
