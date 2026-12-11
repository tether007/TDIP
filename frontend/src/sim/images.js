import * as THREE from "three";
import { imageFiles, imageTextures } from "./imageAssets.js";
import { makeImagePanel } from "./presets.js";
import { useStore } from "../store.js";

/** Ask the backend to decode the file (TIFF and 16-bit PNG are not browser-readable). */
async function decodePreview(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/preview-image", { method: "POST", body: form });
  if (!res.ok) {
    let msg = `Could not read the image (${res.status}).`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") msg = body.detail;
    } catch {
      /* non-JSON error */
    }
    throw new Error(msg);
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const tex = await new THREE.TextureLoader().loadAsync(url);
  URL.revokeObjectURL(url);
  tex.colorSpace = THREE.NoColorSpace; // keep pixel values linear: they are mapped to temperatures
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return {
    tex,
    width: Number(res.headers.get("X-Width")),
    height: Number(res.headers.get("X-Height")),
    srcLo: Number(res.headers.get("X-Lo")),
    srcHi: Number(res.headers.get("X-Hi")),
  };
}

/** Put an image on the stage as a panel the thermal cameras can see. */
export async function importImagePanel(file) {
  const { tex, width, height, srcLo, srcHi } = await decodePreview(file);
  const obj = makeImagePanel({
    name: file.name.replace(/\.[^.]+$/, ""),
    width,
    height,
    srcLo,
    srcHi,
  });
  imageTextures.set(obj.id, tex);
  imageFiles.set(obj.id, file);
  useStore.setState((s) => ({ objects: [...s.objects, obj], selectedId: obj.id }));
  return obj.id;
}
