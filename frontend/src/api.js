async function parse(res) {
  if (res.ok) return res.json();
  let msg = `Request failed (${res.status})`;
  try {
    const body = await res.json();
    if (typeof body.detail === "string") msg = body.detail;
    else if (Array.isArray(body.detail)) msg = body.detail.map((d) => d.msg).join("; ");
  } catch {
    /* non-JSON error body */
  }
  throw new Error(msg);
}

export const getModels = () => fetch("/api/models").then(parse);

/** Upload a thermal image file. */
export function createUploadJob({ file, model, iterations, warmStart, selection, noiseStd = 0 }) {
  const form = new FormData();
  if (noiseStd > 0) form.append("noise_std", String(noiseStd));
  form.append("file", file);
  form.append("model", model);
  if (iterations) form.append("iterations", String(iterations));
  form.append("warm_start", String(warmStart));
  form.append("selection", selection);
  return fetch("/api/jobs", { method: "POST", body: form }).then(parse);
}

/** Send a clean radiometric frame (Float32Array, degrees C) rendered by the simulator. */
export function createCapture(frame, params) {
  const form = new FormData();
  form.append("params", JSON.stringify(params));
  form.append("frame", new Blob([frame.buffer]), "frame.f32");
  return fetch("/api/captures", { method: "POST", body: form }).then(parse);
}

export const getJob = (id) => fetch(`/api/jobs/${id}`).then(parse);
export const cancelJob = (id) => fetch(`/api/jobs/${id}/cancel`, { method: "POST" }).then(parse);

export const imageUrl = (id, kind, cmap, bust = "") =>
  `/api/jobs/${id}/image/${kind}?cmap=${cmap}&v=${bust}`;
export const downloadUrl = (id) => `/api/jobs/${id}/download`;

export async function getRaw(id, kind) {
  const res = await fetch(`/api/jobs/${id}/raw/${kind}`);
  if (!res.ok) throw new Error(`raw ${kind}: ${res.status}`);
  return new Float32Array(await res.arrayBuffer());
}

// ---- inpainting ----
export const getInpaintPresets = () => fetch("/api/inpaint/presets").then(parse);

export function createInpaint({ file, mask, maskType, amount, whiteIsHole, preset, iterations, seed, embedded, marker }) {
  const form = new FormData();
  form.append("file", file);
  form.append("embedded_mask", String(!!embedded));
  form.append("marker", marker || "auto");
  if (!embedded && maskType === "upload" && mask) form.append("mask", mask);
  form.append("mask_type", maskType);
  form.append("mask_amount", String(amount));
  form.append("white_is_hole", String(whiteIsHole));
  form.append("preset", preset);
  if (iterations) form.append("iterations", String(iterations));
  if (seed !== "" && seed != null) form.append("seed", String(seed));
  return fetch("/api/inpaint", { method: "POST", body: form }).then(parse);
}
export const getInpaint = (id) => fetch(`/api/inpaint/${id}`).then(parse);
export const cancelInpaint = (id) => fetch(`/api/inpaint/${id}/cancel`, { method: "POST" }).then(parse);
export const inpaintImageUrl = (id, kind, cmap, bust = "") => `/api/inpaint/${id}/image/${kind}?cmap=${cmap}&v=${bust}`;
export const inpaintDownloadUrl = (id) => `/api/inpaint/${id}/download`;
