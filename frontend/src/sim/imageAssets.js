/**
 * Image panels placed on the 3D stage. Textures and the original files cannot live in the
 * serialisable scene state, so they are kept here by object id (like imported 3D models).
 * No imports on purpose, so the store can use this without creating an import cycle.
 */
export const imageTextures = new Map(); // id -> THREE.Texture (8-bit grayscale preview, linear values)
export const imageFiles = new Map(); // id -> File (the original, sent to the denoiser on capture)

export function copyImageAssets(fromId, toId) {
  if (imageTextures.has(fromId)) imageTextures.set(toId, imageTextures.get(fromId));
  if (imageFiles.has(fromId)) imageFiles.set(toId, imageFiles.get(fromId));
}
