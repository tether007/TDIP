import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import { OBJLoader } from "three/examples/jsm/loaders/OBJLoader.js";
import { makeTarget } from "./presets.js";
import { useStore } from "../store.js";

/** Imported meshes live here (Object3D cannot be stored in the serialisable scene state). */
export const importedModels = new Map();

const TARGET_SIZE = 1.5; // metres, largest dimension after import

async function parse(file) {
  const ext = file.name.split(".").pop().toLowerCase();
  const buf = await file.arrayBuffer();
  if (ext === "glb" || ext === "gltf") {
    if (ext === "gltf") throw new Error("Use .glb (single-file glTF); .gltf needs external files.");
    const gltf = await new GLTFLoader().parseAsync(buf, "");
    return gltf.scene;
  }
  if (ext === "stl") {
    const geo = new STLLoader().parse(buf);
    geo.computeVertexNormals();
    return new THREE.Mesh(geo);
  }
  if (ext === "obj") {
    return new OBJLoader().parse(new TextDecoder().decode(buf));
  }
  throw new Error("Unsupported model format. Use GLB, STL or OBJ.");
}

export async function importModel(file) {
  const loaded = await parse(file);
  let meshes = 0;
  loaded.traverse((o) => {
    if (o.isMesh) meshes++;
  });
  if (!meshes) throw new Error("The file contains no meshes.");

  const root = new THREE.Group();
  root.add(loaded);
  let box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const k = TARGET_SIZE / Math.max(size.x, size.y, size.z, 1e-6);
  loaded.scale.multiplyScalar(k);
  root.updateMatrixWorld(true);
  box = new THREE.Box3().setFromObject(root);
  const c = box.getCenter(new THREE.Vector3());
  loaded.position.x -= c.x;
  loaded.position.z -= c.z;
  loaded.position.y -= box.min.y;

  const obj = makeTarget("import", {
    name: file.name.replace(/\.[^.]+$/, ""),
    position: [0, 0, 0],
    thermal: { temp: 55, grad: 8, emis: 0.9 },
  });
  importedModels.set(obj.id, root);
  useStore.setState((s) => ({ objects: [...s.objects, obj], selectedId: obj.id }));
}
