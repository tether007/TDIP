import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import {
  Edges,
  GizmoHelper,
  GizmoViewcube,
  Grid,
  OrbitControls,
  OrthographicCamera,
  PerspectiveCamera,
  TransformControls,
} from "@react-three/drei";
import * as THREE from "three";
import { activeCamera, useStore } from "../store.js";
import { bridge, liveSink, objectRefs } from "../sim/bridge.js";
import { importedModels } from "../sim/imports.js";
import { imageTextures } from "../sim/imageAssets.js";
import {
  makeImageMaterial,
  makeThermalMaterial,
  setImageMaterialProps,
  paintFrame,
  renderThermalFrame,
  sceneTempRange,
  setMaterialProps,
  THERMAL_LAYER,
} from "../sim/thermal.js";

const SHADED = "#98aac0";

function Bridge() {
  const { gl, scene, camera, controls, size } = useThree();
  useEffect(() => {
    bridge.gl = gl;
    bridge.scene = scene;
    bridge.camera = camera;
    bridge.controls = controls;
    bridge.size = size;
  }, [gl, scene, camera, controls, size]);
  return null;
}

/** Perspective or orthographic default camera; keeps the viewing direction when switching. */
function ProjectionCamera({ ortho }) {
  const ref = useRef();
  const size = useThree((s) => s.size);
  const fovTan = Math.tan((45 * Math.PI) / 360);
  const pose = bridge.pose;
  const dir = new THREE.Vector3(...pose.dir).normalize();
  const t = new THREE.Vector3(...bridge.target);
  const init = useMemo(
    () => ({
      position: (ortho ? t.clone().addScaledVector(dir, 40) : t.clone().addScaledVector(dir, pose.dist)).toArray(),
      zoom: size.height / (2 * pose.dist * fovTan),
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  );

  useEffect(() => {
    const cam = ref.current;
    return () => {
      if (!cam) return;
      const target = bridge.controls ? bridge.controls.target : new THREE.Vector3(...bridge.target);
      const d = cam.position.clone().sub(target);
      if (d.length() < 1e-6) return;
      bridge.pose.dir = d.clone().normalize().toArray();
      bridge.pose.dist = cam.isOrthographicCamera
        ? size.height / (2 * cam.zoom * fovTan)
        : d.length();
    };
  }, [size.height, fovTan]);

  return ortho ? (
    <OrthographicCamera ref={ref} makeDefault position={init.position} zoom={init.zoom} near={-500} far={500} />
  ) : (
    <PerspectiveCamera ref={ref} makeDefault position={init.position} fov={45} near={0.05} far={500} />
  );
}

function CameraBody({ obj, active }) {
  const { frustum } = useMemo(() => {
    const d = 2.5;
    const hw = d * Math.tan((obj.sensor.hfov * Math.PI) / 360);
    const hh = hw * (obj.sensor.height / obj.sensor.width);
    const c = [
      [-hw, hh, -d],
      [hw, hh, -d],
      [hw, -hh, -d],
      [-hw, -hh, -d],
    ];
    const p = [];
    for (let i = 0; i < 4; i++) {
      p.push(0, 0, 0, ...c[i]);
      p.push(...c[i], ...c[(i + 1) % 4]);
    }
    return { frustum: new Float32Array(p) };
  }, [obj.sensor.hfov, obj.sensor.width, obj.sensor.height]);

  return (
    <>
      <mesh>
        <boxGeometry args={[0.26, 0.2, 0.3]} />
        <meshStandardMaterial color="#2c3440" metalness={0.3} roughness={0.5} />
        <Edges color={active ? "#ff9c3a" : "#8fa6c2"} />
      </mesh>
      <mesh position={[0, 0, -0.22]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.07, 0.085, 0.16, 24]} />
        <meshStandardMaterial color="#14181e" metalness={0.5} roughness={0.35} />
      </mesh>
      <mesh position={[0, -0.16, 0.02]}>
        <boxGeometry args={[0.07, 0.12, 0.1]} />
        <meshStandardMaterial color="#2c3440" />
      </mesh>
      <lineSegments raycast={() => null}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" array={frustum} count={frustum.length / 3} itemSize={3} />
        </bufferGeometry>
        <lineBasicMaterial color={active ? "#ff9c3a" : "#6f819a"} transparent opacity={active ? 0.9 : 0.5} />
      </lineSegments>
    </>
  );
}

const GEOMETRY = {
  box: <boxGeometry args={[1, 1, 1]} />,
  cylinder: <cylinderGeometry args={[0.5, 0.5, 1, 48]} />,
  sphere: <sphereGeometry args={[0.5, 48, 32]} />,
  cone: <coneGeometry args={[0.5, 1, 48]} />,
  torus: <torusGeometry args={[0.35, 0.15, 24, 64]} />,
  plane: <planeGeometry args={[1, 1]} />,
};

function ImportedBody({ id }) {
  const clone = useMemo(() => {
    const src = importedModels.get(id);
    if (!src) return null;
    const c = src.clone(true);
    c.traverse((m) => {
      if (m.isMesh) m.material = new THREE.MeshStandardMaterial({ color: SHADED, roughness: 0.6, metalness: 0.1, side: THREE.DoubleSide });
    });
    return c;
  }, [id]);
  return clone ? <primitive object={clone} /> : null;
}

function SceneObject({ obj, range }) {
  const ref = useRef();
  const selected = useStore((s) => s.selectedId === obj.id);
  const active = useStore((s) => s.activeCameraId === obj.id);
  const display = useStore((s) => s.display);
  const env = useStore((s) => s.env);
  const select = useStore((s) => s.select);
  const isImage = obj.kind === "image";
  const tex = isImage ? imageTextures.get(obj.id) : null;
  const viewMat = useMemo(() => (tex ? makeImageMaterial(1, tex) : makeThermalMaterial(1)), [tex]);
  const grayMat = useMemo(() => (tex ? makeImageMaterial(2, tex) : null), [tex]);

  useEffect(() => {
    objectRefs.set(obj.id, ref.current);
    return () => objectRefs.delete(obj.id);
  }, [obj.id]);

  // Targets are visible to the thermal camera layer; helpers and cameras are not.
  // Material swap for wireframe / thermal display modes.
  useLayoutEffect(() => {
    if (obj.kind === "camera") return;
    ref.current.traverse((m) => {
      // drei's <Edges> draws with LineSegments2, which is a Mesh subclass: skip it.
      if (!m.isMesh || m.isLineSegments2 || m.isLine2) return;
      m.layers.enable(THERMAL_LAYER);
      if (!m.userData.shaded) m.userData.shaded = m.material;
      const shaded = m.userData.shaded;
      if (display === "thermal") {
        m.material = viewMat;
      } else {
        m.material = shaded;
        const wf = display === "wireframe";
        if (shaded.wireframe !== wf) {
          shaded.wireframe = wf;
          shaded.needsUpdate = true;
        }
      }
    });
  });

  useFrame(() => {
    if (display !== "thermal" || obj.kind === "camera" || !ref.current) return;
    if (isImage) {
      setImageMaterialProps(viewMat, obj, env, range);
      return;
    }
    const bounds = new THREE.Box3().setFromObject(ref.current);
    setMaterialProps(viewMat, obj.thermal, env, bounds, range);
  });

  const edgeColor = selected ? "#ff9c3a" : "#1d2733";
  const tool = useStore((s) => s.tool);
  const snap = useStore((s) => s.snap);
  const update = useStore((s) => s.update);
  const showGizmo = selected && tool !== "select" && obj.visible;
  const mode = obj.kind === "camera" && tool === "scale" ? "translate" : tool;

  return (
    <>
    <group
      ref={ref}
      userData={{ simId: obj.id, simKind: obj.kind }}
      position={obj.position}
      rotation={obj.rotation}
      scale={obj.scale}
      visible={obj.visible}
      onClick={(e) => {
        e.stopPropagation();
        select(obj.id);
      }}
    >
      {obj.kind === "camera" ? (
        <CameraBody obj={obj} active={active || selected} />
      ) : obj.kind === "import" ? (
        <ImportedBody id={obj.id} />
      ) : isImage ? (
        grayMat && (
          <mesh>
            <planeGeometry args={[1, 1]} />
            <primitive object={grayMat} attach="material" />
            {display !== "thermal" && <Edges threshold={25} color={edgeColor} />}
          </mesh>
        )
      ) : (
        <mesh>
          {GEOMETRY[obj.kind]}
          <meshStandardMaterial
            color={selected ? "#b9cbe0" : SHADED}
            roughness={0.6}
            metalness={0.1}
            side={THREE.DoubleSide}
          />
          {display !== "thermal" && <Edges threshold={25} color={edgeColor} />}
        </mesh>
      )}
    </group>
    {showGizmo && (
      <TransformControls
        object={ref}
        mode={mode}
        size={0.8}
        translationSnap={snap ? 0.1 : null}
        rotationSnap={snap ? (15 * Math.PI) / 180 : null}
        scaleSnap={snap ? 0.1 : null}
        onObjectChange={() => {
          const g = ref.current;
          update(obj.id, {
            position: g.position.toArray(),
            rotation: [g.rotation.x, g.rotation.y, g.rotation.z],
            scale: g.scale.toArray(),
          });
        }}
      />
    )}
    </>
  );
}

/** Renders the active thermal camera at low resolution a few times per second. */
function LiveFeeder() {
  const gl = useThree((s) => s.gl);
  const scene = useThree((s) => s.scene);
  const last = useRef(0);
  useFrame(() => {
    const now = performance.now();
    if (now - last.current < 250) return;
    last.current = now;
    const s = useStore.getState();
    const cam = activeCamera(s);
    if (!s.liveView || !cam || !liveSink.canvas) return;
    const w = Math.min(192, cam.sensor.width);
    const h = Math.max(8, Math.round((w * cam.sensor.height) / cam.sensor.width));
    try {
      const frame = renderThermalFrame(gl, scene, s.objects, s.env, cam, w, h);
      const stats = paintFrame(liveSink.canvas, frame, w, h);
      if (liveSink.onStats) liveSink.onStats(stats);
    } catch (e) {
      if (liveSink.onStats) liveSink.onStats({ error: String(e.message || e) });
    }
  });
  return null;
}

function Scene() {
  const objects = useStore((s) => s.objects);
  const env = useStore((s) => s.env);
  const range = useMemo(() => sceneTempRange(objects, env), [objects, env]);
  return (
    <>
      <hemisphereLight args={["#dbe6f3", "#2a313b", 1.0]} />
      <directionalLight position={[6, 9, 7]} intensity={1.3} />
      <directionalLight position={[-6, 4, -5]} intensity={0.4} />
      {objects.map((o) => (
        <SceneObject key={o.id} obj={o} range={range} />
      ))}
    </>
  );
}

export default function Viewport() {
  const ortho = useStore((s) => s.ortho);
  const select = useStore((s) => s.select);
  const display = useStore((s) => s.display);

  return (
    <div className={`viewport ${display === "thermal" ? "viewport-thermal" : ""}`}>
      <Canvas
        gl={{ antialias: true, alpha: true, preserveDrawingBuffer: true }}
        dpr={[1, 2]}
        onPointerMissed={() => select(null)}
      >
        <Bridge />
        <ProjectionCamera key={ortho ? "o" : "p"} ortho={ortho} />
        <OrbitControls makeDefault target={bridge.target} enableDamping={false} />
        <Grid
          position={[0, 0.004, 0]}
          args={[10, 10]}
          cellSize={0.5}
          cellThickness={0.6}
          cellColor="#46556b"
          sectionSize={2.5}
          sectionThickness={1.2}
          sectionColor="#6c85a8"
          fadeDistance={60}
          fadeStrength={1.5}
          infiniteGrid
        />
        <Scene />
        <GizmoHelper alignment="top-right" margin={[72, 72]}>
          <GizmoViewcube
            faces={["Right", "Left", "Top", "Bottom", "Front", "Back"]}
            color="#2b3544"
            hoverColor="#ff9c3a"
            textColor="#e6edf7"
            strokeColor="#6c85a8"
            opacity={1}
          />
        </GizmoHelper>
        <LiveFeeder />
      </Canvas>
    </div>
  );
}
