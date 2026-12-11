import { useRef, useState } from "react";
import {
  Aperture,
  Box,
  Camera,
  Circle,
  Cone,
  Copy,
  Cuboid,
  Cylinder,
  Eye,
  FileUp,
  Flame,
  ImagePlus,
  ImageUp,
  Magnet,
  Paintbrush,
  MousePointer2,
  Move3d,
  Rotate3d,
  RotateCcw,
  Scale3d,
  Square,
  Torus,
  Trash2,
  Video,
  Wrench,
} from "lucide-react";
import { activeCamera, useStore } from "../store.js";
import { setView } from "../sim/bridge.js";
import { importModel } from "../sim/imports.js";
import { importImagePanel } from "../sim/images.js";
import { PRIMITIVES } from "../sim/presets.js";
import { runCapture, runImageImport } from "../capture.js";

const SHAPE_ICONS = { box: Box, cylinder: Cylinder, sphere: Circle, cone: Cone, torus: Torus, plane: Square };

/** Ribbon button. `size="lg"` is a tall button (icon over label), `sm` is a one-line button. */
function RBtn({ icon: Icon, label, onClick, active, disabled, size = "lg", title, accent }) {
  return (
    <button
      className={`rbtn ${size} ${active ? "on" : ""} ${accent ? "accent" : ""}`}
      onClick={onClick}
      disabled={disabled}
      title={title || label}
    >
      <Icon size={size === "lg" ? 24 : 15} strokeWidth={1.6} />
      <span>{label}</span>
    </button>
  );
}

function Group({ name, children, grow }) {
  return (
    <div className={`rgroup ${grow ? "grow" : ""}`}>
      <div className="rgroup-body">{children}</div>
      <div className="rgroup-name">{name}</div>
    </div>
  );
}

const TABS = ["Home", "View", "Capture", "Inpaint"];

export default function Toolbar() {
  const s = useStore();
  const [tab, setTab] = useState("Home");
  const [busy, setBusy] = useState(false);
  const modelInput = useRef(null);
  const imageInput = useRef(null);
  const stageImageInput = useRef(null);
  const cam = activeCamera(s);
  const running = s.job && ["queued", "running"].includes(s.job.status);
  const model = s.models.find((m) => m.id === cam?.engine.model);

  const fail = (e) => s.setNotice(e.message || String(e));
  const capture = async () => {
    setBusy(true);
    s.setNotice("");
    try {
      await runCapture();
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };
  const setEngine = (patch) => cam && s.updateIn(cam.id, "engine", patch);
  const captureLabel = busy ? "Rendering..." : running ? "Denoising..." : "Capture";

  return (
    <div className="ribbon">
      <div className="ribbon-tabs">
        <img src="/logo-mark.png" alt="TDIP" className="logo" draggable={false} />
        {TABS.map((t) => (
          <button key={t} className={`rtab ${tab === t ? "on" : ""}`} onClick={() => setTab(t)}>
            {t}
          </button>
        ))}
        <span className="spacer" />
        {cam && <span className="ribbon-note">Active camera: {cam.name}</span>}
      </div>

      <div className="ribbon-body">
        {tab === "Home" && (
          <>
            <Group name="Select">
              <RBtn icon={MousePointer2} label="Select" title="Select (Q)" active={s.tool === "select"} onClick={() => s.setTool("select")} />
              <RBtn icon={Move3d} label="Move" title="Move (W)" active={s.tool === "translate"} onClick={() => s.setTool("translate")} />
              <RBtn icon={Rotate3d} label="Rotate" title="Rotate (E)" active={s.tool === "rotate"} onClick={() => s.setTool("rotate")} />
              <RBtn icon={Scale3d} label="Scale" title="Scale (R)" active={s.tool === "scale"} onClick={() => s.setTool("scale")} />
              <RBtn icon={Magnet} label="Snap" title="Snap to 0.1 m / 15 deg" active={s.snap} onClick={() => s.setSnap(!s.snap)} />
            </Group>
            <Group name="Create">
              <div className="rgrid">
                {Object.entries(PRIMITIVES).map(([k, p]) => (
                  <RBtn key={k} size="sm" icon={SHAPE_ICONS[k] || Box} label={p.label} onClick={() => s.addTarget(k)} />
                ))}
              </div>
              <RBtn icon={Camera} label="Thermal camera" onClick={() => s.addCamera()} />
              <RBtn
                icon={ImagePlus}
                label="Add image"
                title="Put a thermal image on the stage (TIFF, PNG, JPG). Capture then denoises it."
                onClick={() => stageImageInput.current?.click()}
              />
              <input
                ref={stageImageInput}
                type="file"
                accept=".tif,.tiff,.png,.jpg,.jpeg,.bmp"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = "";
                  if (f) importImagePanel(f).catch(fail);
                }}
              />
              <RBtn icon={FileUp} label="Import 3D model" title="GLB, STL or OBJ" onClick={() => modelInput.current?.click()} />
              <input
                ref={modelInput}
                type="file"
                accept=".glb,.stl,.obj"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = "";
                  if (f) importModel(f).catch(fail);
                }}
              />
            </Group>
            <Group name="Modify">
              <RBtn icon={Copy} label="Duplicate" disabled={!s.selectedId} onClick={() => s.duplicate(s.selectedId)} />
              <RBtn icon={Trash2} label="Delete" title="Delete (Del)" disabled={!s.selectedId} onClick={() => s.remove(s.selectedId)} />
              <RBtn
                icon={RotateCcw}
                label="Reset scene"
                onClick={() => window.confirm("Reset the scene to the default layout?") && s.resetScene()}
              />
            </Group>
            <Group name="Thermal capture">
              <RBtn icon={Aperture} label={captureLabel} accent disabled={busy || running || !cam} onClick={capture} />
            </Group>
          </>
        )}

        {tab === "View" && (
          <>
            <Group name="Views">
              <RBtn icon={Cuboid} label="Isometric" title="Isometric (1)" onClick={() => setView("iso")} />
              <RBtn icon={Square} label="Front" title="Front (2)" onClick={() => setView("front")} />
              <RBtn icon={Square} label="Top" title="Top (3)" onClick={() => setView("top")} />
              <RBtn icon={Square} label="Right" title="Right (4)" onClick={() => setView("right")} />
              <RBtn icon={Square} label="Back" onClick={() => setView("back")} />
              <RBtn icon={Square} label="Left" onClick={() => setView("left")} />
            </Group>
            <Group name="Projection">
              <RBtn icon={Cuboid} label="Perspective" active={!s.ortho} onClick={() => s.setOrtho(false)} />
              <RBtn icon={Box} label="Orthographic" active={s.ortho} onClick={() => s.setOrtho(true)} />
            </Group>
            <Group name="Visual style">
              <RBtn icon={Cuboid} label="Shaded" active={s.display === "shaded"} onClick={() => s.setDisplay("shaded")} />
              <RBtn icon={Box} label="Wireframe" active={s.display === "wireframe"} onClick={() => s.setDisplay("wireframe")} />
              <RBtn icon={Flame} label="Thermal" active={s.display === "thermal"} onClick={() => s.setDisplay("thermal")} />
            </Group>
            <Group name="Camera feed">
              <RBtn icon={Video} label="Live view" active={s.liveView} onClick={() => s.setLiveView(!s.liveView)} />
            </Group>
          </>
        )}

        {tab === "Capture" && (
          <>
            <Group name="Acquire">
              <RBtn icon={Aperture} label={captureLabel} accent disabled={busy || running || !cam} onClick={capture} />
              <RBtn icon={ImageUp} label="Denoise image file" title="Run DIP on an external thermal image" onClick={() => imageInput.current?.click()} />
              <label className="rform-inline" title="0 = denoise the file as is. Above 0, the file is treated as clean, Gaussian noise of this std (fraction of full range) is added, and the dashboard shows PSNR and SSIM against the original.">
                Add test noise
                <input
                  type="number"
                  min="0"
                  max="0.5"
                  step="0.01"
                  value={s.uploadNoise}
                  onChange={(e) => s.setUploadNoise(Math.min(0.5, Math.max(0, Number(e.target.value) || 0)))}
                  style={{ width: 64, marginLeft: 6 }}
                />
              </label>
              <input
                ref={imageInput}
                type="file"
                accept=".tif,.tiff,.png,.jpg,.jpeg,.bmp"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = "";
                  if (f) runImageImport(f).catch(fail);
                }}
              />
            </Group>
            <Group name="Denoising engine" grow>
              {cam ? (
                <div className="rform">
                  <label>
                    Model
                    <select value={cam.engine.model} onChange={(e) => setEngine({ model: e.target.value, iterations: "" })}>
                      {s.models.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    {model?.optimizer === "lbfgs" ? "Steps" : "Iterations"}
                    <input
                      type="number"
                      min="1"
                      max={model?.max_iterations}
                      placeholder={model ? `${model.default_iterations}` : ""}
                      value={cam.engine.iterations}
                      onChange={(e) => setEngine({ iterations: e.target.value })}
                    />
                  </label>
                  <label>
                    Best output
                    <select value={cam.engine.selection} onChange={(e) => setEngine({ selection: e.target.value })}>
                      <option value="auto">Auto</option>
                      <option value="reference">Reference PSNR</option>
                      <option value="blind">Blind (noise level)</option>
                      <option value="final">Last step</option>
                    </select>
                  </label>
                </div>
              ) : (
                <span className="muted">Add a thermal camera first.</span>
              )}
            </Group>
            <Group name="Results">
              <RBtn icon={Eye} label="Show results" disabled={!s.job} onClick={() => s.setDockOpen(true)} />
              <RBtn icon={Wrench} label="Properties" onClick={() => s.setPanels({ props: true })} />
            </Group>
          </>
        )}

        {tab === "Inpaint" && (
          <Group name="Deep Image Prior inpainting">
            <RBtn
              icon={Paintbrush}
              label="Open inpainting"
              accent
              title="Fill missing regions of an image (upload image + mask)"
              onClick={() => s.setInpaintOpen(true)}
            />
            <span className="muted" style={{ maxWidth: 360 }}>
              Upload an image with a mask of the missing area, or let the app punch a test hole into a clean image and score
              the result.
            </span>
          </Group>
        )}
      </div>
    </div>
  );
}
