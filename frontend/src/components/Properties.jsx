import { useEffect, useState } from "react";
import { Crosshair } from "lucide-react";
import { activeCamera, useStore } from "../store.js";
import {
  CAMERA_PRESETS,
  MATERIAL_PRESETS,
  RESOLUTIONS,
  aimRotation,
  sensorFromPreset,
} from "../sim/presets.js";

const DEG = 180 / Math.PI;

/** Number input that keeps its own text while typing and commits valid numbers. */
function Num({ value, onChange, step = 0.1, min, max, digits = 3, unit }) {
  const fmt = (v) => (Number.isFinite(v) ? String(Number(v.toFixed(digits))) : "");
  const [text, setText] = useState(fmt(value));
  const [focus, setFocus] = useState(false);
  useEffect(() => {
    if (!focus) setText(fmt(value));
  }, [value, focus]);
  return (
    <span className="num">
      <input
        type="number"
        step={step}
        min={min}
        max={max}
        value={text}
        onFocus={() => setFocus(true)}
        onBlur={() => {
          setFocus(false);
          setText(fmt(value));
        }}
        onChange={(e) => {
          setText(e.target.value);
          const v = parseFloat(e.target.value);
          if (Number.isFinite(v)) onChange(min !== undefined ? Math.max(min, max !== undefined ? Math.min(max, v) : v) : v);
        }}
      />
      {unit && <em>{unit}</em>}
    </span>
  );
}

function Row({ label, children, hint }) {
  return (
    <div className="prow">
      <label>{label}</label>
      <div>{children}</div>
      {hint && <p className="hint">{hint}</p>}
    </div>
  );
}

function Vec3({ label, value, onChange, step, digits, unit, scale = 1 }) {
  return (
    <Row label={label}>
      <div className="vec3">
        {["X", "Y", "Z"].map((a, i) => (
          <Num
            key={a}
            value={value[i] * scale}
            step={step}
            digits={digits}
            onChange={(v) => {
              const next = [...value];
              next[i] = v / scale;
              onChange(next);
            }}
          />
        ))}
        {unit && <em className="unit">{unit}</em>}
      </div>
    </Row>
  );
}

function Section({ title, children }) {
  return (
    <section className="psec">
      <h4>{title}</h4>
      {children}
    </section>
  );
}

function TargetProps({ obj }) {
  const { update, updateIn } = useStore.getState();
  return (
    <>
      <Section title="Transform">
        <Vec3 label="Position" value={obj.position} onChange={(v) => update(obj.id, { position: v })} unit="m" />
        <Vec3 label="Rotation" value={obj.rotation} scale={DEG} step={5} digits={1} onChange={(v) => update(obj.id, { rotation: v })} unit="deg" />
        <Vec3 label="Scale" value={obj.scale} onChange={(v) => update(obj.id, { scale: v })} unit="x" />
      </Section>
      <Section title="Thermal properties">
        <Row label="Material">
          <select
            value=""
            onChange={(e) => {
              const m = MATERIAL_PRESETS.find((p) => p.id === e.target.value);
              if (m) updateIn(obj.id, "thermal", { temp: m.temp, grad: m.grad, emis: m.emis });
            }}
          >
            <option value="">Apply preset...</option>
            {MATERIAL_PRESETS.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </Row>
        <Row label="Temperature">
          <Num value={obj.thermal.temp} step={1} digits={1} min={-100} max={1500} unit="C" onChange={(v) => updateIn(obj.id, "thermal", { temp: v })} />
        </Row>
        <Row label="Gradient" hint="Temperature difference from bottom to top of the object.">
          <Num value={obj.thermal.grad} step={1} digits={1} min={-200} max={200} unit="K" onChange={(v) => updateIn(obj.id, "thermal", { grad: v })} />
        </Row>
        <Row label="Emissivity" hint="Low values reflect the surroundings (shiny metal looks cooler).">
          <input
            type="range"
            min="0.02"
            max="1"
            step="0.01"
            value={obj.thermal.emis}
            onChange={(e) => updateIn(obj.id, "thermal", { emis: Number(e.target.value) })}
          />
          <span className="val">{obj.thermal.emis.toFixed(2)}</span>
        </Row>
      </Section>
    </>
  );
}

function ImageProps({ obj }) {
  const { update, updateIn } = useStore.getState();
  const im = obj.image;
  const setScale = (w) => update(obj.id, { scale: [w, (w * im.height) / im.width, 1] });
  return (
    <>
      <Section title="Transform">
        <Vec3 label="Position" value={obj.position} onChange={(v) => update(obj.id, { position: v })} unit="m" />
        <Vec3 label="Rotation" value={obj.rotation} scale={DEG} step={5} digits={1} onChange={(v) => update(obj.id, { rotation: v })} unit="deg" />
        <Row label="Width" hint="Height follows the image proportions.">
          <Num value={obj.scale[0]} step={0.1} digits={2} min={0.1} max={50} unit="m" onChange={setScale} />
        </Row>
      </Section>
      <Section title="Image">
        <p className="hint">
          {im.width} x {im.height} pixels. Original value range {Number.isFinite(im.srcLo) ? `${im.srcLo} to ${im.srcHi}` : "n/a"}.
        </p>
        <Row label="On capture">
          <select value={im.capture} onChange={(e) => updateIn(obj.id, "image", { capture: e.target.value })}>
            <option value="original">Denoise the original image</option>
            <option value="camera">Photograph it through the camera</option>
          </select>
        </Row>
        <p className="hint">
          {im.capture === "original"
            ? "When the active camera is aimed at this panel, Capture sends the original file straight to the denoiser. No sensor noise is added."
            : "The panel is part of the scene: the camera renders it, the sensor model adds noise, then the result is denoised."}
        </p>
        <Row label="Coolest pixel" hint="Temperature that the darkest pixel stands for. Only used when photographed through the camera and in the thermal view.">
          <Num value={im.lo} step={1} digits={1} min={-100} max={1500} unit="C" onChange={(v) => updateIn(obj.id, "image", { lo: v })} />
        </Row>
        <Row label="Hottest pixel">
          <Num value={im.hi} step={1} digits={1} min={-100} max={1500} unit="C" onChange={(v) => updateIn(obj.id, "image", { hi: v })} />
        </Row>
      </Section>
    </>
  );
}

function CameraProps({ obj }) {
  const models = useStore((s) => s.models);
  const { update, updateIn } = useStore.getState();
  const sn = obj.sensor;
  const en = obj.engine;
  const model = models.find((m) => m.id === en.model);
  const setSensor = (patch) => updateIn(obj.id, "sensor", { ...patch, preset: "custom" });

  return (
    <>
      <Section title="Transform">
        <Vec3 label="Position" value={obj.position} onChange={(v) => update(obj.id, { position: v })} unit="m" />
        <Vec3 label="Rotation" value={obj.rotation} scale={DEG} step={5} digits={1} onChange={(v) => update(obj.id, { rotation: v })} unit="deg" />
        <button
          className="small"
          onClick={() => update(obj.id, { rotation: aimRotation(obj.position, [0, 0.8, 0]) })}
        >
          <Crosshair size={13} /> Aim at scene centre
        </button>
      </Section>

      <Section title="Sensor">
        <Row label="Equipment">
          <select
            value={sn.preset}
            onChange={(e) => e.target.value !== "custom" && updateIn(obj.id, "sensor", sensorFromPreset(e.target.value))}
          >
            {sn.preset === "custom" && <option value="custom">Custom</option>}
            {CAMERA_PRESETS.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
        </Row>
        <Row label="Resolution">
          <select
            value={`${sn.width}x${sn.height}`}
            onChange={(e) => {
              const [w, h] = e.target.value.split("x").map(Number);
              setSensor({ width: w, height: h });
            }}
          >
            {RESOLUTIONS.map(([w, h]) => (
              <option key={`${w}x${h}`} value={`${w}x${h}`}>
                {w} x {h}
              </option>
            ))}
          </select>
        </Row>
        <Row label="Horizontal FOV">
          <Num value={sn.hfov} step={1} digits={1} min={5} max={120} unit="deg" onChange={(v) => setSensor({ hfov: v })} />
        </Row>
        <Row label="NETD" hint="Random noise per pixel. Real cores: 20 to 60 mK. Aged or hot sensors are worse.">
          <Num value={sn.netd} step={10} digits={0} min={0} max={5000} unit="mK" onChange={(v) => setSensor({ netd: v })} />
        </Row>
        <Row label="Stripe noise">
          <Num value={sn.fpn} step={10} digits={0} min={0} max={2000} unit="mK" onChange={(v) => setSensor({ fpn: v })} />
        </Row>
        <Row label="Dead pixels">
          <Num value={sn.dead} step={0.05} digits={2} min={0} max={2} unit="%" onChange={(v) => setSensor({ dead: v })} />
        </Row>
        <Row label="Optics blur">
          <Num value={sn.blur} step={0.1} digits={1} min={0} max={4} unit="px" onChange={(v) => setSensor({ blur: v })} />
        </Row>
        <Row label="ADC bits">
          <Num value={sn.bits} step={1} digits={0} min={8} max={16} onChange={(v) => setSensor({ bits: Math.round(v) })} />
        </Row>
        <Row label="Range">
          <div className="vec2">
            <Num value={sn.rmin} step={5} digits={0} onChange={(v) => setSensor({ rmin: v })} />
            <Num value={sn.rmax} step={5} digits={0} unit="C" onChange={(v) => setSensor({ rmax: v })} />
          </div>
        </Row>
      </Section>

      <Section title="Denoising engine">
        <Row label="Model">
          <select value={en.model} onChange={(e) => updateIn(obj.id, "engine", { model: e.target.value, iterations: "", warm: false })}>
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </Row>
        {model && <p className="hint">{model.description}</p>}
        <Row label={model?.optimizer === "lbfgs" ? "L-BFGS steps" : "Iterations"}>
          <input
            type="number"
            min="1"
            max={model?.max_iterations}
            placeholder={model ? `${model.default_iterations} (default)` : ""}
            value={en.iterations}
            onChange={(e) => updateIn(obj.id, "engine", { iterations: e.target.value })}
          />
        </Row>
        <Row
          label="Best output"
          hint="Picks the best step of the loop. Reference uses the clean simulated scene (like your notebook's PSNR). Blind needs no clean image."
        >
          <select value={en.selection} onChange={(e) => updateIn(obj.id, "engine", { selection: e.target.value })}>
            <option value="auto">Auto (reference in simulation)</option>
            <option value="reference">Reference PSNR</option>
            <option value="blind">Blind (no clean image)</option>
            <option value="final">Last step</option>
          </select>
        </Row>
        <label className="check">
          <input
            type="checkbox"
            checked={en.warm && !!model?.checkpoint_available}
            disabled={!model?.checkpoint_available}
            onChange={(e) => updateIn(obj.id, "engine", { warm: e.target.checked })}
          />
          Start from saved .pth weights{!model?.checkpoint_available ? " (not available for this model)" : ""}
        </label>
        {en.warm && model?.checkpoint_available && <p className="hint warn">Those weights were fitted to a different image. This usually scores worse.</p>}
      </Section>
    </>
  );
}

function EnvProps() {
  const env = useStore((s) => s.env);
  const setEnv = useStore((s) => s.setEnv);
  return (
    <Section title="Environment">
      <Row label="Ambient / background" hint="Also the temperature that low-emissivity surfaces reflect.">
        <Num value={env.ambient} step={1} digits={1} min={-60} max={60} unit="C" onChange={(v) => setEnv({ ambient: v })} />
      </Row>
      <Row label="Air attenuation" hint="Objects fade toward ambient with distance. 0.01 per metre is mild.">
        <Num value={env.atm} step={0.005} digits={3} min={0} max={0.5} unit="1/m" onChange={(v) => setEnv({ atm: v })} />
      </Row>
      <p className="hint">Select an object or camera to edit it. Radiometry is a simplified model, not a heat-transfer solver.</p>
    </Section>
  );
}

export default function Properties() {
  const obj = useStore((s) => s.objects.find((o) => o.id === s.selectedId));
  const cam = useStore(activeCamera);
  const update = useStore((s) => s.update);

  return (
    <aside className="props">
      <h3>Properties</h3>
      <div className="props-scroll">
        {obj ? (
          <>
            <Section title="General">
              <Row label="Name">
                <input type="text" value={obj.name} onChange={(e) => update(obj.id, { name: e.target.value })} />
              </Row>
              {obj.kind === "camera" && cam?.id !== obj.id && <p className="hint">Select it to make it the active camera.</p>}
            </Section>
            {obj.kind === "camera" ? <CameraProps obj={obj} /> : obj.kind === "image" ? <ImageProps obj={obj} /> : <TargetProps obj={obj} />}
          </>
        ) : (
          <EnvProps />
        )}
      </div>
    </aside>
  );
}
