import { useEffect, useMemo, useState } from "react";
import { Download, Play, Square, X } from "lucide-react";
import {
  cancelInpaint,
  createInpaint,
  getInpaint,
  getInpaintPresets,
  inpaintDownloadUrl,
  inpaintImageUrl,
} from "../api.js";
import { useStore } from "../store.js";
import Compare from "./Compare.jsx";
import Chart from "./Chart.jsx";

const ACTIVE = new Set(["queued", "running"]);
const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : v === Infinity ? "inf" : "n/a");

const MASK_TYPES = [
  ["upload", "Upload mask"],
  ["random", "Random pixels"],
  ["scratches", "Scratches"],
  ["block", "Centre block"],
];

const MARKERS = [
  ["auto", "Auto-detect"],
  ["transparent", "Transparent"],
  ["magenta", "Magenta"],
  ["green", "Green"],
  ["red", "Red"],
  ["blue", "Blue"],
  ["white", "White"],
  ["black", "Black"],
];

export default function InpaintPanel() {
  const open = useStore((s) => s.inpaintOpen);
  const setOpen = useStore((s) => s.setInpaintOpen);

  const [file, setFile] = useState(null);
  const [maskFile, setMaskFile] = useState(null);
  const [embedded, setEmbedded] = useState(false);
  const [marker, setMarker] = useState("auto");
  const [maskType, setMaskType] = useState("upload");
  const [amount, setAmount] = useState(0.3);
  const [whiteIsHole, setWhiteIsHole] = useState(true);
  const [preset, setPreset] = useState("auto");
  const [iterations, setIterations] = useState("");
  const [seed, setSeed] = useState("");
  const [presets, setPresets] = useState([]);
  const [job, setJob] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [before, setBefore] = useState("masked");
  const [cmap, setCmap] = useState("inferno");

  useEffect(() => {
    if (open && presets.length === 0) {
      getInpaintPresets()
        .then((r) => setPresets(r.presets))
        .catch((e) => setError(e.message));
    }
  }, [open, presets.length]);

  const fileUrl = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  const maskUrl = useMemo(() => (maskFile ? URL.createObjectURL(maskFile) : null), [maskFile]);
  useEffect(() => () => fileUrl && URL.revokeObjectURL(fileUrl), [fileUrl]);
  useEffect(() => () => maskUrl && URL.revokeObjectURL(maskUrl), [maskUrl]);

  const id = job?.id;
  const active = job && ACTIVE.has(job.status);
  const done = job?.status === "done";

  useEffect(() => {
    if (!id || !active) return;
    const t = setInterval(() => {
      getInpaint(id)
        .then(setJob)
        .catch((e) => setError(e.message));
    }, 500);
    return () => clearInterval(t);
  }, [id, active]);

  if (!open) return null;

  const chosen = presets.find((p) => p.id === preset);
  const canRun = file && (embedded || maskType !== "upload" || maskFile) && !busy && !active;
  const view = job?.color ? "inferno" : cmap; // colour images ignore the colour map

  const run = async () => {
    setError("");
    setBusy(true);
    try {
      const j = await createInpaint({
        file,
        mask: maskFile,
        maskType,
        amount,
        whiteIsHole,
        preset,
        iterations: iterations ? Number(iterations) : null,
        seed,
        embedded,
        marker,
      });
      setJob(j);
      setBefore("masked");
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const pct = job ? Math.min(100, Math.round((job.step / job.iterations) * 100)) : 0;
  const m = job?.metrics;
  const hasAfter = job && (done || job.step > 0);
  const marks = [];

  return (
    <div className="inp-backdrop">
      <section className="inp-modal">
        <header>
          <strong>Inpainting (Deep Image Prior)</strong>
          <span className="muted">Fills the missing region by fitting a fresh network to the known pixels only.</span>
          <span className="spacer" />
          <button className="icon-btn" onClick={() => setOpen(false)} title="Close">
            <X size={16} />
          </button>
        </header>

        <div className="inp-body">
          <div className="inp-controls">
            <label className="field">
              Image (PNG, JPG, BMP, TIFF; 16-bit thermal supported)
              <input
                type="file"
                accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff"
                onChange={(e) => {
                  setFile(e.target.files?.[0] || null);
                  setJob(null);
                }}
              />
            </label>

            <label className="check">
              <input type="checkbox" checked={embedded} onChange={(e) => setEmbedded(e.target.checked)} />
              The image already contains the mask
            </label>

            {embedded && (
              <>
                <label className="field">
                  Colour of the masked area
                  <select value={marker} onChange={(e) => setMarker(e.target.value)}>
                    {MARKERS.map(([k, label]) => (
                      <option key={k} value={k}>
                        {label}
                      </option>
                    ))}
                  </select>
                </label>
                <p className="hint">
                  No separate mask is used. The hole is the transparent area, or the flat-coloured area (magenta, green,
                  red, blue, white or black). For grayscale or thermal images it is the solid white or black area. If
                  Auto picks the wrong area, choose the colour yourself.
                </p>
              </>
            )}

            {!embedded && (
              <div className="field">
                Hole
                <div className="seg">
                  {MASK_TYPES.map(([k, label]) => (
                    <button key={k} className={maskType === k ? "on" : ""} onClick={() => setMaskType(k)}>
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {embedded ? null : maskType === "upload" ? (
              <>
                <label className="field">
                  Mask image
                  <input type="file" accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff" onChange={(e) => setMaskFile(e.target.files?.[0] || null)} />
                </label>
                <label className="check">
                  <input type="checkbox" checked={whiteIsHole} onChange={(e) => setWhiteIsHole(e.target.checked)} />
                  White marks the missing area
                </label>
                <p className="hint">
                  Untick it for the paper's masks (white = pixels to keep, black = hole). Mask edges are grown by 1 px.
                </p>
                {maskUrl && <img className="thumb" src={maskUrl} alt="mask" />}
              </>
            ) : (
              <>
                <label className="field">
                  Missing area: {Math.round(amount * 100)}%
                  <input type="range" min="0.05" max="0.7" step="0.01" value={amount} onChange={(e) => setAmount(Number(e.target.value))} />
                </label>
                <p className="hint">
                  The image is treated as the original. A hole is punched into it and the result is scored against it
                  (PSNR/SSIM), next to classical inpainting.
                </p>
              </>
            )}

            <label className="field">
              Recipe
              <select value={preset} onChange={(e) => setPreset(e.target.value)}>
                <option value="auto">Auto (by hole size)</option>
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </label>
            {chosen && <p className="hint">{chosen.description}</p>}

            <div className="row2">
              <label className="field">
                Iterations
                <input
                  type="number"
                  min="1"
                  max={chosen?.max_iterations}
                  placeholder={chosen ? String(chosen.default_iterations) : "recipe default"}
                  value={iterations}
                  onChange={(e) => setIterations(e.target.value)}
                />
              </label>
              <label className="field">
                Seed
                <input type="number" min="0" placeholder="random" value={seed} onChange={(e) => setSeed(e.target.value)} />
              </label>
            </div>

            {active ? (
              <button className="button" onClick={() => cancelInpaint(id).catch((e) => setError(e.message))}>
                <Square size={14} /> Cancel
              </button>
            ) : (
              <button className="button accent" disabled={!canRun} onClick={run}>
                <Play size={14} /> {busy ? "Starting..." : "Inpaint"}
              </button>
            )}
            {error && <div className="alert">{error}</div>}
          </div>

          <div className="inp-view">
            {!job && (
              <div className="inp-empty">
                {fileUrl ? <img src={fileUrl} alt="input" /> : <span className="muted">Choose an image to begin.</span>}
              </div>
            )}

            {job && (
              <>
                <div className="toolbar-mini">
                  <div className="seg">
                    {[
                      ["masked", "Hole marked"],
                      ["original", "Original"],
                      ["baseline", "Classical (Telea)"],
                      ["mask", "Mask"],
                    ].map(([k, label]) => (
                      <button key={k} className={before === k ? "on" : ""} onClick={() => setBefore(k)}>
                        {label}
                      </button>
                    ))}
                  </div>
                  {!job.color && (
                    <div className="seg">
                      {["inferno", "gray"].map((c) => (
                        <button key={c} className={cmap === c ? "on" : ""} onClick={() => setCmap(c)}>
                          {c === "inferno" ? "Inferno" : "Gray"}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
                <Compare
                  before={inpaintImageUrl(id, before, view, before)}
                  after={hasAfter ? inpaintImageUrl(id, done ? "result" : "preview", view, done ? "final" : job.step) : null}
                  beforeLabel={
                    { masked: "Hole marked", original: "Original", baseline: "Classical (Telea)", mask: "Mask" }[before]
                  }
                  afterLabel={done ? "DIP result" : "Training preview"}
                />
              </>
            )}
          </div>

          <div className="inp-side">
            {job && (
              <>
                <div className="status">
                  <div className="bar">
                    <div className={`fill ${job.status}`} style={{ width: `${done ? 100 : pct}%` }} />
                  </div>
                  <span>
                    {job.status === "queued" && "Queued"}
                    {job.status === "running" && `Step ${job.step} / ${job.iterations}`}
                    {done && `Done in ${job.seconds}s on ${job.device}`}
                    {job.status === "cancelled" && "Cancelled"}
                    {job.status === "error" && "Failed"}
                  </span>
                </div>
                {job.error && <div className="alert">{job.error}</div>}
                <p className="hint">
                  {job.width}x{job.height}, {job.color ? "colour" : "single channel"}; {job.mask_source}, hole{" "}
                  {(job.hole_fraction * 100).toFixed(1)}%. Recipe: {job.preset_label}.
                </p>

                {done && m?.dip && (
                  <table className="metrics">
                    <thead>
                      <tr>
                        <th />
                        <th>PSNR dB</th>
                        <th>Hole PSNR dB</th>
                        <th>SSIM</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>Classical (Telea)</td>
                        <td>{fmt(m.baseline.psnr)}</td>
                        <td>{fmt(m.baseline.hole_psnr)}</td>
                        <td>{fmt(m.baseline.ssim, 4)}</td>
                      </tr>
                      <tr className="hl">
                        <td>Deep Image Prior</td>
                        <td>{fmt(m.dip.psnr)}</td>
                        <td>{fmt(m.dip.hole_psnr)}</td>
                        <td>{fmt(m.dip.ssim, 4)}</td>
                      </tr>
                    </tbody>
                  </table>
                )}
                {done && m && !m.dip && (
                  <p className="hint">
                    No ground truth for an uploaded mask, so no PSNR. The network matches the known pixels to{" "}
                    {fmt(m.known_fit_psnr, 1)} dB. Pick a generated hole to get scores.
                  </p>
                )}
                {done && m?.dip && (
                  <p className="hint">Hole PSNR is measured only inside the hole. Known pixels are copied unchanged.</p>
                )}

                <Chart history={job.history} total={job.iterations} marks={marks} />
                {job.has_truth && <p className="hint">The PSNR curve is the hole PSNR at each step.</p>}

                {done && (
                  <a className="button" href={inpaintDownloadUrl(id)}>
                    <Download size={14} /> Download result PNG
                  </a>
                )}
              </>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
