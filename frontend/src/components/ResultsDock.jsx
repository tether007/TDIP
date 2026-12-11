import { useEffect, useState } from "react";
import { ChevronDown, ChevronUp, Download, X } from "lucide-react";
import { cancelJob, downloadUrl, getJob, getRaw, imageUrl } from "../api.js";
import { useStore } from "../store.js";
import Compare from "./Compare.jsx";
import Chart from "./Chart.jsx";

const ACTIVE = new Set(["queued", "running"]);
const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : "n/a");

export default function ResultsDock() {
  const job = useStore((s) => s.job);
  const open = useStore((s) => s.dockOpen);
  const setOpen = useStore((s) => s.setDockOpen);
  const models = useStore((s) => s.models);
  const [cmap, setCmap] = useState("inferno");
  const [left, setLeft] = useState("input");
  const [raws, setRaws] = useState(null); // { id, input, result, truth }
  const [hover, setHover] = useState(null);
  const [error, setError] = useState("");

  const id = job?.id;
  const active = job && ACTIVE.has(job.status);

  // Poll the running job.
  useEffect(() => {
    if (!id || !active) return;
    const t = setInterval(() => {
      getJob(id)
        .then((j) => useStore.setState((s) => (s.job?.id === id ? { job: { ...s.job, ...j } } : {})))
        .catch((e) => setError(e.message));
    }, 500);
    return () => clearInterval(t);
  }, [id, active]);

  // Fetch raw values for the temperature read-out once the job is done.
  const done = job?.status === "done";
  const hasTruth = job?.has_truth;
  const hasColor = job?.has_color;
  useEffect(() => {
    setLeft("input");
    setHover(null);
    setCmap(hasColor ? "rgb" : "inferno"); // colour uploads open in their original colours
  }, [id, hasColor]);
  useEffect(() => {
    if (!done) return;
    let live = true;
    Promise.all([getRaw(id, "input"), getRaw(id, "result"), hasTruth ? getRaw(id, "truth") : null])
      .then(([input, result, truth]) => live && setRaws({ id, input, result, truth }))
      .catch(() => live && setRaws(null));
    return () => {
      live = false;
    };
  }, [id, done, hasTruth]);

  if (!job) return null;

  const model = models.find((m) => m.id === job.model);
  // "rgb" only exists for uploaded colour images; otherwise fall back to inferno.
  const view = cmap === "rgb" && !job.has_color ? "inferno" : cmap;
  const pct = Math.min(100, Math.round((job.step / job.iterations) * 100));
  const info = job.info;
  const m = job.metrics;
  const unit = job.units === "°C" ? " C" : "";
  const marks = [];
  if (done && info) {
    marks.push({ iter: info.selected_iter, label: `selected (${info.selection})`, color: "#3fb27f" });
    if (info.oracle_iter && info.selection !== "reference") marks.push({ iter: info.oracle_iter, label: "best PSNR", color: "#4aa8ff" });
  }

  let readout = null;
  if (hover && raws && raws.id === id) {
    const x = Math.min(job.width - 1, Math.floor(hover.x * job.width));
    const y = Math.min(job.height - 1, Math.floor(hover.y * job.height));
    const i = y * job.width + x;
    readout = { x, y, input: raws.input[i], result: raws.result[i], truth: raws.truth ? raws.truth[i] : null };
  }

  return (
    <section className={`dock ${open ? "" : "collapsed"}`}>
      <header>
        <strong>Capture result</strong>
        <span className="muted">
          {job.cameraName} - {job.width}x{job.height} - {model?.label || job.model}
        </span>
        <span className="spacer" />
        {active && (
          <button className="small" onClick={() => cancelJob(id).catch((e) => setError(e.message))}>
            Cancel
          </button>
        )}
        <button className="icon-btn" onClick={() => setOpen(!open)} title={open ? "Collapse" : "Expand"}>
          {open ? <ChevronDown size={16} /> : <ChevronUp size={16} />}
        </button>
        <button className="icon-btn" onClick={() => useStore.setState({ job: null })} title="Close">
          <X size={16} />
        </button>
      </header>

      {open && (
        <div className="dock-body">
          <div className="dock-view">
            <div className="toolbar-mini">
              {job.has_truth && (
                <div className="seg">
                  <button className={left === "input" ? "on" : ""} onClick={() => setLeft("input")}>
                    Noisy capture
                  </button>
                  <button className={left === "truth" ? "on" : ""} onClick={() => setLeft("truth")}>
                    Clean truth
                  </button>
                </div>
              )}
              <div className="seg">
                {(job.has_color ? ["rgb", "inferno", "gray"] : ["inferno", "gray"]).map((c) => (
                  <button
                    key={c}
                    className={view === c ? "on" : ""}
                    onClick={() => setCmap(c)}
                    title={c === "rgb" ? "Original colours (restored brightness, original chroma)" : undefined}
                  >
                    {c === "rgb" ? "Color" : c === "inferno" ? "Inferno" : "Gray"}
                  </button>
                ))}
              </div>
              <span className="readout">
                {readout ? (
                  <>
                    ({readout.x}, {readout.y}) noisy {fmt(readout.input, 1)}
                    {unit} | restored {fmt(readout.result, 1)}
                    {unit}
                    {readout.truth !== null && ` | truth ${fmt(readout.truth, 1)}${unit}`}
                  </>
                ) : done ? (
                  "Hover the image to read temperatures"
                ) : (
                  ""
                )}
              </span>
            </div>
            {job.width && (
              <Compare
                before={imageUrl(id, left === "truth" ? "truth" : "input", view, left)}
                after={job.step > 0 ? imageUrl(id, done ? "result" : "preview", view, done ? "final" : job.step) : null}
                beforeLabel={left === "truth" ? "Clean truth" : job.kind === "capture" ? "Noisy capture" : "Input"}
                afterLabel={done ? "Restored" : "Training preview"}
                onHover={(x, y) => setHover(x === null ? null : { x, y })}
              />
            )}
          </div>

          <div className="dock-side">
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
            {(job.error || error) && <div className="alert">{job.error || error}</div>}

            {done && info && (
              <p className="sel-note">
                Best output: step <strong>{info.selected_iter}</strong> of {job.iterations}, chosen by{" "}
                <strong>{info.selection === "reference" ? "PSNR against the clean scene" : info.selection === "blind" ? `${info.blind_method} (no clean image)` : "last step"}</strong>.
              </p>
            )}

            {done && info && (info.averaged || info.masked_pixels > 0) && (
              <p className="hint">
                {info.averaged && "Output is a moving average over the run. "}
                {info.masked_pixels > 0 &&
                  `${info.masked_pixels} stuck pixels were left out of the loss and filled in from their surroundings.`}
              </p>
            )}

            {done && info?.diverged_at && (
              <div className="alert warn">
                The optimiser diverged at step {info.diverged_at} (loss blew up). The result is the last
                stable step, {info.last_iter}.
              </div>
            )}

            {m?.reference_free && (
              <>
                <table className="metrics">
                  <thead>
                    <tr>
                      <th>No clean image</th>
                      <th>Input</th>
                      <th>Restored</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>Noise sigma (est.)</td>
                      <td>{fmt(m.noise_before * 100, 2)}%</td>
                      <td className="hl">{fmt(m.noise_after * 100, 2)}%</td>
                    </tr>
                    <tr>
                      <td>Noise reduction</td>
                      <td />
                      <td className="hl">{fmt(m.noise_reduction_db, 1)} dB</td>
                    </tr>
                    <tr>
                      <td>Similarity to input</td>
                      <td />
                      <td>
                        {fmt(m.fidelity_psnr, 1)} dB / {fmt(m.fidelity_ssim, 3)}
                      </td>
                    </tr>
                  </tbody>
                </table>
                <p className="hint">
                  PSNR and SSIM against the truth need a clean image. To get them for a file, set "Add test
                  noise" in the Capture tab: the file is treated as clean and noise is added.
                </p>
              </>
            )}

            {m && !m.reference_free && (
              <table className="metrics">
                <thead>
                  <tr>
                    <th />
                    <th>PSNR dB</th>
                    <th>SSIM</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Noisy capture</td>
                    <td>{fmt(m.noisy_psnr)}</td>
                    <td>{fmt(m.noisy_ssim, 4)}</td>
                  </tr>
                  <tr className="hl">
                    <td>Restored</td>
                    <td>{fmt(m.denoised_psnr)}</td>
                    <td>{fmt(m.denoised_ssim, 4)}</td>
                  </tr>
                </tbody>
              </table>
            )}

            {done && info && info.oracle_psnr !== undefined && (
              <table className="metrics small-table">
                <thead>
                  <tr>
                    <th>Selection rule</th>
                    <th>Step</th>
                    <th>PSNR dB</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Best PSNR (needs clean image)</td>
                    <td>{info.oracle_iter}</td>
                    <td>{fmt(info.oracle_psnr)}</td>
                  </tr>
                  <tr>
                    <td>Blind ({info.blind_method})</td>
                    <td>{info.blind_iter ?? "n/a"}</td>
                    <td>{fmt(info.blind_psnr)}</td>
                  </tr>
                  <tr>
                    <td>Last step</td>
                    <td>{info.last_iter}</td>
                    <td>{fmt(info.final_psnr)}</td>
                  </tr>
                </tbody>
              </table>
            )}

            <Chart history={job.history} total={job.iterations} marks={marks} />

            {done && (
              <a className="button" href={downloadUrl(id)}>
                <Download size={14} /> {job.kind === "capture" ? "Download radiometric PNG (0.01 K)" : "Download 16-bit PNG"}
              </a>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

