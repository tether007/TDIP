const W = 520;
const H = 150;
const PAD = { l: 8, r: 8, t: 14, b: 20 };

function norm(values, log) {
  const v = log ? values.map((x) => Math.log10(Math.max(x, 1e-12))) : values;
  let lo = Math.min(...v);
  let hi = Math.max(...v);
  if (hi - lo < 1e-9) hi = lo + 1;
  return { v, lo, hi };
}

function line(xs, ys, xmax, lo, hi) {
  const iw = W - PAD.l - PAD.r;
  const ih = H - PAD.t - PAD.b;
  return xs
    .map((x, i) => {
      const px = PAD.l + (x / xmax) * iw;
      const py = PAD.t + (1 - (ys[i] - lo) / (hi - lo)) * ih;
      return `${i ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(" ");
}

/**
 * Loss (log scale), PSNR vs the clean reference (when known) and window variance (blind
 * criterion), each scaled to its own range. `marks` are vertical markers for chosen steps.
 */
export default function Chart({ history, total, marks = [] }) {
  if (!history || history.length < 2) return null;
  const rows = (key) => history.filter((h) => h[key] !== undefined && Number.isFinite(h[key]));
  const series = [
    { key: "loss", log: true, cls: "line-loss", label: "loss" },
    { key: "psnr", log: false, cls: "line-psnr", label: "PSNR" },
    { key: "var", log: true, cls: "line-var", label: "window variance" },
  ]
    .map((s) => ({ ...s, rows: rows(s.key) }))
    .filter((s) => s.rows.length > 1);

  const iw = W - PAD.l - PAD.r;
  return (
    <div className="chart-wrap">
      <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Optimisation progress">
        <line x1={PAD.l} x2={W - PAD.r} y1={H - PAD.b} y2={H - PAD.b} className="axis" />
        {series.map((s) => {
          const n = norm(s.rows.map((r) => r[s.key]), s.log);
          return <path key={s.key} d={line(s.rows.map((r) => r.iter), n.v, total, n.lo, n.hi)} className={s.cls} />;
        })}
        {marks.map((m) => {
          const x = PAD.l + (m.iter / total) * iw;
          return (
            <g key={m.label}>
              <line x1={x} x2={x} y1={PAD.t - 4} y2={H - PAD.b} stroke={m.color} strokeDasharray="3 3" />
              <text x={Math.min(x + 3, W - 70)} y={PAD.t + 2} fill={m.color} className="axis-label">
                {m.label}
              </text>
            </g>
          );
        })}
        <text x={PAD.l} y={H - 6} className="axis-label">
          step 0
        </text>
        <text x={W - PAD.r} y={H - 6} className="axis-label" textAnchor="end">
          {total}
        </text>
      </svg>
      <div className="legend">
        {series.map((s) => (
          <span key={s.key} className={s.cls}>
            {s.label}
          </span>
        ))}
      </div>
    </div>
  );
}
