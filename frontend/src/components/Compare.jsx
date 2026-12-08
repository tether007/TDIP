import { useState } from "react";

/** Before/after viewer. `after` shows to the right of the slider. Reports hover position. */
export default function Compare({ before, after, beforeLabel, afterLabel, onHover }) {
  const [pos, setPos] = useState(50);

  const move = (e) => {
    if (!onHover) return;
    const r = e.currentTarget.getBoundingClientRect();
    onHover(
      Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
      Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))
    );
  };

  return (
    <div className="compare">
      <div
        className="compare-stage"
        onPointerMove={move}
        onPointerLeave={() => onHover && onHover(null, null)}
      >
        <img src={before} alt={beforeLabel} draggable={false} />
        {after && (
          <img
            className="compare-top"
            src={after}
            alt={afterLabel}
            draggable={false}
            style={{ clipPath: `inset(0 0 0 ${pos}%)` }}
          />
        )}
        {after && <div className="compare-handle" style={{ left: `${pos}%` }} />}
        <span className="tag tag-left">{beforeLabel}</span>
        {after && <span className="tag tag-right">{afterLabel}</span>}
      </div>
      {after && (
        <input
          className="compare-range"
          type="range"
          min="0"
          max="100"
          value={pos}
          onChange={(e) => setPos(Number(e.target.value))}
          aria-label="Comparison position"
        />
      )}
    </div>
  );
}
