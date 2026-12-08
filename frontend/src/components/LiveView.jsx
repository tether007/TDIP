import { useEffect, useRef, useState } from "react";
import { Eye, EyeOff } from "lucide-react";
import { activeCamera, useStore } from "../store.js";
import { liveSink } from "../sim/bridge.js";

/** Picture-in-picture feed of what the active thermal camera sees (before sensor noise). */
export default function LiveView() {
  const canvasRef = useRef(null);
  const cam = useStore(activeCamera);
  const live = useStore((s) => s.liveView);
  const setLive = useStore((s) => s.setLiveView);
  const [stats, setStats] = useState(null);

  useEffect(() => {
    if (!live) return;
    liveSink.canvas = canvasRef.current;
    liveSink.onStats = setStats;
    return () => {
      liveSink.canvas = null;
      liveSink.onStats = null;
    };
  }, [live]);

  if (!cam) return null;
  return (
    <div className="live">
      <div className="live-head">
        <span>
          {cam.name} - {cam.sensor.width}x{cam.sensor.height}, {cam.sensor.hfov} deg
        </span>
        <button className="icon-btn" onClick={() => setLive(!live)} title={live ? "Hide live view" : "Show live view"}>
          {live ? <Eye size={13} /> : <EyeOff size={13} />}
        </button>
      </div>
      {live && (
        <div className="live-body">
          <canvas ref={canvasRef} style={{ aspectRatio: `${cam.sensor.width} / ${cam.sensor.height}` }} />
          <span className="cross" />
          {stats && !stats.error && (
            <div className="live-stats">
              <span>centre {stats.center.toFixed(1)} C</span>
              <span>
                {stats.lo.toFixed(1)} to {stats.hi.toFixed(1)} C
              </span>
            </div>
          )}
          {stats?.error && <div className="live-stats err">{stats.error}</div>}
        </div>
      )}
    </div>
  );
}
