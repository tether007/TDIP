import { useEffect } from "react";
import { Aperture, ListTree, SlidersHorizontal, Video } from "lucide-react";
import { getModels } from "./api.js";
import { activeCamera, useStore } from "./store.js";
import { setView } from "./sim/bridge.js";
import Toolbar from "./components/Toolbar.jsx";
import ModelTree from "./components/ModelTree.jsx";
import Properties from "./components/Properties.jsx";
import Viewport from "./components/Viewport.jsx";
import LiveView from "./components/LiveView.jsx";
import ResultsDock from "./components/ResultsDock.jsx";
import InpaintPanel from "./components/InpaintPanel.jsx";

function StatusBar() {
  const device = useStore((s) => s.device);
  const err = useStore((s) => s.backendError);
  const notice = useStore((s) => s.notice);
  const setNotice = useStore((s) => s.setNotice);
  const n = useStore((s) => s.objects.length);
  const cam = useStore(activeCamera);
  return (
    <footer className="status-bar">
      <span>{n} objects</span>
      <span>Units: m, deg C</span>
      {cam && <span>Active: {cam.name}</span>}
      <span className="spacer" />
      {notice && (
        <span className="notice" onClick={() => setNotice("")} title="Click to dismiss">
          {notice}
        </span>
      )}
      <span className={err ? "bad" : "ok"}>{err || (device ? `Backend ready (${device})` : "Connecting...")}</span>
    </footer>
  );
}

export default function App() {
  const panels = useStore((s) => s.panels);
  const setPanels = useStore((s) => s.setPanels);
  const job = useStore((s) => s.job);
  const dockOpen = useStore((s) => s.dockOpen);
  const setDockOpen = useStore((s) => s.setDockOpen);
  const liveView = useStore((s) => s.liveView);
  const setLiveView = useStore((s) => s.setLiveView);
  const setModels = useStore((s) => s.setModels);
  const setBackendError = useStore((s) => s.setBackendError);

  useEffect(() => {
    const load = () =>
      getModels()
        .then((r) => setModels(r.models, r.device))
        .catch((e) => setBackendError(`Backend offline: ${e.message}`));
    load();
    const t = setInterval(() => {
      if (!useStore.getState().device) load();
    }, 3000);
    return () => clearInterval(t);
  }, [setModels, setBackendError]);

  // Make sure there is an active camera.
  useEffect(() => {
    const s = useStore.getState();
    if (!s.activeCameraId) {
      const cam = activeCamera(s);
      if (cam) useStore.setState({ activeCameraId: cam.id });
    }
  }, []);

  useEffect(() => {
    const onKey = (e) => {
      const tag = e.target?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      const s = useStore.getState();
      const k = e.key.toLowerCase();
      if (k === "q") s.setTool("select");
      else if (k === "w") s.setTool("translate");
      else if (k === "e") s.setTool("rotate");
      else if (k === "r") s.setTool("scale");
      else if (k === "delete" || k === "backspace") s.selectedId && s.remove(s.selectedId);
      else if (k === "escape") s.select(null);
      else if (k === "d" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        s.selectedId && s.duplicate(s.selectedId);
      } else if (k === "1") setView("iso");
      else if (k === "2") setView("front");
      else if (k === "3") setView("top");
      else if (k === "4") setView("right");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="cad">
      <div className="titlebar">
        <strong>Thermal Sim</strong>
        <span>Thermal imaging simulator - Deep Image Prior restoration</span>
      </div>
      <Toolbar />
      <div
        className="workspace"
        style={{
          gridTemplateColumns: `${panels.tree ? "230px" : ""} minmax(0, 1fr) ${panels.props ? "310px" : ""} 44px`,
        }}
      >
        {panels.tree && <ModelTree />}
        <div className="center">
          <div className="viewport-wrap">
            <Viewport />
            <LiveView />
            <div className="hint-keys">W move, E rotate, R scale, Q select, 1-4 views, Del delete</div>
          </div>
          <ResultsDock />
        </div>
        {panels.props && <Properties />}
        <nav className="strip">
          <button className={panels.tree ? "on" : ""} title="Model tree" onClick={() => setPanels({ tree: !panels.tree })}>
            <ListTree size={19} />
          </button>
          <button className={panels.props ? "on" : ""} title="Properties" onClick={() => setPanels({ props: !panels.props })}>
            <SlidersHorizontal size={19} />
          </button>
          <button className={job && dockOpen ? "on" : ""} title="Capture results" disabled={!job} onClick={() => setDockOpen(!dockOpen)}>
            <Aperture size={19} />
          </button>
          <button className={liveView ? "on" : ""} title="Live camera view" onClick={() => setLiveView(!liveView)}>
            <Video size={19} />
          </button>
        </nav>
      </div>
      <StatusBar />
      <InpaintPanel />
    </div>
  );
}
