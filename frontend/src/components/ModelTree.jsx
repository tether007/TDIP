import { Box, Camera, Circle, Cone, Cylinder, Eye, EyeOff, Image as ImageIcon, Package, Square, Torus } from "lucide-react";
import { useStore } from "../store.js";

const ICONS = {
  box: Box,
  cylinder: Cylinder,
  sphere: Circle,
  cone: Cone,
  torus: Torus,
  plane: Square,
  import: Package,
  image: ImageIcon,
  camera: Camera,
};

export default function ModelTree() {
  const objects = useStore((s) => s.objects);
  const selectedId = useStore((s) => s.selectedId);
  const activeId = useStore((s) => s.activeCameraId);
  const select = useStore((s) => s.select);
  const update = useStore((s) => s.update);

  const cameras = objects.filter((o) => o.kind === "camera");
  const targets = objects.filter((o) => o.kind !== "camera");

  const row = (o) => {
    const Icon = ICONS[o.kind] || Box;
    return (
      <li
        key={o.id}
        className={`${selectedId === o.id ? "sel" : ""} ${o.visible ? "" : "hidden-obj"}`}
        onClick={() => select(o.id)}
      >
        <Icon size={14} />
        <span className="name">{o.name}</span>
        {o.kind === "camera" && o.id === (activeId ?? cameras[0]?.id) && <span className="pill">active</span>}
        <button
          className="icon-btn"
          title={o.visible ? "Hide" : "Show"}
          onClick={(e) => {
            e.stopPropagation();
            update(o.id, { visible: !o.visible });
          }}
        >
          {o.visible ? <Eye size={13} /> : <EyeOff size={13} />}
        </button>
      </li>
    );
  };

  return (
    <aside className="tree">
      <h3>Model tree</h3>
      <div className="tree-scroll">
        <div className="tree-group">Thermal equipment</div>
        <ul>{cameras.map(row)}</ul>
        <div className="tree-group">Scene objects</div>
        <ul>{targets.map(row)}</ul>
        <div className="tree-group clickable" onClick={() => select(null)}>
          Environment
        </div>
      </div>
    </aside>
  );
}
