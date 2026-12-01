"use client";

import { Html, OrbitControls } from "@react-three/drei";
import { Canvas, ThreeEvent, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { api } from "@/lib/api";

type ElemIndex = { id: string; ifc_class: string; category: string; status: string; confidence: number | null; level: string | null; v0: number; vn: number; i0: number; in: number };
type Meta = { center: number[]; count: number; stride: number; bounds_min: number[]; bounds_max: number[]; class_names: string[]; regions: any[] };

// architectural presentation palette (matches the IFC export's "presentation" colour scheme)
const CAT_COLORS: Record<string, string> = {
  wall: "#ece876", slab: "#989a9c", floor: "#989a9c", ceiling: "#ececec", roof: "#565a64", door: "#624228",
  window: "#1c30a8", column: "#e2d6ba", beam: "#c4aa82", stair: "#a0a0a0", space: "#3d8bfd", furniture: "#aa8c69",
  equipment: "#e07a4a", pipe: "#2ec4b6", duct: "#2ec4b6", unclassified: "#7f8c8d", railing: "#464646",
  terrain: "#626874", paving: "#d4b88a", water: "#2c2e34",
};
const CATEGORIES = Object.keys(CAT_COLORS);
const CLASS_COLORS = ["#888888", "#8d6e63", "#43a047", "#ffcc80", "#90a4ae", "#e0e0e0", "#ef5350", "#ab47bc"];

function usePointCloud(buf: ArrayBuffer | null, colorMode: "rgb" | "class") {
  return useMemo(() => {
    if (!buf) return null;
    const f = new Float32Array(buf);
    const u = new Uint8Array(buf);
    const ib = new THREE.InterleavedBuffer(f, 4);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.InterleavedBufferAttribute(ib, 3, 0));
    if (colorMode === "rgb") {
      const cb = new THREE.InterleavedBuffer(u, 16);
      g.setAttribute("color", new THREE.InterleavedBufferAttribute(cb, 3, 12, true));
    } else {
      const n = u.length / 16;
      const col = new Float32Array(n * 3);
      const pal = CLASS_COLORS.map((c) => new THREE.Color(c));
      for (let i = 0; i < n; i++) {
        const c = pal[u[i * 16 + 15]] ?? pal[0];
        col[i * 3] = c.r; col[i * 3 + 1] = c.g; col[i * 3 + 2] = c.b;
      }
      g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    }
    g.computeBoundingSphere();
    return g;
  }, [buf, colorMode]);
}

type CatMesh = { cat: string; geom: THREE.BufferGeometry; items: ElemIndex[]; starts: number[] };

function buildCategoryMeshes(bin: ArrayBuffer, index: { vertex_count: number; items: ElemIndex[] }, hidden: Set<string>,
                             selected: Set<string>, highlightUncertain: boolean): CatMesh[] {
  const V = new Float32Array(bin, 0, index.vertex_count * 3);
  const I = new Uint32Array(bin, index.vertex_count * 12);
  const byCat: Record<string, ElemIndex[]> = {};
  for (const it of index.items) (byCat[it.category] ||= []).push(it);
  const out: CatMesh[] = [];
  for (const [cat, items] of Object.entries(byCat)) {
    const vis = items.filter((it) => !hidden.has(it.id));
    if (!vis.length) continue;
    const nv = vis.reduce((s, it) => s + it.vn, 0);
    const ni = vis.reduce((s, it) => s + it.in, 0);
    const pos = new Float32Array(nv * 3);
    const col = new Float32Array(nv * 3);
    const idx = new Uint32Array(ni);
    const base = new THREE.Color(CAT_COLORS[cat] ?? "#cccccc");
    const unc = new THREE.Color("#ff9f1c");
    const sel = new THREE.Color("#ffe14d");
    let vo = 0, io = 0;
    const starts: number[] = [];
    for (const it of vis) {
      pos.set(V.subarray(it.v0 * 3, (it.v0 + it.vn) * 3), vo * 3);
      const c = selected.has(it.id) ? sel : highlightUncertain && it.status === "uncertain" ? unc : base;
      for (let k = 0; k < it.vn; k++) { col[(vo + k) * 3] = c.r; col[(vo + k) * 3 + 1] = c.g; col[(vo + k) * 3 + 2] = c.b; }
      starts.push(io);
      const src = I.subarray(it.i0, it.i0 + it.in);
      for (let k = 0; k < src.length; k++) idx[io + k] = src[k] - it.v0 + vo;
      vo += it.vn; io += it.in;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    g.computeVertexNormals();
    out.push({ cat, geom: g, items: vis, starts });
  }
  return out;
}

function pickItem(m: CatMesh, faceIndex: number): ElemIndex | null {
  const tri = faceIndex * 3;
  let lo = 0, hi = m.starts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (m.starts[mid] <= tri) lo = mid; else hi = mid - 1;
  }
  return m.items[lo] ?? null;
}

function ZUpCamera({ radius }: { radius: number }) {
  const { camera } = useThree();
  useEffect(() => {
    camera.up.set(0, 0, 1);
    camera.position.set(radius * 0.6, -radius * 0.9, radius * 0.7);
    camera.near = 0.05;
    camera.far = radius * 20;
    camera.lookAt(0, 0, 0);
    camera.updateProjectionMatrix();
  }, [camera, radius]);
  return null;
}

function ClipPlanes({ zMax }: { zMax: number | null }) {
  const { gl } = useThree();
  useEffect(() => {
    gl.localClippingEnabled = true;
    gl.clippingPlanes = zMax == null ? [] : [new THREE.Plane(new THREE.Vector3(0, 0, -1), zMax)];
  }, [gl, zMax]);
  return null;
}

export default function Viewer({ jobId }: { jobId: string }) {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [pts, setPts] = useState<ArrayBuffer | null>(null);
  const [detail, setDetail] = useState<ArrayBuffer | null>(null);
  const [bin, setBin] = useState<ArrayBuffer | null>(null);
  const [index, setIndex] = useState<{ vertex_count: number; items: ElemIndex[] } | null>(null);
  const [model, setModel] = useState<any>(null);
  const [showPts, setShowPts] = useState(true);
  const [showBim, setShowBim] = useState(true);
  const [bimOpacity, setBimOpacity] = useState(0.85);
  const [pointSize, setPointSize] = useState(0.04);
  const [colorMode, setColorMode] = useState<"rgb" | "class">("rgb");
  const [hiddenCats, setHiddenCats] = useState<Set<string>>(new Set(["space", "unclassified"]));
  const [hiddenEls, setHiddenEls] = useState<Set<string>>(new Set());
  const [selected, setSelected] = useState<string[]>([]);
  const [uncertainHl, setUncertainHl] = useState(true);
  const [level, setLevel] = useState<string>("");
  const [tool, setTool] = useState<"select" | "measure" | "addwall">("select");
  const [measure, setMeasure] = useState<THREE.Vector3[]>([]);
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const reloadModel = () => api.get<any>(`/api/jobs/${jobId}/model`).then(setModel);
  const reloadMeshes = () =>
    Promise.all([api.binary(`/api/jobs/${jobId}/viewer/elements?binary=true`), api.get<any>(`/api/jobs/${jobId}/viewer/elements`)])
      .then(([b, i]) => { setBin(b); setIndex(i); });

  useEffect(() => {
    api.get<Meta>(`/api/jobs/${jobId}/viewer/meta`).then(setMeta).catch((e) => setMsg(e.message));
    api.binary(`/api/jobs/${jobId}/viewer/points`).then(setPts).catch(() => null);
    reloadMeshes().catch(() => null);
    reloadModel().catch(() => null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId]);

  const cloud = usePointCloud(pts, colorMode);
  const detailCloud = usePointCloud(detail, "rgb");
  const hidden = useMemo(() => {
    const h = new Set(hiddenEls);
    index?.items.forEach((it) => {
      if (hiddenCats.has(it.category)) h.add(it.id);
      if (level && it.level && it.level !== level) h.add(it.id);
    });
    return h;
  }, [index, hiddenCats, hiddenEls, level]);
  const meshes = useMemo(() => (bin && index ? buildCategoryMeshes(bin, index, hidden, new Set(selected), uncertainHl) : []),
    [bin, index, hidden, selected, uncertainHl]);
  const elements: Record<string, any> = useMemo(() => Object.fromEntries((model?.elements ?? []).map((e: any) => [e.id, e])), [model]);
  const center = meta?.center ?? [0, 0, 0];
  const radius = meta ? Math.max(...meta.bounds_max.map((v, i) => v - meta.bounds_min[i])) * 0.6 : 50;
  const lv = model?.levels?.find((l: any) => l.id === level);
  const zClip = lv ? lv.elevation + lv.height - center[2] - 0.05 : null;
  const sel = selected.length === 1 ? elements[selected[0]] : null;

  function onMeshClick(m: CatMesh, e: ThreeEvent<MouseEvent>) {
    e.stopPropagation();
    if (tool !== "select") return onPick(e);
    const it = e.faceIndex != null ? pickItem(m, e.faceIndex) : null;
    if (!it) return;
    setSelected((s) => (e.shiftKey ? (s.includes(it.id) ? s.filter((x) => x !== it.id) : [...s, it.id]) : [it.id]));
  }

  function onPick(e: ThreeEvent<MouseEvent>) {
    if (tool === "select") return;
    e.stopPropagation();
    setMeasure((m) => (m.length >= 2 ? [e.point.clone()] : [...m, e.point.clone()]));
  }

  async function correct(op: any) {
    setBusy(true);
    setMsg(null);
    try {
      await api.post(`/api/jobs/${jobId}/corrections`, op);
      await reloadModel();
      setMsg("Saved. IFC, Revit package and viewer meshes are being regenerated…");
      const wait = async () => {
        const j = await api.get<any>(`/api/jobs/${jobId}`);
        if (j.status === "running") return setTimeout(wait, 2500);
        await reloadMeshes();
        setMsg(j.status === "completed" ? "Model re-exported." : `Re-export ${j.status}: ${j.error ?? ""}`);
      };
      setTimeout(wait, 2500);
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function loadDetail() {
    if (!sel && !model) return;
    const b = sel?.properties?.building;
    const region = meta?.regions.find((r: any) => r.id === b) ?? meta?.regions[0];
    if (!region) return;
    setMsg(`Loading 2 cm detail cloud for ${region.id}…`);
    const [x0, y0] = region.bbox_min, [x1, y1] = region.bbox_max;
    const buf = await api.binary(`/api/jobs/${jobId}/viewer/region?x0=${x0 - 1}&y0=${y0 - 1}&x1=${x1 + 1}&y1=${y1 + 1}&voxel=0.02`);
    setDetail(buf);
    setMsg(`Detail cloud: ${(buf.byteLength / 16).toLocaleString()} points`);
  }

  const dist = measure.length === 2 ? measure[0].distanceTo(measure[1]) : null;
  const addWallFromMeasure = () => {
    if (measure.length !== 2) return;
    const a = [measure[0].x + center[0], measure[0].y + center[1]];
    const b = [measure[1].x + center[0], measure[1].y + center[1]];
    const base = lv ? lv.elevation : Math.min(measure[0].z, measure[1].z) + center[2];
    correct({ op: "add", element: { category: "wall", level_id: level || model?.levels?.[0]?.id,
      geometry: { kind: "wall", start: a, end: b, thickness: 0.15, base_z: base, height: lv?.height ?? 2.7, top_profile: null },
      properties: { building: sel?.properties?.building ?? null, IsExternal: false, thickness_source: "user" } } });
    setMeasure([]);
  };

  return (
    <div className="grid h-[calc(100vh-7rem)] grid-cols-12 gap-4">
      <aside className="col-span-3 space-y-4 overflow-y-auto pr-1 text-sm">
        <div className="card space-y-2">
          <div className="label">Layers</div>
          <label className="flex items-center gap-2"><input type="checkbox" checked={showPts} onChange={(e) => setShowPts(e.target.checked)} /> Point cloud ({meta?.count.toLocaleString() ?? "…"})</label>
          <label className="flex items-center gap-2"><input type="checkbox" checked={showBim} onChange={(e) => setShowBim(e.target.checked)} /> Reconstructed BIM ({index?.items.length ?? "…"})</label>
          <label className="flex items-center gap-2"><input type="checkbox" checked={uncertainHl} onChange={(e) => setUncertainHl(e.target.checked)} /> Highlight uncertain elements</label>
          <div className="flex items-center gap-2">BIM opacity <input type="range" min={0.1} max={1} step={0.05} value={bimOpacity} onChange={(e) => setBimOpacity(Number(e.target.value))} /></div>
          <div className="flex items-center gap-2">Point size <input type="range" min={0.01} max={0.15} step={0.005} value={pointSize} onChange={(e) => setPointSize(Number(e.target.value))} /></div>
          <div className="flex gap-2">
            <button className={`btn-ghost ${colorMode === "rgb" ? "bg-ink-800" : ""}`} onClick={() => setColorMode("rgb")}>RGB</button>
            <button className={`btn-ghost ${colorMode === "class" ? "bg-ink-800" : ""}`} onClick={() => setColorMode("class")}>Classes</button>
            <button className="btn-ghost" onClick={loadDetail}>Detail cloud</button>
          </div>
          <div>
            <div className="label mt-2">Level</div>
            <select className="input" value={level} onChange={(e) => setLevel(e.target.value)}>
              <option value="">All levels</option>
              {model?.levels?.map((l: any) => <option key={l.id} value={l.id}>{l.name} ({l.elevation.toFixed(2)} m)</option>)}
            </select>
          </div>
        </div>
        <div className="card space-y-1">
          <div className="label">Categories</div>
          {CATEGORIES.filter((c) => index?.items.some((i) => i.category === c)).map((c) => {
            const n = index!.items.filter((i) => i.category === c).length;
            const u = index!.items.filter((i) => i.category === c && i.status === "uncertain").length;
            return (
              <label key={c} className="flex items-center gap-2">
                <input type="checkbox" checked={!hiddenCats.has(c)} onChange={(e) => setHiddenCats((s) => { const x = new Set(s); e.target.checked ? x.delete(c) : x.add(c); return x; })} />
                <span className="inline-block h-3 w-3 rounded" style={{ background: CAT_COLORS[c] }} />
                {c} <span className="text-ink-400">{n}{u ? ` · ${u} uncertain` : ""}</span>
              </label>
            );
          })}
          {hiddenEls.size > 0 && <button className="btn-ghost mt-2" onClick={() => setHiddenEls(new Set())}>Show {hiddenEls.size} hidden element(s)</button>}
        </div>
        <div className="card space-y-2">
          <div className="label">Tools</div>
          <div className="flex flex-wrap gap-2">
            {(["select", "measure", "addwall"] as const).map((t) => (
              <button key={t} className={`btn-ghost ${tool === t ? "bg-ink-800 text-accent-400" : ""}`} onClick={() => { setTool(t); setMeasure([]); }}>
                {t === "addwall" ? "Add wall" : t[0].toUpperCase() + t.slice(1)}
              </button>
            ))}
          </div>
          {tool !== "select" && <p className="text-xs text-ink-400">Click two points on the point cloud or model.</p>}
          {dist != null && <div>Distance: <b>{dist.toFixed(3)} m</b> (Δz {(measure[1].z - measure[0].z).toFixed(3)} m)</div>}
          {tool === "addwall" && measure.length === 2 && <button className="btn" disabled={busy} onClick={addWallFromMeasure}>Create wall along this line</button>}
          <AddLevel busy={busy} onAdd={(name, elevation) => correct({ op: "add_level", name, elevation })} />
          {selected.length > 1 && (
            <div className="space-y-1">
              <div>{selected.length} elements selected</div>
              <button className="btn-ghost" disabled={busy} onClick={() => correct({ op: "merge", element_ids: selected })}>Merge walls</button>
            </div>
          )}
        </div>
        {msg && <div className="card text-xs text-ink-200">{msg}</div>}
      </aside>

      <div className="col-span-6 overflow-hidden rounded-xl border border-ink-700 bg-black">
        <Canvas camera={{ fov: 50 }} onPointerMissed={() => tool === "select" && setSelected([])}>
          <ZUpCamera radius={radius} />
          <ClipPlanes zMax={zClip} />
          <ambientLight intensity={0.6} />
          <directionalLight position={[50, -80, 120]} intensity={0.9} />
          <OrbitControls makeDefault enableDamping />
          {showPts && cloud && (
            <points geometry={cloud} onClick={onPick}>
              <pointsMaterial size={pointSize} vertexColors sizeAttenuation />
            </points>
          )}
          {showPts && detailCloud && (
            <points geometry={detailCloud} onClick={onPick}>
              <pointsMaterial size={pointSize * 0.5} vertexColors sizeAttenuation />
            </points>
          )}
          {showBim && meshes.map((m) => (
            <mesh key={m.cat} geometry={m.geom} onClick={(e) => onMeshClick(m, e)}>
              <meshStandardMaterial vertexColors transparent opacity={m.cat === "space" ? 0.15 : bimOpacity} side={THREE.DoubleSide}
                depthWrite={bimOpacity > 0.95} roughness={0.8} />
            </mesh>
          ))}
          {measure.map((p, i) => (
            <mesh key={i} position={p}><sphereGeometry args={[0.05, 12, 12]} /><meshBasicMaterial color="#ffe14d" /></mesh>
          ))}
          {measure.length === 2 && (
            <>
              <line>
                <bufferGeometry attach="geometry" onUpdate={(g) => g.setFromPoints(measure)} />
                <lineBasicMaterial color="#ffe14d" />
              </line>
              <Html position={measure[0].clone().add(measure[1]).multiplyScalar(0.5)}>
                <div className="rounded bg-black/80 px-2 py-0.5 text-xs text-yellow-200">{dist!.toFixed(3)} m</div>
              </Html>
            </>
          )}
        </Canvas>
      </div>

      <aside className="col-span-3 overflow-y-auto text-sm">
        {sel ? <Inspector el={sel} model={model} busy={busy} correct={correct} hide={() => setHiddenEls((s) => new Set([...s, sel.id]))} />
          : <div className="card text-ink-400">Select an element (shift-click to multi-select). Orange = uncertain, needs review.</div>}
      </aside>
    </div>
  );
}

function Inspector({ el, model, busy, correct, hide }: { el: any; model: any; busy: boolean; correct: (op: any) => void; hide: () => void }) {
  const g = el.geometry;
  const q = el.quality || {};
  const [cat, setCat] = useState(el.category);
  const [th, setTh] = useState(g.thickness ?? 0.15);
  const [op, setOp] = useState({ width: g.width, height: g.height, sill: g.sill, offset: g.offset });
  const [splitAt, setSplitAt] = useState(0);
  const [mv, setMv] = useState({ dx: 0, dy: 0, dz: 0, rotate_deg: 0 });
  const [mat, setMat] = useState<string>(el.material ?? "");
  const [roofEd, setRoofEd] = useState({ dz: 0, pitch_delta_deg: 0 });
  useEffect(() => {
    setCat(el.category); setTh(el.geometry.thickness ?? 0.15);
    setOp({ width: el.geometry.width, height: el.geometry.height, sill: el.geometry.sill, offset: el.geometry.offset });
  }, [el]);
  const length = g.kind === "wall" ? Math.hypot(g.end[0] - g.start[0], g.end[1] - g.start[1]) : null;
  const mm = (v: number | undefined) => (v == null ? "–" : `${(v * 1000).toFixed(1)} mm`);
  return (
    <div className="space-y-4">
      <div className="card space-y-1">
        <div className="label">{el.ifc_class}</div>
        <div className="font-semibold">{el.name} <span className="font-mono text-xs text-ink-400">{el.id}</span></div>
        <div>Status: <b>{el.status}</b>{el.locked && " (approved, locked)"} · confidence {el.confidence?.toFixed(2)}</div>
        <div>Classification confidence: {el.classification_confidence?.toFixed(2) ?? "–"}</div>
        <div>Level: {model?.levels?.find((l: any) => l.id === el.level_id)?.name ?? el.level_id ?? "–"} · building {el.properties?.building ?? "–"}</div>
        {length != null && <div>Length {length.toFixed(3)} m · thickness {(g.thickness * 1000).toFixed(0)} mm ({el.properties?.thickness_source}) · height {g.height.toFixed(3)} m</div>}
        {g.kind === "opening" && <div>Width {g.width.toFixed(3)} · height {g.height.toFixed(3)} · sill {g.sill.toFixed(3)} m</div>}
        <div className="text-xs text-ink-400">Method: {el.source?.method} · points {el.source?.point_count ?? "–"}</div>
      </div>
      <div className="card space-y-1">
        <div className="label">Deviation vs. scan</div>
        {q.evaluated ? (
          <>
            <div>Mean {mm(q.p2s_mean)} · median {mm(q.p2s_median)} · P95 {mm(q.p2s_p95)}</div>
            <div>Hausdorff scan→model {mm(q.hausdorff_scan_to_model)} · model→scan {mm(q.hausdorff_model_to_scan)}</div>
            <div>Coverage {q.coverage != null ? `${Math.round(q.coverage * 100)}%` : "–"} · missing {q.missing_area_m2?.toFixed(2) ?? "–"} m²</div>
            <div>Chamfer {mm(q.chamfer)} · associated pts {q.associated_points?.toLocaleString()}</div>
            {q.flags?.length > 0 && <div className="text-amber-300">Flags: {q.flags.join(", ")}</div>}
          </>
        ) : <div className="text-ink-400">{q.reason ?? "not evaluated"}</div>}
      </div>
      <div className="card space-y-2">
        <div className="label">Corrections</div>
        <div className="flex gap-2">
          <select className="input" value={cat} onChange={(e) => setCat(e.target.value)}>
            {CATEGORIES.map((c) => <option key={c}>{c}</option>)}
          </select>
          <button className="btn-ghost" disabled={busy || cat === el.category} onClick={() => correct({ op: "reclassify", element_id: el.id, category: cat })}>Reclassify</button>
        </div>
        {g.kind === "wall" && (
          <>
            <div className="flex items-center gap-2">
              <span className="w-28">Thickness (m)</span>
              <input className="input" type="number" step={0.005} value={th} onChange={(e) => setTh(Number(e.target.value))} />
              <button className="btn-ghost" disabled={busy} onClick={() => correct({ op: "update_geometry", element_id: el.id, geometry: { thickness: th } })}>Set</button>
            </div>
            <div className="flex items-center gap-2">
              <span className="w-28">Split at (m)</span>
              <input className="input" type="number" step={0.05} value={splitAt} onChange={(e) => setSplitAt(Number(e.target.value))} />
              <button className="btn-ghost" disabled={busy || !(splitAt > 0 && splitAt < (length ?? 0))} onClick={() => correct({ op: "split", element_id: el.id, at: splitAt })}>Split</button>
            </div>
          </>
        )}
        {g.kind === "opening" && (
          <div className="grid grid-cols-2 gap-2">
            {(["offset", "width", "height", "sill"] as const).map((k) => (
              <label key={k} className="text-xs">{k}
                <input className="input" type="number" step={0.01} value={op[k] ?? 0} onChange={(e) => setOp({ ...op, [k]: Number(e.target.value) })} />
              </label>
            ))}
            <button className="btn-ghost col-span-2" disabled={busy} onClick={() => correct({ op: "update_geometry", element_id: el.id, geometry: op })}>Apply opening dimensions</button>
          </div>
        )}
        <div className="grid grid-cols-4 gap-2">
          {(["dx", "dy", "dz", "rotate_deg"] as const).map((k) => (
            <label key={k} className="text-xs">{k === "rotate_deg" ? "rotate °" : `${k} (m)`}
              <input className="input" type="number" step={k === "rotate_deg" ? 0.5 : 0.01} value={mv[k]}
                     onChange={(e) => setMv({ ...mv, [k]: Number(e.target.value) })} />
            </label>
          ))}
          <button className="btn-ghost col-span-4" disabled={busy || el.locked || (!mv.dx && !mv.dy && !mv.dz && !mv.rotate_deg)}
                  onClick={() => correct({ op: "transform", element_id: el.id, ...mv })}>Move / rotate</button>
        </div>
        <div className="flex items-center gap-2">
          <span className="w-28">Material</span>
          <input className="input" value={mat} onChange={(e) => setMat(e.target.value)} />
          <button className="btn-ghost" disabled={busy || !mat} onClick={() => correct({ op: "set_material", element_id: el.id, material: mat })}>Set</button>
        </div>
        {el.category === "roof" && (
          <div className="grid grid-cols-2 gap-2">
            <label className="text-xs">raise / lower (m)
              <input className="input" type="number" step={0.01} value={roofEd.dz} onChange={(e) => setRoofEd({ ...roofEd, dz: Number(e.target.value) })} />
            </label>
            <label className="text-xs">pitch change (°)
              <input className="input" type="number" step={0.5} value={roofEd.pitch_delta_deg} onChange={(e) => setRoofEd({ ...roofEd, pitch_delta_deg: Number(e.target.value) })} />
            </label>
            <button className="btn-ghost col-span-2" disabled={busy || (!roofEd.dz && !roofEd.pitch_delta_deg)}
                    onClick={() => correct({ op: "roof_edit", element_id: el.id, ...roofEd })}>Apply roof edit</button>
          </div>
        )}
        <div className="flex flex-wrap gap-2 pt-1">
          <button className="btn" disabled={busy || el.locked} onClick={() => correct({ op: "approve", element_id: el.id })}>Approve</button>
          <button className="btn-ghost text-rose-300" disabled={busy || el.locked} onClick={() => correct({ op: "delete", element_id: el.id })}>Delete (false detection)</button>
          <button className="btn-ghost" onClick={hide}>Hide</button>
        </div>
      </div>
      <details className="card">
        <summary className="cursor-pointer text-xs text-ink-400">Raw properties</summary>
        <pre className="mt-2 whitespace-pre-wrap text-xs">{JSON.stringify({ geometry: g, properties: el.properties, relations: el.relations }, null, 1)}</pre>
      </details>
    </div>
  );
}


function AddLevel({ busy, onAdd }: { busy: boolean; onAdd: (name: string, elevation: number) => void }) {
  const [name, setName] = useState("");
  const [z, setZ] = useState<number>(0);
  return (
    <div className="flex items-center gap-2">
      <input className="input" placeholder="New level name" value={name} onChange={(e) => setName(e.target.value)} />
      <input className="input w-24" type="number" step={0.01} value={z} onChange={(e) => setZ(Number(e.target.value))} title="elevation (m, model coordinates)" />
      <button className="btn-ghost" disabled={busy} onClick={() => onAdd(name || `Level ${z.toFixed(2)}`, z)}>Add level</button>
    </div>
  );
}
