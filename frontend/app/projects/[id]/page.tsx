"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, fmtBytes, fmtTime, Project, statusColor, UploadInfo } from "@/lib/api";
import { ResumableUpload, UploadProgress } from "@/lib/upload";

type Cfg = Record<string, any>;
const LODS = [100, 200, 300, 350, 400];

export default function ProjectPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const [p, setP] = useState<Project | null>(null);
  const [cfg, setCfg] = useState<Cfg | null>(null);
  const [progress, setProgress] = useState<Record<string, UploadProgress>>({});
  const [selected, setSelected] = useState<string[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const uploads = useRef<Record<string, ResumableUpload>>({});
  const fileInput = useRef<HTMLInputElement>(null);

  const load = useCallback(() => api.get<Project>(`/api/projects/${id}`).then(setP).catch((e) => setErr(e.message)), [id]);

  useEffect(() => {
    load();
    Promise.all([api.get<{ defaults: Cfg }>("/api/config/defaults"), api.get<Project>(`/api/projects/${id}`)])
      .then(([d, proj]) => setCfg({ ...d.defaults, ...(proj.config || {}) }))
      .catch(() => null);
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, [id, load]);

  function addFiles(files: FileList | File[]) {
    for (const f of Array.from(files)) {
      const ext = f.name.toLowerCase().split(".").pop();
      if (!["e57", "las", "laz", "ply", "xyz", "txt", "csv", "pts", "obj"].includes(ext || "")) {
        setErr(ext === "rcp" || ext === "rcs"
          ? `${f.name}: ReCap RCP/RCS is closed - export it from ReCap as E57 and upload that`
          : `${f.name}: supported formats are E57, LAS, LAZ, PLY, XYZ/TXT/CSV, PTS, OBJ`);
        continue;
      }
      const key = `${f.name}:${f.size}`;
      const up = new ResumableUpload(id, f, (pr) => setProgress((s) => ({ ...s, [key]: pr })));
      uploads.current[key] = up;
      up.start()
        .then((info) => {
          setSelected((s) => [...new Set([...s, info.id])]);
          load();
        })
        .catch((e) => e.message !== "paused" && setErr(`${f.name}: ${e.message}`));
    }
  }

  async function saveConfig() {
    if (!cfg) return;
    try {
      await api.put(`/api/projects/${id}/config`, cfg);
      setErr(null);
    } catch (e: any) {
      setErr(e.message);
    }
  }

  async function startJob() {
    try {
      await saveConfig();
      const j = await api.post<{ id: string }>(`/api/projects/${id}/jobs`, { upload_ids: selected, config: cfg });
      router.push(`/jobs/${j.id}`);
    } catch (e: any) {
      setErr(e.message);
    }
  }

  const set = (k: string, v: any) => setCfg((c) => ({ ...(c || {}), [k]: v }));
  const ready = (p?.uploads || []).filter((u) => u.status === "ready");

  return (
    <div className="space-y-6">
      <div>
        <Link href="/" className="text-xs text-ink-400 hover:text-ink-200">← Dashboard</Link>
        <h1 className="text-2xl font-bold">{p?.name ?? "…"}</h1>
        <p className="text-sm text-ink-400">{p?.description}</p>
      </div>
      {err && <div className="card border-rose-700 text-sm text-rose-300" onClick={() => setErr(null)}>{err}</div>}
      <div className="grid gap-6 lg:grid-cols-3">
        <section className="card space-y-4 lg:col-span-2">
          <h2 className="font-semibold">Point cloud upload</h2>
          <div
            onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); addFiles(e.dataTransfer.files); }}
            onClick={() => fileInput.current?.click()}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center ${drag ? "border-accent-400 bg-ink-800" : "border-ink-600"}`}
          >
            <div className="font-semibold">Drop E57 / LAS / LAZ / PLY / XYZ / PTS / OBJ files here</div>
            <div className="text-sm text-ink-400">Multi-GB files are uploaded in 64 MB chunks and resume automatically after interruptions.</div>
            <input ref={fileInput} type="file" multiple accept=".e57,.las,.laz,.ply,.xyz,.txt,.csv,.pts,.obj" className="hidden" onChange={(e) => e.target.files && addFiles(e.target.files)} />
          </div>
          {Object.entries(progress).map(([k, pr]) => (
            <div key={k} className="text-sm">
              <div className="flex justify-between">
                <span>{k.split(":")[0]}</span>
                <span className="text-ink-400">
                  {pr.state} · {fmtBytes(pr.sent)} / {fmtBytes(pr.total)} {pr.rate > 0 && `· ${fmtBytes(pr.rate)}/s`}
                </span>
              </div>
              <div className="mt-1 h-1.5 rounded bg-ink-700"><div className="h-1.5 rounded bg-accent-500" style={{ width: `${(pr.sent / pr.total) * 100}%` }} /></div>
              {pr.state === "uploading" && <button className="btn-ghost mt-1 text-xs" onClick={() => uploads.current[k]?.abort()}>Pause</button>}
              {pr.state === "paused" && <button className="btn-ghost mt-1 text-xs" onClick={() => uploads.current[k]?.start().then(load).catch(() => null)}>Resume</button>}
              {pr.error && <div className="text-rose-300">{pr.error}</div>}
            </div>
          ))}
          <table className="data">
            <thead><tr><th></th><th>File</th><th>Size</th><th>Points</th><th>Status</th><th>Uploaded</th></tr></thead>
            <tbody>
              {p?.uploads.map((u: UploadInfo) => (
                <tr key={u.id}>
                  <td>
                    <input type="checkbox" disabled={u.status !== "ready"} checked={selected.includes(u.id)}
                      onChange={(e) => setSelected((s) => (e.target.checked ? [...s, u.id] : s.filter((x) => x !== u.id)))} />
                  </td>
                  <td>{u.filename}</td>
                  <td>{fmtBytes(u.size)}</td>
                  <td>{u.metadata?.point_count?.toLocaleString() ?? "–"}</td>
                  <td><span className={`pill ${statusColor(u.status)}`}>{u.status}</span>{u.error && <div className="text-xs text-rose-300">{u.error}</div>}</td>
                  <td className="text-xs text-ink-400">{fmtTime(u.created)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
        <section className="card space-y-3">
          <h2 className="font-semibold">Reconstruction configuration</h2>
          {cfg && (
            <>
              <div>
                <label className="label">Target LOD</label>
                <select className="input" value={cfg.target_lod} onChange={(e) => set("target_lod", Number(e.target.value))}>
                  {LODS.map((l) => <option key={l} value={l}>LOD {l}</option>)}
                </select>
              </div>
              <div className="grid grid-cols-2 gap-2 text-sm">
                {[
                  ["scope_architecture", "Architecture"],
                  ["scope_structure", "Structure"],
                  ["interior", "Interior"],
                  ["exterior", "Exterior / site walls"],
                  ["object_detection", "Object detection"],
                  ["mep_detection", "MEP detection"],
                  ["use_gpu", "Use GPU"],
                ].map(([k, l]) => (
                  <label key={k} className="flex items-center gap-2">
                    <input type="checkbox" checked={!!cfg[k]} onChange={(e) => set(k, e.target.checked)} /> {l}
                  </label>
                ))}
              </div>
              <div>
                <label className="label">Geometric tolerance (mm)</label>
                <input className="input" type="number" min={1} max={500} value={Math.round(cfg.tolerance * 1000)}
                  onChange={(e) => set("tolerance", Number(e.target.value) / 1000)} />
              </div>
              <div>
                <label className="label">Semantic model</label>
                <select className="input" value={cfg.segmentation_model} onChange={(e) => set("segmentation_model", e.target.value)}>
                  <option value="s3dis">PTv3 (S3DIS, indoor) + geometry</option>
                  <option value="geometric">Geometry only</option>
                </select>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="label">Min wall thickness (m)</label>
                  <input className="input" type="number" step={0.01} value={cfg.min_wall_thickness} onChange={(e) => set("min_wall_thickness", Number(e.target.value))} />
                </div>
                <div>
                  <label className="label">Max wall thickness (m)</label>
                  <input className="input" type="number" step={0.01} value={cfg.max_wall_thickness} onChange={(e) => set("max_wall_thickness", Number(e.target.value))} />
                </div>
              </div>
              <div>
                <label className="label">Coordinates</label>
                <label className="flex items-center gap-2 text-sm">
                  <input type="checkbox" checked={!!cfg.keep_original_coordinates} onChange={(e) => set("keep_original_coordinates", e.target.checked)} />
                  Keep original / georeferenced coordinates
                </label>
              </div>
              <div className="flex gap-2 pt-2">
                <button className="btn-ghost" onClick={saveConfig}>Save</button>
                <button className="btn" disabled={selected.length === 0} onClick={startJob}>
                  Start reconstruction ({selected.length} file{selected.length === 1 ? "" : "s"})
                </button>
              </div>
              {ready.length > 0 && selected.length === 0 && <p className="text-xs text-ink-400">Select verified uploads to process.</p>}
            </>
          )}
        </section>
      </div>
      <section className="card">
        <h2 className="mb-3 font-semibold">Jobs</h2>
        <table className="data">
          <thead><tr><th>Job</th><th>Status</th><th>Progress</th><th>LOD</th><th>Created</th></tr></thead>
          <tbody>
            {p?.jobs.map((j) => (
              <tr key={j.id}>
                <td><Link href={`/jobs/${j.id}`} className="font-mono text-accent-400">{j.id.slice(0, 8)}</Link></td>
                <td><span className={`pill ${statusColor(j.status)}`}>{j.status}</span></td>
                <td>{Math.round(j.progress * 100)}%</td>
                <td>{String(j.config?.target_lod ?? "")}</td>
                <td className="text-xs text-ink-400">{fmtTime(j.created)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
