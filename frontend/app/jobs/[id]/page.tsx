"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { api, JobSummary, STAGE_LABELS, statusColor } from "@/lib/api";

const mm = (v?: number | null) => (v == null ? "–" : `${(v * 1000).toFixed(1)} mm`);
const pct = (v?: number | null) => (v == null ? "–" : `${Math.round(v * 100)}%`);

export default function JobPage() {
  const { id } = useParams<{ id: string }>();
  const [j, setJ] = useState<JobSummary | null>(null);
  const [report, setReport] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const load = () =>
      api.get<JobSummary>(`/api/jobs/${id}`).then((x) => {
        if (!alive) return;
        setJ(x);
        if (x.results.report_json && !report) api.get(`/api/jobs/${id}/files/report_json`).then(setReport).catch(() => null);
      }).catch((e) => setErr(e.message));
    load();
    const t = setInterval(load, 2000);
    return () => { alive = false; clearInterval(t); };
  }, [id, report]);

  if (!j) return <div className="text-ink-400">{err ?? "Loading…"}</div>;
  const running = j.status === "running";
  const val = j.stage_results?.validation;
  const ifc = j.stage_results?.ifc_export;
  const asm = j.stage_results?.assembly;
  const scene = j.stage_results?.scene;
  const ingest = j.stage_results?.ingest;
  const seg = j.stage_results?.segmentation;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <Link href={`/projects/${j.project_id}`} className="text-xs text-ink-400 hover:text-ink-200">← Project</Link>
          <h1 className="text-2xl font-bold">Job <span className="font-mono">{j.id.slice(0, 8)}</span> <span className={`pill align-middle ${statusColor(j.status)}`}>{j.status}</span></h1>
          {j.error && <p className="text-sm text-rose-300">{j.error}</p>}
        </div>
        <div className="flex flex-wrap gap-2">
          {running && <button className="btn-ghost" onClick={() => api.post(`/api/jobs/${id}/cancel`)}>Cancel</button>}
          {["failed", "cancelled", "interrupted", "partial"].includes(j.status) && (
            <button className="btn-ghost" onClick={() => api.post(`/api/jobs/${id}/resume`, {})}>Resume from checkpoint</button>
          )}
          {j.results.model && <Link className="btn" href={`/jobs/${id}/viewer`}>Open 3D viewer</Link>}
        </div>
      </div>

      <section className="card">
        <h2 className="mb-3 font-semibold">Processing</h2>
        <ol className="space-y-2">
          {Object.keys(STAGE_LABELS).map((s) => {
            const st = j.stages[s] || { status: "pending" };
            return (
              <li key={s} className="grid grid-cols-12 items-center gap-3 text-sm">
                <span className="col-span-4">{STAGE_LABELS[s]}</span>
                <span className="col-span-2"><span className={`pill ${statusColor(st.status)}`}>{st.status}</span></span>
                <div className="col-span-3 h-1.5 rounded bg-ink-700">
                  <div className="h-1.5 rounded bg-accent-500" style={{ width: `${(st.status === "done" ? 1 : st.progress ?? 0) * 100}%` }} />
                </div>
                <span className="col-span-3 truncate text-xs text-ink-400">{st.error ?? st.message ?? (st.seconds ? `${st.seconds.toFixed(0)} s` : "")}</span>
              </li>
            );
          })}
        </ol>
      </section>

      <div className="grid gap-6 lg:grid-cols-3">
        <section className="card space-y-2 text-sm">
          <h2 className="font-semibold">Input & scene</h2>
          <div>Points: <b>{ingest?.points?.toLocaleString() ?? "–"}</b> · scans: {ingest?.scans ?? "–"} · colour: {String(ingest?.has_color ?? "–")}</div>
          <div>CRS: {ingest?.crs_epsg ? `EPSG:${ingest.crs_epsg}` : ingest?.crs_wkt ? "WKT declared" : "not declared (local coordinates kept)"}</div>
          <div>Buildings: <b>{scene?.buildings ?? "–"}</b> · free-standing walls: {scene?.freestanding_walls ?? "–"}</div>
          <div>AI segmentation: {seg ? (seg.dl_available ? `${seg.model} on ${seg.device}, ${seg.points_labelled?.toLocaleString()} pts` : `not used — ${seg.reason ?? seg.note}`) : "–"}</div>
        </section>
        <section className="card space-y-2 text-sm">
          <h2 className="font-semibold">Validation (original resolution)</h2>
          <div>Mean deviation: <b>{mm(val?.overall?.weighted_mean_deviation_m)}</b></div>
          <div>Median deviation: <b>{mm(val?.overall?.weighted_median_deviation_m)}</b></div>
          <div>95th percentile: <b>{mm(val?.overall?.weighted_p95_deviation_m)}</b></div>
          <div>ICP residual: {mm(val?.icp?.residual_translation_m)} / {val?.icp?.residual_rotation_deg?.toFixed(3) ?? "–"}°</div>
          <div>Issues: {val?.issues ?? "–"} · uncertain elements: {val?.uncertain ?? "–"}</div>
        </section>
        <section className="card space-y-2 text-sm">
          <h2 className="font-semibold">Results</h2>
          <div className="flex flex-wrap gap-2">
            {[
              ["ifc", "IFC model"],
              ["revit_package", "Revit package"],
              ["report", "Quality report"],
              ["validation", "Deviation report"],
              ["model", "Element metadata"],
              ["log", "Processing log"],
            ].map(([k, l]) => (
              <a key={k} className={`btn-ghost ${j.results[k] ? "" : "pointer-events-none opacity-40"}`} href={api.fileUrl(id, k)} target={k === "report" ? "_blank" : undefined}>
                {l}
              </a>
            ))}
          </div>
          <div className="text-xs text-ink-400">
            IFC: {ifc ? `${ifc.products} products, valid=${String(ifc.valid)}, schema errors ${ifc.schema_errors}` : "–"}
          </div>
          <div className="text-xs text-ink-400">
            The RVT is created inside Revit by the Scan2BIM add-in (Add-ins → Scan2BIM → Import job {j.id.slice(0, 8)}).
          </div>
        </section>
      </div>

      {asm && (
        <section className="card">
          <h2 className="mb-3 font-semibold">Elements</h2>
          <table className="data">
            <thead><tr><th>Category</th><th>Count</th><th>Uncertain</th><th>Mean deviation</th><th>Median P95</th><th>Coverage</th><th>Confidence</th></tr></thead>
            <tbody>
              {Object.entries((report?.by_category ?? {}) as Record<string, any>).map(([k, v]) => (
                <tr key={k}>
                  <td>{k}</td><td>{v.count}</td><td>{v.uncertain}</td><td>{mm(v.mean_deviation_m)}</td>
                  <td>{mm(v.median_of_p95_m)}</td><td>{pct(v.mean_coverage)}</td><td>{v.mean_confidence?.toFixed(2) ?? "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {j.log && (
        <section className="card">
          <h2 className="mb-2 font-semibold">Log</h2>
          <pre className="max-h-72 overflow-auto whitespace-pre-wrap text-xs text-ink-400">
            {j.log.map((l) => `${new Date(l.t * 1000).toLocaleTimeString()} [${l.rss_gb} GB] ${l.msg}`).join("\n")}
          </pre>
        </section>
      )}
    </div>
  );
}
