"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { api, fmtBytes, fmtTime, JobSummary, STAGE_LABELS, statusColor } from "@/lib/api";

type Dashboard = {
  projects: { id: string; name: string; created: number; jobs: number; uploads: number }[];
  recent_jobs: JobSummary[];
  storage: { data_bytes: number; disk_free_bytes: number; disk_total_bytes: number };
  counts: { completed: number; running: number; failed: number };
};

export default function DashboardPage() {
  const [d, setD] = useState<Dashboard | null>(null);
  const [health, setHealth] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const load = () =>
      api.get<Dashboard>("/api/dashboard").then((x) => alive && (setD(x), setErr(null))).catch((e) => alive && setErr(String(e.message || e)));
    load();
    api.get("/api/health").then(setHealth).catch(() => null);
    const t = setInterval(load, 4000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  const projectName = (id: string) => d?.projects.find((p) => p.id === id)?.name ?? id.slice(0, 8);

  return (
    <div className="space-y-6">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-2xl font-bold">Dashboard</h1>
          <p className="text-sm text-ink-400">Point cloud to BIM reconstruction jobs</p>
        </div>
        <Link href="/projects/new" className="btn">New project</Link>
      </div>
      {err && <div className="card border-rose-700 text-rose-300">API unreachable: {err}</div>}
      <div className="grid gap-4 md:grid-cols-4">
        <Stat label="Projects" value={d?.projects.length ?? "–"} />
        <Stat label="Running jobs" value={d?.counts.running ?? "–"} />
        <Stat label="Completed reconstructions" value={d?.counts.completed ?? "–"} />
        <Stat
          label="Storage used / free"
          value={d ? `${fmtBytes(d.storage.data_bytes)} / ${fmtBytes(d.storage.disk_free_bytes)}` : "–"}
        />
      </div>
      {health && (
        <div className="text-xs text-ink-400">
          Runner: {health.runner} · GPU: {health.gpu ?? "none"} · AI segmentation model:{" "}
          {health.semantic_model?.available ? "available" : `unavailable (${health.semantic_model?.detail})`}
        </div>
      )}
      <div className="grid gap-6 lg:grid-cols-3">
        <section className="card lg:col-span-1">
          <h2 className="mb-3 font-semibold">Projects</h2>
          {d?.projects.length === 0 && <p className="text-sm text-ink-400">No projects yet.</p>}
          <ul className="divide-y divide-ink-800">
            {d?.projects.map((p) => (
              <li key={p.id} className="py-2">
                <Link href={`/projects/${p.id}`} className="font-medium hover:text-accent-400">{p.name}</Link>
                <div className="text-xs text-ink-400">
                  {p.uploads} upload(s) · {p.jobs} job(s) · {fmtTime(p.created)}
                </div>
              </li>
            ))}
          </ul>
        </section>
        <section className="card lg:col-span-2">
          <h2 className="mb-3 font-semibold">Recent processing jobs</h2>
          <table className="data">
            <thead>
              <tr><th>Job</th><th>Project</th><th>Status</th><th>Stage</th><th>Progress</th><th>Created</th></tr>
            </thead>
            <tbody>
              {d?.recent_jobs.map((j) => (
                <tr key={j.id}>
                  <td><Link className="font-mono text-accent-400" href={`/jobs/${j.id}`}>{j.id.slice(0, 8)}</Link></td>
                  <td>{projectName(j.project_id)}</td>
                  <td><span className={`pill ${statusColor(j.status)}`}>{j.status}</span></td>
                  <td className="text-ink-400">{j.current_stage ? STAGE_LABELS[j.current_stage] : "–"}</td>
                  <td className="w-40">
                    <div className="h-1.5 rounded bg-ink-700"><div className="h-1.5 rounded bg-accent-500" style={{ width: `${Math.round(j.progress * 100)}%` }} /></div>
                  </td>
                  <td className="text-xs text-ink-400">{fmtTime(j.created)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {d?.recent_jobs.length === 0 && <p className="mt-2 text-sm text-ink-400">No jobs yet.</p>}
        </section>
      </div>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="card">
      <div className="label">{label}</div>
      <div className="text-xl font-bold">{value}</div>
    </div>
  );
}
