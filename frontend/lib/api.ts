export const API = process.env.NEXT_PUBLIC_API_URL ?? "";

function headers(extra: Record<string, string> = {}): Record<string, string> {
  const h: Record<string, string> = { ...extra };
  const token = typeof window !== "undefined" ? window.localStorage.getItem("scan2bim_token") : null;
  if (token) h["Authorization"] = `Bearer ${token}`;
  return h;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function handle<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = r.statusText;
    try {
      const j = await r.json();
      msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j);
    } catch {
      /* body not JSON */
    }
    throw new ApiError(r.status, msg);
  }
  return r.json() as Promise<T>;
}

export const api = {
  get: <T>(path: string) => fetch(`${API}${path}`, { headers: headers(), cache: "no-store" }).then(handle<T>),
  post: <T>(path: string, body?: unknown) =>
    fetch(`${API}${path}`, {
      method: "POST",
      headers: headers({ "Content-Type": "application/json" }),
      body: body === undefined ? undefined : JSON.stringify(body),
    }).then(handle<T>),
  put: <T>(path: string, body?: unknown) =>
    fetch(`${API}${path}`, {
      method: "PUT",
      headers: headers({ "Content-Type": "application/json" }),
      body: JSON.stringify(body),
    }).then(handle<T>),
  del: <T>(path: string) => fetch(`${API}${path}`, { method: "DELETE", headers: headers() }).then(handle<T>),
  binary: (path: string) =>
    fetch(`${API}${path}`, { headers: headers() }).then(async (r) => {
      if (!r.ok) throw new ApiError(r.status, r.statusText);
      return r.arrayBuffer();
    }),
  fileUrl: (jobId: string, kind: string) => `${API}/api/jobs/${jobId}/files/${kind}`,
  rawHeaders: headers,
};

export type StageInfo = { status: string; progress?: number; message?: string; seconds?: number; error?: string };
export type JobSummary = {
  id: string;
  project_id: string;
  status: string;
  created: number;
  updated: number;
  error?: string | null;
  current_stage: string | null;
  progress: number;
  message: string | null;
  stages: Record<string, StageInfo>;
  config: Record<string, unknown>;
  results: Record<string, boolean>;
  stage_results?: Record<string, any>;
  log?: { t: number; msg: string; rss_gb: number }[];
};
export type UploadInfo = {
  id: string;
  filename: string;
  size: number;
  offset: number;
  status: string;
  error?: string | null;
  metadata?: any;
  created: number;
};
export type Project = {
  id: string;
  name: string;
  description: string;
  config: Record<string, any>;
  created: number;
  uploads: UploadInfo[];
  jobs: JobSummary[];
};

export const STAGE_LABELS: Record<string, string> = {
  ingest: "Upload ingest & octree",
  features: "Preprocessing (normals, terrain)",
  scene: "Scene & building detection",
  segmentation: "Semantic segmentation (AI)",
  reconstruction: "Geometry reconstruction",
  assembly: "BIM generation",
  validation: "Validation vs. scan",
  ifc_export: "IFC export",
  revit_export: "Revit export preparation",
  viewer_assets: "Viewer assets",
  report: "Quality report",
};

export function fmtBytes(n: number): string {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.min(Math.floor(Math.log(n) / Math.log(1024)), u.length - 1);
  return `${(n / 1024 ** i).toFixed(i ? 1 : 0)} ${u[i]}`;
}

export function fmtTime(t: number): string {
  return new Date(t * 1000).toLocaleString();
}

export function statusColor(s: string): string {
  switch (s) {
    case "completed":
    case "done":
    case "ready":
      return "bg-emerald-500/15 text-emerald-300";
    case "running":
    case "uploading":
    case "verifying":
      return "bg-sky-500/15 text-sky-300";
    case "failed":
      return "bg-rose-500/15 text-rose-300";
    case "cancelled":
    case "interrupted":
      return "bg-amber-500/15 text-amber-300";
    default:
      return "bg-ink-700 text-ink-400";
  }
}
