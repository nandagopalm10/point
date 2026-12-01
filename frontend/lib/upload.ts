import { API, api, UploadInfo } from "./api";

export type UploadProgress = { sent: number; total: number; rate: number; state: string; error?: string };

const CHUNK = 64 * 1024 * 1024;

/**
 * Resumable chunked upload.  The server's received byte count is authoritative:
 * on start (or after any network error) the client asks the server for the
 * current offset and continues from there, so interrupted multi-GB uploads
 * resume instead of restarting.  Re-selecting the same file later resumes too
 * (the server matches project + filename + size of an unfinished upload).
 */
export class ResumableUpload {
  private aborted = false;
  public upload: UploadInfo | null = null;

  constructor(
    private projectId: string,
    private file: File,
    private onProgress: (p: UploadProgress) => void,
  ) {}

  abort() {
    this.aborted = true;
  }

  async start(): Promise<UploadInfo> {
    this.aborted = false;
    const created = await api.post<UploadInfo & { chunk_size: number }>("/api/uploads", {
      project_id: this.projectId,
      filename: this.file.name,
      size: this.file.size,
    });
    this.upload = created;
    let offset = created.offset;
    const t0 = performance.now();
    const startOffset = offset;
    let failures = 0;
    while (offset < this.file.size) {
      if (this.aborted) {
        this.onProgress({ sent: offset, total: this.file.size, rate: 0, state: "paused" });
        throw new Error("paused");
      }
      const end = Math.min(offset + CHUNK, this.file.size);
      try {
        const r = await fetch(`${API}/api/uploads/${created.id}?offset=${offset}`, {
          method: "PUT",
          headers: api.rawHeaders({ "Content-Type": "application/octet-stream" }),
          body: this.file.slice(offset, end),
        });
        if (r.status === 409) {
          const j = await r.json();
          offset = j.offset ?? Number(r.headers.get("Upload-Offset"));
          continue;
        }
        if (!r.ok) throw new Error(`chunk failed: ${r.status} ${await r.text()}`);
        const j = await r.json();
        offset = j.offset;
        failures = 0;
      } catch (e) {
        failures += 1;
        if (failures > 8) throw e;
        await new Promise((res) => setTimeout(res, Math.min(30000, 1000 * 2 ** failures)));
        const st = await api.get<UploadInfo>(`/api/uploads/${created.id}`).catch(() => null);
        if (st) offset = st.offset;
        continue;
      }
      const secs = (performance.now() - t0) / 1000;
      this.onProgress({ sent: offset, total: this.file.size, rate: (offset - startOffset) / Math.max(secs, 0.001), state: "uploading" });
    }
    this.onProgress({ sent: this.file.size, total: this.file.size, rate: 0, state: "verifying" });
    let info = await api.post<UploadInfo>(`/api/uploads/${created.id}/complete`);
    while (info.status === "verifying") {
      await new Promise((r) => setTimeout(r, 2000));
      info = await api.get<UploadInfo>(`/api/uploads/${created.id}`);
    }
    this.onProgress({ sent: this.file.size, total: this.file.size, rate: 0, state: info.status, error: info.error ?? undefined });
    if (info.status !== "ready") throw new Error(info.error || "verification failed");
    return info;
  }
}
