"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useParams } from "next/navigation";

const Viewer = dynamic(() => import("@/components/Viewer"), { ssr: false, loading: () => <div className="text-ink-400">Loading viewer…</div> });

export default function ViewerPage() {
  const { id } = useParams<{ id: string }>();
  return (
    <div className="space-y-2">
      <Link href={`/jobs/${id}`} className="text-xs text-ink-400 hover:text-ink-200">← Job {id.slice(0, 8)}</Link>
      <Viewer jobId={id} />
    </div>
  );
}
