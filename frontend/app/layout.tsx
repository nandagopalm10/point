import "./globals.css";
import Link from "next/link";
import type { ReactNode } from "react";

export const metadata = { title: "Scan2BIM", description: "Point cloud to BIM reconstruction" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="sticky top-0 z-20 border-b border-ink-800 bg-ink-950/90 backdrop-blur">
          <div className="mx-auto flex h-14 max-w-7xl items-center gap-6 px-5">
            <Link href="/" className="text-sm font-bold uppercase tracking-[0.2em] text-ink-200">
              Scan<span className="text-accent-400">2</span>BIM
            </Link>
            <nav className="flex gap-4 text-sm text-ink-400">
              <Link href="/" className="hover:text-ink-200">Dashboard</Link>
              <Link href="/projects/new" className="hover:text-ink-200">New project</Link>
            </nav>
          </div>
        </header>
        <main className="mx-auto max-w-7xl px-5 py-6">{children}</main>
      </body>
    </html>
  );
}
