"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { ApiStatus } from "./ApiStatus";

const NAV = [
  { href: "/", label: "Phân đoạn" },
  { href: "/so-sanh", label: "So sánh mô hình" },
  { href: "/benchmark", label: "Benchmark" },
];

export function SiteHeader() {
  const path = usePathname();
  return (
    <header className="sticky top-0 z-40 bg-white/60 backdrop-blur-xl">
      <div className="mx-auto flex h-16 w-full max-w-[1320px] items-center gap-6 px-5 sm:px-8">
        <Link href="/" className="group flex items-center gap-2.5" aria-label="PolypSeg — trang chủ">
          <Logo />
          <span className="text-[20px] font-semibold tracking-[-0.02em] text-accent-2">PolypSeg</span>
        </Link>

        <nav className="ml-auto hidden items-center gap-1 md:flex" aria-label="Điều hướng chính">
          {NAV.map((n) => {
            const active = n.href === "/" ? path === "/" : path.startsWith(n.href);
            return (
              <Link
                key={n.href}
                href={n.href}
                aria-current={active ? "page" : undefined}
                className={`rounded-full px-4 py-1.5 text-[15px] transition-colors ${
                  active ? "font-medium text-accent-2" : "text-ink-2 hover:text-ink"
                }`}
              >
                {n.label}
                <span
                  className={`mx-auto mt-0.5 block h-[2px] rounded-full bg-accent-bright transition-all ${active ? "w-5" : "w-0"}`}
                />
              </Link>
            );
          })}
        </nav>

        <div className="ml-auto md:ml-2">
          <ApiStatus />
        </div>
      </div>
      <nav className="flex gap-1 overflow-x-auto border-t border-white/60 px-5 py-2 md:hidden" aria-label="Điều hướng">
        {NAV.map((n) => {
          const active = n.href === "/" ? path === "/" : path.startsWith(n.href);
          return (
            <Link
              key={n.href}
              href={n.href}
              className={`whitespace-nowrap rounded-full px-3 py-1 text-[13px] ${active ? "bg-white/80 font-medium text-accent-2" : "text-ink-2"}`}
            >
              {n.label}
            </Link>
          );
        })}
      </nav>
    </header>
  );
}

function Logo() {
  return (
    <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true" className="shrink-0">
      <defs>
        <linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#0d652d" />
          <stop offset="1" stopColor="#12a58a" />
        </linearGradient>
      </defs>
      <circle cx="14" cy="14" r="13" fill="url(#lg)" />
      <path
        d="M9.2 15.6c0-3.4 2.4-6.4 5.4-6.4 2.6 0 4.2 2 4.2 4.4 0 3.3-2.6 5.9-5.6 5.9-2.4 0-4-1.5-4-3.9Z"
        fill="none"
        stroke="#ffffff"
        strokeWidth="1.6"
      />
      <circle cx="15.4" cy="13.6" r="1.3" fill="var(--color-gt)" />
    </svg>
  );
}
