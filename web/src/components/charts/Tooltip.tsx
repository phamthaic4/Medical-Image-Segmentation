"use client";

import { useCallback, useRef, useState } from "react";

export interface TipState {
  x: number;
  y: number;
  content: React.ReactNode;
}

/** Tooltip HTML định vị theo con trỏ trong khung biểu đồ. */
export function useTooltip() {
  const ref = useRef<HTMLDivElement>(null);
  const [tip, setTip] = useState<TipState | null>(null);

  const show = useCallback((e: React.PointerEvent | React.FocusEvent, content: React.ReactNode) => {
    const box = ref.current?.getBoundingClientRect();
    if (!box) return;
    let x: number, y: number;
    if ("clientX" in e) {
      x = e.clientX - box.left;
      y = e.clientY - box.top;
    } else {
      const r = (e.target as Element).getBoundingClientRect();
      x = r.left + r.width / 2 - box.left;
      y = r.top - box.top;
    }
    setTip({ x, y, content });
  }, []);
  const hide = useCallback(() => setTip(null), []);

  const node = tip ? (
    <div
      role="tooltip"
      className="pointer-events-none absolute z-20 w-max max-w-[260px] rounded-lg border border-line bg-card px-3 py-2 text-[12px] leading-relaxed text-ink-2 shadow-[var(--shadow-lift)]"
      style={{
        left: tip.x,
        top: tip.y,
        transform: `translate(${tip.x > (ref.current?.clientWidth ?? 0) * 0.62 ? "calc(-100% - 14px)" : "14px"}, -50%)`,
      }}
    >
      {tip.content}
    </div>
  ) : null;

  return { ref, show, hide, node };
}

export function TipRow({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-4">
      <span className="text-muted">{k}</span>
      <span className="num text-ink">{v}</span>
    </div>
  );
}
