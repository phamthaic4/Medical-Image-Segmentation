"use client";

import type { ModelId } from "@/lib/api";
import { fmt, fmtParams } from "@/lib/models";
import { useStore } from "@/lib/store";

/** Danh sách mô hình dạng thẻ. `multiple` dùng cho trang so sánh (chọn 2–3). */
export function ModelPicker({
  value,
  onChange,
  multiple = false,
}: {
  value: ModelId[];
  onChange: (ids: ModelId[]) => void;
  multiple?: boolean;
}) {
  const { models, conn } = useStore();
  const offline = conn !== "online";

  return (
    <div role={multiple ? "group" : "radiogroup"} aria-label="Chọn mô hình" className="space-y-1.5">
      {models.map((m) => {
        const active = value.includes(m.id);
        const disabled = !offline && !m.available;
        const toggle = () => {
          if (!multiple) return onChange([m.id]);
          if (active) return value.length > 1 && onChange(value.filter((v) => v !== m.id));
          onChange([...value, m.id]);
        };
        return (
          <button
            key={m.id}
            type="button"
            role={multiple ? "checkbox" : "radio"}
            aria-checked={active}
            disabled={disabled}
            onClick={toggle}
            className={`relative w-full rounded-2xl border px-3.5 py-2.5 text-left transition ${
              active ? "border-accent/70 bg-accent-soft/60 shadow-[var(--shadow-card)]" : "border-transparent bg-paper-2 hover:border-line-2"
            } disabled:cursor-not-allowed disabled:opacity-45`}
          >
            <div className="flex items-center gap-2.5">
              <span
                className={`flex h-4 w-4 shrink-0 items-center justify-center border-[1.5px] transition ${
                  multiple ? "rounded-[5px]" : "rounded-full"
                } ${active ? "border-accent bg-accent" : "border-line-2 bg-card"}`}
              >
                {active &&
                  (multiple ? (
                    <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
                      <path d="M2 5.2 4 7.2 8 3" fill="none" stroke="white" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  ) : (
                    <span className="h-1.5 w-1.5 rounded-full bg-white" />
                  ))}
              </span>
              <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: m.color }} aria-hidden="true" />
              <span className="min-w-0 flex-1">
                <span className="block truncate text-[13.5px] font-semibold text-ink">{m.short}</span>
                <span className="block truncate text-[11.5px] text-muted">
                  {m.family} · {m.init} · {fmtParams(m.params)} tham số
                </span>
              </span>
              <span className="text-right">
                <span className="num block text-[13px] text-ink">{fmt(m.testDice)}</span>
                <span className="block text-[10.5px] text-muted">Dice test</span>
              </span>
            </div>
            <div className="mt-2 h-[3px] w-full overflow-hidden rounded-full bg-paper-2">
              <div
                className="h-full rounded-full"
                style={{ width: `${m.testDice * 100}%`, background: m.color, opacity: active ? 1 : 0.55 }}
              />
            </div>
            {!offline && m.available && !m.checkpointLoaded && (
              <span className="mt-1.5 block text-[11px] text-warn">Chưa nạp checkpoint — trọng số ngẫu nhiên</span>
            )}
            {disabled && <span className="mt-1.5 block text-[11px] text-muted">Không có trên máy chủ</span>}
          </button>
        );
      })}
    </div>
  );
}
