"use client";

import { useState } from "react";
import { API_URL, IS_LOCAL_API } from "@/lib/api";
import { useStore } from "@/lib/store";

const LABEL = {
  checking: "Đang kết nối",
  waking: IS_LOCAL_API ? "Máy chủ đang khởi động" : "Đang đánh thức máy chủ",
  online: "Máy chủ sẵn sàng",
  offline: "Mất kết nối máy chủ",
} as const;

const DOT = {
  checking: "bg-faint",
  waking: "bg-warn",
  online: "bg-accent",
  offline: "bg-danger",
} as const;

export function ApiStatus() {
  const { conn, health, recheck } = useStore();
  const [open, setOpen] = useState(false);

  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex items-center gap-2 rounded-full border border-line bg-card px-3 py-1.5 text-[13px] text-ink-2 shadow-[var(--shadow-card)] transition hover:border-line-2"
      >
        <span className="relative flex h-2 w-2">
          {(conn === "checking" || conn === "waking") && (
            <span className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-60 ${DOT[conn]}`} />
          )}
          <span className={`relative inline-flex h-2 w-2 rounded-full ${DOT[conn]}`} />
        </span>
        <span className="hidden sm:inline">{LABEL[conn]}</span>
        {health && <span className="num hidden text-[11px] uppercase text-muted lg:inline">{health.device}</span>}
      </button>

      {open && (
        <div className="card absolute right-0 top-11 z-50 w-[300px] animate-fade-in p-4 text-[13px]" role="dialog">
          <p className="eyebrow mb-2">Máy chủ suy luận</p>
          <p className="num break-all text-[12px] text-ink-2">
            {API_URL.startsWith("/") ? `${API_URL} → FastAPI trên máy chạy demo (:7860)` : API_URL}
          </p>
          <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 text-ink-2">
            <dt className="text-muted">Trạng thái</dt>
            <dd>{LABEL[conn]}</dd>
            <dt className="text-muted">Thiết bị</dt>
            <dd className="num">{health?.device ?? "—"}</dd>
            <dt className="text-muted">Mô hình</dt>
            <dd className="num">{health?.models_loaded.join(", ") || "—"}</dd>
          </dl>
          {conn === "offline" && (
            <p className="mt-3 rounded-lg bg-danger-soft px-3 py-2 text-[12px] leading-relaxed text-danger">
              {IS_LOCAL_API ? (
                <>
                  Chưa thấy backend. Chạy <code className="num">run_demo.bat</code> ở thư mục gốc repo (hoặc{" "}
                  <code className="num">uvicorn server.app:app --port 7860</code>). Trang Benchmark vẫn xem được.
                </>
              ) : (
                <>Máy chủ trên Hugging Face Space chưa phản hồi. Bấm “Kiểm tra lại” sau ít phút. Trang Benchmark vẫn xem được.</>
              )}
            </p>
          )}
          <button
            type="button"
            onClick={() => {
              recheck();
              setOpen(false);
            }}
            className="mt-3 w-full rounded-lg border border-line py-1.5 text-ink-2 transition hover:bg-paper-2"
          >
            Kiểm tra lại
          </button>
        </div>
      )}
    </div>
  );
}
