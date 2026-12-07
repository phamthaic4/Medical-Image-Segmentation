"use client";

import { useCallback, useRef, useState } from "react";
import { prepareUpload } from "@/lib/image";
import { fmt } from "@/lib/models";
import { SAMPLES, sampleSource, useStore, type Sample } from "@/lib/store";

const GROUP_LABEL: Record<Sample["size_group"], string> = { small: "Nhỏ", medium: "Vừa", large: "Lớn" };

export function Dropzone({ compact = false }: { compact?: boolean }) {
  const { source, setSource } = useStore();
  const [drag, setDrag] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const accept = useCallback(
    async (file: File | undefined) => {
      if (!file) return;
      setErr(null);
      setBusy(true);
      try {
        const up = await prepareUpload(file);
        setSource({
          key: `upload:${file.name}:${file.size}:${Date.now()}`,
          kind: "upload",
          url: up.url,
          width: up.width,
          height: up.height,
          name: file.name,
          blob: up.blob,
        });
      } catch (e) {
        setErr(e instanceof Error ? e.message : String(e));
      } finally {
        setBusy(false);
      }
    },
    [setSource],
  );

  const uploaded = source?.kind === "upload" ? source : null;

  return (
    <div>
      <button
        type="button"
        onClick={() => input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          accept(e.dataTransfer.files?.[0]);
        }}
        className={`group flex w-full items-center gap-3 rounded-full border border-dashed text-left transition ${
          compact ? "px-3 py-2.5" : "px-4 py-4"
        } ${drag ? "border-accent bg-accent-soft" : "border-line-2 bg-paper-2 hover:border-accent/60 hover:bg-accent-soft/60"}`}
      >
        <span className="btn-primary flex h-9 w-9 shrink-0 items-center justify-center rounded-full">
          <svg width="18" height="18" viewBox="0 0 20 20" aria-hidden="true">
            <path d="M10 13V4m0 0L6.5 7.5M10 4l3.5 3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M3.5 12.5v2A2 2 0 0 0 5.5 16.5h9a2 2 0 0 0 2-2v-2" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </svg>
        </span>
        <span className="min-w-0">
          <span className="block text-[13.5px] text-ink">
            {busy ? "Đang chuẩn bị ảnh…" : uploaded ? uploaded.name : "Kéo thả hoặc chọn ảnh nội soi"}
          </span>
          <span className="block text-[12px] text-muted">
            {uploaded ? `${uploaded.width}×${uploaded.height} · đã thu nhỏ ≤ 1024 px` : "JPG, PNG, WebP · tự thu nhỏ ≤ 1024 px"}
          </span>
        </span>
      </button>
      <input
        ref={input}
        type="file"
        accept="image/*"
        className="sr-only"
        onChange={(e) => {
          accept(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
      {err && <p className="mt-2 text-[12.5px] text-danger">{err}</p>}
    </div>
  );
}

export function SampleGallery({ columns = 4 }: { columns?: number }) {
  const { source, setSource } = useStore();
  return (
    <div className="grid gap-2" style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}>
      {SAMPLES.map((s, i) => {
        const active = source?.key === `sample:${s.id}`;
        return (
          <button
            key={s.id}
            type="button"
            onClick={() => setSource(sampleSource(s))}
            aria-pressed={active}
            title={`Ảnh test ${i + 1} · polyp ${GROUP_LABEL[s.size_group].toLowerCase()} (${fmt(s.area_pct, 1)}% ảnh) · Dice U-Net-R34 ${fmt(s.e2_dice)}`}
            className={`group relative aspect-square overflow-hidden rounded-xl ring-offset-2 ring-offset-card transition ${
              active ? "ring-2 ring-accent" : "ring-1 ring-line hover:ring-line-2"
            }`}
          >
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={s.image}
              alt={`Ảnh mẫu ${i + 1}`}
              loading="lazy"
              className="h-full w-full object-cover transition duration-300 group-hover:scale-[1.04]"
            />
            <span className="absolute bottom-1 left-1 rounded-[5px] bg-black/55 px-1.5 py-px text-[10px] font-semibold text-white backdrop-blur-sm">
              {GROUP_LABEL[s.size_group]}
            </span>
          </button>
        );
      })}
    </div>
  );
}

export function SourceMeta() {
  const { source } = useStore();
  if (!source) return null;
  if (source.kind === "upload")
    return <p className="text-[12.5px] text-muted">Ảnh tải lên · không có ground truth để chấm Dice</p>;
  const s = source.sample!;
  return (
    <p className="text-[12.5px] text-muted">
      Ảnh test <span className="num text-ink-2">{s.id.slice(0, 10)}…</span> · polyp {GROUP_LABEL[s.size_group].toLowerCase()}{" "}
      <span className="num text-ink-2">{fmt(s.area_pct, 1)}%</span> diện tích
    </p>
  );
}
