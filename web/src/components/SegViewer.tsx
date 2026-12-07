"use client";

import { useEffect, useRef, useState } from "react";
import type { Prediction } from "@/lib/api";
import { b64png, diceIou, paintMask, readBinaryMask } from "@/lib/image";
import type { Source } from "@/lib/store";

export type ViewMode = "overlay" | "heatmap" | "image";

const MASK = "#3ae387";
const GT = "#ffc23d";

/** Giải mã mask dự đoán và GT về mảng nhị phân cùng kích thước ảnh; tính Dice/IoU nếu có GT. */
export function useMasks(source: Source | null, pred: Prediction | null) {
  const [gt, setGt] = useState<{ key: string; mask: Uint8Array } | null>(null);
  const [pm, setPm] = useState<{ ref: Prediction; mask: Uint8Array } | null>(null);

  useEffect(() => {
    if (!source?.gtUrl) return;
    let alive = true;
    readBinaryMask(source.gtUrl, source.width, source.height)
      .then((mask) => alive && setGt({ key: source.key, mask }))
      .catch(() => alive && setGt(null));
    return () => {
      alive = false;
    };
  }, [source]);

  useEffect(() => {
    if (!pred || !source) return;
    let alive = true;
    readBinaryMask(b64png(pred.mask_png_b64), source.width, source.height)
      .then((mask) => alive && setPm({ ref: pred, mask }))
      .catch(() => alive && setPm(null));
    return () => {
      alive = false;
    };
  }, [pred, source]);

  const gtMask = gt && source && gt.key === source.key ? gt.mask : null;
  const predMask = pm && pred && pm.ref === pred ? pm.mask : null;
  const metrics = gtMask && predMask && gtMask.length === predMask.length ? diceIou(predMask, gtMask) : null;
  return { gtMask, predMask, metrics };
}

interface Props {
  source: Source;
  prediction: Prediction | null;
  predMask: Uint8Array | null;
  gtMask: Uint8Array | null;
  mode: ViewMode;
  opacity: number;
  showGT: boolean;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  maxVh?: number;
  label?: React.ReactNode;
  emptyHint?: string;
}

export function SegViewer({
  source,
  prediction,
  predMask,
  gtMask,
  mode,
  opacity,
  showGT,
  loading,
  error,
  onRetry,
  maxVh = 70,
  label,
  emptyHint,
}: Props) {
  const fillRef = useRef<HTMLCanvasElement>(null);
  const edgeRef = useRef<HTMLCanvasElement>(null);
  const gtRef = useRef<HTMLCanvasElement>(null);
  const { width: w, height: h } = source;

  useEffect(() => {
    if (predMask) paintMask(predMask, w, h, fillRef.current, edgeRef.current, MASK);
  }, [predMask, w, h]);

  useEffect(() => {
    if (gtMask) paintMask(gtMask, w, h, null, gtRef.current, GT);
  }, [gtMask, w, h]);

  const hasPred = Boolean(predMask && prediction);

  return (
    <figure className="relative w-full">
      <div
        className="checker relative mx-auto w-full overflow-hidden rounded-2xl ring-1 ring-black/10"
        style={{ aspectRatio: `${w} / ${h}`, maxWidth: `calc(${maxVh}vh * ${w / h})` }}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={source.url} alt="Ảnh nội soi đầu vào" className="absolute inset-0 h-full w-full select-none" draggable={false} />

        {prediction && mode === "heatmap" && (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={b64png(prediction.heatmap_png_b64)}
            alt="Bản đồ xác suất"
            className="absolute inset-0 h-full w-full mix-blend-normal transition-opacity duration-200"
            style={{ opacity: opacity * 0.85 }}
          />
        )}

        <canvas
          ref={fillRef}
          aria-hidden="true"
          className="absolute inset-0 h-full w-full transition-opacity duration-200"
          style={{ opacity: hasPred && mode === "overlay" ? opacity * 0.32 : 0 }}
        />
        <canvas
          ref={edgeRef}
          aria-hidden="true"
          className="absolute inset-0 h-full w-full transition-opacity duration-200"
          style={{ opacity: hasPred && mode !== "image" ? 1 : 0 }}
        />
        <canvas
          ref={gtRef}
          aria-hidden="true"
          className="absolute inset-0 h-full w-full transition-opacity duration-200"
          style={{ opacity: gtMask && showGT ? 1 : 0 }}
        />

        {label && <div className="absolute left-3 top-3">{label}</div>}

        {loading && (
          <div className="pointer-events-none absolute inset-0 overflow-hidden" aria-live="polite">
            <div className="absolute inset-x-0 h-1/3 animate-scan bg-gradient-to-b from-transparent via-[#3ae387]/25 to-transparent" />
            <div className="absolute bottom-3 right-3 flex items-center gap-2 rounded-full bg-black/60 px-3 py-1 text-[12px] text-white backdrop-blur">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#3ae387]" />
              Đang suy luận…
            </div>
          </div>
        )}

        {error && !loading && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/55 p-6 backdrop-blur-[2px]">
            <div className="max-w-sm rounded-xl bg-card p-4 text-center text-[13px] shadow-lg">
              <p className="font-semibold text-danger">Không chạy được mô hình</p>
              <p className="mt-1 leading-relaxed text-ink-2">{error}</p>
              {onRetry && (
                <button
                  type="button"
                  onClick={onRetry}
                  className="btn-primary mt-3 rounded-full px-4 py-1.5 text-[12.5px] transition hover:brightness-110"
                >
                  Thử lại
                </button>
              )}
            </div>
          </div>
        )}

        {!prediction && !loading && !error && emptyHint && (
          <div className="absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full bg-black/55 px-3 py-1 text-[12px] text-white backdrop-blur">
            {emptyHint}
          </div>
        )}
      </div>
    </figure>
  );
}

export function ViewerLegend({ showGT, hasGT }: { showGT: boolean; hasGT: boolean }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px] text-muted">
      <span className="flex items-center gap-1.5">
        <span className="h-2.5 w-4 rounded-[3px] border-2" style={{ borderColor: MASK, background: `${MASK}55` }} />
        Mô hình dự đoán
      </span>
      {hasGT && (
        <span className={`flex items-center gap-1.5 transition-opacity ${showGT ? "" : "opacity-40"}`}>
          <span className="h-2.5 w-4 rounded-[3px] border-2" style={{ borderColor: GT }} />
          Ground truth (viền)
        </span>
      )}
    </div>
  );
}
