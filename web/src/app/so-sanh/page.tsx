"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { Section, Segmented, Slider, Toggle } from "@/components/controls";
import { ModelPicker } from "@/components/ModelPicker";
import { SegViewer, ViewerLegend, useMasks, type ViewMode } from "@/components/SegViewer";
import { Dropzone, SampleGallery, SourceMeta } from "@/components/SourcePicker";
import type { ModelId } from "@/lib/api";
import { diceIou } from "@/lib/image";
import { MODELS, fmt, modelMeta } from "@/lib/models";
import { SAMPLES, sampleSource, useDebounced, usePrediction, useStore, type Source } from "@/lib/store";

interface TileResult {
  dice: number | null;
  iou: number | null;
  area: number;
  latency: number;
  mask: Uint8Array;
}

export default function ComparePage() {
  const { source, setSource, conn } = useStore();
  const [selected, setSelected] = useState<ModelId[]>(["unet", "unet_r34", "segformer"]);
  const [tau, setTau] = useState(0.5);
  const [opacity, setOpacity] = useState(0.8);
  const [mode, setMode] = useState<ViewMode>("overlay");
  const [showGT, setShowGT] = useState(true);
  const [results, setResults] = useState<Partial<Record<ModelId, TileResult>>>({});
  const tauCommitted = useDebounced(tau, 300);

  useEffect(() => {
    if (!source) setSource(sampleSource(SAMPLES[5] ?? SAMPLES[0]));
  }, [source, setSource]);

  useEffect(() => setResults({}), [source?.key, tauCommitted]);

  const report = useCallback((id: ModelId, r: TileResult | null) => {
    setResults((prev) => {
      if (!r) {
        if (!(id in prev)) return prev;
        const next = { ...prev };
        delete next[id];
        return next;
      }
      return { ...prev, [id]: r };
    });
  }, []);

  const order = MODELS.map((m) => m.id).filter((id) => selected.includes(id));
  const hasGT = Boolean(source?.gtUrl);
  const best = useMemo(() => {
    let id: ModelId | null = null;
    let v = -1;
    for (const k of order) {
      const d = results[k]?.dice;
      if (d != null && d > v) {
        v = d;
        id = k;
      }
    }
    return order.filter((k) => results[k]?.dice != null).length > 1 ? id : null;
  }, [results, order]);

  const tiles = (hasGT ? 1 : 0) + order.length;

  return (
    <div className="pt-8 sm:pt-12">
      <header className="mb-8 max-w-2xl animate-fade-in">
        <p className="eyebrow">So sánh cạnh nhau</p>
        <h1 className="mt-3 font-display font-semibold tracking-[-0.02em] text-[36px] leading-[1.1] sm:text-[46px]">
          Cùng một ảnh, <span className="text-gradient">ba cách nhìn.</span>
        </h1>
        <p className="mt-4 text-[15px] leading-relaxed text-ink-2">
          Chạy 2–3 mô hình trên cùng ảnh và cùng ngưỡng τ. Với ảnh test mẫu, mỗi mô hình được chấm Dice so với nhãn bác sĩ,
          kèm độ đồng thuận giữa các mô hình với nhau.
        </p>
      </header>

      <div className="grid gap-6 lg:grid-cols-[320px_minmax(0,1fr)]">
        <aside className="card order-2 h-fit overflow-hidden lg:sticky lg:top-24 lg:order-1">
          <Section title="01 · Ảnh">
            <SampleGallery />
            <div className="mt-3">
              <Dropzone compact />
            </div>
          </Section>
          <Section title="02 · Mô hình" aside={<span className="num text-[11px] text-muted">{selected.length}/3</span>}>
            <ModelPicker multiple value={selected} onChange={setSelected} />
          </Section>
          <Section title="03 · Thiết lập chung">
            <div className="space-y-4">
              <Slider
                label="Ngưỡng τ (áp dụng cho cả nhóm)"
                value={tau}
                min={0.05}
                max={0.95}
                step={0.05}
                onChange={setTau}
                format={(v) => v.toFixed(2).replace(".", ",")}
              />
              <Segmented
                label="Chế độ hiển thị"
                value={mode}
                onChange={setMode}
                options={[
                  { value: "overlay", label: "Phủ mask" },
                  { value: "heatmap", label: "Heatmap" },
                ]}
              />
              <Slider
                label="Độ đậm"
                value={opacity}
                min={0}
                max={1}
                step={0.05}
                onChange={setOpacity}
                format={(v) => `${Math.round(v * 100)}%`}
              />
              <Toggle
                checked={showGT && hasGT}
                onChange={setShowGT}
                disabled={!hasGT}
                label="Viền ground truth trên mỗi ô"
                swatch="var(--color-gt)"
              />
            </div>
          </Section>
        </aside>

        <section className="order-1 min-w-0 space-y-5 lg:order-2">
          <div className="flex flex-wrap items-center justify-between gap-2 px-1">
            <SourceMeta />
            <ViewerLegend showGT={showGT} hasGT={hasGT} />
          </div>

          {source && (
            <div className={`grid gap-4 ${tiles >= 2 ? "md:grid-cols-2" : ""}`}>
              {hasGT && <GroundTruthTile source={source} />}
              {order.map((id) => (
                <ModelTile
                  key={id}
                  id={id}
                  source={source}
                  tau={tauCommitted}
                  mode={mode}
                  opacity={opacity}
                  showGT={showGT}
                  enabled={conn !== "offline"}
                  best={best === id}
                  onResult={report}
                />
              ))}
            </div>
          )}

          <SummaryTable order={order} results={results} hasGT={hasGT} best={best} />
        </section>
      </div>
    </div>
  );
}

function GroundTruthTile({ source }: { source: Source }) {
  const { gtMask } = useMasks(source, null);
  return (
    <article className="card flex flex-col p-3">
      <TileHeader color="var(--color-gt)" title="Ground truth" sub="Nhãn bác sĩ · Kvasir-SEG" />
      <SegViewer
        source={source}
        prediction={null}
        predMask={null}
        gtMask={gtMask}
        mode="image"
        opacity={1}
        showGT
        maxVh={40}
      />
      <div className="mt-3 grid grid-cols-2 gap-3 px-1.5 pb-1">
        <Mini label="Diện tích" value={source.sample ? `${fmt(source.sample.area_pct, 2)}%` : "—"} />
        <Mini label="Nhóm kích thước" value={{ small: "Nhỏ (<5%)", medium: "Vừa", large: "Lớn (≥20%)" }[source.sample!.size_group]} />
      </div>
    </article>
  );
}

function ModelTile({
  id,
  source,
  tau,
  mode,
  opacity,
  showGT,
  enabled,
  best,
  onResult,
}: {
  id: ModelId;
  source: Source;
  tau: number;
  mode: ViewMode;
  opacity: number;
  showGT: boolean;
  enabled: boolean;
  best: boolean;
  onResult: (id: ModelId, r: TileResult | null) => void;
}) {
  const meta = modelMeta(id)!;
  const pred = usePrediction(source, id, tau, enabled);
  const { gtMask, predMask, metrics } = useMasks(source, pred.data);

  useEffect(() => {
    if (pred.data && predMask) {
      onResult(id, {
        dice: metrics?.dice ?? null,
        iou: metrics?.iou ?? null,
        area: pred.data.area_pct,
        latency: pred.data.latency_ms,
        mask: predMask,
      });
    }
  }, [id, pred.data, predMask, metrics?.dice, metrics?.iou, onResult]);

  useEffect(() => () => onResult(id, null), [id, onResult]);

  return (
    <article className={`card flex flex-col p-3 transition ${best ? "ring-2 ring-accent/70" : ""}`}>
      <TileHeader
        color={meta.color}
        title={meta.short}
        sub={`${meta.family} · ${meta.init} · ${meta.experiment}`}
        badge={best ? "Dice cao nhất" : undefined}
      />
      <SegViewer
        source={source}
        prediction={pred.data}
        predMask={predMask}
        gtMask={gtMask}
        mode={mode}
        opacity={opacity}
        showGT={showGT}
        loading={pred.loading}
        error={pred.error}
        onRetry={pred.retry}
        maxVh={40}
      />
      <div className="mt-3 grid grid-cols-4 gap-3 px-1.5 pb-1">
        <Mini label="Dice" value={metrics ? fmt(metrics.dice) : "—"} strong />
        <Mini label="IoU" value={metrics ? fmt(metrics.iou) : "—"} />
        <Mini label="Diện tích" value={pred.data ? `${fmt(pred.data.area_pct, 1)}%` : "—"} />
        <Mini label="Độ trễ" value={pred.data ? `${Math.round(pred.data.latency_ms)} ms` : "—"} />
      </div>
    </article>
  );
}

function TileHeader({ color, title, sub, badge }: { color: string; title: string; sub: string; badge?: string }) {
  return (
    <div className="mb-3 flex items-start justify-between gap-2 px-1.5 pt-0.5">
      <div className="flex items-center gap-2.5">
        <span className="h-2.5 w-2.5 rounded-full" style={{ background: color }} aria-hidden="true" />
        <div>
          <h2 className="text-[15px] font-semibold leading-tight">{title}</h2>
          <p className="text-[11.5px] text-muted">{sub}</p>
        </div>
      </div>
      {badge && (
        <span className="flex items-center gap-1 rounded-full bg-accent-soft px-2 py-0.5 text-[11px] font-semibold text-accent-2">
          <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
            <path d="M5 .8 6.3 3.6l3 .3-2.3 2 .7 3L5 7.4 2.3 8.9l.7-3-2.3-2 3-.3L5 .8Z" fill="currentColor" />
          </svg>
          {badge}
        </span>
      )}
    </div>
  );
}

function Mini({ label, value, strong }: { label: string; value: string; strong?: boolean }) {
  return (
    <div className="min-w-0">
      <p className="text-[11px] text-muted">{label}</p>
      <p className={`num truncate text-[15px] ${strong ? "text-accent" : "text-ink"}`}>{value}</p>
    </div>
  );
}

function SummaryTable({
  order,
  results,
  hasGT,
  best,
}: {
  order: ModelId[];
  results: Partial<Record<ModelId, TileResult>>;
  hasGT: boolean;
  best: ModelId | null;
}) {
  const ready = order.filter((id) => results[id]);
  if (ready.length < 2) return null;

  const pairs: { a: ModelId; b: ModelId; v: number }[] = [];
  for (let i = 0; i < ready.length; i++)
    for (let j = i + 1; j < ready.length; j++) {
      const A = results[ready[i]]!.mask;
      const B = results[ready[j]]!.mask;
      if (A.length === B.length) pairs.push({ a: ready[i], b: ready[j], v: diceIou(A, B).dice });
    }

  return (
    <div className="grid gap-4 xl:grid-cols-[1.4fr_1fr]">
      <div className="card overflow-hidden">
        <div className="border-b border-line px-5 py-3">
          <h3 className="eyebrow">Tóm tắt trên ảnh này</h3>
        </div>
        <table className="w-full text-[13px]">
          <thead>
            <tr className="text-left text-[11.5px] text-muted">
              <th className="px-5 py-2 font-normal">Mô hình</th>
              {hasGT && <th className="px-3 py-2 text-right font-normal">Dice</th>}
              {hasGT && <th className="px-3 py-2 text-right font-normal">IoU</th>}
              <th className="px-3 py-2 text-right font-normal">Diện tích</th>
              <th className="px-5 py-2 text-right font-normal">Độ trễ</th>
            </tr>
          </thead>
          <tbody>
            {ready.map((id) => {
              const r = results[id]!;
              const m = modelMeta(id)!;
              return (
                <tr key={id} className="border-t border-line/70">
                  <td className="px-5 py-2.5">
                    <span className="flex items-center gap-2">
                      <span className="h-2 w-2 rounded-full" style={{ background: m.color }} />
                      {m.short}
                    </span>
                  </td>
                  {hasGT && <td className={`num px-3 text-right ${best === id ? "text-accent" : ""}`}>{fmt(r.dice)}</td>}
                  {hasGT && <td className="num px-3 text-right">{fmt(r.iou)}</td>}
                  <td className="num px-3 text-right">{fmt(r.area, 2)}%</td>
                  <td className="num px-5 text-right">{Math.round(r.latency)} ms</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="card px-5 py-4">
        <h3 className="eyebrow">Độ đồng thuận giữa mô hình</h3>
        <p className="mt-1 text-[12px] leading-relaxed text-muted">Dice giữa hai mask dự đoán — 1 là trùng khít.</p>
        <ul className="mt-3 space-y-2.5">
          {pairs.map((p) => (
            <li key={`${p.a}-${p.b}`}>
              <div className="flex items-center justify-between text-[12.5px]">
                <span className="text-ink-2">
                  {modelMeta(p.a)!.short} <span className="text-faint">↔</span> {modelMeta(p.b)!.short}
                </span>
                <span className="num text-ink">{fmt(p.v)}</span>
              </div>
              <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-paper-2">
                <div className="h-full rounded-full bg-accent-bright" style={{ width: `${p.v * 100}%` }} />
              </div>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
