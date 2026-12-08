"use client";

import { useEffect, useState } from "react";
import { Notice, Section, Segmented, Slider, Stat, Toggle } from "@/components/controls";
import { ModelPicker } from "@/components/ModelPicker";
import { PageHero, PillLink } from "@/components/PageHero";
import { SegViewer, ViewerLegend, useMasks, type ViewMode } from "@/components/SegViewer";
import { Dropzone, SampleGallery, SourceMeta } from "@/components/SourcePicker";
import type { ModelId } from "@/lib/api";
import { fmt, modelMeta } from "@/lib/models";
import { SAMPLES, sampleSource, useDebounced, usePrediction, useStore } from "@/lib/store";

const pct = (v: number) => v.toFixed(2).replace(".", ",");

export default function StudioPage() {
  const { source, setSource, conn, models } = useStore();
  const [model, setModel] = useState<ModelId>("unet_r34");
  const [tau, setTau] = useState(0.5);
  const [opacity, setOpacity] = useState(0.8);
  const [mode, setMode] = useState<ViewMode>("overlay");
  const [showGT, setShowGT] = useState(true);
  const tauCommitted = useDebounced(tau, 260);

  useEffect(() => {
    if (!source) setSource(sampleSource(SAMPLES[3] ?? SAMPLES[0]));
  }, [source, setSource]);

  const pred = usePrediction(source, model, tauCommitted, conn !== "offline");
  const { gtMask, predMask, metrics } = useMasks(source, pred.data);
  const meta = modelMeta(model)!;
  const mstate = models.find((m) => m.id === model);
  const hasGT = Boolean(source?.gtUrl);

  return (
    <div>
      <PageHero
        note="U-Net, U-Net-R34 và SegFormer-B2 huấn luyện trên Kvasir-SEG. Kết quả đầy đủ E1–E7 và SAM zero-shot có ở trang Benchmark"
        noteHref="/benchmark"
        title={
          <>
            Phân đoạn polyp nội soi <br className="hidden sm:block" />
            đến từng điểm ảnh
          </>
        }
        lead="Chọn một ảnh test mẫu hoặc tải ảnh của bạn, chọn mô hình và ngưỡng xác suất τ. Mô hình trả về mask nhị phân và bản đồ xác suất ở đúng kích thước ảnh gốc."
      >
        <div className="flex flex-wrap justify-center gap-3">
          <PillLink href="#studio" icon={<IconSpark />}>Thử ngay</PillLink>
          <PillLink href="/so-sanh" icon={<IconCompare />}>So sánh mô hình</PillLink>
          <PillLink href="/benchmark" icon={<IconChart />}>Benchmark</PillLink>
        </div>
      </PageHero>

      <div id="studio" className="grid scroll-mt-24 gap-6 lg:grid-cols-[360px_minmax(0,1fr)]">
        {/* ── Bảng điều khiển ─────────────────────────────── */}
        <aside className="card order-2 h-fit overflow-hidden lg:sticky lg:top-24 lg:order-1">
          <Section title="01 · Ảnh đầu vào">
            <SampleGallery />
            <div className="mt-3">
              <Dropzone compact />
            </div>
          </Section>

          <Section title="02 · Mô hình">
            <ModelPicker value={[model]} onChange={(ids) => setModel(ids[0])} />
          </Section>

          <Section title="03 · Ngưỡng & hiển thị">
            <div className="space-y-4">
              <Slider
                label="Ngưỡng xác suất τ"
                value={tau}
                min={0.05}
                max={0.95}
                step={0.05}
                onChange={setTau}
                format={(v) => v.toFixed(2).replace(".", ",")}
                hint="Pixel có xác suất ≥ τ được tính là polyp. Báo cáo dùng τ = 0,5."
              />
              <Segmented
                label="Chế độ hiển thị"
                value={mode}
                onChange={setMode}
                options={[
                  { value: "overlay", label: "Phủ mask" },
                  { value: "heatmap", label: "Heatmap" },
                  { value: "image", label: "Ảnh gốc" },
                ]}
              />
              <Slider
                label={mode === "heatmap" ? "Độ đậm heatmap" : "Độ đậm lớp phủ"}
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
                label="Viền ground truth"
                hint={hasGT ? "Nhãn bác sĩ của ảnh test" : "Chỉ có với ảnh mẫu"}
                swatch="var(--color-gt)"
              />
            </div>
          </Section>
        </aside>

        {/* ── Khung xem ───────────────────────────────────── */}
        <section className="order-1 min-w-0 space-y-4 lg:order-2">
          <div className="card p-3 sm:p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 px-1">
              <SourceMeta />
              <ViewerLegend showGT={showGT} hasGT={hasGT} />
            </div>
            {source && (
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
                maxVh={60}
                emptyHint={conn === "offline" ? "Máy chủ chưa sẵn sàng — xem trạng thái ở góc trên" : undefined}
                label={
                  <span className="flex items-center gap-1.5 rounded-full bg-black/55 px-2.5 py-1 text-[12px] text-white backdrop-blur">
                    <span className="h-1.5 w-1.5 rounded-full" style={{ background: meta.color }} />
                    {meta.short}
                    <span className="num text-white/70">τ {tauCommitted.toFixed(2).replace(".", ",")}</span>
                  </span>
                }
              />
            )}
          </div>

          <div className="card grid grid-cols-2 gap-x-6 gap-y-5 px-5 py-4 sm:grid-cols-4">
            <Stat
              label="Dice so với GT"
              tone="accent"
              value={metrics ? fmt(metrics.dice) : "—"}
              sub={hasGT ? (metrics ? `IoU ${fmt(metrics.iou)}` : "đang chờ dự đoán") : "cần ảnh mẫu có nhãn"}
            />
            <Stat
              label="Diện tích polyp"
              value={pred.data ? pct(pred.data.area_pct) : "—"}
              unit={pred.data ? "%" : undefined}
              sub={source?.sample ? `GT ${pct(source.sample.area_pct)}%` : "tỉ lệ pixel dự đoán"}
            />
            <Stat
              label="Thời gian suy luận"
              value={pred.data ? Math.round(pred.data.latency_ms) : "—"}
              unit={pred.data ? "ms" : undefined}
              sub="phía máy chủ, gồm tiền xử lý"
            />
            <Stat
              label="Kích thước ảnh"
              value={source ? `${source.width}×${source.height}` : "—"}
              sub="mask trả về cùng kích thước"
            />
          </div>

          {conn === "online" && mstate && mstate.available && !mstate.checkpointLoaded && (
            <Notice>
              Máy chủ chưa có checkpoint của <strong>{meta.short}</strong> nên đang chạy với trọng số ngẫu nhiên — mask lúc này
              không có ý nghĩa. Đặt file <code className="num">{model}_best.pth</code> vào <code className="num">server/checkpoints/</code>{" "}
              hoặc cấu hình <code className="num">HF_REPO_ID</code>.
            </Notice>
          )}

          <div className="grid gap-4 sm:grid-cols-3">
            <Explainer n="Mask" text="Pixel xác suất ≥ τ. Xác suất được nội suy bilinear về kích thước gốc rồi mới cắt ngưỡng." />
            <Explainer n="Heatmap" text="Bản đồ xác suất (bảng màu JET): đỏ là chắc chắn polyp, xanh là nền. Hữu ích để thấy vùng mô hình phân vân." />
            <Explainer n="Dice" text="2|P∩G| / (|P|+|G|) trên đúng ảnh này. Số trong báo cáo tính ở 256×256 nên có thể lệch nhẹ." />
          </div>
        </section>
      </div>
    </div>
  );
}

function Explainer({ n, text }: { n: string; text: string }) {
  return (
    <div className="card px-5 py-4">
      <p className="text-[14.5px] font-semibold text-accent">{n}</p>
      <p className="mt-1 text-[12.5px] leading-relaxed text-muted">{text}</p>
    </div>
  );
}

const ico = { width: 17, height: 17, viewBox: "0 0 20 20", fill: "none", stroke: "currentColor", strokeWidth: 1.6, "aria-hidden": true } as const;

function IconSpark() {
  return (
    <svg {...ico}>
      <circle cx="10" cy="10" r="7.25" />
      <path d="M8.2 7.2v5.6l4.6-2.8-4.6-2.8Z" strokeLinejoin="round" />
    </svg>
  );
}

function IconCompare() {
  return (
    <svg {...ico}>
      <rect x="2.75" y="4" width="6" height="12" rx="1.6" />
      <rect x="11.25" y="4" width="6" height="12" rx="1.6" />
    </svg>
  );
}

function IconChart() {
  return (
    <svg {...ico} strokeLinecap="round">
      <path d="M3.5 16.5h13" />
      <path d="M6 13.5V9M10 13.5V5.5M14 13.5v-3" strokeWidth="2.2" />
    </svg>
  );
}
