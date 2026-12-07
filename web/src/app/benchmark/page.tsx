import type { Metadata } from "next";
import Image from "next/image";
import { DotWhisker } from "@/components/charts/DotWhisker";
import { Forest } from "@/components/charts/Forest";
import { PrecisionRecall } from "@/components/charts/PrecisionRecall";
import { SizeHeat } from "@/components/charts/SizeHeat";
import { EXPS, LABEL, exp, f, pm, signed } from "@/lib/bench";

export const metadata: Metadata = { title: "Benchmark" };

export default function BenchmarkPage() {
  const e1 = exp("E1"), e2 = exp("E2"), e3 = exp("E3"), e4 = exp("E4");
  const tv = exp("E5_tversky"), fo = exp("E5_focal");
  const box = exp("E6_box"), noisy = exp("E6_box_noisy"), point = exp("E6_point");

  return (
    <div className="pt-8 sm:pt-12">
      <header className="grid gap-8 lg:grid-cols-[1.1fr_1fr] lg:items-end">
        <div className="animate-fade-in">
          <p className="eyebrow">Benchmark · 100 ảnh test Kvasir-SEG · 256×256 · τ = 0,5</p>
          <h1 className="mt-3 font-display font-semibold tracking-[-0.02em] text-[36px] leading-[1.1] sm:text-[48px]">
            Pretraining quan trọng hơn <span className="text-gradient">kiến trúc.</span>
          </h1>
          <p className="mt-4 max-w-xl text-[15px] leading-relaxed text-ink-2">
            Kết quả tính sẵn của toàn nhóm (E1–E7): mỗi cấu hình chọn learning rate trên validation, báo cáo trung bình ± độ lệch
            chuẩn qua 3 seed, tập test chỉ đánh giá một lần. Số liệu khớp <code className="num text-[13px]">results/results_final.csv</code>.
          </p>
        </div>
        <div className="grid grid-cols-3 gap-3">
          <Hero value={f(tv.test_dice_mean)} label="Dice cao nhất" sub="U-Net-R34 + Tversky" />
          <Hero value={signed(e3.test_dice_mean - e4.test_dice_mean)} label="Lợi ích pretrain" sub="SegFormer-B2 (E3 − E4)" />
          <Hero value={f(box.test_dice_mean)} label="SAM hộp GT" sub="cận trên, không huấn luyện" muted />
        </div>
      </header>

      {/* ── 2×2 ─────────────────────────────────────────── */}
      <Block
        n="01"
        title="Bảng 2×2: CNN vs Transformer × Scratch vs ImageNet"
        lead="Cùng loss BCE+Dice, cùng augmentation, cùng chọn LR trên validation. Train từ đầu, CNN vượt Transformer rõ rệt; khi cùng pretrain, hai họ kiến trúc gần như ngang nhau (chênh 0,005, p = 0,29)."
      >
        <div className="grid gap-6 lg:grid-cols-[auto_1fr] lg:items-center">
          <div className="grid grid-cols-[auto_1fr_1fr] gap-2 text-[13px]">
            <div />
            <div className="pb-1 text-center text-[12px] text-muted">Train từ đầu</div>
            <div className="pb-1 text-center text-[12px] text-muted">Pretrain ImageNet</div>
            <div className="flex items-center pr-1 text-[11.5px] text-muted sm:pr-2 sm:text-[12px]">CNN</div>
            <Cell e={e1} name="U-Net" tag="E1" />
            <Cell e={e2} name="U-Net-R34" tag="E2" strong />
            <div className="flex items-center pr-1 text-[11.5px] text-muted sm:pr-2 sm:text-[12px]">Trans&shy;former</div>
            <Cell e={e4} name="SegFormer-B2" tag="E4" />
            <Cell e={e3} name="SegFormer-B2" tag="E3" strong />
          </div>
          <ul className="space-y-3 text-[13.5px] leading-relaxed text-ink-2 lg:pl-6">
            <Insight k={signed(e2.test_dice_mean - e1.test_dice_mean)} t="Pretrain giúp CNN: U-Net-R34 hơn U-Net tự cài (p Holm < 0,001, thắng 69/100 ảnh)." />
            <Insight k={signed(e3.test_dice_mean - e4.test_dice_mean)} t="Pretrain giúp Transformer nhiều gần gấp ba (thắng 92/100 ảnh): với chỉ 800 ảnh train, SegFormer từ đầu khó học được đặc trưng cục bộ như CNN." />
            <Insight k={signed(e2.test_dice_mean - e3.test_dice_mean)} t="Khi cùng pretrain, CNN và Transformer chưa khác biệt có ý nghĩa — CI 95% chứa 0." />
          </ul>
        </div>
      </Block>

      {/* ── Tổng quan ───────────────────────────────────── */}
      <Block
        n="02"
        title="Toàn bộ thí nghiệm"
        lead="Mỗi chấm là Dice test trung bình, thanh ngang là ± 1 độ lệch chuẩn giữa các seed. Rê chuột để xem IoU, Precision, Recall."
      >
        <DotWhisker />
        <details className="group mt-6 rounded-xl border border-line">
          <summary className="flex cursor-pointer list-none items-center justify-between px-4 py-2.5 text-[13px] text-ink-2">
            Xem dạng bảng
            <span className="text-muted transition group-open:rotate-180">⌄</span>
          </summary>
          <div className="overflow-x-auto border-t border-line">
            <table className="w-full min-w-[760px] text-[12.5px]">
              <thead>
                <tr className="text-left text-[11.5px] text-muted">
                  {["Thí nghiệm", "Mô tả", "Seed", "Dice test", "IoU test", "Precision", "Recall", "Người chạy"].map((h, i) => (
                    <th key={h} className={`px-3 py-2 font-normal ${i >= 2 && i <= 6 ? "text-right" : ""}`}>
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {EXPS.map((e) => (
                  <tr key={e.experiment} className="border-t border-line/70">
                    <td className="num px-3 py-2 text-ink">{e.experiment}</td>
                    <td className="px-3 py-2 text-ink-2">{e.description}</td>
                    <td className="num px-3 py-2 text-right">{e.n_seeds}</td>
                    <td className="num px-3 py-2 text-right text-ink">{pm(e.test_dice_mean, e.test_dice_std)}</td>
                    <td className="num px-3 py-2 text-right">{pm(e.test_iou_mean, e.test_iou_std)}</td>
                    <td className="num px-3 py-2 text-right">{f(e.precision_mean)}</td>
                    <td className="num px-3 py-2 text-right">{f(e.recall_mean)}</td>
                    <td className="px-3 py-2 text-muted">{e.owner}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </Block>

      {/* ── Loss & kích thước ───────────────────────────── */}
      <Block
        n="03"
        title="Hàm loss đổi cân bằng Precision / Recall, không đổi Dice"
        lead="Bốn hàm loss trên cùng U-Net-R34 cho Dice tổng trong khoảng 0,887–0,901 — chênh nhỏ hơn nhiễu giữa các seed. Khác biệt thật nằm ở kiểu lỗi."
      >
        <div className="grid gap-8 lg:grid-cols-2">
          <div>
            <PrecisionRecall />
          </div>
          <div className="space-y-4">
            <ul className="space-y-3 text-[13.5px] leading-relaxed text-ink-2">
              <Insight
                k={f(tv.recall_mean)}
                t="Tversky (β = 0,7 phạt FN nặng hơn FP) cho Recall cao nhất — ít bỏ sót pixel polyp, đổi lại vẽ lấn nhẹ ra nền."
              />
              <Insight k={f(fo.precision_mean)} t="Focal cho Precision cao nhất nhưng Recall thấp nhất: mask gọn, dễ hụt viền polyp." />
              <Insight
                k={f(tv.dice_small_mean)}
                t="Tversky cũng nhỉnh nhất trên polyp nhỏ (< 5% ảnh) — đúng nhóm dễ bị bỏ sót nhất trên lâm sàng. Chỉ 18 ảnh nên đây là xu hướng, chưa phải kết luận."
              />
            </ul>
          </div>
        </div>
        <div className="mt-10">
          <h3 className="mb-1 text-[14px] font-semibold text-ink">Dice theo kích thước polyp</h3>
          <p className="mb-4 text-[12.5px] text-muted">Với hầu hết mô hình có giám sát, polyp nhỏ là nhóm khó nhất (riêng U-Net scratch yếu nhất ở polyp lớn). SAM có hộp GT lại tốt nhất ở polyp nhỏ vì hộp đã khoanh sẵn vị trí.</p>
          <SizeHeat />
        </div>
      </Block>

      {/* ── SAM ─────────────────────────────────────────── */}
      <Block
        n="04"
        title="SAM zero-shot: mạnh khi được chỉ đúng chỗ"
        lead="SAM ViT-B không được huấn luyện thêm trên Kvasir-SEG. Prompt sinh từ mask thật nên đây là cận trên lạc quan, không so ngang hàng với mô hình tự tìm polyp."
      >
        <div className="grid gap-8 lg:grid-cols-[1fr_1.15fr]">
          <div>
            <PromptBars
              rows={[
                { label: LABEL.E6_box, v: box.test_dice_mean },
                { label: LABEL.E6_box_noisy, v: noisy.test_dice_mean, s: noisy.test_dice_std },
                { label: LABEL.E6_point, v: point.test_dice_mean },
              ]}
              ref2={e2.test_dice_mean}
            />
            <ul className="mt-6 space-y-3 text-[13.5px] leading-relaxed text-ink-2">
              <Insight k={signed(noisy.test_dice_mean - box.test_dice_mean)} t="Chỉ cần hộp lệch ±10%, Dice giảm rõ — nặng nhất ở polyp lớn (0,884 → 0,775), nơi hộp bị cắt hụt hoặc ôm thêm mô lành." />
              <Insight k={f(point.test_dice_mean)} t="Một điểm là quá mơ hồ: SAM thường chỉ tô một phần polyp hoặc tràn sang mô lành." />
            </ul>
          </div>
          <figure className="overflow-hidden rounded-2xl border border-line bg-white">
            <div className="max-h-[520px] overflow-y-auto">
            <Image
              src="/figures/sam_overlays.jpg"
              alt="Lưới overlay SAM: 6 ca tệ nhất và 2 ca tốt nhất theo prompt hộp, với các biến thể hộp nhiễu và điểm"
              width={1400}
              height={1867}
              className="h-auto w-full"
            />
            </div>
            <figcaption className="border-t border-line px-4 py-2.5 text-[12px] leading-relaxed text-muted">
              Xanh lá = đúng (TP), đỏ = vẽ thừa (FP), vàng = bỏ sót (FN), khung xanh dương = prompt. 6 ca tệ nhất theo hộp GT + 2 ca tốt nhất — cuộn để xem hết.
            </figcaption>
          </figure>
        </div>
      </Block>

      {/* ── Kiểm định ───────────────────────────────────── */}
      <Block
        n="05"
        title="Khác biệt nào là thật?"
        lead="Kiểm định theo cặp trên Dice từng ảnh (Wilcoxon signed-rank, hiệu chỉnh Holm cho 10 so sánh). Các khác biệt do pretraining và do kiến trúc khi train từ đầu là rõ ràng. Aug none − basic chỉ lệch về trung vị (nhiều ảnh nhỉnh nhẹ, vài ảnh tệ hẳn), trung bình gần như bằng nhau và chỉ có 1 seed."
      >
        <Forest />
      </Block>

      <p className="mt-12 max-w-3xl text-[12px] leading-relaxed text-muted">
        E7 chỉ có 1 seed nên phương sai giữa các lần huấn luyện chưa được tính vào kiểm định. Metric tính ở 256×256. Dữ liệu chia
        800/100/100 theo ảnh, không theo bệnh nhân. Số liệu sinh bởi <code className="num">scripts/build_results_final.py</code> và
        xuất sang web bằng <code className="num">scripts/export_web_data.py</code>.
      </p>
    </div>
  );
}

function Hero({ value, label, sub, muted }: { value: string; label: string; sub: string; muted?: boolean }) {
  return (
    <div className="card min-w-0 px-3 py-3.5 sm:px-4 sm:py-4">
      <p className={`num text-[20px] leading-none tracking-tight sm:text-[26px] ${muted ? "text-ink-2" : "text-ink"}`}>{value}</p>
      <p className="mt-2 text-[12.5px] font-semibold text-ink-2">{label}</p>
      <p className="mt-0.5 text-[11.5px] leading-snug text-muted">{sub}</p>
    </div>
  );
}

function Block({ n, title, lead, children }: { n: string; title: string; lead: string; children: React.ReactNode }) {
  return (
    <section className="card mt-8 px-5 py-6 sm:px-8 sm:py-8">
      <div className="mb-7 grid gap-2 lg:grid-cols-[56px_1fr]">
        <span className="num text-[13px] text-faint">{n}</span>
        <div>
          <h2 className="font-display text-[23px] font-semibold leading-tight tracking-[-0.02em] text-ink sm:text-[26px]">{title}</h2>
          <p className="mt-2 max-w-3xl text-[14px] leading-relaxed text-muted">{lead}</p>
        </div>
      </div>
      <div className="lg:pl-[56px]">{children}</div>
    </section>
  );
}

function Cell({ e, name, tag, strong }: { e: ReturnType<typeof exp>; name: string; tag: string; strong?: boolean }) {
  return (
    <div className={`min-w-0 rounded-xl px-3 py-2.5 sm:min-w-[150px] sm:px-4 sm:py-3 ${strong ? "btn-primary shadow-[var(--shadow-card)]" : "bg-paper-2"}`}>
      <p className={`text-[11.5px] ${strong ? "text-white/80" : "text-muted"}`}>
        {tag} · {name}
      </p>
      <p className="num mt-1 text-[20px] leading-none sm:text-[24px]">{f(e.test_dice_mean)}</p>
      <p className={`num mt-1 text-[11.5px] ${strong ? "text-white/70" : "text-muted"}`}>± {f(e.test_dice_std)}</p>
    </div>
  );
}

function Insight({ k, t }: { k: string; t: string }) {
  return (
    <li className="grid grid-cols-[60px_1fr] gap-3 sm:grid-cols-[72px_1fr]">
      <span className="num pt-px text-[14px] text-accent">{k}</span>
      <span>{t}</span>
    </li>
  );
}

function PromptBars({ rows, ref2 }: { rows: { label: string; v: number; s?: number | null }[]; ref2: number }) {
  return (
    <div>
      <div className="space-y-4">
        {rows.map((r) => (
          <div key={r.label}>
            <div className="mb-1.5 flex items-baseline justify-between text-[13px]">
              <span className="text-ink-2">{r.label}</span>
              <span className="num text-ink">{pm(r.v, r.s ?? null)}</span>
            </div>
            <div className="relative h-3 rounded-full bg-paper-2">
              <div className="h-full rounded-full bg-accent-bright" style={{ width: `${r.v * 100}%` }} />
              <span className="absolute -inset-y-1 w-px border-l border-dashed border-accent" style={{ left: `${ref2 * 100}%` }} />
            </div>
          </div>
        ))}
      </div>
      <p className="mt-3 flex items-center gap-1.5 text-[11.5px] text-muted">
        <span className="h-3 w-px border-l border-dashed border-accent" /> U-Net-R34 không cần prompt: {f(ref2)} · trục 0 → 1
      </p>
    </div>
  );
}
