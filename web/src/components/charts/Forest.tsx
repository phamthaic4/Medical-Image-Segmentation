"use client";

import { PAIRED, f, signed } from "@/lib/bench";
import { TipRow, useTooltip } from "./Tooltip";

const NAME: Record<string, string> = {
  E1: "E1",
  E2: "E2",
  E3: "E3",
  E4: "E4",
  E5_tversky: "Tversky",
  E5_focal: "Focal",
  E5_dice: "Dice",
  E7_strong: "Aug strong",
  E7_none: "Aug none",
  E7_basic: "Aug basic",
  E6_box: "SAM hộp GT",
};

const fmtP = (p: number) => (p < 0.001 ? "< 0,001" : f(p, p < 0.01 ? 4 : 2));

/** Forest plot: chênh Dice trung bình theo cặp ảnh, CI 95% bootstrap, Wilcoxon + Holm. */
export function Forest() {
  const { ref, show, hide, node } = useTooltip();
  const lo = -0.05;
  const hi = 0.15;
  const pos = (v: number) => `${((v - lo) / (hi - lo)) * 100}%`;
  const ticks = [-0.05, 0, 0.05, 0.1, 0.15];

  return (
    <div ref={ref} className="relative">
      <div className="grid grid-cols-[118px_1fr_54px] gap-x-2 sm:grid-cols-[minmax(170px,1.2fr)_2fr_70px] sm:gap-x-4 text-[12.5px]">
        <div className="text-[11px] text-muted">So sánh (A − B)</div>
        <div className="relative h-5">
          {ticks.map((t) => (
            <span key={t} className="num absolute -translate-x-1/2 text-[11px] text-muted" style={{ left: pos(t) }}>
              {t === 0 ? "0" : signed(t, 2)}
            </span>
          ))}
        </div>
        <div className="text-right text-[11px] text-muted">p (Holm)</div>

        {PAIRED.map((p) => {
          const sig = String(p.significant).toLowerCase() === "true";
          const tip = (
            <div className="space-y-0.5">
              <p className="mb-1 font-semibold text-ink">{p.question}</p>
              <TipRow k="Dice A / B" v={`${f(p.mean_dice_A)} / ${f(p.mean_dice_B)}`} />
              <TipRow k="Chênh TB" v={signed(p.mean_diff, 4)} />
              <TipRow k="CI 95%" v={`[${signed(p.ci95_low, 3)}, ${signed(p.ci95_high, 3)}]`} />
              <TipRow k="A thắng / B thắng" v={`${p.A_better} / ${p.B_better}`} />
              <TipRow k="p Wilcoxon (Holm)" v={fmtP(p.p_holm)} />
            </div>
          );
          return (
            <div key={`${p.A}-${p.B}`} className="contents">
              <div className="py-1.5">
                <p className="text-ink">
                  {NAME[p.A] ?? p.A} <span className="text-faint">−</span> {NAME[p.B] ?? p.B}
                </p>
                <p className="text-[11.5px] leading-snug text-muted">{p.question}</p>
              </div>
              <div
                className="group relative cursor-default"
                tabIndex={0}
                aria-label={`${p.question}: chênh ${signed(p.mean_diff)}, CI 95% từ ${signed(p.ci95_low)} đến ${signed(p.ci95_high)}`}
                onPointerMove={(ev) => show(ev, tip)}
                onPointerLeave={hide}
                onFocus={(ev) => show(ev, tip)}
                onBlur={hide}
              >
                {ticks.map((t) => (
                  <span
                    key={t}
                    className={`absolute inset-y-0 w-px ${t === 0 ? "bg-ink/50" : "bg-line/70"}`}
                    style={{ left: pos(t) }}
                  />
                ))}
                <span className="absolute inset-y-0 -inset-x-1 rounded-md transition group-hover:bg-ink/[0.03]" />
                <span
                  className="absolute top-1/2 h-[2px] -translate-y-1/2 rounded-full bg-ink/55"
                  style={{ left: pos(Math.max(lo, p.ci95_low)), width: `calc(${pos(Math.min(hi, p.ci95_high))} - ${pos(Math.max(lo, p.ci95_low))})` }}
                />
                <span
                  className={`absolute top-1/2 h-[11px] w-[11px] -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-card ${
                    sig ? "bg-accent" : "border-2 border-ink/60 bg-card"
                  }`}
                  style={{ left: pos(p.mean_diff) }}
                />
              </div>
              <div className={`num flex items-center justify-end ${sig ? "font-semibold text-accent" : "text-muted"}`}>
                {fmtP(p.p_holm)}
              </div>
            </div>
          );
        })}
      </div>
      <div className="mt-4 flex flex-wrap gap-x-5 gap-y-1.5 text-[11.5px] text-muted">
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-accent" /> Khác biệt có ý nghĩa (Holm, α = 0,05)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full border-2 border-ink/60 bg-card" /> Chưa đủ bằng chứng
        </span>
        <span>Thanh ngang: CI 95% bootstrap theo ảnh (10.000 lần)</span>
      </div>
      {node}
    </div>
  );
}
