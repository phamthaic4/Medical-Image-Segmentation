"use client";

import { exp, f, pm } from "@/lib/bench";
import { TipRow, useTooltip } from "./Tooltip";

const POINTS = [
  { id: "E2", label: "BCE+Dice (E2)", dx: -12, dy: -12, anchor: "end" },
  { id: "E5_dice", label: "Dice", dx: -12, dy: 4, anchor: "end" },
  { id: "E5_focal", label: "Focal", dx: 12, dy: 4, anchor: "start" },
  { id: "E5_tversky", label: "Tversky", dx: 8, dy: 22, anchor: "start" },
] as const;

/** Precision–Recall của 4 hàm loss (mean ± std qua 3 seed). Nhận diện bằng nhãn trực tiếp, không dùng màu. */
export function PrecisionRecall() {
  const { ref, show, hide, node } = useTooltip();
  const W = 520;
  const H = 360;
  const m = { l: 52, r: 20, t: 16, b: 44 };
  const lo = 0.86;
  const hi = 0.96;
  const x = (v: number) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
  const y = (v: number) => H - m.b - ((v - lo) / (hi - lo)) * (H - m.t - m.b);
  const ticks = [0.86, 0.88, 0.9, 0.92, 0.94, 0.96];

  return (
    <div ref={ref} className="relative">
      <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label="Biểu đồ Precision theo Recall của bốn hàm loss">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={m.t} y2={H - m.b} stroke="var(--color-line)" />
            <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} stroke="var(--color-line)" />
            <text x={x(t)} y={H - m.b + 18} textAnchor="middle" className="num fill-muted text-[11px]">
              {f(t, 2)}
            </text>
            <text x={m.l - 8} y={y(t) + 4} textAnchor="end" className="num fill-muted text-[11px]">
              {f(t, 2)}
            </text>
          </g>
        ))}
        {/* đường P = R */}
        <line x1={x(lo)} y1={y(lo)} x2={x(hi)} y2={y(hi)} stroke="var(--color-line-2)" strokeDasharray="4 4" />
        <text x={x(0.952)} y={y(0.952) - 8} textAnchor="end" className="fill-faint text-[11px] italic">
          P = R
        </text>
        <text x={(W + m.l - m.r) / 2} y={H - 6} textAnchor="middle" className="fill-ink-2 text-[12px]">
          Recall (bắt được bao nhiêu pixel polyp) →
        </text>
        <text
          transform={`translate(14 ${(H - m.b + m.t) / 2}) rotate(-90)`}
          textAnchor="middle"
          className="fill-ink-2 text-[12px]"
        >
          Precision (ít vẽ lấn ra nền) →
        </text>

        {POINTS.map((p) => {
          const e = exp(p.id);
          const cx = x(e.recall_mean);
          const cy = y(e.precision_mean);
          const tip = (
            <div className="space-y-0.5">
              <p className="mb-1 font-semibold text-ink">{p.label}</p>
              <TipRow k="Recall" v={pm(e.recall_mean, e.recall_std)} />
              <TipRow k="Precision" v={pm(e.precision_mean, e.precision_std)} />
              <TipRow k="Dice" v={pm(e.test_dice_mean, e.test_dice_std)} />
              <TipRow k="Dice polyp nhỏ" v={pm(e.dice_small_mean, e.dice_small_std)} />
            </div>
          );
          return (
            <g
              key={p.id}
              tabIndex={0}
              className="group cursor-default outline-none"
              onPointerMove={(ev) => show(ev, tip)}
              onPointerLeave={hide}
              onFocus={(ev) => show(ev, tip)}
              onBlur={hide}
            >
              <line x1={x(e.recall_mean - (e.recall_std ?? 0))} x2={x(e.recall_mean + (e.recall_std ?? 0))} y1={cy} y2={cy} stroke="var(--color-ink)" strokeOpacity={0.4} strokeWidth={2} strokeLinecap="round" />
              <line y1={y(e.precision_mean - (e.precision_std ?? 0))} y2={y(e.precision_mean + (e.precision_std ?? 0))} x1={cx} x2={cx} stroke="var(--color-ink)" strokeOpacity={0.4} strokeWidth={2} strokeLinecap="round" />
              <circle cx={cx} cy={cy} r={18} fill="transparent" />
              <circle
                cx={cx}
                cy={cy}
                r={6}
                fill={p.id === "E2" ? "var(--color-card)" : "var(--color-accent)"}
                stroke={p.id === "E2" ? "var(--color-accent)" : "var(--color-card)"}
                strokeWidth={2}
                className="transition group-hover:[r:8]"
              />
              <text x={cx + p.dx} y={cy + p.dy} textAnchor={p.anchor} className="fill-ink text-[12.5px] font-semibold">
                {p.label}
              </text>
            </g>
          );
        })}
      </svg>
      {node}
    </div>
  );
}
