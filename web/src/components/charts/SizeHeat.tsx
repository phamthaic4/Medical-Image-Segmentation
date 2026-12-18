"use client";

import { LABEL, SIZE_COUNTS, exp, f, pm } from "@/lib/bench";
import { TipRow, useTooltip } from "./Tooltip";

// Ramp tuần tự một sắc độ (xanh lá nhạt → đậm) — đậm hơn = Dice cao hơn.
const RAMP = ["#e6f4ea", "#d2ecd9", "#bce3c8", "#a3d8b3", "#86cb9b", "#69bd84", "#4caf6e", "#34a05b", "#22904b", "#16803f", "#0f7036", "#0b602e", "#085126"];
const LO = 0.45;
const HI = 0.95;

function shade(v: number) {
  const t = Math.min(1, Math.max(0, (v - LO) / (HI - LO)));
  const idx = Math.round(t * (RAMP.length - 1));
  return { bg: RAMP[idx], fg: idx >= 6 ? "#ffffff" : "#1f1f1f" };
}

const ROWS = [
  { id: "E1" },
  { id: "E2" },
  { id: "E3" },
  { id: "E4" },
  { id: "E5_dice", label: "U-Net-R34 · Dice loss" },
  { id: "E5_focal", label: "U-Net-R34 · Focal loss" },
  { id: "E5_tversky", label: "U-Net-R34 · Tversky loss" },
  { id: "E6_box", label: "SAM · hộp GT (cận trên)" },
  { id: "E6_point", label: "SAM · một điểm (cận trên)" },
];

const COLS = [
  { key: "small", label: "Nhỏ", sub: "< 5% ảnh" },
  { key: "medium", label: "Vừa", sub: "5–20%" },
  { key: "large", label: "Lớn", sub: "≥ 20%" },
] as const;

export function SizeHeat() {
  const { ref, show, hide, node } = useTooltip();
  return (
    <div ref={ref} className="relative overflow-x-auto">
      <table className="w-full min-w-[460px] border-separate border-spacing-[3px] text-[12.5px]">
        <thead>
          <tr>
            <th />
            {COLS.map((c) => (
              <th key={c.key} className="pb-1 text-center font-normal">
                <span className="block text-ink-2">{c.label}</span>
                <span className="num block text-[11px] text-muted">
                  {c.sub} · n={SIZE_COUNTS[c.key]}
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ROWS.map((r) => {
            const e = exp(r.id);
            return (
              <tr key={r.id}>
                <th className="whitespace-nowrap pr-3 text-left font-normal text-ink-2">{r.label ?? LABEL[r.id]}</th>
                {COLS.map((c) => {
                  const v = e[`dice_${c.key}_mean` as const] as number;
                  const s = e[`dice_${c.key}_std` as const] as number | null;
                  const { bg, fg } = shade(v);
                  const tip = (
                    <div>
                      <p className="mb-1 font-semibold text-ink">
                        {r.label ?? LABEL[r.id]} · polyp {c.label.toLowerCase()}
                      </p>
                      <TipRow k="Dice" v={pm(v, s)} />
                      <TipRow k="Số ảnh" v={SIZE_COUNTS[c.key]} />
                    </div>
                  );
                  return (
                    <td
                      key={c.key}
                      tabIndex={0}
                      onPointerMove={(ev) => show(ev, tip)}
                      onPointerLeave={hide}
                      onFocus={(ev) => show(ev, tip)}
                      onBlur={hide}
                      className="num h-9 rounded-md text-center transition hover:brightness-95"
                      style={{ background: bg, color: fg }}
                    >
                      {f(v)}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="mt-3 flex items-center gap-2 pl-1 text-[11px] text-muted">
        <span className="num">{f(LO, 2)}</span>
        <span className="h-2 w-40 rounded-full" style={{ background: `linear-gradient(to right, ${RAMP.join(",")})` }} />
        <span className="num">{f(HI, 2)}</span>
        <span className="ml-1">Dice test</span>
      </div>
      {node}
    </div>
  );
}
