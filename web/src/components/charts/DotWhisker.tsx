"use client";

import { GROUPS, LABEL, exp, f, pm } from "@/lib/bench";
import { TipRow, useTooltip } from "./Tooltip";

/** Dot + whisker (mean ± std) Dice test của mọi thí nghiệm, nhóm theo câu hỏi nghiên cứu. */
export function DotWhisker() {
  const { ref, show, hide, node } = useTooltip();
  const lo = 0.5;
  const hi = 1.0;
  const ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
  const pos = (v: number) => `${((v - lo) / (hi - lo)) * 100}%`;
  const ref2 = exp("E2").test_dice_mean;

  return (
    <div ref={ref} className="relative">
      <div className="grid grid-cols-[112px_1fr_44px] gap-x-2 sm:grid-cols-[minmax(150px,230px)_1fr_76px] sm:gap-x-4 text-[12px]">
        {/* trục trên */}
        <div />
        <div className="relative h-6">
          {ticks.map((t) => (
            <span key={t} className="num absolute -translate-x-1/2 text-[11px] text-muted" style={{ left: pos(t) }}>
              {f(t, 1)}
            </span>
          ))}
        </div>
        <div className="text-right text-[11px] text-muted">Dice test</div>

        {GROUPS.map((g) => (
          <Group key={g.title} g={g} pos={pos} ticks={ticks} refLine={pos(ref2)} show={show} hide={hide} />
        ))}
      </div>
      <div className="mt-4 flex flex-wrap gap-x-5 gap-y-1.5 pl-1 text-[11.5px] text-muted">
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-accent" /> Có giám sát · mean ± std qua seed
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full border-2 border-accent bg-card" /> SAM zero-shot · cận trên
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-3 w-px border-l border-dashed border-ink/50" /> Mốc U-Net-R34 (E2)
        </span>
      </div>
      {node}
    </div>
  );
}

function Group({
  g,
  pos,
  ticks,
  refLine,
  show,
  hide,
}: {
  g: (typeof GROUPS)[number];
  pos: (v: number) => string;
  ticks: number[];
  refLine: string;
  show: ReturnType<typeof useTooltip>["show"];
  hide: () => void;
}) {
  return (
    <>
      <div className="col-span-3 mt-4 flex items-baseline gap-2 border-b border-line pb-1.5 first:mt-0">
        <span className="text-[12.5px] font-semibold text-ink">{g.title}</span>
        {g.note && <span className="text-[11.5px] text-muted">· {g.note}</span>}
      </div>
      {g.rows.map((r) => {
        const e = exp(r.id);
        const m = e.test_dice_mean;
        const s = e.test_dice_std ?? 0;
        const tip = (
          <div className="space-y-0.5">
            <p className="mb-1 font-semibold text-ink">{r.label ?? LABEL[r.id]}</p>
            <TipRow k="Dice test" v={pm(m, e.test_dice_std)} />
            <TipRow k="IoU" v={pm(e.test_iou_mean, e.test_iou_std)} />
            <TipRow k="Precision" v={f(e.precision_mean)} />
            <TipRow k="Recall" v={f(e.recall_mean)} />
            <TipRow k="Số seed" v={e.n_seeds} />
          </div>
        );
        return (
          <div key={g.title + r.id} className="contents">
            <div className="flex items-center truncate py-2 pr-2 text-ink-2">{r.label ?? LABEL[r.id]}</div>
            <div
              className="group relative h-9 cursor-default"
              tabIndex={0}
              aria-label={`${r.label ?? LABEL[r.id]}: Dice ${pm(m, e.test_dice_std)}`}
              onPointerMove={(ev) => show(ev, tip)}
              onPointerLeave={hide}
              onFocus={(ev) => show(ev, tip)}
              onBlur={hide}
            >
              {ticks.map((t) => (
                <span key={t} className="absolute inset-y-0 w-px bg-line/70" style={{ left: pos(t) }} />
              ))}
              <span className="absolute inset-y-1 w-px border-l border-dashed border-ink/35" style={{ left: refLine }} />
              <span className="absolute inset-y-0 -inset-x-1 rounded-md bg-ink/0 transition group-hover:bg-ink/[0.03]" />
              {s > 0 && (
                <span
                  className="absolute top-1/2 h-[2px] -translate-y-1/2 rounded-full bg-ink/45"
                  style={{ left: pos(m - s), width: `calc(${pos(m + s)} - ${pos(m - s)})` }}
                />
              )}
              <span
                className={`absolute top-1/2 h-[11px] w-[11px] -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-card transition group-hover:scale-125 ${
                  g.upperBound ? "border-2 border-accent bg-card" : "bg-accent"
                }`}
                style={{ left: pos(m) }}
              />
            </div>
            <div className="num flex items-center justify-end text-[12.5px] text-ink">{f(m)}</div>
          </div>
        );
      })}
    </>
  );
}
