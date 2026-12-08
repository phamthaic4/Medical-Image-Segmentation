"use client";

import { useId } from "react";

export function Section({ title, hint, children, aside }: { title: string; hint?: string; children: React.ReactNode; aside?: React.ReactNode }) {
  return (
    <section className="border-b border-line px-5 py-4 last:border-b-0">
      <div className="mb-3 flex items-baseline justify-between gap-3">
        <h3 className="eyebrow">{title}</h3>
        {aside}
      </div>
      {hint && <p className="-mt-1.5 mb-3 text-[12.5px] leading-relaxed text-muted">{hint}</p>}
      {children}
    </section>
  );
}

export function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format,
  hint,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  format: (v: number) => string;
  hint?: string;
}) {
  const id = useId();
  const fill = ((value - min) / (max - min)) * 100;
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between">
        <label htmlFor={id} className="text-[13.5px] text-ink-2">
          {label}
        </label>
        <span className="num rounded-md bg-paper-2 px-1.5 py-0.5 text-[12.5px] text-ink">{format(value)}</span>
      </div>
      <input
        id={id}
        type="range"
        className="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ ["--fill" as string]: `${fill}%` }}
      />
      {hint && <p className="mt-0.5 text-[12px] leading-relaxed text-muted">{hint}</p>}
    </div>
  );
}

export function Segmented<T extends string>({
  value,
  onChange,
  options,
  label,
}: {
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string; disabled?: boolean }[];
  label: string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="grid auto-cols-fr grid-flow-col gap-1 rounded-full bg-paper-2 p-1">
      {options.map((o) => {
        const active = o.value === value;
        return (
          <button
            key={o.value}
            type="button"
            role="radio"
            aria-checked={active}
            disabled={o.disabled}
            onClick={() => onChange(o.value)}
            className={`rounded-full px-2 py-1.5 text-[13px] transition ${
              active ? "bg-card font-semibold text-accent-2 shadow-[0_1px_3px_rgb(16_40_24/0.12)]" : "text-muted hover:text-ink-2"
            } disabled:cursor-not-allowed disabled:opacity-40`}
          >
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

export function Toggle({
  checked,
  onChange,
  label,
  disabled,
  hint,
  swatch,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
  disabled?: boolean;
  hint?: string;
  swatch?: string;
}) {
  const id = useId();
  return (
    <div className={`flex items-start justify-between gap-3 ${disabled ? "opacity-45" : ""}`}>
      <label htmlFor={id} className="flex cursor-pointer items-center gap-2 text-[13.5px] text-ink-2">
        {swatch && <span className="h-2.5 w-2.5 rounded-full" style={{ background: swatch }} />}
        <span>
          {label}
          {hint && <span className="block text-[12px] text-muted">{hint}</span>}
        </span>
      </label>
      <button
        id={id}
        type="button"
        role="switch"
        aria-checked={checked}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className={`relative mt-0.5 h-[22px] w-[38px] shrink-0 rounded-full transition-colors ${
          checked ? "bg-accent" : "bg-line-2"
        } disabled:cursor-not-allowed`}
      >
        <span
          className={`absolute left-0 top-[3px] h-4 w-4 rounded-full bg-white shadow transition-transform ${
            checked ? "translate-x-[19px]" : "translate-x-[3px]"
          }`}
        />
      </button>
    </div>
  );
}

export function Stat({
  label,
  value,
  unit,
  sub,
  tone = "default",
}: {
  label: string;
  value: React.ReactNode;
  unit?: string;
  sub?: React.ReactNode;
  tone?: "default" | "accent";
}) {
  return (
    <div className="min-w-0">
      <p className="text-[12px] text-muted">{label}</p>
      <p className={`num mt-0.5 truncate text-[22px] leading-tight ${tone === "accent" ? "text-accent" : "text-ink"}`}>
        {value}
        {unit && <span className="ml-0.5 text-[13px] text-muted">{unit}</span>}
      </p>
      {sub && <p className="mt-0.5 text-[11.5px] text-muted">{sub}</p>}
    </div>
  );
}

export function Notice({ tone = "warn", children }: { tone?: "warn" | "info"; children: React.ReactNode }) {
  return (
    <div
      className={`flex gap-2.5 rounded-2xl px-3.5 py-2.5 text-[12.5px] leading-relaxed ${
        tone === "warn" ? "bg-warn-soft text-warn" : "bg-accent-soft text-accent-2"
      }`}
    >
      <svg width="15" height="15" viewBox="0 0 16 16" className="mt-0.5 shrink-0" aria-hidden="true">
        <circle cx="8" cy="8" r="6.6" fill="none" stroke="currentColor" strokeWidth="1.4" />
        <path d="M8 4.6v4M8 11v.2" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      </svg>
      <div>{children}</div>
    </div>
  );
}
