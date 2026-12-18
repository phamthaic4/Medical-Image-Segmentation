import Link from "next/link";

/** Phần mở đầu căn giữa của mỗi trang: dòng thông báo nhỏ, tiêu đề lớn nét mảnh, mô tả. */
export function PageHero({
  note,
  noteHref,
  title,
  lead,
  children,
}: {
  note?: React.ReactNode;
  noteHref?: string;
  title: React.ReactNode;
  lead?: React.ReactNode;
  children?: React.ReactNode;
}) {
  const noteBody = note && (
    <>
      <Sparkle />
      <span>
        {note}
        {noteHref && <span aria-hidden="true"> →</span>}
      </span>
    </>
  );
  return (
    <header className="mx-auto flex max-w-3xl animate-fade-in flex-col items-center pb-12 pt-14 text-center sm:pb-16 sm:pt-24">
      {note &&
        (noteHref ? (
          <Link href={noteHref} className="flex max-w-2xl items-start gap-2 text-[14px] leading-relaxed text-muted transition hover:text-accent-2">
            {noteBody}
          </Link>
        ) : (
          <p className="flex items-start gap-2 text-[14px] leading-relaxed text-muted">{noteBody}</p>
        ))}
      <h1 className="hero-title mt-6">{title}</h1>
      {lead && <p className="mt-5 max-w-2xl text-[15.5px] leading-relaxed text-ink-2">{lead}</p>}
      {children && <div className="mt-8 w-full">{children}</div>}
    </header>
  );
}

/** Nút viền bo tròn kiểu "pill". */
export function PillLink({ href, icon, children }: { href: string; icon?: React.ReactNode; children: React.ReactNode }) {
  return (
    <Link href={href} className="pill">
      {icon}
      {children}
    </Link>
  );
}

function Sparkle() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true" className="mt-[5px] shrink-0 text-accent-bright">
      <path d="M8 0c.5 3.9 2.1 5.5 6 6-3.9.5-5.5 2.1-6 6-.5-3.9-2.1-5.5-6-6 3.9-.5 5.5-2.1 6-6Z" fill="currentColor" />
      <path d="M13.5 10.5c.2 1.5.8 2.1 2.3 2.3-1.5.2-2.1.8-2.3 2.3-.2-1.5-.8-2.1-2.3-2.3 1.5-.2 2.1-.8 2.3-2.3Z" fill="currentColor" opacity=".55" />
    </svg>
  );
}
