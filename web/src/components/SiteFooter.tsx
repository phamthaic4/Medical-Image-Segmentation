export function SiteFooter() {
  return (
    <footer className="border-t border-white/70 bg-white/50 backdrop-blur-md">
      <div className="mx-auto flex w-full max-w-[1320px] flex-col gap-3 px-5 py-6 text-[12.5px] text-muted sm:flex-row sm:items-center sm:justify-between sm:px-8">
        <p className="flex items-center gap-2 text-ink-2">
          <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true" className="shrink-0 text-warn">
            <path
              d="M8 1.5 15 14H1L8 1.5Z"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.4"
              strokeLinejoin="round"
            />
            <path d="M8 6v3.6M8 11.4v.1" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </svg>
          <span>
            <strong className="font-semibold">Sản phẩm học tập, không dùng để chẩn đoán y khoa.</strong> Không tải lên ảnh
            bệnh nhân thật.
          </span>
        </p>
        <p>
          Dữ liệu: Kvasir-SEG (Jha et al., 2020) · Bài tập lớn Phân đoạn ảnh y tế
        </p>
      </div>
    </footer>
  );
}
