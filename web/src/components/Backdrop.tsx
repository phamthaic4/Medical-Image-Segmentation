/** Nền trang: nền gần trắng, lưới mảnh mờ dần, vài mảng xanh lá nhòe kiểu "mây", cố định khi cuộn. */
export function Backdrop() {
  return (
    <div aria-hidden="true" className="pointer-events-none fixed inset-0 -z-10 overflow-hidden bg-paper">
      <div className="backdrop-grid absolute inset-0" />
      {/* mảng lớn góc trên phải */}
      <div className="blob right-[-8%] top-[-26%] h-[640px] w-[900px] bg-[#a9dcbc] opacity-70" />
      <div className="blob right-[18%] top-[-14%] h-[300px] w-[420px] bg-[#c6ebd3] opacity-80 [animation-delay:-7s]" />
      {/* mảng giữa trái */}
      <div className="blob left-[-12%] top-[26%] h-[560px] w-[680px] bg-[#a6d9b8] opacity-75 [animation-delay:-4s]" />
      <div className="blob left-[20%] top-[34%] h-[300px] w-[420px] bg-[#c4e8d0] opacity-70 [animation-delay:-12s]" />
      {/* mảng nhạt góc dưới phải */}
      <div className="blob bottom-[-22%] right-[-10%] h-[480px] w-[620px] bg-[#c3e9d4] opacity-50 [animation-delay:-9s]" />
      <div className="absolute inset-x-0 bottom-0 h-48 bg-gradient-to-t from-white/80 to-transparent" />
    </div>
  );
}
