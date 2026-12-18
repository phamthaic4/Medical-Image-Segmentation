import type { Metadata } from "next";
import { Roboto } from "next/font/google";
import { Backdrop } from "@/components/Backdrop";
import { SiteHeader } from "@/components/SiteHeader";
import { SiteFooter } from "@/components/SiteFooter";
import { StoreProvider } from "@/lib/store";
import "./globals.css";

// Font tải lúc build rồi tự host cùng trang (không gọi Google khi người dùng mở web).
const roboto = Roboto({
  subsets: ["latin", "vietnamese"],
  weight: ["300", "400", "500", "600", "700"],
  variable: "--font-roboto",
  display: "swap",
});

export const metadata: Metadata = {
  title: { default: "PolypSeg — Phân đoạn polyp nội soi", template: "%s · PolypSeg" },
  description:
    "Demo bài tập lớn: phân đoạn polyp trên ảnh nội soi Kvasir-SEG với U-Net, U-Net-ResNet34 và SegFormer-B2. Sản phẩm học tập, không dùng để chẩn đoán.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="vi" className={roboto.variable}>
      <body className="relative flex min-h-dvh flex-col">
        <Backdrop />
        <StoreProvider>
          <SiteHeader />
          <main className="mx-auto w-full max-w-[1320px] flex-1 px-5 pb-20 sm:px-8">{children}</main>
          <SiteFooter />
        </StoreProvider>
      </body>
    </html>
  );
}
