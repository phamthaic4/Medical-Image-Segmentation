import type { Metadata } from "next";
import { SiteHeader } from "@/components/SiteHeader";
import { SiteFooter } from "@/components/SiteFooter";
import { StoreProvider } from "@/lib/store";
import "./globals.css";


export const metadata: Metadata = {
  title: { default: "PolypSeg — Phân đoạn polyp nội soi", template: "%s · PolypSeg" },
  description:
    "Demo bài tập lớn: phân đoạn polyp trên ảnh nội soi Kvasir-SEG với U-Net, U-Net-ResNet34 và SegFormer-B2. Sản phẩm học tập, không dùng để chẩn đoán.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="vi">
      <body className="flex min-h-dvh flex-col">
        <StoreProvider>
          <SiteHeader />
          <main className="mx-auto w-full max-w-[1320px] flex-1 px-5 pb-16 sm:px-8">{children}</main>
          <SiteFooter />
        </StoreProvider>
      </body>
    </html>
  );
}
