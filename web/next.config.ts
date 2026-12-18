import type { NextConfig } from "next";

// Backend FastAPI mà /api/* chuyển tiếp tới (cùng máy). Nhờ vậy trình duyệt chỉ cần nói chuyện với
// một địa chỉ duy nhất — cần cho chế độ link công khai (run_demo.bat -Public, Cloudflare Tunnel).
const BACKEND_URL = (process.env.BACKEND_URL || "http://127.0.0.1:7860").replace(/\/+$/, "");

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // Cho phép mở bản dev qua link Cloudflare Tunnel.
  allowedDevOrigins: ["*.trycloudflare.com"],
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${BACKEND_URL}/:path*` }];
  },
};

export default nextConfig;
