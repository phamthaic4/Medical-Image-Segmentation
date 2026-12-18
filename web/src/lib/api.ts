// Gọi FastAPI backend (server/app.py) trực tiếp từ trình duyệt (§8.4).

// Mặc định "/api": Next.js chuyển tiếp sang FastAPI cùng máy (xem next.config.ts).
// Bản Vercel đặt URL đầy đủ của Hugging Face Space.
export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "/api").replace(/\/+$/, "");

/** Backend chạy trên máy (run_demo.bat) hay trên Hugging Face Space. */
export const IS_LOCAL_API =
  API_URL.startsWith("/") || /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:|\/|$)/.test(API_URL);

export type ModelId = "unet" | "unet_r34" | "segformer";

export interface Health {
  status: string;
  models_loaded: string[];
  device: string;
}

export interface ApiModel {
  id: ModelId;
  name: string;
  params: number;
  test_dice: number | null;
  checkpoint_loaded: boolean;
}

export interface Prediction {
  model: ModelId;
  threshold: number;
  width: number;
  height: number;
  mask_png_b64: string;
  heatmap_png_b64: string;
  area_pct: number;
  latency_ms: number;
}

export class ApiError extends Error {
  constructor(message: string, public status?: number) {
    super(message);
  }
}

async function request<T>(path: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<T> {
  const { timeoutMs = 30000, signal, ...rest } = init;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(new DOMException("timeout", "TimeoutError")), timeoutMs);
  const onAbort = () => ctrl.abort(signal?.reason);
  signal?.addEventListener("abort", onAbort);
  try {
    const res = await fetch(`${API_URL}${path}`, { ...rest, signal: ctrl.signal });
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const body = await res.json();
        if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      } catch {
        /* giữ thông báo mặc định */
      }
      throw new ApiError(detail, res.status);
    }
    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (signal?.aborted) throw err;
    if (ctrl.signal.aborted) throw new ApiError("Máy chủ phản hồi quá lâu — backend có thể vẫn đang nạp mô hình, thử lại sau ít giây.");
    throw new ApiError(
      IS_LOCAL_API
        ? "Không kết nối được máy chủ suy luận. Kiểm tra cửa sổ backend (run_demo.bat) còn chạy không."
        : "Không kết nối được máy chủ suy luận. Space có thể đang ngủ — đợi khoảng 1 phút rồi thử lại.",
    );
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }
}

export const getHealth = (timeoutMs = 6000) => request<Health>("/health", { timeoutMs });
export const getModels = () => request<{ models: ApiModel[] }>("/models", { timeoutMs: 8000 });

export function predict(file: Blob, model: ModelId, threshold: number, signal?: AbortSignal) {
  const form = new FormData();
  form.append("file", file, "image.jpg");
  form.append("model", model);
  form.append("threshold", threshold.toFixed(2));
  return request<Prediction>("/predict", { method: "POST", body: form, signal, timeoutMs: 60000 });
}
