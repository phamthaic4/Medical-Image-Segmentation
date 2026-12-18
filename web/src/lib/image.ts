// Xử lý ảnh phía trình duyệt: thu nhỏ trước khi gửi, dựng lớp phủ mask, tính Dice với GT.

export const MAX_SIDE = 1024;

export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Không đọc được ảnh."));
    img.src = src;
  });
}

/** Thu nhỏ ảnh về cạnh dài ≤ MAX_SIDE (§8.4) và mã hóa JPEG. */
export async function prepareUpload(file: File): Promise<{ blob: Blob; url: string; width: number; height: number }> {
  if (!file.type.startsWith("image/")) throw new Error("Vui lòng chọn một tệp ảnh (JPG, PNG, WebP).");
  if (file.size > 20 * 1024 * 1024) throw new Error("Ảnh lớn hơn 20 MB.");
  const srcUrl = URL.createObjectURL(file);
  try {
    const img = await loadImage(srcUrl);
    const scale = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
    const width = Math.round(img.naturalWidth * scale);
    const height = Math.round(img.naturalHeight * scale);
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d")!;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, width, height);
    const blob = await new Promise<Blob>((res, rej) =>
      canvas.toBlob((b) => (b ? res(b) : rej(new Error("Không mã hóa được ảnh."))), "image/jpeg", 0.92),
    );
    return { blob, url: URL.createObjectURL(blob), width, height };
  } finally {
    URL.revokeObjectURL(srcUrl);
  }
}

/** Đọc mask (PNG/JPG) thành mảng nhị phân Uint8Array kích thước w×h. */
export async function readBinaryMask(src: string, width: number, height: number): Promise<Uint8Array> {
  const img = await loadImage(src);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, 0, 0, width, height);
  const { data } = ctx.getImageData(0, 0, width, height);
  const out = new Uint8Array(width * height);
  for (let i = 0, p = 0; i < out.length; i++, p += 4) out[i] = data[p] > 127 ? 1 : 0;
  return out;
}

export const b64png = (b64: string) => `data:image/png;base64,${b64}`;

function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

/** Vẽ lớp phủ: vùng tô (fill) và viền (edge) tách thành 2 canvas để đổi độ trong suốt bằng CSS. */
export function paintMask(
  mask: Uint8Array,
  width: number,
  height: number,
  fillCanvas: HTMLCanvasElement | null,
  edgeCanvas: HTMLCanvasElement | null,
  color: string,
) {
  const [r, g, b] = hexToRgb(color);
  const radius = Math.max(1, Math.round(Math.max(width, height) / 380));
  const edge = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (!mask[i]) continue;
      let border = false;
      for (let dy = -radius; dy <= radius && !border; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= height) { border = true; break; }
        for (let dx = -radius; dx <= radius; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= width || !mask[yy * width + xx]) { border = true; break; }
        }
      }
      if (border) edge[i] = 1;
    }
  }
  const draw = (canvas: HTMLCanvasElement | null, src: Uint8Array, alpha: number) => {
    if (!canvas) return;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d")!;
    const img = ctx.createImageData(width, height);
    for (let i = 0, p = 0; i < src.length; i++, p += 4) {
      if (!src[i]) continue;
      img.data[p] = r;
      img.data[p + 1] = g;
      img.data[p + 2] = b;
      img.data[p + 3] = alpha;
    }
    ctx.putImageData(img, 0, 0);
  };
  draw(fillCanvas, mask, 255);
  draw(edgeCanvas, edge, 255);
}

export function diceIou(pred: Uint8Array, gt: Uint8Array) {
  let inter = 0, sp = 0, sg = 0;
  for (let i = 0; i < pred.length; i++) {
    sp += pred[i];
    sg += gt[i];
    inter += pred[i] & gt[i];
  }
  const eps = 1e-6;
  return {
    dice: (2 * inter + eps) / (sp + sg + eps),
    iou: (inter + eps) / (sp + sg - inter + eps),
  };
}
