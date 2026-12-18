import benchJson from "@/data/benchmark.json";

export interface Exp {
  experiment: string;
  owner: string;
  description: string;
  model: string;
  lr: number | null;
  n_seeds: number;
  n_test: number;
  val_dice_mean: number | null;
  val_dice_std: number | null;
  test_dice_mean: number;
  test_dice_std: number | null;
  test_iou_mean: number;
  test_iou_std: number | null;
  precision_mean: number;
  precision_std: number | null;
  recall_mean: number;
  recall_std: number | null;
  dice_small_mean: number;
  dice_small_std: number | null;
  dice_medium_mean: number;
  dice_medium_std: number | null;
  dice_large_mean: number;
  dice_large_std: number | null;
  epochs_mean: number | null;
  params: number | null;
}

export interface Paired {
  A: string;
  B: string;
  question: string;
  mean_dice_A: number;
  mean_dice_B: number;
  mean_diff: number;
  ci95_low: number;
  ci95_high: number;
  median_diff: number;
  A_better: number;
  B_better: number;
  p_wilcoxon: number;
  p_holm: number;
  significant: string | boolean;
}

const raw = benchJson as unknown as { experiments: Exp[]; paired: Paired[]; size_counts: Record<string, number> };

export const EXPS = raw.experiments;
export const PAIRED = raw.paired;
export const SIZE_COUNTS = raw.size_counts;
export const exp = (id: string) => EXPS.find((e) => e.experiment === id)!;

export const LABEL: Record<string, string> = {
  E1: "U-Net · scratch",
  E2: "U-Net-R34 · ImageNet",
  E3: "SegFormer-B2 · ImageNet",
  E4: "SegFormer-B2 · scratch",
  E5_dice: "Dice",
  E5_focal: "Focal (γ=2, α=0,25)",
  E5_tversky: "Tversky (α=0,3, β=0,7)",
  E7_none: "Không augmentation",
  E7_basic: "Basic (mặc định)",
  E7_strong: "Strong",
  E6_box: "Hộp GT",
  E6_box_noisy: "Hộp GT nhiễu ±10%",
  E6_point: "Một điểm trong polyp",
};

export const GROUPS: { title: string; note?: string; rows: { id: string; label?: string }[]; upperBound?: boolean }[] = [
  {
    title: "Kiến trúc × khởi tạo",
    note: "3 seed · BCE+Dice · aug basic",
    rows: [{ id: "E1" }, { id: "E2" }, { id: "E3" }, { id: "E4" }],
  },
  {
    title: "Hàm loss trên U-Net-R34",
    note: "3 seed · chỉ đổi loss so với E2",
    rows: [{ id: "E2", label: "BCE+Dice (mốc E2)" }, { id: "E5_dice" }, { id: "E5_focal" }, { id: "E5_tversky" }],
  },
  {
    title: "Augmentation trên U-Net-R34",
    note: "1 seed (seed 0)",
    rows: [{ id: "E7_none" }, { id: "E7_basic" }, { id: "E7_strong" }],
  },
  {
    title: "SAM ViT-B zero-shot",
    note: "prompt lấy từ GT ⇒ cận trên lạc quan",
    rows: [{ id: "E6_box" }, { id: "E6_box_noisy" }, { id: "E6_point" }],
    upperBound: true,
  },
];

export const f = (v: number | null | undefined, d = 3) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(d).replace(".", ",");
export const pm = (m: number | null | undefined, s: number | null | undefined, d = 3) =>
  s == null ? f(m, d) : `${f(m, d)} ± ${f(s, d)}`;
export const signed = (v: number, d = 3) => `${v >= 0 ? "+" : "−"}${f(Math.abs(v), d)}`;
