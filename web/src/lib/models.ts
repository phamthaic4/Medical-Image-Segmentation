import type { ApiModel, ModelId } from "./api";

export interface ModelMeta {
  id: ModelId;
  short: string;
  name: string;
  family: "CNN" | "Transformer";
  init: string;
  experiment: string;
  color: string;
  testDice: number;
  testDiceStd: number;
  params: number;
}

// Số liệu test (100 ảnh, mean ± std 3 seed) khớp results/results_final.csv.
export const MODELS: ModelMeta[] = [
  {
    id: "unet",
    short: "U-Net",
    name: "U-Net (tự cài, train từ đầu)",
    family: "CNN",
    init: "Scratch",
    experiment: "E1 · M1",
    color: "var(--color-m-unet)",
    testDice: 0.8624,
    testDiceStd: 0.0209,
    params: 31_037_633,
  },
  {
    id: "unet_r34",
    short: "U-Net-R34",
    name: "U-Net + ResNet34 (ImageNet)",
    family: "CNN",
    init: "Pretrained",
    experiment: "E2 · M2",
    color: "var(--color-m-unet_r34)",
    testDice: 0.8978,
    testDiceStd: 0.0147,
    params: 24_436_369,
  },
  {
    id: "segformer",
    short: "SegFormer-B2",
    name: "SegFormer-B2 (ImageNet)",
    family: "Transformer",
    init: "Pretrained",
    experiment: "E3 · M3",
    color: "var(--color-m-segformer)",
    testDice: 0.8924,
    testDiceStd: 0.0151,
    params: 27_347_393,
  },
];

export const modelMeta = (id: string) => MODELS.find((m) => m.id === id);

export function mergeApiModels(api: ApiModel[] | null) {
  return MODELS.map((m) => {
    const a = api?.find((x) => x.id === m.id);
    return {
      ...m,
      available: api ? Boolean(a) : false,
      checkpointLoaded: a?.checkpoint_loaded ?? false,
      params: a?.params ?? m.params,
    };
  });
}

export type ModelState = ReturnType<typeof mergeApiModels>[number];

export const fmtParams = (n: number) => `${(n / 1e6).toFixed(1).replace(".", ",")}M`;
export const fmt = (v: number | null | undefined, d = 3) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(d).replace(".", ",");
