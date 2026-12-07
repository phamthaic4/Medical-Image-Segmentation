"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import samplesJson from "@/data/samples.json";
import { ApiError, IS_LOCAL_API, getHealth, getModels, predict, type ApiModel, type Health, type ModelId, type Prediction } from "./api";
import { mergeApiModels, type ModelState } from "./models";

export interface Sample {
  id: string;
  image: string;
  mask: string;
  width: number;
  height: number;
  size_group: "small" | "medium" | "large";
  area_pct: number;
  e2_dice: number;
}
export const SAMPLES = samplesJson as Sample[];

export interface Source {
  key: string;
  kind: "sample" | "upload";
  url: string;
  width: number;
  height: number;
  name: string;
  gtUrl?: string;
  sample?: Sample;
  blob?: Blob;
}

export const sampleSource = (s: Sample): Source => ({
  key: `sample:${s.id}`,
  kind: "sample",
  url: s.image,
  width: s.width,
  height: s.height,
  name: s.id,
  gtUrl: s.mask,
  sample: s,
});

type Conn = "checking" | "online" | "waking" | "offline";

interface Store {
  conn: Conn;
  health: Health | null;
  models: ModelState[];
  recheck: () => void;
  source: Source | null;
  setSource: (s: Source | null) => void;
  runPredict: (src: Source, model: ModelId, tau: number, signal?: AbortSignal) => Promise<Prediction>;
  cached: (src: Source, model: ModelId, tau: number) => Prediction | undefined;
}

const Ctx = createContext<Store | null>(null);

export function StoreProvider({ children }: { children: React.ReactNode }) {
  const [conn, setConn] = useState<Conn>("checking");
  const [health, setHealth] = useState<Health | null>(null);
  const [apiModels, setApiModels] = useState<ApiModel[] | null>(null);
  const [source, setSourceState] = useState<Source | null>(null);
  const [nonce, setNonce] = useState(0);
  const cache = useRef(new Map<string, Prediction>());
  const blobs = useRef(new Map<string, Promise<Blob>>());

  // Kiểm tra /health; backend cần vài chục giây để nạp mô hình nên thử lại vài lần trước khi báo offline.
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const attempt = async (n: number) => {
      try {
        const h = await getHealth(n === 0 ? 5000 : 15000);
        if (!alive) return;
        setHealth(h);
        setConn("online");
        try {
          const m = await getModels();
          if (alive) setApiModels(m.models);
        } catch {
          /* /models lỗi thì vẫn dùng danh sách tĩnh */
        }
        timer = setTimeout(() => alive && attempt(1), 60000);
      } catch {
        if (!alive) return;
        // Space miễn phí ngủ khi vắng truy cập, cần ~1–2 phút để dậy; local chỉ cần chờ nạp mô hình.
        if (n < (IS_LOCAL_API ? 12 : 48)) {
          setConn("waking");
          timer = setTimeout(() => alive && attempt(n + 1), 2500);
        } else {
          setConn("offline");
          setHealth(null);
        }
      }
    };
    setConn((c) => (c === "online" ? c : "checking"));
    attempt(0);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [nonce]);

  const setSource = useCallback((s: Source | null) => {
    setSourceState((prev) => {
      if (prev?.kind === "upload" && prev.key !== s?.key) URL.revokeObjectURL(prev.url);
      return s;
    });
  }, []);

  const blobFor = useCallback((src: Source) => {
    if (src.blob) return Promise.resolve(src.blob);
    let p = blobs.current.get(src.key);
    if (!p) {
      p = fetch(src.url).then((r) => {
        if (!r.ok) throw new ApiError("Không tải được ảnh mẫu.");
        return r.blob();
      });
      blobs.current.set(src.key, p);
    }
    return p;
  }, []);

  const keyOf = (src: Source, model: ModelId, tau: number) => `${src.key}|${model}|${tau.toFixed(2)}`;

  const cached = useCallback((src: Source, model: ModelId, tau: number) => cache.current.get(keyOf(src, model, tau)), []);

  const runPredict = useCallback(
    async (src: Source, model: ModelId, tau: number, signal?: AbortSignal) => {
      const k = keyOf(src, model, tau);
      const hit = cache.current.get(k);
      if (hit) return hit;
      const blob = await blobFor(src);
      const res = await predict(blob, model, tau, signal);
      cache.current.set(k, res);
      if (cache.current.size > 120) cache.current.delete(cache.current.keys().next().value!);
      if (conn !== "online") setConn("online");
      return res;
    },
    [blobFor, conn],
  );

  const value = useMemo<Store>(
    () => ({
      conn,
      health,
      models: mergeApiModels(apiModels),
      recheck: () => setNonce((n) => n + 1),
      source,
      setSource,
      runPredict,
      cached,
    }),
    [conn, health, apiModels, source, setSource, runPredict, cached],
  );

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useStore() {
  const v = useContext(Ctx);
  if (!v) throw new Error("useStore phải nằm trong <StoreProvider>");
  return v;
}

/** Dự đoán cho (ảnh, mô hình, τ); tự hủy request cũ khi tham số đổi. */
export function usePrediction(src: Source | null, model: ModelId | null, tau: number, enabled = true) {
  const { runPredict, cached } = useStore();
  const [state, setState] = useState<{
    data: Prediction | null;
    srcKey: string | null;
    loading: boolean;
    error: string | null;
  }>({ data: null, srcKey: null, loading: false, error: null });
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    if (!src || !model || !enabled) {
      setState({ data: null, srcKey: null, loading: false, error: null });
      return;
    }
    const hit = cached(src, model, tau);
    if (hit) {
      setState({ data: hit, srcKey: src.key, loading: false, error: null });
      return;
    }
    const ctrl = new AbortController();
    // Giữ kết quả cũ (cùng ảnh, cùng mô hình) trong lúc chờ τ mới để giao diện không nháy.
    setState((s) => ({ ...s, loading: true, error: null }));
    runPredict(src, model, tau, ctrl.signal)
      .then((data) => !ctrl.signal.aborted && setState({ data, srcKey: src.key, loading: false, error: null }))
      .catch((e) => {
        if (ctrl.signal.aborted) return;
        setState({ data: null, srcKey: null, loading: false, error: e instanceof Error ? e.message : String(e) });
      });
    return () => ctrl.abort();
  }, [src, model, tau, enabled, retry, runPredict, cached]);

  // Chỉ trả kết quả thuộc đúng ảnh và mô hình hiện tại, tránh phủ mask lệch ảnh.
  const valid = state.data && src && state.srcKey === src.key && state.data.model === model ? state.data : null;
  return { data: valid, loading: state.loading, error: state.error, retry: () => setRetry((n) => n + 1) };
}

/** Giá trị chỉ "chốt" sau khi ngừng thay đổi `ms` mili-giây (dùng cho thanh trượt τ). */
export function useDebounced<T>(value: T, ms = 280) {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}
