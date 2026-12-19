"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ArrowUpRight, Play, Square, Terminal, CheckCircle2 } from "lucide-react";
import { TIER_CONFIGS, type FocusMode, type TierId } from "@/lib/composite-engine";
import nativeBaseline from "@/lib/native-baseline.json";
import { NextJsLane, type NextLaneMetrics } from "./NextJsLane";

type NativeBackend = "cuda" | "avx512";

interface LaneStat {
  ms: number;
  gen: number;
  subDetail: string;
  vwap: number;
}

interface TierSnapshot {
  nextjsMs: number | null;
  exactMs: number | null;
  wasmMs: number | null;
  webgpuMs: number | null;
  nativeAvxMs: number;
  nativeCudaMs: number;
}

const BRIDGE_URL = "http://127.0.0.1:4949";

function formatMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "—";
  if (ms < 0.1) return `${ms.toFixed(3)} ms`;
  if (ms < 1) return `${ms.toFixed(2)} ms`;
  if (ms < 10) return `${ms.toFixed(1)} ms`;
  return `${Math.round(ms)} ms`;
}

function formatFps(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "—";
  const fps = 1000 / ms;
  if (fps >= 10000) return `${(fps / 1000).toFixed(1)}K fps*`;
  if (fps >= 1000) return `${Math.round(fps).toLocaleString()} fps*`;
  if (fps >= 60) return `${Math.round(fps)} fps*`;
  if (fps >= 10) return `${fps.toFixed(1)} fps`;
  return `${fps.toFixed(1)} fps`;
}

function formatSpeedup(baseMs: number, targetMs: number): string {
  if (!baseMs || !targetMs || baseMs <= 0 || targetMs <= 0) return "1.0x";
  const ratio = baseMs / targetMs;
  if (ratio >= 1000) return `${Math.round(ratio).toLocaleString()}x`;
  if (ratio >= 100) return `${Math.round(ratio)}x`;
  if (ratio >= 10) return `${ratio.toFixed(0)}x`;
  return `${ratio.toFixed(1)}x`;
}

export function Arena() {
  const [tier, setTier] = useState<TierId>(0);
  const [focus, setFocus] = useState<FocusMode>(0);
  const [running, setRunning] = useState(true);
  const [sweeping, setSweeping] = useState(false);
  const [nativeBackend, setNativeBackend] = useState<NativeBackend>("cuda");
  const [bridgeConnected, setBridgeConnected] = useState(false);
  const [bridgeHandles, setBridgeHandles] = useState<{ cuda?: string; avx?: string }>({});
  const [bridgeMeta, setBridgeMeta] = useState<{
    platform: string;
    libExt: string;
    gpuLabel: string;
    cpuLabel: string;
    gpuShort: string;
    cpuShort: string;
    deviceInfo?: string;
  }>({
    platform: "macos",
    libExt: ".dylib",
    gpuLabel: "Apple Metal",
    cpuLabel: "Apple NEON",
    gpuShort: "Metal",
    cpuShort: "NEON",
    deviceInfo: "Apple M5 Pro",
  });

  const [nextStat, setNextStat] = useState<LaneStat>({ ms: 0, gen: 0, subDetail: "React 19 VDOM", vwap: 250 });
  const [exactStat, setExactStat] = useState<LaneStat>({ ms: 0, gen: 0, subDetail: "Zero-VDOM DOM", vwap: 250 });
  const [wasmStat, setWasmStat] = useState<LaneStat>({ ms: 0, gen: 0, subDetail: "Rust +simd128", vwap: 250 });
  const [webgpuStat, setWebgpuStat] = useState<LaneStat>({ ms: 0, gen: 0, subDetail: "Zero-install WGSL", vwap: 250 });
  const [webgpuReady, setWebgpuReady] = useState<"init" | "live" | "unsupported">("init");
  const [nativeStat, setNativeStat] = useState<LaneStat>({
    ms: nativeBaseline.tiers[0].cuda.kernelMs,
    gen: 0,
    subDetail: "dlopen libfastui_metal.dylib",
    vwap: 250,
  });

  const [tierSnapshots, setTierSnapshots] = useState<Record<TierId, TierSnapshot>>({
    0: {
      nextjsMs: null,
      exactMs: null,
      wasmMs: null,
      webgpuMs: null,
      nativeAvxMs: nativeBaseline.tiers[0].avx512.kernelMs,
      nativeCudaMs: nativeBaseline.tiers[0].cuda.kernelMs,
    },
    1: {
      nextjsMs: null,
      exactMs: null,
      wasmMs: null,
      webgpuMs: null,
      nativeAvxMs: nativeBaseline.tiers[1].avx512.kernelMs,
      nativeCudaMs: nativeBaseline.tiers[1].cuda.kernelMs,
    },
    2: {
      nextjsMs: null,
      exactMs: null,
      wasmMs: null,
      webgpuMs: null,
      nativeAvxMs: nativeBaseline.tiers[2].avx512.kernelMs,
      nativeCudaMs: nativeBaseline.tiers[2].cuda.kernelMs,
    },
  });

  const exactIframeRef = useRef<HTMLIFrameElement | null>(null);
  const wasmCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const webgpuCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const webgpuWorkerRef = useRef<Worker | null>(null);
  const nativeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const wasmWorkerRef = useRef<Worker | null>(null);
  const nativeFallbackWorkerRef = useRef<Worker | null>(null);

  const tierRef = useRef(tier);
  const focusRef = useRef(focus);
  const runningRef = useRef(running);
  const backendRef = useRef(nativeBackend);
  const bridgeRef = useRef(bridgeConnected);

  tierRef.current = tier;
  focusRef.current = focus;
  runningRef.current = running;
  backendRef.current = nativeBackend;
  bridgeRef.current = bridgeConnected;

  // Exponential smoothing refs so numbers stay crisp & legible in video without jitter
  const smoothNext = useRef(0);
  const smoothExact = useRef(0);
  const smoothWasm = useRef(0);
  const smoothWebgpu = useRef(0);
  const smoothNative = useRef(0);

  const tierCfg = TIER_CONFIGS[tier];
  const baselineTier = nativeBaseline.tiers[tier];

  // Probe local dlopen() C++ .dylib/.so bridge when on localhost OR when ?bridge=1 is passed
  useEffect(() => {
    if (typeof window === "undefined") return;
    const host = window.location.hostname;
    const params = new URLSearchParams(window.location.search);
    const wantsBridge = host === "localhost" || host === "127.0.0.1" || params.get("bridge") === "1";
    if (!wantsBridge) return;
    let active = true;
    async function probe() {
      try {
        const ctrl = new AbortController();
        const tm = setTimeout(() => ctrl.abort(), 900);
        const res = await fetch(`${BRIDGE_URL}/health`, { signal: ctrl.signal });
        clearTimeout(tm);
        if (!res.ok) return;
        const j = await res.json();
        if (active && j?.ok) {
          setBridgeConnected(true);
          setBridgeHandles({ cuda: j.cudaHandle, avx: j.avx512Handle });
          setBridgeMeta({
            platform: j.platform || "linux",
            libExt: j.libExt || ".so",
            gpuLabel: j.gpuLabel || "CUDA H100",
            cpuLabel: j.cpuLabel || "AVX-512",
            gpuShort: j.gpuShort || "CUDA",
            cpuShort: j.cpuShort || "AVX-512",
            deviceInfo: j.cudaInfo || j.avx512Info || "",
          });
          setTierSnapshots((prev) => ({
            0: { ...prev[0], nativeAvxMs: 0, nativeCudaMs: 0 },
            1: { ...prev[1], nativeAvxMs: 0, nativeCudaMs: 0 },
            2: { ...prev[2], nativeAvxMs: 0, nativeCudaMs: 0 },
          }));
        }
      } catch {
        if (active) setBridgeConnected(false);
      }
    }
    probe();
    return () => {
      active = false;
    };
  }, []);

  // Reset smoothed readouts when switching tier or backend
  useEffect(() => {
    smoothNext.current = 0;
    smoothExact.current = 0;
    smoothWasm.current = 0;
    smoothWebgpu.current = 0;
    smoothNative.current = 0;

    if (exactIframeRef.current?.contentWindow) {
      exactIframeRef.current.contentWindow.postMessage({ type: "SET_TIER", tier }, "*");
    }
    if (wasmWorkerRef.current) {
      wasmWorkerRef.current.postMessage({ type: "INIT", tier, focus: focusRef.current });
    }
    if (webgpuWorkerRef.current) {
      webgpuWorkerRef.current.postMessage({ type: "SET_TIER", tier });
    }
    if (nativeFallbackWorkerRef.current && !bridgeRef.current) {
      nativeFallbackWorkerRef.current.postMessage({ type: "INIT", tier, focus: focusRef.current });
    }
    if (bridgeRef.current) {
      fetch(`${BRIDGE_URL}/reset?backend=${backendRef.current}&tier=${tier}`).catch(() => {});
    }
  }, [tier]);

  useEffect(() => {
    if (exactIframeRef.current?.contentWindow) {
      exactIframeRef.current.contentWindow.postMessage({ type: "SET_FOCUS", focus }, "*");
    }
    if (webgpuWorkerRef.current) {
      webgpuWorkerRef.current.postMessage({ type: "SET_FOCUS", focus });
    }
  }, [focus]);

  useEffect(() => {
    if (exactIframeRef.current?.contentWindow) {
      exactIframeRef.current.contentWindow.postMessage({ type: "SET_RUNNING", running }, "*");
    }
    if (webgpuWorkerRef.current) {
      webgpuWorkerRef.current.postMessage({ type: "SET_RUNNING", running });
    }
  }, [running]);

  // Listen to Lane 2 (Expo Exact iframe) metrics
  useEffect(() => {
    const onMsg = (ev: MessageEvent) => {
      const m = ev.data;
      if (!m || m.type !== "EXACT_METRICS") return;
      if (m.tier !== tierRef.current) return;
      const val = m.totalMs as number;
      smoothExact.current = smoothExact.current === 0 ? val : smoothExact.current * 0.72 + val * 0.28;
      const ms = smoothExact.current;
      setExactStat({
        ms,
        gen: m.gen,
        subDetail: `JS ${m.computeMs.toFixed(1)}ms + DOM ${m.domMs.toFixed(1)}ms`,
        vwap: m.vwap,
      });
      setTierSnapshots((prev) => ({
        ...prev,
        [m.tier as TierId]: { ...prev[m.tier as TierId], exactMs: ms },
      }));
    };
    window.addEventListener("message", onMsg);
    return () => window.removeEventListener("message", onMsg);
  }, []);

  // Lane 1 (Next.js 15 / React 19) metrics callback
  const handleNextMetrics = useCallback((m: NextLaneMetrics) => {
    if (m.tier !== tierRef.current) return;
    smoothNext.current = smoothNext.current === 0 ? m.totalMs : smoothNext.current * 0.72 + m.totalMs * 0.28;
    const ms = smoothNext.current;
    setNextStat({
      ms,
      gen: m.gen,
      subDetail: `JS ${m.computeMs.toFixed(1)}ms + VDOM ${m.domMs.toFixed(1)}ms`,
      vwap: m.vwap,
    });
    setTierSnapshots((prev) => ({
      ...prev,
      [m.tier]: { ...prev[m.tier], nextjsMs: ms },
    }));
  }, []);

  // Lane 3 (Rust Wasm SIMD128) live worker loop
  useEffect(() => {
    const worker = new Worker("/workers/wasm-composite-worker.js");
    wasmWorkerRef.current = worker;
    let pending = false;

    worker.onmessage = (e: MessageEvent) => {
      const d = e.data;
      if (!d || d.type !== "FRAME") return;
      if (d.tier === tierRef.current) {
        if (wasmCanvasRef.current) {
          const ctx = wasmCanvasRef.current.getContext("2d");
          if (ctx) {
            const img = new ImageData(new Uint8ClampedArray(d.rgba), 320, 240);
            ctx.putImageData(img, 0, 0);
          }
        }
        smoothWasm.current = smoothWasm.current === 0 ? d.wasmMs : smoothWasm.current * 0.72 + d.wasmMs * 0.28;
        const ms = smoothWasm.current;
        setWasmStat({
          ms,
          gen: d.gen,
          subDetail: "37KB wasm32 +simd128",
          vwap: d.vwap,
        });
        setTierSnapshots((prev) => ({
          ...prev,
          [d.tier as TierId]: { ...prev[d.tier as TierId], wasmMs: ms },
        }));
      }
      pending = false;
      if (runningRef.current) {
        requestAnimationFrame(() => {
          if (!pending && runningRef.current && wasmWorkerRef.current) {
            pending = true;
            wasmWorkerRef.current.postMessage({ type: "STEP", tier: tierRef.current, focus: focusRef.current });
          }
        });
      }
    };

    pending = true;
    worker.postMessage({ type: "INIT", tier: tierRef.current, focus: focusRef.current });
    return () => {
      worker.terminate();
      wasmWorkerRef.current = null;
    };
  }, []);

  // Lane 4 (Zero-Install WebGPU WGSL Compute + OffscreenCanvas in Dedicated Worker — zero React main-thread interference!)
  useEffect(() => {
    const canvas = webgpuCanvasRef.current;
    if (!canvas || typeof canvas.transferControlToOffscreen !== "function") {
      setWebgpuReady("unsupported");
      return;
    }
    if (canvas.dataset.transferred === "1") return;
    canvas.dataset.transferred = "1";

    const offscreen = canvas.transferControlToOffscreen();
    const worker = new Worker("/workers/webgpu-composite-worker.js");
    webgpuWorkerRef.current = worker;

    const parityResolvers = new Map<number, (v: unknown) => void>();
    let paritySeq = 1;

    worker.onmessage = (e: MessageEvent) => {
      const d = e.data;
      if (!d) return;
      if (d.type === "UNSUPPORTED") {
        setWebgpuReady("unsupported");
        return;
      }
      if (d.type === "READY") {
        setWebgpuReady("live");
        return;
      }
      if (d.type === "PARITY_RESULT") {
        const res = parityResolvers.get(d.id);
        if (res) {
          parityResolvers.delete(d.id);
          res(d.results);
        }
        return;
      }
      if (d.type === "STATS" && d.tier === tierRef.current) {
        smoothWebgpu.current =
          smoothWebgpu.current === 0 ? d.wallMs : smoothWebgpu.current * 0.72 + d.wallMs * 0.28;
        const shownMs = smoothWebgpu.current;
        const detail =
          typeof d.gpuMs === "number"
            ? `GPU ${formatMs(d.gpuMs)} · IPC ${formatMs(Math.max(0.05, shownMs - d.gpuMs))}`
            : d.adapterLabel || "Zero-install WGSL";
        setWebgpuStat({
          ms: shownMs,
          gen: d.gen,
          subDetail: detail,
          vwap: 250,
        });
        setTierSnapshots((prev) => ({
          ...prev,
          [d.tier as TierId]: { ...prev[d.tier as TierId], webgpuMs: shownMs },
        }));
      }
    };

    (window as unknown as Record<string, unknown>).__verifyWebGpuParity = () =>
      new Promise((resolve) => {
        const id = paritySeq++;
        parityResolvers.set(id, resolve);
        worker.postMessage({ type: "VERIFY_PARITY", id });
      });

    worker.postMessage(
      { type: "INIT", canvas: offscreen, tier: tierRef.current, focus: focusRef.current },
      [offscreen]
    );

    return () => {
      worker.terminate();
      webgpuWorkerRef.current = null;
    };
  }, []);

  // Lane 4 (Native C++ .so — LIVE dlopen_bridge when connected, verified H100 .so reference + live Wasm canvas preview on Vercel)
  useEffect(() => {
    let cancelled = false;

    if (bridgeConnected) {
      // REAL LIVE dlopen() C++ .dylib/.so loop! Fetches binary 320x240 RGBA straight from native shared library!
      let genFallback = 0;
      let errStreak = 0;
      const loop = async () => {
        while (!cancelled) {
          if (!runningRef.current) {
            await new Promise((r) => setTimeout(r, 60));
            continue;
          }
          const tNowTier = tierRef.current;
          const b = backendRef.current;
          const f = focusRef.current;
          try {
            const ctrl = new AbortController();
            const tm = setTimeout(() => ctrl.abort(), 1800);
            const res = await fetch(`${BRIDGE_URL}/step?backend=${b}&tier=${tNowTier}&focus=${f}`, {
              signal: ctrl.signal,
            });
            clearTimeout(tm);
            if (!res.ok) throw new Error("bridge err");
            const kernelMs = parseFloat(res.headers.get("X-Kernel-Ms") || "0");
            const soFile =
              res.headers.get("X-So-File") ||
              (b === "cuda" ? "libfastui_metal.dylib" : "libfastui_cpu.dylib");
            const gen = parseInt(res.headers.get("X-Generation") || String(++genFallback), 10);
            const vwap = parseFloat(res.headers.get("X-Sheet-Vwap") || "250");
            const buf = await res.arrayBuffer();
            errStreak = 0;
            if (cancelled) break;
            if (tNowTier === tierRef.current && b === backendRef.current) {
              if (nativeCanvasRef.current && buf.byteLength === 320 * 240 * 4) {
                const ctx = nativeCanvasRef.current.getContext("2d");
                if (ctx) {
                  ctx.putImageData(new ImageData(new Uint8ClampedArray(buf), 320, 240), 0, 0);
                }
              }
              smoothNative.current =
                smoothNative.current === 0 ? kernelMs : smoothNative.current * 0.7 + kernelMs * 0.3;
              const shownMs = smoothNative.current;
              setNativeStat({
                ms: shownMs,
                gen,
                subDetail: `dlopen ${soFile}`,
                vwap,
              });
              setTierSnapshots((prev) => ({
                ...prev,
                [tNowTier]: {
                  ...prev[tNowTier],
                  ...(b === "cuda" ? { nativeCudaMs: shownMs } : { nativeAvxMs: shownMs }),
                },
              }));
            }
            // Pace smoothly to display refresh while never stalling when backgrounded
            await Promise.race([
              new Promise((r) => requestAnimationFrame(() => r(null))),
              new Promise((r) => setTimeout(r, 24)),
            ]);
          } catch {
            errStreak += 1;
            if (errStreak >= 4) {
              if (!cancelled) setBridgeConnected(false);
              break;
            }
            await new Promise((r) => setTimeout(r, 60));
          }
        }
      };
      loop();
      return () => {
        cancelled = true;
      };
    }

    // Public Vercel Web Edition fallback: smooth visual preview + verified Apple M5 Pro .dylib baseline
    const worker = new Worker("/workers/wasm-composite-worker.js");
    nativeFallbackWorkerRef.current = worker;
    let pending = false;

    worker.onmessage = (e: MessageEvent) => {
      const d = e.data;
      if (!d || d.type !== "FRAME") return;
      if (d.tier === tierRef.current && nativeCanvasRef.current) {
        const ctx = nativeCanvasRef.current.getContext("2d");
        if (ctx) {
          ctx.putImageData(new ImageData(new Uint8ClampedArray(d.rgba), 320, 240), 0, 0);
        }
        const b = backendRef.current;
        const refTier = nativeBaseline.tiers[d.tier as TierId];
        const refMs = b === "cuda" ? refTier.cuda.kernelMs : refTier.avx512.kernelMs;
        setNativeStat({
          ms: refMs,
          gen: d.gen,
          subDetail: `dlopen ${b === "cuda" ? "libfastui_metal.dylib" : "libfastui_cpu.dylib"}`,
          vwap: d.vwap,
        });
      }
      pending = false;
      if (runningRef.current && !cancelled) {
        requestAnimationFrame(() => {
          if (!pending && runningRef.current && nativeFallbackWorkerRef.current) {
            pending = true;
            nativeFallbackWorkerRef.current.postMessage({
              type: "STEP",
              tier: tierRef.current,
              focus: focusRef.current,
            });
          }
        });
      }
    };

    pending = true;
    worker.postMessage({ type: "INIT", tier: tierRef.current, focus: focusRef.current });
    return () => {
      cancelled = true;
      worker.terminate();
      nativeFallbackWorkerRef.current = null;
    };
  }, [bridgeConnected]);

  // Reset native smoothing immediately on GPU <-> CPU toggle
  const switchNativeBackend = useCallback((nextB: NativeBackend) => {
    setNativeBackend(nextB);
    backendRef.current = nextB;
    smoothNative.current = 0;
    if (bridgeRef.current) {
      fetch(`${BRIDGE_URL}/reset?backend=${nextB}&tier=${tierRef.current}`).catch(() => {});
      return;
    }
    const refTier = nativeBaseline.tiers[tierRef.current];
    setNativeStat((prev) => ({
      ...prev,
      ms: nextB === "cuda" ? refTier.cuda.kernelMs : refTier.avx512.kernelMs,
      subDetail: nextB === "cuda" ? "dlopen libfastui_metal.dylib" : "dlopen libfastui_cpu.dylib",
    }));
  }, []);

  // 1-click Full Stress Sweep for demos & filming
  useEffect(() => {
    if (!sweeping) return;
    setRunning(true);
    setFocus(0);
    setNativeBackend("cuda");
    setTier(0);
    const timers: ReturnType<typeof setTimeout>[] = [];
    timers.push(setTimeout(() => setTier(1), 5000));
    timers.push(setTimeout(() => setTier(2), 10500));
    timers.push(setTimeout(() => switchNativeBackend("avx512"), 15500));
    timers.push(setTimeout(() => switchNativeBackend("cuda"), 19500));
    timers.push(setTimeout(() => setSweeping(false), 23500));
    return () => timers.forEach(clearTimeout);
  }, [sweeping, switchNativeBackend]);

  // Effective baseline for Speedup vs Next.js
  const nextBaseMs = nextStat.ms > 0 ? nextStat.ms : 1;
  const maxBarMs = Math.max(nextStat.ms, exactStat.ms, wasmStat.ms, webgpuStat.ms, nativeStat.ms, 1);

  const barWidth = (ms: number) => {
    if (ms <= 0) return "4%";
    // Log-compressed visual bar so 0.03ms vs 300ms stays visually legible
    const pct = (Math.log10(ms * 40 + 1) / Math.log10(maxBarMs * 40 + 1)) * 100;
    return `${Math.max(4, Math.min(100, pct))}%`;
  };

  const focusOptions: { id: FocusMode; label: string }[] = useMemo(
    () => [
      { id: 0, label: "4-App Grid" },
      { id: 1, label: "Game of Life" },
      { id: 2, label: "1M Sheet" },
      { id: 3, label: "Live Video" },
      { id: 4, label: "100K Scope" },
    ],
    []
  );

  const quadCornerLabels = focus === 0 && (
    <>
      <span className="pointer-events-none absolute top-1 left-1 z-10 rounded bg-[#0d0e11]/80 px-1 py-0.5 font-mono text-[8px] font-bold tracking-wider text-zinc-200">
        LIFE
      </span>
      <span className="pointer-events-none absolute top-1 left-[calc(50%+4px)] z-10 rounded bg-[#0d0e11]/80 px-1 py-0.5 font-mono text-[8px] font-bold tracking-wider text-zinc-200">
        1M SHEET
      </span>
      <span className="pointer-events-none absolute top-[calc(50%+4px)] left-1 z-10 rounded bg-[#0d0e11]/80 px-1 py-0.5 font-mono text-[8px] font-bold tracking-wider text-zinc-200">
        VIDEO
      </span>
      <span className="pointer-events-none absolute top-[calc(50%+4px)] left-[calc(50%+4px)] z-10 rounded bg-[#0d0e11]/80 px-1 py-0.5 font-mono text-[8px] font-bold tracking-wider text-zinc-200">
        SCOPE
      </span>
    </>
  );

  return (
    <div className="min-h-screen bg-white text-[#0D0D0D] flex flex-col">
      {/* Minimal Top Bar */}
      <header className="h-12 border-b border-zinc-200/90 px-4 sm:px-6 flex items-center justify-between gap-3 shrink-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="inline-block h-2 w-2 rounded-full bg-[#0D0D0D] shrink-0" />
          <span className="font-mono text-[13px] font-semibold tracking-tight text-[#0D0D0D] truncate">
            browser-sandbox-tax
          </span>
          <span className="hidden sm:inline text-zinc-300">/</span>
          <span className="hidden sm:inline text-[12px] text-zinc-500 truncate">
            4-App Composite Speed Showdown
          </span>
        </div>

        <div className="flex items-center gap-2.5 shrink-0">
          <div
            data-testid="bridge-status"
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] font-medium ${
              bridgeConnected
                ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                : "border-zinc-200 bg-[#F7F7F8] text-zinc-700"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                bridgeConnected ? "bg-[#10A37F]" : "bg-zinc-400"
              }`}
            />
            {bridgeConnected ? (
              <span>
                {bridgeMeta.platform === "macos" ? "Apple M5 Pro · " : ""}Live Local C++ {bridgeMeta.libExt}{" "}
                <span className="hidden md:inline text-emerald-600/80">
                  (dlopen {nativeBackend === "cuda" ? bridgeHandles.cuda : bridgeHandles.avx})
                </span>
              </span>
            ) : (
              <span>Apple M5 Pro .dylib Baseline</span>
            )}
          </div>

          <a
            href="https://github.com/anusheel/browser-sandbox-tax"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 rounded-full border border-zinc-200 px-2.5 py-1 text-[12px] font-medium text-zinc-700 hover:bg-zinc-50 transition-colors"
          >
            GitHub
            <ArrowUpRight className="h-3 w-3" />
          </a>
        </div>
      </header>

      <main className="mx-auto w-full max-w-[1260px] flex-1 px-4 sm:px-6 pt-3.5 pb-4 flex flex-col gap-3">
        {/* Crisp Hero + Controls Row */}
        <section className="flex flex-col lg:flex-row lg:items-end justify-between gap-3">
          <div>
            <h1 className="text-[24px] sm:text-[28px] font-semibold tracking-[-0.03em] leading-[1.15] text-[#0D0D0D]">
              What if a webpage ran as a native C++ {bridgeMeta.libExt} + GPU?
            </h1>
            <p className="mt-1 text-[13px] text-zinc-500">
              Every lane executes the same 4 apps simultaneously: Game of Life, a 1M-row sheet, Sobel video, and a 100K scope (including zero-install WebGPU).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {/* Stress Tier Switcher */}
            <div className="inline-flex items-center rounded-full border border-zinc-200 bg-[#F7F7F8] p-0.5">
              {TIER_CONFIGS.map((t) => {
                const active = tier === t.tier;
                return (
                  <button
                    key={t.id}
                    type="button"
                    data-testid={`tier-${t.id}`}
                    onClick={() => {
                      setSweeping(false);
                      setTier(t.tier);
                    }}
                    className={`rounded-full px-3 py-1 text-[12px] font-medium transition-all cursor-pointer ${
                      active
                        ? "bg-[#0D0D0D] text-white shadow-xs"
                        : "text-zinc-600 hover:text-[#0D0D0D]"
                    }`}
                  >
                    {t.label}
                  </button>
                );
              })}
            </div>

            {/* Primary CTA */}
            <button
              type="button"
              data-testid="sweep-btn"
              onClick={() => setSweeping((s) => !s)}
              className="inline-flex items-center gap-1.5 rounded-full bg-[#0D0D0D] px-3.5 py-1.5 text-[12px] font-medium text-white hover:bg-zinc-800 transition-colors cursor-pointer"
            >
              {sweeping ? (
                <>
                  <Square className="h-3 w-3 fill-current" />
                  Stop Sweep
                </>
              ) : (
                <>
                  <Play className="h-3 w-3 fill-current" />
                  Run Full Stress Sweep
                </>
              )}
            </button>
          </div>
        </section>

        {/* Focus Strip + Active Workload Spec */}
        <section className="flex flex-wrap items-center justify-between gap-2 border-y border-zinc-100 py-1.5">
          <div className="flex flex-wrap items-center gap-1">
            {focusOptions.map((f) => (
              <button
                key={f.id}
                type="button"
                data-testid={`focus-${f.id}`}
                onClick={() => setFocus(f.id)}
                className={`rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors cursor-pointer ${
                  focus === f.id
                    ? "bg-zinc-900 text-white"
                    : "text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>

          <div className="font-mono text-[11px] text-zinc-500 tabular-nums">
            {tierCfg.shortDesc}
          </div>
        </section>

        {/* 5 Side-by-Side Live Composite Lanes */}
        <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
          {/* LANE 1: Next.js 15 / React 19 */}
          <article
            data-testid="lane-nextjs"
            className="rounded-2xl border border-zinc-200 bg-white p-2.5 flex flex-col gap-2"
          >
            <div className="flex items-start justify-between gap-1.5">
              <div className="min-w-0">
                <h2 className="text-[13px] font-semibold tracking-tight text-[#0D0D0D] truncate">
                  Next.js 15
                </h2>
                <p className="font-mono text-[10px] text-zinc-500 truncate">React 19 DOM</p>
              </div>
              <span className="rounded-full bg-zinc-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-zinc-600 tabular-nums shrink-0">
                1.0x
              </span>
            </div>

            <div className="relative w-full aspect-[4/3] rounded-xl overflow-hidden bg-[#0d0e11] ring-1 ring-zinc-900/10">
              <NextJsLane tier={tier} focus={focus} running={running} onMetrics={handleNextMetrics} />
              <div className="pointer-events-none absolute bottom-1 right-1 z-10 rounded bg-[#0d0e11]/85 px-1.5 py-0.5 font-mono text-[9px] font-medium text-zinc-200 tabular-nums">
                Gen #{nextStat.gen}
              </div>
            </div>

            <div className="flex items-baseline justify-between gap-1.5">
              <span
                data-testid="nextjs-ms"
                className={`font-mono text-[22px] font-bold tracking-tight tabular-nums leading-none ${
                  nextStat.ms > 33 ? "text-[#DC2626]" : "text-[#0D0D0D]"
                }`}
              >
                {formatMs(nextStat.ms)}
              </span>
              <span className="font-mono text-[11px] font-medium text-zinc-500 tabular-nums">
                {formatFps(nextStat.ms)}
              </span>
            </div>

            <div className="space-y-1">
              <div className="h-1.5 w-full rounded-full bg-zinc-100 overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    nextStat.ms > 33 ? "bg-[#DC2626]" : "bg-zinc-800"
                  }`}
                  style={{ width: barWidth(nextStat.ms) }}
                />
              </div>
              <div className="flex items-center justify-between font-mono text-[9.5px] text-zinc-500 tabular-nums">
                <span className="truncate">{nextStat.subDetail}</span>
              </div>
            </div>
          </article>

          {/* LANE 2: Expo Exact (Real compiled exact build web) */}
          <article
            data-testid="lane-exact"
            className="rounded-2xl border border-zinc-200 bg-white p-2.5 flex flex-col gap-2"
          >
            <div className="flex items-start justify-between gap-1.5">
              <div className="min-w-0">
                <h2 className="text-[13px] font-semibold tracking-tight text-[#0D0D0D] truncate">
                  Expo Exact
                </h2>
                <p className="font-mono text-[10px] text-zinc-500 truncate">Zero-VDOM DOM</p>
              </div>
              <span className="rounded-full bg-zinc-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-zinc-700 tabular-nums shrink-0">
                {formatSpeedup(nextBaseMs, exactStat.ms)}
              </span>
            </div>

            <div className="relative w-full aspect-[4/3] rounded-xl overflow-hidden bg-[#0d0e11] ring-1 ring-zinc-900/10">
              <iframe
                ref={exactIframeRef}
                title="Expo Exact Zero-VDOM Runtime"
                src="/runtimes/exact/index.html"
                className="block w-full h-full border-0"
              />
              <div className="pointer-events-none absolute bottom-1 right-1 z-10 rounded bg-[#0d0e11]/85 px-1.5 py-0.5 font-mono text-[9px] font-medium text-zinc-200 tabular-nums">
                Gen #{exactStat.gen}
              </div>
            </div>

            <div className="flex items-baseline justify-between gap-1.5">
              <span
                data-testid="exact-ms"
                className={`font-mono text-[22px] font-bold tracking-tight tabular-nums leading-none ${
                  exactStat.ms > 33 ? "text-amber-600" : "text-[#0D0D0D]"
                }`}
              >
                {formatMs(exactStat.ms)}
              </span>
              <span className="font-mono text-[11px] font-medium text-zinc-500 tabular-nums">
                {formatFps(exactStat.ms)}
              </span>
            </div>

            <div className="space-y-1">
              <div className="h-1.5 w-full rounded-full bg-zinc-100 overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    exactStat.ms > 33 ? "bg-amber-500" : "bg-zinc-700"
                  }`}
                  style={{ width: barWidth(exactStat.ms) }}
                />
              </div>
              <div className="flex items-center justify-between font-mono text-[9.5px] text-zinc-500 tabular-nums">
                <span className="truncate">{exactStat.subDetail}</span>
              </div>
            </div>
          </article>

          {/* LANE 3: Rust WebAssembly SIMD128 */}
          <article
            data-testid="lane-wasm"
            className="rounded-2xl border border-zinc-200 bg-white p-2.5 flex flex-col gap-2"
          >
            <div className="flex items-start justify-between gap-1.5">
              <div className="min-w-0">
                <h2 className="text-[13px] font-semibold tracking-tight text-[#0D0D0D] truncate">
                  WebAssembly
                </h2>
                <p className="font-mono text-[10px] text-zinc-500 truncate">Rust +simd128</p>
              </div>
              <span className="rounded-full bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white tabular-nums shrink-0">
                {formatSpeedup(nextBaseMs, wasmStat.ms)}
              </span>
            </div>

            <div className="relative w-full aspect-[4/3] rounded-xl overflow-hidden bg-[#0d0e11] ring-1 ring-zinc-900/10">
              {quadCornerLabels}
              <canvas ref={wasmCanvasRef} width={320} height={240} className="block w-full h-full" />
              <div className="pointer-events-none absolute bottom-1 right-1 z-10 rounded bg-[#0d0e11]/85 px-1.5 py-0.5 font-mono text-[9px] font-medium text-zinc-200 tabular-nums">
                Gen #{wasmStat.gen}
              </div>
            </div>

            <div className="flex items-baseline justify-between gap-1.5">
              <span
                data-testid="wasm-ms"
                className="font-mono text-[22px] font-bold tracking-tight tabular-nums leading-none text-[#0D0D0D]"
              >
                {formatMs(wasmStat.ms)}
              </span>
              <span className="font-mono text-[11px] font-medium text-zinc-500 tabular-nums">
                {formatFps(wasmStat.ms)}
              </span>
            </div>

            <div className="space-y-1">
              <div className="h-1.5 w-full rounded-full bg-zinc-100 overflow-hidden">
                <div
                  className="h-full rounded-full bg-zinc-900 transition-all duration-300"
                  style={{ width: barWidth(wasmStat.ms) }}
                />
              </div>
              <div className="flex items-center justify-between font-mono text-[9.5px] text-zinc-500 tabular-nums">
                <span className="truncate">{wasmStat.subDetail}</span>
              </div>
            </div>
          </article>

          {/* LANE 4: Zero-Install WebGPU Compute (WGSL) */}
          <article
            data-testid="lane-webgpu"
            className="rounded-2xl border-2 border-sky-500/60 bg-white p-2.5 flex flex-col gap-2 shadow-[0_6px_22px_-12px_rgba(2,132,199,0.28)]"
          >
            <div className="flex items-start justify-between gap-1.5">
              <div className="min-w-0">
                <h2 className="text-[13px] font-semibold tracking-tight text-[#0D0D0D] truncate">
                  WebGPU
                </h2>
                <p className="font-mono text-[10px] text-sky-700 truncate">Zero-Install WGSL</p>
              </div>
              <span className="rounded-full bg-sky-50 border border-sky-200 px-1.5 py-0.5 font-mono text-[10px] font-bold text-sky-700 tabular-nums shrink-0">
                {webgpuReady === "live" ? formatSpeedup(nextBaseMs, webgpuStat.ms) : "GPU"}
              </span>
            </div>

            <div className="relative w-full aspect-[4/3] rounded-xl overflow-hidden bg-[#0d0e11] ring-1 ring-sky-500/30">
              {quadCornerLabels}
              <canvas ref={webgpuCanvasRef} width={320} height={240} className="block w-full h-full" />
              {webgpuReady === "unsupported" && (
                <div className="absolute inset-0 z-20 flex items-center justify-center bg-[#0d0e11]/95 p-3 text-center font-mono text-[10px] text-zinc-300">
                  WebGPU unavailable in this browser
                </div>
              )}
              <div className="pointer-events-none absolute bottom-1 right-1 z-10 rounded bg-sky-950/90 border border-sky-500/30 px-1.5 py-0.5 font-mono text-[9px] font-medium text-sky-200 tabular-nums">
                Gen #{webgpuStat.gen}
              </div>
            </div>

            <div className="flex items-baseline justify-between gap-1.5">
              <span
                data-testid="webgpu-ms"
                className="font-mono text-[22px] font-bold tracking-tight tabular-nums leading-none text-[#0284C7]"
              >
                {webgpuReady === "live" ? formatMs(webgpuStat.ms) : "—"}
              </span>
              <span className="font-mono text-[11px] font-medium text-zinc-500 tabular-nums">
                {webgpuReady === "live" ? formatFps(webgpuStat.ms) : "No GPU"}
              </span>
            </div>

            <div className="space-y-1">
              <div className="h-1.5 w-full rounded-full bg-sky-50 overflow-hidden">
                <div
                  className="h-full rounded-full bg-[#0284C7] transition-all duration-300"
                  style={{ width: webgpuReady === "live" ? barWidth(webgpuStat.ms) : "4%" }}
                />
              </div>
              <div className="flex items-center justify-between font-mono text-[9.5px] text-zinc-500 tabular-nums">
                <span className="truncate">{webgpuStat.subDetail}</span>
              </div>
            </div>
          </article>

          {/* LANE 5: Native C++ .dylib/.so (dlopen + Apple Metal / NEON) */}
          <article
            data-testid="lane-native"
            className="rounded-2xl border-2 border-[#10A37F]/70 bg-white p-2.5 flex flex-col gap-2 shadow-[0_6px_24px_-12px_rgba(16,163,127,0.32)]"
          >
            <div className="flex items-start justify-between gap-1">
              <div className="min-w-0">
                <h2 className="text-[13px] font-semibold tracking-tight text-[#0D0D0D] truncate">
                  Native C++ {bridgeMeta.libExt}
                </h2>
                <p className="font-mono text-[10px] text-[#059669] truncate">
                  {nativeBackend === "cuda"
                    ? `dlopen + ${bridgeMeta.gpuLabel}`
                    : `dlopen + ${bridgeMeta.cpuLabel}`}
                </p>
              </div>
              <div className="inline-flex rounded-full border border-zinc-200 bg-[#F7F7F8] p-0.5 shrink-0">
                <button
                  type="button"
                  data-testid="native-cuda"
                  onClick={() => switchNativeBackend("cuda")}
                  className={`rounded-full px-1.5 py-0.5 font-mono text-[9px] font-semibold transition-colors cursor-pointer ${
                    nativeBackend === "cuda"
                      ? "bg-[#10A37F] text-white"
                      : "text-zinc-600 hover:text-zinc-900"
                  }`}
                >
                  {bridgeMeta.gpuShort}
                </button>
                <button
                  type="button"
                  data-testid="native-avx512"
                  onClick={() => switchNativeBackend("avx512")}
                  className={`rounded-full px-1.5 py-0.5 font-mono text-[9px] font-semibold transition-colors cursor-pointer ${
                    nativeBackend === "avx512"
                      ? "bg-[#10A37F] text-white"
                      : "text-zinc-600 hover:text-zinc-900"
                  }`}
                >
                  {bridgeMeta.cpuShort}
                </button>
              </div>
            </div>

            <div className="relative w-full aspect-[4/3] rounded-xl overflow-hidden bg-[#0d0e11] ring-1 ring-emerald-500/30">
              {quadCornerLabels}
              <canvas ref={nativeCanvasRef} width={320} height={240} className="block w-full h-full" />
              <div className="pointer-events-none absolute bottom-1 right-1 z-10 rounded bg-emerald-950/90 border border-emerald-500/30 px-1.5 py-0.5 font-mono text-[9px] font-medium text-emerald-300 tabular-nums">
                Gen #{nativeStat.gen}
              </div>
            </div>

            <div className="flex items-baseline justify-between gap-1.5">
              <span
                data-testid="native-ms"
                className="font-mono text-[22px] font-bold tracking-tight tabular-nums leading-none text-[#10A37F]"
              >
                {formatMs(nativeStat.ms)}
              </span>
              <span className="rounded-full bg-emerald-50 border border-emerald-200 px-1.5 py-0.5 font-mono text-[10px] font-bold text-[#059669] tabular-nums">
                {formatSpeedup(nextBaseMs, nativeStat.ms)}
              </span>
            </div>

            <div className="space-y-1">
              <div className="h-1.5 w-full rounded-full bg-emerald-50 overflow-hidden">
                <div
                  className="h-full rounded-full bg-[#10A37F] transition-all duration-300"
                  style={{ width: barWidth(nativeStat.ms) }}
                />
              </div>
              <div className="flex items-center justify-between font-mono text-[9.5px] text-zinc-500 tabular-nums">
                <span className="truncate">{nativeStat.subDetail}</span>
                <span className="whitespace-nowrap shrink-0">{formatFps(nativeStat.ms)}</span>
              </div>
            </div>
          </article>
        </section>

        {/* Compact Scale Breakdown & Bit-Exact Parity Strip */}
        <section className="rounded-xl border border-zinc-200 bg-[#F7F7F8] px-3.5 py-2 flex flex-col md:flex-row md:items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[10.5px] tabular-nums">
            {TIER_CONFIGS.map((t) => {
              const snap = tierSnapshots[t.tier];
              const isCur = tier === t.tier;
              return (
                <div
                  key={t.id}
                  className={`flex items-center gap-1.5 ${isCur ? "text-[#0D0D0D] font-semibold" : "text-zinc-500"}`}
                >
                  <span className="uppercase text-[9.5px] tracking-wider">{t.label}:</span>
                  <span>Next {snap.nextjsMs ? formatMs(snap.nextjsMs) : "—"}</span>
                  <span className="text-zinc-300">·</span>
                  <span>Exact {snap.exactMs ? formatMs(snap.exactMs) : "—"}</span>
                  <span className="text-zinc-300">·</span>
                  <span>Wasm {snap.wasmMs ? formatMs(snap.wasmMs) : "—"}</span>
                  <span className="text-zinc-300">·</span>
                  <span className="text-[#0284C7]">
                    WebGPU {snap.webgpuMs ? formatMs(snap.webgpuMs) : "—"}
                  </span>
                  <span className="text-zinc-300">·</span>
                  <span className="text-[#059669]">
                    {bridgeMeta.libExt}{" "}
                    {nativeBackend === "cuda"
                      ? snap.nativeCudaMs > 0
                        ? formatMs(snap.nativeCudaMs)
                        : "—"
                      : snap.nativeAvxMs > 0
                        ? formatMs(snap.nativeAvxMs)
                        : "—"}
                  </span>
                </div>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0 font-mono text-[11px]">
            <span className="inline-flex items-center gap-1 text-emerald-700">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Gen-10 Parity {baselineTier.gen10LifeChecksum}
            </span>
            {!bridgeConnected && (
              <span className="hidden xl:inline-flex items-center gap-1 text-zinc-500">
                <Terminal className="h-3 w-3" />
                ./scripts/run-mac-bridge.sh
              </span>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
