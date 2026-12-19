"use client";

import React, { useEffect, useRef, useState } from "react";
import type { FocusMode, TierId } from "@/lib/composite-engine";

export interface NextLaneMetrics {
  tier: TierId;
  gen: number;
  computeMs: number;
  domMs: number;
  totalMs: number;
  vwap: number;
  domNodes: number;
}

interface SheetRowView {
  row: number;
  price: number;
  delta: number;
  qty: number;
}

interface FrameState {
  gen: number;
  domCols: number;
  domRows: number;
  lifeCells: number[];
  sheetWindow: SheetRowView[];
  scopePointsAttr: string;
}

const CELL_COLORS = ["#0d0e11", "#0f4c3a", "#10a37f", "#34d399"] as const;

export function NextJsLane({
  tier,
  focus,
  running,
  onMetrics,
}: {
  tier: TierId;
  focus: FocusMode;
  running: boolean;
  onMetrics: (m: NextLaneMetrics) => void;
}) {
  const [frame, setFrame] = useState<FrameState | null>(null);
  const videoCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const gridRef = useRef<HTMLDivElement | null>(null);
  const workerRef = useRef<Worker | null>(null);
  const runningRef = useRef(running);
  const tierRef = useRef(tier);
  const pendingRef = useRef(false);
  const onMetricsRef = useRef(onMetrics);
  const renderStartRef = useRef(0);
  const lastComputeMsRef = useRef(0);
  const lastGenRef = useRef(0);
  const lastVwapRef = useRef(0);
  const lastDomNodesRef = useRef(0);
  const lastTierRef = useRef<TierId>(tier);
  const lastVidBytesRef = useRef<Uint8Array | null>(null);

  runningRef.current = running;
  tierRef.current = tier;
  onMetricsRef.current = onMetrics;

  // Measure genuine React 19 VDOM reconciliation + commit duration on every rendered frame!
  useEffect(() => {
    if (!frame) return;
    if (lastVidBytesRef.current && videoCanvasRef.current) {
      const ctx = videoCanvasRef.current.getContext("2d");
      if (ctx) {
        const img = ctx.createImageData(160, 120);
        img.data.set(lastVidBytesRef.current);
        ctx.putImageData(img, 0, 0);
      }
    }
    if (gridRef.current) void gridRef.current.offsetHeight;
    const domMs = Math.max(0.2, performance.now() - renderStartRef.current);
    const computeMs = lastComputeMsRef.current;
    onMetricsRef.current({
      tier: lastTierRef.current,
      gen: lastGenRef.current,
      computeMs,
      domMs,
      totalMs: computeMs + domMs,
      vwap: lastVwapRef.current,
      domNodes: lastDomNodesRef.current,
    });

    pendingRef.current = false;
    if (runningRef.current && workerRef.current) {
      const id = requestAnimationFrame(() => {
        if (!pendingRef.current && runningRef.current && workerRef.current) {
          pendingRef.current = true;
          workerRef.current.postMessage({ type: "STEP", tier: tierRef.current });
        }
      });
      return () => cancelAnimationFrame(id);
    }
  }, [frame]);

  useEffect(() => {
    const worker = new Worker("/workers/js-composite-worker.js");
    workerRef.current = worker;

    worker.onmessage = (e: MessageEvent) => {
      const d = e.data;
      if (!d || d.type !== "FRAME") return;
      renderStartRef.current = performance.now();
      lastComputeMsRef.current = d.computeMs;
      lastGenRef.current = d.gen;
      lastVwapRef.current = d.vwap;
      lastTierRef.current = d.tier as TierId;
      lastDomNodesRef.current = d.domCols * d.domRows + 42;
      lastVidBytesRef.current = new Uint8Array(d.vidPreview);

      const cellsU8 = new Uint8Array(d.lifeCells);
      const lifeCells = new Array<number>(cellsU8.length);
      for (let i = 0; i < cellsU8.length; i++) lifeCells[i] = cellsU8[i];

      const pts = new Float32Array(d.scopePts);
      let pstr = "";
      for (let i = 0; i < pts.length; i++) {
        const x = ((i / (pts.length - 1)) * 160).toFixed(1);
        const y = (60 - pts[i] * 42).toFixed(1);
        pstr += `${x},${y} `;
      }

      // Real React 19 state update reconciling 1,200 - 3,072 live <div> DOM nodes + spreadsheet rows + SVG!
      setFrame({
        gen: d.gen,
        domCols: d.domCols,
        domRows: d.domRows,
        lifeCells,
        sheetWindow: d.sheetWindow,
        scopePointsAttr: pstr,
      });
    };

    pendingRef.current = true;
    worker.postMessage({ type: "INIT", tier: tierRef.current });

    return () => {
      worker.terminate();
      workerRef.current = null;
      pendingRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (workerRef.current) {
      pendingRef.current = true;
      workerRef.current.postMessage({ type: "INIT", tier });
    }
  }, [tier]);

  useEffect(() => {
    if (running && !pendingRef.current && workerRef.current) {
      pendingRef.current = true;
      workerRef.current.postMessage({ type: "STEP", tier });
    }
  }, [running, tier]);

  const showQuad = (q: number) => focus === 0 || focus === q;
  const quadCls = focus === 0 ? "w-1/2 h-1/2" : "w-full h-full";

  return (
    <div className="relative flex flex-wrap w-full h-full bg-[#0d0e11] overflow-hidden select-none">
      {/* Quad 1: React 19 DOM Game of Life */}
      {showQuad(1) && (
        <div className={`relative ${quadCls} border-[0.5px] border-[#26282e] overflow-hidden`}>
          <div className="pointer-events-none absolute top-1 left-1 z-10 rounded bg-[#0d0e11]/80 px-1 py-0.5 font-mono text-[8px] font-bold tracking-wider text-zinc-200">
            LIFE
          </div>
          {frame && (
            <div
              ref={gridRef}
              className="grid w-full h-full"
              style={{
                gridTemplateColumns: `repeat(${frame.domCols}, 1fr)`,
                gridTemplateRows: `repeat(${frame.domRows}, 1fr)`,
              }}
            >
              {frame.lifeCells.map((v, idx) => (
                <div
                  key={idx}
                  style={{ backgroundColor: CELL_COLORS[v] }}
                />
              ))}
            </div>
          )}
        </div>
      )}

      {/* Quad 2: React 19 DOM 1M Financial Spreadsheet */}
      {showQuad(2) && (
        <div className={`relative ${quadCls} border-[0.5px] border-[#26282e] overflow-hidden flex flex-col pt-3.5 font-mono`}>
          <div className="pointer-events-none absolute top-1 left-1 z-10 rounded bg-[#0d0e11]/80 px-1 py-0.5 font-mono text-[8px] font-bold tracking-wider text-zinc-200">
            1M SHEET
          </div>
          {(frame?.sheetWindow ?? []).map((rw, idx) => {
            const pct = Math.min(100, Math.abs(rw.delta) * 140);
            const pos = rw.delta >= 0;
            return (
              <div
                key={idx}
                className="grid flex-1 grid-cols-[36%_34%_30%] items-center border-t border-[#20232b] px-1 text-[6.5px] text-slate-300 tabular-nums"
              >
                <span>${rw.price.toFixed(0)}</span>
                <div
                  className="h-[5px] rounded-[1px]"
                  style={{
                    width: `${Math.max(12, pct)}%`,
                    backgroundColor: pos ? "#10b981" : "#ef4444",
                  }}
                />
                <span className={`text-right ${pos ? "text-emerald-400" : "text-red-400"}`}>
                  {pos ? "+" : ""}
                  {rw.delta.toFixed(1)}%
                </span>
              </div>
            );
          })}
        </div>
      )}

      {/* Quad 3: Live Video + Sobel Edge Filter */}
      {showQuad(3) && (
        <div className={`relative ${quadCls} border-[0.5px] border-[#26282e] overflow-hidden`}>
          <div className="pointer-events-none absolute top-1 left-1 z-10 rounded bg-[#0d0e11]/80 px-1 py-0.5 font-mono text-[8px] font-bold tracking-wider text-zinc-200">
            VIDEO
          </div>
          <canvas ref={videoCanvasRef} width={160} height={120} className="block w-full h-full" />
        </div>
      )}

      {/* Quad 4: React 19 SVG 100K Telemetry Scope */}
      {showQuad(4) && (
        <div className={`relative ${quadCls} border-[0.5px] border-[#26282e] overflow-hidden bg-[#0b0d12]`}>
          <div className="pointer-events-none absolute top-1 left-1 z-10 rounded bg-[#0d0e11]/80 px-1 py-0.5 font-mono text-[8px] font-bold tracking-wider text-zinc-200">
            SCOPE
          </div>
          <svg viewBox="0 0 160 120" preserveAspectRatio="none" className="block w-full h-full">
            <line x1="0" y1="60" x2="160" y2="60" stroke="#1e2430" strokeWidth="1" />
            <polyline
              fill="none"
              stroke="#22d3ee"
              strokeWidth="1.4"
              points={frame?.scopePointsAttr ?? ""}
            />
          </svg>
        </div>
      )}
    </div>
  );
}
