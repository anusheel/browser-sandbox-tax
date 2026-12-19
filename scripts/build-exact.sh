#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXACT_BIN="${EXACT_BIN:-$HOME/work/anusheel-brand/exact-src/target/release/exact}"

cd "$ROOT/runtimes/exact-app"
rm -rf "$ROOT/public/runtimes/exact"
"$EXACT_BIN" build web --out "$ROOT/public/runtimes/exact"

python3 - "$ROOT/public/runtimes/exact/index.html" << 'PY'
import sys

html_path = sys.argv[1]
with open(html_path, "r", encoding="utf-8") as f:
    html = f.read()

# Normalize iframe pathname to "/" before Expo Exact's static router evaluates routes nav: home "/"
pre_script = """<script>try{if(location.pathname!=="/"){history.replaceState(null,"","/");}}catch(e){}</script>"""
assert "<head>" in html
html = html.replace("<head>", "<head>" + pre_script, 1)

runner = r"""
<style>
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #0d0e11; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  #exact-root { width: 100vw !important; height: 100vh !important; display: flex !important; flex-wrap: wrap !important; }
  .q-label { position: absolute; top: 4px; left: 4px; z-index: 6; font-size: 8px; font-weight: 700; letter-spacing: 0.04em; color: #e4e4e7; background: rgba(13,14,17,0.8); padding: 1px 4px; border-radius: 3px; pointer-events: none; }
  #exact-life-grid { display: grid !important; width: 100% !important; height: 100% !important; gap: 0; }
  #exact-sheet-rows { display: flex !important; flex-direction: column !important; width: 100% !important; height: 100% !important; padding-top: 14px !important; box-sizing: border-box !important; }
  .s-row { display: grid; grid-template-columns: 34% 38% 28%; align-items: center; flex: 1; border-top: 1px solid #20232b; padding: 0 3px; font-size: 7.5px; color: #cbd5e1; }
  .s-bar { height: 5px; border-radius: 1px; }
</style>
<script>
(function() {
  const COLORS = ["#0d0e11", "#0f4c3a", "#10a37f", "#34d399"];

  function boot() {
    const qLife = document.getElementById("quad-life");
    const qSheet = document.getElementById("quad-sheet");
    const qVideo = document.getElementById("quad-video");
    const qScope = document.getElementById("quad-scope");
    const lifeHost = document.getElementById("exact-life-grid");
    const sheetHost = document.getElementById("exact-sheet-rows");
    const videoHost = document.getElementById("exact-video-host");
    const scopeHost = document.getElementById("exact-scope-host");

    if (!lifeHost || !sheetHost || !videoHost || !scopeHost) {
      requestAnimationFrame(boot);
      return;
    }

    function addTag(parent, txt) {
      if (!parent) return;
      const t = document.createElement("div");
      t.className = "q-label";
      t.textContent = txt;
      parent.appendChild(t);
    }
    addTag(qLife, "LIFE");
    addTag(qSheet, "1M SHEET");
    addTag(qVideo, "VIDEO");
    addTag(qScope, "SCOPE");

    const vCanvas = document.createElement("canvas");
    vCanvas.width = 160; vCanvas.height = 120;
    vCanvas.style.cssText = "width:100%;height:100%;display:block;";
    videoHost.appendChild(vCanvas);
    const vCtx = vCanvas.getContext("2d");
    const vImg = vCtx.createImageData(160, 120);

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", "0 0 160 120");
    svg.setAttribute("preserveAspectRatio", "none");
    svg.style.cssText = "width:100%;height:100%;display:block;background:#0b0d12;";
    const midLine = document.createElementNS(svgNS, "line");
    midLine.setAttribute("x1", "0"); midLine.setAttribute("y1", "60");
    midLine.setAttribute("x2", "160"); midLine.setAttribute("y2", "60");
    midLine.setAttribute("stroke", "#1e2430"); midLine.setAttribute("stroke-width", "1");
    svg.appendChild(midLine);
    const poly = document.createElementNS(svgNS, "polyline");
    poly.setAttribute("fill", "none");
    poly.setAttribute("stroke", "#22d3ee");
    poly.setAttribute("stroke-width", "1.4");
    svg.appendChild(poly);
    scopeHost.appendChild(svg);

    const sheetDom = [];
    for (let i = 0; i < 10; i++) {
      const r = document.createElement("div");
      r.className = "s-row";
      const c1 = document.createElement("span");
      const c2 = document.createElement("div");
      c2.className = "s-bar";
      const c3 = document.createElement("span");
      c3.style.textAlign = "right";
      r.appendChild(c1); r.appendChild(c2); r.appendChild(c3);
      sheetHost.appendChild(r);
      sheetDom.push({ c1, c2, c3 });
    }

    let lifeNodes = [];
    let builtCols = 0, builtRows = 0;

    function ensureLifeDom(cols, rows) {
      if (builtCols === cols && builtRows === rows) return;
      builtCols = cols; builtRows = rows;
      lifeHost.innerHTML = "";
      lifeHost.style.gridTemplateColumns = "repeat(" + cols + ", 1fr)";
      lifeHost.style.gridTemplateRows = "repeat(" + rows + ", 1fr)";
      const frag = document.createDocumentFragment();
      lifeNodes = new Array(cols * rows);
      for (let i = 0; i < cols * rows; i++) {
        const d = document.createElement("div");
        d.style.backgroundColor = "#0d0e11";
        d._c = "#0d0e11";
        frag.appendChild(d);
        lifeNodes[i] = d;
      }
      lifeHost.appendChild(frag);
    }

    function applyFocus(focus) {
      const quads = [qLife, qSheet, qVideo, qScope];
      for (let i = 0; i < 4; i++) {
        if (!quads[i]) continue;
        if (focus === 0) {
          quads[i].style.display = "block";
          quads[i].style.width = "50%";
          quads[i].style.height = "50%";
        } else if (focus === i + 1) {
          quads[i].style.display = "block";
          quads[i].style.width = "100%";
          quads[i].style.height = "100%";
        } else {
          quads[i].style.display = "none";
        }
      }
    }

    let tier = 0;
    let running = true;
    let pending = false;
    const worker = new Worker("/workers/js-composite-worker.js");

    worker.onmessage = (e) => {
      const d = e.data;
      if (d.type !== "FRAME") return;
      const tDom0 = performance.now();

      ensureLifeDom(d.domCols, d.domRows);
      const cells = new Uint8Array(d.lifeCells);
      for (let i = 0; i < cells.length; i++) {
        const col = COLORS[cells[i]];
        if (lifeNodes[i]._c !== col) {
          lifeNodes[i].style.backgroundColor = col;
          lifeNodes[i]._c = col;
        }
      }

      for (let i = 0; i < d.sheetWindow.length && i < sheetDom.length; i++) {
        const rw = d.sheetWindow[i];
        sheetDom[i].c1.textContent = "$" + rw.price.toFixed(0);
        const pct = Math.min(100, Math.abs(rw.delta) * 140);
        sheetDom[i].c2.style.width = Math.max(12, pct) + "%";
        sheetDom[i].c2.style.backgroundColor = rw.delta >= 0 ? "#10b981" : "#ef4444";
        sheetDom[i].c3.textContent = (rw.delta >= 0 ? "+" : "") + rw.delta.toFixed(1) + "%";
        sheetDom[i].c3.style.color = rw.delta >= 0 ? "#34d399" : "#f87171";
      }

      vImg.data.set(new Uint8Array(d.vidPreview));
      vCtx.putImageData(vImg, 0, 0);

      const pts = new Float32Array(d.scopePts);
      let pstr = "";
      for (let i = 0; i < pts.length; i++) {
        const x = ((i / (pts.length - 1)) * 160).toFixed(1);
        const y = (60 - pts[i] * 42).toFixed(1);
        pstr += x + "," + y + " ";
      }
      poly.setAttribute("points", pstr);

      // Force Blink style/layout commit so domMs truthfully includes real browser layout work!
      void lifeHost.offsetHeight;
      const domMs = performance.now() - tDom0;
      const totalMs = d.computeMs + domMs;

      window.parent && window.parent.postMessage({
        type: "EXACT_METRICS",
        tier: d.tier,
        gen: d.gen,
        computeMs: d.computeMs,
        domMs,
        totalMs,
        vwap: d.vwap,
        domNodes: lifeNodes.length + 40
      }, "*");

      pending = false;
      if (running) {
        requestAnimationFrame(() => {
          if (!pending && running) {
            pending = true;
            worker.postMessage({ type: "STEP", tier });
          }
        });
      }
    };

    window.addEventListener("message", (ev) => {
      const m = ev.data;
      if (!m) return;
      if (m.type === "SET_TIER") {
        tier = m.tier;
        pending = true;
        worker.postMessage({ type: "INIT", tier });
      } else if (m.type === "SET_FOCUS") {
        applyFocus(m.focus || 0);
      } else if (m.type === "SET_RUNNING") {
        running = !!m.running;
        if (running && !pending) {
          pending = true;
          worker.postMessage({ type: "STEP", tier });
        }
      }
    });

    pending = true;
    worker.postMessage({ type: "INIT", tier: 0 });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => requestAnimationFrame(boot));
  } else {
    requestAnimationFrame(boot);
  }
})();
</script>
"""

assert "</body>" in html
html = html.replace("</body>", runner + "\n</body>", 1)
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html)
print("Built Expo Exact Zero-VDOM 4-App Runtime successfully:", html_path)
PY
