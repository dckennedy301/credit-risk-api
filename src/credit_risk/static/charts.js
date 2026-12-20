// Small SVG chart helpers shared by the demo page and the Model health page:
// recessive grid, 2px lines, crosshair and tooltip on hover or tap.
window.Charts = (() => {
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const NS = "http://www.w3.org/2000/svg";
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  function el(tag, attrs = {}, parent) {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  }
  function niceTicks(min, max, count = 5) {
    const span = max - min, mag = 10 ** Math.floor(Math.log10(span / count));
    const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => span / s <= count);
    const out = [];
    for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }

  function lineChart(container, cfg) {
    const draw = () => {
      container.innerHTML = "";
      const W = Math.max(container.clientWidth, 280), H = Math.round(Math.min(300, Math.max(220, W * 0.6)));
      const m = { t: 14, r: 14, b: 42, l: 50 };
      const iw = W - m.l - m.r, ih = H - m.t - m.b;
      const [x0, x1] = cfg.x.domain, [y0, y1] = cfg.y.domain;
      const sx = (v) => m.l + ((v - x0) / (x1 - x0)) * iw;
      const sy = (v) => m.t + ih - ((v - y0) / (y1 - y0)) * ih;
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": cfg.label }, container);
      const g = el("g", {}, svg);
      const muted = css("--muted");
      // Optional shaded bands behind the data, e.g. green / amber / red zones.
      (cfg.bands || []).forEach((bd) => {
        const top = sy(Math.min(bd.to, y1)), bottom = sy(Math.max(bd.from, y0));
        el("rect", { x: m.l, y: top, width: iw, height: Math.max(bottom - top, 0), fill: bd.fill }, g);
      });
      (cfg.y.ticks || niceTicks(y0, y1)).forEach((t) => {
        el("line", { x1: m.l, x2: m.l + iw, y1: sy(t), y2: sy(t), stroke: css("--grid") }, g);
        el("text", { x: m.l - 8, y: sy(t) + 4, "text-anchor": "end", "font-size": 11, fill: muted }, g).textContent = cfg.y.fmt(t);
      });
      (cfg.x.ticks || niceTicks(x0, x1)).forEach((t) => {
        el("text", { x: sx(t), y: m.t + ih + 18, "text-anchor": "middle", "font-size": 11, fill: muted }, g).textContent = cfg.x.fmt(t);
      });
      el("line", { x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, stroke: css("--border-strong") }, g);
      el("text", { x: m.l + iw / 2, y: H - 4, "text-anchor": "middle", "font-size": 11.5, fill: muted }, g).textContent = cfg.x.title;
      el("text", { transform: `translate(12 ${m.t + ih / 2}) rotate(-90)`, "text-anchor": "middle", "font-size": 11.5, fill: muted }, g).textContent = cfg.y.title;
      (cfg.refs || []).forEach((r) => {
        if (r.vline != null) el("line", { x1: sx(r.vline), x2: sx(r.vline), y1: m.t, y2: m.t + ih, stroke: css("--series-context"), "stroke-width": 1.2, "stroke-dasharray": "4 4" }, g);
        if (r.hline != null) {
          el("line", { x1: m.l, x2: m.l + iw, y1: sy(r.hline), y2: sy(r.hline), stroke: css("--series-context"), "stroke-width": 1.5, "stroke-dasharray": "5 4" }, g);
          if (r.label) el("text", { x: m.l + iw, y: sy(r.hline) + 15, "text-anchor": "end", "font-size": 11, fill: muted }, g).textContent = r.label;
        }
      });
      cfg.series.forEach((s) => {
        const d = s.points.map(([x, y], i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join("");
        const path = el("path", { d, fill: "none", stroke: s.stroke || css(s.color), "stroke-width": s.width || 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, g);
        if (s.dash) path.setAttribute("stroke-dasharray", "6 5");
        else if (!reduceMotion && !s.noAnim) {
          const len = path.getTotalLength();
          path.style.strokeDasharray = len; path.style.strokeDashoffset = len;
          path.getBoundingClientRect();
          path.style.transition = "stroke-dashoffset 1.1s ease"; path.style.strokeDashoffset = 0;
        }
        if (s.dots) s.points.forEach(([x, y]) => el("circle", { cx: sx(x), cy: sy(y), r: 4.5, fill: css(s.color), stroke: "#fff", "stroke-width": 2 }, g));
      });
      (cfg.marks || []).forEach((p) => {
        el("circle", { cx: sx(p.x), cy: sy(p.y), r: 5.5, fill: css("--series-model"), stroke: "#fff", "stroke-width": 2 }, g);
        el("text", { x: sx(p.x) + (p.dx ?? 0), y: sy(p.y) + (p.dy ?? -10), "text-anchor": p.anchor || "middle", "font-size": 11.5, "font-weight": 600, fill: css("--text") }, g).textContent = p.label;
      });
      // Hover layer
      const tip = document.createElement("div"); tip.className = "tip"; container.appendChild(tip);
      const hoverSeries = cfg.series.filter((s) => !s.noHover);
      const cross = el("line", { y1: m.t, y2: m.t + ih, stroke: css("--text"), opacity: 0 }, g);
      const dots = hoverSeries.map((s) => el("circle", { r: 4.5, fill: css(s.color), stroke: "#fff", "stroke-width": 2, opacity: 0 }, g));
      const hit = el("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent" }, svg);
      const nearest = (pts, x) => pts.reduce((b, p, i) => (Math.abs(p[0] - x) < Math.abs(pts[b][0] - x) ? i : b), 0);
      const move = (clientX) => {
        const box = svg.getBoundingClientRect();
        const xv = x0 + (((clientX - box.left) * (W / box.width) - m.l) / iw) * (x1 - x0);
        const i = nearest(hoverSeries[hoverSeries.length - 1].points, xv);
        const xr = hoverSeries[hoverSeries.length - 1].points[i][0];
        cross.setAttribute("x1", sx(xr)); cross.setAttribute("x2", sx(xr)); cross.setAttribute("opacity", 0.25);
        let topY = Infinity;
        hoverSeries.forEach((s, k) => {
          const [px, py] = s.points[nearest(s.points, xr)];
          dots[k].setAttribute("cx", sx(px)); dots[k].setAttribute("cy", sy(py)); dots[k].setAttribute("opacity", 1);
          topY = Math.min(topY, sy(py));
        });
        tip.innerHTML = cfg.tooltip(i);
        const left = Math.min(Math.max((sx(xr) / W) * box.width, 90), box.width - 90);
        tip.style.left = `${left}px`; tip.style.top = `${(topY / H) * box.height}px`;
        tip.classList.add("show");
      };
      const leave = () => { tip.classList.remove("show"); cross.setAttribute("opacity", 0); dots.forEach((d) => d.setAttribute("opacity", 0)); };
      hit.addEventListener("pointermove", (e) => move(e.clientX));
      hit.addEventListener("pointerdown", (e) => move(e.clientX));
      hit.addEventListener("pointerleave", leave);
    };
    draw();
    let w = container.clientWidth;
    new ResizeObserver(() => { if (Math.abs(container.clientWidth - w) > 4) { w = container.clientWidth; draw(); } }).observe(container);
  }

  function table(id, head, rows) {
    document.getElementById(id).innerHTML = `<table class="data-table"><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }

  return { el, css, niceTicks, lineChart, table };
})();
