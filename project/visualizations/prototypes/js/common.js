// Shared helpers for the prototype gallery. Every chart is drawn with D3 v7.
window.PROTOS = {};
window.H = (() => {
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const int = d3.format(",");
  const pct = (v, digits = 1) => `${(100 * v).toFixed(digits)}%`;
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const widthOf = (node) => node.getBoundingClientRect().width;
  // Width available to children: excludes border and padding, so a chart sized to it can't push its box wider.
  const innerWidth = (node) => {
    const s = getComputedStyle(node);
    return Math.max(0, node.clientWidth - (parseFloat(s.paddingLeft) || 0) - (parseFloat(s.paddingRight) || 0));
  };

  // Height a view may use when it sits inside a fixed-height host such as a slide (data-fit="<px>").
  const fit = (node, fallback = Infinity) => {
    const host = node.closest("[data-fit]");
    return host ? Number(host.dataset.fit) || fallback : fallback;
  };
  // Size multiplier for a view's fixed pixel sizes (text, margins, dots). The deck sets --k on each live slide from
  // the window size so views read on a projector; the gallery leaves it unset, which means 1.
  const k = (node) => parseFloat(getComputedStyle(node).getPropertyValue("--k")) || 1;

  function palette() {
    return {
      bg: css("--bg"), panel: css("--panel"), ink: css("--ink"), ink2: css("--ink-2"), muted: css("--muted"),
      grid: css("--grid"), axis: css("--axis"), win: css("--win"), lose: css("--lose"), plain: css("--plain"),
    };
  }

  const themeListeners = [];
  function onTheme(callback) { themeListeners.push(callback); }
  const fireTheme = () => themeListeners.forEach((cb) => cb());
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", fireTheme);
  new MutationObserver(fireTheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  function onResize(node, callback) {
    let last = widthOf(node);
    new ResizeObserver(() => {
      const w = widthOf(node);
      if (w < 1) return; // view hidden (another tab is open): keep the last drawing until it is shown again
      if (Math.abs(w - last) > 1) { last = w; callback(); }
    }).observe(node);
  }

  function sizeCanvas(canvas, width, height) {
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    return ctx;
  }

  const tip = d3.select("#tip");
  function showTip(anchor, title, rows) {
    tip.selectAll("*").remove();
    tip.append("div").attr("class", "t-title").text(title);
    const row = tip.selectAll("div.t-row").data(rows).join("div").attr("class", "t-row");
    row.append("i").attr("class", "t-key").style("background", (d) => d.color || "transparent");
    row.append("span").attr("class", "t-val").text((d) => d.value);
    row.append("span").attr("class", "t-lab").text((d) => d.label || "");
    tip.attr("hidden", null);
    const a = anchor.getBoundingClientRect ? anchor.getBoundingClientRect()
      : { left: anchor.x, top: anchor.y, width: 0, bottom: anchor.y };
    const box = tip.node().getBoundingClientRect();
    const left = Math.max(8, Math.min(window.innerWidth - box.width - 8, a.left + a.width / 2 - box.width / 2));
    const top = a.top - box.height - 12 < 8 ? a.bottom + 12 : a.top - box.height - 12;
    tip.style("left", `${left}px`).style("top", `${top}px`);
  }
  const hideTip = () => tip.attr("hidden", "");
  window.addEventListener("scroll", hideTip, { passive: true });

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      if (document.querySelector(`script[data-src="${src}"]`)) { resolve(); return; }
      const s = document.createElement("script");
      s.src = src; s.dataset.src = src; s.onload = resolve;
      s.onerror = () => reject(new Error(`Could not load ${src}`));
      document.head.appendChild(s);
    });
  }

  // Wilson score interval for a proportion k/n.
  function wilson(k, n, z = 1.96) {
    if (!n) return [0, 1];
    const p = k / n, d = 1 + z * z / n;
    const center = (p + z * z / (2 * n)) / d;
    const half = (z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d;
    return [Math.max(0, center - half), Math.min(1, center + half)];
  }

  // Text tools mirrored from build_prototype_data.py (same tokenizer, same quote stripping).
  const TOKEN_RE = /[a-z]+(?:'[a-z]+)?/g;
  const stripQuotes = (body) => body.split("\n").filter((line) => !line.trimStart().startsWith(">")).join("\n");
  const tokens = (text) => text.toLowerCase().match(TOKEN_RE) || [];
  function phraseCount(toks, phrase) {
    const target = phrase.split(/\s+/), n = target.length;
    let count = 0;
    for (let i = 0; i + n <= toks.length; i++) {
      let hit = true;
      for (let j = 0; j < n; j++) if (toks[i + j] !== target[j]) { hit = false; break; }
      if (hit) count++;
    }
    return count;
  }

  // Marks a scrollable text box: fades its bottom edge and shows "Scroll for more" while text is hidden below.
  function scrollHint(node) {
    let hint = node.nextElementSibling;
    if (!hint || !hint.classList.contains("scroll-hint")) {
      hint = document.createElement("div");
      hint.className = "scroll-hint";
      hint.textContent = "Scroll for more";
      node.after(hint);
    }
    const check = () => {
      const more = node.scrollHeight - node.clientHeight - node.scrollTop > 4;
      node.classList.toggle("has-more", more);
      hint.hidden = !more;
    };
    if (!node.__scrollHint) {
      node.addEventListener("scroll", check, { passive: true });
      new ResizeObserver(check).observe(node);
      node.__scrollHint = true;
    }
    node.scrollTop = 0;
    check();
    requestAnimationFrame(check);
  }

  // A list of choices that shows each option's full text (replaces <select>, which clips long titles).
  function picker(parent, { label, items, text, meta, onChange }) {
    const wrap = parent.append("div").attr("class", "picker");
    wrap.append("div").attr("class", "panel-label").attr("id", `${label.replace(/\W+/g, "-").toLowerCase()}-label`).text(label);
    const list = wrap.append("div").attr("class", "picker-list").attr("role", "radiogroup")
      .attr("aria-labelledby", `${label.replace(/\W+/g, "-").toLowerCase()}-label`);
    const options = list.selectAll("button").data(items).join("button").attr("type", "button").attr("class", "picker-item").attr("role", "radio");
    options.append("span").attr("class", "picker-text").text(text);
    if (meta) options.append("span").attr("class", "picker-meta").text(meta);
    let current = 0;
    const mark = () => options.attr("aria-checked", (d, i) => String(i === current)).attr("tabindex", (d, i) => (i === current ? 0 : -1));
    const choose = (i, focus) => {
      if (i === current) return;
      current = i; mark();
      if (focus) options.nodes()[i].focus();
      onChange(current);
    };
    options.on("click", (event, d) => choose(items.indexOf(d), false));
    list.on("keydown", (event) => {
      const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
      if (!step) return;
      event.preventDefault();
      choose((current + step + items.length) % items.length, true);
    });
    mark();
    return { get: () => current };
  }

  return { reduceMotion, int, pct, css, palette, onTheme, onResize, sizeCanvas, showTip, hideTip, loadScript,
    wilson, widthOf, innerWidth, fit, k, stripQuotes, tokens, phraseCount, scrollHint, picker };
})();
