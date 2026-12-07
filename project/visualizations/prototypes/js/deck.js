// Slide engine for deck.html: one slide at a time, keyboard and clicker navigation, step-by-step reveals, speaker
// notes, and the gallery's live D3 views (each starts the first time its slide is shown, sized to the slide).
(() => {
  const slides = [...document.querySelectorAll(".slide")];
  const counter = document.getElementById("deck-count");
  const progress = document.querySelector(".deck-progress i");
  const started = new WeakSet();
  const loaded = new Map();
  let index = 0;

  const loadData = (name) => {
    if (!loaded.has(name)) loaded.set(name, H.loadScript(`data/${name}.js`));
    return loaded.get(name);
  };

  // How much bigger than the gallery a live view draws: about 1.65 on a 1080p projector, 1.3 on a laptop.
  const viewScale = () => Math.max(1.1, Math.min(1.8, window.innerWidth / 1150, window.innerHeight / 650)).toFixed(3);

  function startLive(node) {
    node.dataset.fit = Math.floor(node.clientHeight);
    node.style.setProperty("--k", viewScale());
    const names = (node.dataset.data || "").split(/\s+/).filter(Boolean);
    Promise.all(names.map(loadData))
      .then(() => requestAnimationFrame(() => PROTOS[node.dataset.live].init(node, JSON.parse(node.dataset.opts || "{}"))))
      .catch((err) => { node.textContent = `${err.message}. Reload the page to try again.`; });
  }
  function startChart(node) {
    const draw = () => DeckCharts[node.dataset.chart](node);
    draw();
    H.onResize(node, draw);
  }
  function start(slide) {
    slide.querySelectorAll("[data-live], [data-chart]").forEach((node) => {
      if (started.has(node)) return;
      started.add(node);
      if (node.dataset.live) startLive(node); else startChart(node);
    });
  }

  function go(n, { fromEnd = false } = {}) {
    index = Math.max(0, Math.min(slides.length - 1, n));
    slides.forEach((slide, i) => { slide.hidden = i !== index; });
    slides[index].querySelectorAll(".fragment").forEach((f) => f.classList.toggle("visible", fromEnd));
    counter.textContent = `${index + 1} / ${slides.length}`;
    progress.style.width = `${(100 * (index + 1)) / slides.length}%`;
    try { history.replaceState(null, "", `#${index + 1}`); } catch (e) { /* sandboxed previews */ }
    H.hideTip();
    requestAnimationFrame(() => start(slides[index]));
  }
  const stepper = () => [...slides[index].querySelectorAll("[data-live]")].map((n) => n.__deckStep).find(Boolean);
  function forward() {
    if (stepper()?.next()) return;
    const fragment = slides[index].querySelector(".fragment:not(.visible)");
    if (fragment) { fragment.classList.add("visible"); return; }
    if (index < slides.length - 1) go(index + 1);
  }
  function back() {
    if (stepper()?.prev()) return;
    const shown = [...slides[index].querySelectorAll(".fragment.visible")].pop();
    if (shown) { shown.classList.remove("visible"); return; }
    if (index > 0) go(index - 1, { fromEnd: true });
  }

  function toggleTheme() {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("deck-theme", next); } catch (e) { /* storage blocked */ }
  }
  function toggleFullscreen() {
    if (document.fullscreenElement) document.exitFullscreen?.();
    else document.documentElement.requestFullscreen?.().catch(() => {});
  }
  const toggleNotes = () => document.body.classList.toggle("notes-on");

  document.addEventListener("keydown", (event) => {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
    const target = event.target;
    if (target.closest && target.closest("input, textarea, select, [contenteditable], dialog[open]")) return;
    const key = event.key;
    if (key === "ArrowRight" || key === "PageDown" || (key === " " && !target.closest("button"))) { event.preventDefault(); forward(); }
    else if (key === "ArrowLeft" || key === "PageUp") { event.preventDefault(); back(); }
    else if (key === "Home") go(0);
    else if (key === "End") go(slides.length - 1, { fromEnd: true });
    else if (key === "f") toggleFullscreen();
    else if (key === "n") toggleNotes();
    else if (key === "t") toggleTheme();
  });
  document.getElementById("deck-prev").addEventListener("click", back);
  document.getElementById("deck-next").addEventListener("click", forward);
  document.getElementById("deck-notes").addEventListener("click", toggleNotes);
  document.getElementById("deck-theme").addEventListener("click", toggleTheme);
  document.getElementById("deck-full").addEventListener("click", toggleFullscreen);

  // Keep each live view's height budget current when the window changes size.
  window.addEventListener("resize", () => {
    document.querySelectorAll("[data-live][data-fit]").forEach((node) => {
      if (node.clientHeight) node.dataset.fit = Math.floor(node.clientHeight);
      node.style.setProperty("--k", viewScale());
    });
  });

  window.addEventListener("hashchange", () => {
    const n = Number(location.hash.slice(1));
    if (Number.isInteger(n) && n > 0 && n - 1 !== index) go(n - 1);
  });
  const fromHash = Number(location.hash.slice(1));
  go(Number.isInteger(fromHash) && fromHash > 0 ? fromHash - 1 : 0);
  // Fetch every data file in the background so live slides open instantly during the talk.
  const all = [...new Set(slides.flatMap((s) => [...s.querySelectorAll("[data-data]")].flatMap((n) => n.dataset.data.split(/\s+/))))];
  all.reduce((chain, name) => chain.then(() => loadData(name)).catch(() => {}), Promise.resolve());
})();
