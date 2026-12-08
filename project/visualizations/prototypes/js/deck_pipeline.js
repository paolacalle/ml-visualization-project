// The slide's default markup is the complete pipeline. Playback only animates how it appears.
(() => {
  const slide = document.querySelector(".pipeline-slide");
  if (!slide || typeof slide.animate !== "function") return;

  const replay = slide.querySelector("[data-pipeline-replay]");
  const layer = slide.querySelector(".pipeline-flight-layer");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const playbackSpeed = 2.5;
  const reveals = {
    archive: 0,
    validation: 1800,
    parquet: 2600,
    storage: 3550,
    inputs: 5310,
    winner: 5740,
    candidate: 5970,
    "reply-metadata": 6110,
    uses: 6280,
    takeaway: 6790,
  };
  const connectsAt = [1260, 3200, 4890];
  const fieldsAt = { post_id: 3720, parent_id: 3920, body: 4120 };
  const animations = [];
  let wasVisible = false;

  function animate(element, frames, delay, duration) {
    const animation = element.animate(frames, {
      delay: delay / playbackSpeed,
      duration: duration / playbackSpeed,
      fill: "backwards",
      easing: "cubic-bezier(.25,.65,.3,1)",
    });
    animations.push(animation);
    return animation;
  }

  function stop() {
    animations.splice(0).forEach((animation) => animation.cancel());
    layer.replaceChildren();
  }

  function moveLabel(source, target, label, delay, origin) {
    const from = source.getBoundingClientRect();
    const to = target.getBoundingClientRect();
    const startX = from.left + from.width / 2;
    const startY = from.top + from.height / 2;
    const dx = to.left + to.width / 2 - startX;
    const dy = to.top + to.height / 2 - startY;
    const token = document.createElement("span");
    token.className = "pipeline-field";
    token.textContent = label;
    token.style.left = `${startX - origin.left}px`;
    token.style.top = `${startY - origin.top}px`;
    layer.append(token);

    const start = "translate(-50%, -50%)";
    const end = `translate(calc(${dx}px - 50%), calc(${dy}px - 50%))`;
    const flight = animate(token, [
      { opacity: 0, transform: start },
      { opacity: 1, transform: start, offset: .13 },
      { opacity: 1, transform: end, offset: .87 },
      { opacity: 0, transform: end },
    ], delay, 850);
    const remove = () => token.remove();
    flight.finished.then(remove, remove);
  }

  function play() {
    stop();
    if (slide.hidden || document.hidden || motion.matches) return;

    // Read positions in the settled layout so each field lands on its destination.
    const origin = layer.getBoundingClientRect();
    moveLabel(slide.querySelector(".pipeline-json"), slide.querySelector(".pipeline-operations"), "JSON", connectsAt[0], origin);
    slide.querySelectorAll("[data-pipeline-source]").forEach((source) => {
      const field = source.dataset.pipelineSource;
      const target = slide.querySelector(`[data-pipeline-target="${field}"]`);
      moveLabel(source, target, field, fieldsAt[field], origin);
    });
    slide.querySelectorAll("[data-pipeline-reveal]").forEach((element) => {
      animate(element, [
        { opacity: 0, transform: "translateY(7px)" },
        { opacity: 1, transform: "translateY(0)" },
      ], reveals[element.dataset.pipelineReveal], 510);
    });
    slide.querySelectorAll(".pipeline-json mark").forEach((field) => {
      animate(field, [
        { backgroundColor: "transparent", color: "var(--ink-2)" },
        { backgroundColor: "var(--pipeline-tint)", color: "var(--pipeline-blue-text)" },
      ], 690, 480);
    });
    slide.querySelectorAll(".pipeline-arrow-flow").forEach((arrow, index) => {
      animate(arrow, [{ strokeDashoffset: "1" }, { strokeDashoffset: "0" }], connectsAt[index], 640);
    });
  }

  function syncSlide() {
    const visible = !slide.hidden;
    if (visible === wasVisible) return;
    wasVisible = visible;
    if (visible) play();
    else stop();
  }

  function syncMotion() {
    replay.hidden = motion.matches;
    if (motion.matches) stop();
  }

  replay.addEventListener("click", play);
  motion.addEventListener("change", syncMotion);
  new MutationObserver(syncSlide).observe(slide, { attributeFilter: ["hidden"] });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  window.addEventListener("resize", stop);
  syncMotion();
  requestAnimationFrame(syncSlide);
})();
