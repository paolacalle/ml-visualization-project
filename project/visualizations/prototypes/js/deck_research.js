(() => {
  const choices = [...document.querySelectorAll(".poll-grid button")];
  const pollControls = document.querySelector("[data-poll-controls]");
  if (pollControls) {
    const reset = pollControls.querySelector("[data-poll-reset]");
    const status = pollControls.querySelector("[data-poll-status]");
    const selected = new Set();
    const limit = 2;

    function updatePoll() {
      const full = selected.size === limit;
      choices.forEach((choice) => {
        const chosen = selected.has(choice);
        choice.setAttribute("aria-pressed", String(chosen));
        if (full && !chosen) choice.setAttribute("aria-disabled", "true");
        else choice.removeAttribute("aria-disabled");
      });
      status.textContent = `${selected.size} of ${limit} selected${full ? ". Deselect a choice to change your picks." : "."}`;
      reset.disabled = selected.size === 0;
    }

    choices.forEach((choice) => choice.addEventListener("click", () => {
      if (selected.has(choice)) selected.delete(choice);
      else if (selected.size < limit) selected.add(choice);
      else return;
      updatePoll();
    }));
    reset.addEventListener("click", () => {
      selected.clear();
      updatePoll();
      choices[0].focus();
    });
    updatePoll();
    pollControls.hidden = false;
  }

  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  document.querySelectorAll("[data-research-motion]").forEach((slide) => {
    const replay = slide.querySelector("[data-research-replay]");
    const syncMotion = () => {
      slide.classList.toggle("research-playing", !motion.matches);
      replay.hidden = motion.matches;
    };
    replay.addEventListener("click", () => {
      slide.classList.remove("research-playing");
      // Flush the settled layout so adding the class restarts its animations.
      slide.getBoundingClientRect();
      syncMotion();
    });
    motion.addEventListener("change", syncMotion);
    syncMotion();
  });
})();
