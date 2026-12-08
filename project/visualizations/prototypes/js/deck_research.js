(() => {
  const choices = [...document.querySelectorAll(".poll-grid button")];
  const pollControls = document.querySelector("[data-poll-controls]");
  if (pollControls) {
    const reset = pollControls.querySelector("[data-poll-reset]");
    const reveal = pollControls.querySelector("[data-poll-reveal]");
    const status = pollControls.querySelector("[data-poll-status]");
    const selected = new Set();
    const limit = 2;
    // The true top predictors carry data-poll-answer: the label shown on them once the answer is revealed.
    const isTop = (choice) => choice.hasAttribute("data-poll-answer");
    let revealed = false;

    function updatePoll() {
      const full = selected.size === limit;
      choices.forEach((choice) => {
        const chosen = selected.has(choice);
        choice.setAttribute("aria-pressed", String(chosen));
        if (revealed || (full && !chosen)) choice.setAttribute("aria-disabled", "true");
        else choice.removeAttribute("aria-disabled");
        // After the reveal, each choice says in words whether it is a top predictor, so colour is never the only cue.
        choice.classList.toggle("poll-top", revealed && isTop(choice));
        choice.classList.toggle("poll-miss", revealed && chosen && !isTop(choice));
        choice.classList.toggle("poll-other", revealed && !chosen && !isTop(choice));
        choice.querySelector(".poll-result")?.remove();
        if (revealed && (isTop(choice) || chosen)) {
          const label = document.createElement("span");
          label.className = "poll-result";
          label.textContent = isTop(choice) ? choice.dataset.pollAnswer : "Small effect at most";
          choice.append(label);
        }
      });
      if (revealed) {
        const hits = [...selected].filter(isTop).length;
        const score = selected.size ? ` The room got ${hits} of ${limit}.` : "";
        status.textContent = `Reply length and reply timing predict deltas best.${score}`;
      } else {
        status.textContent = `${selected.size} of ${limit} selected${full ? ". Deselect a choice to change your picks." : "."}`;
      }
      reveal.disabled = revealed;
      reset.disabled = selected.size === 0 && !revealed;
    }

    choices.forEach((choice) => choice.addEventListener("click", () => {
      if (revealed) return;
      if (selected.has(choice)) selected.delete(choice);
      else if (selected.size < limit) selected.add(choice);
      else return;
      updatePoll();
    }));
    reveal.addEventListener("click", () => {
      revealed = true;
      updatePoll();
    });
    reset.addEventListener("click", () => {
      selected.clear();
      revealed = false;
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
