# Speaker notes: fallacy model and LLM section (slides 12–15)

Arc: easy counted features → model-extracted features (fallacies) → full LLM → what the LLM actually encodes. Throughline: length and timing win; the task is hard because a delta is one person’s volatile decision.

## 12 · A fallacy model’s tags looked persuasive…

**We tried “easy” counted features. Next step up: features a model extracts. Test case: logical fallacies. Result: length is still king.**

*What we built*

- Fine-tuned DeBERTa-v3 (a small transformer) to tag 8 informal fallacies (authority, majority, nature, tradition, worse problems, false dilemma, hasty generalization, slippery slope) or “none”.
- Trained on 13,856 labeled comments: a news-comment dataset (CoCoLoFa) plus Reddit comments other users called fallacious (Sahai et al. 2021).
- Test set: 81% accuracy, macro-F1 0.77 (0.60 on the Reddit part).
- Ran it on every 3-sentence window of ~41k CMV comments; a comment is flagged if any window scores ≥ 0.5.

*The chart (gray = raw, black = adjusted)*

- Raw: every fallacy goes with 1.6–2× higher odds of a delta. Looks like fallacies persuade.
- Compare comments in the same post at the same length: every one is ~1×.
- Why: long comments contain more of everything. Longest quarter: 62% flagged; shortest: 18%.
- 0.57 = all 18 argument features together, once length and time are removed.

*If asked*

- “Is the model just bad?” Noisy tags pull odds toward 1, so this rules out big effects of the tags, not of fallacies themselves. Same result at thresholds 0.7 and 0.9.
- It over-flags: 38% of CMV comments get at least one tag.

*Transition*

- Hand-picked or model-extracted, length wins. So skip the picking: let an LLM read the whole reply.

## 13 · Does an LLM see more than our features do?

**Go all the way: give the LLM the whole reply. Same result. So reframe: does the LLM fail the way we do, or is the answer just not in the text?**

*Walk the 4 steps*

- Predict: Qwen2.5-1.5B, open-source and small enough for a laptop. Two versions: as-is (frozen), and fine-tuned to predict deltas (LoRA, ~2 h on a laptop GPU).
- Capture: average the model’s hidden state over the reply’s tokens at layers 4, 8, …, 28 → 1,536 numbers per layer. (Skipped the first token: an “attention sink” ~300× larger that mostly tracks length.)
- Compare: can a simple linear formula recover each of 57 named features from those numbers? (Next slide.)
- Score: a linear classifier on the 1,536 numbers → AUROC.
- Data: 16,696 replies over 100 words from 3,999 posts; every delta winner plus up to 5 non-winners from the same post. Cross-validated by post.

*[Click] the table*

- With length and time left in: features 0.70, LLM 0.67. The LLM is worse than our handful of features.
- Removed: everything near chance. LLM 0.56 vs features 0.52, a little more but not meaningful. Fine-tuning adds +0.004 (interval includes 0).
- Reframe: since the LLM doesn’t win either, use it as a lens. What does it see in these replies, and is it what we see?

*If asked*

- AUROC: chance a random winner ranks above a random non-winner. Fine with imbalance (29% winners in this sample).
- “Removed”: compare within the same thread, and regress out length, time since post and reply depth.
- One fine-tuning fold only: ~2 h per fold; one fold gives 3,340 held-out replies, and all three are scored on the same ones.
- “Bigger model?” Possible, but the fine-tuned one also lands at ~0.57, and the label itself is noisy.

## 14 · Simple features are easy to find; complex ones are faint

**It doesn’t fail in exactly our way. It shares our simple features strongly, our complex ones only partly, and uses things we haven’t named.**

*How to read it*

- Row = named feature. Column = layer, early → late (28 layers; every 4th shown).
- Cell = R² of a linear probe: share of the feature recoverable from that layer. Darker = more. ▲ = best layer.

*Talking points*

- Simple (word length, “I”, “you”, negations, question marks): R² 0.83–0.96, best at layer 4. The model has these almost immediately.
- Complex (appeals to logic/emotion, politeness, toxicity, fallacies): 0.33–0.54, and the best layer varies (4 to 20). No single place.
- Time since post: 0.06. Not in the text, so not in the model. Sanity check that probes don’t find signal everywhere.

*Shares vs. doesn’t (the narrative)*

- Our 57 features explain 60% of the LLM’s own delta prediction (raw), 27% after removing length, time and thread. ~¾ of its controlled signal is unnamed.
- Where it overlaps, it agrees with us: features that raise the LLM’s score are the ones linked to winning (r = 0.91 across features).

*If asked*

- Complex features are scored by other models (politeness, toxicity, fallacy), so they’re noisy themselves, which caps R².
- Linear probes only; nonlinear ones might find more.
- This is raw data. The controlled version shows the same pattern with lower values.

## 15 · Do the LLM’s main directions line up with our named features?

**Flip it: start from the LLM’s own main axes of variation and ask how much of each we can name.**

*How it was made*

- PCA of the layer-20 representation (1,536 dims) over 16,696 replies. PC1 = direction replies differ most, and so on.
- Lines: correlation across replies between a feature and the PC score, |r| ≥ 0.2. Thicker = stronger; teal rises, purple falls.
- Big % = cross-validated R² of predicting the PC from all 57 features.

*Read the four*

- PC1 polite ↔ combative: politeness +0.39 vs impoliteness −0.41, negations −0.34.
- PC2 analytical ↔ personal: appeal to logic +0.49, word length +0.44 vs “I” −0.49, emotion −0.36.
- PC3 sourced ↔ fallacy-laden: cites a source +0.28 vs slippery slope −0.27, emotion −0.26.
- PC4 length & sentiment: only 29% nameable. Nameability drops as you go down.

*Key points*

- About half of each top direction is nameable (43–59%); the rest we have no name for.
- Its main axes are tone and style, not what wins. PC1–3 barely predict deltas (AUROC 0.53–0.54). The one that does a bit (0.57) is PC4, the length one. Length again.
- Scale: these 4 PCs are ~11% of all variance; all 57 features explain ~13% of an average dimension. Most of the representation is unnamed.

*Close (the big picture)*

- Length and timing set a strong baseline. Counted features, model-extracted features and a full LLM all fail to get much past it.
- Likely the task, not the tools: a delta is one person’s decision (their mood, how many replies they read, what they half-believed already). Much of that isn’t in the text.

*If asked*

- Controlled version: 26–39% explained instead of 29–59%.
- PC signs are arbitrary; the pole names are our interpretation.
- Fine-tuned model: its top direction at the last layer becomes length / word length / paragraphs / sources and predicts deltas at 0.65 raw. Fine-tuning pulls length back up.
