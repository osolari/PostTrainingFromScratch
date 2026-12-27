# C005 · Learning a reward function

The [chapter](../../book/saim/latex_book_skeleton/chapters/ch03/chapter.tex) begins on PDF page 61. Printed pages 47–75 include six sections and fifteen exercises. Their [solutions](../../book/saim/latex_book_skeleton/chapters/ch03/solutions.tex) are on printed pages 82–84. The [18 figures](../../book/saim/latex_book_skeleton/shared/figures/ch03) are editable vector drawings. The [offline exercise](../../book/saim/ch03/selection.html) covers the four-reply experiment in §3.6.

## What was inherited

The [six new programs](../../book/saim/ch03/01_main-chapter-code) import the existing tokenizer, scoring function, sampler and supervised update. Step 1 reads the [Chapter 2 SFT checkpoint](../../book/saim/reference/ch02/sft_parent.json) and checks step four, format, indices, shape and finite entries. That file remains unchanged. The word vocabulary, audience tags and 288 generator weights are the same as in Chapter 2. The reward model is a separate two-coordinate linear head on terminal cue counts. The [saved fit](../../book/saim/reference/ch03/reward.json) includes the original ordered training pairs, win, loss and tie counts, feature order, tie rule, initialization and step count.

## Source and mathematical review

- Survey §§2.3 and 5.2 give the Bradley–Terry model and the comparison objective. At fixed unit temperature, additive shifts are invisible within each connected component. Scaling a gap changes its probability. The book distinguishes identifiability from existence of a finite maximum. See [Bradley and Terry](https://doi.org/10.1093/biomet/39.3-4.324), [Luce](https://books.google.com/books?id=c519AAAAMAAJ) and [Plackett](https://doi.org/10.2307/2346567). The ordered likelihood follows from exponential arrival times. The three implied binary comparisons on a strict ranking are dependent.
- Survey §3 and Appendix F motivate separating training inputs from evaluation and the roles of the models. For [InstructGPT §§3.2, 3.5 and Table 6](https://arxiv.org/pdf/2203.02155), 33,207 counts reward-training prompts, including 6,623 from labelers and 26,584 from customers. The paper groups comparisons from the same ranked set. The tiny lab uses supplied pair counts, with no assumed underlying complete rankings.
- Survey Appendix E.3 supplies the scores 1.2 and −0.4. Their sigmoid probability is 0.832018 and the winning left derivative is −0.167982. A simultaneous reversal of order and label preserves the loss. Reversing only the judgment raises the loss by 1.6. The fitted sky probability is separately 0.75.
- Survey §8.4 motivates best-of-N sampling and filtered SFT. We derive the finite score-level law with ties, prove the KL bound using interval averaging and distinguish this divergence from the cost of restricting the original proposal. See [Beirami et al.](https://proceedings.mlr.press/v267/beirami25a.html). At N = 5 the actual menu KL is about 0.54673 nats and the bound is 0.80944. The external example in [Gao et al. §3.2 and Fig. 2a](https://proceedings.mlr.press/v202/gao23h/gao23h.pdf) uses a separate model as its evaluator. The chapter measures exact recovery of a designated text.
- The original survey ZIP, template sources and historical verifier are unchanged. The [import notes](../../docs/IMPORT.md) describe the adaptations.

## Evidence and failure cases

For each tag, M is the sky demonstration, O the alternative explanation and I the ice sentence. D repeats the opening cue of M once. All votes in the [training and audit records](../../book/saim/reference/ch03) are constructed. Each tag has M/O counts 3–1 with one tie, M/I counts 6–1 and O/I counts 2–1. This gives 28 decisive judgments and two ties. The unit-temperature fit gives coefficients log 6 and log 2. The training accuracy of 22/28 depends on the decisive counts. Every training majority was stored on the left, so accuracy alone cannot rule out a positional shortcut. Each answer is scored separately with no position feature.

The [audit](../../book/saim/reference/ch03/step_05_audit.txt) tests rewording, an unseen prompt family and an unseen repeated answer. Only the reader tag and answer enter the scorer. The ice and repetition errors therefore have different causes. The guarded rule was designed to expose extrapolation after seeing this failure. Human preference quality and out-of-domain performance remain unmeasured.

| Proposal and score | Success at one draw | Best integer budget | Success at that budget | Success at 64 |
| --- | ---: | ---: | ---: | ---: |
| Four strings, fitted count | 0.534866 | 5 | 0.898390 | 0.327111 |
| Full vocabulary with seven predictions, fitted count | 0.026509 | 10 | 0.091273 | 0.019257 |

Both use the same original policy, keep repeated samples and select the first maximum. Success means returning exactly M. The menu has only 0.04956256 of the original mass and is sampled conditionally. In the unrestricted vocabulary experiment a stopped empty text is valid and a cut is ineligible. A pool without a complete reply counts as a miss. The [final transcript](../../book/saim/reference/ch03/step_06_select.txt) reports analytical probabilities separately from 128 seeded pools per tag with shared seeds across tags and budgets. The full calculation merges paths by previous word and capped strength. An independent test propagates uncapped cue counts and sums over winning positions.

For the filtered update, four five-draw pools per tag from the menu use seed zero. Both filters accept eight winners. The count scorer admits D once and the guarded scorer never does. One token-mean step of size one trains distinct copies on 49 and 48 targets respectively. The child D/M likelihood ratio rises from 0.032361 to 0.034283 and 0.032507. An independent normalizer calculation checks the smaller rise. The original policy and count head are retained for subsequent chapters.

## Verification

1. Run `make sources` and `python3 book/saim/tools/run_chapter.py 3 --check`. The six reviewed transcripts are available beside the frozen head. `python3 book/saim/tools/sync_listings.py` checks 38 mirrored files, including both checkpoints.
2. `make check` and `make verify` pass 62 tests including [15 reward tests](../../tests/test_reward.py). The extracted cumulative lab runs all 18 programs. The extracted Overleaf archive reproduces all six Chapter 3 transcripts and includes both data files. Rebuilding the scorer from the lab produces the same bytes on this machine.
3. The optional float64 [PyTorch check](../../book/saim/ch03/check_with_torch.py) expands the 28 decisions individually. Maximum absolute differences are 1.11 × 10⁻¹⁶ across losses, gradients and Hessians, and 4.44 × 10⁻¹⁶ across the Newton iterates.
4. The three Node checks pass. [Selection tests](../../tests/test_selection.js) compare both tags, both rules and budgets 1–64 with Python and an independent recursion. The controls were tested with a simulated document. Static previews covered 320, 390, 760 and 1050 pixels. Live browser behavior was not verified.
5. The 100-page PDF builds locally with the original SAIM style. The rendered pages, visual index, data plots, code breaks and solutions were inspected. All 322 internal links resolve. Every exercise links to its solution and back. No external upload was made.
