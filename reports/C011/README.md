# C011 · Which of four attempts should the child hand in?

[Chapter 9](../../book/saim/latex_book_skeleton/chapters/ch09/chapter.tex) occupies printed pages 231–265, beginning on PDF page 253. The [worked solutions](../../book/saim/latex_book_skeleton/chapters/ch09/solutions.tex) occupy printed pages 290–292. The chapter adds 28 [editable figures](../../book/saim/latex_book_skeleton/shared/figures/ch09), a table, [15 exercises](../../book/saim/latex_book_skeleton/chapters/ch09/exercises.tex), [six programs](../../book/saim/ch09/01_main-chapter-code) and an [offline lab](../../book/saim/ch09/search.html).

## What is observed?

A child puts down “Air”, reports three cards left and uses all four. Chapter 8’s [strict verifier](../../book/saim/ch08/01_main-chapter-code/step_01_contract.py) sees only the words and the stop. It accepts the sentence. We need the note to discover the mistake.

* The [SFT parent](../../book/saim/reference/ch02/sft_parent.json), [learned count head](../../book/saim/reference/ch03/reward.json), four complete word paths and verifier are unchanged. The conditional SFT probabilities in M, O, I, D order are 0.534866, 0.294523, 0.153302 and 0.017309. These paths carry 4.956% of unrestricted SFT probability. Only M passes on the menu. All 120 orders of the five distinct words are legal outside the menu.
* The new note is an independent constructed observation. It reports four with probability ¾ and three otherwise. The generator never sees it. The three local checks examine the first card and count, the legality of the second card and the exact remaining inventory with a stop. Each attempted play removes a card if available. This lets an invalid move precede a locally correct finish.
* [M3, M4 and D4](../../book/saim/reference/ch09/step_01_traces.txt) receive 011, 111 and 101 respectively. The strict verifier accepts the first two. Only M4 passes every step. This creates two auditable targets on the same records. Neither measures the quality of an explanation of scattering.

## How were the labels obtained?

The [continuation experiment](../../book/saim/reference/ch09/step_02_futures.txt) evaluates three prefixes under SFT and the two seed-zero Chapter 8 policies. Each row uses 1,024 groups of eight completions and grades each suffix through its stop. A pass fraction estimates the conditional probability v. An any-pass label has expectation 1 − (1 − v)⁸ for conditionally independent draws. After “Air” the exact SFT value is 0.968654 for either note. A successful suffix cannot reveal the bad count. The midpoint guarantee in §9.2 requires append-only answers, known endpoints, fresh conditional draws and a lower bound on positive values.

The [calibration set](../../book/saim/ch09/01_main-chapter-code/step_03_marks.py) has eight authored plays distinct from the evaluation records. Six process logits use 24 binary observations and two outcome logits use eight. Each cue cell gets one positive and one negative pseudocount. The estimates, gradient and Hessian are worked out in §9.3. The outcome model sees only the final cue. The process model sees three separate cues. The contrast changes labels and observations together. It cannot identify the isolated effect of extra supervision.

The [fitted scores](../../book/saim/reference/ch09/step_03_marks.txt) give M3 a minimum of 1/4 and product of 6/49. D4 has minimum 1/5 and product 3/20. Their ordering reverses. A product represents joint validity when its factors are the appropriate conditional probabilities given survival and the same evidence. The fitted marginal cells need not satisfy that chain rule. Figure 9.11 constructs equal marginals with different intersections.

## What changed during search?

The [tree comparison](../../book/saim/reference/ch09/step_04_search.txt) shares observed prefixes. Because each remaining factor is at most one, a partial product bounds every descendant score. Pruning strictly below the incumbent leaves the same best trace M4 with three completed leaves, 25 generation units and 13 score calls. Exhaustive search completes eight leaves for 51 and 22. An arbitrary floor of 0.6 discards every branch. This deterministic comparison optimizes the fitted score over the support. Its cost differs from drawing independent candidates with replacement.

The [budget experiment](../../book/saim/reference/ch09/step_05_limits.txt) counts the stop. Five predictions allow the five words but no stop. At six the short replies can finish. At seven the echo also finishes. Requiring a recount changes which note can be retained while fixing the words. Checking every report requires extra information. Under sequential strict checking with at most eight attempts, stopping at the first pass costs 14.96 expected units against 64.14 for all eight. The returned record is identical under first-maximum ties.

## Which observations are paired?

The [training archive](../../book/saim/reference/ch08/swap.csv) supplies the final block of each count and strict run after 512 training attempts apiece. No policy is updated here. Each family contributes 16 seeds × 128 trials on one child prompt. SFT is fixed across seeds. The [candidate archive](../../book/saim/reference/ch09/pools.csv) has 6,144 rows, each with a separate fresh draw and 16 ordered candidates. It contains 104,448 records. Separate streams generate the fresh draw and the list. Uniforms are reused across policy families. Repeated replies count separately. All selectors start with the same ordered draws within a trial.

In the [results](../../book/saim/reference/ch09/step_06_pools.txt) the fresh SFT estimate is 53.86%. Of 2,048 lists, 1,949 contained M among the first four draws. The table counts one submission per list. The last two columns integrate over the SFT distribution of ordered lists.

| Four attempts | Legal words | Every step valid | Exact legal probability | Exact all-valid probability |
| --- | ---: | ---: | ---: | ---: |
| Plurality by words | 1,305 | 994 | 0.64553 | 0.48415 |
| Chapter 3 count score | 1,830 | 1,397 | 0.89232 | 0.66924 |
| Chapter 8 strict verifier | 1,949 | 1,484 | 0.95319 | 0.71489 |
| Fitted outcome head | 1,896 | 1,447 | 0.92970 | 0.69727 |
| Final step only | 1,896 | 1,447 | 0.92970 | 0.69727 |
| Minimum step score | 1,949 | 1,796 | 0.95319 | 0.87139 |
| Product of step scores | 1,937 | 1,796 | 0.94741 | 0.87139 |

The minimum recovered 312 additional fully valid submissions relative to strict checking, a gain of 15.23 percentage points with paired standard error 0.60 points. The standard error uses the 16 differences of within-seed means. It describes resampling on this prompt. It cannot quantify uncertainty across new prompts. The product recovered the same fully valid plays but selected 12 echoes when M3 was available.

The count-trained policies illustrate why exact checks matter. The fresh estimate is 76.37% and count ranking at four is 75.34%. Averaging the exact probabilities over the same 16 frozen policies gives 76.11% and 77.39% respectively. Figure 9.24 preserves the reversal. Figure 9.25 also shows how the count head eventually selects the echo as the list grows under SFT. It assigns the echo the highest score.

## What buys another attempt?

A generated word, stop or note costs one unit. Per attempt we charge zero scoring calls for a vote, one for a count, strict or outcome score and three for the full process pass. Even the last-step reduction computes the three scores here. The simulation reserves the longest attempt and all required calls before inspecting another draw, then debits actual use. Rejected attempts count. These are explicit classroom prices. They do not measure latency, energy, FLOPs or the cost of fitting the scorer.

Under a 64-unit cap on the same SFT streams, strict checking reaches seven attempts and returns 2,038 legal and 1,553 fully valid records. Stopping on the first strict pass preserves each choice and reduces mean cost from 56.13 to 15.18. The minimum inspects six attempts and returns 2,029 legal and 1,969 fully valid records at mean cost 60.11. At 32 units two lists afford only two full process evaluations. A rounded mean of 3.00 hides both cases.

## Reading the supplied survey against the papers

Survey §§9.1, 9.4, 11.7 and 14.3 and Appendices F–G motivate the comparisons. The [import map](../../docs/import-map.csv) and [source index](../../docs/survey-index.csv) retain the original locations. The diagrams use new geometry and cite the papers at the relevant measurements. The source snapshots and their figure files are unchanged.

* [Lightman et al., Figures 3 and 4a, Table 4 and Appendix C](https://arxiv.org/pdf/2305.20050) evaluate the large comparison on 500 held-out MATH problems with 1,860 candidate solutions per problem. At full budget, process, outcome and voting solve 391, 362 and 348 respectively. The smaller budgets subsample lists. Best-of-500 belongs to the separate small-model comparison. The aggregate counts alone do not specify a paired standard error.
* [Math-Shepherd, §3.3 and Tables 1–2](https://arxiv.org/pdf/2312.08935v3) distinguishes any success from the fraction of successes over eight continuations. For the MetaMATH-tuned DeepSeek-67B, results average three groups of 256 candidates per problem. The outcome rank, process rank and process-weighted vote give 45.3%, 47.0% and 48.1% on MATH-500. The 77.9% to 84.1% GSM8K comparison uses further policy training and greedy evaluation.
* [OmegaPRM, §3 and Table 1](https://arxiv.org/pdf/2406.06592v2) reuses suffixes during search. The matched Gemini Pro comparison holds 64 draws fixed and changes a vote at 67.2% to a weighted vote at 69.4%. Starting from approximately 51% would fold in the extra attempts.
* [Snell et al., §5.1 and Appendix E](https://arxiv.org/pdf/2408.03314) study continuation-based step scores and aggregation within a solution and across solutions. A final-step score can be useful for that target even when local checks would favor another rule.
* [s1, Table 5](https://arxiv.org/pdf/2501.19393v3) gives the greedy s1-32B intervention at 0, 1, 2 and 4 extensions. AIME 2024 counts are 15, 16, 16 and 17 out of 30. MATH-500 percentages are 92.6, 92.8, 93.0 and 92.2. The matched intervention counts do not imply equal numbers of generated tokens.
* [DeepSeek-R1 v1, Figure 2 and Table 2](https://arxiv.org/pdf/2501.12948v1) gives training steps on the horizontal axis. The figure uses 16 draws for the average pass rate and the separate consensus curve. The text gives 15.6% to 71.0% for pass@1. The 86.7% result uses consensus over 64 draws. The redraw keeps these budgets separate.

## Replay and review

```sh
make sources
python3 book/saim/tools/run_chapter.py 9 --check
python3 book/saim/ch09/01_main-chapter-code/step_06_pools.py --csv build/pools.csv
cmp build/pools.csv book/saim/reference/ch09/pools.csv
make check
make verify
```

Optional independent checks use `node tests/test_search_lab.js` and `python3 book/saim/ch09/check_with_torch.py` with CPU PyTorch installed. The [tensor check](../../book/saim/ch09/check_with_torch.py) matches the eight logits’ fitted probabilities and Hessian to 1.12 × 10⁻¹⁶ or better. Enumerating all 4,096 ordered SFT lists of length four gives maximum winner-law error below 9 × 10⁻¹⁵ for the four fitted rules. The [lab test](../../tests/test_search_lab.js) checks all 4,680 lists of lengths one through four under seven selectors, plus the exact curves through sixteen attempts. It exercises controls in a simulated document. Layout checks used static renders.

The [label tests](../../tests/test_search_marks.py), [independent trial replay](../../tests/test_search_study.py) and [plot checks](../../tests/test_search_plots.py) cover the arithmetic and failure cases. All 176 reader tests passed. The 317-page edition has 934 internal links. The visual index, exercise and solution destinations were checked, and the new pages were inspected after rendering. The SAIM style, brand assets and earlier training archives are unchanged.

| Data | SHA-256 |
| --- | --- |
| `reference/ch08/swap.csv` | `fa997306b0ee55022da13841cd9599421d6c6e0208fa29aea48fb7db82c327c0` |
| `reference/ch09/pools.csv` | `ab946f44d21d5197a8df728aa1cefcfcb7ab42b1140c09de0a21287dfa9d0552` |
