# C012 · Which mistakes can the next judge see?

[Chapter 10](../../book/saim/latex_book_skeleton/chapters/ch10/chapter.tex) occupies printed pages 266–300, beginning on PDF page 290. Its [worked solutions](../../book/saim/latex_book_skeleton/chapters/ch10/solutions.tex) occupy printed pages 328–330. It adds 32 [editable figures](../../book/saim/latex_book_skeleton/shared/figures/ch10), two tables, [15 exercises](../../book/saim/latex_book_skeleton/chapters/ch10/exercises.tex), [six programs](../../book/saim/ch10/01_main-chapter-code) and an [offline lab](../../book/saim/ch10/judge.html). The [source audit](SOURCES.md) separates the original experiments from the supplied survey’s examples and the new sky measurements.

## What went into the training record?

[Chapter 9’s pools](../../book/saim/reference/ch09/pools.csv) remain unchanged. The SFT, count and strict families each have 16 seeds and 128 trials per seed. Count and strict refer to the Chapter 8 policies after 512 training attempts per seed. The trial identity is the family, seed and trial number. A draw also needs its original one-based position. A repeated string is a legitimate observation.

* Only SFT trials 0–63 enter the new fits. The first two draws of each of 1,024 lists supply 2,048 drafts. Ignore the note when comparing the words. In 397 cases the word strings are identical. The remaining 627 occurrences cover MO, MI, MD, OI, OD and ID respectively 300, 192, 15, 102, 9 and 9 times. The [first transcript](../../book/saim/reference/ch10/step_01_records.txt) includes the histogram and reversible identity mapping.
* Reserve trials 64–127 of all three families for the audit. Every rule sees the same first four draws on a given list. These are held lists from one familiar prompt with the same four answers. There is no held-out prompt or unseen reply. No fresh column, verifier verdict or inventory note enters the preference fit.
* The [ballot file](../../book/saim/reference/ch10/judges.json) contains the exact input messages and complete responses of two Codex model calls made during authoring in separate contexts without prior chapter content. Each batch contains all six distinct comparisons, followed by a requested critique and deletion-only edit of D. The order of pairs stays fixed and the presentation within each pair reverses. The model received no note, earlier label or verifier output. It did see a repeated draft named in the prompt. The critique instruction itself could influence the votes. Both calls used the same model family. We cannot estimate independence, uncertainty across model families or a fresh deployment’s response probabilities from two calls. A pinned checkpoint, sampling controls and token probabilities were unavailable.
* The letters were `A B B A A B` and `B A A B B A`. Mapping to identities gives M above D above O above I in both batches. Each output edits the doubled opening to M. The second transcript converts quotation marks to straight quotes for the printed listing. The original records retain the punctuation. The offline replay calls no external service.

The majority choices agree with the three authored Chapter 3 child majorities. The individual decisive-vote agreement is 11/14. A half credit for the one tie gives 11.5/15. The original labels were constructed. No new human evaluations of the sky answers were collected. The [published comparison on human-labeled summary pairs](SOURCES.md#what-the-judge-tests-measure) supplies a distinct external check.

## How much did the edit change?

The [revision experiment](../../book/saim/reference/ch10/step_02_revise.txt) uses two copies of the saved [Chapter 2 parent](../../book/saim/reference/ch02/sft_parent.json). One receives the original drafts, the other the first call’s edit on all 35 matching drafts. Both take one full-batch masked step on the 288 shared entries, at rate one with a mean over assistant targets including the stop. Editing removes exactly 35 Air-to-Air transitions. The denominator changes from 12,323 to 12,288. The two copies receive the same number of answers.

The path ratio D/M equals the probability of predicting Air after Air under the child cue. Editing decreases it from 0.031726 to 0.031489 relative to the draft copy. The probability of M conditional on the four-reply menu also decreases slightly, from 0.561801 to 0.561614. The other menu entries and the unrestricted mass can move too. The change from the parent includes the effect of training again on the restricted drafts. The ice sentence is passed through unchanged. This targeted edit tests removal of an extra word. It offers no direct evidence of better explanations or safer language.

## How were the votes used?

Appendix E.7 of the survey supplies the forward coworker log probabilities −0.3 and −1.5. The [judge program](../../book/saim/reference/ch10/step_03_judge.txt) preserves the 0.036052 probability on all other tokens. Conditioning on A or B gives 0.768525 for A. The reverse numbers −1.0 and −0.6 are illustrative. After mapping the reverse answer to the original candidate, averaging probabilities gives 0.6836. Removing a constant first-slot bonus in log odds gives 0.6900. The separate position-sensitive sky judge starts with the original count head and a planted 0.4 first-slot bonus.

The recorded categorical ballots are smoothed once per edge. Each tie contributes one half and each side receives one additional half vote. Two consistent choices therefore assign the winner 5/6. The training frequencies weight this target in the loss. They do not create additional responses from the judge. The three edges M over D, D over O and M over O already contradict an additive score representation. The first two imply odds of 25 to 1 on the third, whose recorded target odds are 5 to 1.

The [matched fits](../../book/saim/reference/ch10/step_04_fit.txt) use four free centered reward scores or four free policy logits and the same six soft targets. The reference is the revised checkpoint restricted to the four replies. The pair frequencies come from the original SFT generator. No new pairs are drawn from the edited policy. Both routes run 4,096 full gradient steps at rate 3 and β = 1. The reward route solves the regularized distributional control problem exactly. It does not add an approximate PPO run.

| Policy or change | P(M) | P(D) |
| --- | ---: | ---: |
| Original SFT menu | 0.534866 | 0.017309 |
| Revised supervised menu | 0.561614 | 0.017685 |
| Fitted reward and exact control | 0.855313 | 0.011850 |
| Direct preference fit | 0.855313 | 0.011850 |
| Same ballots, uniform comparison weights | 0.894844 | 0.011281 |
| Same reward, unedited draft reference | 0.855364 | 0.011940 |
| Same reward, original SFT reference | 0.842881 | 0.012001 |
| Chapter 3 count reward, revised reference | 0.715660 | 0.135212 |

These are exact menu probabilities under the fitted policies. The equality of the two training routes holds at every full step with direct rate η/β² when the reward fit uses rate η. The proof uses the null direction of the incidence matrix. It does not carry over automatically to a constrained model or another optimizer.

## What does repeated self-judgment do?

The [round experiment](../../book/saim/reference/ch10/step_05_rounds.txt) resets to the SFT menu q. The fixed judge uses Chapter 3’s count reward r. The constructed self judge adds log(pₜ/q) to r. In each of four rounds, freeze the judge and reference, integrate all 16 ordered pairs under the previous policy and use the exact soft DPO solution at β = 2. The endpoint comparison isolates the feedback term for this construction. No fresh language model calls supply these scores.

The echo overtakes M once the accumulated reward coefficient exceeds 1.91477. The fixed judge reaches that point in round four and the self judge in round three. For the self path, the probability of a legal reply peaks at 0.678484 in round two and falls to 0.020870 by round four. The judge’s probability for D against M rises from 0.857143 to 0.999885. By the end, two independent draws have the same words with probability 0.958864.

Logistic SPIN uses a different source of supervision, an explicit mixture of 75% demonstration and 25% original SFT distribution. It reaches P(M) = 0.871028 after four rounds at scale 2. The mixture ensures positive support. The log-odds error multiplier 1 − 1/λ gives contraction only at positive constant λ above 1/2. The transcript tests exact convergence in one step at 1, a cycle at 1/2 and divergence at 0.4. A pure single demonstration has a boundary optimum. These are mathematical controls with different target information.

## What did selection conceal?

The [audit](../../book/saim/reference/ch10/audit.csv) keeps 12,288 decisions on 3,072 reserved lists, each with a draw index and the original trace. The [summary](../../book/saim/reference/ch10/step_06_audit.txt) gives returns under first draw, count ranker, AI wins and fitted reward. Ties return the first occurrence. The AI win ranking and fitted reward order every reply identically.

| Generator, 1,024 lists each | Any pass | First draw | Count rank | Fitted rank | All checks after fitted rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT | 973 | 533 | 909 | 973 | 742 |
| Count-trained | 1,019 | 780 | 777 | 1,019 | 767 |
| Strict-trained | 1,021 | 834 | 957 | 1,021 | 769 |

On the 491 SFT audit pairs with exactly one M, the constructed count judge misses the same 16 in both orders. The empirical correlation of the two error indicators is one. In the four-way selection audit the winning words do not reveal the note. For any selector blind to independently sampled notes, expected full validity is three quarters of its word success. The separate position, padding and ownership coefficients are planted diagnostics. They are not estimates of biases in the recorded AI responses.

## Replay and checks

```sh
make sources
python3 book/saim/tools/run_chapter.py 10 --check
python3 book/saim/ch10/01_main-chapter-code/step_06_audit.py --csv build/audit.csv --rounds build/rounds.csv
cmp build/audit.csv book/saim/reference/ch10/audit.csv
cmp build/rounds.csv book/saim/reference/ch10/rounds.csv
make check
make verify
```

The [records](../../tests/test_feedback_records.py), [fits](../../tests/test_feedback_fit.py), [rounds](../../tests/test_feedback_rounds.py) and [figures](../../tests/test_feedback_plots.py) have independent checks. The 208 reader tests pass. The optional [tensor comparison](../../book/saim/ch10/check_with_torch.py) reconstructs both fits with a separate CPU float64 Newton solver. It checks two weightings at β = 0.5, 1 and 2. All policy errors are below 8 × 10⁻¹⁶. The [lab test](../../tests/test_judge_lab.js) covers all six pairs, reversal, 61 position bonuses and the round plots. Controls were tested in a simulated document and static layouts inspected at four widths. The final reading edition has 1,042 internal links, including two-way exercise navigation. The new pages, section breaks, visual index and reference pages were checked after rendering.

| File under `book/saim/reference/` | SHA-256 |
| --- | --- |
| `ch09/pools.csv` | `ab946f44d21d5197a8df728aa1cefcfcb7ab42b1140c09de0a21287dfa9d0552` |
| `ch10/judges.json` | `62ba95eb1bb7bb6b37d4313266604e42693c4c0bb9172d148c4ead5845dfa030` |
| `ch10/audit.csv` | `c137e0544047fb395362773c08dbbc3d1a65e1ea02149868d7ed3779f82eac33` |
| `ch10/rounds.csv` | `bb47708fbe81763d186e5b12f1d9a03cdef29ceeccb35a5c4d6503d77150f604` |
