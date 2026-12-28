# C004 · Supervised fine-tuning from scratch

The [chapter](../../book/saim/latex_book_skeleton/chapters/ch02/chapter.tex) occupies printed pages 21–46, with [solutions](../../book/saim/latex_book_skeleton/chapters/ch02/solutions.tex) on pages 50–52. The opening is PDF page 34. All twelve figures are [editable TeX drawings](../../book/saim/latex_book_skeleton/shared/figures/ch02). The [programs](../../book/saim/ch02/01_main-chapter-code) use the Chapter 1 count model. The [transcripts](../../book/saim/reference/ch02) and saved policy accompany the chapter.

## From the survey to the experiment

The survey's §4 (`sections/03_sft.tex`) and Appendix E.2 (`sections/appendix_e.tex`) supply the masked likelihood, Paris illustration, adaptation methods and data questions. The original archives are unchanged.

- The teacher's supplied probability for “Paris” is 0.42. Its negative log is about 0.867501 nats and its logit derivative is −0.58. The word is absent from the tiny vocabulary. That example is a calculation with a given probability.
- Figures 2.1–2.4 follow a complete reply, an intentional short answer and a document cut after the identical fourth word. The last available input in a cut document supplies no evidence for a stop. A padded input has no target. A cut before serialization is undetectable without upstream metadata.
- Figures 2.5–2.6 compare equal weight per target and equal weight per record. For six and five predictions the two derivatives for the “light → around” weight are (2p−1)/11 and (11p−5)/60. They have opposite signs precisely on (5/11, 1/2). At the original 17/32 they are both positive. The program varies just one weight to reach 0.48. The covariance identity in Proposition 2.1 uses uniform weights on records, with no degrees-of-freedom correction.
- Figure 2.7 compares the same evaluations at each step. Both ice probes score a single familiar string. They share a topic and cannot measure between-topic variation. Rewording the question leaves every weight unchanged because the encoder sees only the audience tag and previous word.
- Figures 2.8–2.10 separate branch rank, merge arithmetic, first-step direction and exchange symmetry. The initial table has rank 14 in the chosen coordinates. Adding a rank-one branch gives rank at most 15. The two unit input directions were deliberately chosen to isolate the role of symmetry. Their performance gives no general ordering of full tuning and LoRA.
- Figures 2.11–2.12 show what the matched data schedules test and how to retain a common starting policy. The [saved policy](../../book/saim/reference/ch02/sft_parent.json) uses the balanced full update to avoid presupposing an adapter direction. Its training loss is higher than that of the contrast adapter.

## What was measured

All rows start from Chapter 1's 288 smoothed log counts and zero audience weights. Each trained row uses four gradient steps of size one with two six-target demonstrations per step, including the end markers. The batch loss is the supervised token mean. The balanced batch contains the original child/plain and student/technical assignments. The evaluation always uses those assignments and scores the same ice continuation for both readers. The margins are plain minus technical log probability, in nats. Losses are nats per target.

| Run | Child margin | Student margin | Sky loss | Ice loss |
| --- | ---: | ---: | ---: | ---: |
| Count model | 0.0000 | 0.0000 | 0.74805 | 0.74805 |
| Full, balanced | +0.5967 | −0.5967 | 0.60504 | 0.81331 |
| Rank one, contrast, scale 2 | +2.8561 | −2.8561 | 0.56555 | 0.79548 |
| Rank one, common, scale 2 | 0.0000 | 0.0000 | 0.66532 | 0.89550 |
| Rank one, contrast, scale 1 | +0.6949 | −0.6949 | 0.69348 | 0.75101 |
| Full, child twice | +2.2804 | +1.2225 | 0.63059 | 0.82062 |
| Full, labels swapped | −0.5967 | +0.5967 | 0.70449 | 0.81331 |
| Full, prompts reworded | +0.5967 | −0.5967 | 0.60504 | 0.81331 |

The budget matches 48 supervised targets and four updates. The number of trainable scalars differs. The first effective adapter step scales with the square of the branch multiplier, so matching nominal learning rates need not match step lengths. The two sampled texts in §2.4 use a shared stream with seed zero for illustration. The measurements above score whole paths exactly.

## Checks against primary papers

The survey's forward expression includes α/r while its merge omits that factor. Section 2.5 keeps it in both places and verifies every logit again after a nonzero update. At width 12,288 and rank eight, 96 copies of one square projection require 18,874,368 trainable entries. Four projections per layer at the same rank would require 75,497,472. [LoRA §§4.1, 7.1 and Table 5](https://arxiv.org/pdf/2106.09685v2#page=10) hold the budget fixed in the four-projection experiment by reducing the rank to two. The [QLoRA §3](https://arxiv.org/pdf/2305.14314) calculation separates the frozen quantized base, scale storage and optimizer paging. The lab does not quantize weights.

Section 2.6 distinguishes the held-out task clusters in [FLAN §§2–3](https://arxiv.org/pdf/2109.01652), the distribution across prompts in [T0 §§3 and 5](https://arxiv.org/pdf/2110.08207), and the 7B ablations from the 65B headline experiment in [LIMA §5](https://arxiv.org/pdf/2305.11206). These are external results. They do not establish a universal dataset size.

## Reproduction and review

1. Run `make sources`, then `python3 book/saim/tools/run_chapter.py 2 --check`. The reviewed transcripts agree. The [test suite](../../tests/test_sft.py) checks masks, missing targets, unequal accumulation, reversal of the derivative sign, replay, invalid checkpoints, finite differences for 34 factors, merge scaling and the common parent against four Chapter 1 updates at learning rate 1/6.
2. Run `make check` and `make verify`. All 47 tests pass. The 24 publication copies match the original programs and transcripts. The cumulative lab runs from its own extraction. All six Chapter 2 programs also reproduce their transcripts from the extracted Overleaf package. The stored checkpoint and the one regenerated from the extracted lab match byte for byte on this machine.
3. Optional CPU check with `python3 book/saim/ch02/check_with_torch.py` in a PyTorch environment. Float64 automatic differentiation gave maximum absolute error below 5 × 10⁻¹⁶ for the tested gradients and training paths. The audit also checks the base and merged ranks.
4. Run `node tests/test_masks.js` and `node tests/test_sky.js`. Both exercises agree with Python. The mask exercise checks accepted, rejected and restored displays under both reductions. Static previews covered four widths. A live browser was unavailable.
5. The 67-page PDF compiled locally from the book and a fresh source extraction. Page review included the contents, visual index, new figures, transcripts and solutions. All 225 internal links resolved, including the forward and return links for each exercise. No hosted Overleaf upload was made.
