# C015 · Editorial review of the twelve-chapter draft

The review covered the preface and introduction, all 72 sections in reading order, the 180 exercises and their worked solutions, the figures and the code that supplies the numerical examples. The revised edition has 439 PDF pages. The two new pages precede the visual index, so the printed chapter and solution page numbers are unchanged.

| Chapter notes | Central question | Evidence checked |
| --- | --- | --- |
| [1–4 · Counts, SFT, rewards and control](chapters-01-04.md) | Which distributions can the original model represent? | Reconstructed weights, exact stopped paths, selected replies and the constrained optimum |
| [5–8 · PPO, DPO, group estimators and verifiers](chapters-05-08.md) | What changes when we reuse a batch, omit a comparison or replace the reward? | Clipping counterexample, graph identification, ordered groups and matched training runs |
| [9–12 · Search, feedback, the pipeline and evaluation](chapters-09-12.md) | Which answers were available, which taught the student and which reached the reader? | Candidate lists, training edits, teacher fit, student checkpoints and paired outcomes |

## One checkpoint, three probabilities

[Figures I.6 and I.7](../../book/saim/latex_book_skeleton/chapters/00-experiment.tex) on pages xiv–xv trace which weights and which observations each chapter inherits. The first demonstration in Chapter 1 is an experiment. Chapter 2 goes back to the counts and takes four balanced steps. The main PPO and DPO comparisons each start at this supervised policy. Chapter 10 restores all 288 entries to train on edited replies. Chapter 11 constrains its students to change the opening distribution.

For the child, the probability of the complete plain sentence, including its stop, is 0.026509 under the [supervised checkpoint](../../book/saim/reference/ch02/sft_parent.json). The four replies together have probability 0.049563. The [conditional reference](../../book/saim/reference/ch04/control.json) assigns the plain reply 0.534866. Further conditioning on the opening “Air” gives 0.968654. All three numbers use the same weights. Figure 4.13 prices the restriction to the menu at 3.00452 nats in the forward divergence from a menu policy to the full model.

A change of denominator also matters in [Figure 10.7](../../book/saim/latex_book_skeleton/shared/figures/ch10/odds.tex). With the edited targets the plain sentence gains probability across all strings, from 0.03053397 to 0.03054033. Its share of the four replies falls from 0.56180082 to 0.56161449. Both fits start from Chapter 2. The edited batch has 35 fewer next-token targets.

## Which optimizers can reach the answer?

For a fixed reader, the ratio of the echo probability to the matching sentence probability equals the probability of repeating the first word. Finite bigram logits make this ratio strictly less than one. [Proposition 4.1](../../book/saim/latex_book_skeleton/chapters/ch04/sections/02-scores.tex) proves the converse by constructing the repeat transition and three starting logits. It applies to one tag and a strictly positive four-reply law.

- In [Section 4.5](../../book/saim/latex_book_skeleton/chapters/ch04/sections/05-gibbs.tex) the count optimum at β = 0.5 needs a repeat ratio above one. The gap between the unconstrained optimum and the bigram supremum is about 0.001411 reward units. No finite bigram attains the limiting tie.
- In [Section 6.2](../../book/saim/latex_book_skeleton/chapters/ch06/sections/02-edges.tex) all compared replies share the remaining mass after the echo takes a fraction t. If the matching reply receives fraction c of this remainder, the condition is t < c/(1+c). At β = 1 the boundary is about 44.82%. Both 2% and 60% fit every decisive vote fraction. Only 2% is feasible for the original model. Both are feasible for the tree. The [lab](../../book/saim/ch06/coverage.html) recomputes the boundary when β changes.
- In [Section 12.5](../../book/saim/latex_book_skeleton/chapters/ch12/sections/05-transfer.tex) each final student preserves the conditional echo split. Its child menu can therefore be recovered with three first-word offsets alone. Whether the second reader inherits those offsets remains a separate choice.

## Notation and exposure

| Quantity | Reading convention |
| --- | --- |
| P, T and Δₘ | Plain and technical texts stay in that order in the log margin. Subtract the student margin from the child margin. |
| M, O, I, D | In Chapter 3, M matches the reader and D repeats its first word. In the Chapter 12 audience test the four strings stay fixed. The physics student’s target is O and the echo still begins “Air Air”. |
| q, b, p and s | The supervised menu reference, the batch-generating policy and the current policy serve different roles. The revised reference s enters after the feedback step. A time-indexed state denotes a prefix. |
| x, ω and h | The prompt, vector of opening probabilities and probability of opening with “Air” are distinct. The card inventory uses a remaining count. |
| Coverage and selection | Coverage asks whether the list contains a correct answer. Selected accuracy asks whether the returned answer is correct. The difference measures selection failures when the output is restricted to the list. |

Ice was in the original three-sentence corpus. It was absent from the Chapter 2 supervised targets. It later appeared in 343 of 2,048 [Chapter 10 training drafts](../../book/saim/reference/ch09/pools.csv) and survived the edits. The final topic experiment fits one coefficient on a request also included in the four-request average. This measures a change in behavior on known material. It supplies no estimate of generalization to a fresh topic.

## Figures and evidence

The review revised 41 existing numbered figures across the introduction and all twelve chapters and added two. The [methods map](../../book/saim/latex_book_skeleton/shared/figures/post-training-map.tex) now traces scored pairs back to preference records. Figure 5.12 marks where the true gain changes sign inside a clipping plateau. Figure 8.16 follows actual draws that cross a decision threshold. Figure 11.19 shows both orders of changing a student's initial policy.

In [Figure 12.14](../../book/saim/latex_book_skeleton/shared/figures/ch12/hump.tex), the count winner of four peaks at an opening probability of about 0.694. Direct RL spans 0.7947–0.8332 and filtering spans 0.8603–0.8736 across sixteen seeds. Both ranges lie on the descending side. This explains why the single-draw advantage of 4.76 percentage points reverses to a deficit of 0.48 points for that selector. These comparisons hold the child prompt and grading rule fixed. The seeds measure training variability on this one prompt.

## Verification and scope

- The [six new continuity tests](../../tests/test_chapter_continuity.py) use saved records without importing a trainer. They include the unreachable policy, a limit approached from the feasible side, 256 matched rows per optimizer replay, the revision gradient from transition counts and the location of all 32 final policies on the selection curve.
- The 72 programs reproduced the reviewed transcripts. All 248 Python tests passed. The twelve independent tensor checks and twelve offline lab checks passed. The JavaScript checks use simulated controls. Live browser layout remains unverified.
- The final PDF has 286 figures, 22 tables and 56 references. All 1,299 internal links resolve. Every exercise links to the matching solution page and back. The page review included rendered layouts, figure labels and the five pages changed in the final proof.
- The SAIM template files, source archives, training programs, original verifier, transcripts, judges and trained checkpoints are unchanged. The source reviews in the chapter reports remain the basis for discussion of published studies. Retraining external models, collecting human preferences and clearing publication rights remain outside the scope of this review.

The companion archive passed a fresh replay. The Overleaf archive compiled after extraction with no layout or reference warnings. All 191 companion files and 583 Overleaf files matched their sources byte for byte.

Use [the reader guide](../../book/saim/README_COMPANION_CODE.md) to replay individual chapters. Run `make check` for the full Python suite and `make verify` to build the edition, test the companion and compile the source archives in fresh directories.
