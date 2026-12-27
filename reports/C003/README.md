# C003 · Mathematical and visual review

The reading edition covers the preface, technical introduction, Chapter 1 and its fifteen exercises and solutions. The remaining eleven chapters are planned. The [chapter guide](../../book/saim/latex_book_skeleton/authoring/CHAPTER_PRODUCTION_BLUEPRINT.md) now sets the same standard of evidence for the remaining chapters.

## How to read the revised map

Figure I.1 on printed page iv and Figure 1 on page 8 of the revised survey use [one editable drawing](../../book/saim/latex_book_skeleton/shared/figures/post-training-map.tex). The original taxonomy helped identify the source of a training signal. A tree made some reusable components look exclusive to one branch. In the new figure, follow a data record until a procedure either returns a response or changes weights. The five numbers retain the survey's order. A single system can use several routes.

| Question | Correction and primary evidence |
| --- | --- |
| Who supplies the record? | [Constitutional AI](https://arxiv.org/abs/2212.08073) constructs revisions and judgments. [Self-rewarding models](https://arxiv.org/abs/2401.10020) can label pairs for DPO. [SPIN](https://arxiv.org/abs/2401.01335) contrasts a reference demonstration with a previous policy's response. The earlier policy need not act as a judge. |
| What can a pair teach? | [InstructGPT](https://arxiv.org/abs/2203.02155) uses rankings to fit a separate reward model. [DPO](https://arxiv.org/abs/2305.18290) differentiates through the policy log ratios. At initialization against an identical reference, its update is proportional to the difference of the two response gradients. [KTO](https://proceedings.mlr.press/v235/ethayarajh24a.html) can use individual labels. |
| What happens to checked responses? | [STaR](https://arxiv.org/abs/2203.14465) selects traces before supervised fitting. [ReST](https://arxiv.org/abs/2308.08998) uses a learned scorer in its translation study and compares several offline objectives. Figure I.1 shows its imitation option. [Best-of-N](https://proceedings.mlr.press/v202/gao23h.html) can select a response with all weights fixed. |
| Is the reward source part of the optimizer? | [DeepSeekMath](https://arxiv.org/abs/2402.03300) uses learned rewards with GRPO. [R1-Zero](https://arxiv.org/abs/2501.12948v1) uses accuracy and format rewards. [RLOO](https://arxiv.org/abs/2402.14740) subtracts a baseline computed from the other responses. The independence argument in the book does not extend to clipping or random group normalization. |
| What else can vary? | [Process supervision](https://arxiv.org/abs/2305.20050) changes the granularity of the feedback. [LoRA](https://arxiv.org/abs/2106.09685) restricts trainable directions. [QLoRA](https://arxiv.org/abs/2305.14314) also quantizes frozen weights. These choices can accompany several objectives. |

The drawing shows common connections. It does not enumerate every algorithm, hybrid reward or possible source of synthetic data.

## Reading the evidence

Figures I.2–I.4 use constructed examples. The three responses demonstrate the difference between selection, imitation and a policy gradient. The eight draws separate a single-draw estimate, the presence of a correct candidate and the result of voting. The binary verifier example preserves the within-set odds while changing the total mass of the passing set. Its conclusion assumes a fixed reference with full support on a finite space, positive regularization and unconstrained optimization over distributions.

The two empirical comparisons are external results. In [Ouyang et al., §4.1 and Figure 1](https://arxiv.org/pdf/2203.02155) the quoted 85% and 71% concern the 175B policy against two uses of 175B GPT-3. The 1.3B comparison is a different statement. In [DeepSeek-R1 v1, §2.2.4, Figure 2 and Table 2](https://arxiv.org/pdf/2501.12948v1), averaging single-draw outcomes over 16 responses per question differs from choosing a consensus answer from 64. Figure I.5 distinguishes the checkpoint that generated solutions from the base weights used to train on them in §2.3. No frontier training run was reproduced here.

## The three-sentence experiment

The model has 288 stored coefficients and 255 identifiable directions across all context and audience combinations. For a fixed batch its loss Hessian has rank 15 times the design rank. That gives 90 for the child demonstration and 180 for the pair. These numbers rely on finite additive logits and teacher forcing. The [geometry tests](../../tests/test_geometry.py) check design ranks, probability conservation, slopes, curvature, mixture weights and all eight plotted updates.

- **An opening word.** The sign argument for one target position failed for the full sequence. On the child demonstration the opening logit for “spreads” increases by 20/64. Its probability falls from 0.01562500 to 0.01458344 because the log normalizer increases more. See the [fourth transcript](../../book/saim/reference/ch01/step_04_gradient.txt).
- **A complete response.** The first-order change of the student's technical log probability along the child gradient is −81/256. Only the opening row is shared by the two gradients. Concavity extends the sign to any positive step on that line.
- **A pair of responses.** Table 1.3 gives the two initial student margin slopes, +139/64 and −1. Both child-minus-student gaps have derivative 2. Figure 1.6 plots four independent step sizes from the same initial counts. The [sixth transcript](../../book/saim/reference/ch01/step_06_update.txt) includes the two scores and both restoration controls. A log odds shift can leave greedy decoding unchanged.
- **Limits.** The data are three authored strings. Each run uses one full-gradient step, sums six token losses per response and averages over demonstrations. The evaluator scores complete terminated strings under explicit audience tags. The unrelated ice sentence appeared during pretraining. Its change measures retention on one familiar text. An experiment on independent topics is required for a transfer claim.

## Reproduction and boundaries

- Run **make sources verify**. This checks all three snapshots, the chapter programs and their transcripts, the book and figure builds, fresh extractions of the editable projects and the tiny lab, and the revised survey package. The [introduction tests](../../tests/test_introduction.py) enumerate sample spaces to check the baseline, subset estimator, variance decomposition and regularized optimum.
- Local checks passed for 35 tests, the 328 combinations of browser controls and audience, and the independent PyTorch calculation for both demonstration batches. The largest observed gradient discrepancy was 1.11 × 10⁻¹⁶. The 38-page book and standalone map compiled without layout or reference warnings. The links from the contents, visual index and exercises were checked in the rendered book.
- The separately packaged survey replaces [the introductory section](../../docs/survey-figure-1.tex) and adds the shared drawing. Every other original file is byte-identical. All original introduction labels, citations and cross-references remain. The archive under history and the generated reading copy remain untouched.
- The survey ZIP was also extracted and compiled separately with pdfLaTeX, BibTeX and latexmk. Its 103 pages include the revised introduction on pages 6–7 and Figure 1 on page 8. All references resolved. Six overfull lines and nine spacing warnings remain outside the revised section. This pass did not review or reformat those sections. The original survey's historical QA and change logs describe its original build.
