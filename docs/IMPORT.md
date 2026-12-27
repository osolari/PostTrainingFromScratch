# From the survey to the book

The scientific source is Omid Shams Solari’s *Post-Training Techniques for Large Language Models: A Comprehensive Survey*, in the [supplied archive](../history/README.md). Its introduction and Appendix E identify the `CLAUDE_BASED_FINAL` version used here. The [book plan](../BOOK_PLAN.md) determines the new chapter order. The [register](../book/saim/section_data/section_status.csv) records which sections readers can run.

The [editorial review](../reports/C015/README.md) follows the new experiments across chapter boundaries. The proof of the attainable four-reply distributions, its DPO application and the two-page checkpoint guide are new book material. They use the tiny model and its saved records. The survey snapshots and original figures remain unchanged.

## Finding the source of a calculation

Run `make sources` to verify the archives and unpack the reading copies. Read `build/sources/survey/main.tex` in input order. The file prefixed `09` is survey Section 9 on verifiable rewards. The file prefixed `08` follows it as Section 10 on AI feedback. Preserve this distinction when citing section numbers.

| File | What to look up |
| --- | --- |
| [Import map](import-map.csv) | Each of the 46 files in the selected edition has a destination, an editorial action and a check before publication. |
| [Survey index](survey-index.csv) | Each location has a source file, one-based line, survey unit, kind, identifier and proposed destinations. Search for a TeX label, paper key, image path or section heading. |
| [Historical PTFS map](ptfs-import-map.csv) | The 42 inputs to the superseded C001 plan retain their original chapter numbers for historical use. |

In the survey index, `E.3` means the third subsection of the original Appendix E. `A*1` and `B*1` count the unnumbered subsections within A and B in input order. Destinations `01` through `12` mean chapters of the new book. Letters refer to its new appendices. `front` covers introductory material, `refs` identifies bibliography work, and `archive` preserves survey-only files. Destinations identify places to review the material. An actual transfer requires a chapter entry in the register and evidence in its review notes.

The index follows all 15 sections and eight appendices, including 118 subsections and eight subsubsections. It records 137 active labels, 10 figures, 16 tables, four propositions, four formal proofs and two algorithms. Equation and alignment environments include unlabelled displays. The index also locates each graphics command, bibliography entry, citation key and internal reference. An environment uses its enclosing heading as its identifier. Adjacent label rows give the original TeX keys. Seven TikZ environments include a separate legend within the taxonomy figure.

Regenerate the index directly from the audited ZIP with `python3 -m scripts.survey_index --write`. Run the same command without `--write` to check it. The scanner targets this edition's TeX conventions. The tests verify destinations, source order, cross-references and asset coverage. They also verify extraction against the exact archived bytes and exercise failure cases for path traversal, links and local edits.

## What changes in the opening experiment

Read `sections/appendix_e.tex` at lines 26, 43, 56 and 73. The first four subsections connect a training record to a loss, derive the SFT update, introduce the sky example and reuse its preference pair in DPO. The corresponding survey definitions are in Sections 1–3.

Chapter 1 compresses the two explanations into five words each and introduces an audience tag, a reversed audience preference and an unrelated text about ice. These changes make it possible to inspect every next-word distribution and to compare one demonstration with a matched pair of demonstrations. The fitted word model receives the tag and preceding word. It has no natural-language prompt encoder. The result tests sensitivity to an explicit cue on a fixed vocabulary. It cannot establish general understanding of an audience, factual reasoning or transfer to new questions.

| Survey walkthrough | Book destination and use |
| --- | --- |
| E.1 | Chapter 1 and Appendix D trace each term to the source of supervision. |
| E.2 | Chapters 1–2 connect the gradient to the masked Paris example. |
| E.3 | Chapters 1, 3, 5 and 12 revisit the sky explanation, pairwise score difference, terminal reward and behavioral evaluation. |
| E.4–E.5 | Chapters 1 and 6 preserve the pair, then compare DPO and IPO directions at a margin of 6.8. |
| E.6 | Chapters 7–8 compare leave-one-out and group normalization on six correct radii in eight attempts. |
| E.7 | Chapter 10 reverses the order of the two replies to a coworker question and tests the judge. |
| E.8 | Chapter 8 tests whether the checker distinguishes a minimum value of 3 from a minimizer of 2. |

Keep the survey’s supplied numbers as hand calculations. Obtain book measurements independently from the program, its exact input and a reviewed transcript. Mark findings quoted from other studies with the source and the evaluation conditions.

## Changes to the introduction

The [C003 review](../reports/C003/README.md) records the revised taxonomy and the conditions for the KL optimum. The original figure and its index entries still refer to the archived edition. The generated survey ZIP uses the same editable map as Figure I.1 of the book. Selection, supervised fitting and policy gradients have separate paths.

## Supervised fine-tuning

Chapter 2 draws on `sections/03_sft.tex` (survey §4) and `sections/appendix_e.tex` (E.2). The Paris probability of 0.42 is supplied for a hand calculation. All sky and ice results come from the three-sentence model. The short reply and the intentionally cut sequence are separate cases. Our serializer can detect its own length limit. It has no way to reconstruct the intent behind an earlier cut.

The [Chapter 2 review](../reports/C004/README.md) documents the correction to the survey's LoRA merge. The book keeps the factor α/r in the forward pass and in the merged matrix. A zero branch alone cannot expose an omitted factor. The lab tests the merge again after each update. It distinguishes the rank of the correction from that of the stored table. QLoRA storage calculations are illustrative and refer to a quantized base.

## What a reward model can identify

Chapter 3 uses survey §§2.3, 3, 5.2 and 8.4, the supplied E.3 scores and the InstructGPT case in Appendix F. The [review](../reports/C005/README.md) records the source checks. Unit-temperature Bradley–Terry probabilities identify logit differences along edges. In a free score table the undetermined shifts are componentwise, and multiplying all scores changes the probabilities. The survey's illustrative 1.2 and −0.4 are separate from the fitted weights log 6 and log 2. The toy votes are constructed, including the two ties. The model's predictions supply no labels for its own evaluation.

For best-of-N, the book distinguishes the original policy, its restriction to a menu and the law after selection. It derives the exact discrete law with a first-maximum tie rule. The expression log N − (N−1)/N bounds the divergence relative to the proposal. It need not equal that divergence. The final supervised updates run on copies, leaving both saved models available for later chapters. The original survey, its illustrations and the historical verifier are preserved.

## Assigning terminal credit

Chapter 4 follows §§2.1–2.2 and 2.4 for the MDP, divergence and GAE, §§5.3 and 8.1 for the token and sequence formulations, and §13 for the distinction between a distributional solution and an optimizer. The [source review](../reports/C006/README.md) follows Appendices B, C.1, C.3–C.4 and E.3. This chapter derives the policy gradient before introducing a surrogate. It uses the trained Chapter 3 coefficients throughout. E.3’s illustrative PPO rollout stays separate.

The chapter includes the terminal KL term, spells out the effect of tied maximizers and treats the sample mean as dependent on the action it centers. The variance-minimizing scalar baseline weights returns by squared score norms in the chosen coordinates. A last-word critic that confuses the two prefixes offers a concrete way to check which GAE errors cancel.

## What clipping changes

Chapter 5 adapts §5 and Appendices B, E.3, F and H. The survey’s 50-token arithmetic assumes the mean log ratio includes the final action. It gives a return of 0.45 and leaves intermediate advantages undetermined. The worked training example instead uses the original sky question, fitted reward, exact paths and stopped replies of Chapters 2–4. The [review](../reports/C007/README.md) distinguishes survey illustrations from the [recorded runs](../book/saim/reference/ch05/study.csv) and documents the paper checks.

The local likelihood ratio changes an action distribution. Reweighting the prefix and correcting for the frozen reward are separate operations. The chapter derives both errors and exhibits a population plateau where one policy improves and another declines. It also separates proxy reward, exact-string hits, the conditional repeat check and probability on a familiar sentence. These measures cannot establish human preference or transfer.

## What the preference pairs identify

Chapter 6 follows §§6–7, 11.3 and 13 and Appendices B, C.1–2, C.5–6, D.1 and E.4–5. It retains the four illustrative scores separately from the new runs. The population proof replaces an informal coverage assumption with connectivity on the positive reference support. The six fitted rows omit the echo. Direct optimization leaves its probability undetermined by the pair likelihood. The [three parameterizations](../book/saim/reference/ch06/trace.csv) show how this freedom affects the comparison with Chapter 5.

The [source review](../reports/C008/README.md) checks the SimPO arithmetic, distinguishes a preference from two binary labels and separates the IMDb and Reddit tasks in the original DPO paper. Chapter 6 supplies an original comparison table and new figures. The supplied image files remain in the archived manuscript.

## How replies supply a baseline

Chapter 7 adapts survey §§8 and 11.5 and Appendices B, C.3–4 and E.6. The [source review](../reports/C009/README.md) records the correction to the variance ordering, greedy decoding and REBEL regression. The eight radii remain a hand calculation. The [new measurements](../book/saim/reference/ch07/groups.csv) use the same SFT menu, count reward and sampling streams as Chapter 5. The comparison with Chapter 6 checks its saved tree policy separately.

GRPO here uses a population standard deviation, an explicit zero branch, per-response token means and a sampled penalty at each token. Its frozen-sample derivative differs from the derivative of the exact sequence divergence. The chapter calculates both. Learned rewards and verifier scores can supply the same group calculation. Ranking for selection, fitting accepted texts and multiplying token scores by relative weights remain separate operations.

## What a checker can certify

Chapter 8 draws on survey §9 (`sections/09_prm_reasoning.tex`), E.8 and Appendices F–G. The quadratic is a hand calculation. The two unformatted answers must also be wrong to give the reported zeros. The new example adds a correct bare answer and defers rounding until after standardization. The [source review](../reports/C010/README.md) distinguishes the published R1-Zero and R1 pipelines, DAPO interventions and VAPO’s value estimates.

The [sky study](../book/saim/reference/ch08/swap.csv) uses the same supervised parent and the original Chapter 7 GRPO implementation. The card game is constructed for the four stopped answers. An exact sum over all 120 valid orders shows why testing the unrestricted model is a separate calculation. The historical PTFS sorting grader stays unchanged. The [paired grader tests](../tests/test_rlvr_checkers.py) exercise it alongside the stricter parser on identical strings.

## Which steps and attempts count

Chapter 9 adapts survey §§9.1, 9.4, 11.7 and 14.3 with Appendices F–G. The [source review](../reports/C011/README.md) traces the published experiments to the original figures and tables. The book redraws the counts, intervention curves and decoding diagrams. It separates the number of test problems from the number of completions per problem, Math-Shepherd’s reranking from its weighted vote, and the R1-Zero training axis from the number of attempts used for evaluation. No missing source panel is treated as evidence.

The [candidate lists](../book/saim/reference/ch09/pools.csv) come from the frozen four-reply SFT menu and the final Chapter 8 policies. An independent count note creates eight possible records. Chapter 8’s strict checker still receives only the words and the stop. The [label checks](../tests/test_search_marks.py) and [study replay](../tests/test_search_study.py) distinguish local validity, success under a continuation policy and selection among attempts. The [lab](../book/saim/ch09/search.html) reproduces the exact finite-menu probabilities.

## Which model supplied the label?

Chapter 10 uses survey §10 (`sections/08_rlaif_selfplay.tex`) and Appendices E.7 and F. The [paper audit](../reports/C012/SOURCES.md) traces the two-stage Constitutional AI diagram, the source of the helpfulness comparisons, the two preference updates after supervised training in the self-rewarding study, and the distinction between a corpus example and a human demonstration in SPIN. The chapter derives a scale condition for convergence of the exact finite logistic update. A fixed point alone does not guarantee contraction.

Appendix E.7 supplies the forward log probabilities for the coworker case. The reverse numbers are explicitly constructed. The [sky judgments](../book/saim/reference/ch10/judges.json) preserve two calls in separate contexts with reversed presentations. The model received the words, while the independent replay kept the notes and the original trial keys. The [training and evaluation review](../reports/C012/README.md) distinguishes model decisions from the authored Chapter 3 votes and the independent card checks. Published human comparisons have their own denominators.

## What can the student inherit?

Chapter 11 adapts §§9–11 and 14 and Appendices F–H. The [paper review](../reports/C013/SOURCES.md) checks how STaR, ReST and ReST-EM generate and reuse targets. The chapter derives the acceptance bound on a single prompt and shows where it stops applying. It follows the five production reports separately, preserving the comparator in InstructGPT, the role of selected data in both Llama recipes, the base reset in DeepSeek-R1 and the scope of the additional Qwen3 budgets. Unreported settings remain unknown.

The [tiny run](../book/saim/reference/ch11/students.csv) uses the supplied survey for the questions, Chapter 10 for the two actual model responses and Chapter 8 for its unchanged word check. The limited student, mixed reward weights, filter groups and paired comparison are new. The earlier PTFS treatment of sparse distillation motivated the event alignment and omitted mass tests. The book derives them on complete replies, whose probabilities are available here. The [recorded checkpoints and scope](../reports/C013/README.md) distinguish exact projections, finite updates and selection without any update.

## What actually improves a language model?

Chapter 12 draws on §§11–15 and Appendix H, preserving the supplied survey’s early 2026 scope. The [paper audit](../reports/C014/SOURCES.md) separates the IMDb sentiment and Reddit summarization axes, checks both scales in the ICML reward overoptimization figure and distinguishes CodeContests 10@1k from pass@1k. The new figures diagram these protocols without copying the supplied panels. The chapter reports which votes enter the judge agreement numbers, and distinguishes tests of final answers from tests of accepted reasoning. The two Burns entries in the survey map to one source in the book.

The [evaluation suite](../book/saim/reference/ch12/suite.json) extends the original two-reader experiment. Its topic flag, visitor representation, request weights and prices are constructed. Ordered lists and first-maximum positions are saved independently from exact rescoring. The [evidence review](../reports/C014/README.md) distinguishes the exposure of each test case, the sampling and training units, and the limits of claims about transfer. The historical PTFS evaluation interfaces motivate explicit coverage and identity checks. The reported sky measurements come from replaying the book’s actual Chapter 11 checkpoint.

## Review before moving material

- **Chapters 8–9.** Specify the standard deviation convention in the group estimator. A tied group can zero the relative advantage while a separate KL contribution remains. In [Lightman et al., Figures 3 and 4a and Appendix C](https://arxiv.org/pdf/2305.20050), distinguish 500 held-out problems from the 1,860 solutions per problem used for the large comparison. Best-of-500 belongs to the separate small-model comparison. [DeepSeek-R1 v1, Figure 2 and Table 2](https://arxiv.org/pdf/2501.12948v1) uses 16 draws per question to estimate the training curve's average accuracy. Table 2 reports R1-Zero at 71.0% pass@1 and 86.7% consensus with 64 draws. Preserve the decoding rule with every number.
- **Bibliography.** The survey has 85 keys, with 83 distinct keys cited at 244 key occurrences. The uncited entries are `wang2023selfinstruct` and `xu2024wizardlm`. Two keys, `burns2023weak` and `burns2023weaktostrong`, share arXiv identifier 2312.09390. Check author spelling and choose one key before adding this work to the book. Check the original paper and reuse terms for each of the six PNGs before publication.

## What the earlier PTFS project can supply

The earlier [PTFS code](../src/ptfs) preserves the original records and task functions. Run `make sources` for the full snapshot. The historical map describes a different draft. Its sorting task can serve as a verifier regression test. Its runners include placeholders, so a successful invocation alone cannot establish a book result.

| Earlier component | Check before reuse |
| --- | --- |
| Data generation and verification | Compute content identity before assigning splits. Detect template overlap, trailing text and Boolean values accepted as integers. |
| Formatting, log probabilities and checkpoint utilities | Verify target shifts, prompt and padding masks, and the policy revision used to compute each score. |
| Candidate views, ranking and distillation | Reject duplicate or empty groups, preserve ties and record omitted teacher mass. |
| Online training | Swap the learned scorer and verifier on the same records. The earlier configuration could route both branches to the same verifier. |
| Evaluation and reporting | Require actual predictions, matched task identities, budgets and seed counts before publishing comparisons. |
