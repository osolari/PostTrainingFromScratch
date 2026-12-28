# Post-Training from Scratch

*From Supervised Fine-Tuning to Reinforcement Learning and Self-Improving Language Models*

[Read the book online](https://solari.stat.berkeley.edu/PostTrainingFromScratch/) · [Build the MkDocs reader](website/README.md) · [Final proof](reports/C024/README.md) · [Browser review](reports/C025/README.md) · [Overleaf sync](docs/guides/overleaf_runbook.md)

[Change the audience](book/saim/ch01/sky.html) · [Inspect a training mask](book/saim/ch02/masks.html) · [Choose a sampling budget](book/saim/ch03/selection.html) · [Follow an early decision](book/saim/ch04/control.html) · [Explore clipping](book/saim/ch05/clipping.html) · [Vary the missing comparison](book/saim/ch06/coverage.html) · [Change one reply in a group](book/saim/ch07/groups.html) · [Test a verifier](book/saim/ch08/verifier.html) · [Compare search rules](book/saim/ch09/search.html) · [Swap two replies](book/saim/ch10/judge.html) · [Distill a search](book/saim/ch11/pipeline.html) · [Test the evidence](book/saim/ch12/evidence.html)

[Read the chapter plan](BOOK_PLAN.md) · [Run the 72 programs](book/saim/README_COMPANION_CODE.md) · [Check the current edition](BOOK_STATUS.md)

A model reads two explanations of the blue sky. One uses everyday language. The other introduces Rayleigh scattering. We show the model how to answer a child. How does this change the odds of each explanation for a physics student?

The [technical introduction](book/saim/latex_book_skeleton/chapters/00-introduction.tex), [Chapter 1](book/saim/latex_book_skeleton/chapters/ch01/chapter.tex), [Chapter 2](book/saim/latex_book_skeleton/chapters/ch02/chapter.tex), [Chapter 3](book/saim/latex_book_skeleton/chapters/ch03/chapter.tex), [Chapter 4](book/saim/latex_book_skeleton/chapters/ch04/chapter.tex), [Chapter 5](book/saim/latex_book_skeleton/chapters/ch05/chapter.tex), [Chapter 6](book/saim/latex_book_skeleton/chapters/ch06/chapter.tex), [Chapter 7](book/saim/latex_book_skeleton/chapters/ch07/chapter.tex), [Chapter 8](book/saim/latex_book_skeleton/chapters/ch08/chapter.tex), [Chapter 9](book/saim/latex_book_skeleton/chapters/ch09/chapter.tex), [Chapter 10](book/saim/latex_book_skeleton/chapters/ch10/chapter.tex), [Chapter 11](book/saim/latex_book_skeleton/chapters/ch11/chapter.tex) and [Chapter 12](book/saim/latex_book_skeleton/chapters/ch12/chapter.tex) develop this question from the supplied survey. The edition uses SAIM Technical Book v1.2 and follows the cumulative structure of *MoE Models from Scratch*. The [method map](book/saim/latex_book_skeleton/shared/figures/post-training-map.tex) connects feedback sources, data, objectives and sampling. The [twelve-chapter plan](BOOK_PLAN.md) traces each experiment to the survey.

In the [reviewed edition](reports/C015/README.md), pages xiv–xv show [which checkpoint to load](book/saim/latex_book_skeleton/chapters/00-experiment.tex). The supervised model assigns the plain answer 2.65% probability across all stopped replies and 53.49% on the four-reply menu. These are two views of the same weights.

Every chapter ends with 15 exercises followed by their worked solutions. Each exercise links to its answer and gives the printed page number. The answer heading links back to the question.

## Follow a saved answer through the pipeline

[Replay four draws](https://solari.stat.berkeley.edu/PostTrainingFromScratch/ch09/6/index.html#candidate-replay) and compare selection, imitation, preference construction, RLOO and GRPO. In the [failure explorer](https://solari.stat.berkeley.edu/PostTrainingFromScratch/ch10/6/index.html#failure-explorer), switch judges on the same list and inspect the difference between a good reply and a correct inventory note. Then [repeat the paired evaluation](https://solari.stat.berkeley.edu/PostTrainingFromScratch/ch12/2/index.html#evaluation-audit) over sixteen training seeds.

The [integration review](reports/C027/README.md) explains the additions to Chapters 9–12. The [citation file](CITATION.cff) identifies the book and companion.

## Try the experiment

Open `book/saim/ch01/sky.html` in a browser. At learning rate 1, switch from **Child** to **Both**. Look for the sign change in the student's column. Each setting starts from the same three sentences.

The experiment uses 15 words, one stop token and 288 numbers. It fits a conditional bigram language model by counting and then updates its weights by gradient descent. The audience is an explicit input. The exercise measures a model's sensitivity to that input on familiar sentences. Learning to interpret new natural-language prompts remains a separate question.

To run the Chapter 1 experiment in Python 3.10 or later, use the following command from this directory. It needs no third-party packages, network, GPU or stored model.

```bash
python3 book/saim/ch01/01_main-chapter-code/step_06_update.py
```

| One gradient step from the same base | Child margin | Student margin |
| --- | ---: | ---: |
| No demonstration | 0.0000 | 0.0000 |
| Child only | +3.8283 | +2.0194 |
| Both audiences | +0.9278 | −0.9278 |

Each margin is the log probability of the plain sentence minus that of the technical one, in nats. Its sign tells us which complete sentence is more probable. The [last transcript](book/saim/reference/ch01/step_06_update.txt) includes the unrelated ice sentence and three additional controls. Figure 1.6 plots the last four rows. Each plotted point starts again from the original counts.

## Should the model stop after “light”?

Open [the masking lab](book/saim/ch02/masks.html). The teacher can end the short answer at “Air spreads blue light”. The loader can also cut the long answer at precisely that word. Inspect which targets survive each case, then switch from token to record averaging for two complete replies.

Run `python3 book/saim/tools/run_chapter.py 2 --check` to train the same 288 weights, reload them and compare two rank-one adapters. Each run starts from the counts and sees 48 supervised targets. Both adapters start with identical predictions. Both lower the sky loss. Only one learns different rankings for the two audiences. Figure 2.10 and Proposition 2.3 explain why.

The [comparison](book/saim/reference/ch02/step_06_compare.txt) also includes swapped labels, repeats and rewordings. The [saved checkpoint](book/saim/reference/ch02/sft_parent.json) uses the balanced full update so the next experiment can start without choosing an adapter direction.

## Can a better score mean a worse answer?

Open [the selection experiment](book/saim/ch03/selection.html). The two scorers agree on every training comparison. One gives extra credit for seeing “Air” twice. Try five draws and then 64. Watch which reply takes probability away from the original demonstration.

Run `python3 book/saim/tools/run_chapter.py 3 --check`. The six programs load the saved supervised policy and fit a [two-parameter reward function](book/saim/reference/ch03/reward.json) on 28 constructed decisive votes. Two ties are stored separately. With four possible replies, the fitted scorer returns the exact demonstration 89.84% of the time at five draws and 32.71% at 64. With the full vocabulary and seven predictions per draw the peak is 9.13% at ten draws. These are exact calculations for this policy, scorer and success rule. The [last transcript](book/saim/reference/ch03/step_06_select.txt) also includes fresh samples and a supervised update on selected answers.

## Which word earned the reward?

Open the [four-reply tree](book/saim/ch04/control.html). At β = 1 the optimal policy opens with “Air” about 84% of the time and gives the exact demonstration about 70% of the time. Lower β to 0.5. The first probability rises and the second falls. Switch the terminal reward to exact match and trace the change to the second word.

Run `python3 book/saim/tools/run_chapter.py 4 --check`. The lab reads both earlier checkpoints and conditions on the same four complete replies as Chapter 3. It checks the original table gradient, compares sampled gradients and trains two softmax rows with five free logits. The [saved paths](book/saim/reference/ch04/control.json) include the forced words and stops for both audiences. The [final transcript](book/saim/reference/ch04/step_06_control.txt) compares the child run with the analytical optimum.

## Can the policy learn to repeat a word it never repeated?

In Chapter 5, none of the first 32 replies to the child starts with “Air Air”. After one round of PPO, the probability of that reply rises from 1.73% to 2.10%. We can separate the change in the first word from the decision to repeat it. In the [clipping lab](book/saim/ch05/clipping.html), try logit changes of 0, +1 and +3. Watch which action still has a gradient.

Run `python3 book/saim/tools/run_chapter.py 5 --check`. The trainer checks every saved Chapter 4 path, initializes a two-value critic and updates five policy logits. The [six-way comparison](book/saim/reference/ch05/step_06_pipeline.txt) holds the generation budget fixed and evaluates every reply exactly after each round. The [checkpoint](book/saim/reference/ch05/ppo.json) stores the seed-zero run. The [measurements](book/saim/reference/ch05/study.csv) include all 16 seeds. All conclusions concern the same four complete replies.

## Which probabilities can a comparison determine?

In the [DPO lab](book/saim/ch06/coverage.html), change the probability of the repeated opening from 2% to 60%. The probability of the exact demonstration falls from 79.59% to 32.49%, yet the predicted vote fractions stay fixed. No fitted pair contains the echo. With β = 1 the dashed line at 44.82% shows the upper limit for the original bigram on this family of policies. The five-logit tree can cross it.

Run `python3 book/saim/tools/run_chapter.py 6 --check` to train from the original six rows and the same four-step supervised checkpoint. The [three fits](book/saim/reference/ch06/trace.csv) agree on the observed votes but assign very different probabilities to the missing reply. Compare the [saved tree policy](book/saim/reference/ch06/dpo.json) with the [sixteen PPO runs](book/saim/reference/ch06/step_06_pipelines.txt). Building the scorer’s word-count assumption into DPO nearly reproduces the Chapter 4 optimum without drawing a fresh reply.

## Can an unbiased gradient usually point the wrong way?

In the [group lab](book/saim/ch07/groups.html), change one reply in the first eight draws from Chapter 5. Six unchanged answers lose their entire relative advantage. Run `python3 book/saim/tools/run_chapter.py 7 --check` to calculate the exact distribution over groups, implement RLOO and GRPO and compare them with PPO and tree DPO. The [study](book/saim/reference/ch07/groups.csv) records 512 fresh replies per online run, with all 16 training seeds. The [final measurements](book/saim/reference/ch07/step_06_groups.txt) distinguish exact hit rates from the regularized count objective.

## What is the second “Air” worth?

In the [verifier lab](book/saim/ch08/verifier.html), the child must use each word of “Air spreads blue light around” once, in any order, then stop. Try **Echo** and **Reordered**. The learned reward doubles when “Air” appears twice. Which checker catches the extra word and still accepts the reversed sentence?

Run `python3 book/saim/tools/run_chapter.py 8 --check` to try reinforcement learning with verifiable rewards (RLVR). Starting from the same four-reply SFT policy, Chapter 8 replays Chapter 7’s GRPO run and changes the reward. With 512 fresh replies per run, the mean final probability of the original sentence across 16 paired seeds is 76.11% under the learned score and 81.75% under the strict word check. On this menu only the original sentence passes that check. The [full study](book/saim/reference/ch08/swap.csv) records every block. The [summary](book/saim/reference/ch08/step_06_swap.txt) also tests what happens when the required words change.

## Can a correct answer hide an incorrect step?

Open the [search lab](book/saim/ch09/search.html) and choose **M3 against D4**. M3 gives the right sentence but claims that three cards remain after the first word. D4 counts correctly and then plays “Air” twice. The process reward model assigns three scores to each play. Taking their minimum selects M3. Multiplying them selects D4. Try **Correct the note** and see which decision changes.

Run `python3 book/saim/tools/run_chapter.py 9 --check` to compare search rules on the [same candidates](book/saim/reference/ch09/pools.csv). With the SFT policy frozen, the exact chance of passing Chapter 8’s verifier is 53.49% in one draw. Among four independent draws, 95.32% of pools contain a pass. Plurality voting selects a pass in 64.55% of pools and the minimum step score does so in 95.32%. These calculations concern one question and four replies. The [budget comparison](book/saim/reference/ch09/step_06_pools.txt) also charges for each generated word, stop, inventory note and scoring call.

## Does the judge follow the answer?

Open the [judge lab](book/saim/ch10/judge.html) with **M3 and D4**. Give position A a bonus of +1.8 logits, then choose **Swap A and B**. The constructed judge follows the first position. The [recorded AI votes](book/saim/reference/ch10/judges.json) favor the original sentence in both orders. The judges see only the words.

Run `python3 book/saim/tools/run_chapter.py 10 --check` to replay the two AI responses covering all six pairs. In this miniature version of Constitutional AI, the first stage trains on revised drafts. The second learns from preferences. Of 1,024 training pairs from [Chapter 9](book/saim/reference/ch09/pools.csv), 627 contain two different replies. Their frequencies weight the [Bradley–Terry and DPO fits](book/saim/reference/ch10/step_04_fit.txt). With the revised reference and β = 1, both routes assign 85.53% probability to the original sentence on this four-reply menu.

The [independent audit](book/saim/reference/ch10/step_06_audit.txt) checks selected words and steps on separate lists from the same question. The [four-round experiment](book/saim/reference/ch10/rounds.csv) restarts from the original SFT menu and uses constructed feedback. When the judge rewards the policy’s own probability gains, the echo overtakes the original sentence in round 3. Compare that trajectory with a fixed judge and with a SPIN update toward a specified demonstration distribution.

## Can one draw replace a search?

In the [pipeline lab](book/saim/ch11/pipeline.html), select **Top 1**. The only target is “Air spreads blue light around”. The best student still echoes “Air” 3.05% of the time. It can change the first word, but it inherited the next decision from Chapter 10’s revised policy. Unlock that decision. Then try five candidates in the separate search experiment. Can a student with the split frozen ever match that pass rate?

Run `python3 book/saim/tools/run_chapter.py 11 --check` to rebuild the teacher from [Chapter 10’s feedback](book/saim/reference/ch10/judges.json) and train four students from the revised policy. Over four rounds, both reinforcement learning and filtering generate and score 128 replies per run. Filtering keeps the best of each group of four and trains on the winners. Across 16 paired seeds, the mean probability that a single reply passes the word check is 84.37% after filtering and 79.61% after reinforcement learning. These [measurements](book/saim/reference/ch11/step_06_train.txt) concern the same child prompt and four replies.

The [restart exercise](book/saim/README_COMPANION_CODE.md#resume-the-pipeline) stops after round two and checks that resuming reproduces the uninterrupted run. The [training records](book/saim/reference/ch11/students.csv) also show two ways to distill the teacher, using sampled replies or all four probabilities.

## What actually improved?

In the [evidence lab](book/saim/ch12/evidence.html), let the filtered student try four times. The right answer appears in 99.94% of the lists. Chapter 3’s count reward returns it only 89.76% of the time. Increase the budget to 128. That chance falls to 3.19%. Switch to the AI selector and check which part of the system changed.

Run `python3 book/saim/tools/run_chapter.py 12 --check` to replay the Chapter 11 students, compare [5,120 fresh lists](book/saim/reference/ch12/outcomes.csv) and return to the two audiences from Chapter 1. Two ways of applying the same learned change give the child the same 84.37% chance of receiving the simple explanation. The physics student gets the technical explanation 53.11% of the time when the change stays with the child, and 21.70% when both tags share it. The [audit](book/saim/reference/ch12/summary.csv) also tests the ice question, a new audience and the effect of explicitly telling the model which topic it faces. Ice appeared in the original counts and 343 Chapter 10 targets. One of the four requests also fits the new topic coefficient.

## Reproduce the edition

| Command | Result |
| --- | --- |
| `make chapter` | Run each of the 72 steps and compare its transcript. |
| `make replay` | Start with the programs and the recorded AI ballots in a temporary directory. Rebuild and compare all 72 transcripts and 20 generated files. |
| `make replay-record` | Rebuild the full experiment and save a [verifiable record](docs/REPLAY.md) in `build/replay/`. |
| `make audit-evaluation` | Check split overlap, the complete evaluation grid and a paired bootstrap over seeds. |
| `make sources` | Verify the three preserved archives. Expand the selected survey and the prior PTFS project separately. |
| `make check` | Check transcripts, source files, import coverage, mathematical results, listing copies, exercise links and template identity. |
| `make check-labs` | Compare all twelve lab calculations to independent checks and the chapter records using Node.js. |
| `make check-browser` | Exercise each lab in macOS WebKit at six viewport widths and save screenshots and results under `build/browser/`. |
| `make companion` | Build and test a standalone `Chapters-1-12-Tiny-Lab.zip` under `output/sources/`. |
| `make book` | Compile `output/pdf/Post-Training-from-Scratch.pdf`. |
| `make overleaf` | Build `output/sources/Post-Training-from-Scratch-Overleaf.zip` and compile a fresh local extraction. |
| `make overleaf-preview` | Compare the current book with its Overleaf mirror and preview a push. |
| `make overleaf-sync` | Build, verify and publish reviewed manuscript files to the [registered Overleaf project](docs/guides/overleaf_runbook.md). |
| `make map` | Compile the standalone one-page method map from its own editable source ZIP. |
| `make survey-figure` | Create a separate survey source ZIP with revised Figure 1 and introductory discussion. |
| `make reader` | Build the book, map, companion and verified MkDocs reader with its offline ZIP. Install the [website requirements](website/README.md) first. |
| `make reader-site` | Rebuild the site from existing publication files. |
| `make check-reader-live` | Open every published reader route and lab over HTTPS in macOS WebKit. |
| `make check-reader-browser` | Test the generated reader in macOS WebKit at six viewport widths. |
| `make verify` | Run the tests, build the book and map, and package both source projects, the lab and the revised survey. |

The PDF and Overleaf commands use TeX Live with pdfLaTeX, BibTeX and latexmk. Select pdfLaTeX and the root `main.tex` in Overleaf. An untracked `.local.mk` can set a local TeX path. Use `make PYTHON=python3.12 verify` to select another Python interpreter.

The release replay compares full-precision files byte for byte on the [reference platform](docs/REPLAY.md#platform-checks). The chapter checks and the paired audit also run on Linux.

The browser check uses the macOS command line tools and an offscreen WebKit view. It loads the local HTML and exercises the controls without a server. Set `LAB_ROOT` to the extracted companion’s `book/saim` directory to test a packaged copy. The two optional lab checks are independent of the Python and TeX builds.

With PyTorch installed, run `python3 book/saim/ch08/check_with_torch.py` to check the initial gradients over all 65,536 ordered groups of eight and replay the first training block under five rewards. Run `python3 book/saim/ch09/check_with_torch.py` to check the fitted step scores and enumerate all 4,096 ordered pools of four traces. Run `python3 book/saim/ch10/check_with_torch.py` to check gradients and solutions for Bradley–Terry fitting and DPO. Run `python3 book/saim/ch11/check_with_torch.py` to check both KL projections, the expected policy gradient and all 256 student updates. Run `python3 book/saim/ch12/check_with_torch.py` to check gradients, audience transfer and the effect of a supplied topic bit. The [companion guide](book/saim/README_COMPANION_CODE.md#optional-tensor-comparison) lists the checks for all twelve chapters.

## Editorial sources

- The [manuscript inventory](history/README.md) identifies the original survey ZIP and the selected `CLAUDE_BASED_FINAL` directory.
- The [migration notes](docs/IMPORT.md), [file map](docs/import-map.csv) and [line-level survey index](docs/survey-index.csv) connect source material to chapters and record outstanding checks.
- The [section register](book/saim/section_data/section_status.csv) tracks 72 reader tasks. The [chapter guide](book/saim/latex_book_skeleton/authoring/CHAPTER_PRODUCTION_BLUEPRINT.md) defines the writing and numerical review sequence.
- The [final layout review](reports/C024/README.md) covers all 438 pages. Its [inventory](reports/C024/pages.csv) distinguishes the 265 pages affected by prose edits from the 77 with layout adjustments.
- The [prose review](reports/C023/README.md) traces each transition between chapters and gives the printed pages on either side of the exercises.
- The [code review](reports/C022/README.md) checks all [154 printed listings](reports/C022/listings.csv) and [72 programs](reports/C022/programs.csv) against their derivations and regenerated outputs. Run `python3 reports/C022/reader.py` to build the searchable offline guide in `output/Code-and-Results.html`.
- The [figure and table review](reports/C021/README.md) includes a [page and source index](reports/C021/visuals.csv) and instructions for generating the offline viewer. Each of the 286 figures and 22 tables has a separate note.
- The [citation review](reports/C020/README.md) checks the claims in each chapter against the sources. Use the [citation index](reports/C020/citations.csv) to look up a passage by page and the [source register](reports/C020/sources.csv) to find the edition cited.
- The [mathematical review](reports/C019/README.md) derives the results in the introduction and all 72 sections. The [index](reports/C019/results.csv) links each numbered equation and formal result to its source, printed page and review.
- The [exercise review](reports/C018/README.md) covers all 180 questions and worked solutions. The [exercise index](reports/C018/exercises.csv) gives page numbers and revision status for each pair.
- The [earlier visual review](reports/C017/README.md) records the layout of the 437-page edition before the bibliography expanded.
- The [lab and solution review](reports/C016/README.md) records the WebKit checks, worked values and location of every chapter’s answers.
- The [whole-book review](reports/C015/README.md) traces the notation, figures, derivations and training records across the twelve chapters.
- The [Chapter 12 review](reports/C014/README.md) covers the frozen tests, paired differences, selector failures, serving costs and audience transfer.
- The [Chapter 11 review](reports/C013/README.md) covers the AI teacher, filtered replies, distillation, checkpoint recovery and four training methods across 16 seeds.
- The [Chapter 10 review](reports/C012/README.md) covers the recorded judgments, supervised revision, paired fits, self-reward and the independent audit.
- The [Chapter 9 review](reports/C011/README.md) covers continuation labels, process scoring, search costs and the matched candidate comparison.
- The [Chapter 8 review](reports/C010/README.md) covers verifier errors, ties, format bonuses and the paired GRPO comparison.
- The [Chapter 7 review](reports/C009/README.md) covers leave-one-out covariance, token weighting, paired comparisons and the group study.
- The [Chapter 6 review](reports/C008/README.md) covers comparison graph identification, the three DPO fits, the PPO comparison and the source corrections.
- The [Chapter 5 review](reports/C007/README.md) records the PPO derivation, batch reuse comparison, clipped counterexample, scorer intervention and evaluation limits.
- The [Chapter 4 review](reports/C006/README.md) records the policy gradient, critic error, KL optimum and checks against both saved models.
- The [Chapter 3 review](reports/C005/README.md) covers the fitted reward, selection and filtered updates. The [Chapter 2 report](reports/C004/README.md) records the derivations, numerical checks and evidence limits. The [previous report](reports/C003/README.md) covers Chapter 1 and the corrections to the survey map.
