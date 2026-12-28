# Post-Training from Scratch

*From Supervised Fine-Tuning to Reinforcement Learning and Self-Improving Language Models*

[Reading edition status](BOOK_STATUS.md) · [Chapter 1](book/saim/latex_book_skeleton/chapters/ch01/chapter.tex) · [Chapter 2](book/saim/latex_book_skeleton/chapters/ch02/chapter.tex) · [Chapter 3](book/saim/latex_book_skeleton/chapters/ch03/chapter.tex) · [Chapter 4](book/saim/latex_book_skeleton/chapters/ch04/chapter.tex) · [Chapter 5](book/saim/latex_book_skeleton/chapters/ch05/chapter.tex) · [Chapter 6](book/saim/latex_book_skeleton/chapters/ch06/chapter.tex) · [Chapter 7](book/saim/latex_book_skeleton/chapters/ch07/chapter.tex) · [Chapter 8](book/saim/latex_book_skeleton/chapters/ch08/chapter.tex) · [Chapter 9](book/saim/latex_book_skeleton/chapters/ch09/chapter.tex) · [Chapter 10](book/saim/latex_book_skeleton/chapters/ch10/chapter.tex) · [Chapter 11](book/saim/latex_book_skeleton/chapters/ch11/chapter.tex) · [Chapter 12](book/saim/latex_book_skeleton/chapters/ch12/chapter.tex) · [72 section tasks](book/saim/section_data/section_status.csv) · [Source map](docs/import-map.csv) · [Survey index](docs/survey-index.csv) · [Import decisions](docs/IMPORT.md)

## What changes when a model learns from feedback?

Ask why the sky is blue. Keep two possible explanations fixed and change the audience from a five-year-old to a physics student. After one demonstration, is the model more likely to give the simpler answer to **everyone**, or has it become more sensitive to **who asked**?

That distinction drives the book. A reader should leave able to derive a loss, implement it, predict how a parameter will move and test whether the resulting behavior serves the intended audience. The last chapter returns to the same question with independent evaluations and a compute budget.

The scientific source is Omid Shams Solari’s *Post-Training Techniques for Large Language Models: A Comprehensive Survey*, in the supplied `CLAUDE_BASED_FINAL` edition. All section numbers and appendix letters in the chapter outline refer to that survey in compiled order. The earlier PTFS repository is a separate source of engineering ideas. Review every reused component against the experiment it will support.

## The reader's laboratory

**Keep the required example tiny.** Start with a word-level causal model trained locally on a small corpus. Three five-word sentences yield 15 words plus a stop token. The model adds the previous-word row and an audience row from a table of 18 × 16 = 288 numbers. It sees only a tag for the intended audience and the previous word. Two short answers, two audience settings and one update are enough to measure the effect. Chapters 1–12 run on a CPU with the Python standard library. Readers can inspect every probability without downloading a model or dataset.

Keep the same response boundaries, likelihood calculation and before-and-after test when moving to tensors. Use small, bounded CPU experiments for the core algorithms. Introduce PyTorch where it helps with batching, differentiation and training. Treat larger pretrained models, fresh AI judgments and accelerator runs as optional extensions. A recorded teacher response can demonstrate an objective as long as its provenance is clear. Measure transfer separately from the ability to fit an example already seen.

Follow *MoE Models from Scratch* in the structure of the work. Each of twelve chapters has six runnable sections. Introduce an operation with a diagram, define the shapes and units, derive a small case, connect its terms to consecutive lines of working code, and inspect the result. The sixth section integrates the change into a working experiment and identifies the question the next chapter can answer.

Each chapter ends with **15 exercises** followed by its linked, unboxed worked solutions. Include three each on concepts, calculations, derivations, debugging or implementation, and experimental design. Carry important proofs in the main text. Use the supplied SAIM Technical Book v1.2 styles and a visual index linking the diagrams to their first uses.

## Preface and technical introduction

The preface sets out the prerequisites, CPU workflow, optional extensions and connection to the MoE book. Assume fluency in conditional probability, estimation, matrix algebra and multivariate differentiation, along with Python and next-token prediction. Develop the reinforcement learning machinery from first principles. Keep the experiments small enough to check analytically.

The technical introduction draws on survey §§1–3 and 13. Contrast the questions asked in two published studies. InstructGPT asks which model people prefer on instruction prompts. DeepSeek-R1-Zero examines improvements in verifiable reasoning during reinforcement learning. Explain how R1 adds cold-start demonstrations and multiple training stages. Keep the evaluation tasks and budgets attached to each result. Use these cases to ask which capabilities the model acquired, which it learned to express, and what evidence could distinguish them.

Use the survey's five numbers as navigation. Draw the four learning routes and show how the fifth supplies data to multiple routes. Trace a scored sample through selection, imitation and policy optimization. Derive the sampling variance for fixed and random prompts, the regularized optimal policy and its change under a faulty binary verifier. Show the flow of data and weights in R1.

| Family | Signal the learner receives | Chapters |
| --- | --- | --- |
| Supervised fine-tuning | A demonstration of the desired answer | 1–2 |
| RL with a learned reward | A learned scorer, often fitted to human or model comparisons | 3–5 |
| Direct preference learning | Pairs for DPO or individual labels for methods such as KTO | 6 |
| Reinforcement learning with verifiable rewards | A rule that can score a proposed solution | 7–9 |
| AI feedback and self-improvement | Model-generated critiques, judgments or demonstrations | 10–11 |

The families overlap. An AI judge can produce pairs for DPO or labels for a reward model. A checker can filter demonstrations or supply an online reward. Label **who supplied the feedback**, **how the update uses it**, **which part of the answer it scores** and **which parameters can change** on every pipeline diagram. These choices explain why GRPO can use a learned reward and why LoRA can accompany several objectives.

## Part I · From a language model to an assistant

### 1. What Changes When We Post-Train a Language Model?

Survey §§1–3 and Appendix E.1–E.4. Can one demonstration change which explanation the model favors for a particular audience?

1. **From completion to instruction following.** Shorten the survey’s two sky explanations to “Air spreads blue light around” and “Rayleigh scattering favors shorter wavelengths”. Fit a smoothed bigram model on these and “Ice melts in warm water”. Explain the smoothing prior, tie breaking and why only 255 directions are identifiable.
2. **Response probability.** Trace a prefix through the next-word distribution. Use teacher forcing to score every word and the end marker. Distinguish prefix and complete events. Prove almost sure termination and explain why greedy decoding can still cycle.
3. **What supervision contains.** Encode a demonstration and two audience-dependent rankings. A five-word checker gives both replies the same score. Distinguish a pairwise observation, its Bradley–Terry probability and the probability of generating a response.
4. **How probability changes.** Derive the cross-entropy gradient as probability minus the target indicator. Trace the shared first-word row and audience-specific row. Check the derivative for the child tag and “Air” against a central difference of −0.578125. Show why a competing logit can rise. Derive the design matrix and the Hessian rank.
5. **Measuring behavior.** Fill both rows of a two-by-two table. Within each audience, subtract the technical response’s log probability from the simpler response’s. Subtract the two margins to isolate sensitivity to the cue. Raise the shared first-word logit for “Air” by one and show that both margins rise equally. Predict both margin slopes from gradient inner products.
6. **The first update.** Compare one gradient step on the child example with one step on both demonstrations averaged from the same base. Rescore the two answers and the unrelated ice sentence under both tags. Plot the margin pairs at four step sizes, restore the parameter blocks separately and test whether the step size explains the reversal.

**Experiment.** The [recorded run](book/saim/reference/ch01/step_06_update.txt) gives margins +3.8283 and +2.0194 after the child example alone. With both examples the margins become +0.9278 and −0.9278. The gaps between the margins are similar, yet only the second run ranks the two responses in opposite orders. This measures sensitivity to two tags on familiar strings. Transfer to new questions remains open.

### 2. Supervised Fine-Tuning from Scratch

Survey §4 and Appendix E.2. Which next-token predictions should a demonstration reward?

1. **Instruction data.** Build single-turn and multi-turn conversations. Split by underlying content before wording, separate template families and record duplication, diversity and label quality.
2. **Templates and masks.** Trace role markers, token IDs, shifted labels, padding, assistant spans and end-of-turn predictions. Reject a truncated example with no target left.
3. **The supervised objective.** Work from the Paris token with probability 0.42 to a loss of about 0.87 nats. Compute the gradient, then show how token and sequence averages weight a batch differently.
4. **Training loop.** Implement packing or padding, gradient accumulation, optimization, validation, sampling, checkpointing and exact replay of the first predictions after reload.
5. **Parameter-efficient updates.** Derive the low-rank update including the scale α/r. Count trainable weights, trace gradients at initialization and test weight merging. Explain the memory trade-offs in QLoRA.
6. **How much data?** Use FLAN and LIMA to motivate separate tests of volume, quality and diversity. Hold the initialization and token budget fixed when comparing full tuning with adapters.

**Experiment.** The [unequal replies](book/saim/reference/ch02/step_03_loss.txt) give opposite gradient signs for the same weight when the conditional probability of “around” lies between 5/11 and 1/2. On the original balanced pair, [four supervised steps](book/saim/reference/ch02/step_06_compare.txt) lower the sky loss from 0.74805 to 0.60504 nats per target while the familiar ice loss rises to 0.81331. A symmetry proof explains why one rank-one initialization leaves both rankings tied as its loss falls. The [common parent](book/saim/reference/ch02/sft_parent.json) uses the balanced full update. The [review](reports/C004/README.md) gives the scope of each comparison.

## Part II · Learning from human preferences

### 3. Learning a Reward Function

Survey §§2–3, 5 and 8, Appendices E.3 and F. Does a good pairwise predictor select good new answers?

1. **Ambiguous targets.** Collect several valid explanations. Record ties and disagreements about accuracy, clarity and the intended audience.
2. **Preferences as probabilities.** Derive Bradley–Terry likelihood and extend it to Plackett–Luce rankings. Prove invariance under a common prompt-dependent score shift.
3. **Reward model.** Build a scalar head, choose a pooling position, form pairs and fit the reward model on the training split.
4. **A worked ranking.** Use the illustrative sky scores 1.2 and −0.4. Map the gap 1.6 to a probability near 0.832. Check the gradient by differentiation and reverse the pair.
5. **Evaluation.** Report held-out accuracy, calibration, length sensitivity, annotator disagreement and performance on unseen prompt families.
6. **Selection before RL.** Rank a fixed candidate set, return the best of N, then train on accepted answers. Define ties, duplicate candidates and empty accepted sets explicitly.

**Experiment.** The [frozen scorer](book/saim/reference/ch03/reward.json) matches the three training fractions exactly but rewards a repeated opening word. On a menu of four complete strings, the probability of selecting the demonstration peaks at five draws. Using the full vocabulary with seven predictions per draw moves the optimum to ten. The [final program](book/saim/ch03/01_main-chapter-code/step_06_select.py) computes both laws, checks the second with new samples and fits a copy of the policy on accepted replies. The independent check uses a fixed exact string. Human validation and transfer remain open. Preserve the six constructed comparison rows, the original SFT policy and the count head for later PPO and DPO experiments.

### 4. The Mathematics of Reinforcement Learning for Language Models

Survey §§2, 5, 8 and 13, Appendices B–C. How can a reward at the end of a response change its first word?

1. **Sequential decisions.** Label the states, actions, transitions, rewards and terminal nodes of a tiny generation tree. Collapse it into a contextual bandit when only the final answer matters.
2. **Policy gradients.** Derive the score-function identity and REINFORCE. Separate differentiation of log probability from evaluation of a nondifferentiable reward.
3. **Values and advantages.** Enumerate state values, action values and advantages. Prove when subtracting a baseline preserves the expected gradient.
4. **Temporal differences.** Compute bootstrap targets and residuals by hand. Derive generalized advantage estimation and examine the endpoints of its bias–variance trade-off.
5. **Reference regularization.** Maximize expected reward minus β times KL divergence to a frozen reference. Derive the Gibbs solution proportional to the reference times exp(reward/β). State support, normalization, tie and temperature conditions.
6. **Exact experiment.** Sum over every leaf of the generation tree. Compare exact gradients, sampled estimates with different baselines and the analytical regularized optimum.

**Experiment.** Start from the [four-step SFT policy](book/saim/reference/ch02/sft_parent.json) conditioned on Chapter 3’s four replies. Its [count head](book/saim/reference/ch03/reward.json) gives positive advantage to “Air” and negative advantage to “spreads” immediately afterward. Compute the exact gradient in five tree logits and in the 288 shared weights. Compare fixed baselines using 4,096 batches at each of two sizes. Measure the effect of confusing two prefixes on GAE. On the child tree, 200 exact steps at β = 1 bring the regularized objective within 2 × 10⁻¹¹ of its maximum. See the [trajectory and optimum](book/saim/reference/ch04/control.json), [interactive tree](book/saim/ch04/control.html) and [review](reports/C006/README.md). Recompute values after the policy changes. Keep the optimum for DPO and use the reference advantages as an initial check for PPO.

### 5. Reinforcement Learning from Human Feedback with PPO

Survey §5, Appendices B, E.3, F and H. What prevents repeated use of the same samples from destabilizing the policy?

1. **Model roles.** Trace the trainable policy, frozen reference, reward model and critic. Keep the policy that sampled the batch identifiable across updates.
2. **Rollouts.** Save sampled tokens, masks, old log probabilities, terminal flags and truncations. Check that recomputing the sampling policy initially gives a ratio of one.
3. **Shaped returns.** Apply the log-ratio penalty at each generated token and add the terminal score. For 50 tokens, mean log ratio 0.1 and β of 0.01, the undiscounted return is 0.5 − 0.05 = 0.45.
4. **Clipped surrogate.** Plot positive and negative advantages separately. Locate the flat side of each clipped term. Include the critic loss and entropy term and measure any movement outside the clipping interval.
5. **PPO trainer.** Implement minibatch reuse, advantage calculation, gradient clipping, stability diagnostics and restart from a saved checkpoint.
6. **RLHF pipeline.** Connect the SFT checkpoint, scorer and trainer. Use InstructGPT and Llama 2 to examine pretraining-data mixing, multiple reward objectives and retention.

**Experiment.** On the four-reply child tree, an entire interval of policies shares the same clipped gain. Some improve the regularized objective and others lower it. In the [16-seed study](book/saim/reference/ch05/study.csv) four passes beat one and sixteen on mean distance to Chapter 4’s optimum at equal generation budgets. Dropping ratio clipping at four passes reduced that gap further. The score rises while exact hits fall late in training. Changing the reward on identical draws reverses the repeat gradient. A pretraining term retains more ice mass at a cost in hits. See the [interactive slopes](book/saim/ch05/clipping.html), [saved run](book/saim/reference/ch05/ppo.json) and [limits of the evidence](reports/C007/README.md).

## Part III · Direct preferences and alternative policy optimization

### 6. Direct Preference Optimization

Survey §§6–7, 11 and 13, Appendices C–E. What can the same preference data teach the policy directly?

1. **Implicit reward.** Invert Chapter 4’s optimal policy and identify the prompt-dependent normalization term.
2. **Derivation.** Substitute into Bradley–Terry and cancel that term for a shared prompt. Discuss support, connectivity of comparisons, realizability and convergence assumptions.
3. **Gradient.** The survey’s reference scores are −45.3 and −52.1, with policy scores −42.7 and −56.3. Compute the changes +2.6 and −4.2, margin 6.8, scaled logit 0.68 and loss about 0.41 at β = 0.1.
4. **Implementation.** Score masked pairs, cache frozen reference values and test the gradient sign under reversal. Equal policy and reference distributions must give loss log 2.
5. **Failure modes.** Track both absolute likelihoods alongside the margin. Construct an example where the preferred answer becomes less likely while its relative margin improves. Examine separation, length and distribution shift.
6. **Alternatives.** At margin 6.8, DPO still pushes upward while IPO with target 5 pushes downward. Use unpaired labels for KTO, unequal lengths for SimPO and joint supervision for ORPO. Reserve other variants for the reference appendix.

**Experiment.** The [direct trainer](book/saim/ch06/01_main-chapter-code/step_04_cache.py) starts at the same supervised reference with 28 decisive votes on six rows. All [three DPO fits](book/saim/reference/ch06/trace.csv) attain the same pair loss to rounding. The echo has no fitted comparisons. Its probability varies from 0.99% with four leaf logits to 13.62% with tied count features. The [five-logit tree](book/saim/reference/ch06/dpo.json) gives 79.25% exact hits against a four-pass PPO mean of 70.12%, while PPO comes closer to the regularized count optimum. See the [budget and checks](reports/C008/README.md) and [offline lab](book/saim/ch06/coverage.html).

### 7. Reinforcement Learning Without a Critic

Survey §8, Appendices C and E.6. What can other responses to the same prompt tell us about the quality of one sample?

1. **Sequence actions.** Derive the sequence-level gradient from the token log probabilities and state when the contextual bandit view applies.
2. **Baselines.** Compare moving averages and a greedy-response baseline. Use ReMax to examine the cost of an extra decode.
3. **RLOO.** Derive the leave-one-out baseline and prove why independent draws conditional on the prompt permit the other rewards to serve as a baseline.
4. **GRPO.** Generate groups, center and normalize rewards, then implement token ratios, clipping and regularization. Make the reduction over responses and tokens explicit.
5. **Eight radii.** For a circle of area 36π, six of eight attempts return 6. With population standard deviation and no stabilizer, GRPO gives +0.577 and −1.732. RLOO gives +2/7 and −6/7. Test an all-equal group separately.
6. **Comparison.** Connect PPO, RLOO and GRPO to the same sampler and scorer. Explain REBEL’s relative regression alternative.

**Experiment.** The [exact calculation](book/saim/reference/ch07/step_03_rloo.txt) sums over 165 histograms. RLOO pushes the repeat logit down in 86.13% of eight-reply groups despite its positive mean. At 512 fresh replies the [online runs](book/saim/reference/ch07/groups.csv) give GRPO 76.11%, RLOO 73.50% and PPO 70.12% exact hits on the child menu. The earlier offline tree DPO fit gives 79.25%. Read the [comparison](reports/C009/README.md) for token budgets, seed variation, memory accounting, the held-out echo check and the length controls. The [group lab](book/saim/ch07/groups.html) shows how equal scores silence the relative weights. A separate KL contribution can remain.

## Part IV · Reasoning and verifiable rewards

### 8. Reinforcement Learning with Verifiable Rewards

Survey §9, Appendices E.8, F and G. What happens when the feedback comes from a checker?

1. **Verifiability.** Compare mathematical answers, structured outputs and program tests. Write down what each rule can certify and what it leaves unresolved.
2. **Verifier design.** Test extraction, units, equivalent forms, tolerances, malformed answers and conflicting final answers. For x² − 4x + 7, distinguish the minimizer 2 from the minimum 3.
3. **Reward design.** Reproduce the mean 0.775 from eleven scores of 1.1, three of 0.1 and two zeros. Add a correct unformatted answer and audit how the format bonus changes the ranking.
4. **Exploration.** Under independent Bernoulli trials with success probability p, derive the chance of an all-equal group of size G as p^G + (1−p)^G. Test easy, intermediate and hard prompts.
5. **Training.** Plug the verifier into Chapter 7’s trainer. Vary temperature, group size, response budget, truncation handling and curriculum one at a time.
6. **Reasoning systems.** Examine R1-Zero and the separate R1 pipeline. Relate DAPO’s upper clipping threshold, dynamic sampling, token weighting and long-response penalty to measured problems. Compare the critic used in VAPO.

**Experiment.** The [Chapter 8 study](book/saim/reference/ch08/swap.csv) reuses Chapter 7’s four-pass GRPO trainer and replays its learned-reward trace. A child must use each of the five printed words exactly once. On the four-reply menu the strict rule raises mean success from 76.11% to 81.75% in 16 paired runs. A set check rewards repetitions. The [offline lab](book/saim/ch08/verifier.html) changes the verdict and group on demand. The [review](reports/C010/README.md) separates unrestricted SFT behavior, parser transfer, conditional success and discarded groups.

### 9. Process Supervision, Search and Inference-Time Compute

Survey §§9 and 11, Appendices F–G. Is an improvement due to better solutions, better selection or more attempts?

1. **Outcome and process.** Trace a valid answer reached through a faulty step and a valid partial solution with an incorrect final answer.
2. **Step labels.** Compare human judgments with estimates from continuation rollouts. Examine Math-Shepherd and OmegaPRM and record which continuation policy supplied each estimate.
3. **Process scoring.** Segment traces, fit a small step scorer and compare aggregation by minimum, final step and product. Discuss assumptions behind each score.
4. **Search.** Implement best-of-N selection, majority voting, reward-guided reranking and a small search tree. Count all candidate and scoring calls.
5. **Inference budgets.** Vary response length, early stopping and budget forcing. Revisit the reasoning curves in the survey with the decoding rule attached to each series.
6. **Matched selection.** Evaluate voting, outcome scoring and process scoring on the same candidates, then compare under a fixed total compute allowance.

**Experiment.** The [Chapter 9 study](book/saim/reference/ch09/pools.csv) freezes the SFT menu and both families of Chapter 8 policies. Every trial supplies one separate draw and a list of 16 attempts on the same prompt. Given the first four SFT attempts, the strict verifier and the minimum step score both found all 1,949 available right answers on 2,048 lists. The minimum returned 312 more plays with every step correct. The [offline lab](book/saim/ch09/search.html) lets readers change the list and the decision rule. The [review](reports/C011/README.md) gives exact expectations, fixed-cost comparisons and corrections to the survey’s sampling budgets.

## Part V · Learning from models

### 10. AI Feedback, Constitutional AI and Self-Play

Survey §10, Appendices E.7 and F. Which mistakes can a model detect in another answer, and which mistakes can it reinforce?

1. **Sources of AI feedback.** Track the producer, rubric and provenance of critiques, revised demonstrations, rankings and scores. Keep an independently judged set aside.
2. **Constitutional AI.** Implement critique and revision followed by supervised learning. Trace the second stage from judged comparisons to a learned reward and policy update.
3. **An AI preference judge.** Use the difficult-coworker prompt. Normalize the two log probabilities −0.3 and −1.5 over A and B to obtain about 0.769 for A. Swap positions and map the result back to candidate identities.
4. **Training on AI pairs.** Fit a preference model and a direct preference policy on equivalent views of the same data. State how soft labels and ties are handled.
5. **Self-reward and self-play.** Compare iterative self-judging and DPO with SPIN’s use of corpus examples and generations from an earlier policy.
6. **Independent audit.** Test position, verbosity and self-preference effects, correlated errors, drift in scores and loss of answer diversity across rounds.

**Experiment.** The [two recorded AI responses](book/saim/reference/ch10/judges.json) rank six pairs in opposite presentation orders. Reuse the same deletion for all 35 echo drafts in the training half of Chapter 9’s SFT lists. Fit a reward and a direct policy to the same comparisons. Both routes give 85.53% probability to the demonstration on the four-reply menu. The [audit](book/saim/reference/ch10/audit.csv) grades selected replies and their notes independently. The [lab](book/saim/ch10/judge.html) compares a fixed count judge, a judge that reads the current policy and logistic SPIN. The [review](reports/C012/README.md) separates the authored Chapter 3 votes from published human comparisons and the recorded model responses.

### 11. Building a Complete Post-Training Pipeline

Survey §§9–11 and 14, Appendices F–H. Which gains survive when we remove extra samples, a search procedure or a teacher?

1. **Stages and ancestry.** Draw separate arrows for weight inheritance and data generation. Pin parent checkpoints, dataset versions, generation settings, evaluation rules and budgets.
2. **Filtered self-training.** Implement generation, acceptance and retraining cycles. Examine STaR’s rationalization step and the distinction between growing and improving a dataset in ReST.
3. **Distillation.** Derive imitation of teacher responses and matching of teacher distributions. Vary temperature and teacher coverage. Test omitted probability mass and vocabulary alignment.
4. **Mixed recipes.** Chain cold-start SFT, reasoning RL, selection, another supervised stage and mixed-objective refinement. Measure each transition against the last checkpoint.
5. **Production cases.** Reconstruct InstructGPT, Llama 2, Llama 3, DeepSeek-R1 and Qwen3 stage by stage. Annotate published details, unknowns and differences between response and logit distillation.
6. **Integration.** Run the compact pipeline from saved inputs, repeat from a checkpoint and recover identical evaluation inputs. Keep intermediate datasets and failed examples inspectable.

**Experiment.** Reconstruct the teacher from Chapter 10’s responses. On the same four replies, train only the opening distribution. A [study of four students](book/saim/reference/ch11/students.csv) over 16 paired seeds and four updates gives 84.37% strict word passes for filtered training, 79.61% for direct RL, 77.31% for response imitation and 77.29% for exact soft targets. The [mixed recipe](book/saim/reference/ch11/mixed.csv) controls the examples and varies the checkpoint that supplies the weights. Use the [lab](book/saim/ch11/pipeline.html) to unlock the frozen decision and compare one draw with search. The [review](reports/C013/README.md) explains the costs, limits and replay checks.

## Part VI · Evidence, limitations and open research

### 12. What Actually Improves a Language Model?

Survey §§11–15 and Appendix H. How much of the apparent progress survives an independent test?

1. **Evaluation design.** Freeze separate tests for instructions, preferences, reasoning, calibration, retention, robustness and efficiency. Diagnose contamination, judge bias and saturation.
2. **Fair comparison.** Match prompts and seeds, document starting weights and budgets, and preserve per-example outcomes. Compare the assumptions of published studies when their rankings differ.
3. **Reward hacking.** Plot proxy reward against independent quality. Probe length, sycophancy, format shortcuts and distribution shift. Compare optimization by selection with optimization by policy updates.
4. **Scaling.** Account for memory, training throughput, generated tokens, preference collection, teacher calls and test-time compute. Distinguish measured costs from projections.
5. **Limits and open questions.** Revisit inverse reinforcement learning, sample complexity, convergence, capability elicitation, transfer, scalable oversight and weak-to-strong generalization. Identify the evidence needed to distinguish competing explanations.
6. **Choosing a strategy.** Return to the sky prompts and test new questions and audiences. Recommend methods conditional on available supervision, verification quality, independent evaluation and compute.

**Experiment.** [Replay Chapter 11](book/saim/ch12/01_main-chapter-code/step_02_paired.py) and compare 5,120 fresh lists with exact conditional expectations. On the child’s question filtering beats direct RL by 4.76 percentage points per draw. With four attempts scored by the old count head it trails by 0.48 points. Return to the two audiences. Both ways of applying the same filtered policy give 84.37% to the child’s target. The technical answer for the physics student receives 21.70% under a shared change and 53.11% when the change is restricted to the child. The [audit](book/saim/reference/ch12/summary.csv) adds the ice question and measures what becomes possible with one supplied topic flag. See the [interactive lab](book/saim/ch12/evidence.html), [review](reports/C014/README.md) and [primary sources](reports/C014/SOURCES.md).

## How the experiments fit together

The [whole-book review](reports/C015/README.md) follows all 72 section tasks. Figures I.6 and I.7 show the training branches and the change of denominator. Chapters 4 and 6 distinguish policies that fit the observations from those that a given model can represent. Chapter 12 keeps the child’s strings fixed under both audience tags and records which earlier stages used the ice sentence.

| Starting point | Change | Hold fixed or account for |
| --- | --- | --- |
| Tiny pretrained model | One supervised demonstration | Answer strings, audience cues, scoring convention and unrelated control |
| Base model | Full SFT or a low-rank update | Data, initialization, tokens and retention probes |
| Frozen SFT checkpoint | Reward model plus PPO or DPO | Preference pairs and independent evaluation, with fresh rollouts charged to PPO |
| One rollout interface | PPO, RLOO or GRPO | Scorer, generation budget, initial weights and sampling settings |
| One optimizer | Learned scorer or verifier | Problem family, output grammar and independent correctness test |
| Saved candidate sets | Voting, outcome ranking or process ranking | Candidate identities and search costs |
| Chapter 9 lists and two recorded AI ballots | Revision, AI preference fitting and repeated updates | Candidate order, fixed word and process checks, judge version and demonstration source |
| Common student | RL, filtered SFT or distillation | Student capacity, teacher cost and single-draw evaluation |
| Saved Chapter 11 policies | Change the selector, audience routing and visibility of the question | Paired seeds, frozen words, unchanged checkers, request mix and total serving budget |

Preserve the seven survey walkthroughs as transparent arithmetic examples. The small reader programs produce a separate record of measured behavior. A published figure carries the original citation, task, metric, budget and limitations. Keep those three forms of evidence visually distinct in the book.

Assign split membership by underlying content before sampling variants. Join predictions by stable task identity and seed. Reject accidental overlap, missing rows, incompatible manifests and duplicated records. Keep repeated replies from distinct draws when the sampling law allows them. Use held-out prompts as the sampling units for prompt-level uncertainty. Keep offline candidate caches separate from fresh online rollouts. Measure variance empirically, especially when two algorithms use different reward normalizations.

## Migration and writing order

1. **Preserve the scientific source.** Keep the supplied archive intact. Use `make sources` for reading copies. Trace section labels, equations, proofs, figures, algorithms, citations and appendix material through the [import map](docs/import-map.csv). The survey loads the reasoning section before AI feedback despite the source filenames.
2. **Establish the book.** Use the supplied SAIM v1.2 design. Maintain the preface, technical introduction, six parts, twelve chapters, visual index, linked solutions and bibliography. Include developed material in the reading edition. Track planned sections in the register.
3. **Build the smallest experiment.** Test Chapter 1's word probabilities and gradient independently. Verify the CPU run and inspect the printed listings. Freeze an SFT parent only after the masking and replay tests in Chapter 2.
4. **Develop Chapters 1–4.** Promote the numerical examples, main proofs and data-flow diagrams into the chapters that need them. Establish an independently tested reward model, exact policy-gradient reference and regularized optimum.
5. **Develop Chapters 5–8.** Verify the paper calculations, reference equality, clipping, reversal, tied groups and adversarial verifier inputs. Run the paired training comparisons and document all unsuccessful runs.
6. **Develop Chapters 9–12.** Integrate search, AI judgments, filtered trajectories and teacher records. Run the final evaluation from frozen manifests. Check every published plot against its original source, including the IMDb and TL;DR panels, AIME decoding rules and matching axes for proxy-reward plots.
7. **Review the full edition.** Complete the 180 solutions, notation, cross-references, diagrams, source permissions and bibliography. Replay all 72 programs, compare transcripts and build the PDF and a fresh Overleaf extraction. Inspect every rendered page and publish the limits of each experiment.

The [mathematical review](reports/C019/README.md) covers the introduction and all twelve chapters, including the assumptions behind the estimators and the finite-update results. The [exercise review](reports/C018/README.md) checks all 180 problems against independent solutions. The exercise review preserved the [437-page layout](reports/C017/README.md). The [citation review](reports/C020/README.md) added a fourth page of references, bringing the book to 438 PDF pages. The [review of all figures and tables](reports/C021/README.md) preserved that pagination. The [code review](reports/C022/README.md) checked the 154 listings and rebuilt all 72 programs’ results from the three-sentence corpus and recorded feedback. The [prose review](reports/C023/README.md) connects the twelve chapters through their checkpoints, examples and evaluation rules.

The [final visual review](reports/C024/README.md) checked all 438 pages, with particular attention to the 265 that changed during the prose pass. The [online edition](https://solari.stat.berkeley.edu/PostTrainingFromScratch/) uses the same pages and links every section to its experiment. The [build guide](website/README.md) describes how the source and published branches share one repository.

The [integration review](reports/C027/README.md) follows the saved replies through Sections 9.6 and 10.6, traces the run in Section 11.6 and audits splits and paired uncertainty in Sections 12.1–12.2. It preserves the original numerical baseline. The complete replay uses the two recorded ballots and needs no external model.

The 450–565 page estimate includes possible supplementary appendices. The [C016 review](reports/C016/README.md) moved the planned Appendix A into the individual chapters. Letters B–H below remain planning identifiers for proposed supplements. The [C015 report](reports/C015/README.md) records the editorial and reproduction checks. Publication rights and permissions remain open.

## Back matter

| Book appendix | Scope | Survey material to adapt |
| --- | --- | --- |
| A (integrated) | Worked solutions after the exercises in each chapter | New work, supported by the chapter calculations |
| B | Notation, probability and optimization reference | §2, parts of B and C |
| C | Extended proofs and theoretical qualifications | §13 and C |
| D | Loss functions and algorithm pseudocode | B, with key algorithms also in the main text |
| E | Extended preference optimization methods | §7 and D |
| F | Production recipes and model comparisons | §§9–11 and F |
| G | Protocols, diagnostics and reproducibility | §§11–14, G and H |
| H | Annotated bibliography and reading pathways | A and the bibliography |

Survey Appendix E becomes the worked examples in Chapters 1–3, 5–8 and 10. Give each main result a nearby figure or numerical check and place its source at the point of use. Follow the [chapter guide](book/saim/latex_book_skeleton/authoring/CHAPTER_PRODUCTION_BLUEPRINT.md) when moving a section into the reading edition.
