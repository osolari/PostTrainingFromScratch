# Post-Training from Scratch

**Proposed book plan · C001**

[Read the pilot](book/saim/latex_book_skeleton/chapters/ch01/chapter.tex) · [Track 72 sections](book/saim/section_data/section_status.csv) · [Trace 42 inputs](docs/import-map.csv) · [Inspect the import audit](docs/IMPORT.md)

## What the reader will be able to do

Take a small language model, teach it to answer structured requests, and determine which part of training improved its behavior. A reader who knows Python, elementary probability and derivatives should be able to implement each central loss, find a failure by inspection, and reproduce one controlled comparison on a CPU. Introduce tensor operations and reinforcement learning as they become necessary.

The opening experiment asks a sorting assistant for a single JSON object. The original verifier counts two replies as exact. The caller accepts only one. Two policies trained on different replies achieve the same loss, yet their chances of satisfying the caller move in opposite directions. The closing experiment returns to that request with a trained decoder and unfamiliar inputs. Did the model learn to sort, learn the format, or learn to exploit the scoring rule?

**Editorial choice.** Follow the MoE book's twelve chapters with six runnable steps each. Integrate PTFS's nine laboratory chapters into the relevant theory chapters. Show the argument, diagram, derivation, implementation and failure together. Keep longer proofs, extra variants and systems case studies available in appendices. Include only developed material in the reading PDF. Chapter 1 is a working pilot, and the other eleven chapters are planned.

## The reading order

The source numbers below refer to the original PTFS chapters. The [file map](docs/import-map.csv) gives the treatment and acceptance check for each input. The [section register](book/saim/section_data/section_status.csv) gives each step a concrete reader task.

### Part I · Establish the task and the model

| Ch. | Question and construction | PTFS inputs | Evidence the chapter must leave behind |
| --- | --- | --- | --- |
| 01 · Four replies and one update | Which reply should become the training target? Score four strings, form three kinds of feedback and update a four-way policy. | 01–03, 22–23 | A reader reproduces the same loss and different success probabilities, then changes the step size by hand. |
| 02 · Build a verifier you can trust | Can a response earn points while failing the request? Generate arithmetic, list and logic tasks. Split before rendering prompts. Test exact content, syntax, types and units separately. | 06, 23, App. D | A versioned task set, a disjointness report, a table of adversarial replies and a baseline scoring command. |
| 03 · From next tokens to instructions | Which tokens should contribute to learning? Build a tiny causal decoder, pretrain on generated text, compare continued pretraining with supervised fine-tuning (SFT), and freeze a parent. | 04, 16, 24 | A shifted-label example, a prompt-mask test, a fixed-batch training curve, saved weights and identical logits after reload. |

### Part II · Change the data

| Ch. | Question and construction | PTFS inputs | Evidence the chapter must leave behind |
| --- | --- | --- | --- |
| 04 · Learn from a teacher | What does the second-most-likely token tell us? Compare hard imitation with soft distillation, temperature and truncated teacher distributions. | 05, 19, 25, App. B | Recomputed three-token KL, a dense versus full-vocabulary sparse check and matched student runs with teacher cost. |
| 05 · Select, then imitate | Does success survive when we stop sampling multiple answers? Cache candidates once, return the best of K, then train on accepted answers with rejection-sampling fine-tuning (RSFT). | 07, 18, 22, 26–27 | A replayable candidate set, deterministic tie and empty-group tests, and single-sample evaluation after training. |
| 06 · Learn a reward model | Can a learned judge distinguish correctness from verbosity? Build pairs, fit a scalar scorer and test human, rubric or AI labels where available. | 06, 13, 26 | Frozen scorer, held-out pair accuracy, order-swap check, calibration and length analysis. Preserve disagreements. |

### Part III · Change the update

| Ch. | Question and construction | PTFS inputs | Evidence the chapter must leave behind |
| --- | --- | --- | --- |
| 07 · From sequence rewards to PPO | How does the last reward reach the first token? Start with a two-action Markov decision process. Derive the KL penalty, returns, values and advantages before introducing proximal policy optimization (PPO). | 02, 08, 19 | One hand-computed trajectory, a tested critic and a clipped update. Verify that changing the learned scorer changes the reward. |
| 08 · Direct preference optimization | Can the policy use pairs directly? Solve the finite KL-regularized optimum, state support and preference assumptions, derive DPO and revisit fixed versus refreshed pairs. | 02, 09–10, 18–19, 26 | Reference-equality loss of log 2, reversed-pair check, and absolute chosen and rejected log probabilities beside the margin. |
| 09 · Learn from verifiable rewards | What can a group of attempts teach us? Replace the scorer with a verifier, then compare leave-one-out (RLOO) and group-relative (GRPO) advantage estimates. | 11–12, 18–19, 27 | An enumerated binary example, fresh rollout identities, zero-variance group counts and a matched estimator comparison. |

### Part IV · Repeat, act and evaluate

| Ch. | Question and construction | PTFS inputs | Evidence the chapter must leave behind |
| --- | --- | --- | --- |
| 10 · Search and self-distillation | Does a policy retain a search advantage? Compare final and step checks, bounded search, verified trace imitation and a frozen teacher with additional context. | 05, 14, 28 | A search tree, complete token and verifier counts, checkpoint ancestry and direct-answer evaluation with search disabled. |
| 11 · Train a tool user | Which tokens belong to the policy? Build a deterministic calculator and stateful tool, mask observations, replay failures and account for memory and latency. | 15–16, App. C | Replayable successes and failures, an observation-mask test and separate measured and estimated resource costs. |
| 12 · Which intervention worked? | Compare siblings of the SFT parent on the same requests. Evaluate retention, uncertainty, cost and failure cases. Return to the four replies. | 03, 17–22, 29–30, App. D | One command regenerates the tables and plots. The closing recommendation states the task, budget, comparison and limits of the evidence. |

**Back matter.** A holds linked solutions. B collects objectives, notation and assumptions. C reproduces numerical examples at full precision. D decomposes published systems with citations and explicit unknowns. E documents evaluation, uncertainty and manifests. F covers adapters, hardware profiles and scaling calculations. A short glossary and index should connect terms such as “reference policy” to their first worked use.

## The experiment that holds the book together

Begin with the four-outcome example. Move to a small, locally trained decoder for the main exercises. The PTFS profiles for larger pretrained models are optional replication paths. Establish feasibility on the CPU path before setting final model size or publishing speed targets.

```text
Generated corpus → tiny base → continued pretraining → common SFT parent
                       └─────→ SFT without continued pretraining (control)

Common SFT parent
  ├─ fixed training prompts → frozen candidates ┬─ accepted replies → RSFT
  │                                            ├─ stored pairs → DPO
  │                                            └─ stored pairs → reward model
  ├─ fresh samples + frozen reward model → PPO
  ├─ fresh samples + task verifier → RLOO or GRPO
  └─ bounded search → verified traces → self-distillation

Each policy → the same held-out prompts → strict success, errors and cost
```

Arrows carrying data do not imply inheritance of model weights. RSFT and DPO each reload the SFT parent. The scorer is a separate model. Hard and soft teacher transfer have their own common student initialization. Search and tool use have distinct budgets. Log the continuation experiments separately from the matched comparisons.

1. **Freeze the experiment before collecting results.** Record content-derived task IDs, tokenizer, prompt formatter, generation settings, model revision, checkpoint digests, evaluator version, seeds and stopping rules. Keep train, development, held-out and novel-template data separate. Sample offline candidates from training prompts only.
2. **Name the comparison.** First compare the base, continued pretraining and SFT controls. Then compare RSFT with DPO on views of the same candidate set. Compare reward sources using the same estimator, and estimators using the same reward. A PPO-versus-GRPO run that also changes the judge is a pipeline comparison.
3. **Measure the caller's outcome.** Report strict task success per task family, answer correctness, schema compliance, average reward, length, retention and resource use. Keep candidate generation, teacher tokens, judge calls, training tokens and test-time search costs visible. Distinguish single-draw success from success with multiple tries.
4. **Match before aggregating.** Pair by task ID and seed. Report paired differences and their uncertainty, per-seed variation and failed runs. Never treat replies for a shared request as independent test prompts. Reject incompatible manifests, duplicate IDs and demonstration rows.
5. **Publish the counterexample too.** Trace one case where the score rose while strict success failed. If no such case occurred, identify the search scope and retain the Chapter 1 illustrative example under its own label.

## Sequence of work

Each checkpoint ends with a review of its deliverables. Keep the reader path usable while later experiments are under development.

| Checkpoint | Work package | Review decision |
| --- | --- | --- |
| C001 · Local pilot | Preserve the PTFS snapshot. Use SAIM v1.2. Build Chapter 1, the reader, tests and import map. | Review voice, mathematical depth and layout with a complete six-step example. |
| C002 · Evaluation | Finish Chapter 2, approve strict task rules, freeze split version 1 and write the first reusable evaluation command. | A deliberately leaked example and a trailing-text shortcut must both be caught. |
| C003 · Parent | Finish Chapter 3. Measure CPU time on a small run, pin the environment and save the corpus, vocabulary, base and SFT parent. | A clean checkout can replay the trace and recover the same predictions. If the model cannot produce usable replies, fix data or capacity before collecting comparison pairs. |
| C004 · Offline learning | Develop Chapters 4–6. Freeze aligned teacher records, candidates, preferences and a reward model. | Inspect a sample of accepted and rejected pairs, teacher coverage and judge failure cases. Block learned-reward claims if the scorer fails its predeclared criteria. |
| C005 · Preferences and RL | Develop Chapters 7–9. Establish the small numerical checks before live sampling. Run initial matched branches. | Confirm distinct scorer paths, policy identities and sample freshness. Review the plots of margin, likelihood, KL and strict success together. |
| C006 · Longer tasks | Build Chapters 10–11, search budgets, environment replays and observation masks. | Compare direct answers before and after search distillation. Validate every state transition in a fixed tool trace. |
| C007 · Comparison | Finish Chapter 12 and appendices B–F. Freeze the study protocol, run paired seeds, regenerate figures and write bounded conclusions. | Rebuild the comparison from raw records on an independent checkout and resolve discrepancies. |
| C008 · Release candidate | Complete exercises and solutions, source checks, captions, bibliography, notation, index and reader review. | Verify all 72 steps, clean builds, printed pages, links and redistribution rights. Prepare separate book, companion and source archives for review. |

### Start C002 here

1. Run `make sources` and `make check`. Open `build/sources/ptfs/book/chapters/23-environment-data.tex` beside the [pilot](book/saim/ch01/01_main-chapter-code). Preserve the four existing responses as regression cases.
2. Write failing fixtures for duplicate keys, extra text, Boolean integers, incorrect units, repeated task content under different IDs and a template appearing in both training and novel-template sets.
3. Build six Chapter 2 programs in [register order](book/saim/section_data/section_status.csv). Start with list sorting. Bring in arithmetic and logic after the first strict evaluator passes. Keep the imported v1 verifier unchanged for historical comparisons.
4. Save a tiny deterministic data fixture, a split audit and per-example predictions. Use the fixture to test a shuffled join and a missing prediction. Draw one figure showing how a latent task becomes several feedback views without changing split membership.
5. Write the six sections with a calculation, diagnosis and implementation exercise. Link each answer. Register the working chapter in the manuscript, runner checks, parameters and status ledger. Build the PDF and test the local Overleaf ZIP before review.

The [production guide](book/saim/latex_book_skeleton/authoring/CHAPTER_PRODUCTION_BLUEPRINT.md) defines how a chapter moves from source notes to a reader-tested draft.
