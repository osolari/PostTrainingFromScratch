# What to keep from PTFS

The [implementation review](../C027/README.md) follows this original proposal.

**Recommendation.** Retire the old repository after a small, tested migration. Start with a reader walkthrough that replays one saved list of answers and explains one failure. Add stronger checks for evaluation data and published results. Keep the 288-parameter model, the three sentences, the 12 chapters, the SAIM layout and the 72 existing programs.

This is a proposal. The audit changed neither the live site nor the manuscript, training code or Overleaf project. The [file inventory](files.csv) records a decision and content digest for all 282 paths. The [audit observations](checks.json) include the numerical examples below.

| Disposition | Files | Decision |
| --- | ---: | --- |
| Already retained | 8 | Keep the six Python files, license and notice exactly as archived. |
| Adapt an idea or test | 34 | Use as references for work packages A–E. Review each implementation against the current experiment. |
| Defer | 1 | Revisit multi-turn interaction only if a new exercise needs it. |
| Archive only | 239 | Leave the remaining material available in the existing snapshot. |

## What the comparison established

The live `osolari/PTFS` main branch pointed to `da41a4f1ccb0976b6fc8ed3ae616a1c68b8fa954`. A fresh Git export matched the [existing ZIP](../../history/ptfs-da41a4f.zip) byte for byte. All 282 members also matched the files extracted by `make sources`. That command makes the paths in the inventory available under `build/sources/ptfs/`. The [earlier import map](../../docs/ptfs-import-map.csv) records a superseded chapter sequence. Chapter numbers below refer to the current book.

[The historical package](../../src/ptfs) already retains the task generator, verifier, records, I/O helpers and two package initializers. [Snapshot tests](../../tests/test_book.py) check the copies. [Legacy tests](../../tests/test_legacy.py) and the [Chapter 8 checks](../../tests/test_rlvr_checkers.py) preserve the original evaluator alongside the stricter one. The current Chapter 11 already covers sparse teacher alignment and omitted mass. Chapter 12 already checks normalized questions and the information visible to the policy.

All **164 legacy tests passed locally** on the isolated old tree. The chapter tests check importability and callable entry points. They do not run the chapter lessons. Twenty-seven of 30 runners say they are placeholders. Runners 22 and 23 skip missing APIs, and 30 inspects manifests. All 30 notebooks still import the earlier package name `miniposttrain`. No model training or model download was needed for this audit.

## Proposed sequence

| Order | Deliverable | Where it belongs | Ready when |
| --- | --- | --- | --- |
| 1 | A and B together, one interactive walkthrough | Chapters 9–10 in the MkDocs reader | Both examples below replay offline from current records, without adding a new trainer or changing the twelve labs. |
| 2 | C, evaluation checks | Chapter 12 companion and tests | Prompt overlap is exposed, resampling respects the training unit and the published answer is reproduced. |
| 3 | D, evidence and replay checks | Chapter runner, C022 replay and website verification | A successful run can be traced to its parents and a stale, missing or demonstration input fails validation. |
| 4 | E, automated checks and citation metadata | Main repository | A clean checkout runs the checks without models, credentials or publication privileges. |

**Suggested first release.** Ship A and B as a single reader feature. Keep the PDF pagination and the published program outputs fixed. C–E are independent follow-ups. All five can be completed from the archived snapshot even if retirement happens sooner.

### A. What can the same four samples teach us?

**Source.** The old `book/figures/h2_candidate_encodings.tex`, `src/ptfs/data/candidates.py` and `src/ptfs/stages/selection.py` describe several uses of a frozen list. The current introduction and Chapter 11 already explain the conceptual branches. The useful addition is a numerical replay.

**Build.** Add a small panel to the existing Chapter 9 reading page and link to it from Chapter 10. Generate its data at build time from [the Chapter 9 pools](../../book/saim/reference/ch09/pools.csv) and the [trace definitions](../../book/saim/ch09/01_main-chapter-code/step_01_traces.py). Identify the source policy, seed, trial, draw index, verifier and list width. Use `draw1` through `draw4`. The separate `fresh` field is a different draw.

For SFT, seed 0, trial 0, the four codes are **M4, M4, I3, O3**. The letter identifies the reply and the digit is its intermediate inventory note.

| View | Expected result |
| --- | --- |
| Strict outcome reward | 1, 1, 0, 0 |
| Selection and imitation | The first maximizer is draw 1. Its reply can be used as a supervised target. |
| Pairwise comparison | Draw 1 versus 2 is a tie. Draw 1 versus 3 is decisive under the verifier. Mark it as a constructed comparison, separate from the Chapter 3 votes and Chapter 10 ballots. |
| Leave-one-out advantage | 2/3, 2/3, −2/3, −2/3 |
| Standardized reward with population standard deviation | 1, 1, −1, −1 |

Keep duplicates because they contribute to the sample distribution. For pair construction, abstain when text or rewards are identical. If every reply fails, show the original selector's output and withhold the supervised target. A constant-reward group has zero relative signal. Use the frozen group to explain one update at its generating policy. A later on-policy step requires fresh samples.

**Regression.** The old pair builder accepted two identical invalid strings as both winner and loser at reward zero. Its ranking can break ties by ID. Test both cases, keep the book's first-maximum rule, and reject mixed prompts, changed parents or reordered lists with stale provenance.

### B. Why did the selector miss a correct answer?

**Source.** The planned H10 panel in old `book/chapters/29-results-reporting.tex` selects examples by a rule specified in advance. Implement this as a second view of A.

**Build.** Use the [Chapter 10 audit](../../book/saim/reference/ch10/audit.csv) with the existing [split](../../book/saim/ch10/01_main-chapter-code/step_01_records.py). Use trials 0–63 only for training views and 64–127 only for audit. Filter the SFT audit rows to `rule=count`, `any=1` and `V=0`. Sort numerically by seed and trial. Show the first result and allow stepping through the rest.

**Acceptance.** Of 1,024 held-out lists, 973 contain a successful reply. The count scorer misses 64 of those 973. The first miss is seed 0, trial 112. The codes are **M3, O4, D3, M3**. The count rule chooses draw 3, an invalid reply. The fitted rule chooses draw 1, whose final answer passes but whose inventory note fails. Show final-answer success and process success separately. Do not send the audit examples back into training.

### C. Which examples and which trials are independent?

**Source.** Old `src/ptfs/data/generate.py`, `tests/test_data.py` and `src/ptfs/eval/metrics.py`. Keep the current [protocol](../../book/saim/ch12/01_main-chapter-code/step_01_protocol.py) and [paired analysis](../../book/saim/ch12/01_main-chapter-code/step_02_paired.py).

1. **Add a counterexample to split checks.** The archived task ID incorporates the split and ordinal. Different IDs can encode identical questions. Regenerating the old configurations at seed 1729 gave the following counts. Each overlap counts held-out rows whose exact instruction text occurs at least once in training. This measures the old synthetic generator only.

   | Configuration | Distinct training instructions / training rows | Test overlap | Nominal out-of-distribution overlap |
   | --- | ---: | ---: | ---: |
   | Smoke | 54 / 64 | 6 / 24 | 3 / 24 |
   | Book | 3,231 / 5,000 | 384 / 1,000 | 78 / 500 |

   Both configurations have zero overlapping training and test IDs. Add a two-row negative test with distinct IDs and repeated text. For a future transfer claim, specify in advance whether the held-out unit is an instruction, template or policy-visible input. Keep the old synthetic data out of the book's training and evaluation sets.

2. **Offer a paired uncertainty exercise.** Reuse [the outcomes](../../book/saim/reference/ch12/outcomes.csv). Validate each `(seed, trial, arm)` key before aggregation. Compute the mean of `first` for each arm over 64 trials within each seed, then resample the 16 paired seed differences. The old helper pairs by position, so inputs must be aligned by key first. Reject missing or duplicate rows. Shuffling rows must preserve the answer.

   For filtering minus direct RL, the sampled difference is **0.041015625**, with paired standard error **0.006196877**. An exploratory replay of the old percentile routine with random seed 1729 and 2,000 resamples gave **[0.0302734375, 0.0537109375]**. Keep this optional and label its resampling assumptions. It measures variability across these paired runs. The exact policy contrast **0.047636** is a distinct quantity. Neither establishes transfer to new prompts.

### D. Can a reader trace a result back to its inputs?

**Source.** Old `src/ptfs/manifest.py`, `src/ptfs/pipeline.py`, `tests/test_reporting.py` and `scripts/export_report_assets.py`.

- Add an optional run record to the [chapter runner](../../book/saim/tools/run_chapter.py) and [full replay](../C022/replay.py). Reuse the [existing program and transcript digests](../C022/programs.csv). Record parent files and digests, input ballots, policy, seed, evaluator version, budget, result status and output digests. Store local environment details separately from deterministic outputs. Keep recorded stdout byte-identical.
- Bind each comparison to its declared parents. Preserve the common SFT parent and distinguish the preference, reward-model and verifier branches. The old pipeline can choose the latest completed run without checking compatibility. A newer incompatible checkpoint must fail.
- Extend [reader checks](../../website/verify.py) to require a positive match between a released asset and its approved record. A test with an empty artifact map still let the old exporter copy an unrelated file. Another test produced a table described as verified from a row with no source. Reject missing sources, mixed demonstration and measured rows, incomplete evaluations, unlisted files and changed bytes. Keep constructed examples and quoted research clearly identified.
- Rebuild 72 transcripts and 20 generated files, preserving the recorded [Chapter 10 ballots](../../book/saim/reference/ch10/judges.json). Check the existing restart cases. No live judge calls are needed.

### E. Keep the useful automation

Use the shape of the old `.github/workflows/ci.yml` and import-boundary test. Start with a read-only pull-request job for `make check replay check-labs`. Separate the TeX and MkDocs builds, the offline macOS WebKit checks, and the post-deployment HTTPS review. Use the [current commands](../../Makefile). Keep publication and Overleaf pushes outside pull-request checks. Replace the legacy citation placeholder with the current title, author and canonical repository URL after confirming the edition metadata. Preserve the [code license](../../src/ptfs/LICENSE) and [notice](../../src/ptfs/NOTICE.md) for reused code.

## Leave in the archive

- Keep the older 30-chapter manuscript, corporate template, bibliography, branding, notebooks, generated listings and placeholder runners out of the active edition. The legacy H1 diagram introduces a continued-pretraining step that the current experiment does not perform.
- Skip the old trainer stack and model profiles. The soft-distillation and self-distillation stages are unfinished. The micro-RLOO path can sample with temperature and nucleus filtering while scoring unmodified policy logits. The current finite reference is the appropriate baseline.
- The legacy evaluation and comparison stages can mark planning artifacts complete. Do not import their demonstration metrics, plot exports or hardware claims as evidence.
- Defer the multi-turn idea from old Chapter 15. If desired later, replay one local transition in the existing card game and separate observations from trainable action tokens. It needs no new model or external tools.

## Verification and retirement

- [x] Confirm the authenticated old repository had one branch, three commits, no tags or releases and no additional branches. Verify the current ZIP and all contents against Git.
- [x] Save an independent local Git bundle and restore it into an empty bare repository. Compare object inventories and run Git integrity checks. The two earlier revisions remain recoverable. The ZIP alone contains only the final tree.
- [x] Check repository metadata. No issues, pull requests, milestones, forks, packages, deployments, webhooks or retained Actions artifacts were listed. The wiki, Pages and Discussions were disabled. Two older CI runs were marked failed. Their job records gave no failing step. The local test result is independent.
- [ ] Before deletion, check linked GitHub Projects separately. The available login lacked project-read access. Confirm any untracked raw data, model caches, source archives or unpushed work worth keeping in other checkouts. Git cannot back up those files.
- [ ] Accept the selected work packages or explicitly defer them. Run the current book, lab and website checks after implementation. Keep the original outputs untouched unless a separate editorial review approves a change.
- [ ] Recheck the old branch tip and refs for newer work. Verify a durable copy of the local bundle outside temporary build storage. Remove `osolari/PTFS` only after the author confirms retirement. Leave `osolari/PostTrainingFromScratch`, its `gh-pages` branch and the linked Overleaf project intact.
