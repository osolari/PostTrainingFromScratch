# Following a reply from selection to evaluation

The [archive review](../C026/README.md) identified five useful additions. They share the same 288 parameters, vocabulary, three training sentences, audience tags, SFT checkpoint and recorded ballots. The original [72 programs and transcripts](../C022/programs.csv) and the 20 generated files remain the numerical reference. No training data, scores or checkpoints from the earlier project enter the experiment.

## A. Replay one group four ways

[Section 9.6](https://solari.stat.berkeley.edu/PostTrainingFromScratch/ch09/6/index.html#candidate-replay) uses the first four entries of each SFT list. The separate fresh draw estimates single-draw performance. The walkthrough includes all 16 seeds and trials 0–63, for 1,024 lists. Fix seed 0 and trial 0.

| Draw | Trace | Word check | RLOO | GRPO |
| --- | --- | ---: | ---: | ---: |
| 1 | M4 | 1 | 2/3 | 1 |
| 2 | M4 | 1 | 2/3 | 1 |
| 3 | I3 | 0 | −2/3 | −1 |
| 4 | O3 | 0 | −2/3 | −1 |

The first maximizer is draw 1. It supplies a possible target. Comparison with draw 2 abstains. Comparison with draw 3 gives a constructed preference for M. The digit reports a claimed inventory. Only the words and termination enter the verifier. With four draws, subtracting the other three rewards’ mean gives four thirds of the deviation from the group mean. The standard deviation with divisor four is 1/2 here. On a constant group both relative signals are zero by convention. All-fail groups keep the selector’s first choice and withhold the target. Both duplicates count. Fresh samples are required after a policy change for the next on-policy estimate.

## B. Find the first miss by a fixed rule

[Section 10.6](https://solari.stat.berkeley.edu/PostTrainingFromScratch/ch10/6/index.html#failure-explorer) uses trials 64–127 only. Of 1,024 SFT lists, 973 have at least one valid reply. The count scorer misses 64. This is 6.58% conditional on coverage and 6.25% of all held-out lists. The 51 lists without a valid reply are outside the selector’s reach.

Sort by numerical seed and trial. At (0, 112) the traces are M3, O4, D3, M3. The count model chooses draw 3 for its repeated “Air”. The fitted model chooses the first M3. It uses the correct words but reports three remaining cards when four remain. The audit keeps the two verdicts separate and never adds these rows to training. The [builder](../../website/walkthrough.py) checks each choice against the saved audit before filtering.

## C. Choose the unit of inference

[Section 12.2](https://solari.stat.berkeley.edu/PostTrainingFromScratch/ch12/2/index.html#evaluation-audit) links to a [standalone diagnostic](../../book/saim/tools/audit_evaluation.py). Run `make audit-evaluation`. Two distinct IDs can encode the same user request. Distinct texts can also encode the same policy input. The constructed overlap check is separate from the evaluation grid.

For each seed, subtract the direct RL arm’s mean first-draw success from the filtering arm’s mean on the same 64 trials. Require exactly one row per seed, trial and arm. The 16 paired differences have mean 0.041015625 and estimated standard error 0.0061968771. Sampling 16 differences with replacement 2,000 times with seed 1729 gives order statistics 51 and 1,950 of 0.0302734375 and 0.0537109375. This exploratory range assumes exchangeable independent paired runs at the fixed question. It has no finite-sample coverage guarantee. Exact summation over the four replies gives a different estimate, 0.047636. Neither comparison estimates generalization to a population of prompts.

## D. Trace the release

Run `make replay-record` and follow the [replay guide](../../docs/REPLAY.md). Each step records its actual direct data parents and identifies its program and outputs. The full run starts from the saved Chapter 10 ballots, regenerates the other files in an isolated directory and compares them byte for byte. It checks the PPO and pipeline restarts. Interrupted or partial records cannot authorize a release.

Book, map and companion builds write local inventories under `build/publication/`. A strict reader build checks those records and the replay before recording the source and output hashes. [Verification](../../website/verify.py) independently checks the exact public file set and the embedded walkthroughs, code, transcripts, links and downloads. Rechecking a staged export reads the existing records. The checks detect stale or mixed builds. They assume the reviewed source tree and local build records are trustworthy.

## E. Keep the checks repeatable

The [checks workflow](../../.github/workflows/checks.yml) separates the experiment, TeX, MkDocs and offline macOS WebKit jobs. The [live workflow](../../.github/workflows/live.yml) checks the published site separately. Both have read-only repository access. Deployment and Overleaf sync remain explicit release actions. The [citation file](../../CITATION.cff) follows the December 2026 title and author information. The [original license](../../src/ptfs/LICENSE) and [notice](../../src/ptfs/NOTICE.md) remain with the retained code.

## Proof and reproducibility

The five revised PDF pages are 304, 344, 384, 396 and 402, printed pages 278, 318, 358, 370 and 376. The other 433 pages match the preceding proof pixel for pixel. The outline, 1,149 internal links, 286 figures, 22 numbered tables, 154 numbered listings and 180 exercise pairs retain their positions. The small four-draw calculation in Section 9.6 is unnumbered.

Independent tensor checks in Chapters 9–12 verified the search distribution, judge fits, policy updates and evaluation calculations. The 416 Python tests cover the existing experiment, overlap and pairing errors, abstention, failed runs, changed parents, missing outputs, unlisted files and incomplete publication records. The 193-file companion was extracted independently, checked across all twelve chapters and used for the bootstrap calculation. The citation file passed CFF 1.2 validation.

## Before retiring the old repository

The tracked [ZIP](../../history/ptfs-da41a4f.zip) preserves the 282 files at the reviewed tip. A separate local Git bundle preserves the earlier revisions. Keep that bundle outside the public reader and retain a durable backup. The integration requires no connection to the old repository. Before deletion, check for any later pushes, linked Projects or work outside Git. The integration does not remove the repository.

## Publication checks

The [deployed reader](https://github.com/osolari/PostTrainingFromScratch/commit/b906827590c65ada9bc53b51cc77956c7b3d22e4) matched the staged export across all 891 served files. The only additional file in the 892-file export is the Pages control file `.nojekyll`. All 438 page images and 308 gallery crops matched the source PDF. The offline ZIP extracted to the same tree. The site check covered 2,362 local destinations.

The [live WebKit results](browser.csv) cover 119 reading routes and 12 labs. Nine reader routes and all twelve labs ran at widths 320, 360, 390, 768, 1024 and 1280. The other 110 routes ran at 1024. All 236 live runs passed. The six-width offline pass also succeeded in 126 runs. WebKit ran on macOS. Mobile widths simulate small screens.

Overleaf revision `9770ab4` includes the five edited sources. A fresh checkout matched the 583 files in the tested source archive. The original survey’s 70 files retained their previous Git tree. Compiling the fetched project locally with pdfLaTeX produced the same outline and identical pixels on all 438 pages.

### Reproducing the reference on different systems

The [first Linux check](https://github.com/osolari/PostTrainingFromScratch/actions/runs/52402499088) passed the tests and transcript comparisons, then stopped when the regenerated full-precision PPO checkpoint differed in bytes. The [diagnostic](check_ppo.py) checks equal parents and metadata, requires byte-identical restarts within one platform, and reports the maximum absolute and floating-point spacing differences for logits and critic values. On the [Linux run](https://github.com/osolari/PostTrainingFromScratch/actions/runs/52402995509/job/162095911922), the maximum logit error was 1.11 × 10⁻¹⁶, or two units in the last place of the corresponding reference value. The critic matched exactly. All 416 tests passed. This check cannot authorize publication. The reader job runs the full byte-for-byte replay on macOS before MkDocs builds.
