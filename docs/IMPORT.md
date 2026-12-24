# Importing PTFS into the SAIM book

Use [the import map](import-map.csv) to find each source, its destination, the proposed edit and the acceptance check. Run `make sources` to expand the [snapshot](../history/README.md). Paths in this document are relative to `build/sources/ptfs/` unless marked as active. Keep the old and new chapter numbers distinct. For instance, source 23 supplies the opening experiment in the new Chapter 1.

## What was recovered

| Material | Decision |
| --- | --- |
| 21 survey chapters and 9 hands-on chapters | Preserve the text as a source. Weave a lab into each method. Replace references to a report, handoff or promised experiment with a worked example or a documented open task. |
| Four appendices | Retain the objective reference, worked numbers, public system descriptions and evaluation protocol as B–E. Add A for solutions and F for systems notes. Move short proofs essential to understanding an update into the chapter. |
| Old page layout, front matter, style aliases and assets | Leave in the archive. Start from the supplied SAIM v1.2 files. Use the original project’s scientific content selectively. |
| 104 bibliography records | Keep the full bibliography in the snapshot. Promote cited records individually after checking original authors, title and venue. Resolve the two keys for arXiv 2312.09390 before using them. The original July 15, 2026 cutoff describes that draft. |
| Two standalone diagrams and plans for figures H1–H10 and tables T1–T10 | Rebuild H1 in Chapters 3 and 12. The pilot adapts H2 for one request. Extend it to an actual candidate cache in Chapter 5. Audit inline diagrams, algorithms and proofs within each chapter as part of its import. |
| 30 runner and notebook pairs | 27 runners explicitly mark themselves as placeholders. The Chapter 23 script looks for two missing functions and can skip its demonstration. Replace the runners with tested steps. Generate optional notebooks only from working code. |
| Package, configurations, tests, protocol notes and earlier snippets | Preserve all tracked files. Reuse small tested functions. Keep prior implementation plans out of result tables. Rebuild listings from the programs that readers execute. |

The [source inventory](../history/README.md) records the available editions and one missing older survey attachment. The active pilot uses the four strings from source 23, the framework from 01–03 and 22, and a new finite policy experiment. The complete original PTFS project is available as a local source archive. Further migration is editorial work.

## Code decisions

| PTFS source | Destination and action | Failure case to test |
| --- | --- | --- |
| `src/ptfs/{schemas,io}.py`, `tasks/{generate,verifier}.py` and the two package initializers | Copied byte for byte to the active [src/ptfs](../src/ptfs). Use v1 as a fixed reference. The pilot adds a separate full-response test. | A correct object followed by text passes the old exact flag. Boolean and integer equality can fool an untyped check. |
| `tasks/generate.py`, `data/generate.py`, `eval/` | Build the Chapter 2 dataset independently of the v1 split logic. Record a canonical content key before assigning a split. Audit overlap by template as well as rendered input. | The original ID includes split and ordinal. Different IDs can hide repeats. The final two template choices overlap the training pool by one. |
| `models/{formatting,logprobs,checkpoints}.py`, `stages/cpt_sft.py` | Derive the minimal Chapter 3 path first. Use the earlier trainer adapters as optional comparisons after checking truncation and target alignment. | Prompt and padding terms must disappear from the loss. Reject a truncated batch with no valid target. |
| `models/distillation.py`, `stages/{distill,self_distill}.py`, `scripts/generate_teacher_cache.py` | Reuse the sparse loss as a comparison. Implement cache construction, soft training and self-distillation. The old entrypoints stop before completing these paths. | Track omitted teacher mass, vocabulary agreement and gradient isolation. Recompute the source Appendix B KL from logits before rounding. |
| `data/{views,candidates}.py`, `stages/{selection,dpo,reward_model}.py` | Start Chapters 5, 6 and 8 with one immutable candidate set. Keep choice of winner separate from valid training preferences. | Duplicate strings, ties, a single candidate or a group with no successes should never silently create positive evidence. |
| `configs/experiments/cpu_full.yaml`, `stages/rlvr.py` | Keep the sibling branches. Reuse the leave-one-out calculation. Implement an explicit scorer interface for Chapters 7 and 9. | Both old reward branches select the same implementation. The rollout path calls the verifier directly. A swapped mock scorer must change rewards and policy gradients. |
| `configs/profiles/`, `pipeline.py`, `manifest.py` | Pin model and tokenizer revisions, software versions, parents, data and caches before a comparison. | A mutable revision such as `main` or an implicit latest checkpoint cannot identify a frozen run. |
| `stages/{evaluate,compare}.py`, `eval/metrics.py`, `plots/`, `report/` | Replace plan-writing stages with measured outputs and guards. Join results by ID, then aggregate across seeds. | Require predictions and counts even if a stage says complete. Exclude `scaffold_demo` from experimental tables. |
| `listings/` and the old TeX entrypoint | Regenerate listing copies. Replace old relative paths and missing labels, including `part:hands_on`. | The snippet manifest names old paths. Test source equality and compile from a fresh Overleaf export. |

### Where the planned visuals belong

| Chapter | Source IDs | Inputs needed before drawing |
| --- | --- | --- |
| 02 | H9, T2 | Split counts, template families, per-task predictions and denominators |
| 03 | H1, T1, T3, T4 | Actual parent graph, software and device profile, resolved training settings and digests |
| 04 | T7 | Aligned teacher predictions and student checkpoints |
| 05 | H2, T9 | Immutable candidate IDs, exclusions, transforms and a common SFT parent |
| 06 | H6, T8 | Held-out pair labels, margins, lengths and order swaps |
| 07–09 | H4, H7 | Reward, reference divergence, sampled tokens and strict success per update |
| 10 | H5 | Search calls and single-sample evaluations after distillation |
| 11 | H8 | Measured latency, memory and hardware. Omit GPU claims if unmeasured. |
| 12 | H3, H10, T5, T6, T10 | Eligible branch manifests, matched prompts, compute counts and a fixed failure selection rule |

## How to migrate one section

1. Read the [section task](../book/saim/section_data/section_status.csv) and all mapped source fragments. Inventory their labels, diagrams, citations, assumptions and data dependencies. Record what will be kept, corrected or deferred in the checkpoint report.
2. Reproduce the smallest calculation without relying on the old prose. Write a test that fails on a plausible bug. Implement and run the reader program, then review the actual transcript.
3. Write the section around that result using the [chapter guide](../book/saim/latex_book_skeleton/authoring/CHAPTER_PRODUCTION_BLUEPRINT.md). Rework the figure, proof and example together. Add a linked exercise and check its solution independently.
4. Run the chapter checks, inspect the PDF, update the register and note unresolved claims. Keep the original snapshots unchanged. Promote a section to the reading edition when its dependencies, cross-references and numerical checks travel with it.
