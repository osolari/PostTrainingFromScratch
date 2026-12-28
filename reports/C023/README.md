# C023 · Prose and continuity across twelve chapters

The first chapter asks how teaching a model to answer a child affects a physics student. The last chapter answers the question under two ways of applying the same training update. Both give the child the intended answer 84.37% of the time on the four-reply menu. The physics student's chance of getting the technical explanation is 21.70% if both readers share the change and 53.11% if only the child receives it. The difference depends on an assumption the child-only data cannot settle.

## What changed in the writing

The review covered all 72 sections, including the worked examples, exercises and solutions. Most repetition came from explaining the same setup before each calculation. The revised passages start with the decision facing the reader, identify what changed in the experiment and use the calculation to settle the question. Short reminders remain where the same notation could refer to different experiments.

- [Chapters 1–3](chapters-01-03.md) follow the two readers from a single demonstration through supervised fine-tuning and the first learned reward.
- [Chapters 4–6](chapters-04-06.md) track the repeat through exact credit assignment, PPO and direct preference fitting.
- [Chapters 7–9](chapters-07-09.md) separate group sampling, verification of the submitted words and verification of the work.
- [Chapters 10–12](chapters-10-12.md) follow the saved candidates through judging and training, then return to both readers.

## Reading across the exercise breaks

The numbers below are printed pages. Each pair connects the last page of exposition to the next chapter's opening. The intervening pages contain that chapter's exercises and solutions.

| Chapters | Pages | Connection |
| --- | --- | --- |
| 1 → 2 | 17 → 24 | Recover the six targets from a conversation. Start from the original counts again and distinguish a teacher's stop from a cut in the record. |
| 2 → 3 | 46 → 53 | Keep the balanced four-step policy. A demonstration supplies one reply. A vote tells us which of two replies a judge preferred. |
| 3 → 4 | 78 → 85 | Set aside the filtered copies. Condition the original supervised policy on four replies. Use the fitted count reward to give separate credit to the first two words. |
| 4 → 5 | 108 → 115 | Replace the enumerated tree with 32 draws. The exact initial value includes the repeat even when no sample contains it. |
| 5 → 6 | 141 → 148 | Keep PPO for comparison. Start again from the supervised reference and use the 28 decisive votes directly. The fourth reply never appeared in those votes. |
| 6 → 7 | 177 → 184 | The count head gives the fourth reply a score. Even with that score known, a fresh group can miss the reply. |
| 7 → 8 | 212 → 219 | Restart the same GRPO trainer from the same logits. Reproduce the learned-reward run before substituting a checker. |
| 8 → 9 | 248 → 255 | Keep the word checker. Save an inventory note so two identical answers can be distinguished by the correctness of the work. |
| 9 → 10 | 286 → 293 | Start with a specific saved list. Hide the notes from the judge and preserve the complete records for the audit. |
| 10 → 11 | 324 → 331 | Keep the audit lists separate. Use the revised generator and fitted score to train a smaller model whose second decision is fixed. |
| 11 → 12 | 361 → 368 | Replay the child experiment. The physics student's prediction requires an assumption about how the update applies to another reader. |

## Checks on the revised edition

- Compared the chapter sources with revision `afb9a69`. The displayed equations, table contents, headings, citation calls, figure inputs, listing ranges, output excerpts and exercise links are unchanged. Only source line numbers changed in the mathematical, citation, visual, listing and output indexes.
- The [page inventory](pages.csv) covers 438 pages. All 1,012 LaTeX labels retained their pages and the PDF outline is unchanged. All 1,149 internal links resolve, including both directions of the 180 exercise–solution pairs. Page bounds were checked throughout, with visual inspection of selected pages including all chapter openings.
- All 397 reader tests and the twelve lab checks passed. Replaying the 72 programs reproduced the transcripts and all 20 generated files. The two saved Chapter 10 ballots remain fixed inputs.
- The local PDF and a separate build from the Overleaf archive passed the publication checks. The review adds no new training or evaluation results.
