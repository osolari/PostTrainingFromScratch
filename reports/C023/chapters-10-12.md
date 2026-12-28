# Prose review of Chapters 10–12

The revised chapters follow the same candidate through judging, training and evaluation, then return to Chapter 1's two readers.

## Chapter 10

- **10.1** The opening now names Chapter 9's SFT list at seed 1, trial 36. The two copies of the technical answer show why a judge that sees only words cannot recover the right inventory note. The text distinguishes 627 unequal pairs from six distinct comparisons.
- **10.2** The comparison between two copies of the checkpoint isolates the deletion. Comparing either copy to the parent also measures another training step. The text explains which factors cancel in the echo ratio.
- **10.3** The coworker example introduces log probabilities because the saved ballots supply only categorical choices. The transcript averages aligned log odds. Pooling label probabilities would give a different weight to each order.
- **10.4** The six smoothed targets motivate a consistency test. Even when the gradient rounds to zero, the fitted probability for O over D exceeds its target by 0.36848 − 1/6.
- **10.5** The fixed judge and the changing judge make the same first update. The explanation identifies which coefficient crosses the threshold in each later round and what changes under SPIN.
- **10.6** Restoring the notes resolves the opening example. The last paragraph keeps the audit lists separate from the revised policy and fitted score used in Chapter 11.

## Chapter 11

- **11.1** The student is the smaller model. Its generator, starting weights and frozen second decision have different roles.
- **11.2** Draws 3–6 are now explicit. The first eight winners all pass the word check. Each teaches the same opening, increasing opportunities to repeat. Matching the winners' opening frequencies and matching their pass rate are different objectives.
- **11.3** The hard and soft comparison starts from the unfiltered teacher. The text identifies where the frozen split moves probability from M to D and why reverse KL favors fewer Air openings.
- **11.4** Both starting checkpoints now appear before the diagram, making clear that the two students see the same winners.
- **11.5** The Llama 2 and DeepSeek-R1 passages describe reported choices in the third person. The Qwen3 comparison separates accuracy from coverage on 30 questions.
- **11.6** The answer to the worksheet puzzle leads to the missing physics prediction. Replaying every training run cannot supply that prediction.

## Chapter 12

- **12.1** The physics student is the second reader. M and O stay attached to the same strings as the audience changes. The child example holds hit rate fixed while Brier loss doubles.
- **12.2** The exact and sampled gains have the same estimand over training runs. The paired test shows how disagreements can cancel in the total.
- **12.3** Both models lie beyond the four-draw optimum. One echo can displace a correct reply even as coverage rises.
- **12.4** The 150-request example states the decision under both schedules at the middle lookup price. The early rule needs a recognizable success.
- **12.5** Zero observations can fit either a rare event or a menu exclusion. The two ways of applying the first-word update are explicit assumptions about deployment.
- **12.6** The closing page answers Chapter 1 quantitatively. The same gain for the child can leave the technical response at 53.11% or reduce it to 21.70%. The ice experiment then changes the question while keeping the reader fixed.

The cache test, temperature solution and paired-audience exercise now name the relevant order, probability and model explicitly. Comparison with the starting sources found no changes in the displayed mathematics, citation commands, tables, listing and transcript calls, labels, solution links or explicit page breaks.
