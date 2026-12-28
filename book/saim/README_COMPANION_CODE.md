# Who is asking?

Both explanations of the blue sky occur once in a three-sentence corpus. A teacher shows the model how to answer a child. What changes when a student asks?

Each chapter has one self-contained HTML lab. Open the file in a browser with JavaScript enabled. The expandable sections show how the displayed numbers are calculated. The book places each group of 15 worked solutions directly after that chapter’s exercises. Select a solution heading to return to its question.

## Chapter 1 · Try it in a browser

Open [sky.html](ch01/sky.html) locally. No installation, server or network is required. Choose **Child** at a learning rate of one and read the student column. Switch to **Both** and look for the change of sign. Set the rate to zero to recover the starting scores. Every setting starts again from the same counts.

## Which probabilities should agree?

Figures I.6 and I.7 on pages xiv–xv trace the checkpoints. Check the child’s plain answer, including its stop. Chapter 2 assigns it probability 0.026509. All four selected replies together have probability 0.049563. Dividing the first number by the second gives the Chapter 4 reference share of 0.534866 up to rounding. Among menu replies starting with “Air”, the plain answer has probability 0.968654. The remaining replies in that branch repeat “Air”.

In Chapter 3 the letter M names the explanation matched to the reader. Chapter 12 keeps the child’s four strings fixed under both tags. M still starts with “Air” and O starts with “Rayleigh”. The correct sky answer for the physics student is now O. The ice sentence was absent from the Chapter 2 supervised updates. It was present in the original counts and in 343 Chapter 10 training targets.

## Run the twelve chapters in Python

Run these commands from the folder containing `book/`, either in the repository or after extracting `Chapters-1-12-Tiny-Lab.zip`. Use Python 3.10 or newer. The Python standard library is sufficient. Keep all twelve chapter folders and `reference/` together.

Chapter 3 loads the four-step policy saved by Chapter 2. Chapter 4 loads both that policy and the scorer from Chapter 3. Chapter 5 checks both against the exact paths from Chapter 4. Chapter 6 trains directly from the Chapter 2 checkpoint and the six Chapter 3 rows. It uses Chapter 5’s saved study for evaluation. Chapter 7 returns to the SFT checkpoint, uses the frozen count score and checks its PPO and DPO controls against both earlier studies. Chapter 8 replays Chapter 7’s GRPO run with the learned score before changing the reward. Chapter 9 holds the SFT and Chapter 8 policies fixed, adds an inventory note and compares ways of choosing among their replies. Chapter 10 reuses the candidate lists, replays two AI judgments per word pair and audits the selected replies with the earlier checks. Chapter 11 rebuilds the revised policy, fitted reward and teacher from that feedback. Each student learns which word to use first. Chapter 12 reruns those students, varies the selector and returns to the original two audiences.

```bash
python3 book/saim/ch01/01_main-chapter-code/step_06_update.py
python3 book/saim/tools/run_chapter.py 1 --check
python3 book/saim/tools/run_chapter.py 2 --check
python3 book/saim/tools/run_chapter.py 3 --check
python3 book/saim/tools/run_chapter.py 4 --check
python3 book/saim/tools/run_chapter.py 5 --check
python3 book/saim/tools/run_chapter.py 6 --check
python3 book/saim/tools/run_chapter.py 7 --check
python3 book/saim/tools/run_chapter.py 8 --check
python3 book/saim/tools/run_chapter.py 9 --check
python3 book/saim/tools/run_chapter.py 10 --check
python3 book/saim/tools/run_chapter.py 11 --check
python3 book/saim/tools/run_chapter.py 12 --check
```

The first command runs the Chapter 1 comparison. The other commands run each section in a separate process and compare the output with the transcripts for [Chapter 1](reference/ch01), [Chapter 2](reference/ch02), [Chapter 3](reference/ch03), [Chapter 4](reference/ch04), [Chapter 5](reference/ch05), [Chapter 6](reference/ch06), [Chapter 7](reference/ch07), [Chapter 8](reference/ch08), [Chapter 9](reference/ch09), [Chapter 10](reference/ch10), [Chapter 11](reference/ch11) and [Chapter 12](reference/ch12). New transcripts go under `book/saim/runs/`.

### Chapter 1 · Changing the audience

| Step | What the program adds | Check |
| --- | --- | --- |
| [1. Fit the model](ch01/01_main-chapter-code/step_01_model.py) | Count transitions. Add an audience row to each previous-word row. | Three opening words have equal probability. |
| [2. Score a sentence](ch01/01_main-chapter-code/step_02_score.py) | Supply each correct prefix and sum natural log probabilities. | Five visible words give six predictions. |
| [3. Label a record](ch01/01_main-chapter-code/step_03_records.py) | Compare a demonstration, a ranking and a length rule. | Both explanations meet the length rule. |
| [4. Differentiate](ch01/01_main-chapter-code/step_04_gradient.py) | Accumulate one error in two rows. | The derivative for the child and Air is −37/64. The opening logit for spreads rises while its probability falls. |
| [5. Compare audiences](ch01/01_main-chapter-code/step_05_audience.py) | Increase one shared opening logit. | Both margins gain one nat. Their difference remains zero. |
| [6. Update and intervene](ch01/01_main-chapter-code/step_06_update.py) | Fit one or two examples and restore one parameter block at a time. | Restoring the shared rows brings the student margin back to zero. Four learning rates give the coordinates of Figure 1.6. |

A margin is the plain sentence's log probability minus the technical sentence's log probability for the same reader. A positive margin favors the plain sentence. The gap is the child margin minus the student margin. The score for Ice measures a third familiar sentence excluded from both demonstration batches.

### Change one line

In the sixth file, try replacing `[DEMO]` in the definition of `one` with `[REVERSE[:2]]`. Predict the two signs first. Run just the first command. The new student-only demonstration should push both margins below zero. Restore the original line before comparing against the reference transcripts again.

## Chapter 2 · Did the teacher mean to stop?

Open [masks.html](ch02/masks.html) locally. Choose **Deliberate stop**. In the short reply, find the target below “light”. Switch from **Tokens** to **Records**. The stop keeps its label but its weight changes from 1/11 to 1/10. Then try cutting the long reply after “light”. The loader knows the answer was cut and rejects that record. With **Prompt only** there are no target words at all.

| Step | What the program adds | Check |
| --- | --- | --- |
| [1. Build conversations](ch02/01_main-chapter-code/step_01_dialogues.py) | Split by content before varying wording or audience. | Both sky requests stay together. |
| [2. Make the mask](ch02/01_main-chapter-code/step_02_masks.py) | Shift next-token labels, count stops and pad after shifting. | The two complete rows have six and five targets. |
| [3. Choose an average](ch02/01_main-chapter-code/step_03_loss.py) | Calculate loss and all derivatives with either denominator. | At a controlled probability of 0.48 the two gradients for “light → around” disagree in sign. |
| [4. Train and resume](ch02/01_main-chapter-code/step_04_train.py) | Accumulate at fixed weights, take four steps, save and resume. | All 288 weights agree. The ice sentence loses probability. |
| [5. Fit two adapters](ch02/01_main-chapter-code/step_05_lora.py) | Fit 34 numbers, merge with the correct scale and check all 512 logits. | Both losses fall. The common direction leaves the rankings tied. |
| [6. Choose a parent](ch02/01_main-chapter-code/step_06_compare.py) | Vary the schedule at the same total of 48 targets. | Swapping labels reverses both rankings. Rewording alone has no effect. |

### Save your own copy

Run this from the same directory as before. Choose a new filename to keep earlier runs.

```bash
python3 book/saim/ch02/01_main-chapter-code/step_06_compare.py --save my-sft.json
```

The program saves the row and output orders, 288 weights, format version and completed step count. Compare it with the [reference policy](reference/ch02/sft_parent.json). Both start from the three-sentence counts and use four steps of size one on the two complete sky demonstrations. The model sees the reader tag and previous word only. Ice appeared in pretraining, so its score measures retention of a familiar answer.

## Chapter 3 · How many chances should we give a scorer?

Open [selection.html](ch03/selection.html) locally. Start at five draws and choose **64**. Count falls from 89.84% to 32.71%, while Guarded approaches 100%. Switch the audience to see the same pattern with the other opening word. Each draw in the interactive exercise is conditional on the four listed replies. The programs also test what happens when the model may generate any word.

| Step | What the program adds | Check |
| --- | --- | --- |
| [1. Record votes](ch03/01_main-chapter-code/step_01_votes.py) | Load the supervised policy, score complete strings and keep ties separate. | The four strings carry only 4.96% of the mass per tag. |
| [2. Rank the replies](ch03/01_main-chapter-code/step_02_choices.py) | Compute pair and full ranking probabilities. | The six orderings sum to one. A common shift preserves them. |
| [3. Fit the head](ch03/01_main-chapter-code/step_03_head.py) | Accumulate loss, gradient and Hessian. Take six Newton steps. | The coefficients agree with log 6 and log 2. |
| [4. Reverse the pair](ch03/01_main-chapter-code/step_04_reverse.py) | Compare the supplied survey scores with the fit. | Swapping display order preserves the loss when the label follows the text. |
| [5. Evaluate](ch03/01_main-chapter-code/step_05_audit.py) | Test a new wording, a different topic and a repeated cue. | Two scorers fit every training pair equally well and disagree about repetition. |
| [6. Select and train](ch03/01_main-chapter-code/step_06_select.py) | Compute exact winner probabilities, sample new answers and fit separate policy copies on accepted texts. | The count head selects one repeated opening among the eight stored winners. The guarded rule selects none. |

### Rebuild the scorer

```bash
python3 book/saim/ch03/01_main-chapter-code/step_03_head.py --save my-reward.json
```

Compare the file with [reward.json](reference/ch03/reward.json). The votes are constructed for this exercise. The file stores the two learned coefficients, feature order, pair counts, tie rule and fit settings. The later steps check the frozen file before running. The original [SFT policy](reference/ch02/sft_parent.json) remains unchanged.

## Chapter 4 · Which word earned the reward?

Open [control.html](ch04/control.html). Hold the child tag fixed. Read the chance of starting with “Air” and the conditional chance of repeating it. Multiply the two to predict the probability of D. Lower β to 0.50 and check again. Switch from the fitted count reward to exact match. The scale changes as well as the ranking. The optimum on the tree can give the echo more probability than M. Proposition 4.1 explains why the original bigram cannot.

| Step | What the program adds | Check |
| --- | --- | --- |
| [1. Condition on complete paths](ch04/01_main-chapter-code/step_01_tree.py) | Load both frozen checkpoints and recover the two decisions. | Local masking misses the correct opening probability by over 11 percentage points. |
| [2. Compute the gradient](ch04/01_main-chapter-code/step_02_scores.py) | Differentiate the five logits and the original conditional table. | The start-row derivative for Air agrees with the root derivative. The child-row derivative differs. |
| [3. Compare baselines](ch04/01_main-chapter-code/step_03_values.py) | Sum exact values and advantages. Minimize the trace of the gradient covariance. | At the fork the two weights in the optimal baseline are reversed. |
| [4. Compute GAE](ch04/01_main-chapter-code/step_04_gae.py) | Predict the same value after Air Air as after Air. | At λ = 0 the mean repeat gradient falls to 0.000942. At λ = 1 it recovers. |
| [5. Solve the distribution](ch04/01_main-chapter-code/step_05_gibbs.py) | Tilt the reference and compute the divergence. | D overtakes M below β ≈ 0.52226. |
| [6. Check training](ch04/01_main-chapter-code/step_06_control.py) | Compare 4,096 paired batches per size, then train on exact expectations. | After 200 steps with β = 1 the gap is below 2 × 10⁻¹¹. |

### Save the exact paths

```bash
python3 book/saim/ch04/01_main-chapter-code/step_06_control.py --save my-control.json
```

Compare with [control.json](reference/ch04/control.json). Each tag has four complete paths in M, O, I, D order. Entry `values[t]` is the value before emitting `tokens[t]` and `values[t+1]` is its successor. The final value is zero. Each advantage uses the initial conditioned policy, γ = 1 and exact one-step values. At initialization the KL payment vanishes. For each tag, `optimum` is a separate analytical target for β = 1. Recompute values under a new policy before using them for fresh rollouts.

## Chapter 5 · Which update does clipping stop?

Open [clipping.html](ch05/clipping.html) locally. After “Air”, choose a repeat logit change of zero. Both ratios equal one. At +1 the repeat term is flat, yet the expected slope is positive. The negative advantage of “spreads” explains why. Try +3, then reset. Change the rollout policy to 10% repeats and return to zero shift. Which probabilities agree now?

| Step | What the program adds | Check |
| --- | --- | --- |
| [1. Recover the two decisions](ch05/01_main-chapter-code/step_01_roles.py) | Rebuild both readers’ paths from the frozen SFT policy and reward model. | The child’s initial values are 1.224526 and 1.847925. |
| [2. Collect a batch](ch05/01_main-chapter-code/step_02_rollouts.py) | Store the tokens, old and reference log probabilities, mask, predictions and end flags. | The 32 draws contain no D. Every live ratio starts at one. |
| [3. Compute targets](ch05/01_main-chapter-code/step_03_returns.py) | Charge each sampled log ratio, bootstrap a cut and run GAE. | At λ = 0.95 the opening estimate on M is +0.570042. |
| [4. Differentiate](ch05/01_main-chapter-code/step_04_clip.py) | Follow both signs of the advantage through the minimum and softmax. | Repeat probabilities of 23% and 60% at the fork give equal surrogate values and opposite true changes. |
| [5. Reuse the batch](ch05/01_main-chapter-code/step_05_train.py) | Shuffle four times and fit the actor and critic on groups of eight. | All 32 opening terms go flat after the first pass. The fork can still change. |
| [6. Compare runs](ch05/01_main-chapter-code/step_06_pipeline.py) | Vary reuse, clipping, scoring and the pretraining term. Evaluate every leaf after each round. | Changing the score of D reverses the repeat gradient on the same 32 test draws. |

### Resume training and rebuild the measurements

From the repository root or the extracted lab, use new filenames for each run.

```bash
cd book/saim/ch05/01_main-chapter-code
python3 step_05_train.py --rounds 8 --save half.json
python3 step_05_train.py --resume half.json --rounds 8 --save resumed.json
python3 step_05_train.py --rounds 16 --save whole.json
python3 step_06_pipeline.py --csv measurements.csv
```

Compare both final files with [ppo.json](reference/ch05/ppo.json). The checkpoint holds the actor, critic and settings at a round boundary. The sampling stream is distinct from the shuffle stream. Round 0 in [study.csv](reference/ch05/study.csv) gives the starting policy. Figures 5.17 and 5.18 average the 16 seed-level measurements at each round. The column `gap` uses the guarded optimum for Guard and the original count optimum for every other setting. The column `count` always uses the original head.

## Chapter 6 · Which replies did we compare?

Open [coverage.html](ch06/coverage.html) locally. For the child with β = 1, increase the echo probability from 2% to 60%. Which voting probabilities change? Which generation probabilities change? At β = 1 the dashed line is at about 44.82%. The original bigram can realize the chosen menu probabilities for this reader only below the line. The tree can realize both settings. Now try β = 0.5. The reference stays fixed. Each slider position constructs a policy that fits the three observed win fractions. The saved PPO run is a separate comparison at β = 1.

| Step | What the program adds | Check |
| --- | --- | --- |
| [1. Invert the optimum](ch06/01_main-chapter-code/step_01_inverse.py) | Use the exact Chapter 4 distribution as a diagnostic. | Taking ice as the origin recovers the four count scores. |
| [2. Fit the observed edges](ch06/01_main-chapter-code/step_02_edges.py) | Use all 28 decisive votes and set the two ties aside. | Changing the echo mass leaves the optimum loss at 0.502121 nats per vote. |
| [3. Differentiate the margin](ch06/01_main-chapter-code/step_03_margin.py) | Check the supplied survey example and the three-to-one row. | The row derivative changes sign at log 3 with β = 1. |
| [4. Train the tree](ch06/01_main-chapter-code/step_04_cache.py) | Mask stopped strings, cache the reference and update five offsets. | The gradient reverses under a flipped outcome at initialization. The first full step raises the echo probability. |
| [5. Follow each reply](ch06/01_main-chapter-code/step_05_drift.py) | Compare tree, independent leaf and tied count logits. | The technical answer gains against ice for the child while both lose probability. |
| [6. Compare with PPO](ch06/01_main-chapter-code/step_06_pipelines.py) | Recover all sixteen saved four-pass policies and compare exact expectations. | Tying the count features nearly recovers the count optimum. The free tree has more exact hits. |

### Rebuild the direct policy and the three trajectories

Start at the repository root or the root of the extracted lab.

```bash
python3 book/saim/ch06/01_main-chapter-code/step_04_cache.py --save my-dpo.json
python3 book/saim/ch06/01_main-chapter-code/step_06_pipelines.py --csv my-trace.csv
```

Compare with [dpo.json](reference/ch06/dpo.json) and [trace.csv](reference/ch06/trace.csv). Each fit uses the same six rows for 256 full-batch steps at rate one. The trace includes step zero for each model. The gap reported by Step 6 always uses the count optimum. For the accompanying four-pass PPO results each run drew 512 fresh replies and trained on minibatches of eight. DPO generated none. All hit probabilities condition on the same four complete texts. No human preference judgments were collected.

## Chapter 7 · What do seven other replies tell us?

Open [groups.html](ch07/groups.html) locally. The first eight draws of Chapter 5 are six matching explanations and two ice sentences. Replace one ice sentence with a repeat of the first word. The six unchanged answers now have zero advantage. Replace the other ice sentence to reverse their original signs. Compare the same group with six correct radii and try a constant group.

| Step | Operation | Check |
| --- | --- | --- |
| [1. One score per answer](ch07/01_main-chapter-code/step_01_sequences.py) | Replay the unshuffled first draws, sum token scores through the stop. | The expected repeat derivative is positive at the SFT policy and zero at the count optimum. |
| [2. Baselines](ch07/01_main-chapter-code/step_02_anchors.py) | Compare the last batch, greedy decode, return mean and score-weighted baseline. | A greedy continuation can differ from the most likely answer. |
| [3. RLOO](ch07/01_main-chapter-code/step_03_rloo.py) | Leave each draw out in turn. Weight the 165 possible histograms by their multinomial probabilities. | The repeat gradient is negative 86.13% of the time even though its mean is positive. |
| [4. GRPO](ch07/01_main-chapter-code/step_04_grpo.py) | Standardize raw rewards before shuffling. Apply clipped token gains and the sampled reference penalty. | Compare exact gradient moments and probe the count optimum. |
| [5. Radii](ch07/01_main-chapter-code/step_05_radii.py) | Score eight supplied numbers. | A tie zeros every relative advantage. The separate penalty can still contribute. |
| [6. Train and compare](ch07/01_main-chapter-code/step_06_groups.py) | Check Chapter 5’s four-pass runs and Chapter 6’s tree. Train RLOO, GRPO and three controls. | Compare exact hits, doubled openings, clean continuations, ice, count score and KL at the same generation budget. |

### Rebuild the group study

```sh
python3 book/saim/ch07/01_main-chapter-code/step_06_groups.py --csv my-groups.csv
```

Compare with [groups.csv](reference/ch07/groups.csv). Every row contains 32 draw identifiers in generation order and measurements at the end of that block. There are 16 seeds and 16 blocks per online run. RLOO and `fresh` update after every group of eight. PPO, GRPO, `six` and `sum` make four passes on each block. The latter two variants divide each response sum by six and one respectively. The flat count records clipped nonzero gains across visits. PPO leaves that column empty because the earlier trainer recorded a different post-pass diagnostic. The peak column gives KL from the start to the end of that block. The printed maximum ranges over blocks and seeds. The earlier DPO checkpoint uses no fresh replies and appears in the [summary](reference/ch07/step_06_groups.txt).

## Chapter 8 · What is the second “Air” worth?

Open [verifier.html](ch08/verifier.html) locally. Use each word of “Air spreads blue light around” exactly once, in any order, then stop. Try **Reordered** and **Missing stop**. Which reply passes the strict check? In the group below, choose **One echo**. With six original answers, one ice sentence and one echo, the echo’s GRPO weight changes from +2 under the learned score to −√3 under the strict check. Switch to the set check and try **Only M and D**. Why does every relative weight under this check vanish?

| Step | Operation | Check |
| --- | --- | --- |
| [1. Define a pass](ch08/01_main-chapter-code/step_01_contract.py) | Compare word counts, word sets, length and original order. Sum all 120 stopped permutations under the SFT checkpoint. | The strict checker accepts all 120. Only one has the original order. |
| [2. Extract an answer](ch08/01_main-chapter-code/step_02_extract.py) | Grade one number with its unit or a JSON object containing a sorted list. | `Final = 6/3` earns both correctness and format credit. A duplicate JSON field fails. |
| [3. Add a bonus](ch08/01_main-chapter-code/step_03_bonus.py) | Add a length bonus to the set check before standardizing seven originals and one echo. | Bonuses of 0.0001 and 0.1 both give the echo a weight of −√7. |
| [4. Calculate the signal](ch08/01_main-chapter-code/step_04_signal.py) | Average the first GRPO gradient over all 165 group histograms under the SFT policy. | The mean repeat-logit derivative is positive for the learned reward and negative for the strict check. |
| [5. Collect and update](ch08/01_main-chapter-code/step_05_protocol.py) | Reuse Chapter 7’s trainer. Track ties, interrupted replies, discarded draws and updates. | At seed zero the learned and strict runs share their first 32 draws. Their second blocks differ. |
| [6. Compare rewards](ch08/01_main-chapter-code/step_06_swap.py) | Replay all 256 GRPO blocks from Chapter 7 and compare five rewards and seven controls. | On the four-reply menu, the strict check raises the mean final probability of the original sentence by 5.63 percentage points relative to the learned score. |

### Rebuild the reward comparison

From the repository root or the root of the extracted lab, run the following command.

```sh
python3 book/saim/ch08/01_main-chapter-code/step_06_swap.py --csv my-swap.csv
```

Compare with [swap.csv](reference/ch08/swap.csv). Each run starts from the same SFT policy conditioned on the four replies and draws 16 blocks of 32 replies. The five main conditions change only the reward. They use the learned count score, strict word counts (V), word sets (L), length (F) or the sum L + 0.1 F. Each row records the training rule and the four final probabilities for that block. The `count` column always evaluates the learned score. The `ties` column counts constant groups before any filtering, while `dropped` counts individual draws.

The [summary](reference/ch08/step_06_swap.txt) reports the mean of the 16 paired differences and its standard error (0.42 percentage points for the 5.63-point gain). Its last test replaces the sky words with the ice words. Both requests reach the policy as the same child tag. Only the evaluator sees the new card.

## Chapter 9 · Which reply survives search?

Open [search.html](ch09/search.html) locally. Choose **M3 against D4**. The letter names a reply. The digit records how many cards the player says remain after the first word. M3 passes the final word check with a wrong note. D4 gives the right count and repeats “Air”. Compare the minimum and product of the three step scores, then choose **Correct the note**. In the last panel, change the number of attempts. The curves there average over fresh draws from the SFT menu, independently of the examples you just edited.

| Step | Operation | Check |
| --- | --- | --- |
| [1. Mark the moves](ch09/01_main-chapter-code/step_01_traces.py) | Add an inventory note to each of the four replies. Test the first word and note, second word and remaining cards separately. | Chapter 8’s verifier sees just the words and stop. Both M3 and M4 pass. Only M4 passes all three local checks. |
| [2. Sample continuations](ch09/01_main-chapter-code/step_02_futures.py) | Estimate the success fraction and the chance of any success in eight draws. Compare SFT with the learned-reward and strict policies at seed zero. | After “Air”, SFT still has a 96.87% chance of a legal reply even if the note is wrong. |
| [3. Fit the scorers](ch09/01_main-chapter-code/step_03_marks.py) | Use eight constructed calibration plays. Add one positive and one negative example to each binary feature cell. | On M3 and D4 the outcome model ties. The minimum step score favors M3 while the product favors D4. |
| [4. Search the tree](ch09/01_main-chapter-code/step_04_search.py) | Compare seven selectors on a fixed list. Use the partial product to bound the score of every descendant. | The bound finds the same M4 as exhaustive search after completing three leaves. A cutoff of 0.6 prunes every path. |
| [5. Limit the budget](ch09/01_main-chapter-code/step_05_limits.py) | Cap the answer length, request extra notes or stop on the first verified success. | Five predictions cannot include both the five words and the stop. Recounting can improve the note while leaving the words unchanged. |
| [6. Replay the pools](ch09/01_main-chapter-code/step_06_pools.py) | Compare selection at four draws and at limits of 32 and 64 units. | In four SFT draws the exact probability of at least one legal reply is 95.32%. The minimum step score selects a legal reply whenever one is present on this menu. |

### Rebuild the candidate pools

Run this command from the repository root or the root of the extracted lab.

```sh
python3 book/saim/ch09/01_main-chapter-code/step_06_pools.py --csv my-pools.csv
```

Compare with [pools.csv](reference/ch09/pools.csv). The 6,144 rows cover three policies, 16 seeds and 128 trials per seed. The SFT policy is the same across seeds. The two trained policies come from the final blocks of [swap.csv](reference/ch08/swap.csv). Each row has a separate `fresh` draw and 16 ordered candidates. A note reports four with probability ¾ independently of the reply. All selectors see the same first four candidates for the fixed-count comparison. Repeated draws count separately and ties go to the first occurrence.

In the [summary](reference/ch09/step_06_pools.txt), `any` measures whether the pool contains a legal reply. `V` checks the selected reply. `all` requires every local check to pass on the selected trace. A generated word, stop, note or scoring call costs one unit. Before another draw, the program reserves enough units for the longest reply and its scoring calls. Different selectors can therefore inspect different numbers of draws under the same cap. These units describe a classroom cost model. The last table gives exact probabilities for fixed counts, separate from the sampled trials.

## Chapter 10 · Does the judge follow the answer?

Open [judge.html](ch10/judge.html) locally. The first two draws from Chapter 9’s SFT list at seed 1, trial 36 are M3 and D4. The original sentence has a bad inventory note. The echo repeats “Air”. The judge sees just the words. Give position A a bonus of +1.8 logits and choose **Swap A and B**. Follow one reply across the two orders. Compare its mean probability with the probability obtained by averaging the two logits first.

| Step | Operation | Check |
| --- | --- | --- |
| [1. Recover the records](ch10/01_main-chapter-code/step_01_records.py) | Read [pools.csv](reference/ch09/pools.csv) and map each A or B vote back to the words. | The [two batches](reference/ch10/judges.json) agree on M above D above O above I. Each batch contains six comparisons in one call. |
| [2. Revise the draft](ch10/01_main-chapter-code/step_02_revise.py) | Replay the first recorded edit on all 35 echoes among 2,048 drafts. Take one masked supervised step from the Chapter 2 parent, with and without revision. | Removing the extra “Air” reduces the target count from 12,323 to 12,288. The [echo probability](reference/ch10/step_02_revise.txt) stays above the parent’s in both runs. |
| [3. Swap positions](ch10/01_main-chapter-code/step_03_judge.py) | Normalize the survey’s coworker scores over A and B. Try an illustrative reverse order. Then use a constructed judge with a fixed position bonus on the sky pairs. | [Conditioning on A or B](reference/ch10/step_03_judge.txt) gives 0.768525 for A. On the sky pairs, averaging logits for the same reply cancels the additive bonus. |
| [4. Fit the same comparisons](ch10/01_main-chapter-code/step_04_fit.py) | Weight the six smoothed labels by their frequencies. Compare a Bradley–Terry score followed by exact KL-regularized optimization with direct preference optimization (DPO). | At β = 1 with the revised reference, both [four-reply fits](reference/ch10/step_04_fit.txt) give M probability 0.855313. Equal weight per pair type gives 0.894844. |
| [5. Repeat the update](ch10/01_main-chapter-code/step_05_rounds.py) | Restart from SFT. Compare the fixed count score, a self-judge that adds the change in log probability since SFT, and SPIN with a smoothed demonstration distribution. | At scale 2 the echo overtakes M in [round 3](reference/ch10/step_05_rounds.txt) with the self-judge and round 4 with the fixed judge. SPIN halves the log-odds error each round. |
| [6. Audit the selection](ch10/01_main-chapter-code/step_06_audit.py) | Apply four selectors to the first four attempts in each reserved list. Check the selected words and all three local steps separately. | Among 1,024 SFT lists, 973 contain M. The recorded ranking selects M on all 973 but returns a [fully valid play](reference/ch10/step_06_audit.txt) on only 742. |

### Replay the feedback and audit

The [stored prompts and responses](reference/ch10/judges.json) let you repeat the calculations offline. One model call evaluated all six pairs and a second call saw the order reversed within each pair. The records contain choices, critiques and revisions. The chapter turns two votes for the same reply into a soft target of (2 + ½) / (2 + 1) = 5/6. This is a smoothing convention. The calls supplied no token probabilities. The earlier [Chapter 3 votes](reference/ch03/reward.json) are constructed examples. No human panel rated these lists.

Take the first two draws from SFT trials 0–63 at each of 16 seeds. Of the 1,024 pairs, 397 have the same words on both sides and contribute no preference gradient. The other 627 appearances set the weights of the six distinct comparisons. Repeated appearances reuse the same votes. Trials 64–127 supply separate lists for the audit. The words and prompt remain familiar.

Run this command from the repository root or the root of the extracted lab.

```sh
python3 book/saim/ch10/01_main-chapter-code/step_06_audit.py --csv my-audit.csv --rounds my-rounds.csv
```

Compare the files with [audit.csv](reference/ch10/audit.csv) and [rounds.csv](reference/ch10/rounds.csv). In the audit, each of three policy families contributes 1,024 lists. The four selectors take the first draw, maximize the Chapter 3 count score, count pairwise wins on the recorded ballot or maximize the fitted score. Ties go to the earliest draw. The column `any` measures whether a legal answer is available, `V` checks the selected words and stop, and `all` checks every step including the note.

The rounds file gives exact one-draw probabilities on the four replies, entropy in nats and the expected count score. The first three rows use the revised policy and its two preference fits. The remaining runs start from the original SFT menu. They use constructed feedback rules and a SPIN target that mixes 75% M with 25% SFT. In the lab, move **Training round** and compare **Pass rate**, **Echo rate** and **Entropy**. The position slider affects only the first panel.

## Chapter 11 · Can one draw replace a search?

Open [pipeline.html](ch11/pipeline.html) locally. With temperature 1, keep **Top 1**. Every target starts with “Air” and continues with “spreads”. Why does the best student still repeat the first word? Choose **Unlock the split after “Air”**. Then compare **Pass rate** and **Echo rate** in the search panel at four and five candidates. That panel always freezes the split. Both panels calculate exact optima on the four replies.

| Step | Operation | Check |
| --- | --- | --- |
| [1. Rebuild the teacher](ch11/01_main-chapter-code/step_01_lineage.py) | Recover the revised policy s and fitted scores u from the [recorded feedback](reference/ch10/judges.json). Check the resulting teacher T against [rounds.csv](reference/ch10/rounds.csv). | Under s, 3.05% of replies beginning with “Air” repeat it. A student that inherits this split can pass at most 96.95% of the time. |
| [2. Filter the replies](ch11/01_main-chapter-code/step_02_filter.py) | In each [archived SFT group](reference/ch11/step_02_filter.txt), keep the first reply with the highest score. Then calculate the winner probabilities for fresh groups drawn from s. | With four fresh draws from s, the winner passes with probability 96.31%. A student that copies the winner’s first-word distribution passes with probability 93.91%. |
| [3. Distill the distribution](ch11/01_main-chapter-code/step_03_distill.py) | Vary temperature and coverage, align labels and compare the two KL directions. | With all four replies at temperature 1, T passes with probability 85.53%. The [forward KL fit](reference/ch11/step_03_distill.txt) reaches 84.07% and the reverse fit reaches 83.98%. |
| [4. Change the parent](ch11/01_main-chapter-code/step_04_mixed.py) | Draw 32 replies from a verifier-guided policy. Keep the better of each pair under u. Fit to the same 16 winners starting from s or from the generator. | At [seed zero](reference/ch11/step_04_mixed.txt), the two students repeat “Air” after “Air” with probabilities 3.05% and 1.15%. The parent supplies this decision. |
| [5. Trace published recipes](ch11/01_main-chapter-code/step_05_recipes.py) | Trace the weights, data, feedback and reported budget for selected stages from five reports. | The [audit](reference/ch11/step_05_recipes.txt) catches a generator substituted for a base checkpoint and a text label substituted for teacher logits. |
| [6. Train and resume](ch11/01_main-chapter-code/step_06_train.py) | Train four students from s for four updates at each of 16 seeds. Enumerate all four replies to find the exact chance of a pass in one draw. | The [mean pass rate](reference/ch11/step_06_train.txt) after filtering exceeds the reinforcement learning result by 4.76 percentage points, with a paired standard error of 0.24 points. |

### Resume the pipeline

Run these commands from the repository root or the root of the extracted lab. Each output directory holds a checkpoint and two measurement files.

```sh
python3 book/saim/ch11/01_main-chapter-code/step_06_train.py --stop 2 --out my-half
python3 book/saim/ch11/01_main-chapter-code/step_06_train.py --resume my-half/checkpoint.json --out my-resumed
python3 book/saim/ch11/01_main-chapter-code/step_06_train.py --out my-full
python3 -c "from pathlib import Path; assert all(Path('my-resumed', f).read_bytes() == Path('my-full', f).read_bytes() for f in ('checkpoint.json', 'students.csv', 'mixed.csv'))"
```

The last command is silent when the files agree byte for byte. To start from the [saved round-two checkpoint](reference/ch11/checkpoint.json), replace `my-half/checkpoint.json` in the second command with `book/saim/reference/ch11/checkpoint.json`. The checkpoint records the inputs, settings and training history. The sampler uses a separate stream for each seed and round. Round three can therefore reconstruct its draws after a restart. The optimizer has no momentum.

Read [students.csv](reference/ch11/students.csv) by round, training method and seed. Each row gives the draws, retained replies, winning positions when applicable, costs and updated probabilities. On each round, `rl` scores 32 replies from the current student and uses a leave-one-out baseline. The `filter` run draws and scores 32 and learns from eight winners. The `hard` run learns from 32 teacher draws. The `soft` run uses the four teacher probabilities directly. A zero generated-token count for `soft` assumes those probabilities are available. The counts omit the earlier cost of building the teacher.

Only M passes Chapter 8’s strict word check on this menu. The column `V` gives that probability for a single draw after each update. These short training runs can differ from the exact fits in the browser. All comparisons use the same child prompt.

In [mixed.csv](reference/ch11/mixed.csv), follow one seed across stages to compare students trained on identical winners with different parents. Winning positions in `indices` count from one. An `inf` in `kl_from_teacher` means a reply with positive teacher probability never appeared among the winners. The empirical winner distribution gives it zero probability.

## Chapter 12 · What actually improved?

Open [evidence.html](ch12/evidence.html) locally. Compare the filtered student with direct RL at one draw. Choose **Count reward** and raise the budget to four. Which writer now returns more correct answers? Change to **AI reward**. The proposals follow the same law. The winner changes.

In the second panel move **Shared shift** from one to zero. Both endpoints reproduce the same child policy. The physics student receives the technical answer 21.70% of the time at full sharing and 53.11% at zero sharing. With the slider back at one, vary **Child share of requests**. Find the mix at which sharing the filtered student’s change starts to improve average success over the revised parent.

Expand **Try the ice question with one extra feature**. Compare both audiences before and after fitting one coefficient to the child’s ice example. This table keeps all four cases equally weighted. Changing the share of child requests affects only the sky experiment above it.

| Step | What the program adds | Check |
| --- | --- | --- |
| [1. Freeze the tests](ch12/01_main-chapter-code/step_01_protocol.py) | Specify the four core cases and four probes in [suite.json](reference/ch12/suite.json). Compare the written questions with the features the model receives. | The two sky targets conflict with the two ice targets if the model sees only the audience tag. |
| [2. Compare matched runs](ch12/01_main-chapter-code/step_02_paired.py) | Replay 256 training updates and generate 64 four-reply lists per seed and policy. Compare [exact and sampled differences](reference/ch12/step_02_paired.txt). | Hard and soft imitation each pass on 787 of 1,024 first draws. Their exact probabilities differ slightly. |
| [3. Change the selector](ch12/01_main-chapter-code/step_03_pressure.py) | Score the same replies with the count and AI rewards. Trace [selection and policy changes](reference/ch12/pressure.csv) from the revised parent. | Filtering leads direct RL by 4.76 percentage points in one draw and trails it by 0.48 points with four draws and the count selector. |
| [4. Match the success rate](ch12/01_main-chapter-code/step_04_costs.py) | At the filtered student’s one-draw success rate, price training and serving against two search procedures using the parent. | With one unit each for a generated token, a score lookup and a supervised target, the [illustrative crossover](reference/ch12/step_04_costs.txt) is 106 requests for full batches and 242 for early stopping. |
| [5. Change who asks](ch12/01_main-chapter-code/step_05_transfer.py) | Apply the opening shifts to the child alone or both audiences. Recompute the [log-odds gap](reference/ch12/step_05_transfer.txt) from the stopped replies. | Shared shifts leave the interaction unchanged. The same child success allows different results for the physics student. |
| [6. Add a topic signal](ch12/01_main-chapter-code/step_06_decide.py) | Fit one coefficient using a child ice example and a supplied topic bit. Compare the [four core cells](reference/ch12/summary.csv) with and without the extra input. | Under the child-only extension of the filtered policy, mean success on the menu rises from 39.37% to 74.16%. The bit supplies the topic directly. |

### Replay the audit

From the repository or extracted lab root, choose a new output directory and run

```sh
python3 book/saim/ch12/01_main-chapter-code/step_06_decide.py --out my-audit
```

Group [outcomes.csv](reference/ch12/outcomes.csv) by seed and trial. Each of the five policies sees the same random numbers for that trial. Its own distribution determines the four draws. The two winning indices start at one. The `any` column tells whether M appeared, while `count` tells whether the count selector returned M.

In [audit.csv](reference/ch12/audit.csv), `hit` is the chance of the requested reply on the four-string menu, `raw` is the probability of the same stopped reply under the unrestricted word model and `brier` sums squared probability errors across the four menu events. The summary weights the first four cases equally. The paraphrase, leading question and two visitor cases stay separate. These are controlled evaluations of a model that cannot read the question words.

## Check a saved result

Run these commands from the directory containing `book/` after extracting the companion.

```sh
python3 book/saim/tools/run_chapter.py 11 --check --record build/ch11
python3 book/saim/tools/audit_evaluation.py
```

The first command reruns six pipeline steps and compares their transcripts. Inspect `build/ch11/manifest.json` for each step’s inputs, policy and outputs. Timing and interpreter details live in `environment.json`. These runs condition on the same recorded feedback.

The second command checks for overlapping inputs and aligns Chapter 12 outcomes by seed, trial and arm. It averages 64 trials per arm within each seed, then resamples the 16 paired differences. Filtering gains 4.10 percentage points over direct RL on the sampled first draw. The exact policy contrast is 4.76 points. Both refer to the child’s sky question.

## Optional tensor comparison

All twelve offline exercises and 72 reader programs work without PyTorch. If PyTorch is installed, use the commands below to check the calculations independently.

| Command | What the check covers |
| --- | --- |
| `python3 book/saim/ch01/check_with_torch.py` | The losses, all 288 derivatives and the update at a tolerance of 1e−12. |
| `python3 book/saim/ch02/check_with_torch.py` | Both masks and reductions, the full training path and three adapter runs. |
| `python3 book/saim/ch03/check_with_torch.py` | The expanded votes, the Hessian and every Newton iterate. |
| `python3 book/saim/ch04/check_with_torch.py` | All 288 shared derivatives, the five free logits and the KL gradient at and away from the optimum. |
| `python3 book/saim/ch05/check_with_torch.py` | The first gradient and both parameter blocks after the policy changes, for each audience and both scores. |
| `python3 book/saim/ch06/check_with_torch.py` | The expanded vote likelihood and all three fits in double precision. |
| `python3 book/saim/ch07/check_with_torch.py` | The ordered groups, both baseline formulas, clipping and the token penalty. |
| `python3 book/saim/ch08/check_with_torch.py` | Tie probabilities and initial gradients over 65,536 ordered groups, the small-bonus example and every update in the first block at seeds 0 and 4 for all five rewards. |
| `python3 book/saim/ch09/check_with_torch.py` | Newton fitting and curvature for eight smoothed probabilities, then the exact winner law over all 4,096 ordered four-trace pools for the outcome and three process scores. |
| `python3 book/saim/ch10/check_with_torch.py` | Gradients, Hessians and solutions for Bradley–Terry and DPO under both weighting schemes at β = 0.5, 1 and 2. |
| `python3 book/saim/ch11/check_with_torch.py` | Both KL projections, the expected leave-one-out gradient against the regularized objective and each of 256 updates across four training methods. |
| `python3 book/saim/ch12/check_with_torch.py` | Four-draw selection and KL-regularized control, the audience interaction under both extensions and the topic update on the full word model. |
