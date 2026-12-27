# Who is asking?

Both explanations of the blue sky occur once in a three-sentence corpus. A teacher shows the model how to answer a child. What changes when a student asks?

## Chapter 1 · Try it in a browser

Open [sky.html](ch01/sky.html) locally. No installation, server or network is required. Choose **Child** at a learning rate of one and read the student column. Switch to **Both** and look for the change of sign. Set the rate to zero to recover the starting scores. Every setting starts again from the same counts.

## Run the three chapters in Python

Run these commands from the folder containing `book/`, either in the repository or after extracting the tiny lab. Use Python 3.10 or newer. Keep all three chapter folders and `reference/` together. Chapter 3 loads the four-step policy saved by Chapter 2. The Python standard library is sufficient.

```bash
python3 book/saim/ch01/01_main-chapter-code/step_06_update.py
python3 book/saim/tools/run_chapter.py 1 --check
python3 book/saim/tools/run_chapter.py 2 --check
python3 book/saim/tools/run_chapter.py 3 --check
```

The first command runs the Chapter 1 comparison. The other commands run each section in a separate process and compare the output with the transcripts for [Chapter 1](reference/ch01), [Chapter 2](reference/ch02) and [Chapter 3](reference/ch03). New transcripts go under `book/saim/runs/`.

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

Open [selection.html](ch03/selection.html) locally. Use the slider to compare five and 64 candidates. Switch the audience to see the same pattern with the other opening word. Each draw in the interactive exercise is conditional on the four listed replies. The programs also test what happens when the model may generate any word.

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

## Optional tensor comparison

If PyTorch is installed, run `python3 book/saim/ch01/check_with_torch.py`. The script builds the two-dimensional parameter table and uses automatic differentiation to check the losses, all 288 derivatives and the resulting update at a tolerance of 1e−12. This is an independent check of the Python calculation. For the second chapter, run `python3 book/saim/ch02/check_with_torch.py`. It checks the two masks and reductions, the full training path and three adapter runs in double precision. For Chapter 3, `python3 book/saim/ch03/check_with_torch.py` expands the votes and checks the Hessian and every Newton iterate. The three offline exercises and eighteen reader files work without PyTorch.
