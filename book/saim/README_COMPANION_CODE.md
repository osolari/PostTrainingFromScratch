# Who is asking?

Both explanations of the blue sky occur once in a three-sentence corpus. A teacher shows the model how to answer a child. What changes when a student asks?

## Try it in a browser

Open [sky.html](ch01/sky.html) locally. No installation, server or network is required. Choose **Child** at a learning rate of one and read the student column. Switch to **Both** and look for the change of sign. Set the rate to zero to recover the starting scores. Every setting starts again from the same counts.

## Run it in Python

Run these commands from the folder containing `book/`, either in the repository or after extracting the tiny lab. Use Python 3.10 or newer. Keep all six files together. The Python standard library is sufficient.

```bash
python3 book/saim/ch01/01_main-chapter-code/step_06_update.py
python3 book/saim/tools/run_chapter.py 1 --check
```

The first command runs the experiment. The second runs each section in its own process and compares the output with the [printed results](reference/ch01). It keeps new transcripts under `book/saim/runs/`.

| Step | What the program adds | Check |
| --- | --- | --- |
| [1. Fit the model](ch01/01_main-chapter-code/step_01_model.py) | Count transitions. Add an audience row to each previous-word row. | Three opening words have equal probability. |
| [2. Score a sentence](ch01/01_main-chapter-code/step_02_score.py) | Supply each correct prefix and sum natural log probabilities. | Five visible words give six predictions. |
| [3. Label a record](ch01/01_main-chapter-code/step_03_records.py) | Compare a demonstration, a ranking and a length rule. | Both explanations meet the length rule. |
| [4. Differentiate](ch01/01_main-chapter-code/step_04_gradient.py) | Accumulate one error in two rows. | The derivative for the child and Air is −37/64. The opening logit for spreads rises while its probability falls. |
| [5. Compare audiences](ch01/01_main-chapter-code/step_05_audience.py) | Increase one shared opening logit. | Both margins gain one nat. Their difference remains zero. |
| [6. Update and intervene](ch01/01_main-chapter-code/step_06_update.py) | Fit one or two examples and restore one parameter block at a time. | Restoring the shared rows brings the student margin back to zero. Four learning rates give the coordinates of Figure 1.6. |

A margin is the plain sentence's log probability minus the technical sentence's log probability for the same reader. A positive margin favors the plain sentence. The gap is the child margin minus the student margin. The score for Ice measures a third familiar sentence excluded from both demonstration batches.

## Change one line

In the sixth file, try replacing `[DEMO]` in the definition of `one` with `[REVERSE[:2]]`. Predict the two signs first. Run just the first command. The new student-only demonstration should push both margins below zero. Restore the original line before comparing against the reference transcripts again.

## Optional tensor comparison

If PyTorch is installed, run `python3 book/saim/ch01/check_with_torch.py`. The script builds the two-dimensional parameter table and uses automatic differentiation to check the losses, all 288 derivatives and the resulting update at a tolerance of 1e−12. This is an independent check of the Python calculation. The browser exercise and the six reader files work without PyTorch.
