# Reader programs

Run from the repository root with Python 3.10 or later.

```bash
python3 book/saim/tools/run_chapter.py 1 --check
```

Each program runs in a separate process. The runner sets the path to the local PTFS modules and writes the six transcripts to a new folder under `book/saim/runs/`. With `--check` it compares each transcript to the [reviewed outputs](reference/ch01). No network or model download is needed.

| Step | Program | What to look for |
| --- | --- | --- |
| 1 | [Replies](ch01/01_main-chapter-code/step_01_replies.py) | A and D differ by one word. |
| 2 | [Verifier](ch01/01_main-chapter-code/step_02_verify.py) | D earns 0.90 and passes the original exact flag. |
| 3 | [Success](ch01/01_main-chapter-code/step_03_success.py) | Only A satisfies the caller. |
| 4 | [Feedback](ch01/01_main-chapter-code/step_04_feedback.py) | The one success yields three preference pairs. |
| 5 | [Gradient](ch01/01_main-chapter-code/step_05_gradient.py) | The derivatives sum to zero. |
| 6 | [Update](ch01/01_main-chapter-code/step_06_update.py) | Equal losses give different task success probabilities. |

To run just the last program, use the following command.

```bash
PYTHONPATH=src python3 book/saim/ch01/01_main-chapter-code/step_06_update.py
```

For a quick experiment, vary the rate in a separate Python session. The first two imports bring the example into scope.

```bash
PYTHONPATH=src:book/saim/ch01/01_main-chapter-code python3 - <<'PY'
from step_06_update import REPLIES, update, policy, pass_rate
from math import log
for rate in (0, 1, log(3), 5):
    start = dict.fromkeys(REPLIES, 0.0)
    print(rate, [pass_rate(policy(update(start, t, rate))) for t in ("A", "D")])
PY
```

At rate zero both probabilities equal 0.25. At log 3 the two probabilities are one half and one sixth. All numbers describe a four-outcome model with one fixed prompt. The full language model is planned for Chapter 3.
