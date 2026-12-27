# C016 · Twelve live labs and chapter-end solutions

Each chapter now closes with fifteen exercises followed by its own three pages of worked answers. Select the solution link to open an answer. Its heading repeats the number and title of the question and gives a link back to its printed page. The question and answer are exactly three pages apart in this edition.

## Reader checks

The page ranges below use the printed numbers. In a PDF viewer that counts the cover as page 1, add 28 for the original C016 edition or 26 for the [C017 edition](../C017/README.md). Each lab uses the same inputs and budgets as the indicated example. Rates on the four-reply menu are conditional on those four stopped replies.

| Lab | Exercises | Solutions | What to reproduce |
| --- | --- | --- | --- |
| [1 · Audience](../../book/saim/ch01/sky.html) | 18–20 | 21–23 | With a unit step, switch from Child to Both. The physics student’s margin changes from +2.0194 to −0.9278 nats. |
| [2 · Masks](../../book/saim/ch02/masks.html) | 47–49 | 50–52 | On the two complete records, the loss changes from 1.016114 to 1.042921 nats when averaging by record. A cut reply and a prompt alone give distinct rejection reasons. |
| [3 · Selection](../../book/saim/ch03/selection.html) | 79–81 | 82–84 | Choose five and 64 draws. The count winner matches the demonstration 89.84% and 32.71% of the time. With 64 draws coverage exceeds 99.99%. |
| [4 · Exact control](../../book/saim/ch04/control.html) | 109–111 | 112–114 | Lower β from 1 to 0.5. The count optimum’s match rate falls from 70.15% to 44.76%. At β = 0.5 switching to exact match raises it to 89.47%. |
| [5 · PPO](../../book/saim/ch05/clipping.html) | 142–144 | 145–147 | With the initial rollout law, change the repeat logit by +3. Both local terms are flat. From the root the clipped gain is +0.012016 and the actual objective change is −0.034905. |
| [6 · DPO](../../book/saim/ch06/coverage.html) | 178–180 | 181–183 | At β = 1, raise the echo probability from 2% to 60%. The match rate falls from 79.59% to 32.49%. The pair loss stays at 0.502121 nats per decisive vote. |
| [7 · RLOO and GRPO](../../book/saim/ch07/groups.html) | 213–215 | 216–218 | In One echo, six of eight weights vanish. The six correct radii give population SD 0.433 and GRPO weights +0.577 and −1.732. |
| [8 · Verification](../../book/saim/ch08/verifier.html) | 249–251 | 252–254 | In One echo, D has weight +2.000 under the count head, −1.732 under the strict check and +0.378 under the set check. Reordering can pass the word check while missing exact match. |
| [9 · Search](../../book/saim/ch09/search.html) | 287–289 | 290–292 | The minimum selects M3 and the product selects D4. With four fresh draws the minimum selects M with probability 95.32% and M4 with probability 87.14%. |
| [10 · AI feedback](../../book/saim/ch10/judge.html) | 325–327 | 328–330 | For M3 and D4 with a +1.8 bonus, swapping changes the identity tracked as the first reply. The order-averaged probabilities are 26.44% and 73.56%. Averaging logits first gives 14.29% and 85.71%. |
| [11 · Distillation](../../book/saim/ch11/pipeline.html) | 362–364 | 365–367 | Keep only the teacher’s most likely reply at temperature one. The frozen split still repeats “Air” with probability 3.05%. Unlocking it permits an exact fit at the boundary. |
| [12 · Evaluation](../../book/saim/ch12/evidence.html) | 403–405 | 406–408 | The filtered student leads direct RL by 4.76 points on one draw. It trails by 0.48 points with the count winner of four. For this student 99.94% of those lists contain M and 89.76% return it. |

## Corrections found in the browser

- The first three labs now name the margins, masking convention and coverage consistently. The third lab opens at the book’s five-draw example and includes a matching shortcut.
- The control lab reports when the optimum cannot be represented by the finite bigram for the selected reader. The PPO view separates conditional slopes from whole-reply gains and gives its two chart axes more room. The DPO view distinguishes the 70.14% seed-zero PPO result from the 70.12% mean over sixteen seeds.
- The group lab displays the complete negative radius even at 320 pixels. The group and verification labs use the book’s advantage and population standard deviation conventions. The search view distinguishes a tied plurality from several copies of the same leading word sequence.
- The AI judge’s sliders have explicit labels. Its table heading follows the chosen metric and marks tiny positive probabilities below display precision. The last two labs separate the opening distribution, echo split and revised references. The ice experiment now states that 343 revision targets contained the sentence and that the four-case average includes the fitting example.
- The native dropdowns in Chapters 5–10 now have explicit heights. Short and wrapped metric labels align on small screens.

## Reproduction and limits

Run `make check-browser` on macOS with the command line tools installed. The [runner](../../tests/browser/webkit.m) loads the actual local HTML bytes into an offscreen Apple WebKit view with the file’s URL as its base. The [interaction checks](../../tests/browser/labs.js) click controls, send input and change events, open explanations and read the displayed values. They also check screen width, overflowing containers, chart label positions, control labels and unavailable options. The runner saves screenshots at four widths and a JSON record for every run under `build/browser/`. Use `LAB_ROOT` and `BROWSER_OUT` to select a different lab folder and output directory.

All twelve labs passed at 320, 360, 390, 768, 1024 and 1280 CSS pixels. Repeating the review on the extracted companion archive produced 48 screenshots and 72 JSON records identical to those from the source files. The browser review covers WebKit on a Mac with simulated viewport widths. It does not cover physical touch devices, a full Safari session, Chromium or Firefox.

The separate `make check-labs` command runs twelve JavaScript suites against independent calculations and frozen chapter records. The [earlier editorial review](../C015/README.md) documents those records and the limits of the tiny model.

The SAIM style and the exercise boxes are unchanged. The 180 answers retain their mathematical content. The answer to Exercise 9.14 sets its standard error on a separate line. All 36 answer pages were inspected. All 1,098 internal links resolve, including both directions for all 180 exercises and the 24 contents entries for exercises and solutions. The PDF remains 439 pages. The chapter programs, trained weights, historical verifier and reference results are unchanged.
