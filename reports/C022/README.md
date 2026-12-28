# C022 · Code and results

All **154 numbered listings** and **72 hands-on programs** have individual mathematical checks. The revised experiment reproduces every saved transcript and all **20 generated files** byte for byte, including 33,565 data rows in 13 CSV files. No measured result or reference file changed. The two recorded Chapter 10 ballots are inputs. The replay used those responses again and made no calls to a judge.

Open `output/Code-and-Results.html` locally to search by listing number, topic or function. Each listing has a mathematical check and a result. **Full program** shows its source with the printed excerpt highlighted. **Output** shows the complete reproduced transcript. Try searching for `level_mass` to see how four chapters use the same selection law.

The [listing index](listings.csv) gives both page numbers, the original program, exact line range, caption and manuscript location. The [program index](programs.csv) names the 72 tasks and includes fingerprints of each source and transcript. The [output index](outputs.csv) identifies all 158 printed transcript excerpts. Program numbers refer to the chapter and step. Listing numbers follow publication order. For example, Listing 3.11 comes from Program 3.6.

## Chapter evidence

| Chapter review | Listings | Programs | A check that can change the conclusion |
| --- | ---: | ---: | --- |
| [1 · Counts and likelihoods](ch01.md) | 8 | 6 | An opening probability can round to zero while its log score is finite. |
| [2 · Supervised fine-tuning](ch02.md) | 11 | 6 | Reading a batch once to count labels can exhaust it before any gradient is taken. |
| [3 · Reward fitting](ch03.md) | 13 | 6 | A unanimous comparison at margin 40 still has a small negative slope. A rare winner retains its probability. |
| [4 · Exact credit](ch04.md) | 9 | 6 | The largest supported reward can have tiny prior mass. Normalize log weights when direct products lose precision. |
| [5 · PPO](ch05.md) | 13 | 6 | The last sampled token of an interrupted reply needs a value estimate. A completed stop has terminal value zero. |
| [6 · DPO](ch06.md) | 13 | 6 | Opposing votes from the second reader can reverse the sign of the opening gradient. |
| [7 · RLOO and GRPO](ch07.md) | 14 | 6 | Seven nearly tied returns and one exception should give centered weights. An interrupted reply pays for observed decisions only. |
| [8 · Verifiers](ch08.md) | 16 | 6 | An exact decimal boundary and a rounded binary comparison can accept different answers. A missing final block changes the budget. |
| [9 · Search](ch09.md) | 14 | 6 | A generator must have enough budget for the next attempt before it produces that candidate. |
| [10 · AI feedback](ch10.md) | 15 | 6 | A missing edge differs from a tie. The direct fit can work in logits even when probabilities round to zero. |
| [11 · Training pipelines](ch11.md) | 16 | 6 | Replay the complete history, validate retained winners and compare the resumed student with uninterrupted training. |
| [12 · Evaluation](ch12.md) | 12 | 6 | A complete set of keys can still contain a wrong target or a metric from another request. |
| **Total** | **154** | **72** | |

## What changed

Across 46 revised programs, 51 printed excerpts changed content. Another 23 excerpts moved to new source lines and one had only a caption revision. The remaining 79 were unchanged. The book retains the 438-page layout, all listing numbers and all 1,145 internal links. The evidence below separates the original example from deliberately constructed challenges.

- **An incorrect gradient direction.** In Listing 6.9 a single pass through the votes could exhaust the input after the first reader. Give the child one left win and the student three right wins. At equal starting odds the opening component of the loss gradient must be (−0.5 + 1.5)/4 = +0.25. The former calculation returned −0.5 for a one-pass input. The corrected implementation preserves both readers at every update. The original experiment uses reusable rows and retains its published trajectory.
- **A decision that never happened.** A one-token Air prefix has not made a second decision. The corrected GRPO derivative has zero contribution from the unseen fork. The published six-prediction intervention still reproduces the full study. PPO now checks stop markers, masks and bootstrap values before applying the advantage recurrence.
- **Cancellation in a probability.** For a winning level of mass t = 10⁻²⁰, two draws give t(2−t). Direct subtraction returned zero. Listing 3.11 now factors the power difference and evaluates both small logarithmic and exponential increments accurately. Listings 9.7, 11.4 and 12.6 use the same calculation.
- **A false verifier pass.** At target 0.1 and zero tolerance, the decimal 0.10000000000000001 must fail. The comparison now uses exact fractions of the displayed inputs. The original sorting verifier and the deliberate weak checks remain available for the book’s comparisons.
- **A plausible but wrong evaluation.** A modified round-zero PPO policy previously displayed the reference metrics. The evaluator now uses the supplied logits. Later chapters reject damaged checkpoints, incomplete ballots, unmatched comparison blocks and inconsistent evaluation cells.

## Reproduce the review

Run these commands from the repository root. The core replay requires only Python. The PDF build needs the book's TeX toolchain. The index and page checks use PyMuPDF. The lab checks use Node.js and the optional tensor checks use PyTorch.

~~~sh
make sources
make replay
make verify
make check-labs
for f in book/saim/ch*/check_with_torch.py; do python3 "$f"; done
python3 reports/C017/check_pages.py > build/pages-current.csv
python3 reports/C022/index_code.py
python3 reports/C022/reader.py
~~~

The [clean replay](replay.py) copies the 72 programs and the saved ballot file into a temporary directory. It creates the supervised parent, fits the reward, computes the control trajectories and passes each new result forward. It compares all files after each chapter and checks both eight plus eight PPO rounds and two plus two student rounds against uninterrupted runs. The stored Chapter 11 checkpoint is the midpoint, while the student records cover all four rounds.

The [index check](index_code.py) follows the active manuscript inputs and resolves every listing label against the PDF. It compares 1,563 numbered lines on 148 pages with the corresponding source ranges, allowing for text-extraction whitespace, line wrapping and typographic quotes. It also checks all 158 output excerpts against the complete transcripts. The five separately typeset output tables are checked by [the book tests](../../tests/test_book.py). Visual inspection covered the listing pages and prompted two line-wrap corrections in Chapters 11 and 12.

- Both Python 3.12 and 3.15 reproduced the saved results on the review machine. The exact file comparison includes serialized floating-point values. Differences in platform math libraries may require inspection elsewhere.
- All 397 Python tests passed, including 39 new checks for [Chapters 1–3](../../tests/test_listings_123.py), [4–6](../../tests/test_listings_456.py), [7–9](../../tests/test_listings_789.py), [10–12](../../tests/test_listings_101112.py) and the [complete inventory](../../tests/test_code_inventory.py). All twelve offline lab checks and CPU tensor comparisons passed. The largest reported tensor discrepancy was 8.66 × 10⁻¹⁵ in the Chapter 9 ordered-pool enumeration.
- Both publication archives were tested after extraction. The 72 programs in the self-contained TeX directory also reproduce the same transcripts. The [page inventory](../C020/pages.csv) still agrees with the current PDF. Source offsets in the [derivation](../C019/results.csv), [citation](../C020/citations.csv) and [visual](../C021/visuals.csv) indices were refreshed.
- The [offline reader checks](check_reader.js) exercise all 154 entries, 72 programs, output panels, chapter filters and navigation at six widths from 320 to 1280 pixels using the repository’s [macOS WebKit harness](../../tests/browser/webkit.m).

The measured scope is the book’s tiny model, prompts, stored votes, seeds and budgets. The survey’s illustrative arithmetic and published large-model comparisons retain their original provenance. The audit did not retrain those external models or collect new responses.
