# Prose and continuity review, Chapters 7–9

## From comparisons to fresh draws

Chapter 6 closes on the missing vote for the echo. Chapter 7 opens on the first eight unshuffled PPO draws. This time the reward is known and the echo is absent from the sample.

| Section | Editorial change |
| --- | --- |
| 7.1 | Distinguished the scalar reward from the vector score. Explained why the count head can favor an answer absent from the votes. |
| 7.2 | Connected a baseline fixed by the past to conditional mean-zero scores. Explained why detaching a baseline leaves dependence on the current draw intact. |
| 7.3 | Separated centering within a group from unbiasedness across groups. Related the negative median to the rare groups that make the mean positive. |
| 7.4 | Identified what centering alone changes, then what the random scale changes. Restricted the unit-weight claim to two draws with unequal rewards. Explained the change in KL orientation. |
| 7.5 | Kept the six-to-two split when moving to the constructed binary circle example. Distinguished a rare success at fixed group size from the large-group limit. |
| 7.6 | Named the common online budget and distinguished mean hit probability, gap to the regularized optimum and continuation probability given the opening. |

## From a fixed trainer to a different reward

Chapter 8 restarts GRPO from the same supervised policy, reproduces the learned-reward history and changes the scorer. This avoids implying that the verifier continues training from the previous run's final weights.

| Section | Editorial change |
| --- | --- |
| 8.1 | Explained why order and word counts agree on the menu. Distinguished the fixed error event from the event attaining the total variation supremum. |
| 8.2 | Separated the minimum from its minimizer and parsing from correctness. Replaced a repeated fraction in the four unseen probes with `Final = 8/4`. |
| 8.3 | Made explicit the assumption behind the two zero scores and why a correct bare number shifts every standardized weight. |
| 8.4 | Connected the loose checker's unchanged odds at the sequence optimum to the two length divisors that break cancellation in GRPO. |
| 8.5 | Distinguished pairing uniforms from replaying texts. Accounted for the 72 replies removed from training while keeping the attempt budget fixed. |
| 8.6 | Used the opening probability minus the echo probability to explain the falling hit rate. Distinguished the measured hit rate from the regularized objective. |

## From a correct answer to a correct record

Chapter 8 ends by asking what an answer checker misses. Chapter 9 adds an independent inventory note without changing the word policy. The handoff to Chapter 10 keeps the candidates and question fixed, hides the notes from the judge and retains the original records for audit.

| Section | Editorial change |
| --- | --- |
| 9.1 | Compared the interrupted reply with the correct words and false inventory note. Only one record passes the outcome check. |
| 9.2 | Distinguished a zero continuation value on a reachable prefix from an undefined value off support. Explained why the continuation policy belongs with the label. |
| 9.3 | Tied the two different smoothed probabilities to the same suffix cue. Clarified the evidence needed for a minimum bound or a product interpretation. |
| 9.4 | Distinguished the four displayed records from the distribution of possible lists. Explained which coverage identities survive without independence. |
| 9.5 | Separated a length limit, another sample and a recount. Made the 32-unit reserve calculation explicit. |
| 9.6 | Distinguished the independent evaluation draw from nested list prefixes. Explained how exact enumeration reverses the sampled comparison and why the answer and process audits disagree. |

## Checks

- Clarified one exercise and its answer in each chapter, covering the running-mean rate, verifier disagreement and the target of the saved-pool coverage estimate.
- Compared TeX against the prior revision. Displayed mathematics, section headings, citations, labels, exercise links, figures, listings and explicit page breaks were unchanged.
- Ran all four spelling probes through the chapter grader. Four parsed as correct, two earned format credit and all four failed after changing the prefix. The original transcript is unchanged.
- Checked the saved SFT list for Chapter 10 at seed 1, trial 36. Its first four draws are M3, D4, O4 and O3.
