# Chapter 12 · What each comparison measures

The [import map](../../docs/import-map.csv) and [source index](../../docs/survey-index.csv) locate §§11–15 and Appendix H of the supplied final survey. Section 15.2 dates its literature coverage to early 2026. The checks below concern specific editions and experimental settings. The chapter’s sky measurements are separate from all the paper results.

## Why do the rankings change?

[Rafailov et al., Figure 2 and §§6.1–6.2](https://arxiv.org/pdf/2305.18290v3#page=7) present two experiments. The caption in survey §11.3 assigns the summarization task to both panels. The axes, model and evaluator all change between them.

| Panel | Starting model and task | Horizontal axis | Vertical axis |
| --- | --- | --- | --- |
| Left | GPT-2-large fine-tuned on IMDb reviews | Mean sequence KL from the policy to the reference | Expected positivity from a sentiment classifier |
| Right | GPT-J SFT on Reddit TL;DR | Sampling temperature, 0 to 1 | GPT-4 win rate against human-written reference summaries |

The best-of-128 curve belongs to the right panel. At temperature zero the text reports roughly 61% for DPO and 57% for PPO against the reference. Subtracting these gives a difference against a shared comparator. A direct contest needs its own pairs. [Table 2 and §6.4](https://arxiv.org/pdf/2305.18290v3#page=10) pit DPO at temperature 0.25 against PPO at zero. Human respondents favor DPO 58% of the time. The two GPT-4 judge prompts give 47% and 54%.

[Xu et al., Table 2](https://arxiv.org/pdf/2404.10719v3#page=5) start with Llama-2-7B after Alpaca SFT. On SafeRLHF, evaluation models excluded from training report safety rates of 55.4% for DPO and 99.5% for PPO. Extra SFT on safe responses takes DPO to 71.8%. With new generations, learned labels and updated references, the fourth iterative DPO run reaches 99.9%, while its reported helpfulness change is −2.96 against PPO’s +1.69. The training data, evaluation axis and collection budget all matter. The available comparisons do not isolate task difficulty as the cause of a reversal.

Survey §11.3 also conflates two CodeContests protocols. [Xu et al., Table 8](https://arxiv.org/pdf/2404.10719v3#page=8) report **10@1k**. Public tests screen 1,000 proposals, then ten enter hidden testing. In the test column Code Llama 34B scores 15.2% after SFT and 22.4% after PPO. The quoted 16.4% belongs to clustered AlphaCode 41B, which also used a different set of programming languages. [Table 3](https://arxiv.org/pdf/2404.10719v3#page=6) separately reports **pass@1k** of 12.0% for SFT and 21.4% after the cumulative PPO interventions. Comparing those tables as if the only difference were a selector would require identical underlying pools and test items.

## How far did optimization move the policy?

[Gao, Schulman and Hilton, ICML 2023, Figure 2 and §§2–3.2](https://proceedings.mlr.press/v202/gao23h/gao23h.pdf#page=3) use a 1.2B policy and 90,000 training comparisons. A 6B reward model supplies the preferred answer deterministically for each pair. The proxy models range from 3M to 3B parameters. The gold curves measure the larger model’s scores, centered at the initial policy and scaled to unit variance. They supply no fresh human votes. The same sweep appears as [Figure 1 in the preprint](https://arxiv.org/pdf/2210.10760v1#page=3).

The supplied panels show dashed proxy trajectories and solid gold trajectories. Both label KL in nats and position ticks on a square-root scale. The last labeled ticks are **10** for best-of-*n* and **100** for PPO. Halfway from zero to those ticks the KL values are 2.5 and 25 respectively. The common vertical scale does not make equal horizontal positions comparable. A matched KL also leaves the cost of gathering proposals or training the policy unmatched.

The fits in survey §11.6 describe gold scores in this experimental regime. In §3.2 the authors can hold the linear RL coefficient fixed across proxy sizes. Their [§3.6 penalty sweep](https://proceedings.mlr.press/v202/gao23h/gao23h.pdf#page=6) concerns the tested settings. It gives no general equivalence between early stopping and changing a regularization coefficient.

For the best-of-*n* horizontal coordinate the paper uses log(*n*) − (*n*−1)/*n*. [Beirami et al.](https://proceedings.mlr.press/v267/beirami25a.html) establish that this expression is an upper bound in the discrete case. For example, if a single answer has all the mass then any selection rule returning a sampled answer leaves KL at zero. On four replies one can instead evaluate the exact winner law from Chapter 11 and sum its KL to the proposal. This also preserves ties between identical draws.

## Who judges, and how many attempts count?

[Zheng et al., Table 2](https://arxiv.org/pdf/2306.05685v4#page=5) test pairs of deliberately similar first-turn answers. Default GPT-4 judgments remain consistent after swapping positions in 65% of cases, favor the first position in 30% and the second in 5%. A separate result in [Table 5(a)](https://arxiv.org/pdf/2306.05685v4#page=8) concerns first-turn pairwise GPT-4 agreement with humans. It is 66% on 1,343 votes when order inconsistencies count as ties and ties remain in scope. It rises to 85% on 859 non-tied votes. Appendix H’s agreement summary needs the eligibility rule.

[Chen et al., Equation 1](https://arxiv.org/pdf/2107.03374#page=3) estimate pass@*k* from 200 samples per task with *k* at most 100. Of the subsets of *k* distinct indices, the fraction that include a passing sample is unbiased for independent draws from a fixed generator. Repeated strings are legitimate outcomes. Repeated subsets of one pool share data. An oracle detecting any success and a deployed system choosing one candidate solve different problems.

[Lightman et al., Figure 3](https://arxiv.org/pdf/2305.20050#page=7) give the reward models 1,860 solutions per question. Their [Appendix C](https://arxiv.org/pdf/2305.20050#page=18) explains the 500 held-out MATH questions. At the full budget process selection solves 78.2%, outcome selection 72.4% and majority vote 69.6%. Variability under subsampling that pool is conditional on those problems and samples.

[DeepSeek-R1 v1, Figure 2 and Table 2](https://arxiv.org/pdf/2501.12948v1#page=7) separate R1-Zero’s AIME 2024 training curve, estimated by averaging 16 responses per problem, from its reported 71.0% pass@1 and 86.7% consensus over 64 responses. The survey’s list of key figures in §14 uses the wrong figure locator for this version. A consensus rule can miss the correct member of a pool.

## Did the model learn a new capability?

[Yue et al., Figure 2, §3.1 and Appendix A.2](https://arxiv.org/pdf/2504.13837v5#page=6) compare Qwen2.5 base models and SimpleRLZoo’s GRPO training on math answers. Sampling uses temperature 0.6, top-*p* 0.95 and at most 16,384 generated tokens. On Minerva, with 128 proposals per question, the 32B comparison favors the RL model at one draw and the base model by roughly nine points at 128. A change in the distribution of per-question success probabilities can produce such a crossover without any change in support.

[Wen et al., Figure 2, §3.1 and Appendix A.3](https://arxiv.org/pdf/2506.14245v2#page=4) compare Qwen2.5-32B and DAPO-Qwen-32B. They also require the reasoning to pass checks by DeepSeek-R1-0528-Qwen3-8B. That metric favors the trained model on AIME 2024 and 2025 through 1,024 attempts. The shading reflects different ways of combining judge verdicts, including any, all and majority. It does not quantify sampling uncertainty. This changes the target event and introduces possible judge errors. The two studies also use different training runs.

[Burns et al., §3 and Figure 3](https://arxiv.org/pdf/2312.09390v1#page=6) measure the fraction of the gap recovered by training a strong student on weak labels. Subtract the weak supervisor’s test accuracy from the student’s and divide by the corresponding improvement from training the strong model on ground truth. The ratio is undefined at zero denominator and unstable near zero. Keep the three scores with it. Naive recovery differs between NLP tasks, chess puzzles and ChatGPT reward modeling. The near-GPT-3.5 NLP example uses an extra confidence loss. [Figure 2](https://arxiv.org/pdf/2312.09390v1#page=3) uses different strong students for the NLP and reward-model examples. The survey’s two Burns keys refer to a single paper by **Collin** Burns and colleagues.

These experiments motivate testing new content, monitoring the judge and varying the budget separately. Finite samples alone cannot distinguish zero success probability from a sufficiently small positive one. A test set collected after a documented cutoff reduces one source of overlap. Establishing independence also requires tracing later training, teacher access and checkpoint selection.
