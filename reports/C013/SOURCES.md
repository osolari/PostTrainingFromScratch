# Chapter 11 · Checkpoint ancestry and published comparisons

The [import map](../../docs/import-map.csv) and [section index](../../docs/survey-index.csv) locate the supplied survey’s §§9–11, 14 and Appendices F–H. The [Chapter 10 evidence notes](../C012/SOURCES.md) cover the feedback that starts this experiment. The sky teacher, verifier and constrained student belong to the book. The measurements below come from the cited reports.

## Which distribution produces the training set?

[Zelikman et al., Algorithm 1 and Table 1](https://arxiv.org/pdf/2203.14465) use the previous STaR model to generate explanations. For failed questions a second attempt can see the answer. Training omits the hint, keeps examples passing the final-answer check and starts each fit from the original model. On CommonsenseQA development questions, GPT-J scored 36.6% with few-shot chain-of-thought prompting. STaR without and with rationalization scored 68.8% and 72.5%, using 69.7% and 86.7% of training questions respectively. The full gain cited in Appendix F.3 is **35.9 percentage points**. The difference between STaR variants is 3.7 points. A final-answer check leaves the validity of the intervening reasoning open.

[Gulcehre et al., §3, Algorithm 1 and Figures 2, 4 and 7](https://arxiv.org/pdf/2308.08998) use a learned reward for translation. Grow adds generated translations to the original data. Several Improve steps can reuse that pool with increasingly selective thresholds and different objectives. The learned reward and human evaluations rank variants differently. Section 6 reports the strongest human scores with one Grow step.

[Singh et al., Algorithm 1, §§5–5.1 and Figure 2](https://arxiv.org/pdf/2312.06585) restart each ReST-EM fit from the pretrained model. The generate step uses 32 samples per MATH problem and 64 per introductory APPS problem, with temperature 0.7 and top-40 sampling. They retain at most ten correct solutions per problem. The paper reports MATH test accuracy gains of 5.94 and 6.34 points for PaLM 2-S and 2-L with greedy evaluation. The survey’s jump from about 30% to over 50% in §9 and Appendix F.4 does not follow from this comparison.

For a fixed prompt with acceptance probability `a`, independent proposals give a binomial count `C` of successes. Keeping all successes gives expected weight `N a` to that prompt. A cap of ten changes the weight to `E[min(C, 10)]`. Keeping a single success gives weight `1 − (1 − a)^N`. An exact conditional fit that gives each prompt equal weight needs a defined target for every prompt. Finite sampling can miss every success, and for `a = 0` that conditional law is undefined. These distinctions matter when invoking an EM improvement argument.

## What can the student observe?

[Hinton, Vinyals and Dean, §§2–2.1](https://arxiv.org/pdf/1503.02531) apply a common temperature to teacher and student logits. The squared-temperature multiplier compensates for the approximate gradient scaling at high temperature when mixing soft targets with hard labels. [Kim and Rush, §§3.1–3.2 and Figure 1](https://aclanthology.org/D16-1139.pdf) distinguish word-level matching from a sequence-level approximation that uses the best hypothesis found by teacher beam search.

For a teacher sample, the expected student negative log likelihood equals teacher-to-student cross-entropy. Selecting a beam winner or filtering a pool changes the target law. In the autoregressive chain rule for forward KL the prefix expectation follows the teacher. A student rollout changes that expectation even if the same local divergence is used. A token comparison also requires corresponding events and consistent termination. The book can enumerate all four complete replies and check this distinction exactly.

## Reading the five recipes

[Step 5](../../book/saim/ch11/01_main-chapter-code/step_05_recipes.py) records selected fits. Read each row horizontally. The weights initialize that fit, the data identify its examples or generator, and the signal identifies the supervision. Budgets have different units. “Unknown” means the cited description does not supply the corresponding number for that stage. Two deliberately corrupted rows test the audit.

### InstructGPT

[Ouyang et al., §§3.5 and 4.1, Eq. (2), Table 6 and Appendix C.2](https://arxiv.org/pdf/2203.02155) count 12,725 SFT, 33,207 reward-model and 31,144 PPO training **prompts**. A ranking covers 4–9 responses. Appendix C.2 clarifies that the final 6B reward model started from GPT-3 tuned on public NLP tasks. PPO starts from SFT, uses that policy as the KL reference and initializes the value function from the reward model. PPO-ptx adds a positive pretraining log-likelihood term to the maximization objective. Appendix F.1 of the survey misattributes a preference result. The 175B InstructGPT won 71 ± 4% against few-shot GPT-3 and 85 ± 3% against GPT-3. The 1.3B comparison is separate.

### Llama 2

[Touvron et al., §3.2.3, Figures 7–8 and Eq. (4)](https://arxiv.org/pdf/2307.09288#page=14) describe five RLHF versions. Each starts from base weights. Only the 70B model generates candidate sets for rejection sampling. Smaller models learn from its selected replies. After V3 the team included winners from earlier rounds. V5 adds PPO after the supervised fit. Figure 8 varies the sample count experimentally and supplies no fixed V5 training count. In PPO the safety reward applies to safety-tagged prompts or a safety score below 0.15. Otherwise the helpfulness reward applies. The selected score undergoes a logit transformation and whitening before the KL penalty. This rule concerns training.

### Llama 3

[The Llama Team, Figure 7 and §§4.1.2–4.2.2](https://arxiv.org/pdf/2407.21783) describe six rounds. Typically 10–30 replies from a recent chat model compete under the reward model. Selected replies enter the SFT mixture **before** the supervised fit, reversing the order in Appendix F.7. DPO follows SFT with β = 0.1 and a learning rate of 10⁻⁵. The authors mask header and termination tokens on both sides of the preference loss and add chosen-response NLL with coefficient 0.2. The [Llama 3.1 model card, Training Data](https://huggingface.co/meta-llama/Llama-3.1-8B#training-data) places the figure of over 25 million synthetic examples in the overall fine-tuning data for that release.

### DeepSeek-R1

[DeepSeek-AI, version 1, §§2.2–2.4 and 4.1, Tables 5–6](https://arxiv.org/pdf/2501.12948v1) distinguish R1-Zero’s accuracy and format rewards from R1’s post-cold-start accuracy and language-consistency sum. The latter policy supplies multiple responses per prompt. The number of draws is unspecified. Some checks use DeepSeek-V3. About 600,000 reasoning and 200,000 other examples train **DeepSeek-V3-Base** for two epochs. Mixed RL then uses rules and learned rewards. The smaller students receive the curated examples through SFT alone.

Table 5 gives the distilled 7B Qwen student 55.5% on AIME 2024 and 92.8% on MATH-500, correcting §14’s 93.0%. Its AIME score exceeds QwQ-32B-Preview’s 50.0%, while GPQA Diamond and LiveCodeBench favor QwQ. Table 6 gives AIME pass@1 of 72.6% for the 32B distilled student and 47.0% for the 32B direct RL run. The report does not establish equal total compute. Its cons@64 column measures majority voting.

### Qwen3

[The Qwen Team, Figure 1, §§4.1–4.7 and Tables 11 and 21](https://arxiv.org/pdf/2505.09388) describe long reasoning SFT, reasoning RL, thinking-mode fusion and general RL for the flagship models. The smaller models first imitate teacher responses in both modes. They then generate their own trajectories and match logits with a 32B or 235B-A22B teacher. Section 4.5 leaves the KL direction unspecified.

Table 21 branches from one off-policy distilled 8B checkpoint on math and code queries. Each AIME year has 30 problems with 64 draws per problem. Mean accuracy estimates pass@1. Parentheses in the paper denote pass@64, the fraction of questions with a success among those draws.

| 8B branch | Additional GPU-hours | AIME 2024 mean accuracy | AIME 2024 pass@64 |
|---|---:|---:|---:|
| Shared checkpoint | — | 55.0% | 90.0% |
| Further RL | 17,920 | 67.6% | 90.0% |
| On-policy distillation | 1,800 | 74.4% | 93.3% |

One additional covered question takes pass@64 from 27/30 to 28/30. These costs describe the two continuations. They omit the common training prefix. The comparison supplies no universal model-size cutoff of the kind suggested in Appendix G. Table 11’s 85.7% and 81.5% AIME scores belong to the separate 235B-A22B thinking model.
