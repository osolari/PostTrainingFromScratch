# Chapters 1–4 · From word counts to a policy on four replies

I read the four chapters and all 60 exercises and solutions, inspected the 54 rendered figures, and replayed the 24 section programs against the stored transcripts. The data and training code are unchanged.

## What changed

- **Chapter 1.** The response includes the stop. We now distinguish the three observed opening transitions from the sixteen possible outputs after smoothing. The figure shows the likelihood factors and the copy of each target into the next context. The comparison keeps the plain and technical texts in the same order under both tags. The margin difference is now Δₘ, leaving D for the echo. Ice stays outside the first two chapters’ supervised updates. Later experiments can use it.
- **Chapter 2.** A new mask diagram shows how eleven raw IDs produce ten prediction slots and six scored targets. The saved full update restarts from the counts. The checkpoint diagram separates twelve targets per update from four updates. A direct check of the inverse CDF explains the two ice openings. A shorter demonstration is denoted by P⁻, leaving H for the matched opening in the tree.
- **Chapter 3.** The comparison graph and Hessian use separate notation from the policy weights. A three-clock calculation shows why the chance of first place changes while the pairwise odds stay fixed. The same menu and mass symbols now carry into Chapter 4. Coverage and returned accuracy use the same notation as Chapter 9. The seven-token selection graph uses the exact formula at all 64 integer budgets alongside the five sampled results.
- **Chapter 4.** The full gradient acts on both blocks of θ. The reach weight agrees with Chapter 5. The discount on the prefix is explicit when the objective is the discounted return at the root. Diagrams contrast local masking with conditioning at both forks, carry the stop residual to the terminal zero, price selection against two references, and mark the optima that finite bigram logits cannot realize.

## Independent checks

I rebuilt the counts and added the two row contributions at every active position, with no imports from the book programs. The child-only and balanced one-step margin pairs were (3.828274, 2.019394) and (0.927816, −0.927816). Four balanced token-mean steps matched all 288 entries of the saved [SFT checkpoint](../../book/saim/reference/ch02/sft_parent.json) within 1.34 × 10⁻¹⁵. Both tags put ice in the opening CDF interval from 0.73452 to 0.92712.

The stopped child menu has mass 0.04956256148. Enumerating all 4⁵ ordered pools under its conditional law and summing the probabilities of the pools won by M gave 0.89838988545. This agrees with the difference of powers. The count reward gives advantages +0.623399 for Air and −0.056165 for spreads after Air. The repeat-logit gradient is +0.030041.

[Proposition 4.1](../../book/saim/latex_book_skeleton/chapters/ch04/sections/02-scores.tex) characterizes the positive laws attainable after conditioning for **one fixed reader**. The raw self-transition equals the ratio of echo mass to demonstration mass, so the ratio must be less than one. Choosing that transition and three opening logits reconstructs the β = 1 Gibbs law with maximum discrepancy below 1.2 × 10⁻¹⁶. At β = 0.5 the optimum would require a self-transition of 1.164988. The [geometric-mean bound](../../book/saim/latex_book_skeleton/chapters/ch04/sections/05-gibbs.tex) gives an infimum objective gap of 0.00141099317. This is a restriction on representability even with unlimited optimization. It does not specify a second reader’s behavior or the total mass outside the menu.

The local proof preserved all 102 chapter pages and 12 solution pages. The checks concern this finite experiment. No new human judgments or external model results were produced.
