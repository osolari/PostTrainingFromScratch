# Introduction · From answers to distributions

[Manuscript](../../book/saim/latex_book_skeleton/chapters/00-introduction.tex) · [Numerical checks](../../tests/test_math_123.py)

## Which answer is correct?

Completing the square gives $f_{b,c}(u)=(u-b)^2+c$. The square is nonnegative and vanishes exactly at $b$, hence the minimizer is $b$ and the minimum is $c$. In the grid $b$ and $c$ never agree. A system with the same answer distribution for both instructions receives at most $[P(b)+P(c)]/2\le 1/2$ under equal weighting and a single unambiguous answer. The bound does not require deterministic decoding.

## Demonstrations, preferences and reward

For a positive differentiable policy on fixed finite support, set $g_y=\nabla\log\pi_y$. A demonstration's log-likelihood derivative is $g_y$. The derivative of $\log\sigma(d)$ is $1-\sigma(d)$. With $d=\beta[\log(\pi_w/q_w)-\log(\pi_l/q_l)]$ and frozen $q$, the ascent direction at $\pi=q$ is therefore $\beta(g_w-g_l)/2$. A reward-model fit instead differentiates the two scalar scores in $d$.

For a fixed verifier, $\nabla\sum_y\pi_y v_y=\mathbb E[v_Y g_Y]$ and $\mathbb E[g_Y]=\nabla 1=0$. Conditional on a prompt and independent peers, the mean of the other $G-1$ rewards is constant in the focal expectation and cancels for $G\ge 2$. Subtracting the whole-group mean rescales each difference by $(G-1)/G$. These calculations hold the sampled weights fixed during differentiation. Reused or dependent draws require a separate argument.

## Repeated attempts and uncertainty

**eq:intro-variance, eq:intro-total.** Given prompts, independent binomial counts $C_i$ have variance $kp_i(1-p_i)$. Summing and dividing by $(nk)^2$ yields the conditional variance. For independent identically distributed prompts, the conditional mean is the average of $n$ independent $p_i$ values. Total variance adds $\operatorname{Var}(p_i)/n$ to $\mathbb E[p_i(1-p_i)]/(nk)$. Shared underlying problems require grouping at the independent unit.

Each distinct subset of $m$ indices has probability $(1-p_i)^m$ of all failures for independent trials of the same problem. Its average failure indicator is $\binom{k-C_i}{m}/\binom{k}{m}$, including the impossible case with numerator zero. Complementing gives $C_i/k$ for $m=1$ and $\mathbf1_{C_i>0}$ for $m=k$. At $k=8,C_i=3,m=2$, the answer is $9/14$. Sampling the empirical distribution with replacement gives $39/64$. The added Jensen argument follows from the nonpositive second derivative of $1-(1-p)^m$ for $m\ge2$, with equality for the linear case. The test sums the binomial laws for all eight subset sizes.

## Likelihood and the KL price

**eq:intro-chain, eq:intro-kl.** Recursively condition on each preceding prefix, including the final stop to obtain a completed-string probability. Chapter 1 checks termination. On finite support with $q>0$, finite $r$ and $\beta>0$, let $u_y=q_y e^{r_y/\beta}/Z$. Substituting $\log u_y$ gives $J(\pi)=\beta\log Z-\beta D(\pi\Vert u)$ including zero policy coordinates by continuity. Averaging $t\log t-t+1\ge0$ under $u$ gives equality exactly at $\pi=u$. This proves global uniqueness even at the simplex boundary. Subtracting the maximum reward before exponentiating shows convergence to $q$ restricted and renormalized on all maximizers as $\beta\downarrow0$. Inversion cancels the normalizer within a prompt. Finite pair data need not identify the optimum.

## What the checker rewards

Partition into an event and its complement, with probabilities $a$ under $q$ and $p$ under $\pi$. On each occupied part, the log ratio splits into a log mass ratio and a log conditional ratio. Summation gives binary KL plus the policy-weighted conditional divergences. At $p=0,1$ the unoccupied term is zero. Retaining reference conditionals attains the minimum cost for any fixed $p$. For $0<a<1$, the remaining objective has second derivative $-\beta/[p(1-p)]$ and its first derivative decreases from positive infinity to negative infinity. Thus the unique optimum multiplies the odds by $e^{1/\beta}$. A sure or impossible event stays so under finite KL.

At $\beta=1/\log 2$ the odds double, taking $a=1/3$ to $p=1/2$. If the checker rewards a disjoint event of mass $b$, the normalizer becomes $1+b$, and every truly correct answer loses the factor $1/(1+b)$ for $b>0$. The test compares the exact objective gap and the conditional split at 66 policies, including vertices.

## The same answer under three laws

The [restart guide](../../book/saim/latex_book_skeleton/chapters/00-experiment.tex) follows the same child reply through three denominators. Multiplying six predictions gives $\pi_4(M)=.0265093$. Dividing by the four-string mass $.04956256$ gives $q_M=.534866$. Conditioning once more on the shared opening gives $q_M/(q_M+q_D)=1/(1+.032361)\simeq.968654$. In Chapters 3–9 the matched text changes with the reader. Chapter 12 keeps the child's menu fixed and changes the target. This is why the student's success event there is $O$, with the same echo string as for the child.
