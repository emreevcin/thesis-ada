# Importance weighting for one-shot CNN adaptation

> [!NOTE]
> **Theoretical Foundations & Literature Reference (Governing Decisions [D-01](../decisions.md#d-01-thesis-scope) and [D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool))**
> - **Four Reference Arms:** Equal ($w=1$), IW ($w_S = p_T/p_S, w_A = 1$), GMM MIS reference ($w = p_T / [(1-\beta)p_S + \beta p_T]$), and MIS split (preserving group totals with uniform within-group weights).
> - **Kish (1965) Effective Sample Size (ESS):** $\text{ESS} = (\sum w)^2 / \sum w^2$, evaluated at full-update, group, and optimizer-step levels.
> - **Risk Bounds & Balance Heuristic:** Establishes the mathematical conditions under which the balance heuristic targets target risk $R_T$ under Random acquisition, and explains why writing $p_T$ for $p_A$ under selective active learning is an operational pool-informed approximation.

4 November 2026. Step 4 research note. Literature and candidate decisions only.

The [independent Claude Cloud search](https://claude.ai/code/session_018MM6jztqXTFkwysD3QNNFb?from=cli&m=0)
identified additional leads. Its network blocked several direct full-text requests.
This note records the separately checked sources and analysis.

## Four reference arms

Let $S$ be labelled source, $A$ the acquired batch and $T$ the unlabelled
target population or pool. Let $z$ be the fixed feature representation,
$N=n_S+n_A$ and $\beta=n_A/N$. Use the same checkpoint, acquired IDs, loss
reduction and update steps for all four arms. The intended weighted objective
is $L(w)=\sum_i w_i\ell_i/\sum_i w_i$. With mean-one weights and mini-batch
mean loss, dividing by the random batch weight sum would change the
stochastic gradient rule.

| Arm | Raw weights or objective | Question it answers |
|---|---|---|
| Equal | $w_i=1$. Acquired loss share is $\beta$. | What happens without reweighting? |
| IW | $w_S=\widehat p_T(z)/\widehat p_S(z)$ and $w_A=1$. | Does reweighting the source towards the pool help? Unit acquired weights leave any acquisition bias in the acquired group. |
| GMM MIS reference | $w(z)=\widehat p_T(z)/[(1-\beta)\widehat p_S(z)+\beta\widehat p_T(z)]$ on both groups, with $\widehat p_T$ fitted on the whole unlabelled pool ([D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)). | Does the balance heuristic, with each group's sampling density in the mixture, improve on reweighting the source alone? |
| MIS split | Let $\alpha=\sum_{i\in A}w_i/\sum_iw_i$ from the realised MIS weights. Use $w'_S=(1-\alpha)/(1-\beta)$ and $w'_A=\alpha/\beta$. | What changes when the groups keep their total shares and the weights inside each group become uniform? |

Use distinct symbols for pool density $p_T$ and the acquired rows' sampling density $p_A$. The reference fits only $p_S$ and $p_T$.
The classical source IW risk identity requires target support covered by source
and an unchanged conditional label distribution in the representation used.
With deterministic top-k acquisition in a fixed pool, nonselected images may
have zero inclusion probability under that design. With randomised acquisition
and equal marginal inclusion probabilities, the acquired average estimates
the pool average for a fixed loss. That property need not hold for the loss
of the model fitted to that acquired batch.

For a randomly chosen pool row, if $\pi(z)$ is its marginal acquisition
probability given $z$, then $p_A(z)=p_T(z)\pi(z)/E_T[\pi(Z)]$. In the
fixed-size pool design the normaliser is $n_A/n_{\mathrm{pool}}$ when each
pool row is equally likely before selection. The expression describes marginal
selection. Dependence between selected rows still matters for variance.

If the goal is to target $T$ with proposals $S$ and $A$, the formal balance
ratio is $p_T/[(1-\beta)p_S+\beta p_A]$, with coverage and the relevant
conditional-loss assumptions. Under Random acquisition $p_A=p_T$, so the
thesis reference $p_T/[(1-\beta)p_S+\beta p_T]$ is exactly this ratio.
For a selective acquisition function, writing $p_T$ for $p_A$ in the
denominator is an approximation. Estimated ratios, clipping and
self-normalisation require separate analysis of bias and variance.

An earlier reading put a density fitted on the acquired batch in the
numerator and denominator. That targets the acquired distribution rather
than the pool, and misreads the platform. Fedeli's batch framework refits
the reference density on the complete post-drift batch, and the platform
has no acquisition step ([D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)).
Fitting and evaluating a density on 25 images also produces in-sample
optimism. The [pool-reference check](pool_reference_check.md) measures both.

For the reference formula, $0\le w\le1/\beta$ where the denominator is
positive. A large bound at small budgets can still allow concentration.
Under exact densities and population expectations, let
$m=(1-\beta)p_S+\beta p_T$, with acquired rows drawn from $p_T$. Then the
acquired weight share is $\alpha_{\mathrm{pop}}=\beta\int p_T^2/m
=\beta[1+\chi^2(p_T\Vert m)]$. Thus the population share rises above
the count share as the pool separates from the mixture in this
divergence, and equals $\beta$ when $p_T=p_S$. This is a consequence of
the formula, not an accuracy optimum. The formula does not guarantee the
same inequality for empirical shares from fitted densities.
With mean-one group weights, MIS split has
$ESS/N=[(1-\alpha)^2/(1-\beta)+\alpha^2/\beta]^{-1}$.
It maximises global ESS among nonnegative weights with those group sums
by the sum-of-squares inequality. ESS measures weight concentration.
Coverage, correctness and SGD stability require separate checks. Log ESS
and realised target share both globally and per step.

## What the primary papers establish

| Work | Formula or result | Limits and author-stated next steps where verified |
|---|---|---|
| [Veach and Guibas, 1995](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Veach95.pdf), §§3 and 5.5 | Balance heuristic combines proposals with mixture denominator ∑(nⱼ/N)pⱼ. The technique can reduce variance compared with relying on a single proposal. | Monte Carlo integration with defined sampling techniques and densities. The authors propose exploring other multiple-proposal applications, including further rendering problems. This is not a CNN training theorem. |
| [Fedeli et al., 2023](https://re.public.polimi.it/handle/11311/1236403), author abstract | IWDA estimates the joint density of inputs and labels in supervised streams and uses importance-weighted empirical risk minimisation over the stored observations after drift detection. | This is a close precedent for platform retraining. It assumes a supervised stream and analyses abrupt drift. The accessible abstract gives neither the exact weight formula nor the authors' future-work section. |
| [Fedeli, 2021](https://www.politesi.polimi.it/retrieve/27d18993-28e9-4776-9310-12d099b60ca5/2021_12_FEDELI_Tesi.pdf), §§3.1, 4.1–4.2 and 6.2 | The precursor thesis covers balance MIS, GMMs and direct ratio estimation. Its batch framework (Algorithm 1) refits the reference density on the complete latest batch, i.e. all post-drift data, before weighted retraining. There is no acquisition step. | The thesis mainly studies regression in 8–15 dimensions. It proposes studying interactions among drift type, density model, reweighting scheme and learner, and investigating dimensionality reduction and higher-dimensional density models. |
| [Elvira et al., 2019](https://doi.org/10.1214/18-STS668) and [Sbert and Elvira, 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8871238/) | Variants change which proposals contribute to the denominator. Generalised balance MIS also separates the sampling fractions from the denominator coefficients, with a corresponding factor for each proposal in the estimator. | These are Monte Carlo variance and cost comparisons. Sbert and Elvira propose adaptive coefficient selection and applications to adaptive sampling and MCMC. Swapping mixture coefficients in the CNN loss alone does not implement that estimator. |
| [Shimodaira, 2000](https://doi.org/10.1016/S0378-3758(00)00115-4) and [author report](https://stat.sys.i.kyoto-u.ac.jp/wp-content/uploads/2017/07/1998-Shimodaira-rm712-covariate-shift.pdf) | Weighted likelihood under covariate shift. Full density-ratio weighting and uniform weighting can be preferred in different specification regimes. Power weighting uses $w^\lambda$ with $0\le\lambda\le1$. | Results depend on model specification and the predictive criterion. A CNN-specific exponent or stopping rule does not follow. |
| [Cortes, Mansour and Mohri, 2010](https://papers.nips.cc/paper/4156-learning-bounds-for-importance-weighting.pdf) | Finite-sample learning bounds for bounded weights and for some unbounded weights with a bounded second moment. The second moment captures a variance cost. | Their bounds do not make high ESS a sufficient condition for better accuracy. Estimated weights and missing source support remain separate concerns. |
| [Ionides, 2008](https://ionides.github.io/pubs/ionides08-jcgs.pdf), §3 and Appendix B | Truncation $w'=\min(w,c)$ limits tail influence at the cost of bias. Appendix B gives a mean-scaled square-root-of-n threshold as an example for self-normalisation. | Monte Carlo estimator analysis. The threshold is not a universal CNN tuning rule. |
| [Ben-David et al., 2010](https://escholarship.org/uc/item/2nv1j9sc), Theorem 3 | Source–target loss mixture $(1-\alpha)L_S+\alpha L_T$. Bound includes a sample term proportional to √[α²/β + (1−α)²/(1−β)] and terms for domain discrepancy and joint error. | A fixed group coefficient is established. The theorem does not pick an optimal α for selected target labels and ResNet-18. MIS split is a matched-share control, not a new loss family. |
| [Yamada et al., 2011](https://papers.nips.cc/paper/4254-relative-density-ratio-estimation-for-robust-distribution-comparison.pdf), §§2 and 5 | Relative ratio $p_T/[(1-\lambda)p_S+\lambda p_T]$ is bounded by $1/\lambda$ for λ > 0. The paper studies robust distribution comparison and reports a covariate-shift example. | The estimator changes the target-to-proposal ratio being estimated. Same algebra as the thesis MIS reference, which applies it to source and acquired rows together. A source-only relative IW objective is a different training objective. |
| [Tsuboi et al., 2009](https://doi.org/10.2197/ipsjjip.17.138) and [Huang et al., 2006](https://papers.nips.cc/paper_files/paper/2006/hash/a2186aa7c086b46ad4e8bf81e2a3a19b-Abstract.html) | Estimate a density ratio directly or choose source weights by matching kernel feature means. Both avoid fitting two separate densities. | Feature representation, support and regularisation matter. Diagnose estimator failure before expanding the comparison. |
| [Yan, Chaudhuri and Javidi, 2018](https://proceedings.mlr.press/v80/yan18a/yan18a.pdf), §7 | Combines biased logged data and active labels with MIS based on query/logging propensities over a common population. Reports theory and empirical gains. | A known logging policy and sequential disagreement framework differ from GMM concept densities and one acquired batch. The authors propose tighter concentration analysis, using all accumulated data with variance control and handling unknown logging policies. |
| [Farquhar, Gal and Rainforth, 2021](https://arxiv.org/html/2101.11665) | Corrects active sampling bias with probability-based risk estimators. A better risk estimate need not improve deep-model generalisation. | Randomised selection probabilities and estimator purpose matter. This is prior art against equating debiasing and accuracy gains. |
| [Chattopadhyay et al., 2013](https://proceedings.mlr.press/v28/chattopadhyay13.pdf), §5 | Jointly weights source and selects a target batch by matching the resulting set to the unlabelled target distribution. | Distinct optimisation and datasets. The authors leave deeper study of generalisation to future work. Joint weighting and batch selection are established ideas. |
| [Byrd and Lipton, 2019](https://proceedings.mlr.press/v97/byrd19a/byrd19a.pdf), §6 | Observed weight effects diminish during prolonged training in some networks. Weight decay and batch normalisation can affect this behaviour. | The authors ask how to choose stopping and weight decay systematically for IW. This motivates checking step sensitivity on the same batch. It does not predict a universal failure. |
| [Xu, Ye and Ruan, 2021](https://openreview.net/pdf?id=_WnwtieRHxM) | Analyses the transient effects of IW and the eventual margin behaviour under specified separability and optimisation assumptions. | It helps interpret effects that shrink with training. It does not establish the update horizon for the current ResNet. |
| [Fang et al., 2020](https://papers.nips.cc/paper/2020/file/8b9e7ab295e87570551db122a04c6f7c-Paper.pdf), §§2–3 | Dynamic IW alternates kernel mean matching on transformed examples or losses with weighted CNN updates. It reports gains under the studied shifts. | Loss matching uses a labelled validation sample from the target distribution. Matching on unlabelled target features is possible under covariate shift. Reusing the selected labels as representative target validation changes the protocol. The authors suggest averaging old and new weights when small mini-batches make estimation unstable. |
| [An, Ying and Zhu, 2021](https://web.stanford.edu/~lexing/resw.pdf) | Weighted sampling and weighted loss can have the same expected gradient but different gradient variance. For sampling, draw row (i) with probability $w_i/\sum_j w_j$ and use its unweighted gradient. | The exact CNN dynamics and BatchNorm exposure can differ. Use an extra arm only if an optimisation explanation is in question. |
| [Vehtari et al., 2024](https://www.jmlr.org/papers/v25/19-556.html) | PSIS fits a generalised Pareto model to the high-ratio tail. It provides tail and convergence diagnostics for importance sampling estimates. | A Monte Carlo diagnostic is not a CNN learning criterion. Use only if the observed weight tail warrants it. |
| [Elvira, Martino and Robert](https://arxiv.org/abs/1809.04129) | The commonly reported ESS is a function of the normalised weight vector. A variance-based effective sample size depends on the quantity being estimated. | Use the weight-only calculation as a concentration diagnostic and report target coverage separately. |
| [Sun et al., 2024](https://doi.org/10.1049/ipr2.13025) and [Prabhu et al., 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Prabhu_Active_Domain_Adaptation_via_Clustering_Uncertainty-Weighted_Embeddings_ICCV_2021_paper.html) | One-shot source-free active DA and uncertainty-weighted clustering for active visual DA provide acquisition precedents. | Source-free work cannot reuse the source labels at updating. CLUE's reported active DA results do not establish this thesis's post-acquisition GMM MIS comparison. |
| [Hwang et al., 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930539.pdf) | LAMDA acquires a representative target sample and resamples source classes according to an estimated target-to-source label-prior ratio. | Relevant as a label-shift comparison. The reported protocol uses multiple acquisitions and a domain-adaptation objective. |

Unverified future-work statements are omitted. The limitations in the right
column distinguish paper assumptions from implications for the thesis.

## Alternative formulas

- KLIEP estimates $r=p_T/p_S$ by maximising the mean of $\log r$ on
  target observations subject to a mean of one on source observations and
  nonnegative weights. The fitting objective targets the ratio directly.
  See [Tsuboi et al.](https://doi.org/10.2197/ipsjjip.17.138).
- Kernel mean matching chooses source weights to minimise
  $\|\sum_{i\in S}w_i\phi(z_i)/n_S-\sum_{j\in T}\phi(z_j)/n_T\|^2$,
  subject to bounds on individual weights and a near-unit source mean.
  See [Huang et al.](https://papers.nips.cc/paper_files/paper/2006/hash/a2186aa7c086b46ad4e8bf81e2a3a19b-Abstract.html).
- For a fixed target pool of size $M$ and a fixed loss, inverse-inclusion
  correction estimates the pool mean as $\sum_{i\in A}\ell_i/(M\pi_i)$,
  where $\pi_i$ is the marginal probability that row $i$ is selected.
  The identity uses $\mathbb{E}[\mathbf{1}\{i\in A\}]=\pi_i$. It needs
  positive inclusion probabilities. Adaptive sequential estimators have
  additional design and variance considerations.
  See [Farquhar, Gal and Rainforth](https://arxiv.org/html/2101.11665).

## Decision for Step 4

Keep the four arms for the first controlled comparison. Check all four on the
same Random batch and add a nonrandom batch to diagnose acquisition bias when
budget permits. Record coverage, per-class performance, raw and final weight
tails, global and per-step ESS, target share and failures. At 2,000 source
images and 25 acquired labels, β is about 0.01235 and the reference raw MIS
bound is 81. Both reference densities are fitted on at least 2,000 rows
(source training and the whole pool), so the acquired count no longer limits
the density fit. Use held-out development evidence to choose the dimension,
components and covariance before the comparison.

| Observation in development | One next comparison |
|---|---|
| GMM density scores or weights unstable across fitting choices | Compare a direct ratio or a target-pool density. Keep the objective definition explicit. |
| Stable density estimates but heavy-tailed source IW | Compare one bounded relative-ratio or truncation control. Record any change in the target weight share. |
| Same target share, MIS fails to train and split succeeds | Check step count first. If the difference persists, compare resampling with loss weighting on the same weights. |
| MIS split matches the useful gain over equal weights across settings | Add one fixed-share control if asking whether MIS is needed to determine the share. Do not claim a tie from a wide interval. |
| Nonrandom acquisitions omit a target region | Compare against Random at the same budget. Measure coverage. Propensity correction requires a selection design that supplies valid inclusion probabilities. |

IW and the MIS reference now share the same fitted $p_S$ and $p_T$. The
comparison still changes two things at once:
- the weight formula on source rows, $p_T/p_S$ versus $p_T/[(1-\beta)p_S+\beta p_T]$;
- the weights on acquired rows, 1 under IW versus the mixture weight under MIS.

An IW-versus-MIS contrast therefore cannot be attributed to the denominator
alone. MIS versus MIS split holds the group totals fixed and changes only
the weights within each group.

Label-prior correction and posterior drift remain separate. Input-density
weights cannot directly correct changed labels at a fixed input. See
[the drift-specific review](../drift_adaptation/literature_and_candidates.md).
No paper verified here establishes novelty for matched-share ablation in this
exact CNN setup. The defensible contribution would be the evidence about when
a component fails and whether a targeted change fixes that failure.
