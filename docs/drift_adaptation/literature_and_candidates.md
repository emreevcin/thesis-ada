# Drift-specific adaptation — primary-source screening

4 November 2026. Candidates for review, not approved methods.

| Mechanism | Primary evidence | Bounded question for this thesis |
|---|---|---|
| Input shift | [Tsuboi et al.](https://doi.org/10.2197/ipsjjip.17.138) estimate ratios directly. [Yamada et al.](https://papers.nips.cc/paper/4254-relative-density-ratio-estimation-for-robust-distribution-comparison.pdf) study bounded relative ratios. [Chattopadhyay et al.](https://proceedings.mlr.press/v28/chattopadhyay13.html) already combine batch selection and source weighting. | Where does GMM MIS concentrate weights or fail under low source coverage? Compare equal weights, MIS and MIS split on identical batches. If concentration and harm persist under an adequate recipe, compare one supported stabiliser. |
| Label shift | [Lipton et al.](https://proceedings.mlr.press/v80/lipton18a) estimate target priors from black-box predictions. [Alexandari et al.](https://proceedings.mlr.press/v119/alexandari20a.html) study calibrated maximum likelihood. [Zhao et al.](https://proceedings.mlr.press/v130/zhao21b.html) combine class balancing and weighting. Their batched study reports gains from iterative reweighting and discusses cost-sensitive and multi-domain extensions. | Check the archived calibrated correction first. Under a one-shot budget, does prior correction on the same selected batch improve over no correction? Use the construction priors only as an oracle diagnostic. If needed, test one selection adaptation that uses proxy classes without seeing pool labels. |
| Posterior drift | [Žliobaitė et al.](https://proceedings.mlr.press/v17/zliobaite11a/zliobaite11a.pdf) study active queries under evolving streams. [Prabhu et al.](https://openaccess.thecvf.com/content/ICCV2021/html/Prabhu_Active_Domain_Adaptation_via_Clustering_Uncertainty-Weighted_Embeddings_ICCV_2021_paper.html) combine uncertainty and diversity under domain shift. | In a matched-input relabelling design, does a batch that mixes coverage and uncertainty find confidently wrong relabelled regions better than uncertainty alone? Compare with Random and a coverage selector. Report how many changed examples are acquired, and accuracy on changed and unchanged groups after the same update. |

The streaming and iterative protocols do not directly answer the one-shot question. This
screening identifies transfer candidates. It does not establish novelty or prescribe a
deployed drift detector. Compare known drift constructions to identify where each response
works. An operational rule for choosing a response would need its own information-access
and validation checks.
