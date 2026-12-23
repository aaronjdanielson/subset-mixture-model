# Machine-checked proofs

Lean 4 proofs of the formal results in "Hierarchical Subset Mixtures for Probabilistic
Regression with Categorical Predictors". Every result stated with a proof in the paper is
included; for Proposition 4 the algebra is included and the limit argument is not (see below).

| Paper | Theorem | File |
|---|---|---|
| Proposition 1 (kernel cells) | `HSMM.Model.proposition_1` | `HSMM/Provenance.lean` |
| Corollary 1 (shared features) | `HSMM.Model.corollary_1` | `HSMM/SharedFeatures.lean` |
| Corollary 1, mean weights, both cell families | `corollary_1_student`, `corollary_1_kernel` | `HSMM/SharedFeatures.lean` |
| Text after Corollary 1: gain from one further agreement | `rowWeight_increment`, `rowWeight_increment_mono` | `HSMM/SharedFeatures.lean` |
| Proposition 2 (predictive mean) | `proposition_2_student`, `proposition_2_kernel` | `HSMM/Provenance.lean` |
| Representation of the expected CRPS | `HSMM.Risk.risk_eq` | `HSMM/Risk.lean` |
| Proposition 3 (i)-(iv) | `HSMM.Risk.proposition_3_i` to `proposition_3_iv` | `HSMM/RiskProposition.lean` |
| Text after Proposition 3: location shift, best fraction for a fixed parent | `var_shift`, `risk_fixed_parent`, `optimal_fraction` | `HSMM/RiskProposition.lean` |
| Attenuation of low-order effects: identity, exact recovery, main effects of equal variance | `HSMM.Attenuation.attenuation`, `exact_iff`, `additive_bound` | `HSMM/Attenuation.lean` |
| Attenuation for the expected CRPS, and finiteness of the expected CRPS | `HSMM.CRPSAttenuation.threshold_identity`, `excess_crps`, `score_finite` | `HSMM/CRPSAttenuation.lean` |
| Proposition 4 (subset weights and count weights): parts (i) and (ii) and the crossover at 5/8, algebra only | `HSMM.CountWeights.proposition_4_i`, `proposition_4_ii`, `proposition_4_ii_eq`, `proposition_4_crossover` | `HSMM/CountWeights.lean` |

`HSMM/Model.lean` defines the model as in Section 3 of the paper: cells, borrowing fractions,
parent weights, Student-t and kernel cells, and mixture weights. The parent weights are computed
from the variances of the parents, as in the paper, and are not free parameters.

## Checking the proofs

With [elan](https://github.com/leanprover/elan) installed, run in this directory:

```sh
lake exe cache get   # downloads the compiled Mathlib library (several GB)
lake build
```

The build stops with an error if any proof fails. `HSMM/Check.lean` also fails the build if a
main theorem rests on anything other than Lean's three standard axioms (an unfinished proof would
show up there), and it shows that the hypotheses of the theorems can be satisfied.

## What is assumed and what is not covered

- The training responses are not all equal (`0 < σ̂²`). Otherwise the root distribution is not a
  density.
- The results hold for any dictionary of nonempty subsets, not only for all subsets up to a given
  order, and for both pooling toward the parents and pooling toward the root.
- The Student-t cells are defined by the formulas in the paper. Their derivation as posterior
  predictive distributions of the Normal-Inverse-Gamma model is standard and is not repeated.
  The normalizing constant of the density is written as the integral it stands for.
- The variances `V_u` enter as the formulas in the paper. That they are the variances of the cell
  distributions is not proved; the results need only that they are nonnegative, which is.
- Proposition 3 concerns empirical distribution functions with fixed weights, as in the paper.
- Proposition 4 is checked for the limiting forecasts `q P + (1 - q) Q`: the excess risk of such a
  forecast, the weights of the product kernel and their odds, the lower bound with equality for
  equal factors, and the crossover. The limit argument (convergence of the smoothed empirical
  distribution functions, vanishing root share) and the equal weights of a fit that treats the
  two features alike are not formalized.
- The attenuation results take the orthogonal decomposition of a function of independent features
  as given. The paper cites a proof (O'Donnell 2014, *Analysis of Boolean Functions*, Theorem 8.35).
  The version for the expected CRPS assumes a finite input distribution and fixed weights, takes the
  decomposition at every threshold as a hypothesis for the true conditional distribution functions and
  the subset distribution functions, and requires the squared norms of the effects to be measurable in
  the threshold. It does not construct the effects from a joint law.
- Cross-fitting, the optimization of the mixture weights, and the Python implementation are not
  covered.
