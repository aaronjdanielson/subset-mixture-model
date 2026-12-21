import HSMM.Risk
import HSMM.Attenuation

/-!
# Excess CRPS of a population mixture of subset CDFs

The input has finite support X with masses p. For each threshold t, represent a
function of x by its coordinates multiplied by sqrt (p x). Its squared Euclidean
norm then equals its mean square over x. The hypotheses on g are the population
orthogonal decomposition, applied to the conditional CDF at each threshold.
We keep the intercept in this decomposition, but never integrate its norm.

Only the irreducible score has to be finite for subtraction. The nonnegative
integrals use extended reals, with no convention assigning zero to an infinite
integral. A separate finiteness theorem applies to finite-first-moment cells.
-/

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal InnerProductSpace

namespace HSMM.CRPSAttenuation

open HSMM.Risk HSMM.Attenuation

variable {X ι : Type*} [Fintype X] [Fintype ι] [DecidableEq ι]

/-- A finite input distribution. -/
structure Design (X : Type*) [Fintype X] where
  p : X → ℝ
  nonneg : ∀ x, 0 ≤ p x
  total : ∑ x, p x = 1

/-- A fixed convex combination of the population cell distributions. -/
structure Pool (ι : Type*) where
  S : Finset (Finset ι)
  w : Finset ι → ℝ
  nonneg : ∀ s ∈ S, 0 ≤ w s
  total : ∑ s ∈ S, w s = 1

noncomputable def forecast (W : Pool ι) (ν : Finset ι → X → Measure ℝ) (x : X) (t : ℝ) : ℝ :=
  ∑ s ∈ W.S, W.w s * cdf (ν s x) t

/-- The expected CRPS at an independent test pair, averaging over the input law. -/
noncomputable def score (D : Design X) (μ : X → Measure ℝ) (F : X → ℝ → ℝ) : ℝ≥0∞ :=
  ∑ x, ENNReal.ofReal (D.p x) * ∫⁻ y, crps (F x) y ∂(μ x)

private theorem cell_score (μ : Measure ℝ) [IsProbabilityMeasure μ] (F : ℝ → ℝ)
    (hF : Measurable F) :
    (∫⁻ y, crps F y ∂μ) = spread μ + distSq F (fun t => cdf μ t) := by
  have h : Measurable (Function.uncurry (fun _ : Unit => F)) := hF.comp measurable_snd
  simpa only [risk, lintegral_const, measure_univ, mul_one] using
    risk_eq (Measure.dirac ()) (G := fun _ => F) h μ

/-- Exchange a finite weighted sum and a nonnegative integral. -/
private theorem integrate {J : Type*} (A : Finset J) (a : J → ℝ) (f : J → ℝ → ℝ)
    (ha : ∀ i, 0 ≤ a i) (hf : ∀ i t, 0 ≤ f i t) (hm : ∀ i, Measurable (f i)) :
    (∫⁻ t, ENNReal.ofReal (∑ i ∈ A, a i * f i t)) =
      ∑ i ∈ A, ENNReal.ofReal (a i) * ∫⁻ t, ENNReal.ofReal (f i t) := by
  have e (t : ℝ) : ENNReal.ofReal (∑ i ∈ A, a i * f i t) =
      ∑ i ∈ A, ENNReal.ofReal (a i) * ENNReal.ofReal (f i t) := by
    rw [ENNReal.ofReal_sum_of_nonneg (fun i _ => mul_nonneg (ha i) (hf i t))]
    exact sum_congr rfl fun i _ => ENNReal.ofReal_mul (ha i)
  simp only [e]
  rw [lintegral_finsetSum _ fun i _ => (hm i).ennreal_ofReal.const_mul (ENNReal.ofReal (a i))]
  exact sum_congr rfl fun i _ => lintegral_const_mul' _ _ ENNReal.ofReal_ne_top

theorem score_eq (D : Design X) (μ : X → Measure ℝ) [∀ x, IsProbabilityMeasure (μ x)]
    (F : X → ℝ → ℝ) (hF : ∀ x, Measurable (F x)) :
    score D μ F = (∑ x, ENNReal.ofReal (D.p x) * spread (μ x)) +
      ∫⁻ t, ENNReal.ofReal (∑ x, D.p x * (F x t - cdf (μ x) t) ^ 2) := by
  have h (x : X) := cell_score (μ x) (F x) (hF x)
  rw [integrate univ D.p (fun x t => (F x t - cdf (μ x) t) ^ 2) D.nonneg
    (fun _ _ => sq_nonneg _) (fun x => ((hF x).sub (measurable_cdf' _)).pow_const 2)]
  simp only [score, h, distSq, mul_add, sum_add_distrib]

private theorem score_true (D : Design X) (μ : X → Measure ℝ) [∀ x, IsProbabilityMeasure (μ x)] :
    score D μ (fun x t => cdf (μ x) t) = ∑ x, ENNReal.ofReal (D.p x) * spread (μ x) := by
  rw [score_eq D μ _ (fun _ => measurable_cdf' _)]
  simp

omit [Fintype X] [Fintype ι] [DecidableEq ι] in
private theorem forecast_measurable (W : Pool ι) (ν : Finset ι → X → Measure ℝ) (x : X) :
    Measurable (forecast W ν x) :=
  Finset.measurable_sum _ fun s _ => (measurable_cdf' (ν s x)).const_mul (W.w s)

/-- An ANOVA description of the CDFs at each threshold. The functions g are
weighted by sqrt p in their input coordinate, and the subset CDF is the sum
of precisely the effects retained by that subset. -/
structure Decomposition (D : Design X) (W : Pool ι) (μ : X → Measure ℝ)
    (ν : Finset ι → X → Measure ℝ) (g : ℝ → Finset ι → EuclideanSpace ℝ X) : Prop where
  orthogonal : ∀ t, Pairwise fun T U => ⟪g t T, g t U⟫_ℝ = 0
  full : ∀ t x, (∑ T, g t T) x = Real.sqrt (D.p x) * cdf (μ x) t
  subset : ∀ t s, s ∈ W.S → ∀ x,
    cell (g t) s x = Real.sqrt (D.p x) * cdf (ν s x) t
  measurable : ∀ T, Measurable fun t => ‖g t T‖ ^ 2

variable (D : Design X) (W : Pool ι) (μ : X → Measure ℝ) (ν : Finset ι → X → Measure ℝ)
    (g : ℝ → Finset ι → EuclideanSpace ℝ X)

theorem threshold_identity (h : Decomposition D W μ ν g) (t : ℝ) :
    ∑ x, D.p x * (forecast W ν x t - cdf (μ x) t) ^ 2 =
      ∑ T ∈ univ.erase ∅, (1 - share W.S W.w T) ^ 2 * ‖g t T‖ ^ 2 := by
  rw [← attenuation (g t) W.S W.w (h.orthogonal t) W.total, EuclideanSpace.real_norm_sq_eq]
  refine sum_congr rfl fun x _ => ?_
  have he : (∑ s ∈ W.S, W.w s • cell (g t) s) x =
      Real.sqrt (D.p x) * forecast W ν x t := by
    change (EuclideanSpace.projₗ (𝕜 := ℝ) x) (∑ s ∈ W.S, W.w s • cell (g t) s) = _
    rw [map_sum, forecast, mul_sum]
    refine sum_congr rfl fun s hs => ?_
    change W.w s * cell (g t) s x = _
    rw [h.subset t s hs x]
    ring
  rw [PiLp.sub_apply, h.full t x, he, ← mul_sub, mul_pow, Real.sq_sqrt (D.nonneg x),
    sub_sq_comm]

/-- Excess expected CRPS equals the sum of the integrated nonconstant effect
energies times the squared shares omitted by the global mixture. -/
theorem excess_crps [∀ x, IsProbabilityMeasure (μ x)]
    [∀ s x, IsProbabilityMeasure (ν s x)]
    (hm : ∀ x, Integrable (fun y => y) (μ x)) (h : Decomposition D W μ ν g) :
    score D μ (forecast W ν) - score D μ (fun x t => cdf (μ x) t) =
      ∑ T ∈ univ.erase ∅, ENNReal.ofReal ((1 - share W.S W.w T) ^ 2) *
        ∫⁻ t, ENNReal.ofReal (‖g t T‖ ^ 2) := by
  have hfinite : (∑ x, ENNReal.ofReal (D.p x) * spread (μ x)) < ∞ :=
    ENNReal.sum_lt_top.mpr fun x _ =>
      ENNReal.mul_lt_top ENNReal.ofReal_lt_top (spread_lt_top (hm x))
  rw [score_eq D μ _ (forecast_measurable W ν), score_true, ENNReal.add_sub_cancel_left hfinite.ne]
  simp only [threshold_identity D W μ ν g h]
  exact integrate (univ.erase ∅) (fun T => (1 - share W.S W.w T) ^ 2)
    (fun T t => ‖g t T‖ ^ 2) (fun _ => sq_nonneg _) (fun _ _ => sq_nonneg _) h.measurable

omit [Fintype ι] [DecidableEq ι] in
/-- First moments for the truth and the active cells imply finite expected CRPS.
The argument uses a finite-sum bound, so no moment conditions on the individual
ANOVA terms have to be added. -/
theorem score_finite [∀ x, IsProbabilityMeasure (μ x)] [∀ s x, IsProbabilityMeasure (ν s x)]
    (hm : ∀ x, Integrable (fun y => y) (μ x))
    (hn : ∀ s ∈ W.S, ∀ x, Integrable (fun y => y) (ν s x)) :
    score D μ (forecast W ν) < ∞ := by
  unfold score
  refine ENNReal.sum_lt_top.mpr fun x _ => ENNReal.mul_lt_top ENNReal.ofReal_lt_top ?_
  rw [cell_score _ _ (forecast_measurable W ν x)]
  refine ENNReal.add_lt_top.mpr ⟨spread_lt_top (hm x), ?_⟩
  let a (s : Finset ι) : ℝ := (W.S.card : ℝ) * W.w s ^ 2
  let f (s : Finset ι) (t : ℝ) := (cdf (ν s x) t - cdf (μ x) t) ^ 2
  have ha (s) : 0 ≤ a s := mul_nonneg (Nat.cast_nonneg _) (sq_nonneg _)
  have hb (t : ℝ) : (forecast W ν x t - cdf (μ x) t) ^ 2 ≤ ∑ s ∈ W.S, a s * f s t := by
    have he : forecast W ν x t - cdf (μ x) t =
        ∑ s ∈ W.S, W.w s * (cdf (ν s x) t - cdf (μ x) t) := by
      simp only [forecast, mul_sub, sum_sub_distrib, ← sum_mul, W.total, one_mul]
    rw [he]
    refine (sq_sum_le_card_mul_sum_sq (s := W.S)
      (f := fun s => W.w s * (cdf (ν s x) t - cdf (μ x) t))).trans_eq ?_
    rw [mul_sum]
    exact sum_congr rfl fun s _ => by simp only [a, f, mul_pow, mul_assoc]
  unfold distSq
  refine lt_of_le_of_lt (b := ∫⁻ t, ENNReal.ofReal (∑ s ∈ W.S, a s * f s t))
    (lintegral_mono fun t => ENNReal.ofReal_le_ofReal (hb t)) ?_
  rw [integrate W.S a f ha (fun _ _ => sq_nonneg _)
    (fun s => ((measurable_cdf' (ν s x)).sub (measurable_cdf' (μ x))).pow_const 2)]
  exact ENNReal.sum_lt_top.mpr fun s hs =>
    ENNReal.mul_lt_top ENNReal.ofReal_lt_top (distSq_cdf_lt_top (hn s hs x) (hm x))

end HSMM.CRPSAttenuation

/-- info: 'HSMM.CRPSAttenuation.excess_crps' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms HSMM.CRPSAttenuation.excess_crps
/-- info: 'HSMM.CRPSAttenuation.score_finite' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms HSMM.CRPSAttenuation.score_finite
