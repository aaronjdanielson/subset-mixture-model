import Mathlib

/-!
# Predictive risk of borrowing from partial matches (Proposition 3)

The CRPS is the integrated squared difference between the forecast distribution function and
the indicator `1[y ≤ t]`. Risks are defined with values in `[0, ∞]`, so no integral is
silently taken to be zero; the statements in real numbers also assert that the risks are finite.
-/

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace HSMM.Risk

/-- `1[y ≤ t]` -/
noncomputable def ind (y t : ℝ) : ℝ := if y ≤ t then 1 else 0

/-- `CRPS(G, y) = ∫ (G(t) - 1[y ≤ t])² dt` -/
noncomputable def crps (G : ℝ → ℝ) (y : ℝ) : ℝ≥0∞ :=
  ∫⁻ t, ENNReal.ofReal ((G t - ind y t) ^ 2)

/-- `‖f - g‖²` in `L²(ℝ)` -/
noncomputable def distSq (f g : ℝ → ℝ) : ℝ≥0∞ := ∫⁻ t, ENNReal.ofReal ((f t - g t) ^ 2)

/-- `∫ F (1 - F)` for the distribution function `F` of `μ` -/
noncomputable def spread (μ : Measure ℝ) : ℝ≥0∞ :=
  ∫⁻ t, ENNReal.ofReal (cdf μ t * (1 - cdf μ t))

variable {Ω : Type*} [MeasurableSpace Ω]

/-- `R(G)`: the expected CRPS of a forecast `G` computed from training data `ω ∼ P`, for an
independent future response with law `μ`. -/
noncomputable def risk (P : Measure Ω) (G : Ω → ℝ → ℝ) (μ : Measure ℝ) : ℝ≥0∞ :=
  ∫⁻ ω, ∫⁻ y, crps (G ω) y ∂μ ∂P

/-- The weighted empirical distribution function `∑ᵢ bᵢ 1[Yᵢ ≤ t]` -/
noncomputable def wecdf {n : ℕ} (b : Fin n → ℝ) (Y : Fin n → Ω → ℝ) (ω : Ω) (t : ℝ) : ℝ :=
  ∑ i, b i * ind (Y i ω) t

theorem measurable_ind : Measurable (Function.uncurry ind) := by
  unfold ind Function.uncurry
  exact Measurable.ite (measurableSet_le measurable_fst measurable_snd)
    measurable_const measurable_const

theorem measurable_ind_left (t : ℝ) : Measurable fun y => ind y t :=
  measurable_ind.comp (measurable_id.prodMk measurable_const)

theorem ind_sq (y t : ℝ) : ind y t ^ 2 = ind y t := by unfold ind; split_ifs <;> simp

theorem ind_nonneg (y t : ℝ) : 0 ≤ ind y t := by unfold ind; split_ifs <;> simp

theorem ind_le_one (y t : ℝ) : ind y t ≤ 1 := by unfold ind; split_ifs <;> simp

theorem measurable_cdf' (μ : Measure ℝ) : Measurable fun t => cdf μ t :=
  (monotone_cdf μ).measurable

theorem integrable_ind_comp {P : Measure Ω} [IsProbabilityMeasure P] {Y : Ω → ℝ}
    (hY : Measurable Y) (t : ℝ) : Integrable (fun ω => ind (Y ω) t) P := by
  refine (integrable_const (1 : ℝ)).mono'
    ((measurable_ind_left t).comp hY).aestronglyMeasurable
    (Filter.Eventually.of_forall fun ω => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (ind_nonneg _ _)]
  exact ind_le_one _ _

theorem integral_ind (μ : Measure ℝ) [IsProbabilityMeasure μ] (t : ℝ) :
    ∫ y, ind y t ∂μ = cdf μ t := by
  have : (fun y => ind y t) = (Set.Iic t).indicator fun _ => (1 : ℝ) := by
    funext y; simp [ind, Set.indicator]
  rw [this, integral_indicator measurableSet_Iic]
  simp [cdf_eq_real]

theorem integral_ind_comp {P : Measure Ω} [IsProbabilityMeasure P] {Y : Ω → ℝ}
    (hY : Measurable Y) (t : ℝ) : ∫ ω, ind (Y ω) t ∂P = cdf (P.map Y) t := by
  have := (Measure.isProbabilityMeasure_map_iff (μ := P) hY.aemeasurable).2 inferInstance
  rw [← integral_ind, integral_map hY.aemeasurable (measurable_ind_left t).aestronglyMeasurable]

/-! ### The representation of the expected CRPS -/

/-- At a fixed threshold, the expected squared error of a forecast probability is its squared
distance from the true probability plus the variance of the indicator. -/
theorem lintegral_sq_sub_ind (μ : Measure ℝ) [IsProbabilityMeasure μ] (g t : ℝ) :
    ∫⁻ y, ENNReal.ofReal ((g - ind y t) ^ 2) ∂μ
      = ENNReal.ofReal ((g - cdf μ t) ^ 2) + ENNReal.ofReal (cdf μ t * (1 - cdf μ t)) := by
  have e : ∀ y, (g - ind y t) ^ 2 = g ^ 2 + (1 - 2 * g) * ind y t := fun y => by
    linear_combination ind_sq y t
  have hi : Integrable (fun y => ind y t) μ := integrable_ind_comp measurable_id t
  have hint : Integrable (fun y => (g - ind y t) ^ 2) μ := by
    simp only [e]; exact (integrable_const _).add (hi.const_mul _)
  rw [← ofReal_integral_eq_lintegral_ofReal hint
      (Filter.Eventually.of_forall fun y => sq_nonneg _),
    ← ENNReal.ofReal_add (sq_nonneg _)
      (mul_nonneg (cdf_nonneg μ t) (sub_nonneg.2 (cdf_le_one μ t)))]
  congr 1
  simp only [e]
  rw [integral_add (integrable_const _) (hi.const_mul _), integral_const_mul, integral_ind]
  simp
  ring

/-- **The representation used in the paper**: `E CRPS(G, Y) = ∫ F (1 - F) + E ‖G - F‖²`. -/
theorem risk_eq (P : Measure Ω) [IsProbabilityMeasure P] {G : Ω → ℝ → ℝ}
    (hG : Measurable (Function.uncurry G)) (μ : Measure ℝ) [IsProbabilityMeasure μ] :
    risk P G μ = spread μ + ∫⁻ ω, distSq (G ω) (fun t => cdf μ t) ∂P := by
  have h : ∀ ω, ∫⁻ y, crps (G ω) y ∂μ = distSq (G ω) (fun t => cdf μ t) + spread μ := by
    intro ω
    have hGω : Measurable (G ω) := hG.comp (measurable_const.prodMk measurable_id)
    unfold crps distSq spread
    rw [lintegral_lintegral_swap]
    · simp only [lintegral_sq_sub_ind]
      exact lintegral_add_left
        (((hGω.sub (measurable_cdf' μ)).pow_const 2).ennreal_ofReal) _
    · exact ((((hGω.comp measurable_snd).sub measurable_ind).pow_const 2).ennreal_ofReal
        ).aemeasurable
  unfold risk
  simp only [h]
  rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one, add_comm]

/-- The risk of the true distribution function is `∫ F (1 - F)`. -/
theorem risk_true (P : Measure Ω) [IsProbabilityMeasure P] (μ : Measure ℝ)
    [IsProbabilityMeasure μ] : risk P (fun _ t => cdf μ t) μ = spread μ := by
  rw [risk_eq P (G := fun _ t => cdf μ t) ((measurable_cdf' μ).comp measurable_snd)]
  simp [distSq]

/-! ### Bias and variance of a weighted empirical distribution function -/

theorem measurable_wecdf {n : ℕ} (b : Fin n → ℝ) {Y : Fin n → Ω → ℝ}
    (hY : ∀ i, Measurable (Y i)) : Measurable (Function.uncurry (wecdf b Y)) := by
  unfold wecdf Function.uncurry
  exact Finset.measurable_sum _ fun i _ =>
    (measurable_ind.comp (((hY i).comp measurable_fst).prodMk measurable_snd)).const_mul _

theorem lintegral_sq_wecdf {P : Measure Ω} [IsProbabilityMeasure P] {n : ℕ} (b : Fin n → ℝ)
    {Y : Fin n → Ω → ℝ} (hY : ∀ i, Measurable (Y i)) (hind : iIndepFun Y P) (T t : ℝ) :
    ∫⁻ ω, ENNReal.ofReal ((wecdf b Y ω t - T) ^ 2) ∂P
      = ENNReal.ofReal (∑ i, b i ^ 2 * (cdf (P.map (Y i)) t * (1 - cdf (P.map (Y i)) t))
          + (∑ i, b i * cdf (P.map (Y i)) t - T) ^ 2) := by
  let Z : Fin n → Ω → ℝ := fun i ω => b i * ind (Y i ω) t
  have hZm : ∀ i, Measurable (Z i) := fun i => ((measurable_ind_left t).comp (hY i)).const_mul _
  have hZ : ∀ i, MemLp (Z i) 2 P := fun i => by
    refine MemLp.of_bound (hZm i).aestronglyMeasurable |b i| (Filter.Eventually.of_forall fun ω => ?_)
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (ind_nonneg _ _)]
    exact mul_le_of_le_one_right (abs_nonneg _) (ind_le_one _ _)
  have hZi : ∀ i, Integrable (Z i) P := fun i => (integrable_ind_comp (hY i) t).const_mul _
  have hEZ : ∀ i, ∫ ω, Z i ω ∂P = b i * cdf (P.map (Y i)) t := fun i => by
    rw [integral_const_mul, integral_ind_comp (hY i)]
  have hvar : ∀ i, Var[Z i; P] = b i ^ 2 * (cdf (P.map (Y i)) t * (1 - cdf (P.map (Y i)) t)) := by
    intro i
    rw [variance_eq_sub (hZ i)]
    have : ∫ ω, (Z i ^ 2) ω ∂P = b i ^ 2 * cdf (P.map (Y i)) t := by
      have e : (fun ω => (Z i ^ 2) ω) = fun ω => b i ^ 2 * ind (Y i ω) t := by
        funext ω; simp only [Pi.pow_apply, Z, mul_pow, ind_sq]
      rw [e, integral_const_mul, integral_ind_comp (hY i)]
    rw [this, hEZ]; ring
  have hS : MemLp (fun ω => ∑ i, Z i ω) 2 P := memLp_finsetSum _ fun i _ => hZ i
  have hvarS : Var[fun ω => ∑ i, Z i ω; P]
      = ∑ i, b i ^ 2 * (cdf (P.map (Y i)) t * (1 - cdf (P.map (Y i)) t)) := by
    have h := IndepFun.variance_sum (X := Z) (s := univ) (μ := P) (fun i _ => hZ i)
      fun i _ j _ hij => (hind.indepFun hij).comp
        ((measurable_ind_left t).const_mul (b i)) ((measurable_ind_left t).const_mul (b j))
    rw [← sum_congr rfl fun i _ => hvar i, ← h]
    congr 1
    funext ω; simp
  have hES : ∫ ω, ∑ i, Z i ω ∂P = ∑ i, b i * cdf (P.map (Y i)) t := by
    rw [integral_finsetSum _ fun i _ => hZi i, sum_congr rfl fun i _ => hEZ i]
  have hSi : Integrable (fun ω => ∑ i, Z i ω) P := integrable_finsetSum _ fun i _ => hZi i
  have hsq : Integrable (fun ω => (∑ i, Z i ω) ^ 2) P := hS.integrable_sq
  have e : ∀ ω, (wecdf b Y ω t - T) ^ 2
      = (∑ i, Z i ω) ^ 2 + (-2 * T) * (∑ i, Z i ω) + T ^ 2 := fun ω => by
    simp only [wecdf, Z]; ring
  have hint : Integrable (fun ω => (wecdf b Y ω t - T) ^ 2) P := by
    simp only [e]; exact (hsq.add (hSi.const_mul _)).add (integrable_const _)
  rw [← ofReal_integral_eq_lintegral_ofReal hint
      (Filter.Eventually.of_forall fun ω => sq_nonneg _)]
  congr 1
  have hv := variance_eq_sub hS
  rw [hvarS, hES] at hv
  have hI : ∫ ω, (wecdf b Y ω t - T) ^ 2 ∂P
      = ∫ ω, (∑ i, Z i ω) ^ 2 ∂P + -2 * T * (∑ i, b i * cdf (P.map (Y i)) t) + T ^ 2 := by
    simp only [e]
    have i1 : Integrable (fun ω => (∑ i, Z i ω) ^ 2 + -2 * T * ∑ i, Z i ω) P :=
      hsq.add (hSi.const_mul _)
    have i2 : Integrable (fun ω => -2 * T * ∑ i, Z i ω) P := hSi.const_mul _
    rw [integral_add i1 (integrable_const _), integral_add hsq i2, integral_const_mul, hES]
    simp
  rw [hI]
  simp only [Pi.pow_apply] at hv
  linarith

/-- Integrated variance plus integrated squared bias. -/
theorem lintegral_distSq_wecdf {P : Measure Ω} [IsProbabilityMeasure P] {n : ℕ} (b : Fin n → ℝ)
    {Y : Fin n → Ω → ℝ} (hY : ∀ i, Measurable (Y i)) (hind : iIndepFun Y P) {T : ℝ → ℝ}
    (hT : Measurable T) :
    ∫⁻ ω, distSq (wecdf b Y ω) T ∂P
      = ∑ i, ENNReal.ofReal (b i ^ 2) * spread (P.map (Y i))
        + distSq (fun t => ∑ i, b i * cdf (P.map (Y i)) t) T := by
  have hF : ∀ i, Measurable fun t => cdf (P.map (Y i)) t := fun i => measurable_cdf' _
  have hnn : ∀ i t, 0 ≤ cdf (P.map (Y i)) t * (1 - cdf (P.map (Y i)) t) := fun i t =>
    mul_nonneg (cdf_nonneg _ t) (sub_nonneg.2 (cdf_le_one _ t))
  unfold distSq spread
  rw [lintegral_lintegral_swap]
  · simp only [lintegral_sq_wecdf b hY hind]
    have : ∀ t, ENNReal.ofReal (∑ i, b i ^ 2 * (cdf (P.map (Y i)) t * (1 - cdf (P.map (Y i)) t))
          + (∑ i, b i * cdf (P.map (Y i)) t - T t) ^ 2)
        = ∑ i, ENNReal.ofReal (b i ^ 2)
            * ENNReal.ofReal (cdf (P.map (Y i)) t * (1 - cdf (P.map (Y i)) t))
          + ENNReal.ofReal ((∑ i, b i * cdf (P.map (Y i)) t - T t) ^ 2) := fun t => by
      rw [ENNReal.ofReal_add (sum_nonneg fun i _ => mul_nonneg (sq_nonneg _) (hnn i t))
          (sq_nonneg _),
        ENNReal.ofReal_sum_of_nonneg fun i _ => mul_nonneg (sq_nonneg _) (hnn i t)]
      simp only [ENNReal.ofReal_mul (sq_nonneg _)]
    simp only [this]
    have hm : ∀ i, Measurable fun t =>
        ENNReal.ofReal (cdf (P.map (Y i)) t * (1 - cdf (P.map (Y i)) t)) := fun i =>
      ((hF i).mul (measurable_const.sub (hF i))).ennreal_ofReal
    rw [lintegral_add_left (Finset.measurable_sum _ fun i _ => (hm i).const_mul _),
      lintegral_finsetSum _ fun i _ => (hm i).const_mul _]
    simp only [lintegral_const_mul _ (hm _)]
  · exact ((((measurable_wecdf b hY)).sub (hT.comp measurable_snd)).pow_const 2
      ).ennreal_ofReal.aemeasurable

/-! ### Finite first moments make every quantity finite -/

theorem lintegral_enorm_ind_sub (y : ℝ) : ∫⁻ t, ‖ind y t - ind 0 t‖ₑ = ‖y‖ₑ := by
  have : (fun t => ‖ind y t - ind 0 t‖ₑ)
      = (Set.Ico (min y 0) (max y 0)).indicator fun _ => (1 : ℝ≥0∞) := by
    funext t
    by_cases h1 : y ≤ t <;> by_cases h2 : (0 : ℝ) ≤ t <;>
      simp [ind, Set.indicator, h1, h2]
  rw [this, lintegral_indicator measurableSet_Ico]
  simp only [lintegral_const, one_mul, Measure.restrict_apply_univ, Real.volume_Ico]
  rw [max_sub_min_eq_abs, zero_sub, abs_neg, Real.eNorm_eq_ofReal_abs]

theorem lintegral_enorm_cdf_sub_lt_top {μ : Measure ℝ} [IsProbabilityMeasure μ]
    (hμ : Integrable (fun y => y) μ) : ∫⁻ t, ‖cdf μ t - ind 0 t‖ₑ < ∞ := by
  have h : ∀ t, ‖cdf μ t - ind 0 t‖ₑ ≤ ∫⁻ y, ‖ind y t - ind 0 t‖ₑ ∂μ := fun t => by
    have : cdf μ t - ind 0 t = ∫ y, (ind y t - ind 0 t) ∂μ := by
      have hi : Integrable (fun y => ind y t) μ := integrable_ind_comp measurable_id t
      rw [integral_sub hi (integrable_const _), integral_ind]
      simp
    rw [this]; exact eNorm_integral_le_lintegral_eNorm _
  refine (lintegral_mono h).trans_lt ?_
  rw [lintegral_lintegral_swap]
  · simp only [lintegral_enorm_ind_sub]
    exact hμ.2
  · have h1 : Measurable fun p : ℝ × ℝ => ind p.2 p.1 := measurable_ind.comp measurable_swap
    have h2 : Measurable fun p : ℝ × ℝ => ind 0 p.1 :=
      measurable_ind.comp (measurable_const.prodMk measurable_fst)
    exact (h1.sub h2).eNorm.aemeasurable

theorem spread_lt_top {μ : Measure ℝ} [IsProbabilityMeasure μ]
    (hμ : Integrable (fun y => y) μ) : spread μ < ∞ := by
  refine lt_of_le_of_lt (lintegral_mono fun t => ?_) (lintegral_enorm_cdf_sub_lt_top hμ)
  rw [Real.eNorm_eq_ofReal_abs]
  refine ENNReal.ofReal_le_ofReal ?_
  have h0 := cdf_nonneg μ t
  have h1 := cdf_le_one μ t
  unfold ind
  split_ifs
  · rw [abs_of_nonpos (by linarith)]; nlinarith
  · rw [sub_zero, abs_of_nonneg h0]; nlinarith

theorem distSq_cdf_lt_top {μ ν : Measure ℝ} [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (hμ : Integrable (fun y => y) μ) (hν : Integrable (fun y => y) ν) :
    distSq (fun t => cdf μ t) (fun t => cdf ν t) < ∞ := by
  have hm : Measurable fun t => ‖cdf μ t - ind 0 t‖ₑ :=
    ((measurable_cdf' μ).sub
      (measurable_ind.comp (measurable_const.prodMk measurable_id))).eNorm
  refine lt_of_le_of_lt (b := ∫⁻ t, (‖cdf μ t - ind 0 t‖ₑ + ‖cdf ν t - ind 0 t‖ₑ))
    (lintegral_mono fun t => ?_) ?_
  · simp only [Real.eNorm_eq_ofReal_abs]
    rw [← ENNReal.ofReal_add (abs_nonneg _) (abs_nonneg _)]
    refine ENNReal.ofReal_le_ofReal ?_
    have h0 := cdf_nonneg μ t; have h1 := cdf_le_one μ t
    have k0 := cdf_nonneg ν t; have k1 := cdf_le_one ν t
    have hle : |cdf μ t - cdf ν t| ≤ 1 := abs_le.2 ⟨by linarith, by linarith⟩
    have htri : |cdf μ t - cdf ν t| ≤ |cdf μ t - ind 0 t| + |cdf ν t - ind 0 t| := by
      have := abs_sub_le (cdf μ t) (ind 0 t) (cdf ν t)
      rwa [abs_sub_comm (ind 0 t)] at this
    calc (cdf μ t - cdf ν t) ^ 2 = |cdf μ t - cdf ν t| * |cdf μ t - cdf ν t| := by
          rw [← sq, sq_abs]
      _ ≤ |cdf μ t - cdf ν t| * 1 := by gcongr
      _ ≤ _ := by linarith
  · rw [lintegral_add_left hm]
    exact ENNReal.add_lt_top.2
      ⟨lintegral_enorm_cdf_sub_lt_top hμ, lintegral_enorm_cdf_sub_lt_top hν⟩

end HSMM.Risk
