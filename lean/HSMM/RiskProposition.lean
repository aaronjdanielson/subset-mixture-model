import HSMM.Risk

/-!
# Proposition 3

`μ` is the law of the response at `x`, with distribution function `F`, and `ν` is the law of the
training responses outside the partial match, with distribution function `Q`. The partial-match
cell is a set `S` of training rows, `v = ∫ F (1 - F)`, and `D = ‖F - Q‖²`.
-/

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

set_option linter.unusedSectionVars false

namespace HSMM.Risk

variable {Ω : Type*} [MeasurableSpace Ω]

/-- `v = ∫ F (1 - F)` as a real number -/
noncomputable def var (μ : Measure ℝ) : ℝ := ∫ t, cdf μ t * (1 - cdf μ t)

/-- `‖F - Q‖²` as a real number -/
noncomputable def gap (μ ν : Measure ℝ) : ℝ := ∫ t, (cdf μ t - cdf ν t) ^ 2

theorem var_nonneg (μ : Measure ℝ) : 0 ≤ var μ :=
  integral_nonneg fun t => mul_nonneg (cdf_nonneg μ t) (sub_nonneg.2 (cdf_le_one μ t))

theorem gap_nonneg (μ ν : Measure ℝ) : 0 ≤ gap μ ν := integral_nonneg fun _ => sq_nonneg _

theorem spread_eq {μ : Measure ℝ} [IsProbabilityMeasure μ] (hμ : Integrable (fun y => y) μ) :
    spread μ = ENNReal.ofReal (var μ) := by
  rw [var, integral_eq_lintegral_of_nonneg_ae
    (Filter.Eventually.of_forall fun t =>
      mul_nonneg (cdf_nonneg μ t) (sub_nonneg.2 (cdf_le_one μ t)))
    ((measurable_cdf' μ).mul (measurable_const.sub (measurable_cdf' μ))).aestronglyMeasurable]
  exact (ENNReal.ofReal_toReal (spread_lt_top hμ).ne).symm

theorem distSq_eq {μ ν : Measure ℝ} [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (hμ : Integrable (fun y => y) μ) (hν : Integrable (fun y => y) ν) :
    distSq (fun t => cdf μ t) (fun t => cdf ν t) = ENNReal.ofReal (gap μ ν) := by
  have hm : Measurable fun t => (cdf μ t - cdf ν t) ^ 2 :=
    ((measurable_cdf' μ).sub (measurable_cdf' ν)).pow_const 2
  rw [gap, integral_eq_lintegral_of_nonneg_ae
    (Filter.Eventually.of_forall fun t => sq_nonneg _) hm.aestronglyMeasurable]
  exact (ENNReal.ofReal_toReal (distSq_cdf_lt_top hμ hν).ne).symm

theorem distSq_smul (c : ℝ) {f g f' g' : ℝ → ℝ} (h : ∀ t, f t - g t = c * (f' t - g' t))
    (hm : Measurable fun t => f' t - g' t) :
    distSq f g = ENNReal.ofReal (c ^ 2) * distSq f' g' := by
  unfold distSq
  rw [← lintegral_const_mul _ (hm.pow_const 2).ennreal_ofReal]
  refine lintegral_congr fun t => ?_
  rw [h, mul_pow, ENNReal.ofReal_mul (sq_nonneg _)]

/-- The risk of a weighted empirical distribution function: the irreducible part `v`, the
variance `v ∑ bᵢ²`, and the squared bias from the weight placed outside `S`. -/
theorem risk_wecdf {P : Measure Ω} [IsProbabilityMeasure P] {n : ℕ} {Y : Fin n → Ω → ℝ}
    (hY : ∀ i, Measurable (Y i)) (hind : iIndepFun Y P) {μ ν : Measure ℝ}
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] (hμ : Integrable (fun y => y) μ)
    (hν : Integrable (fun y => y) ν) {S : Finset (Fin n)} (hS : ∀ i ∈ S, P.map (Y i) = μ)
    (hSc : ∀ i ∉ S, P.map (Y i) = ν) (hv : var ν = var μ) {b : Fin n → ℝ}
    (hb : ∑ i, b i = 1) :
    risk P (wecdf b Y) μ
      = ENNReal.ofReal (var μ + var μ * ∑ i, b i ^ 2 + (∑ i ∈ Sᶜ, b i) ^ 2 * gap μ ν) := by
  have hv0 := var_nonneg μ
  have hD0 := gap_nonneg μ ν
  have hspread : ∀ i, spread (P.map (Y i)) = ENNReal.ofReal (var μ) := fun i => by
    by_cases hi : i ∈ S
    · rw [hS i hi, spread_eq hμ]
    · rw [hSc i hi, spread_eq hν, hv]
  have hbias : ∀ t, ∑ i, b i * cdf (P.map (Y i)) t - cdf μ t
      = -(∑ i ∈ Sᶜ, b i) * (cdf μ t - cdf ν t) := fun t => by
    have h1 : ∑ i ∈ S, b i * cdf (P.map (Y i)) t = (∑ i ∈ S, b i) * cdf μ t := by
      rw [sum_mul]; exact sum_congr rfl fun i hi => by rw [hS i hi]
    have h2 : ∑ i ∈ Sᶜ, b i * cdf (P.map (Y i)) t = (∑ i ∈ Sᶜ, b i) * cdf ν t := by
      rw [sum_mul]; exact sum_congr rfl fun i hi => by rw [hSc i (mem_compl.1 hi)]
    rw [← sum_add_sum_compl S, h1, h2]
    have h3 : ∑ i ∈ S, b i = 1 - ∑ i ∈ Sᶜ, b i := by rw [← hb, ← sum_add_sum_compl S]; ring
    rw [h3]; ring
  rw [risk_eq P (measurable_wecdf b hY), lintegral_distSq_wecdf b hY hind (measurable_cdf' μ),
    distSq_smul _ hbias ((measurable_cdf' μ).sub (measurable_cdf' ν)), distSq_eq hμ hν,
    spread_eq hμ, neg_sq]
  simp only [hspread]
  rw [← sum_mul, ← ENNReal.ofReal_sum_of_nonneg fun i _ => sq_nonneg _,
    ← ENNReal.ofReal_mul (sum_nonneg fun i _ => sq_nonneg _),
    ← ENNReal.ofReal_mul (sq_nonneg _),
    ← ENNReal.ofReal_add (by positivity) (by positivity),
    ← ENNReal.ofReal_add hv0 (by positivity)]
  congr 1; ring

/-- The empirical distribution function of the responses in the set `T` of training rows -/
noncomputable def ecdfOn {n : ℕ} (T : Finset (Fin n)) (Y : Fin n → Ω → ℝ) (ω : Ω) (t : ℝ) : ℝ :=
  (1 / (T.card : ℝ)) * ∑ i ∈ T, ind (Y i ω) t

/-- Equal weights on `T` -/
noncomputable def unif {n : ℕ} (T : Finset (Fin n)) (i : Fin n) : ℝ :=
  if i ∈ T then 1 / (T.card : ℝ) else 0

theorem ecdfOn_eq {n : ℕ} (T : Finset (Fin n)) (Y : Fin n → Ω → ℝ) (ω : Ω) (t : ℝ) :
    ecdfOn T Y ω t = ∑ i, unif T i * ind (Y i ω) t := by
  simp only [ecdfOn, unif, ite_mul, zero_mul, sum_ite_mem, univ_inter, mul_sum]

theorem sum_unif {n : ℕ} {T : Finset (Fin n)} (hT : T.Nonempty) : ∑ i, unif T i = 1 := by
  have : (T.card : ℝ) ≠ 0 := by exact_mod_cast (card_pos.2 hT).ne'
  simp only [unif, sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul]
  field_simp

theorem sum_unif_mul {n : ℕ} {T T' : Finset (Fin n)} (hT : T.Nonempty) (h : T ⊆ T') :
    ∑ i, unif T i * unif T' i = 1 / (T'.card : ℝ) := by
  have : (T.card : ℝ) ≠ 0 := by exact_mod_cast (card_pos.2 hT).ne'
  have e : ∀ i, unif T i * unif T' i
      = if i ∈ T then 1 / (T.card : ℝ) * (1 / (T'.card : ℝ)) else 0 := fun i => by
    by_cases hi : i ∈ T
    · simp [unif, hi, h hi]
    · simp [unif, hi]
  simp only [e, sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul]
  field_simp

theorem sum_compl_unif {n : ℕ} {S T : Finset (Fin n)} (h : T ⊆ S) :
    ∑ i ∈ Sᶜ, unif T i = 0 :=
  sum_eq_zero fun i hi => by
    have : i ∉ T := fun hT => mem_compl.1 hi (h hT)
    simp [unif, this]

theorem sum_compl_unif_univ {n : ℕ} (hn : 0 < n) (S : Finset (Fin n)) :
    ∑ i ∈ Sᶜ, unif univ i = 1 - (S.card : ℝ) / n := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hle : S.card ≤ n := by simpa using card_le_univ S
  simp only [unif, mem_univ, ite_true, sum_const, card_compl, card_univ, Fintype.card_fin,
    nsmul_eq_mul, Nat.cast_sub hle]
  field_simp

section Setting

variable {P : Measure Ω} [IsProbabilityMeasure P] {n : ℕ} {Y : Fin n → Ω → ℝ}
variable (hY : ∀ i, Measurable (Y i)) (hind : iIndepFun Y P) {μ ν : Measure ℝ}
variable [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
variable (hμ : Integrable (fun y => y) μ) (hν : Integrable (fun y => y) ν)
variable {S : Finset (Fin n)} (hS : ∀ i ∈ S, P.map (Y i) = μ) (hSc : ∀ i ∉ S, P.map (Y i) = ν)
variable (hv : var ν = var μ)

include hY hind hμ hν hS hSc hv

/-- Risk of `(1 - lam) F̂_C + lam F̂_T` for nested sets `C ⊆ T` with `C ⊆ S` -/
theorem risk_mix {C T : Finset (Fin n)} (hC : C.Nonempty) (hCT : C ⊆ T) (hCS : C ⊆ S)
    (lam : ℝ) :
    risk P (fun ω t => (1 - lam) * ecdfOn C Y ω t + lam * ecdfOn T Y ω t) μ
      = ENNReal.ofReal (var μ + var μ * ((1 - lam) ^ 2 * (1 / (C.card : ℝ))
          + (2 * lam - lam ^ 2) * (1 / (T.card : ℝ)))
          + (lam * ∑ i ∈ Sᶜ, unif T i) ^ 2 * gap μ ν) := by
  have hT : T.Nonempty := hC.mono hCT
  let b : Fin n → ℝ := fun i => (1 - lam) * unif C i + lam * unif T i
  have e : (fun ω t => (1 - lam) * ecdfOn C Y ω t + lam * ecdfOn T Y ω t) = wecdf b Y := by
    funext ω t
    simp only [ecdfOn_eq, wecdf, b, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  have hb : ∑ i, b i = 1 := by
    simp only [b, sum_add_distrib, ← mul_sum, sum_unif hC, sum_unif hT]; ring
  have hb2 : ∑ i, b i ^ 2 = (1 - lam) ^ 2 * (1 / (C.card : ℝ))
      + (2 * lam - lam ^ 2) * (1 / (T.card : ℝ)) := by
    have : ∀ i, b i ^ 2 = (1 - lam) ^ 2 * (unif C i * unif C i)
        + 2 * lam * (1 - lam) * (unif C i * unif T i) + lam ^ 2 * (unif T i * unif T i) :=
      fun i => by simp only [b]; ring
    simp only [this, sum_add_distrib, ← mul_sum, sum_unif_mul hC subset_rfl,
      sum_unif_mul hC hCT, sum_unif_mul hT subset_rfl]
    ring
  have hbc : ∑ i ∈ Sᶜ, b i = lam * ∑ i ∈ Sᶜ, unif T i := by
    simp only [b, sum_add_distrib, ← mul_sum, sum_compl_unif hCS]; ring
  rw [e, risk_wecdf hY hind hμ hν hS hSc hv hb, hb2, hbc]

/-- **Proposition 3(ii).** -/
theorem proposition_3_ii {C : Finset (Fin n)} (hC : C.Nonempty) (hCS : C ⊆ S) (lam : ℝ) :
    let RP := risk P (fun ω t => (1 - lam) * ecdfOn C Y ω t + lam * ecdfOn S Y ω t) μ
    let RA := risk P (fun ω t => (1 - lam) * ecdfOn C Y ω t + lam * ecdfOn univ Y ω t) μ
    RP ≠ ∞ ∧ RA ≠ ∞ ∧
    RP.toReal - RA.toReal
      = (2 * lam - lam ^ 2) * var μ * (1 / (S.card : ℝ) - 1 / n)
        - lam ^ 2 * (1 - (S.card : ℝ) / n) ^ 2 * gap μ ν := by
  obtain ⟨i₀, hi₀⟩ := hC
  have hn : 0 < n := i₀.pos
  have hC : C.Nonempty := ⟨i₀, hi₀⟩
  have hv0 := var_nonneg μ
  have hD0 := gap_nonneg μ ν
  have nn : ∀ T : Finset (Fin n), C ⊆ T → 0 ≤ (1 - lam) ^ 2 * (1 / (C.card : ℝ))
      + (2 * lam - lam ^ 2) * (1 / (T.card : ℝ)) := fun T hT => by
    have hc : (0 : ℝ) < C.card := by exact_mod_cast card_pos.2 hC
    have hcT : (C.card : ℝ) ≤ T.card := by exact_mod_cast card_le_card hT
    have h1 : 1 / (T.card : ℝ) ≤ 1 / C.card := one_div_le_one_div_of_le hc hcT
    have h2 : 0 ≤ 1 / (T.card : ℝ) := by positivity
    nlinarith [mul_nonneg (sq_nonneg (1 - lam)) (sub_nonneg.2 h1)]
  intro RP RA
  have h1 : RP = _ := risk_mix hY hind hμ hν hS hSc hv hC hCS hCS lam
  have h2 : RA = _ := risk_mix hY hind hμ hν hS hSc hv hC (subset_univ C) hCS lam
  refine ⟨h1 ▸ ENNReal.ofReal_ne_top, h2 ▸ ENNReal.ofReal_ne_top, ?_⟩
  have k1 := nn S hCS
  have k2 := nn univ (subset_univ C)
  rw [h1, h2, ENNReal.toReal_ofReal (by positivity), ENNReal.toReal_ofReal (by positivity),
    sum_compl_unif subset_rfl, sum_compl_unif_univ hn, card_univ, Fintype.card_fin]
  ring

/-- **Proposition 3(i).** -/
theorem proposition_3_i (hm : 0 < S.card) (hmn : S.card < n) :
    let RP := risk P (ecdfOn S Y) μ
    let RA := risk P (ecdfOn univ Y) μ
    RP ≠ ∞ ∧ RA ≠ ∞ ∧
    RP.toReal - RA.toReal
      = var μ * (1 / (S.card : ℝ) - 1 / n) - (1 - (S.card : ℝ) / n) ^ 2 * gap μ ν ∧
    (RP.toReal < RA.toReal ↔ var μ * n / (S.card * (n - S.card)) < gap μ ν) := by
  have hSne : S.Nonempty := card_pos.1 hm
  have h := proposition_3_ii hY hind hμ hν hS hSc hv hSne subset_rfl 1
  simp only [sub_self, zero_mul, zero_add, one_mul] at h
  intro RP RA
  have hd : RP.toReal - RA.toReal
      = var μ * (1 / (S.card : ℝ) - 1 / n) - (1 - (S.card : ℝ) / n) ^ 2 * gap μ ν := by
    have := h.2.2; norm_num at this ⊢; exact this
  refine ⟨h.1, h.2.1, hd, ?_⟩
  have hm' : (0 : ℝ) < S.card := by exact_mod_cast hm
  have hnm : (0 : ℝ) < (n : ℝ) - S.card := sub_pos.2 (by exact_mod_cast hmn)
  have hn' : (0 : ℝ) < n := by linarith
  rw [← sub_neg, hd]
  have e : var μ * (1 / (S.card : ℝ) - 1 / n) - (1 - (S.card : ℝ) / n) ^ 2 * gap μ ν
      = (((n : ℝ) - S.card) / n) ^ 2 * (var μ * n / (S.card * (n - S.card)) - gap μ ν) := by
    field_simp
  have hp : 0 < (((n : ℝ) - S.card) / n) ^ 2 := by positivity
  rw [e, mul_neg_iff]
  constructor
  · rintro (h | h)
    · linarith [h.2]
    · linarith [h.1]
  · intro h; exact Or.inl ⟨hp, by linarith⟩

end Setting

/-- **Proposition 3(iii).** Fixed weights that sum to one, on responses that all have the
target law. (Nonnegativity of the weights is not needed.) -/
theorem proposition_3_iii {P : Measure Ω} [IsProbabilityMeasure P] {n : ℕ} {Y : Fin n → Ω → ℝ}
    (hY : ∀ i, Measurable (Y i)) (hind : iIndepFun Y P) {μ : Measure ℝ} [IsProbabilityMeasure μ]
    (hμ : Integrable (fun y => y) μ) (hlaw : ∀ i, P.map (Y i) = μ) {b : Fin n → ℝ}
    (hb : ∑ i, b i = 1) :
    risk P (wecdf b Y) μ ≠ ∞ ∧ risk P (fun _ t => cdf μ t) μ ≠ ∞ ∧
    (risk P (wecdf b Y) μ).toReal - (risk P (fun _ t => cdf μ t) μ).toReal
      = var μ * ∑ i, b i ^ 2 := by
  have h := risk_wecdf hY hind hμ hμ (S := univ) (fun i _ => hlaw i)
    (fun i hi => absurd (mem_univ i) hi) rfl hb
  have hv0 := var_nonneg μ
  have hs : 0 ≤ var μ * ∑ i, b i ^ 2 := by positivity
  rw [h, risk_true, spread_eq hμ]
  refine ⟨ENNReal.ofReal_ne_top, ENNReal.ofReal_ne_top, ?_⟩
  simp only [compl_univ, sum_empty]
  rw [ENNReal.toReal_ofReal (by nlinarith), ENNReal.toReal_ofReal hv0]
  ring

/-- Two different targets cannot both be close to the same forecast. -/
theorem half_distSq_le {G F₀ F₁ : ℝ → ℝ} (hG : Measurable G) (h0 : Measurable F₀) :
    ENNReal.ofReal (1 / 2) * distSq F₁ F₀ ≤ distSq G F₀ + distSq G F₁ := by
  have hm : Measurable fun t => ENNReal.ofReal ((G t - F₀ t) ^ 2) :=
    ((hG.sub h0).pow_const 2).ennreal_ofReal
  unfold distSq
  rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, ← lintegral_add_left hm]
  refine lintegral_mono fun t => ?_
  rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (sq_nonneg _) (sq_nonneg _)]
  refine ENNReal.ofReal_le_ofReal ?_
  nlinarith [sq_nonneg (2 * G t - F₀ t - F₁ t)]

/-- **Proposition 3(iv).** `K₀` and `K₁` give the law of the response at every input and agree
except at `x`; no training input equals `x`. The training responses then have the same joint
law under both, and every forecast computed from them has excess risk at least
`‖F₁ - F₀‖² / 4` under one of the two. The excess risks may be infinite. -/
theorem proposition_3_iv {𝒳 : Type*} (K₀ K₁ : 𝒳 → Measure ℝ) [∀ z, IsProbabilityMeasure (K₀ z)]
    [∀ z, IsProbabilityMeasure (K₁ z)] (x : 𝒳) (hK : ∀ z, z ≠ x → K₀ z = K₁ z) {n : ℕ}
    (X : Fin n → 𝒳) (hX : ∀ i, X i ≠ x) (h0 : Integrable (fun y => y) (K₀ x))
    (h1 : Integrable (fun y => y) (K₁ x)) (G : (Fin n → ℝ) → ℝ → ℝ)
    (hG : Measurable (Function.uncurry G)) :
    let P₀ := Measure.pi fun i => K₀ (X i)
    let P₁ := Measure.pi fun i => K₁ (X i)
    ENNReal.ofReal (gap (K₁ x) (K₀ x) / 4)
      ≤ max (risk P₀ G (K₀ x) - risk P₀ (fun _ t => cdf (K₀ x) t) (K₀ x))
          (risk P₁ G (K₁ x) - risk P₁ (fun _ t => cdf (K₁ x) t) (K₁ x)) := by
  intro P₀ P₁
  have hP : P₁ = P₀ := by
    simp only [P₀, P₁]; congr 1; funext i; exact (hK _ (hX i)).symm
  rw [hP, risk_true, risk_true, risk_eq P₀ hG, risk_eq P₀ hG,
    ENNReal.add_sub_cancel_left (spread_lt_top h0).ne,
    ENNReal.add_sub_cancel_left (spread_lt_top h1).ne]
  set A := ∫⁻ ω, distSq (G ω) (fun t => cdf (K₀ x) t) ∂P₀
  set B := ∫⁻ ω, distSq (G ω) (fun t => cdf (K₁ x) t) ∂P₀
  have hmeas : Measurable fun ω => distSq (G ω) (fun t => cdf (K₀ x) t) := by
    unfold distSq
    exact Measurable.lintegral_prod_right'
      (f := fun p : (Fin n → ℝ) × ℝ => ENNReal.ofReal ((G p.1 p.2 - cdf (K₀ x) p.2) ^ 2))
      ((hG.sub ((measurable_cdf' _).comp measurable_snd)).pow_const 2).ennreal_ofReal
  have hsum : ENNReal.ofReal (gap (K₁ x) (K₀ x) / 2) ≤ A + B := by
    calc ENNReal.ofReal (gap (K₁ x) (K₀ x) / 2)
        = ∫⁻ _, ENNReal.ofReal (1 / 2)
            * distSq (fun t => cdf (K₁ x) t) (fun t => cdf (K₀ x) t) ∂P₀ := by
          rw [lintegral_const, measure_univ, mul_one, distSq_eq h1 h0,
            ← ENNReal.ofReal_mul (by norm_num)]
          congr 1; ring
      _ ≤ ∫⁻ ω, (distSq (G ω) (fun t => cdf (K₀ x) t)
            + distSq (G ω) (fun t => cdf (K₁ x) t)) ∂P₀ :=
          lintegral_mono fun ω => half_distSq_le
            (hG.comp (measurable_const.prodMk measurable_id)) (measurable_cdf' _)
      _ = A + B := lintegral_add_left hmeas _
  by_contra hlt
  rw [not_le, max_lt_iff] at hlt
  have h4 := gap_nonneg (K₁ x) (K₀ x)
  have : A + B < ENNReal.ofReal (gap (K₁ x) (K₀ x) / 2) := by
    calc A + B < ENNReal.ofReal (gap (K₁ x) (K₀ x) / 4)
          + ENNReal.ofReal (gap (K₁ x) (K₀ x) / 4) := ENNReal.add_lt_add hlt.1 hlt.2
      _ = _ := by rw [← ENNReal.ofReal_add (by positivity) (by positivity)]; congr 1; ring
  exact absurd hsum (not_le.2 this)

/-! ### Two remarks made in the text around Proposition 3 -/

/-- A location shift does not change `∫ F (1 - F)`. -/
theorem var_shift (μ : Measure ℝ) [IsProbabilityMeasure μ] (c : ℝ) :
    var (μ.map fun y => y + c) = var μ := by
  have hm : Measurable fun y : ℝ => y + c := measurable_id.add_const c
  have := (Measure.isProbabilityMeasure_map_iff (μ := μ) hm.aemeasurable).2 inferInstance
  have h : ∀ t, cdf (μ.map fun y => y + c) t = cdf μ (t - c) := fun t => by
    rw [cdf_eq_real, cdf_eq_real, map_measureReal_apply hm measurableSet_Iic]
    congr 1; ext y; simp [le_sub_iff_add_le]
  unfold var
  simp only [h]
  exact integral_sub_right_eq_self (fun t => cdf μ t * (1 - cdf μ t)) c

/-- For a cell with `n` observations and a fixed parent distribution `ρ`, the risk of
`(1 - lam) F̂ + lam P` exceeds that of `F` by `(1 - lam)² v / n + lam² ‖P - F‖²`. -/
theorem risk_fixed_parent {P : Measure Ω} [IsProbabilityMeasure P] {n : ℕ} (hn : 0 < n)
    {Y : Fin n → Ω → ℝ} (hY : ∀ i, Measurable (Y i)) (hind : iIndepFun Y P) {μ ρ : Measure ℝ}
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ρ] (hμ : Integrable (fun y => y) μ)
    (hρ : Integrable (fun y => y) ρ) (hlaw : ∀ i, P.map (Y i) = μ) (lam : ℝ) :
    risk P (fun ω t => (1 - lam) * ecdfOn univ Y ω t + lam * cdf ρ t) μ
      = ENNReal.ofReal (var μ + ((1 - lam) ^ 2 * (var μ / n) + lam ^ 2 * gap ρ μ)) := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hv0 := var_nonneg μ
  have hD0 := gap_nonneg ρ μ
  let b : Fin n → ℝ := fun _ => (1 - lam) * (1 / n)
  have e : ∀ ω t, (1 - lam) * ecdfOn univ Y ω t = wecdf b Y ω t := fun ω t => by
    simp only [ecdfOn, wecdf, b, ← mul_sum, card_univ, Fintype.card_fin]; ring
  have hmeas : Measurable (Function.uncurry
      fun ω t => (1 - lam) * ecdfOn univ Y ω t + lam * cdf ρ t) := by
    simp only [e]
    exact (measurable_wecdf b hY).add (((measurable_cdf' ρ).comp measurable_snd).const_mul lam)
  have hT : Measurable fun t => cdf μ t - lam * cdf ρ t :=
    (measurable_cdf' μ).sub ((measurable_cdf' ρ).const_mul lam)
  have h1 : ∀ ω, distSq (fun t => (1 - lam) * ecdfOn univ Y ω t + lam * cdf ρ t)
      (fun t => cdf μ t) = distSq (wecdf b Y ω) fun t => cdf μ t - lam * cdf ρ t := fun ω => by
    unfold distSq
    refine lintegral_congr fun t => ?_
    simp only [e]; congr 2; ring
  have hsum : ∑ _i : Fin n, (1 - lam) * (1 / (n : ℝ)) = 1 - lam := by
    simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; field_simp
  have hbias : ∀ t, ∑ i, b i * cdf (P.map (Y i)) t - (cdf μ t - lam * cdf ρ t)
      = lam * (cdf ρ t - cdf μ t) := fun t => by
    simp only [hlaw, ← sum_mul, b, hsum]; ring
  rw [risk_eq P hmeas]
  simp only [h1]
  rw [lintegral_distSq_wecdf b hY hind hT,
    distSq_smul lam hbias ((measurable_cdf' ρ).sub (measurable_cdf' μ)), distSq_eq hρ hμ]
  simp only [hlaw, spread_eq hμ, b]
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
    ← ENNReal.ofReal_mul (sq_nonneg _), ← ENNReal.ofReal_mul (Nat.cast_nonneg _),
    ← ENNReal.ofReal_mul (sq_nonneg _), ← ENNReal.ofReal_add (by positivity) (by positivity),
    ← ENNReal.ofReal_add hv0 (by positivity)]
  congr 1; field_simp

/-- That excess is smallest at `lam = v / (v + n ‖P - F‖²)`. -/
theorem optimal_fraction {n : ℕ} (hn : 0 < n) {v δ : ℝ} (hv : 0 < v) (hδ : 0 ≤ δ) (lam : ℝ) :
    (1 - v / (v + n * δ)) ^ 2 * (v / n) + (v / (v + n * δ)) ^ 2 * δ
      ≤ (1 - lam) ^ 2 * (v / n) + lam ^ 2 * δ := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hs : 0 < v + n * δ := by positivity
  have : (1 - lam) ^ 2 * (v / n) + lam ^ 2 * δ
      - ((1 - v / (v + n * δ)) ^ 2 * (v / n) + (v / (v + n * δ)) ^ 2 * δ)
      = (v / n + δ) * (lam - v / (v + n * δ)) ^ 2 := by
    field_simp; ring
  have h2 : 0 ≤ (v / n + δ) * (lam - v / (v + n * δ)) ^ 2 := by positivity
  linarith

end HSMM.Risk
