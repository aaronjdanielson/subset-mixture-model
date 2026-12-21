import Mathlib

/-!
# Attenuation of low-order effects

What a mixture with the same weights at every input can represent when every cell equals its
population value. The regression function is `∑ T, g T`, where `g T` is its effect of the features
in `T`, and the population value of the cells of the subset `s` is `∑ T ⊆ s, g T`.

The existence of such a decomposition with mutually orthogonal `g T`, for independent features,
is the theorem that the paper cites (O'Donnell 2014, Theorem 8.35, parts (4) and (5)); here the
orthogonality is the hypothesis `horth`. `E` is the space of square-integrable functions of the
features, so `‖·‖ ^ 2` is the mean squared error over inputs.
-/

open Finset
open scoped InnerProductSpace

namespace HSMM.Attenuation

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι] [DecidableEq ι]
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The population value of the cells of the subset `s` -/
def cell (g : Finset ι → E) (s : Finset ι) : E := ∑ T ∈ s.powerset, g T

/-- `ρ_T`, the total weight of the subsets that contain `T` -/
def share (S : Finset (Finset ι)) (w : Finset ι → ℝ) (T : Finset ι) : ℝ :=
  ∑ s ∈ S.filter (fun s => T ⊆ s), w s

variable (g : Finset ι → E) (S : Finset (Finset ι)) (w : Finset ι → ℝ)

/-- The mixture multiplies the effect of the features in `T` by `ρ_T`. -/
theorem mixture_eq : ∑ s ∈ S, w s • cell g s = ∑ T, share S w T • g T := by
  simp only [cell, share, smul_sum, sum_smul]
  refine sum_comm' fun s T => ?_
  simp [mem_powerset]

/-- The weight of the subsets that contain the empty set is one. -/
theorem share_empty (hw : ∑ s ∈ S, w s = 1) : share S w ∅ = 1 := by simp [share, hw]

/-- **Attenuation identity.** -/
theorem attenuation (horth : Pairwise fun T T' => ⟪g T, g T'⟫_ℝ = 0) (hw : ∑ s ∈ S, w s = 1) :
    ‖∑ T, g T - ∑ s ∈ S, w s • cell g s‖ ^ 2
      = ∑ T ∈ univ.erase ∅, (1 - share S w T) ^ 2 * ‖g T‖ ^ 2 := by
  have h1 : ∑ T, g T - ∑ s ∈ S, w s • cell g s = ∑ T, (1 - share S w T) • g T := by
    rw [mixture_eq, ← sum_sub_distrib]
    exact sum_congr rfl fun T _ => by rw [sub_smul, one_smul]
  have h2 : ‖∑ T, (1 - share S w T) • g T‖ ^ 2 = ∑ T, (1 - share S w T) ^ 2 * ‖g T‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, sum_inner]
    refine sum_congr rfl fun T _ => ?_
    rw [inner_sum, sum_eq_single T (fun T' _ h => ?_) (by simp)]
    · rw [real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq]; ring
    · rw [real_inner_smul_left, real_inner_smul_right, horth h.symm]; ring
  rw [h1, h2, ← add_sum_erase univ _ (mem_univ ∅), share_empty S w hw]
  ring

/-- The mixture reproduces the regression function if and only if every subset with positive
weight contains the features of every nonzero effect. -/
theorem exact_iff (horth : Pairwise fun T T' => ⟪g T, g T'⟫_ℝ = 0) (hw : ∑ s ∈ S, w s = 1)
    (hn : ∀ s ∈ S, 0 ≤ w s) :
    ∑ s ∈ S, w s • cell g s = ∑ T, g T
      ↔ ∀ s ∈ S, 0 < w s → ∀ T, g T ≠ 0 → T ⊆ s := by
  have hgap : ∀ T, 1 - share S w T = ∑ s ∈ S.filter (fun s => ¬ T ⊆ s), w s := fun T => by
    rw [← hw, ← sum_filter_add_sum_filter_not S (fun s => T ⊆ s) w, share]; ring
  have hzero : ∑ s ∈ S, w s • cell g s = ∑ T, g T
      ↔ ∀ T ∈ univ.erase (∅ : Finset ι), (1 - share S w T) ^ 2 * ‖g T‖ ^ 2 = 0 := by
    rw [← sum_eq_zero_iff_of_nonneg fun T _ => by positivity, ← attenuation g S w horth hw,
      sq_eq_zero_iff, norm_eq_zero, sub_eq_zero, eq_comm]
  rw [hzero]
  constructor
  · intro h s hs hp T hT
    by_contra hsub
    have hne : T ≠ ∅ := fun h0 => hsub (h0 ▸ empty_subset s)
    have h1 := (mul_eq_zero.1 (h T (mem_erase.2 ⟨hne, mem_univ T⟩))).resolve_right
      (pow_ne_zero 2 (norm_ne_zero_iff.2 hT))
    rw [sq_eq_zero_iff, hgap] at h1
    have h2 := (sum_eq_zero_iff_of_nonneg fun s hs => hn s (mem_filter.1 hs).1).1 h1 s
      (mem_filter.2 ⟨hs, hsub⟩)
    exact hp.ne' h2
  · intro h T _
    by_cases hT : g T = 0
    · simp [hT]
    · have : 1 - share S w T = 0 := by
        rw [hgap]
        refine sum_eq_zero fun s hs => ?_
        obtain ⟨hs, hsub⟩ := mem_filter.1 hs
        exact ((hn s hs).eq_or_lt.resolve_right fun hp => hsub (h s hs hp T hT)).symm
      simp [this]

/-- The weights `ρ_j` of single features sum to the average order of the mixture. -/
theorem sum_share_singleton : ∑ j, share S w {j} = ∑ s ∈ S, w s * s.card := by
  simp only [share, singleton_subset_iff]
  rw [sum_comm' (t' := S) (s' := fun s => s) (fun j s => by simp [and_comm])]
  exact sum_congr rfl fun s _ => by rw [sum_const, nsmul_eq_mul, mul_comm]

/-- **Main effects of equal variance.** If the main effects of the `D` features have the same
variance `v`, the mean squared error is at least `(1 - k / D) ^ 2` times their total variance
`D v`, where `k` is the average order of the mixture. Interactions may be present; for an additive
response `D v` is the variance of the regression function. -/
theorem additive_bound [Nonempty ι] (horth : Pairwise fun T T' => ⟪g T, g T'⟫_ℝ = 0)
    (hw : ∑ s ∈ S, w s = 1) {v : ℝ} (hv : ∀ j, ‖g {j}‖ ^ 2 = v) :
    (1 - (∑ s ∈ S, w s * s.card) / Fintype.card ι) ^ 2 * (Fintype.card ι * v)
      ≤ ‖∑ T, g T - ∑ s ∈ S, w s • cell g s‖ ^ 2 := by
  have hD : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hv0 : 0 ≤ v := hv (Classical.arbitrary ι) ▸ sq_nonneg _
  have hsub : (univ.map ⟨fun j : ι => ({j} : Finset ι), singleton_injective⟩)
      ⊆ univ.erase (∅ : Finset ι) := fun T hT => by
    obtain ⟨j, _, rfl⟩ := mem_map.1 hT
    exact mem_erase.2 ⟨(singleton_nonempty j).ne_empty, mem_univ _⟩
  have h1 : ∑ j, (1 - share S w {j}) ^ 2 * v ≤ ‖∑ T, g T - ∑ s ∈ S, w s • cell g s‖ ^ 2 := by
    rw [attenuation g S w horth hw]
    refine le_trans (le_of_eq ?_) (sum_le_sum_of_subset_of_nonneg hsub fun T _ _ => by positivity)
    rw [sum_map]
    exact sum_congr rfl fun j _ => by simp [hv j]
  have h2 : (∑ j, (1 - share S w {j})) ^ 2 ≤ Fintype.card ι * ∑ j, (1 - share S w {j}) ^ 2 := by
    simpa using sq_sum_le_card_mul_sum_sq (s := (univ : Finset ι))
      (f := fun j => 1 - share S w {j})
  have h3 : ∑ j, (1 - share S w {j}) = Fintype.card ι - ∑ s ∈ S, w s * s.card := by
    rw [sum_sub_distrib, sum_share_singleton]; simp
  rw [h3] at h2
  refine le_trans ?_ h1
  rw [← sum_mul, ← mul_assoc]
  refine mul_le_mul_of_nonneg_right ?_ hv0
  have h4 : (1 - (∑ s ∈ S, w s * s.card) / (Fintype.card ι : ℝ)) ^ 2 * Fintype.card ι
      = (Fintype.card ι - ∑ s ∈ S, w s * s.card) ^ 2 / Fintype.card ι := by
    field_simp
  rw [h4, div_le_iff₀ hD, mul_comm]
  exact h2

end HSMM.Attenuation
