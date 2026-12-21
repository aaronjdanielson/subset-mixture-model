import HSMM.Model

/-!
# Propositions 1 and 2

Proposition 1 writes the predictive distribution of kernel cells as a share of the root
distribution plus a weighted sum of kernels centered at the training responses. Proposition 2
writes the predictive mean of both cell families as a weighted average of the training
responses.
-/

open Finset MeasureTheory

set_option linter.unusedSectionVars false

namespace HSMM

section Expand

variable {ι : Type*} [DecidableEq ι] {E : Type*} [AddCommGroup E] [Module ℝ E] {n : ℕ}

/-- `(r, β) ↦ r • root + ∑ i, β i • e i`, as a linear map -/
noncomputable def expandL (root : E) (e : Fin n → E) : (ℝ × (Fin n → ℝ)) →ₗ[ℝ] E :=
  (LinearMap.fst ℝ ℝ (Fin n → ℝ)).smulRight root
    + ∑ i, ((LinearMap.proj i).comp (LinearMap.snd ℝ ℝ (Fin n → ℝ))).smulRight (e i)

theorem expandL_apply (root : E) (e : Fin n → E) (z : ℝ × (Fin n → ℝ)) :
    expandL root e z = z.1 • root + ∑ i, z.2 i • e i := by simp [expandL]

/-- Mixing over subsets mixes the root shares and the observation weights. -/
theorem mix_expand (O : Finset (Finset ι)) (v : Finset ι → ℝ) (root : E) (e : Fin n → E)
    (r : Finset ι → ℝ) (β : Finset ι → Fin n → ℝ) :
    mix O v root (fun s => r s • root + ∑ i, β s i • e i)
      = mix O v (1 : ℝ) r • root + ∑ i, mix O v (0 : Fin n → ℝ) β i • e i := by
  have h := map_mix (expandL root e) O v (1, 0) (fun s => (r s, β s))
  have h1 := map_mix (LinearMap.fst ℝ ℝ (Fin n → ℝ)) O v (1, 0) (fun s => (r s, β s))
  have h2 := map_mix (LinearMap.snd ℝ ℝ (Fin n → ℝ)) O v (1, 0) (fun s => (r s, β s))
  simp only [LinearMap.fst_apply, LinearMap.snd_apply] at h1 h2
  simp only [expandL_apply, h1, h2] at h
  simpa using h.symm

end Expand

namespace Model

variable {ι : Type*} [DecidableEq ι] {α : ι → Type*} [∀ j, DecidableEq (α j)] {n : ℕ}
variable (M : Model ι α n) (x : ∀ j, α j)

/-! ### Cells -/

theorem ownKde_eq (s : Finset ι) :
    M.ownKde x s = ∑ i, M.q x s i • fun y => phi M.h (y - M.y i) := by
  funext y
  simp only [ownKde, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, q, ite_mul, zero_mul, sum_ite_mem,
    univ_inter, mul_sum]

/-- The expansion of a kernel cell in Proposition 1 -/
theorem kCellPdf_expand (s : Finset ι) (y : ℝ) :
    M.kCellPdf x s y = M.rootShare x (M.kOmega x) s * M.rootPdf y
      + ∑ i, M.beta x (M.kOmega x) s i * phi M.h (y - M.y i) := by
  have h := pool_expand M.R (M.lam x) (M.kOmega x) (M.q x)
    (fun i y => phi M.h (y - M.y i)) M.rootPdf s
  have e : M.ownKde x = fun s => ∑ i, M.q x s i • fun y => phi M.h (y - M.y i) :=
    funext (M.ownKde_eq x)
  rw [kCellPdf, e, h]
  simp [rootShare, beta, Finset.sum_apply]

variable {M x} {ω : Finset ι → Finset ι → ℝ}

theorem beta_nonneg (hw : ValidWeights M.R (M.lam x) ω) (s : Finset ι) (i : Fin n) :
    0 ≤ M.beta x ω s i := by
  have hC : Convex ℝ {f : Fin n → ℝ | ∀ i, 0 ≤ f i} := by
    intro f hf g hg a b ha hb _ i
    have h1 : 0 ≤ f i := hf i
    have h2 : 0 ≤ g i := hg i
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    positivity
  exact pool_mem hw hC (fun _ => le_rfl) (fun s _ => Or.inr (M.q_nonneg x s)) s i

theorem rootShare_nonneg (hw : ValidWeights M.R (M.lam x) ω) (s : Finset ι) :
    0 ≤ M.rootShare x ω s :=
  pool_mem hw (convex_Ici (0 : ℝ)) (Set.mem_Ici.2 zero_le_one)
    (fun _ _ => Or.inr (Set.mem_Ici.2 le_rfl)) s

/-- The root share and the observation weights of a cell sum to one. -/
theorem rootShare_add_sum_beta (hw : ValidWeights M.R (M.lam x) ω) (s : Finset ι) :
    M.rootShare x ω s + ∑ i, M.beta x ω s i = 1 := by
  have h := pool_expand M.R (M.lam x) ω (M.q x) (fun _ => (1 : ℝ)) (1 : ℝ) s
  have h1 : pool M.R (M.lam x) ω (1 : ℝ) (fun s => ∑ i, M.q x s i • (1 : ℝ)) s = 1 := by
    refine pool_mem hw (convex_singleton (1 : ℝ)) rfl (fun s _ => ?_) s
    by_cases ho : M.Observed x s
    · right; simp [M.sum_q x ho]
    · left; exact M.lam_eq_one x ho
  rw [h1] at h
  simpa [rootShare, beta] using h.symm

/-- `a_u = β_u + r_u q_0` -/
theorem cellWeights_eq (s : Finset ι) (i : Fin n) :
    M.cellWeights x ω s i = M.beta x ω s i + M.rootShare x ω s / n := by
  have h := pool_expand M.R (M.lam x) ω (M.q x) (fun i => (Pi.single i 1 : Fin n → ℝ)) (q0 n) s
  have e : (fun s => ∑ i, M.q x s i • (Pi.single i 1 : Fin n → ℝ)) = M.q x := by
    funext s j; simp [Finset.sum_apply, Pi.single_apply]
  rw [e] at h
  have := congrFun h i
  simp only [Pi.add_apply, Pi.smul_apply, Finset.sum_apply, smul_eq_mul, Pi.single_apply, mul_ite,
    mul_one, mul_zero, sum_ite_eq, mem_univ, ite_true, q0] at this
  rw [cellWeights, this, rootShare, beta]; ring

/-- The locations determined by the pooling recursion with parent weights `ω` -/
noncomputable def loc (M : Model ι α n) (x : ∀ j, α j) (ω : Finset ι → Finset ι → ℝ) :
    Finset ι → ℝ := pool M.R (M.lam x) ω M.grandMean (M.cellMean x)

/-- `m_u = a_uᵀ y` -/
theorem loc_eq (s : Finset ι) : M.loc x ω s = ∑ i, M.cellWeights x ω s i * M.y i := by
  let L : (Fin n → ℝ) →ₗ[ℝ] ℝ := ∑ i, (LinearMap.proj i).smulRight (M.y i)
  have hL : ∀ f, L f = ∑ i, f i * M.y i := fun f => by simp [L]
  have h := map_pool M.R (M.lam x) ω L (q0 n) (M.q x) s
  have h0 : ∑ i, q0 n i * M.y i = M.grandMean := by
    simp only [q0, grandMean, ← mul_sum]; ring
  simp only [hL, h0, M.sum_q_mul x] at h
  exact h.symm

theorem kMoments_fst : (fun s => (M.kMoments x s).1) = M.loc x (M.kOmega x) := by
  refine pool_unique M.R (M.lam x) (M.kOmega x) _ _ _ ?_ fun s hs => ?_
  · simp [kMoments, cellRec_empty]
  · rw [M.kMoments_of_ne x hs]; rfl

theorem tCell_loc : (fun s => (M.tCell x s).loc) = M.loc x (M.tOmega x) := by
  refine pool_unique M.R (M.lam x) (M.tOmega x) _ _ _ ?_ fun s hs => ?_
  · simp [tCell, cellRec_empty]
  · rw [M.tCell_of_ne x hs]; rfl

theorem cellWeights_nonneg (hw : ValidWeights M.R (M.lam x) ω) (s : Finset ι) (i : Fin n) :
    0 ≤ M.cellWeights x ω s i := by
  rw [cellWeights_eq]
  have h1 := beta_nonneg hw s i
  have h2 := rootShare_nonneg hw s
  positivity

theorem sum_cellWeights (hn : 0 < n) (hw : ValidWeights M.R (M.lam x) ω) (s : Finset ι) :
    ∑ i, M.cellWeights x ω s i = 1 := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp only [cellWeights_eq, sum_add_distrib, sum_const, card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  rw [mul_div_cancel₀ _ hn', add_comm]
  exact rootShare_add_sum_beta hw s

/-! ### The cell distributions have the locations as means -/

theorem rootPdf_mean (hσ : 0 < M.sigmaSq) : IsDensityWithMean M.rootPdf M.grandMean := by
  have h1 := M.one_lt_a₀
  have h2 := M.κ₁_pos
  have h3 : 0 < M.a₀ - 1 := by linarith
  have h4 : 0 < M.a₀ := by linarith
  exact isDensityWithMean_tPdf (by linarith) (by positivity) _

theorem tCellPdf_mean (hσ : 0 < M.sigmaSq) (s : Finset ι) :
    IsDensityWithMean (M.tCellPdf x s) (M.tCell x s).loc := by
  by_cases hs : s = ∅
  · subst hs
    rw [tCellPdf_empty, tCell, cellRec_empty]
    exact rootPdf_mean hσ
  rw [tCellPdf, ite_eq_right hs]
  have h1 := M.one_lt_a₀
  have h2 : (0 : ℝ) ≤ M.count x s := Nat.cast_nonneg _
  exact isDensityWithMean_tPdf (by linarith) (M.tCell_pos x hσ s).2 _

theorem ownKde_mean {s : Finset ι} (ho : M.Observed x s) :
    IsDensityWithMean (M.ownKde x s) (M.cellMean x s) := by
  have h := convex_isDensityWithMean.sum_mem (t := univ) (w := M.q x s)
    (z := fun i => ((fun y => phi M.h (y - M.y i) : ℝ → ℝ), M.y i))
    (fun i _ => M.q_nonneg x s i) (M.sum_q x ho) fun i _ => isDensityWithMean_phi M.h_pos _
  change IsDensityWithMean _ _ at h
  simp only [Prod.fst_sum, Prod.snd_sum, Prod.smul_mk, smul_eq_mul, M.sum_q_mul x] at h
  rwa [M.ownKde_eq x]

theorem kCellPdf_mean (hσ : 0 < M.sigmaSq) (s : Finset ι) :
    IsDensityWithMean (M.kCellPdf x s) (M.kMoments x s).1 := by
  have h := pool_mem (M.kValid x) convex_isDensityWithMean
    (root := (M.rootPdf, M.grandMean)) (own := fun s => (M.ownKde x s, M.cellMean x s))
    (rootPdf_mean hσ) (fun s _ => by
      by_cases ho : M.Observed x s
      · exact Or.inr (ownKde_mean ho)
      · exact Or.inl (M.lam_eq_one x ho)) s
  have h1 := map_pool M.R (M.lam x) (M.kOmega x) (LinearMap.fst ℝ (ℝ → ℝ) ℝ)
    (M.rootPdf, M.grandMean) (fun s => (M.ownKde x s, M.cellMean x s)) s
  have h2 := map_pool M.R (M.lam x) (M.kOmega x) (LinearMap.snd ℝ (ℝ → ℝ) ℝ)
    (M.rootPdf, M.grandMean) (fun s => (M.ownKde x s, M.cellMean x s)) s
  simp only [LinearMap.fst_apply, LinearMap.snd_apply] at h1 h2
  change IsDensityWithMean _ _ at h
  rw [h1, h2] at h
  have e : (M.kMoments x s).1 = M.loc x (M.kOmega x) s := congrFun kMoments_fst s
  rw [e]
  exact h

/-! ### Predictions at `x` -/

theorem betaX_nonneg (hw : ValidWeights M.R (M.lam x) ω) (i : Fin n) : 0 ≤ M.betaX x ω i := by
  unfold betaX mix
  split_ifs
  · exact le_rfl
  · rw [Finset.sum_apply]
    exact sum_nonneg fun s _ => mul_nonneg (M.mixWeight_nonneg x s) (beta_nonneg hw s i)

theorem rootShareX_nonneg (hw : ValidWeights M.R (M.lam x) ω) : 0 ≤ M.rootShareX x ω := by
  unfold rootShareX mix
  split_ifs
  · exact zero_le_one
  · exact sum_nonneg fun s _ => mul_nonneg (M.mixWeight_nonneg x s) (rootShare_nonneg hw s)

theorem rootShareX_add_sum_betaX (hw : ValidWeights M.R (M.lam x) ω) :
    M.rootShareX x ω + ∑ i, M.betaX x ω i = 1 := by
  have h := mix_expand (M.support x) (M.mixWeight x) (1 : ℝ) (fun _ : Fin n => (1 : ℝ))
    (M.rootShare x ω) (M.beta x ω)
  have h1 : mix (M.support x) (M.mixWeight x) (1 : ℝ)
      (fun s => M.rootShare x ω s • (1 : ℝ) + ∑ i, M.beta x ω s i • (1 : ℝ)) = 1 := by
    refine mix_mem (fun s _ => M.mixWeight_nonneg x s) (M.sum_mixWeight x)
      (convex_singleton (1 : ℝ)) rfl fun s _ => ?_
    simpa using rootShare_add_sum_beta hw s
  rw [h1] at h
  simpa [rootShareX, betaX] using h.symm

/-- `A(x) = β(x) + r(x) q_0` -/
theorem weightsX_eq (i : Fin n) :
    M.weightsX x ω i = M.betaX x ω i + M.rootShareX x ω / n := by
  unfold weightsX betaX rootShareX mix
  split_ifs
  · simp [q0]
  · simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, cellWeights_eq, mul_add, sum_add_distrib,
      sum_div, mul_div_assoc]

theorem weightsX_nonneg (hw : ValidWeights M.R (M.lam x) ω) (i : Fin n) :
    0 ≤ M.weightsX x ω i := by
  rw [weightsX_eq]
  have h1 := betaX_nonneg hw i
  have h2 := rootShareX_nonneg hw
  positivity

theorem sum_weightsX (hn : 0 < n) (hw : ValidWeights M.R (M.lam x) ω) :
    ∑ i, M.weightsX x ω i = 1 := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp only [weightsX_eq, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [mul_div_cancel₀ _ hn', add_comm]
  exact rootShareX_add_sum_betaX hw

/-- `m(x)`, the mixture of the cell locations, eq. (9) -/
noncomputable def predictiveMean (M : Model ι α n) (x : ∀ j, α j)
    (ω : Finset ι → Finset ι → ℝ) : ℝ :=
  mix (M.support x) (M.mixWeight x) M.grandMean (M.loc x ω)

/-- `m(x) = ∑ᵢ Aᵢ(x) yᵢ` -/
theorem predictiveMean_eq : M.predictiveMean x ω = ∑ i, M.weightsX x ω i * M.y i := by
  let L : (Fin n → ℝ) →ₗ[ℝ] ℝ := ∑ i, (LinearMap.proj i).smulRight (M.y i)
  have hL : ∀ f, L f = ∑ i, f i * M.y i := fun f => by simp [L]
  have h := map_mix L (M.support x) (M.mixWeight x) (q0 n) (M.cellWeights x ω)
  have h0 : ∑ i, q0 n i * M.y i = M.grandMean := by
    simp only [q0, grandMean, ← mul_sum]; ring
  simp only [hL, h0, ← loc_eq] at h
  exact h.symm

/-- A mixture of cell distributions with means `loc` has mean `m(x)`. -/
theorem predictive_mean_aux (hσ : 0 < M.sigmaSq) {p : Finset ι → ℝ → ℝ}
    (hp : ∀ s, IsDensityWithMean (p s) (M.loc x ω s)) :
    IsDensityWithMean (mix (M.support x) (M.mixWeight x) M.rootPdf p)
      (M.predictiveMean x ω) := by
  have h := mix_mem (E := (ℝ → ℝ) × ℝ) (fun s _ => M.mixWeight_nonneg x s) (M.sum_mixWeight x)
    convex_isDensityWithMean (root := (M.rootPdf, M.grandMean))
    (f := fun s => (p s, M.loc x ω s)) (rootPdf_mean hσ) fun s _ => hp s
  have h1 := map_mix (LinearMap.fst ℝ (ℝ → ℝ) ℝ) (M.support x) (M.mixWeight x)
    (M.rootPdf, M.grandMean) fun s => (p s, M.loc x ω s)
  have h2 := map_mix (LinearMap.snd ℝ (ℝ → ℝ) ℝ) (M.support x) (M.mixWeight x)
    (M.rootPdf, M.grandMean) fun s => (p s, M.loc x ω s)
  simp only [LinearMap.fst_apply, LinearMap.snd_apply] at h1 h2
  change IsDensityWithMean _ _ at h
  rw [h1, h2] at h
  exact h

variable (M x)

/-- **Proposition 1.** For kernel cells, `β_u ≥ 0`, `r_u ≥ 0`, `r_u + ∑ᵢ β_{u,i} = 1`, and
`p_u(y) = r_u p₀(y) + ∑ᵢ β_{u,i} φ_h(y - yᵢ)`. The same holds for the predictive distribution
with `β(x)` and `r(x)`, and its mean is `∑ᵢ Aᵢ(x) yᵢ` with `Aᵢ(x) = βᵢ(x) + r(x) / n`. -/
theorem proposition_1 (hσ : 0 < M.sigmaSq) :
    let β := M.beta x (M.kOmega x)
    let r := M.rootShare x (M.kOmega x)
    let βx := M.betaX x (M.kOmega x)
    let rx := M.rootShareX x (M.kOmega x)
    (∀ s, (∀ i, 0 ≤ β s i) ∧ 0 ≤ r s ∧ r s + ∑ i, β s i = 1 ∧
      ∀ y, M.kCellPdf x s y = r s * M.rootPdf y + ∑ i, β s i * phi M.h (y - M.y i)) ∧
    (∀ y, M.kPredictive x y = rx * M.rootPdf y + ∑ i, βx i * phi M.h (y - M.y i)) ∧
    rx + ∑ i, βx i = 1 ∧
    IsDensityWithMean (M.kPredictive x) (∑ i, (βx i + rx / n) * M.y i) := by
  have hw := M.kValid x
  refine ⟨fun s => ⟨beta_nonneg hw s, rootShare_nonneg hw s, rootShare_add_sum_beta hw s,
    M.kCellPdf_expand x s⟩, fun y => ?_, rootShareX_add_sum_betaX hw, ?_⟩
  · have h := mix_expand (M.support x) (M.mixWeight x) M.rootPdf
      (fun i y => phi M.h (y - M.y i)) (M.rootShare x (M.kOmega x)) (M.beta x (M.kOmega x))
    have e : M.kCellPdf x = fun s => M.rootShare x (M.kOmega x) s • M.rootPdf
        + ∑ i, M.beta x (M.kOmega x) s i • fun y => phi M.h (y - M.y i) := by
      funext s y; rw [M.kCellPdf_expand x]; simp [Finset.sum_apply]
    rw [kPredictive, e, h]
    simp [rootShareX, betaX, Finset.sum_apply]
  · have h := predictive_mean_aux (M := M) (x := x) (ω := M.kOmega x) hσ (p := M.kCellPdf x)
      fun s => by rw [← kMoments_fst]; exact kCellPdf_mean hσ s
    rw [predictiveMean_eq] at h
    simp only [weightsX_eq] at h
    exact h

/-- **Proposition 2, Student-t cells.** The weights `a_u` and `A(x)` are nonnegative and sum to
one, `m_u = a_uᵀ y`, `m_u` is the mean of the cell distribution, and the mean of the predictive
distribution is `∑ᵢ Aᵢ(x) yᵢ`. -/
theorem proposition_2_student (hσ : 0 < M.sigmaSq) :
    let a := M.cellWeights x (M.tOmega x)
    let A := M.weightsX x (M.tOmega x)
    (∀ s, (∀ i, 0 ≤ a s i) ∧ ∑ i, a s i = 1 ∧ (M.tCell x s).loc = ∑ i, a s i * M.y i ∧
      IsDensityWithMean (M.tCellPdf x s) (M.tCell x s).loc) ∧
    (∀ i, 0 ≤ A i) ∧ ∑ i, A i = 1 ∧
    IsDensityWithMean (M.tPredictive x) (∑ i, A i * M.y i) := by
  have hw := M.tValid x hσ
  have hn := M.n_pos_of_sigmaSq hσ
  have hloc : ∀ s, (M.tCell x s).loc = M.loc x (M.tOmega x) s := congrFun tCell_loc
  refine ⟨fun s => ⟨cellWeights_nonneg hw s, sum_cellWeights hn hw s, ?_, tCellPdf_mean hσ s⟩,
    weightsX_nonneg hw, sum_weightsX hn hw, ?_⟩
  · rw [hloc, loc_eq]
  · rw [← predictiveMean_eq]
    exact predictive_mean_aux hσ fun s => by rw [← hloc]; exact tCellPdf_mean hσ s

/-- **Proposition 2, kernel cells.** -/
theorem proposition_2_kernel (hσ : 0 < M.sigmaSq) :
    let a := M.cellWeights x (M.kOmega x)
    let A := M.weightsX x (M.kOmega x)
    (∀ s, (∀ i, 0 ≤ a s i) ∧ ∑ i, a s i = 1 ∧ (M.kMoments x s).1 = ∑ i, a s i * M.y i ∧
      IsDensityWithMean (M.kCellPdf x s) (M.kMoments x s).1) ∧
    (∀ i, 0 ≤ A i) ∧ ∑ i, A i = 1 ∧
    IsDensityWithMean (M.kPredictive x) (∑ i, A i * M.y i) := by
  have hw := M.kValid x
  have hn := M.n_pos_of_sigmaSq hσ
  have hloc : ∀ s, (M.kMoments x s).1 = M.loc x (M.kOmega x) s := congrFun kMoments_fst
  refine ⟨fun s => ⟨cellWeights_nonneg hw s, sum_cellWeights hn hw s, ?_, kCellPdf_mean hσ s⟩,
    weightsX_nonneg hw, sum_weightsX hn hw, ?_⟩
  · rw [hloc, loc_eq]
  · rw [← predictiveMean_eq]
    exact predictive_mean_aux hσ fun s => by rw [← hloc]; exact kCellPdf_mean hσ s

end Model
end HSMM
