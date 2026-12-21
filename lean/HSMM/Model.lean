import HSMM.Pooling
import HSMM.Densities

/-!
# The model of the paper

Definitions follow Section 3 of the paper, with the same symbols. An input `x` is fixed
throughout: every cell `(s, v)` is the cell `(s, x_s)` of any input `x` that takes the values
`v` on `s`, so a statement for all `x` and `s` is a statement for all cells.
-/

open Finset MeasureTheory

set_option linter.unusedSectionVars false

namespace HSMM

/-- Training data, dictionary, parent rule, hyperparameters, and logits. -/
structure Model (ι : Type*) [DecidableEq ι] (α : ι → Type*) (n : ℕ) where
  /-- categorical predictors of the training rows -/
  X : Fin n → ∀ j, α j
  /-- responses of the training rows -/
  y : Fin n → ℝ
  /-- the subset dictionary; the root `∅` is not a member -/
  𝒮 : Finset (Finset ι)
  empty_notMem : ∅ ∉ 𝒮
  /-- which cells a cell borrows from (`dropOne 𝒮` in the paper) -/
  R : ParentRule 𝒮
  κ₁ : ℝ
  κ₁_pos : 0 < κ₁
  γ : ℝ
  ε : ℝ
  ε_pos : 0 < ε
  a₀ : ℝ
  one_lt_a₀ : 1 < a₀
  /-- kernel bandwidth -/
  h : ℝ
  h_pos : 0 < h
  /-- mixture logits -/
  η : Finset ι → ℝ

namespace Model

variable {ι : Type*} [DecidableEq ι] {α : ι → Type*} [∀ j, DecidableEq (α j)] {n : ℕ}
variable (M : Model ι α n) (x : ∀ j, α j)

/-! ### Cells and the root (Section 3.1) -/

/-- `I_u`, the training rows of the cell `u = (s, x_s)`. -/
def rows (s : Finset ι) : Finset (Fin n) := univ.filter fun i => ∀ j ∈ s, M.X i j = x j

/-- `n_u` -/
def count (s : Finset ι) : ℕ := (M.rows x s).card

/-- A cell is observed if `n_u ≥ 1`. -/
def Observed (s : Finset ι) : Prop := 1 ≤ M.count x s

instance (s : Finset ι) : Decidable (M.Observed x s) := inferInstanceAs (Decidable (1 ≤ _))

/-- `ȳ_u` -/
noncomputable def cellMean (s : Finset ι) : ℝ := (∑ i ∈ M.rows x s, M.y i) / M.count x s

/-- `S_u` -/
noncomputable def cellSS (s : Finset ι) : ℝ := ∑ i ∈ M.rows x s, (M.y i - M.cellMean x s) ^ 2

/-- `ȳ`, the grand mean -/
noncomputable def grandMean : ℝ := (∑ i, M.y i) / n

/-- `σ̂²`, the variance of the training responses -/
noncomputable def sigmaSq : ℝ := (∑ i, (M.y i - M.grandMean) ^ 2) / n

/-! ### Borrowing fractions and parent weights (Section 3.2) -/

/-- `κ_j = κ₁ exp(γ (j - 1))` -/
noncomputable def kappa (j : ℕ) : ℝ := M.κ₁ * Real.exp (M.γ * ((j : ℝ) - 1))

/-- `λ_u = κ_{|s|} / (n_u + κ_{|s|})`, eq. (2) -/
noncomputable def lam (s : Finset ι) : ℝ :=
  M.kappa s.card / (M.count x s + M.kappa s.card)

/-- `ω_{up}`, eq. (1), as a function of the variances `V` of the cells -/
noncomputable def omega (V : Finset ι → ℝ) (s t : Finset ι) : ℝ :=
  ((M.count x t + 1) / (V t + M.ε)) / ∑ t' ∈ M.R.par s, (M.count x t' + 1) / (V t' + M.ε)

/-! ### Student-t cells (Section 3.3) -/

/-- Location `m_u`, variance `V_u`, and squared scale `τ_u²` of a Student-t cell. -/
structure TCell where
  loc : ℝ
  var : ℝ
  scaleSq : ℝ

/-- One step of the Student-t recursion: the cell `s` from the cells `f` of its parents. -/
noncomputable def tStep (s : Finset ι) (f : Finset ι → TCell) : TCell :=
  let ω := M.omega x (fun t => (f t).var) s
  let mbar := ∑ t ∈ M.R.par s, ω t * (f t).loc
  let Vbar := ∑ t ∈ M.R.par s, ω t * ((f t).var + ((f t).loc - mbar) ^ 2)
  let κ := M.kappa s.card
  let N : ℝ := M.count x s
  let a := M.a₀ + N / 2
  let b := (M.a₀ - 1) * Vbar + M.cellSS x s / 2
    + κ * N / (2 * (κ + N)) * (M.cellMean x s - mbar) ^ 2
  { loc := (1 - M.lam x s) * M.cellMean x s + M.lam x s * mbar
    var := b * (κ + N + 1) / ((a - 1) * (κ + N))
    scaleSq := b * (κ + N + 1) / (a * (κ + N)) }

/-- The Student-t cells, computed from the root upwards. -/
noncomputable def tCell : Finset ι → TCell :=
  cellRec
    { loc := M.grandMean
      var := M.sigmaSq
      scaleSq := (M.a₀ - 1) * M.sigmaSq * (M.κ₁ + 1) / (M.a₀ * M.κ₁) }
    (M.tStep x)

/-- Parent weights of the Student-t cells -/
noncomputable def tOmega : Finset ι → Finset ι → ℝ := M.omega x fun t => (M.tCell x t).var

/-- The root prior predictive `t_{2a₀}(y; ȳ, (a₀-1) σ̂² (κ₁+1) / (a₀ κ₁))` -/
noncomputable def rootPdf : ℝ → ℝ :=
  tPdf (2 * M.a₀) M.grandMean ((M.a₀ - 1) * M.sigmaSq * (M.κ₁ + 1) / (M.a₀ * M.κ₁))

/-- `p_u(y) = t_{2a_u}(y; m_u, τ_u²)` with `a_u = a₀ + n_u / 2`, eq. (4). The root is not
updated by its own rows: its distribution is the prior predictive. -/
noncomputable def tCellPdf (s : Finset ι) : ℝ → ℝ :=
  if s = ∅ then M.rootPdf else
    tPdf (2 * (M.a₀ + (M.count x s : ℝ) / 2)) (M.tCell x s).loc (M.tCell x s).scaleSq

@[simp] theorem tCellPdf_empty : M.tCellPdf x ∅ = M.rootPdf := by simp [tCellPdf]

/-! ### Kernel cells (Section 3.5) -/

/-- One step of the recursion for the location and second moment `(m_u, E_u)`. -/
noncomputable def kStep (s : Finset ι) (f : Finset ι → ℝ × ℝ) : ℝ × ℝ :=
  let ω := M.omega x (fun t => (f t).2 - (f t).1 ^ 2) s
  ((1 - M.lam x s) * M.cellMean x s + M.lam x s * ∑ t ∈ M.R.par s, ω t * (f t).1,
    (1 - M.lam x s) * ((∑ i ∈ M.rows x s, M.y i ^ 2) / M.count x s + M.h ^ 2)
      + M.lam x s * ∑ t ∈ M.R.par s, ω t * (f t).2)

/-- Location and second moment `(m_u, E_u)` of the kernel cells. -/
noncomputable def kMoments : Finset ι → ℝ × ℝ :=
  cellRec (M.grandMean, M.grandMean ^ 2 + (1 + 1 / M.κ₁) * M.sigmaSq) (M.kStep x)

/-- `V_u = E_u - m_u²` -/
noncomputable def kVar (s : Finset ι) : ℝ := (M.kMoments x s).2 - (M.kMoments x s).1 ^ 2

/-- Parent weights of the kernel cells -/
noncomputable def kOmega : Finset ι → Finset ι → ℝ := M.omega x (M.kVar x)

/-- `n_u⁻¹ ∑_{i ∈ I_u} φ_h(y - y_i)` -/
noncomputable def ownKde (s : Finset ι) : ℝ → ℝ := fun y =>
  (1 / (M.count x s : ℝ)) * ∑ i ∈ M.rows x s, phi M.h (y - M.y i)

/-- `p_u`, eq. (7) -/
noncomputable def kCellPdf : Finset ι → ℝ → ℝ :=
  pool M.R (M.lam x) (M.kOmega x) M.rootPdf (M.ownKde x)

/-! ### Mixture weights (Section 3.4) -/

/-- `𝒮(x)`, the subsets whose cell at `x` is observed -/
def support : Finset (Finset ι) := M.𝒮.filter fun s => M.Observed x s

/-- `π = softmax(η)` -/
noncomputable def softmax (s : Finset ι) : ℝ := Real.exp (M.η s) / ∑ t ∈ M.𝒮, Real.exp (M.η t)

/-- `w_s(x)`, eq. (5) -/
noncomputable def mixWeight (s : Finset ι) : ℝ :=
  (if s ∈ M.support x then M.softmax s else 0) / ∑ t ∈ M.support x, M.softmax t

/-- `p(y | x)` for kernel cells -/
noncomputable def kPredictive : ℝ → ℝ :=
  mix (M.support x) (M.mixWeight x) M.rootPdf (M.kCellPdf x)

/-- `p(y | x)` for Student-t cells -/
noncomputable def tPredictive : ℝ → ℝ :=
  mix (M.support x) (M.mixWeight x) M.rootPdf (M.tCellPdf x)

/-! ### Weights on the training observations (Propositions 1 and 2) -/

/-- `q_u` places mass `1 / n_u` on the training rows of `u`. -/
noncomputable def q (s : Finset ι) (i : Fin n) : ℝ :=
  if i ∈ M.rows x s then 1 / (M.count x s : ℝ) else 0

/-- `q_0` places mass `1 / n` on every training row. -/
noncomputable def q0 (n : ℕ) (_ : Fin n) : ℝ := 1 / (n : ℝ)

/-- `β_u`, for parent weights `ω` -/
noncomputable def beta (ω : Finset ι → Finset ι → ℝ) : Finset ι → Fin n → ℝ :=
  pool M.R (M.lam x) ω 0 (M.q x)

/-- `r_u`, for parent weights `ω` -/
noncomputable def rootShare (ω : Finset ι → Finset ι → ℝ) : Finset ι → ℝ :=
  pool M.R (M.lam x) ω 1 fun _ => 0

/-- `a_u`, eq. (10), for parent weights `ω` -/
noncomputable def cellWeights (ω : Finset ι → Finset ι → ℝ) : Finset ι → Fin n → ℝ :=
  pool M.R (M.lam x) ω (q0 n) (M.q x)

/-- `β(x)` -/
noncomputable def betaX (ω : Finset ι → Finset ι → ℝ) : Fin n → ℝ :=
  mix (M.support x) (M.mixWeight x) 0 (M.beta x ω)

/-- `r(x)` -/
noncomputable def rootShareX (ω : Finset ι → Finset ι → ℝ) : ℝ :=
  mix (M.support x) (M.mixWeight x) 1 (M.rootShare x ω)

/-- `A(x)` -/
noncomputable def weightsX (ω : Finset ι → Finset ι → ℝ) : Fin n → ℝ :=
  mix (M.support x) (M.mixWeight x) (q0 n) (M.cellWeights x ω)

/-! ### Basic facts -/

theorem rows_empty : M.rows x ∅ = univ := by simp [rows]

theorem count_empty : M.count x ∅ = n := by simp [count, rows_empty]

/-- Every training row of a cell lies in each of its parents. -/
theorem rows_anti {s t : Finset ι} (h : t ⊆ s) : M.rows x s ⊆ M.rows x t := fun i hi => by
  simp only [rows, mem_filter, mem_univ, true_and] at hi ⊢
  exact fun j hj => hi j (h hj)

/-- All parents of an observed cell are observed. -/
theorem observed_parent {s t : Finset ι} (hs : s ≠ ∅) (ht : t ∈ M.R.par s)
    (h : M.Observed x s) : M.Observed x t :=
  le_trans h (card_le_card (M.rows_anti x (M.R.ssubset s hs t ht).1))

theorem kappa_pos (j : ℕ) : 0 < M.kappa j := mul_pos M.κ₁_pos (Real.exp_pos _)

theorem lam_nonneg (s : Finset ι) : 0 ≤ M.lam x s := by
  have := M.kappa_pos s.card
  unfold lam; positivity

theorem lam_le_one (s : Finset ι) : M.lam x s ≤ 1 := by
  have := M.kappa_pos s.card
  have h : (0 : ℝ) ≤ M.count x s := Nat.cast_nonneg _
  unfold lam
  rw [div_le_one (by linarith)]
  linarith

/-- An empty cell takes everything from its parents. -/
theorem lam_eq_one {s : Finset ι} (h : ¬ M.Observed x s) : M.lam x s = 1 := by
  have h0 : M.count x s = 0 := by unfold Observed at h; omega
  have := M.kappa_pos s.card
  unfold lam
  rw [h0, Nat.cast_zero, zero_add, div_self this.ne']

/-- Eq. (1) gives nonnegative parent weights that sum to one whenever the variances of the
parents are nonnegative. -/
theorem omega_valid {V : Finset ι → ℝ} {s : Finset ι} (hs : s ≠ ∅)
    (hV : ∀ t ∈ M.R.par s, 0 ≤ V t) :
    (∀ t ∈ M.R.par s, 0 ≤ M.omega x V s t) ∧ ∑ t ∈ M.R.par s, M.omega x V s t = 1 := by
  have hpos : ∀ t ∈ M.R.par s, 0 < ((M.count x t : ℝ) + 1) / (V t + M.ε) := fun t ht => by
    have := hV t ht; have := M.ε_pos; positivity
  have hsum := sum_pos hpos (M.R.nonempty s hs)
  refine ⟨fun t ht => div_nonneg (hpos t ht).le hsum.le, ?_⟩
  unfold omega
  rw [← sum_div, div_self hsum.ne']

theorem validWeights_of_var_nonneg {V : Finset ι → ℝ} (hV : ∀ t, 0 ≤ V t) :
    ValidWeights M.R (M.lam x) (M.omega x V) where
  l_nonneg s _ := M.lam_nonneg x s
  l_le_one s _ := M.lam_le_one x s
  w_nonneg _ hs := (M.omega_valid x hs fun t _ => hV t).1
  w_sum _ hs := (M.omega_valid x hs fun t _ => hV t).2

theorem omega_congr {V V' : Finset ι → ℝ} {s : Finset ι}
    (h : ∀ t ∈ M.R.par s, V t = V' t) {t : Finset ι} (ht : t ∈ M.R.par s) :
    M.omega x V s t = M.omega x V' s t := by
  unfold omega
  rw [h t ht, sum_congr rfl fun t' ht' => by rw [h t' ht']]

theorem sigmaSq_nonneg : 0 ≤ M.sigmaSq := by unfold sigmaSq; positivity

theorem n_pos_of_sigmaSq (hσ : 0 < M.sigmaSq) : 0 < n := by
  rcases Nat.eq_zero_or_pos n with h | h
  · subst h; simp [sigmaSq] at hσ
  · exact h

theorem sum_q_mul (s : Finset ι) : ∑ i, M.q x s i * M.y i = M.cellMean x s := by
  simp only [q, ite_mul, zero_mul, sum_ite_mem, univ_inter, cellMean]
  rw [← mul_sum]; ring

theorem q_nonneg (s : Finset ι) (i : Fin n) : 0 ≤ M.q x s i := by
  unfold q; split_ifs <;> positivity

theorem sum_q {s : Finset ι} (h : M.Observed x s) : ∑ i, M.q x s i = 1 := by
  have h0 : (M.count x s : ℝ) ≠ 0 := by
    unfold Observed at h; exact_mod_cast (by omega : M.count x s ≠ 0)
  simp only [q, sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul]
  change (M.count x s : ℝ) * _ = 1
  field_simp

/-! ### The mixture weights are a probability vector on the support -/

theorem mixWeight_nonneg (s : Finset ι) : 0 ≤ M.mixWeight x s := by
  unfold mixWeight softmax
  refine div_nonneg ?_ (sum_nonneg fun t _ => ?_)
  · split_ifs <;> positivity
  · positivity

theorem sum_mixWeight (h : M.support x ≠ ∅) : ∑ s ∈ M.support x, M.mixWeight x s = 1 := by
  obtain ⟨s₀, hs₀⟩ := ne_empty_iff_nonempty.1 h
  have hZ : 0 < ∑ t ∈ M.𝒮, Real.exp (M.η t) :=
    sum_pos (fun t _ => Real.exp_pos _) ⟨s₀, (mem_filter.1 hs₀).1⟩
  have hpos : 0 < ∑ t ∈ M.support x, M.softmax t :=
    sum_pos (fun t _ => div_pos (Real.exp_pos _) hZ) ⟨s₀, hs₀⟩
  unfold mixWeight
  rw [← sum_div, sum_ite_mem, inter_self, div_self hpos.ne']

/-! ### The variances that enter the parent weights are nonnegative -/

theorem kStep_congr {s : Finset ι} {f g : Finset ι → ℝ × ℝ}
    (h : ∀ t ∈ M.R.par s, f t = g t) : M.kStep x s f = M.kStep x s g := by
  have hω : ∀ t ∈ M.R.par s, M.omega x (fun t => (f t).2 - (f t).1 ^ 2) s t
      = M.omega x (fun t => (g t).2 - (g t).1 ^ 2) s t := fun t ht =>
    M.omega_congr x (fun t' ht' => by rw [h t' ht']) ht
  have h1 : ∑ t ∈ M.R.par s, M.omega x (fun t => (f t).2 - (f t).1 ^ 2) s t * (f t).1
      = ∑ t ∈ M.R.par s, M.omega x (fun t => (g t).2 - (g t).1 ^ 2) s t * (g t).1 :=
    sum_congr rfl fun t ht => by rw [hω t ht, h t ht]
  have h2 : ∑ t ∈ M.R.par s, M.omega x (fun t => (f t).2 - (f t).1 ^ 2) s t * (f t).2
      = ∑ t ∈ M.R.par s, M.omega x (fun t => (g t).2 - (g t).1 ^ 2) s t * (g t).2 :=
    sum_congr rfl fun t ht => by rw [hω t ht, h t ht]
  simp only [kStep, h1, h2]

theorem kMoments_of_ne {s : Finset ι} (hs : s ≠ ∅) :
    M.kMoments x s = M.kStep x s (M.kMoments x) :=
  cellRec_eq _ _ hs fun _ _ h => M.kStep_congr x fun t ht => h t (M.R.ssubset s hs t ht)

theorem tStep_congr {s : Finset ι} {f g : Finset ι → TCell}
    (h : ∀ t ∈ M.R.par s, f t = g t) : M.tStep x s f = M.tStep x s g := by
  have hω : ∀ t ∈ M.R.par s, M.omega x (fun t => (f t).var) s t
      = M.omega x (fun t => (g t).var) s t := fun t ht =>
    M.omega_congr x (fun t' ht' => by rw [h t' ht']) ht
  have hm : ∑ t ∈ M.R.par s, M.omega x (fun t => (f t).var) s t * (f t).loc
      = ∑ t ∈ M.R.par s, M.omega x (fun t => (g t).var) s t * (g t).loc :=
    sum_congr rfl fun t ht => by rw [hω t ht, h t ht]
  have hV : ∀ c : ℝ, ∑ t ∈ M.R.par s, M.omega x (fun t => (f t).var) s t
        * ((f t).var + ((f t).loc - c) ^ 2)
      = ∑ t ∈ M.R.par s, M.omega x (fun t => (g t).var) s t
        * ((g t).var + ((g t).loc - c) ^ 2) := fun c =>
    sum_congr rfl fun t ht => by rw [hω t ht, h t ht]
  simp only [tStep, hm, hV]

theorem tCell_of_ne {s : Finset ι} (hs : s ≠ ∅) :
    M.tCell x s = M.tStep x s (M.tCell x) :=
  cellRec_eq _ _ hs fun _ _ h => M.tStep_congr x fun t ht => h t (M.R.ssubset s hs t ht)

/-- Jensen's inequality for the responses of a cell -/
theorem cellMean_sq_le (s : Finset ι) :
    M.cellMean x s ^ 2 ≤ (∑ i ∈ M.rows x s, M.y i ^ 2) / M.count x s := by
  unfold cellMean
  rw [div_pow]
  rcases Nat.eq_zero_or_pos (M.count x s) with h | h
  · simp [h]
  · have hc : (0 : ℝ) < M.count x s := by exact_mod_cast h
    rw [div_le_div_iff₀ (by positivity) hc]
    have := sq_sum_le_card_mul_sum_sq (s := M.rows x s) (f := M.y)
    change _ ≤ (M.count x s : ℝ) * _ at this
    nlinarith

theorem convex_moments : Convex ℝ {z : ℝ × ℝ | z.1 ^ 2 ≤ z.2} := by
  rintro ⟨a, b⟩ h ⟨c, d⟩ h' u v hu hv huv
  change a ^ 2 ≤ b at h
  change c ^ 2 ≤ d at h'
  change (u * a + v * c) ^ 2 ≤ u * b + v * d
  have hv' : v = 1 - u := by linarith
  subst hv'
  nlinarith [mul_nonneg (mul_nonneg hu hv) (sq_nonneg (a - c)),
    mul_le_mul_of_nonneg_left h hu, mul_le_mul_of_nonneg_left h' hv]

theorem kVar_nonneg (s : Finset ι) : 0 ≤ M.kVar x s := by
  induction s using Finset.strongInduction with
  | H s ih =>
    by_cases hs : s = ∅
    · subst hs
      have h1 := M.sigmaSq_nonneg
      have h2 := M.κ₁_pos
      have : 0 ≤ (1 + 1 / M.κ₁) * M.sigmaSq := by positivity
      simp only [kVar, kMoments, cellRec_empty]
      linarith
    · have hω := M.omega_valid x (V := M.kVar x) hs fun t ht => ih t (M.R.ssubset s hs t ht)
      have hp : ∑ t ∈ M.R.par s, M.kOmega x s t • M.kMoments x t
          ∈ {z : ℝ × ℝ | z.1 ^ 2 ≤ z.2} :=
        convex_moments.sum_mem hω.1 hω.2 fun t ht => by
          have := ih t (M.R.ssubset s hs t ht)
          change (M.kMoments x t).1 ^ 2 ≤ (M.kMoments x t).2
          unfold kVar at this; linarith
      have ho : (M.cellMean x s, (∑ i ∈ M.rows x s, M.y i ^ 2) / M.count x s + M.h ^ 2)
          ∈ {z : ℝ × ℝ | z.1 ^ 2 ≤ z.2} := by
        have := M.cellMean_sq_le x s
        change M.cellMean x s ^ 2 ≤ _ + _
        nlinarith [sq_nonneg M.h]
      have key := convex_moments ho hp (sub_nonneg.2 (M.lam_le_one x s)) (M.lam_nonneg x s)
        (by ring)
      have e : (1 - M.lam x s) • (M.cellMean x s,
            (∑ i ∈ M.rows x s, M.y i ^ 2) / M.count x s + M.h ^ 2)
          + M.lam x s • ∑ t ∈ M.R.par s, M.kOmega x s t • M.kMoments x t = M.kMoments x s := by
        rw [M.kMoments_of_ne x hs]
        have hV : (fun t => (M.kMoments x t).2 - (M.kMoments x t).1 ^ 2) = M.kVar x := rfl
        ext <;> simp [kStep, kOmega, hV, Prod.fst_sum, Prod.snd_sum]
      rw [e] at key
      exact sub_nonneg.2 key

/-- With responses that are not all equal, the variance and the squared scale of every
Student-t cell are positive. -/
theorem tCell_pos (hσ : 0 < M.sigmaSq) (s : Finset ι) :
    0 < (M.tCell x s).var ∧ 0 < (M.tCell x s).scaleSq := by
  have ha := M.one_lt_a₀
  have hκ := M.κ₁_pos
  induction s using Finset.strongInduction with
  | H s ih =>
    by_cases hs : s = ∅
    · subst hs
      simp only [tCell, cellRec_empty]
      have h1 : 0 < M.a₀ - 1 := by linarith
      have h2 : 0 < M.a₀ := by linarith
      exact ⟨hσ, by positivity⟩
    · have hpar := fun t ht => ih t (M.R.ssubset s hs t ht)
      have hω := M.omega_valid x (V := fun t => (M.tCell x t).var) hs
        fun t ht => (hpar t ht).1.le
      rw [M.tCell_of_ne x hs]
      change 0 < TCell.var (M.tStep x s (M.tCell x)) ∧ 0 < TCell.scaleSq (M.tStep x s (M.tCell x))
      simp only [tStep]
      change (∀ t ∈ M.R.par s, 0 ≤ M.tOmega x s t) ∧ ∑ t ∈ M.R.par s, M.tOmega x s t = 1 at hω
      change 0 < ((M.a₀ - 1) * ∑ t ∈ M.R.par s, M.tOmega x s t * ((M.tCell x t).var
          + ((M.tCell x t).loc - ∑ t ∈ M.R.par s, M.tOmega x s t * (M.tCell x t).loc) ^ 2) + _
          + _ * (_ - ∑ t ∈ M.R.par s, M.tOmega x s t * (M.tCell x t).loc) ^ 2) * _ / _
        ∧ 0 < ((M.a₀ - 1) * ∑ t ∈ M.R.par s, M.tOmega x s t * ((M.tCell x t).var
          + ((M.tCell x t).loc - ∑ t ∈ M.R.par s, M.tOmega x s t * (M.tCell x t).loc) ^ 2) + _
          + _ * (_ - ∑ t ∈ M.R.par s, M.tOmega x s t * (M.tCell x t).loc) ^ 2) * _ / _
      set mbar := ∑ t ∈ M.R.par s, M.tOmega x s t * (M.tCell x t).loc
      have hVbar : 0 < ∑ t ∈ M.R.par s,
          M.tOmega x s t * ((M.tCell x t).var + ((M.tCell x t).loc - mbar) ^ 2) := by
        have hnn : ∀ t ∈ M.R.par s, 0 ≤
            M.tOmega x s t * ((M.tCell x t).var + ((M.tCell x t).loc - mbar) ^ 2) :=
          fun t ht => mul_nonneg (hω.1 t ht) (by have := (hpar t ht).1; positivity)
        refine lt_of_le_of_ne (sum_nonneg hnn) fun h0 => ?_
        have hz := (sum_eq_zero_iff_of_nonneg hnn).1 h0.symm
        have : ∀ t ∈ M.R.par s, M.tOmega x s t = 0 := fun t ht => by
          have hv : (0 : ℝ) < (M.tCell x t).var + ((M.tCell x t).loc - mbar) ^ 2 := by
            have := (hpar t ht).1; positivity
          exact (mul_eq_zero.1 (hz t ht)).resolve_right hv.ne'
        have h1 := hω.2
        rw [sum_eq_zero this] at h1
        exact zero_ne_one h1
      have hk := M.kappa_pos s.card
      have hN : (0 : ℝ) ≤ M.count x s := Nat.cast_nonneg _
      have hSS : 0 ≤ M.cellSS x s := by unfold cellSS; positivity
      have h1 : 0 < M.a₀ - 1 := by linarith
      have h2 : 0 < M.a₀ + (M.count x s : ℝ) / 2 - 1 := by linarith
      have h3 : 0 < M.a₀ + (M.count x s : ℝ) / 2 := by linarith
      constructor <;> positivity

/-- The parent weights and borrowing fractions of the kernel cells are valid. -/
theorem kValid : ValidWeights M.R (M.lam x) (M.kOmega x) :=
  M.validWeights_of_var_nonneg x (M.kVar_nonneg x)

/-- The parent weights and borrowing fractions of the Student-t cells are valid. -/
theorem tValid (hσ : 0 < M.sigmaSq) : ValidWeights M.R (M.lam x) (M.tOmega x) :=
  M.validWeights_of_var_nonneg x fun t => (M.tCell_pos x hσ t).1.le

end Model
end HSMM
