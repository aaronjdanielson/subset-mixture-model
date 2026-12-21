import HSMM.Provenance

/-!
# Corollary 1: weights depend only on the shared features

The mixture weight of every observed cell at `x` is routed down the parent graph. The weight
that stops at a cell is divided equally among its training rows, so a training observation
collects weight from exactly the cells whose features it shares with `x`.
-/

open Finset MeasureTheory

set_option linter.unusedSectionVars false

namespace HSMM.Model

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {α : ι → Type*} [∀ j, DecidableEq (α j)]
variable {n : ℕ} (M : Model ι α n) (x : ∀ j, α j)

/-- `G_i(x)`, the features that training row `i` shares with `x` -/
def shared (i : Fin n) : Finset ι := univ.filter fun j => M.X i j = x j

/-- Observation `i` belongs to the cell of `s` at `x` if and only if `s ⊆ G_i(x)`. -/
theorem mem_rows_iff (s : Finset ι) (i : Fin n) : i ∈ M.rows x s ↔ s ⊆ M.shared x i := by
  simp [rows, shared, subset_iff]

/-- The weight that enters the graph at a cell: `w_s(x)` at every observed cell of the
dictionary, or one at the root if no cell at `x` is observed. -/
noncomputable def start (u : Finset ι) : ℝ :=
  if u ∈ M.support x then M.mixWeight x u
  else if u = ∅ ∧ M.support x = ∅ then 1 else 0

/-- `M_u(x)`, the weight that reaches the cell `u`: what enters there, plus
`λ_s ω_{su} M_s(x)` from every observed cell `s` of which `u` is a parent. (Parents are strict
subsets, so the condition `u ⊂ s` only records that the recursion ends.) -/
noncomputable def flow (ω : Finset ι → Finset ι → ℝ) (u : Finset ι) : ℝ :=
  M.start x u + ∑ s ∈ ((M.support x).filter fun s => u ∈ M.R.par s ∧ u ⊂ s).attach,
    M.lam x s.1 * ω s.1 u * flow ω s.1
termination_by M.𝒮.sup card - u.card
decreasing_by
  have h := mem_filter.1 s.2
  have h1 := card_lt_card h.2.2
  have h2 : s.1.card ≤ M.𝒮.sup card := le_sup (f := card) (mem_filter.1 h.1).1
  omega

/-- `d_u(x) = (1 - λ_u) M_u(x)`, the weight that stops at `u` -/
noncomputable def stop (ω : Finset ι → Finset ι → ℝ) (u : Finset ι) : ℝ :=
  (1 - M.lam x u) * M.flow x ω u

theorem empty_notMem_support : ∅ ∉ M.support x := fun h =>
  M.empty_notMem (mem_filter.1 h).1

theorem ne_empty_of_mem_support {s : Finset ι} (hs : s ∈ M.support x) : s ≠ ∅ := fun h =>
  M.empty_notMem_support x (h ▸ hs)

theorem par_subset {s : Finset ι} (hs : s ∈ M.support x) :
    ∀ t ∈ M.R.par s, t ∈ insert ∅ (M.support x) := fun t ht => by
  rcases M.R.mem s t ht with h | h
  · exact mem_insert.2 (Or.inl h)
  · exact mem_insert_of_mem (mem_filter.2 ⟨h,
      M.observed_parent x (M.ne_empty_of_mem_support x hs) ht (mem_filter.1 hs).2⟩)

variable {M x} {ω : Finset ι → Finset ι → ℝ}

theorem flow_eq (u : Finset ι) :
    M.flow x ω u = M.start x u
      + ∑ s ∈ (M.support x).filter (fun s => u ∈ M.R.par s), M.lam x s * ω s u * M.flow x ω s := by
  rw [flow, sum_attach _ fun s => M.lam x s * ω s u * M.flow x ω s]
  congr 2
  refine filter_congr fun s hs => ⟨fun h => h.1, fun h => ⟨h, ?_⟩⟩
  exact M.R.ssubset s (M.ne_empty_of_mem_support x hs) u h

theorem flow_nonneg (hw : ValidWeights M.R (M.lam x) ω) (u : Finset ι) : 0 ≤ M.flow x ω u := by
  rw [flow]
  refine add_nonneg ?_ (sum_nonneg fun s _ => ?_)
  · unfold start
    split_ifs
    · exact M.mixWeight_nonneg x u
    · exact zero_le_one
    · exact le_rfl
  · have hs := mem_filter.1 s.2
    exact mul_nonneg (mul_nonneg (M.lam_nonneg x _)
      (hw.w_nonneg _ (M.ne_empty_of_mem_support x hs.1) _ hs.2.1)) (flow_nonneg hw s.1)
termination_by M.𝒮.sup card - u.card
decreasing_by
  have h := mem_filter.1 s.2
  have h1 := card_lt_card h.2.2
  have h2 : s.1.card ≤ M.𝒮.sup card := le_sup (f := card) (mem_filter.1 h.1).1
  omega

theorem stop_nonneg (hw : ValidWeights M.R (M.lam x) ω) (u : Finset ι) : 0 ≤ M.stop x ω u :=
  mul_nonneg (sub_nonneg.2 (M.lam_le_one x u)) (flow_nonneg hw u)

/-- **Routing identity.** A mixture over subsets of values computed by the pooling recursion
equals the root value times the weight that reaches the root, plus the own value of every
observed cell times the weight that stops there. -/
theorem mix_pool_eq {E : Type*} [AddCommGroup E] [Module ℝ E] (root : E) (own : Finset ι → E) :
    mix (M.support x) (M.mixWeight x) root (pool M.R (M.lam x) ω root own)
      = M.flow x ω ∅ • root + ∑ s ∈ M.support x, M.stop x ω s • own s := by
  by_cases hO : M.support x = ∅
  · rw [flow_eq, start]
    simp [mix, hO]
  set F := pool M.R (M.lam x) ω root own with hF
  have hstep : ∀ s ∈ M.support x, M.flow x ω s • F s = M.stop x ω s • own s
      + ∑ t ∈ M.R.par s, (M.lam x s * ω s t * M.flow x ω s) • F t := fun s hs => by
    rw [hF, pool_of_ne M.R _ _ _ _ (M.ne_empty_of_mem_support x hs), smul_add, stop, smul_smul,
      smul_smul, smul_sum, mul_comm (M.flow x ω s)]
    congr 1
    refine sum_congr rfl fun t _ => ?_
    rw [smul_smul]; congr 1; ring
  have hswap : ∑ s ∈ M.support x, ∑ t ∈ M.R.par s, (M.lam x s * ω s t * M.flow x ω s) • F t
      = ∑ t ∈ insert ∅ (M.support x), (M.flow x ω t - M.start x t) • F t := by
    rw [sum_comm' (t' := insert ∅ (M.support x))
      (s' := fun t => (M.support x).filter fun s => t ∈ M.R.par s)
      (fun s t => ⟨fun h => ⟨mem_filter.2 h, M.par_subset x h.1 t h.2⟩,
        fun h => mem_filter.1 h.1⟩)]
    refine sum_congr rfl fun t _ => ?_
    rw [← sum_smul]
    congr 1
    rw [flow_eq (u := t)]; ring
  have h0 : M.start x ∅ = 0 := by simp [start, M.empty_notMem_support x, hO]
  have hF0 : F ∅ = root := pool_empty _ _ _ _ _
  have hstart : ∑ t ∈ M.support x, (M.flow x ω t - M.start x t) • F t
      = ∑ t ∈ M.support x, M.flow x ω t • F t - ∑ t ∈ M.support x, M.mixWeight x t • F t := by
    rw [← sum_sub_distrib]
    refine sum_congr rfl fun t ht => ?_
    rw [sub_smul, start]; simp only [ht, ite_true]
  have key := sum_congr rfl hstep
  rw [sum_add_distrib, hswap, sum_insert (M.empty_notMem_support x), h0, sub_zero, hF0,
    hstart] at key
  simp only [mix, hO, ite_false]
  have k2 : ∑ t ∈ M.support x, M.mixWeight x t • F t
      = (∑ s ∈ M.support x, M.stop x ω s • own s + (M.flow x ω ∅ • root
          + (∑ t ∈ M.support x, M.flow x ω t • F t - ∑ t ∈ M.support x, M.mixWeight x t • F t)))
        - ∑ t ∈ M.support x, M.flow x ω t • F t + ∑ t ∈ M.support x, M.mixWeight x t • F t := by
    rw [← key]; abel
  rw [k2]; abel

/-- `r(x) = M_0(x)`: the root share is the weight that reaches the root. -/
theorem rootShareX_eq_flow : M.rootShareX x ω = M.flow x ω ∅ := by
  have h := mix_pool_eq (M := M) (x := x) (ω := ω) (1 : ℝ) fun _ => 0
  simpa [rootShareX, rootShare] using h

/-- The formula for `β_i(x)` -/
theorem betaX_eq (i : Fin n) :
    M.betaX x ω i = ∑ s ∈ (M.support x).filter (fun s => s ⊆ M.shared x i),
      M.stop x ω s / M.count x s := by
  have h := congrFun (mix_pool_eq (M := M) (x := x) (ω := ω) (0 : Fin n → ℝ) (M.q x)) i
  rw [betaX, beta, h, sum_filter]
  simp only [smul_zero, zero_add, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  refine sum_congr rfl fun s _ => ?_
  simp only [q, M.mem_rows_iff x]
  split_ifs <;> ring

/-- (ii) for the observation weights of either cell family -/
theorem betaX_mono (hw : ValidWeights M.R (M.lam x) ω) {i j : Fin n}
    (h : M.shared x i ⊆ M.shared x j) : M.betaX x ω i ≤ M.betaX x ω j := by
  rw [betaX_eq, betaX_eq]
  refine sum_le_sum_of_subset_of_nonneg (fun s hs => ?_) fun s _ _ =>
    div_nonneg (stop_nonneg hw s) (Nat.cast_nonneg _)
  exact mem_filter.2 ⟨(mem_filter.1 hs).1, (mem_filter.1 hs).2.trans h⟩

/-- (i) for the observation weights of either cell family -/
theorem betaX_congr {i j : Fin n} (h : M.shared x i = M.shared x j) :
    M.betaX x ω i = M.betaX x ω j := by rw [betaX_eq, betaX_eq, h]

/-! ### The gain from one further agreement -/

variable (M x) in
/-- The weight `β_i(x)` of a training row whose shared-feature set is `G` -/
noncomputable def rowWeight (ω : Finset ι → Finset ι → ℝ) (G : Finset ι) : ℝ :=
  ∑ s ∈ (M.support x).filter (fun s => s ⊆ G), M.stop x ω s / M.count x s

theorem betaX_eq_rowWeight (i : Fin n) : M.betaX x ω i = M.rowWeight x ω (M.shared x i) :=
  betaX_eq i

/-- Agreement on one further feature `j` adds the terms of the observed subsets that contain `j`
and whose other features are all shared. -/
theorem rowWeight_increment {G : Finset ι} {j : ι} (hj : j ∉ G) :
    M.rowWeight x ω (insert j G) - M.rowWeight x ω G
      = ∑ s ∈ (M.support x).filter (fun s => j ∈ s ∧ s.erase j ⊆ G),
          M.stop x ω s / M.count x s := by
  have hu : (M.support x).filter (fun s => s ⊆ insert j G)
      = (M.support x).filter (fun s => s ⊆ G)
        ∪ (M.support x).filter (fun s => j ∈ s ∧ s.erase j ⊆ G) := by
    rw [← filter_or]
    refine filter_congr fun s _ => ?_
    rw [subset_insert_iff]
    by_cases hs : j ∈ s
    · simp only [hs, true_and]
      exact ⟨Or.inr, fun h => h.elim (fun h => (erase_subset j s).trans h) id⟩
    · simp [hs, erase_eq_of_notMem hs]
  have hd : Disjoint ((M.support x).filter (fun s => s ⊆ G))
      ((M.support x).filter (fun s => j ∈ s ∧ s.erase j ⊆ G)) :=
    disjoint_filter.2 fun s _ h h' => hj (h h'.1)
  rw [rowWeight, rowWeight, hu, sum_union hd, add_sub_cancel_left]

/-- The gain from one further agreement cannot decrease as the shared-feature set grows. -/
theorem rowWeight_increment_mono (hw : ValidWeights M.R (M.lam x) ω) {G H : Finset ι} {j : ι}
    (h : G ⊆ H) (hj : j ∉ H) :
    M.rowWeight x ω (insert j G) - M.rowWeight x ω G
      ≤ M.rowWeight x ω (insert j H) - M.rowWeight x ω H := by
  rw [rowWeight_increment hj, rowWeight_increment fun hG => hj (h hG)]
  refine sum_le_sum_of_subset_of_nonneg (fun s hs => ?_) fun s _ _ =>
    div_nonneg (stop_nonneg hw s) (Nat.cast_nonneg _)
  obtain ⟨h1, h2, h3⟩ := mem_filter.1 hs
  exact mem_filter.2 ⟨h1, h2, h3.trans h⟩

/-! ### Grouping by the shared-feature set -/

variable (M x)

/-- The training rows whose shared-feature set is `G` -/
def group (G : Finset ι) : Finset (Fin n) := univ.filter fun i => M.shared x i = G

/-- The shared-feature sets that occur -/
def groups : Finset (Finset ι) := univ.image (M.shared x)

/-- `f̂_G`, the kernel density estimate of the responses in group `G` -/
noncomputable def groupKde (G : Finset ι) (y : ℝ) : ℝ :=
  (1 / ((M.group x G).card : ℝ)) * ∑ i ∈ M.group x G, phi M.h (y - M.y i)

/-- `π_G(x)`, the total weight of group `G` -/
noncomputable def groupWeight (G : Finset ι) : ℝ :=
  ∑ i ∈ M.group x G, M.betaX x (M.kOmega x) i

variable {M x}

theorem groupWeight_mul_kde {G : Finset ι} (hG : G ∈ M.groups x) (y : ℝ) :
    M.groupWeight x G * M.groupKde x G y
      = ∑ i ∈ M.group x G, M.betaX x (M.kOmega x) i * phi M.h (y - M.y i) := by
  obtain ⟨i₀, _, hi₀⟩ := mem_image.1 hG
  have hmem : i₀ ∈ M.group x G := mem_filter.2 ⟨mem_univ _, hi₀⟩
  have hc : ((M.group x G).card : ℝ) ≠ 0 := by exact_mod_cast (card_pos.2 ⟨i₀, hmem⟩).ne'
  have hb : ∀ i ∈ M.group x G, M.betaX x (M.kOmega x) i = M.betaX x (M.kOmega x) i₀ :=
    fun i hi => betaX_congr ((mem_filter.1 hi).2.trans hi₀.symm)
  have e : ∑ i ∈ M.group x G, M.betaX x (M.kOmega x) i * phi M.h (y - M.y i)
      = M.betaX x (M.kOmega x) i₀ * ∑ i ∈ M.group x G, phi M.h (y - M.y i) := by
    rw [mul_sum]; exact sum_congr rfl fun i hi => by rw [hb i hi]
  rw [e, groupWeight, groupKde, sum_congr rfl hb, sum_const, nsmul_eq_mul]
  field_simp

theorem sum_groups (f : Fin n → ℝ) :
    ∑ G ∈ M.groups x, ∑ i ∈ M.group x G, f i = ∑ i, f i :=
  sum_fiberwise_of_maps_to (fun i _ => mem_image_of_mem _ (mem_univ i)) f

variable (M x)

/-- **Corollary 1** for kernel cells: the formula for `β_i(x)`, the root share, parts (i) and
(ii), the decomposition (iii) of the predictive distribution, and the resulting decomposition
of the probability of any event `B`. -/
theorem corollary_1 (hσ : 0 < M.sigmaSq) :
    let β := M.betaX x (M.kOmega x)
    let r := M.rootShareX x (M.kOmega x)
    let d := M.stop x (M.kOmega x)
    (∀ i, β i = ∑ s ∈ (M.support x).filter (fun s => s ⊆ M.shared x i), d s / M.count x s) ∧
    r = M.flow x (M.kOmega x) ∅ ∧
    (∀ i j, M.shared x i = M.shared x j → β i = β j) ∧
    (∀ i j, M.shared x i ⊆ M.shared x j → β i ≤ β j) ∧
    (∀ y, M.kPredictive x y
      = r * M.rootPdf y + ∑ G ∈ M.groups x, M.groupWeight x G * M.groupKde x G y) ∧
    (∀ B : Set ℝ, ∫ y in B, M.kPredictive x y
      = r * (∫ y in B, M.rootPdf y)
        + ∑ G ∈ M.groups x, M.groupWeight x G * (∫ y in B, M.groupKde x G y)) := by
  have hdecomp : ∀ y, M.kPredictive x y = M.rootShareX x (M.kOmega x) * M.rootPdf y
      + ∑ G ∈ M.groups x, M.groupWeight x G * M.groupKde x G y := fun y => by
    rw [(M.proposition_1 x hσ).2.1 y, sum_congr rfl fun G hG => groupWeight_mul_kde hG y,
      sum_groups]
  refine ⟨betaX_eq, rootShareX_eq_flow, fun i j h => betaX_congr h,
    fun i j h => betaX_mono (M.kValid x) h, hdecomp, fun B => ?_⟩
  have hk : ∀ G, Integrable (M.groupKde x G) := fun G =>
    (integrable_finsetSum _ fun i _ => (isDensityWithMean_phi M.h_pos (M.y i)).integrable
      ).const_mul _
  simp only [hdecomp]
  rw [integral_add ((rootPdf_mean hσ).integrable.integrableOn.const_mul _)
      (integrable_finsetSum _ fun G _ => (hk G).integrableOn.const_mul _),
    integral_const_mul, integral_finsetSum _ fun G _ => (hk G).integrableOn.const_mul _]
  simp only [integral_const_mul]

/-- **Corollary 1**, last statement: for either cell family (any valid parent weights `ω`, in
particular `kOmega` and `tOmega`) the mean weights are the same expression plus `r(x) / n`,
and parts (i) and (ii) hold for them. -/
theorem corollary_1_mean_weights {ω : Finset ι → Finset ι → ℝ}
    (hw : ValidWeights M.R (M.lam x) ω) :
    (∀ i, M.weightsX x ω i
      = ∑ s ∈ (M.support x).filter (fun s => s ⊆ M.shared x i), M.stop x ω s / M.count x s
        + M.rootShareX x ω / n) ∧
    (∀ i j, M.shared x i = M.shared x j → M.weightsX x ω i = M.weightsX x ω j) ∧
    (∀ i j, M.shared x i ⊆ M.shared x j → M.weightsX x ω i ≤ M.weightsX x ω j) := by
  refine ⟨fun i => by rw [weightsX_eq, betaX_eq], fun i j h => ?_, fun i j h => ?_⟩
  · rw [weightsX_eq, weightsX_eq, betaX_congr h]
  · rw [weightsX_eq, weightsX_eq]
    have := betaX_mono hw h
    linarith

/-- The mean weights of Student-t cells -/
theorem corollary_1_student (hσ : 0 < M.sigmaSq) :
    let A := M.weightsX x (M.tOmega x)
    (∀ i, A i = ∑ s ∈ (M.support x).filter (fun s => s ⊆ M.shared x i),
        M.stop x (M.tOmega x) s / M.count x s + M.rootShareX x (M.tOmega x) / n) ∧
    (∀ i j, M.shared x i = M.shared x j → A i = A j) ∧
    (∀ i j, M.shared x i ⊆ M.shared x j → A i ≤ A j) :=
  M.corollary_1_mean_weights x (M.tValid x hσ)

/-- The mean weights of kernel cells -/
theorem corollary_1_kernel :
    let A := M.weightsX x (M.kOmega x)
    (∀ i, A i = ∑ s ∈ (M.support x).filter (fun s => s ⊆ M.shared x i),
        M.stop x (M.kOmega x) s / M.count x s + M.rootShareX x (M.kOmega x) / n) ∧
    (∀ i j, M.shared x i = M.shared x j → A i = A j) ∧
    (∀ i j, M.shared x i ⊆ M.shared x j → A i ≤ A j) :=
  M.corollary_1_mean_weights x (M.kValid x)

end HSMM.Model
