import Mathlib

/-!
# Recursive pooling over feature subsets

The part of the argument that does not depend on the data: a quantity attached to every
subset of the features is computed from the smaller subsets that are its parents
(Section 3.2 of the paper), and the resulting recursion is linear and preserves convex sets.
-/

open Finset

namespace HSMM

variable {ι : Type*} [DecidableEq ι]

/-- A rule that assigns parents to every nonempty subset of the features. A parent is a
strictly smaller subset that is either the root `∅` or a member of the dictionary `𝒮`. -/
structure ParentRule (𝒮 : Finset (Finset ι)) where
  par : Finset ι → Finset (Finset ι)
  nonempty : ∀ s, s ≠ ∅ → (par s).Nonempty
  ssubset : ∀ s, s ≠ ∅ → ∀ t ∈ par s, t ⊂ s
  mem : ∀ s, ∀ t ∈ par s, t = ∅ ∨ t ∈ 𝒮

/-- The parents of the paper: drop one feature, keep the result if it is in the dictionary,
and use the root if nothing is left (in particular for subsets of one feature). -/
def dropOne (𝒮 : Finset (Finset ι)) : ParentRule 𝒮 where
  par s :=
    if (𝒮.filter fun t => t ⊂ s ∧ t.card + 1 = s.card).Nonempty
    then 𝒮.filter fun t => t ⊂ s ∧ t.card + 1 = s.card else {∅}
  nonempty s _ := by
    split_ifs with h
    · exact h
    · exact singleton_nonempty _
  ssubset s hs t ht := by
    split_ifs at ht with h
    · exact (mem_filter.1 ht).2.1
    · rw [mem_singleton.1 ht]
      exact empty_ssubset.2 (ne_empty_iff_nonempty.1 hs)
  mem s t ht := by
    split_ifs at ht with h
    · exact Or.inr (mem_filter.1 ht).1
    · exact Or.inl (mem_singleton.1 ht)

/-- The globally centered variants: the root is the only parent of every cell. -/
def rootOnly (𝒮 : Finset (Finset ι)) : ParentRule 𝒮 where
  par _ := {∅}
  nonempty _ _ := singleton_nonempty _
  ssubset s hs t ht := by
    rw [mem_singleton.1 ht]
    exact empty_ssubset.2 (ne_empty_iff_nonempty.1 hs)
  mem _ t ht := Or.inl (mem_singleton.1 ht)

/-- Recursion over subsets: a value at the root, and a rule that computes the value at `s`
from the values at strictly smaller subsets. -/
noncomputable def cellRec {σ : Type*} (root : σ)
    (step : Finset ι → (Finset ι → σ) → σ) : Finset ι → σ :=
  Finset.strongInduction fun s ih =>
    if s = ∅ then root else step s fun t => if h : t ⊂ s then ih t h else root

theorem cellRec_empty {σ : Type*} (root : σ) (step : Finset ι → (Finset ι → σ) → σ) :
    cellRec root step ∅ = root := by
  rw [cellRec, Finset.strongInduction_eq]
  simp

theorem cellRec_of_ne {σ : Type*} (root : σ) (step : Finset ι → (Finset ι → σ) → σ)
    {s : Finset ι} (hs : s ≠ ∅) :
    cellRec root step s =
      step s fun t => if t ⊂ s then cellRec root step t else root := by
  conv_lhs => rw [cellRec, Finset.strongInduction_eq]
  simp only [hs, ite_false]
  rfl

/-- If the rule at `s` looks only at strictly smaller subsets, it can be read off directly. -/
theorem cellRec_eq {σ : Type*} (root : σ) (step : Finset ι → (Finset ι → σ) → σ)
    {s : Finset ι} (hs : s ≠ ∅)
    (hstep : ∀ f g : Finset ι → σ, (∀ t, t ⊂ s → f t = g t) → step s f = step s g) :
    cellRec root step s = step s (cellRec root step) := by
  rw [cellRec_of_ne root step hs]
  exact hstep _ _ fun t ht => by simp only [ht, ite_true]

section Pool

variable {𝒮 : Finset (Finset ι)} (R : ParentRule 𝒮)
variable {E F : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]

/-- The pooling recursion: `value s = (1 - l s) • own s + l s • ∑ t ∈ parents s, w s t • value t`,
started at `root`. The paper uses it with `l` the borrowing fractions and `w` the parent
weights, for densities, locations, second moments, and weights on training observations. -/
noncomputable def pool (l : Finset ι → ℝ) (w : Finset ι → Finset ι → ℝ)
    (root : E) (own : Finset ι → E) : Finset ι → E :=
  cellRec root fun s f => (1 - l s) • own s + l s • ∑ t ∈ R.par s, w s t • f t

variable (l : Finset ι → ℝ) (w : Finset ι → Finset ι → ℝ)

@[simp] theorem pool_empty (root : E) (own : Finset ι → E) :
    pool R l w root own ∅ = root := cellRec_empty _ _

theorem pool_of_ne (root : E) (own : Finset ι → E) {s : Finset ι} (hs : s ≠ ∅) :
    pool R l w root own s =
      (1 - l s) • own s + l s • ∑ t ∈ R.par s, w s t • pool R l w root own t := by
  rw [pool, cellRec_of_ne _ _ hs]
  congr 2
  refine sum_congr rfl fun t ht => ?_
  simp only [R.ssubset s hs t ht, ite_true]

/-- The recursion has only one solution. -/
theorem pool_unique (root : E) (own : Finset ι → E) (f : Finset ι → E) (h0 : f ∅ = root)
    (h : ∀ s, s ≠ ∅ → f s = (1 - l s) • own s + l s • ∑ t ∈ R.par s, w s t • f t) :
    f = pool R l w root own := by
  funext s
  induction s using Finset.strongInduction with
  | H s ih =>
    by_cases hs : s = ∅
    · subst hs; rw [h0, pool_empty]
    · rw [h s hs, pool_of_ne R l w root own hs]
      congr 2
      exact sum_congr rfl fun t ht => by rw [ih t (R.ssubset s hs t ht)]

/-- Linear maps pass through the recursion. -/
theorem map_pool (L : E →ₗ[ℝ] F) (root : E) (own : Finset ι → E) (s : Finset ι) :
    L (pool R l w root own s) = pool R l w (L root) (fun t => L (own t)) s := by
  have := pool_unique R l w (L root) (fun t => L (own t))
    (fun s => L (pool R l w root own s)) (by simp)
    (fun s hs => by rw [pool_of_ne R l w root own hs]; simp [map_sum])
  exact congrFun this s

/-- **Unrolling the recursion.** If the own value of every cell is a combination `q s` of
fixed vectors `e i`, the pooled value is `r s • root + ∑ i, β s i • e i`, where `β` and `r`
are the recursions of Proposition 1. -/
theorem pool_expand {n : ℕ} (q : Finset ι → Fin n → ℝ) (e : Fin n → E) (root : E)
    (s : Finset ι) :
    pool R l w root (fun s => ∑ i, q s i • e i) s =
      pool R l w (1 : ℝ) (fun _ => 0) s • root
        + ∑ i, pool R l w (0 : Fin n → ℝ) q s i • e i := by
  let L : (ℝ × (Fin n → ℝ)) →ₗ[ℝ] E :=
    (LinearMap.fst ℝ ℝ (Fin n → ℝ)).smulRight root
      + ∑ i, ((LinearMap.proj i).comp (LinearMap.snd ℝ ℝ (Fin n → ℝ))).smulRight (e i)
  have hL : ∀ z, L z = z.1 • root + ∑ i, z.2 i • e i := fun z => by simp [L]
  have h := map_pool R l w L (1, 0) (fun s => (0, q s)) s
  have h1 := map_pool R l w (LinearMap.fst ℝ ℝ (Fin n → ℝ)) (1, 0) (fun s => (0, q s)) s
  have h2 := map_pool R l w (LinearMap.snd ℝ ℝ (Fin n → ℝ)) (1, 0) (fun s => (0, q s)) s
  simp only [LinearMap.fst_apply, LinearMap.snd_apply] at h1 h2
  rw [hL, h1, h2] at h
  simpa [hL] using h.symm

/-- What the recursion needs from the borrowing fractions and the parent weights:
fractions in `[0, 1]`, and nonnegative parent weights that sum to one. -/
structure ValidWeights : Prop where
  l_nonneg : ∀ s, s ≠ ∅ → 0 ≤ l s
  l_le_one : ∀ s, s ≠ ∅ → l s ≤ 1
  w_nonneg : ∀ s, s ≠ ∅ → ∀ t ∈ R.par s, 0 ≤ w s t
  w_sum : ∀ s, s ≠ ∅ → ∑ t ∈ R.par s, w s t = 1

variable {R l w}

/-- Convex sets are preserved by the recursion. A cell with `l s = 1` takes everything from
its parents, so nothing is required of its own value. -/
theorem pool_mem (hw : ValidWeights R l w) {C : Set E} (hC : Convex ℝ C) {root : E}
    {own : Finset ι → E} (h0 : root ∈ C) (h : ∀ s, s ≠ ∅ → l s = 1 ∨ own s ∈ C)
    (s : Finset ι) : pool R l w root own s ∈ C := by
  induction s using Finset.strongInduction with
  | H s ih =>
    by_cases hs : s = ∅
    · subst hs; rwa [pool_empty]
    · rw [pool_of_ne R l w root own hs]
      have hp : ∑ t ∈ R.par s, w s t • pool R l w root own t ∈ C :=
        hC.sum_mem (hw.w_nonneg s hs) (hw.w_sum s hs)
          fun t ht => ih t (R.ssubset s hs t ht)
      rcases h s hs with h1 | h1
      · simpa [h1] using hp
      · exact hC h1 hp (sub_nonneg.2 (hw.l_le_one s hs)) (hw.l_nonneg s hs) (by ring)

end Pool

section Mix

variable {E F : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]

/-- The second step of the paper: average over the supported subsets `O` with mixture
weights `v`, or use the root value if no subset is supported. -/
noncomputable def mix (O : Finset (Finset ι)) (v : Finset ι → ℝ) (root : E)
    (f : Finset ι → E) : E :=
  if O = ∅ then root else ∑ s ∈ O, v s • f s

theorem map_mix (L : E →ₗ[ℝ] F) (O : Finset (Finset ι)) (v : Finset ι → ℝ) (root : E)
    (f : Finset ι → E) : L (mix O v root f) = mix O v (L root) fun s => L (f s) := by
  unfold mix
  split_ifs <;> simp [map_sum]

theorem mix_mem {O : Finset (Finset ι)} {v : Finset ι → ℝ} (hv : ∀ s ∈ O, 0 ≤ v s)
    (hv1 : O ≠ ∅ → ∑ s ∈ O, v s = 1) {C : Set E} (hC : Convex ℝ C) {root : E}
    {f : Finset ι → E} (h0 : root ∈ C) (h : ∀ s ∈ O, f s ∈ C) : mix O v root f ∈ C := by
  unfold mix
  split_ifs with hO
  · exact h0
  · exact hC.sum_mem hv (hv1 hO) h

end Mix

end HSMM
