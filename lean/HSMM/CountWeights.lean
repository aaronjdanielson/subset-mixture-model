import Mathlib

/-!
# Subset weights and count weights (Proposition 4)

The algebra of Proposition 4 of the paper. Two features agree on every training observation:
`3m` observations at `(0,0)` with distribution function `P`, `m` at `(1,1)` with `Q`. At the
test inputs `(0,1)` and `(1,0)` the response has distribution function `θ P + (1 - θ) Q`.

* A forecast `q P + (1 - q) Q` has excess risk `(q - θ)² ‖P - Q‖²` (`excess_mix`); the subset
  mixture has `q = 1/2` at both inputs (`proposition_4_i`).
* The categorical product kernel with factors `l₁, l₂ > 0` on disagreement gives the group `P`
  the weights `q₁ = 3 l₂ / (3 l₂ + l₁)` at `(0,1)` and `q₂ = 3 l₁ / (3 l₁ + l₂)` at `(1,0)`,
  whose odds multiply to nine (`odds_product`). For `θ ≥ 3/8` the average excess is then at
  least `(3/4 - θ)² ‖P - Q‖²` (`proposition_4_ii`), with equality when `l₁ = l₂`
  (`proposition_4_ii_eq`).
* `(θ - 1/2)² < (θ - 3/4)²` if and only if `θ < 5/8` (`proposition_4_crossover`).

The limit argument of the proposition (consistency of the smoothed empirical distribution
functions and the vanishing root share) is not formalized here.
-/

open MeasureTheory

namespace HSMM.CountWeights

/-- The excess risk of a two-component forecast: for distribution functions `P`, `Q` and
weights `q`, `θ`, `‖(q P + (1-q) Q) - (θ P + (1-θ) Q)‖² = (q - θ)² ‖P - Q‖²`. -/
theorem excess_mix (P Q : ℝ → ℝ) (q θ : ℝ) :
    ∫ t, ((q * P t + (1 - q) * Q t) - (θ * P t + (1 - θ) * Q t)) ^ 2
      = (q - θ) ^ 2 * ∫ t, (P t - Q t) ^ 2 := by
  rw [← integral_const_mul]
  congr 1
  funext t
  ring

/-- Part (i): the subset mixture, which weights the two groups equally at both inputs, has
average excess `(θ - 1/2)² ‖P - Q‖²`. -/
theorem proposition_4_i (P Q : ℝ → ℝ) (θ : ℝ) :
    ((∫ t, (((1 / 2 : ℝ) * P t + (1 - 1 / 2) * Q t) - (θ * P t + (1 - θ) * Q t)) ^ 2)
      + (∫ t, (((1 / 2 : ℝ) * P t + (1 - 1 / 2) * Q t) - (θ * P t + (1 - θ) * Q t)) ^ 2)) / 2
      = (θ - 1 / 2) ^ 2 * ∫ t, (P t - Q t) ^ 2 := by
  have e := excess_mix P Q (1 / 2) θ
  rw [e]
  ring

/-- Weight of the group `P` in the kernel forecast at `(0,1)` -/
noncomputable def q₁ (l₁ l₂ : ℝ) : ℝ := 3 * l₂ / (3 * l₂ + l₁)

/-- Weight of the group `P` in the kernel forecast at `(1,0)` -/
noncomputable def q₂ (l₁ l₂ : ℝ) : ℝ := 3 * l₁ / (3 * l₁ + l₂)

lemma q₁_lt_one {l₁ l₂ : ℝ} (h₁ : 0 < l₁) (h₂ : 0 < l₂) : q₁ l₁ l₂ < 1 := by
  unfold q₁
  rw [div_lt_one (by positivity)]
  linarith

lemma q₂_lt_one {l₁ l₂ : ℝ} (h₁ : 0 < l₁) (h₂ : 0 < l₂) : q₂ l₁ l₂ < 1 := by
  unfold q₂
  rw [div_lt_one (by positivity)]
  linarith

/-- The odds `3 l₂ / l₁` and `3 l₁ / l₂` multiply to nine. -/
theorem odds_product {l₁ l₂ : ℝ} (h₁ : 0 < l₁) (h₂ : 0 < l₂) :
    q₁ l₁ l₂ * q₂ l₁ l₂ = 9 * (1 - q₁ l₁ l₂) * (1 - q₂ l₁ l₂) := by
  unfold q₁ q₂
  have a : 3 * l₂ + l₁ ≠ 0 := by positivity
  have b : 3 * l₁ + l₂ ≠ 0 := by positivity
  field_simp
  ring

/-- The algebraic core of part (ii): weights below one whose odds multiply to nine have an
average squared distance from `θ ≥ 3/8` of at least `(3/4 - θ)²`. -/
theorem average_bound {a b θ : ℝ} (hθ : 3 / 8 ≤ θ) (ha : a < 1) (hb : b < 1)
    (hodds : a * b = 9 * (1 - a) * (1 - b)) :
    (3 / 4 - θ) ^ 2 ≤ ((a - θ) ^ 2 + (b - θ) ^ 2) / 2 := by
  -- with c = (a + b) / 2: ((a - θ)² + (b - θ)²) / 2 - (3/4 - θ)² = (3/4 - c)(2θ + 3/4 - 2c)
  have key : ((a - θ) ^ 2 + (b - θ) ^ 2) / 2 - (3 / 4 - θ) ^ 2
      = (3 / 4 - (a + b) / 2) * (2 * θ + 3 / 4 - (a + b)) := by
    linear_combination (1 / 8) * hodds
  -- (a - b)² / 4 = (3/4 - c)(3/2 - c), so c ≤ 3/4
  have hd : (a - b) ^ 2 / 4 = (3 / 4 - (a + b) / 2) * (3 / 2 - (a + b) / 2) := by
    linear_combination (1 / 8) * hodds
  have hc : (a + b) / 2 ≤ 3 / 4 := by
    by_contra h
    have h := not_le.mp h
    have : (3 / 4 - (a + b) / 2) * (3 / 2 - (a + b) / 2) < 0 :=
      mul_neg_of_neg_of_pos (by linarith) (by linarith)
    nlinarith [sq_nonneg (a - b)]
  have : 0 ≤ (3 / 4 - (a + b) / 2) * (2 * θ + 3 / 4 - (a + b)) :=
    mul_nonneg (by linarith) (by linarith)
  linarith

/-- Part (ii): for the product kernel with factors `l₁, l₂ > 0` and `θ ≥ 3/8`, the average
excess risk is at least `(3/4 - θ)² ‖P - Q‖²`. -/
theorem proposition_4_ii (P Q : ℝ → ℝ) {l₁ l₂ θ : ℝ} (h₁ : 0 < l₁) (h₂ : 0 < l₂)
    (hθ : 3 / 8 ≤ θ) :
    (3 / 4 - θ) ^ 2 * ∫ t, (P t - Q t) ^ 2 ≤
      ((∫ t, ((q₁ l₁ l₂ * P t + (1 - q₁ l₁ l₂) * Q t) - (θ * P t + (1 - θ) * Q t)) ^ 2)
        + (∫ t, ((q₂ l₁ l₂ * P t + (1 - q₂ l₁ l₂) * Q t) - (θ * P t + (1 - θ) * Q t)) ^ 2))
        / 2 := by
  have e₁ := excess_mix P Q (q₁ l₁ l₂) θ
  have e₂ := excess_mix P Q (q₂ l₁ l₂) θ
  have hD : 0 ≤ ∫ t, (P t - Q t) ^ 2 := integral_nonneg (fun t => sq_nonneg _)
  have hb := average_bound hθ (q₁_lt_one h₁ h₂) (q₂_lt_one h₁ h₂) (odds_product h₁ h₂)
  rw [e₁, e₂]
  nlinarith [mul_le_mul_of_nonneg_right hb hD]

/-- Equality in part (ii) for equal factors: both weights are `3/4`. -/
theorem proposition_4_ii_eq (P Q : ℝ → ℝ) {l θ : ℝ} (h : 0 < l) :
    ((∫ t, ((q₁ l l * P t + (1 - q₁ l l) * Q t) - (θ * P t + (1 - θ) * Q t)) ^ 2)
      + (∫ t, ((q₂ l l * P t + (1 - q₂ l l) * Q t) - (θ * P t + (1 - θ) * Q t)) ^ 2)) / 2
      = (3 / 4 - θ) ^ 2 * ∫ t, (P t - Q t) ^ 2 := by
  have e₁ : q₁ l l = 3 / 4 := by unfold q₁; field_simp; ring
  have e₂ : q₂ l l = 3 / 4 := by unfold q₂; field_simp; ring
  rw [excess_mix P Q (q₁ l l) θ, excess_mix P Q (q₂ l l) θ, e₁, e₂]
  ring

/-- The crossover: the subset mixture's limit `(θ - 1/2)²` is below the best kernel's
`(θ - 3/4)²` exactly when `θ < 5/8`. -/
theorem proposition_4_crossover (θ : ℝ) : (θ - 1 / 2) ^ 2 < (θ - 3 / 4) ^ 2 ↔ θ < 5 / 8 := by
  constructor
  · intro h; nlinarith
  · intro h; nlinarith

end HSMM.CountWeights
