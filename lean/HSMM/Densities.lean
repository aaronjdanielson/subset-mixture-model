import Mathlib

/-!
# Densities with a given mean

The proofs of Propositions 1 and 2 use three facts about densities: the kernel `φ_h(· - c)`
has mean `c`, a Student-t density with more than one degree of freedom has its location as
its mean, and both properties survive mixing. They are proved here.
-/

open MeasureTheory

namespace HSMM

/-- `p` is a probability density on the real line with a finite mean, equal to `m`. -/
structure IsDensityWithMean (p : ℝ → ℝ) (m : ℝ) : Prop where
  nonneg : ∀ y, 0 ≤ p y
  integrable : Integrable p
  integral_eq_one : ∫ y, p y = 1
  integrable_mul : Integrable fun y => y * p y
  mean : ∫ y, y * p y = m

/-- Mixtures of densities are densities, and their means mix with the same weights. -/
theorem convex_isDensityWithMean :
    Convex ℝ {z : (ℝ → ℝ) × ℝ | IsDensityWithMean z.1 z.2} := by
  rintro ⟨p, m⟩ hp ⟨q, k⟩ hq a b ha hb hab
  change IsDensityWithMean p m at hp
  change IsDensityWithMean q k at hq
  have e : (fun y => y * (a • p + b • q) y) = fun y => a * (y * p y) + b * (y * q y) := by
    funext y; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  have e' : (a • p + b • q) = fun y => a * p y + b * q y := by
    funext y; simp
  refine ⟨fun y => ?_, ?_, ?_, ?_, ?_⟩
  · simp only [Prod.smul_mk, Prod.mk_add_mk, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    have := hp.nonneg y; have := hq.nonneg y; positivity
  · simp only [Prod.smul_mk, Prod.mk_add_mk, e']
    exact (hp.integrable.const_mul a).add (hq.integrable.const_mul b)
  · simp only [Prod.smul_mk, Prod.mk_add_mk, e']
    rw [integral_add (hp.integrable.const_mul a) (hq.integrable.const_mul b),
      integral_const_mul, integral_const_mul, hp.integral_eq_one, hq.integral_eq_one]
    simpa using hab
  · simp only [Prod.smul_mk, Prod.mk_add_mk, e]
    exact (hp.integrable_mul.const_mul a).add (hq.integrable_mul.const_mul b)
  · simp only [Prod.smul_mk, Prod.mk_add_mk, e]
    rw [integral_add (hp.integrable_mul.const_mul a) (hq.integrable_mul.const_mul b),
      integral_const_mul, integral_const_mul, hp.mean, hq.mean]
    simp

/-- An even density with a finite first moment, shifted to `m`, has mean `m`. -/
theorem IsDensityWithMean.of_even {K : ℝ → ℝ} (h0 : ∀ z, 0 ≤ K z) (hK : Integrable K)
    (h1 : ∫ z, K z = 1) (hm : Integrable fun z => z * K z) (heven : ∀ z, K (-z) = K z)
    (m : ℝ) : IsDensityWithMean (fun y => K (y - m)) m := by
  have hzero : ∫ z, z * K z = 0 := by
    have h := integral_neg_eq_self (fun z => z * K z) volume
    simp only [heven, neg_mul, integral_neg] at h
    linarith
  have e : (fun y => y * K (y - m)) = fun y => (y - m) * K (y - m) + m * K (y - m) := by
    funext y; ring
  have i1 : Integrable fun y => K (y - m) := hK.comp_sub_right m
  have i2 : Integrable fun y => (y - m) * K (y - m) := hm.comp_sub_right m
  refine ⟨fun y => h0 _, i1, ?_, ?_, ?_⟩
  · rw [integral_sub_right_eq_self K m, h1]
  · rw [e]; exact i2.add (i1.const_mul m)
  · rw [e, integral_add i2 (i1.const_mul m), integral_const_mul,
      integral_sub_right_eq_self (fun z => z * K z) m, integral_sub_right_eq_self K m,
      hzero, h1]
    ring

/-! ### The Gaussian kernel -/

/-- The Gaussian density with mean zero and standard deviation `h`. -/
noncomputable def phi (h z : ℝ) : ℝ := (h * √(2 * Real.pi))⁻¹ * Real.exp (-(1 / (2 * h ^ 2)) * z ^ 2)

theorem isDensityWithMean_phi {h : ℝ} (hh : 0 < h) (c : ℝ) :
    IsDensityWithMean (fun y => phi h (y - c)) c := by
  have hb : 0 < 1 / (2 * h ^ 2) := by positivity
  refine IsDensityWithMean.of_even (K := phi h) (fun z => ?_) ?_ ?_ ?_ (fun z => ?_) c
  · unfold phi; positivity
  · exact (integrable_exp_neg_mul_sq hb).const_mul _
  · unfold phi
    rw [integral_const_mul, integral_gaussian]
    have : Real.pi / (1 / (2 * h ^ 2)) = h ^ 2 * (2 * Real.pi) := by field_simp
    have e : √(h ^ 2 * (2 * Real.pi)) = h * √(2 * Real.pi) := by
      rw [Real.sqrt_mul (sq_nonneg h), Real.sqrt_sq hh.le]
    rw [this, e]
    exact inv_mul_cancel₀ (by positivity)
  · have := (integrable_mul_exp_neg_mul_sq hb).const_mul (h * √(2 * Real.pi))⁻¹
    refine this.congr (Filter.Eventually.of_forall fun z => ?_)
    simp only [phi]; ring
  · simp [phi]

/-! ### The Student-t density -/

/-- The Student-t density with `ν` degrees of freedom, location `m`, and squared scale `τ2`.
The normalizing constant is written as the integral it stands for. -/
noncomputable def tPdf (ν m τ2 y : ℝ) : ℝ :=
  (1 + (y - m) ^ 2 / (ν * τ2)) ^ (-(ν + 1) / 2)
    / ∫ z : ℝ, (1 + z ^ 2 / (ν * τ2)) ^ (-(ν + 1) / 2)

theorem isDensityWithMean_tPdf {ν τ2 : ℝ} (hν : 1 < ν) (hτ : 0 < τ2) (m : ℝ) :
    IsDensityWithMean (tPdf ν m τ2) m := by
  set c := √(ν * τ2) with hc
  have hντ : 0 < ν * τ2 := by positivity
  have hc0 : 0 < c := Real.sqrt_pos.2 hντ
  have hcsq : c ^ 2 = ν * τ2 := Real.sq_sqrt hντ.le
  let g : ℝ → ℝ := fun z => (1 + z ^ 2) ^ (-(ν + 1) / 2)
  let K0 : ℝ → ℝ := fun z => (1 + z ^ 2 / (ν * τ2)) ^ (-(ν + 1) / 2)
  have hK0g : ∀ z, K0 z = g (z / c) := fun z => by
    simp only [K0, g, div_pow, hcsq]
  have hgpos : ∀ z, 0 < g z := fun z => Real.rpow_pos_of_pos (by positivity) _
  have hg : Integrable g := by
    have := integrable_rpow_neg_one_add_norm_sq (E := ℝ) (μ := volume) (r := ν + 1)
      (by simp; linarith)
    simpa [g] using this
  have hgm : Integrable fun z => z * g z := by
    have hdom := integrable_rpow_neg_one_add_norm_sq (E := ℝ) (μ := volume) (r := ν)
      (by simpa using hν)
    have hmeas : AEStronglyMeasurable (fun z : ℝ => z * g z) volume := by
      refine Measurable.aestronglyMeasurable ?_
      simp only [g]; fun_prop
    refine hdom.mono' hmeas (Filter.Eventually.of_forall fun z => ?_)
    have h1 : (0 : ℝ) < 1 + z ^ 2 := by positivity
    have h2 : |z| ≤ (1 + z ^ 2) ^ ((1 : ℝ) / 2) := by
      rw [← Real.sqrt_eq_rpow]
      exact Real.abs_le_sqrt (by linarith)
    simp only [Real.norm_eq_abs, abs_mul, sq_abs, g]
    rw [abs_of_pos (Real.rpow_pos_of_pos h1 _)]
    calc |z| * (1 + z ^ 2) ^ (-(ν + 1) / 2)
        ≤ (1 + z ^ 2) ^ ((1 : ℝ) / 2) * (1 + z ^ 2) ^ (-(ν + 1) / 2) := by gcongr
      _ = (1 + z ^ 2) ^ (-ν / 2) := by
          rw [← Real.rpow_add h1]; congr 1; ring
  have hK0 : Integrable K0 := by
    have : K0 = fun z => g (z / c) := funext hK0g
    rw [this]; exact hg.comp_div hc0.ne'
  have hK0m : Integrable fun z => z * K0 z := by
    have : (fun z => z * K0 z) = fun z => c * ((fun u => u * g u) (z / c)) := by
      funext z; simp only [hK0g]; field_simp
    rw [this]; exact (hgm.comp_div hc0.ne').const_mul c
  have hK0pos : ∀ z, 0 < K0 z := fun z => by rw [hK0g]; exact hgpos _
  have hZ : 0 < ∫ z, K0 z := by
    rw [integral_pos_iff_support_of_nonneg (fun z => (hK0pos z).le) hK0]
    have : Function.support K0 = Set.univ :=
      Set.eq_univ_of_forall fun z => (hK0pos z).ne'
    simp [this]
  have key := IsDensityWithMean.of_even (K := fun z => K0 z / ∫ u, K0 u)
    (fun z => div_nonneg (hK0pos z).le hZ.le) (hK0.div_const _)
    (by rw [integral_div, div_self hZ.ne'])
    (by simpa [mul_div_assoc] using hK0m.div_const (∫ u, K0 u))
    (fun z => by simp [K0]) m
  exact key

end HSMM
