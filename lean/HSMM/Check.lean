import HSMM.SharedFeatures
import HSMM.RiskProposition
import HSMM.Attenuation
import HSMM.CRPSAttenuation
import HSMM.CountWeights

/-!
# Audit

`#print axioms` lists everything a theorem rests on. The three axioms below are the standard
ones of Lean and Mathlib; `sorryAx` would reveal an unfinished proof. The examples show that the
hypotheses of the results can be satisfied, so that none of them holds vacuously.
-/

open Finset MeasureTheory ProbabilityTheory

namespace HSMM

/-- info: 'HSMM.Model.proposition_1' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Model.proposition_1
/-- info: 'HSMM.Model.corollary_1' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Model.corollary_1
/-- info: 'HSMM.Model.corollary_1_student' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Model.corollary_1_student
/-- info: 'HSMM.Model.corollary_1_kernel' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Model.corollary_1_kernel
/-- info: 'HSMM.Model.proposition_2_student' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Model.proposition_2_student
/-- info: 'HSMM.Model.proposition_2_kernel' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Model.proposition_2_kernel
/-- info: 'HSMM.Risk.risk_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Risk.risk_eq
/-- info: 'HSMM.Risk.proposition_3_i' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Risk.proposition_3_i
/-- info: 'HSMM.Risk.proposition_3_ii' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Risk.proposition_3_ii
/-- info: 'HSMM.Risk.proposition_3_iii' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Risk.proposition_3_iii
/-- info: 'HSMM.Risk.proposition_3_iv' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Risk.proposition_3_iv
/-- info: 'HSMM.Model.rowWeight_increment_mono' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Model.rowWeight_increment_mono
/-- info: 'HSMM.Attenuation.attenuation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Attenuation.attenuation
/-- info: 'HSMM.Attenuation.exact_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Attenuation.exact_iff
/-- info: 'HSMM.Attenuation.additive_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Attenuation.additive_bound
/-- info: 'HSMM.CRPSAttenuation.threshold_identity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CRPSAttenuation.threshold_identity
/-- info: 'HSMM.CountWeights.proposition_4_i' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CountWeights.proposition_4_i
/-- info: 'HSMM.CountWeights.proposition_4_ii' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CountWeights.proposition_4_ii
/-- info: 'HSMM.CountWeights.proposition_4_ii_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CountWeights.proposition_4_ii_eq
/-- info: 'HSMM.CountWeights.proposition_4_crossover' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms CountWeights.proposition_4_crossover

/-- The hyperparameters of the paper, with two binary features, all their nonempty subsets, and
two training rows with responses 0 and 1: the hypothesis `0 < σ̂²` of Propositions 1 and 2 and
of Corollary 1 holds. -/
noncomputable def exampleModel : Model (Fin 2) (fun _ => Bool) 2 where
  X i j := decide (i = j)
  y i := if i = 0 then 0 else 1
  𝒮 := univ.erase ∅
  empty_notMem := by simp
  R := dropOne _
  κ₁ := 1
  κ₁_pos := one_pos
  γ := 1
  ε := 10 ^ (-9 : ℤ)
  ε_pos := by positivity
  a₀ := 2
  one_lt_a₀ := by norm_num
  h := 1
  h_pos := one_pos
  η _ := 0

example : 0 < exampleModel.sigmaSq := by
  norm_num [Model.sigmaSq, Model.grandMean, exampleModel, Fin.sum_univ_two]

/-- The setting of Proposition 3(i) and (ii) exists for all laws `μ` and `ν` and every set `S`:
independent responses with law `μ` on `S` and `ν` off `S`. -/
example (n : ℕ) (S : Finset (Fin n)) (μ ν : Measure ℝ) [IsProbabilityMeasure μ]
    [IsProbabilityMeasure ν] :
    ∃ (P : Measure (Fin n → ℝ)) (Y : Fin n → (Fin n → ℝ) → ℝ), IsProbabilityMeasure P ∧
      (∀ i, Measurable (Y i)) ∧ iIndepFun Y P ∧ (∀ i ∈ S, P.map (Y i) = μ) ∧
      ∀ i ∉ S, P.map (Y i) = ν := by
  let law : Fin n → Measure ℝ := fun i => if i ∈ S then μ else ν
  have hl : ∀ i, IsProbabilityMeasure (law i) := fun i => by
    simp only [law]; split_ifs <;> infer_instance
  have hmap : ∀ i, (Measure.pi law).map (fun ω => ω i) = law i := fun i =>
    (measurePreserving_eval law i).map_eq
  refine ⟨Measure.pi law, fun i ω => ω i, inferInstance, fun i => measurable_pi_apply i,
    iIndepFun_pi (X := fun _ => id) fun i => aemeasurable_id, fun i hi => ?_, fun i hi => ?_⟩
  · rw [hmap]; simp [law, hi]
  · rw [hmap]; simp [law, hi]

/-- Laws with finite first moments, equal `∫ F (1 - F)`, and different distribution functions
exist: a law and a shifted copy of it. -/
example (μ : Measure ℝ) [IsProbabilityMeasure μ] (hμ : Integrable (fun y => y) μ) (c : ℝ) :
    Integrable (fun y => y) (μ.map fun y => y + c) ∧
      Risk.var (μ.map fun y => y + c) = Risk.var μ := by
  refine ⟨?_, Risk.var_shift μ c⟩
  exact (integrable_map_measure (f := fun y : ℝ => y + c) (g := fun y : ℝ => y)
    measurable_id.aestronglyMeasurable (measurable_id.add_const c).aemeasurable).2
    (hμ.add (integrable_const c))

/-- The hypotheses of Proposition 4(ii) can be satisfied, with unequal factors. -/
example : 0 < (1 : ℝ) ∧ 0 < (2 : ℝ) ∧ (3 / 8 : ℝ) ≤ 1 / 2 := by norm_num

end HSMM
