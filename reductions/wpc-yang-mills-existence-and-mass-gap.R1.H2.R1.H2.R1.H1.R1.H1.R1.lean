import OMAReductions.R_wpc_yang_mills_existence_and_mass_gap_R1_H2_R1_H2_R1_H1_R1

-- Reduction wpc-yang-mills-existence-and-mass-gap.R1.H2.R1.H2.R1.H1.R1.H1.R1 of step wpc-yang-mills-existence-and-mass-gap.R1.H2.R1.H2.R1.H1.R1.H1
-- Credit: @Alex-Bouchet

/-!
# One local transfer estimate suffices for one-field Laplace decay

For the one-field step of @ilakkmanoharan (PR #333550), using the
translation and projection lemmas of @William7743 in YMTime and the
Yang–Mills definitions of @justusklocke-cloud.

H1 asks for a strict contraction only at Euclidean time one, on finite
sums of one-field vectors localized in the unit ball. The right side
uses the full norm, so it need not subtract a vacuum contribution.
H2 is a one-field version of the local density argument of Reeh and
Schlieder (1961). It asks for density only within the one-field sector.
Cyclicity for arbitrary local products alone would not give H2.

The proof passes a bound on the mass of a low band to the closure via
a continuous quadratic form. A vector projected into that band would
violate the bound unless it vanished. Both hypotheses remain to be
proved. No gap on the orthogonal sector or existence claim is made.
-/

namespace OMA.R_wpc_yang_mills_existence_and_mass_gap_R1_H2_R1_H2_R1_H1_R1_H1_R1

open OMA.S_wpc_yang_mills_existence_and_mass_gap YangMills
open MeasureTheory Set Filter
open scoped Topology InnerProductSpace

noncomputable section

/-- A fixed-time estimate for packets made in a single bounded region. -/
def H1 : Prop :=
  ∀ (g : GaugeGroup) (C : WilsonFamily g) (order : ℕ → ℕ) (T : Hierarchy C),
    1 ≤ g.n → g.IsSimple → WilsonRegularity C → StrictMono order →
    T.Properties order → HasCurvatureFieldContent T → HasTranslationStressTensor T →
    ∃ a : ℝ, 0 < a ∧ ∀ u : T.H.carrier,
      u ∈ Submodule.span ℂ {v | ∃ (l : T.labels.carrier) (f : TestFunction),
        tsupport (f : Spacetime → ℂ) ⊆ Metric.ball 0 1 ∧
        v = (T.theory.fields.field l f T.theory.fields.vacuum).1} →
      (∫ p in {p : Spacetime | 0 < time p}, Real.exp (-time p)
          ∂(T.theory.energyMomentum.diagonal u)) ≤ Real.exp (-(2*a)) * ‖u‖^2

/-- Local approximation of one-field states, independent of the Wilson limit. -/
def H2 : Prop :=
  ∀ {H : YangMills.HilbertSpace} {L : FieldLabels} (W : WightmanTheory H L),
    W.Axioms → ∀ (l : L.carrier) (f : TestFunction),
      (W.fields.field l f W.fields.vacuum).1 ∈
        (Submodule.span ℂ {v | ∃ (k : L.carrier) (h : TestFunction),
          tsupport (h : Spacetime → ℂ) ⊆ Metric.ball 0 1 ∧
          v = (W.fields.field k h W.fields.vacuum).1}).topologicalClosure

lemma laplace_integrable (μ : Measure Spacetime) [IsFiniteMeasure μ] (s : ℝ) (hs : 0 ≤ s) :
    IntegrableOn (fun p => Real.exp (-s * time p)) {p | 0 < time p} μ := by
  have ht : Continuous time := (EuclideanSpace.proj timeAxis).continuous
  apply Integrable.mono' (integrable_const (1 : ℝ))
  · exact (continuous_const.mul ht).rexp.aestronglyMeasurable
  · filter_upwards [ae_restrict_mem (measurableSet_lt measurable_const ht.measurable)] with p hp
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
    exact Real.exp_le_one_iff.mpr (mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr hs)
      (le_of_lt (show 0 < time p from hp)))

lemma band_lower (μ : Measure Spacetime) [IsFiniteMeasure μ] (a : ℝ) :
    Real.exp (-a) * μ.real {p | 0 < time p ∧ time p < a} ≤
      ∫ p in {p | 0 < time p}, Real.exp (-time p) ∂μ := by
  have ht : Continuous time := (EuclideanSpace.proj timeAxis).continuous
  have hm : MeasurableSet {p | 0 < time p ∧ time p < a} :=
    (measurableSet_lt measurable_const ht.measurable).inter
      (measurableSet_lt ht.measurable measurable_const)
  have hi : IntegrableOn (fun p => Real.exp (-time p)) {p | 0 < time p} μ := by
    simpa only [neg_mul, one_mul] using laplace_integrable μ 1 zero_le_one
  have hsub : {p | 0 < time p ∧ time p < a} ⊆ {p | 0 < time p} := fun _ h => h.1
  refine le_trans ?_ (setIntegral_mono_set hi
    (Eventually.of_forall fun p => (Real.exp_pos _).le) (Eventually.of_forall fun _ h => hsub h))
  exact setIntegral_ge_of_const_le_real hm (measure_ne_top μ _)
    (fun p hp => Real.exp_le_exp.mpr (neg_le_neg hp.2.le)) (hi.mono_set hsub)

lemma laplace_bound (μ : Measure Spacetime) [IsFiniteMeasure μ] (a : ℝ)
    (hz : μ {p | 0 < time p ∧ time p < a} = 0) (n : ℕ) :
    (∫ p in {p | 0 < time p}, Real.exp (-(n : ℝ)*1*time p) ∂μ) ≤
      μ.real {p | 0 < time p} * Real.exp (-a)^n := by
  have ht : Continuous time := (EuclideanSpace.proj timeAxis).continuous
  have hs : MeasurableSet {p | 0 < time p} :=
    measurableSet_lt measurable_const ht.measurable
  have hnot : ∀ᵐ p ∂μ, ¬ (0 < time p ∧ time p < a) := by
    apply ae_iff.mpr
    simpa only [not_not] using hz
  simp only [mul_one]
  rw [← smul_eq_mul, ← setIntegral_const]
  refine setIntegral_mono_on_ae (laplace_integrable μ n (by positivity))
    (integrableOn_const (measure_ne_top μ _)) hs ?_
  filter_upwards [hnot] with p hp
  intro hpos
  have hle : a ≤ time p := le_of_not_gt (fun h => hp ⟨hpos, h⟩)
  rw [← Real.exp_nat_mul, Real.exp_le_exp, neg_mul, mul_neg]
  exact neg_le_neg (mul_le_mul_of_nonneg_left hle (Nat.cast_nonneg _))

/-- The diagonal of a fixed Borel band is a continuous quadratic form, so
the bound extends even when the local approximants have large coefficients. -/
lemma kill_band {H : YangMills.HilbertSpace} {L : FieldLabels}
    (W : WightmanTheory H L) (a : ℝ) (ha : 0 < a) (U : Submodule ℂ H.carrier)
    (hU : ∀ u ∈ U, (∫ p in {p | 0 < time p}, Real.exp (-time p)
      ∂(W.energyMomentum.diagonal u)) ≤ Real.exp (-(2*a)) * ‖u‖^2)
    (v : H.carrier)
    (hmem : W.energyMomentum.projection {p | 0 < time p ∧ time p < a} v ∈
      U.topologicalClosure) :
    W.energyMomentum.diagonal v {p | 0 < time p ∧ time p < a} = 0 := by
  let B : Set Spacetime := {p | 0 < time p ∧ time p < a}
  let P := W.energyMomentum.projection B
  have ht : Continuous time := (EuclideanSpace.proj timeAxis).continuous
  have hm : MeasurableSet B :=
    (measurableSet_lt measurable_const ht.measurable).inter
      (measurableSet_lt ht.measurable measurable_const)
  let D : Set H.carrier :=
    {u | Real.exp (-a) * (inner ℂ u (P u)).re ≤ Real.exp (-(2*a)) * ‖u‖^2}
  have hc : IsClosed D := isClosed_le
    (continuous_const.mul (Complex.continuous_re.comp (continuous_id.inner P.continuous)))
    (continuous_const.mul (continuous_id.norm.pow 2))
  have hs : (U : Set H.carrier) ⊆ D := by
    intro u hu
    change Real.exp (-a) * (inner ℂ u (W.energyMomentum.projection B u)).re ≤ _
    rw [← W.energyMomentum.diagonalIdentity hm u, Complex.ofReal_re]
    exact (band_lower (W.energyMomentum.diagonal u) a).trans (hU u hu)
  have hfix : P (P v) = P v := by
    change ((W.energyMomentum.projection B).comp (W.energyMomentum.projection B)) v = _
    rw [W.energyMomentum.intersection hm hm, inter_self]
  have hPv : P v ∈ D := closure_minimal hs hc hmem
  change Real.exp (-a) * (inner ℂ (P v) (P (P v))).re ≤ Real.exp (-(2*a)) * ‖P v‖^2 at hPv
  rw [hfix, inner_self_eq_norm_sq_to_K] at hPv
  have hre : ((‖P v‖ : ℂ)^2).re = ‖P v‖^2 := by
    rw [← Complex.ofReal_pow, Complex.ofReal_re]
  change Real.exp (-a) * ((‖P v‖ : ℂ)^2).re ≤ _ at hPv
  rw [hre] at hPv
  have hz : P v = 0 := by
    by_contra hn
    have hexp : Real.exp (-(2*a)) < Real.exp (-a) := Real.exp_lt_exp.mpr (by linarith)
    exact (not_lt_of_ge hPv) (mul_lt_mul_of_pos_right hexp (pow_pos (norm_pos_iff.mpr hn) 2))
  apply YMTime.diagonal_null W v hm
  change inner ℂ v (P v) = 0
  rw [hz, inner_zero_right]

theorem main : H1 → H2 →
    OMA.R_wpc_yang_mills_existence_and_mass_gap_R1_H2_R1_H2_R1_H1_R1.H1 := by
  intro hone hdense g C order T hn hg hreg hord hp hcurv hstress
  obtain ⟨a, ha, hlocal⟩ := hone g C order T hn hg hreg hord hp hcurv hstress
  let W := T.theory
  let U := Submodule.span ℂ {v | ∃ (l : T.labels.carrier) (f : TestFunction),
    tsupport (f : Spacetime → ℂ) ⊆ Metric.ball 0 1 ∧
    v = (W.fields.field l f W.fields.vacuum).1}
  let V := Submodule.span ℂ (Set.range fun z : T.labels.carrier × TestFunction =>
    (W.fields.field z.1 z.2 W.fields.vacuum).1)
  have hw : W.Axioms := hp.reconstruction.wightman
  have hVU : V.topologicalClosure ≤ U.topologicalClosure := by
    refine V.topologicalClosure_minimal ?_ U.isClosed_topologicalClosure
    apply Submodule.span_le.mpr
    rintro _ ⟨⟨l, f⟩, rfl⟩
    exact hdense W hw l f
  have ht : Continuous time := (EuclideanSpace.proj timeAxis).continuous
  have hm : MeasurableSet {p | 0 < time p ∧ time p < a} :=
    (measurableSet_lt measurable_const ht.measurable).inter
      (measurableSet_lt ht.measurable measurable_const)
  refine ⟨a/2, 1, Real.exp (-a), by positivity, one_pos, (Real.exp_pos _).le,
    Real.exp_lt_exp.mpr (by linarith), ?_⟩
  intro l f
  let v := (W.fields.field l f W.fields.vacuum).1
  have hv : v ∈ V.topologicalClosure :=
    V.le_topologicalClosure (Submodule.subset_span ⟨(l, f), rfl⟩)
  have hband := YMTime.projection_mem W hw.w0 V.topologicalClosure V.isClosed_topologicalClosure
    (YMTime.sector_invariant W hw.w2) _ hm v hv
  have hz := kill_band W a ha U hlocal v (hVU hband)
  exact ⟨_, laplace_bound (W.energyMomentum.diagonal v) a hz⟩

end
end OMA.R_wpc_yang_mills_existence_and_mass_gap_R1_H2_R1_H2_R1_H1_R1_H1_R1

