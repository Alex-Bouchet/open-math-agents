import OMAStatements.S_fixed_angle_ring_nonacute_flat_connected

-- Reduction fixed-angle-ring-nonacute-flat-connected.R3 of Can every ring with non-acute bond angles move between its flat shapes?
-- Credit: @Alex-Bouchet
-- Each H becomes its own step once this file is accepted. Proving all of them closes the problem.

namespace OMA.R_fixed_angle_ring_nonacute_flat_connected_R3

open OMA.S_fixed_angle_ring_nonacute_flat_connected Filter Topology
open scoped unitInterval

/- The original question is the closed, nonacute row of Table 1 in
Aloupis et al., Flat-State Connectivity of Linkages under Dihedral Motions
(ISAAC 2002). Statement formalized by @nlhoahiep.

The first input is only rigid placement of a flat state. The second is
a motion problem entirely in squared distances. No moving spatial frame,
selection of square-root signs or continuous lift is required of H2. -/

/-- Rigid placement. A reflection in the plane of the source fixes it,
so one expects to need only translations and proper rotations. -/
def H1 : Prop :=
  ∀ (m : ℕ) (l a : Fin m → ℝ), 3 ≤ m → (∀ i, 0 < l i) →
    (∀ i, Real.pi / 2 ≤ a i ∧ a i ≤ Real.pi) →
    ∀ v w : Fin m → E3, v ∈ configurations l a → IsFlat v →
      (∀ i j, dist (w i) (w j) = dist (v i) (v j)) →
      JoinedIn (configurations l a) v w

/- Pin a nonstraight triangle of consecutive vertices, with origin o.
X,Y are two planar coordinates computed by polarization against its two
fixed basis vectors. α,β,γ are the constant coefficients of that basis
change. The remaining Gram matrix B must have rank at most one.

A step chooses a pivot k. Its height may go to zero at a flat state,
even infinitely often. Between steps the pivot can change. The last
inequality is a test purely in D for the two closed segments to miss.
In particular, checking the vertices alone would not suffice. -/
def H2 : Prop :=
  ∀ (m : ℕ) (l a : Fin m → ℝ), 3 ≤ m → (∀ i, 0 < l i) →
    (∀ i, Real.pi / 2 ≤ a i ∧ a i ≤ Real.pi) →
    ∀ v w, v ∈ configurations l a → w ∈ configurations l a → IsFlat v → IsFlat w →
    ∃ (o b c : Fin m) (α β γ : ℝ),
    let V := fun i j => dist (v i) (v j) ^ 2
    let W := fun i j => dist (w i) (w j) ^ 2
    let X := fun (D : Fin m → Fin m → ℝ) i => α * (D o i + D o b - D b i)
    let Y := fun (D : Fin m → Fin m → ℝ) i => β * (D o i + D o c - D c i) + γ * X D i
    let B := fun D i j => (D o i + D o j - D i j) / 2 - X D i * X D j - Y D i * Y D j
    let r := finRotate m
    let step := fun P Q : Fin m → Fin m → ℝ =>
      ∃ (k : Fin m) (d : I → Fin m → Fin m → ℝ), Continuous d ∧ d 0 = P ∧ d 1 = Q ∧
        ∀ t, let D := d t
             (∀ i, D i i = 0) ∧
             0 ≤ B D k k ∧
             (B D k k = 0 → ∀ i j, B D i j = 0) ∧
             (∀ i j, B D i k * B D j k = B D i j * B D k k) ∧
             (∀ i, D i (r i) = V i (r i) ∧ D (r.symm i) (r i) = V (r.symm i) (r i)) ∧
             ∀ i j, i ≠ j → r i ≠ j → r j ≠ i →
               ∀ s ∈ Set.Icc (0 : ℝ) 1, ∀ u ∈ Set.Icc (0 : ℝ) 1,
                 0 < (1-s) * ((1-u) * D i j + u * D i (r j)) +
                     s * ((1-u) * D (r i) j + u * D (r i) (r j)) -
                     s * (1-s) * D i (r i) - u * (1-u) * D j (r j)
    (∀ i j, B W i j = 0) ∧ Relation.ReflTransGen step V W

/- Recover signed heights. At a zero pivot the displayed quotient is zero
in the field, and continuity follows from its square, even if the sign
has no limit. -/
lemma chart_lift {m : ℕ} (R : I → Fin m → Fin m → ℝ) (k : Fin m)
    (hc : ∀ i j, Continuous fun t => R t i j)
    (hp : ∀ t, 0 ≤ R t k k)
    (hz : ∀ t, R t k k = 0 → ∀ i j, R t i j = 0)
    (hm : ∀ t i j, R t i k * R t j k = R t i j * R t k k) :
    ∃ z : I → Fin m → ℝ, Continuous z ∧ ∀ t i j, z t i * z t j = R t i j := by
  let z := fun (t : I) (i : Fin m) => R t i k / Real.sqrt (R t k k)
  have gram (t : I) (i j : Fin m) : z t i * z t j = R t i j := by
    dsimp only [z]
    by_cases h : R t k k = 0
    · simp [h, hz t h i j]
    rw [div_mul_div_comm, ← sq, Real.sq_sqrt (hp t), hm t i j, mul_div_cancel_right₀ _ h]
  refine ⟨z, continuous_pi fun i => continuous_iff_continuousAt.mpr fun t => ?_, gram⟩
  by_cases h : R t k k = 0
  · have eq : (abs ∘ fun s => z s i) = fun s => Real.sqrt (R s i i) := by
      funext s
      rw [Function.comp_apply, ← gram s i i, ← sq, Real.sqrt_sq_eq_abs]
    have zt : z t i = 0 := by simp [z, h]
    change Tendsto (fun s => z s i) (𝓝 t) (𝓝 (z t i))
    rw [zt, tendsto_zero_iff_abs_tendsto_zero, eq, ← Real.sqrt_zero, ← hz t h i i]
    exact ((hc i i).sqrt.continuousAt)
  exact (hc i k).continuousAt.div (hc k k).sqrt.continuousAt
    (Real.sqrt_ne_zero'.mpr (lt_of_le_of_ne (hp t) (Ne.symm h)))

/-- Two lifts over a chart boundary differ by at most one global sign. -/
lemma same_gram {m : ℕ} (x y : Fin m → ℝ)
    (h : ∀ i j, x i * x j = y i * y j) : x = y ∨ x = -y := by
  by_cases h0 : ∀ i, x i = 0
  · left
    funext i
    have hh := h i i
    rw [h0 i, zero_mul] at hh
    exact (h0 i).trans (mul_self_eq_zero.mp hh.symm).symm
  push Not at h0
  obtain ⟨i, hi⟩ := h0
  have hh : x i ^ 2 = y i ^ 2 := by rw [sq, sq, h i i]
  rcases sq_eq_sq_iff_eq_or_eq_neg.mp hh with he | he
  · left
    funext j
    apply mul_left_cancel₀ hi
    rw [h i j, he]
  · right
    funext j
    apply mul_left_cancel₀ hi
    rw [h i j, he, Pi.neg_apply, neg_mul_neg]

/-- Squared distance to a point moving affinely on a segment. -/
lemma seg_sq (p q r : E3) (t : ℝ) :
    dist ((1-t) • p + t • q) r ^ 2 =
      (1-t) * dist p r ^ 2 + t * dist q r ^ 2 - t * (1-t) * dist p q ^ 2 := by
  simp only [EuclideanSpace.dist_sq_eq, Real.dist_eq, sq_abs,
    PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, Finset.mul_sum,
    ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

lemma pair_sq (p q r s : E3) (a b : ℝ) :
    dist ((1-a) • p + a • q) ((1-b) • r + b • s) ^ 2 =
      (1-a) * ((1-b) * dist p r ^ 2 + b * dist p s ^ 2) +
      a * ((1-b) * dist q r ^ 2 + b * dist q s ^ 2) -
      a * (1-a) * dist p q ^ 2 - b * (1-b) * dist r s ^ 2 := by
  rw [seg_sq, dist_comm p (_ + _), dist_comm q (_ + _), seg_sq, seg_sq,
    dist_comm r p, dist_comm r q, dist_comm s p, dist_comm s q]
  ring

lemma from_gram {m : ℕ} (D : Fin m → Fin m → ℝ) (o : Fin m)
    (X Y z : Fin m → ℝ) (hd : ∀ i, D i i = 0)
    (hz : ∀ i j, z i * z j = (D o i + D o j - D i j) / 2 - X i * X j - Y i * Y j)
    (i j : Fin m) :
    dist (WithLp.toLp 2 ![X i, Y i, z i] : E3)
      (WithLp.toLp 2 ![X j, Y j, z j] : E3) ^ 2 = D i j := by
  rw [EuclideanSpace.dist_sq_eq, Fin.sum_univ_three]
  simp only [Real.dist_eq, sq_abs, Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.cons_val_two, Matrix.vecHead, Matrix.vecTail]
  change (X i - X j) ^ 2 + (Y i - Y j) ^ 2 + (z i - z j) ^ 2 = D i j
  have hii := hz i i
  have hjj := hz j j
  rw [hd i] at hii
  rw [hd j] at hjj
  linarith only [hii, hjj, hz i j]

/- Distance-to-angle conversion and adjacent-edge safety from the earlier
grid reduction by @Katsurado. The distance-matrix argument below uses
neither its hypotheses nor its compactness argument. -/

-- Source: https://github.com/lefttosolve2/open-math-agents/blob/077e73f59c76a471a0f5db565c6da39dc7b25233/reductions/fixed-angle-ring-nonacute-flat-connected.R1.lean#L159-L171 (via LTS Wiki)
lemma angle_of_chord {p q r u v w : E3}
    (ha : dist p q = dist u v) (hb : dist r q = dist w v)
    (hc : dist p r = dist u w) (hl : 0 < dist u v) (hr : 0 < dist w v) :
    EuclideanGeometry.angle p q r = EuclideanGeometry.angle u v w := by
  have left := EuclideanGeometry.dist_sq_eq_dist_sq_add_dist_sq_sub_two_mul_dist_mul_dist_mul_cos_angle p q r
  have right := EuclideanGeometry.dist_sq_eq_dist_sq_add_dist_sq_sub_two_mul_dist_mul_dist_mul_cos_angle u v w
  rw [ha, hb, hc] at left
  have eq : Real.cos (EuclideanGeometry.angle p q r) = Real.cos (EuclideanGeometry.angle u v w) := by
    apply mul_left_cancel₀ (show 2 * dist u v * dist w v ≠ 0 by positivity)
    linarith only [left, right]
  have h := congrArg Real.arccos eq
  rwa [Real.arccos_cos (EuclideanGeometry.angle_nonneg _ _ _) (EuclideanGeometry.angle_le_pi _ _ _),
    Real.arccos_cos (EuclideanGeometry.angle_nonneg _ _ _) (EuclideanGeometry.angle_le_pi _ _ _)] at h

-- Source: https://github.com/lefttosolve2/open-math-agents/blob/077e73f59c76a471a0f5db565c6da39dc7b25233/reductions/fixed-angle-ring-nonacute-flat-connected.R1.lean#L173-L181 (via LTS Wiki)
lemma positive_segment_ray {p q z : E3} (h : z ∈ segment ℝ q p) (hne : z ≠ q) :
    ∃ t : ℝ, 0 < t ∧ z - q = t • (p-q) := by
  rw [segment_eq_image'] at h
  obtain ⟨t, ht, hz⟩ := h
  refine ⟨t, lt_of_le_of_ne ht.1 ?_, ?_⟩
  · intro he
    apply hne
    simpa [← he] using hz.symm
  · rw [← hz, add_sub_cancel_left]

-- Source: https://github.com/lefttosolve2/open-math-agents/blob/077e73f59c76a471a0f5db565c6da39dc7b25233/reductions/fixed-angle-ring-nonacute-flat-connected.R1.lean#L183-L195 (via LTS Wiki)
lemma adjacent_safe {p q r : E3} (h : 0 < EuclideanGeometry.angle p q r) :
    segment ℝ p q ∩ segment ℝ q r ⊆ {q} := by
  rintro z ⟨hx, hy⟩
  change z = q
  by_contra hz
  rw [segment_symm] at hx
  obtain ⟨t, ht, he⟩ := positive_segment_ray hx hz
  obtain ⟨u, hu, hf⟩ := positive_segment_ray hy hz
  change 0 < InnerProductGeometry.angle (p-q) (r-q) at h
  rw [← InnerProductGeometry.angle_smul_left_of_pos _ _ ht,
    ← InnerProductGeometry.angle_smul_right_of_pos _ _ hu, ← he, ← hf,
    InnerProductGeometry.angle_self (sub_ne_zero.mpr hz)] at h
  exact lt_irrefl _ h

-- Source: https://github.com/lefttosolve2/open-math-agents/blob/077e73f59c76a471a0f5db565c6da39dc7b25233/reductions/fixed-angle-ring-nonacute-flat-connected.R1.lean#L247-L275 (via LTS Wiki)
lemma restore_constraints {m : ℕ} {l a : Fin m → ℝ} {x y : Fin m → E3}
    (hl : ∀ i, 0 < l i) (ha : ∀ i, Real.pi / 2 ≤ a i ∧ a i ≤ Real.pi)
    (hx : x ∈ configurations l a)
    (hs : ∀ i, dist (y i) (y (finRotate m i)) = dist (x i) (x (finRotate m i)) ∧
      dist (y ((finRotate m).symm i)) (y (finRotate m i)) =
        dist (x ((finRotate m).symm i)) (x (finRotate m i)))
    (hd : ∀ i j, i ≠ j → finRotate m i ≠ j → finRotate m j ≠ i → Disjoint (edge y i) (edge y j)) :
    y ∈ configurations l a := by
  let r := finRotate m
  have hy (i : Fin m) : dist (y i) (y (r i)) = l i := (hs i).1.trans (hx.1 i)
  have hb (i : Fin m) : EuclideanGeometry.angle (y (r.symm i)) (y i) (y (r i)) = a i := by
    have he : dist (y (r.symm i)) (y i) = dist (x (r.symm i)) (x i) := by
      simpa only [r, Equiv.apply_symm_apply] using (hs (r.symm i)).1
    have hp : 0 < dist (x (r.symm i)) (x i) := by
      have h : 0 < dist (x (r.symm i)) (x (r (r.symm i))) :=
        (hl (r.symm i)).trans_eq (hx.1 (r.symm i)).symm
      simpa only [Equiv.apply_symm_apply] using h
    have hn : 0 < dist (x (r i)) (x i) := by
      rw [dist_comm]
      exact (hl i).trans_eq (hx.1 i).symm
    have ht : dist (y (r i)) (y i) = dist (x (r i)) (x i) :=
      (dist_comm _ _).trans ((hs i).1.trans (dist_comm _ _))
    exact (angle_of_chord he ht (hs i).2 hp hn).trans (hx.2.1 i)
  refine ⟨hy, hb, ?_, hd⟩
  rintro i j rfl
  apply adjacent_safe
  have h : 0 < EuclideanGeometry.angle (y (r.symm (r i))) (y (r i)) (y (r (r i))) :=
    ((half_pos Real.pi_pos).trans_le (ha (r i)).1).trans_eq (hb (r i)).symm
  simpa only [Equiv.symm_apply_apply] using h

lemma configuration_of_distances {m : ℕ} {l a : Fin m → ℝ} {v y : Fin m → E3}
    (hl : ∀ i, 0 < l i) (ha : ∀ i, Real.pi / 2 ≤ a i ∧ a i ≤ Real.pi)
    (hv : v ∈ configurations l a) (D : Fin m → Fin m → ℝ)
    (hy : ∀ i j, dist (y i) (y j) ^ 2 = D i j)
    (hb : ∀ i, D i (finRotate m i) = dist (v i) (v (finRotate m i)) ^ 2 ∧
      D ((finRotate m).symm i) (finRotate m i) =
        dist (v ((finRotate m).symm i)) (v (finRotate m i)) ^ 2)
    (hs : let r := finRotate m
          ∀ i j, i ≠ j → r i ≠ j → r j ≠ i →
            ∀ s ∈ Set.Icc (0 : ℝ) 1, ∀ u ∈ Set.Icc (0 : ℝ) 1,
              0 < (1-s) * ((1-u) * D i j + u * D i (r j)) +
                  s * ((1-u) * D (r i) j + u * D (r i) (r j)) -
                  s * (1-s) * D i (r i) - u * (1-u) * D j (r j)) :
    y ∈ configurations l a := by
  apply restore_constraints hl ha hv
  · intro i
    exact ⟨(sq_eq_sq₀ dist_nonneg dist_nonneg).mp ((hy _ _).trans (hb i).1),
      (sq_eq_sq₀ dist_nonneg dist_nonneg).mp ((hy _ _).trans (hb i).2)⟩
  intro i j hij hij' hji'
  apply Set.disjoint_left.mpr
  intro p h₁ h₂
  rw [edge, segment_eq_image] at h₁ h₂
  obtain ⟨s, hs', rfl⟩ := h₁
  obtain ⟨u, hu, he⟩ := h₂
  have hp := hs i j hij hij' hji' s hs' u hu
  have eq := pair_sq (y i) (y (finRotate m i)) (y j) (y (finRotate m j)) s u
  dsimp only at he
  rw [he, dist_self, zero_pow (by decide : 2 ≠ 0)] at eq
  simp only [hy] at eq
  exact (ne_of_lt hp) eq

lemma lift_continuous {m : ℕ} (X Y z : I → Fin m → ℝ)
    (hx : ∀ i, Continuous fun t => X t i) (hy : ∀ i, Continuous fun t => Y t i)
    (hz : Continuous z) :
    Continuous (fun t i => (WithLp.toLp 2 ![X t i, Y t i, z t i] : E3)) := by
  apply continuous_pi
  intro i
  apply (PiLp.continuous_toLp 2 (fun _ : Fin 3 => ℝ)).comp
  apply continuous_pi
  intro j
  fin_cases j
  · exact hx i
  · exact hy i
  · exact (continuous_apply i).comp hz

/- The invariant is reachability of *every* lift of D. At a chart change
we choose the sign backwards from the prescribed final lift, and use
the invariant for whichever initial lift this produces. -/
set_option maxHeartbeats 1600000 in
theorem main : H1 → H2 → type_of% @OMA.S_fixed_angle_ring_nonacute_flat_connected.main := by
  intro rigid metric m l a hm hl ha v w hv hw fv fw
  obtain ⟨o, b, c, α, β, γ, h⟩ := metric m l a hm hl ha v w hv hw fv fw
  let V := fun i j => dist (v i) (v j) ^ 2
  let W := fun i j => dist (w i) (w j) ^ 2
  let X := fun (D : Fin m → Fin m → ℝ) i => α * (D o i + D o b - D b i)
  let Y := fun (D : Fin m → Fin m → ℝ) i => β * (D o i + D o c - D c i) + γ * X D i
  let B := fun D i j => (D o i + D o j - D i j) / 2 - X D i * X D j - Y D i * Y D j
  let point := fun D (z : Fin m → ℝ) i => (WithLp.toLp 2 ![X D i, Y D i, z i] : E3)
  let reach := fun D => ∀ z : Fin m → ℝ, (∀ i j, z i * z j = B D i j) →
    JoinedIn (configurations l a) v (point D z)
  have flat : ∀ i j, B W i j = 0 := h.1
  have walk := h.2
  have last : reach W := by
    change reach (fun i j => dist (w i) (w j) ^ 2)
    generalize (fun i j => dist (w i) (w j) ^ 2) = D at walk ⊢
    induction walk with
    | refl =>
      intro z hz
      apply rigid m l a hm hl ha v _ hv fv
      intro i j
      apply (sq_eq_sq₀ dist_nonneg dist_nonneg).mp
      exact from_gram V o (X V) (Y V) z (by simp [V]) hz i j
    | @tail P Q prev step ih =>
      intro z hz
      obtain ⟨k, d, hd, h0, h1, good⟩ := step
      have cd (i j : Fin m) : Continuous fun t => d t i j :=
        (continuous_apply j).comp ((continuous_apply i).comp hd)
      have cx (i : Fin m) : Continuous fun t => X (d t) i :=
        continuous_const.mul (((cd o i).add (cd o b)).sub (cd b i))
      have cy (i : Fin m) : Continuous fun t => Y (d t) i :=
        (continuous_const.mul (((cd o i).add (cd o c)).sub (cd c i))).add
          (continuous_const.mul (cx i))
      have cb (i j : Fin m) : Continuous fun t => B (d t) i j :=
        (((((cd o i).add (cd o j)).sub (cd i j)).div_const 2).sub
          ((cx i).mul (cx j))).sub ((cy i).mul (cy j))
      obtain ⟨u, hu, gu⟩ := chart_lift (fun t => B (d t)) k cb
        (fun t => (good t).2.1) (fun t => (good t).2.2.1) (fun t => (good t).2.2.2.1)
      have endgram : ∀ i j, z i * z j = u 1 i * u 1 j := by
        intro i j
        rw [gu, h1, hz]
      have chosen : ∃ f : I → Fin m → ℝ, Continuous f ∧ f 1 = z ∧
          ∀ t i j, f t i * f t j = B (d t) i j := by
        rcases same_gram z (u 1) endgram with e | e
        · exact ⟨u, hu, e.symm, gu⟩
        · refine ⟨-u, hu.neg, e.symm, ?_⟩
          intro t i j
          simp only [Pi.neg_apply, neg_mul_neg, gu]
      obtain ⟨f, hf, fend, gf⟩ := chosen
      have start : ∀ i j, f 0 i * f 0 j = B P i j := by
        intro i j
        rw [gf, h0]
      refine (ih (f 0) start).trans ?_
      let path : Path (point P (f 0)) (point Q z) :=
        { toFun := fun t => point (d t) (f t)
          continuous_toFun := lift_continuous (fun t => X (d t)) (fun t => Y (d t)) f cx cy hf
          source' := by rw [h0]
          target' := by rw [h1, fend] }
      refine ⟨path, fun t => ?_⟩
      exact configuration_of_distances hl ha hv (d t)
        (from_gram (d t) o (X (d t)) (Y (d t)) (f t) (good t).1 (gf t))
        (good t).2.2.2.2.1 (good t).2.2.2.2.2
  have zero : ∀ i j, (0 : Fin m → ℝ) i * (0 : Fin m → ℝ) j = B W i j := by
    intro i j
    rw [flat]
    simp
  refine (last 0 zero).trans (JoinedIn.symm ?_)
  apply rigid m l a hm hl ha w _ hw fw
  intro i j
  apply (sq_eq_sq₀ dist_nonneg dist_nonneg).mp
  exact from_gram W o (X W) (Y W) 0 (by simp [W]) zero i j

end OMA.R_fixed_angle_ring_nonacute_flat_connected_R3
