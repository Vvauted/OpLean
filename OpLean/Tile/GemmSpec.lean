/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Examples
public import OpLean.Tile.Totality
public import OpLean.Tensor.Spec

/-!
# Tile language: the GEMM tile program meets the tensor specification (`OpLean.Tile.GemmSpec`)

`gemm128_block_spec`: for every launch and every block `(bx, by)` of the grid, the reference
semantics of the typed tile program `gemm128 epi` (hardware element model `hwModel`) runs, and its
write log holds exactly `epi(A · B)` on the block's `128 × 128` output tile — the tensor
specification `Tensor.map (epi.eval scalars) (Tensor.matmul A Bᵀ (2·P2))` of
`OpLean.Tensor.Spec` (bit level, `HwFp.wmmaDot` K-steps in order) — and nothing else.
`gemm128_relu_block_spec` restates it for `Tensor.gemm .relu`.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High

section Helpers

theorem lin_param_eval (P : Nat → Nat) (i k : Nat) : (Lin.param i k).eval P = k * P i := by
  simp only [Lin.eval, Lin.param]
  suffices h : ∀ m, wsum (Lin.wt P) m (List.replicate i 0 ++ [k]) = k * Lin.wt P (m + i) by
    simp only [wsum, Nat.zero_mul, Nat.zero_add, h 1]
    simp [Lin.wt, Nat.add_comm]
  induction i with
  | zero => intro m; simp [wsum]
  | succ n ih =>
      intro m
      simp only [List.replicate_succ, List.cons_append, wsum, Nat.zero_mul, Nat.zero_add, ih (m + 1)]
      congr 2; omega

end Helpers

variable [HwFp]

/-- The WMMA K-step of `wmmaBlockDotBv` number `t` for output `(R, C)`. -/
abbrev kstep (A Bt : Tensor.MatBf16) (t R C : Nat) (acc : BitVec 32) : BitVec 32 :=
  HwFp.wmmaDot (fun k => A R (16 * t + k.val)) (fun k => Bt C (16 * t + k.val)) acc

/-- One iteration of the K-loop: two WMMA K-steps on the accumulator tile. -/
theorem gemm128_body_step (epi : EpilogueAst) (L : Launch) (A Bt : Tensor.MatBf16)
    (hA : ∀ i k, i < 128 * L.P 0 → k < 32 * L.P 2 → (L.G 0 (i * (32 * L.P 2) + k)).truncate 16 = A i k)
    (hB : ∀ j k, j < 128 * L.P 1 → k < 32 * L.P 2 → (L.G 1 (j * (32 * L.P 2) + k)).truncate 16 = Bt j k)
    (bx by_ : Nat) (hbx : bx < L.P 1) (hby : by_ < L.P 0) (kk : Nat) (hk : kk < L.P 2)
    (s : BState) (T : Tile) (hT : s.fr 0 = some T) :
    ∃ s', exec hwModel (gemm128 epi) ⟨L, bx, by_⟩ gemm128LoopBody { s with it := upd s.it 0 kk } =
        some s' ∧ s'.out = s.out ∧ ∃ T', s'.fr 0 = some T' ∧ ∀ i j, i < 128 → j < 128 →
      T' i j = kstep A Bt (2 * kk + 1) (128 * by_ + i) (128 * bx + j)
        (kstep A Bt (2 * kk) (128 * by_ + i) (128 * bx + j) (T i j)) := by
  have h1 : 128 * by_ + 128 ≤ 128 * L.P 0 := by omega
  have h2 : 128 * bx + 128 ≤ 128 * L.P 1 := by omega
  have h3 : 32 * kk + 32 ≤ 32 * L.P 2 := by omega
  simp [gemm128LoopBody, gemm128, Stmt.seqs, exec, readLoc, writeLoc, Prog.copyShape, Prog.locShape,
    Prog.locDt, Prog.viewBuf, AExpr.eval, AExpr.iter, wsum, lin_param_eval, GView.Inb, GView.elem,
    hT, h1, h2, h3, upd]
  intro i j hi hj
  have hcv : ∀ w, hwCvt .bf16 .bf16 w = w := fun _ => rfl
  have ea : ∀ t : Nat, t < 2 → ∀ k : Fin 16,
      BitVec.truncate 16 (if 128 * by_ + i < 128 * L.P 0 ∧ 32 * kk + (16 * t + ↑k) < 32 * L.P 2 then
          L.G 0 ((128 * by_ + i) * (32 * L.P 2) + (32 * kk + (16 * t + ↑k))) else 0#32) =
        A (128 * by_ + i) (16 * (2 * kk + t) + ↑k) := by
    intro t ht k
    have hk' : (k : Nat) < 16 := k.isLt
    have hc1 : 128 * by_ + i < 128 * L.P 0 := by omega
    have hc2 : 32 * kk + (16 * t + ↑k) < 32 * L.P 2 := by omega
    rw [if_pos ⟨hc1, hc2⟩, hA _ _ hc1 hc2]; congr 1; ring
  have eb : ∀ t : Nat, t < 2 → ∀ k : Fin 16,
      BitVec.truncate 16 (if 128 * bx + j < 128 * L.P 1 ∧ 32 * kk + (16 * t + ↑k) < 32 * L.P 2 then
          L.G 1 ((128 * bx + j) * (32 * L.P 2) + (32 * kk + (16 * t + ↑k))) else 0#32) =
        Bt (128 * bx + j) (16 * (2 * kk + t) + ↑k) := by
    intro t ht k
    have hk' : (k : Nat) < 16 := k.isLt
    have hc1 : 128 * bx + j < 128 * L.P 1 := by omega
    have hc2 : 32 * kk + (16 * t + ↑k) < 32 * L.P 2 := by omega
    rw [if_pos ⟨hc1, hc2⟩, hB _ _ hc1 hc2]; congr 1; ring
  simp only [List.range_succ, List.range_zero, List.nil_append, List.cons_append, List.foldl_cons, List.foldl_nil, kstep, Nat.add_zero,
    hwModel, hwMma, hcv, ea 0 (by decide), ea 1 (by decide), eb 0 (by decide), eb 1 (by decide)]


/-- The K-loop computes the bit-level blocked matmul on the block's tile. -/
theorem gemm128_loop (epi : EpilogueAst) (L : Launch) (A Bt : Tensor.MatBf16)
    (hA : ∀ i k, i < 128 * L.P 0 → k < 32 * L.P 2 → (L.G 0 (i * (32 * L.P 2) + k)).truncate 16 = A i k)
    (hB : ∀ j k, j < 128 * L.P 1 → k < 32 * L.P 2 → (L.G 1 (j * (32 * L.P 2) + k)).truncate 16 = Bt j k)
    (bx by_ : Nat) (hbx : bx < L.P 1) (hby : by_ < L.P 0) (s : BState) (T : Tile)
    (hT : s.fr 0 = some T) (h0 : ∀ i j, i < 128 → j < 128 → T i j = 0) :
    ∀ n, n ≤ L.P 2 → ∃ s', iterN (fun i s => exec hwModel (gemm128 epi) ⟨L, bx, by_⟩ gemm128LoopBody
        { s with it := upd s.it 0 i }) n s = some s' ∧ s'.out = s.out ∧
      ∃ T', s'.fr 0 = some T' ∧ ∀ i j, i < 128 → j < 128 →
        T' i j = wmmaBlockDotBv A Bt (2 * n) (128 * by_ + i) (128 * bx + j)
  | 0, _ => ⟨s, rfl, rfl, T, hT, fun i j hi hj => by rw [h0 i j hi hj]; rfl⟩
  | n + 1, hn => by
      obtain ⟨s1, hs1, hout1, T1, hT1, hv1⟩ := gemm128_loop epi L A Bt hA hB bx by_ hbx hby s T hT h0 n (by omega)
      obtain ⟨s2, hs2, hout2, T2, hT2, hv2⟩ :=
        gemm128_body_step epi L A Bt hA hB bx by_ hbx hby n (by omega) s1 T1 hT1
      refine ⟨s2, ?_, hout2.trans hout1, T2, hT2, fun i j hi hj => ?_⟩
      · simp only [iterN, hs1, Option.bind_some]; exact hs2
      · rw [hv2 i j hi hj, hv1 i j hi hj, show 2 * (n + 1) = 2 * n + 1 + 1 by ring,
          wmmaBlockDotBv_succ, wmmaBlockDotBv_succ]

omit [HwFp] in
theorem gemm128_body_eq (epi : EpilogueAst) :
    (gemm128 epi).body = Stmt.seqs
      [ .fill (.fr 0) 0, .loop 0 (prm 2) 2 gemm128LoopBody, .epi 0 epi,
        .copy (.fr 0) (.view 2 { cy := 128 } { cx := 128 }) ] := rfl

/-- **The GEMM tile program computes the tensor specification on every block's tile.** For every
launch whose input buffers hold `A` (`M × K`) and `Bᵀ` (`N × K`) row-major, and every block of the
grid, the block run is defined, writes `epi(A · B)` (bit level: `Tensor.matmul`, i.e.
`wmmaBlockDotBv` with `K = 32·P2`) on its `128 × 128` tile of `C`, and writes nothing else. -/
theorem gemm128_block_spec (epi : EpilogueAst) (L : Launch) (A Bt : Tensor.MatBf16)
    (hA : ∀ i k, i < 128 * L.P 0 → k < 32 * L.P 2 → (L.G 0 (i * (32 * L.P 2) + k)).truncate 16 = A i k)
    (hB : ∀ j k, j < 128 * L.P 1 → k < 32 * L.P 2 → (L.G 1 (j * (32 * L.P 2) + k)).truncate 16 = Bt j k)
    (bx by_ : Nat) (hbx : bx < L.P 1) (hby : by_ < L.P 0) :
    ∃ st, blockRun hwModel (gemm128 epi) L bx by_ = some st ∧
      (∀ r c, r < 128 → c < 128 →
        st.out 2 ((128 * by_ + r) * (128 * L.P 1) + (128 * bx + c)) =
          some (Tensor.map (epi.eval L.scalars) (Tensor.matmul A Bt (2 * L.P 2))
            (128 * by_ + r) (128 * bx + c))) ∧
      (∀ b n, st.out b n ≠ none → b = 2 ∧
        ∃ r c, r < 128 ∧ c < 128 ∧ n = (128 * by_ + r) * (128 * L.P 1) + (128 * bx + c)) := by
  let s1 : BState := { BState.init with fr := upd BState.init.fr 0 (some fun _ _ => 0#32) }
  obtain ⟨s2, hs2, hout2, T2, hT2, hv2⟩ := gemm128_loop epi L A Bt hA hB bx by_ hbx hby s1
    (fun _ _ => 0#32) (by simp [s1]) (fun _ _ _ _ => rfl) (L.P 2) le_rfl
  have h1 : 128 * by_ + 128 ≤ 128 * L.P 0 := by omega
  have h2 : 128 * bx + 128 ≤ 128 * L.P 1 := by omega
  rw [blockRun, gemm128_body_eq]
  simp only [Stmt.seqs]
  have exec_seq : ∀ a b st, exec hwModel (gemm128 epi) ⟨L, bx, by_⟩ (.seq a b) st =
      (exec hwModel (gemm128 epi) ⟨L, bx, by_⟩ a st).bind (exec hwModel (gemm128 epi) ⟨L, bx, by_⟩ b) :=
    fun _ _ _ => rfl

  have hfill : exec hwModel (gemm128 epi) ⟨L, bx, by_⟩ (.fill (.fr 0) 0) BState.init = some s1 := by
    simp [exec, Prog.locShape, writeLoc, gemm128, s1, repl]
  have hloop : exec hwModel (gemm128 epi) ⟨L, bx, by_⟩ (.loop 0 (prm 2) 2 gemm128LoopBody) s1 = some s2 := by
    simp only [exec, lin_param_eval, Nat.one_mul]; exact hs2
  rw [exec_seq, hfill, Option.bind_some, exec_seq, hloop, Option.bind_some, exec_seq]
  simp only [exec, hT2, Option.bind_some]
  have vr : gemm128CView.rows = prm 0 128 := rfl
  have vc : gemm128CView.cols = prm 1 128 := rfl
  have vb : gemm128CView.buf = 2 := rfl
  simp [readLoc, writeLoc, Prog.copyShape, Prog.locShape, Prog.locDt, Prog.viewBuf, gemm128, AExpr.eval,
    wsum, lin_param_eval, h1, h2, vr, vc, vb]
  have hout : s2.out = fun _ _ => none := hout2
  have hel : ∀ i j, gemm128CView.elem L.P bx by_ i j = i * (128 * L.P 1) + j := by
    intro i j; simp [gemm128CView, GView.elem, lin_param_eval]
  have hinb : ∀ i j, gemm128CView.Inb L.P i j ↔ i < 128 * L.P 0 ∧ j < 128 * L.P 1 := by
    intro i j; simp [gemm128CView, GView.Inb, lin_param_eval]
  constructor
  · intro r c hr hc
    rw [← hel]
    have hhit := GView.hit_elem gemm128CView L.P bx by_ (128 * by_) (128 * bx) 128 128 r c hr hc
      ((hinb _ _).2 ⟨by omega, by omega⟩) (fun i j hi hj _ he => by
        rw [hel, hel] at he
        have := rowMajor_inj (W := 128 * L.P 1) (by omega) (by omega) he
        omega)
    simp only [logWrite, vb, if_true, hhit]
    simp [hv2 r c hr hc, Tensor.map, Tensor.matmul, hwModel, hwCvt]
  · intro b n hne
    by_cases hb : b = 2
    · subst hb
      simp only [logWrite, vb, if_true] at hne
      cases hh : gemm128CView.hit L.P bx by_ (128 * by_) (128 * bx) 128 128 n with
      | none => rw [hh] at hne; simp [hout] at hne
      | some ij =>
          obtain ⟨hi, hj, -, he⟩ := GView.hit_some gemm128CView L.P bx by_ _ _ 128 128 n ij hh
          rw [hel] at he
          exact ⟨rfl, ij.1, hi, ij.2, hj, he.symm⟩
    · simp [logWrite, vb, hb, hout] at hne

/-- `gemm128_block_spec` for the ReLU epilogue, against `Tensor.gemm .relu` of `OpLean.Tensor.Spec`. -/
theorem gemm128_relu_block_spec (L : Launch) (A Bt : Tensor.MatBf16)
    (hA : ∀ i k, i < 128 * L.P 0 → k < 32 * L.P 2 → (L.G 0 (i * (32 * L.P 2) + k)).truncate 16 = A i k)
    (hB : ∀ j k, j < 128 * L.P 1 → k < 32 * L.P 2 → (L.G 1 (j * (32 * L.P 2) + k)).truncate 16 = Bt j k)
    (bx by_ : Nat) (hbx : bx < L.P 1) (hby : by_ < L.P 0) :
    ∃ st, blockRun hwModel (gemm128 .relu) L bx by_ = some st ∧
      ∀ r c, r < 128 → c < 128 →
        st.out 2 ((128 * by_ + r) * (128 * L.P 1) + (128 * bx + c)) =
          some (Tensor.gemm .relu A Bt (2 * L.P 2) (128 * by_ + r) (128 * bx + c)) := by
  obtain ⟨st, h, hv, -⟩ := gemm128_block_spec .relu L A Bt hA hB bx by_ hbx hby
  exact ⟨st, h, fun r c hr hc => by rw [hv r c hr hc]; rfl⟩


/-! ## D2 on the validation programs: their grid semantics is defined under every launch -/

omit [HwFp] in
theorem launchPre_of_noFacts (p : Prog) (hf : p.facts = []) (hg : p.gathers = []) (L : Launch) :
    LaunchPre p L :=
  ⟨(fun f h => by rw [hf] at h; cases h), (fun g h => by rw [hg] at h; cases h)⟩

theorem gemm128_relu_gridDefined (L : Launch) : GridDefined hwModel (gemm128 .relu) L :=
  grid_defined_hw _ L ((Prog.typeCheck_iff _).1 gemm128_relu_typeCheck) (launchPre_of_noFacts _ rfl rfl L)

theorem rmsNorm256_gridDefined (L : Launch) : GridDefined hwModel rmsNorm256 L :=
  grid_defined_hw _ L ((Prog.typeCheck_iff _).1 rmsNorm256_typeCheck) (launchPre_of_noFacts _ rfl rfl L)

theorem softmax256_gridDefined (L : Launch) : GridDefined hwModel softmax256 L :=
  grid_defined_hw _ L ((Prog.typeCheck_iff _).1 softmax256_typeCheck) (launchPre_of_noFacts _ rfl rfl L)

theorem flashAttn2_gridDefined (L : Launch) : GridDefined hwModel flashAttn2 L :=
  grid_defined_hw _ L ((Prog.typeCheck_iff _).1 flashAttn2_typeCheck) (launchPre_of_noFacts _ rfl rfl L)

end OpLean.TileLang
