/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.CompileExamplesVec
public import OpLean.Tile.SpecRow

/-!
# `rmsNorm256` / `softmax256` (as written) against the tensor specifications (`OpLean.Tile.SpecVec`)

* `rmsNorm256_block_spec`: the tile semantics of block `(0, by)` writes row `by` of
  `Tensor.rmsNormW 8 X eps W` (`eps` = kernel scalar 0, `W` the broadcast weight row of the
  zero-row-stride view) and nothing else;
* `softmax256_block_spec`: block `(0, by)` writes row `by` of
  `Tensor.softmaxShift 8 X (Tensor.rowAllReduce .fmax 8 X)` — the shift is the **in-kernel row
  maximum** in butterfly order, lane-faithful (column `j` uses the max view of lane `j`; for NaN
  inputs the views may differ, `f32Max` is not commutative on NaN pairs);
* `rmsNorm256_compile_sound` / `softmax256_compile_sound`: **end-to-end theorems** — every
  complete in-flight run of the emitted binary at block `(0, by)` writes exactly that row of the
  specification into the output buffer and leaves every other HBM address unchanged.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-- A row view of 256 columns with row stride `rs`. -/
def rowVY (b : Nat) (rs : Lin) (own : Own := .full) : GView :=
  { buf := b, rows := prm 0, cols := Lin.const 256, rs := rs, ownR := own }

theorem rowVY_rows (b : Nat) (rs : Lin) (own : Own) (P : Nat → Nat) : (rowVY b rs own).rows.eval P = P 0 := by
  simp [rowVY, prm, Lin.eval, Lin.param, wsum, Lin.wt]

theorem rowVY_cols (b : Nat) (rs : Lin) (own : Own) (P : Nat → Nat) :
    (rowVY b rs own).cols.eval P = 256 := by
  simp [rowVY, Lin.eval, Lin.const, wsum, Lin.wt]

theorem rowVY_elem (b : Nat) (rs : Lin) (own : Own) (P : Nat → Nat) (bx by_ i j : Nat) :
    (rowVY b rs own).elem P bx by_ i j = i * rs.eval P + j := by
  simp [GView.elem, rowVY, Lin.eval, Lin.const, wsum, Lin.wt]

/-- The loaded row tile of row `by`. -/
theorem loaded_rowY [HwFp] (L : Launch) (b by_ : Nat) (rs : Lin) (own : Own) (hby : by_ < L.P 0) (j : Nat)
    (hj : j < 256) (r0 c0 : Nat) (hr0 : r0 = by_) (hc0 : c0 = 0) :
    repl 1 256 (fun i j =>
      (if (rowVY b rs own).Inb L.P (r0 + i) (c0 + j) then
        L.G (rowVY b rs own).buf ((rowVY b rs own).elem L.P 0 by_ (r0 + i) (c0 + j)) else 0)) 0 j =
      L.G b (by_ * rs.eval L.P + j) := by
  subst hr0 hc0
  have hin : (rowVY b rs own).Inb L.P (r0 + 0) (0 + j) :=
    ⟨by rw [rowVY_rows]; omega, by rw [rowVY_cols]; omega⟩
  rw [repl_row _ _ _ (by decide)]
  rw [if_pos hin, rowVY_elem]
  simp [rowVY]

/-- The logged row of row `by` (row stride 256): hits and domain. -/
theorem logged_rowY [HwFp] (L : Launch) (b by_ : Nat) (own : Own) (hby : by_ < L.P 0) (T : Tile) :
    (∀ j, j < 256 → logWrite (fun _ _ => none) (rowVY b (Lin.const 256) own) L.P 0 by_ by_ 0 1 256 T b
        (by_ * 256 + j) = some (T 0 j)) ∧
      (∀ b' n, logWrite (fun _ _ => none) (rowVY b (Lin.const 256) own) L.P 0 by_ by_ 0 1 256 T b' n ≠ none →
        b' = b ∧ ∃ j, j < 256 ∧ n = by_ * 256 + j) := by
  have he : ∀ i j, (rowVY b (Lin.const 256) own).elem L.P 0 by_ i j = i * 256 + j := by
    intro i j; rw [rowVY_elem, eval_const]
  constructor
  · intro j hj
    have hh := (rowVY b (Lin.const 256) own).hit_elem L.P 0 by_ by_ 0 1 256 0 j (by omega) hj
      ⟨by simp only [rowVY_rows]; omega, by simp only [rowVY_cols]; omega⟩ (fun i j' hi hj' _ hq => by
        rw [he, he] at hq
        have : i = 0 := by omega
        subst this; simp only [Nat.add_zero, Nat.zero_add] at hq; exact ⟨rfl, by omega⟩)
    rw [he, Nat.add_zero, Nat.zero_add] at hh
    simp only [logWrite, show (rowVY b (Lin.const 256) own).buf = b from rfl, if_true, hh]
  · intro b' n hn
    unfold logWrite at hn
    split at hn
    · rename_i hb
      split at hn
      · rename_i ij hh
        obtain ⟨h1, h2, -, h4⟩ := (rowVY b (Lin.const 256) own).hit_some L.P 0 by_ by_ 0 1 256 n ij hh
        rw [he] at h4
        exact ⟨hb, ij.2, h2, by have : ij.1 = 0 := by omega
                                rw [this] at h4; omega⟩
      · exact absurd rfl hn
    · exact absurd rfl hn

theorem eval_nil' (P : Nat → Nat) : Lin.eval P [] = 0 := rfl

/-! ## RMSNorm -/

theorem rmsNorm256_body :
    rmsNorm256.«body» = .seq (.copy (.view 0 { cy := 1 } {}) (.fr 0))
      (.seq (.copy (.view 1 { cy := 1 } {}) (.fr 1))
      (.seq (.map 2 (.bin .fmul (.input 0) (.input 0)) [.fr 0])
      (.seq (.reduce 3 2 (.word .fsum) .rows (some 0))
      (.seq (.map 4 (.bin .fmul (.bin .fmul (.input 0) (.un .rcp (.bin .fadd (.input 1) (.input 2))))
          (.input 3)) [.fr 0, .fr 3 .row, .scalar 0, .fr 1])
        (.copy (.fr 4) (.view 2 { cy := 1 } {})))))) := rfl

/-- **Block semantics of `rmsNorm256`**: block `(0, by)` writes row `by` of `Tensor.rmsNormW` with
the broadcast weight row. -/
theorem rmsNorm256_block_spec [HwFp] (L : Launch) (X : Tensor.MatF32) (Wr : Nat → Word)
    (hX : ∀ i j, i < L.P 0 → j < 256 → L.G 0 (i * 256 + j) = X i j)
    (hW : ∀ j, j < 256 → L.G 1 j = Wr j)
    (by_ : Nat) (hby : by_ < L.P 0) {st : BState} (hst : blockRun hwModel rmsNorm256 L 0 by_ = some st) :
    (∀ j, j < 256 → st.out 2 (by_ * 256 + j) =
      some (Tensor.rmsNormW 8 X (fun _ _ => L.scalars 0) (fun _ c => Wr c) by_ j)) ∧
    (∀ b n, st.out b n ≠ none → b = 2 ∧ ∃ j, j < 256 ∧ n = by_ * 256 + j) := by
  unfold blockRun at hst
  rw [rmsNorm256_body] at hst
  simp only [exec_seq', Option.bind_eq_some_iff] at hst
  obtain ⟨s1, h1, s2, h2, s3, h3, s4, h4, s5, h5, h6⟩ := hst
  obtain ⟨-, -, -, rfl⟩ := exec_loadFr (V := rowVY 0 (Lin.const 256)) (B := ⟨"X", .f32, .input⟩)
    (F := ⟨1, 256, .f32, .blk 1 4⟩) rfl rfl h1
  obtain ⟨-, -, -, rfl⟩ := exec_loadFr (V := rowVY 1 []) (B := ⟨"W", .f32, .input⟩)
    (F := ⟨1, 256, .f32, .blk 1 4⟩) rfl rfl h2
  obtain ⟨F2, hF2, -, rfl⟩ := exec_map h3
  simp only [rmsNorm256, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hF2
  subst hF2
  obtain ⟨Fs, S, hFs, hS, hout4, hfr4⟩ := exec_reduceRows h4
  simp only [rmsNorm256, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hFs
  subst hFs
  simp only [upd_same] at hS
  cases hS
  obtain ⟨F4, hF4, -, rfl⟩ := exec_map h5
  simp only [rmsNorm256, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hF4
  subst hF4
  obtain ⟨T, hT, -, -, -, rfl⟩ := exec_store (V := rowVY 2 (Lin.const 256) (.tile .y 1))
    (B := ⟨"Y", .f32, .output⟩) (F := ⟨1, 256, .f32, .blk 1 4⟩) rfl rfl h6
  simp only [upd_same, Option.some.injEq] at hT
  subst hT
  have hout : s4.out = fun _ _ => none := by rw [hout4]; rfl
  simp only [eval_cy1, eval_zero, cvt_f32, hout]
  refine ⟨fun j hj => ?_, (logged_rowY L 2 by_ (.tile .y 1) hby _).2⟩
  rw [(logged_rowY L 2 by_ (.tile .y 1) hby _).1 j hj]
  congr 1
  simp only [cvt_f32, WordExpr.eval, WordUnOp.eval, WordBinOp.eval, opRead, List.getD_cons_zero,
    List.getD_cons_succ, hfr4, upd_ne _ _ (show (0 : Nat) ≠ 3 by decide),
    upd_ne _ _ (show (1 : Nat) ≠ 3 by decide), upd_same, Option.getD_some,
    upd_ne _ _ (show (0 : Nat) ≠ 2 by decide), upd_ne _ _ (show (1 : Nat) ≠ 2 by decide),
    upd_ne _ _ (show (0 : Nat) ≠ 1 by decide)]
  have h8 : Nat.log2 256 = 8 := Nat.log2_two_pow (n := 8)
  rw [h8]
  rw [loaded_rowY L 0 by_ (Lin.const 256) .full hby j hj _ _ (eval_cy1 _ _ _) (eval_zero _ _ _),
    loaded_rowY L 1 by_ [] .full hby j hj _ _ (eval_cy1 _ _ _) (eval_zero _ _ _), eval_const, eval_nil',
    Nat.mul_zero, Nat.zero_add, hX by_ j hby hj, hW j hj,
    bfly_fsum_congr0 _ (fun c => f32Mul (X by_ c) (X by_ c)) (fun c hc => by
      rw [loaded_rowY L 0 by_ (Lin.const 256) .full hby c hc _ _ (eval_cy1 _ _ _) (eval_zero _ _ _),
        eval_const, hX by_ c hby hc]) j hj]
  rfl

/-! ## Softmax -/

theorem softmax256_body :
    softmax256.«body» = .seq (.copy (.view 0 { cy := 1 } {}) (.fr 0))
      (.seq (.reduce 1 0 .fmax .rows (some 0))
      (.seq (.map 2 (.bin .fmul (.un .exp2 (.bin .fsub (.input 0) (.input 1)))
          (.un .rcp (.reduce .fsum (.un .exp2 (.bin .fsub (.input 0) (.input 1)))))) [.fr 0, .fr 1 .row])
        (.copy (.fr 2) (.view 1 { cy := 1 } {})))) := rfl

theorem bfly_fmax_congr (f g : Nat → Word) (h : ∀ c, c < 256 → f c = g c) (j : Nat) (hj : j < 256) :
    bfly RedOp.fmax.comb f 8 j = Tensor.rowAllReduce .fmax 8 (fun _ => g) 0 j := by
  rw [bfly_eq_butterflyTree_red]
  exact butterflyTree_congr_lt _ _ _ 8 (fun c hc => h c hc) j hj

set_option maxHeartbeats 1000000 in
/-- **Block semantics of `softmax256`**: block `(0, by)` writes row `by` of `Tensor.softmaxShift 8 X m`
with `m i _ = canonNaN (Tensor.rowAllReduce .fmax 8 X i 0)`, the in-kernel row maximum (lane-free:
the butterfly maximum with the canonical NaN). -/
theorem softmax256_block_spec [HwFp] (L : Launch) (X : Tensor.MatF32)
    (hX : ∀ i j, i < L.P 0 → j < 256 → L.G 0 (i * 256 + j) = X i j)
    (by_ : Nat) (hby : by_ < L.P 0) {st : BState} (hst : blockRun hwModel softmax256 L 0 by_ = some st) :
    (∀ j, j < 256 → st.out 1 (by_ * 256 + j) =
      some (Tensor.softmaxShift 8 X (fun i _ => canonNaN (Tensor.rowAllReduce .fmax 8 X i 0)) by_ j)) ∧
    (∀ b n, st.out b n ≠ none → b = 1 ∧ ∃ j, j < 256 ∧ n = by_ * 256 + j) := by
  unfold blockRun at hst
  rw [softmax256_body] at hst
  simp only [exec_seq', Option.bind_eq_some_iff] at hst
  obtain ⟨s1, h1, s2, h2, s3, h3, h4⟩ := hst
  obtain ⟨-, -, -, rfl⟩ := exec_loadFr (V := rowVY 0 (Lin.const 256)) (B := ⟨"X", .f32, .input⟩)
    (F := ⟨1, 256, .f32, .blk 1 4⟩) rfl rfl h1
  obtain ⟨Fs, S, hFs, hS, hout2, hfr2⟩ := exec_reduceRowsV h2
  simp only [softmax256, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hFs
  subst hFs
  simp only [upd_same] at hS
  cases hS
  obtain ⟨F2, hF2, -, rfl⟩ := exec_map h3
  simp only [softmax256, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hF2
  subst hF2
  obtain ⟨T, hT, -, -, -, rfl⟩ := exec_store (V := rowVY 1 (Lin.const 256) (.tile .y 1))
    (B := ⟨"Y", .f32, .output⟩) (F := ⟨1, 256, .f32, .blk 1 4⟩) rfl rfl h4
  simp only [upd_same, Option.some.injEq] at hT
  subst hT
  have hout : s2.out = fun _ _ => none := by rw [hout2]; rfl
  simp only [eval_cy1, eval_zero, cvt_f32, hout]
  refine ⟨fun j hj => ?_, (logged_rowY L 1 by_ (.tile .y 1) hby _).2⟩
  rw [(logged_rowY L 1 by_ (.tile .y 1) hby _).1 j hj]
  congr 1
  have h8 : Nat.log2 256 = 8 := Nat.log2_two_pow (n := 8)
  simp only [WordExpr.eval, WordUnOp.eval, WordBinOp.eval, opRead, List.getD_cons_zero,
    List.getD_cons_succ, hfr2, upd_same, upd_ne _ _ (show (0 : Nat) ≠ 1 by decide), Option.getD_some, h8,
    eval_cy1, eval_zero, cvt_f32, RedOp.finish,
    show max 1 8 = 8 from rfl]
  rw [loaded_rowY L 0 by_ (Lin.const 256) .full hby j hj by_ 0 rfl rfl, eval_const, hX by_ j hby hj,
    bfly_fmax_congr _ (X by_) (fun c hc => by
      rw [loaded_rowY L 0 by_ (Lin.const 256) .full hby c hc by_ 0 rfl rfl, eval_const, hX by_ c hby hc]) 0
      (by decide),
    wordButterfly_eq_butterflyTree,
    butterflyTree_congr_lt _ _
      (fun c => HwFp.exp2 (f32Sub (X by_ c) (canonNaN (Tensor.rowAllReduce .fmax 8 X by_ 0)))) 8
      (fun c hc => by
        rw [loaded_rowY L 0 by_ (Lin.const 256) .full hby c hc by_ 0 rfl rfl, eval_const, hX by_ c hby hc]
        try rw [bfly_fmax_congr _ (X by_) (fun c' hc' => by
            rw [loaded_rowY L 0 by_ (Lin.const 256) .full hby c' hc' by_ 0 rfl rfl, eval_const,
              hX by_ c' hby hc']) 0 (by decide)]
        rfl) j hj]
  simp only [Tensor.softmaxShift, Tensor.zipWith, wordRedOpToHReduceKind]
  rfl

/-! ## End-to-end theorems -/

theorem rmsNorm256_wellTyped : WellTyped rmsNorm256 :=
  (Prog.typeCheck_iff _).1 rmsNorm256_typeCheck

theorem softmax256_wellTyped : WellTyped softmax256 :=
  (Prog.typeCheck_iff _).1 softmax256_typeCheck

section Sound

variable [HwFp]

/-- **End-to-end theorem of the compiled `rmsNorm256`** (as written in `OpLean.Tile.Examples`)
against `Tensor.rmsNormW`: every complete in-flight run at block `(0, by)` writes row `by` of
`rmsNormW 8 X eps W` (eps = kernel scalar 0, `W` the broadcast weight row) into `Y` and leaves
every other HBM address unchanged. -/
theorem rmsNorm256_compile_sound (L : Launch) (X : Tensor.MatF32) (Wr : Nat → Word)
    (hX : ∀ i j, i < L.P 0 → j < 256 → L.G 0 (i * 256 + j) = X i j)
    (hW : ∀ j, j < 256 → L.G 1 j = Wr j)
    (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch rmsNorm256 (collectLins rmsNorm256) L sz K.hbm K.ptrs K.u32s)
    (hRL : RowLaunch rmsNorm256 L sz)
    (hka : TileKernargR rmsNorm256 K) (hbx : K.wgX = 0) (hby : K.wgY < L.P 0)
    (noteBytes : ByteArray) (stLaunch : BvWorkgroupState 4 32)
    (hLaunch : AbiLaunchAgree rmsNorm256Vk.emitted.userSgprPad rmsNorm256Vk.compiled.abi K.hbm K.kernarg
      (BitVec.ofNat 32 K.wgX) (BitVec.ofNat 32 K.wgY) (BitVec.ofNat 32 K.wgZ) stLaunch) :
    InflightSound 4 rmsNorm256Vk noteBytes stLaunch (fun h =>
      (∀ j, j < 256 → h (K.ptrs 2 + BitVec.ofNat 64 (4 * (K.wgY * 256 + j))) =
          Tensor.rmsNormW 8 X (fun _ _ => L.scalars 0) (fun _ c => Wr c) K.wgY j) ∧
      (∀ a, (∀ j, j < 256 → K.ptrs 2 + BitVec.ofNat 64 (4 * (K.wgY * 256 + j)) ≠ a) →
        h a = K.hbm a)) := by
  have hS := Prog.compileV_sound rmsNorm256 rmsNorm256Vk rmsNorm256Vk_compileV
    L (launchPre_of_noFacts _ rfl rfl L) sz K hI hRL hka
    (by show K.wgX < (Lin.const 1).eval L.P; rw [eval_const]; omega)
    (by show K.wgY < (prm 0).eval L.P; rw [prm0_eval]; exact hby) noteBytes stLaunch hLaunch
  refine InflightSound.mono (fun h hT => ?_) hS
  obtain ⟨st, hst, hout, hfr⟩ := hT
  rw [hbx] at hst
  obtain ⟨hval, hdom⟩ := rmsNorm256_block_spec L X Wr hX hW K.wgY hby hst
  refine ⟨fun j hj => hout _ _ _ (hval j hj), fun a ha => hfr a (fun b n hn => ?_)⟩
  obtain ⟨rfl, j, hj, rfl⟩ := hdom b n hn
  exact ha j hj

/-- **End-to-end theorem of the compiled `softmax256`** (as written in `OpLean.Tile.Examples`)
against `Tensor.softmaxShift` with the in-kernel row maximum
`canonNaN (Tensor.rowAllReduce .fmax 8 X i 0)` (lane-free). -/
theorem softmax256_compile_sound (L : Launch) (X : Tensor.MatF32)
    (hX : ∀ i j, i < L.P 0 → j < 256 → L.G 0 (i * 256 + j) = X i j)
    (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch softmax256 (collectLins softmax256) L sz K.hbm K.ptrs K.u32s)
    (hRL : RowLaunch softmax256 L sz)
    (hka : TileKernargR softmax256 K) (hbx : K.wgX = 0) (hby : K.wgY < L.P 0)
    (noteBytes : ByteArray) (stLaunch : BvWorkgroupState 4 32)
    (hLaunch : AbiLaunchAgree softmax256Vk.emitted.userSgprPad softmax256Vk.compiled.abi K.hbm K.kernarg
      (BitVec.ofNat 32 K.wgX) (BitVec.ofNat 32 K.wgY) (BitVec.ofNat 32 K.wgZ) stLaunch) :
    InflightSound 4 softmax256Vk noteBytes stLaunch (fun h =>
      (∀ j, j < 256 → h (K.ptrs 1 + BitVec.ofNat 64 (4 * (K.wgY * 256 + j))) =
          Tensor.softmaxShift 8 X (fun i _ => canonNaN (Tensor.rowAllReduce .fmax 8 X i 0)) K.wgY j) ∧
      (∀ a, (∀ j, j < 256 → K.ptrs 1 + BitVec.ofNat 64 (4 * (K.wgY * 256 + j)) ≠ a) →
        h a = K.hbm a)) := by
  have hC := Prog.compileV_sound softmax256 softmax256Vk softmax256Vk_compileV
    L (launchPre_of_noFacts _ rfl rfl L) sz K hI hRL hka
    (by show K.wgX < (Lin.const 1).eval L.P; rw [eval_const]; omega)
    (by show K.wgY < (prm 0).eval L.P; rw [prm0_eval]; exact hby) noteBytes stLaunch hLaunch
  refine InflightSound.mono (fun h hT => ?_) hC
  obtain ⟨st, hst, hout, hfr⟩ := hT
  rw [hbx] at hst
  obtain ⟨hval, hdom⟩ := softmax256_block_spec L X hX K.wgY hby hst
  refine ⟨fun j hj => hout _ _ _ (hval j hj), fun a ha => hfr a (fun b n hn => ?_)⟩
  obtain ⟨rfl, j, hj, rfl⟩ := hdom b n hn
  exact ha j hj

end Sound

end OpLean.TileLang
