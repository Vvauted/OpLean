/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.CompileExamplesRow

/-!
# Row programs against the tensor specifications (`OpLean.Tile.SpecRow`)

* `rmsNormRow256_block_spec` / `softmaxRow256_block_spec`: the tile semantics of block `bx` writes
  row `bx` of `Tensor.rmsNormW 8 X eps W` / `Tensor.softmaxShift 8 X S` and nothing else (every
  lane `j` uses its own butterfly view, as the specifications do).
* `rmsNormRow256_compile_sound` / `softmaxRow256_compile_sound`: **end-to-end theorems** — every
  complete in-flight run of the emitted binary at block `bx` writes exactly that row of the tensor
  specification into the output buffer and leaves every other HBM address unchanged.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

theorem exec_seq' [HwFp] (M : ElemModel) (p : Prog) (E : Env) (a b : Stmt) (st : BState) :
    exec M p E (.seq a b) st = (exec M p E a st).bind (exec M p E b) := rfl

/-- A row view of 256 columns. -/
def rowV (b : Nat) (own : Own := .full) : GView :=
  { buf := b, rows := prm 0, cols := Lin.const 256, rs := Lin.const 256, ownR := own }

theorem rowV_rowView (b : Nat) (own : Own) : rowViewB 8 (rowV b own) = true := by
  simp [rowViewB, rowV]

theorem rowV_rows (b : Nat) (own : Own) (P : Nat → Nat) : (rowV b own).rows.eval P = P 0 := by
  simp [rowV, prm, Lin.eval, Lin.param, wsum, Lin.wt]

theorem rowV_cols (b : Nat) (own : Own) (P : Nat → Nat) : (rowV b own).cols.eval P = 256 := by
  simp [rowV, Lin.eval, Lin.const, wsum, Lin.wt]

/-- The loaded row tile. -/
theorem loaded_row [HwFp] (L : Launch) (b bx : Nat) (own : Own) (hbx : bx < L.P 0) (j : Nat)
    (hj : j < 256) (r0 c0 : Nat) (hr0 : r0 = bx) (hc0 : c0 = 0) :
    repl 1 256 (fun i j =>
      (if (rowV b own).Inb L.P (r0 + i) (c0 + j) then
        L.G (rowV b own).buf ((rowV b own).elem L.P bx 0 (r0 + i) (c0 + j)) else 0)) 0 j =
      L.G b (bx * 256 + j) := by
  subst hr0 hc0
  have hin : (rowV b own).Inb L.P (r0 + 0) (0 + j) :=
    ⟨by rw [rowV_rows]; omega, by rw [rowV_cols]; omega⟩
  rw [repl_row _ _ _ (by decide)]
  rw [if_pos hin, elem_row (rowV_rowView b own)]
  simp [rowV]

/-- The logged row: hits and domain. -/
theorem logged_row [HwFp] (L : Launch) (b bx : Nat) (own : Own) (hbx : bx < L.P 0) (T : Tile) :
    (∀ j, j < 256 → logWrite (fun _ _ => none) (rowV b own) L.P bx 0 bx 0 1 256 T b (bx * 256 + j) =
        some (T 0 j)) ∧
      (∀ b' n, logWrite (fun _ _ => none) (rowV b own) L.P bx 0 bx 0 1 256 T b' n ≠ none →
        b' = b ∧ ∃ j, j < 256 ∧ n = bx * 256 + j) := by
  have hrv := rowV_rowView b own
  constructor
  · intro j hj
    have hh := (rowV b own).hit_elem L.P bx 0 bx 0 1 256 0 j (by omega) hj
      ⟨by simp only [rowV_rows]; omega, by simp only [rowV_cols]; omega⟩ (fun i j' hi hj' _ he => by
        rw [elem_row hrv, elem_row hrv] at he
        have : i = 0 := by omega
        subst this; simp only [Nat.add_zero, Nat.zero_add] at he; exact ⟨rfl, by omega⟩)
    rw [elem_row hrv, Nat.add_zero, Nat.zero_add] at hh
    simp only [logWrite, show (rowV b own).buf = b from rfl, if_true, hh]
  · intro b' n hn
    unfold logWrite at hn
    split at hn
    · rename_i hb
      split at hn
      · rename_i ij hh
        obtain ⟨h1, h2, -, h4⟩ := (rowV b own).hit_some L.P bx 0 bx 0 1 256 n ij hh
        rw [elem_row hrv] at h4
        exact ⟨hb, ij.2, h2, by have : ij.1 = 0 := by omega
                                rw [this] at h4; omega⟩
      · exact absurd rfl hn
    · exact absurd rfl hn

theorem bfly_fsum_congr (f g : Nat → Word) (h : ∀ c, c < 256 → f c = g c) (j : Nat) (hj : j < 256) :
    bfly (RedOp.word .fsum).comb f 8 j = butterflyTree .sum g 8 j := by
  rw [bfly_eq_wordButterfly, wordButterfly_eq_butterflyTree]
  exact butterflyTree_congr_lt _ _ _ 8 (fun c hc => h c hc) j hj

/-- The lane-free tile reduction against the per-lane tensor butterfly (`f32` sum: all lanes
agree, `bfly_fsum_lane_indep`). -/
theorem bfly_fsum_congr0 (f g : Nat → Word) (h : ∀ c, c < 256 → f c = g c) (j : Nat) (hj : j < 256) :
    (RedOp.word .fsum).finish (bfly (RedOp.word .fsum).comb f 8 0) = butterflyTree .sum g 8 j := by
  show bfly (RedOp.word .fsum).comb f 8 0 = _
  rw [← bfly_fsum_lane_indep f 8 j (by simpa using hj)]
  exact bfly_fsum_congr f g h j hj

/-! ## RMSNorm -/

theorem rmsNormRow256_body :
    rmsNormRow256.«body» = .seq (.copy (.view 0 { cx := 1 } {}) (.fr 0))
      (.seq (.copy (.view 1 { cx := 1 } {}) (.fr 1))
      (.seq (.map 2 (.bin .fmul (.input 0) (.input 0)) [.fr 0])
      (.seq (.reduce 3 2 (.word .fsum) .rows (some 0))
      (.seq (.map 4 (.bin .fmul (.bin .fmul (.input 0) (.un .rcp (.bin .fadd (.input 1) (.input 2))))
          (.input 3)) [.fr 0, .fr 3 .row, .scalar 0, .fr 1])
        (.copy (.fr 4) (.view 2 { cx := 1 } {})))))) := rfl

/-- **Block semantics of `rmsNormRow256`**: block `bx` writes row `bx` of `Tensor.rmsNormW`. -/
theorem rmsNormRow256_block_spec [HwFp] (L : Launch) (X Wt : Tensor.MatF32)
    (hX : ∀ i j, i < L.P 0 → j < 256 → L.G 0 (i * 256 + j) = X i j)
    (hWt : ∀ i j, i < L.P 0 → j < 256 → L.G 1 (i * 256 + j) = Wt i j)
    (bx : Nat) (hbx : bx < L.P 0) {st : BState} (hst : blockRun hwModel rmsNormRow256 L bx 0 = some st) :
    (∀ j, j < 256 → st.out 2 (bx * 256 + j) = some (Tensor.rmsNormW 8 X (fun _ _ => L.scalars 0) Wt bx j)) ∧
    (∀ b n, st.out b n ≠ none → b = 2 ∧ ∃ j, j < 256 ∧ n = bx * 256 + j) := by
  unfold blockRun at hst
  rw [rmsNormRow256_body] at hst
  simp only [exec_seq', Option.bind_eq_some_iff] at hst
  obtain ⟨s1, h1, s2, h2, s3, h3, s4, h4, s5, h5, h6⟩ := hst
  obtain ⟨-, -, -, rfl⟩ := exec_loadFr (V := rowV 0) (B := ⟨"X", .f32, .input⟩)
    (F := ⟨1, 256, .f32, .blk 1 8⟩) rfl rfl h1
  obtain ⟨-, -, -, rfl⟩ := exec_loadFr (V := rowV 1) (B := ⟨"W", .f32, .input⟩)
    (F := ⟨1, 256, .f32, .blk 1 8⟩) rfl rfl h2
  obtain ⟨F2, hF2, -, rfl⟩ := exec_map h3
  simp only [rmsNormRow256, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hF2
  subst hF2
  obtain ⟨Fs, S, hFs, hS, hout4, hfr4⟩ := exec_reduceRows h4
  simp only [rmsNormRow256, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hFs
  subst hFs
  simp only [upd_same] at hS
  cases hS
  obtain ⟨F4, hF4, -, rfl⟩ := exec_map h5
  simp only [rmsNormRow256, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hF4
  subst hF4
  obtain ⟨T, hT, -, -, -, rfl⟩ := exec_store (V := rowV 2 (.tile .x 1)) (B := ⟨"Y", .f32, .output⟩)
    (F := ⟨1, 256, .f32, .blk 1 8⟩) rfl rfl h6
  simp only [upd_same, Option.some.injEq] at hT
  subst hT
  have hout : s4.out = fun _ _ => none := by rw [hout4]; rfl
  simp only [eval_cx1, eval_zero, cvt_f32, hout]
  refine ⟨fun j hj => ?_, (logged_row L 2 bx (.tile .x 1) hbx _).2⟩
  rw [(logged_row L 2 bx (.tile .x 1) hbx _).1 j hj]
  congr 1
  simp only [cvt_f32, WordExpr.eval, WordUnOp.eval, WordBinOp.eval, opRead, List.getD_cons_zero,
    List.getD_cons_succ, hfr4, upd_ne _ _ (show (0 : Nat) ≠ 3 by decide),
    upd_ne _ _ (show (1 : Nat) ≠ 3 by decide), upd_same, Option.getD_some,
    upd_ne _ _ (show (0 : Nat) ≠ 2 by decide), upd_ne _ _ (show (1 : Nat) ≠ 2 by decide),
    upd_ne _ _ (show (0 : Nat) ≠ 1 by decide)]
  have h8 : Nat.log2 256 = 8 := Nat.log2_two_pow (n := 8)
  rw [h8]
  rw [loaded_row L 0 bx .full hbx j hj _ _ (eval_cx1 _ _ _) (eval_zero _ _ _),
    loaded_row L 1 bx .full hbx j hj _ _ (eval_cx1 _ _ _) (eval_zero _ _ _), hX bx j hbx hj, hWt bx j hbx hj,
    bfly_fsum_congr0 _ (fun c => f32Mul (X bx c) (X bx c)) (fun c hc => by
      rw [loaded_row L 0 bx .full hbx c hc _ _ (eval_cx1 _ _ _) (eval_zero _ _ _), hX bx c hbx hc]) j hj]
  rfl


/-! ## Softmax -/

theorem softmaxRow256_body :
    softmaxRow256.«body» = .seq (.copy (.view 0 { cx := 1 } {}) (.fr 0))
      (.seq (.copy (.view 1 { cx := 1 } {}) (.fr 1))
      (.seq (.map 2 (.bin .fmul (.un .exp2 (.bin .fsub (.input 0) (.input 1)))
          (.un .rcp (.reduce .fsum (.un .exp2 (.bin .fsub (.input 0) (.input 1)))))) [.fr 0, .fr 1])
        (.copy (.fr 2) (.view 2 { cx := 1 } {})))) := rfl

set_option maxHeartbeats 1000000 in
/-- **Block semantics of `softmaxRow256`**: block `bx` writes row `bx` of `Tensor.softmaxShift`. -/
theorem softmaxRow256_block_spec [HwFp] (L : Launch) (X S : Tensor.MatF32)
    (hX : ∀ i j, i < L.P 0 → j < 256 → L.G 0 (i * 256 + j) = X i j)
    (hS : ∀ i j, i < L.P 0 → j < 256 → L.G 1 (i * 256 + j) = S i j)
    (bx : Nat) (hbx : bx < L.P 0) {st : BState} (hst : blockRun hwModel softmaxRow256 L bx 0 = some st) :
    (∀ j, j < 256 → st.out 2 (bx * 256 + j) = some (Tensor.softmaxShift 8 X S bx j)) ∧
    (∀ b n, st.out b n ≠ none → b = 2 ∧ ∃ j, j < 256 ∧ n = bx * 256 + j) := by
  unfold blockRun at hst
  rw [softmaxRow256_body] at hst
  simp only [exec_seq', Option.bind_eq_some_iff] at hst
  obtain ⟨s1, h1, s2, h2, s3, h3, h4⟩ := hst
  obtain ⟨-, -, -, rfl⟩ := exec_loadFr (V := rowV 0) (B := ⟨"X", .f32, .input⟩)
    (F := ⟨1, 256, .f32, .blk 1 8⟩) rfl rfl h1
  obtain ⟨-, -, -, rfl⟩ := exec_loadFr (V := rowV 1) (B := ⟨"S", .f32, .input⟩)
    (F := ⟨1, 256, .f32, .blk 1 8⟩) rfl rfl h2
  obtain ⟨F2, hF2, -, rfl⟩ := exec_map h3
  simp only [softmaxRow256, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hF2
  subst hF2
  obtain ⟨T, hT, -, -, -, rfl⟩ := exec_store (V := rowV 2 (.tile .x 1)) (B := ⟨"Y", .f32, .output⟩)
    (F := ⟨1, 256, .f32, .blk 1 8⟩) rfl rfl h4
  simp only [upd_same, Option.some.injEq] at hT
  subst hT
  simp only [eval_cx1, eval_zero, cvt_f32, show BState.init.out = (fun _ _ => none) from rfl]
  refine ⟨fun j hj => ?_, (logged_row L 2 bx (.tile .x 1) hbx _).2⟩
  rw [(logged_row L 2 bx (.tile .x 1) hbx _).1 j hj]
  congr 1
  have h8 : Nat.log2 256 = 8 := Nat.log2_two_pow (n := 8)
  simp only [WordExpr.eval, WordUnOp.eval, WordBinOp.eval, opRead, List.getD_cons_zero,
    List.getD_cons_succ, upd_same, upd_ne _ _ (show (0 : Nat) ≠ 1 by decide), Option.getD_some, h8,
    show max 1 8 = 8 from rfl]
  rw [loaded_row L 0 bx .full hbx j hj bx 0 rfl rfl,
    loaded_row L 1 bx .full hbx j hj bx 0 rfl rfl, hX bx j hbx hj, hS bx j hbx hj,
    wordButterfly_eq_butterflyTree,
    butterflyTree_congr_lt _ _ (fun c => HwFp.exp2 (f32Sub (X bx c) (S bx c))) 8 (fun c hc => by
      rw [loaded_row L 0 bx .full hbx c hc bx 0 rfl rfl,
        loaded_row L 1 bx .full hbx c hc bx 0 rfl rfl, hX bx c hbx hc,
        hS bx c hbx hc]) j hj]
  simp only [Tensor.softmaxShift, Tensor.zipWith, wordRedOpToHReduceKind]
  rfl

/-! ## End-to-end theorems -/

theorem rmsNormRow256_wellTyped : WellTyped rmsNormRow256 :=
  (Prog.typeCheck_iff _).1 rmsNormRow256_typeCheck

theorem softmaxRow256_wellTyped : WellTyped softmaxRow256 :=
  (Prog.typeCheck_iff _).1 softmaxRow256_typeCheck

theorem prm0_eval (P : Nat → Nat) : (prm 0).eval P = P 0 := by
  simp [prm, Lin.eval, Lin.param, wsum, Lin.wt]

section Sound

variable [HwFp]

/-- **End-to-end theorem of the compiled RMSNorm row kernel** against `Tensor.rmsNormW`: every
complete in-flight run at block `bx` writes row `bx` of `rmsNormW 8 X eps W` (eps = kernel scalar
0, broadcast) into `Y` and leaves every other HBM address unchanged. -/
theorem rmsNormRow256_compile_sound (L : Launch) (X Wt : Tensor.MatF32)
    (hX : ∀ i j, i < L.P 0 → j < 256 → L.G 0 (i * 256 + j) = X i j)
    (hWt : ∀ i j, i < L.P 0 → j < 256 → L.G 1 (i * 256 + j) = Wt i j)
    (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch rmsNormRow256 (collectLins rmsNormRow256) L sz K.hbm K.ptrs K.u32s)
    (hka : TileKernargR rmsNormRow256 K) (hbx : K.wgX < L.P 0) (hby : K.wgY = 0)
    (noteBytes : ByteArray) (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree rmsNormRowVk.emitted.userSgprPad rmsNormRowVk.compiled.abi K.hbm K.kernarg
      (BitVec.ofNat 32 K.wgX) (BitVec.ofNat 32 K.wgY) (BitVec.ofNat 32 K.wgZ) stLaunch) :
    InflightSound 8 rmsNormRowVk noteBytes stLaunch (fun h =>
      (∀ j, j < 256 → h (K.ptrs 2 + BitVec.ofNat 64 (4 * (K.wgX * 256 + j))) =
          Tensor.rmsNormW 8 X (fun _ _ => L.scalars 0) Wt K.wgX j) ∧
      (∀ a, (∀ j, j < 256 → K.ptrs 2 + BitVec.ofNat 64 (4 * (K.wgX * 256 + j)) ≠ a) →
        h a = K.hbm a)) := by
  have hS := Prog.compileR_sound rmsNormRow256 rmsNormRowVk rmsNormRowVk_compileR
    L (launchPre_of_noFacts _ rfl rfl L) sz K hI hka (by show K.wgX < (prm 0).eval L.P; rw [prm0_eval]; exact hbx)
    (by show K.wgY < (Lin.const 1).eval L.P; rw [eval_const]; omega) noteBytes stLaunch hLaunch
  refine InflightSound.mono (fun h hT => ?_) hS
  obtain ⟨st, hst, hout, hfr⟩ := hT
  rw [hby] at hst
  obtain ⟨hval, hdom⟩ := rmsNormRow256_block_spec L X Wt hX hWt K.wgX hbx hst
  refine ⟨fun j hj => hout _ _ _ (hval j hj), fun a ha => hfr a (fun b n hn => ?_)⟩
  obtain ⟨rfl, j, hj, rfl⟩ := hdom b n hn
  exact ha j hj

/-- **End-to-end theorem of the compiled softmax row kernel** against `Tensor.softmaxShift`. -/
theorem softmaxRow256_compile_sound (L : Launch) (X S : Tensor.MatF32)
    (hX : ∀ i j, i < L.P 0 → j < 256 → L.G 0 (i * 256 + j) = X i j)
    (hS : ∀ i j, i < L.P 0 → j < 256 → L.G 1 (i * 256 + j) = S i j)
    (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch softmaxRow256 (collectLins softmaxRow256) L sz K.hbm K.ptrs K.u32s)
    (hka : TileKernargR softmaxRow256 K) (hbx : K.wgX < L.P 0) (hby : K.wgY = 0)
    (noteBytes : ByteArray) (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree softmaxRowVk.emitted.userSgprPad softmaxRowVk.compiled.abi K.hbm K.kernarg
      (BitVec.ofNat 32 K.wgX) (BitVec.ofNat 32 K.wgY) (BitVec.ofNat 32 K.wgZ) stLaunch) :
    InflightSound 8 softmaxRowVk noteBytes stLaunch (fun h =>
      (∀ j, j < 256 → h (K.ptrs 2 + BitVec.ofNat 64 (4 * (K.wgX * 256 + j))) =
          Tensor.softmaxShift 8 X S K.wgX j) ∧
      (∀ a, (∀ j, j < 256 → K.ptrs 2 + BitVec.ofNat 64 (4 * (K.wgX * 256 + j)) ≠ a) →
        h a = K.hbm a)) := by
  have hC := Prog.compileR_sound softmaxRow256 softmaxRowVk softmaxRowVk_compileR
    L (launchPre_of_noFacts _ rfl rfl L) sz K hI hka (by show K.wgX < (prm 0).eval L.P; rw [prm0_eval]; exact hbx)
    (by show K.wgY < (Lin.const 1).eval L.P; rw [eval_const]; omega) noteBytes stLaunch hLaunch
  refine InflightSound.mono (fun h hT => ?_) hC
  obtain ⟨st, hst, hout, hfr⟩ := hT
  rw [hby] at hst
  obtain ⟨hval, hdom⟩ := softmaxRow256_block_spec L X S hX hS K.wgX hbx hst
  refine ⟨fun j hj => hout _ _ _ (hval j hj), fun a ha => hfr a (fun b n hn => ?_)⟩
  obtain ⟨rfl, j, hj, rfl⟩ := hdom b n hn
  exact ha j hj

end Sound

end OpLean.TileLang
