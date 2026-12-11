/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabVecStmt

/-!
# Vector-row elaboration: correctness at the IR level (`OpLean.Tile.ElabVecCorrect`)

`elabV_correct`: for every well-typed program elaborated by `Prog.elabV` and every block of the
grid, the tile semantics of the block runs (`blockRun`), the IR interpreter runs the kernel body
(prologue of constants and scalars, the constant `1.0`, the elaborated body), and the IR's final
HBM holds exactly the block's write log at the output elements and the launch HBM elsewhere.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

theorem elabV_inv {p : Prog} {hk : HKernel} (he : p.elabV = some hk) :
    vOk p = true ∧ ∃ bd, vStmt p p.«body».rScalars p.«body» = some bd ∧
      hk = vKernel p p.«body».rScalars bd := by
  unfold Prog.elabV at he
  split at he
  · rename_i hok
    simp only [Option.map_eq_some_iff] at he
    obtain ⟨bd, hbd, rfl⟩ := he
    exact ⟨hok, bd, hbd, rfl⟩
  · cases he

section Pro

variable [HwFp] {p : Prog}

theorem run_vbcasts (hk : HKernel) (hNW : 2 ≤ p.waves) (nL : Nat) :
    ∀ k, vcR p k ≤ 40 → ∀ t : TState p.waves,
      ∃ t', HStmt.run hk p.waves (seqN (fun q => rBcast (vcR p q) (nL + q)) k) t = some t' ∧
        t'.hbm = t.hbm ∧ t'.wgX = t.wgX ∧ t'.wgY = t.wgY ∧ t'.ptrs = t.ptrs ∧ t'.u32s = t.u32s ∧
        (∀ w l i, i < sReg (vcR p 0) → t'.regs w l i = t.regs w l i) ∧
        ∀ q, q < k → ∀ w l, t'.regs w l (sReg (vcR p q)) = t.u32s (nL + q)
  | 0, _, t => ⟨t, rfl, rfl, rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl,
      fun _ h => absurd h (Nat.not_lt_zero _)⟩
  | k + 1, hk40, t => by
      obtain ⟨t1, e1, h1, h2, h3, h4, h5, h6, h7⟩ :=
        run_vbcasts hk hNW nL k (by simp only [vcR] at hk40 ⊢; omega) t
      have em := run_mapElemMov hk hNW (r := vcR p k) (by simp only [vcR] at hk40 ⊢; omega)
        (.u32Param (nL + k)) t1
      have er0 : HStmt.run hk p.waves (seqN (fun q => rBcast (vcR p q) (nL + q)) (k + 1)) t =
          HStmt.run hk p.waves (.tileMapElem (.vec (vcR p k)) .mov (.u32Param (nL + k))
            (.u32Param (nL + k))) t1 := by
        rw [run_seqN_succ, e1, Option.bind_some]; rfl
      refine ⟨_, er0.trans em, h1, h2, h3, h4, h5, fun w l i hi => ?_, fun q hq w l => ?_⟩
      · dsimp only
        rw [setSReg_ne _ _ _ _ (by simp only [vcR, sReg] at hi ⊢; omega)]
        exact h6 w l i hi
      · dsimp only
        by_cases hqk : q = k
        · subst hqk
          rw [setSReg_same]
          simp only [evalHTileSrc, TState.toMat, h5]
        · rw [setSReg_ne _ _ _ _ (sReg_ne (by simp only [vcR]; omega))]
          exact h7 q (by omega) w l

/-- A chain of `n` doublings of tile register `d`. -/
theorem run_doubles (hk : HKernel) (hNW : 2 ≤ p.waves) (d : Nat) (c : BitVec 32) :
    ∀ (n : Nat) (t : TState p.waves), (∀ w l, t.regs w l (sReg d) = c) →
      ∃ t', HStmt.run hk p.waves (seqN (fun _ => .tileMap (.vec d) .add [.vec d, .vec d] 0) n) t =
          some t' ∧ t'.hbm = t.hbm ∧ t'.wgX = t.wgX ∧ t'.wgY = t.wgY ∧ t'.ptrs = t.ptrs ∧
          t'.u32s = t.u32s ∧ (∀ w l i, i ≠ sReg d → t'.regs w l i = t.regs w l i) ∧
          ∀ w l, t'.regs w l (sReg d) = c * BitVec.ofNat 32 (2 ^ n)
  | 0, t, h => ⟨t, rfl, rfl, rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl, fun w l => by
      rw [h w l]; simp⟩
  | n + 1, t, h => by
      obtain ⟨t1, e1, h1, h2, h3, h4, h5, h6, h7⟩ := run_doubles hk hNW d c n t h
      have em := run_tileMap hk hNW d .add [.vec d, .vec d] 0 t1
      have er0 : HStmt.run hk p.waves (seqN (fun _ => .tileMap (.vec d) .add [.vec d, .vec d] 0) (n + 1)) t =
          HStmt.run hk p.waves (.tileMap (.vec d) .add [.vec d, .vec d] 0) t1 := by
        rw [run_seqN_succ, e1, Option.bind_some]
      refine ⟨_, er0.trans em, h1, h2, h3, h4, h5, fun w l i hi => ?_, fun w l => ?_⟩
      · dsimp only
        rw [setSReg_ne _ _ _ _ hi]; exact h6 w l i hi
      · dsimp only
        rw [setSReg_same]
        simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, List.getElem?_nil,
          Option.getD_some, Option.getD_none, TState.tregs, TileReg.vec, h7]
        show c * BitVec.ofNat 32 (2 ^ n) + c * BitVec.ofNat 32 (2 ^ n) = _
        rw [← BitVec.mul_add, ← BitVec.ofNat_add, pow_succ, Nat.mul_two]

theorem evalHMapWord_add (x y z : BitVec 32) : evalHMapWord .add x y z = x + y := rfl

/-- **The constant `1.0`**: `vOne` leaves `1.0 = natToF32Bits 1` in `voR` from `-∞` in `vnR`,
writing only `voR` and `vaR`. -/
theorem run_vOne (hk : HKernel) (hNW : 2 ≤ p.waves) (t : TState p.waves)
    (hn : ∀ w l, t.regs w l (sReg (vnR p)) = 0xFF800000#32) :
    ∃ t', HStmt.run hk p.waves (vOne p) t = some t' ∧ t'.hbm = t.hbm ∧ t'.wgX = t.wgX ∧
      t'.wgY = t.wgY ∧ t'.ptrs = t.ptrs ∧ t'.u32s = t.u32s ∧
      (∀ w l i, i ≠ sReg (voR p) → i ≠ sReg (vaR p) → t'.regs w l i = t.regs w l i) ∧
      ∀ w l, t'.regs w l (sReg (voR p)) = natToF32Bits 1 := by
  have hoa : sReg (voR p) ≠ sReg (vaR p) := sReg_ne (by simp only [voR, vaR]; omega)
  have hno : sReg (vnR p) ≠ sReg (voR p) := sReg_ne (by simp only [vnR, voR]; omega)
  have hna : sReg (vnR p) ≠ sReg (vaR p) := sReg_ne (by simp only [vnR, vaR]; omega)
  -- a := -∞
  let t1 : TState p.waves := { t with regs := setSReg t.regs (voR p) (fun w l =>
    evalHMapWord .mov (t.regs w l (sReg (vnR p))) (t.regs w l (sReg (vnR p))) (t.regs w l (sReg (vnR p)))) }
  have e1 : HStmt.run hk p.waves (.tileMap (.vec (voR p)) .mov [.vec (vnR p)] 0) t = some t1 := by
    rw [run_tileMap hk hNW]; rfl
  -- d := -∞ + -∞
  let t2 : TState p.waves := { t1 with regs := setSReg t1.regs (vaR p) (fun w l =>
    evalHMapWord .add (t1.regs w l (sReg (vnR p))) (t1.regs w l (sReg (vnR p))) (t1.regs w l (sReg (vnR p)))) }
  have e2 : HStmt.run hk p.waves (.tileMap (.vec (vaR p)) .add [.vec (vnR p), .vec (vnR p)] 0) t1 = some t2 := by
    rw [run_tileMap hk hNW]; rfl
  have h1n : ∀ w l, t1.regs w l (sReg (vnR p)) = 0xFF800000#32 := fun w l => by
    simp only [t1]; rw [setSReg_ne _ _ _ _ hno]; exact hn w l
  have h1o : ∀ w l, t1.regs w l (sReg (voR p)) = 0xFF800000#32 := fun w l => by
    simp only [t1]; rw [setSReg_same]; exact hn w l
  have h2a : ∀ w l, t2.regs w l (sReg (vaR p)) = 0xFF800000#32 + 0xFF800000#32 := fun w l => by
    simp only [t2]; rw [setSReg_same, h1n w l]; rfl
  obtain ⟨t3, e3, g1, g2, g3, g4, g5, g6, g7⟩ := run_doubles hk hNW (vaR p) _ 6 t2 h2a
  have h3o : ∀ w l, t3.regs w l (sReg (voR p)) = 0xFF800000#32 := fun w l => by
    rw [g6 w l _ hoa]; simp only [t2]; rw [setSReg_ne _ _ _ _ hoa]; exact h1o w l
  -- a := a + d ; d := d + d ; a := a + d
  let D : BitVec 32 := (0xFF800000#32 + 0xFF800000#32) * BitVec.ofNat 32 (2 ^ 6)
  let t4 : TState p.waves := { t3 with regs := setSReg t3.regs (voR p) (fun w l =>
    evalHMapWord .add (t3.regs w l (sReg (voR p))) (t3.regs w l (sReg (vaR p))) (t3.regs w l (sReg (vaR p)))) }
  have e4 : HStmt.run hk p.waves (.tileMap (.vec (voR p)) .add [.vec (voR p), .vec (vaR p)] 0) t3 = some t4 := by
    rw [run_tileMap hk hNW]; rfl
  have h4o : ∀ w l, t4.regs w l (sReg (voR p)) = 0xFF800000#32 + D := fun w l => by
    simp only [t4]; rw [setSReg_same, evalHMapWord_add, h3o w l, g7 w l]
  have h4a : ∀ w l, t4.regs w l (sReg (vaR p)) = D := fun w l => by
    simp only [t4]; rw [setSReg_ne _ _ _ _ hoa.symm, g7 w l]
  let t5 : TState p.waves := { t4 with regs := setSReg t4.regs (vaR p) (fun w l =>
    evalHMapWord .add (t4.regs w l (sReg (vaR p))) (t4.regs w l (sReg (vaR p))) (t4.regs w l (sReg (vaR p)))) }
  have e5 : HStmt.run hk p.waves (.tileMap (.vec (vaR p)) .add [.vec (vaR p), .vec (vaR p)] 0) t4 = some t5 := by
    rw [run_tileMap hk hNW]; rfl
  have h5o : ∀ w l, t5.regs w l (sReg (voR p)) = 0xFF800000#32 + D := fun w l => by
    simp only [t5]; rw [setSReg_ne _ _ _ _ hoa, h4o w l]
  have h5a : ∀ w l, t5.regs w l (sReg (vaR p)) = D + D := fun w l => by
    simp only [t5]; rw [setSReg_same, evalHMapWord_add, h4a w l]
  let t6 : TState p.waves := { t5 with regs := setSReg t5.regs (voR p) (fun w l =>
    evalHMapWord .add (t5.regs w l (sReg (voR p))) (t5.regs w l (sReg (vaR p))) (t5.regs w l (sReg (vaR p)))) }
  have e6 : HStmt.run hk p.waves (.tileMap (.vec (voR p)) .add [.vec (voR p), .vec (vaR p)] 0) t5 = some t6 := by
    rw [run_tileMap hk hNW]; rfl
  refine ⟨t6, ?_, g1, g2, g3, g4, g5, fun w l i hi ha => ?_, fun w l => ?_⟩
  · unfold vOne
    rw [run_seq, e1, Option.bind_some, run_seq, e2, Option.bind_some, run_seq, e3, Option.bind_some,
      run_seq, e4, Option.bind_some, run_seq, e5, Option.bind_some, e6]
  · simp only [t6, t5, t4]
    rw [setSReg_ne _ _ _ _ hi, setSReg_ne _ _ _ _ ha, setSReg_ne _ _ _ _ hi, g6 w l i ha]
    simp only [t2, t1]
    rw [setSReg_ne _ _ _ _ ha, setSReg_ne _ _ _ _ hi]
  · simp only [t6]
    rw [setSReg_same, evalHMapWord_add, h5o w l, h5a w l]
    decide

end Pro

/-- **Correctness of the vector-row elaboration at the IR level (per block).** -/
theorem elabV_correct [HwFp] (p : Prog) (hk : HKernel) (he : p.elabV = some hk) (hW : WellTyped p)
    (L : Launch) (hL : LaunchPre p L) (bx by_ : Nat) (hbx : bx < p.gridX.eval L.P)
    (hby : by_ < p.gridY.eval L.P) (sz : Nat → Nat) (hbm0 : BitVec 64 → BitVec 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hI : IRLaunch p (collectLins p) L sz hbm0 ptrs u32s) (hRL : RowLaunch p L sz) (wgZ : Nat) :
    ∃ st t, blockRun hwModel p L bx by_ = some st ∧
      hk.body.run hk p.waves (TState.init hk p.waves hbm0 ptrs u32s bx by_ wgZ) = some t ∧
      (∀ b n w, st.out b n = some w → t.hbm (addr4 ptrs b n) = w) ∧
      (∀ a, (∀ b n, st.out b n ≠ none → addr4 ptrs b n ≠ a) → t.hbm a = hbm0 a) ∧
      (∀ b n, st.out b n ≠ none → (∃ B, p.bufs[b]? = some B ∧ B.role = .output ∧ B.dt = .f32) ∧
        n < sz b) := by
  obtain ⟨hok, bd, hbd, rfl⟩ := elabV_inv he
  have hO := vOk_spec hok
  obtain ⟨st, hst, -⟩ := block_total hwModel p L hW hL bx by_ hbx hby
  let E : Env := ⟨L, bx, by_⟩
  let hk := vKernel p p.«body».rScalars bd
  let t0 : TState p.waves := TState.init hk p.waves hbm0 ptrs u32s bx by_ wgZ
  have hz40 : vzR p < 40 := by have := hO.regs; simp only [vtR] at *; omega
  have hn40 : vnR p < 40 := by have := hO.regs; simp only [vnR, vtR] at *; omega
  let t1 : TState p.waves := { t0 with regs := setSReg t0.regs (vzR p) fun _ _ => 0#32 }
  let t2 : TState p.waves :=
    { t1 with regs := setSReg t1.regs (vnR p) fun w l => evalHTileSrc t1.toMat w l 0 .negInf }
  have e1 : HStmt.run hk p.waves (.tileZero (.vec (vzR p))) t0 = some t1 :=
    run_tileZero hk hO.nw hz40 t0
  have e2 : HStmt.run hk p.waves (rNegInf (vnR p)) t1 = some t2 :=
    run_mapElemMov hk hO.nw hn40 .negInf t1
  obtain ⟨t3, e3, g1, g2, g3, g4, g5, g6, g7⟩ := run_vbcasts hk hO.nw (collectLins p).length
    p.«body».rScalars (by have := hO.regs; simp only [vcR, vtR] at *; omega) t2
  have h3n : ∀ w l, t3.regs w l (sReg (vnR p)) = 0xFF800000#32 := fun w l => by
    rw [g6 w l _ (sReg_lt (by simp only [vnR, vcR]; omega))]
    simp [t2, setSReg, evalHTileSrc]
  obtain ⟨t4, e4, f1, f2, f3, f4, f5, f6, f7⟩ := run_vOne hk hO.nw t3 h3n
  have hR0 : RepV p E sz hbm0 ptrs u32s BState.init t4 :=
    { hwgY := f3.trans g3, hptrs := f4.trans g4, hu32s := f5.trans g5
      frags := fun _ _ _ h => by cases h
      outOk := fun _ _ h => absurd rfl h
      out := fun _ _ _ h => by cases h
      frame := fun _ _ => by rw [f1, g1]; rfl
      zero := fun w l => by
        rw [f6 w l _ (sReg_ne (by simp only [vzR, voR]; omega)) (sReg_ne (by simp only [vzR, vaR]; omega)),
          g6 w l _ (sReg_lt (by simp only [vzR, vcR]; omega))]
        simp [t2, t1, setSReg, sReg, vzR, vnR]
      negInf := fun w l => by
        rw [f6 w l _ (sReg_ne (by simp only [vnR, voR]; omega)) (sReg_ne (by simp only [vnR, vaR]; omega))]
        exact h3n w l
      one := f7
      scal := fun q hq w l => by
        rw [f6 w l _ (sReg_ne (by simp only [vcR, voR]; omega)) (sReg_ne (by simp only [vcR, vaR]; omega)),
          g7 q hq w l]
        exact (hI.scalars q) }
  obtain ⟨t5, e5, hR5⟩ := vStmt_sim (E := E) hI hRL hk hO p.«body» bd BState.init st t4 hbd
    hst hR0
  have epro : HStmt.run hk p.waves (vPro p (collectLins p).length p.«body».rScalars) t0 = some t3 := by
    unfold vPro
    rw [run_seq, e1, Option.bind_some, run_seq, e2, Option.bind_some, e3]
  refine ⟨st, t5, hst, ?_, fun b n w hw => hR5.out b n w hw, fun a ha => hR5.frame a ha,
    fun b n hn => hR5.outOk b n hn⟩
  show HStmt.run hk p.waves (.parGrid p.name [.param "GX", .param "GY"] p.waves
    (.seq (vPro p (collectLins p).length p.«body».rScalars)
      (.seq .syncThreads (.seq (vOne p) (.seq .syncThreads bd))))) t0 = _
  rw [show HStmt.run hk p.waves (.parGrid p.name [.param "GX", .param "GY"] p.waves
    (.seq (vPro p (collectLins p).length p.«body».rScalars)
      (.seq .syncThreads (.seq (vOne p) (.seq .syncThreads bd))))) t0 =
    HStmt.run hk p.waves (.seq (vPro p (collectLins p).length p.«body».rScalars)
      (.seq .syncThreads (.seq (vOne p) (.seq .syncThreads bd)))) t0 from rfl, run_seq, epro,
    Option.bind_some, run_seq]
  show (some t3).bind _ = _
  rw [Option.bind_some, run_seq, e4, Option.bind_some, run_seq]
  show (some t4).bind (HStmt.run hk p.waves bd) = _
  rw [Option.bind_some, e5]

end OpLean.TileLang
