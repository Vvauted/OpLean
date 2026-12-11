/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabRowStmt

/-!
# Row elaboration: block-level correctness (`OpLean.Tile.ElabRowCorrect`)

`elabR_correct`: for a well-typed row program whose elaboration succeeds, every launch meeting
the launch precondition, every IR launch representing it and every block of the grid, the tile
semantics runs the block, the IR interpreter runs the elaborated kernel body (prologue, barrier,
body) and the final HBM holds exactly the block's write log at the output addresses and the launch
HBM elsewhere — the statement of `elab_correct` for the row fragment.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-- Facts of `rOk`. -/
structure ROk (p : Prog) : Prop where
  nw : 2 ≤ p.waves
  nwLe : p.waves ≤ 16
  pw2 : 2 ^ Nat.log2 p.waves = p.waves
  regs : tR p p.«body».rScalars ≤ 40
  nlins : (collectLins p).length ≤ 16
  bufs : 0 < p.bufs.length
  f32 : ∀ (b : Nat) (B : GBuf), p.bufs[b]? = some B → B.dt = .f32
  views : ∀ b, b < p.bufs.length → ∃ V ∈ p.views, V.buf = b ∧ rowViewB p.waves V = true ∧
    Lin.Le p.gridX V.rows

theorem rOk_spec {p : Prog} (h : rOk p = true) : ROk p := by
  simp only [rOk, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    List.any_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩ := h
  refine ⟨h1, h2, h3, h4, h5, h6, fun b B hB => ?_, fun b hb => ?_⟩
  · exact h7 B (List.mem_of_getElem? hB)
  · obtain ⟨V, hV, hc⟩ := h8 b hb
    exact ⟨V, hV, hc.1.1, hc.1.2, (Lin.leB_iff _ _).1 hc.2⟩

theorem elabR_inv {p : Prog} {hk : HKernel} (he : p.elabR = some hk) :
    rOk p = true ∧ ∃ bd, rStmt p p.«body».rScalars p.«body» = some bd ∧
      hk = rKernel p p.«body».rScalars bd := by
  unfold Prog.elabR at he
  split at he
  · rename_i hok
    simp only [Option.map_eq_some_iff] at he
    obtain ⟨bd, hbd, rfl⟩ := he
    exact ⟨hok, bd, hbd, rfl⟩
  · cases he

section Pro

variable [HwFp] {p : Prog}

theorem run_bcasts (hk : HKernel) (hNW : 2 ≤ p.waves) (nL : Nat) :
    ∀ k, cR p k ≤ 40 → ∀ t : TState p.waves,
      ∃ t', HStmt.run hk p.waves (seqN (fun q => rBcast (cR p q) (nL + q)) k) t = some t' ∧
        t'.hbm = t.hbm ∧ t'.wgX = t.wgX ∧ t'.ptrs = t.ptrs ∧ t'.u32s = t.u32s ∧
        (∀ w l i, i < sReg (cR p 0) → t'.regs w l i = t.regs w l i) ∧
        ∀ q, q < k → ∀ w l, t'.regs w l (sReg (cR p q)) = t.u32s (nL + q)
  | 0, _, t => ⟨t, rfl, rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl, fun _ h => absurd h (Nat.not_lt_zero _)⟩
  | k + 1, hk40, t => by
      obtain ⟨t1, e1, h1, h2, h3, h4, h5, h6⟩ := run_bcasts hk hNW nL k (by simp only [cR] at hk40 ⊢; omega) t
      refine ⟨_, by rw [show seqN (fun q => rBcast (cR p q) (nL + q)) (k + 1) =
          .seq (seqN (fun q => rBcast (cR p q) (nL + q)) k) (rBcast (cR p k) (nL + k)) from rfl,
          run_seq, e1, Option.bind_some, rBcast,
          run_mapElemMov hk hNW (by simp only [cR] at hk40 ⊢; omega)],
        ?_, ?_, ?_, ?_, ?_, ?_⟩
      · exact h1
      · exact h2
      · exact h3
      · exact h4
      · intro w l i hi
        dsimp only
        rw [setSReg_ne _ _ _ _ (by simp only [cR, sReg] at hi ⊢; omega)]
        exact h5 w l i hi
      · intro q hq w l
        dsimp only
        by_cases hqk : q = k
        · subst hqk
          rw [setSReg_same]
          simp only [evalHTileSrc, TState.toMat, h4]
        · rw [setSReg_ne _ _ _ _ (sReg_ne (by simp only [cR]; omega))]
          exact h6 q (by omega) w l

end Pro

/-- **Correctness of the row elaboration at the IR level (per block).** -/
theorem elabR_correct [HwFp] (p : Prog) (hk : HKernel) (he : p.elabR = some hk) (hW : WellTyped p)
    (L : Launch) (hL : LaunchPre p L) (bx by_ : Nat) (hbx : bx < p.gridX.eval L.P)
    (hby : by_ < p.gridY.eval L.P) (sz : Nat → Nat) (hbm0 : BitVec 64 → BitVec 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hI : IRLaunch p (collectLins p) L sz hbm0 ptrs u32s) (wgZ : Nat) :
    ∃ st t, blockRun hwModel p L bx by_ = some st ∧
      hk.body.run hk p.waves (TState.init hk p.waves hbm0 ptrs u32s bx by_ wgZ) = some t ∧
      (∀ b n w, st.out b n = some w → t.hbm (addr4 ptrs b n) = w) ∧
      (∀ a, (∀ b n, st.out b n ≠ none → addr4 ptrs b n ≠ a) → t.hbm a = hbm0 a) ∧
      (∀ b n, st.out b n ≠ none → (∃ B, p.bufs[b]? = some B ∧ B.role = .output ∧ B.dt = .f32) ∧
        n < sz b) := by
  obtain ⟨hok, bd, hbd, rfl⟩ := elabR_inv he
  have hO := rOk_spec hok
  have hpow := rStg_pow hO.pw2
  have h1 := rStg_pos hO.pw2
  obtain ⟨st, hst, -⟩ := block_total hwModel p L hW hL bx by_ hbx hby
  let E : Env := ⟨L, bx, by_⟩
  let hk := rKernel p p.«body».rScalars bd
  let t0 : TState p.waves := TState.init hk p.waves hbm0 ptrs u32s bx by_ wgZ
  have hz40 : zR p < 40 := by have := hO.regs; simp only [zR, tR] at *; omega
  have hn40 : nR p < 40 := by have := hO.regs; simp only [nR, tR] at *; omega
  let t1 : TState p.waves := { t0 with regs := setSReg t0.regs (zR p) fun _ _ => 0#32 }
  let t2 : TState p.waves :=
    { t1 with regs := setSReg t1.regs (nR p) fun w l => evalHTileSrc t1.toMat w l 0 .negInf }
  have e1 : HStmt.run hk p.waves (.tileZero (.vec (zR p))) t0 = some t1 :=
    run_tileZero hk hO.nw hz40 t0
  have e2 : HStmt.run hk p.waves (rNegInf (nR p)) t1 = some t2 :=
    run_mapElemMov hk hO.nw hn40 .negInf t1
  obtain ⟨t3, e3, g1, g2, g3, g4, g5, g6⟩ := run_bcasts hk hO.nw (collectLins p).length
    p.«body».rScalars (by have := hO.regs; simp only [cR, tR] at *; omega) t2
  have hR0 : RepR p E sz hbm0 ptrs u32s BState.init t3 :=
    { hwgX := g2, hptrs := g3, hu32s := g4
      frags := fun _ _ _ h => by cases h
      outOk := fun _ _ h => absurd rfl h
      out := fun _ _ _ h => by cases h
      frame := fun _ _ => by rw [g1]; rfl
      zero := fun w l => by
        rw [g5 w l _ (sReg_lt (by simp only [zR, cR]; omega))]
        simp [t2, t1, setSReg, sReg, zR, nR]
      negInf := fun w l => by
        rw [g5 w l _ (sReg_lt (by simp only [nR, cR]; omega))]
        simp [t2, setSReg, evalHTileSrc]
      scal := fun q hq w l => by
        rw [g6 q hq w l]
        exact (hI.scalars q) }
  obtain ⟨t4, e4, hR4⟩ := rStmt_sim (E := E) hI hk hO.nw hpow h1 p.«body» bd BState.init st t3 hbd
    hst hR0
  have epro : HStmt.run hk p.waves (rPro p (collectLins p).length p.«body».rScalars) t0 = some t3 := by
    unfold rPro
    rw [run_seq, e1, Option.bind_some, run_seq, e2, Option.bind_some, e3]
  refine ⟨st, t4, hst, ?_, fun b n w hw => hR4.out b n w hw, fun a ha => hR4.frame a ha,
    fun b n hn => hR4.outOk b n hn⟩
  show HStmt.run hk p.waves (.parGrid p.name [.param "GX", .param "GY"] p.waves
    (.seq (rPro p (collectLins p).length p.«body».rScalars) (.seq .syncThreads bd))) t0 = _
  rw [show HStmt.run hk p.waves (.parGrid p.name [.param "GX", .param "GY"] p.waves
    (.seq (rPro p (collectLins p).length p.«body».rScalars) (.seq .syncThreads bd))) t0 =
    HStmt.run hk p.waves (.seq (rPro p (collectLins p).length p.«body».rScalars)
      (.seq .syncThreads bd)) t0 from rfl, run_seq, epro, Option.bind_some, run_seq]
  show (some t3).bind (HStmt.run hk p.waves bd) = _
  rw [Option.bind_some, e4]

end OpLean.TileLang
