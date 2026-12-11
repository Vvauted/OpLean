/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Compile

/-!
# Completeness of the structural machine gate for elaborated programs (`OpLean.Tile.GateComplete`)

D4, first gate: **`mixKernelOk_of_elab`** — for every well-typed program that elaborates and lies
in the syntactic fragment `MixFrag` (at most 8 buffers, at most 16 `u32` parameters, at least one
shared buffer, loops not nested, the immediate fields of the cooperative loads in range), the
kernel-level gate of the compositional machine theorem `MixKernelOk` holds: the kernel conditions
(`matKernelOk`: architecture, power-of-two wave count `≤ 16`, workgroup shape, ABI work-group ids,
staging tiles) and `mixWf` on the elaborated body (every leaf is a matrix leaf satisfying
`HStmt.wfWgMatRef`: register ids inside the accumulator / vector maps, operand / parameter / tensor /
shared-tile ids in range, wave selectors, store layouts with power-of-two wave grids; loops only at
top level with a parameter trip count). No kernel evaluation.

The conditions of `MixFrag` are exactly the ones the IR imposes beyond the typing: the typing does
not bound the number of buffers or parameters, admits nested loops, and leaves the numeric range of
tile origins symbolic.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-! ## The fragment conditions -/

/-- Loops are not nested (`allow` = not inside a loop). -/
def Stmt.flatLoops : Bool → Stmt → Bool
  | allow, .seq a b => a.flatLoops allow && b.flatLoops allow
  | allow, .loop _ _ _ b => allow && b.flatLoops false
  | allow, .ite _ a b => a.flatLoops allow && b.flatLoops allow
  | _, _ => true

/-- Immediate fields of the cooperative loads in range (iterator id, K-step scale, tile origin). -/
def Stmt.loadsOk (p : Prog) : Stmt → Bool
  | .seq a b | .ite _ a b => a.loadsOk p && b.loadsOk p
  | .loop _ _ _ b => b.loadsOk p
  | .copy (.view _ _ col) (.sh s) false =>
      match iterForm col.its with
      | some (it, k) => decide (it < regMapLoopSlots ∧ k / 16 ≤ 64 ∧
          col.c / 16 + (p.shared.getD s default).cols / 16 ≤ 2048)
      | none => true
  | _ => true

/-- **Syntactic fragment of the machine gate** (beyond the typing). -/
structure MixFrag (p : Prog) : Prop where
  bufs : p.bufs.length ≤ regMapPtrSlots
  params : (collectLins p).length + p.body.nScalars ≤ regMapU32Slots
  shared : p.shared ≠ []
  flat : p.body.flatLoops true = true
  loads : p.body.loadsOk p = true

instance (p : Prog) : Decidable (MixFrag p) :=
  decidable_of_iff (p.bufs.length ≤ 8 ∧ (collectLins p).length + p.body.nScalars ≤ 16 ∧
      p.shared ≠ [] ∧ p.body.flatLoops true = true ∧ p.body.loadsOk p = true)
    ⟨fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, d, e⟩, fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, d, e⟩⟩

/-! ## Arithmetic helpers -/

theorem pow2_cases {n : Nat} (h : 2 ^ Nat.log2 n = n) (hn : n ≤ 16) :
    n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 8 ∨ n = 16 := by
  have hl : Nat.log2 n ≤ 4 := by
    rcases Nat.lt_or_ge (Nat.log2 n) 5 with h5 | h5
    · omega
    · have : 2 ^ 5 ≤ 2 ^ Nat.log2 n := Nat.pow_le_pow_right (by omega) h5
      omega
  rcases (show Nat.log2 n = 0 ∨ Nat.log2 n = 1 ∨ Nat.log2 n = 2 ∨ Nat.log2 n = 3 ∨ Nat.log2 n = 4 by omega)
    with h0 | h0 | h0 | h0 | h0 <;> rw [h0] at h <;> omega

/-- Wave-grid factors of a power-of-two wave count are powers of two. -/
theorem grid_pow2 {wr wc NW : Nat} (hg : wr * wc = NW) (hNW : NW = 2 ∨ NW = 4 ∨ NW = 8 ∨ NW = 16)
    (hwc : 2 ^ Nat.log2 wc = wc) :
    isPow2Bool wr = true ∧ isPow2Bool wc = true ∧ 0 < wr ∧ 0 < wc ∧ wc ≤ NW ∧ wr ≤ NW := by
  have hwc0 : 0 < wc := by
    rcases Nat.eq_zero_or_pos wc with h0 | h0
    · rw [h0] at hg; omega
    · exact h0
  have hwr0 : 0 < wr := by
    rcases Nat.eq_zero_or_pos wr with h0 | h0
    · rw [h0] at hg; omega
    · exact h0
  have hle : wc ≤ NW := by rw [← hg]; exact Nat.le_mul_of_pos_left wc hwr0
  have hle' : wr ≤ NW := by rw [← hg]; exact Nat.le_mul_of_pos_right wr hwc0
  rcases pow2_cases hwc (by omega) with h | h | h | h | h <;> subst h <;>
    rcases hNW with h' | h' | h' | h' <;> subst h' <;>
    first
    | (have : wr = 1 := by omega
       subst this; exact ⟨by decide, by decide, by omega, by omega, by omega, by omega⟩)
    | (have : wr = 2 := by omega
       subst this; exact ⟨by decide, by decide, by omega, by omega, by omega, by omega⟩)
    | (have : wr = 4 := by omega
       subst this; exact ⟨by decide, by decide, by omega, by omega, by omega, by omega⟩)
    | (have : wr = 8 := by omega
       subst this; exact ⟨by decide, by decide, by omega, by omega, by omega, by omega⟩)
    | (have : wr = 16 := by omega
       subst this; exact ⟨by decide, by decide, by omega, by omega, by omega, by omega⟩)
    | omega

theorem pname_isEmpty (j : Nat) : (pname j).isEmpty = false := by
  have : (pname j).length = j + 1 := by simp [pname]
  cases h : (pname j).isEmpty
  · rfl
  · rw [String.isEmpty_iff] at h; rw [h] at this; simp at this

/-! ## `mixWf` of elaborated statements -/

section Wf

variable {c : ECtx} {p : Prog}

theorem mkCtx_stg_length {p : Prog} {c : ECtx} (h : mkCtx p = some c) : c.stg.length = p.shared.length := by
  unfold mkCtx at h
  split at h
  · rename_i geos stg hg hs
    dsimp only at h
    split at h
    · simp only [Option.some.injEq] at h; subst h; exact optMap_length hs
    · cases h
  · cases h

theorem mixWf_seqN (hk : HKernel) (NW : Nat) (mOk sOk allow : Bool) (f : Nat → HStmt) :
    ∀ n, (∀ k, k < n → mixWf hk NW mOk sOk allow (f k) = true) →
      mixWf hk NW mOk sOk allow (seqN f n) = true
  | 0, _ => rfl
  | n + 1, h => by
      simp only [seqN, mixWf, Bool.and_eq_true]
      exact ⟨mixWf_seqN hk NW mOk sOk allow f n (fun k hk => h k (by omega)), h n (by omega)⟩

theorem epiNScalars_le_seq_l {a b : EpilogueAst} {n : Nat} (h : epiNScalars (.seq a b) ≤ n) :
    epiNScalars a ≤ n := le_trans (le_max_left _ _) h
theorem epiNScalars_le_seq_r {a b : EpilogueAst} {n : Nat} (h : epiNScalars (.seq a b) ≤ n) :
    epiNScalars b ≤ n := le_trans (le_max_right _ _) h

theorem mixWf_seq_of {hk : HKernel} {NW : Nat} {mOk sOk al : Bool} {a b : HStmt}
    (ha : mixWf hk NW mOk sOk al a = true) (hb : mixWf hk NW mOk sOk al b = true) :
    mixWf hk NW mOk sOk al (.seq a b) = true := by
  simp [mixWf, ha, hb]

/-- Generic leaf: `mixWf` of a matrix leaf is its `wfWgMatRef`. -/
theorem mixWf_leaf (hk : HKernel) (NW : Nat) (sO al : Bool) (s : HStmt) (hL : isMatLeaf s = true)
    (hw : s.wfWgMatRef NW hk.tensors.length hk.u32Params.length hk.smemTiles al = true) :
    mixWf hk NW true sO al s = true := by
  cases s <;> simp_all [isMatLeaf, mixWf]

theorem wf_tileZero_acc (NW tl ul : Nat) (sm : List SmemTileSpec) (al : Bool) (id : Nat) (h : id < 28) :
    (HStmt.tileZero (TileReg.acc id 8)).wfWgMatRef NW tl ul sm al = true := by
  simp [HStmt.wfWgMatRef, TileReg.acc, h]

theorem wf_tileZero_zReg (NW tl ul : Nat) (sm : List SmemTileSpec) (al : Bool) :
    (HStmt.tileZero zReg).wfWgMatRef NW tl ul sm al = true := by
  simp [HStmt.wfWgMatRef, zReg, TileReg.vec]

theorem wf_mapElem_acc (NW tl ul : Nat) (sm : List SmemTileSpec) (al : Bool) (id : Nat) (hid : 1 ≤ id)
    (h : id < 28) (op : HMapOp) (hop : op.isUnaryWgMat = true ∨ op.isBinaryWgMat = true)
    (src1 : TileReg) (h1 : src1 = TileReg.acc id 8 ∨ src1 = zReg) (fl : Nat) :
    (HStmt.tileMapElem (TileReg.acc id 8) op (.reg (TileReg.acc id 8)) (.reg src1) fl).wfWgMatRef
      NW tl ul sm al = true := by
  rcases h1 with rfl | rfl <;> rcases hop with hop | hop <;>
    simp [HStmt.wfWgMatRef, TileReg.acc, zReg, TileReg.vec, wfTileSrc, tileRegBase, hop, h,
      Nat.mod_eq_of_lt h] <;> omega

theorem wf_bcastParam (NW tl ul : Nat) (sm : List SmemTileSpec) (al : Bool) (i : Nat) (h : i < ul) :
    (bcastParam i).wfWgMatRef NW tl ul sm al = true := by
  simp [bcastParam, HStmt.wfWgMatRef, zReg, TileReg.vec, wfTileSrc, HMapOp.isUnaryWgMat, h]

theorem mixWf_epiStmt (hk : HKernel) (NW : Nat) (sO al : Bool) (id nL : Nat) (hid : 1 ≤ id)
    (hid28 : id < 28) :
    ∀ e : EpilogueAst, nL + epiNScalars e ≤ hk.u32Params.length →
      mixWf hk NW true sO al (epiStmt (TileReg.acc id 8) nL e) = true
  | .id, _ => rfl
  | .relu, _ => by
      exact mixWf_seq_of (mixWf_leaf _ _ _ _ _ rfl (wf_tileZero_zReg _ _ _ _ _))
        (mixWf_leaf _ _ _ _ _ rfl (wf_mapElem_acc _ _ _ _ _ id hid hid28 .fmax (Or.inr rfl) _ (Or.inr rfl) _))
  | .exp2, _ => mixWf_leaf _ _ _ _ _ rfl
      (wf_mapElem_acc _ _ _ _ _ id hid hid28 .exp (Or.inl rfl) _ (Or.inl rfl) _)
  | .square, _ => mixWf_leaf _ _ _ _ _ rfl
      (wf_mapElem_acc _ _ _ _ _ id hid hid28 .fmul (Or.inr rfl) _ (Or.inl rfl) _)
  | .scale q, h => by
      simp only [epiNScalars] at h
      exact mixWf_seq_of (mixWf_leaf _ _ _ _ _ rfl (wf_bcastParam _ _ _ _ _ _ (by omega)))
        (mixWf_leaf _ _ _ _ _ rfl (wf_mapElem_acc _ _ _ _ _ id hid hid28 .fmul (Or.inr rfl) _ (Or.inr rfl) _))
  | .bias q, h => by
      simp only [epiNScalars] at h
      exact mixWf_seq_of (mixWf_leaf _ _ _ _ _ rfl (wf_bcastParam _ _ _ _ _ _ (by omega)))
        (mixWf_leaf _ _ _ _ _ rfl (wf_mapElem_acc _ _ _ _ _ id hid hid28 .fadd (Or.inr rfl) _ (Or.inr rfl) _))
  | .clampLo q, h => by
      simp only [epiNScalars] at h
      exact mixWf_seq_of (mixWf_leaf _ _ _ _ _ rfl (wf_bcastParam _ _ _ _ _ _ (by omega)))
        (mixWf_leaf _ _ _ _ _ rfl (wf_mapElem_acc _ _ _ _ _ id hid hid28 .fmax (Or.inr rfl) _ (Or.inr rfl) _))
  | .seq a b, h => by
      refine mixWf_seq_of ?_ ?_
      exacts [mixWf_epiStmt hk NW sO al id nL hid hid28 a (le_trans (Nat.add_le_add_left
          (le_max_left _ _) _) h),
        mixWf_epiStmt hk NW sO al id nL hid hid28 b (le_trans (Nat.add_le_add_left
          (le_max_right _ _) _) h)]

theorem smSpec_wf (NW s of0 m : Nat) :
    (smSpec NW s of0 m).rows = 16 ∧ (smSpec NW s of0 m).cols = 16 ∧ (smSpec NW s of0 m).elemBytes = 2 ∧
      (smSpec NW s of0 m).waveSlices = NW ∧ (smSpec NW s of0 m).usesMatrixFragLayout .b128 = true := by
  exact ⟨rfl, rfl, rfl, rfl, (by decide : (smSpec 0 0 0 0).usesMatrixFragLayout .b128 = true)⟩

theorem wf_stage (NW tl ul : Nat) (al : Bool) (sm : List SmemTileSpec) (s t of0 m : Nat)
    (hs : lookupSmemTile sm s = smSpec NW s of0 m) :
    (HStmt.stageToSmem s gReg t .b128).wfWgMatRef NW tl ul sm al = true := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := smSpec_wf NW s of0 m
  simp [HStmt.wfWgMatRef, hs, h1, h2, h3, h4, h5, gReg, TileReg.vec]

theorem wf_load (NW tl ul : Nat) (al : Bool) (sm : List SmemTileSpec) (b j it k bias : Nat) (byY : Bool)
    (hb : b < tl) (hj : j < ul) (hit : it < 18) (hk : k ≤ 64) (hbias : bias < 2048) :
    (HStmt.loadMatrixTile gReg b j it k bias byY 256 16 .b128 (layAB NW)).wfWgMatRef NW tl ul sm al = true := by
  simp [HStmt.wfWgMatRef, gReg, TileReg.vec, layAB, hb, hj, hit, hbias]
  omega

theorem wf_loadFromSmem (NW tl ul : Nat) (al : Bool) (sm : List SmemTileSpec) (dst : TileReg) (s t of0 m : Nat)
    (sel : SmemWaveSel) (hs : lookupSmemTile sm s = smSpec NW s of0 m) (hd : dst.isAccum = false)
    (hid : dst.id < 40) (hdw : dst.dwords = 8)
    (hsel : match sel with
        | .single => False
        | .waveRow cs st bi => cs < 32 ∧ 0 < st ∧ st ≤ 64 ∧ bi ≤ 64
        | .waveCol cm st bi => cm ≤ 64 ∧ 0 < st ∧ st ≤ 64 ∧ bi ≤ 64) :
    (HStmt.loadFromSmem dst s t .b128 sel).wfWgMatRef NW tl ul sm al = true := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := smSpec_wf NW s of0 m
  cases sel <;> simp_all [HStmt.wfWgMatRef]

theorem wf_contract (NW tl ul : Nat) (al : Bool) (sm : List SmemTileSpec) (acc a b : Nat)
    (hacc : acc < 28) (ha : a < 40) (hb : b < 40) :
    (HStmt.tileContract (TileReg.acc acc 8) (TileReg.vec a 8) (TileReg.vec b 8) (TileReg.acc acc 8)
      (.wmmaBf16 16 16 16)).wfWgMatRef NW tl ul sm al = true := by
  simp [HStmt.wfWgMatRef, TileReg.acc, TileReg.vec, hacc, ha, hb]


theorem wf_store (NW tl ul : Nat) (al : Bool) (sm : List SmemTileSpec) (acc b j : Nat) (g : AccGeo)
    (sr sc : Nat) (hNW : NW = 2 ∨ NW = 4 ∨ NW = 8 ∨ NW = 16) (hacc : acc < 28) (hb : b < tl)
    (hj : j < ul) (hra : g.ra = g.wc) (hcb : g.cb = g.wr) (hgrid : g.wr * g.wc = NW)
    (hpow : 2 ^ Nat.log2 g.wc = g.wc) (hsr : sr < g.ra) (hsc : sc < g.cb) :
    (HStmt.storeMatrixTile (TileReg.acc acc 8) b j 32 32 .b32 (layC NW g sr sc)).wfWgMatRef
      NW tl ul sm al = true := by
  obtain ⟨p1, p2, h1, h2, h3, h4⟩ := grid_pow2 hgrid hNW hpow
  have hgc : ∀ w : Fin NW, waveGridCol w.val (layC NW g sr sc) < NW := by
    intro w
    have hq' : w.val % g.wc < g.wc := Nat.mod_lt _ h2
    simp only [layC, waveGridCol]
    have : g.cb * (w.val % g.wc + 1) ≤ g.cb * g.wc := Nat.mul_le_mul_left _ hq'
    rw [hcb] at this hsc ⊢
    rw [Nat.mul_add, Nat.mul_one, hgrid] at this
    omega
  have hall : (List.finRange NW).all (fun w => decide (waveGridCol w.val (layC NW g sr sc) < NW)) = true := by
    simp only [List.all_eq_true, decide_eq_true_eq]; exact fun w _ => hgc w
  simp only [layC] at hall
  rw [hra] at hsr; rw [hcb] at hsc
  simp [HStmt.wfWgMatRef, TileReg.acc, layC, hacc, hb, hj, h2, p1, p2, hra, hcb, hall]
  refine ⟨by omega, fun x => ?_⟩
  have := hgc x
  simpa [layC, hra, hcb] using this

variable (hc : CtxOk c p) (hk : HKernel) (nS : Nat) (sO : Bool)
  (hT : hk.tensors.length = p.bufs.length) (hU : hk.u32Params.length = c.lins.length + nS)
  (hU16 : hk.u32Params.length ≤ 16) (hS : hk.smemTiles = smSpecs p.waves 0 0 c.stg)
  (hNW : p.waves = 2 ∨ p.waves = 4 ∨ p.waves = 8 ∨ p.waves = 16)

include hc hT hU hU16 hS hNW in
/-- **`mixWf` of elaborated statements.** -/
theorem mixWf_elabS : ∀ (s : Stmt) (allow : Bool) (sc : List Nat) (h : HStmt), c.elabS p nS sc s = some h →
    s.flatLoops allow = true → s.loadsOk p = true → s.nScalars ≤ nS →
    mixWf hk p.waves true sO allow h = true := by
  have hsm : ∀ s m, c.stg[s]? = some m → ∃ of0, lookupSmemTile hk.smemTiles s = smSpec p.waves s of0 m := by
    intro s m h
    have := lookupSmemTile_smSpecs p.waves c.stg 0 0 s m h
    rw [Nat.zero_add] at this
    exact ⟨_, hS ▸ this⟩
  have hacc : ∀ f g k, c.geos[f]? = some g → k < g.n → 1 ≤ c.accBase f + k ∧ c.accBase f + k < 28 := by
    intro f g k hg hk
    have h1 := c.acc_le hg
    have h2 := hc.regs
    have h3 : c.a0 ≤ c.accBase f := by rw [c.accBase_eq]; omega
    simp only [ECtx.a0] at h3
    omega
  intro s
  induction s with
  | «skip» => intro _ _ h he _ _ _; simp [ECtx.elabS] at he; subst he; rfl
  | «barrier» => intro _ _ h he _ _ _; simp [ECtx.elabS] at he; subst he; rfl
  | «seq» a b iha ihb =>
      intro allow sc h he hf hl hn
      obtain ⟨y, z, hy, hz, rfl⟩ := elabS_seq_inv he
      simp only [Stmt.flatLoops, Stmt.loadsOk, Stmt.nScalars, Bool.and_eq_true] at hf hl hn
      simp only [mixWf, Bool.and_eq_true]
      exact ⟨iha allow sc y hy hf.1 hl.1 (le_trans (le_max_left _ _) hn),
        ihb allow sc z hz hf.2 hl.2 (le_trans (le_max_right _ _) hn)⟩
  | «loop» it tr stg bdy ih =>
      intro allow sc h he hf hl hn
      obtain ⟨-, hit, j, hb, hjp, hb1, -, hj16, rfl⟩ := elabS_loop_inv he
      simp only [Stmt.flatLoops, Stmt.loadsOk, Stmt.nScalars, Bool.and_eq_true] at hf hl hn
      obtain ⟨rfl, hf⟩ := hf
      have hjl : j < c.lins.length := by
        have := linIdx?_spec hjp
        by_contra hh; rw [List.getElem?_eq_none (by omega)] at this; cases this
      have hbody := ih false _ hb hb1 hf hl hn
      have hul : 0 < hk.u32Params.length := by omega
      simp [mixWf, tripsOkB, pname_isEmpty, hit, hU16, hbody, hul]
  | «ite» cnd a b iha ihb => intro _ sc h he; simp [ECtx.elabS] at he
  | «copy» src dst mask =>
      intro allow sc h he hf hl hn
      cases src <;> cases dst <;> cases mask <;> simp only [ECtx.elabS] at he <;> try cases he
      · rename_i v r col s
        obtain ⟨V, B, S, km, j, it, k16, byY, hv, hS', hkm, hj, hit, -, hcond, rfl⟩ := elabLoad_inv he
        obtain ⟨S', hS'', -, -, hcols, -⟩ := hc.shared hkm
        rw [hS'] at hS''; cases hS''
        simp only [Stmt.loadsOk, hit, List.getD_eq_getElem?_getD, hS', Option.getD_some,
          decide_eq_true_eq] at hl
        obtain ⟨hit18, hk64, hbias⟩ := hl
        rw [hcols, Nat.mul_div_cancel_left _ (by omega)] at hbias
        obtain ⟨of0, hoff⟩ := hsm s km hkm
        have hbl : V.buf < hk.tensors.length := by
          rw [hT]; exact (List.getElem?_eq_some_iff.1 (viewBuf_spec hv).2).1
        have hjl : j < hk.u32Params.length := by
          have := linIdx?_spec hj
          rw [hU]
          have : j < c.lins.length := by
            by_contra hh; rw [List.getElem?_eq_none (by omega)] at this; cases this
          omega
        refine mixWf_seqN _ _ _ _ _ _ _ fun t ht => ?_
        exact mixWf_seq_of (mixWf_leaf _ _ _ _ _ rfl (wf_load _ _ _ _ _ _ _ _ _ _ _ hbl hjl hit18 hk64 (by omega)))
          (mixWf_leaf _ _ _ _ _ rfl (wf_stage _ _ _ _ _ _ _ _ _ hoff))
      · rename_i f v r col
        obtain ⟨V, B, g, j, hv, hg, hj, hcond, rfl⟩ := elabStore_inv he
        obtain ⟨-, -, -, -, -, -, -, -, hra, hcb, -, -⟩ := hcond
        obtain ⟨F, -, hgo⟩ := hc.geo hg
        have hbl : V.buf < hk.tensors.length := by
          rw [hT]; exact (List.getElem?_eq_some_iff.1 (viewBuf_spec hv).2).1
        have hjl : j < hk.u32Params.length := by
          have := linIdx?_spec hj
          rw [hU]
          have : j < c.lins.length := by
            by_contra hh; rw [List.getElem?_eq_none (by omega)] at this; cases this
          omega
        refine mixWf_seqN _ _ _ _ _ _ _ fun k hk' => ?_
        obtain ⟨hsr, hsc⟩ := div_mod_lt (show k < g.ra * g.cb from hk')
        exact mixWf_leaf _ _ _ _ _ rfl (wf_store _ _ _ _ _ _ _ _ g _ _ hNW (hacc f g k hg hk').2 hbl hjl
          hra hcb hgo.grid hgo.pow2 hsr hsc)
  | «fill» dst w =>
      intro allow sc h he hf hl hn
      cases dst <;> simp only [ECtx.elabS] at he <;> try cases he
      simp only [Option.bind_eq_some_iff] at he
      obtain ⟨g, hg, hg'⟩ := he
      split at hg'
      · cases hg'
        exact mixWf_seqN _ _ _ _ _ _ _ fun k hk' =>
          mixWf_leaf _ _ _ _ _ rfl (wf_tileZero_acc _ _ _ _ _ _ (hacc _ g k hg hk').2)
      · cases hg'
  | «gemm» a b cc =>
      intro allow sc h he hf hl hn
      cases a <;> cases b <;> simp only [ECtx.elabS] at he <;> try cases he
      rename_i a b
      obtain ⟨ma, mb, g, hma, hmb, hg, ⟨-, -, -⟩, rfl⟩ := elabGemm_inv he
      obtain ⟨ofa, hoa⟩ := hsm a ma hma
      obtain ⟨ofb, hob⟩ := hsm b mb hmb
      obtain ⟨F, -, hgo⟩ := hc.geo hg
      have hra := hc.raLe cc g hg
      have hcb := hc.cbLe cc g hg
      have hops := hc.ops
      have hwc : g.wc ≤ 16 := by
        have := (grid_pow2 hgo.grid hNW hgo.pow2).2.2.2.2.1; omega
      have hlog : Nat.log2 g.wc < 32 := by
        have := Nat.log2_le_self g.wc; omega
      refine mixWf_seqN _ _ _ _ _ _ _ fun t _ => ?_
      simp only [ECtx.gemmStep, mixWf, Bool.and_eq_true]
      refine ⟨mixWf_seqN _ _ _ _ _ _ _ fun sr hsr => ?_, mixWf_seqN _ _ _ _ _ _ _ fun s hs => ?_,
        mixWf_seqN _ _ _ _ _ _ _ fun k hk' => ?_⟩
      · exact mixWf_leaf _ _ _ _ _ rfl (wf_loadFromSmem _ _ _ _ _ _ _ _ _ _ _ hoa rfl
          (show 3 + 2 * sr < 40 by omega) rfl ⟨hlog, hgo.raPos, by omega, by omega⟩)
      · exact mixWf_leaf _ _ _ _ _ rfl (wf_loadFromSmem _ _ _ _ _ _ _ _ _ _ _ hob rfl
          (show 3 + 2 * c.RA + 2 * s < 40 by omega) rfl ⟨by omega, hgo.cbPos, by omega, by omega⟩)
      · obtain ⟨hsr, hsc⟩ := div_mod_lt (show k < g.ra * g.cb from hk')
        exact mixWf_leaf _ _ _ _ _ rfl (wf_contract _ _ _ _ _ _ _ _ (hacc cc g k hg hk').2
          (by omega) (by omega))
  | «map» => intro _ sc h he; simp [ECtx.elabS] at he
  | «epi» f e =>
      intro allow sc h he hf hl hn
      simp only [ECtx.elabS, Option.map_eq_some_iff] at he
      obtain ⟨g, hg, rfl⟩ := he
      simp only [Stmt.nScalars] at hn
      exact mixWf_seqN _ _ _ _ _ _ _ fun k hk' =>
        mixWf_epiStmt hk _ _ _ _ _ (hacc f g k hg hk').1 (hacc f g k hg hk').2 e (by omega)
  | «reduce» => intro _ sc h he; simp [ECtx.elabS] at he

end Wf

/-! ## The gate -/

/-- **Completeness of `MixKernelOk`**: every well-typed elaborated program of the fragment
`MixFrag` passes the kernel-level gate of the compositional machine theorem. -/
theorem mixKernelOk_of_elab {p : Prog} {hk : HKernel} (he : p.elab = some hk) (hW : WellTyped p)
    (hF : MixFrag p) : MixKernelOk hk p.waves = true := by
  obtain ⟨c, bd, hc, hb, rfl⟩ := elab_inv he
  have hok := mkCtx_ok hc
  have hlins := mkCtx_lins hc
  have hNW : p.waves = 2 ∨ p.waves = 4 ∨ p.waves = 8 ∨ p.waves = 16 := by
    have h1 := hW.1.1; have h2 := hok.waves; simp only [wavesOk] at h1; omega
  have hstg := mkCtx_stg_length hc
  have hT : (c.kernel p p.body.nScalars bd).tensors.length = p.bufs.length := by simp [ECtx.kernel]
  have hU : (c.kernel p p.body.nScalars bd).u32Params.length = c.lins.length + p.body.nScalars := by
    simp [ECtx.kernel, ECtx.u32Names]
  have hU16 : (c.kernel p p.body.nScalars bd).u32Params.length ≤ 16 := by
    rw [hU, hlins]; exact hF.params
  have hwf := mixWf_elabS hok (c.kernel p p.body.nScalars bd) p.body.nScalars
    (sOkOf (c.kernel p p.body.nScalars bd) p.waves) hT hU hU16 rfl hNW p.body true [] bd hb hF.flat
    hF.loads le_rfl
  have hne : (smSpecs p.waves 0 0 c.stg).isEmpty = false := by
    cases hs : c.stg with
    | nil => rw [hs] at hstg; exact absurd (List.length_eq_zero_iff.1 hstg.symm) hF.shared
    | cons m ms => rfl
  have hmat : matKernelOk (c.kernel p p.body.nScalars bd) p.waves = true := by
    have hpow : isPow2Bool p.waves = true := by
      rcases hNW with h | h | h | h <;> rw [h] <;> decide
    have hb8 := hF.bufs
    have hu16 := hF.params
    simp [matKernelOk, HKernel.wfForWgMatrixRefinement, matK, buildAbiConfig, ECtx.kernel,
      HKernel.ctaThreads, hpow, hne, HStmt.wfWgMatRef, HStmt.checkBarrierDiscipline, hb8, ECtx.u32Names, hlins, hu16]
    refine ⟨by omega, ?_⟩
    simp [HStmt.checkBarrierEpoch]
  simp only [MixKernelOk, Bool.and_eq_true, decide_eq_true_eq, hmat, Bool.or_true]
  refine ⟨⟨⟨⟨by rw [hT]; exact hF.bufs, hU16⟩, by simp [ECtx.kernel]⟩, ?_⟩, by simp [ECtx.kernel]⟩
  simpa only [ECtx.kernel, mixWf] using hwf

end OpLean.TileLang

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

theorem gemm128_mixFrag (epi : EpilogueAst) (h : epiNScalars epi ≤ 13) : MixFrag (gemm128 epi) where
  bufs := by simp [gemm128]
  params := by
    rw [gemm128_collectLins]
    simp [gemm128, Stmt.seqs, Stmt.nScalars, gemm128LoopBody]
    omega
  shared := by simp [gemm128]
  flat := rfl
  loads := by
    simp [gemm128, Stmt.seqs, Stmt.loadsOk, gemm128LoopBody, iterForm, AExpr.iter]

/-- `MixKernelOk` of the elaborated GEMM from the universal theorem (no kernel evaluation of the gate). -/
theorem gemm128_mixKernelOk (epi : EpilogueAst) (htc : (gemm128 epi).typeCheck = true) (hk : HKernel)
    (he : (gemm128 epi).elab = some hk) (h : epiNScalars epi ≤ 13) :
    MixKernelOk hk (gemm128 epi).waves = true :=
  mixKernelOk_of_elab he (gemm128_wellTyped epi htc) (gemm128_mixFrag epi h)

end OpLean.TileLang
