/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabComplete
public import OpLean.Compiler.IR.TheoremMix

/-!
# The tile compiler and its end-to-end theorem (`OpLean.Tile.Compile`)

* **`Prog.compile : Prog → Option VerifiedKernel`**: type check and resource check (`Prog.front` =
  `typeCheck && fits gfx1100`, design v2.1 A2), elaboration (`Prog.elab`), lowering
  (`lowerHKernel`), and the construction of the proof-carrying binary bundle, with **every gate
  checked inside**: the gates of the compositional machine theorem (`MixKernelOk`, `progDefUseOk`,
  the race gate `raceGate`, which implies `MixRace`) and the certificates of `VerifiedKernel`
  (`checkSyncAuto`, layout, ABI, realisability, gfx11 / CDNA3 emission checks). If one gate fails,
  `compile` returns `none`.
* **`Prog.compile_sound`** (first end-to-end theorem of the tile language): for a program that
  compiles (hence well-typed, `Prog.compile_front`), every launch satisfying the tile launch precondition (`LaunchPre`), every
  IR launch representing it (`IRLaunch`, `TileKernarg`) and every block of the grid, every complete
  free-running in-flight run of the emitted binary `vk.emitted` writes exactly the block's output
  of the tile semantics (`blockRun hwModel`) at the output addresses and leaves every other HBM
  address unchanged (`TileOut`); a complete run exists; the machine never deadlocks; ELF
  certificate. Composition of `elab_correct` (D3a, which needs `WellTyped` + `LaunchPre` through
  `grid_defined`) with `HKernel.compile_sound_mix`. The interpreter-success launch condition of
  `LaunchOkMix` (`run.isSome`, A3) is discharged by `elab_correct`; the scalar-leaf conditions are
  vacuous (elaborated bodies are matrix programs, `elabS_frag`); the matrix store bounds
  (`HStoreBoundsOk`) follow from the typing (`InDim` of the output copies, `elabS_storeBounds`)
  and the IR launch (`IRLaunch.views`, `IRLaunch.params`).
* `gemm128_compile_sound`: instance for the elaborated GEMM against `Tensor.map epi (matmul A Bᵀ)`
  (`Tensor.gemm` for ReLU), with `(gemm128 epi).compile = some vk` by kernel evaluation for the
  `relu` / `id` / `affine` epilogues.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-! ## The compiler -/

/-- **Race gate** (Boolean form of the transitional gate `MixRace`). -/
def raceGate (hk : HKernel) (NW : Nat) : Bool :=
  (phaseRaceCheck hk NW && (lowerHKernel hk).inflightCheck NW 32) ||
  (wgMatFragment hk.body && hk.inflightCheck NW) ||
  (hk.laneAsyncCheck NW && hasScalarLeaf hk.body && (lowerHKernel hk).inflightCheck NW 32)

theorem mixRace_of_raceGate {hk : HKernel} {NW : Nat} (h : raceGate hk NW = true) : MixRace hk NW := by
  simp only [raceGate, Bool.or_eq_true, Bool.and_eq_true] at h
  rcases h with (⟨h1, h2⟩ | ⟨h1, h2⟩) | ⟨⟨h1, h2⟩, h3⟩
  · exact Or.inr (Or.inr ⟨h1, h2⟩)
  · exact Or.inr (Or.inl ⟨h1, Or.inl h2⟩)
  · exact Or.inl ⟨h1, h2, h3⟩

/-- Gates of the compositional machine theorem (`GatesMix`), as one Boolean. -/
def semGates (hk : HKernel) (NW : Nat) : Bool :=
  MixKernelOk hk NW && progDefUseOk (compileKernel (lowerHKernel hk)) && raceGate hk NW

theorem gatesMix_of_semGates {hk : HKernel} {NW : Nat} (h : semGates hk NW = true) : GatesMix hk NW := by
  simp only [semGates, Bool.and_eq_true] at h
  exact ⟨h.1.1, h.1.2, mixRace_of_raceGate h.2⟩

/-- `semGates` from its pieces (phase race gate, with the in-flight check of the lowered kernel
obtained e.g. from `cfgAsyncCheckG` + chunked `crossCheck` certificates). -/
theorem semGates_of {hk : HKernel} {NW : Nat} (hK : MixKernelOk hk NW = true)
    (hD : progDefUseOk (compileKernel (lowerHKernel hk)) = true) (hP : phaseRaceCheck hk NW = true)
    (hI : (lowerHKernel hk).inflightCheck NW 32 = true) : semGates hk NW = true := by
  simp [semGates, raceGate, hK, hD, hP, hI]

/-- Certificate gates of the `VerifiedKernel` bundle (besides `checkSyncAuto`). -/
def CertGates (hk : HKernel) : Prop :=
  checkLayoutSafeBool (lowerHKernel hk).hw (lowerHKernel hk).body = true ∧ checkAbiValidBool (lowerHKernel hk) = true ∧
    checkRealizableBool (lowerHKernel hk) hk.minWaves = true ∧
    gfx11EmitCheck (elideFallthrough (compileKernel (lowerHKernel hk))) = true ∧
    cdna3KernelEmitCheck (lowerHKernel hk) = true

instance (hk : HKernel) : Decidable (CertGates hk) := by unfold CertGates; infer_instance

/-- Front end of every tile compiler (design v2.1 A2): the type checker and the resource check
against the target (`gfx1100`). -/
def Prog.front (p : Prog) : Bool := p.typeCheck && fits gfx1100 p

theorem Prog.front_iff (p : Prog) : p.front = true ↔ WellTyped p ∧ Fits gfx1100 p := by
  simp only [Prog.front, Bool.and_eq_true, Prog.typeCheck_iff, fits_iff]

/-- **The tile compiler**: type check and resource check (`Prog.front`), elaboration, lowering,
and the verified binary bundle; every gate of the end-to-end theorem is checked (`none` if one
fails). -/
def Prog.compile (p : Prog) : Option VerifiedKernel :=
  if p.front = true then
    match p.elab with
    | none => none
    | some hk =>
        match hS : checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body with
        | none => none
        | some pst =>
            if hG : semGates hk p.waves = true ∧ CertGates hk then
              some (compileToVerifiedKernel hk pst hS hG.2.1 hG.2.2.1 hG.2.2.2.1 True trivial
                hG.2.2.2.2.1 hG.2.2.2.2.2)
            else none
  else none

/-- A compiled program is well-typed and fits `gfx1100`. -/
theorem Prog.compile_front {p : Prog} {vk : VerifiedKernel} (h : p.compile = some vk) :
    WellTyped p ∧ Fits gfx1100 p := by
  unfold Prog.compile at h
  split at h
  · rename_i hf; exact (Prog.front_iff p).1 hf
  · cases h

theorem Prog.compile_inv {p : Prog} {vk : VerifiedKernel} (h : p.compile = some vk) :
    ∃ hk, p.elab = some hk ∧ vk.kernel = lowerHKernel hk ∧ GatesMix hk p.waves ∧ CertGates hk := by
  unfold Prog.compile at h
  split at h
  · split at h
    · cases h
    · rename_i hk he
      split at h
      · cases h
      · split at h
        · rename_i hG
          cases h
          exact ⟨hk, he, rfl, gatesMix_of_semGates hG.1, hG.2⟩
        · cases h
  · cases h

/-- `compile` succeeds as soon as the front end accepts, elaboration succeeds and every gate
passes (used to close the gates one by one by kernel evaluation). -/
theorem Prog.compile_isSome_of {p : Prog} {hk : HKernel} (hf : p.front = true) (he : p.elab = some hk)
    (hS : (checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body).isSome = true)
    (hG : semGates hk p.waves = true) (hC : CertGates hk) : p.compile.isSome = true := by
  obtain ⟨pst, hpst⟩ := Option.isSome_iff_exists.1 hS
  unfold Prog.compile
  simp only [hf, ↓reduceIte, he]
  split
  · rename_i h; rw [h] at hpst; cases hpst
  · rw [dif_pos ⟨hG, hC⟩]; rfl

/-! ## Structural facts of elaborated kernels -/

theorem hasScalarLeaf_of_frag : ∀ s : HStmt, wgMatFragment s = true → hasScalarLeaf s = false := by
  intro s
  induction s <;> simp_all [wgMatFragment, hasScalarLeaf]

theorem storeTileTids_of_frag : ∀ s : HStmt, wgMatFragment s = true → s.storeTileTids = [] := by
  intro s
  induction s <;> simp_all [wgMatFragment, HStmt.storeTileTids]

/-- Kernel-argument layout of the IR launch, in tile terms: one 64-bit pointer per buffer, then the
`u32` parameters (size parameters `collectLins p`, then the kernel scalars). -/
def TileKernarg (p : Prog) (K : KLaunch) : Prop :=
  (∀ idx, idx < p.bufs.length →
    K.kernarg (8 * idx) = (bvSplitPtr64 (K.ptrs idx)).1 ∧
    K.kernarg (8 * idx + 4) = (bvSplitPtr64 (K.ptrs idx)).2) ∧
  (∀ j, j < (collectLins p).length + p.body.nScalars →
    K.kernarg (8 * p.bufs.length + 4 * j) = K.u32s j)

theorem kernarg_of_tile {p : Prog} {hk : HKernel} {K : KLaunch} (he : p.elab = some hk)
    (h : TileKernarg p K) : HKernelKernargMatches hk K.ptrs K.u32s K.kernarg := by
  obtain ⟨c, bd, hc, -, rfl⟩ := elab_inv he
  have hl : (c.kernel p p.body.nScalars bd).tensors.length = p.bufs.length := by
    simp [ECtx.kernel]
  have hu : (c.kernel p p.body.nScalars bd).u32Params.length =
      (collectLins p).length + p.body.nScalars := by
    simp [ECtx.kernel, ECtx.u32Names, mkCtx_lins hc]
  exact ⟨fun idx hi => h.1 idx (hl ▸ hi), fun j hj => by rw [hl]; exact h.2 j (hu ▸ hj)⟩

/-! ## Matrix store bounds from the typing -/

section StoreBounds

variable {NW : Nat} {u32s : Nat → BitVec 32} {wgX wgY : Nat}

theorem hsb_nil : HStoreBoundsOk NW [] u32s wgX wgY := fun _ _ _ h => absurd h List.not_mem_nil

theorem hsb_append {a b : List (Nat × Nat × MatrixTileSpec)} (ha : HStoreBoundsOk NW a u32s wgX wgY)
    (hb : HStoreBoundsOk NW b u32s wgX wgY) : HStoreBoundsOk NW (a ++ b) u32s wgX wgY :=
  fun t l lay h => (List.mem_append.1 h).elim (ha t l lay) (hb t l lay)

theorem hsb_seqN (f : Nat → HStmt) : ∀ n, (∀ k, k < n → HStoreBoundsOk NW (f k).storeSites u32s wgX wgY) →
    HStoreBoundsOk NW (seqN f n).storeSites u32s wgX wgY
  | 0, _ => hsb_nil
  | n + 1, h => hsb_append (hsb_seqN f n fun k hk => h k (by omega)) (h n (by omega))

theorem epiStmt_storeSites (r : TileReg) (nL : Nat) : ∀ e : EpilogueAst, (epiStmt r nL e).storeSites = []
  | .id | .exp2 | .square | .scale _ | .bias _ | .clampLo _ | .relu => rfl
  | .seq a b => by
      simp [epiStmt, HStmt.storeSites, epiStmt_storeSites r nL a, epiStmt_storeSites r nL b]

/-- Bounds of one accumulator store site (`layC`) from the tile's row / column extents. -/
theorem layC_bounds {g : AccGeo} {sr sc ld rows cols : Nat} (hra : g.ra = g.wc) (hcb : g.cb = g.wr)
    (hgrid : g.wr * g.wc = NW) (hwc : 0 < g.wc) (hsr : sr < g.ra) (hsc : sc < g.cb)
    (hR : 16 * (NW * wgY) + 16 * NW ≤ rows) (hC : 16 * (NW * wgX) + 16 * NW ≤ cols) (hcl : cols ≤ ld)
    (h32 : 4 * (rows * ld + ld) < 2 ^ 32) (w : Fin NW) :
    evalStoreColBase (layC NW g sr sc) wgX NW + 16 * waveGridCol w.val (layC NW g sr sc) + 16 ≤ ld ∧
    4 * ((evalStoreRowBase (layC NW g sr sc) wgX wgY NW u32s + 16 * waveGridRow w.val (layC NW g sr sc)
        + 16) * ld + (evalStoreColBase (layC NW g sr sc) wgX NW + 16 * waveGridCol w.val (layC NW g sr sc)
        + 16)) < 2 ^ 32 := by
  have hq : w.val / g.wc < g.wr := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, hgrid]; exact w.isLt)
  have hq' : w.val % g.wc < g.wc := Nat.mod_lt _ hwc
  have hgr : waveGridRow w.val (layC NW g sr sc) < NW := by
    simp only [layC, waveGridRow]
    have : g.ra * (w.val / g.wc + 1) ≤ g.ra * g.wr := Nat.mul_le_mul_left _ hq
    rw [hra] at this hsr ⊢
    rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm g.wc g.wr, hgrid] at this
    omega
  have hgc : waveGridCol w.val (layC NW g sr sc) < NW := by
    simp only [layC, waveGridCol]
    have : g.cb * (w.val % g.wc + 1) ≤ g.cb * g.wc := Nat.mul_le_mul_left _ hq'
    rw [hcb] at this hsc ⊢
    rw [Nat.mul_add, Nat.mul_one, hgrid] at this
    omega
  have hrm : (layC NW g sr sc).rowMode = .byWg := rfl
  simp only [evalStoreColBase, evalStoreRowBase, hrm]
  generalize waveGridRow w.val (layC NW g sr sc) = gr at *
  generalize waveGridCol w.val (layC NW g sr sc) = gc at *
  have hrow : 16 * (NW * wgY) + 16 * gr + 16 ≤ rows := by omega
  have hm : (16 * (NW * wgY) + 16 * gr + 16) * ld ≤ rows * ld := Nat.mul_le_mul_right _ hrow
  constructor <;> omega

/-- `InDim` of an iterator-free index does not depend on the scope. -/
theorem InDim.bound_noIters {p : Prog} {σ : Scope} {e : AExpr} {ext : Nat} {d : Lin}
    (h : InDim p σ e ext d) (he : e.its = []) {L : Launch}
    (hf : ∀ f ∈ p.facts, f.1.eval L.P ≤ f.2.eval L.P) {bx by_ : Nat} (hbx : bx < p.gridX.eval L.P)
    (hby : by_ < p.gridY.eval L.P) : e.eval bx by_ (fun _ => 0) + ext ≤ d.eval L.P := by
  have h' : InDim p [] e ext d := by
    unfold InDim AExpr.hi at h ⊢
    rw [he] at h ⊢
    simpa only [AExpr.tripsOf] using h
  exact h'.bound hf ⟨hbx, hby, fun i t ht => by simp at ht⟩

variable {c : ECtx} {p : Prog} {nS : Nat} {L : Launch} {sz : Nat → Nat} {hbm0 : BitVec 64 → BitVec 32}
  {ptrs : Nat → BitVec 64}

/-- **Store bounds of elaborated statements**: every `storeMatrixTile` site of an elaborated
well-typed statement satisfies the arithmetic store bounds of the machine theorem at every block of
the grid. -/
theorem elabS_storeBounds (hc : CtxOk c p) (hI : IRLaunch p c.lins L sz hbm0 ptrs u32s)
    (hf : ∀ f ∈ p.facts, f.1.eval L.P ≤ f.2.eval L.P) (hbx : wgX < p.gridX.eval L.P)
    (hby : wgY < p.gridY.eval L.P) :
    ∀ (s : Stmt) (σ : Scope) (Γ Γ' : Ctx) (sc : List Nat) (h : HStmt), HasType p σ Γ s Γ' →
      c.elabS p nS sc s = some h → HStoreBoundsOk p.waves h.storeSites u32s wgX wgY := by
  intro s
  induction s with
  | «skip» => intro _ _ _ sc h _ he; simp [ECtx.elabS] at he; subst he; exact hsb_nil
  | «barrier» => intro _ _ _ sc h _ he; simp [ECtx.elabS] at he; subst he; exact hsb_nil
  | «seq» a b iha ihb =>
      intro σ Γ Γ' sc h hT he
      obtain ⟨y, z, hy, hz, rfl⟩ := elabS_seq_inv he
      cases hT with
      | seq ha hb => exact hsb_append (iha _ _ _ _ _ ha hy) (ihb _ _ _ _ _ hb hz)
      | leaf hl _ => simp [Stmt.isLeaf] at hl
  | «loop» it tr stg bdy ih =>
      intro σ Γ Γ' sc h hT he
      obtain ⟨-, -, j, hb, -, hb1, -, -, rfl⟩ := elabS_loop_inv he
      cases hT with
      | loop _ hB _ =>
          simp only [HStmt.storeSites, List.append_nil]
          exact ih _ _ _ _ _ hB hb1
      | leaf hl _ => simp [Stmt.isLeaf] at hl
  | «ite» cnd a b iha ihb => intro _ _ _ sc h _ he; simp [ECtx.elabS] at he
  | «copy» src dst mask =>
      intro σ Γ Γ' sc h hT he
      cases src <;> cases dst <;> cases mask <;> simp only [ECtx.elabS] at he <;> try cases he
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, rfl⟩ := elabLoad_inv he
        exact hsb_seqN _ _ fun _ _ => by simp only [HStmt.storeSites]; exact hsb_nil
      · rename_i f v r col
        obtain ⟨V, B, g, j, hv, hg, hj, hcond, rfl⟩ := elabStore_inv he
        obtain ⟨-, -, -, -, -, -, hle, -, hra, hcb, rfl, rfl⟩ := hcond
        obtain ⟨hV, -⟩ := viewBuf_spec hv
        obtain ⟨F, hF, hgo⟩ := hc.geo hg
        have hLeaf : LeafOk p σ Γ (.copy (.fr f) (.view v { cy := 16 * p.waves } { cx := 16 * p.waves }) false) := by
          cases hT with
          | leaf _ hl => exact hl
        obtain ⟨RC, hRC, hL1⟩ := OptP.elim hLeaf
        have hRC' : RC = (F.rows, F.cols) := by
          simp [Prog.copyShape, Prog.locShape, hF] at hRC; exact hRC.symm
        subst hRC'
        obtain ⟨_, -, hL2⟩ := OptP.elim hL1
        obtain ⟨_, -, hL3⟩ := OptP.elim hL2
        obtain ⟨-, hDst, -⟩ := hL3
        simp only [Prog.DstOk] at hDst
        obtain ⟨VB, hVB, -, hin, -⟩ := OptP.elim hDst
        rw [hv] at hVB
        cases hVB
        rcases hin with hfalse | ⟨hr, hcol⟩
        · cases hfalse
        have hFr : F.rows = 16 * p.waves := by rw [hgo.rows, hra, Nat.mul_assoc, hgo.grid]
        have hFc : F.cols = 16 * p.waves := by
          rw [hgo.cols, hcb, Nat.mul_assoc, Nat.mul_comm g.wc g.wr, hgo.grid]
        have hR : 16 * (p.waves * wgY) + 16 * p.waves ≤ V.rows.eval L.P := by
          have e : AExpr.eval { cy := 16 * p.waves } wgX wgY (fun _ => 0) = 16 * (p.waves * wgY) := by
            simp [AExpr.eval, wsum]; ring
          have := hr.bound_noIters rfl hf hbx hby
          rw [e, hFr] at this; exact this
        have hC : 16 * (p.waves * wgX) + 16 * p.waves ≤ V.cols.eval L.P := by
          have e : AExpr.eval { cx := 16 * p.waves } wgX wgY (fun _ => 0) = 16 * (p.waves * wgX) := by
            simp [AExpr.eval, wsum]; ring
          have := hcol.bound_noIters rfl hf hbx hby
          rw [e, hFc] at this; exact this
        have hViews := hI.views V (List.mem_of_getElem? hV)
        obtain ⟨hrs32, hu32j⟩ := hI.params j V.rs (linIdx?_spec hj)
        have hcolsle : V.cols.eval L.P ≤ V.rs.eval L.P := ((Lin.leB_iff _ _).1 hle).eval_le L.P
        have hld : (u32s j).toNat = V.rs.eval L.P := by
          rw [hu32j, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hrs32]
        have hwc : 0 < g.wc := by
          have := hgo.pow2
          rcases Nat.eq_zero_or_pos g.wc with h0 | h0
          · rw [h0] at this; simp at this
          · exact h0
        refine hsb_seqN _ _ fun k hk => ?_
        obtain ⟨hsr, hsc⟩ := div_mod_lt (show k < g.ra * g.cb from hk)
        intro t l lay hmem
        simp only [HStmt.storeSites, List.mem_singleton, Prod.mk.injEq] at hmem
        obtain ⟨rfl, rfl, rfl⟩ := hmem
        rw [hld]
        exact ⟨fun w => (layC_bounds (u32s := u32s) hra hcb hgo.grid hwc hsr hsc hR hC hcolsle hViews.2 w).1,
          fun w => (layC_bounds (u32s := u32s) hra hcb hgo.grid hwc hsr hsc hR hC hcolsle hViews.2 w).2⟩
  | «fill» dst w =>
      intro _ _ _ sc h _ he
      cases dst <;> simp only [ECtx.elabS] at he <;> try cases he
      simp only [Option.bind_eq_some_iff] at he
      obtain ⟨g, -, hg⟩ := he
      split at hg
      · cases hg; exact hsb_seqN _ _ fun _ _ => hsb_nil
      · cases hg
  | «gemm» a b cc =>
      intro _ _ _ sc h _ he
      cases a <;> cases b <;> simp only [ECtx.elabS] at he <;> try cases he
      obtain ⟨_, _, _, _, _, _, _, rfl⟩ := elabGemm_inv he
      refine hsb_seqN _ _ fun t _ => ?_
      simp only [ECtx.gemmStep, HStmt.storeSites]
      exact hsb_append (hsb_seqN _ _ fun _ _ => hsb_nil)
        (hsb_append (hsb_seqN _ _ fun _ _ => hsb_nil) (hsb_seqN _ _ fun _ _ => hsb_nil))
  | «map» => intro _ _ _ sc h _ he; simp [ECtx.elabS] at he
  | «epi» f e =>
      intro _ _ _ sc h _ he
      simp only [ECtx.elabS, Option.map_eq_some_iff] at he
      obtain ⟨g, -, rfl⟩ := he
      exact hsb_seqN _ _ fun _ _ => by rw [epiStmt_storeSites]; exact hsb_nil
  | «reduce» => intro _ _ _ sc h _ he; simp [ECtx.elabS] at he

end StoreBounds

/-! ## The end-to-end theorem -/

section Sound

variable [HwFp]

/-- **Tile-level postcondition** on the final HBM of block `(K.wgX, K.wgY)`: the block's write log
of the tile semantics at the output addresses, the launch HBM at every other address. -/
def TileOut (p : Prog) (L : Launch) (K : KLaunch) (h : BitVec 64 → BitVec 32) : Prop :=
  ∃ st, blockRun hwModel p L K.wgX K.wgY = some st ∧
    (∀ b n w, st.out b n = some w → h (addr4 K.ptrs b n) = w) ∧
    (∀ a, (∀ b n, st.out b n ≠ none → addr4 K.ptrs b n ≠ a) → h a = K.hbm a)

theorem InflightSound.mono {NW : Nat} {vk : VerifiedKernel} {nb : ByteArray}
    {st : BvWorkgroupState NW 32} {P Q : (BitVec 64 → BitVec 32) → Prop} (hPQ : ∀ h, P h → Q h)
    (hs : InflightSound NW vk nb st P) : InflightSound NW vk nb st Q :=
  ⟨fun stF hr => hPQ _ (hs.1 stF hr), hs.2.1, hs.2.2.1, hs.2.2.2⟩

/-- The launch conditions of the machine theorem hold for elaborated well-typed programs: kernarg
layout from `TileKernarg`; the interpreter succeeds (A3: from `elab_correct`); scalar conditions
vacuous; store bounds from the typing. -/
theorem launchOkMix_of_elab (p : Prog) (hk : HKernel) (he : p.elab = some hk) (hW : WellTyped p)
    (L : Launch) (hL : LaunchPre p L) (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch p (collectLins p) L sz K.hbm K.ptrs K.u32s) (hka : TileKernarg p K)
    (hbx : K.wgX < p.gridX.eval L.P) (hby : K.wgY < p.gridY.eval L.P) :
    LaunchOkMix hk p.waves K := by
  obtain ⟨_, t, _, ht, -⟩ := elab_correct p hk he hW L hL K.wgX K.wgY hbx hby sz K.hbm K.ptrs K.u32s hI K.wgZ
  obtain ⟨c, bd, hc, hb, rfl⟩ := elab_inv he
  have hfr := elabS_frag p.body [] bd hb
  have hok := mkCtx_ok hc
  obtain ⟨Γ, hT⟩ := hW.2.1
  refine ⟨kernarg_of_tile he hka, by rw [initOf, ht]; rfl, fun h => ?_, ?_, ?_⟩
  · have : hasScalarLeaf bd = false := hasScalarLeaf_of_frag bd hfr
    simp [ECtx.kernel, hasScalarLeaf, this] at h
  · intro t t' _ _ _ h
    have : bd.storeTileTids = [] := storeTileTids_of_frag bd hfr
    simp [ECtx.kernel, HStmt.storeTileTids, this] at h
  · show HStoreBoundsOk p.waves bd.storeSites K.u32s K.wgX K.wgY
    rw [← mkCtx_lins hc] at hI
    exact elabS_storeBounds hok hI hL.1 hbx hby p.body [] [] Γ [] bd hT hb

/-- **End-to-end theorem of the tile compiler (per workgroup).** For a tile program that compiles
to `vk` (hence well-typed: `Prog.compile_front`), every tile launch `L` meeting the launch precondition, every IR launch `K`
representing it (`IRLaunch`: buffer placement, inputs, view bounds, parameters; `TileKernarg`:
kernel-argument layout) at a block `(K.wgX, K.wgY)` of the grid, and every hardware launch state
agreeing with the ABI: every complete free-running in-flight run of the emitted binary writes
exactly the tile semantics' output of the block and leaves every other HBM address unchanged; a
complete run exists; the machine never deadlocks; ELF certificate. -/
theorem Prog.compile_sound (p : Prog) (vk : VerifiedKernel) (hc : p.compile = some vk)
    (L : Launch) (hL : LaunchPre p L) (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch p (collectLins p) L sz K.hbm K.ptrs K.u32s) (hka : TileKernarg p K)
    (hbx : K.wgX < p.gridX.eval L.P) (hby : K.wgY < p.gridY.eval L.P)
    (noteBytes : ByteArray) (stLaunch : BvWorkgroupState p.waves 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi K.hbm K.kernarg
      (BitVec.ofNat 32 K.wgX) (BitVec.ofNat 32 K.wgY) (BitVec.ofNat 32 K.wgZ) stLaunch) :
    InflightSound p.waves vk noteBytes stLaunch (TileOut p L K) := by
  have hW := (Prog.compile_front hc).1
  obtain ⟨hk, he, hvk, hG, -⟩ := Prog.compile_inv hc
  have hLo := launchOkMix_of_elab p hk he hW L hL sz K hI hka hbx hby
  obtain ⟨st, t, hst, ht, hout, hfr, -⟩ :=
    elab_correct p hk he hW L hL K.wgX K.wgY hbx hby sz K.hbm K.ptrs K.u32s hI K.wgZ
  have hPost : ∀ h, OpLean.Compiler.IR.Spec hk p.waves K h → TileOut p L K h := by
    rintro h ⟨t', ht', rfl⟩
    have : t' = t := Option.some.inj (ht'.symm.trans ht)
    subst this
    exact ⟨st, hst, hout, hfr⟩
  obtain ⟨c, bd, hcx, -, -⟩ := elab_inv he
  obtain ⟨n, hn⟩ : ∃ n, p.waves = n + 2 := ⟨p.waves - 2, by have := (mkCtx_ok hcx).waves; omega⟩
  revert stLaunch hPost hG hLo
  rw [hn]
  intro stLaunch hLaunch hG hLo hPost
  exact InflightSound.mono hPost
    (HKernel.compile_sound_mix hk n vk noteBytes hvk hG K hLo stLaunch hLaunch)

end Sound

end OpLean.TileLang
