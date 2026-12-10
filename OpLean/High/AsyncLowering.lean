/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncLoweringDefs
public import OpLean.High.AsyncTagged
public import OpLean.High.MultiWaveMatrixRefinement

/-!
# Asynchronous Executions of Lowered Kernels (`OpLean.High.AsyncLowering`)

For a cooperative-matrix kernel whose body passes `HStmt.asyncOk` (and the structured barrier
checks), every asynchronous execution of the instruction trace of the lowered kernel, with waves
running freely between barriers, ends in the lock-step state. Hence the functional postcondition of
`lowerHKernelRaw_wgMatrix_bvWgGStmtWP` holds for all of them.

* `LeafLemmas`: the two leaf results (ordinary leaves and output stores) taken as a hypothesis.
* `HStmt.asyncOk_traced`: structural induction over kernel bodies (`seq`, `parGrid`,
  `syncThreads`, `pipelinedLoop`), producing a justified tag list for every trace.
* `lowerHKernelRaw_trace_drf`: the trace of the whole lowered kernel (ABI prologue and body) is
  data-race free along its lock-step run.
* `lowerHKernelRaw_async_refines`, `lowerHKernel_async_refines`: functional correctness under every
  asynchronous execution, before and after wait insertion.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. The Leaf Interface
-- ===========================================================================

/-- The two leaf results the structural induction needs (proved in `AsyncLeaves`,
`AsyncStoreLeaf`). -/
structure LeafLemmas (hk : HKernel) (NW : Nat) (hs : MatrixAddrHoistSpec)
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites) : Prop where
  leaf : ∀ (s : HStmt) (li : List (Nat × Nat)) (live : Bool),
    s.hasStoreMatrixTile = false → s.asyncLeafOk hk NW hs li live = true →
    (∀ x ∈ s.smemOps, x ∈ hk.body.smemOps) → s.smemWaveSelOk NW = true →
    LeafTraced hk NW hs env li live s
  store : ∀ (srcAcc : TileReg) (tid ld perStoreElems perStoreTx : Nat) (width : GWidth)
    (lay : MatrixTileSpec) (li : List (Nat × Nat)) (live : Bool),
    storeLeafOk hk NW tid ld lay = true → (tid, ld, lay) ∈ sites → storeLayoutCanonical lay = true →
    LeafTraced hk NW hs env li live
      (.storeMatrixTile srcAcc tid ld perStoreElems perStoreTx width lay)

-- ===========================================================================
-- 2. The Register Invariant across Loop Headers and Latches
-- ===========================================================================

variable {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}

omit [OpLean.Lang.HwFp] in
/-- Setting the condition flag keeps every register of `MInv`. -/
private theorem MInv.setScc {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX wgY : Nat}
    {live : Bool} {st : BvWorkgroupState NW 32} (h : MInv hk NW hs ptrs u32s wgX wgY live st)
    (b : Bool) : MInv hk NW hs ptrs u32s wgX wgY live (setAllWavesScc st b) :=
  ⟨h.wgX_eq, h.wgY_eq, h.ptrs_eq, h.u32s_eq, h.lane_eq, h.hoist⟩

omit [OpLean.Lang.HwFp] in
/-- Incrementing a loop counter at `s36` or above keeps every register of `MInv`. -/
private theorem MInv.bump {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX wgY : Nat}
    {live : Bool} {st : BvWorkgroupState NW 32} (hU : hk.u32Params.length ≤ 16) {it : Nat}
    (hit : 36 ≤ it) (h : MInv hk NW hs ptrs u32s wgX wgY live st) :
    MInv hk NW hs ptrs u32s wgX wgY live (bumpAllWavesIter st it) where
  wgX_eq w := by
    show bvSetIdx (st.waves w).sgprs it _ 2 = _
    rw [bvSetIdx_of_ne _ _ (by omega)]; exact h.wgX_eq w
  wgY_eq w := by
    show bvSetIdx (st.waves w).sgprs it _ 3 = _
    rw [bvSetIdx_of_ne _ _ (by omega)]; exact h.wgY_eq w
  ptrs_eq w idx hidx := by
    show bvAddr64 (bvSetIdx (st.waves w).sgprs it _ (physPtrSaddr idx))
      (bvSetIdx (st.waves w).sgprs it _ (physPtrSaddr idx + 1)) = _
    rw [bvSetIdx_of_ne _ _ (by unfold physPtrSaddr; omega),
      bvSetIdx_of_ne _ _ (by unfold physPtrSaddr; omega)]
    exact h.ptrs_eq w idx hidx
  u32s_eq w j hj := by
    show bvSetIdx (st.waves w).sgprs it _ (20 + j) = _
    rw [bvSetIdx_of_ne _ _ (by omega)]; exact h.u32s_eq w j hj
  lane_eq := h.lane_eq
  hoist := h.hoist

-- ===========================================================================
-- 3. The Loop of a `pipelinedLoop`
-- ===========================================================================

/-- The unrolled loop of a lowered `pipelinedLoop` (the `pingPong` with prologue `skip`) carries
loop tags, given the per-run results for the two stages and the epilogue. -/
private theorem loop_traced {sites : List (Nat × Nat × MatrixTileSpec)}
    {env : HMatUnrollEnv NW sites} (hU : hk.u32Params.length ≤ 16) {tag : String}
    {iS lS : Nat} {ht : GDimExpr} {g0 g1 gE : GStmt} {s0 s1 e : HStmt} (hctr : 36 ≤ iS)
    (h0 : ∀ (st : BvWorkgroupState NW 32) (tr : MProg 32),
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY true st → GTrace g0 st tr →
      ∃ tags, TraceTagged hk NW env tr st tags ∧ TagSpec NW s0 tags ∧
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY true (MProg.lockRun tr st))
    (h1 : ∀ (st : BvWorkgroupState NW 32) (tr : MProg 32),
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY true st → GTrace g1 st tr →
      ∃ tags, TraceTagged hk NW env tr st tags ∧ TagSpec NW s1 tags ∧
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY true (MProg.lockRun tr st))
    (hE : ∀ (st : BvWorkgroupState NW 32) (tr : MProg 32),
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY true st → GTrace gE st tr →
      ∃ tags, TraceTagged hk NW env tr st tags ∧ TagSpec NW e tags ∧
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY true (MProg.lockRun tr st)) :
    ∀ (n : Nat) (S : BvWorkgroupState NW 32) (trL : MProg 32), trL.length ≤ n →
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY true S →
      GTrace (.pingPong tag iS lS ht .skip g0 g1 gE) S trL →
      ∃ tl, TraceTagged hk NW env trL S tl ∧ LoopTags NW s0 s1 e tl ∧
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY true (MProg.lockRun trL S) := by
  intro n
  induction n with
  | zero =>
      intro S trL hlen _ hL
      rcases GTrace.pingPongLoop_iff.1 hL with ⟨_, trE, _, rfl⟩ | ⟨_, tr0, tr1, trRest, _, _, _, rfl⟩
      · simp at hlen
      · simp at hlen
  | succ n ih =>
      intro S trL hlen hM hL
      rcases GTrace.pingPongLoop_iff.1 hL with
        ⟨_, trE, hE', rfl⟩ | ⟨_, tr0, tr1, trRest, h0', h1', hR, rfl⟩
      · obtain ⟨te, hTE, hSE, hME⟩ := hE _ _ (hM.setScc false) hE'
        refine ⟨MTagItem.op {} :: te,
          TraceTagged.op (MTag.fpOk_default_of_empty _ _ fun _ => rfl) ?_, LoopTags.exit hSE, ?_⟩
        · rw [MProg.lockRun_setScc]; exact hTE
        · rw [MProg.lockRun_cons_setScc]; exact hME
      · obtain ⟨t0, hT0, hS0, hM0⟩ := h0 _ _ (hM.setScc true) h0'
        obtain ⟨t1, hT1, hS1, hM1⟩ := h1 _ _ hM0 h1'
        have hlen' : trRest.length ≤ n := by simp at hlen; omega
        obtain ⟨tl, hTR, hLR, hMR⟩ := ih _ _ hlen' (MInv.bump hU hctr hM1) hR
        refine ⟨MTagItem.op {} :: (t0 ++ t1 ++ MTagItem.op {} :: tl),
          TraceTagged.op (MTag.fpOk_default_of_empty _ _ fun _ => rfl) ?_,
          LoopTags.iter hS0 hS1 hLR, ?_⟩
        · rw [MProg.lockRun_setScc]
          refine TraceTagged.append (TraceTagged.append hT0 hT1) ?_
          rw [MProg.lockRun_append]
          exact TraceTagged.op (MTag.fpOk_default_of_empty _ _ fun _ => rfl)
            (by rw [MProg.lockRun_bumpIter]; exact hTR)
        · rw [MProg.lockRun_cons_setScc, MProg.lockRun_append, MProg.lockRun_append,
            MProg.lockRun_cons_bumpIter]
          exact hMR

-- ===========================================================================
-- 4. Structural Induction over Kernel Bodies
-- ===========================================================================

/-- **Structural induction**: every statement passing `HStmt.asyncOk` has, for every lock-step
trace of its lowered code from a state satisfying `MInv`, a justified tag list covered by its
structured checks, and re-establishes `MInv`. -/
theorem HStmt.asyncOk_traced {sites : List (Nat × Nat × MatrixTileSpec)}
    {env : HMatUnrollEnv NW sites}
    (ctx : AsyncCtx hk NW hs) (L : LeafLemmas hk NW hs env) :
    ∀ (s : HStmt) (li : List (Nat × Nat)) (live : Bool),
      s.asyncOk hk NW hs li live = true →
      (∀ x ∈ s.smemOps, x ∈ hk.body.smemOps) → (∀ x ∈ s.storeSites, x ∈ sites) →
      s.smemWaveSelOk NW = true → s.storeLayoutsOk = true →
      LeafTraced hk NW hs env li live s := by
  intro s
  induction s with
  | seq a b iha ihb =>
      intro li live hA hSm hSites hSel hLay st tr hM hT
      simp only [HStmt.asyncOk, Bool.and_eq_true] at hA
      simp only [HStmt.smemWaveSelOk, Bool.and_eq_true] at hSel
      simp only [HStmt.storeLayoutsOk, Bool.and_eq_true] at hLay
      simp only [lowerHStmtRawAux] at hT
      obtain ⟨tr₁, tr₂, h₁, h₂, rfl⟩ := GTrace.seq_iff.1 hT
      obtain ⟨t₁, hT₁, hS₁, hM₁⟩ := iha li live hA.1
        (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
        (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.1 hLay.1 st tr₁ hM h₁
      obtain ⟨t₂, hT₂, hS₂, hM₂⟩ := ihb li _ hA.2
        (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
        (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.2 hLay.2 _ tr₂ hM₁ h₂
      refine ⟨t₁ ++ t₂, TraceTagged.append hT₁ hT₂, TagSpec.seq hS₁ hS₂, ?_⟩
      have hb : (live && !(HStmt.seq a b).hasStoreMatrixTile) =
          ((live && !a.hasStoreMatrixTile) && !b.hasStoreMatrixTile) := by
        simp only [HStmt.hasStoreMatrixTile]
        cases live <;> cases a.hasStoreMatrixTile <;> cases b.hasStoreMatrixTile <;> rfl
      rw [hb, MProg.lockRun_append]
      exact hM₂
  | parGrid tag dims waves b ih =>
      intro li live hA hSm hSites hSel hLay st tr hM hT
      simp only [lowerHStmtRawAux] at hT
      obtain ⟨t, hTT, hS, hM'⟩ :=
        ih li live hA hSm hSites hSel hLay st tr hM (GTrace.ctaGrid_iff.1 hT)
      exact ⟨t, hTT, TagSpec.parGrid hS, hM'⟩
  | forLoop => intro li live hA; simp [HStmt.asyncOk] at hA
  | condBranch => intro li live hA; simp [HStmt.asyncOk] at hA
  | syncThreads =>
      intro li live _ _ _ _ _ st tr hM hT
      simp only [lowerHStmtRawAux] at hT
      obtain rfl := GTrace.barrier_iff.1 hT
      refine ⟨_, TraceTagged.barrier_single, TagSpec.syncThreads, ?_⟩
      rw [MProg.lockRun_barrier]
      simpa [HStmt.hasStoreMatrixTile] using hM
  | pipelinedLoop tag id ht p s0 s1 e ihp ih0 ih1 ihe =>
      intro li live hA hSm hSites hSel hLay st tr hM hT
      simp only [HStmt.asyncOk, Bool.and_eq_true, Bool.not_eq_true'] at hA
      obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨hlive, hp⟩, hs0⟩, hs1⟩, he⟩, hctr⟩, hpA⟩, h0A⟩, h1A⟩, heA⟩ := hA
      subst hlive
      simp only [HStmt.smemWaveSelOk, Bool.and_eq_true] at hSel
      simp only [HStmt.storeLayoutsOk, Bool.and_eq_true] at hLay
      have hctr' : 36 ≤ physLoopIterSgpr id := by
        simpa [loopCtrOk] using hctr
      simp only [lowerHStmtRawAux] at hT
      obtain ⟨trP, trL, hP, hL, rfl⟩ := GTrace.pingPong_iff_loop.1 hT
      obtain ⟨tP, hTP, hSP, hMP⟩ := ihp li true hpA
        (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
        (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.1.1.1 hLay.1.1.1
        st trP hM hP
      rw [hp] at hMP
      obtain ⟨tl, hTL, hLT, hML⟩ := loop_traced ctx.u32Len hctr'
        (fun st' tr' hM' hT' => by
          obtain ⟨t, a, b, c⟩ := ih0 _ true h0A
            (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
            (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.1.1.2 hLay.1.1.2
            st' tr' hM' hT'
          rw [hs0] at c
          exact ⟨t, a, b, c⟩)
        (fun st' tr' hM' hT' => by
          obtain ⟨t, a, b, c⟩ := ih1 _ true h1A
            (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
            (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.1.2 hLay.1.2
            st' tr' hM' hT'
          rw [hs1] at c
          exact ⟨t, a, b, c⟩)
        (fun st' tr' hM' hT' => by
          obtain ⟨t, a, b, c⟩ := ihe _ true heA
            (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
            (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.2 hLay.2
            st' tr' hM' hT'
          rw [he] at c
          exact ⟨t, a, b, c⟩)
        _ _ trL (Nat.le_refl _) hMP hL
      refine ⟨tP ++ tl, TraceTagged.append hTP hTL, TagSpec.pipelinedLoop hSP hLT, ?_⟩
      have hhas : (HStmt.pipelinedLoop tag id ht p s0 s1 e).hasStoreMatrixTile = false := by
        simp [HStmt.hasStoreMatrixTile, hp, hs0, hs1, he]
      rw [hhas, MProg.lockRun_append]
      exact hML
  | storeMatrixTile srcAcc tid ld pe pt width lay =>
      intro li live hA _ hSites _ hLay
      exact L.store srcAcc tid ld pe pt width lay li live hA
        (hSites _ (by simp [HStmt.storeSites])) hLay
  | _ =>
      intro li live hA hSm _ hSel _
      exact L.leaf _ li live rfl hA hSm hSel

-- ===========================================================================
-- 5. Race Freedom of the Whole Lowered Kernel
-- ===========================================================================

/-- A program without `barrier` statements leaves no barrier in its traces. -/
private theorem GTrace.barrier_not_mem {W : Nat} {g : GStmt} {st : BvWorkgroupState NW W}
    {tr : MProg W} (h : GTrace g st tr) (hb : g.hasBarrier = false) : MItem.barrier ∉ tr := by
  induction h <;> simp_all [GStmt.hasBarrier]

/-- **Race freedom of the lowered kernel**: the instruction trace of `lowerHKernelRaw hk` from the
ABI initial state is data-race free along its lock-step run. -/
theorem lowerHKernelRaw_trace_drf (env : HMatUnrollEnv NW hk.body.storeSites)
    (hHoist : hk.hoistMatrixAddrs = some hs) (L : LeafLemmas hk NW hs env)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (hSafe : SmemLayoutSafe hk.smemTiles NW hk.body = true)
    (hHbm : hk.body.checkSameEpochHbmSafe = true)
    (hLS : hk.body.checkLoadStoreEpochs = true)
    (hAsync : hk.body.asyncOk hk NW hs [] true = true)
    (hPro : (emitAbiLoadPrologue hk).checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true)
    (hProBar : (emitAbiLoadPrologue hk).hasBarrier = false)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk env.ptrs env.u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {tr : MProg 32}
    (hT : GTrace (lowerHKernelRaw hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ)) tr) :
    DrfAlongLockstep tr
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ)) := by
  have hwf' := hwf
  simp only [HKernel.wfForWgMatrixRefinement, Bool.and_eq_true, Bool.not_eq_true',
    beq_iff_eq, decide_eq_true_eq] at hwf'
  rcases hwf' with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hNw1⟩, hNwLe⟩, _⟩, _⟩, _⟩, _⟩, hU32Len⟩, _⟩, _⟩, _⟩, _⟩,
    hBar⟩, _⟩
  have hT' : GTrace (.seq (emitAbiLoadPrologue hk)
      (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles [] hk.body
        hk.hoistMatrixAddrs)) _ tr := hT
  obtain ⟨tr₀, tr₁, h₀, h₁, rfl⟩ := GTrace.seq_iff.1 hT'
  have hPW := abi_init_wgMatrix_prologue hk hwf env.ptrs env.u32s kernarg hka hbmInit
    env.wgX env.wgY wgZ
  dsimp only at hPW
  obtain ⟨tr₀', h₀', hM₀⟩ := bvWgGStmtWP_gtrace hPW
  obtain rfl := GTrace.det (by omega) h₀' h₀
  have hLive : hk.hoistMatrixAddrs.isSome = true := by rw [hHoist]; rfl
  have hHo := hM₀.hoist_ok hLive
  unfold HoistAddrsOk at hHo
  rw [hHoist] at hHo
  have hMInv : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY true
      (MProg.lockRun tr₀' (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ))) :=
    { wgX_eq := hM₀.wgX_eq
      wgY_eq := hM₀.wgY_eq
      ptrs_eq := hM₀.ptrs_eq
      u32s_eq := hM₀.u32s_eq
      lane_eq := hM₀.lane_eq
      hoist := fun _ w l => by
        obtain ⟨-, -, h3, h4, h5, h6, h7⟩ := hHo w l
        exact ⟨h3, h4, h5, h6, h7⟩ }
  have ctx : AsyncCtx hk NW hs := ⟨hHoist, hSafe, hU32Len, hNw1, hNwLe⟩
  have hSel : hk.body.smemWaveSelOk NW = true := by
    have h := hSafe
    simp only [SmemLayoutSafe, Bool.and_eq_true] at h; exact h.1.2
  obtain ⟨_, hHbEq⟩ := Option.isSome_iff_exists.1 hHbm
  have hLay : hk.body.storeLayoutsOk = true := checkSameEpochHbm_implies_storeLayoutsOk hHbEq
  obtain ⟨tB, hTB, hSB, -⟩ := HStmt.asyncOk_traced ctx L hk.body [] true hAsync
    (fun _ h => h) (fun _ h => h) hSel hLay _ tr₁ hMInv h₁
  have hTP := TraceTagged.of_emptyFp (hk := hk) (env := env) tr₀'
    (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
      (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ))
    (h₀.ops_fp_empty hPro)
  have hNoBar := GTrace.barrier_not_mem h₀ hProBar
  refine TraceTagged.drf hSafe hBar hHbm hLS (TraceTagged.append hTP hTB)
    (TagSpec.prepend_untagged ?_ hSB)
  intro x hx
  obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
  cases y with
  | op o => rfl
  | barrier => exact absurd hy hNoBar

-- ===========================================================================
-- 6. Functional Correctness under Every Asynchronous Execution
-- ===========================================================================

/-- **Asynchronous refinement of the raw lowered kernel**: the lowered kernel has an instruction
trace from the ABI initial state, and every asynchronous execution of that trace (waves running
freely between barriers) ends in a state whose memory satisfies the `StrongIR` postcondition. -/
theorem lowerHKernelRaw_async_refines (env : HMatUnrollEnv NW hk.body.storeSites)
    (hHoist : hk.hoistMatrixAddrs = some hs) (L : LeafLemmas hk NW hs env)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (hSafe : SmemLayoutSafe hk.smemTiles NW hk.body = true)
    (hHbm : hk.body.checkSameEpochHbmSafe = true)
    (hLS : hk.body.checkLoadStoreEpochs = true)
    (hAsync : hk.body.asyncOk hk NW hs [] true = true)
    (hPro : (emitAbiLoadPrologue hk).checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true)
    (hProBar : (emitAbiLoadPrologue hk).hasBarrier = false)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk env.ptrs env.u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := env.wgX
        wgY := env.wgY
        ptrs := env.ptrs
        u32s := env.u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params env.u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 } Q) :
    ∃ tr : MProg 32,
      GTrace (lowerHKernelRaw hk)
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState NW 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
            (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF := by
  have hNW : 0 < NW := by
    have hwf' := hwf
    simp only [HKernel.wfForWgMatrixRefinement, Bool.and_eq_true, decide_eq_true_eq] at hwf'
    omega
  obtain ⟨tr, hT, hQ⟩ := bvWgGStmtWP_gtrace
    (lowerHKernelRaw_wgMatrix_bvWgGStmtWP hk hwf env.ptrs env.u32s kernarg hka hbmInit
      env.wgX env.wgY wgZ hExecWP)
  refine ⟨tr, hT, fun stF hEx => ?_⟩
  have hD := lowerHKernelRaw_trace_drf env hHoist L hwf hSafe hHbm hLS hAsync hPro hProBar
    kernarg hka hbmInit wgZ hT
  obtain rfl := MProg.async_eq_lockstep tr hNW hT.ops_local _ stF hD hEx
  obtain ⟨hstF, hm, hq⟩ := hQ
  exact ⟨hstF, hm.hbm_eq, hm.lds_eq, hq⟩

/-- **Asynchronous refinement of the compiled kernel body** (after wait insertion,
`(lowerHKernel hk).body = insertAutoSync hk.arch (lowerHKernelRaw hk)`): wait insertion does not
change traces, so the result of `lowerHKernelRaw_async_refines` carries over. -/
theorem lowerHKernel_async_refines (env : HMatUnrollEnv NW hk.body.storeSites)
    (hHoist : hk.hoistMatrixAddrs = some hs) (L : LeafLemmas hk NW hs env)
    (hwf : hk.wfForWgMatrixRefinement NW = true)
    (hSafe : SmemLayoutSafe hk.smemTiles NW hk.body = true)
    (hHbm : hk.body.checkSameEpochHbmSafe = true)
    (hLS : hk.body.checkLoadStoreEpochs = true)
    (hAsync : hk.body.asyncOk hk NW hs [] true = true)
    (hPro : (emitAbiLoadPrologue hk).checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) = true)
    (hProBar : (emitAbiLoadPrologue hk).hasBarrier = false)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk env.ptrs env.u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      { hbm := hbmInit
        lds := fun _ => 0#32
        wgX := env.wgX
        wgY := env.wgY
        ptrs := env.ptrs
        u32s := env.u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params env.u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 } Q) :
    ∃ tr : MProg 32,
      GTrace (lowerHKernel hk).body
        (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      ∀ stF : BvWorkgroupState NW 32,
        BvWgAsyncExec (MProg.toProg tr)
          ⟨abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
            (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ), fun _ => 0⟩
          ⟨stF, fun _ => tr.length⟩ →
        ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF := by
  obtain ⟨tr, hT, h⟩ := lowerHKernelRaw_async_refines env hHoist L hwf hSafe hHbm hLS hAsync
    hPro hProBar kernarg hka hbmInit wgZ hExecWP
  have hBody : (lowerHKernel hk).body = insertAutoSync hk.arch (lowerHKernelRaw hk) := rfl
  exact ⟨tr, hBody ▸ (GTrace.insertAutoSync_iff hk.arch (lowerHKernelRaw hk) _ tr).2 hT, h⟩

end OpLean.High
