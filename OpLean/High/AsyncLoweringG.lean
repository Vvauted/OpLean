/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncLeavesU
public import OpLean.High.AsyncAuto
public import OpLean.High.InflightEmitCore

/-!
# Generalized Asynchronous Lowering for Hoisted, Unhoisted, and `forLoop` Matrix Kernels
(`OpLean.High.AsyncLoweringG`)

Extends `OpLean.High.AsyncLowering` and `OpLean.High.AsyncAuto` to handle:
* Both hoisted (`hk.hoistMatrixAddrs = some hs`, `live = true`) and unhoisted
  (`hk.hoistMatrixAddrs = none`, `live = false`) cooperative matrix kernels;
* `HStmt.forLoop` (in addition to `HStmt.pipelinedLoop`), used by FlashAttention-2 (`kv_loop`);
* `HStmt.tilePackBf16ToSmem` (via `OpLean.High.AsyncLeavesU`);
* Direct `vk.emitted` `InflightFtRun` delivery via `lowerHKernel_emitted_inflightFt_of_checkG`.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Generalized Body Check (`HStmt.asyncOkG`)
-- ===========================================================================

/-- Decidable check on a `StrongIR` body supporting `seq`, `parGrid`, `syncThreads`,
`pipelinedLoop` (both hoisted and unhoisted), and `forLoop` over `HStmt.asyncLeafOkG` leaves. -/
def HStmt.asyncOkG (hk : HKernel) (NW : Nat) (hs : MatrixAddrHoistSpec) :
    List (Nat × Nat) → Bool → HStmt → Bool
  | li, live, .seq a b =>
      a.asyncOkG hk NW hs li live && b.asyncOkG hk NW hs li (live && !a.hasStoreMatrixTile)
  | li, live, .parGrid _ _ _ b => b.asyncOkG hk NW hs li live
  | li, live, .pipelinedLoop _ id _ p s0 s1 e =>
      !p.hasStoreMatrixTile && !s0.hasStoreMatrixTile && !s1.hasStoreMatrixTile &&
      !e.hasStoreMatrixTile && loopCtrOk (physLoopIterSgpr id) &&
      p.asyncOkG hk NW hs li live &&
      s0.asyncOkG hk NW hs (li ++ [(physLoopIterSgpr id, hk.ctaThreads)]) live &&
      s1.asyncOkG hk NW hs (li ++ [(physLoopIterSgpr id, hk.ctaThreads)]) live &&
      e.asyncOkG hk NW hs li live
  | li, live, .forLoop _ id trips b =>
      let init := emitLoopInit (physLoopIterSgpr id) (physLoopLimSgpr id) trips hk.u32Params
      !b.hasStoreMatrixTile && loopCtrOk (physLoopIterSgpr id) &&
      !init.hasBarrier &&
      init.checkAll (instrKeeps live) loopCtrOk &&
      init.checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) &&
      b.asyncOkG hk NW hs (li ++ [(physLoopIterSgpr id, hk.ctaThreads)]) live
  | _, _, .syncThreads => true
  | _, _, .condBranch .. => false
  | li, live, s => s.asyncLeafOkG hk NW hs li live

-- ===========================================================================
-- 2. Register Invariant Across Loop Headers & Latches (Parametric in `live`)
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem MInv.setSccG {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX wgY : Nat}
    {live : Bool} {st : BvWorkgroupState NW 32} (h : MInv hk NW hs ptrs u32s wgX wgY live st)
    (b : Bool) : MInv hk NW hs ptrs u32s wgX wgY live (setAllWavesScc st b) :=
  ⟨h.wgX_eq, h.wgY_eq, h.ptrs_eq, h.u32s_eq, h.lane_eq, h.hoist⟩

omit [OpLean.Lang.HwFp] in
private theorem MInv.bumpG {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32} {wgX wgY : Nat}
    {live : Bool} {st : BvWorkgroupState NW 32} (hU : hk.u32Params.length ≤ regMapU32Slots) {it : Nat}
    (hit : 36 ≤ it) (h : MInv hk NW hs ptrs u32s wgX wgY live st) :
    MInv hk NW hs ptrs u32s wgX wgY live (bumpAllWavesIter st it) where
  wgX_eq w := by
    show bvSetIdx (st.waves w).sgprs it _ 2 = _
    rw [bvSetIdx_of_ne _ _ (by omega)]; exact h.wgX_eq w
  wgY_eq w := by
    show bvSetIdx (st.waves w).sgprs it _ 3 = _
    rw [bvSetIdx_of_ne _ _ (by omega)]; exact h.wgY_eq w
  ptrs_eq w idx hidx := by
    have := Nat.mod_lt idx (by decide : 8 > 0)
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
-- 3. Unrolled Loop Trace Tagging for `pipelinedLoop` and `forLoop`
-- ===========================================================================

private theorem pingPongLoop_tracedG {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    (hU : hk.u32Params.length ≤ regMapU32Slots) {live : Bool} {tag : String}
    {iS lS : Nat} {ht : GDimExpr} {g0 g1 gE : GStmt} {s0 s1 e : HStmt} (hctr : 36 ≤ iS)
    (h0 : ∀ (st : BvWorkgroupState NW 32) (tr : MProg 32),
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live st → GTrace g0 st tr →
      ∃ tags, TraceTagged hk NW env tr st tags ∧ TagSpec NW s0 tags ∧
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live (MProg.lockRun tr st))
    (h1 : ∀ (st : BvWorkgroupState NW 32) (tr : MProg 32),
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live st → GTrace g1 st tr →
      ∃ tags, TraceTagged hk NW env tr st tags ∧ TagSpec NW s1 tags ∧
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live (MProg.lockRun tr st))
    (hE : ∀ (st : BvWorkgroupState NW 32) (tr : MProg 32),
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live st → GTrace gE st tr →
      ∃ tags, TraceTagged hk NW env tr st tags ∧ TagSpec NW e tags ∧
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live (MProg.lockRun tr st)) :
    ∀ (n : Nat) (S : BvWorkgroupState NW 32) (trL : MProg 32), trL.length ≤ n →
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live S →
      GTrace (.pingPong tag iS lS ht .skip g0 g1 gE) S trL →
      ∃ tl, TraceTagged hk NW env trL S tl ∧ LoopTags NW s0 s1 e tl ∧
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live (MProg.lockRun trL S) := by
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
      · obtain ⟨te, hTE, hSE, hME⟩ := hE _ _ (hM.setSccG false) hE'
        refine ⟨MTagItem.op {} :: te,
          TraceTagged.op (MTag.fpOk_default_of_empty _ _ fun _ => rfl) ?_, LoopTags.exit hSE, ?_⟩
        · rw [MProg.lockRun_setScc]; exact hTE
        · rw [MProg.lockRun_cons_setScc]; exact hME
      · obtain ⟨t0, hT0, hS0, hM0⟩ := h0 _ _ (hM.setSccG true) h0'
        obtain ⟨t1, hT1, hS1, hM1⟩ := h1 _ _ hM0 h1'
        have hlen' : trRest.length ≤ n := by simp at hlen; omega
        obtain ⟨tl, hTR, hLR, hMR⟩ := ih _ _ hlen' (MInv.bumpG hU hctr hM1) hR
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

private theorem forRange_tracedG {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    (hU : hk.u32Params.length ≤ regMapU32Slots) {live : Bool} {tag : String}
    {iS lS : Nat} {trips : GDimExpr} {gB : GStmt} {b : HStmt} (hctr : 36 ≤ iS)
    (hB : ∀ (st : BvWorkgroupState NW 32) (tr : MProg 32),
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live st → GTrace gB st tr →
      ∃ tags, TraceTagged hk NW env tr st tags ∧ TagSpec NW b tags ∧
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live (MProg.lockRun tr st)) :
    ∀ (n : Nat) (S : BvWorkgroupState NW 32) (trL : MProg 32), trL.length ≤ n →
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live S →
      GTrace (.forRange tag iS lS trips gB) S trL →
      ∃ tl, TraceTagged hk NW env trL S tl ∧ LoopTags NW b .skip .skip tl ∧
        MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live (MProg.lockRun trL S) := by
  intro n
  induction n with
  | zero =>
      intro S trL hlen _ hL
      rcases GTrace.forRange_iff.1 hL with ⟨_, rfl⟩ | ⟨_, trB, trRest, _, _, rfl⟩
      · simp at hlen
      · simp at hlen
  | succ n ih =>
      intro S trL hlen hM hL
      rcases GTrace.forRange_iff.1 hL with ⟨_, rfl⟩ | ⟨_, trB, trRest, hB', hR, rfl⟩
      · refine ⟨[MTagItem.op {}],
          TraceTagged.single (MTag.fpOk_default_of_empty _ _ fun _ => rfl),
          LoopTags.exit TagSpec.skip, ?_⟩
        rw [MProg.lockRun_setScc]; exact hM.setSccG false
      · obtain ⟨tB, hTB, hSB, hMB⟩ := hB _ _ (hM.setSccG true) hB'
        have hlen' : trRest.length ≤ n := by simp at hlen; omega
        obtain ⟨tl, hTR, hLR, hMR⟩ := ih _ _ hlen' (MInv.bumpG hU hctr hMB) hR
        refine ⟨MTagItem.op {} :: (tB ++ [] ++ MTagItem.op {} :: tl),
          TraceTagged.op (MTag.fpOk_default_of_empty _ _ fun _ => rfl) ?_,
          LoopTags.iter hSB TagSpec.skip hLR, ?_⟩
        · rw [List.append_nil, MProg.lockRun_setScc]
          refine TraceTagged.append hTB ?_
          exact TraceTagged.op (MTag.fpOk_default_of_empty _ _ fun _ => rfl)
            (by rw [MProg.lockRun_bumpIter]; exact hTR)
        · rw [MProg.lockRun_cons_setScc, MProg.lockRun_append, MProg.lockRun_cons_bumpIter]
          exact hMR

-- ===========================================================================
-- 4. Structural Induction over Kernel Bodies (`HStmt.asyncOkG_traced`)
-- ===========================================================================

/-- Structural induction for `HStmt.asyncOkG`. -/
theorem HStmt.asyncOkG_traced {hk : HKernel} {NW : Nat} {hs : MatrixAddrHoistSpec}
    {sites : List (Nat × Nat × MatrixTileSpec)} {env : HMatUnrollEnv NW sites}
    (ctx : AsyncCtxG hk NW hs) :
    ∀ (s : HStmt) (li : List (Nat × Nat)) (live : Bool),
      (live = true → hk.hoistMatrixAddrs = some hs) →
      s.asyncOkG hk NW hs li live = true →
      (∀ x ∈ s.smemOps, x ∈ hk.body.smemOps) → (∀ x ∈ s.storeSites, x ∈ sites) →
      s.smemWaveSelOk NW = true → s.storeLayoutsOk = true →
      LeafTraced hk NW hs env li live s := by
  intro s
  induction s with
  | seq a b iha ihb =>
      intro li live hLive hA hSm hSites hSel hLay st tr hM hT
      simp only [HStmt.asyncOkG, Bool.and_eq_true] at hA
      simp only [HStmt.smemWaveSelOk, Bool.and_eq_true] at hSel
      simp only [HStmt.storeLayoutsOk, Bool.and_eq_true] at hLay
      simp only [lowerHStmtRawAux] at hT
      obtain ⟨tr₁, tr₂, h₁, h₂, rfl⟩ := GTrace.seq_iff.1 hT
      obtain ⟨t₁, hT₁, hS₁, hM₁⟩ := iha li live hLive hA.1
        (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
        (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.1 hLay.1 st tr₁ hM h₁
      obtain ⟨t₂, hT₂, hS₂, hM₂⟩ := ihb li _
        (fun hl => hLive (by cases live <;> simp at hl; rfl)) hA.2
        (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
        (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.2 hLay.2 _ tr₂ hM₁ h₂
      refine ⟨t₁ ++ t₂, TraceTagged.append hT₁ hT₂, TagSpec.seq hS₁ hS₂, ?_⟩
      have hb : (live && !(HStmt.seq a b).hasStoreMatrixTile) =
          ((live && !a.hasStoreMatrixTile) && !b.hasStoreMatrixTile) := by
        simp only [HStmt.hasStoreMatrixTile]
        cases live <;> cases a.hasStoreMatrixTile <;> cases b.hasStoreMatrixTile <;> rfl
      rw [hb, MProg.lockRun_append]; exact hM₂
  | parGrid tag dims waves b ih =>
      intro li live hLive hA hSm hSites hSel hLay st tr hM hT
      simp only [lowerHStmtRawAux] at hT
      obtain ⟨t, hTT, hS, hM'⟩ :=
        ih li live hLive hA hSm hSites hSel hLay st tr hM (GTrace.ctaGrid_iff.1 hT)
      exact ⟨t, hTT, TagSpec.parGrid hS, hM'⟩
  | condBranch => intro li live _ hA; simp [HStmt.asyncOkG] at hA
  | syncThreads =>
      intro li live _ _ _ _ _ _ st tr hM hT
      simp only [lowerHStmtRawAux] at hT
      obtain rfl := GTrace.barrier_iff.1 hT
      refine ⟨_, TraceTagged.barrier_single, TagSpec.syncThreads, ?_⟩
      rw [MProg.lockRun_barrier]
      simpa [HStmt.hasStoreMatrixTile] using hM
  | pipelinedLoop tag id ht p s0 s1 e ihp ih0 ih1 ihe =>
      intro li live hLive hA hSm hSites hSel hLay st tr hM hT
      simp only [HStmt.asyncOkG, Bool.and_eq_true, Bool.not_eq_true'] at hA
      obtain ⟨⟨⟨⟨⟨⟨⟨⟨hp, hs0⟩, hs1⟩, he⟩, hctr⟩, hpA⟩, h0A⟩, h1A⟩, heA⟩ := hA
      simp only [HStmt.smemWaveSelOk, Bool.and_eq_true] at hSel
      simp only [HStmt.storeLayoutsOk, Bool.and_eq_true] at hLay
      have hctr' : 36 ≤ physLoopIterSgpr id := by simpa [loopCtrOk] using hctr
      simp only [lowerHStmtRawAux] at hT
      obtain ⟨trP, trL, hP, hL, rfl⟩ := GTrace.pingPong_iff_loop.1 hT
      obtain ⟨tP, hTP, hSP, hMP⟩ := ihp li live hLive hpA
        (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
        (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.1.1.1 hLay.1.1.1
        st trP hM hP
      rw [hp, Bool.not_false, Bool.and_true] at hMP
      obtain ⟨tl, hTL, hLT, hML⟩ := pingPongLoop_tracedG ctx.u32Len hctr'
        (fun st' tr' hM' hT' => by
          obtain ⟨t, a, b, c⟩ := ih0 _ live hLive h0A
            (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
            (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.1.1.2 hLay.1.1.2
            st' tr' hM' hT'
          rw [hs0, Bool.not_false, Bool.and_true] at c
          exact ⟨t, a, b, c⟩)
        (fun st' tr' hM' hT' => by
          obtain ⟨t, a, b, c⟩ := ih1 _ live hLive h1A
            (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
            (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.1.2 hLay.1.2
            st' tr' hM' hT'
          rw [hs1, Bool.not_false, Bool.and_true] at c
          exact ⟨t, a, b, c⟩)
        (fun st' tr' hM' hT' => by
          obtain ⟨t, a, b, c⟩ := ihe _ live hLive heA
            (fun x hx => hSm x (by simp [HStmt.smemOps, hx]))
            (fun x hx => hSites x (by simp [HStmt.storeSites, hx])) hSel.2 hLay.2
            st' tr' hM' hT'
          rw [he, Bool.not_false, Bool.and_true] at c
          exact ⟨t, a, b, c⟩)
        _ _ trL (Nat.le_refl _) hMP hL
      refine ⟨tP ++ tl, TraceTagged.append hTP hTL, TagSpec.pipelinedLoop hSP hLT, ?_⟩
      have hhas : (HStmt.pipelinedLoop tag id ht p s0 s1 e).hasStoreMatrixTile = false := by
        simp [HStmt.hasStoreMatrixTile, hp, hs0, hs1, he]
      rw [hhas, Bool.not_false, Bool.and_true, MProg.lockRun_append]; exact hML
  | forLoop tag id trips b ih =>
      intro li live hLive hA hSm hSites hSel hLay st tr hM hT
      simp only [HStmt.asyncOkG, Bool.and_eq_true, Bool.not_eq_true'] at hA
      obtain ⟨⟨⟨⟨⟨hbNS, hctr⟩, hInitBar⟩, hInitKeeps⟩, hInitNoMem⟩, hbA⟩ := hA
      have hctr' : 36 ≤ physLoopIterSgpr id := by simpa [loopCtrOk] using hctr
      simp only [lowerHStmtRawAux] at hT
      obtain ⟨trI, trL, hTI, hTL, rfl⟩ := GTrace.seq_iff.1 hT
      have hMI : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live (MProg.lockRun trI st) :=
        MInv.lockRun_of_checkAll ctx.u32Len hTI hInitKeeps hM
      have hTTI := TraceTagged.of_emptyFp (hk := hk) (env := env) trI st (hTI.ops_fp_empty hInitNoMem)
      have hNoBarI := hTI.barrier_not_mem hInitBar
      obtain ⟨tl, hTTL, hLT, hML⟩ := forRange_tracedG ctx.u32Len hctr'
        (fun st' tr' hM' hT' => by
          obtain ⟨t, a, bS, c⟩ := ih _ live hLive hbA hSm hSites hSel hLay st' tr' hM' hT'
          rw [hbNS, Bool.not_false, Bool.and_true] at c
          exact ⟨t, a, bS, c⟩)
        _ _ trL (Nat.le_refl _) hMI hTL
      refine ⟨trI.map (fun x => match x with | .barrier => MTagItem.barrier | .op _ => MTagItem.op {}) ++ tl,
        TraceTagged.append hTTI hTTL, TagSpec.forLoop ?_ hLT, ?_⟩
      · intro x hx
        obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
        cases y with
        | op _ => rfl
        | barrier => exact absurd hy hNoBarI
      · simp only [HStmt.hasStoreMatrixTile, hbNS, Bool.not_false, Bool.and_true, MProg.lockRun_append]
        exact hML
  | storeMatrixTile srcAcc tid ld pe pt width lay =>
      intro li live _ hA _ hSites _ hLay
      simp only [HStmt.asyncOkG, HStmt.asyncLeafOkG, HStmt.asyncLeafOk] at hA
      exact asyncStoreLeafG_traced env ctx srcAcc tid ld pe pt width lay li live hA
        (hSites _ (by simp [HStmt.storeSites])) hLay
  | _ =>
      intro li live hLive hA hSm _ hSel _
      exact asyncLeafG_traced env ctx li live hLive rfl hA hSm hSel

-- ===========================================================================
-- 5. Kernel-Level Check & `vk.emitted` In-Flight Soundness
-- ===========================================================================

/-- Generalized decidable async check for any cooperative-matrix `HKernel` (hoisted or unhoisted,
`pipelinedLoop` or `forLoop`). -/
def HKernel.asyncCheckG (hk : HKernel) (NW : Nat) : Bool :=
  let hs := hk.hoistMatrixAddrs.getD {}
  let live := hk.hoistMatrixAddrs.isSome
  hk.wfForWgMatrixRefinement NW &&
  SmemLayoutSafe hk.smemTiles NW hk.body &&
  hk.body.checkSameEpochHbmSafe &&
  hk.body.checkLoadStoreEpochs &&
  hk.body.asyncOkG hk NW hs [] live &&
  (emitAbiLoadPrologue hk).checkAll (fun ins => !instrTouchesMem ins) (fun _ => true) &&
  !(emitAbiLoadPrologue hk).hasBarrier &&
  decide (hk.u32Params.length ≤ regMapU32Slots) && decide (1 < NW) && decide (NW ≤ 16) &&
  singleStoreTensor hk.body.storeSites && hk.launchLayoutOk

/-- `HKernel.asyncCheckG` plus CFG control purity. -/
def HKernel.cfgAsyncCheckG (hk : HKernel) (NW : Nat) : Bool :=
  hk.asyncCheckG NW && (compileKernel (lowerHKernel hk)).ctrlPure &&
    (lowerHKernel hk).body.checkAll instrCtrlPure (fun _ => true)

/-- Race freedom of `lowerHKernelRaw hk` from `HKernel.asyncCheckG`. -/
theorem lowerHKernelRaw_trace_drfG {hk : HKernel} {NW : Nat}
    (env : HMatUnrollEnv NW hk.body.storeSites)
    (hC : hk.asyncCheckG NW = true)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk env.ptrs env.u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {tr : MProg 32}
    (hT : GTrace (lowerHKernelRaw hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ)) tr) :
    DrfAlongLockstep tr
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ)) := by
  have hC' := hC
  unfold HKernel.asyncCheckG at hC'
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hC'
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hwf, hSafe⟩, hHbm⟩, hLS⟩, hAsync⟩, hPro⟩, hProBar⟩, hU⟩, hGt⟩, hLe⟩, _⟩, _⟩ := hC'
  have hBar : hk.body.checkBarrierDiscipline = true := by
    have hwf' := hwf
    simp only [HKernel.wfForWgMatrixRefinement, Bool.and_eq_true] at hwf'
    exact hwf'.1.2
  let hs := hk.hoistMatrixAddrs.getD {}
  let live := hk.hoistMatrixAddrs.isSome
  have hHoistOk : hk.hoistMatrixAddrs = none ∨ hk.hoistMatrixAddrs = some hs := by
    cases hh : hk.hoistMatrixAddrs with
    | none => exact Or.inl rfl
    | some x => exact Or.inr (by simp [hs, hh])
  have hLive : live = true → hk.hoistMatrixAddrs = some hs := by
    cases hh : hk.hoistMatrixAddrs <;> simp [live, hs, hh]
  have ctx : AsyncCtxG hk NW hs := ⟨hHoistOk, hSafe, hU, hGt, hLe⟩
  have hT' : GTrace (.seq (emitAbiLoadPrologue hk)
      (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles [] hk.body
        hk.hoistMatrixAddrs)) _ tr := hT
  obtain ⟨tr₀, tr₁, h₀, h₁, rfl⟩ := GTrace.seq_iff.1 hT'
  have hPW := abi_init_wgMatrix_prologue hk hwf env.ptrs env.u32s kernarg hka hbmInit
    env.wgX env.wgY wgZ
  dsimp only at hPW
  obtain ⟨tr₀', h₀', hM₀⟩ := bvWgGStmtWP_gtrace hPW
  obtain rfl := GTrace.det (by omega) h₀' h₀
  have hMInv : MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live
      (MProg.lockRun tr₀' (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ))) :=
    { wgX_eq := hM₀.wgX_eq
      wgY_eq := hM₀.wgY_eq
      ptrs_eq := hM₀.ptrs_eq
      u32s_eq := hM₀.u32s_eq
      lane_eq := hM₀.lane_eq
      hoist := fun hl w l => by
        have hHo := hM₀.hoist_ok hl
        unfold HoistAddrsOk at hHo
        rw [hLive hl] at hHo
        obtain ⟨-, -, h3, h4, h5, h6, h7⟩ := hHo w l
        exact ⟨h3, h4, h5, h6, h7⟩ }
  have hSel : hk.body.smemWaveSelOk NW = true := by
    have h := hSafe
    simp only [SmemLayoutSafe, Bool.and_eq_true] at h; exact h.1.2
  obtain ⟨_, hHbEq⟩ := Option.isSome_iff_exists.1 hHbm
  have hLay : hk.body.storeLayoutsOk = true := checkSameEpochHbm_implies_storeLayoutsOk hHbEq
  obtain ⟨tB, hTB, hSB, -⟩ := HStmt.asyncOkG_traced ctx hk.body [] live hLive hAsync
    (fun _ h => h) (fun _ h => h) hSel hLay _ tr₁ hMInv h₁
  have hTP := TraceTagged.of_emptyFp (hk := hk) (env := env) tr₀'
    (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
      (BitVec.ofNat 32 env.wgX) (BitVec.ofNat 32 env.wgY) (BitVec.ofNat 32 wgZ))
    (h₀.ops_fp_empty hPro)
  have hNoBar := h₀.barrier_not_mem hProBar
  refine TraceTagged.drf hSafe hBar hHbm hLS (TraceTagged.append hTP hTB)
    (TagSpec.prepend_untagged ?_ hSB)
  intro x hx
  obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
  cases y with
  | op _ => rfl
  | barrier => exact absurd hy hNoBar

/-- `LockTraceCert` from `HKernel.asyncCheckG` and `HWgMatrixExecWP`. -/
theorem lockTraceCert_of_asyncCheckG {hk : HKernel} {NW : Nat} (hC : hk.asyncCheckG NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hBounds : HStoreBoundsOk NW hk.body.storeSites u32s wgX wgY)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      (HWgMatrixState.mk hbmInit (fun _ => 0#32) wgX wgY ptrs u32s (fun _ => 0#32)
        (collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32))
        (fun _ _ _ => 0#32)) Q) :
    LockTraceCert (lowerHKernel hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun st => ∃ hstF : HWgMatrixState NW, st.hbm = hstF.hbm ∧ st.lds = hstF.lds ∧ Q hstF) := by
  have hC' := hC
  unfold HKernel.asyncCheckG at hC'
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hC'
  obtain ⟨⟨hwfAll, hSingle⟩, _⟩ := hC'
  have hwf : hk.wfForWgMatrixRefinement NW = true := hwfAll.1.1.1.1.1.1.1.1.1
  let env := HMatUnrollEnv.ofSingleTensor hk.body.storeSites hSingle ptrs u32s wgX wgY hBounds
  obtain ⟨tr, hT, hstF, hm, hQ⟩ := bvWgGStmtWP_gtrace
    (lowerHKernelRaw_wgMatrix_bvWgGStmtWP hk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hExecWP)
  have hD := lowerHKernelRaw_trace_drfG env hC kernarg hka hbmInit wgZ hT
  have hBody : (lowerHKernel hk).body = insertAutoSync hk.arch (lowerHKernelRaw hk) := rfl
  exact ⟨tr, hBody ▸ (GTrace.insertAutoSync_iff hk.arch (lowerHKernelRaw hk) _ tr).2 hT, hD,
    hstF, hm.hbm_eq, hm.lds_eq, hQ⟩

omit [OpLean.Lang.HwFp] in
/-- Assemble `GKernel.inflightCheck` from `HKernel.cfgAsyncCheckG` + CFG checks. -/
theorem HKernel.cfgAsyncCheckG_gkernelInflightCheck {hk : HKernel} {NW : Nat}
    (hC : hk.cfgAsyncCheckG NW = true)
    (hW : progInflightWf (compileKernel (lowerHKernel hk)) = true)
    (hG : wgpTailCheck (compileKernel (lowerHKernel hk)) = true)
    (hX : crossCheck (compileKernel (lowerHKernel hk)) = true) :
    (lowerHKernel hk).inflightCheck NW 32 = true := by
  unfold HKernel.cfgAsyncCheckG at hC
  simp only [Bool.and_eq_true] at hC
  obtain ⟨⟨hA, hCtrl⟩, hP⟩ := hC
  unfold HKernel.asyncCheckG at hA
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hA
  have hwf : hk.wfForWgMatrixRefinement NW = true := hA.1.1.1.1.1.1.1.1.1.1.1
  have hGt : 1 < NW := hA.1.1.1.2
  obtain ⟨hArch, hB⟩ := HKernel.wfForWgMatrixRefinement_launch hwf
  exact GKernel.inflightCheck_of (by omega) hCtrl hP hW (wgpOk_of_tail hG)
    (crossOk_of_crossCheck hX) (lowerHKernel_launchOk hArch hB)

/-- **End-to-end `vk.emitted` in-flight soundness for any cooperative-matrix `HKernel` passing
`cfgAsyncCheckG`.** -/
theorem lowerHKernel_emitted_inflightFt_of_checkG {hk : HKernel} {NW : Nat}
    (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel hk)
    (hC : hk.cfgAsyncCheckG NW = true)
    (hW : progInflightWf (compileKernel (lowerHKernel hk)) = true)
    (hG : wgpTailCheck (compileKernel (lowerHKernel hk)) = true)
    (hX : crossCheck (compileKernel (lowerHKernel hk)) = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hBounds : HStoreBoundsOk NW hk.body.storeSites u32s wgX wgY)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      (HWgMatrixState.mk hbmInit (fun _ => 0#32) wgX wgY ptrs u32s (fun _ => 0#32)
        (collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32))
        (fun _ _ _ => 0#32)) Q) :
    ∀ stF : BvWorkgroupState NW 32,
      InflightFtRun vk.emitted
        (abiLaunchBvWorkgroupState vk.emitted.userSgprPad NW 32 vk.compiled.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF := by
  have hGI : vk.kernel.inflightCheck NW 32 = true := by
    rw [hVk]; exact HKernel.cfgAsyncCheckG_gkernelInflightCheck hC hW hG hX
  have hA : hk.asyncCheckG NW = true := by
    unfold HKernel.cfgAsyncCheckG at hC; simp only [Bool.and_eq_true] at hC; exact hC.1.1
  have hAbiEq : vk.compiled.abi = buildAbiConfig hk := by
    show vk.kernel.abi = buildAbiConfig hk; rw [hVk]; rfl
  have hCert : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun st => ∃ hstF : HWgMatrixState NW, st.hbm = hstF.hbm ∧ st.lds = hstF.lds ∧ Q hstF) := by
    rw [hVk, hAbiEq]
    exact lockTraceCert_of_asyncCheckG hA ptrs u32s wgX wgY hBounds kernarg hka hbmInit wgZ hExecWP
  exact inflightFt_emitted_of_lockTraceCert_vk vk hGI hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) hCert

end OpLean.High
