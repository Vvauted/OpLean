/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.Lockstep
public import OpLean.High.GTrace

/-!
# Kernel-level lock-step theorem of the IR (`OpLean.Compiler.IR.LockstepKernel`)

* `abi_init_mix_prologue` — the ABI prologue (kernarg loads, LDS tile base, pipelined-loop limits,
  hoisted matrix addresses) establishes the unified relation `TMatchesBv` with the IR launch state
  `TState.init`, for every body accepted by `mixWf` (port of `abi_init_wgMatrix_prologue`, which
  required a pure-matrix body).
* `lowerHKernelRaw_mix_bvWgGStmtWP`, `lowerHKernel_mix_bvWgGStmtWP` — the whole lowered kernel.
* `lowerHKernel_lockstep` — **the lock-step theorem**: if the reference interpreter succeeds,
  `run = some tF`, there is a lock-step trace `tr` of `(lowerHKernel hk).body` from the ABI launch
  state whose final state is related to `tF` by `TMatchesBv`.
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false
set_option linter.unusedSectionVars false

variable [OpLean.Lang.HwFp]

theorem collectPipelinedLoopInit_execRO_mix (hk : HKernel) (NW : Nat) (mOk sOk : Bool)
    (u32s : Nat → BitVec 32) (hU32Len : hk.u32Params.length ≤ regMapU32Slots) :
    ∀ (s : HStmt) (allow : Bool), mixWf hk NW mOk sOk allow s = true →
      ∀ (st₀ : BvWaveState 32) (lims₀ : Nat → BitVec 32),
        (∀ j, j < hk.u32Params.length → st₀.sgprs (20 + j) = u32s j) →
        (∀ id, id < regMapLoopSlots → st₀.sgprs (physLoopIterSgpr id) = 0#32) →
        (∀ id, id < regMapLoopSlots → st₀.sgprs (physLoopLimSgpr id) = lims₀ id) →
        let stF := execStraightRO (collectPipelinedLoopInit hk.u32Params s) st₀
        stF.vgprs = st₀.vgprs ∧
        (∀ reg, reg < 40 → stF.sgprs reg = st₀.sgprs reg) ∧
        (∀ id, id < regMapLoopSlots → stF.sgprs (physLoopIterSgpr id) = 0#32) ∧
        (∀ id, id < regMapLoopSlots → stF.sgprs (physLoopLimSgpr id) =
          collectPipelinedLoopLims hk.u32Params u32s s lims₀ id) := by
  intro s
  induction s with
  | parGrid _ _ _ b ih =>
      intro allow hwf st₀ lims₀ hU hI0 hL0
      simp only [mixWf] at hwf
      exact ih allow hwf st₀ lims₀ hU hI0 hL0
  | forLoop _ _ _ b ih =>
      intro allow hwf st₀ lims₀ hU hI0 hL0
      simp only [mixWf, Bool.and_eq_true] at hwf
      exact ih false hwf.2 st₀ lims₀ hU hI0 hL0
  | seq a b iha ihb =>
      intro allow hwf st₀ lims₀ hU hI0 hL0
      simp only [mixWf, Bool.and_eq_true] at hwf
      have ha := iha allow hwf.1 st₀ lims₀ hU hI0 hL0
      set st1 := execStraightRO (collectPipelinedLoopInit hk.u32Params a) st₀
      have hU1 : ∀ j, j < hk.u32Params.length → st1.sgprs (20 + j) = u32s j := fun j hj => by
        rw [ha.2.1 (20 + j) (by omega), hU j hj]
      have hb := ihb allow hwf.2 st1 (collectPipelinedLoopLims hk.u32Params u32s a lims₀) hU1
        ha.2.2.1 ha.2.2.2
      have hSeqEq : execStraightRO (seqSkip (collectPipelinedLoopInit hk.u32Params a)
          (collectPipelinedLoopInit hk.u32Params b)) st₀ =
          execStraightRO (collectPipelinedLoopInit hk.u32Params b) st1 := by
        dsimp only [st1]
        cases collectPipelinedLoopInit hk.u32Params a <;>
          cases collectPipelinedLoopInit hk.u32Params b <;>
          simp [seqSkip]
      dsimp only [collectPipelinedLoopInit]
      rw [hSeqEq]
      exact ⟨hb.1.trans ha.1, fun r hr => (hb.2.1 r hr).trans (ha.2.1 r hr), hb.2.2.1, hb.2.2.2⟩
  | condBranch _ _ a b iha ihb =>
      intro allow hwf st₀ lims₀ hU hI0 hL0
      simp only [mixWf, Bool.and_eq_true] at hwf
      have ha := iha allow hwf.1.2 st₀ lims₀ hU hI0 hL0
      set st1 := execStraightRO (collectPipelinedLoopInit hk.u32Params a) st₀
      have hU1 : ∀ j, j < hk.u32Params.length → st1.sgprs (20 + j) = u32s j := fun j hj => by
        rw [ha.2.1 (20 + j) (by omega), hU j hj]
      have hb := ihb allow hwf.2 st1 (collectPipelinedLoopLims hk.u32Params u32s a lims₀) hU1
        ha.2.2.1 ha.2.2.2
      have hSeqEq : execStraightRO (seqSkip (collectPipelinedLoopInit hk.u32Params a)
          (collectPipelinedLoopInit hk.u32Params b)) st₀ =
          execStraightRO (collectPipelinedLoopInit hk.u32Params b) st1 := by
        dsimp only [st1]
        cases collectPipelinedLoopInit hk.u32Params a <;>
          cases collectPipelinedLoopInit hk.u32Params b <;>
          simp [seqSkip]
      dsimp only [collectPipelinedLoopInit]
      rw [hSeqEq]
      exact ⟨hb.1.trans ha.1, fun r hr => (hb.2.1 r hr).trans (ha.2.1 r hr), hb.2.2.1, hb.2.2.2⟩
  | pipelinedLoop _ iterId halfTrips _ _ _ _ =>
      intro allow hwf st₀ lims₀ hU hI0 hL0
      simp only [mixWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
      obtain ⟨⟨⟨⟨⟨⟨⟨_, hIter⟩, _⟩, hTripsOk⟩, _⟩, _⟩, _⟩, _⟩ := hwf
      have hTr := tripsOkB_valid hTripsOk
      have hEm := emitLoopInit_execRO hk.u32Params u32s hU32Len iterId hIter halfTrips hTr st₀
        lims₀ hU hL0
      dsimp only at hEm
      dsimp only [collectPipelinedLoopInit, collectPipelinedLoopLims]
      refine ⟨hEm.1, hEm.2.1, fun id hid => ?_, hEm.2.2.2⟩
      rw [hEm.2.2.1 id hid]; split <;> [rfl; exact hI0 id hid]
  | _ => intro _ _ st₀ _ _ hI0 hL0; exact ⟨rfl, fun _ _ => rfl, hI0, hL0⟩

section Prologue


/-- **The ABI prologue establishes the unified relation** with the IR launch state (port of
`abi_init_wgMatrix_prologue` to mixed bodies; `wgY` only when the ABI enables it). -/
theorem abi_init_mix_prologue {NW : Nat} (hk : HKernel) (mOk sOk : Bool)
    (hwfB : mixWf hk NW mOk sOk true hk.body = true)
    (hPtrLen : hk.tensors.length ≤ regMapPtrSlots) (hU32Len : hk.u32Params.length ≤ regMapU32Slots)
    (hHoK : hk.hoistMatrixAddrs.isSome = true → matKernelOk hk NW = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) :
    BvWgGStmtWP (emitAbiLoadPrologue hk)
      (abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (TMatchesBv hk NW (TState.init hk NW hbmInit ptrs u32s wgX wgY wgZ) ·
        hk.hoistMatrixAddrs.isSome) := by
  let initBv := abiInitBvWorkgroupState NW 32 (buildAbiConfig hk) hbmInit kernarg
    (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)
  let initT := TState.init hk NW hbmInit ptrs u32s wgX wgY wgZ
  have hEnX : (buildAbiConfig hk).enableWgIdX = true := rfl
  let ptrList := (List.range hk.tensors.length).map (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
  let u32List := (List.range hk.u32Params.length).map
    (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * hk.tensors.length + 4 * j))
  have hPtrMap : (hk.tensors.zipIdx.map fun x => GStmt.sLoad (physPtrSaddr x.2) 2 0 (8 * x.2)) = ptrList :=
    zipIdx_map_range hk.tensors (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))
  have hU32Map : (hk.u32Params.zipIdx.map fun x =>
      GStmt.sLoad (20 + x.2 % 16) 1 0 (8 * hk.tensors.length + 4 * x.2)) = u32List :=
    zipIdx_map_range hk.u32Params (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * hk.tensors.length + 4 * j))
  have hListSpec : ∀ x ∈ ptrList ++ u32List,
      (compileAtomicInstr? x).isSome ∧ (∀ a b, x ≠ .seq a b) ∧ x ≠ .skip := by
    intro x hx
    rcases List.mem_append.mp hx with hp | hu
    · simp only [ptrList, List.mem_map, List.mem_range] at hp
      rcases hp with ⟨i, _, rfl⟩
      exact ⟨rfl, by simp, by simp⟩
    · simp only [u32List, List.mem_map, List.mem_range] at hu
      rcases hu with ⟨j, _, rfl⟩
      exact ⟨rfl, by simp, by simp⟩
  have hProRO : IsStraightRO (emitAbiLoadPrologue hk) = true := by
    have hLdsRO : IsStraightRO (if hk.smemTiles.isEmpty || hk.hoistMatrixAddrs.isSome then .skip
        else .valu (GRegSpan.v 3 1) .mov [GRegSpan.v 0 1] 0) = true := by
      split <;> rfl
    have hHoistRO : IsStraightRO (match hk.hoistMatrixAddrs with
        | some hs => emitMatrixAddrHoistPrologue hs | none => .skip) = true := by
      cases hk.hoistMatrixAddrs with
      | none => rfl
      | some hs => exact emitMatrixAddrHoistPrologue_straightRO hs
    have hListRO : IsStraightRO ((ptrList ++ u32List).foldl GStmt.seq GStmt.skip) = true :=
      foldl_seq_straightRO (ptrList ++ u32List) (fun x hx => by
        rcases List.mem_append.mp hx with hp | hu
        · simp only [ptrList, List.mem_map, List.mem_range] at hp; rcases hp with ⟨_, _, rfl⟩; rfl
        · simp only [u32List, List.mem_map, List.mem_range] at hu; rcases hu with ⟨_, _, rfl⟩; rfl)
        .skip rfl
    dsimp only [emitAbiLoadPrologue]
    rw [hPtrMap, hU32Map]
    simp only [IsStraightRO, hListRO, hLdsRO, collectPipelinedLoopInit_straightRO, Bool.true_and]
    exact hHoistRO
  refine .mono (bvWgGStmtWP_lift_ro hProRO initBv) ?_
  intro bvF hEqF; subst hEqF
  have hProSh := fun w => execStraightRO_preserves_shared hProRO (waveView initBv w)
  have hWaveView : ∀ w : Fin NW,
      waveView { initBv with waves := fun w => privOfWaveState (execStraightRO (emitAbiLoadPrologue hk) (waveView initBv w)) } w =
        execStraightRO (emitAbiLoadPrologue hk) (waveView initBv w) :=
    waveView_with_waves_eq initBv _ (fun w => (hProSh w).1) (fun w => (hProSh w).2.1) (fun w => (hProSh w).2.2)
  have hWaveEq : ∀ w : Fin NW,
      let stF := execStraightRO (emitAbiLoadPrologue hk) (waveView initBv w)
      stF.sgprs 2 = BitVec.ofNat 32 wgX ∧
      ((buildAbiConfig hk).enableWgIdY = true → stF.sgprs 3 = BitVec.ofNat 32 wgY) ∧
      (∀ idx < hk.tensors.length,
        bvAddr64 (stF.sgprs (physPtrSaddr idx)) (stF.sgprs (physPtrSaddr idx + 1)) = ptrs idx) ∧
      (∀ j < hk.u32Params.length, stF.sgprs (20 + j) = u32s j) ∧
      (∀ id < 18, stF.sgprs (physLoopIterSgpr id) = 0#32) ∧
      (∀ id < 18, stF.sgprs (physLoopLimSgpr id) = initT.loopLims id) ∧
      (∀ l : Fin 32, stF.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
      (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stF.vgprs l r = 0#32) ∧
      (match hk.hoistMatrixAddrs with
       | none => True
       | some hs =>
           ∀ l : Fin 32,
             let ld := (u32s hs.ldParamId).toNat
             stF.vgprs l 1 = BitVec.ofNat 32 (matTileByteOff (NW * wgY + w.val) 0 ld l) ∧
             stF.vgprs l 2 = BitVec.ofNat 32 (matTileByteOff (NW * wgX + w.val) 0 ld l) ∧
             stF.vgprs l 3 = BitVec.ofNat 32 (512 * w.val + matSmemWriteOff l) ∧
             stF.vgprs l 4 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 0 l) ∧
             stF.vgprs l 5 = BitVec.ofNat 32 (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 1 l) ∧
             stF.vgprs l 6 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 0 l) ∧
             stF.vgprs l 7 = BitVec.ofNat 32 (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 1 l)) := by
    intro w
    set w0 := waveView initBv w
    have hInitS0 : w0.sgprs 0 = 0#32 := by simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState]
    have hInitS1 : w0.sgprs 1 = 0#32 := by simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState]
    have hInitS2 : w0.sgprs 2 = BitVec.ofNat 32 wgX := by
      simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState, hEnX]
    have hInitS3 : (buildAbiConfig hk).enableWgIdY = true → w0.sgprs 3 = BitVec.ofNat 32 wgY := by
      intro hEnY
      simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState, hEnX, hEnY]
    have hInitKa : w0.kernarg = kernarg := rfl
    have hInitGe40 : ∀ s, 40 ≤ s → w0.sgprs s = 0#32 := fun s hs => by
      have : ¬ s ≤ 4 := by omega
      simp [w0, initBv, abiInitBvWorkgroupState, abiInitBvWaveState, hEnX,
        show s ≠ 0 by omega, show s ≠ 1 by omega, show s ≠ 2 by omega,
        show s ≠ 3 by omega]
      intro _ h; split at h <;> omega
    have hFoldExec : execStraightRO ((ptrList ++ u32List).foldl GStmt.seq GStmt.skip) w0 =
        (ptrList ++ u32List).foldl (fun c x => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) w0 := by
      rw [foldl_seq_execStraightRO (ptrList ++ u32List) hListSpec .skip w0, execStraightRO_skip]
    have hpRes := prologue_ptr_loop ptrs kernarg hk.tensors.length hPtrLen wgX hka.1 w0
      hInitKa hInitS0 hInitS1 hInitS2 hk.tensors.length (le_refl _)
    have hpPres := prologue_ptr_loop_preserves ptrs kernarg hk.tensors.length hPtrLen w0
      hk.tensors.length (le_refl _)
    set stP := ptrList.foldl
      (fun (c : BvWaveState 32) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) w0
    have huRes := prologue_u32_loop (8 * hk.tensors.length) u32s kernarg hk.u32Params.length hU32Len
      hka.2 stP hpRes.2.2.1 hpRes.2.2.2.2.1 hpRes.2.2.2.2.2.1 hk.u32Params.length (le_refl _)
    have huPres := prologue_u32_loop_preserves_40 (8 * hk.tensors.length) kernarg hk.u32Params.length
      hU32Len stP hk.u32Params.length (le_refl _)
    set stU := u32List.foldl
      (fun (c : BvWaveState 32) (x : GStmt) => execBvInstr ((compileAtomicInstr? x).getD .sNop) c) stP
    have hStU_eq : execStraightRO ((ptrList ++ u32List).foldl GStmt.seq GStmt.skip) w0 = stU := by
      rw [hFoldExec, List.foldl_append]
    have hStU_s2 : stU.sgprs 2 = BitVec.ofNat 32 wgX := by
      rw [huRes.2.2.2.2.1 2 (by omega), hpRes.2.2.2.2.2.2.1]
    have hStU_s3 : (buildAbiConfig hk).enableWgIdY = true → stU.sgprs 3 = BitVec.ofNat 32 wgY :=
      fun hEnY => by rw [huRes.2.2.2.2.1 3 (by omega), hpPres.1, hInitS3 hEnY]
    have hStU_ptrs : ∀ idx < hk.tensors.length,
        bvAddr64 (stU.sgprs (physPtrSaddr idx)) (stU.sgprs (physPtrSaddr idx + 1)) = ptrs idx := by
      intro idx hidx
      have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
      obtain ⟨_, hhi⟩ := physPtrSaddr_lt20 hi8
      rw [huRes.2.2.2.2.1 _ (by omega), huRes.2.2.2.2.1 _ (by omega)]
      exact hpRes.2.2.2.2.2.2.2.2 idx hidx
    have hStU_ge40 : ∀ s, 40 ≤ s → stU.sgprs s = 0#32 := fun s hs => by
      rw [huPres s hs, hpPres.2 s (by omega), hInitGe40 s hs]
    have hV0_U : ∀ l : Fin 32, stU.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val) := fun l => by
      rw [huRes.2.2.2.1, hpRes.2.2.2.1]
      simp [w0, initBv, abiInitBvWorkgroupState]
    have hV8_U : ∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → stU.vgprs l r = 0#32 := fun l r hr => by
      rw [huRes.2.2.2.1, hpRes.2.2.2.1]
      simp [w0, initBv, abiInitBvWorkgroupState, show r ≠ 0 by omega]
    set ldsInit := if hk.smemTiles.isEmpty || hk.hoistMatrixAddrs.isSome then GStmt.skip
      else .valu (GRegSpan.v 3 1) .mov [GRegSpan.v 0 1] 0
    set st2 := execStraightRO ldsInit stU
    have hSt2 : st2.sgprs = stU.sgprs ∧
        (∀ l : Fin 32, st2.vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)) ∧
        (∀ l : Fin 32, ∀ r : Nat, 8 ≤ r → st2.vgprs l r = 0#32) := by
      dsimp only [st2, ldsInit]
      by_cases hSkip : (hk.smemTiles.isEmpty || hk.hoistMatrixAddrs.isSome) = true
      · simp only [hSkip, ↓reduceIte, execStraightRO_skip]
        exact ⟨trivial, hV0_U, hV8_U⟩
      · simp only [hSkip, Bool.false_eq_true, ↓reduceIte]
        have hSt2_exec : execStraightRO (.valu (GRegSpan.v 3 1) .mov [GRegSpan.v 0 1] 0) stU =
            execBvInstr (.vAlu .mov (GRegSpan.v 3 1) [GRegSpan.v 0 1]) stU := rfl
        rw [hSt2_exec]
        refine ⟨rfl, fun l => ?_, fun l r hr => ?_⟩
        · simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by decide : (0 : Nat) ≠ 3), hV0_U l]
        · simp only [execBvInstr, bvWriteSpanDwords_vgpr1, bvSetLaneReg_of_ne _ _ (by omega : r ≠ 3), hV8_U l r hr]
    have hPp := collectPipelinedLoopInit_execRO_mix hk NW mOk sOk u32s hU32Len
      hk.body true hwfB st2 (fun _ => 0#32)
      (fun j hj => by rw [hSt2.1]; exact huRes.2.2.2.2.2 j hj)
      (fun id _ => by rw [hSt2.1]; exact hStU_ge40 _ (by simp [physLoopIterSgpr]))
      (fun id _ => by rw [hSt2.1]; exact hStU_ge40 _ (by simp [physLoopLimSgpr]; omega))
    set st3 := execStraightRO (collectPipelinedLoopInit hk.u32Params hk.body) st2
    have hFullEq : execStraightRO (emitAbiLoadPrologue hk) w0 =
        execStraightRO (match hk.hoistMatrixAddrs with | some hs => emitMatrixAddrHoistPrologue hs | none => .skip) st3 := by
      simp only [emitAbiLoadPrologue, hPtrMap, hU32Map, execStraightRO_seq, hStU_eq]
      rfl
    rw [hFullEq]
    cases hHo : hk.hoistMatrixAddrs with
    | none =>
        simp only [execStraightRO_skip]
        refine ⟨?_, fun hEnY => ?_, ?_, ?_, hPp.2.2.1, hPp.2.2.2, ?_, ?_, trivial⟩
        · rw [hPp.2.1 2 (by omega), hSt2.1, hStU_s2]
        · rw [hPp.2.1 3 (by omega), hSt2.1, hStU_s3 hEnY]
        · intro idx hidx
          have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
          obtain ⟨_, hhi⟩ := physPtrSaddr_lt20 hi8
          rw [hPp.2.1 _ (by omega), hPp.2.1 _ (by omega), hSt2.1]
          exact hStU_ptrs idx hidx
        · intro j hj
          rw [hPp.2.1 (20 + j) (by omega), hSt2.1]
          exact huRes.2.2.2.2.2 j hj
        · intro l; rw [hPp.1, hSt2.2.1 l]
        · intro l r hr; rw [hPp.1, hSt2.2.2 l r hr]
    | some hs =>
        have hmk := hHoK (by rw [hHo]; rfl)
        simp only [matKernelOk, Bool.and_eq_true] at hmk
        obtain ⟨hwfM, hEnY⟩ := hmk
        simp only [HKernel.wfForWgMatrixRefinement, Bool.and_eq_true, Bool.not_eq_true',
          beq_iff_eq, decide_eq_true_eq] at hwfM
        rcases hwfM with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, hNw1⟩, hNwLe⟩, hNwPow⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hHoistOk⟩
        have hHoistOk' : (matK hk NW).hoistMatrixAddrs = some hs := hHo
        rw [hHoistOk'] at hHoistOk
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hHoistOk
        rcases hHoistOk with ⟨⟨⟨⟨⟨⟨⟨⟨hCta, hLdLt⟩, hCsLt⟩, _⟩, hRsLe⟩, hCmLe⟩, _⟩, hCsLe⟩, _⟩
        have hLd16 : hs.ldParamId < 16 := lt_of_lt_of_le hLdLt hU32Len
        have hLdMod : hs.ldParamId % 16 = hs.ldParamId := Nat.mod_eq_of_lt hLd16
        have hS2_3 : st3.sgprs 2 = BitVec.ofNat 32 wgX := by rw [hPp.2.1 2 (by omega), hSt2.1, hStU_s2]
        have hS3_3 : st3.sgprs 3 = BitVec.ofNat 32 wgY := by
          rw [hPp.2.1 3 (by omega), hSt2.1, hStU_s3 hEnY]
        have hSld_3 : st3.sgprs (20 + hs.ldParamId % 16) = BitVec.ofNat 32 (u32s hs.ldParamId).toNat := by
          rw [hLdMod, hPp.2.1 (20 + hs.ldParamId) (by omega), hSt2.1, huRes.2.2.2.2.2 hs.ldParamId hLdLt]
          exact BitVec.eq_of_toNat_eq (by simp)
        have hHoE := emitMatrixAddrHoistPrologue_execRO NW hs hNw1 hNwLe hNwPow hCta hLd16 hCsLt hRsLe hCmLe hCsLe
          w wgX wgY (u32s hs.ldParamId).toNat st3 hS2_3 hS3_3 hSld_3
          (fun l => by rw [hPp.1, hSt2.2.1 l]) (fun l r hr => by rw [hPp.1, hSt2.2.2 l r hr])
        refine ⟨?_, fun _ => ?_, ?_, ?_, ?_, ?_, hHoE.2.1, hHoE.2.2.1, fun l => ?_⟩
        · rw [hHoE.1 2 (by omega), hS2_3]
        · rw [hHoE.1 3 (by omega), hS3_3]
        · intro idx hidx
          have hi8 := Nat.lt_of_lt_of_le hidx hPtrLen
          obtain ⟨_, hhi⟩ := physPtrSaddr_lt20 hi8
          rw [hHoE.1 _ (by omega), hHoE.1 _ (by omega), hPp.2.1 _ (by omega), hPp.2.1 _ (by omega), hSt2.1]
          exact hStU_ptrs idx hidx
        · intro j hj
          rw [hHoE.1 (20 + j) (by omega), hPp.2.1 (20 + j) (by omega), hSt2.1]
          exact huRes.2.2.2.2.2 j hj
        · intro id hid
          have h40 : 40 ≤ physLoopIterSgpr id := by simp [physLoopIterSgpr]
          rw [hHoE.1 _ (Or.inr h40), hPp.2.2.1 id hid]
        · intro id hid
          have h40 : 40 ≤ physLoopLimSgpr id := by simp [physLoopLimSgpr]; omega
          rw [hHoE.1 _ (Or.inr h40), hPp.2.2.2 id hid]; rfl
        · exact ⟨hHoE.2.2.2.1 l, hHoE.2.2.2.2.1 l, hHoE.2.2.2.2.2.1 l,
            hHoE.2.2.2.2.2.2.1 l, hHoE.2.2.2.2.2.2.2.1 l, hHoE.2.2.2.2.2.2.2.2.1 l, hHoE.2.2.2.2.2.2.2.2.2 l⟩
  exact
    { hbm_eq := rfl
      lds_eq := rfl
      wgX_eq := fun w => by change (execStraightRO _ _).sgprs 2 = _; exact (hWaveEq w).1
      wgY_eq := fun hY w => by change (execStraightRO _ _).sgprs 3 = _; exact (hWaveEq w).2.1 hY
      ptrs_eq := fun w idx hidx => by
        change bvAddr64 ((execStraightRO _ _).sgprs _) ((execStraightRO _ _).sgprs _) = _
        exact (hWaveEq w).2.2.1 idx hidx
      u32s_eq := fun w j hj => by change (execStraightRO _ _).sgprs _ = _; exact (hWaveEq w).2.2.2.1 j hj
      loopIters_eq := fun w id hid => by
        change (execStraightRO _ _).sgprs _ = _; exact (hWaveEq w).2.2.2.2.1 id hid
      loopLims_eq := fun w id hid => by
        change (execStraightRO _ _).sgprs _ = _; exact (hWaveEq w).2.2.2.2.2.1 id hid
      lane_eq := fun w l => by change (execStraightRO _ _).vgprs l 0 = _; exact (hWaveEq w).2.2.2.2.2.2.1 l
      vregs_eq := fun w l r hr => by
        change (execStraightRO _ _).vgprs l r = _; exact (hWaveEq w).2.2.2.2.2.2.2.1 l r hr
      hoist_ok := fun _ => by
        unfold HoistAddrsOk
        cases hHo : hk.hoistMatrixAddrs with
        | none => trivial
        | some hs =>
            intro w l
            have hW := (hWaveEq w).2.2.2.2.2.2.2.2
            rw [hHo] at hW
            simpa [hWaveView w, initT, TState.init, TState.toMat] using hW l }

end Prologue

section Kernel


/-- Whether the body contains a scalar leaf. -/
def hasScalarLeaf : HStmt → Bool
  | .loadTile .. | .storeTile .. | .tileMap .. | .tileReduce .. => true
  | .seq a b | .condBranch _ _ a b => hasScalarLeaf a || hasScalarLeaf b
  | .parGrid _ _ _ b | .forLoop _ _ _ b => hasScalarLeaf b
  | .pipelinedLoop _ _ _ p s0 s1 e =>
      hasScalarLeaf p || hasScalarLeaf s0 || hasScalarLeaf s1 || hasScalarLeaf e
  | _ => false

/-- Scalar leaves are admitted (kernel-level scalar conditions, and the body has scalar leaves). -/
def sOkOf (hk : HKernel) (NW : Nat) : Bool := scalarKernelOk hk NW && hasScalarLeaf hk.body

/-- Kernel-level static conditions of the lock-step theorem (all decidable). -/
def MixKernelOk (hk : HKernel) (NW : Nat) : Bool :=
  decide (hk.tensors.length ≤ regMapPtrSlots) && decide (hk.u32Params.length ≤ regMapU32Slots) &&
    (!hk.hoistMatrixAddrs.isSome || matKernelOk hk NW) &&
    mixWf hk NW (matKernelOk hk NW) (sOkOf hk NW) true hk.body &&
    (match hk.hoistMatrixAddrs with
     | none => true
     | some hs => hk.body.wfHoistSpec hs hk.smemTiles true)

/-- **The whole raw lowered kernel simulates the interpreter** (multi-wave, mixed bodies). -/
theorem lowerHKernelRaw_mix_bvWgGStmtWP (hk : HKernel) (n : Nat) (hK : MixKernelOk hk (n + 2) = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hB : sOkOf hk (n + 2) = true → 4 * (wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32)
    (tF : TState (n + 2))
    (hrun : hk.body.run hk (n + 2) (TState.init hk (n + 2) hbmInit ptrs u32s wgX wgY wgZ) = some tF) :
    BvWgGStmtWP (lowerHKernelRaw hk)
      (abiInitBvWorkgroupState (n + 2) 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun bvF => TMatchesBv hk (n + 2) tF bvF) := by
  simp only [MixKernelOk, Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true,
    Bool.not_eq_true'] at hK
  obtain ⟨⟨⟨⟨hPtrLen, hU32Len⟩, hHoK⟩, hwfB⟩, hHoW⟩ := hK
  have hHoK' : hk.hoistMatrixAddrs.isSome = true → matKernelOk hk (n + 2) = true := by
    intro h; rcases hHoK with h' | h'
    · rw [h'] at h; cases h
    · exact h'
  have hPro := abi_init_mix_prologue hk _ _ hwfB hPtrLen hU32Len hHoK' ptrs u32s kernarg hka hbmInit
    wgX wgY wgZ
  have hHoistWf :
      match hk.hoistMatrixAddrs with
      | none => hk.hoistMatrixAddrs.isSome = false
      | some hs => hk.body.wfHoistSpec hs hk.smemTiles hk.hoistMatrixAddrs.isSome = true := by
    cases hHo : hk.hoistMatrixAddrs with
    | none => simp [hHo]
    | some hs => rw [hHo] at hHoW; simpa [hHo] using hHoW
  unfold lowerHKernelRaw
  refine .seq _ _ hPro fun bv1 hm1 => .mono
    (lowerHStmt_sim hk n _ _ id (fun h => by simp only [sOkOf, Bool.and_eq_true] at h; exact h.1) hk.body true hk.hoistMatrixAddrs.isSome hwfB hHoistWf _ tF hrun
      hB [] (fun _ => rfl) bv1 hm1) ?_
  rintro bvF ⟨hmF, _, _⟩
  exact hmF.dropHoist

/-- The same through `insertAutoSync`, i.e. for `(lowerHKernel hk).body`. -/
theorem lowerHKernel_mix_bvWgGStmtWP (hk : HKernel) (n : Nat) (hK : MixKernelOk hk (n + 2) = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hB : sOkOf hk (n + 2) = true → 4 * (wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32)
    (tF : TState (n + 2))
    (hrun : hk.body.run hk (n + 2) (TState.init hk (n + 2) hbmInit ptrs u32s wgX wgY wgZ) = some tF) :
    BvWgGStmtWP (lowerHKernel hk).body
      (abiInitBvWorkgroupState (n + 2) 32 (buildAbiConfig hk) hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))
      (fun bvF => TMatchesBv hk (n + 2) tF bvF) :=
  insertAutoSync_preserves_bvWgExec hk.arch
    (lowerHKernelRaw_mix_bvWgGStmtWP hk n hK ptrs u32s kernarg hka hbmInit wgX wgY wgZ hB tF hrun)

/-- **The lock-step theorem of the IR** (multi-wave): a successful run of the reference
interpreter is matched by a lock-step trace of the compiled body from the ABI launch state, ending
in a machine state related to the final IR state by the unified relation. -/
theorem lowerHKernel_lockstep (hk : HKernel) (n : Nat) (hK : MixKernelOk hk (n + 2) = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hB : sOkOf hk (n + 2) = true → 4 * (wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32)
    (tF : TState (n + 2))
    (hrun : hk.body.run hk (n + 2) (TState.init hk (n + 2) hbmInit ptrs u32s wgX wgY wgZ) = some tF) :
    ∃ tr, GTrace (lowerHKernel hk).body
        (abiInitBvWorkgroupState (n + 2) 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) tr ∧
      TMatchesBv hk (n + 2) tF (MProg.lockRun tr
        (abiInitBvWorkgroupState (n + 2) 32 (buildAbiConfig hk) hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ))) :=
  bvWgGStmtWP_gtrace
    (lowerHKernel_mix_bvWgGStmtWP hk n hK ptrs u32s kernarg hka hbmInit wgX wgY wgZ hB tF hrun)

end Kernel

end OpLean.Compiler.IR
