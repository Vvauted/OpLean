/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.CfgScoreboardR
public import OpLean.Lang.InflightWave

/-!
# Relaxed In-Order LDS Wait Soundness for Asynchronous In-Flight Waves
(`OpLean.Lang.InflightRelaxed`)

Bridges `OpLean.AMDGPU.CfgScoreboardR` (`stepSafeR` / `CfgSafeR`) directly into
`OpLean.Lang.InflightWave`:
1. **`issue_pairOk_of_stepSafeR`**: proves that `stepSafeR Q (x.ins.toSbOpFor arch) = true`
   (which relaxes same-wave `ds_write → ds_load` `lgkmcnt(0)` while preserving `vm` LDS-DMA
   ordering and `ldsReadRegPending` WAR protection) implies `∀ e ∈ pend, PairOk arch e x` —
   the **exact** invariant required by `InflightWave` for asynchronous in-flight retirement!
2. **`nonMem_disj_of_stepSafeR`**: proves that `stepSafeR Q (F.toSbOpFor arch) = true` for any
   non-memory, non-sync instruction `F` implies full register disjointness & `ds_write` WAR
   freedom against every in-flight entry `e ∈ pend`.
3. **`relaxed_barrier_still_drains`**: proves that `stepSafeR Q .sBarrier = true` still implies
   `barrierSafe Q = true` (empty `lgkm`, empty `vs`, no pending HBM or LDS writes).
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

omit [OpLean.Lang.HwFp] in
/-- **`stepSafeR` implies `PairOk` on issue (`issue_pairOk_of_stepSafeR`).**
Same-wave `ds_write → ds_load` without `lgkmcnt(0)` preserves the exact `InflightWave` `PairOk`
invariant because `InflightDefs` already orders conflicting LDS accesses in `PerformOk` and
retires DS operations FIFO in `RetireOrderOk`. -/
theorem issue_pairOk_of_stepSafeR {W : Nat} {arch : String} {Q : ScoreboardState}
    {pend : List (InflightOp W)} (hE : Embed arch Q pend) (hok : ∀ e ∈ pend, EntryOk arch e)
    {x : InflightOp W} (hx : EntryOk arch x) (hs : stepSafeR Q (x.ins.toSbOpFor arch) = true) :
    ∀ e ∈ pend, PairOk arch e x := by
  intro e he
  have hs' : stepRegSafe Q (x.ins.toSbOpFor arch) = true ∧
      stepLdsSafeR Q (x.ins.toSbOpFor arch) = true := by
    simpa [stepSafeR] using hs
  rcases sbOp_of_hwQueue hx.queue hx.wf with ⟨hq, r, wr, h, hop⟩ | ⟨hq, r, hop⟩ | ⟨hq, r, hop⟩ |
      ⟨hq, r, wr, rl, wl, hop⟩
  · have eR : instrReadRegs arch x.ins = r := by simp [instrReadRegs, hop, sbReadRegs]
    have eW : instrWriteRegs arch x.ins = wr := by simp [instrWriteRegs, hop, sbWriteRegs]
    rw [hop] at hs'
    simp only [stepRegSafe, stepLdsSafeR, Bool.and_eq_true, Bool.not_eq_true'] at hs'
    obtain ⟨⟨hR, hW⟩, hL⟩ := hs'
    refine ⟨?_, ?_, ?_⟩
    · by_cases hv : e.queue = .vm
      · exact Or.inr ⟨hv, hq⟩
      · exact Or.inl (by rw [eW]; exact hE.disj_nonVm hok hW e he hv)
    · rw [eR]; exact hE.disj_any hok hR e he
    · intro hr; rw [eW]; exact hE.disj_lds hok hL e he hr
  · have eR : instrReadRegs arch x.ins = r := by simp [instrReadRegs, hop, sbReadRegs]
    have eW : instrWriteRegs arch x.ins = [] := by simp [instrWriteRegs, hop, sbWriteRegs]
    rw [hop] at hs'
    simp only [stepRegSafe, Bool.not_eq_true'] at hs'
    refine ⟨Or.inl (fun _ _ hb => by rw [eW] at hb; cases hb), ?_,
      fun _ _ ha _ => by rw [eW] at ha; cases ha⟩
    rw [eR]; exact hE.disj_any hok hs'.1 e he
  · have eR : instrReadRegs arch x.ins = r := by simp [instrReadRegs, hop, sbReadRegs]
    have eW : instrWriteRegs arch x.ins = [] := by simp [instrWriteRegs, hop, sbWriteRegs]
    rw [hop] at hs'
    simp only [stepRegSafe, Bool.not_eq_true'] at hs'
    refine ⟨Or.inl (fun _ _ hb => by rw [eW] at hb; cases hb), ?_,
      fun _ _ ha _ => by rw [eW] at ha; cases ha⟩
    rw [eR]; exact hE.disj_any hok hs'.1 e he
  · have eR : instrReadRegs arch x.ins = r := by simp [instrReadRegs, hop, sbReadRegs]
    have eW : instrWriteRegs arch x.ins = wr := by simp [instrWriteRegs, hop, sbWriteRegs]
    have hFilterEq : wr.filter (· != kSbSmemNoDstTag) = wr := by
      rw [List.filter_eq_self]
      intro a ha
      have hne : a ≠ kSbSmemNoDstTag := by
        cases hxi : x.ins with
        | sLoad c sd sb off =>
          have hwf := hx.wf
          rw [hxi] at hop hwf
          simp only [Cdna3Instr.toSbOpFor, SbOp.issueLgkm.injEq] at hop
          rcases hop with ⟨_, rfl, _, _⟩
          simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
          simp only [List.mem_map, List.mem_range] at ha
          rcases ha with ⟨i, hi, rfl⟩
          unfold kSbSmemNoDstTag; omega
        | dsRead w vd ad off =>
          have hwf := hx.wf
          rw [hxi] at hop hwf
          simp only [Cdna3Instr.toSbOpFor, SbOp.issueLgkm.injEq] at hop
          rcases hop with ⟨_, rfl, _, _⟩
          simp only [instrInflightWf, GRegSpan.vecWf, GRegSpan.sbWf, Bool.and_eq_true, bne_iff_ne,
            decide_eq_true_eq] at hwf
          simp only [GRegSpan.toSbRegs, List.mem_map, List.mem_range] at ha
          rcases ha with ⟨i, hi, rfl⟩
          cases hk : vd.kind <;> simp_all [kSbSmemNoDstTag] <;> omega
        | dsWrite w ad sr off =>
          rw [hxi] at hop
          simp only [Cdna3Instr.toSbOpFor, SbOp.issueLgkm.injEq] at hop
          rcases hop with ⟨_, rfl, _, _⟩
          cases ha
        | dsSwizzle vd ad off =>
          have hwf := hx.wf
          rw [hxi] at hop hwf
          simp only [Cdna3Instr.toSbOpFor, SbOp.issueLgkm.injEq] at hop
          rcases hop with ⟨_, rfl, _, _⟩
          simp only [instrInflightWf, GRegSpan.vecWf, GRegSpan.sbWf, Bool.and_eq_true, bne_iff_ne,
            decide_eq_true_eq] at hwf
          simp only [GRegSpan.toSbRegs, List.mem_map, List.mem_range] at ha
          rcases ha with ⟨i, hi, rfl⟩
          cases hk : vd.kind <;> simp_all [kSbSmemNoDstTag] <;> omega
        | _ =>
          rw [hxi] at hop
          simp only [Cdna3Instr.toSbOpFor] at hop
          (try split at hop) <;> cases hop
      exact bne_iff_ne.2 hne
    rw [hop] at hs'
    simp only [stepRegSafe, stepLdsSafeR, hFilterEq, Bool.and_eq_true, Bool.not_eq_true'] at hs'
    obtain ⟨⟨hR, hW⟩, -, hL⟩ := hs'
    exact ⟨Or.inl (by rw [eW]; exact hE.disj_any hok hW e he),
      by rw [eR]; exact hE.disj_any hok hR e he,
      fun hr => by rw [eW]; exact hE.disj_lds hok hL e he hr⟩

omit [OpLean.Lang.HwFp] in
/-- **`stepSafeR` at a non-memory instruction implies full register & `ds_write` WAR disjointness.** -/
theorem nonMem_disj_of_stepSafeR {W : Nat} {arch : String} {Q : ScoreboardState}
    {pend : List (InflightOp W)} (hE : Embed arch Q pend) (hok : ∀ e ∈ pend, EntryOk arch e)
    {F : Cdna3Instr} (hF : hwQueue? arch F = none) (hsync : isSyncInstr F = false)
    (hs : stepSafeR Q (F.toSbOpFor arch) = true) :
    ∀ e ∈ pend, RegDisj (instrWriteRegs arch e.ins) (instrReadRegs arch F) ∧
      RegDisj (instrWriteRegs arch e.ins) (instrWriteRegs arch F) ∧
      (readsRegsAtPerform e.ins = true →
        RegDisj (instrWriteRegs arch F) (instrReadRegs arch e.ins)) := by
  intro e he
  obtain ⟨r, wr, hop⟩ := sbOp_of_nonMem hF hsync
  have eR : instrReadRegs arch F = r := by simp [instrReadRegs, hop, sbReadRegs]
  have eW : instrWriteRegs arch F = wr := by simp [instrWriteRegs, hop, sbWriteRegs]
  rw [hop] at hs
  simp only [stepSafeR, stepRegSafe, stepLdsSafeR, Bool.and_eq_true, Bool.not_eq_true'] at hs
  obtain ⟨⟨hR, hW⟩, hL⟩ := hs
  exact ⟨by rw [eR]; exact hE.disj_any hok hR e he, by rw [eW]; exact hE.disj_any hok hW e he,
    fun hr => by rw [eW]; exact hE.disj_lds hok hL e he hr⟩

omit [OpLean.Lang.HwFp] in
/-- `stepSafeR` at `.sBarrier` still enforces full `barrierSafe` drain. -/
theorem relaxed_barrier_still_drains {Q : ScoreboardState}
    (hs : stepSafeR Q .sBarrier = true) : barrierSafe Q = true := by
  simpa [stepSafeR, stepRegSafe, stepLdsSafeR] using hs

end OpLean.Lang
