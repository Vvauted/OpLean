/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.CompileCore
public import OpLean.Lang.Sync
public import OpLean.Lang.Layout

/-!
# Soundness of `OpLean.Lang` Compilation to `ScoreboardCore.SbCfg` (`OpLean.Lang.CompileSound`)

Proves the shared compiler soundness theorems once for every program written in `OpLean.Lang`:
* `compileKernel_toSbCfg_safe`: any `GSyncTriple emptyAbs k.body post` derivation implies
  `CfgSafe (compileKernel k).toSbCfg` (register RAW/WAW safety + LDS/barrier ordering across all
  paths, scalar branches, `predSplit` regions, `forRange` loops, and 2-phase `pingPong` loops).
* `compileKernel_toSbCfg_regSafe`: immediate `CfgRegSafe` corollary.
* `compileKernel_zero_spill` / `compileKernel_lds_within_mi300x`: hardware realizability preservation.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

private lemma absAnyRegPending_nil (a : AbsScoreboard) :
    absAnyRegPending [] a = false := rfl

private lemma absAnyRegPending_cons (r : ℕ) (rs : List ℕ) (a : AbsScoreboard)
    (hr : absAnyRegPending [r] a = false) (hrs : absAnyRegPending rs a = false) :
    absAnyRegPending (r :: rs) a = false := by
  cases rs with
  | nil => exact hr
  | cons r2 rs2 =>
      unfold absAnyRegPending at hr hrs ⊢
      simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte] at hr hrs ⊢
      split
      · rfl
      · simp_all [List.any_cons]

private lemma absLdsReadRegPending_nil (a : AbsScoreboard) :
    absLdsReadRegPending [] a = false := rfl

private lemma absLdsReadRegPending_scalar {r : ℕ} (hrGe : sbSgprOffset ≤ r) (a : AbsScoreboard) :
    absLdsReadRegPending [r] a = false := by
  unfold absLdsReadRegPending
  have hflt : ([r].filter (· < sbSgprOffset)) = [] := by
    simp only [List.filter_cons, List.filter_nil]
    have hf : decide (r < sbSgprOffset) = false := decide_eq_false (by omega)
    simp [hf]
  simp [hflt]

private lemma absStepSafe_nop (a : AbsScoreboard) :
    absStepSafe a (.valuOrMfma [] []) = true := by
  simp [absStepSafe, absStepRegSafe, absStepLdsSafe, absAnyRegPending_nil, absLdsReadRegPending_nil]

private lemma absStepSafe_scalarRead (r : ℕ) (a : AbsScoreboard)
    (hr : absAnyRegPending [r] a = false) :
    absStepSafe a (.valuOrMfma [r] []) = true := by
  simp [absStepSafe, absStepRegSafe, absStepLdsSafe, hr, absAnyRegPending_nil, absLdsReadRegPending_nil]

private lemma absStepSafe_scalarRead2 (r₁ r₂ : ℕ) (a : AbsScoreboard)
    (h1 : absAnyRegPending [r₁] a = false) (h2 : absAnyRegPending [r₂] a = false) :
    absStepSafe a (.valuOrMfma [r₁, r₂] []) = true := by
  have h12 : absAnyRegPending [r₁, r₂] a = false :=
    absAnyRegPending_cons r₁ [r₂] a h1 h2
  simp [absStepSafe, absStepRegSafe, absStepLdsSafe, h12, absAnyRegPending_nil, absLdsReadRegPending_nil]

private lemma absStepSafe_scalarRw1 (r : ℕ) (a : AbsScoreboard)
    (hr : absAnyRegPending [r] a = false) (hrGe : sbSgprOffset ≤ r) :
    absStepSafe a (.valuOrMfma [r] [r]) = true := by
  simp [absStepSafe, absStepRegSafe, absStepLdsSafe, hr, absLdsReadRegPending_scalar hrGe]

private lemma absStepNext_valu (rs ws : List ℕ) (a : AbsScoreboard) :
    absStepNext a (.valuOrMfma rs ws) = a := rfl

/-- Structural invariant slice matching condition at block offset `base`. -/
def BlocksMatch (arch : String) (cfg : SbCfg) (inv : List AbsScoreboard) (base : ℕ)
    (blocks : List Cdna3Block) (invSlice : List AbsScoreboard) : Prop :=
  invSlice.length = blocks.length ∧
  ∀ i : ℕ, i < blocks.length →
    (∃ b, blocks[i]? = some b ∧ cfg[base + i]? = some (b.toBasicBlockFor arch)) ∧
    (∃ a, invSlice[i]? = some a ∧ inv[base + i]? = some a)

namespace BlocksMatch

lemma head {arch : String} {cfg : SbCfg} {inv : List AbsScoreboard} {base : ℕ}
    {b : Cdna3Block} {bs : List Cdna3Block} {a : AbsScoreboard} {as : List AbsScoreboard}
    (hm : BlocksMatch arch cfg inv base (b :: bs) (a :: as)) :
    cfg[base]? = some (b.toBasicBlockFor arch) ∧ inv[base]? = some a := by
  obtain ⟨⟨b', hb', hcfg⟩, ⟨a', ha', hinv⟩⟩ := hm.2 0 (by simp)
  simp at hb' ha'
  subst hb' ha'
  simpa using ⟨hcfg, hinv⟩

lemma tail {arch : String} {cfg : SbCfg} {inv : List AbsScoreboard} {base : ℕ}
    {b : Cdna3Block} {bs : List Cdna3Block} {a : AbsScoreboard} {as : List AbsScoreboard}
    (hm : BlocksMatch arch cfg inv base (b :: bs) (a :: as)) :
    BlocksMatch arch cfg inv (base + 1) bs as := by
  refine ⟨by simpa using hm.1, fun i hi => ?_⟩
  obtain ⟨⟨b', hb', hcfg⟩, ⟨a', ha', hinv⟩⟩ := hm.2 (i + 1) (by simpa using Nat.succ_lt_succ hi)
  have hb'' : bs[i]? = some b' := by simpa using hb'
  have ha'' : as[i]? = some a' := by simpa using ha'
  have heq : base + 1 + i = base + (i + 1) := by omega
  rw [heq]
  exact ⟨⟨b', hb'', hcfg⟩, ⟨a', ha'', hinv⟩⟩

lemma append_left {arch : String} {cfg : SbCfg} {inv : List AbsScoreboard} {base : ℕ}
    {bs₁ bs₂ : List Cdna3Block} {as₁ as₂ : List AbsScoreboard}
    (hlen : as₁.length = bs₁.length)
    (hm : BlocksMatch arch cfg inv base (bs₁ ++ bs₂) (as₁ ++ as₂)) :
    BlocksMatch arch cfg inv base bs₁ as₁ := by
  refine ⟨hlen, fun i hi => ?_⟩
  have hilt : i < (bs₁ ++ bs₂).length := by simp; omega
  obtain ⟨⟨b', hb', hcfg⟩, ⟨a', ha', hinv⟩⟩ := hm.2 i hilt
  have hialt : i < as₁.length := by omega
  rw [List.getElem?_append_left hi] at hb'
  rw [List.getElem?_append_left hialt] at ha'
  exact ⟨⟨b', hb', hcfg⟩, ⟨a', ha', hinv⟩⟩

lemma append_right {arch : String} {cfg : SbCfg} {inv : List AbsScoreboard} {base : ℕ}
    {bs₁ bs₂ : List Cdna3Block} {as₁ as₂ : List AbsScoreboard}
    (hlen : as₁.length = bs₁.length)
    (hm : BlocksMatch arch cfg inv base (bs₁ ++ bs₂) (as₁ ++ as₂)) :
    BlocksMatch arch cfg inv (base + bs₁.length) bs₂ as₂ := by
  have hlen2 : as₂.length = bs₂.length := by
    have h := hm.1
    simp only [List.length_append] at h
    omega
  refine ⟨hlen2, fun i hi => ?_⟩
  have hilt : bs₁.length + i < (bs₁ ++ bs₂).length := by simp; omega
  obtain ⟨⟨b', hb', hcfg⟩, ⟨a', ha', hinv⟩⟩ := hm.2 (bs₁.length + i) hilt
  have hle1 : bs₁.length ≤ bs₁.length + i := by omega
  have hle2 : as₁.length ≤ bs₁.length + i := by omega
  rw [List.getElem?_append_right hle1] at hb'
  rw [List.getElem?_append_right hle2] at ha'
  have hsub : bs₁.length + i - bs₁.length = i := by omega
  have hsub2 : bs₁.length + i - as₁.length = i := by omega
  rw [hsub] at hb'
  rw [hsub2] at ha'
  have hpc : base + bs₁.length + i = base + (bs₁.length + i) := by omega
  rw [hpc]
  exact ⟨⟨b', hb', hcfg⟩, ⟨a', ha', hinv⟩⟩

end BlocksMatch

private lemma checkBlock_of_parts {cfg : SbCfg} {inv : List AbsScoreboard} {pc : ℕ}
    {bb : BasicBlock} {aIn : AbsScoreboard}
    (hcfg : cfg[pc]? = some bb) (hinv : inv[pc]? = some aIn)
    (hsafe : absBlockSafe aIn bb.ops = true)
    (hedges : checkEdgeSuccs (absRunBlock aIn bb.ops) inv bb.succs = true) :
    checkBlockInvariant cfg inv pc = true := by
  unfold checkBlockInvariant
  rw [hcfg, hinv]
  simp [hsafe, hedges]

private lemma checkEdgeSuccs_singleton {aOut : AbsScoreboard} {inv : List AbsScoreboard}
    {s : ℕ} {aSucc : AbsScoreboard}
    (hs : inv[s]? = some aSucc) (hle : absLe aOut aSucc = true) :
    checkEdgeSuccs aOut inv [s] = true := by
  simp [checkEdgeSuccs, hs, hle]

private lemma checkEdgeSuccs_pair {aOut : AbsScoreboard} {inv : List AbsScoreboard}
    {s₁ s₂ : ℕ} {a₁ a₂ : AbsScoreboard}
    (hs₁ : inv[s₁]? = some a₁) (hle₁ : absLe aOut a₁ = true)
    (hs₂ : inv[s₂]? = some a₂) (hle₂ : absLe aOut a₂ = true) :
    checkEdgeSuccs aOut inv [s₁, s₂] = true := by
  simp [checkEdgeSuccs, hs₁, hle₁, hs₂, hle₂]

/-- Compositional invariant synthesis and block-verification theorem for `compileStmtAux`. -/
theorem compileStmtAux_sync_inv (arch : String) {pre post : AbsScoreboard} {s : GStmt}
    (h : GSyncTripleArch arch pre s post) :
    ∃ (entryInv : AbsScoreboard) (invSlice : List AbsScoreboard),
      invSlice.length = compileStmtLen s ∧
      invSlice[0]? = some entryInv ∧
      absLe pre entryInv = true ∧
      (∀ (base exitId : ℕ) (cfg : SbCfg) (inv : List AbsScoreboard) (exitInv : AbsScoreboard),
        BlocksMatch arch cfg inv base (compileStmtAux base exitId s) invSlice →
        inv[exitId]? = some exitInv →
        absLe post exitInv = true →
        ∀ pc, base ≤ pc → pc < base + compileStmtLen s →
          checkBlockInvariant cfg inv pc = true) := by
  induction h with
  | skip pre =>
      refine ⟨pre, [pre], rfl, rfl, absLe_refl pre, ?_⟩
      intro base exitId cfg inv exitInv hm hexit hle pc hlo hhi
      have hpc : pc = base := by simp [compileStmtLen] at hhi; omega
      subst hpc
      obtain ⟨hcfg, hinv⟩ := hm.head
      refine checkBlock_of_parts hcfg hinv ?_ ?_
      · simp [Cdna3Block.toBasicBlockFor, Cdna3Instr.toSbOpFor, absBlockSafe, absStepSafe_nop]
      · simp only [Cdna3Block.toBasicBlockFor, Cdna3Instr.toSbOpFor, List.map_cons, List.map_nil,
                   absRunBlock, List.foldl_cons, List.foldl_nil, absStepNext_valu]
        exact checkEdgeSuccs_singleton hexit hle
  | comment pre tag =>
      refine ⟨pre, [pre], rfl, rfl, absLe_refl pre, ?_⟩
      intro base exitId cfg inv exitInv hm hexit hle pc hlo hhi
      have hpc : pc = base := by simp [compileStmtLen] at hhi; omega
      subst hpc
      obtain ⟨hcfg, hinv⟩ := hm.head
      refine checkBlock_of_parts hcfg hinv ?_ ?_
      · simp [Cdna3Block.toBasicBlockFor, Cdna3Instr.toSbOpFor, absBlockSafe, absStepSafe_nop]
      · simp only [Cdna3Block.toBasicBlockFor, Cdna3Instr.toSbOpFor, List.map_cons, List.map_nil,
                   absRunBlock, List.foldl_cons, List.foldl_nil, absStepNext_valu]
        exact checkEdgeSuccs_singleton hexit hle
  | atomic pre s op hop hsafe =>
      obtain ⟨ins, hins, hsbe⟩ := compileAtomicInstr?_sound_for arch s op hop
      have hlen1 : compileStmtLen s = 1 := by
        cases s <;> simp [GStmt.atomicSbOpFor?] at hop <;> rfl
      refine ⟨pre, [pre], by simp [hlen1], rfl, absLe_refl pre, ?_⟩
      intro base exitId cfg inv exitInv hm hexit hle pc hlo hhi
      have hpc : pc = base := by omega
      subst pc
      have hcomp : compileStmtAux base exitId s =
          [{ id := base, label := s!"BB_{base}_{ins.mnemonic}",
             instrs := ins :: branchEnd exitId, succs := [exitId] }] := by
        cases s <;> simp [GStmt.atomicSbOpFor?] at hop <;>
          simp [compileStmtAux, hins]
      rw [hcomp] at hm
      obtain ⟨hcfg, hinv⟩ := hm.head
      refine checkBlock_of_parts hcfg hinv ?_ ?_
      · simp only [Cdna3Block.toBasicBlockFor, branchEnd, List.map_cons, List.map_nil]
        rw [hsbe]
        simp only [Cdna3Instr.toSbOpFor, absBlockSafe, Bool.and_eq_true]
        exact ⟨hsafe, absStepSafe_nop _, trivial⟩
      · simp only [Cdna3Block.toBasicBlockFor, branchEnd, List.map_cons, List.map_nil]
        rw [hsbe]
        simp only [Cdna3Instr.toSbOpFor, absRunBlock, List.foldl_cons, List.foldl_nil, absStepNext_valu]
        exact checkEdgeSuccs_singleton hexit hle
  | @seq pre mid post s₁ s₂ h₁ h₂ ih₁ ih₂ =>
      obtain ⟨e₁, slice₁, hlen₁, hhead₁, hle₁, hchk₁⟩ := ih₁
      obtain ⟨e₂, slice₂, hlen₂, hhead₂, hle₂, hchk₂⟩ := ih₂
      refine ⟨e₁, slice₁ ++ slice₂, ?_, ?_, hle₁, ?_⟩
      · simp [compileStmtLen, hlen₁, hlen₂]
      · have hpos₁ : 0 < slice₁.length := by rw [hlen₁]; exact compileStmtLen_pos s₁
        rw [List.getElem?_append_left hpos₁]
        exact hhead₁
      · intro base exitId cfg inv exitInv hm hexit hle pc hlo hhi
        simp only [compileStmtAux, compileStmtLen] at hm hhi
        have hbm₁ : BlocksMatch arch cfg inv base (compileStmtAux base (base + compileStmtLen s₁) s₁) slice₁ :=
          hm.append_left (by rw [hlen₁, compileStmtAux_length])
        have hlen1' : (compileStmtAux base (base + compileStmtLen s₁) s₁).length = compileStmtLen s₁ :=
          compileStmtAux_length s₁ base (base + compileStmtLen s₁)
        have hbm₂ : BlocksMatch arch cfg inv (base + compileStmtLen s₁)
            (compileStmtAux (base + compileStmtLen s₁) exitId s₂) slice₂ := by
          simpa [hlen1'] using hm.append_right (by rw [hlen₁, compileStmtAux_length])
        have hmidInv : inv[base + compileStmtLen s₁]? = some e₂ := by
          obtain ⟨_, ⟨a, ha, hinvM⟩⟩ := hbm₂.2 0 (by rw [compileStmtAux_length]; exact compileStmtLen_pos s₂)
          rw [hhead₂] at ha
          injection ha with hae
          subst hae
          simpa using hinvM
        by_cases hsplit : pc < base + compileStmtLen s₁
        · exact hchk₁ base (base + compileStmtLen s₁) cfg inv e₂ hbm₁ hmidInv hle₂ pc hlo hsplit
        · exact hchk₂ (base + compileStmtLen s₁) exitId cfg inv exitInv hbm₂ hexit hle pc (by omega) (by omega)
  | conseq hpre _ hpost ih =>
      obtain ⟨entrySub, invSlice, hlen, hhead, hleSub, hchk⟩ := ih
      refine ⟨entrySub, invSlice, hlen, hhead, absLe_trans hpre hleSub, ?_⟩
      intro base exitId cfg inv exitInv hm hexit hleExit pc hlo hhi
      exact hchk base exitId cfg inv exitInv hm hexit (absLe_trans hpost hleExit) pc hlo hhi
  | @ifScalar pre tPost ePost post tag cond t e hcond ht he htLe heLe ihT ihE =>
      obtain ⟨eT, sliceT, hlenT, hheadT, hleT, hchkT⟩ := ihT
      obtain ⟨eE, sliceE, hlenE, hheadE, hleE, hchkE⟩ := ihE
      refine ⟨pre, pre :: (sliceT ++ sliceE), ?_, rfl, absLe_refl pre, ?_⟩
      · simp [compileStmtLen, hlenT, hlenE]; omega
      · intro base exitId cfg inv exitInv hm hexit hleExit pc hlo hhi
        simp only [compileStmtAux, compileStmtLen] at hm hhi
        obtain ⟨hcfgHdr, hinvHdr⟩ := hm.head
        have hmTail := hm.tail
        have hbmT : BlocksMatch arch cfg inv (base + 1) (compileStmtAux (base + 1) exitId t) sliceT :=
          hmTail.append_left (by rw [hlenT, compileStmtAux_length])
        have hlenT' : (compileStmtAux (base + 1) exitId t).length = compileStmtLen t :=
          compileStmtAux_length t (base + 1) exitId
        have hbmE : BlocksMatch arch cfg inv (base + 1 + compileStmtLen t)
            (compileStmtAux (base + 1 + compileStmtLen t) exitId e) sliceE := by
          simpa [hlenT'] using hmTail.append_right (by rw [hlenT, compileStmtAux_length])
        have hinvThen : inv[base + 1]? = some eT := by
          obtain ⟨_, ⟨a, ha, hinvT⟩⟩ := hbmT.2 0 (by rw [compileStmtAux_length]; exact compileStmtLen_pos t)
          rw [hheadT] at ha; injection ha with hae; subst hae; simpa using hinvT
        have hinvElse : inv[base + 1 + compileStmtLen t]? = some eE := by
          obtain ⟨_, ⟨a, ha, hinvE⟩⟩ := hbmE.2 0 (by rw [compileStmtAux_length]; exact compileStmtLen_pos e)
          rw [hheadE] at ha; injection ha with hae; subst hae; simpa using hinvE
        by_cases hpc0 : pc = base
        · subst hpc0
          refine checkBlock_of_parts hcfgHdr hinvHdr ?_ ?_
          · simp only [Cdna3Block.toBasicBlockFor, List.map_cons, List.map_nil, Cdna3Instr.toSbOpFor,
                       absBlockSafe, Bool.and_eq_true]
            exact ⟨absStepSafe_scalarRead _ pre hcond, absStepSafe_nop _, absStepSafe_nop _, trivial⟩
          · simp only [Cdna3Block.toBasicBlockFor, List.map_cons, List.map_nil, Cdna3Instr.toSbOpFor,
                       absRunBlock, List.foldl_cons, List.foldl_nil, absStepNext_valu]
            exact checkEdgeSuccs_pair hinvThen hleT hinvElse hleE
        · by_cases hpcT : pc < base + 1 + compileStmtLen t
          · exact hchkT (base + 1) exitId cfg inv exitInv hbmT hexit (absLe_trans htLe hleExit) pc (by omega) hpcT
          · exact hchkE (base + 1 + compileStmtLen t) exitId cfg inv exitInv hbmE hexit (absLe_trans heLe hleExit) pc (by omega) (by omega)
  | @predSplit pre tPost ePost post tag cond t e hcond ht he htLe heLe ihT ihE =>
      obtain ⟨eT, sliceT, hlenT, hheadT, hleT, hchkT⟩ := ihT
      obtain ⟨eE, sliceE, hlenE, hheadE, hleE, hchkE⟩ := ihE
      refine ⟨pre, pre :: (sliceT ++ sliceE), ?_, rfl, absLe_refl pre, ?_⟩
      · simp [compileStmtLen, hlenT, hlenE]; omega
      · intro base exitId cfg inv exitInv hm hexit hleExit pc hlo hhi
        simp only [compileStmtAux, compileStmtLen] at hm hhi
        obtain ⟨hcfgHdr, hinvHdr⟩ := hm.head
        have hmTail := hm.tail
        have hbmT : BlocksMatch arch cfg inv (base + 1) (compileStmtAux (base + 1) exitId t) sliceT :=
          hmTail.append_left (by rw [hlenT, compileStmtAux_length])
        have hlenT' : (compileStmtAux (base + 1) exitId t).length = compileStmtLen t :=
          compileStmtAux_length t (base + 1) exitId
        have hbmE : BlocksMatch arch cfg inv (base + 1 + compileStmtLen t)
            (compileStmtAux (base + 1 + compileStmtLen t) exitId e) sliceE := by
          simpa [hlenT'] using hmTail.append_right (by rw [hlenT, compileStmtAux_length])
        have hinvThen : inv[base + 1]? = some eT := by
          obtain ⟨_, ⟨a, ha, hinvT⟩⟩ := hbmT.2 0 (by rw [compileStmtAux_length]; exact compileStmtLen_pos t)
          rw [hheadT] at ha; injection ha with hae; subst hae; simpa using hinvT
        have hinvElse : inv[base + 1 + compileStmtLen t]? = some eE := by
          obtain ⟨_, ⟨a, ha, hinvE⟩⟩ := hbmE.2 0 (by rw [compileStmtAux_length]; exact compileStmtLen_pos e)
          rw [hheadE] at ha; injection ha with hae; subst hae; simpa using hinvE
        by_cases hpc0 : pc = base
        · subst hpc0
          refine checkBlock_of_parts hcfgHdr hinvHdr ?_ ?_
          · simp only [Cdna3Block.toBasicBlockFor, List.map_cons, List.map_nil, Cdna3Instr.toSbOpFor,
                       absBlockSafe, Bool.and_eq_true]
            exact ⟨absStepSafe_scalarRead _ pre hcond, absStepSafe_nop _, absStepSafe_nop _, trivial⟩
          · simp only [Cdna3Block.toBasicBlockFor, List.map_cons, List.map_nil, Cdna3Instr.toSbOpFor,
                       absRunBlock, List.foldl_cons, List.foldl_nil, absStepNext_valu]
            exact checkEdgeSuccs_pair hinvThen hleT hinvElse hleE
        · by_cases hpcT : pc < base + 1 + compileStmtLen t
          · exact hchkT (base + 1) exitId cfg inv exitInv hbmT hexit (absLe_trans htLe hleExit) pc (by omega) hpcT
          · exact hchkE (base + 1 + compileStmtLen t) exitId cfg inv exitInv hbmE hexit (absLe_trans heLe hleExit) pc (by omega) (by omega)
  | @forRange pre invLoop post tag iter lim trips body hPre hIter hLim hBody hPost ih =>
      obtain ⟨eB, sliceB, hlenB, hheadB, hleB, hchkB⟩ := ih
      refine ⟨invLoop, invLoop :: (sliceB ++ [invLoop]), ?_, rfl, hPre, ?_⟩
      · simp [compileStmtLen, hlenB]; omega
      · intro base exitId cfg inv exitInv hm hexit hleExit pc hlo hhi
        simp only [compileStmtAux, compileStmtLen] at hm hhi
        obtain ⟨hcfgHdr, hinvHdr⟩ := hm.head
        have hmTail := hm.tail
        have hbmB : BlocksMatch arch cfg inv (base + 1)
            (compileStmtAux (base + 1) (base + 1 + compileStmtLen body) body) sliceB :=
          hmTail.append_left (by rw [hlenB, compileStmtAux_length])
        have hlenB' : (compileStmtAux (base + 1) (base + 1 + compileStmtLen body) body).length = compileStmtLen body :=
          compileStmtAux_length body (base + 1) (base + 1 + compileStmtLen body)
        have hbmLatch : BlocksMatch arch cfg inv (base + 1 + compileStmtLen body)
            [{ id := base + 1 + compileStmtLen body, label := s!"BB_{base + 1 + compileStmtLen body}_latch_{tag}",
               instrs := [.sAddImm1U32 iter iter, .sBranch base], succs := [base] }] [invLoop] := by
          simpa [hlenB'] using hmTail.append_right (by rw [hlenB, compileStmtAux_length])
        obtain ⟨hcfgLatch, hinvLatch⟩ := hbmLatch.head
        have hinvBody : inv[base + 1]? = some eB := by
          obtain ⟨_, ⟨a, ha, hinvB⟩⟩ := hbmB.2 0 (by rw [compileStmtAux_length]; exact compileStmtLen_pos body)
          rw [hheadB] at ha; injection ha with hae; subst hae; simpa using hinvB
        by_cases hpc0 : pc = base
        · subst hpc0
          refine checkBlock_of_parts hcfgHdr hinvHdr ?_ ?_
          · simp only [Cdna3Block.toBasicBlockFor, List.map_cons, List.map_nil, Cdna3Instr.toSbOpFor,
                       absBlockSafe, Bool.and_eq_true]
            exact ⟨absStepSafe_scalarRead2 _ _ invLoop hIter hLim, absStepSafe_nop _, absStepSafe_nop _, trivial⟩
          · simp only [Cdna3Block.toBasicBlockFor, List.map_cons, List.map_nil, Cdna3Instr.toSbOpFor,
                       absRunBlock, List.foldl_cons, List.foldl_nil, absStepNext_valu]
            exact checkEdgeSuccs_pair hinvBody hleB hexit (absLe_trans hPost hleExit)
        · by_cases hpcB : pc < base + 1 + compileStmtLen body
          · exact hchkB (base + 1) (base + 1 + compileStmtLen body) cfg inv invLoop hbmB hinvLatch (absLe_refl invLoop) pc (by omega) hpcB
          · have hpcL : pc = base + 1 + compileStmtLen body := by omega
            subst hpcL
            refine checkBlock_of_parts hcfgLatch hinvLatch ?_ ?_
            · simp only [Cdna3Block.toBasicBlockFor, List.map_cons, List.map_nil, Cdna3Instr.toSbOpFor,
                         absBlockSafe, Bool.and_eq_true]
              exact ⟨absStepSafe_scalarRw1 _ invLoop hIter (by omega), absStepSafe_nop _, trivial⟩
            · simp only [Cdna3Block.toBasicBlockFor, List.map_cons, List.map_nil, Cdna3Instr.toSbOpFor,
                         absRunBlock, List.foldl_cons, List.foldl_nil, absStepNext_valu]
              exact checkEdgeSuccs_singleton hinvHdr (absLe_refl invLoop)
  | @pingPong pre inv0 inv1 post tag iter lim halfTrips prolog p0 p1 epilog
      hProlog hIter0 hLim0 hIter1 hP0 hP1 hEpi ihPr ih0 ih1 ihEp =>
      obtain ⟨ePr, slicePr, hlenPr, hheadPr, hlePr, hchkPr⟩ := ihPr
      obtain ⟨e0, slice0, hlen0, hhead0, hle0, hchk0⟩ := ih0
      obtain ⟨e1, slice1, hlen1, hhead1, hle1, hchk1⟩ := ih1
      obtain ⟨eEp, sliceEp, hlenEp, hheadEp, hleEp, hchkEp⟩ := ihEp
      let tailSlice := [inv0] ++ slice0 ++ slice1 ++ [inv0] ++ sliceEp
      refine ⟨ePr, slicePr ++ tailSlice, ?_, ?_, hlePr, ?_⟩
      · simp only [tailSlice, compileStmtLen, List.length_append, List.length_cons, List.length_nil,
                   hlenPr, hlen0, hlen1, hlenEp]
        omega
      · have hposPr : 0 < slicePr.length := by rw [hlenPr]; exact compileStmtLen_pos prolog
        rw [List.getElem?_append_left hposPr]
        exact hheadPr
      · intro base exitId cfg inv exitInv hm hexit hleExit pc hlo hhi
        let hdrId := base + compileStmtLen prolog
        let p0Id := hdrId + 1
        let p1Id := p0Id + compileStmtLen p0
        let latchId := p1Id + compileStmtLen p1
        let epiId := latchId + 1
        let blkPr := compileStmtAux base hdrId prolog
        let blk0 := compileStmtAux p0Id p1Id p0
        let blk1 := compileStmtAux p1Id latchId p1
        let blkEp := compileStmtAux epiId exitId epilog
        let hdrBlk : Cdna3Block :=
          { id := hdrId, label := s!"BB_{hdrId}_pp_hdr_{tag}",
            instrs := [.sCmpLtU32 iter lim, .sCbranchScc1 p0Id, .sBranch epiId],
            succs := [p0Id, epiId] }
        let latchBlk : Cdna3Block :=
          { id := latchId, label := s!"BB_{latchId}_pp_latch_{tag}",
            instrs := [.sAddImm1U32 iter iter, .sBranch hdrId],
            succs := [hdrId] }
        have hm' : BlocksMatch arch cfg inv base
            (blkPr ++ ([hdrBlk] ++ (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp)))))
            (slicePr ++ ([inv0] ++ (slice0 ++ (slice1 ++ ([inv0] ++ sliceEp))))) := by
          simpa [hdrId, p0Id, p1Id, latchId, epiId, blkPr, blk0, blk1, blkEp,
                 hdrBlk, latchBlk, tailSlice, compileStmtAux, List.append_assoc] using hm
        have hlenPr' : blkPr.length = compileStmtLen prolog := compileStmtAux_length prolog _ _
        have hlen0' : blk0.length = compileStmtLen p0 := compileStmtAux_length p0 _ _
        have hlen1' : blk1.length = compileStmtLen p1 := compileStmtAux_length p1 _ _
        have hbmPr : BlocksMatch arch cfg inv base blkPr slicePr :=
          hm'.append_left (by omega)
        have hmRest1 : BlocksMatch arch cfg inv hdrId ([hdrBlk] ++ (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp))))
            ([inv0] ++ (slice0 ++ (slice1 ++ ([inv0] ++ sliceEp)))) := by
          simpa [hdrId, hlenPr'] using hm'.append_right (by omega)
        obtain ⟨hcfgHdr, hinvHdr⟩ := hmRest1.head
        have hmRest2 : BlocksMatch arch cfg inv p0Id (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp)))
            (slice0 ++ (slice1 ++ ([inv0] ++ sliceEp))) := by
          simpa [p0Id, hdrId] using hmRest1.tail
        have hbm0 : BlocksMatch arch cfg inv p0Id blk0 slice0 :=
          hmRest2.append_left (by omega)
        have hmRest3 : BlocksMatch arch cfg inv p1Id (blk1 ++ ([latchBlk] ++ blkEp))
            (slice1 ++ ([inv0] ++ sliceEp)) := by
          simpa [p1Id, p0Id, hlen0'] using hmRest2.append_right (by omega)
        have hbm1 : BlocksMatch arch cfg inv p1Id blk1 slice1 :=
          hmRest3.append_left (by omega)
        have hmRest4 : BlocksMatch arch cfg inv latchId ([latchBlk] ++ blkEp) ([inv0] ++ sliceEp) := by
          simpa [latchId, p1Id, hlen1'] using hmRest3.append_right (by omega)
        obtain ⟨hcfgLatch, hinvLatch⟩ := hmRest4.head
        have hbmEp : BlocksMatch arch cfg inv epiId blkEp sliceEp := by
          simpa [epiId, latchId] using hmRest4.tail
        have hinv0Entry : inv[p0Id]? = some e0 := by
          obtain ⟨_, ⟨a, ha, haInv⟩⟩ := hbm0.2 0 (by rw [hlen0']; exact compileStmtLen_pos p0)
          rw [hhead0] at ha; injection ha with hae; subst hae; simpa using haInv
        have hinv1Entry : inv[p1Id]? = some e1 := by
          obtain ⟨_, ⟨a, ha, haInv⟩⟩ := hbm1.2 0 (by rw [hlen1']; exact compileStmtLen_pos p1)
          rw [hhead1] at ha; injection ha with hae; subst hae; simpa using haInv
        have hinvEpEntry : inv[epiId]? = some eEp := by
          obtain ⟨_, ⟨a, ha, haInv⟩⟩ := hbmEp.2 0 (by rw [compileStmtAux_length]; exact compileStmtLen_pos epilog)
          rw [hheadEp] at ha; injection ha with hae; subst hae; simpa using haInv
        by_cases hpcPr : pc < hdrId
        · exact hchkPr base hdrId cfg inv inv0 hbmPr hinvHdr (absLe_refl inv0) pc hlo (by simpa [hdrId] using hpcPr)
        · by_cases hpcHdr : pc = hdrId
          · subst hpcHdr
            refine checkBlock_of_parts hcfgHdr hinvHdr ?_ ?_
            · simp only [hdrBlk, Cdna3Block.toBasicBlockFor, List.map_cons, List.map_nil, Cdna3Instr.toSbOpFor,
                         absBlockSafe, Bool.and_eq_true]
              exact ⟨absStepSafe_scalarRead2 _ _ inv0 hIter0 hLim0, absStepSafe_nop _, absStepSafe_nop _, trivial⟩
            · simp only [hdrBlk, Cdna3Block.toBasicBlockFor, List.map_cons, List.map_nil, Cdna3Instr.toSbOpFor,
                         absRunBlock, List.foldl_cons, List.foldl_nil, absStepNext_valu]
              exact checkEdgeSuccs_pair hinv0Entry hle0 hinvEpEntry hleEp
          · by_cases hpc0 : pc < p1Id
            · exact hchk0 p0Id p1Id cfg inv e1 hbm0 hinv1Entry hle1 pc (by omega) (by simpa [p1Id, p0Id] using hpc0)
            · by_cases hpc1 : pc < latchId
              · exact hchk1 p1Id latchId cfg inv inv0 hbm1 hinvLatch (absLe_refl inv0) pc (by omega) (by simpa [latchId, p1Id] using hpc1)
              · by_cases hpcLatch : pc = latchId
                · subst hpcLatch
                  refine checkBlock_of_parts hcfgLatch hinvLatch ?_ ?_
                  · simp only [latchBlk, Cdna3Block.toBasicBlockFor, List.map_cons, List.map_nil, Cdna3Instr.toSbOpFor,
                               absBlockSafe, Bool.and_eq_true]
                    exact ⟨absStepSafe_scalarRw1 _ inv0 hIter0 (by omega), absStepSafe_nop _, trivial⟩
                  · simp only [latchBlk, Cdna3Block.toBasicBlockFor, List.map_cons, List.map_nil, Cdna3Instr.toSbOpFor,
                               absRunBlock, List.foldl_cons, List.foldl_nil, absStepNext_valu]
                    exact checkEdgeSuccs_singleton hinvHdr (absLe_refl inv0)
                · dsimp only [epiId, latchId, p1Id, p0Id, hdrId] at *
                  have hloEp : base + compileStmtLen prolog + 1 + compileStmtLen p0 + compileStmtLen p1 + 1 ≤ pc := by
                    omega
                  have hhiEp : pc < base + compileStmtLen prolog + 1 + compileStmtLen p0 + compileStmtLen p1 + 1 + compileStmtLen epilog := by
                    simp only [compileStmtLen] at hhi
                    omega
                  exact hchkEp epiId exitId cfg inv exitInv hbmEp hexit hleExit pc (by simpa [epiId, latchId, p1Id, p0Id, hdrId] using hloEp) (by simpa [epiId, latchId, p1Id, p0Id, hdrId] using hhiEp)
  | ctaGrid _ ih => simpa [compileStmtAux, compileStmtLen] using ih
  | call _ ih => simpa [compileStmtAux, compileStmtLen] using ih

/-- Shared verified compiler theorem: every synchronized `OpLean.Lang` kernel lowers to a
`CfgSafe` AMDGPU CFG (`gfx942`/`gfx1100`) with zero register hazards, zero HBM store ordering
hazards (`vsQueue`/`vscnt` on RDNA3), and zero LDS ordering hazards along all paths and loops. -/
theorem compileKernel_toSbCfg_safe (k : GKernel) {post : AbsScoreboard}
    (h : GSyncTripleArch k.arch emptyAbs k.body post) :
    CfgSafe (compileKernel k).toSbCfg := by
  obtain ⟨entryInv, invBody, hlen, hhead, hEntryLe, hCheck⟩ := compileStmtAux_sync_inv k.arch h
  let exitId := compileStmtLen k.body
  let inv : List AbsScoreboard := invBody ++ [post]
  let cfg : SbCfg := (compileKernel k).toSbCfg
  let bodyBlocks := compileStmtAux 0 exitId k.body
  have hBodyLen : bodyBlocks.length = exitId := compileStmtAux_length k.body 0 exitId
  have hInvLen : invBody.length = exitId := hlen
  have hExitInv : inv[exitId]? = some post := by
    simp [inv, hInvLen]
  have hEntry : checkEntryInvariant cfg inv = true := by
    have hpos : 0 < bodyBlocks.length := by rw [hBodyLen]; exact compileStmtLen_pos k.body
    have hb0 : ∃ b0, bodyBlocks[0]? = some b0 :=
      ⟨bodyBlocks[0]'hpos, List.getElem?_eq_getElem hpos⟩
    rcases hb0 with ⟨b0, hb0⟩
    have hcfg0 : cfg[0]? = some (b0.toBasicBlockFor k.arch) := by
      dsimp only [cfg, compileKernel, Cdna3Program.toSbCfg]
      rw [List.map_append, List.getElem?_append_left (by rw [List.length_map]; exact hpos),
          List.getElem?_map, show (compileStmtAux 0 exitId k.body)[0]? = some b0 from hb0]
      rfl
    have hposInv : 0 < invBody.length := by rw [hInvLen]; exact compileStmtLen_pos k.body
    have hinv0 : inv[0]? = some entryInv := by
      simp only [inv]
      rw [List.getElem?_append_left hposInv, hhead]
    simp [checkEntryInvariant, hcfg0, hinv0, hEntryLe]
  have hbm : BlocksMatch k.arch cfg inv 0 bodyBlocks invBody := by
    refine ⟨by omega, fun i hi => ?_⟩
    have hbi : i < bodyBlocks.length := hi
    have hii : i < invBody.length := by omega
    refine ⟨⟨bodyBlocks[i]'hbi, List.getElem?_eq_getElem hbi, ?_⟩,
            ⟨invBody[i]'hii, List.getElem?_eq_getElem hii, ?_⟩⟩
    · dsimp only [cfg, compileKernel, Cdna3Program.toSbCfg]
      rw [Nat.zero_add, List.map_append, List.getElem?_append_left (by rw [List.length_map]; exact hbi),
          List.getElem?_map, List.getElem?_eq_getElem hbi]
      rfl
    · simp only [inv, Nat.zero_add]
      rw [List.getElem?_append_left hii, List.getElem?_eq_getElem hii]
  apply checkCfgInvariant_of_blocks cfg inv hEntry
  intro pc hpc
  have hCfgLen : cfg.length = exitId + 1 := by
    simp [cfg, Cdna3Program.toSbCfg, compileKernel, compileStmtAux_length, exitId]
  by_cases hlt : pc < exitId
  · exact hCheck 0 exitId cfg inv post hbm hExitInv (absLe_refl post) pc (Nat.zero_le pc) (by simpa using hlt)
  · have hpe : pc = exitId := by omega
    subst hpe
    have hcfgExit : cfg[exitId]? = some { ops := [.valuOrMfma [] []], succs := [] } := by
      dsimp only [cfg, compileKernel, Cdna3Program.toSbCfg]
      have hmlen : ((compileStmtAux 0 exitId k.body).map (Cdna3Block.toBasicBlockFor k.arch)).length = exitId := by
        simpa using hBodyLen
      rw [List.map_append, List.getElem?_append_right (le_of_eq hmlen), hmlen, Nat.sub_self]
      rfl
    refine checkBlock_of_parts hcfgExit hExitInv ?_ ?_
    · simp [absBlockSafe, absStepSafe_nop]
    · simp [checkEdgeSuccs]

theorem compileKernel_toSbCfg_regSafe (k : GKernel) {post : AbsScoreboard}
    (h : GSyncTripleArch k.arch emptyAbs k.body post) :
    CfgRegSafe (compileKernel k).toSbCfg :=
  (compileKernel_toSbCfg_safe k h).to_regSafe

theorem compileKernel_zero_spill (k : GKernel) {minWaves : ℕ}
    (h : GRealizable k minWaves) :
    (compileKernel k).scratchBytes = 0 :=
  h.1

theorem compileKernel_lds_within_mi300x (k : GKernel) {minWaves : ℕ}
    (h : GRealizable k minWaves) :
    (compileKernel k).ldsBytes ≤ cdna3LdsBytesMax :=
  Nat.le_trans h.2.1.1 (Nat.le_of_eq k.hw_ldsBytes)

end OpLean.Lang
