/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.InflightDefs
public import OpLean.Lang.AsyncInstr

/-!
# Register Frames and Decomposition of Memory Instructions (`OpLean.Lang.InflightFrame`)

Per-instruction facts relating `execBvInstr ins` to the register lists of
`Cdna3Instr.toSbOpFor arch ins`, under `instrInflightWf`.

* Encoding: `SbRegEq p q n` decodes a scoreboard register number (`< 1000` VGPR, `< 2000` AGPR,
  else SGPR) and states agreement there; `RegsAgree regs` is agreement on a list.
* Writes: `instrWritesVgpr/Agpr/Sgpr` (syntactic write sets; `instrWritesAgpr`, `instrWritesScc`
  are new here) are encoded in `instrWriteRegs arch ins` (`instrWrites*_mem`), so
  `execBvInstr_sbRegEq_of_not_mem_writeRegs` / `execBvInstr_high_frame`: nothing outside the write
  list changes. The write list may be *larger* than what is written (`n ≤ count` in `sbWf`).
* Reads: `InstrReadAgree` (read list, `scc`, `kernarg`, memory in the read footprint) gives
  `instrFp_congr`, `execBvInstr_writtenAgree` (written registers agree), `execBvInstr_memW_agree`
  (memory in the write footprint agrees), `execBvInstr_agree_preserved`. `v_wmma` needs the extra
  `instrWmmaSrcVgpr` (it reads `A`/`B` from VGPRs whatever their kind) and, for the written
  registers, `wmmaLanesOk` (it acts only on Wave32).
* Non-memory instructions: `execBvInstr_mem_of_hwQueue_none`.
* Memory instructions: `applyWaveResult_execBvInstr_eq_perform_retire` (immediate step = issue,
  perform, retire), `retireRegs_vgprs/agprs/sgprs/scc`, `retireRegs_sbRegEq_of_not_mem_writeRegs`,
  and `retireRegs_perform_agree` (delayed perform on an agreeing view).
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

/-! ## 1. Span writes, explicitly -/

section SpanWrite

variable {W : Nat}

omit [OpLean.Lang.HwFp] in
private theorem foldl_range_succ {α : Type _} (f : α → Nat → α) (a : α) (n : Nat) :
    (List.range (n + 1)).foldl f a = f ((List.range n).foldl f a) n := by
  rw [List.range_succ, List.foldl_append]
  rfl

omit [OpLean.Lang.HwFp] in
theorem bvWriteSpanDwords_vgprs (st : BvWaveState W) (sp : GRegSpan) (n : Nat)
    (vals : Fin W → Nat → BitVec 32) (l : Fin W) (r : Nat) :
    (bvWriteSpanDwords st sp n vals).vgprs l r =
      if spanWritesReg .vgpr sp n r then vals l (r - sp.base) else st.vgprs l r := by
  obtain ⟨kind, base, cnt⟩ := sp
  induction n with
  | zero => simp [bvWriteSpanDwords, spanWritesReg]; intro _ _; omega
  | succ n ih =>
      unfold bvWriteSpanDwords at ih ⊢
      rw [foldl_range_succ]
      cases kind
      · simp only [bvSetLaneReg]
        rw [ih]
        by_cases h : r = base + n
        · subst h; simp [spanWritesReg]
        · have : (r == base + n) = false := by simpa using h
          have hiff : (base ≤ r ∧ r < base + (n + 1)) ↔ (base ≤ r ∧ r < base + n) := by omega
          simp only [this, Bool.false_eq_true, ↓reduceIte, spanWritesReg, beq_self_eq_true,
            Bool.true_and, Bool.and_eq_true, decide_eq_true_eq, hiff]
      · show ((List.range n).foldl _ st).vgprs l r = _
        rw [ih]; simp [spanWritesReg]
      · show ((List.range n).foldl _ st).vgprs l r = _
        rw [ih]; simp [spanWritesReg]

omit [OpLean.Lang.HwFp] in
theorem bvWriteSpanDwords_agprs (st : BvWaveState W) (sp : GRegSpan) (n : Nat)
    (vals : Fin W → Nat → BitVec 32) (l : Fin W) (r : Nat) :
    (bvWriteSpanDwords st sp n vals).agprs l r =
      if spanWritesReg .agpr sp n r then vals l (r - sp.base) else st.agprs l r := by
  obtain ⟨kind, base, cnt⟩ := sp
  induction n with
  | zero => simp [bvWriteSpanDwords, spanWritesReg]; intro _ _; omega
  | succ n ih =>
      unfold bvWriteSpanDwords at ih ⊢
      rw [foldl_range_succ]
      cases kind
      · show ((List.range n).foldl _ st).agprs l r = _
        rw [ih]; simp [spanWritesReg]
      · simp only [bvSetLaneReg]
        rw [ih]
        by_cases h : r = base + n
        · subst h; simp [spanWritesReg]
        · have : (r == base + n) = false := by simpa using h
          have hiff : (base ≤ r ∧ r < base + (n + 1)) ↔ (base ≤ r ∧ r < base + n) := by omega
          simp only [this, Bool.false_eq_true, ↓reduceIte, spanWritesReg, beq_self_eq_true,
            Bool.true_and, Bool.and_eq_true, decide_eq_true_eq, hiff]
      · show ((List.range n).foldl _ st).agprs l r = _
        rw [ih]; simp [spanWritesReg]

omit [OpLean.Lang.HwFp] in
theorem bvWriteSpanDwords_sgprs (st : BvWaveState W) (sp : GRegSpan) (n : Nat)
    (vals : Fin W → Nat → BitVec 32) (s : Nat) :
    (bvWriteSpanDwords st sp n vals).sgprs s =
      if spanWritesReg .sgpr sp n s then
        (if hW : 0 < W then vals ⟨0, hW⟩ (s - sp.base) else 0#32)
      else st.sgprs s := by
  obtain ⟨kind, base, cnt⟩ := sp
  induction n with
  | zero => simp [bvWriteSpanDwords, spanWritesReg]; intro _ _; omega
  | succ n ih =>
      unfold bvWriteSpanDwords at ih ⊢
      rw [foldl_range_succ]
      cases kind
      · show ((List.range n).foldl _ st).sgprs s = _
        rw [ih]; simp [spanWritesReg]
      · show ((List.range n).foldl _ st).sgprs s = _
        rw [ih]; simp [spanWritesReg]
      · simp only [bvSetIdx]
        rw [ih]
        by_cases h : s = base + n
        · subst h; simp [spanWritesReg]
        · have : (s == base + n) = false := by simpa using h
          have hiff : (base ≤ s ∧ s < base + (n + 1)) ↔ (base ≤ s ∧ s < base + n) := by omega
          simp only [this, Bool.false_eq_true, ↓reduceIte, spanWritesReg, beq_self_eq_true,
            Bool.true_and, Bool.and_eq_true, decide_eq_true_eq, hiff]

omit [OpLean.Lang.HwFp] in
/-- A span write preserves every observation that ignores the register files. -/
theorem bvWriteSpanDwords_field {γ : Type _} (g : BvWaveState W → γ)
    (hv : ∀ (c : BvWaveState W) f, g { c with vgprs := f } = g c)
    (ha : ∀ (c : BvWaveState W) f, g { c with agprs := f } = g c)
    (hs : ∀ (c : BvWaveState W) f, g { c with sgprs := f } = g c)
    (st : BvWaveState W) (sp : GRegSpan) (n : Nat) (vals : Fin W → Nat → BitVec 32) :
    g (bvWriteSpanDwords st sp n vals) = g st := by
  obtain ⟨kind, base, cnt⟩ := sp
  induction n with
  | zero => rfl
  | succ n ih =>
      unfold bvWriteSpanDwords at ih ⊢
      rw [foldl_range_succ]
      cases kind
      · exact (hv _ _).trans ih
      · exact (ha _ _).trans ih
      · exact (hs _ _).trans ih

omit [OpLean.Lang.HwFp] in
@[simp] theorem bvWriteSpanDwords_hbm' (st : BvWaveState W) (sp : GRegSpan) (n : Nat)
    (vals : Fin W → Nat → BitVec 32) : (bvWriteSpanDwords st sp n vals).hbm = st.hbm :=
  bvWriteSpanDwords_field (fun c => c.hbm) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
    _ _ _ _

omit [OpLean.Lang.HwFp] in
@[simp] theorem bvWriteSpanDwords_lds' (st : BvWaveState W) (sp : GRegSpan) (n : Nat)
    (vals : Fin W → Nat → BitVec 32) : (bvWriteSpanDwords st sp n vals).lds = st.lds :=
  bvWriteSpanDwords_field (fun c => c.lds) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
    _ _ _ _

omit [OpLean.Lang.HwFp] in
@[simp] theorem bvWriteSpanDwords_scc (st : BvWaveState W) (sp : GRegSpan) (n : Nat)
    (vals : Fin W → Nat → BitVec 32) : (bvWriteSpanDwords st sp n vals).scc = st.scc :=
  bvWriteSpanDwords_field (fun c => c.scc) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
    _ _ _ _

omit [OpLean.Lang.HwFp] in
theorem bvLoadKernargs_sgprs (st : BvWaveState W) (sdst count sbase offset s : Nat) :
    (bvLoadKernargs st sdst count sbase offset).sgprs s =
      if sdst ≤ s ∧ s < sdst + count then
        st.kernarg ((bvAddr64 (st.sgprs sbase) (st.sgprs (sbase + 1))).toNat + offset +
          4 * (s - sdst))
      else st.sgprs s := by
  induction count with
  | zero => simp [bvLoadKernargs]; intro _ _; omega
  | succ n ih =>
      unfold bvLoadKernargs at ih ⊢
      rw [foldl_range_succ]
      simp only [bvSetIdx]
      rw [ih]
      by_cases h : s = sdst + n
      · subst h; simp
      · have : (s == sdst + n) = false := by simpa using h
        have hiff : (sdst ≤ s ∧ s < sdst + (n + 1)) ↔ (sdst ≤ s ∧ s < sdst + n) := by omega
        simp only [this, Bool.false_eq_true, ↓reduceIte, hiff]

omit [OpLean.Lang.HwFp] in
theorem bvLoadKernargs_field {γ : Type _} (g : BvWaveState W → γ)
    (hs : ∀ (c : BvWaveState W) f, g { c with sgprs := f } = g c)
    (st : BvWaveState W) (sdst count sbase offset : Nat) :
    g (bvLoadKernargs st sdst count sbase offset) = g st := by
  induction count with
  | zero => rfl
  | succ n ih =>
      unfold bvLoadKernargs at ih ⊢
      rw [foldl_range_succ]
      exact (hs _ _).trans ih

omit [OpLean.Lang.HwFp] in
private theorem foldl_congr_mem {α β : Type _} (f g : α → β → α) (l : List β)
    (h : ∀ a, ∀ b ∈ l, f a b = g a b) (a : α) : l.foldl f a = l.foldl g a := by
  induction l generalizing a with
  | nil => rfl
  | cons b rest ih =>
      simp only [List.foldl_cons]
      rw [h a b List.mem_cons_self]
      exact ih (fun a' b' hb' => h a' b' (List.mem_cons_of_mem b hb')) _

omit [OpLean.Lang.HwFp] in
theorem bvWriteLanesWidth_congr (w : GWidth) (mem : BitVec 64 → BitVec 32)
    (base : Fin W → BitVec 64) (v₁ v₂ : Fin W → Nat → BitVec 32)
    (h : ∀ l d, d < w.dwords → v₁ l d = v₂ l d) :
    bvWriteLanesWidth w mem base v₁ = bvWriteLanesWidth w mem base v₂ := by
  unfold bvWriteLanesWidth
  refine foldl_congr_mem _ _ _ (fun m d hd => ?_) mem
  have hd' := List.mem_range.1 hd
  have : (fun l => v₁ l d) = (fun l => v₂ l d) := funext fun l => h l d hd'
  simp only [this]

omit [OpLean.Lang.HwFp] in
theorem bvWriteLanesNatWidth_congr (w : GWidth) (mem : Nat → BitVec 32)
    (base : Fin W → Nat) (v₁ v₂ : Fin W → Nat → BitVec 32)
    (h : ∀ l d, d < w.dwords → v₁ l d = v₂ l d) :
    bvWriteLanesNatWidth w mem base v₁ = bvWriteLanesNatWidth w mem base v₂ := by
  unfold bvWriteLanesNatWidth
  refine foldl_congr_mem _ _ _ (fun m d hd => ?_) mem
  have hd' := List.mem_range.1 hd
  have : (fun l => v₁ l d) = (fun l => v₂ l d) := funext fun l => h l d hd'
  simp only [this]

end SpanWrite

/-! ## 2. Register lists, their encoding, and syntactic write sets -/

/-- Registers a scoreboard operation reads (`readRegs`). -/
def sbReadRegs : SbOp → List Nat
  | .issueVm r _ _ => r
  | .issueVmLds r => r
  | .issueVs r => r
  | .issueLgkm r _ _ _ => r
  | .valuOrMfma r _ => r
  | _ => []

/-- Registers a scoreboard operation writes (`writeRegs`). -/
def sbWriteRegs : SbOp → List Nat
  | .issueVm _ w _ => w
  | .issueLgkm _ w _ _ => w
  | .valuOrMfma _ w => w
  | _ => []

/-- Read list of `toSbOpFor arch ins`. -/
abbrev instrReadRegs (arch : String) (ins : Cdna3Instr) : List Nat :=
  sbReadRegs (ins.toSbOpFor arch)

/-- Write list of `toSbOpFor arch ins`. -/
abbrev instrWriteRegs (arch : String) (ins : Cdna3Instr) : List Nat :=
  sbWriteRegs (ins.toSbOpFor arch)

section Encoding

variable {W : Nat}

/-- Two register files agree at the scoreboard register `n` (decoded as `toSbRegs` encodes:
`n < 1000` VGPR `n` in every lane, `1000 ≤ n < 2000` AGPR `n - 1000`, `2000 ≤ n` SGPR
`n - sbSgprOffset`). -/
def SbRegEq (p q : BvWavePriv W) (n : Nat) : Prop :=
  if n < sbAgprOffset then ∀ l, p.vgprs l n = q.vgprs l n
  else if n < sbSgprOffset then ∀ l, p.agprs l (n - sbAgprOffset) = q.agprs l (n - sbAgprOffset)
  else p.sgprs (n - sbSgprOffset) = q.sgprs (n - sbSgprOffset)

/-- Agreement on every register of a scoreboard register list. -/
def RegsAgree (regs : List Nat) (p q : BvWavePriv W) : Prop :=
  ∀ n ∈ regs, SbRegEq p q n

omit [OpLean.Lang.HwFp] in
theorem SbRegEq.vgpr {p q : BvWavePriv W} {r : Nat} (hr : r < sbAgprOffset) (h : SbRegEq p q r)
    (l : Fin W) : p.vgprs l r = q.vgprs l r := by
  simp only [SbRegEq, hr, ↓reduceIte] at h
  exact h l

omit [OpLean.Lang.HwFp] in
theorem SbRegEq.agpr {p q : BvWavePriv W} {r : Nat} (hr : r < sbAgprOffset) (h : SbRegEq p q (sbAgprOffset + r))
    (l : Fin W) : p.agprs l r = q.agprs l r := by
  have h1 : ¬ sbAgprOffset + r < sbAgprOffset := by omega
  have h2 : sbAgprOffset + r < sbSgprOffset := by omega
  simp only [SbRegEq, h1, h2, ↓reduceIte, Nat.add_sub_cancel_left] at h
  exact h l

omit [OpLean.Lang.HwFp] in
theorem SbRegEq.sgpr {p q : BvWavePriv W} {s : Nat} (h : SbRegEq p q (sbSgprOffset + s)) :
    p.sgprs s = q.sgprs s := by
  have h1 : ¬ sbSgprOffset + s < sbAgprOffset := by omega
  have h2 : ¬ sbSgprOffset + s < sbSgprOffset := by omega
  simp only [SbRegEq, h1, h2, ↓reduceIte, Nat.add_sub_cancel_left] at h
  exact h

omit [OpLean.Lang.HwFp] in
theorem SbRegEq.refl (p : BvWavePriv W) (n : Nat) : SbRegEq p p n := by
  unfold SbRegEq; split
  · exact fun _ => rfl
  · split
    · exact fun _ => rfl
    · rfl

omit [OpLean.Lang.HwFp] in
theorem SbRegEq.symm {p q : BvWavePriv W} {n : Nat} (h : SbRegEq p q n) : SbRegEq q p n := by
  unfold SbRegEq at *
  by_cases h1 : n < sbAgprOffset
  · simp only [h1, ↓reduceIte] at *; exact fun l => (h l).symm
  · by_cases h2 : n < sbSgprOffset
    · simp only [h1, h2, ↓reduceIte] at *; exact fun l => (h l).symm
    · simp only [h1, h2, ↓reduceIte] at *; exact h.symm

omit [OpLean.Lang.HwFp] in
theorem SbRegEq.trans {p q r : BvWavePriv W} {n : Nat} (h₁ : SbRegEq p q n)
    (h₂ : SbRegEq q r n) : SbRegEq p r n := by
  unfold SbRegEq at *
  by_cases h1 : n < sbAgprOffset
  · simp only [h1, ↓reduceIte] at *; exact fun l => (h₁ l).trans (h₂ l)
  · by_cases h2 : n < sbSgprOffset
    · simp only [h1, h2, ↓reduceIte] at *; exact fun l => (h₁ l).trans (h₂ l)
    · simp only [h1, h2, ↓reduceIte] at *; exact h₁.trans h₂

omit [OpLean.Lang.HwFp] in
theorem RegsAgree.mono {regs regs' : List Nat} {p q : BvWavePriv W} (h : RegsAgree regs p q)
    (hsub : ∀ n ∈ regs', n ∈ regs) : RegsAgree regs' p q :=
  fun n hn => h n (hsub n hn)

/-! ### Reading through an agreement (states as `BvWaveState`) -/

omit [OpLean.Lang.HwFp] in
theorem RegsAgree.vgprOf {regs : List Nat} {v₁ v₂ : BvWaveState W}
    (h : RegsAgree regs (privOfWaveState v₁) (privOfWaveState v₂)) {r : Nat} (hr : r < sbAgprOffset)
    (hm : r ∈ regs) (l : Fin W) : v₁.vgprs l r = v₂.vgprs l r :=
  (h r hm).vgpr hr l

omit [OpLean.Lang.HwFp] in
theorem RegsAgree.agprOf {regs : List Nat} {v₁ v₂ : BvWaveState W}
    (h : RegsAgree regs (privOfWaveState v₁) (privOfWaveState v₂)) {r : Nat} (hr : r < sbAgprOffset)
    (hm : sbAgprOffset + r ∈ regs) (l : Fin W) : v₁.agprs l r = v₂.agprs l r :=
  (h _ hm).agpr hr l

omit [OpLean.Lang.HwFp] in
theorem RegsAgree.sgprOf {regs : List Nat} {v₁ v₂ : BvWaveState W}
    (h : RegsAgree regs (privOfWaveState v₁) (privOfWaveState v₂)) {s : Nat}
    (hm : sbSgprOffset + s ∈ regs) : v₁.sgprs s = v₂.sgprs s :=
  (h _ hm).sgpr

omit [OpLean.Lang.HwFp] in
theorem GRegSpan.mem_toSbRegs_vgpr {sp : GRegSpan} (hk : sp.kind = .vgpr) {i : Nat}
    (hi : i < sp.count) : sp.base + i ∈ sp.toSbRegs := by
  obtain ⟨kind, base, cnt⟩ := sp
  subst hk
  exact List.mem_map.2 ⟨i, List.mem_range.2 hi, by simp⟩

omit [OpLean.Lang.HwFp] in
theorem GRegSpan.mem_toSbRegs_agpr {sp : GRegSpan} (hk : sp.kind = .agpr) {i : Nat}
    (hi : i < sp.count) : sbAgprOffset + (sp.base + i) ∈ sp.toSbRegs := by
  obtain ⟨kind, base, cnt⟩ := sp
  subst hk
  exact List.mem_map.2 ⟨i, List.mem_range.2 hi, by simp; omega⟩

omit [OpLean.Lang.HwFp] in
theorem GRegSpan.mem_toSbRegs_sgpr {sp : GRegSpan} (hk : sp.kind = .sgpr) {i : Nat}
    (hi : i < sp.count) : sbSgprOffset + (sp.base + i) ∈ sp.toSbRegs := by
  obtain ⟨kind, base, cnt⟩ := sp
  subst hk
  exact List.mem_map.2 ⟨i, List.mem_range.2 hi, by simp; omega⟩

omit [OpLean.Lang.HwFp] in
/-- Dword `d < k` of a well-formed span agrees if the span's registers agree. -/
theorem RegsAgree.spanOf {regs : List Nat} {v₁ v₂ : BvWaveState W}
    (h : RegsAgree regs (privOfWaveState v₁) (privOfWaveState v₂)) {sp : GRegSpan} {k : Nat}
    (hsub : ∀ x ∈ sp.toSbRegs, x ∈ regs) (hwf : sp.sbWf k = true) {d : Nat} (hd : d < k)
    (l : Fin W) : bvReadSpanDword v₁ sp l d = bvReadSpanDword v₂ sp l d := by
  obtain ⟨kind, base, cnt⟩ := sp
  cases kind <;> simp only [GRegSpan.sbWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
  · exact h.vgprOf (by dsimp only; omega)
      (hsub _ (GRegSpan.mem_toSbRegs_vgpr rfl (by simp; omega))) l
  · exact h.agprOf (by dsimp only; omega)
      (hsub _ (GRegSpan.mem_toSbRegs_agpr rfl (by simp; omega))) l
  · exact h.sgprOf (hsub _ (GRegSpan.mem_toSbRegs_sgpr rfl (by simp; omega)))

omit [OpLean.Lang.HwFp] in
/-- A written dword of a well-formed span is encoded in the span's register list. -/
theorem spanWritesReg_vgpr_mem {sp : GRegSpan} {n r : Nat} (hwf : sp.sbWf n = true)
    (h : spanWritesReg .vgpr sp n r = true) : r < sbAgprOffset ∧ r ∈ sp.toSbRegs := by
  rw [spanWritesReg_eq_true_iff] at h
  obtain ⟨hk, h1, h2⟩ := h
  obtain ⟨kind, base, cnt⟩ := sp
  simp only at hk; subst hk
  simp only [GRegSpan.sbWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
  simp only at h1 h2
  refine ⟨by omega, ?_⟩
  have := GRegSpan.mem_toSbRegs_vgpr (sp := ⟨.vgpr, base, cnt⟩) rfl (i := r - base) (by simp; omega)
  simpa [show base + (r - base) = r by omega] using this

omit [OpLean.Lang.HwFp] in
theorem spanWritesReg_agpr_mem {sp : GRegSpan} {n r : Nat} (hwf : sp.sbWf n = true)
    (h : spanWritesReg .agpr sp n r = true) : r < sbAgprOffset ∧ sbAgprOffset + r ∈ sp.toSbRegs := by
  rw [spanWritesReg_eq_true_iff] at h
  obtain ⟨hk, h1, h2⟩ := h
  obtain ⟨kind, base, cnt⟩ := sp
  simp only at hk; subst hk
  simp only [GRegSpan.sbWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
  simp only at h1 h2
  refine ⟨by omega, ?_⟩
  have := GRegSpan.mem_toSbRegs_agpr (sp := ⟨.agpr, base, cnt⟩) rfl (i := r - base) (by simp; omega)
  simpa [show base + (r - base) = r by omega] using this

omit [OpLean.Lang.HwFp] in
theorem spanWritesReg_sgpr_mem {sp : GRegSpan} {n s : Nat} (hwf : sp.sbWf n = true)
    (h : spanWritesReg .sgpr sp n s = true) : sbSgprOffset + s ∈ sp.toSbRegs := by
  rw [spanWritesReg_eq_true_iff] at h
  obtain ⟨hk, h1, h2⟩ := h
  obtain ⟨kind, base, cnt⟩ := sp
  simp only at hk; subst hk
  simp only [GRegSpan.sbWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
  simp only at h1 h2
  have := GRegSpan.mem_toSbRegs_sgpr (sp := ⟨.sgpr, base, cnt⟩) rfl (i := s - base) (by simp; omega)
  simpa [show base + (s - base) = s by omega] using this

end Encoding

/-! ## 3. Syntactic write sets, register frames, and the write list -/

/-- `true` if the instruction may write accumulation register `r`. -/
def instrWritesAgpr (ins : Cdna3Instr) (r : Nat) : Bool :=
  match ins with
  | .bufferLoad width vdata _ _ _ => spanWritesReg .agpr vdata width.dwords r
  | .globalLoad width vdst _ _ _ => spanWritesReg .agpr vdst width.dwords r
  | .dsRead width vdst _ _ => spanWritesReg .agpr vdst width.dwords r
  | .dsSwizzle vdst _ _ => spanWritesReg .agpr vdst 1 r
  | .vMfma _ vdst _ _ _ => spanWritesReg .agpr vdst 1 r
  | .vWmma _ vdst _ _ _ => spanWritesReg .agpr vdst 8 r
  | .vAlu _ dst _ => spanWritesReg .agpr dst 1 r
  | .vAluOp _ dst _ => spanWritesReg .agpr dst 1 r
  | _ => false

/-- `true` if the instruction writes `scc` (`s_cmp…`, and the carry/borrow/nonzero flag of
`s_add_u32`, `s_sub_u32`, `s_lshl_b32`). -/
def instrWritesScc : Cdna3Instr → Bool
  | .sCmpLtU32 .. | .sCmpLgZeroU32 .. | .sAddU32 .. | .sAddImm1U32 .. | .sAddImmU32 ..
  | .sSubU32 .. | .sLshlB32 .. => true
  | _ => false

section Frames

variable {W : Nat}

/-- An instruction leaves every accumulation register outside its syntactic write set unchanged. -/
theorem execBvInstr_agprs_frame (ins : Cdna3Instr) (v : BvWaveState W) (l : Fin W) (r : Nat)
    (h : instrWritesAgpr ins r = false) : (execBvInstr ins v).agprs l r = v.agprs l r := by
  cases ins <;> simp only [instrWritesAgpr] at h <;> simp only [execBvInstr] <;>
    first
    | rfl
    | (rw [bvWriteSpanDwords_agprs]; simp [h])
    | exact bvLoadKernargs_field (fun c => c.agprs l r) (fun _ _ => rfl) _ _ _ _ _
    | (unfold execWmma16x16x16Bf16; split <;> simp [bvWriteSpanDwords_agprs, h])

/-- Only the instructions of `instrWritesScc` write `scc`. -/
theorem execBvInstr_scc_frame (ins : Cdna3Instr) (v : BvWaveState W)
    (h : instrWritesScc ins = false) : (execBvInstr ins v).scc = v.scc := by
  cases ins <;> simp only [instrWritesScc] at h <;> simp only [execBvInstr] <;>
    first
    | exact absurd h (by decide)
    | rfl
    | (simp; done)
    | exact bvLoadKernargs_field (fun c => c.scc) (fun _ _ => rfl) _ _ _ _ _
    | (unfold execWmma16x16x16Bf16; split <;> simp)

omit [OpLean.Lang.HwFp] in
/-- Under `instrInflightWf`, every vector register `execBvInstr` may write is encoded (below
`1000`) in the write list of `toSbOpFor`. -/
theorem instrWritesVgpr_mem {arch : String} {ins : Cdna3Instr} {r : Nat}
    (hwf : instrInflightWf arch ins = true) (h : instrWritesVgpr ins r = true) :
    r < sbAgprOffset ∧ r ∈ instrWriteRegs arch ins := by
  cases ins <;> simp only [instrWritesVgpr] at h <;> (try exact absurd h Bool.false_ne_true) <;>
    (refine spanWritesReg_vgpr_mem ?_ h; simp_all [instrInflightWf, GRegSpan.vecWf])

omit [OpLean.Lang.HwFp] in
theorem instrWritesAgpr_mem {arch : String} {ins : Cdna3Instr} {r : Nat}
    (hwf : instrInflightWf arch ins = true) (h : instrWritesAgpr ins r = true) :
    r < sbAgprOffset ∧ sbAgprOffset + r ∈ instrWriteRegs arch ins := by
  cases ins <;> simp only [instrWritesAgpr] at h <;> (try exact absurd h Bool.false_ne_true) <;>
    (refine spanWritesReg_agpr_mem ?_ h; simp_all [instrInflightWf, GRegSpan.vecWf])

omit [OpLean.Lang.HwFp] in
theorem instrWritesSgpr_mem {arch : String} {ins : Cdna3Instr} {s : Nat}
    (hwf : instrInflightWf arch ins = true) (h : instrWritesSgpr ins s = true) :
    sbSgprOffset + s ∈ instrWriteRegs arch ins := by
  cases ins <;> simp only [instrWritesSgpr] at h <;> (try exact absurd h Bool.false_ne_true)
  case sLoad count sdst sbase offset =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    exact List.mem_map.2 ⟨s - sdst, List.mem_range.2 (by omega), by omega⟩
  all_goals first
    | (simp only [beq_iff_eq] at h; subst h; exact List.mem_singleton.2 rfl)
    | (refine spanWritesReg_sgpr_mem ?_ h; simp_all [instrInflightWf, GRegSpan.vecWf])

omit [OpLean.Lang.HwFp] in
/-- Generic write-list frame: a register transformer that keeps every register outside the
syntactic write sets keeps every scoreboard register outside the write list. -/
theorem sbRegEq_of_frame {arch : String} {ins : Cdna3Instr} (hwf : instrInflightWf arch ins = true)
    {p p' : BvWavePriv W}
    (hv : ∀ l r, instrWritesVgpr ins r = false → p'.vgprs l r = p.vgprs l r)
    (ha : ∀ l r, instrWritesAgpr ins r = false → p'.agprs l r = p.agprs l r)
    (hs : ∀ s, instrWritesSgpr ins s = false → p'.sgprs s = p.sgprs s)
    {n : Nat} (hn : n ∉ instrWriteRegs arch ins) : SbRegEq p' p n := by
  unfold SbRegEq
  by_cases h1 : n < sbAgprOffset
  · simp only [h1, ↓reduceIte]
    intro l
    apply hv
    cases hw : instrWritesVgpr ins n
    · rfl
    · exact absurd (instrWritesVgpr_mem hwf hw).2 hn
  · by_cases h2 : n < sbSgprOffset
    · simp only [h1, h2, ↓reduceIte]
      intro l
      apply ha
      cases hw : instrWritesAgpr ins (n - sbAgprOffset)
      · rfl
      · have := (instrWritesAgpr_mem hwf hw).2
        rw [show sbAgprOffset + (n - sbAgprOffset) = n by omega] at this
        exact absurd this hn
    · simp only [h1, h2, ↓reduceIte]
      apply hs
      cases hw : instrWritesSgpr ins (n - sbSgprOffset)
      · rfl
      · have := instrWritesSgpr_mem hwf hw
        rw [show sbSgprOffset + (n - sbSgprOffset) = n by omega] at this
        exact absurd this hn

/-- **Write frame.** `execBvInstr` changes no scoreboard register outside the write list. -/
theorem execBvInstr_sbRegEq_of_not_mem_writeRegs {arch : String} {ins : Cdna3Instr}
    (hwf : instrInflightWf arch ins = true) (v : BvWaveState W) {n : Nat}
    (hn : n ∉ instrWriteRegs arch ins) :
    SbRegEq (privOfWaveState (execBvInstr ins v)) (privOfWaveState v) n :=
  sbRegEq_of_frame hwf (fun l r h => execBvInstr_vgprs_frame ins v l r h)
    (fun l r h => execBvInstr_agprs_frame ins v l r h)
    (fun s h => execBvInstr_sgprs_frame ins v s h)
    hn

/-- **Write frame, high registers.** Vector/accumulation registers `≥ 1000` (outside the
scoreboard encoding) are never written by a well-formed instruction. -/
theorem execBvInstr_high_frame {arch : String} {ins : Cdna3Instr}
    (hwf : instrInflightWf arch ins = true) (v : BvWaveState W) (l : Fin W) {r : Nat}
    (hr : sbAgprOffset ≤ r) :
    (execBvInstr ins v).vgprs l r = v.vgprs l r ∧ (execBvInstr ins v).agprs l r = v.agprs l r := by
  constructor
  · apply execBvInstr_vgprs_frame
    cases hw : instrWritesVgpr ins r
    · rfl
    · exact absurd (instrWritesVgpr_mem hwf hw).1 (by omega)
  · apply execBvInstr_agprs_frame
    cases hw : instrWritesAgpr ins r
    · rfl
    · exact absurd (instrWritesAgpr_mem hwf hw).1 (by omega)

end Frames

/-! ## 4. Reads: agreement on the read list determines the result -/

/-- `v_wmma` reads its `A`/`B` operands from VGPRs regardless of the span kind, so they must be
VGPR spans for the read list of `toSbOpFor` to cover them (part of `instrInflightWf`, see
`instrWmmaSrcVgpr_of_wf`). -/
def instrWmmaSrcVgpr : Cdna3Instr → Bool
  | .vWmma _ _ a b _ => a.kind == .vgpr && b.kind == .vgpr
  | _ => true

omit [OpLean.Lang.HwFp] in
/-- `instrInflightWf` includes the `v_wmma` source-kind condition. -/
theorem instrWmmaSrcVgpr_of_wf {arch : String} {ins : Cdna3Instr}
    (hwf : instrInflightWf arch ins = true) : instrWmmaSrcVgpr ins = true := by
  cases ins <;> try rfl
  case vWmma m vdst a b c =>
    simp only [instrInflightWf, Bool.and_eq_true] at hwf
    simp only [instrWmmaSrcVgpr, Bool.and_eq_true]
    exact ⟨hwf.1.2, hwf.2⟩

/-- `v_wmma` acts (writes its destination) only on Wave32; on other widths it is the identity. -/
def wmmaLanesOk (W : Nat) : Cdna3Instr → Bool
  | .vWmma .. => W == 32
  | _ => true

section Reads

variable {W : Nat}

/-- Two results agree on every register (and `scc`) the instruction may write. -/
structure WrittenAgree (ins : Cdna3Instr) (u₁ u₂ : BvWaveState W) : Prop where
  vgprs : ∀ l r, instrWritesVgpr ins r = true → u₁.vgprs l r = u₂.vgprs l r
  agprs : ∀ l r, instrWritesAgpr ins r = true → u₁.agprs l r = u₂.agprs l r
  sgprs : ∀ s, instrWritesSgpr ins s = true → u₁.sgprs s = u₂.sgprs s
  scc : u₁.scc = u₂.scc

/-- What `execBvInstr ins` reads: the registers of the read list of `toSbOpFor`, `scc`, the kernel
arguments, and memory inside the read footprint. -/
structure InstrReadAgree (arch : String) (ins : Cdna3Instr) (v₁ v₂ : BvWaveState W) : Prop where
  regs : RegsAgree (instrReadRegs arch ins) (privOfWaveState v₁) (privOfWaveState v₂)
  scc : v₁.scc = v₂.scc
  kernarg : v₁.kernarg = v₂.kernarg
  ldsR : ∀ a, (instrFp ins (privOfWaveState v₁)).ldsR a → v₁.lds a = v₂.lds a
  hbmR : ∀ a, (instrFp ins (privOfWaveState v₁)).hbmR a → v₁.hbm a = v₂.hbm a

local macro "rd_mem" : tactic =>
  `(tactic| (simp only [instrReadRegs, Cdna3Instr.toSbOpFor]; (try split) <;>
      simp [sbReadRegs] <;> omega))

omit [OpLean.Lang.HwFp] in
theorem SbRegEq.sgpr_of_eq {p q : BvWavePriv W} {n s : Nat} (h : SbRegEq p q n)
    (hn : n = sbSgprOffset + s) : p.sgprs s = q.sgprs s := by
  subst hn; exact h.sgpr

omit [OpLean.Lang.HwFp] in
/-- The footprint depends only on the registers of the read list. -/
theorem instrFp_congr {arch : String} {ins : Cdna3Instr} (hwf : instrInflightWf arch ins = true)
    {p₁ p₂ : BvWavePriv W} (hR : RegsAgree (instrReadRegs arch ins) p₁ p₂) :
    instrFp ins p₁ = instrFp ins p₂ := by
  cases ins
  case bufferLoad w vdata vaddr srsrc soffset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := (hR vaddr (by rd_mem)).vgpr hwf.2
    have hs := (hR (sbSgprOffset + soffset) (by rd_mem)).sgpr
    simp only [instrFp, hv, hs]
  case bufferLoadLds w vaddr srsrc soffset ldsOff =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := (hR vaddr (by rd_mem)).vgpr hwf.2
    have hs := (hR (sbSgprOffset + soffset) (by rd_mem)).sgpr
    simp only [instrFp, hv, hs]
  case bufferStore w vdata vaddr srsrc soffset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := (hR vaddr (by rd_mem)).vgpr hwf.2
    have hs := (hR (sbSgprOffset + soffset) (by rd_mem)).sgpr
    simp only [instrFp, hv, hs]
  case globalLoad w vdst vaddr saddr offset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := (hR vaddr (by rd_mem)).vgpr hwf.2
    have hs := (hR (sbSgprOffset + saddr) (by rd_mem)).sgpr
    have hs1 := (hR (sbSgprOffset + saddr + 1) (by rd_mem)).sgpr_of_eq (s := saddr + 1) (by omega)
    simp only [instrFp, hv, hs, hs1]
  case globalStore w vsrc vaddr saddr offset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := (hR vaddr (by rd_mem)).vgpr hwf.2
    have hs := (hR (sbSgprOffset + saddr) (by rd_mem)).sgpr
    have hs1 := (hR (sbSgprOffset + saddr + 1) (by rd_mem)).sgpr_of_eq (s := saddr + 1) (by omega)
    simp only [instrFp, hv, hs, hs1]
  case dsRead w vdst addr offset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := (hR addr (by rd_mem)).vgpr hwf.2
    simp only [instrFp, hv]
  case dsWrite w addr src offset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := (hR addr (by rd_mem)).vgpr hwf.2
    simp only [instrFp, hv]
  all_goals rfl

omit [OpLean.Lang.HwFp] in
private theorem writtenAgree_span {ins : Cdna3Instr} {st₁ st₂ : BvWaveState W} {sp : GRegSpan}
    {n : Nat} {vals₁ vals₂ : Fin W → Nat → BitVec 32}
    (hvg : ∀ r, instrWritesVgpr ins r = spanWritesReg .vgpr sp n r)
    (hag : ∀ r, instrWritesAgpr ins r = spanWritesReg .agpr sp n r)
    (hsg : ∀ s, instrWritesSgpr ins s = spanWritesReg .sgpr sp n s)
    (hsc : st₁.scc = st₂.scc) (hv : ∀ l d, d < n → vals₁ l d = vals₂ l d) :
    WrittenAgree ins (bvWriteSpanDwords st₁ sp n vals₁) (bvWriteSpanDwords st₂ sp n vals₂) where
  vgprs l r h := by
    rw [hvg] at h
    rw [bvWriteSpanDwords_vgprs, bvWriteSpanDwords_vgprs]
    simp only [h, ↓reduceIte]
    rw [spanWritesReg_eq_true_iff] at h
    exact hv l _ (by omega)
  agprs l r h := by
    rw [hag] at h
    rw [bvWriteSpanDwords_agprs, bvWriteSpanDwords_agprs]
    simp only [h, ↓reduceIte]
    rw [spanWritesReg_eq_true_iff] at h
    exact hv l _ (by omega)
  sgprs s h := by
    rw [hsg] at h
    rw [bvWriteSpanDwords_sgprs, bvWriteSpanDwords_sgprs]
    simp only [h, ↓reduceIte]
    rw [spanWritesReg_eq_true_iff] at h
    split
    · exact hv _ _ (by omega)
    · rfl
  scc := by simp [hsc]

omit [OpLean.Lang.HwFp] in
private theorem writtenAgree_sset {ins : Cdna3Instr} {st₁ st₂ : BvWaveState W} {dst : Nat}
    {a₁ a₂ : BitVec 32}
    (hvg : ∀ r, instrWritesVgpr ins r = false) (hag : ∀ r, instrWritesAgpr ins r = false)
    (hsg : ∀ s, instrWritesSgpr ins s = (s == dst)) (hsc : st₁.scc = st₂.scc) (ha : a₁ = a₂) :
    WrittenAgree ins { st₁ with sgprs := bvSetIdx st₁.sgprs dst a₁ }
      { st₂ with sgprs := bvSetIdx st₂.sgprs dst a₂ } where
  vgprs l r h := by rw [hvg] at h; exact absurd h Bool.false_ne_true
  agprs l r h := by rw [hag] at h; exact absurd h Bool.false_ne_true
  sgprs s h := by
    rw [hsg, beq_iff_eq] at h
    subst h
    simp [ha]
  scc := hsc

omit [OpLean.Lang.HwFp] in
private theorem writtenAgree_ssetScc {ins : Cdna3Instr} {st₁ st₂ : BvWaveState W} {dst : Nat}
    {a₁ a₂ : BitVec 32} {c₁ c₂ : Bool}
    (hvg : ∀ r, instrWritesVgpr ins r = false) (hag : ∀ r, instrWritesAgpr ins r = false)
    (hsg : ∀ s, instrWritesSgpr ins s = (s == dst)) (ha : a₁ = a₂) (hc : c₁ = c₂) :
    WrittenAgree ins { st₁ with sgprs := bvSetIdx st₁.sgprs dst a₁, scc := c₁ }
      { st₂ with sgprs := bvSetIdx st₂.sgprs dst a₂, scc := c₂ } where
  vgprs l r h := by rw [hvg] at h; exact absurd h Bool.false_ne_true
  agprs l r h := by rw [hag] at h; exact absurd h Bool.false_ne_true
  sgprs s h := by
    rw [hsg, beq_iff_eq] at h
    subst h
    simp [ha]
  scc := hc

omit [OpLean.Lang.HwFp] in
private theorem writtenAgree_none {ins : Cdna3Instr} {u₁ u₂ : BvWaveState W}
    (hvg : ∀ r, instrWritesVgpr ins r = false) (hag : ∀ r, instrWritesAgpr ins r = false)
    (hsg : ∀ s, instrWritesSgpr ins s = false) (hsc : u₁.scc = u₂.scc) :
    WrittenAgree ins u₁ u₂ where
  vgprs l r h := by rw [hvg] at h; exact absurd h Bool.false_ne_true
  agprs l r h := by rw [hag] at h; exact absurd h Bool.false_ne_true
  sgprs s h := by rw [hsg] at h; exact absurd h Bool.false_ne_true
  scc := hsc

theorem bvEvalValuOp_congr (op : GValuOp) {a₀ a₁ a₂ b₀ b₁ b₂ : BitVec 32}
    (h₀ : 0 < valuArity op → a₀ = b₀) (h₁ : 1 < valuArity op → a₁ = b₁)
    (h₂ : 2 < valuArity op → a₂ = b₂) :
    bvEvalValuOp op a₀ a₁ a₂ = bvEvalValuOp op b₀ b₁ b₂ := by
  cases op <;> simp only [valuArity] at h₀ h₁ h₂ <;>
    simp (config := { decide := true }) only [forall_const, false_implies] at h₀ h₁ h₂ <;>
    simp only [bvEvalValuOp, h₀, h₁, h₂]

omit [OpLean.Lang.HwFp] in
private theorem getD_mem_of_lt {α : Type _} {l : List α} {i : Nat} (hi : i < l.length) (d : α) :
    l[i]?.getD d ∈ l := by
  rw [List.getElem?_eq_getElem hi]
  exact List.getElem_mem hi

omit [OpLean.Lang.HwFp] in
private theorem wmmaExtractBf16_congr {g₁ g₂ : Fin 32 → Nat → BitVec 32} {lane base k : Nat}
    (h : ∀ l', g₁ l' (base + k / 2) = g₂ l' (base + k / 2)) :
    wmmaExtractBf16 g₁ lane base k = wmmaExtractBf16 g₂ lane base k := by
  unfold wmmaExtractBf16
  split <;> simp [h]
/-- Core of the read frame, for two states sharing memory and kernel arguments: agreement on the
read list (and `scc`) gives agreement on every written register. -/
theorem execBvInstr_writtenAgree_sameMem {arch : String} {ins : Cdna3Instr}
    {v₁ v₂ : BvWaveState W} (hwf : instrInflightWf arch ins = true)
    (hwm : instrWmmaSrcVgpr ins = true) (hlanes : wmmaLanesOk W ins = true)
    (hH : v₁.hbm = v₂.hbm) (hL : v₁.lds = v₂.lds) (hK : v₁.kernarg = v₂.kernarg)
    (hC : v₁.scc = v₂.scc)
    (hR : RegsAgree (instrReadRegs arch ins) (privOfWaveState v₁) (privOfWaveState v₂)) :
    WrittenAgree ins (execBvInstr ins v₁) (execBvInstr ins v₂) := by
  cases ins
  case bufferLoad w vdata vaddr srsrc soffset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := hR.vgprOf hwf.2 (by rd_mem)
    have hs := hR.sgprOf (s := soffset) (by rd_mem)
    simp only [execBvInstr]
    exact writtenAgree_span (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hC
      (fun l d _ => by rw [hH, hs, hv l])
  case globalLoad w vdst vaddr saddr offset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := hR.vgprOf hwf.2 (by rd_mem)
    have hs := hR.sgprOf (s := saddr) (by rd_mem)
    have hs1 := hR.sgprOf (s := saddr + 1) (by rd_mem)
    simp only [execBvInstr]
    exact writtenAgree_span (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hC
      (fun l d _ => by rw [hH, hs, hs1, hv l])
  case dsRead w vdst addr offset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := hR.vgprOf hwf.2 (by rd_mem)
    simp only [execBvInstr]
    exact writtenAgree_span (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hC
      (fun l d _ => by rw [hL, hv l])
  case dsSwizzle vdst addr offset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := hR.vgprOf hwf.2 (by rd_mem)
    simp only [execBvInstr]
    exact writtenAgree_span (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hC
      (fun l d _ => by simp only [hv])
  case sLoad count sdst sbase offset =>
    have hb := hR.sgprOf (s := sbase) (by rd_mem)
    have hb1 := hR.sgprOf (s := sbase + 1) (by rd_mem)
    simp only [execBvInstr]
    refine ⟨fun _ _ h => Bool.noConfusion h, fun _ _ h => Bool.noConfusion h, fun s h => ?_, ?_⟩
    · simp only [instrWritesSgpr, Bool.and_eq_true, decide_eq_true_eq] at h
      rw [bvLoadKernargs_sgprs, bvLoadKernargs_sgprs]
      simp only [h.1, h.2, and_self, ↓reduceIte, hK, hb, hb1]
    · rw [bvLoadKernargs_field (fun c => c.scc) (fun _ _ => rfl),
        bvLoadKernargs_field (fun c => c.scc) (fun _ _ => rfl)]
      exact hC
  case vMfma m vdst srcA srcB accSrc =>
    simp only [instrInflightWf, Bool.and_eq_true] at hwf
    have hA := fun l => hR.spanOf (sp := srcA) (fun x hx => by simp [instrReadRegs, sbReadRegs,
      Cdna3Instr.toSbOpFor, hx]) hwf.1.1.2 (d := 0) (by omega) l
    have hB := fun l => hR.spanOf (sp := srcB) (fun x hx => by simp [instrReadRegs, sbReadRegs,
      Cdna3Instr.toSbOpFor, hx]) hwf.1.2 (d := 0) (by omega) l
    have hC' := fun l => hR.spanOf (sp := accSrc) (fun x hx => by simp [instrReadRegs, sbReadRegs,
      Cdna3Instr.toSbOpFor, hx]) hwf.2 (d := 0) (by omega) l
    simp only [execBvInstr]
    exact writtenAgree_span (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hC
      (fun l d _ => by rw [hA l, hB l, hC' l])
  case vWmma m vdst srcA srcB accSrc =>
    simp only [instrInflightWf, Bool.and_eq_true] at hwf
    simp only [instrWmmaSrcVgpr, Bool.and_eq_true, beq_iff_eq] at hwm
    have hW : W = 32 := by simpa [wmmaLanesOk] using hlanes
    have hA : ∀ l j, j < 8 → v₁.vgprs l (srcA.base + j) = v₂.vgprs l (srcA.base + j) :=
      fun l j hj => by
        have := hR.spanOf (sp := srcA) (fun x hx => by simp [instrReadRegs, sbReadRegs,
          Cdna3Instr.toSbOpFor, hx]) hwf.1.1.1.1.2 hj l
        simpa [bvReadSpanDword, hwm.1] using this
    have hB : ∀ l j, j < 8 → v₁.vgprs l (srcB.base + j) = v₂.vgprs l (srcB.base + j) :=
      fun l j hj => by
        have := hR.spanOf (sp := srcB) (fun x hx => by simp [instrReadRegs, sbReadRegs,
          Cdna3Instr.toSbOpFor, hx]) hwf.1.1.1.2 hj l
        simpa [bvReadSpanDword, hwm.2] using this
    have hacc := fun l j (hj : j < 8) => hR.spanOf (sp := accSrc) (fun x hx => by
      simp [instrReadRegs, sbReadRegs, Cdna3Instr.toSbOpFor, hx]) hwf.1.1.2 hj l
    simp only [execBvInstr, execWmma16x16x16Bf16, dite_eq_left_of_eq_true (eq_true hW)]
    refine writtenAgree_span (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hC (fun l d hd => ?_)
    congr 1
    · funext k
      exact wmmaExtractBf16_congr (fun l' => hA _ _ (by omega))
    · funext k
      exact wmmaExtractBf16_congr (fun l' => hB _ _ (by omega))
    · exact hacc l d hd
  case vAlu op dst srcs =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hsrc : ∀ s ∈ srcs, ∀ l, bvReadSpanDword v₁ s l 0 = bvReadSpanDword v₂ s l 0 :=
      fun s hs l => hR.spanOf (fun x hx => List.mem_flatMap.2 ⟨s, hs, hx⟩)
        (List.all_eq_true.1 hwf.2 s hs) (by omega) l
    simp only [execBvInstr]
    refine writtenAgree_span (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hC (fun l d _ => ?_)
    exact bvEvalValuOp_congr op (fun h => hsrc _ (getD_mem_of_lt (by omega) _) l)
      (fun h => hsrc _ (getD_mem_of_lt (by omega) _) l)
      (fun h => hsrc _ (getD_mem_of_lt (by omega) _) l)
  case vAluOp op dst srcs =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hsrc : ∀ s ∈ srcs, ∀ l, bvEvalValuSrc v₁ l s = bvEvalValuSrc v₂ l s := by
      intro s hs l
      cases s with
      | reg r =>
          have hw1 := List.all_eq_true.1 hwf.2 _ hs
          exact hR.spanOf (fun x hx => List.mem_flatMap.2 ⟨_, hs, hx⟩) hw1 (by omega) l
      | imm k => rfl
    simp only [execBvInstr]
    refine writtenAgree_span (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hC (fun l d _ => ?_)
    exact bvEvalValuOp_congr op (fun h => hsrc _ (getD_mem_of_lt (by omega) _) l)
      (fun h => hsrc _ (getD_mem_of_lt (by omega) _) l)
      (fun h => hsrc _ (getD_mem_of_lt (by omega) _) l)
  case sMovB32 dst src0 =>
    have h0 := hR.sgprOf (s := src0) (by rd_mem)
    exact writtenAgree_sset (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hC h0
  case sMovkI32 dst imm =>
    exact writtenAgree_sset (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hC rfl
  case sAddU32 dst src0 src1 =>
    have h0 := hR.sgprOf (s := src0) (by rd_mem)
    have h1 := hR.sgprOf (s := src1) (by rd_mem)
    exact writtenAgree_ssetScc (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (by rw [h0, h1])
      (by rw [h0, h1])
  case sAddImm1U32 dst src0 =>
    have h0 := hR.sgprOf (s := src0) (by rd_mem)
    exact writtenAgree_ssetScc (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (by rw [h0])
      (by rw [h0])
  case sAddImmU32 dst src0 imm =>
    have h0 := hR.sgprOf (s := src0) (by rd_mem)
    exact writtenAgree_ssetScc (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (by rw [h0])
      (by rw [h0])
  case sSubU32 dst src0 src1 =>
    have h0 := hR.sgprOf (s := src0) (by rd_mem)
    have h1 := hR.sgprOf (s := src1) (by rd_mem)
    exact writtenAgree_ssetScc (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (by rw [h0, h1])
      (by rw [h0, h1])
  case sMulI32 dst src0 src1 =>
    have h0 := hR.sgprOf (s := src0) (by rd_mem)
    have h1 := hR.sgprOf (s := src1) (by rd_mem)
    exact writtenAgree_sset (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hC (by rw [h0, h1])
  case sLshlB32 dst src0 imm =>
    have h0 := hR.sgprOf (s := src0) (by rd_mem)
    exact writtenAgree_ssetScc (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (by rw [h0])
      (by rw [h0])
  case sCmpLtU32 src0 src1 =>
    have h0 := hR.sgprOf (s := src0) (by rd_mem)
    have h1 := hR.sgprOf (s := src1) (by rd_mem)
    refine writtenAgree_none (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) ?_
    simp only [execBvInstr, h0, h1]
  case sCmpLgZeroU32 src0 =>
    have h0 := hR.sgprOf (s := src0) (by rd_mem)
    refine writtenAgree_none (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) ?_
    simp only [execBvInstr, h0]
  all_goals exact writtenAgree_none (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hC

/-- Core of the memory read frame, for two states sharing memory and kernel arguments: the new
memory is the same. -/
theorem execBvInstr_mem_sameMem {arch : String} {ins : Cdna3Instr}
    {v₁ v₂ : BvWaveState W} (hwf : instrInflightWf arch ins = true)
    (hH : v₁.hbm = v₂.hbm) (hL : v₁.lds = v₂.lds)
    (hR : RegsAgree (instrReadRegs arch ins) (privOfWaveState v₁) (privOfWaveState v₂)) :
    (execBvInstr ins v₁).hbm = (execBvInstr ins v₂).hbm ∧
      (execBvInstr ins v₁).lds = (execBvInstr ins v₂).lds := by
  cases hT : instrTouchesMem ins
  · rw [execBvInstr_hbm_of_not_touchesMem ins v₁ hT, execBvInstr_hbm_of_not_touchesMem ins v₂ hT,
      execBvInstr_lds_of_not_touchesMem ins v₁ hT, execBvInstr_lds_of_not_touchesMem ins v₂ hT]
    exact ⟨hH, hL⟩
  cases ins <;> simp only [instrTouchesMem] at hT <;> (try exact absurd hT Bool.false_ne_true)
  case bufferLoad w vdata vaddr srsrc soffset =>
    simp only [execBvInstr, bvWriteSpanDwords_hbm', bvWriteSpanDwords_lds']
    exact ⟨hH, hL⟩
  case globalLoad w vdst vaddr saddr offset =>
    simp only [execBvInstr, bvWriteSpanDwords_hbm', bvWriteSpanDwords_lds']
    exact ⟨hH, hL⟩
  case dsRead w vdst addr offset =>
    simp only [execBvInstr, bvWriteSpanDwords_hbm', bvWriteSpanDwords_lds']
    exact ⟨hH, hL⟩
  case bufferLoadLds w vaddr srsrc soffset ldsOff =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := hR.vgprOf hwf.2 (by rd_mem)
    have hs := hR.sgprOf (s := soffset) (by rd_mem)
    simp only [execBvInstr]
    exact ⟨hH, by simp only [hH, hL, hs, hv]⟩
  case bufferStore w vdata vaddr srsrc soffset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := hR.vgprOf hwf.2 (by rd_mem)
    have hs := hR.sgprOf (s := soffset) (by rd_mem)
    simp only [execBvInstr]
    refine ⟨?_, hL⟩
    simp only [hH, hs, hv]
    exact bvWriteLanesWidth_congr _ _ _ _ _ (fun l d hd =>
      hR.spanOf (fun x hx => by
        simp only [instrReadRegs, Cdna3Instr.toSbOpFor]; split <;> simp [sbReadRegs, hx])
        hwf.1 hd l)
  case globalStore w vsrc vaddr saddr offset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hv := hR.vgprOf hwf.2 (by rd_mem)
    have hs := hR.sgprOf (s := saddr) (by rd_mem)
    have hs1 := hR.sgprOf (s := saddr + 1) (by rd_mem)
    simp only [execBvInstr]
    refine ⟨?_, hL⟩
    simp only [hH, hs, hs1, hv]
    exact bvWriteLanesWidth_congr _ _ _ _ _ (fun l d hd =>
      hR.spanOf (fun x hx => by
        simp only [instrReadRegs, Cdna3Instr.toSbOpFor]; split <;> simp [sbReadRegs, hx])
        hwf.1 hd l)
  case dsWrite w addr src offset =>
    simp only [instrInflightWf, Bool.and_eq_true, decide_eq_true_eq, GRegSpan.vecWf] at hwf
    have hv := hR.vgprOf hwf.2 (by rd_mem)
    simp only [execBvInstr]
    refine ⟨hH, ?_⟩
    simp only [hL, hv]
    exact bvWriteLanesNatWidth_congr _ _ _ _ _ (fun l d hd =>
      hR.spanOf (fun x hx => by simp [instrReadRegs, sbReadRegs, Cdna3Instr.toSbOpFor, hx])
        hwf.1.2 hd l)

/-! ### The read frame for states with different memory -/

/-- Swap in the memory of `v₂` under the registers of `v₁`, using the locality of
`execBvInstr` (`instrOp_local`). -/
private theorem hybrid_dep {ins : Cdna3Instr} {v₁ v₂ : BvWaveState W}
    (hL : ∀ a, (instrFp ins (privOfWaveState v₁)).ldsR a → v₁.lds a = v₂.lds a)
    (hH : ∀ a, (instrFp ins (privOfWaveState v₁)).hbmR a → v₁.hbm a = v₂.hbm a) :
    privOfWaveState (execBvInstr ins v₁) =
        privOfWaveState (execBvInstr ins { v₁ with hbm := v₂.hbm, lds := v₂.lds }) ∧
      (∀ a, (instrFp ins (privOfWaveState v₁)).ldsW a →
        (execBvInstr ins v₁).lds a =
          (execBvInstr ins { v₁ with hbm := v₂.hbm, lds := v₂.lds }).lds a) ∧
      (∀ a, (instrFp ins (privOfWaveState v₁)).hbmW a →
        (execBvInstr ins v₁).hbm a =
          (execBvInstr ins { v₁ with hbm := v₂.hbm, lds := v₂.lds }).hbm a) :=
  (instrOp_local (W := W) ins).dep v₁ { v₁ with hbm := v₂.hbm, lds := v₂.lds } rfl rfl hL hH

/-- **Read frame, registers.** If two states agree on what the instruction reads (registers of
the read list of `toSbOpFor`, `scc`, kernel arguments, memory in the read footprint), the results
agree on every register (and `scc`) the instruction writes. -/
theorem execBvInstr_writtenAgree {arch : String} {ins : Cdna3Instr} {v₁ v₂ : BvWaveState W}
    (hwf : instrInflightWf arch ins = true) (hwm : instrWmmaSrcVgpr ins = true)
    (hlanes : wmmaLanesOk W ins = true) (h : InstrReadAgree arch ins v₁ v₂) :
    WrittenAgree ins (execBvInstr ins v₁) (execBvInstr ins v₂) := by
  obtain ⟨hp, -, -⟩ := hybrid_dep (ins := ins) h.ldsR h.hbmR
  have core := execBvInstr_writtenAgree_sameMem (v₁ := { v₁ with hbm := v₂.hbm, lds := v₂.lds })
    (v₂ := v₂) hwf hwm hlanes rfl rfl h.kernarg h.scc h.regs
  refine ⟨fun l r hw => ?_, fun l r hw => ?_, fun s hw => ?_, ?_⟩
  · exact (congrFun (congrFun (congrArg BvWavePriv.vgprs hp) l) r).trans (core.vgprs l r hw)
  · exact (congrFun (congrFun (congrArg BvWavePriv.agprs hp) l) r).trans (core.agprs l r hw)
  · exact (congrFun (congrArg BvWavePriv.sgprs hp) s).trans (core.sgprs s hw)
  · exact (congrArg BvWavePriv.scc hp).trans core.scc

/-- **Read frame, memory.** Under the same hypotheses the results agree on memory inside the
write footprint (which is itself the same for both states, `instrFp_congr`). -/
theorem execBvInstr_memW_agree {arch : String} {ins : Cdna3Instr} {v₁ v₂ : BvWaveState W}
    (hwf : instrInflightWf arch ins = true) (h : InstrReadAgree arch ins v₁ v₂) :
    (∀ a, (instrFp ins (privOfWaveState v₁)).ldsW a →
      (execBvInstr ins v₁).lds a = (execBvInstr ins v₂).lds a) ∧
    (∀ a, (instrFp ins (privOfWaveState v₁)).hbmW a →
      (execBvInstr ins v₁).hbm a = (execBvInstr ins v₂).hbm a) := by
  obtain ⟨-, hl, hh⟩ := hybrid_dep (ins := ins) h.ldsR h.hbmR
  obtain ⟨mh, ml⟩ := execBvInstr_mem_sameMem (v₁ := { v₁ with hbm := v₂.hbm, lds := v₂.lds })
    (v₂ := v₂) hwf rfl rfl h.regs
  exact ⟨fun a ha => (hl a ha).trans (congrFun ml a), fun a ha => (hh a ha).trans (congrFun mh a)⟩

/-- Memory outside the write footprint is unchanged. -/
theorem execBvInstr_lds_frame (ins : Cdna3Instr) (v : BvWaveState W) (a : Nat)
    (h : ¬ (instrFp ins (privOfWaveState v)).ldsW a) : (execBvInstr ins v).lds a = v.lds a :=
  (instrOp_local (W := W) ins).lds_frame v a h

theorem execBvInstr_hbm_frame (ins : Cdna3Instr) (v : BvWaveState W) (a : BitVec 64)
    (h : ¬ (instrFp ins (privOfWaveState v)).hbmW a) : (execBvInstr ins v).hbm a = v.hbm a :=
  (instrOp_local (W := W) ins).hbm_frame v a h

/-- **Read frame, agreement preserved.** Every register on which the two states agree still
agrees afterwards (no Wave32 condition needed: off Wave32 `v_wmma` is the identity). -/
theorem execBvInstr_agree_preserved {arch : String} {ins : Cdna3Instr} {v₁ v₂ : BvWaveState W}
    (hwf : instrInflightWf arch ins = true) (hwm : instrWmmaSrcVgpr ins = true)
    (hra : InstrReadAgree arch ins v₁ v₂) :
    (∀ l r, v₁.vgprs l r = v₂.vgprs l r →
      (execBvInstr ins v₁).vgprs l r = (execBvInstr ins v₂).vgprs l r) ∧
    (∀ l r, v₁.agprs l r = v₂.agprs l r →
      (execBvInstr ins v₁).agprs l r = (execBvInstr ins v₂).agprs l r) ∧
    (∀ s, v₁.sgprs s = v₂.sgprs s → (execBvInstr ins v₁).sgprs s = (execBvInstr ins v₂).sgprs s) ∧
    (execBvInstr ins v₁).scc = (execBvInstr ins v₂).scc := by
  cases hlanes : wmmaLanesOk W ins
  · cases ins <;> simp only [wmmaLanesOk] at hlanes <;>
      (try exact absurd hlanes (by decide))
    have hW : ¬ W = 32 := by simp at hlanes; exact hlanes
    simp only [execBvInstr, execWmma16x16x16Bf16, dite_eq_right_of_eq_false (eq_false hW)]
    exact ⟨fun _ _ e => e, fun _ _ e => e, fun _ e => e, hra.scc⟩
  · have hw := execBvInstr_writtenAgree hwf hwm hlanes hra
    refine ⟨fun l r he => ?_, fun l r he => ?_, fun s he => ?_, hw.scc⟩
    · cases hv : instrWritesVgpr ins r
      · rw [execBvInstr_vgprs_frame ins v₁ l r hv, execBvInstr_vgprs_frame ins v₂ l r hv, he]
      · exact hw.vgprs l r hv
    · cases hv : instrWritesAgpr ins r
      · rw [execBvInstr_agprs_frame ins v₁ l r hv, execBvInstr_agprs_frame ins v₂ l r hv, he]
      · exact hw.agprs l r hv
    · cases hv : instrWritesSgpr ins s
      · rw [execBvInstr_sgprs_frame ins v₁ s hv, execBvInstr_sgprs_frame ins v₂ s hv, he]
      · exact hw.sgprs s hv

end Reads

/-! ## 5. Non-memory instructions -/

section NonMem

variable {W : Nat}

omit [OpLean.Lang.HwFp] in
theorem instrTouchesMem_eq_false_of_hwQueue_none {arch : String} {ins : Cdna3Instr}
    (h : hwQueue? arch ins = none) : instrTouchesMem ins = false := by
  cases ins <;> first
    | rfl
    | (simp [hwQueue?] at h; done)
    | (simp only [hwQueue?] at h; split at h <;> simp at h)

/-- A non-memory instruction leaves memory unchanged and has the empty footprint. -/
theorem execBvInstr_mem_of_hwQueue_none {arch : String} {ins : Cdna3Instr}
    (h : hwQueue? arch ins = none) (v : BvWaveState W) :
    (execBvInstr ins v).hbm = v.hbm ∧ (execBvInstr ins v).lds = v.lds ∧
      ∀ p : BvWavePriv W, instrFp ins p = MemFp.empty := by
  have hT := instrTouchesMem_eq_false_of_hwQueue_none h
  exact ⟨execBvInstr_hbm_of_not_touchesMem ins v hT, execBvInstr_lds_of_not_touchesMem ins v hT,
    fun p => instrFp_of_not_touchesMem ins p hT⟩

end NonMem

/-! ## 6. Memory instructions: perform, then retire -/

section Decompose

variable {W : Nat}

omit [OpLean.Lang.HwFp] in
theorem instrWritesScc_eq_false_of_hwQueue {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) : instrWritesScc ins = false := by
  cases ins <;> first | rfl | (simp [hwQueue?] at hq)

omit [OpLean.Lang.HwFp] in
theorem instrWmmaSrcVgpr_of_hwQueue {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) : instrWmmaSrcVgpr ins = true := by
  cases ins <;> first | rfl | (simp [hwQueue?] at hq)

omit [OpLean.Lang.HwFp] in
theorem wmmaLanesOk_of_hwQueue {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) : wmmaLanesOk W ins = true := by
  cases ins <;> first | rfl | (simp [hwQueue?] at hq)

omit [OpLean.Lang.HwFp] in
private theorem privWriteSpan_vgprs (cur : BvWavePriv W) (sp : GRegSpan) (n : Nat)
    (src : BvWaveState W) (l : Fin W) (r : Nat) :
    (privWriteSpan cur sp n src).vgprs l r =
      if spanWritesReg .vgpr sp n r then src.vgprs l r else cur.vgprs l r := by
  simp only [privWriteSpan, privOfWaveState]
  rw [bvWriteSpanDwords_vgprs]
  split
  · next h =>
    rw [spanWritesReg_eq_true_iff] at h
    obtain ⟨hk, h1, -⟩ := h
    simp only [bvReadSpanDword, hk, Nat.add_sub_of_le h1]
  · rfl

omit [OpLean.Lang.HwFp] in
private theorem privWriteSpan_agprs (cur : BvWavePriv W) (sp : GRegSpan) (n : Nat)
    (src : BvWaveState W) (l : Fin W) (r : Nat) :
    (privWriteSpan cur sp n src).agprs l r =
      if spanWritesReg .agpr sp n r then src.agprs l r else cur.agprs l r := by
  simp only [privWriteSpan, privOfWaveState]
  rw [bvWriteSpanDwords_agprs]
  split
  · next h =>
    rw [spanWritesReg_eq_true_iff] at h
    obtain ⟨hk, h1, -⟩ := h
    simp only [bvReadSpanDword, hk, Nat.add_sub_of_le h1]
  · rfl

omit [OpLean.Lang.HwFp] in
private theorem privWriteSpan_sgprs_vec {cur : BvWavePriv W} {sp : GRegSpan} {n : Nat}
    {src : BvWaveState W} {s : Nat} (hk : (sp.kind != .sgpr) = true) :
    (privWriteSpan cur sp n src).sgprs s =
      if spanWritesReg .sgpr sp n s then src.sgprs s else cur.sgprs s := by
  have hk' : sp.kind ≠ .sgpr := by simpa using hk
  have hf : spanWritesReg .sgpr sp n s = false := by simp [spanWritesReg, hk']
  simp only [privWriteSpan, privOfWaveState]
  rw [bvWriteSpanDwords_sgprs, hf]
  rfl

omit [OpLean.Lang.HwFp] in
theorem retireRegs_scc (ins : Cdna3Instr) (cur : BvWavePriv W) (res : BvWaveState W) :
    (retireRegs ins cur res).scc = cur.scc := by
  cases ins <;> simp [retireRegs, privWriteSpan, privOfWaveState]

omit [OpLean.Lang.HwFp] in
/-- Retirement writes exactly the registers `execBvInstr` may write, with the performed values. -/
theorem retireRegs_vgprs {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (cur : BvWavePriv W) (res : BvWaveState W) (l : Fin W)
    (r : Nat) :
    (retireRegs ins cur res).vgprs l r =
      if instrWritesVgpr ins r then res.vgprs l r else cur.vgprs l r := by
  cases ins <;> first
    | (simp [hwQueue?] at hq; done)
    | exact privWriteSpan_vgprs cur _ _ res l r
    | simp [retireRegs, instrWritesVgpr]

omit [OpLean.Lang.HwFp] in
theorem retireRegs_agprs {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (cur : BvWavePriv W) (res : BvWaveState W) (l : Fin W)
    (r : Nat) :
    (retireRegs ins cur res).agprs l r =
      if instrWritesAgpr ins r then res.agprs l r else cur.agprs l r := by
  cases ins <;> first
    | (simp [hwQueue?] at hq; done)
    | exact privWriteSpan_agprs cur _ _ res l r
    | simp [retireRegs, instrWritesAgpr]

omit [OpLean.Lang.HwFp] in
theorem retireRegs_sgprs {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true)
    (cur : BvWavePriv W) (res : BvWaveState W) (s : Nat) :
    (retireRegs ins cur res).sgprs s =
      if instrWritesSgpr ins s then res.sgprs s else cur.sgprs s := by
  cases ins
  case bufferLoad w vdata vaddr srsrc soffset =>
    simp only [instrInflightWf, GRegSpan.vecWf, Bool.and_eq_true] at hwf
    exact privWriteSpan_sgprs_vec hwf.1.1
  case globalLoad w vdst vaddr saddr offset =>
    simp only [instrInflightWf, GRegSpan.vecWf, Bool.and_eq_true] at hwf
    exact privWriteSpan_sgprs_vec hwf.1.1
  case dsRead w vdst addr offset =>
    simp only [instrInflightWf, GRegSpan.vecWf, Bool.and_eq_true] at hwf
    exact privWriteSpan_sgprs_vec hwf.1.1
  case dsSwizzle vdst addr offset =>
    simp only [instrInflightWf, GRegSpan.vecWf, Bool.and_eq_true] at hwf
    exact privWriteSpan_sgprs_vec hwf.1.1
  case sLoad count sdst sbase offset =>
    simp only [retireRegs, instrWritesSgpr, Bool.and_eq_true, decide_eq_true_eq]
  all_goals first
    | (simp [hwQueue?] at hq; done)
    | simp [retireRegs, instrWritesSgpr]

omit [OpLean.Lang.HwFp] in
/-- **Retirement writes only write-list registers.** -/
theorem retireRegs_sbRegEq_of_not_mem_writeRegs {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true)
    (cur : BvWavePriv W) (res : BvWaveState W) {n : Nat} (hn : n ∉ instrWriteRegs arch ins) :
    SbRegEq (retireRegs ins cur res) cur n :=
  sbRegEq_of_frame hwf (fun l r h => by simp [retireRegs_vgprs hq, h])
    (fun l r h => by simp [retireRegs_agprs hq, h])
    (fun s h => by simp [retireRegs_sgprs hq hwf, h])
    hn

omit [OpLean.Lang.HwFp] in
theorem retireRegs_high_frame {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true)
    (cur : BvWavePriv W) (res : BvWaveState W) (l : Fin W) {r : Nat} (hr : sbAgprOffset ≤ r) :
    (retireRegs ins cur res).vgprs l r = cur.vgprs l r ∧
      (retireRegs ins cur res).agprs l r = cur.agprs l r := by
  have hv : instrWritesVgpr ins r = false := by
    cases hw : instrWritesVgpr ins r
    · rfl
    · exact absurd (instrWritesVgpr_mem hwf hw).1 (by omega)
  have ha : instrWritesAgpr ins r = false := by
    cases hw : instrWritesAgpr ins r
    · rfl
    · exact absurd (instrWritesAgpr_mem hwf hw).1 (by omega)
  exact ⟨by simp [retireRegs_vgprs hq, hv], by simp [retireRegs_agprs hq, ha]⟩

/-- **Decomposition, registers.** For a memory instruction, the registers after `execBvInstr`
are those obtained by retiring its own result into the registers before it. -/
theorem execBvInstr_priv_eq_retireRegs {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true)
    (v : BvWaveState W) :
    privOfWaveState (execBvInstr ins v) =
      retireRegs ins (privOfWaveState v) (execBvInstr ins v) := by
  apply BvWavePriv.ext_fields
  · funext s
    rw [retireRegs_sgprs hq hwf]
    split
    · rfl
    · next h => exact execBvInstr_sgprs_frame ins v s (by simpa using h)
  · funext l r
    rw [retireRegs_vgprs hq]
    split
    · rfl
    · next h => exact execBvInstr_vgprs_frame ins v l r (by simpa using h)
  · funext l r
    rw [retireRegs_agprs hq]
    split
    · rfl
    · next h => exact execBvInstr_agprs_frame ins v l r (by simpa using h)
  · rw [retireRegs_scc]
    exact execBvInstr_scc_frame ins v (instrWritesScc_eq_false_of_hwQueue hq)

/-- Performing an entry whose operand registers are the issue registers is `execBvInstr` on the
issue view (for `ds_write`, which reads its registers at perform, the current registers must be
the issue registers). -/
theorem InflightOp.perform_issue {NW : Nat} (st : BvWorkgroupState NW W) (w : Fin NW)
    (ins : Cdna3Instr) (q : MemQueue) (cur : BvWavePriv W)
    (hcur : readsRegsAtPerform ins = true → cur = st.waves w) :
    ({ ins := ins, queue := q, issueRegs := st.waves w } : InflightOp W).perform st cur =
      execBvInstr ins (waveView st w) := by
  unfold InflightOp.perform InflightOp.operandRegs
  split
  · next h => rw [hcur h]; rfl
  · rfl

/-- **Decomposition.** For a memory instruction (`hwQueue? arch ins = some q`), the immediate step
`applyWaveResult st w (execBvInstr ins (waveView st w))` equals: issue (snapshot `st.waves w`),
perform at once (commit the memory of `InflightOp.perform`), and retire at once (`retireRegs` of
the performed result). -/
theorem applyWaveResult_execBvInstr_eq_perform_retire {NW : Nat} {arch : String}
    {ins : Cdna3Instr} {q : MemQueue} (hq : hwQueue? arch ins = some q)
    (hwf : instrInflightWf arch ins = true) (st : BvWorkgroupState NW W) (w : Fin NW) :
    applyWaveResult st w (execBvInstr ins (waveView st w)) =
      { st with
        hbm := (({ ins := ins, queue := q, issueRegs := st.waves w } : InflightOp W).perform st
          (st.waves w)).hbm
        lds := (({ ins := ins, queue := q, issueRegs := st.waves w } : InflightOp W).perform st
          (st.waves w)).lds
        waves := updWave st.waves w (retireRegs ins (st.waves w)
          (({ ins := ins, queue := q, issueRegs := st.waves w } : InflightOp W).perform st
            (st.waves w))) } := by
  rw [InflightOp.perform_issue st w ins q (st.waves w) (fun _ => rfl)]
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext u
  simp only [applyWaveResult, updWave]
  split
  · next h => subst h; exact execBvInstr_priv_eq_retireRegs hq hwf (waveView st u)
  · rfl

/-- **Delayed perform/retire.** If the performing view `u` agrees with the issue view `v` on what
the instruction reads, retiring the performed result into any registers `cur` writes exactly the
values `execBvInstr ins v` writes, and leaves every other register (and `scc`) of `cur`. -/
theorem retireRegs_perform_agree {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true)
    {u v : BvWaveState W} (h : InstrReadAgree arch ins u v) (cur : BvWavePriv W) :
    (∀ l r, (retireRegs ins cur (execBvInstr ins u)).vgprs l r =
      if instrWritesVgpr ins r then (execBvInstr ins v).vgprs l r else cur.vgprs l r) ∧
    (∀ l r, (retireRegs ins cur (execBvInstr ins u)).agprs l r =
      if instrWritesAgpr ins r then (execBvInstr ins v).agprs l r else cur.agprs l r) ∧
    (∀ s, (retireRegs ins cur (execBvInstr ins u)).sgprs s =
      if instrWritesSgpr ins s then (execBvInstr ins v).sgprs s else cur.sgprs s) ∧
    (retireRegs ins cur (execBvInstr ins u)).scc = cur.scc := by
  have hw := execBvInstr_writtenAgree hwf (instrWmmaSrcVgpr_of_hwQueue hq)
    (wmmaLanesOk_of_hwQueue hq) h
  refine ⟨fun l r => ?_, fun l r => ?_, fun s => ?_, retireRegs_scc _ _ _⟩
  · rw [retireRegs_vgprs hq]
    split
    · next hv => exact hw.vgprs l r hv
    · rfl
  · rw [retireRegs_agprs hq]
    split
    · next hv => exact hw.agprs l r hv
    · rfl
  · rw [retireRegs_sgprs hq hwf]
    split
    · next hv => exact hw.sgprs s hv
    · rfl

end Decompose

end OpLean.Lang
