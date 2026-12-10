/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.AsyncMachineDefs

/-!
# Locality of Real Machine Instructions (`OpLean.Lang.AsyncInstr`)

`AsyncMachineDefs` packages a real instruction as the operation `instrOp ins`, whose step is
`execBvInstr ins` and whose footprint `instrFp ins` is read off the instruction's operands and the
acting wave's registers. This file proves that the footprint is faithful to the semantics:

* `instrFp_dsRead_ldsR`, `instrFp_dsWrite_ldsW`, `instrFp_globalLoad_hbmR`,
  `instrFp_globalStore_hbmW`, …: unfolding lemmas for the footprints of the memory instructions.
* `instrTouchesMem`: the seven instructions that access LDS or global memory; all others have an
  empty footprint, leave `lds`/`hbm` unchanged, and compute their new registers from the old
  registers and the kernel arguments only.
* `instrOp_local`: every instruction satisfies the locality contract `WaveOp.Local`.
* `privOp_local`: so does every wave-private pseudo-operation.
* `instrWritesVgpr`, `instrWritesSgpr`: decidable syntactic register write sets, with the frame
  lemmas `execBvInstr_vgprs_frame` and `execBvInstr_sgprs_frame`.
-/

@[expose] public section

namespace OpLean.Lang

variable [OpLean.Lang.HwFp]

-- ---------------------------------------------------------------------------
-- Generic `List.foldl` invariants
-- ---------------------------------------------------------------------------

omit [OpLean.Lang.HwFp] in
private theorem foldl_field_eq {α β γ : Type _} (g : α → γ) (f : α → β → α) (l : List β)
    (h : ∀ a, ∀ b ∈ l, g (f a b) = g a) (a : α) : g (l.foldl f a) = g a := by
  induction l generalizing a with
  | nil => rfl
  | cons b rest ih =>
      simp only [List.foldl_cons]
      rw [ih (fun a' b' hb' => h a' b' (List.mem_cons_of_mem b hb')), h a b List.mem_cons_self]

omit [OpLean.Lang.HwFp] in
private theorem foldl_rel {α β : Type _} (R : α → α → Prop) (f₁ f₂ : α → β → α) (l : List β)
    (h : ∀ a₁ a₂, ∀ b ∈ l, R a₁ a₂ → R (f₁ a₁ b) (f₂ a₂ b)) (a₁ a₂ : α) (h0 : R a₁ a₂) :
    R (l.foldl f₁ a₁) (l.foldl f₂ a₂) := by
  induction l generalizing a₁ a₂ with
  | nil => exact h0
  | cons b rest ih =>
      simp only [List.foldl_cons]
      exact ih (fun x₁ x₂ b' hb' => h x₁ x₂ b' (List.mem_cons_of_mem b hb')) _ _
        (h a₁ a₂ b List.mem_cons_self h0)

-- ---------------------------------------------------------------------------
-- Register-span writes (`bvWriteSpanDwords`)
-- ---------------------------------------------------------------------------

/-- `true` if writing `count` dwords to the span `sp` may write register `r` of kind `k`, i.e.
`sp` has kind `k` and `sp.base ≤ r < sp.base + count`. -/
def spanWritesReg (k : GRegKind) (sp : GRegSpan) (count r : Nat) : Bool :=
  sp.kind == k && (decide (sp.base ≤ r) && decide (r < sp.base + count))

omit [OpLean.Lang.HwFp] in
theorem spanWritesReg_eq_true_iff (k : GRegKind) (sp : GRegSpan) (count r : Nat) :
    spanWritesReg k sp count r = true ↔ sp.kind = k ∧ sp.base ≤ r ∧ r < sp.base + count := by
  simp [spanWritesReg]

omit [OpLean.Lang.HwFp] in
private theorem bvWriteSpanDwords_kernarg {W : Nat} (st : BvWaveState W) (sp : GRegSpan) (n : Nat)
    (vals : Fin W → Nat → BitVec 32) : (bvWriteSpanDwords st sp n vals).kernarg = st.kernarg := by
  obtain ⟨kind, base, cnt⟩ := sp
  unfold bvWriteSpanDwords
  refine foldl_field_eq (fun c : BvWaveState W => c.kernarg) _ _ (fun cur d _ => ?_) st
  cases kind <;> rfl

omit [OpLean.Lang.HwFp] in
private theorem bvWriteSpanDwords_lds {W : Nat} (st : BvWaveState W) (sp : GRegSpan) (n : Nat)
    (vals : Fin W → Nat → BitVec 32) : (bvWriteSpanDwords st sp n vals).lds = st.lds := by
  obtain ⟨kind, base, cnt⟩ := sp
  unfold bvWriteSpanDwords
  refine foldl_field_eq (fun c : BvWaveState W => c.lds) _ _ (fun cur d _ => ?_) st
  cases kind <;> rfl

omit [OpLean.Lang.HwFp] in
private theorem bvWriteSpanDwords_hbm {W : Nat} (st : BvWaveState W) (sp : GRegSpan) (n : Nat)
    (vals : Fin W → Nat → BitVec 32) : (bvWriteSpanDwords st sp n vals).hbm = st.hbm := by
  obtain ⟨kind, base, cnt⟩ := sp
  unfold bvWriteSpanDwords
  refine foldl_field_eq (fun c : BvWaveState W => c.hbm) _ _ (fun cur d _ => ?_) st
  cases kind <;> rfl

omit [OpLean.Lang.HwFp] in
private theorem bvWriteSpanDwords_vgprs_frame {W : Nat} (st : BvWaveState W) (sp : GRegSpan)
    (n : Nat) (vals : Fin W → Nat → BitVec 32) (l : Fin W) (r : Nat)
    (h : spanWritesReg .vgpr sp n r = false) :
    (bvWriteSpanDwords st sp n vals).vgprs l r = st.vgprs l r := by
  obtain ⟨kind, base, cnt⟩ := sp
  unfold bvWriteSpanDwords
  refine foldl_field_eq (fun c : BvWaveState W => c.vgprs l r) _ _ (fun cur d hd => ?_) st
  have hd' : d < n := List.mem_range.mp hd
  cases kind
  · have hne : r ≠ base + d := by
      simp [spanWritesReg] at h
      omega
    show bvSetLaneReg cur.vgprs (base + d) (fun l => vals l d) l r = cur.vgprs l r
    exact bvSetLaneReg_of_ne cur.vgprs _ hne l
  · rfl
  · rfl

omit [OpLean.Lang.HwFp] in
private theorem bvWriteSpanDwords_sgprs_frame {W : Nat} (st : BvWaveState W) (sp : GRegSpan)
    (n : Nat) (vals : Fin W → Nat → BitVec 32) (s : Nat)
    (h : spanWritesReg .sgpr sp n s = false) :
    (bvWriteSpanDwords st sp n vals).sgprs s = st.sgprs s := by
  obtain ⟨kind, base, cnt⟩ := sp
  unfold bvWriteSpanDwords
  refine foldl_field_eq (fun c : BvWaveState W => c.sgprs s) _ _ (fun cur d hd => ?_) st
  have hd' : d < n := List.mem_range.mp hd
  cases kind
  · rfl
  · rfl
  · have hne : s ≠ base + d := by
      simp [spanWritesReg] at h
      omega
    exact bvSetIdx_of_ne cur.sgprs _ hne

omit [OpLean.Lang.HwFp] in
/-- The new private registers after a span write depend only on the old private registers and on
the written values. -/
private theorem bvWriteSpanDwords_priv_congr {W : Nat} {st₁ st₂ : BvWaveState W} {sp : GRegSpan}
    {n : Nat} {vals₁ vals₂ : Fin W → Nat → BitVec 32}
    (hp : privOfWaveState st₁ = privOfWaveState st₂)
    (hv : ∀ l d, d < n → vals₁ l d = vals₂ l d) :
    privOfWaveState (bvWriteSpanDwords st₁ sp n vals₁) =
      privOfWaveState (bvWriteSpanDwords st₂ sp n vals₂) := by
  obtain ⟨kind, base, cnt⟩ := sp
  unfold bvWriteSpanDwords
  refine foldl_rel (fun c₁ c₂ : BvWaveState W => privOfWaveState c₁ = privOfWaveState c₂) _ _ _
    (fun c₁ c₂ d hd hc => ?_) st₁ st₂ hp
  have hd' : d < n := List.mem_range.mp hd
  have hs : c₁.sgprs = c₂.sgprs := congrArg BvWavePriv.sgprs hc
  have hvg : c₁.vgprs = c₂.vgprs := congrArg BvWavePriv.vgprs hc
  have hag : c₁.agprs = c₂.agprs := congrArg BvWavePriv.agprs hc
  have hsc : c₁.scc = c₂.scc := congrArg BvWavePriv.scc hc
  have hvd : (fun l => vals₁ l d) = (fun l => vals₂ l d) := funext fun l => hv l d hd'
  cases kind
  · exact BvWavePriv.ext_fields hs
      (show bvSetLaneReg c₁.vgprs (base + d) (fun l => vals₁ l d) =
        bvSetLaneReg c₂.vgprs (base + d) (fun l => vals₂ l d) by rw [hvg, hvd]) hag hsc
  · exact BvWavePriv.ext_fields hs hvg
      (show bvSetLaneReg c₁.agprs (base + d) (fun l => vals₁ l d) =
        bvSetLaneReg c₂.agprs (base + d) (fun l => vals₂ l d) by rw [hag, hvd]) hsc
  · have hsv : (if hW : 0 < W then vals₁ ⟨0, hW⟩ d else 0#32) =
        (if hW : 0 < W then vals₂ ⟨0, hW⟩ d else 0#32) := by
      by_cases hW : 0 < W
      · simp only [hW, ↓reduceDIte]
        exact hv _ d hd'
      · simp only [hW, ↓reduceDIte]
    exact BvWavePriv.ext_fields
      (show bvSetIdx c₁.sgprs (base + d) (if hW : 0 < W then vals₁ ⟨0, hW⟩ d else 0#32) =
        bvSetIdx c₂.sgprs (base + d) (if hW : 0 < W then vals₂ ⟨0, hW⟩ d else 0#32) by
        rw [hs, hsv]) hvg hag hsc

omit [OpLean.Lang.HwFp] in
/-- `bvWriteSpanDwords_priv_congr` for two states that literally share their private registers. -/
private theorem bvWriteSpanDwords_priv_congr_mk {W : Nat} {H₁ H₂ : BitVec 64 → BitVec 32}
    {L₁ L₂ : Nat → BitVec 32} {k₁ k₂ s : Nat → BitVec 32} {vg ag : Fin W → Nat → BitVec 32}
    {c : Bool} {sp : GRegSpan} {n : Nat} {vals₁ vals₂ : Fin W → Nat → BitVec 32}
    (hv : ∀ l d, d < n → vals₁ l d = vals₂ l d) :
    privOfWaveState (bvWriteSpanDwords (⟨H₁, L₁, k₁, s, vg, ag, c⟩ : BvWaveState W) sp n vals₁) =
      privOfWaveState (bvWriteSpanDwords (⟨H₂, L₂, k₂, s, vg, ag, c⟩ : BvWaveState W) sp n vals₂) :=
  bvWriteSpanDwords_priv_congr rfl hv

-- ---------------------------------------------------------------------------
-- Kernel-argument loads (`bvLoadKernargs`)
-- ---------------------------------------------------------------------------

omit [OpLean.Lang.HwFp] in
/-- `bvLoadKernargs` preserves every observation that ignores the scalar registers. -/
private theorem bvLoadKernargs_field {W : Nat} {γ : Type _} (g : BvWaveState W → γ)
    (hg : ∀ (c : BvWaveState W) (f : Nat → BitVec 32), g { c with sgprs := f } = g c)
    (st : BvWaveState W) (sdst count sbase offset : Nat) :
    g (bvLoadKernargs st sdst count sbase offset) = g st := by
  unfold bvLoadKernargs
  exact foldl_field_eq g _ _ (fun c d _ => hg c _) st

omit [OpLean.Lang.HwFp] in
private theorem bvLoadKernargs_sgprs_frame {W : Nat} (st : BvWaveState W)
    (sdst count sbase offset s : Nat)
    (h : (decide (sdst ≤ s) && decide (s < sdst + count)) = false) :
    (bvLoadKernargs st sdst count sbase offset).sgprs s = st.sgprs s := by
  unfold bvLoadKernargs
  refine foldl_field_eq (fun c : BvWaveState W => c.sgprs s) _ _ (fun c d hd => ?_) st
  have hd' : d < count := List.mem_range.mp hd
  have hne : s ≠ sdst + d := by
    simp at h
    omega
  exact bvSetIdx_of_ne c.sgprs _ hne

omit [OpLean.Lang.HwFp] in
private theorem bvLoadKernargs_priv_congr_mk {W : Nat} {H₁ H₂ : BitVec 64 → BitVec 32}
    {L₁ L₂ : Nat → BitVec 32} {k s : Nat → BitVec 32} {vg ag : Fin W → Nat → BitVec 32}
    {c : Bool} {sdst count sbase offset : Nat} :
    privOfWaveState
        (bvLoadKernargs (⟨H₁, L₁, k, s, vg, ag, c⟩ : BvWaveState W) sdst count sbase offset) =
      privOfWaveState
        (bvLoadKernargs (⟨H₂, L₂, k, s, vg, ag, c⟩ : BvWaveState W) sdst count sbase offset) := by
  unfold bvLoadKernargs
  refine foldl_rel (fun c₁ c₂ : BvWaveState W => privOfWaveState c₁ = privOfWaveState c₂) _ _ _
    (fun c₁ c₂ d _ hc => ?_) _ _ rfl
  have hs : c₁.sgprs = c₂.sgprs := congrArg BvWavePriv.sgprs hc
  have hvg : c₁.vgprs = c₂.vgprs := congrArg BvWavePriv.vgprs hc
  have hag : c₁.agprs = c₂.agprs := congrArg BvWavePriv.agprs hc
  have hsc : c₁.scc = c₂.scc := congrArg BvWavePriv.scc hc
  exact BvWavePriv.ext_fields (congrArg (fun f => bvSetIdx f _ _) hs) hvg hag hsc

-- ---------------------------------------------------------------------------
-- `v_wmma` (`execWmma16x16x16Bf16`)
-- ---------------------------------------------------------------------------

/-- `execWmma16x16x16Bf16` preserves every observation that 8-dword writes to `vdst` preserve. -/
private theorem execWmma_field {W : Nat} {γ : Type _} (g : BvWaveState W → γ) (vdst : GRegSpan)
    (hg : ∀ (st : BvWaveState W) (vals : Fin W → Nat → BitVec 32),
      g (bvWriteSpanDwords st vdst 8 vals) = g st)
    (st : BvWaveState W) (srcA srcB accSrc : GRegSpan) :
    g (execWmma16x16x16Bf16 st vdst srcA srcB accSrc) = g st := by
  unfold execWmma16x16x16Bf16
  split
  · exact hg _ _
  · rfl

private theorem execWmma_priv_congr_mk {W : Nat} {H₁ H₂ : BitVec 64 → BitVec 32}
    {L₁ L₂ : Nat → BitVec 32} {k s : Nat → BitVec 32} {vg ag : Fin W → Nat → BitVec 32}
    {c : Bool} {vdst srcA srcB accSrc : GRegSpan} :
    privOfWaveState
        (execWmma16x16x16Bf16 (⟨H₁, L₁, k, s, vg, ag, c⟩ : BvWaveState W)
          vdst srcA srcB accSrc) =
      privOfWaveState
        (execWmma16x16x16Bf16 (⟨H₂, L₂, k, s, vg, ag, c⟩ : BvWaveState W)
          vdst srcA srcB accSrc) := by
  unfold execWmma16x16x16Bf16
  split
  · exact bvWriteSpanDwords_priv_congr_mk (fun _ _ _ => rfl)
  · rfl

-- ---------------------------------------------------------------------------
-- Multi-lane memory writes: agreement at one address
-- ---------------------------------------------------------------------------

omit [OpLean.Lang.HwFp] in
private theorem bvWriteLanesNat_congr_at {W : Nat} (m₁ m₂ : Nat → BitVec 32) (addr : Fin W → Nat)
    (val₁ val₂ : Fin W → BitVec 32) (a : Nat) (hval : ∀ l, val₁ l = val₂ l)
    (h : m₁ a = m₂ a ∨ ∃ l, addr l = a) :
    bvWriteLanesNat m₁ addr val₁ a = bvWriteLanesNat m₂ addr val₂ a := by
  simp only [bvWriteLanesNat]
  cases hf : (List.finRange W).find? (fun l => addr l == a) with
  | some l => exact hval l
  | none =>
      rcases h with h | ⟨l, hl⟩
      · exact h
      · rw [List.find?_eq_none] at hf
        exact absurd (hf l (List.mem_finRange l)) (by simp [hl])

omit [OpLean.Lang.HwFp] in
private theorem foldl_bvWriteLanesNat_congr_at {W : Nat} (addr : Nat → Fin W → Nat)
    (val₁ val₂ : Nat → Fin W → BitVec 32) (a : Nat) (ds : List Nat)
    (hval : ∀ d ∈ ds, ∀ l, val₁ d l = val₂ d l) (m₁ m₂ : Nat → BitVec 32)
    (h : m₁ a = m₂ a ∨ ∃ d ∈ ds, ∃ l, addr d l = a) :
    (ds.foldl (fun m d => bvWriteLanesNat m (addr d) (val₁ d)) m₁) a =
      (ds.foldl (fun m d => bvWriteLanesNat m (addr d) (val₂ d)) m₂) a := by
  induction ds generalizing m₁ m₂ with
  | nil =>
      rcases h with h | ⟨d, hd, _⟩
      · exact h
      · cases hd
  | cons d rest ih =>
      simp only [List.foldl_cons]
      apply ih (fun d' hd' => hval d' (List.mem_cons_of_mem d hd'))
      by_cases hrest : ∃ d' ∈ rest, ∃ l, addr d' l = a
      · exact Or.inr hrest
      · refine Or.inl (bvWriteLanesNat_congr_at _ _ _ _ _ _ (hval d List.mem_cons_self) ?_)
        rcases h with h | ⟨d', hd', l, hl⟩
        · exact Or.inl h
        · rcases List.mem_cons.mp hd' with heq | hd''
          · subst heq
            exact Or.inr ⟨l, hl⟩
          · exact absurd ⟨d', hd'', l, hl⟩ hrest

omit [OpLean.Lang.HwFp] in
/-- Two multi-dword LDS writes with the same addresses and values agree at `a` if the underlying
memories agree at `a` or `a` is one of the written addresses. -/
private theorem bvWriteLanesNatWidth_congr_at {W : Nat} (w : GWidth) (m₁ m₂ : Nat → BitVec 32)
    (base : Fin W → Nat) (val₁ val₂ : Fin W → Nat → BitVec 32) (a : Nat)
    (hval : ∀ l d, d < w.dwords → val₁ l d = val₂ l d)
    (h : m₁ a = m₂ a ∨ ∃ l : Fin W, ∃ d, d < w.dwords ∧ base l + 4 * d = a) :
    bvWriteLanesNatWidth w m₁ base val₁ a = bvWriteLanesNatWidth w m₂ base val₂ a := by
  unfold bvWriteLanesNatWidth
  refine foldl_bvWriteLanesNat_congr_at (fun d l => base l + 4 * d) (fun d l => val₁ l d)
    (fun d l => val₂ l d) a _ (fun d hd l => hval l d (List.mem_range.mp hd)) m₁ m₂ ?_
  rcases h with h | ⟨l, d, hd, hl⟩
  · exact Or.inl h
  · exact Or.inr ⟨d, List.mem_range.mpr hd, l, hl⟩

omit [OpLean.Lang.HwFp] in
private theorem bvWriteLanes_congr_at {W : Nat} (m₁ m₂ : BitVec 64 → BitVec 32)
    (addr : Fin W → BitVec 64) (val₁ val₂ : Fin W → BitVec 32) (a : BitVec 64)
    (hval : ∀ l, val₁ l = val₂ l) (h : m₁ a = m₂ a ∨ ∃ l, addr l = a) :
    bvWriteLanes m₁ addr val₁ a = bvWriteLanes m₂ addr val₂ a := by
  simp only [bvWriteLanes]
  cases hf : (List.finRange W).find? (fun l => addr l == a) with
  | some l => exact hval l
  | none =>
      rcases h with h | ⟨l, hl⟩
      · exact h
      · rw [List.find?_eq_none] at hf
        exact absurd (hf l (List.mem_finRange l)) (by simp [hl])

omit [OpLean.Lang.HwFp] in
private theorem foldl_bvWriteLanes_congr_at {W : Nat} (addr : Nat → Fin W → BitVec 64)
    (val₁ val₂ : Nat → Fin W → BitVec 32) (a : BitVec 64) (ds : List Nat)
    (hval : ∀ d ∈ ds, ∀ l, val₁ d l = val₂ d l) (m₁ m₂ : BitVec 64 → BitVec 32)
    (h : m₁ a = m₂ a ∨ ∃ d ∈ ds, ∃ l, addr d l = a) :
    (ds.foldl (fun m d => bvWriteLanes m (addr d) (val₁ d)) m₁) a =
      (ds.foldl (fun m d => bvWriteLanes m (addr d) (val₂ d)) m₂) a := by
  induction ds generalizing m₁ m₂ with
  | nil =>
      rcases h with h | ⟨d, hd, _⟩
      · exact h
      · cases hd
  | cons d rest ih =>
      simp only [List.foldl_cons]
      apply ih (fun d' hd' => hval d' (List.mem_cons_of_mem d hd'))
      by_cases hrest : ∃ d' ∈ rest, ∃ l, addr d' l = a
      · exact Or.inr hrest
      · refine Or.inl (bvWriteLanes_congr_at _ _ _ _ _ _ (hval d List.mem_cons_self) ?_)
        rcases h with h | ⟨d', hd', l, hl⟩
        · exact Or.inl h
        · rcases List.mem_cons.mp hd' with heq | hd''
          · subst heq
            exact Or.inr ⟨l, hl⟩
          · exact absurd ⟨d', hd'', l, hl⟩ hrest

omit [OpLean.Lang.HwFp] in
/-- Two multi-dword global-memory writes with the same addresses and values agree at `a` if the
underlying memories agree at `a` or `a` is one of the written addresses. -/
private theorem bvWriteLanesWidth_congr_at {W : Nat} (w : GWidth) (m₁ m₂ : BitVec 64 → BitVec 32)
    (base : Fin W → BitVec 64) (val₁ val₂ : Fin W → Nat → BitVec 32) (a : BitVec 64)
    (hval : ∀ l d, d < w.dwords → val₁ l d = val₂ l d)
    (h : m₁ a = m₂ a ∨
      ∃ l : Fin W, ∃ d, d < w.dwords ∧ base l + BitVec.ofNat 64 (4 * d) = a) :
    bvWriteLanesWidth w m₁ base val₁ a = bvWriteLanesWidth w m₂ base val₂ a := by
  unfold bvWriteLanesWidth
  refine foldl_bvWriteLanes_congr_at (fun d l => base l + BitVec.ofNat 64 (4 * d))
    (fun d l => val₁ l d) (fun d l => val₂ l d) a _
    (fun d hd l => hval l d (List.mem_range.mp hd)) m₁ m₂ ?_
  rcases h with h | ⟨l, d, hd, hl⟩
  · exact Or.inl h
  · exact Or.inr ⟨d, List.mem_range.mpr hd, l, hl⟩

-- ---------------------------------------------------------------------------
-- Footprints of the memory instructions, unfolded
-- ---------------------------------------------------------------------------

section FootprintUnfold

variable {W : Nat}

/-! ### `ds_read` -/

omit [OpLean.Lang.HwFp] in
theorem instrFp_dsRead_ldsR (width : GWidth) (vdst : GRegSpan) (addr offset : Nat)
    (p : BvWavePriv W) (a : Nat) :
    (instrFp (.dsRead width vdst addr offset) p).ldsR a ↔
      ∃ l : Fin W, ∃ d, d < width.dwords ∧ a = (p.vgprs l addr).toNat + offset + 4 * d :=
  Iff.rfl

omit [OpLean.Lang.HwFp] in
theorem instrFp_dsRead_ldsW (width : GWidth) (vdst : GRegSpan) (addr offset : Nat)
    (p : BvWavePriv W) (a : Nat) : ¬ (instrFp (.dsRead width vdst addr offset) p).ldsW a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_dsRead_hbmR (width : GWidth) (vdst : GRegSpan) (addr offset : Nat)
    (p : BvWavePriv W) (a : BitVec 64) : ¬ (instrFp (.dsRead width vdst addr offset) p).hbmR a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_dsRead_hbmW (width : GWidth) (vdst : GRegSpan) (addr offset : Nat)
    (p : BvWavePriv W) (a : BitVec 64) : ¬ (instrFp (.dsRead width vdst addr offset) p).hbmW a :=
  fun h => h

/-! ### `ds_write` -/

omit [OpLean.Lang.HwFp] in
theorem instrFp_dsWrite_ldsW (width : GWidth) (addr : Nat) (src : GRegSpan) (offset : Nat)
    (p : BvWavePriv W) (a : Nat) :
    (instrFp (.dsWrite width addr src offset) p).ldsW a ↔
      ∃ l : Fin W, ∃ d, d < width.dwords ∧ a = (p.vgprs l addr).toNat + offset + 4 * d :=
  Iff.rfl

omit [OpLean.Lang.HwFp] in
theorem instrFp_dsWrite_ldsR (width : GWidth) (addr : Nat) (src : GRegSpan) (offset : Nat)
    (p : BvWavePriv W) (a : Nat) : ¬ (instrFp (.dsWrite width addr src offset) p).ldsR a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_dsWrite_hbmR (width : GWidth) (addr : Nat) (src : GRegSpan) (offset : Nat)
    (p : BvWavePriv W) (a : BitVec 64) : ¬ (instrFp (.dsWrite width addr src offset) p).hbmR a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_dsWrite_hbmW (width : GWidth) (addr : Nat) (src : GRegSpan) (offset : Nat)
    (p : BvWavePriv W) (a : BitVec 64) : ¬ (instrFp (.dsWrite width addr src offset) p).hbmW a :=
  fun h => h

/-! ### `global_load` -/

omit [OpLean.Lang.HwFp] in
theorem instrFp_globalLoad_hbmR (width : GWidth) (vdst : GRegSpan) (vaddr saddr offset : Nat)
    (p : BvWavePriv W) (a : BitVec 64) :
    (instrFp (.globalLoad width vdst vaddr saddr offset) p).hbmR a ↔
      ∃ l : Fin W, ∃ d, d < width.dwords ∧
        a = bvAddr64 (p.sgprs saddr) (p.sgprs (saddr + 1)) + BitVec.ofNat 64 offset +
            (p.vgprs l vaddr).zeroExtend 64 + BitVec.ofNat 64 (4 * d) :=
  Iff.rfl

omit [OpLean.Lang.HwFp] in
theorem instrFp_globalLoad_hbmW (width : GWidth) (vdst : GRegSpan) (vaddr saddr offset : Nat)
    (p : BvWavePriv W) (a : BitVec 64) :
    ¬ (instrFp (.globalLoad width vdst vaddr saddr offset) p).hbmW a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_globalLoad_ldsR (width : GWidth) (vdst : GRegSpan) (vaddr saddr offset : Nat)
    (p : BvWavePriv W) (a : Nat) :
    ¬ (instrFp (.globalLoad width vdst vaddr saddr offset) p).ldsR a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_globalLoad_ldsW (width : GWidth) (vdst : GRegSpan) (vaddr saddr offset : Nat)
    (p : BvWavePriv W) (a : Nat) :
    ¬ (instrFp (.globalLoad width vdst vaddr saddr offset) p).ldsW a :=
  fun h => h

/-! ### `global_store` -/

omit [OpLean.Lang.HwFp] in
theorem instrFp_globalStore_hbmW (width : GWidth) (vsrc : GRegSpan) (vaddr saddr offset : Nat)
    (p : BvWavePriv W) (a : BitVec 64) :
    (instrFp (.globalStore width vsrc vaddr saddr offset) p).hbmW a ↔
      ∃ l : Fin W, ∃ d, d < width.dwords ∧
        a = bvAddr64 (p.sgprs saddr) (p.sgprs (saddr + 1)) + BitVec.ofNat 64 offset +
            (p.vgprs l vaddr).zeroExtend 64 + BitVec.ofNat 64 (4 * d) :=
  Iff.rfl

omit [OpLean.Lang.HwFp] in
theorem instrFp_globalStore_hbmR (width : GWidth) (vsrc : GRegSpan) (vaddr saddr offset : Nat)
    (p : BvWavePriv W) (a : BitVec 64) :
    ¬ (instrFp (.globalStore width vsrc vaddr saddr offset) p).hbmR a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_globalStore_ldsR (width : GWidth) (vsrc : GRegSpan) (vaddr saddr offset : Nat)
    (p : BvWavePriv W) (a : Nat) :
    ¬ (instrFp (.globalStore width vsrc vaddr saddr offset) p).ldsR a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_globalStore_ldsW (width : GWidth) (vsrc : GRegSpan) (vaddr saddr offset : Nat)
    (p : BvWavePriv W) (a : Nat) :
    ¬ (instrFp (.globalStore width vsrc vaddr saddr offset) p).ldsW a :=
  fun h => h

/-! ### `buffer_load` -/

omit [OpLean.Lang.HwFp] in
theorem instrFp_bufferLoad_hbmR (width : GWidth) (vdata : GRegSpan) (vaddr srsrc soffset : Nat)
    (p : BvWavePriv W) (a : BitVec 64) :
    (instrFp (.bufferLoad width vdata vaddr srsrc soffset) p).hbmR a ↔
      ∃ l : Fin W, ∃ d, d < width.dwords ∧
        a = (p.sgprs soffset).zeroExtend 64 + (p.vgprs l vaddr).zeroExtend 64 +
            BitVec.ofNat 64 (4 * d) :=
  Iff.rfl

omit [OpLean.Lang.HwFp] in
theorem instrFp_bufferLoad_hbmW (width : GWidth) (vdata : GRegSpan) (vaddr srsrc soffset : Nat)
    (p : BvWavePriv W) (a : BitVec 64) :
    ¬ (instrFp (.bufferLoad width vdata vaddr srsrc soffset) p).hbmW a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_bufferLoad_ldsR (width : GWidth) (vdata : GRegSpan) (vaddr srsrc soffset : Nat)
    (p : BvWavePriv W) (a : Nat) :
    ¬ (instrFp (.bufferLoad width vdata vaddr srsrc soffset) p).ldsR a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_bufferLoad_ldsW (width : GWidth) (vdata : GRegSpan) (vaddr srsrc soffset : Nat)
    (p : BvWavePriv W) (a : Nat) :
    ¬ (instrFp (.bufferLoad width vdata vaddr srsrc soffset) p).ldsW a :=
  fun h => h

/-! ### `buffer_store` -/

omit [OpLean.Lang.HwFp] in
theorem instrFp_bufferStore_hbmW (width : GWidth) (vdata : GRegSpan) (vaddr srsrc soffset : Nat)
    (p : BvWavePriv W) (a : BitVec 64) :
    (instrFp (.bufferStore width vdata vaddr srsrc soffset) p).hbmW a ↔
      ∃ l : Fin W, ∃ d, d < width.dwords ∧
        a = (p.sgprs soffset).zeroExtend 64 + (p.vgprs l vaddr).zeroExtend 64 +
            BitVec.ofNat 64 (4 * d) :=
  Iff.rfl

omit [OpLean.Lang.HwFp] in
theorem instrFp_bufferStore_hbmR (width : GWidth) (vdata : GRegSpan) (vaddr srsrc soffset : Nat)
    (p : BvWavePriv W) (a : BitVec 64) :
    ¬ (instrFp (.bufferStore width vdata vaddr srsrc soffset) p).hbmR a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_bufferStore_ldsR (width : GWidth) (vdata : GRegSpan) (vaddr srsrc soffset : Nat)
    (p : BvWavePriv W) (a : Nat) :
    ¬ (instrFp (.bufferStore width vdata vaddr srsrc soffset) p).ldsR a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_bufferStore_ldsW (width : GWidth) (vdata : GRegSpan) (vaddr srsrc soffset : Nat)
    (p : BvWavePriv W) (a : Nat) :
    ¬ (instrFp (.bufferStore width vdata vaddr srsrc soffset) p).ldsW a :=
  fun h => h

/-! ### `buffer_load` to LDS -/

omit [OpLean.Lang.HwFp] in
theorem instrFp_bufferLoadLds_hbmR (width : GWidth) (vaddr srsrc soffset ldsOff : Nat)
    (p : BvWavePriv W) (a : BitVec 64) :
    (instrFp (.bufferLoadLds width vaddr srsrc soffset ldsOff) p).hbmR a ↔
      ∃ l : Fin W, ∃ d, d < width.dwords ∧
        a = (p.sgprs soffset).zeroExtend 64 + (p.vgprs l vaddr).zeroExtend 64 +
            BitVec.ofNat 64 (4 * d) :=
  Iff.rfl

omit [OpLean.Lang.HwFp] in
theorem instrFp_bufferLoadLds_ldsW (width : GWidth) (vaddr srsrc soffset ldsOff : Nat)
    (p : BvWavePriv W) (a : Nat) :
    (instrFp (.bufferLoadLds width vaddr srsrc soffset ldsOff) p).ldsW a ↔
      ∃ l : Fin W, ∃ d, d < width.dwords ∧ a = ldsOff + 4 * l.val + 4 * d :=
  Iff.rfl

omit [OpLean.Lang.HwFp] in
theorem instrFp_bufferLoadLds_hbmW (width : GWidth) (vaddr srsrc soffset ldsOff : Nat)
    (p : BvWavePriv W) (a : BitVec 64) :
    ¬ (instrFp (.bufferLoadLds width vaddr srsrc soffset ldsOff) p).hbmW a :=
  fun h => h

omit [OpLean.Lang.HwFp] in
theorem instrFp_bufferLoadLds_ldsR (width : GWidth) (vaddr srsrc soffset ldsOff : Nat)
    (p : BvWavePriv W) (a : Nat) :
    ¬ (instrFp (.bufferLoadLds width vaddr srsrc soffset ldsOff) p).ldsR a :=
  fun h => h

end FootprintUnfold

-- ---------------------------------------------------------------------------
-- Private instructions
-- ---------------------------------------------------------------------------

/-- `true` for the seven instructions that access LDS or global memory. -/
def instrTouchesMem : Cdna3Instr → Bool
  | .bufferLoad .. | .bufferLoadLds .. | .bufferStore .. | .globalLoad .. | .globalStore ..
  | .dsRead .. | .dsWrite .. => true
  | _ => false

omit [OpLean.Lang.HwFp] in
/-- An instruction that does not touch memory has the empty footprint. -/
theorem instrFp_of_not_touchesMem {W : Nat} (ins : Cdna3Instr) (p : BvWavePriv W)
    (h : instrTouchesMem ins = false) : instrFp ins p = MemFp.empty := by
  cases ins <;> first
    | exact Bool.noConfusion h
    | rfl

/-- No instruction changes the kernel arguments. -/
theorem execBvInstr_kernarg {W : Nat} (ins : Cdna3Instr) (v : BvWaveState W) :
    (execBvInstr ins v).kernarg = v.kernarg := by
  cases ins <;> first
    | exact bvWriteSpanDwords_kernarg _ _ _ _
    | exact bvLoadKernargs_field (fun c => c.kernarg) (fun _ _ => rfl) _ _ _ _ _
    | exact execWmma_field (fun c => c.kernarg) _ (fun _ _ => bvWriteSpanDwords_kernarg _ _ _ _)
        _ _ _ _
    | rfl

/-- An instruction that does not touch memory leaves LDS unchanged. -/
theorem execBvInstr_lds_of_not_touchesMem {W : Nat} (ins : Cdna3Instr) (v : BvWaveState W)
    (h : instrTouchesMem ins = false) : (execBvInstr ins v).lds = v.lds := by
  cases ins <;> first
    | exact Bool.noConfusion h
    | exact bvWriteSpanDwords_lds _ _ _ _
    | exact bvLoadKernargs_field (fun c => c.lds) (fun _ _ => rfl) _ _ _ _ _
    | exact execWmma_field (fun c => c.lds) _ (fun _ _ => bvWriteSpanDwords_lds _ _ _ _) _ _ _ _
    | rfl

/-- An instruction that does not touch memory leaves global memory unchanged. -/
theorem execBvInstr_hbm_of_not_touchesMem {W : Nat} (ins : Cdna3Instr) (v : BvWaveState W)
    (h : instrTouchesMem ins = false) : (execBvInstr ins v).hbm = v.hbm := by
  cases ins <;> first
    | exact Bool.noConfusion h
    | exact bvWriteSpanDwords_hbm _ _ _ _
    | exact bvLoadKernargs_field (fun c => c.hbm) (fun _ _ => rfl) _ _ _ _ _
    | exact execWmma_field (fun c => c.hbm) _ (fun _ _ => bvWriteSpanDwords_hbm _ _ _ _) _ _ _ _
    | rfl

private theorem execBvInstr_priv_congr_mk {W : Nat} (ins : Cdna3Instr)
    (h : instrTouchesMem ins = false) (H₁ H₂ : BitVec 64 → BitVec 32) (L₁ L₂ : Nat → BitVec 32)
    (k s : Nat → BitVec 32) (vg ag : Fin W → Nat → BitVec 32) (c : Bool) :
    privOfWaveState (execBvInstr ins (⟨H₁, L₁, k, s, vg, ag, c⟩ : BvWaveState W)) =
      privOfWaveState (execBvInstr ins (⟨H₂, L₂, k, s, vg, ag, c⟩ : BvWaveState W)) := by
  cases ins <;> first
    | exact Bool.noConfusion h
    | exact bvWriteSpanDwords_priv_congr_mk (fun _ _ _ => rfl)
    | exact bvLoadKernargs_priv_congr_mk
    | exact execWmma_priv_congr_mk
    | rfl

/-- The new private registers of an instruction that does not touch memory depend only on the old
private registers and the kernel arguments. -/
theorem execBvInstr_priv_of_not_touchesMem {W : Nat} (ins : Cdna3Instr) (v₁ v₂ : BvWaveState W)
    (h : instrTouchesMem ins = false) (hp : privOfWaveState v₁ = privOfWaveState v₂)
    (hk : v₁.kernarg = v₂.kernarg) :
    privOfWaveState (execBvInstr ins v₁) = privOfWaveState (execBvInstr ins v₂) := by
  obtain ⟨H₁, L₁, k₁, s₁, vg₁, ag₁, c₁⟩ := v₁
  obtain ⟨H₂, L₂, k₂, s₂, vg₂, ag₂, c₂⟩ := v₂
  simp only [privOfWaveState, BvWavePriv.mk.injEq] at hp
  obtain ⟨rfl, rfl, rfl, rfl⟩ := hp
  have hk' : k₁ = k₂ := hk
  subst hk'
  exact execBvInstr_priv_congr_mk ins h _ _ _ _ _ _ _ _ _

-- ---------------------------------------------------------------------------
-- Locality of every real instruction
-- ---------------------------------------------------------------------------

omit [OpLean.Lang.HwFp] in
/-- To prove `WaveOp.Local`, the dependency clause may be checked on two states that literally
share their private registers and kernel arguments and differ only in `hbm` and `lds`. -/
private theorem WaveOp.Local.of_mk {W : Nat} (op : WaveOp W)
    (kernarg : ∀ v, (op.step v).kernarg = v.kernarg)
    (lds_frame : ∀ v a, ¬ (op.fp (privOfWaveState v)).ldsW a → (op.step v).lds a = v.lds a)
    (hbm_frame : ∀ v a, ¬ (op.fp (privOfWaveState v)).hbmW a → (op.step v).hbm a = v.hbm a)
    (dep : ∀ (H₁ H₂ : BitVec 64 → BitVec 32) (L₁ L₂ : Nat → BitVec 32) (k s : Nat → BitVec 32)
      (vg ag : Fin W → Nat → BitVec 32) (c : Bool),
      (∀ a, (op.fp ⟨s, vg, ag, c⟩).ldsR a → L₁ a = L₂ a) →
      (∀ a, (op.fp ⟨s, vg, ag, c⟩).hbmR a → H₁ a = H₂ a) →
      privOfWaveState (op.step ⟨H₁, L₁, k, s, vg, ag, c⟩) =
        privOfWaveState (op.step ⟨H₂, L₂, k, s, vg, ag, c⟩) ∧
      (∀ a, (op.fp ⟨s, vg, ag, c⟩).ldsW a →
        (op.step ⟨H₁, L₁, k, s, vg, ag, c⟩).lds a = (op.step ⟨H₂, L₂, k, s, vg, ag, c⟩).lds a) ∧
      (∀ a, (op.fp ⟨s, vg, ag, c⟩).hbmW a →
        (op.step ⟨H₁, L₁, k, s, vg, ag, c⟩).hbm a = (op.step ⟨H₂, L₂, k, s, vg, ag, c⟩).hbm a)) :
    op.Local where
  kernarg := kernarg
  lds_frame := lds_frame
  hbm_frame := hbm_frame
  dep := by
    intro v₁ v₂ hp hk hL hH
    obtain ⟨H₁, L₁, k₁, s₁, vg₁, ag₁, c₁⟩ := v₁
    obtain ⟨H₂, L₂, k₂, s₂, vg₂, ag₂, c₂⟩ := v₂
    simp only [privOfWaveState, BvWavePriv.mk.injEq] at hp
    obtain ⟨rfl, rfl, rfl, rfl⟩ := hp
    have hk' : k₁ = k₂ := hk
    subst hk'
    exact dep _ _ _ _ _ _ _ _ _ hL hH

private theorem instrOp_local_of_not_touchesMem {W : Nat} (ins : Cdna3Instr)
    (h : instrTouchesMem ins = false) : (instrOp (W := W) ins).Local where
  kernarg v := execBvInstr_kernarg ins v
  lds_frame v a _ := congrFun (execBvInstr_lds_of_not_touchesMem ins v h) a
  hbm_frame v a _ := congrFun (execBvInstr_hbm_of_not_touchesMem ins v h) a
  dep v₁ v₂ hp hk _ _ := by
    have hfp : (instrOp (W := W) ins).fp (privOfWaveState v₁) = MemFp.empty :=
      instrFp_of_not_touchesMem ins _ h
    refine ⟨execBvInstr_priv_of_not_touchesMem ins v₁ v₂ h hp hk, ?_, ?_⟩
    · intro a ha
      rw [hfp] at ha
      exact False.elim ha
    · intro a ha
      rw [hfp] at ha
      exact False.elim ha

private theorem instrOp_local_dsRead {W : Nat} (width : GWidth) (vdst : GRegSpan)
    (addr offset : Nat) : (instrOp (W := W) (.dsRead width vdst addr offset)).Local := by
  refine WaveOp.Local.of_mk _ (fun v => execBvInstr_kernarg _ v)
    (fun v a _ => congrFun (bvWriteSpanDwords_lds _ _ _ _) a)
    (fun v a _ => congrFun (bvWriteSpanDwords_hbm _ _ _ _) a) ?_
  intro H₁ H₂ L₁ L₂ k s vg ag c hL _
  refine ⟨?_, fun _ h => False.elim h, fun _ h => False.elim h⟩
  exact bvWriteSpanDwords_priv_congr_mk (fun l d hd =>
    hL _ ((instrFp_dsRead_ldsR width vdst addr offset ⟨s, vg, ag, c⟩ _).mpr ⟨l, d, hd, rfl⟩))

private theorem instrOp_local_dsWrite {W : Nat} (width : GWidth) (addr : Nat) (src : GRegSpan)
    (offset : Nat) : (instrOp (W := W) (.dsWrite width addr src offset)).Local := by
  refine WaveOp.Local.of_mk _ (fun v => execBvInstr_kernarg _ v) ?_ (fun v a _ => rfl) ?_
  · intro v a ha
    refine bvWriteLanesNatWidth_outside width v.lds _ _ (fun l d hd heq => ha ?_)
    exact (instrFp_dsWrite_ldsW width addr src offset (privOfWaveState v) a).mpr
      ⟨l, d, hd, heq.symm⟩
  · intro H₁ H₂ L₁ L₂ k s vg ag c _ _
    refine ⟨rfl, ?_, fun _ h => False.elim h⟩
    intro a ha
    obtain ⟨l, d, hd, rfl⟩ := (instrFp_dsWrite_ldsW width addr src offset ⟨s, vg, ag, c⟩ a).mp ha
    exact bvWriteLanesNatWidth_congr_at width L₁ L₂ _ _ _ _ (fun _ _ _ => rfl)
      (Or.inr ⟨l, d, hd, rfl⟩)

private theorem instrOp_local_globalLoad {W : Nat} (width : GWidth) (vdst : GRegSpan)
    (vaddr saddr offset : Nat) :
    (instrOp (W := W) (.globalLoad width vdst vaddr saddr offset)).Local := by
  refine WaveOp.Local.of_mk _ (fun v => execBvInstr_kernarg _ v)
    (fun v a _ => congrFun (bvWriteSpanDwords_lds _ _ _ _) a)
    (fun v a _ => congrFun (bvWriteSpanDwords_hbm _ _ _ _) a) ?_
  intro H₁ H₂ L₁ L₂ k s vg ag c _ hH
  refine ⟨?_, fun _ h => False.elim h, fun _ h => False.elim h⟩
  exact bvWriteSpanDwords_priv_congr_mk (fun l d hd =>
    hH _ ((instrFp_globalLoad_hbmR width vdst vaddr saddr offset ⟨s, vg, ag, c⟩ _).mpr
      ⟨l, d, hd, rfl⟩))

private theorem instrOp_local_globalStore {W : Nat} (width : GWidth) (vsrc : GRegSpan)
    (vaddr saddr offset : Nat) :
    (instrOp (W := W) (.globalStore width vsrc vaddr saddr offset)).Local := by
  refine WaveOp.Local.of_mk _ (fun v => execBvInstr_kernarg _ v) (fun v a _ => rfl) ?_ ?_
  · intro v a ha
    refine bvWriteLanesWidth_outside width v.hbm _ _ (fun l d hd heq => ha ?_)
    exact (instrFp_globalStore_hbmW width vsrc vaddr saddr offset (privOfWaveState v) a).mpr
      ⟨l, d, hd, heq.symm⟩
  · intro H₁ H₂ L₁ L₂ k s vg ag c _ _
    refine ⟨rfl, fun _ h => False.elim h, ?_⟩
    intro a ha
    obtain ⟨l, d, hd, rfl⟩ :=
      (instrFp_globalStore_hbmW width vsrc vaddr saddr offset ⟨s, vg, ag, c⟩ a).mp ha
    exact bvWriteLanesWidth_congr_at width H₁ H₂ _ _ _ _ (fun _ _ _ => rfl)
      (Or.inr ⟨l, d, hd, rfl⟩)

private theorem instrOp_local_bufferLoad {W : Nat} (width : GWidth) (vdata : GRegSpan)
    (vaddr srsrc soffset : Nat) :
    (instrOp (W := W) (.bufferLoad width vdata vaddr srsrc soffset)).Local := by
  refine WaveOp.Local.of_mk _ (fun v => execBvInstr_kernarg _ v)
    (fun v a _ => congrFun (bvWriteSpanDwords_lds _ _ _ _) a)
    (fun v a _ => congrFun (bvWriteSpanDwords_hbm _ _ _ _) a) ?_
  intro H₁ H₂ L₁ L₂ k s vg ag c _ hH
  refine ⟨?_, fun _ h => False.elim h, fun _ h => False.elim h⟩
  exact bvWriteSpanDwords_priv_congr_mk (fun l d hd =>
    hH _ ((instrFp_bufferLoad_hbmR width vdata vaddr srsrc soffset ⟨s, vg, ag, c⟩ _).mpr
      ⟨l, d, hd, rfl⟩))

private theorem instrOp_local_bufferStore {W : Nat} (width : GWidth) (vdata : GRegSpan)
    (vaddr srsrc soffset : Nat) :
    (instrOp (W := W) (.bufferStore width vdata vaddr srsrc soffset)).Local := by
  refine WaveOp.Local.of_mk _ (fun v => execBvInstr_kernarg _ v) (fun v a _ => rfl) ?_ ?_
  · intro v a ha
    refine bvWriteLanesWidth_outside width v.hbm _ _ (fun l d hd heq => ha ?_)
    exact (instrFp_bufferStore_hbmW width vdata vaddr srsrc soffset (privOfWaveState v) a).mpr
      ⟨l, d, hd, heq.symm⟩
  · intro H₁ H₂ L₁ L₂ k s vg ag c _ _
    refine ⟨rfl, fun _ h => False.elim h, ?_⟩
    intro a ha
    obtain ⟨l, d, hd, rfl⟩ :=
      (instrFp_bufferStore_hbmW width vdata vaddr srsrc soffset ⟨s, vg, ag, c⟩ a).mp ha
    exact bvWriteLanesWidth_congr_at width H₁ H₂ _ _ _ _ (fun _ _ _ => rfl)
      (Or.inr ⟨l, d, hd, rfl⟩)

private theorem instrOp_local_bufferLoadLds {W : Nat} (width : GWidth)
    (vaddr srsrc soffset ldsOff : Nat) :
    (instrOp (W := W) (.bufferLoadLds width vaddr srsrc soffset ldsOff)).Local := by
  refine WaveOp.Local.of_mk _ (fun v => execBvInstr_kernarg _ v) ?_ (fun v a _ => rfl) ?_
  · intro v a ha
    refine bvWriteLanesNatWidth_outside width v.lds _ _ (fun l d hd heq => ha ?_)
    exact (instrFp_bufferLoadLds_ldsW width vaddr srsrc soffset ldsOff (privOfWaveState v) a).mpr
      ⟨l, d, hd, heq.symm⟩
  · intro H₁ H₂ L₁ L₂ k s vg ag c _ hH
    refine ⟨rfl, ?_, fun _ h => False.elim h⟩
    intro a ha
    obtain ⟨l, d, hd, rfl⟩ :=
      (instrFp_bufferLoadLds_ldsW width vaddr srsrc soffset ldsOff ⟨s, vg, ag, c⟩ a).mp ha
    exact bvWriteLanesNatWidth_congr_at width L₁ L₂ _ _ _ _
      (fun l' d' hd' => hH _
        ((instrFp_bufferLoadLds_hbmR width vaddr srsrc soffset ldsOff ⟨s, vg, ag, c⟩ _).mpr
          ⟨l', d', hd', rfl⟩))
      (Or.inr ⟨l, d, hd, rfl⟩)

/-- **Locality of every real instruction.** `execBvInstr ins` never changes the kernel arguments,
changes `lds`/`hbm` only at the addresses in the write sets of `instrFp ins`, and its new private
registers and the values it writes depend only on the old private registers, the kernel arguments,
and `lds`/`hbm` at the addresses in the read sets of `instrFp ins`. -/
theorem instrOp_local {W : Nat} (ins : Cdna3Instr) : (instrOp (W := W) ins).Local := by
  cases ins with
  | bufferLoad width vdata vaddr srsrc soffset =>
      exact instrOp_local_bufferLoad width vdata vaddr srsrc soffset
  | bufferLoadLds width vaddr srsrc soffset ldsOff =>
      exact instrOp_local_bufferLoadLds width vaddr srsrc soffset ldsOff
  | bufferStore width vdata vaddr srsrc soffset =>
      exact instrOp_local_bufferStore width vdata vaddr srsrc soffset
  | globalLoad width vdst vaddr saddr offset =>
      exact instrOp_local_globalLoad width vdst vaddr saddr offset
  | globalStore width vsrc vaddr saddr offset =>
      exact instrOp_local_globalStore width vsrc vaddr saddr offset
  | dsRead width vdst addr offset => exact instrOp_local_dsRead width vdst addr offset
  | dsWrite width addr src offset => exact instrOp_local_dsWrite width addr src offset
  | _ => exact instrOp_local_of_not_touchesMem _ rfl

omit [OpLean.Lang.HwFp] in
/-- Every wave-private pseudo-operation is local. -/
theorem privOp_local {W : Nat} (f : BvWavePriv W → BvWavePriv W) : (privOp f).Local where
  kernarg _ := rfl
  lds_frame _ _ _ := rfl
  hbm_frame _ _ _ := rfl
  dep v₁ v₂ hp _ _ _ := by
    have hstep : ∀ v : BvWaveState W, privOfWaveState ((privOp f).step v) = f (privOfWaveState v) :=
      fun _ => rfl
    refine ⟨?_, fun _ h => False.elim h, fun _ h => False.elim h⟩
    rw [hstep, hstep, hp]

-- ---------------------------------------------------------------------------
-- Register frame lemmas
-- ---------------------------------------------------------------------------

/-- `true` if the instruction may write vector register `r`. -/
def instrWritesVgpr (ins : Cdna3Instr) (r : Nat) : Bool :=
  match ins with
  | .bufferLoad width vdata _ _ _ => spanWritesReg .vgpr vdata width.dwords r
  | .globalLoad width vdst _ _ _ => spanWritesReg .vgpr vdst width.dwords r
  | .dsRead width vdst _ _ => spanWritesReg .vgpr vdst width.dwords r
  | .dsSwizzle vdst _ _ => spanWritesReg .vgpr vdst 1 r
  | .vMfma _ vdst _ _ _ => spanWritesReg .vgpr vdst 1 r
  | .vWmma _ vdst _ _ _ => spanWritesReg .vgpr vdst 8 r
  | .vAlu _ dst _ => spanWritesReg .vgpr dst 1 r
  | .vAluOp _ dst _ => spanWritesReg .vgpr dst 1 r
  | _ => false

/-- `true` if the instruction may write scalar register `s`. -/
def instrWritesSgpr (ins : Cdna3Instr) (s : Nat) : Bool :=
  match ins with
  | .bufferLoad width vdata _ _ _ => spanWritesReg .sgpr vdata width.dwords s
  | .globalLoad width vdst _ _ _ => spanWritesReg .sgpr vdst width.dwords s
  | .dsRead width vdst _ _ => spanWritesReg .sgpr vdst width.dwords s
  | .dsSwizzle vdst _ _ => spanWritesReg .sgpr vdst 1 s
  | .vMfma _ vdst _ _ _ => spanWritesReg .sgpr vdst 1 s
  | .vWmma _ vdst _ _ _ => spanWritesReg .sgpr vdst 8 s
  | .vAlu _ dst _ => spanWritesReg .sgpr dst 1 s
  | .vAluOp _ dst _ => spanWritesReg .sgpr dst 1 s
  | .sLoad count sdst _ _ => decide (sdst ≤ s) && decide (s < sdst + count)
  | .sMovB32 dst _ => s == dst
  | .sMovkI32 dst _ => s == dst
  | .sAddU32 dst _ _ => s == dst
  | .sAddImm1U32 dst _ => s == dst
  | .sAddImmU32 dst _ _ => s == dst
  | .sSubU32 dst _ _ => s == dst
  | .sMulI32 dst _ _ => s == dst
  | .sLshlB32 dst _ _ => s == dst
  | _ => false

/-- An instruction leaves every vector register outside its syntactic write set unchanged. -/
theorem execBvInstr_vgprs_frame {W : Nat} (ins : Cdna3Instr) (v : BvWaveState W) (l : Fin W)
    (r : Nat) (h : instrWritesVgpr ins r = false) :
    (execBvInstr ins v).vgprs l r = v.vgprs l r := by
  cases ins <;> first
    | exact bvWriteSpanDwords_vgprs_frame _ _ _ _ l r h
    | exact bvLoadKernargs_field (fun c => c.vgprs l r) (fun _ _ => rfl) _ _ _ _ _
    | exact execWmma_field (fun c => c.vgprs l r) _
        (fun _ _ => bvWriteSpanDwords_vgprs_frame _ _ _ _ l r h) _ _ _ _
    | rfl

/-- An instruction leaves every scalar register outside its syntactic write set unchanged. -/
theorem execBvInstr_sgprs_frame {W : Nat} (ins : Cdna3Instr) (v : BvWaveState W) (s : Nat)
    (h : instrWritesSgpr ins s = false) : (execBvInstr ins v).sgprs s = v.sgprs s := by
  cases ins <;> first
    | exact bvWriteSpanDwords_sgprs_frame _ _ _ _ s h
    | exact bvLoadKernargs_sgprs_frame _ _ _ _ _ s h
    | exact execWmma_field (fun c => c.sgprs s) _
        (fun _ _ => bvWriteSpanDwords_sgprs_frame _ _ _ _ s h) _ _ _ _
    | exact bvSetIdx_of_ne _ _ (ne_of_beq_false h)
    | rfl

end OpLean.Lang
