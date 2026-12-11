/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.InflightDefs

/-!
# Cross-Barrier Condition: Sufficiency and a CFG Checker (`OpLean.Lang.InflightCross`)

* `crossBarrierSufficient : CrossBarrierSufficient`: the decidable trace condition
  `crossBarrierOk` and same-epoch race freedom `DrfAlongLockstep` give race freedom over flight
  intervals `DrfInflightAlongLockstep`.
* `crossCheck prog`: a decidable check on the compiled CFG, independent of loop trip counts. It
  runs an abstract per-wave bookkeeping `XState` (the three queues of `tagStep`, each entry
  abstracted to one bit, plus a flag "something was pending at the last barrier") over every
  block, from a per-block set of abstract states computed by a fixpoint (`xInv`), and requires
  (i) at every `s_barrier`: no `lgkm`/`vs` entry pending and every pending `vm` entry a plain
  global load, (ii) at every global store: nothing was pending at the last barrier.
  `xCheck prog inv` is the inductiveness check of a candidate invariant `inv`.
* `crossCheck_sound`: if `crossCheck prog = true`, every lock-step walk `σ` of `prog` satisfies
  `crossBarrierOk prog.arch σ`; `crossCheck_drfInflight` combines both results.

Note: (ii) is stronger than "no crossing load still pending at the store": `crossBarrierOk`
(C2) also forbids a global store in the epoch in which a crossing load is retired, after the
retiring `s_waitcnt` (another wave may still be before its own `s_waitcnt`), so the flag is reset
only at a barrier with nothing pending.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU


variable [OpLean.Lang.HwFp]

/-! ## 1. Epochs -/

theorem cfgItem_isBarrier {W : Nat} (i : Cdna3Instr) :
    (cfgItem (W := W) i).isBarrier = (i == .sBarrier) := by
  cases i <;> rfl

/-- `instrEpochOf` agrees with `MProg.epochOf` on the trace `σ.map cfgItem`. -/
theorem instrEpochOf_eq_epochOf {W : Nat} (σ : List Cdna3Instr) (k : Nat) :
    instrEpochOf σ k = MProg.epochOf (σ.map (cfgItem (W := W))) k := by
  unfold instrEpochOf MProg.epochOf
  rw [← List.map_take, List.filter_map, List.length_map]
  congr 1
  apply List.filter_congr
  intro x _
  simp [Function.comp, cfgItem_isBarrier]

omit [OpLean.Lang.HwFp] in
theorem instrEpochOf_succ (σ : List Cdna3Instr) (j : Nat) :
    instrEpochOf σ (j + 1) = instrEpochOf σ j + if σ[j]? = some .sBarrier then 1 else 0 := by
  unfold instrEpochOf
  rw [List.take_add_one,List.filter_append, List.length_append]
  cases h : σ[j]? with
  | none => simp
  | some i =>
      by_cases hi : i = .sBarrier
      · subst hi; simp
      · simp [hi]

omit [OpLean.Lang.HwFp] in
theorem instrEpochOf_mono (σ : List Cdna3Instr) {j j' : Nat} (h : j ≤ j') :
    instrEpochOf σ j ≤ instrEpochOf σ j' := by
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih => rw [instrEpochOf_succ]; omega

omit [OpLean.Lang.HwFp] in
theorem instrEpochOf_lt_of_barrier (σ : List Cdna3Instr) {b j : Nat}
    (hb : σ[b]? = some .sBarrier) (h : b < j) : instrEpochOf σ b < instrEpochOf σ j := by
  have h1 := instrEpochOf_succ σ b
  simp only [hb, ite_true] at h1
  have h2 := instrEpochOf_mono σ (show b + 1 ≤ j from h)
  omega

omit [OpLean.Lang.HwFp] in
/-- If the epoch grows between `k` and `s`, the last barrier before `s` lies in `[k, s)`. -/
theorem exists_last_barrier (σ : List Cdna3Instr) {k : Nat} :
    ∀ s, instrEpochOf σ k < instrEpochOf σ s →
      ∃ b, k ≤ b ∧ b < s ∧ σ[b]? = some .sBarrier ∧ instrEpochOf σ (b + 1) = instrEpochOf σ s
  | 0, h => by simp [instrEpochOf] at h
  | s + 1, h => by
      by_cases hb : σ[s]? = some .sBarrier
      · refine ⟨s, Nat.le_of_not_lt fun hks => ?_, Nat.lt_succ_self s, hb, rfl⟩
        have := instrEpochOf_mono σ (show s + 1 ≤ k by omega)
        omega
      · have he : instrEpochOf σ (s + 1) = instrEpochOf σ s := by
          simp [instrEpochOf_succ, hb]
        obtain ⟨b, h1, h2, h3, h4⟩ := exists_last_barrier σ (k := k) s (by omega)
        exact ⟨b, h1, by omega, h3, by omega⟩

/-! ## 2. `CrossBarrierSufficient` -/

omit [OpLean.Lang.HwFp] in
theorem isPlainGlobalLoad_fp {W : Nat} {i : Cdna3Instr} (h : isPlainGlobalLoad i = true)
    (p : BvWavePriv W) (a : Nat) (x : BitVec 64) :
    ¬ (instrFp i p).ldsR a ∧ ¬ (instrFp i p).ldsW a ∧ ¬ (instrFp i p).hbmW x := by
  cases i <;> simp_all [isPlainGlobalLoad, instrFp, MemFp.empty]

omit [OpLean.Lang.HwFp] in
theorem isGlobalStore_of_hbmW {W : Nat} {i : Cdna3Instr} {p : BvWavePriv W} {x : BitVec 64}
    (h : (instrFp i p).hbmW x) : isGlobalStore i = true := by
  cases i <;> simp_all [instrFp, MemFp.empty, isGlobalStore]

omit [OpLean.Lang.HwFp] in
theorem isGlobalStore_of_plain {i : Cdna3Instr} (h : isPlainGlobalLoad i = true) :
    isGlobalStore i = false := by
  cases i <;> simp_all [isPlainGlobalLoad, isGlobalStore]

omit [OpLean.Lang.HwFp] in
theorem conflict_plain_left {W : Nat} {i : Cdna3Instr} (h : isPlainGlobalLoad i = true)
    (p : BvWavePriv W) {b : MemFp} (hc : MemFp.Conflict (instrFp i p) b) : ∃ x, b.hbmW x := by
  rcases hc with ⟨x, hw, _⟩ | ⟨x, _, hr⟩ | ⟨x, hw, _⟩ | ⟨x, hw, _⟩
  · exact absurd hw (isPlainGlobalLoad_fp h p x 0).2.1
  · exact absurd hr (isPlainGlobalLoad_fp h p x 0).1
  · exact absurd hw (isPlainGlobalLoad_fp h p 0 x).2.2
  · exact ⟨x, hw⟩

omit [OpLean.Lang.HwFp] in
theorem conflict_plain_right {W : Nat} {i : Cdna3Instr} (h : isPlainGlobalLoad i = true)
    (p : BvWavePriv W) {a : MemFp} (hc : MemFp.Conflict a (instrFp i p)) : ∃ x, a.hbmW x := by
  rcases hc with ⟨x, _, hr⟩ | ⟨x, hw, _⟩ | ⟨x, hw, _⟩ | ⟨x, hw, _⟩
  · rcases hr with hr | hr
    · exact absurd hr (isPlainGlobalLoad_fp h p x 0).1
    · exact absurd hr (isPlainGlobalLoad_fp h p x 0).2.1
  · exact absurd hw (isPlainGlobalLoad_fp h p x 0).2.1
  · exact ⟨x, hw⟩
  · exact absurd hw (isPlainGlobalLoad_fp h p 0 x).2.2

omit [OpLean.Lang.HwFp] in
theorem instrFp_sBarrier {W : Nat} (p : BvWavePriv W) : instrFp .sBarrier p = MemFp.empty := rfl

omit [OpLean.Lang.HwFp] in
theorem not_conflict_empty_left (b : MemFp) : ¬ MemFp.Conflict MemFp.empty b := by
  simp [MemFp.Conflict, MemFp.empty]

omit [OpLean.Lang.HwFp] in
theorem not_conflict_empty_right (a : MemFp) : ¬ MemFp.Conflict a MemFp.empty := by
  simp [MemFp.Conflict, MemFp.empty]

theorem cfgItem_eq_op {W : Nat} {ins : Cdna3Instr} (h : ins ≠ .sBarrier) :
    cfgItem (W := W) ins = .op (instrOp ins) := by
  cases ins <;> first | rfl | exact absurd rfl h

/-- Same-epoch instructions of distinct waves do not conflict (`DrfAlongLockstep`). -/
theorem drf_noConflict {NW W : Nat} {σ : List Cdna3Instr} {st₀ : BvWorkgroupState NW W}
    (hdrf : DrfAlongLockstep (σ.map (cfgItem (W := W))) st₀) {k₁ k₂ : Nat} {i₁ i₂ : Cdna3Instr}
    {u₁ u₂ : Fin NW} (h₁ : σ[k₁]? = some i₁) (h₂ : σ[k₂]? = some i₂)
    (he : instrEpochOf σ k₁ = instrEpochOf σ k₂) (hu : u₁ ≠ u₂) :
    ¬ MemFp.Conflict
        (instrFp i₁ ((MProg.lockAt (σ.map (cfgItem (W := W))) st₀ k₁).waves u₁))
        (instrFp i₂ ((MProg.lockAt (σ.map (cfgItem (W := W))) st₀ k₂).waves u₂)) := by
  by_cases hb₁ : i₁ = .sBarrier
  · subst hb₁; rw [instrFp_sBarrier]; exact not_conflict_empty_left _
  by_cases hb₂ : i₂ = .sBarrier
  · subst hb₂; rw [instrFp_sBarrier]; exact not_conflict_empty_right _
  have g₁ : (σ.map (cfgItem (W := W)))[k₁]? = some (.op (instrOp i₁)) := by
    rw [List.getElem?_map, h₁, Option.map_some, cfgItem_eq_op hb₁]
  have g₂ : (σ.map (cfgItem (W := W)))[k₂]? = some (.op (instrOp i₂)) := by
    rw [List.getElem?_map, h₂, Option.map_some, cfgItem_eq_op hb₂]
  rw [instrEpochOf_eq_epochOf (W := W), instrEpochOf_eq_epochOf (W := W) σ k₂] at he
  have A := hdrf k₁ k₂ _ _ u₁ u₂ g₁ g₂ he hu
  have B := hdrf k₂ k₁ _ _ u₂ u₁ g₂ g₁ he.symm (Ne.symm hu)
  simp only [instrOp] at A B
  rintro (⟨x, hw, hr⟩ | ⟨x, hw, hr⟩ | ⟨x, hw, hr⟩ | ⟨x, hw, hr⟩)
  · exact A.1 x hw hr
  · exact B.1 x hw (Or.inl hr)
  · exact A.2 x hw hr
  · exact B.2 x hw (Or.inl hr)

omit [OpLean.Lang.HwFp] in
/-- What `crossBarrierOk` says about one crossing instruction. -/
theorem crossBarrierOk_spec {arch : String} {σ : List Cdna3Instr}
    (hok : crossBarrierOk arch σ = true) {k : Nat} {i : Cdna3Instr} (hi : σ[k]? = some i)
    (hlt : instrEpochOf σ k < instrEpochOf σ (flightEnd arch σ k)) :
    isPlainGlobalLoad i = true ∧
      ∀ s j, σ[s]? = some j → isGlobalStore j = true →
        ¬ (instrEpochOf σ k < instrEpochOf σ s ∧
           instrEpochOf σ s ≤ instrEpochOf σ (flightEnd arch σ k)) := by
  obtain ⟨hk, _⟩ := List.getElem?_eq_some_iff.1 hi
  unfold crossBarrierOk at hok
  simp only [List.all_eq_true, List.mem_range] at hok
  have h := hok k hk
  simp only [hlt, ite_true, hi, Bool.and_eq_true, List.all_eq_true, List.mem_range] at h
  refine ⟨h.1, fun s j hj hst hc => ?_⟩
  obtain ⟨hs, _⟩ := List.getElem?_eq_some_iff.1 hj
  have := h.2 s hs
  simp [hj, hst, hc.1, hc.2] at this

/-- **`CrossBarrierSufficient`.** -/
theorem crossBarrierSufficient : CrossBarrierSufficient := by
  intro NW W arch σ st₀ hok hdrf k₁ k₂ i₁ i₂ u₁ u₂ h₁ h₂ hu he₁ he₂
  by_cases c₁ : instrEpochOf σ k₁ < instrEpochOf σ (flightEnd arch σ k₁)
  · obtain ⟨hp₁, hs₁⟩ := crossBarrierOk_spec hok h₁ c₁
    intro hc
    obtain ⟨x, hx⟩ := conflict_plain_left hp₁ _ hc
    have hst₂ := isGlobalStore_of_hbmW hx
    have c₂ : ¬ instrEpochOf σ k₂ < instrEpochOf σ (flightEnd arch σ k₂) := fun c => by
      have := isGlobalStore_of_plain (crossBarrierOk_spec hok h₂ c).1
      rw [this] at hst₂; exact Bool.false_ne_true hst₂
    rcases Nat.lt_or_ge (instrEpochOf σ k₁) (instrEpochOf σ k₂) with hlt | hge
    · exact hs₁ k₂ i₂ h₂ hst₂ ⟨hlt, he₂⟩
    · exact drf_noConflict hdrf h₁ h₂ (by omega) hu hc
  · by_cases c₂ : instrEpochOf σ k₂ < instrEpochOf σ (flightEnd arch σ k₂)
    · obtain ⟨hp₂, hs₂⟩ := crossBarrierOk_spec hok h₂ c₂
      intro hc
      obtain ⟨x, hx⟩ := conflict_plain_right hp₂ _ hc
      have hst₁ := isGlobalStore_of_hbmW hx
      rcases Nat.lt_or_ge (instrEpochOf σ k₂) (instrEpochOf σ k₁) with hlt | hge
      · exact hs₂ k₁ i₁ h₁ hst₁ ⟨hlt, he₁⟩
      · exact drf_noConflict hdrf h₁ h₂ (by omega) hu hc
    · exact drf_noConflict hdrf h₁ h₂ (by omega) hu

/-! ## 3. The tag bookkeeping along a trace -/

/-- Some entry of `t` carries tag `k`. -/
def HasTag (t : TagQueues) (k : Nat) : Prop := ∃ e ∈ t.all, e.idx = k

omit [OpLean.Lang.HwFp] in
theorem tagBefore_zero (arch : String) (t : TagQueues) (j₀ : Nat) (σ : List Cdna3Instr) :
    tagBefore arch t j₀ σ 0 = t := by
  cases σ <;> rfl

omit [OpLean.Lang.HwFp] in
theorem tagBefore_succ (arch : String) :
    ∀ (σ : List Cdna3Instr) (t : TagQueues) (j₀ i : Nat) (hi : i < σ.length),
      tagBefore arch t j₀ σ (i + 1) = tagStep arch (tagBefore arch t j₀ σ i) (j₀ + i) σ[i]
  | [], _, _, _, hi => absurd hi (Nat.not_lt_zero _)
  | ins :: rest, t, j₀, 0, _ => by
      simp only [tagBefore, tagBefore_zero, Nat.add_zero, List.getElem_cons_zero]
  | ins :: rest, t, j₀, i + 1, hi => by
      simp only [tagBefore, List.getElem_cons_succ]
      rw [tagBefore_succ arch rest _ (j₀ + 1) i (by simp at hi; omega)]
      congr 1
      omega

omit [OpLean.Lang.HwFp] in
theorem mem_removedTags {b a : TagQueues} {k : Nat} :
    k ∈ removedTags b a ↔ HasTag b k ∧ ¬ HasTag a k := by
  unfold removedTags HasTag
  simp only [List.mem_filterMap, Option.ite_none_left_eq_some, List.any_eq_true, beq_iff_eq,
    Option.some.injEq]
  constructor
  · rintro ⟨e, he, hn, rfl⟩
    exact ⟨⟨e, he, rfl⟩, fun ⟨e', he', h'⟩ => hn ⟨e', he', h'⟩⟩
  · rintro ⟨⟨e, he, rfl⟩, hn⟩
    exact ⟨e, he, fun ⟨e', he', h'⟩ => hn ⟨e', he', h'⟩, rfl⟩

omit [OpLean.Lang.HwFp] in
theorem mem_flightEndsAux (arch : String) :
    ∀ (σ : List Cdna3Instr) (t : TagQueues) (j₀ k j : Nat),
      (k, j) ∈ flightEndsAux arch t j₀ σ ↔
        ∃ i, i < σ.length ∧ j = j₀ + i ∧
          k ∈ removedTags (tagBefore arch t j₀ σ i) (tagBefore arch t j₀ σ (i + 1))
  | [], t, j₀, k, j => by simp [flightEndsAux]
  | ins :: rest, t, j₀, k, j => by
      simp only [flightEndsAux, List.mem_append, List.mem_map, Prod.mk.injEq]
      rw [mem_flightEndsAux arch rest]
      constructor
      · rintro (⟨k', hk', rfl, rfl⟩ | ⟨i, hi, rfl, hk⟩)
        · refine ⟨0, by simp, by simp, ?_⟩
          simpa [tagBefore, tagBefore_zero] using hk'
        · refine ⟨i + 1, by simp; omega, by omega, ?_⟩
          simpa [tagBefore] using hk
      · rintro ⟨i, hi, rfl, hk⟩
        cases i with
        | zero =>
            left
            exact ⟨k, by simpa [tagBefore, tagBefore_zero] using hk, rfl, by simp⟩
        | succ i =>
            right
            exact ⟨i, by simp at hi; omega, by omega, by simpa [tagBefore] using hk⟩

omit [OpLean.Lang.HwFp] in
theorem mem_tagWaitLgkm {k : Nat} {q : List TagEntry} {e : TagEntry}
    (h : e ∈ tagWaitLgkm k q) : e ∈ q := by
  unfold tagWaitLgkm at h
  split at h
  · simp at h
  · split at h
    · exact h
    · exact List.mem_of_mem_drop h

omit [OpLean.Lang.HwFp] in
theorem tagStep_sub {arch : String} {t : TagQueues} {j : Nat} {ins : Cdna3Instr} {e : TagEntry}
    (h : e ∈ (tagStep arch t j ins).all) :
    e ∈ t.all ∨ (e = ⟨j, ins⟩ ∧ (hwQueue? arch ins).isSome) := by
  unfold tagStep at h
  split at h
  · left
    simp only [TagQueues.all, List.mem_append] at h ⊢
    rcases h with (h | h) | h
    · exact Or.inl (Or.inl (List.mem_of_mem_drop h))
    · exact Or.inl (Or.inr (mem_tagWaitLgkm h))
    · exact Or.inr h
  · left
    simp only [TagQueues.all, List.mem_append] at h ⊢
    rcases h with (h | h) | h
    · exact Or.inl (Or.inl h)
    · exact Or.inl (Or.inr h)
    · exact Or.inr (List.mem_of_mem_drop h)
  · rename_i hq
    split at h <;> rename_i hq'
    all_goals simp only [TagQueues.all, List.mem_append, List.mem_singleton] at h ⊢
    all_goals simp only [hq', Option.isSome_some, and_true]
    · rcases h with ((h | h) | h) | h <;> simp [h]
    · rcases h with (h | h | h) | h <;> simp [h]
    · rcases h with (h | h) | h | h <;> simp [h]
    · exact Or.inl h

omit [OpLean.Lang.HwFp] in
theorem tagStep_push {arch : String} {t : TagQueues} {j : Nat} {ins : Cdna3Instr}
    (h : (hwQueue? arch ins).isSome) : (⟨j, ins⟩ : TagEntry) ∈ (tagStep arch t j ins).all := by
  unfold tagStep
  split
  · simp [hwQueue?] at h
  · simp [hwQueue?] at h
  · cases hq : hwQueue? arch ins with
    | none => rw [hq] at h; simp at h
    | some q => cases q <;> simp [TagQueues.all]

section Trace

variable (arch : String) (σ : List Cdna3Instr)

/-- Tag state before index `j` of `σ`. -/
abbrev tq (j : Nat) : TagQueues := tagBefore arch {} 0 σ j

omit [OpLean.Lang.HwFp] in
theorem tq_succ {j : Nat} (hj : j < σ.length) :
    tq arch σ (j + 1) = tagStep arch (tq arch σ j) j σ[j] := by
  simp only [tq]
  rw [tagBefore_succ arch σ {} 0 j hj, Nat.zero_add]

omit [OpLean.Lang.HwFp] in
/-- Every tagged entry was issued earlier, by the instruction at its tag, a memory instruction. -/
theorem tq_entry : ∀ j, j ≤ σ.length → ∀ e ∈ (tq arch σ j).all,
    e.idx < j ∧ σ[e.idx]? = some e.ins ∧ (hwQueue? arch e.ins).isSome
  | 0, _, e, he => by simp [tq, tagBefore_zero, TagQueues.all] at he
  | j + 1, hj, e, he => by
      rw [tq_succ arch σ (by omega)] at he
      rcases tagStep_sub he with he | ⟨rfl, hq⟩
      · obtain ⟨h1, h2, h3⟩ := tq_entry j (by omega) e he
        exact ⟨by omega, h2, h3⟩
      · exact ⟨Nat.lt_succ_self j, List.getElem?_eq_getElem _, hq⟩

omit [OpLean.Lang.HwFp] in
/-- Entries older than `b` are only removed, never added, after `b`. -/
theorem tq_mono {b : Nat} : ∀ j, b ≤ j → j ≤ σ.length → ∀ e ∈ (tq arch σ j).all, e.idx < b →
    e ∈ (tq arch σ b).all := by
  intro j hbj
  induction hbj with
  | refl => intro _ e he _; exact he
  | @step j hbj ih =>
      intro hj e he hlt
      rw [tq_succ arch σ (by omega)] at he
      have hbj' : b ≤ j := hbj
      rcases tagStep_sub he with he | ⟨he', _⟩
      · exact ih (by omega) e he hlt
      · rw [he'] at hlt; simp only at hlt; omega

omit [OpLean.Lang.HwFp] in
/-- The flight end of `k`: `k` itself, the step removing tag `k`, or `σ.length` for a memory
instruction whose tag is never removed. -/
theorem flightEnd_cases (k : Nat) :
    flightEnd arch σ k = k ∨
    (flightEnd arch σ k < σ.length ∧ HasTag (tq arch σ (flightEnd arch σ k)) k ∧
      ¬ HasTag (tq arch σ (flightEnd arch σ k + 1)) k) ∨
    (flightEnd arch σ k = σ.length ∧ (∃ i, σ[k]? = some i ∧ (hwQueue? arch i).isSome) ∧
      ∀ j, j < σ.length → HasTag (tq arch σ j) k → HasTag (tq arch σ (j + 1)) k) := by
  unfold flightEnd
  cases hf : List.find? (fun x => x.1 == k) (flightEndsAux arch {} 0 σ) with
  | none =>
      simp only
      split
      · rename_i hs
        right; right
        refine ⟨rfl, ?_, ?_⟩
        · cases hk : σ[k]? with
          | none => rw [hk] at hs; simp at hs
          | some i => rw [hk] at hs; exact ⟨i, rfl, by simpa using hs⟩
        · intro j hj h1
          refine Classical.byContradiction fun h2 => ?_
          have hm : (k, j) ∈ flightEndsAux arch {} 0 σ :=
            (mem_flightEndsAux arch σ {} 0 k j).2
              ⟨j, hj, by omega, mem_removedTags.2 ⟨h1, h2⟩⟩
          have := List.find?_eq_none.1 hf _ hm
          simp at this
      · left; rfl
  | some x =>
      simp only
      right; left
      have hm := List.mem_of_find?_eq_some hf
      have hp := List.find?_some hf
      simp only [beq_iff_eq] at hp
      obtain ⟨x1, x2⟩ := x
      simp only at hp
      subst hp
      obtain ⟨i, hi, rfl, hr⟩ := (mem_flightEndsAux arch σ {} 0 x1 x2).1 hm
      simp only [Nat.zero_add] at hr ⊢
      exact ⟨hi, (mem_removedTags.1 hr).1, (mem_removedTags.1 hr).2⟩

omit [OpLean.Lang.HwFp] in
/-- An instruction is pending at every barrier inside its flight interval. -/
theorem pending_at_barrier {k b : Nat} (hkb : k ≤ b) (hbF : b < flightEnd arch σ k)
    (hb : σ[b]? = some .sBarrier) :
    ∃ e ∈ (tq arch σ b).all, e.idx = k ∧ σ[k]? = some e.ins := by
  have hbn : b < σ.length := (List.getElem?_eq_some_iff.1 hb).1
  rcases flightEnd_cases arch σ k with hF | ⟨hFn, ⟨e, he, hek⟩, _⟩ | ⟨hF, ⟨i, hi, hq⟩, hstay⟩
  · omega
  · obtain ⟨h1, h2, h3⟩ := tq_entry arch σ _ (by omega) e he
    rw [hek] at h2
    have hkb' : k < b := by
      rcases Nat.lt_or_eq_of_le hkb with h | h
      · exact h
      · subst h; rw [hb] at h2; rw [← Option.some.inj h2] at h3; simp [hwQueue?] at h3
    exact ⟨e, tq_mono arch σ _ (Nat.le_of_lt hbF) (by omega) e he (by omega), hek, h2⟩
  · have hkn : k < σ.length := (List.getElem?_eq_some_iff.1 hi).1
    have hkb' : k < b := by
      rcases Nat.lt_or_eq_of_le hkb with h | h
      · exact h
      · subst h; rw [hb] at hi; rw [← Option.some.inj hi] at hq; simp [hwQueue?] at hq
    have base : HasTag (tq arch σ (k + 1)) k := by
      rw [tq_succ arch σ hkn]
      refine ⟨⟨k, σ[k]⟩, tagStep_push ?_, rfl⟩
      rw [List.getElem?_eq_getElem hkn] at hi; cases hi; exact hq
    have hall : ∀ j, k + 1 ≤ j → j ≤ σ.length → HasTag (tq arch σ j) k := by
      intro j hj
      induction hj with
      | refl => intro _; exact base
      | @step j _ ih => intro hjn; exact hstay j (by omega) (ih (by omega))
    obtain ⟨e, he, hek⟩ := hall b (by omega) (by omega)
    obtain ⟨_, h2, _⟩ := tq_entry arch σ b (by omega) e he
    rw [hek] at h2
    exact ⟨e, he, hek, h2⟩

end Trace

/-! ## 4. The abstract checker -/

/-- Abstract per-wave bookkeeping: the `vm` queue (oldest first; `true` = plain global load), the
`lgkm` queue (`true` = SMEM), the length of the `vs` queue, and whether something was pending at
the last barrier. -/
structure XState where
  vm : List Bool
  lgkm : List Bool
  vs : Nat
  dirty : Bool
  deriving DecidableEq, Repr

def XState.init : XState := ⟨[], [], 0, false⟩

def xWaitLgkm (k : Nat) (q : List Bool) : List Bool :=
  if k == 0 then [] else if q.any id then q else q.drop (q.length - k)

def isBarrierInstr : Cdna3Instr → Bool
  | .sBarrier => true
  | _ => false

/-- Queue part of the abstract step (mirrors `tagStep`). -/
def xQStep (arch : String) (x : XState) (ins : Cdna3Instr) : XState :=
  match ins with
  | .sWaitcnt vm lgkm =>
      { x with vm := x.vm.drop (x.vm.length - vm), lgkm := xWaitLgkm lgkm x.lgkm }
  | .sWaitcntVscnt n => { x with vs := x.vs - (x.vs - n) }
  | _ =>
      match hwQueue? arch ins with
      | some .vm => { x with vm := x.vm ++ [isPlainGlobalLoad ins] }
      | some .lgkm => { x with lgkm := x.lgkm ++ [isSmemInstr ins] }
      | some .vs => { x with vs := x.vs + 1 }
      | none => x

/-- Abstract step: queues as `tagStep`; at a barrier the flag records whether `vm` is nonempty. -/
def xStep (arch : String) (x : XState) (ins : Cdna3Instr) : XState :=
  { xQStep arch x ins with dirty := if isBarrierInstr ins then !x.vm.isEmpty else x.dirty }

/-- The per-instruction requirement: at a barrier only plain global loads are pending (in `vm`);
a global store is allowed only if nothing was pending at the last barrier. -/
def xOk (x : XState) (ins : Cdna3Instr) : Bool :=
  (!isBarrierInstr ins || (x.lgkm.isEmpty && x.vs == 0 && x.vm.all id)) &&
  (!isGlobalStore ins || !x.dirty)

/-- Check a block (suffix) from abstract state `x`: every instruction satisfies `xOk`, and at
every branch the state after it belongs to the invariant of the target block. -/
def xBlockOk (arch : String) (inv : List (List XState)) : XState → List Cdna3Instr → Bool
  | _, [] => true
  | x, ins :: rest =>
      xOk x ins &&
      (match ctrlTarget? ins with
       | some t => (inv.getD t []).contains (xStep arch x ins)
       | none => true) &&
      xBlockOk arch inv (xStep arch x ins) rest

/-- Inductiveness of a candidate invariant `inv` (a list of abstract states per block). -/
def xCheck (prog : Cdna3Program) (inv : List (List XState)) : Bool :=
  (inv.getD 0 []).contains XState.init &&
  (List.range prog.blocks.length).all fun b =>
    match prog.blocks[b]? with
    | some blk => (inv.getD b []).all fun x => xBlockOk prog.arch inv x blk.instrs
    | none => true

/-- States flowing out of a block (suffix) along its branches. -/
def xFlow (arch : String) : XState → List Cdna3Instr → List (Nat × XState)
  | _, [] => []
  | x, ins :: rest =>
      (match ctrlTarget? ins with
       | some t => [(t, xStep arch x ins)]
       | none => []) ++ xFlow arch (xStep arch x ins) rest

def xAddAt (inv : List (List XState)) (p : Nat × XState) : List (List XState) :=
  inv.modify p.1 (fun l => if l.contains p.2 then l else l ++ [p.2])

def xIterBlock (arch : String) (inv : List (List XState)) (blk : Cdna3Block) (b : Nat) :
    List (List XState) :=
  (inv.getD b []).foldl (fun acc x => (xFlow arch x blk.instrs).foldl xAddAt acc) inv

def xIter (prog : Cdna3Program) (inv : List (List XState)) : List (List XState) :=
  prog.blocks.zipIdx.foldl (fun acc p => xIterBlock prog.arch acc p.1 p.2) inv

def xFix (prog : Cdna3Program) : Nat → List (List XState) → List (List XState)
  | 0, inv => inv
  | n + 1, inv => let inv' := xIter prog inv; if inv' == inv then inv else xFix prog n inv'

/-- Fuel of the state-set fixpoint: the number of blocks plus two. In a pass over the blocks in
order a state follows every forward edge and only a backward edge defers it to the next pass, so a
state reached along a path that crosses `k` backward edges is present after `k + 1` passes
(Kam–Ullman); a simple path crosses at most one backward edge per block (the compiled programs end
a block with at most one backward branch), and one more pass confirms the fixed point. States that
only appear after a loop has been traversed again (queue contents growing around a loop without
waits) are not covered; for them no fuel suffices. The candidate is untrusted: `xCheck` validates
it, and an accepted candidate is a fixed point of `xIter` (`xIter_eq_of_xCheck`), so any larger
fuel returns the same candidate, and running out of fuel only makes `crossCheck` fail
(incompleteness; `crossOk` then tries `crossCheckK`). The measure uses only the block count: a
measure that also traverses the instructions (e.g. counting backward branches) doubles the memory of
the `decide +kernel` evaluation of `crossCheck` on large programs (11 GB on
`Examples/IR/MixedKernel`, 431 blocks), and a larger budget lengthens the non-converging runs that
precede `crossCheckK`. -/
def xFixFuel (prog : Cdna3Program) : Nat := prog.blocks.length + 2

/-- Candidate invariant by (Gauss–Seidel) fixpoint iteration from the entry state. -/
def xInv (prog : Cdna3Program) : List (List XState) :=
  xFix prog (xFixFuel prog)
    ((List.replicate prog.blocks.length []).modify 0 (fun _ => [XState.init]))

/-- **The CFG cross-barrier checker.** -/
def crossCheck (prog : Cdna3Program) : Bool := xCheck prog (xInv prog)

/-! ## 5. Soundness on traces -/

/-- The abstract bookkeeping along a trace. -/
def xTraceOk (arch : String) : XState → List Cdna3Instr → Bool
  | _, [] => true
  | x, ins :: rest => xOk x ins && xTraceOk arch (xStep arch x ins) rest

/-- Abstraction relation between abstract and tag states. -/
def XCorr (x : XState) (t : TagQueues) : Prop :=
  x.vm = t.vm.map (fun e => isPlainGlobalLoad e.ins) ∧
  x.lgkm = t.lgkm.map (fun e => isSmemInstr e.ins) ∧
  x.vs = t.vs.length

omit [OpLean.Lang.HwFp] in
theorem xWaitLgkm_map (k : Nat) (q : List TagEntry) :
    xWaitLgkm k (q.map (fun e => isSmemInstr e.ins)) =
      (tagWaitLgkm k q).map (fun e => isSmemInstr e.ins) := by
  unfold xWaitLgkm tagWaitLgkm
  by_cases h0 : (k == 0) = true
  · simp [h0]
  · simp only [h0, Bool.false_eq_true, ite_false]
    by_cases ha : q.any (fun e => isSmemInstr e.ins) = true
    · have : (q.map (fun e => isSmemInstr e.ins)).any id = true := by
        simpa [List.any_map] using ha
      simp [ha, this]
    · have : ¬ (q.map (fun e => isSmemInstr e.ins)).any id = true := by
        simpa [List.any_map] using ha
      simp only [ha, this, Bool.false_eq_true, ite_false, List.map_drop, List.length_map]

omit [OpLean.Lang.HwFp] in
theorem xCorr_step {arch : String} {x : XState} {t : TagQueues} (j : Nat) (ins : Cdna3Instr)
    (h : XCorr x t) : XCorr (xStep arch x ins) (tagStep arch t j ins) := by
  obtain ⟨h1, h2, h3⟩ := h
  unfold XCorr xStep xQStep tagStep
  split
  · simp only [h1, h2, h3, List.map_drop, List.length_map, xWaitLgkm_map, and_self]
  · simp only [h1, h2, h3, List.length_drop, and_self]
  · split <;> rename_i hq <;> simp [h1, h2, h3, hq]

omit [OpLean.Lang.HwFp] in
theorem xTraceOk_spec {arch : String} :
    ∀ (σ : List Cdna3Instr) (x : XState), xTraceOk arch x σ = true →
      ∀ j (hj : j < σ.length), xOk ((σ.take j).foldl (xStep arch) x) σ[j] = true
  | [], _, _, j, hj => absurd hj (Nat.not_lt_zero _)
  | ins :: rest, x, h, 0, _ => by
      simp only [xTraceOk, Bool.and_eq_true] at h
      simpa using h.1
  | ins :: rest, x, h, j + 1, hj => by
      simp only [xTraceOk, Bool.and_eq_true] at h
      simpa using xTraceOk_spec rest _ h.2 j (by simp at hj; omega)

section TraceSound

variable (arch : String) (σ : List Cdna3Instr)

/-- Abstract state before index `j`. -/
abbrev xs (j : Nat) : XState := (σ.take j).foldl (xStep arch) XState.init

omit [OpLean.Lang.HwFp] in
theorem xs_succ {j : Nat} (hj : j < σ.length) :
    xs arch σ (j + 1) = xStep arch (xs arch σ j) σ[j] := by
  simp only [xs]
  rw [List.take_add_one, List.foldl_append, List.getElem?_eq_getElem hj]
  rfl

omit [OpLean.Lang.HwFp] in
theorem xs_corr : ∀ j, j ≤ σ.length → XCorr (xs arch σ j) (tq arch σ j)
  | 0, _ => by simp [xs, tq, tagBefore_zero, XCorr, XState.init]
  | j + 1, hj => by
      rw [xs_succ arch σ (by omega), tq_succ arch σ (by omega)]
      exact xCorr_step j _ (xs_corr j (by omega))

omit [OpLean.Lang.HwFp] in
theorem isBarrierInstr_iff (ins : Cdna3Instr) : isBarrierInstr ins = true ↔ ins = .sBarrier := by
  cases ins <;> simp [isBarrierInstr]

omit [OpLean.Lang.HwFp] in
/-- After a barrier with a nonempty `vm` queue, the flag stays set until the next barrier. -/
theorem xs_dirty {b s : Nat} (hb : σ[b]? = some .sBarrier) (hbs : b < s) (hs : s ≤ σ.length)
    (he : instrEpochOf σ (b + 1) = instrEpochOf σ s) (hvm : (xs arch σ b).vm ≠ []) :
    (xs arch σ s).dirty = true := by
  have hbn : b < σ.length := (List.getElem?_eq_some_iff.1 hb).1
  have hσb : σ[b] = .sBarrier := by
    rw [List.getElem?_eq_getElem hbn] at hb; exact Option.some.inj hb
  have base : (xs arch σ (b + 1)).dirty = true := by
    rw [xs_succ arch σ hbn, hσb]
    simp only [xStep, isBarrierInstr, ite_true]
    cases h : (xs arch σ b).vm with
    | nil => exact absurd h hvm
    | cons _ _ => rfl
  have key : ∀ j, b + 1 ≤ j → j ≤ s → (xs arch σ j).dirty = true := by
    intro j hj
    induction hj with
    | refl => intro _; exact base
    | @step j hj ih =>
        intro hjs
        have hjn : j < σ.length := by omega
        rw [xs_succ arch σ hjn]
        have hnb : isBarrierInstr σ[j] = false := by
          cases hc : isBarrierInstr σ[j]
          · rfl
          · have := (isBarrierInstr_iff _).1 hc
            have h1 := instrEpochOf_lt_of_barrier σ
              (show σ[j]? = some .sBarrier by rw [List.getElem?_eq_getElem hjn, this]) hjs
            have h2 := instrEpochOf_mono σ hj
            omega
        simp only [xStep, hnb, Bool.false_eq_true, ite_false]
        exact ih (by omega)
  exact key s hbs (Nat.le_refl s)

omit [OpLean.Lang.HwFp] in
/-- **Trace soundness.** The abstract bookkeeping accepting `σ` implies `crossBarrierOk`. -/
theorem crossBarrierOk_of_xTraceOk (h : xTraceOk arch XState.init σ = true) :
    crossBarrierOk arch σ = true := by
  have hOk := xTraceOk_spec σ XState.init h
  -- at a barrier with tag `k` pending: the entry is a plain global load in `vm`
  have atBar : ∀ b e, σ[b]? = some .sBarrier → e ∈ (tq arch σ b).all →
      e ∈ (tq arch σ b).vm ∧ isPlainGlobalLoad e.ins = true := by
    intro b e hb he
    have hbn : b < σ.length := (List.getElem?_eq_some_iff.1 hb).1
    have hσb : σ[b] = .sBarrier := by
      rw [List.getElem?_eq_getElem hbn] at hb; exact Option.some.inj hb
    have hx := hOk b hbn
    rw [hσb] at hx
    obtain ⟨c1, c2, c3⟩ := xs_corr arch σ b (by omega)
    simp only [xs] at c1 c2 c3
    simp only [xOk, isBarrierInstr, Bool.not_true, Bool.false_or, isGlobalStore,
      Bool.not_false, Bool.true_or, Bool.and_true, Bool.and_eq_true, List.isEmpty_iff,
      beq_iff_eq, List.all_eq_true, id] at hx
    obtain ⟨⟨hl, hv⟩, hm⟩ := hx
    rw [c2, List.map_eq_nil_iff] at hl
    rw [c3, List.length_eq_zero_iff] at hv
    simp only [TagQueues.all, List.mem_append, hl, hv, List.not_mem_nil, or_false] at he
    refine ⟨he, ?_⟩
    rw [c1] at hm
    exact hm _ (List.mem_map_of_mem he)
  unfold crossBarrierOk
  simp only [List.all_eq_true, List.mem_range]
  intro k hk
  split
  · rename_i hlt
    obtain ⟨b, hkb, hbF, hb, _⟩ := exists_last_barrier σ _ hlt
    obtain ⟨e, he, hek, hσk⟩ := pending_at_barrier arch σ hkb hbF hb
    have hp := (atBar b e hb he).2
    simp only [hσk, hp, Bool.true_and, List.all_eq_true, List.mem_range]
    intro s hs
    rw [List.getElem?_eq_getElem hs]
    simp only
    cases hst : isGlobalStore σ[s]
    · rfl
    · simp only [Bool.not_true, Bool.false_or, Bool.not_eq_eq_eq_not, Bool.not_true,
        Bool.and_eq_false_iff, decide_eq_false_iff_not, Nat.not_lt, Nat.not_le]
      refine (Nat.lt_or_ge (instrEpochOf σ k) (instrEpochOf σ s)).elim (fun h1 => ?_) Or.inl
      refine (Nat.lt_or_ge (instrEpochOf σ (flightEnd arch σ k)) (instrEpochOf σ s)).elim
        Or.inr (fun h2 => ?_)
      exfalso
      obtain ⟨b', hkb', hb's, hb', he'⟩ := exists_last_barrier σ s h1
      have hb'F : b' < flightEnd arch σ k := by
        refine Nat.lt_of_not_le fun hc => ?_
        have := instrEpochOf_mono σ hc
        have := instrEpochOf_lt_of_barrier σ hb' (show b' < b' + 1 by omega)
        omega
      obtain ⟨e', he'm, _, _⟩ := pending_at_barrier arch σ hkb' hb'F hb'
      have hvm : (xs arch σ b').vm ≠ [] := by
        rw [(xs_corr arch σ b' (by omega)).1]
        have := (atBar b' e' hb' he'm).1
        intro hnil
        rw [List.map_eq_nil_iff] at hnil
        rw [hnil] at this
        exact List.not_mem_nil this
      have hd := xs_dirty arch σ hb' hb's (by omega) he' hvm
      have hx := hOk s hs
      simp only [xs] at hd
      simp [xOk, hst, hd] at hx
  · rfl

end TraceSound

/-! ## 6. Lock-step walks follow the checked CFG -/

omit [OpLean.Lang.HwFp] in
theorem xCheck_spec {prog : Cdna3Program} {inv : List (List XState)}
    (h : xCheck prog inv = true) :
    XState.init ∈ inv.getD 0 [] ∧
      ∀ b blk, prog.blocks[b]? = some blk → ∀ x ∈ inv.getD b [],
        xBlockOk prog.arch inv x blk.instrs = true := by
  unfold xCheck at h
  simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range, List.contains_iff_mem] at h
  refine ⟨h.1, fun b blk hb x hx => ?_⟩
  have hbn : b < prog.blocks.length := (List.getElem?_eq_some_iff.1 hb).1
  have := h.2 b hbn
  rw [hb] at this
  simp only [List.all_eq_true] at this
  exact this x hx

/-- Positions from which the checked suffix of the current block is accepted. -/
def XPosOk (prog : Cdna3Program) (inv : List (List XState)) (pos : Option CfgPos)
    (x : XState) : Prop :=
  ∀ b i, pos = some (b, i) → ∀ blk, prog.blocks[b]? = some blk →
    xBlockOk prog.arch inv x (blk.instrs.drop i) = true

theorem lockWalk_xTraceOk {NW W : Nat} {prog : Cdna3Program} {inv : List (List XState)}
    (hc : xCheck prog inv = true) {pos : Option CfgPos} {st : BvWorkgroupState NW W}
    {σ : List Cdna3Instr} (hw : LockWalk prog pos st σ) :
    ∀ x, XPosOk prog inv pos x → xTraceOk prog.arch x σ = true := by
  induction hw with
  | halted => intro _ _; rfl
  | fallOff => intro _ _; rfl
  | step p ins bc st hins _ _ ih =>
      intro x hx
      obtain ⟨pb, pi⟩ := p
      unfold cfgInstrAt at hins
      cases hblk : prog.blocks[pb]? with
      | none => rw [hblk] at hins; simp at hins
      | some blk =>
          rw [hblk] at hins
          simp only at hins
          have hpi : pi < blk.instrs.length := (List.getElem?_eq_some_iff.1 hins).1
          have hget : blk.instrs[pi] = ins := by
            rw [List.getElem?_eq_getElem hpi] at hins; cases hins; rfl
          have hx' := hx pb pi rfl blk hblk
          rw [List.drop_eq_getElem_cons hpi, hget] at hx'
          simp only [xBlockOk, Bool.and_eq_true] at hx'
          obtain ⟨⟨hok, hbr⟩, hrest⟩ := hx'
          simp only [xTraceOk, hok, Bool.true_and]
          apply ih
          have toTgt : ∀ t, ctrlTarget? ins = some t →
              XPosOk prog inv (some (t, 0)) (xStep prog.arch x ins) := by
            intro t ht b' i' hp blk' hblk'
            simp only [Option.some.injEq, Prod.mk.injEq] at hp
            obtain ⟨rfl, rfl⟩ := hp
            rw [ht] at hbr
            simp only [List.contains_iff_mem] at hbr
            simpa using (xCheck_spec hc).2 t blk' hblk' _ hbr
          have toNext : XPosOk prog inv (some (pb, pi + 1)) (xStep prog.arch x ins) := by
            intro b' i' hp blk' hblk'
            simp only [Option.some.injEq, Prod.mk.injEq] at hp
            obtain ⟨rfl, rfl⟩ := hp
            rw [hblk] at hblk'; cases hblk'
            exact hrest
          unfold cfgSucc
          split
          · intro _ _ hp; simp at hp
          · exact toTgt _ rfl
          · split
            · exact toTgt _ rfl
            · exact toNext
          · split
            · exact toTgt _ rfl
            · exact toNext
          · exact toNext

/-! ## 7. Main results -/

/-- **Soundness of the CFG checker** for any inductive invariant. -/
theorem xCheck_sound {NW W : Nat} {prog : Cdna3Program} {inv : List (List XState)}
    (hc : xCheck prog inv = true) {st : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog (some (0, 0)) st σ) : crossBarrierOk prog.arch σ = true := by
  apply crossBarrierOk_of_xTraceOk
  apply lockWalk_xTraceOk hc hw
  intro b i hp blk hblk
  simp only [Option.some.injEq, Prod.mk.injEq] at hp
  obtain ⟨rfl, rfl⟩ := hp
  simpa using (xCheck_spec hc).2 0 blk hblk _ (xCheck_spec hc).1

/-- **Soundness of `crossCheck`.** If the checker accepts the program, every lock-step walk
satisfies the cross-barrier condition, whatever the loop trip counts. -/
theorem crossCheck_sound {NW W : Nat} {prog : Cdna3Program} (hc : crossCheck prog = true)
    {st : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog (some (0, 0)) st σ) : crossBarrierOk prog.arch σ = true :=
  xCheck_sound hc hw

/-- `crossCheck` and same-epoch race freedom of the walk give race freedom over flight
intervals. -/
theorem crossCheck_drfInflight {NW W : Nat} {prog : Cdna3Program} (hc : crossCheck prog = true)
    {st₀ : BvWorkgroupState NW W} {σ : List Cdna3Instr}
    (hw : LockWalk prog (some (0, 0)) st₀ σ)
    (hdrf : DrfAlongLockstep (σ.map (cfgItem (W := W))) st₀) :
    DrfInflightAlongLockstep prog.arch σ st₀ :=
  crossBarrierSufficient NW W prog.arch σ st₀ (crossCheck_sound hc hw) hdrf

end OpLean.Lang
