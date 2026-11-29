/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.Cdna3DecodeCore
public import OpLean.AMDGPU.BinaryLifters

/-!
# Proof-Carrying In-Place AMDGPU `.co` Binary `s_waitcnt` Optimizer (`OpLean.AMDGPU.BinaryPatch`)

Formalizes size-preserving 32-bit `SOPP` machine-word rewriting on raw `.text` instruction streams:
* **`DEAD_WAITCNT` Elision**: replaces redundant `s_waitcnt` (`0xBF8Cxxxx`) with `s_nop 0`
  (`0xBF800000`, 4-byte `SOPP`, preserving exact byte offsets, PC-relative `SIMM16` branch targets,
  AMDHSA `.kd` entry offsets, and `1` synchronous `s_nop` wait state).
* **`RELAXABLE_WAITCNT` Loosening**: replaces overly conservative `s_waitcnt` (`0xBF8Cxxxx`) with
  the relaxed `encodeSWaitcntWord vm lgkm exp` (`0xBF8Cyyyy`, 4-byte `SOPP`).
* **Zero-TCB End-to-End Patch Certification**: `checkPatchedBinarySbTrieSafe_sound`,
  `checkPatchedBinarySbRegTrieSafe_sound`, `checkPatchedBinaryFullHardwareTrieSafe_sound`, and
  `checkPatchedBinaryRegAndNopTrieSafe_sound` verify inside Lean 4's kernel (`[propext, Quot.sound]`
  only) that applying the patch table preserves exact `.text` word count and yields a machine-word
  binary whose lifted `(SbCfg, NopCfg)` is provably race-free.
-/

@[expose] public section

namespace OpLean.AMDGPU

/-! ## 1. 32-Bit `SOPP` `s_nop` / `s_waitcnt` Encoders & Guards -/

/-- Raw 32-bit little-endian CDNA3/CDNA4 `s_nop 0` (`SOPP` op `0x00`, `simm16 = 0`). -/
def encodeSNop0Word : Nat := 0xBF800000

/-- Encode `(vmcnt, lgkmcnt, expcnt)` (`≥63` / `≥15` / `≥7` = ignore) as a 32-bit `SOPP` `s_waitcnt` word. -/
def encodeSWaitcntWord (vm lgkm exp : Nat) : Nat :=
  0xBF8C0000 ||| (encodeWaitcntSimm16 vm lgkm exp &&& 0xFFFF)

/-- True iff `w` is a 32-bit `SOPP` `s_waitcnt` instruction (`[31:16] == 0xBF8C`, `< 2^32`). -/
def isWaitcntSoppWord (w : Nat) : Bool :=
  (w >>> 16) == 0xBF8C

/-- True iff `w` is a valid size- and `s_nop`-wait-state-preserving replacement (`s_nop 0` or `s_waitcnt`). -/
def isValidWaitcntReplacement (w : Nat) : Bool :=
  w == encodeSNop0Word || isWaitcntSoppWord w

/-- Extract existing `expcnt` (`[6:4]`) from an `s_waitcnt` word so relaxations preserve `expcnt` verbatim. -/
def extractWaitcntExp (w : Nat) : Nat :=
  (w >>> 4) &&& 0x7

/-! ## 2. Verified In-Place Word Patch Application & Exact Size Preservation -/

/-- Apply a single checked `(wordIdx, expectedOld, newWord)` 4-byte `SOPP` patch to `words`. -/
def applyOneWordPatch (words : List Nat) (p : Nat × Nat × Nat) : Option (List Nat) :=
  match p with
  | (idx, oldW, newW) =>
      match words[idx]? with
      | none => none
      | some cur =>
          if cur == oldW && isWaitcntSoppWord oldW && isValidWaitcntReplacement newW then
            some (words.set idx newW)
          else
            none

/-- Apply an ordered list of verified 4-byte `s_waitcnt` patches to a raw `.text` word stream. -/
def applyVerifiedPatches : List Nat → List (Nat × Nat × Nat) → Option (List Nat)
  | words, [] => some words
  | words, p :: ps =>
      match applyOneWordPatch words p with
      | none => none
      | some words' => applyVerifiedPatches words' ps

theorem applyOneWordPatch_length {words words' : List Nat} {p : Nat × Nat × Nat}
    (h : applyOneWordPatch words p = some words') :
    words'.length = words.length := by
  rcases p with ⟨idx, oldW, newW⟩
  unfold applyOneWordPatch at h
  dsimp only [] at h
  cases hget : words[idx]? with
  | none => rw [hget] at h; cases h
  | some cur =>
      rw [hget] at h
      dsimp only [] at h
      split at h
      · injection h with heq
        subst heq
        exact List.length_set
      · cases h

/-- Applying any sequence of verified 4-byte `SOPP` patches preserves the exact `.text` word count
(and therefore every instruction PC, branch target, and ELF section boundary). -/
theorem applyVerifiedPatches_length {words words' : List Nat}
    {patches : List (Nat × Nat × Nat)}
    (h : applyVerifiedPatches words patches = some words') :
    words'.length = words.length := by
  induction patches generalizing words with
  | nil =>
      unfold applyVerifiedPatches at h
      injection h with heq
      subst heq
      rfl
  | cons p ps ih =>
      unfold applyVerifiedPatches at h
      cases h1 : applyOneWordPatch words p with
      | none => rw [h1] at h; cases h
      | some wMid =>
          rw [h1] at h
          exact (ih h).trans (applyOneWordPatch_length h1)

/-! ## 3. Zero-TCB Soundness Theorems for Patched Machine-Code Binaries -/

/-- Zero-TCB checker certifying that `patches` cleanly transforms `words` into `words'` and that
`words'` satisfies full asynchronous (`CfgSafe`) + synchronous (`CfgNopSafe`) hardware safety. -/
def checkPatchedBinaryFullHardwareTrieSafe (words : List Nat) (baseVaddr : Nat)
    (patches : List (Nat × Nat × Nat))
    (sbTrie : PosTrie MaskScoreboard) (nopTrie : PosTrie NopWheel) : Bool :=
  match applyVerifiedPatches words patches with
  | none => false
  | some words' => checkBinaryFullHardwareTrieSafe words' baseVaddr sbTrie nopTrie

theorem checkPatchedBinaryFullHardwareTrieSafe_sound {words : List Nat} {baseVaddr : Nat}
    {patches : List (Nat × Nat × Nat)}
    {sbTrie : PosTrie MaskScoreboard} {nopTrie : PosTrie NopWheel}
    (h : checkPatchedBinaryFullHardwareTrieSafe words baseVaddr patches sbTrie nopTrie = true) :
    ∃ words' sbCfg nopCfg,
      applyVerifiedPatches words patches = some words' ∧
      words'.length = words.length ∧
      liftWordsToCfgs words' baseVaddr = some (sbCfg, nopCfg) ∧
      CfgSafe sbCfg ∧
      CfgNopSafe nopCfg := by
  unfold checkPatchedBinaryFullHardwareTrieSafe at h
  cases hp : applyVerifiedPatches words patches with
  | none => rw [hp] at h; cases h
  | some words' =>
      rw [hp] at h
      obtain ⟨sbCfg, nopCfg, hlift, hsb, hnop⟩ := checkBinaryFullHardwareTrieSafe_sound h
      exact ⟨words', sbCfg, nopCfg, rfl, applyVerifiedPatches_length hp, hlift, hsb, hnop⟩

/-- Zero-TCB checker certifying `CfgRegSafe ∧ CfgNopSafe` on the patched raw `.text` binary. -/
def checkPatchedBinaryRegAndNopTrieSafe (words : List Nat) (baseVaddr : Nat)
    (patches : List (Nat × Nat × Nat))
    (sbTrie : PosTrie MaskScoreboard) (nopTrie : PosTrie NopWheel) : Bool :=
  match applyVerifiedPatches words patches with
  | none => false
  | some words' => checkBinaryRegAndNopTrieSafe words' baseVaddr sbTrie nopTrie

theorem checkPatchedBinaryRegAndNopTrieSafe_sound {words : List Nat} {baseVaddr : Nat}
    {patches : List (Nat × Nat × Nat)}
    {sbTrie : PosTrie MaskScoreboard} {nopTrie : PosTrie NopWheel}
    (h : checkPatchedBinaryRegAndNopTrieSafe words baseVaddr patches sbTrie nopTrie = true) :
    ∃ words' sbCfg nopCfg,
      applyVerifiedPatches words patches = some words' ∧
      words'.length = words.length ∧
      liftWordsToCfgs words' baseVaddr = some (sbCfg, nopCfg) ∧
      CfgRegSafe sbCfg ∧
      CfgNopSafe nopCfg := by
  unfold checkPatchedBinaryRegAndNopTrieSafe at h
  cases hp : applyVerifiedPatches words patches with
  | none => rw [hp] at h; cases h
  | some words' =>
      rw [hp] at h
      obtain ⟨sbCfg, nopCfg, hlift, hsb, hnop⟩ := checkBinaryRegAndNopTrieSafe_sound h
      exact ⟨words', sbCfg, nopCfg, rfl, applyVerifiedPatches_length hp, hlift, hsb, hnop⟩

/-- Zero-TCB checker certifying `CfgSafe` on the patched raw `.text` binary. -/
def checkPatchedBinarySbTrieSafe (words : List Nat) (baseVaddr : Nat)
    (patches : List (Nat × Nat × Nat))
    (sbTrie : PosTrie MaskScoreboard) : Bool :=
  match applyVerifiedPatches words patches with
  | none => false
  | some words' => checkBinarySbTrieSafe words' baseVaddr sbTrie

theorem checkPatchedBinarySbTrieSafe_sound {words : List Nat} {baseVaddr : Nat}
    {patches : List (Nat × Nat × Nat)}
    {sbTrie : PosTrie MaskScoreboard}
    (h : checkPatchedBinarySbTrieSafe words baseVaddr patches sbTrie = true) :
    ∃ words' sbCfg nopCfg,
      applyVerifiedPatches words patches = some words' ∧
      words'.length = words.length ∧
      liftWordsToCfgs words' baseVaddr = some (sbCfg, nopCfg) ∧
      CfgSafe sbCfg := by
  unfold checkPatchedBinarySbTrieSafe at h
  cases hp : applyVerifiedPatches words patches with
  | none => rw [hp] at h; cases h
  | some words' =>
      rw [hp] at h
      obtain ⟨sbCfg, nopCfg, hlift, hsb⟩ := checkBinarySbTrieSafe_sound h
      exact ⟨words', sbCfg, nopCfg, rfl, applyVerifiedPatches_length hp, hlift, hsb⟩

/-- Zero-TCB checker certifying `CfgRegSafe` on the patched raw `.text` binary. -/
def checkPatchedBinarySbRegTrieSafe (words : List Nat) (baseVaddr : Nat)
    (patches : List (Nat × Nat × Nat))
    (sbTrie : PosTrie MaskScoreboard) : Bool :=
  match applyVerifiedPatches words patches with
  | none => false
  | some words' => checkBinarySbRegTrieSafe words' baseVaddr sbTrie

theorem checkPatchedBinarySbRegTrieSafe_sound {words : List Nat} {baseVaddr : Nat}
    {patches : List (Nat × Nat × Nat)}
    {sbTrie : PosTrie MaskScoreboard}
    (h : checkPatchedBinarySbRegTrieSafe words baseVaddr patches sbTrie = true) :
    ∃ words' sbCfg nopCfg,
      applyVerifiedPatches words patches = some words' ∧
      words'.length = words.length ∧
      liftWordsToCfgs words' baseVaddr = some (sbCfg, nopCfg) ∧
      CfgRegSafe sbCfg := by
  unfold checkPatchedBinarySbRegTrieSafe at h
  cases hp : applyVerifiedPatches words patches with
  | none => rw [hp] at h; cases h
  | some words' =>
      rw [hp] at h
      obtain ⟨sbCfg, nopCfg, hlift, hsb⟩ := checkBinarySbRegTrieSafe_sound h
      exact ⟨words', sbCfg, nopCfg, rfl, applyVerifiedPatches_length hp, hlift, hsb⟩

/-- Monomorphic patch-list constructors for zero-metavar certificate elaboration. -/
def wp0 : List (Nat × Nat × Nat) := @List.nil (Nat × Nat × Nat)
def wpc (idx oldW newW : Nat) (xs : List (Nat × Nat × Nat)) : List (Nat × Nat × Nat) :=
  @List.cons (Nat × Nat × Nat) (idx, oldW, newW) xs
def wpCat (a b : List (Nat × Nat × Nat)) : List (Nat × Nat × Nat) :=
  @List.append (Nat × Nat × Nat) a b

theorem encodeSNop0_and_waitcnt_smoke :
    isWaitcntSoppWord (encodeSWaitcntWord 0 4 7) = true ∧
    isValidWaitcntReplacement encodeSNop0Word = true ∧
    decodeWaitcntSimm16 ((encodeSWaitcntWord 0 4 7) &&& 0xFFFF) = (0, 4, 7) := by
  decide

end OpLean.AMDGPU
