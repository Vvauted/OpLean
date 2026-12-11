/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.InflightFrame
public import OpLean.Lang.Gfx11Emit

/-!
# Must-Define Register & Condition-Flag Certificate (`OpLean.Lang.DefUse`)

Static def-before-use analysis and instruction-level relational transfer erasing the zero-init
modelling convenience on non-ABI registers (`v[r]` for `r ≠ 0`, non-ABI SGPRs including reserved
`UserSGPRInit16Bug` padding `s[2 .. 1+pad]`, all AGPRs, and `scc`):

1. **`DefSet`**: Bitmask triple `(v, a, s : Nat)` plus `scc : Bool`, supporting O(1) kernel-decidable
   subset (`DefSet.le`), union (`DefSet.union`), intersection (`DefSet.inter`), and set difference
   (`DefSet.diff`, via `x ^^^ (x &&& y)`).
2. **`instrReadsScc`, `instrDefReads`, `instrDefWrites`**: Exact syntactic must-write sets matching
   `instrWritesVgpr`, `instrWritesAgpr`, `instrWritesSgpr`, `instrWritesScc`, and scoreboard read
   sets `instrReadRegs` + conditional-branch `scc` reads.
3. **`entryDefs` & `launchDefs`**: The exact registers initialized by AMDHSA CP microcode at
   unpadded entry (`s[0:1]`, enabled `wgX`/`wgY`/`wgZ` at `s[2…]`, `v[0]`) and at RDNA3 Wave32
   padded hardware launch (`s[0:1]`, enabled `wgX`/`wgY`/`wgZ` at `s[2+pad…]`, `v[0]`).
4. **`execBvInstr_with_scc` & `execBvInstr_defAgree`**: Because no `Cdna3Instr` reads `scc` inside
   `execBvInstr` (only `cfgSucc` reads `scc` on `s_cbranch_scc0/1`), overriding `v₂.scc := v₁.scc`
   reuses `InflightFrame.execBvInstr_writtenAgree_sameMem` across all 30+ instruction constructors.
5. **`defUseCheck` & `inferDefCert`**: Linear-time verified certificate checker (`by decide +kernel`)
   paired with an untrusted Kildall must-define fixpoint inference pass.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Bitmask Must-Define Sets (`DefSet`)
-- ===========================================================================

/-- Set of definitely-initialized registers (`v` VGPRs, `a` AGPRs, `s` SGPRs as `Nat` bitmasks) and
the scalar condition flag `scc`. -/
structure DefSet where
  v : Nat := 0
  a : Nat := 0
  s : Nat := 0
  scc : Bool := false
  deriving Repr, DecidableEq, Inhabited

namespace DefSet

def empty : DefSet := ⟨0, 0, 0, false⟩

def le (D E : DefSet) : Bool :=
  ((D.v ||| E.v) == E.v) &&
  ((D.a ||| E.a) == E.a) &&
  ((D.s ||| E.s) == E.s) &&
  (!D.scc || E.scc)

def union (D E : DefSet) : DefSet :=
  ⟨D.v ||| E.v, D.a ||| E.a, D.s ||| E.s, D.scc || E.scc⟩

def inter (D E : DefSet) : DefSet :=
  ⟨D.v &&& E.v, D.a &&& E.a, D.s &&& E.s, D.scc && E.scc⟩

def diff (D E : DefSet) : DefSet :=
  ⟨D.v ^^^ (D.v &&& E.v), D.a ^^^ (D.a &&& E.a), D.s ^^^ (D.s &&& E.s), D.scc && !E.scc⟩

/-- Add one scoreboard-encoded register (`< 1000` VGPR, `< 2000` AGPR, `≥ 2000` SGPR). -/
def addCode (D : DefSet) (n : Nat) : DefSet :=
  if n < sbAgprOffset then { D with v := D.v ||| (1 <<< n) }
  else if n < sbSgprOffset then { D with a := D.a ||| (1 <<< (n - sbAgprOffset)) }
  else { D with s := D.s ||| (1 <<< (n - sbSgprOffset)) }

def ofCodes (codes : List Nat) : DefSet :=
  codes.foldl addCode empty

end DefSet

omit [OpLean.Lang.HwFp] in
@[simp] theorem nat_testBit_zero (i : Nat) : (0 : Nat).testBit i = false :=
  Nat.zero_testBit i

omit [OpLean.Lang.HwFp] in
theorem nat_testBit_one_shiftLeft (k i : Nat) :
    (1 <<< k).testBit i = decide (k = i) := by
  have h1 : (1 <<< k) = 2 ^ k := by simp [Nat.shiftLeft_eq]
  rw [h1, Nat.testBit_two_pow]

omit [OpLean.Lang.HwFp] in
theorem nat_or_eq_right_testBit {x y : Nat} (h : (x ||| y) = y) {i : Nat}
    (hx : x.testBit i = true) : y.testBit i = true := by
  have hbit := congrArg (·.testBit i) h
  rw [Nat.testBit_or, hx, Bool.true_or] at hbit
  exact hbit.symm

omit [OpLean.Lang.HwFp] in
theorem nat_testBit_diff (x y i : Nat) :
    (x ^^^ (x &&& y)).testBit i = (x.testBit i && !y.testBit i) := by
  rw [Nat.testBit_xor, Nat.testBit_and]
  cases x.testBit i <;> cases y.testBit i <;> rfl

omit [OpLean.Lang.HwFp] in
theorem DefSet.le_v {D E : DefSet} (h : D.le E = true) {r : Nat}
    (hr : D.v.testBit r = true) : E.v.testBit r = true := by
  simp only [DefSet.le, Bool.and_eq_true, beq_iff_eq] at h
  exact nat_or_eq_right_testBit h.1.1.1 hr

omit [OpLean.Lang.HwFp] in
theorem DefSet.le_a {D E : DefSet} (h : D.le E = true) {r : Nat}
    (hr : D.a.testBit r = true) : E.a.testBit r = true := by
  simp only [DefSet.le, Bool.and_eq_true, beq_iff_eq] at h
  exact nat_or_eq_right_testBit h.1.1.2 hr

omit [OpLean.Lang.HwFp] in
theorem DefSet.le_s {D E : DefSet} (h : D.le E = true) {s : Nat}
    (hs : D.s.testBit s = true) : E.s.testBit s = true := by
  simp only [DefSet.le, Bool.and_eq_true, beq_iff_eq] at h
  exact nat_or_eq_right_testBit h.1.2 hs

omit [OpLean.Lang.HwFp] in
theorem DefSet.le_scc {D E : DefSet} (h : D.le E = true) (hc : D.scc = true) :
    E.scc = true := by
  simp only [DefSet.le, Bool.and_eq_true] at h
  have := h.2
  simpa [hc] using this

omit [OpLean.Lang.HwFp] in
theorem DefSet.le_refl (D : DefSet) : D.le D = true := by
  cases D with
  | mk v a s scc =>
      simp only [DefSet.le, Nat.or_self, beq_self_eq_true, Bool.true_and]
      cases scc <;> rfl

omit [OpLean.Lang.HwFp] in
private theorem addCode_preserves (D : DefSet) (n : Nat) :
    (∀ r, D.v.testBit r = true → (D.addCode n).v.testBit r = true) ∧
    (∀ r, D.a.testBit r = true → (D.addCode n).a.testBit r = true) ∧
    (∀ s, D.s.testBit s = true → (D.addCode n).s.testBit s = true) := by
  unfold DefSet.addCode
  split
  · refine ⟨fun r h => by simp [Nat.testBit_or, h], fun _ h => h, fun _ h => h⟩
  · split
    · refine ⟨fun _ h => h, fun r h => by simp [Nat.testBit_or, h], fun _ h => h⟩
    · refine ⟨fun _ h => h, fun _ h => h, fun s h => by simp [Nat.testBit_or, h]⟩

omit [OpLean.Lang.HwFp] in
private theorem foldl_addCode_mono (codes : List Nat) (D : DefSet) :
    (∀ r, D.v.testBit r = true → (codes.foldl DefSet.addCode D).v.testBit r = true) ∧
    (∀ r, D.a.testBit r = true → (codes.foldl DefSet.addCode D).a.testBit r = true) ∧
    (∀ s, D.s.testBit s = true → (codes.foldl DefSet.addCode D).s.testBit s = true) := by
  induction codes generalizing D with
  | nil => exact ⟨fun _ h => h, fun _ h => h, fun _ h => h⟩
  | cons c rest ih =>
      have hp := addCode_preserves D c
      have hr := ih (D.addCode c)
      exact ⟨fun r h => hr.1 r (hp.1 r h),
             fun r h => hr.2.1 r (hp.2.1 r h),
             fun s h => hr.2.2 s (hp.2.2 s h)⟩

omit [OpLean.Lang.HwFp] in
private theorem foldl_addCode_mem :
    ∀ (codes : List Nat) (D : DefSet) {n : Nat}, n ∈ codes →
      (if n < sbAgprOffset then (codes.foldl DefSet.addCode D).v.testBit n = true
       else if n < sbSgprOffset then (codes.foldl DefSet.addCode D).a.testBit (n - sbAgprOffset) = true
       else (codes.foldl DefSet.addCode D).s.testBit (n - sbSgprOffset) = true)
  | [], _, _, hm => by simp at hm
  | c :: rest, D, n, hm => by
      rcases List.mem_cons.1 hm with rfl | hrest
      · have hmono := foldl_addCode_mono rest (D.addCode n)
        by_cases h1 : n < sbAgprOffset
        · simp only [h1, ↓reduceIte]
          apply hmono.1
          simp [DefSet.addCode, h1, Nat.testBit_or, nat_testBit_one_shiftLeft]
        · by_cases h2 : n < sbSgprOffset
          · simp only [h1, h2, ↓reduceIte]
            apply hmono.2.1
            simp [DefSet.addCode, h1, h2, Nat.testBit_or, nat_testBit_one_shiftLeft]
          · simp only [h1, h2, ↓reduceIte]
            apply hmono.2.2
            simp [DefSet.addCode, h1, h2, Nat.testBit_or, nat_testBit_one_shiftLeft]
      · exact foldl_addCode_mem rest (D.addCode c) hrest

-- ===========================================================================
-- 2. Instruction Read/Write Bitmasks & ABI Entry/Launch Masks
-- ===========================================================================

/-- Contiguous bitmask `[base .. base + count - 1]`. -/
def spanBitMask (base : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => spanBitMask base n ||| (1 <<< (base + n))

omit [OpLean.Lang.HwFp] in
theorem spanBitMask_testBit (base count r : Nat) :
    (spanBitMask base count).testBit r = (decide (base ≤ r) && decide (r < base + count)) := by
  induction count with
  | zero =>
      simp only [spanBitMask, nat_testBit_zero]
      by_cases h : base ≤ r <;> simp [h] <;> omega
  | succ n ih =>
      simp only [spanBitMask, Nat.testBit_or, ih, nat_testBit_one_shiftLeft]
      by_cases h1 : base + n = r
      · subst h1; simp [Nat.le_add_right]
      · have h2 : decide (base + n = r) = false := decide_eq_false h1
        rw [h2, Bool.or_false]
        by_cases hle : base ≤ r
        · by_cases hlt : r < base + (n + 1)
          · have hlt' : r < base + n := by omega
            simp [hle, hlt, hlt']
          · have hlt' : ¬ r < base + n := by omega
            simp [hle, hlt, hlt']
        · simp [hle]

def spanKindMask (kind : GRegKind) (sp : GRegSpan) (count : Nat) : Nat :=
  if sp.kind == kind then spanBitMask sp.base count else 0

omit [OpLean.Lang.HwFp] in
theorem spanKindMask_testBit (kind : GRegKind) (sp : GRegSpan) (count r : Nat) :
    (spanKindMask kind sp count).testBit r = spanWritesReg kind sp count r := by
  unfold spanKindMask spanWritesReg
  cases h : (sp.kind == kind)
  · simp
  · simp [spanBitMask_testBit]

/-- Instructions whose execution or control-successor transition reads `scc`. -/
def instrReadsScc : Cdna3Instr → Bool
  | .sCbranchScc1 _ | .sCbranchScc0 _ => true
  | _ => false

/-- Must-defined inputs required before executing `ins` on `arch`. -/
def instrDefReads (arch : String) (ins : Cdna3Instr) : DefSet :=
  { DefSet.ofCodes (instrReadRegs arch ins) with scc := instrReadsScc ins }

/-- Exact must-defined outputs written by `ins` (matching `instrWritesVgpr`, `instrWritesAgpr`,
`instrWritesSgpr`, and `instrWritesScc`). -/
def instrDefWrites (ins : Cdna3Instr) : DefSet :=
  let vMask : Nat :=
    match ins with
    | .bufferLoad width vdata _ _ _ => spanKindMask .vgpr vdata width.dwords
    | .globalLoad width vdst _ _ _ => spanKindMask .vgpr vdst width.dwords
    | .dsRead width vdst _ _ => spanKindMask .vgpr vdst width.dwords
    | .dsSwizzle vdst _ _ => spanKindMask .vgpr vdst 1
    | .vMfma _ vdst _ _ _ => spanKindMask .vgpr vdst 1
    | .vWmma _ vdst _ _ _ => spanKindMask .vgpr vdst 8
    | .vAlu _ dst _ => spanKindMask .vgpr dst 1
    | .vAluOp _ dst _ => spanKindMask .vgpr dst 1
    | _ => 0
  let aMask : Nat :=
    match ins with
    | .bufferLoad width vdata _ _ _ => spanKindMask .agpr vdata width.dwords
    | .globalLoad width vdst _ _ _ => spanKindMask .agpr vdst width.dwords
    | .dsRead width vdst _ _ => spanKindMask .agpr vdst width.dwords
    | .dsSwizzle vdst _ _ => spanKindMask .agpr vdst 1
    | .vMfma _ vdst _ _ _ => spanKindMask .agpr vdst 1
    | .vWmma _ vdst _ _ _ => spanKindMask .agpr vdst 8
    | .vAlu _ dst _ => spanKindMask .agpr dst 1
    | .vAluOp _ dst _ => spanKindMask .agpr dst 1
    | _ => 0
  let sMask : Nat :=
    match ins with
    | .bufferLoad width vdata _ _ _ => spanKindMask .sgpr vdata width.dwords
    | .globalLoad width vdst _ _ _ => spanKindMask .sgpr vdst width.dwords
    | .dsRead width vdst _ _ => spanKindMask .sgpr vdst width.dwords
    | .dsSwizzle vdst _ _ => spanKindMask .sgpr vdst 1
    | .vMfma _ vdst _ _ _ => spanKindMask .sgpr vdst 1
    | .vWmma _ vdst _ _ _ => spanKindMask .sgpr vdst 8
    | .vAlu _ dst _ => spanKindMask .sgpr dst 1
    | .vAluOp _ dst _ => spanKindMask .sgpr dst 1
    | .sLoad count sdst _ _ => spanBitMask sdst count
    | .sMovB32 dst _ => 1 <<< dst
    | .sMovkI32 dst _ => 1 <<< dst
    | .sAddU32 dst _ _ => 1 <<< dst
    | .sAddImm1U32 dst _ => 1 <<< dst
    | .sAddImmU32 dst _ _ => 1 <<< dst
    | .sSubU32 dst _ _ => 1 <<< dst
    | .sMulI32 dst _ _ => 1 <<< dst
    | .sLshlB32 dst _ _ => 1 <<< dst
    | _ => 0
  { v := vMask, a := aMask, s := sMask, scc := instrWritesScc ins }

omit [OpLean.Lang.HwFp] in
@[simp] theorem instrDefWrites_v_testBit (ins : Cdna3Instr) (r : Nat) :
    (instrDefWrites ins).v.testBit r = instrWritesVgpr ins r := by
  cases ins <;> simp [instrDefWrites, instrWritesVgpr, spanKindMask_testBit]

omit [OpLean.Lang.HwFp] in
@[simp] theorem instrDefWrites_a_testBit (ins : Cdna3Instr) (r : Nat) :
    (instrDefWrites ins).a.testBit r = instrWritesAgpr ins r := by
  cases ins <;> simp [instrDefWrites, instrWritesAgpr, spanKindMask_testBit]

omit [OpLean.Lang.HwFp] in
@[simp] theorem instrDefWrites_s_testBit (ins : Cdna3Instr) (s : Nat) :
    (instrDefWrites ins).s.testBit s = instrWritesSgpr ins s := by
  have heq1 : ∀ dst : Nat, decide (dst = s) = (s == dst) := by
    intro dst
    by_cases h : dst = s
    · subst h; simp
    · have hne : s ≠ dst := fun h' => h h'.symm
      simp [h, hne]
  cases ins <;>
    simp only [instrDefWrites, instrWritesSgpr, spanKindMask_testBit, spanBitMask_testBit,
      nat_testBit_one_shiftLeft, nat_testBit_zero, heq1]

omit [OpLean.Lang.HwFp] in
@[simp] theorem instrDefWrites_scc (ins : Cdna3Instr) :
    (instrDefWrites ins).scc = instrWritesScc ins := rfl

/-- Registers guaranteed initialized by AMDHSA CP microcode at unpadded kernel entry (`pad = 0`):
`s[0:1]` (`KERNARG_SEGMENT_PTR`), enabled workgroup-ID SGPRs at `s[2…]`, and `v[0]` (workitem ID).
All other VGPRs, SGPRs, AGPRs, and `scc` are unconstrained. -/
def entryDefs (abi : GAbiConfig) : DefSet :=
  let baseX := 2
  let baseY := if abi.enableWgIdX then 3 else 2
  let baseZ := 2 + (if abi.enableWgIdX then 1 else 0) + (if abi.enableWgIdY then 1 else 0)
  let s0 := (1 <<< 0) ||| (1 <<< 1)
  let s1 := if abi.enableWgIdX then s0 ||| (1 <<< baseX) else s0
  let s2 := if abi.enableWgIdY then s1 ||| (1 <<< baseY) else s1
  let s3 := if abi.enableWgIdZ then s2 ||| (1 <<< baseZ) else s2
  { v := 1 <<< 0, a := 0, s := s3, scc := false }

/-- Registers guaranteed initialized by AMDHSA CP microcode at hardware launch with `pad` reserved
user SGPRs (`UserSGPRInit16Bug` on `gfx1100` Wave32): `s[0:1]`, enabled workgroup-ID SGPRs at
`s[2 + pad …]`, and `v[0]`. Reserved padding SGPRs `s[2 .. 1 + pad]` are NOT assumed initialized. -/
def launchDefs (pad : Nat) (abi : GAbiConfig) : DefSet :=
  let baseX := 2 + pad
  let baseY := if abi.enableWgIdX then 3 + pad else 2 + pad
  let baseZ := 2 + pad + (if abi.enableWgIdX then 1 else 0) + (if abi.enableWgIdY then 1 else 0)
  let s0 := (1 <<< 0) ||| (1 <<< 1)
  let s1 := if abi.enableWgIdX then s0 ||| (1 <<< baseX) else s0
  let s2 := if abi.enableWgIdY then s1 ||| (1 <<< baseY) else s1
  let s3 := if abi.enableWgIdZ then s2 ||| (1 <<< baseZ) else s2
  { v := 1 <<< 0, a := 0, s := s3, scc := false }

-- ===========================================================================
-- 3. Relational Register Agreement (`DefAgree`, `InitAgree`, `LaunchAgree`)
-- ===========================================================================

/-- Wave private states `p` and `q` agree on every register (and `scc`, if set) in `D`. -/
structure DefAgree {W : Nat} (D : DefSet) (p q : BvWavePriv W) : Prop where
  v : ∀ r, D.v.testBit r = true → ∀ l : Fin W, p.vgprs l r = q.vgprs l r
  a : ∀ r, D.a.testBit r = true → ∀ l : Fin W, p.agprs l r = q.agprs l r
  s : ∀ s, D.s.testBit s = true → p.sgprs s = q.sgprs s
  scc : D.scc = true → p.scc = q.scc

omit [OpLean.Lang.HwFp] in
theorem DefAgree.refl {W : Nat} (D : DefSet) (p : BvWavePriv W) : DefAgree D p p :=
  ⟨fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ => rfl, fun _ => rfl⟩

omit [OpLean.Lang.HwFp] in
theorem DefAgree.symm {W : Nat} {D : DefSet} {p q : BvWavePriv W} (h : DefAgree D p q) :
    DefAgree D q p :=
  ⟨fun r hr l => (h.v r hr l).symm,
   fun r hr l => (h.a r hr l).symm,
   fun s hs => (h.s s hs).symm,
   fun hc => (h.scc hc).symm⟩

omit [OpLean.Lang.HwFp] in
theorem DefAgree.mono {W : Nat} {D E : DefSet} {p q : BvWavePriv W}
    (hle : D.le E = true) (h : DefAgree E p q) : DefAgree D p q :=
  ⟨fun r hr => h.v r (DefSet.le_v hle hr),
   fun r hr => h.a r (DefSet.le_a hle hr),
   fun s hs => h.s s (DefSet.le_s hle hs),
   fun hc => h.scc (DefSet.le_scc hle hc)⟩

omit [OpLean.Lang.HwFp] in
theorem DefAgree.regsAgree_of_codes {W : Nat} {codes : List Nat} {D : DefSet}
    {p q : BvWavePriv W} (hle : (DefSet.ofCodes codes).le D = true) (h : DefAgree D p q) :
    RegsAgree codes p q := by
  intro n hn
  have hmem := foldl_addCode_mem codes DefSet.empty hn
  unfold SbRegEq
  by_cases h1 : n < sbAgprOffset
  · simp only [h1, ↓reduceIte] at hmem ⊢
    exact h.v n (DefSet.le_v hle hmem)
  · by_cases h2 : n < sbSgprOffset
    · simp only [h1, h2, ↓reduceIte] at hmem ⊢
      exact h.a (n - sbAgprOffset) (DefSet.le_a hle hmem)
    · simp only [h1, h2, ↓reduceIte] at hmem ⊢
      exact h.s (n - sbSgprOffset) (DefSet.le_s hle hmem)

omit [OpLean.Lang.HwFp] in
theorem DefAgree.regsAgree_instrReadRegs {W : Nat} {arch : String} {ins : Cdna3Instr}
    {D : DefSet} {p q : BvWavePriv W}
    (hle : (instrDefReads arch ins).le D = true) (h : DefAgree D p q) :
    RegsAgree (instrReadRegs arch ins) p q := by
  have hle' : (DefSet.ofCodes (instrReadRegs arch ins)).le D = true := by
    simp only [instrDefReads, DefSet.le, Bool.and_eq_true] at hle
    have hscc0 : (DefSet.ofCodes (instrReadRegs arch ins)).scc = false := by
      have : ∀ (L : List Nat) (acc : DefSet), acc.scc = false →
          (L.foldl DefSet.addCode acc).scc = false := by
        intro L
        induction L with
        | nil => exact fun _ h0 => h0
        | cons x xs ih =>
            intro acc h0
            apply ih
            unfold DefSet.addCode
            split <;> first | exact h0 | (split <;> exact h0)
      exact this _ _ rfl
    simp only [DefSet.le, hscc0, Bool.not_false, Bool.true_or, Bool.and_true, Bool.and_eq_true]
    exact ⟨⟨hle.1.1.1, hle.1.1.2⟩, hle.1.2⟩
  exact h.regsAgree_of_codes hle'

/-- Two workgroup initial states agree on shared memory (`hbm`, `lds`), `kernarg`, and the
architecturally initialized unpadded ABI registers `entryDefs abi`. -/
def InitAgree {NW W : Nat} (abi : GAbiConfig) (st₁ st₂ : BvWorkgroupState NW W) : Prop :=
  st₁.hbm = st₂.hbm ∧
  st₁.lds = st₂.lds ∧
  st₁.kernarg = st₂.kernarg ∧
  ∀ w : Fin NW, DefAgree (entryDefs abi) (st₁.waves w) (st₂.waves w)

/-- Two workgroup launch states agree on shared memory (`hbm`, `lds`), `kernarg`, and the
architecturally initialized padded launch registers `launchDefs pad abi` (`UserSGPRInit16Bug`). -/
def LaunchAgree {NW W : Nat} (pad : Nat) (abi : GAbiConfig)
    (st₁ st₂ : BvWorkgroupState NW W) : Prop :=
  st₁.hbm = st₂.hbm ∧
  st₁.lds = st₂.lds ∧
  st₁.kernarg = st₂.kernarg ∧
  ∀ w : Fin NW, DefAgree (launchDefs pad abi) (st₁.waves w) (st₂.waves w)

/-- Workgroup state `st` agrees on all hardware-defined unpadded ABI inputs with
`abiInitBvWorkgroupState` (allowing arbitrary per-wave/per-lane junk in non-ABI registers and `scc`). -/
def AbiInitAgree {NW W : Nat} (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) (st : BvWorkgroupState NW W) : Prop :=
  InitAgree abi st (abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ)

/-- Workgroup state `st` agrees on all hardware-defined padded launch inputs with
`abiLaunchBvWorkgroupState` (allowing arbitrary per-wave/per-lane junk in reserved padding SGPRs
`s[2 .. 1+pad]`, all `s[16…]`, all `v[r ≥ 1]`, all `a[r]`, and `scc`).

**Full-wave launch assumption.** The workgroup state has `NW` waves of exactly `W` lanes and no EXEC
mask, so this predicate (like `abiLaunchBvWorkgroupState`) assumes every wave is launched with all
`W` lanes active (EXEC = all ones; workgroup size `NW * W`, a multiple of the wave size). Enforced
for the in-flight theorems by `OpLean.High.GKernel.launchOk NW W` (`wavefrontSize = W`,
`NW * W = reqdWorkgroupSize.1`, `reqdWorkgroupSize.2 = (1, 1)`), with the same
`.reqd_workgroup_size` declared in the emitted code object. -/
def AbiLaunchAgree {NW W : Nat} (pad : Nat) (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) (st : BvWorkgroupState NW W) : Prop :=
  LaunchAgree pad abi st (abiLaunchBvWorkgroupState pad NW W abi hbm kernarg wgX wgY wgZ)

-- ===========================================================================
-- 4. Arbitrary-LDS Initial & Launch States (`abiInitBvWorkgroupStateLds`)
-- ===========================================================================

/-- Hardware initial workgroup state with an arbitrary initial LDS contents `ldsInit` (keeping
`abiInitBvWaveState` at arity 7 so all 66 `SymbolicExec` simproc sites remain untouched). -/
def abiInitBvWorkgroupStateLds (NW W : Nat) (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) : BvWorkgroupState NW W :=
  { abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ with lds := ldsInit }

/-- Hardware padded launch workgroup state with an arbitrary initial LDS contents `ldsInit`. -/
def abiLaunchBvWorkgroupStateLds (pad NW W : Nat) (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) : BvWorkgroupState NW W :=
  { abiLaunchBvWorkgroupState pad NW W abi hbm kernarg wgX wgY wgZ with lds := ldsInit }

/-- Hardware-faithful launch predicate with arbitrary `ldsInit` AND arbitrary non-ABI register and
`scc` junk. Same **full-wave launch assumption** as `AbiLaunchAgree` (all `W` lanes of each of the
`NW` waves active, EXEC = all ones; enforced by `OpLean.High.GKernel.launchOk NW W`). -/
def AbiLaunchAgreeLds {NW W : Nat} (pad : Nat) (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) (st : BvWorkgroupState NW W) : Prop :=
  LaunchAgree pad abi st (abiLaunchBvWorkgroupStateLds pad NW W abi hbm ldsInit kernarg wgX wgY wgZ)

omit [OpLean.Lang.HwFp] in
@[simp] theorem launchDefs_zero (abi : GAbiConfig) : launchDefs 0 abi = entryDefs abi := rfl

omit [OpLean.Lang.HwFp] in
/-- Executing `userSgprPrologue pad abi` (`3 ≤ pad`) on any state agreeing on `launchDefs pad abi`
establishes `DefAgree (entryDefs abi)` with `salMovSgprs (userSgprPrologue pad abi)` — even when the
reserved padding SGPRs `s[2 .. 1+pad]` hold arbitrary per-wave hardware junk! -/
theorem salMovSgprs_userSgprPrologue_defAgree {W : Nat} (pad : Nat) (hpad : 3 ≤ pad)
    (abi : GAbiConfig) {p q : BvWavePriv W}
    (hL : DefAgree (launchDefs pad abi) p q) :
    DefAgree (entryDefs abi)
      { p with sgprs := salMovSgprs (userSgprPrologue pad abi) p.sgprs }
      { q with sgprs := salMovSgprs (userSgprPrologue pad abi) q.sgprs } where
  v := hL.v
  a := hL.a
  scc := fun hc => by simp [entryDefs] at hc
  s := by
    have hne : ∀ {a b : Nat}, a ≠ b → (a == b) = false := fun h => beq_false_of_ne h
    obtain ⟨args, kb, x, y, z, wi, rs⟩ := abi
    have hs0 : p.sgprs 0 = q.sgprs 0 :=
      hL.s 0 (by cases x <;> cases y <;> cases z <;>
        simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or,
          nat_testBit_one_shiftLeft, decide_true, Bool.true_or, Bool.or_true])
    have hs1 : p.sgprs 1 = q.sgprs 1 :=
      hL.s 1 (by cases x <;> cases y <;> cases z <;>
        simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or,
          nat_testBit_one_shiftLeft, decide_true, Bool.true_or, Bool.or_true])
    cases x <;> cases y <;> cases z
    · -- false, false, false
      intro s hs
      simp only [entryDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, Bool.or_eq_true,
        decide_eq_true_eq] at hs
      simp only [userSgprPrologue, numWgIds, Bool.false_eq_true, ↓reduceIte, List.range, List.map, List.append_nil, salMovSgprs]
      rcases hs with rfl | rfl
      · exact hs0
      · exact hs1
    · -- false, false, true
      intro s hs
      have h2p : p.sgprs (2 + pad) = q.sgprs (2 + pad) :=
        hL.s (2 + pad) (by simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, Nat.add_zero, decide_true, Bool.or_true])
      simp only [entryDefs, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, Nat.testBit_or, nat_testBit_one_shiftLeft, Bool.or_eq_true,
        decide_eq_true_eq] at hs
      simp only [userSgprPrologue, numWgIds, Bool.false_eq_true, ↓reduceIte, List.range, List.range.loop, List.map,
        List.cons_append, List.nil_append, salMovSgprs, bvSetIdx]
      rcases hs with (rfl | rfl) | h2
      · simp [hne (show 0 ≠ 2 + pad by omega), hs0]
      · simp [hne (show 1 ≠ 2 + pad by omega), hs1]
      · subst h2; simp [hne (show 2 ≠ 2 + pad by omega), h2p]
    · -- false, true, false
      intro s hs
      have h2p : p.sgprs (2 + pad) = q.sgprs (2 + pad) :=
        hL.s (2 + pad) (by simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, decide_true, Bool.or_true])
      simp only [entryDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, Bool.or_eq_true,
        decide_eq_true_eq] at hs
      simp only [userSgprPrologue, numWgIds, Bool.false_eq_true, ↓reduceIte, List.range, List.range.loop, List.map,
        List.cons_append, List.nil_append, salMovSgprs, bvSetIdx]
      rcases hs with (rfl | rfl) | h2
      · simp [hne (show 0 ≠ 2 + pad by omega), hs0]
      · simp [hne (show 1 ≠ 2 + pad by omega), hs1]
      · subst h2; simp [hne (show 2 ≠ 2 + pad by omega), h2p]
    · -- false, true, true
      intro s hs
      have h2p : p.sgprs (2 + pad) = q.sgprs (2 + pad) :=
        hL.s (2 + pad) (by simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, decide_true, Bool.or_true, Bool.true_or])
      have h3p : p.sgprs (2 + pad + 1) = q.sgprs (2 + pad + 1) :=
        hL.s (2 + pad + 1) (by simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, Nat.testBit_or, nat_testBit_one_shiftLeft, decide_true, Bool.or_true])
      simp only [entryDefs, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, Nat.testBit_or, nat_testBit_one_shiftLeft, Bool.or_eq_true,
        decide_eq_true_eq] at hs
      simp only [userSgprPrologue, numWgIds, Bool.false_eq_true, ↓reduceIte, List.range, List.range.loop, List.map,
        List.cons_append, List.nil_append, salMovSgprs, bvSetIdx]
      rcases hs with ((rfl | rfl) | h2) | h3
      · simp [hne (show 0 ≠ 2 + pad + 1 by omega), hne (show 0 ≠ 2 + pad by omega), hs0]
      · simp [hne (show 1 ≠ 2 + pad + 1 by omega), hne (show 1 ≠ 2 + pad by omega), hs1]
      · subst h2
        simp [hne (show 2 ≠ 2 + pad + 1 by omega), hne (show 2 ≠ 2 + pad by omega),
          hne (show 2 + pad ≠ 2 by omega), h2p]
      · subst h3
        simp [hne (show 3 ≠ 2 + pad + 1 by omega), hne (show 3 ≠ 2 + pad by omega),
          hne (show 2 + pad + 1 ≠ 2 by omega), h3p]
    · -- true, false, false
      intro s hs
      have h2p : p.sgprs (2 + pad) = q.sgprs (2 + pad) :=
        hL.s (2 + pad) (by simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, decide_true, Bool.or_true])
      simp only [entryDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, Bool.or_eq_true,
        decide_eq_true_eq] at hs
      simp only [userSgprPrologue, numWgIds, Bool.false_eq_true, ↓reduceIte, List.range, List.range.loop, List.map,
        List.cons_append, List.nil_append, salMovSgprs, bvSetIdx]
      rcases hs with (rfl | rfl) | h2
      · simp [hne (show 0 ≠ 2 + pad by omega), hs0]
      · simp [hne (show 1 ≠ 2 + pad by omega), hs1]
      · subst h2; simp [hne (show 2 ≠ 2 + pad by omega), h2p]
    · -- true, false, true
      intro s hs
      have h2p : p.sgprs (2 + pad) = q.sgprs (2 + pad) :=
        hL.s (2 + pad) (by simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, decide_true, Bool.or_true, Bool.true_or])
      have h3p : p.sgprs (2 + pad + 1) = q.sgprs (2 + pad + 1) :=
        hL.s (2 + pad + 1) (by simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, Nat.testBit_or, nat_testBit_one_shiftLeft, decide_true, Bool.or_true])
      simp only [entryDefs, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, Nat.testBit_or, nat_testBit_one_shiftLeft, Bool.or_eq_true,
        decide_eq_true_eq] at hs
      simp only [userSgprPrologue, numWgIds, Bool.false_eq_true, ↓reduceIte, List.range, List.range.loop, List.map,
        List.cons_append, List.nil_append, salMovSgprs, bvSetIdx]
      rcases hs with ((rfl | rfl) | h2) | h3
      · simp [hne (show 0 ≠ 2 + pad + 1 by omega), hne (show 0 ≠ 2 + pad by omega), hs0]
      · simp [hne (show 1 ≠ 2 + pad + 1 by omega), hne (show 1 ≠ 2 + pad by omega), hs1]
      · subst h2
        simp [hne (show 2 ≠ 2 + pad + 1 by omega), hne (show 2 ≠ 2 + pad by omega),
          hne (show 2 + pad ≠ 2 by omega), h2p]
      · subst h3
        simp [hne (show 3 ≠ 2 + pad + 1 by omega), hne (show 3 ≠ 2 + pad by omega),
          hne (show 2 + pad + 1 ≠ 2 by omega), h3p]
    · -- true, true, false
      intro s hs
      have h2p : p.sgprs (2 + pad) = q.sgprs (2 + pad) :=
        hL.s (2 + pad) (by simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, decide_true, Bool.or_true, Bool.true_or])
      have h3p : p.sgprs (3 + pad) = q.sgprs (3 + pad) :=
        hL.s (3 + pad) (by simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, decide_true, Bool.or_true])
      have h3p' : p.sgprs (2 + pad + 1) = q.sgprs (2 + pad + 1) := by
        simpa [show 2 + pad + 1 = 3 + pad by omega] using h3p
      simp only [entryDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, Bool.or_eq_true,
        decide_eq_true_eq] at hs
      simp only [userSgprPrologue, numWgIds, Bool.false_eq_true, ↓reduceIte, List.range, List.range.loop, List.map,
        List.cons_append, List.nil_append, salMovSgprs, bvSetIdx]
      rcases hs with ((rfl | rfl) | h2) | h3
      · simp [hne (show 0 ≠ 2 + pad + 1 by omega), hne (show 0 ≠ 2 + pad by omega), hs0]
      · simp [hne (show 1 ≠ 2 + pad + 1 by omega), hne (show 1 ≠ 2 + pad by omega), hs1]
      · subst h2
        simp [hne (show 2 ≠ 2 + pad + 1 by omega), hne (show 2 ≠ 2 + pad by omega),
          hne (show 2 + pad ≠ 2 by omega), h2p]
      · subst h3
        simp [hne (show 3 ≠ 2 + pad + 1 by omega), hne (show 3 ≠ 2 + pad by omega),
          hne (show 2 + pad + 1 ≠ 2 by omega), h3p']
    · -- true, true, true
      intro s hs
      have h2p : p.sgprs (2 + pad) = q.sgprs (2 + pad) :=
        hL.s (2 + pad) (by simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, decide_true, Bool.or_true, Bool.true_or])
      have h3p : p.sgprs (3 + pad) = q.sgprs (3 + pad) :=
        hL.s (3 + pad) (by simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, decide_true, Bool.or_true, Bool.true_or])
      have h3p' : p.sgprs (2 + pad + 1) = q.sgprs (2 + pad + 1) := by
        simpa [show 2 + pad + 1 = 3 + pad by omega] using h3p
      have h4p : p.sgprs (2 + pad + 1 + 1) = q.sgprs (2 + pad + 1 + 1) :=
        hL.s (2 + pad + 1 + 1) (by simp only [launchDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, decide_true, Bool.or_true])
      have h4p' : p.sgprs (2 + pad + 2) = q.sgprs (2 + pad + 2) := by
        simpa [show 2 + pad + 2 = 2 + pad + 1 + 1 by omega] using h4p
      simp only [entryDefs, Bool.false_eq_true, ↓reduceIte, Nat.testBit_or, nat_testBit_one_shiftLeft, Bool.or_eq_true,
        decide_eq_true_eq] at hs
      simp only [userSgprPrologue, numWgIds, Bool.false_eq_true, ↓reduceIte, List.range, List.range.loop, List.map,
        List.cons_append, List.nil_append, salMovSgprs, bvSetIdx]
      rcases hs with (((rfl | rfl) | h2) | h3) | h4
      · simp [hne (show 0 ≠ 2 + pad + 2 by omega),
          hne (show 0 ≠ 2 + pad + 1 by omega),
          hne (show 0 ≠ 2 + pad by omega), hs0]
      · simp [hne (show 1 ≠ 2 + pad + 2 by omega),
          hne (show 1 ≠ 2 + pad + 1 by omega),
          hne (show 1 ≠ 2 + pad by omega), hs1]
      · subst h2
        simp [hne (show 2 ≠ 2 + pad + 2 by omega),
          hne (show 2 ≠ 2 + pad + 1 by omega),
          hne (show 2 ≠ 2 + pad by omega),
          hne (show 2 + pad ≠ 2 by omega), h2p]
      · subst h3
        simp [hne (show 3 ≠ 2 + pad + 2 by omega),
          hne (show 3 ≠ 2 + pad + 1 by omega),
          hne (show 3 ≠ 2 + pad by omega),
          hne (show 2 + pad + 1 ≠ 2 by omega), h3p']
      · subst h4
        simp [hne (show 2 + 1 + 1 ≠ 2 + pad + 2 by omega),
          hne (show 2 + 1 + 1 ≠ 2 + pad + 1 by omega),
          hne (show 2 + 1 + 1 ≠ 2 + pad by omega),
          hne (show 2 + pad + 2 ≠ 3 by omega),
          hne (show 2 + pad + 2 ≠ 2 by omega), h4p']

-- ===========================================================================
-- 5. Instruction-Level `DefAgree` Transfer (`execBvInstr_with_scc`, `execBvInstr_defAgree`)
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem bvWriteSpanDwords_with_scc {W : Nat} (v : BvWaveState W) (b : Bool)
    (sp : GRegSpan) (n : Nat) (vals : Fin W → Nat → BitVec 32) :
    (bvWriteSpanDwords { v with scc := b } sp n vals).vgprs = (bvWriteSpanDwords v sp n vals).vgprs ∧
    (bvWriteSpanDwords { v with scc := b } sp n vals).agprs = (bvWriteSpanDwords v sp n vals).agprs ∧
    (bvWriteSpanDwords { v with scc := b } sp n vals).sgprs = (bvWriteSpanDwords v sp n vals).sgprs ∧
    (bvWriteSpanDwords { v with scc := b } sp n vals).lds = (bvWriteSpanDwords v sp n vals).lds ∧
    (bvWriteSpanDwords { v with scc := b } sp n vals).hbm = (bvWriteSpanDwords v sp n vals).hbm := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · funext l r; rw [bvWriteSpanDwords_vgprs, bvWriteSpanDwords_vgprs]
  · funext l r; rw [bvWriteSpanDwords_agprs, bvWriteSpanDwords_agprs]
  · funext s; rw [bvWriteSpanDwords_sgprs, bvWriteSpanDwords_sgprs]
  · rw [bvWriteSpanDwords_field (fun c => c.lds) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl),
        bvWriteSpanDwords_field (fun c => c.lds) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)]
  · rw [bvWriteSpanDwords_field (fun c => c.hbm) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl),
        bvWriteSpanDwords_field (fun c => c.hbm) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)]

/-- No `Cdna3Instr` reads `v.scc` inside `execBvInstr`: overriding `v.scc := b` leaves `.vgprs`,
`.agprs`, `.sgprs`, `.lds`, `.hbm` completely identical, and whenever `instrWritesScc ins = true`,
also produces the identical `.scc`. -/
theorem execBvInstr_with_scc {W : Nat} (ins : Cdna3Instr) (v : BvWaveState W) (b : Bool) :
    (execBvInstr ins { v with scc := b }).vgprs = (execBvInstr ins v).vgprs ∧
    (execBvInstr ins { v with scc := b }).agprs = (execBvInstr ins v).agprs ∧
    (execBvInstr ins { v with scc := b }).sgprs = (execBvInstr ins v).sgprs ∧
    (execBvInstr ins { v with scc := b }).lds = (execBvInstr ins v).lds ∧
    (execBvInstr ins { v with scc := b }).hbm = (execBvInstr ins v).hbm ∧
    (instrWritesScc ins = true → (execBvInstr ins { v with scc := b }).scc = (execBvInstr ins v).scc) := by
  cases ins
  case sLoad count sdst sbase offset =>
    simp only [execBvInstr, instrWritesScc]
    refine ⟨?_, ?_, ?_, ?_, ?_, fun h => Bool.noConfusion h⟩
    · rw [bvLoadKernargs_field (fun c => c.vgprs) (fun _ _ => rfl),
          bvLoadKernargs_field (fun c => c.vgprs) (fun _ _ => rfl)]
    · rw [bvLoadKernargs_field (fun c => c.agprs) (fun _ _ => rfl),
          bvLoadKernargs_field (fun c => c.agprs) (fun _ _ => rfl)]
    · funext s; rw [bvLoadKernargs_sgprs, bvLoadKernargs_sgprs]
    · rw [bvLoadKernargs_field (fun c => c.lds) (fun _ _ => rfl),
          bvLoadKernargs_field (fun c => c.lds) (fun _ _ => rfl)]
    · rw [bvLoadKernargs_field (fun c => c.hbm) (fun _ _ => rfl),
          bvLoadKernargs_field (fun c => c.hbm) (fun _ _ => rfl)]
  case vWmma m vdst srcA srcB accSrc =>
    simp only [execBvInstr, execWmma16x16x16Bf16, instrWritesScc]
    split
    · rename_i hW32
      have hfEq :
          (fun l ele =>
            let l32 : Fin 32 := hW32 ▸ l
            HwFp.wmmaDot
              (fun k => wmmaExtractBf16 (fun l' r => v.vgprs (hW32.symm ▸ l') r) (wmmaRowOf l32 ele) srcA.base k.val)
              (fun k => wmmaExtractBf16 (fun l' r => v.vgprs (hW32.symm ▸ l') r) (wmmaColOf l32) srcB.base k.val)
              (bvReadSpanDword { v with scc := b } accSrc l ele)) =
          (fun l ele =>
            let l32 : Fin 32 := hW32 ▸ l
            HwFp.wmmaDot
              (fun k => wmmaExtractBf16 (fun l' r => v.vgprs (hW32.symm ▸ l') r) (wmmaRowOf l32 ele) srcA.base k.val)
              (fun k => wmmaExtractBf16 (fun l' r => v.vgprs (hW32.symm ▸ l') r) (wmmaColOf l32) srcB.base k.val)
              (bvReadSpanDword v accSrc l ele)) := by
        funext l ele
        have hr : bvReadSpanDword { v with scc := b } accSrc l ele = bvReadSpanDword v accSrc l ele := by
          cases accSrc.kind <;> rfl
        rw [hr]
      rw [hfEq]
      have hsp := bvWriteSpanDwords_with_scc v b vdst 8
        (fun l ele =>
          let l32 : Fin 32 := hW32 ▸ l
          HwFp.wmmaDot
            (fun k => wmmaExtractBf16 (fun l' r => v.vgprs (hW32.symm ▸ l') r) (wmmaRowOf l32 ele) srcA.base k.val)
            (fun k => wmmaExtractBf16 (fun l' r => v.vgprs (hW32.symm ▸ l') r) (wmmaColOf l32) srcB.base k.val)
            (bvReadSpanDword v accSrc l ele))
      exact ⟨hsp.1, hsp.2.1, hsp.2.2.1, hsp.2.2.2.1, hsp.2.2.2.2, fun h => Bool.noConfusion h⟩
    · exact ⟨rfl, rfl, rfl, rfl, rfl, fun h => Bool.noConfusion h⟩
  case vAlu op dst srcs =>
    simp only [execBvInstr, instrWritesScc]
    have hread : ∀ sp l, bvReadSpanDword { v with scc := b } sp l 0 = bvReadSpanDword v sp l 0 := by
      intro sp l; cases sp.kind <;> rfl
    simp only [hread]
    have hsp := bvWriteSpanDwords_with_scc v b dst 1 (fun l _ =>
      bvEvalValuOp op
        (bvReadSpanDword v (srcs[0]?.getD (GRegSpan.v 0)) l 0)
        (bvReadSpanDword v (srcs[1]?.getD (GRegSpan.v 0)) l 0)
        (bvReadSpanDword v (srcs[2]?.getD (GRegSpan.v 0)) l 0))
    exact ⟨hsp.1, hsp.2.1, hsp.2.2.1, hsp.2.2.2.1, hsp.2.2.2.2, fun h => Bool.noConfusion h⟩
  case vAluOp op dst srcs =>
    simp only [execBvInstr, instrWritesScc]
    have hsrc : ∀ s l, bvEvalValuSrc { v with scc := b } l s = bvEvalValuSrc v l s := by
      intro s l; cases s with
      | imm _ => rfl
      | reg sp => cases sp.kind <;> rfl
    simp only [hsrc]
    have hsp := bvWriteSpanDwords_with_scc v b dst 1 (fun l _ =>
      bvEvalValuOp op
        (bvEvalValuSrc v l (srcs[0]?.getD (.imm 0)))
        (bvEvalValuSrc v l (srcs[1]?.getD (.imm 0)))
        (bvEvalValuSrc v l (srcs[2]?.getD (.imm 0))))
    exact ⟨hsp.1, hsp.2.1, hsp.2.2.1, hsp.2.2.2.1, hsp.2.2.2.2, fun h => Bool.noConfusion h⟩
  case vMfma m vdst srcA srcB accSrc =>
    simp only [execBvInstr, instrWritesScc]
    have hread : ∀ sp l, bvReadSpanDword { v with scc := b } sp l 0 = bvReadSpanDword v sp l 0 := by
      intro sp l; cases sp.kind <;> rfl
    simp only [hread]
    have hsp := bvWriteSpanDwords_with_scc v b vdst 1 (fun l _ =>
      f32Add (f32Mul (bvReadSpanDword v srcA l 0) (bvReadSpanDword v srcB l 0))
        (bvReadSpanDword v accSrc l 0))
    exact ⟨hsp.1, hsp.2.1, hsp.2.2.1, hsp.2.2.2.1, hsp.2.2.2.2, fun h => Bool.noConfusion h⟩
  case bufferLoad w vdata vaddr srsrc soffset =>
    simp only [execBvInstr, instrWritesScc]
    have hsp := bvWriteSpanDwords_with_scc v b vdata w.dwords (fun l d =>
      v.hbm ((v.sgprs soffset).zeroExtend 64 + (v.vgprs l vaddr).zeroExtend 64 + BitVec.ofNat 64 (4 * d)))
    exact ⟨hsp.1, hsp.2.1, hsp.2.2.1, hsp.2.2.2.1, hsp.2.2.2.2, fun h => Bool.noConfusion h⟩
  case globalLoad w vdst vaddr saddr offset =>
    simp only [execBvInstr, instrWritesScc]
    have hsp := bvWriteSpanDwords_with_scc v b vdst w.dwords (fun l d =>
      v.hbm ((bvAddr64 (v.sgprs saddr) (v.sgprs (saddr + 1)) + BitVec.ofNat 64 offset) +
        (v.vgprs l vaddr).zeroExtend 64 + BitVec.ofNat 64 (4 * d)))
    exact ⟨hsp.1, hsp.2.1, hsp.2.2.1, hsp.2.2.2.1, hsp.2.2.2.2, fun h => Bool.noConfusion h⟩
  case dsRead w vdst addr offset =>
    simp only [execBvInstr, instrWritesScc]
    have hsp := bvWriteSpanDwords_with_scc v b vdst w.dwords (fun l d =>
      v.lds ((v.vgprs l addr).toNat + offset + 4 * d))
    exact ⟨hsp.1, hsp.2.1, hsp.2.2.1, hsp.2.2.2.1, hsp.2.2.2.2, fun h => Bool.noConfusion h⟩
  case dsSwizzle vdst addr offset =>
    simp only [execBvInstr, instrWritesScc]
    have hsp := bvWriteSpanDwords_with_scc v b vdst 1 (fun l _ =>
      if hW : 0 < W then v.vgprs ⟨dsSwizzleBitMode offset l.val % W, Nat.mod_lt _ hW⟩ addr else 0#32)
    exact ⟨hsp.1, hsp.2.1, hsp.2.2.1, hsp.2.2.2.1, hsp.2.2.2.2, fun h => Bool.noConfusion h⟩
  case globalStore w vsrc vaddr saddr offset =>
    have hread : (fun l d => bvReadSpanDword { v with scc := b } vsrc l d) =
        (fun l d => bvReadSpanDword v vsrc l d) := by
      funext l d; cases vsrc.kind <;> rfl
    simp [execBvInstr, instrWritesScc, hread]
  case bufferStore w vdata vaddr srsrc soffset =>
    have hread : (fun l d => bvReadSpanDword { v with scc := b } vdata l d) =
        (fun l d => bvReadSpanDword v vdata l d) := by
      funext l d; cases vdata.kind <;> rfl
    simp [execBvInstr, instrWritesScc, hread]
  case dsWrite w addr src offset =>
    have hread : (fun l d => bvReadSpanDword { v with scc := b } src l d) =
        (fun l d => bvReadSpanDword v src l d) := by
      funext l d; cases src.kind <;> rfl
    simp [execBvInstr, instrWritesScc, hread]
  all_goals
    simp [execBvInstr, instrWritesScc]

omit [OpLean.Lang.HwFp] in
theorem instrWmmaSrcVgpr_of_instrInflightWf {arch : String} {ins : Cdna3Instr}
    (hwf : instrInflightWf arch ins = true) : instrWmmaSrcVgpr ins = true := by
  cases ins <;> first
    | rfl
    | (simp only [instrInflightWf, instrWmmaSrcVgpr, Bool.and_eq_true] at hwf ⊢;
       exact ⟨hwf.1.2, hwf.2⟩)

/-- **Instruction-level `DefAgree` transfer.** If `v₁` and `v₂` share memory (`lds`, `hbm`) and
`kernarg`, and agree on `D ≥ instrDefReads arch ins`, then after executing `ins`:
1. `execBvInstr ins v₁` and `execBvInstr ins v₂` agree on `D.union (instrDefWrites ins)`;
2. their resulting `lds` and `hbm` memories are equal;
3. their dynamic memory footprints `instrFp` are equal; and
4. their control successors `cfgSucc` are equal. -/
theorem execBvInstr_defAgree {W : Nat} {arch : String} {ins : Cdna3Instr} {D : DefSet}
    {pos : CfgPos} {v₁ v₂ : BvWaveState W}
    (hwf : instrInflightWf arch ins = true)
    (hlanes : wmmaLanesOk W ins = true)
    (hR : (instrDefReads arch ins).le D = true)
    (hA : DefAgree D (privOfWaveState v₁) (privOfWaveState v₂))
    (hK : v₁.kernarg = v₂.kernarg) (hL : v₁.lds = v₂.lds) (hH : v₁.hbm = v₂.hbm) :
    DefAgree (D.union (instrDefWrites ins))
      (privOfWaveState (execBvInstr ins v₁)) (privOfWaveState (execBvInstr ins v₂)) ∧
    (execBvInstr ins v₁).lds = (execBvInstr ins v₂).lds ∧
    (execBvInstr ins v₁).hbm = (execBvInstr ins v₂).hbm ∧
    instrFp ins (privOfWaveState v₁) = instrFp ins (privOfWaveState v₂) ∧
    cfgSucc pos ins (execBvInstr ins v₁).scc = cfgSucc pos ins (execBvInstr ins v₂).scc := by
  have hRA : RegsAgree (instrReadRegs arch ins) (privOfWaveState v₁) (privOfWaveState v₂) :=
    hA.regsAgree_instrReadRegs hR
  obtain ⟨hH', hL'⟩ := execBvInstr_mem_sameMem hwf hH hL hRA
  have hFp := instrFp_congr hwf hRA
  let v₂' : BvWaveState W := { v₂ with scc := v₁.scc }
  have hRA' : RegsAgree (instrReadRegs arch ins) (privOfWaveState v₁) (privOfWaveState v₂') :=
    hRA
  have hw' := execBvInstr_writtenAgree_sameMem (v₁ := v₁) (v₂ := v₂')
    hwf (instrWmmaSrcVgpr_of_instrInflightWf hwf) hlanes hH hL hK rfl hRA'
  obtain ⟨hVg, hAg, hSg, _, _, hScW⟩ := execBvInstr_with_scc ins v₂ v₁.scc
  have hDA' : DefAgree (D.union (instrDefWrites ins))
      (privOfWaveState (execBvInstr ins v₁)) (privOfWaveState (execBvInstr ins v₂)) := by
    refine ⟨fun r hr l => ?_, fun r hr l => ?_, fun s hs => ?_, fun hc => ?_⟩
    · simp only [DefSet.union, Nat.testBit_or, instrDefWrites_v_testBit, Bool.or_eq_true] at hr
      cases hw : instrWritesVgpr ins r
      · have hDr : D.v.testBit r = true := by simpa [hw] using hr
        rw [privOfWaveState_vgprs, privOfWaveState_vgprs,
          execBvInstr_vgprs_frame ins v₁ l r hw, execBvInstr_vgprs_frame ins v₂ l r hw]
        exact hA.v r hDr l
      · rw [privOfWaveState_vgprs, privOfWaveState_vgprs, ← hVg]
        exact hw'.vgprs l r hw
    · simp only [DefSet.union, Nat.testBit_or, instrDefWrites_a_testBit, Bool.or_eq_true] at hr
      cases hw : instrWritesAgpr ins r
      · have hDr : D.a.testBit r = true := by simpa [hw] using hr
        rw [privOfWaveState_agprs, privOfWaveState_agprs,
          execBvInstr_agprs_frame ins v₁ l r hw, execBvInstr_agprs_frame ins v₂ l r hw]
        exact hA.a r hDr l
      · rw [privOfWaveState_agprs, privOfWaveState_agprs, ← hAg]
        exact hw'.agprs l r hw
    · simp only [DefSet.union, Nat.testBit_or, instrDefWrites_s_testBit, Bool.or_eq_true] at hs
      cases hw : instrWritesSgpr ins s
      · have hDs : D.s.testBit s = true := by simpa [hw] using hs
        rw [privOfWaveState_sgprs, privOfWaveState_sgprs,
          execBvInstr_sgprs_frame ins v₁ s hw, execBvInstr_sgprs_frame ins v₂ s hw]
        exact hA.s s hDs
      · rw [privOfWaveState_sgprs, privOfWaveState_sgprs, ← hSg]
        exact hw'.sgprs s hw
    · simp only [DefSet.union, instrDefWrites_scc, Bool.or_eq_true] at hc
      cases hw : instrWritesScc ins
      · have hDc : D.scc = true := by simpa [hw] using hc
        rw [privOfWaveState_scc, privOfWaveState_scc,
          execBvInstr_scc_frame ins v₁ hw, execBvInstr_scc_frame ins v₂ hw]
        exact hA.scc hDc
      · rw [privOfWaveState_scc, privOfWaveState_scc, ← hScW hw]
        exact hw'.scc
  have hSucc : cfgSucc pos ins (execBvInstr ins v₁).scc =
      cfgSucc pos ins (execBvInstr ins v₂).scc := by
    cases ins with
    | sCbranchScc1 tgt =>
        have hDscc : D.scc = true := DefSet.le_scc hR rfl
        have hscc : v₁.scc = v₂.scc := hA.scc hDscc
        simp only [execBvInstr, hscc]
    | sCbranchScc0 tgt =>
        have hDscc : D.scc = true := DefSet.le_scc hR rfl
        have hscc : v₁.scc = v₂.scc := hA.scc hDscc
        simp only [execBvInstr, hscc]
    | _ => simp [cfgSucc]
  exact ⟨hDA', hL', hH', hFp, hSucc⟩

-- ===========================================================================
-- 6. Static CFG `DefUse` Certificate Checker & Kildall Fixpoint Inference
-- ===========================================================================

/-- Must-defined register set at CFG position `p = (bid, idx)`, starting from block entry
certificate `cert[bid]` and accumulating `instrDefWrites` along `blk.instrs.take idx`. -/
def defsAt (prog : Cdna3Program) (cert : Array DefSet) (p : CfgPos) : DefSet :=
  let din := cert.getD p.1 DefSet.empty
  match prog.blocks[p.1]? with
  | none => din
  | some blk => (blk.instrs.take p.2).foldl (fun cur ins => cur.union (instrDefWrites ins)) din

/-- Check all instructions of a block starting from must-defined set `cur`:
1. `instrDefReads arch ins ≤ cur`;
2. if `ctrlTarget? ins = some t`, `t < cert.size` and `cert[t] ≤ cur'`, where
   `cur' = cur ∪ instrDefWrites ins`. -/
def checkInstrsDefOk (arch : String) (cert : Array DefSet) :
    List Cdna3Instr → DefSet → Bool
  | [], _ => true
  | ins :: rest, cur =>
      let cur' := cur.union (instrDefWrites ins)
      let tgtOk :=
        match ctrlTarget? ins with
        | none => true
        | some t => decide (t < cert.size) && (cert.getD t DefSet.empty).le cur'
      (instrDefReads arch ins).le cur && tgtOk && checkInstrsDefOk arch cert rest cur'

def checkBlocksDefOk (arch : String) (cert : Array DefSet) :
    Nat → List Cdna3Block → Bool
  | _, [] => true
  | i, blk :: rest =>
      checkInstrsDefOk arch cert blk.instrs (cert.getD i DefSet.empty) &&
        checkBlocksDefOk arch cert (i + 1) rest

/-- **Decidable CFG `DefUse` certificate check** (`by decide +kernel`). -/
def defUseCheck (prog : Cdna3Program) (entryD : DefSet) (cert : Array DefSet) : Bool :=
  (cert.size == prog.blocks.length) &&
  decide (0 < cert.size → (cert.getD 0 DefSet.empty).le entryD = true) &&
  checkBlocksDefOk prog.arch cert 0 prog.blocks

/-- Untrusted Kildall forward must-define dataflow inference producing a `cert : Array DefSet`
suitable for `defUseCheck prog entryD cert`. -/
def inferDefCert (prog : Cdna3Program) (entryD : DefSet) : Array DefSet :=
  let n := prog.blocks.length
  if n == 0 then #[]
  else
    let topMask : Nat := spanBitMask 0 512
    let topSet : DefSet := ⟨topMask, topMask, topMask, true⟩
    let initArr : Array DefSet :=
      Array.ofFn (n := n) fun i => if i.val == 0 then entryD else topSet
    let rec loop (fuel : Nat) (arr : Array DefSet) : Array DefSet :=
      match fuel with
      | 0 => arr
      | fuel' + 1 =>
          let (arr', changed) :=
            prog.blocks.zipIdx.foldl
              (fun (acc : Array DefSet × Bool) (bi : Cdna3Block × Nat) =>
                let (blk, idx) := bi
                let cur0 := acc.1.getD idx DefSet.empty
                blk.instrs.foldl
                  (fun (st : (Array DefSet × Bool) × DefSet) ins =>
                    let ((a, ch), c) := st
                    let c' := c.union (instrDefWrites ins)
                    match ctrlTarget? ins with
                    | none => ((a, ch), c')
                    | some t =>
                        if h : t < a.size then
                          let oldT := a[t]
                          let newT := oldT.inter c'
                          if newT == oldT then ((a, ch), c')
                          else ((a.set t newT h, true), c')
                        else ((a, ch), c'))
                  (acc, cur0) |>.1)
              (arr, false)
          if changed then loop fuel' arr' else arr'
    loop (n + 4) initArr

-- ===========================================================================
-- 7. Soundness Lemmas for `defUseCheck`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
private theorem checkInstrsDefOk_at :
    ∀ (arch : String) (cert : Array DefSet) (instrs : List Cdna3Instr) (cur : DefSet)
      (idx : Nat) {ins : Cdna3Instr},
      checkInstrsDefOk arch cert instrs cur = true →
      instrs[idx]? = some ins →
      let dAt := (instrs.take idx).foldl (fun acc i => acc.union (instrDefWrites i)) cur
      (instrDefReads arch ins).le dAt = true ∧
        (∀ t, ctrlTarget? ins = some t →
          t < cert.size ∧ (cert.getD t DefSet.empty).le (dAt.union (instrDefWrites ins)) = true)
  | _, _, [], _, _, _, _, hget => by simp at hget
  | arch, cert, x :: rest, cur, 0, ins, hok, hget => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hget
      subst hget
      simp only [checkInstrsDefOk, Bool.and_eq_true] at hok
      obtain ⟨⟨hr, htgt⟩, _⟩ := hok
      refine ⟨hr, fun t ht => ?_⟩
      simp only [ht, Bool.and_eq_true, decide_eq_true_eq] at htgt
      exact htgt
  | arch, cert, x :: rest, cur, idx + 1, ins, hok, hget => by
      simp only [List.getElem?_cons_succ] at hget
      simp only [checkInstrsDefOk, Bool.and_eq_true] at hok
      exact checkInstrsDefOk_at arch cert rest (cur.union (instrDefWrites x)) idx hok.2 hget

omit [OpLean.Lang.HwFp] in
private theorem checkBlocksDefOk_at :
    ∀ (arch : String) (cert : Array DefSet) (base : Nat) (blks : List Cdna3Block)
      (k : Nat) {blk : Cdna3Block},
      checkBlocksDefOk arch cert base blks = true →
      blks[k]? = some blk →
      checkInstrsDefOk arch cert blk.instrs (cert.getD (base + k) DefSet.empty) = true
  | _, _, _, [], _, _, _, hget => by simp at hget
  | arch, cert, base, b :: rest, 0, blk, hok, hget => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hget
      subst hget
      simp only [checkBlocksDefOk, Bool.and_eq_true] at hok
      exact hok.1
  | arch, cert, base, b :: rest, k + 1, blk, hok, hget => by
      simp only [List.getElem?_cons_succ] at hget
      simp only [checkBlocksDefOk, Bool.and_eq_true] at hok
      have ih := checkBlocksDefOk_at arch cert (base + 1) rest k hok.2 hget
      simpa [Nat.add_assoc, Nat.add_comm 1 k] using ih

omit [OpLean.Lang.HwFp] in
theorem defUseCheck_entry {prog : Cdna3Program} {entryD : DefSet} {cert : Array DefSet}
    (h : defUseCheck prog entryD cert = true) :
    (defsAt prog cert (0, 0)).le entryD = true := by
  simp only [defUseCheck, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  obtain ⟨⟨hsz, hent⟩, _⟩ := h
  unfold defsAt
  cases hb0 : prog.blocks[0]? with
  | none =>
      have hlen0 : prog.blocks.length = 0 := by
        cases hbl : prog.blocks with
        | nil => rfl
        | cons _ _ => simp [hbl] at hb0
      have hsz0 : cert.size = 0 := by omega
      have hget0 : cert.getD 0 DefSet.empty = DefSet.empty := by
        simp [Array.getD, hsz0]
      rw [hget0]
      simp [DefSet.le, DefSet.empty]
  | some blk =>
      have hpos : 0 < cert.size := by
        have := (List.getElem?_eq_some_iff.1 hb0).1
        omega
      simp only [List.take_zero, List.foldl_nil]
      exact hent hpos

omit [OpLean.Lang.HwFp] in
theorem defUseCheck_instr {prog : Cdna3Program} {entryD : DefSet} {cert : Array DefSet}
    (h : defUseCheck prog entryD cert = true) {p : CfgPos} {ins : Cdna3Instr}
    (hins : cfgInstrAt prog p = some ins) :
    (instrDefReads prog.arch ins).le (defsAt prog cert p) = true ∧
      ∀ b q, cfgSucc p ins b = some q →
        (defsAt prog cert q).le ((defsAt prog cert p).union (instrDefWrites ins)) = true := by
  simp only [defUseCheck, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨hsz, _⟩, hblks⟩ := h
  unfold cfgInstrAt at hins
  cases hb : prog.blocks[p.1]? with
  | none => rw [hb] at hins; cases hins
  | some blk =>
      rw [hb] at hins
      have hblkOk := checkBlocksDefOk_at prog.arch cert 0 prog.blocks p.1 hblks hb
      simp only [Nat.zero_add] at hblkOk
      obtain ⟨hread, htgt⟩ := checkInstrsDefOk_at prog.arch cert blk.instrs
        (cert.getD p.1 DefSet.empty) p.2 hblkOk hins
      have hdAt : defsAt prog cert p =
          (blk.instrs.take p.2).foldl (fun acc i => acc.union (instrDefWrites i))
            (cert.getD p.1 DefSet.empty) := by
        simp [defsAt, hb]
      rw [← hdAt] at hread htgt
      refine ⟨hread, fun b q hsucc => ?_⟩
      have hnext_eq : defsAt prog cert (p.1, p.2 + 1) =
          (defsAt prog cert p).union (instrDefWrites ins) := by
        simp only [defsAt, hb, List.take_add_one, hins, Option.toList_some, List.foldl_append,
          List.foldl_cons, List.foldl_nil]
      cases ins with
      | sEndpgm => simp [cfgSucc] at hsucc
      | sBranch t =>
          simp only [cfgSucc, Option.some.injEq] at hsucc
          subst hsucc
          have ⟨_, hle_t⟩ := htgt t rfl
          have ht0 : defsAt prog cert (t, 0) = cert.getD t DefSet.empty := by
            unfold defsAt; cases prog.blocks[t]? <;> rfl
          rwa [ht0]
      | sCbranchScc1 t =>
          simp only [cfgSucc] at hsucc
          split at hsucc
          · simp only [Option.some.injEq] at hsucc; subst hsucc
            have ⟨_, hle_t⟩ := htgt t rfl
            have ht0 : defsAt prog cert (t, 0) = cert.getD t DefSet.empty := by
              unfold defsAt; cases prog.blocks[t]? <;> rfl
            rwa [ht0]
          · simp only [Option.some.injEq] at hsucc; subst hsucc
            rw [hnext_eq]; exact DefSet.le_refl _
      | sCbranchScc0 t =>
          simp only [cfgSucc] at hsucc
          split at hsucc
          · simp only [Option.some.injEq] at hsucc; subst hsucc
            have ⟨_, hle_t⟩ := htgt t rfl
            have ht0 : defsAt prog cert (t, 0) = cert.getD t DefSet.empty := by
              unfold defsAt; cases prog.blocks[t]? <;> rfl
            rwa [ht0]
          · simp only [Option.some.injEq] at hsucc; subst hsucc
            rw [hnext_eq]; exact DefSet.le_refl _
      | _ =>
          simp only [cfgSucc, Option.some.injEq] at hsucc
          subst hsucc
          rw [hnext_eq]; exact DefSet.le_refl _

end OpLean.Lang
