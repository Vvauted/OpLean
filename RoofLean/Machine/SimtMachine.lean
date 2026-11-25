/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Core.Cost
public import RoofLean.Core.IR
public import RoofLean.Layout.Swizzle
public import Mathlib.Data.Set.Basic

/-!
# BitVec 32/64 SIMT Warp Register Machine and Exact-Count Compiler

Formalizes a register-level 32-lane GPU SIMT warp execution model over raw `BitVec 32` /
`BitVec 64` words with:
* Explicit per-lane register files (`regs32`, `regs64`, `preds`), bounded HBM (`hbmSize`), and
  bounded SMEM (`smemSize`).
* Width-overflow predicates (`NoWrap32`, `NoWrapMul32`, `NoWrap64`) and memory bounds predicates
  (`InBoundsHbm`, `InBoundsSmem`, `InBoundsHbm4`).
* PTX-aligned instruction set (`SimtInstr`) with exact instruction counts, cycle latencies,
  128B sector transactions, and 32-bank SMEM replay counts.
* Flat instruction-list execution (`SimtProgExec`), structured AST execution (`SimtCodeExec`),
  exact-count lowering (`SimtCode.compile_sound`), and HBM frame preservation (`SimtProgExec.frame_modifies`).
-/

@[expose] public section

namespace RoofLean.Machine

/-! ## SIMT Execution Cost Record -/

/-- Exact machine cost combining instruction count, execution cycles, and `HardwareCost`. -/
@[ext]
structure SimtCost where
  instrCount : ℕ
  cycles : ℕ
  hw : HardwareCost
  deriving Repr, DecidableEq, Inhabited

namespace SimtCost

def zero : SimtCost where
  instrCount := 0
  cycles := 0
  hw := HardwareCost.zero

def seq (c₁ c₂ : SimtCost) : SimtCost where
  instrCount := c₁.instrCount + c₂.instrCount
  cycles := c₁.cycles + c₂.cycles
  hw := HardwareCost.seq c₁.hw c₂.hw

instance : Add SimtCost := ⟨seq⟩

def repeatN (k : ℕ) (c : SimtCost) : SimtCost where
  instrCount := k * c.instrCount
  cycles := k * c.cycles
  hw := HardwareCost.repeatN k c.hw

@[simp]
lemma add_def (c₁ c₂ : SimtCost) : c₁ + c₂ = seq c₁ c₂ := rfl

@[simp]
lemma seq_instrCount (c₁ c₂ : SimtCost) :
    (seq c₁ c₂).instrCount = c₁.instrCount + c₂.instrCount := rfl

@[simp]
lemma seq_cycles (c₁ c₂ : SimtCost) :
    (seq c₁ c₂).cycles = c₁.cycles + c₂.cycles := rfl

@[simp]
lemma seq_hw (c₁ c₂ : SimtCost) :
    (seq c₁ c₂).hw = HardwareCost.seq c₁.hw c₂.hw := rfl

theorem seq_assoc (c₁ c₂ c₃ : SimtCost) :
    seq (seq c₁ c₂) c₃ = seq c₁ (seq c₂ c₃) := by
  ext <;> simp [seq, Nat.add_assoc, HardwareCost.seq_assoc]

@[simp]
theorem zero_seq (c : SimtCost) : seq zero c = c := by
  ext <;> simp [seq, zero]

@[simp]
theorem seq_zero (c : SimtCost) : seq c zero = c := by
  ext <;> simp [seq, zero]

theorem repeatN_zero (c : SimtCost) : repeatN 0 c = zero := by
  ext <;> simp [repeatN, zero, HardwareCost.repeatN_zero_eq]

theorem repeatN_succ (k : ℕ) (c : SimtCost) :
    repeatN (k + 1) c = seq (repeatN k c) c := by
  ext <;> simp [repeatN, seq, Nat.add_mul, HardwareCost.repeatN_succ]

end SimtCost

/-! ## Warp Register State and Bounds/Overflow Predicates -/

/-- Per-lane GPU register file with `r32` 32-bit registers, `r64` 64-bit registers, and `rp` predicates. -/
structure LaneRegs (r32 r64 rp : ℕ) where
  regs32 : Fin r32 → BitVec 32
  regs64 : Fin r64 → BitVec 64
  preds : Fin rp → Bool

namespace LaneRegs

def set32 {r32 r64 rp : ℕ} (lr : LaneRegs r32 r64 rp) (dst : Fin r32) (v : BitVec 32) :
    LaneRegs r32 r64 rp :=
  { lr with regs32 := Function.update lr.regs32 dst v }

def set64 {r32 r64 rp : ℕ} (lr : LaneRegs r32 r64 rp) (dst : Fin r64) (v : BitVec 64) :
    LaneRegs r32 r64 rp :=
  { lr with regs64 := Function.update lr.regs64 dst v }

def setPred {r32 r64 rp : ℕ} (lr : LaneRegs r32 r64 rp) (dst : Fin rp) (b : Bool) :
    LaneRegs r32 r64 rp :=
  { lr with preds := Function.update lr.preds dst b }

end LaneRegs

/-- Full 32-lane SIMT warp state with bounded HBM and SMEM spaces. -/
structure SimtState (r32 r64 rp : ℕ) where
  hbm : ℕ → BitVec 32
  hbmSize : ℕ
  smem : ℕ → BitVec 32
  smemSize : ℕ
  lanes : Fin 32 → LaneRegs r32 r64 rp

/-- Explicit HBM write footprint frame for `SimtState`. -/
def SimtModifies {r32 r64 rp : ℕ} (allowed : Set ℕ) (s₁ s₂ : SimtState r32 r64 rp) : Prop :=
  ∀ a, a ∉ allowed → s₂.hbm a = s₁.hbm a

namespace SimtModifies

theorem refl {r32 r64 rp : ℕ} (allowed : Set ℕ) (s : SimtState r32 r64 rp) :
    SimtModifies allowed s s :=
  fun _ _ => rfl

theorem trans {r32 r64 rp : ℕ} {W₁ W₂ : Set ℕ} {s₁ s₂ s₃ : SimtState r32 r64 rp}
    (h₁ : SimtModifies W₁ s₁ s₂) (h₂ : SimtModifies W₂ s₂ s₃) :
    SimtModifies (W₁ ∪ W₂) s₁ s₃ := by
  intro a ha
  have ha₁ : a ∉ W₁ := fun h => ha (Or.inl h)
  have ha₂ : a ∉ W₂ := fun h => ha (Or.inr h)
  rw [h₂ a ha₂, h₁ a ha₁]

theorem mono {r32 r64 rp : ℕ} {W₁ W₂ : Set ℕ} {s₁ s₂ : SimtState r32 r64 rp}
    (hsub : W₁ ⊆ W₂) (h : SimtModifies W₁ s₁ s₂) : SimtModifies W₂ s₁ s₂ :=
  fun a ha => h a (fun hmem => ha (hsub hmem))

end SimtModifies

def NoWrap32 (a b : BitVec 32) : Prop := a.toNat + b.toNat < 2 ^ 32
def NoWrapMul32 (a b : BitVec 32) : Prop := a.toNat * b.toNat < 2 ^ 32
def NoWrap64 (a b : BitVec 64) : Prop := a.toNat + b.toNat < 2 ^ 64
def InBoundsHbm (sz : ℕ) (addr : BitVec 64) : Prop := addr.toNat < sz
def InBoundsSmem (sz : ℕ) (addr : BitVec 32) : Prop := addr.toNat < sz
def InBoundsHbm4 (sz : ℕ) (addr : BitVec 64) : Prop := addr.toNat + 3 < sz ∧ addr.toNat % 4 = 0

/-! ## PTX-Aligned Instruction Set & Operational Semantics -/

/-- PTX-aligned 32-lane SIMT instruction set. -/
inductive SimtInstr (r32 r64 rp : ℕ) where
  | mov32 (dst : Fin r32) (imm : BitVec 32)
  | add32 (dst s1 s2 : Fin r32)
  | add32Imm (dst s : Fin r32) (imm : BitVec 32)
  | sub32 (dst s1 s2 : Fin r32)
  | mul32 (dst s1 s2 : Fin r32)
  | mul32Mod (dst s1 s2 : Fin r32)
  | mulHi32Imm (dst s : Fin r32) (m : BitVec 32)
  | div32Imm (dst s : Fin r32) (d : BitVec 32)
  | shr32Imm (dst s : Fin r32) (shift : ℕ)
  | shl32Imm (dst s : Fin r32) (shift : ℕ)
  | xor32 (dst s1 s2 : Fin r32)
  | xor32Imm (dst s : Fin r32) (imm : BitVec 32)
  | madAddr64 (dst : Fin r64) (base : Fin r64) (idx : Fin r32) (stride : ℕ)
  | ldGlobal32 (dst : Fin r32) (addr : Fin r64)
  | stGlobal32 (addr : Fin r64) (src : Fin r32)
  | ldGlobal128 (d0 d1 d2 d3 : Fin r32) (addr : Fin r64)
  | stGlobal128 (addr : Fin r64) (s0 s1 s2 s3 : Fin r32)
  | ldShared32 (dst : Fin r32) (addr : Fin r32)
  | stShared32 (addr : Fin r32) (src : Fin r32)
  | barSync
  deriving Repr, DecidableEq

/-- Helper to update per-lane 32-bit register `dst`. -/
def mapLanes32 {r32 r64 rp : ℕ} (s : SimtState r32 r64 rp)
    (dst : Fin r32) (f : Fin 32 → LaneRegs r32 r64 rp → BitVec 32) : SimtState r32 r64 rp :=
  { s with lanes := fun l => (s.lanes l).set32 dst (f l (s.lanes l)) }

/-- Helper to update per-lane 64-bit register `dst`. -/
def mapLanes64 {r32 r64 rp : ℕ} (s : SimtState r32 r64 rp)
    (dst : Fin r64) (f : Fin 32 → LaneRegs r32 r64 rp → BitVec 64) : SimtState r32 r64 rp :=
  { s with lanes := fun l => (s.lanes l).set64 dst (f l (s.lanes l)) }

/-- Helper for 32-bank SMEM conflict replay count of a per-lane shared address register. -/
def smemReplaysOf {r32 r64 rp : ℕ} (s : SimtState r32 r64 rp) (addr : Fin r32) : ℕ :=
  extraReplaysOf (fun l => bankOf ((s.lanes l).regs32 addr).toNat)

/-- Write 4 consecutive 32-bit words per warp lane to HBM (`stGlobal128`). -/
def write4LanesHbm {r32 r64 rp : ℕ} (s : SimtState r32 r64 rp)
    (addr : Fin r64) (s0 s1 s2 s3 : Fin r32) : ℕ → BitVec 32 :=
  let h0 := applyWarpLanes s.hbm (fun l => ((s.lanes l).regs64 addr).toNat)
    (fun l => (s.lanes l).regs32 s0)
  let h1 := applyWarpLanes h0 (fun l => ((s.lanes l).regs64 addr).toNat + 1)
    (fun l => (s.lanes l).regs32 s1)
  let h2 := applyWarpLanes h1 (fun l => ((s.lanes l).regs64 addr).toNat + 2)
    (fun l => (s.lanes l).regs32 s2)
  applyWarpLanes h2 (fun l => ((s.lanes l).regs64 addr).toNat + 3)
    (fun l => (s.lanes l).regs32 s3)

lemma write4LanesHbm_outside {r32 r64 rp : ℕ} (s : SimtState r32 r64 rp)
    (addr : Fin r64) (s0 s1 s2 s3 : Fin r32) (a : ℕ)
    (ha : a ∉ { k | ∃ (l : Fin 32) (off : Fin 4), k = ((s.lanes l).regs64 addr).toNat + off.val }) :
    write4LanesHbm s addr s0 s1 s2 s3 a = s.hbm a := by
  have h0 : a ∉ Set.range (fun l => ((s.lanes l).regs64 addr).toNat) := by
    rintro ⟨l, hl⟩
    exact ha ⟨l, ⟨0, by decide⟩, by simpa using hl.symm⟩
  have h1 : a ∉ Set.range (fun l => ((s.lanes l).regs64 addr).toNat + 1) := by
    rintro ⟨l, hl⟩
    exact ha ⟨l, ⟨1, by decide⟩, by simpa using hl.symm⟩
  have h2 : a ∉ Set.range (fun l => ((s.lanes l).regs64 addr).toNat + 2) := by
    rintro ⟨l, hl⟩
    exact ha ⟨l, ⟨2, by decide⟩, by simpa using hl.symm⟩
  have h3 : a ∉ Set.range (fun l => ((s.lanes l).regs64 addr).toNat + 3) := by
    rintro ⟨l, hl⟩
    exact ha ⟨l, ⟨3, by decide⟩, by simpa using hl.symm⟩
  unfold write4LanesHbm
  rw [applyWarpLanes_outside _ (fun l => ((s.lanes l).regs64 addr).toNat + 3)
        (fun l => (s.lanes l).regs32 s3) a h3,
      applyWarpLanes_outside _ (fun l => ((s.lanes l).regs64 addr).toNat + 2)
        (fun l => (s.lanes l).regs32 s2) a h2,
      applyWarpLanes_outside _ (fun l => ((s.lanes l).regs64 addr).toNat + 1)
        (fun l => (s.lanes l).regs32 s1) a h1,
      applyWarpLanes_outside s.hbm (fun l => ((s.lanes l).regs64 addr).toNat)
        (fun l => (s.lanes l).regs32 s0) a h0]

/-- Single-step operational semantics for `SimtInstr`, checking overflow/bounds and charging
exact instructions, cycles, HBM traffic/transactions, SMEM bank replays, and write footprints. -/
inductive SimtStep {r32 r64 rp : ℕ} :
    SimtInstr r32 r64 rp → SimtState r32 r64 rp → SimtState r32 r64 rp → SimtCost → Set ℕ → Prop where
  | mov32 (dst : Fin r32) (imm : BitVec 32) (s : SimtState r32 r64 rp) :
      SimtStep (.mov32 dst imm) s
        (mapLanes32 s dst (fun _ _ => imm))
        { instrCount := 1, cycles := 1, hw := HardwareCost.zero } ∅
  | add32 (dst s1 s2 : Fin r32) (s : SimtState r32 r64 rp)
      (hnw : ∀ l, NoWrap32 ((s.lanes l).regs32 s1) ((s.lanes l).regs32 s2)) :
      SimtStep (.add32 dst s1 s2) s
        (mapLanes32 s dst (fun _ lr => lr.regs32 s1 + lr.regs32 s2))
        { instrCount := 1, cycles := 2, hw := HardwareCost.zero } ∅
  | add32Imm (dst src : Fin r32) (imm : BitVec 32) (s : SimtState r32 r64 rp)
      (hnw : ∀ l, NoWrap32 ((s.lanes l).regs32 src) imm) :
      SimtStep (.add32Imm dst src imm) s
        (mapLanes32 s dst (fun _ lr => lr.regs32 src + imm))
        { instrCount := 1, cycles := 2, hw := HardwareCost.zero } ∅
  | sub32 (dst s1 s2 : Fin r32) (s : SimtState r32 r64 rp) :
      SimtStep (.sub32 dst s1 s2) s
        (mapLanes32 s dst (fun _ lr => lr.regs32 s1 - lr.regs32 s2))
        { instrCount := 1, cycles := 2, hw := HardwareCost.zero } ∅
  | mul32 (dst s1 s2 : Fin r32) (s : SimtState r32 r64 rp)
      (hnw : ∀ l, NoWrapMul32 ((s.lanes l).regs32 s1) ((s.lanes l).regs32 s2)) :
      SimtStep (.mul32 dst s1 s2) s
        (mapLanes32 s dst (fun _ lr => lr.regs32 s1 * lr.regs32 s2))
        { instrCount := 1, cycles := 4, hw := HardwareCost.zero } ∅
  | mul32Mod (dst s1 s2 : Fin r32) (s : SimtState r32 r64 rp) :
      SimtStep (.mul32Mod dst s1 s2) s
        (mapLanes32 s dst (fun _ lr => lr.regs32 s1 * lr.regs32 s2))
        { instrCount := 1, cycles := 4, hw := HardwareCost.zero } ∅
  | mulHi32Imm (dst src : Fin r32) (m : BitVec 32) (s : SimtState r32 r64 rp) :
      SimtStep (.mulHi32Imm dst src m) s
        (mapLanes32 s dst (fun _ lr =>
          ((BitVec.setWidth 64 (lr.regs32 src) * BitVec.setWidth 64 m) >>> 32).setWidth 32))
        { instrCount := 1, cycles := 4, hw := HardwareCost.zero } ∅
  | div32Imm (dst src : Fin r32) (d : BitVec 32) (s : SimtState r32 r64 rp)
      (hd : 0 < d.toNat) :
      SimtStep (.div32Imm dst src d) s
        (mapLanes32 s dst (fun _ lr => lr.regs32 src / d))
        { instrCount := 1, cycles := 24, hw := HardwareCost.zero } ∅
  | shr32Imm (dst src : Fin r32) (shift : ℕ) (s : SimtState r32 r64 rp) :
      SimtStep (.shr32Imm dst src shift) s
        (mapLanes32 s dst (fun _ lr => lr.regs32 src >>> shift))
        { instrCount := 1, cycles := 2, hw := HardwareCost.zero } ∅
  | shl32Imm (dst src : Fin r32) (shift : ℕ) (s : SimtState r32 r64 rp) :
      SimtStep (.shl32Imm dst src shift) s
        (mapLanes32 s dst (fun _ lr => lr.regs32 src <<< shift))
        { instrCount := 1, cycles := 2, hw := HardwareCost.zero } ∅
  | xor32 (dst s1 s2 : Fin r32) (s : SimtState r32 r64 rp) :
      SimtStep (.xor32 dst s1 s2) s
        (mapLanes32 s dst (fun _ lr => lr.regs32 s1 ^^^ lr.regs32 s2))
        { instrCount := 1, cycles := 2, hw := HardwareCost.zero } ∅
  | xor32Imm (dst src : Fin r32) (imm : BitVec 32) (s : SimtState r32 r64 rp) :
      SimtStep (.xor32Imm dst src imm) s
        (mapLanes32 s dst (fun _ lr => lr.regs32 src ^^^ imm))
        { instrCount := 1, cycles := 2, hw := HardwareCost.zero } ∅
  | madAddr64 (dst base : Fin r64) (idx : Fin r32) (stride : ℕ) (s : SimtState r32 r64 rp)
      (hnw : ∀ l, ((s.lanes l).regs64 base).toNat + ((s.lanes l).regs32 idx).toNat * stride < 2 ^ 64) :
      SimtStep (.madAddr64 dst base idx stride) s
        (mapLanes64 s dst (fun _ lr =>
          BitVec.ofNat 64 ((lr.regs64 base).toNat + (lr.regs32 idx).toNat * stride)))
        { instrCount := 1, cycles := 4, hw := HardwareCost.zero } ∅
  | ldGlobal32 (dst : Fin r32) (addr : Fin r64) (s : SimtState r32 r64 rp)
      (hib : ∀ l, InBoundsHbm s.hbmSize ((s.lanes l).regs64 addr)) :
      SimtStep (.ldGlobal32 dst addr) s
        (mapLanes32 s dst (fun _ lr => s.hbm (lr.regs64 addr).toNat))
        { instrCount := 1
          cycles := 30
          hw := { hbmReadElems := 32
                  hbmWriteElems := 0
                  hbmTransactions := warpTransactions (fun l => ((s.lanes l).regs64 addr).toNat)
                  smemExtraReplays := 0
                  flops := 0
                  syncBarriers := 0
                  span := 1 } }
        ∅
  | stGlobal32 (addr : Fin r64) (src : Fin r32) (s : SimtState r32 r64 rp)
      (hib : ∀ l, InBoundsHbm s.hbmSize ((s.lanes l).regs64 addr)) :
      SimtStep (.stGlobal32 addr src) s
        { s with
          hbm := applyWarpLanes s.hbm
            (fun l => ((s.lanes l).regs64 addr).toNat)
            (fun l => (s.lanes l).regs32 src) }
        { instrCount := 1
          cycles := 30
          hw := { hbmReadElems := 0
                  hbmWriteElems := 32
                  hbmTransactions := warpTransactions (fun l => ((s.lanes l).regs64 addr).toNat)
                  smemExtraReplays := 0
                  flops := 0
                  syncBarriers := 0
                  span := 1 } }
        (Set.range (fun l => ((s.lanes l).regs64 addr).toNat))
  | ldGlobal128 (d0 d1 d2 d3 : Fin r32) (addr : Fin r64) (s : SimtState r32 r64 rp)
      (hib : ∀ l, InBoundsHbm4 s.hbmSize ((s.lanes l).regs64 addr)) :
      SimtStep (.ldGlobal128 d0 d1 d2 d3 addr) s
        { s with
          lanes := fun l =>
            let base := ((s.lanes l).regs64 addr).toNat
            ((((s.lanes l).set32 d0 (s.hbm base)).set32 d1 (s.hbm (base + 1))).set32 d2
              (s.hbm (base + 2))).set32 d3 (s.hbm (base + 3)) }
        { instrCount := 1
          cycles := 30
          hw := { hbmReadElems := 128
                  hbmWriteElems := 0
                  hbmTransactions := 4 * warpTransactions (fun l => ((s.lanes l).regs64 addr).toNat)
                  smemExtraReplays := 0
                  flops := 0
                  syncBarriers := 0
                  span := 1 } }
        ∅
  | stGlobal128 (addr : Fin r64) (s0 s1 s2 s3 : Fin r32) (s : SimtState r32 r64 rp)
      (hib : ∀ l, InBoundsHbm4 s.hbmSize ((s.lanes l).regs64 addr)) :
      SimtStep (.stGlobal128 addr s0 s1 s2 s3) s
        { s with hbm := write4LanesHbm s addr s0 s1 s2 s3 }
        { instrCount := 1
          cycles := 30
          hw := { hbmReadElems := 0
                  hbmWriteElems := 128
                  hbmTransactions := 4 * warpTransactions (fun l => ((s.lanes l).regs64 addr).toNat)
                  smemExtraReplays := 0
                  flops := 0
                  syncBarriers := 0
                  span := 1 } }
        { k | ∃ (l : Fin 32) (off : Fin 4), k = ((s.lanes l).regs64 addr).toNat + off.val }
  | ldShared32 (dst : Fin r32) (addr : Fin r32) (s : SimtState r32 r64 rp)
      (hib : ∀ l, InBoundsSmem s.smemSize ((s.lanes l).regs32 addr)) :
      SimtStep (.ldShared32 dst addr) s
        (mapLanes32 s dst (fun _ lr => s.smem (lr.regs32 addr).toNat))
        { instrCount := 1
          cycles := 4 + smemReplaysOf s addr
          hw := { hbmReadElems := 0
                  hbmWriteElems := 0
                  hbmTransactions := 0
                  smemExtraReplays := smemReplaysOf s addr
                  flops := 0
                  syncBarriers := 0
                  span := 1 } }
        ∅
  | stShared32 (addr src : Fin r32) (s : SimtState r32 r64 rp)
      (hib : ∀ l, InBoundsSmem s.smemSize ((s.lanes l).regs32 addr)) :
      SimtStep (.stShared32 addr src) s
        { s with
          smem := applyWarpLanes s.smem
            (fun l => ((s.lanes l).regs32 addr).toNat)
            (fun l => (s.lanes l).regs32 src) }
        { instrCount := 1
          cycles := 4 + smemReplaysOf s addr
          hw := { hbmReadElems := 0
                  hbmWriteElems := 0
                  hbmTransactions := 0
                  smemExtraReplays := smemReplaysOf s addr
                  flops := 0
                  syncBarriers := 0
                  span := 1 } }
        ∅
  | barSync (s : SimtState r32 r64 rp) :
      SimtStep .barSync s s
        { instrCount := 1
          cycles := 5
          hw := { hbmReadElems := 0
                  hbmWriteElems := 0
                  hbmTransactions := 0
                  smemExtraReplays := 0
                  flops := 0
                  syncBarriers := 1
                  span := 1 } }
        ∅

lemma SimtStep.frame_modifies {r32 r64 rp : ℕ} {ins : SimtInstr r32 r64 rp}
    {s₁ s₂ : SimtState r32 r64 rp} {c : SimtCost} {W : Set ℕ}
    (h : SimtStep ins s₁ s₂ c W) : SimtModifies W s₁ s₂ := by
  cases h with
  | stGlobal32 addr src _ =>
      intro a ha
      exact applyWarpLanes_outside s₁.hbm
        (fun l => ((s₁.lanes l).regs64 addr).toNat)
        (fun l => (s₁.lanes l).regs32 src) a ha
  | stGlobal128 addr s0 s1 s2 s3 _ =>
      intro a ha
      exact write4LanesHbm_outside s₁ addr s0 s1 s2 s3 a ha
  | mov32 => intro _ _; rfl
  | add32 => intro _ _; rfl
  | add32Imm => intro _ _; rfl
  | sub32 => intro _ _; rfl
  | mul32 => intro _ _; rfl
  | mul32Mod => intro _ _; rfl
  | mulHi32Imm => intro _ _; rfl
  | div32Imm => intro _ _; rfl
  | shr32Imm => intro _ _; rfl
  | shl32Imm => intro _ _; rfl
  | xor32 => intro _ _; rfl
  | xor32Imm => intro _ _; rfl
  | madAddr64 => intro _ _; rfl
  | ldGlobal32 => intro _ _; rfl
  | ldGlobal128 => intro _ _; rfl
  | ldShared32 => intro _ _; rfl
  | stShared32 => intro _ _; rfl
  | barSync => intro _ _; rfl

lemma SimtStep.instrCount_one {r32 r64 rp : ℕ} {ins : SimtInstr r32 r64 rp}
    {s₁ s₂ : SimtState r32 r64 rp} {c : SimtCost} {W : Set ℕ}
    (h : SimtStep ins s₁ s₂ c W) : c.instrCount = 1 := by
  cases h <;> rfl

/-! ## Flat Instruction List Execution and Structured Compiler -/

/-- Flat PTX-aligned instruction stream (`SimtProg`). -/
abbrev SimtProg (r32 r64 rp : ℕ) := List (SimtInstr r32 r64 rp)

/-- Operational execution of a flat `SimtProg`. -/
inductive SimtProgExec {r32 r64 rp : ℕ} :
    SimtProg r32 r64 rp → SimtState r32 r64 rp → SimtState r32 r64 rp →
    SimtCost → Set ℕ → Prop where
  | nil (s : SimtState r32 r64 rp) :
      SimtProgExec [] s s SimtCost.zero ∅
  | cons {ins : SimtInstr r32 r64 rp} {rest : SimtProg r32 r64 rp}
      {s₁ s₂ s₃ : SimtState r32 r64 rp} {c₁ c₂ : SimtCost} {W₁ W₂ : Set ℕ} :
      SimtStep ins s₁ s₂ c₁ W₁ →
      SimtProgExec rest s₂ s₃ c₂ W₂ →
      SimtProgExec (ins :: rest) s₁ s₃ (SimtCost.seq c₁ c₂) (W₁ ∪ W₂)

theorem SimtProgExec.append {r32 r64 rp : ℕ}
    {p₁ p₂ : SimtProg r32 r64 rp} {s₁ s₂ s₃ : SimtState r32 r64 rp}
    {c₁ c₂ : SimtCost} {W₁ W₂ : Set ℕ}
    (h₁ : SimtProgExec p₁ s₁ s₂ c₁ W₁) (h₂ : SimtProgExec p₂ s₂ s₃ c₂ W₂) :
    SimtProgExec (p₁ ++ p₂) s₁ s₃ (SimtCost.seq c₁ c₂) (W₁ ∪ W₂) := by
  induction h₁ with
  | nil s =>
      simpa [SimtCost.zero_seq, Set.empty_union] using h₂
  | cons hstep _ ih =>
      have hres := SimtProgExec.cons hstep (ih h₂)
      simpa [SimtCost.seq_assoc, Set.union_assoc] using hres

theorem SimtProgExec.split {r32 r64 rp : ℕ}
    {p₁ p₂ : SimtProg r32 r64 rp} {s₁ s₃ : SimtState r32 r64 rp}
    {c : SimtCost} {W : Set ℕ}
    (h : SimtProgExec (p₁ ++ p₂) s₁ s₃ c W) :
    ∃ s₂ c₁ c₂ W₁ W₂,
      SimtProgExec p₁ s₁ s₂ c₁ W₁ ∧
      SimtProgExec p₂ s₂ s₃ c₂ W₂ ∧
      c = SimtCost.seq c₁ c₂ ∧ W = W₁ ∪ W₂ := by
  induction p₁ generalizing s₁ c W with
  | nil =>
      refine ⟨s₁, SimtCost.zero, c, ∅, W, SimtProgExec.nil s₁, h, ?_, ?_⟩
      · exact (SimtCost.zero_seq c).symm
      · exact (Set.empty_union W).symm
  | cons hd tl ih =>
      cases h with
      | cons hstep hrest =>
          obtain ⟨s₂, c₁, c₂, W₁, W₂, hp₁, hp₂, rfl, rfl⟩ := ih hrest
          exact ⟨s₂, SimtCost.seq _ c₁, c₂, _ ∪ W₁, W₂,
            SimtProgExec.cons hstep hp₁, hp₂,
            (SimtCost.seq_assoc _ c₁ c₂).symm, (Set.union_assoc _ W₁ W₂).symm⟩

theorem SimtProgExec.frame_modifies {r32 r64 rp : ℕ}
    {p : SimtProg r32 r64 rp} {s₁ s₂ : SimtState r32 r64 rp}
    {c : SimtCost} {W : Set ℕ}
    (h : SimtProgExec p s₁ s₂ c W) : SimtModifies W s₁ s₂ := by
  induction h with
  | nil s => exact SimtModifies.refl _ s
  | cons hstep _ ih => exact SimtModifies.trans (SimtStep.frame_modifies hstep) ih

theorem SimtProgExec.instrCount_eq_length {r32 r64 rp : ℕ}
    {p : SimtProg r32 r64 rp} {s₁ s₂ : SimtState r32 r64 rp}
    {c : SimtCost} {W : Set ℕ}
    (h : SimtProgExec p s₁ s₂ c W) : c.instrCount = p.length := by
  induction h with
  | nil _ => rfl
  | cons hstep _ ih =>
      simp [SimtCost.seq_instrCount, SimtStep.instrCount_one hstep, ih, Nat.add_comm]

/-- Structured SIMT program AST that lowers cleanly to flat `SimtProg`. -/
inductive SimtCode (r32 r64 rp : ℕ) where
  | nop
  | single (ins : SimtInstr r32 r64 rp)
  | seq (c₁ c₂ : SimtCode r32 r64 rp)
  | repeatLoop (k : ℕ) (body : SimtCode r32 r64 rp)

/-- Flatten structured `SimtCode` into a linear `SimtProg` instruction list. -/
def SimtCode.compile {r32 r64 rp : ℕ} : SimtCode r32 r64 rp → SimtProg r32 r64 rp
  | .nop => []
  | .single ins => [ins]
  | .seq c₁ c₂ => c₁.compile ++ c₂.compile
  | .repeatLoop 0 _ => []
  | .repeatLoop (k + 1) body => (SimtCode.repeatLoop k body).compile ++ body.compile

/-- Operational execution semantics for structured `SimtCode`. -/
inductive SimtCodeExec {r32 r64 rp : ℕ} :
    SimtCode r32 r64 rp → SimtState r32 r64 rp → SimtState r32 r64 rp →
    SimtCost → Set ℕ → Prop where
  | nop (s : SimtState r32 r64 rp) :
      SimtCodeExec .nop s s SimtCost.zero ∅
  | single {ins : SimtInstr r32 r64 rp} {s₁ s₂ : SimtState r32 r64 rp}
      {c : SimtCost} {W : Set ℕ} :
      SimtStep ins s₁ s₂ c W →
      SimtCodeExec (.single ins) s₁ s₂ c W
  | seq {cd₁ cd₂ : SimtCode r32 r64 rp} {s₁ s₂ s₃ : SimtState r32 r64 rp}
      {c₁ c₂ : SimtCost} {W₁ W₂ : Set ℕ} :
      SimtCodeExec cd₁ s₁ s₂ c₁ W₁ →
      SimtCodeExec cd₂ s₂ s₃ c₂ W₂ →
      SimtCodeExec (.seq cd₁ cd₂) s₁ s₃ (SimtCost.seq c₁ c₂) (W₁ ∪ W₂)
  | repeat_zero {body : SimtCode r32 r64 rp} (s : SimtState r32 r64 rp) :
      SimtCodeExec (.repeatLoop 0 body) s s SimtCost.zero ∅
  | repeat_succ {k : ℕ} {body : SimtCode r32 r64 rp} {s₁ s₂ s₃ : SimtState r32 r64 rp}
      {c₁ c₂ : SimtCost} {W₁ W₂ : Set ℕ} :
      SimtCodeExec (.repeatLoop k body) s₁ s₂ c₁ W₁ →
      SimtCodeExec body s₂ s₃ c₂ W₂ →
      SimtCodeExec (.repeatLoop (k + 1) body) s₁ s₃ (SimtCost.seq c₁ c₂) (W₁ ∪ W₂)

/-- Exact compilation soundness theorem (parallel to `cslib-frontier` WordRAM assembly preservation):
Structured execution of `code` matches flat `SimtProgExec` of `code.compile` with identical
final state, exact `SimtCost` (instruction count, cycles, HBM/SMEM hardware costs), and HBM footprint. -/
theorem SimtCode.compile_sound {r32 r64 rp : ℕ}
    (code : SimtCode r32 r64 rp) (s₁ s₂ : SimtState r32 r64 rp) (c : SimtCost) (W : Set ℕ) :
    SimtCodeExec code s₁ s₂ c W ↔ SimtProgExec code.compile s₁ s₂ c W := by
  constructor
  · intro h
    induction h with
    | nop s =>
        simp only [SimtCode.compile]
        exact SimtProgExec.nil s
    | single hstep =>
        simp only [SimtCode.compile]
        have h := SimtProgExec.cons hstep (SimtProgExec.nil _)
        simpa [SimtCost.seq_zero, Set.union_empty] using h
    | seq _ _ ih₁ ih₂ =>
        simp only [SimtCode.compile]
        exact SimtProgExec.append ih₁ ih₂
    | repeat_zero s =>
        simp only [SimtCode.compile]
        exact SimtProgExec.nil s
    | repeat_succ _ _ ih₁ ih₂ =>
        simp only [SimtCode.compile]
        exact SimtProgExec.append ih₁ ih₂
  · intro h
    induction code generalizing s₁ s₂ c W with
    | nop =>
        simp only [SimtCode.compile] at h
        cases h
        exact SimtCodeExec.nop _
    | single ins =>
        simp only [SimtCode.compile] at h
        cases h with
        | cons hstep hrest =>
            cases hrest
            simpa [SimtCost.seq_zero, Set.union_empty] using SimtCodeExec.single hstep
    | seq cd₁ cd₂ ih₁ ih₂ =>
        simp only [SimtCode.compile] at h
        obtain ⟨smid, c₁, c₂, W₁, W₂, hp₁, hp₂, rfl, rfl⟩ := SimtProgExec.split h
        exact SimtCodeExec.seq (ih₁ s₁ smid c₁ W₁ hp₁) (ih₂ smid s₂ c₂ W₂ hp₂)
    | repeatLoop k body ih =>
        induction k generalizing s₁ s₂ c W with
        | zero =>
            simp only [SimtCode.compile] at h
            cases h
            exact SimtCodeExec.repeat_zero _
        | succ m ihm =>
            simp only [SimtCode.compile] at h
            obtain ⟨smid, c₁, c₂, W₁, W₂, hp₁, hp₂, rfl, rfl⟩ := SimtProgExec.split h
            exact SimtCodeExec.repeat_succ (ihm s₁ smid c₁ W₁ hp₁) (ih smid s₂ c₂ W₂ hp₂)

end RoofLean.Machine
