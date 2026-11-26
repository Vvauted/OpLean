/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Core
public import RoofLean.Layout.Swizzle
public import RoofLean.AMDGPU.Cdna3
public import RoofLean.AMDGPU.LdsAudit

/-!
# LDS Swizzle Safety, HBM Coalescing & CDNA3 Hardware Realizability (`RoofLean.Lang.Layout`)

Provides static, modular layout and hardware-realizability checks over `GStmt` and `GKernel`:
* `GLayoutSafe`: conflict-free LDS discipline (`replays = 0`), positive coalesced transactions,
  valid CDNA3 `SRSRC` 4-SGPR descriptor alignment, width-matching vector spans, and operand arity.
* `GRealizable`: MI300X wave64 hardware realizability (`scratchBytes = 0`, `ldsBytes ≤ 65536`,
  VGPR/AGPR/SGPR within declared bounds and hardware caps, and occupancy `≥ minWaves`).
-/

@[expose] public section

namespace RoofLean.Lang

open RoofLean.AMDGPU

/-- Static well-formedness & zero-bank-conflict LDS / coalesced HBM layout predicate over `GStmt`. -/
def GLayoutSafe : GStmt → Prop
  | .skip | .comment _ | .waitVm _ | .waitLgkm _ | .waitBoth .. | .barrier => True
  | .letScalar dst op src0 src1 =>
      dst ≤ 101 ∧ src0 ≤ 101 ∧ (op = .mov → src1 = src1) ∧ (op ≠ .mov → src1 ≤ 101)
  | .valu dst op srcs _ =>
      dst.kind = .vgpr ∧ dst.count = 1 ∧ dst.base < 256 ∧
      (match op with
       | .mov | .exp => 1 ≤ srcs.length
       | .add | .xor => 2 ≤ srcs.length
       | .fma | .perm => 3 ≤ srcs.length)
  | .mfma accDst srcA srcB accSrc m n k _ =>
      accDst.count = 4 ∧ srcA.count = 2 ∧ srcB.count = 2 ∧ accSrc.count = 4 ∧
      0 < m ∧ 0 < n ∧ 0 < k
  | .hbmLoad dst addrVgpr srsrc soffset width tx elems =>
      0 < tx ∧ 0 < elems ∧ dst.kind ≠ .sgpr ∧ dst.count = width.dwords ∧
      dst.base + dst.count ≤ 256 ∧ addrVgpr < 256 ∧
      srsrc % 4 = 0 ∧ srsrc + 3 ≤ 101 ∧ soffset ≤ 101
  | .hbmLoadToLds addrVgpr srsrc soffset ldsOff _ tx elems =>
      0 < tx ∧ 0 < elems ∧ addrVgpr < 256 ∧
      srsrc % 4 = 0 ∧ srsrc + 3 ≤ 101 ∧ soffset ≤ 101 ∧ ldsOff < cdna3LdsBytesMax
  | .hbmStore src addrVgpr srsrc soffset width tx elems =>
      0 < tx ∧ 0 < elems ∧ src.kind ≠ .sgpr ∧ src.count = width.dwords ∧
      src.base + src.count ≤ 256 ∧ addrVgpr < 256 ∧
      srsrc % 4 = 0 ∧ srsrc + 3 ≤ 101 ∧ soffset ≤ 101
  | .ldsRead dst addrVgpr offset width _ replays =>
      replays = 0 ∧ dst.kind ≠ .sgpr ∧ dst.count = width.dwords ∧
      dst.base + dst.count ≤ 256 ∧ addrVgpr < 256 ∧ offset < cdna3LdsBytesMax
  | .ldsWrite addrVgpr src offset width _ replays =>
      replays = 0 ∧ src.kind ≠ .sgpr ∧ src.count = width.dwords ∧
      src.base + src.count ≤ 256 ∧ addrVgpr < 256 ∧ offset < cdna3LdsBytesMax
  | .seq s₁ s₂ => GLayoutSafe s₁ ∧ GLayoutSafe s₂
  | .ifScalar _ cond t e => cond ≤ 101 ∧ GLayoutSafe t ∧ GLayoutSafe e
  | .predSplit _ cond t e => cond ≤ 101 ∧ GLayoutSafe t ∧ GLayoutSafe e
  | .forRange _ iter lim _ body => iter ≤ 101 ∧ lim ≤ 101 ∧ GLayoutSafe body
  | .pingPong _ iter lim _ p p0 p1 e =>
      iter ≤ 101 ∧ lim ≤ 101 ∧
      GLayoutSafe p ∧ GLayoutSafe p0 ∧ GLayoutSafe p1 ∧ GLayoutSafe e
  | .ctaGrid _ _ waves body => 0 < waves ∧ GLayoutSafe body
  | .call _ body => GLayoutSafe body

/-- MI300X CDNA3 wave64 hardware realizability: zero scratch spills, LDS fit, register limits,
and minimum wave64 SIMD occupancy `minWaves`. -/
def GRealizable (k : GKernel) (minWaves : ℕ := 1) : Prop :=
  k.scratchBytes = 0 ∧
  k.ldsBytes ≤ cdna3LdsBytesMax ∧
  k.usedVgprs ≤ k.vgprCount ∧
  k.usedAgprs ≤ k.agprCount ∧
  k.usedSgprs ≤ k.sgprCount ∧
  k.vgprCount ≤ 256 ∧
  k.agprCount ≤ 256 ∧
  k.vgprCount + k.agprCount ≤ cdna3TotalVecRegsPerSimd ∧
  k.sgprCount ≤ cdna3MaxSgprs ∧
  minWaves ≤ cdna3WavesPerSimd k.vgprCount k.agprCount k.sgprCount

/-- Standard MI300X conflict-free 8×8 `b128` XOR swizzle theorem imported from `LdsAudit`. -/
theorem layout_b128_xor_conflict_free :
    ldsReplaysWave64_b128 (fun l : Fin 64 => swizzledB128Addr ⟨l.val / 8, by omega⟩ ⟨l.val % 8, by omega⟩) = 0 ∧
    ldsReplaysWave64_b128 (fun l : Fin 64 => swizzledB128Addr ⟨l.val % 8, by omega⟩ ⟨l.val / 8, by omega⟩) = 0 :=
  cdna3_lds_b128_swizzle_conflict_free id id

/-- Standard MI300X/Hopper 32×32 XOR-swizzled shared memory theorem imported from `Swizzle`. -/
theorem layout_b32_xor_conflict_free (r c : Fin 32) :
    isConflictFree (fun lane : Fin 32 => bankOf (swizzledSmemAddr r lane)) ∧
    isConflictFree (fun lane : Fin 32 => bankOf (swizzledSmemAddr lane c)) ∧
    extraReplaysOf (fun lane : Fin 32 => bankOf (swizzledSmemAddr lane c)) = 0 :=
  ⟨swizzled_row_conflictFree r, swizzled_col_conflictFree c,
   conflictFree_extraReplays_zero _ (swizzled_col_conflictFree c)⟩

end RoofLean.Lang
