/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Core
public import OpLean.Layout.Swizzle
public import OpLean.AMDGPU.Cdna3
public import OpLean.AMDGPU.Rdna3DecodeCore
public import OpLean.AMDGPU.LdsAudit

/-!
# LDS Swizzle Safety, HBM Coalescing, AMDHSA ABI & Hardware Realizability (`OpLean.Lang.Layout`)

Provides static, modular layout, ABI, and hardware-realizability checks over `GStmt` and `GKernel`:
* `GLayoutSafe`: conflict-free LDS discipline (`replays = 0`), positive coalesced transactions,
  valid CDNA3 `SRSRC`/`SBASE`/`SADDR` alignment, width-matching vector spans, and operand arity.
* `GAbiValid`: well-formedness and alignment of AMDHSA kernarg descriptors and workgroup limits.
* `GRealizable`: MI300X wave64 hardware realizability (`scratchBytes = 0`, `ldsBytes ≤ 65536`,
  VGPR/AGPR/SGPR within declared bounds and hardware caps, and occupancy `≥ minWaves`).
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

def isValidValuSrc : GValuSrc → Prop
  | .reg r =>
      match r.kind with
      | .sgpr => r.base ≤ 101 ∧ r.count = 1
      | .vgpr => r.base < 256 ∧ r.count = 1
      | .agpr => False
  | .imm k => k ≤ 64

def allValidValuSrcs : List GValuSrc → Prop
  | [] => True
  | s :: rest => isValidValuSrc s ∧ allValidValuSrcs rest

def isVgprSrc : GValuSrc → Prop
  | .reg r => r.kind = .vgpr ∧ r.base < 256 ∧ r.count = 1
  | .imm _ => False

def valuSrcSgprCount (xs : List GValuSrc) : Nat :=
  xs.foldl (fun acc s => match s with | .reg r => if r.kind == .sgpr then acc + 1 else acc | .imm _ => acc) 0

/-- Static well-formedness & zero-bank-conflict LDS / coalesced HBM layout predicate over `GStmt`. -/
def GLayoutSafe : GStmt → Prop
  | .skip | .comment _ | .waitVm _ | .waitLgkm _ | .waitBoth .. | .waitVs _ | .barrier => True
  | .letScalar dst op src0 src1 =>
      (2 ≤ dst ∧ dst ≤ 101) ∧
      (match op with
       | .mov => src0 ≤ 101 ∧ src1 = src1
       | .add | .sub | .cmpLt | .mul => src0 ≤ 101 ∧ src1 ≤ 101
       | .shl k | .addImm k => src0 ≤ 101 ∧ k ≤ 64 ∧ src1 = src1
       | .movk k => k < 65536 ∧ src0 = src0 ∧ src1 = src1)
  | .sLoad sdst count sbase offset =>
      (count = 1 ∨ count = 2 ∨ count = 4) ∧
      sbase % 2 = 0 ∧ sbase + 1 ≤ 101 ∧ sdst + count ≤ 102 ∧ offset % 4 = 0 ∧ offset < 2 ^ 20 ∧
      sbase = 0 ∧ 2 ≤ sdst
  | .valu dst op srcs _ =>
      dst.kind = .vgpr ∧ dst.count = 1 ∧ dst.base < 256 ∧
      (match op with
       | .mov | .exp | .frcp => 1 ≤ srcs.length
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax =>
           2 ≤ srcs.length ∧ (srcs[1]?.getD (GRegSpan.v 0)).kind = .vgpr
       | .mulLo => 2 ≤ srcs.length
       | .fma | .perm | .lshlAdd | .madU24 => 3 ≤ srcs.length)
  | .valuOp dst op srcs _ =>
      dst.kind = .vgpr ∧ dst.count = 1 ∧ dst.base < 256 ∧
      allValidValuSrcs srcs ∧
      (match op with
       | .mov | .exp | .frcp => 1 ≤ srcs.length
       | .add | .xor | .and_ | .shr | .shl
       | .fadd | .fsub | .fmul | .fmax =>
           match srcs with
           | _ :: s1 :: _ => isVgprSrc s1
           | _ => False
       | .mulLo => 2 ≤ srcs.length ∧ valuSrcSgprCount (srcs.take 2) ≤ 1
       | .fma | .perm | .lshlAdd | .madU24 =>
           3 ≤ srcs.length ∧ valuSrcSgprCount (srcs.take 3) ≤ 1)
  | .mfma accDst srcA srcB accSrc m n k _ =>
      accDst.count = 4 ∧ srcA.count = 2 ∧ srcB.count = 2 ∧ accSrc.count = 4 ∧
      0 < m ∧ 0 < n ∧ 0 < k
  | .wmma dst srcA srcB accSrc m n k _ =>
      dst.kind = .vgpr ∧ srcA.kind = .vgpr ∧ srcB.kind = .vgpr ∧ accSrc.kind = .vgpr ∧
      dst.count = 8 ∧ srcA.count = 8 ∧ srcB.count = 8 ∧ accSrc.count = 8 ∧
      dst.base + 8 ≤ 256 ∧ srcA.base + 8 ≤ 256 ∧ srcB.base + 8 ≤ 256 ∧ accSrc.base + 8 ≤ 256 ∧
      0 < m ∧ 0 < n ∧ 0 < k ∧ GRegSpan.wmmaRegsOk dst srcA srcB accSrc = true
  | .hbmLoad dst addrVgpr srsrc soffset width tx elems =>
      0 < tx ∧ 0 < elems ∧ dst.kind ≠ .sgpr ∧ dst.count = width.dwords ∧
      dst.base + dst.count ≤ 256 ∧ addrVgpr < 256 ∧
      srsrc % 4 = 0 ∧ srsrc + 3 ≤ 101 ∧ soffset ≤ 101
  | .hbmLoadToLds addrVgpr srsrc soffset ldsOff _ tx elems =>
      0 < tx ∧ 0 < elems ∧ addrVgpr < 256 ∧
      srsrc % 4 = 0 ∧ srsrc + 3 ≤ 101 ∧ soffset ≤ 101 ∧ ldsOff < cdna3LdsBytesMax ∧ ldsOff % 4 = 0
  | .hbmStore src addrVgpr srsrc soffset width tx elems =>
      0 < tx ∧ 0 < elems ∧ src.kind ≠ .sgpr ∧ src.count = width.dwords ∧
      src.base + src.count ≤ 256 ∧ addrVgpr < 256 ∧
      srsrc % 4 = 0 ∧ srsrc + 3 ≤ 101 ∧ soffset ≤ 101
  | .globalLoad dst vaddr saddr offset width tx elems =>
      0 < tx ∧ 0 < elems ∧ dst.kind ≠ .sgpr ∧ dst.count = width.dwords ∧
      dst.base + dst.count ≤ 256 ∧ vaddr < 256 ∧
      saddr % 2 = 0 ∧ saddr + 1 ≤ 101 ∧ offset < 4096 ∧ offset % 4 = 0
  | .globalStore src vaddr saddr offset width tx elems =>
      0 < tx ∧ 0 < elems ∧ src.kind ≠ .sgpr ∧ src.count = width.dwords ∧
      src.base + src.count ≤ 256 ∧ vaddr < 256 ∧
      saddr % 2 = 0 ∧ saddr + 1 ≤ 101 ∧ offset < 4096 ∧ offset % 4 = 0
  | .ldsRead dst addrVgpr offset width _ replays =>
      replays = 0 ∧ dst.kind ≠ .sgpr ∧ dst.count = width.dwords ∧
      dst.base + dst.count ≤ 256 ∧ addrVgpr < 256 ∧ offset < cdna3LdsBytesMax ∧ offset % 4 = 0
  | .ldsWrite addrVgpr src offset width _ replays =>
      replays = 0 ∧ src.kind ≠ .sgpr ∧ src.count = width.dwords ∧
      src.base + src.count ≤ 256 ∧ addrVgpr < 256 ∧ offset < cdna3LdsBytesMax ∧ offset % 4 = 0
  | .dsSwizzle dst srcVgpr offset =>
      dst.kind ≠ .sgpr ∧ dst.count = 1 ∧
      dst.base + 1 ≤ 256 ∧ srcVgpr < 256 ∧ offset < 65536
  | .seq s₁ s₂ => GLayoutSafe s₁ ∧ GLayoutSafe s₂
  | .ifScalar _ cond t e => cond ≤ 101 ∧ GLayoutSafe t ∧ GLayoutSafe e
  | .predSplit _ cond t e => cond ≤ 101 ∧ GLayoutSafe t ∧ GLayoutSafe e
  | .forRange _ iter lim _ body => (2 ≤ iter ∧ iter ≤ 101) ∧ lim ≤ 101 ∧ GLayoutSafe body
  | .pingPong _ iter lim _ p p0 p1 e =>
      (2 ≤ iter ∧ iter ≤ 101) ∧ lim ≤ 101 ∧
      GLayoutSafe p ∧ GLayoutSafe p0 ∧ GLayoutSafe p1 ∧ GLayoutSafe e
  | .ctaGrid _ _ waves body => 0 < waves ∧ GLayoutSafe body
  | .call _ body => GLayoutSafe body

/-- AMDHSA kernarg & workgroup/workitem ABI validity check for ELF64 metadata and descriptor emission. -/
def kernArgValid (kernargBytes : Nat) (arg : GKernArg) : Prop :=
  arg.offset + arg.size ≤ kernargBytes ∧
  match arg.kind with
  | .globalPtr _ => arg.size = 8 ∧ arg.offset % 8 = 0
  | .u32 => arg.size = 4 ∧ arg.offset % 4 = 0

def allKernArgsValid (kernargBytes : Nat) : List GKernArg → Prop
  | [] => True
  | a :: rest => kernArgValid kernargBytes a ∧ allKernArgsValid kernargBytes rest

/-- ABI validity. Besides well-formed kernel arguments, the launch must be one the initial state
`abiInitBvWaveState`/`abiInitBvWorkgroupState` describes: the kernarg segment pointer occupies
`s[0:1]` (it is enabled only when there are arguments; otherwise the workgroup IDs would start at
`s0`), `v0` holds only the X work-item ID (`vgprWorkitemIdMode = 0`; on gfx11 the Y/Z IDs would be
packed into `v0`), and the workgroup is one-dimensional (so that the X ID is the flat ID). -/
def GAbiValid (k : GKernel) : Prop :=
  k.abi.args ≠ [] ∧
  k.abi.kernargBytes % 8 = 0 ∧
  k.abi.vgprWorkitemIdMode ≤ 2 ∧
  k.abi.reqdWorkgroupSize.1 * k.abi.reqdWorkgroupSize.2.1 * k.abi.reqdWorkgroupSize.2.2 ≤
    k.maxFlatWorkgroupSize ∧
  allKernArgsValid k.abi.kernargBytes k.abi.args ∧
  k.abi.vgprWorkitemIdMode = 0 ∧ k.abi.reqdWorkgroupSize.2.1 = 1 ∧ k.abi.reqdWorkgroupSize.2.2 = 1

theorem gfx942_beq_gfx1100_false : (("gfx942" : String) == "gfx1100") = false := by decide

/-- Multi-arch (`gfx942` CDNA3 Wave64 and `gfx1100` RDNA3 Wave32) hardware realizability:
zero scratch spills, LDS fit, register limits, and minimum SIMD occupancy `minWaves`. -/
def GRealizable (k : GKernel) (minWaves : ℕ := 1) : Prop :=
  k.scratchBytes = 0 ∧
  (k.ldsBytes ≤ cdna3LdsBytesMax ∧ k.body.ldsStaticFit k.ldsBytes = true) ∧
  k.usedVgprs ≤ k.vgprCount ∧
  k.usedAgprs ≤ k.agprCount ∧
  k.usedSgprs ≤ k.sgprCount ∧
  k.vgprCount ≤ 256 ∧
  if k.arch == "gfx1100" then
    k.agprCount = 0 ∧
    k.sgprCount ≤ rdna3MaxSgprs ∧
    minWaves ≤ rdna3WavesPerSimd k.vgprCount k.wavefrontSize
  else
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

end OpLean.Lang
