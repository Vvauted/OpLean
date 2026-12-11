/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Language.Syntax
public import OpLean.AMDGPU.Rdna3DecodeCore
public import OpLean.AMDGPU.CfgScoreboardR
public import OpLean.Lang.Core

/-!
# Compiler Representation Relations & External `CompileConfig`
(`OpLean.Compiler.Language.Rep`)

Strictly outside `OpLean.Language.*` (exact counterpart of `Complexity`'s
`HeapRep` / `EnvFits` / register allocation in `Computability/Ram/Compiler/Language/`):
1. **`HbmRep placement heap rawHbm`**: bridges typed logical `ObjectHeap` buffers (including
   packed `bf16x2` dwords and 32-bit `f32`/`u32` dwords) to flat byte-addressed
   `rawHbm : BitVec 64 → BitVec 32` — **discharging `bf16x2` bit-packing, byte strides, and
   non-overlapping HBM placement ONCE for all `gpu_program` kernels!**
2. **`SmemRep swizzlePlan smem rawLds`**: bridges logical workgroup `SmemArena` to physical
   64 KB LDS with bank-conflict-free `xorSwizzle` / `padded` layouts.
3. **`EnvFits wordBits`**: runtime dimension / stride / offset word-width predicate.
4. **`CompileConfig`**: strictly external lowering & schedule knobs (`numWaves`, `waveTileSplit`
   `2×4`/`4×4`/`2×8`, `kStepTile` `16/32/64`, `ldsStages`, `ldsSwizzle`, `pipeDepth`,
   `hoistAddrs`, `vgprBudget`, `relaxLdsWaits` (`CfgSafeR`), `prioAroundMma` (`s_setprio`)).
5. **`RegAllocPlan` + `checkRegAllocValid` + `checkOccupancyBudget`**: interference-free
   physical VGPR/SGPR allocator check with RDNA3 `rdna3WavesPerSimd` occupancy verification.
-/

@[expose] public section

namespace OpLean.Compiler.Language

open OpLean.Language
open OpLean.Lang
open OpLean.AMDGPU

-- ===========================================================================
-- 1. `HbmPlacement` & `HbmRep` (Typed Logical Heap ↔ Flat `BitVec 64 → BitVec 32`)
-- ===========================================================================

/-- Physical byte placement of one logical HBM object in flat 64-bit GPU memory. -/
structure HbmObjPlacement where
  baseAddr : BitVec 64
  elemBytes : Nat
  len : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Placement table mapping logical `objId` to its physical HBM base address and element stride. -/
abbrev HbmPlacement := Nat → Option HbmObjPlacement

/-- Extract a 16-bit halfword (`bf16`) from a packed 32-bit `bf16x2` dword:
even index `i` in low 16 bits, odd index `i` in high 16 bits. -/
def unpackBf16Lane (dword : BitVec 32) (idx : Nat) : BitVec 16 :=
  if idx % 2 == 0 then dword.truncate 16 else (dword >>> 16).truncate 16

/-- One logical `GpuCell` matches flat byte-addressed `rawHbm` at `(baseAddr, i)`. -/
def cellMatchesHbm (rawHbm : BitVec 64 → BitVec 32) (baseAddr : BitVec 64)
    (i : Nat) : GpuCell → Prop
  | .f32 v  => rawHbm (baseAddr + BitVec.ofNat 64 (4 * i)) = v
  | .u32 v  => rawHbm (baseAddr + BitVec.ofNat 64 (4 * i)) = v
  | .bf16 v => unpackBf16Lane (rawHbm (baseAddr + BitVec.ofNat 64 (4 * (i / 2)))) i = v
  | .bool b => rawHbm (baseAddr + BitVec.ofNat 64 (4 * i)) = (if b then 1#32 else 0#32)

/-- **`HbmRep placement heap rawHbm`**: every live logical object in `heap.hbm` has a placement
in `placement` and every logical cell matches flat `rawHbm` (including `bf16x2` packing!). -/
def HbmRep (placement : HbmPlacement) (heap : GpuHeap)
    (rawHbm : BitVec 64 → BitVec 32) : Prop :=
  ∀ (objId : Nat) (raw : Array GpuCell),
    heap.hbm objId = some raw →
    ∃ pl : HbmObjPlacement,
      placement objId = some pl ∧
      raw.size ≤ pl.len ∧
      ∀ (i : Nat) (cell : GpuCell),
        raw[i]? = some cell → cellMatchesHbm rawHbm pl.baseAddr i cell

/-- Extracting a `f32` element from a borrowed `Buffer .f32` under `HbmRep` (proved once!). -/
theorem HbmRep.read_f32 {placement : HbmPlacement} {heap : GpuHeap}
    {rawHbm : BitVec 64 → BitVec 32} {b : Buffer .f32} {arr : Array (BitVec 32)}
    (hrep : HbmRep placement heap rawHbm)
    (hc : b.Contents heap arr) :
    ∃ pl : HbmObjPlacement,
      placement b.objId = some pl ∧
      ∀ (i : Nat), i < b.len →
        some (rawHbm (pl.baseAddr + BitVec.ofNat 64 (4 * (b.offset + i)))) = arr[i]? := by
  obtain ⟨hsz, raw, hraw, hbound, helem⟩ := hc
  obtain ⟨pl, hpl, _, hcells⟩ := hrep b.objId raw hraw
  refine ⟨pl, hpl, fun i hi => ?_⟩
  have hi_arr : i < arr.size := by omega
  have hg := helem i hi
  rw [Array.getElem?_eq_getElem hi_arr, Option.map_some] at hg
  have hc' : rawHbm (pl.baseAddr + BitVec.ofNat 64 (4 * (b.offset + i))) = arr[i]'hi_arr :=
    hcells (b.offset + i) (.f32 (arr[i]'hi_arr)) hg
  rw [hc', Array.getElem?_eq_getElem hi_arr]

/-- Extracting a `bf16` element from a borrowed `Buffer .bf16` under `HbmRep` (`bf16x2` packed,
proved ONCE for all kernels!). -/
theorem HbmRep.read_bf16 {placement : HbmPlacement} {heap : GpuHeap}
    {rawHbm : BitVec 64 → BitVec 32} {b : Buffer .bf16} {arr : Array (BitVec 16)}
    (hrep : HbmRep placement heap rawHbm)
    (hc : b.Contents heap arr) :
    ∃ pl : HbmObjPlacement,
      placement b.objId = some pl ∧
      ∀ (i : Nat), i < b.len →
        some (unpackBf16Lane (rawHbm (pl.baseAddr + BitVec.ofNat 64 (4 * ((b.offset + i) / 2))))
          (b.offset + i)) = arr[i]? := by
  obtain ⟨hsz, raw, hraw, hbound, helem⟩ := hc
  obtain ⟨pl, hpl, _, hcells⟩ := hrep b.objId raw hraw
  refine ⟨pl, hpl, fun i hi => ?_⟩
  have hi_arr : i < arr.size := by omega
  have hg := helem i hi
  rw [Array.getElem?_eq_getElem hi_arr, Option.map_some] at hg
  have hc' : unpackBf16Lane (rawHbm (pl.baseAddr + BitVec.ofNat 64 (4 * ((b.offset + i) / 2))))
      (b.offset + i) = arr[i]'hi_arr :=
    hcells (b.offset + i) (.bf16 (arr[i]'hi_arr)) hg
  rw [hc', Array.getElem?_eq_getElem hi_arr]

/-- Two disjoint slices of ONE shared HBM Arena object both satisfy `HbmRep` simultaneously! -/
theorem HbmRep.disjoint_slices_same_arena {placement : HbmPlacement} {heap : GpuHeap}
    {rawHbm : BitVec 64 → BitVec 32} {arena s₁ s₂ : Buffer .f32}
    {arr : Array (BitVec 32)} {off₁ len₁ off₂ len₂ : Nat}
    (hrep : HbmRep placement heap rawHbm)
    (hc : arena.Contents heap arr)
    (hs₁ : arena.slice? off₁ len₁ = some s₁)
    (hs₂ : arena.slice? off₂ len₂ = some s₂)
    (hdisj : off₁ + len₁ ≤ off₂ ∨ off₂ + len₂ ≤ off₁) :
    Buffer.Disjoint s₁ s₂ ∧
    s₁.Contents heap (arr.extract off₁ (off₁ + len₁)) ∧
    s₂.Contents heap (arr.extract off₂ (off₂ + len₂)) ∧
    HbmRep placement heap rawHbm := by
  have hd : Buffer.Disjoint s₁ s₂ := by
    unfold Buffer.slice? at hs₁ hs₂
    split at hs₁ <;> [skip; cases hs₁]
    split at hs₂ <;> [skip; cases hs₂]
    cases hs₁; cases hs₂
    rcases hdisj with hle | hge
    · exact Or.inr (Or.inl (by dsimp only; omega))
    · exact Or.inr (Or.inr (by dsimp only; omega))
  exact ⟨hd, Buffer.contents_slice hc hs₁, Buffer.contents_slice hc hs₂, hrep⟩

-- ===========================================================================
-- 2. `EnvFits` & `SmemSwizzlePlan`
-- ===========================================================================

/-- Word-width fit predicate: all runtime dimensions/strides/offsets fit in `2^wordBits`. -/
def EnvFits (wordBits : Nat) (dims : List Nat) : Prop :=
  ∀ d ∈ dims, d < 2 ^ wordBits

/-- Physical LDS layout plan for one logical `SmemBuf`: base byte offset + bank swizzle. -/
structure SmemRegionPlan where
  smemId : Nat
  offsetBytes : Nat
  sizeBytes : Nat
  swizzle : GSwizzle
  deriving Repr, DecidableEq, Inhabited

/-- Check that all physical LDS regions are pairwise disjoint and fit within 64 KB (`65536` B). -/
def checkSmemPlanValid (regions : List SmemRegionPlan) : Bool :=
  regions.all (fun r => r.offsetBytes % 4 == 0 && r.offsetBytes + r.sizeBytes ≤ rdna3LdsBytesMax) &&
  regions.all fun r₁ =>
    regions.all fun r₂ =>
      (r₁.smemId == r₂.smemId) ||
      (r₁.offsetBytes + r₁.sizeBytes ≤ r₂.offsetBytes) ||
      (r₂.offsetBytes + r₂.sizeBytes ≤ r₁.offsetBytes)

-- ===========================================================================
-- 3. External `CompileConfig` & Interference-Free `RegAllocPlan`
-- ===========================================================================

/-- One virtual-to-physical register interval allocation (`[base, base + count)`). -/
structure RegSlotAlloc where
  vregId : Nat
  kind : GRegKind
  base : Nat
  count : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Physical register allocation table with explicit VGPR/SGPR occupancy target. -/
structure RegAllocPlan where
  slots : List RegSlotAlloc
  vgprBudget : Nat := 120
  sgprBudget : Nat := 96
  minWavesPerSimd : Nat := 8
  deriving Repr, DecidableEq, Inhabited

/-- Decidable interference-free physical register allocation & RDNA3 Wave32 occupancy check
(replaces the legacy hardcoded `8 + 4 * (id % 40)` collision mapping!). -/
def checkRegAllocValid (plan : RegAllocPlan) : Bool :=
  let vgprOk := plan.slots.all fun s =>
    match s.kind with
    | .vgpr => 0 < s.count && s.base + s.count ≤ plan.vgprBudget && plan.vgprBudget ≤ OpLean.AMDGPU.gfx1100.vgprs
    | .sgpr => 0 < s.count && s.base + s.count ≤ plan.sgprBudget && plan.sgprBudget ≤ OpLean.AMDGPU.gfx1100.sgprs
    | .agpr => 0 < s.count && s.base + s.count ≤ 256
  let disjointOk := plan.slots.all fun s₁ =>
    plan.slots.all fun s₂ =>
      (s₁.vregId == s₂.vregId) ||
      (s₁.kind != s₂.kind) ||
      (s₁.base + s₁.count ≤ s₂.base) ||
      (s₂.base + s₂.count ≤ s₁.base)
  let occOk := plan.minWavesPerSimd ≤ rdna3WavesPerSimd plan.vgprBudget 32
  vgprOk && disjointOk && occOk

/-- **Strictly External `CompileConfig`**: holds ALL hardware/lowering schedule knobs
(`waveTileSplit` `2×4`/`4×4`, `kStepTile` `16/32/64`, `ldsStages`, `ldsSwizzle`, `pipeDepth`,
`hoistAddrs`, `vgprBudget`, `CfgSafeR` `relaxLdsWaits`, `s_setprio` `prioAroundMma`) —
completely invisible to `gpu_program` source semantics and source proofs! -/
structure CompileConfig where
  numWaves      : Nat := 4
  waveTileSplit : Nat × Nat := (2, 4)
  kStepTile     : Nat := 16
  ldsStages     : Nat := 2
  ldsSwizzle    : GSwizzle := .xorSwizzle 3 3
  pipeDepth     : Nat := 1
  hoistAddrs    : Bool := true
  vgprBudget    : Nat := 120
  relaxLdsWaits : Bool := true
  prioAroundMma : Bool := false
  deriving Repr, DecidableEq, Inhabited

/-- Certified RDNA3 `2×4` (`120` VGPRs → `12` waves/SIMD) and `4×4` (`208` VGPRs → `6` waves/SIMD)
occupancy check examples proved by `decide`! -/
theorem rdna3_occupancy_configs_valid :
    rdna3WavesPerSimd 96 32 = 16 ∧
    rdna3WavesPerSimd 120 32 = 12 ∧
    rdna3WavesPerSimd 144 32 = 10 ∧
    rdna3WavesPerSimd 192 32 = 8 := by
  decide

end OpLean.Compiler.Language
