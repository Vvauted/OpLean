/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncStraight
public import OpLean.High.AsyncTaggedDefs

/-!
# Instruction-Level Barrier Discipline of Lowered Kernels: Definitions
(`OpLean.High.AsyncLoweringDefs`)

The tile-level barrier checks of `BarrierBridge` are carried down to the instructions that
`lowerHStmtRawAux` emits for a cooperative-matrix kernel with hoisted addresses. This file fixes
the vocabulary:

* `MInv`: the register facts that the memory instructions of the lowered body rely on (workgroup
  ids, tensor base pointers, `u32` parameters, lane ids, and the hoisted staging pointers
  `v3`…`v7` while they are live).
* Instruction shapes: `isSliceWrite` (a staging write through the hoisted write pointer `v3`),
  `isStageRead` (a staging read through a hoisted fragment pointer), `isGlobalLoad`; and the
  register write-set predicates `instrKeepsBase`, `instrKeepsHoist`.
* `HStmt.asyncLeafOk`, `HStmt.asyncOk`: a decidable check that runs on the *lowered* code of every
  leaf of a kernel body. It confirms that each memory instruction has the shape that its
  `StrongIR` leaf prescribes and that no instruction overwrites a register of `MInv`.
-/

@[expose] public section

namespace OpLean.Lang


variable [OpLean.Lang.HwFp]

/-- `true` if the structured program contains a `barrier` statement. -/
def GStmt.hasBarrier : GStmt → Bool
  | .barrier => true
  | .seq s₁ s₂ => hasBarrier s₁ || hasBarrier s₂
  | .ctaGrid _ _ _ body => hasBarrier body
  | .call _ body => hasBarrier body
  | .ifScalar _ _ t e => hasBarrier t || hasBarrier e
  | .predSplit _ _ t e => hasBarrier t || hasBarrier e
  | .forRange _ _ _ _ body => hasBarrier body
  | .pingPong _ _ _ _ prolog p0 p1 epilog =>
      hasBarrier prolog || (hasBarrier p0 || (hasBarrier p1 || hasBarrier epilog))
  | _ => false
termination_by structural s => s

end OpLean.Lang

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

-- ===========================================================================
-- 1. The Machine-Register Invariant
-- ===========================================================================


variable [OpLean.Lang.HwFp]

/-- Register invariant of the lowered body of a hoisted cooperative-matrix kernel, for every wave
of the workgroup: `s2`/`s3` hold the workgroup ids, the pointer registers hold the tensor base
addresses, `s20 + j` holds `u32` parameter `j`, `v0` holds the global lane id, and, while `live`,
`v3`…`v7` hold the hoisted staging pointers computed by `emitMatrixAddrHoistPrologue`. -/
structure MInv (hk : HKernel) (NW : Nat) (hs : MatrixAddrHoistSpec) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (wgX wgY : Nat) (live : Bool) (st : BvWorkgroupState NW 32) : Prop where
  wgX_eq : ∀ w : Fin NW, (st.waves w).sgprs 2 = BitVec.ofNat 32 wgX
  wgY_eq : ∀ w : Fin NW, (st.waves w).sgprs 3 = BitVec.ofNat 32 wgY
  ptrs_eq : ∀ w : Fin NW, ∀ idx, idx < hk.tensors.length →
    bvAddr64 ((st.waves w).sgprs (physPtrSaddr idx)) ((st.waves w).sgprs (physPtrSaddr idx + 1)) =
      ptrs idx
  u32s_eq : ∀ w : Fin NW, ∀ j, j < hk.u32Params.length → (st.waves w).sgprs (20 + j) = u32s j
  lane_eq : ∀ w : Fin NW, ∀ l : Fin 32,
    (st.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)
  hoist : live = true → ∀ w : Fin NW, ∀ l : Fin 32,
    (st.waves w).vgprs l 3 = BitVec.ofNat 32 (512 * w.val + matSmemWriteOff l) ∧
    (st.waves w).vgprs l 4 = BitVec.ofNat 32
      (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 0 l) ∧
    (st.waves w).vgprs l 5 = BitVec.ofNat 32
      (512 * (hs.waveRowStride * (w.val >>> hs.waveRowColShift)) + matSmemFragOff 1 l) ∧
    (st.waves w).vgprs l 6 = BitVec.ofNat 32
      (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 0 l) ∧
    (st.waves w).vgprs l 7 = BitVec.ofNat 32
      (512 * (hs.waveColStride * (w.val &&& hs.waveColMask)) + matSmemFragOff 1 l)

-- ===========================================================================
-- 2. Instruction Shapes and Register Write Sets
-- ===========================================================================

/-- The instruction writes none of `s2`…`s35` (workgroup ids, tensor pointers, `u32` parameters)
and does not write `v0` (lane ids). -/
def instrKeepsBase (ins : Cdna3Instr) : Bool :=
  (List.range 34).all (fun i => !instrWritesSgpr ins (2 + i)) && !instrWritesVgpr ins 0

/-- The instruction writes none of the hoisted staging pointers `v3`…`v7`. -/
def instrKeepsHoist (ins : Cdna3Instr) : Bool :=
  (List.range 5).all (fun i => !instrWritesVgpr ins (3 + i))

/-- The instruction preserves `MInv … live`. -/
def instrKeeps (live : Bool) (ins : Cdna3Instr) : Bool :=
  instrKeepsBase ins && (!live || instrKeepsHoist ins)

/-- Loop counters live outside the scalar registers of `MInv`. -/
def loopCtrOk (it : Nat) : Bool := decide (36 ≤ it)

/-- A 128-bit staging write through the hoisted write pointer `v3` at byte offset `off`. -/
def isSliceWrite (off : Nat) : Cdna3Instr → Bool
  | .dsWrite .b128 3 _ o => o == off
  | _ => false

/-- A 128-bit staging read through address register `v[a₁]` or `v[a₂]` at byte offset `off`. -/
def isStageRead (a₁ a₂ off : Nat) : Cdna3Instr → Bool
  | .dsRead .b128 _ a o => (a == a₁ || a == a₂) && o == off
  | _ => false

/-- A global-memory load. -/
def isGlobalLoad : Cdna3Instr → Bool
  | .globalLoad .. => true
  | _ => false

-- ===========================================================================
-- 3. The Decidable Check on Lowered Leaves
-- ===========================================================================

/-- Static side conditions of a `storeMatrixTile` leaf under which the emitted address
computation has the closed form of `emitMatrixStoreAddrSpec_row_wg_execRO`, plus the check that
the address computation itself contains no memory instruction and no barrier. -/
def storeLeafOk (hk : HKernel) (NW : Nat) (tid ld : Nat) (lay : MatrixTileSpec) : Bool :=
  decide (1 < NW) && decide (NW ≤ 16) && isPow2Bool NW &&
  lay.rows == 16 && lay.cols == 16 && lay.elemBytes == 4 && lay.fragStores == 8 &&
  lay.ctaTileWaves == NW &&
  decide (0 < lay.waveRowDiv) && isPow2Bool lay.waveRowDiv && decide (lay.waveRowDiv ≤ NW) &&
  decide (0 < lay.waveRowsPerWave) && decide (lay.waveRowsPerWave ≤ 16) &&
  isPow2Bool lay.waveRowsPerWave &&
  decide (0 < lay.waveColsPerWave) && decide (lay.waveColsPerWave ≤ 16) &&
  isPow2Bool lay.waveColsPerWave &&
  decide (ld < 16) && decide (ld < hk.u32Params.length) && decide (tid < hk.tensors.length) &&
  (match lay.rowMode with
   | .byWg => true
   | .batchedWgY hp | .batchedLoop hp | .batchedZero hp =>
       decide (hp < 16) && decide (hp < hk.u32Params.length)) &&
  (emitMatrixStoreAddrSpec lay ld).checkAll (fun ins => !instrTouchesMem ins) loopCtrOk &&
  !(emitMatrixStoreAddrSpec lay ld).hasBarrier

/-- The check on the lowered code of one leaf `s` of a kernel body, lowered with loop context
`li`. Every instruction must preserve `MInv … live`, and a memory instruction must have the shape
its leaf prescribes:

* `stageToSmem`: a slice write through `v3` at the stage offset;
* `loadFromSmem`: a stage read through `v4`/`v5` (row selector) or `v6`/`v7` (column selector) at
  the stage offset plus `512 * bias`, with the selector parameters of the hoisting spec;
* `loadMatrixTile`: a global load;
* `storeMatrixTile`: see `storeLeafOk` (the emitted code is analysed symbolically);
* a register-only leaf (`HStmt.isPrivLeaf`): no memory instruction at all. -/
def HStmt.asyncLeafOk (hk : HKernel) (NW : Nat) (hs : MatrixAddrHoistSpec)
    (li : List (Nat × Nat)) (live : Bool) (s : HStmt) : Bool :=
  let g := lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles li s
    hk.hoistMatrixAddrs
  match s with
  | .stageToSmem id _ st _ =>
      live && !g.hasBarrier &&
      g.checkAll (fun ins => instrKeeps live ins &&
        (!instrTouchesMem ins ||
          isSliceWrite ((lookupSmemTile hk.smemTiles id).stageOffset st) ins)) loopCtrOk
  | .loadFromSmem _ id st _ sel =>
      live && !g.hasBarrier &&
      (match sel with
       | .waveRow cs rs bias =>
           cs == hs.waveRowColShift && rs == hs.waveRowStride &&
           g.checkAll (fun ins => instrKeeps live ins &&
             (!instrTouchesMem ins ||
               isStageRead 4 5 ((lookupSmemTile hk.smemTiles id).stageOffset st + 512 * bias) ins))
             loopCtrOk
       | .waveCol cm cst bias =>
           cm == hs.waveColMask && cst == hs.waveColStride &&
           g.checkAll (fun ins => instrKeeps live ins &&
             (!instrTouchesMem ins ||
               isStageRead 6 7 ((lookupSmemTile hk.smemTiles id).stageOffset st + 512 * bias) ins))
             loopCtrOk
       | .single => false)
  | .loadMatrixTile .. =>
      !g.hasBarrier &&
      g.checkAll (fun ins => instrKeeps live ins && (!instrTouchesMem ins || isGlobalLoad ins))
        loopCtrOk
  | .storeMatrixTile _ tid ld _ _ _ lay => storeLeafOk hk NW tid ld lay
  | s =>
      s.isPrivLeaf && !g.hasBarrier &&
      g.checkAll (fun ins => instrKeeps live ins && !instrTouchesMem ins) loopCtrOk

/-- The check on a kernel body: `seq`, `parGrid`, `syncThreads`, and `pipelinedLoop` over leaves
that pass `asyncLeafOk`. `live` tracks whether the hoisted pointers are still intact (a
`storeMatrixTile` reuses `v4`…`v7`), exactly as `HStmt.wfHoistSpec` does. -/
def HStmt.asyncOk (hk : HKernel) (NW : Nat) (hs : MatrixAddrHoistSpec) :
    List (Nat × Nat) → Bool → HStmt → Bool
  | li, live, .seq a b =>
      a.asyncOk hk NW hs li live && b.asyncOk hk NW hs li (live && !a.hasStoreMatrixTile)
  | li, live, .parGrid _ _ _ b => b.asyncOk hk NW hs li live
  | li, live, .pipelinedLoop _ id _ p s0 s1 e =>
      live && !p.hasStoreMatrixTile && !s0.hasStoreMatrixTile && !s1.hasStoreMatrixTile &&
      !e.hasStoreMatrixTile && loopCtrOk (physLoopIterSgpr id) &&
      p.asyncOk hk NW hs li true &&
      s0.asyncOk hk NW hs (li ++ [(physLoopIterSgpr id, hk.ctaThreads)]) true &&
      s1.asyncOk hk NW hs (li ++ [(physLoopIterSgpr id, hk.ctaThreads)]) true &&
      e.asyncOk hk NW hs li true
  | _, _, .syncThreads => true
  | _, _, .forLoop .. => false
  | _, _, .condBranch .. => false
  | li, live, s => s.asyncLeafOk hk NW hs li live

-- ===========================================================================
-- 4. Shared Context and the Per-Statement Conclusion
-- ===========================================================================

/-- Kernel-level facts shared by all leaf lemmas: the kernel hoists its matrix addresses with
spec `hs`, its staging layout is safe, its `u32` parameters fit in `s20`…`s35`, and the workgroup
has between 2 and 16 waves. -/
structure AsyncCtx (hk : HKernel) (NW : Nat) (hs : MatrixAddrHoistSpec) : Prop where
  hoist : hk.hoistMatrixAddrs = some hs
  safe : SmemLayoutSafe hk.smemTiles NW hk.body = true
  u32Len : hk.u32Params.length ≤ regMapU32Slots
  nwGt : 1 < NW
  nwLe : NW ≤ 16

/-- `LeafTraced hk NW hs env li live s`: whenever the lowered code of `s` runs in lock-step from a
state satisfying `MInv … live`, its instruction trace carries a tag list that is justified at
every position (`TraceTagged`), is covered by the three structured checks of `s` (`TagSpec`), and
the run re-establishes `MInv` (with the hoisted pointers no longer live after a store). -/
def LeafTraced (hk : HKernel) (NW : Nat) (hs : MatrixAddrHoistSpec)
    {sites : List (Nat × Nat × MatrixTileSpec)} (env : HMatUnrollEnv NW sites)
    (li : List (Nat × Nat)) (live : Bool) (s : HStmt) : Prop :=
  ∀ (st : BvWorkgroupState NW 32) (tr : MProg 32),
    MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY live st →
    GTrace (lowerHStmtRawAux hk.arch hk.ctaThreads hk.tensors hk.u32Params hk.smemTiles li s
      hk.hoistMatrixAddrs) st tr →
    ∃ tags : List MTagItem, TraceTagged hk NW env tr st tags ∧ TagSpec NW s tags ∧
      MInv hk NW hs env.ptrs env.u32s env.wgX env.wgY (live && !s.hasStoreMatrixTile)
        (MProg.lockRun tr st)

end OpLean.High
