/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.StrongIR
public import OpLean.Sync.HopperCfg

/-!
# Cross-Vendor Verified NVIDIA Hopper (`sm_90a`) Lowering (`OpLean.High.LowerToHopper`)

Multi-target lowering from hardware-independent `OpLean.High.HKernel` into:
1. Abstract NVIDIA Hopper asynchronous pipeline `HopperCfg` (`lowerHKernelToHopperCfg`),
2. Pure-Lean fixed-point `PosTrie HopperState` invariant synthesis (`synthHopperTrie`),
3. Kernel-checked soundness bridge `lowerHKernelToHopper_safe : checkHopperCfgTrieSafe ... = true → HopperCfgSafe ...`
   via `checkHopperCfgTrieSafe_sound` (with zero custom axioms or `native_decide`), and
4. Parameterized `sm_90a` PTX synchronization-skeleton emission (`lowerHKernelToHopperPtx`).

Verification boundary:
- **Formally proved (zero custom axioms)**: `lowerHKernelToHopper_safe` establishes `HopperCfgSafe` on
  `lowerHKernelToHopperCfg hk` (mbarrier `expect_tx`/parity wait discipline, TMA/cp.async stage
  hazard freedom, WGMMA fence/wait ordering, and SMEM/accumulator non-interference across CFG loops).
- **Synchronization skeleton vs full functional lowering**: `emitHopperCfgPtx` / `lowerHKernelToHopperPtx`
  sizes `.shared` buffers and TMA/`mbarrier.arrive.expect_tx` byte counts from `hk.smemTiles` and emits
  a structured `sm_90a` synchronization skeleton (verified cleanly by `auditHopper` and
  `auditUniversalFile "specs/hardware/nvidia_sm90a.json"`). TensorMap descriptor construction and full
  elementwise/address arithmetic functional refinement stay outside the Hopper PTX emitter's proof boundary.
-/

@[expose] public section

namespace OpLean.High

open OpLean.AMDGPU
open OpLean.Sync

-- ===========================================================================
-- 1. High-Level `HStmt` / `HKernel` -> `HopperCfg` Lowering
-- ===========================================================================

/-- Lower straight-line / non-pipelined `HStmt` nodes into Hopper WGMMA / TMA / barrier ops. -/
def lowerHStmtToHopperOps : HStmt → List HopperInstr
  | .skip => []
  | .syncThreads => [.ctaBarrier]
  | .seq a b => lowerHStmtToHopperOps a ++ lowerHStmtToHopperOps b
  | .parGrid _ _ _ b | .forLoop _ _ _ b => lowerHStmtToHopperOps b
  | .condBranch _ _ t e => lowerHStmtToHopperOps t ++ lowerHStmtToHopperOps e
  | .pipelinedLoop _ _ _ p s0 s1 e =>
      lowerHStmtToHopperOps p ++ lowerHStmtToHopperOps s0 ++
      lowerHStmtToHopperOps s1 ++ lowerHStmtToHopperOps e
  | .tileZero dst => if dst.isAccum then [.wgmmaFence] else []
  | .loadMatrixTile .. => []
  | .stageToSmem smemId _ stageIdx _ =>
      let stBit := 1 <<< ((smemId + stageIdx) % 4)
      [.tmaLoad stBit, .mbarrierWait stBit false]
  | .loadFromSmem _ smemId stageIdx _ _ =>
      [.smemRead (1 <<< ((smemId + stageIdx) % 4))]
  | .tileContract accDst _ _ _ _ =>
      [.wgmmaFence, .wgmmaIssue (1 <<< (accDst.id % 4)) 1, .wgmmaCommit, .wgmmaWait 0]
  | .storeMatrixTile srcAcc .. =>
      [.wgmmaWait 0, .simtAlu (1 <<< (srcAcc.id % 4)) 0]
  | .loadTile .. | .loadTileTail .. | .loadRows .. => []
  | .tileMap .. | .tileMapElem .. | .tileRowReduce16 .. => []
  | .tilePackBf16ToSmem smemId _ stageIdx =>
      [.ctaBarrier, .smemWrite (1 <<< ((smemId + stageIdx) % 4))]
  | .tileReduce .. | .tileScan .. => [.ctaBarrier]
  | .storeTile .. | .storeTileTail .. | .storeRows .. => [.ctaBarrier]

def appendOpsToExitBlocks (extra : List HopperInstr) : HopperCfg → HopperCfg
  | [] => []
  | bb :: rest =>
      let bb' := if bb.succs.isEmpty then { bb with ops := bb.ops ++ extra } else bb
      bb' :: appendOpsToExitBlocks extra rest

def prependOpsToEntryBlock (pre : List HopperInstr) : HopperCfg → HopperCfg
  | [] => [{ ops := pre, succs := [] }]
  | bb :: rest => { bb with ops := pre ++ bb.ops } :: rest

def hasPipelinedLoop : HStmt → Bool
  | .pipelinedLoop .. => true
  | .seq a b | .condBranch _ _ a b => hasPipelinedLoop a || hasPipelinedLoop b
  | .parGrid _ _ _ b | .forLoop _ _ _ b => hasPipelinedLoop b
  | _ => false

/-- Lowers a structured `HStmt` into a cyclic multi-block `HopperCfg`.
A `pipelinedLoop` produces a 3-block cyclic CFG (`prolog -> loop <-> loop -> epilog`). -/
def lowerHStmtToHopperCfg : HStmt → HopperCfg
  | .parGrid _ _ _ b | .forLoop _ _ _ b => lowerHStmtToHopperCfg b
  | .pipelinedLoop _ _ _ prolog s0 s1 epilog =>
      [ { ops := lowerHStmtToHopperOps prolog, succs := [1] }
      , { ops := lowerHStmtToHopperOps s0 ++ lowerHStmtToHopperOps s1, succs := [1, 2] }
      , { ops := lowerHStmtToHopperOps epilog, succs := [] } ]
  | .seq a b =>
      if hasPipelinedLoop b then
        prependOpsToEntryBlock (lowerHStmtToHopperOps a) (lowerHStmtToHopperCfg b)
      else if hasPipelinedLoop a then
        appendOpsToExitBlocks (lowerHStmtToHopperOps b) (lowerHStmtToHopperCfg a)
      else
        [{ ops := lowerHStmtToHopperOps (.seq a b), succs := [] }]
  | s => [{ ops := lowerHStmtToHopperOps s, succs := [] }]

/-- Lowers a high-level `HKernel` directly to a `HopperCfg` target model. -/
def lowerHKernelToHopperCfg (hk : HKernel) : HopperCfg :=
  lowerHStmtToHopperCfg hk.body

-- ===========================================================================
-- 2. Constructive Fixed-Point `PosTrie HopperState` Synthesizer & Soundness
-- ===========================================================================

def stepBlockListSafe (st : HopperState) : List HopperInstr → HopperState
  | [] => st
  | op :: ops => stepBlockListSafe (absStepHopperNext st op) ops

def mergeSuccStates (cfg : HopperCfg) (inv : List HopperState) :
    Nat → HopperState → List Nat → List HopperState
  | _, _, [] => inv
  | n, stOut, s :: rest =>
      let inv' :=
        if s < n then
          let prev := inv.getD s emptyHopperState
          let joined := hopperStateJoin prev stOut
          inv.set s joined
        else inv
      mergeSuccStates cfg inv' n stOut rest

def relaxHopperOnce (cfg : HopperCfg) (idx : Nat) :
    HopperCfg → List HopperState → List HopperState
  | [], inv => inv
  | bb :: rest, inv =>
      let stIn := inv.getD idx emptyHopperState
      let stOut := stepBlockListSafe stIn bb.ops
      let inv1 := mergeSuccStates cfg inv cfg.length stOut bb.succs
      relaxHopperOnce cfg (idx + 1) rest inv1

def allStatesLe : List HopperState → List HopperState → Bool
  | [], [] => true
  | a :: ar, b :: br => hopperStateLe b a && allStatesLe ar br
  | _, _ => false

def synthHopperInvAux (cfg : HopperCfg) : Nat → List HopperState → List HopperState
  | 0, inv => inv
  | fuel + 1, inv =>
      let next := relaxHopperOnce cfg 0 cfg inv
      if allStatesLe inv next then inv else synthHopperInvAux cfg fuel next

/-- Synthesizes a `PosTrie HopperState` loop/CFG invariant by Kleene fixed-point iteration. -/
def synthHopperTrie (cfg : HopperCfg) : PosTrie HopperState :=
  match cfg with
  | [] => .leaf
  | _ =>
      let initInv : List HopperState := List.replicate cfg.length emptyHopperState
      let inv := synthHopperInvAux cfg (4 * cfg.length + 8) initInv
      PosTrie.ofList inv

/-- Kernel-checked Hopper verification bridge for arbitrary `HKernel`s via `checkHopperCfgTrieSafe_sound`. -/
theorem lowerHKernelToHopper_safe (hk : HKernel)
    (hOk : checkHopperCfgTrieSafe (lowerHKernelToHopperCfg hk) (synthHopperTrie (lowerHKernelToHopperCfg hk)) = true) :
    HopperCfgSafe (lowerHKernelToHopperCfg hk) :=
  checkHopperCfgTrieSafe_sound hOk

/-- Decidable Hopper async synchronization safety check corresponding to `lowerHKernelToHopper_safe`. -/
def isHopperSafeBool (hk : HKernel) : Bool :=
  let cfg := lowerHKernelToHopperCfg hk
  checkHopperCfgTrieSafe cfg (synthHopperTrie cfg)

/-- Representative single-stage shared-memory footprint (bytes) derived from `hk.smemTiles`,
falling back to `1024` bytes when no explicit SMEM tile spec is declared. -/
def hopperStageBytes (hk : HKernel) : Nat :=
  match hk.smemTiles with
  | [] => 1024
  | spec :: _ => max 1 spec.singleStageBytes

-- ===========================================================================
-- 3. Native NVIDIA Hopper (`sm_90a`) PTX Synchronization-Skeleton Emitter
-- ===========================================================================

def stageBitIndex (mask : Nat) : Nat :=
  let rec findBit (fuel bit m : Nat) : Nat :=
    match fuel with
    | 0 => 0
    | n + 1 => if m % 2 == 1 then bit else findBit n (bit + 1) (m / 2)
  findBit 8 0 mask

/-- Number of mbarrier/SMEM stage slots referenced by `cfg` (`2 ≤ slots ≤ 4`). -/
def cfgStageSlots (cfg : HopperCfg) : Nat :=
  let maxSlot := cfg.foldl (fun acc bb =>
    bb.ops.foldl (fun a op =>
      match op with
      | .tmaLoad m | .mbarrierWait m _ | .smemRead m | .smemWrite m | .cpAsyncLoad m =>
          max a (stageBitIndex m + 1)
      | .wgmmaIssue _ m => max a (stageBitIndex m + 1)
      | _ => a) acc) 2
  min 4 (max 2 maxSlot)

/-- Translates one `HopperInstr` into canonical `sm_90a` PTX synchronization-skeleton ops
using parameterized `stageBytes` for `mbarrier.arrive.expect_tx` and `cp.async.bulk`. -/
def emitHopperInstrPtx (stageBytes : Nat := 1024) : HopperInstr → List String
  | .wgmmaFence =>
      ["  wgmma.fence.aligned;"]
  | .tmaLoad mask =>
      let s := stageBitIndex mask
      [ s!"  mbarrier.arrive.expect_tx.shared::cta.b64 [mbar_stage{s}], {stageBytes};"
      , s!"  cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [smem_stage{s}], {stageBytes}, [gmem_tile], [mbar_stage{s}];" ]
  | .mbarrierWait mask _ =>
      let s := stageBitIndex mask
      [ s!"  mbarrier.try_wait.parity.shared::cta.b64 %p0, [mbar_stage{s}], %r_parity;" ]
  | .smemRead mask =>
      let s := stageBitIndex mask
      [ s!"  ld.shared.b32 %r_tmp, [smem_stage{s}];" ]
  | .smemWrite mask =>
      let s := stageBitIndex mask
      [ s!"  st.shared.b32 [smem_stage{s}], %r_tmp;" ]
  | .wgmmaIssue _ smemMask =>
      let s := stageBitIndex smemMask
      [ "  wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 { %f0, %f1, %f2, %f3 }, " ++
          s!"desc_stage{s}, desc_stage{s};" ]
  | .wgmmaCommit =>
      ["  wgmma.commit_group.sync.aligned;"]
  | .wgmmaWait k =>
      [s!"  wgmma.wait_group.sync.aligned {k};"]
  | .simtAlu _ _ =>
      ["  st.global.f32 [%rd_out], %f0;"]
  | .cpAsyncLoad mask =>
      let s := stageBitIndex mask
      [s!"  cp.async.ca.shared.global [smem_stage{s}], [gmem_tile], 16;"]
  | .cpAsyncCommit =>
      ["  cp.async.commit_group;"]
  | .cpAsyncWait k =>
      [s!"  cp.async.wait_group {k};"]
  | .ctaBarrier =>
      ["  bar.sync 0;"]

/-- Formats a multi-block `HopperCfg` into a parameterized `sm_90a` `.ptx` synchronization skeleton
(`BB_i:`), declaring SMEM buffers of size `stageBytes` and mbarrier slots for all active stages. -/
def emitHopperCfgPtx (kernelName : String) (cfg : HopperCfg) (stageBytes : Nat := 1024) : String :=
  let numSlots := cfgStageSlots cfg
  let smemDecls := (List.range numSlots).map fun s =>
    s!"  .shared .align 128 .b8 smem_stage{s}[{stageBytes}];"
  let mbarDecls := (List.range numSlots).map fun s =>
    s!"  .shared .align 8 .b64 mbar_stage{s};"
  let header :=
    [ ".version 8.4"
    , ".target sm_90a"
    , ".address_size 64"
    , s!".visible .entry {kernelName}("
    , "  .param .u64 param_ptr0"
    , ")"
    , "{"
    , "  .reg .pred %p0;"
    , "  .reg .pred %p_loop;"
    , "  .reg .b32 %r_tmp, %r_parity;"
    , "  .reg .b64 %rd_out;"
    , "  .reg .f32 %f0, %f1, %f2, %f3;" ] ++ smemDecls ++ mbarDecls
  let n := cfg.length
  let bodyLines := (List.range n).foldl (fun acc i =>
    let bb := cfg[i]!
    let lbl := s!"BB_{i}:"
    let ops := bb.ops.foldl (fun oAcc op => oAcc ++ emitHopperInstrPtx stageBytes op) []
    let term :=
      match bb.succs with
      | [] => ["  ret;"]
      | [next] => if next == i + 1 then [] else [s!"  bra BB_{next};"]
      | [tgt, fall] =>
          if fall == i + 1 then [s!"  @%p_loop bra BB_{tgt};"]
          else [s!"  @%p_loop bra BB_{tgt};", s!"  bra BB_{fall};"]
      | tgt :: _ => [s!"  @%p_loop bra BB_{tgt};"]
    acc ++ [lbl] ++ ops ++ term) []
  String.intercalate "\n" (header ++ bodyLines ++ ["}"])

/-- Emits a `sm_90a` NVIDIA Hopper PTX synchronization skeleton from `HKernel`, sizing shared-stage
buffers and TMA/`expect_tx` byte counts from `hk.smemTiles`. Note: synchronization safety on the
underlying `HopperCfg` is governed by `lowerHKernelToHopper_safe`; tensor-map/functional PTX payload
is not proved equivalent to HBM semantics here. -/
def lowerHKernelToHopperPtx (hk : HKernel) : String :=
  emitHopperCfgPtx hk.name (lowerHKernelToHopperCfg hk) (hopperStageBytes hk)

end OpLean.High
