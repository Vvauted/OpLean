/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.BarrierBridge
public import OpLean.High.GTrace

/-!
# Tagged Instruction Traces: Definitions (`OpLean.High.AsyncTaggedDefs`)

`BarrierBridge` checks the barrier discipline of a `StrongIR` kernel on a tile-level model whose
operations *declare* their footprints. This file sets up the vocabulary for carrying the same
checks down to instruction traces (`GTrace`), where footprints are computed from the registers of
real instructions (`instrFp`):

* `MTag`: the tag of one trace operation (which staging slot it writes or reads, which output tile
  it stores, or that it is a global load). `MTag.FpOk` states what a tag asserts about the dynamic
  footprint of an operation at a given workgroup state, reusing `TagFpOk` of `BarrierBridge`.
* `TraceTagged`: a tag list annotates a trace run in lock-step from a state, each tag being
  justified at the lock-step state its operation executes in.
* `HStmt.loadStoreShadow`, `HStmt.checkLoadStoreEpochs`: the additional decidable check that no
  barrier-free segment contains both a global load and a global store.
* `TagSpec`: the tag list passes the three linear epoch checkers whenever a `StrongIR` statement
  passes the corresponding structured checks.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU


variable [OpLean.Lang.HwFp]

/-- Static-footprint view of the machine operation `o` at workgroup state `S`: the footprint of
wave `w` is `o.fp (S.waves w)`. Only the footprint fields are used (`apply` is the identity). -/
def fpOpAt {NW : Nat} (o : WaveOp 32) (S : BvWorkgroupState NW 32) : BvWgWaveOp NW 32 where
  apply _ st := st
  readSmem w a := (o.fp (S.waves w)).ldsR a
  writeSmem w a := (o.fp (S.waves w)).ldsW a
  readGmem w a := (o.fp (S.waves w)).hbmR a
  writeGmem w a := (o.fp (S.waves w)).hbmW a

/-- An operation with empty footprints, used where only tags matter. -/
def idWaveOp (NW : Nat) : BvWgWaveOp NW 32 where
  apply _ st := st
  readSmem _ _ := False
  writeSmem _ _ := False
  readGmem _ _ := False
  writeGmem _ _ := False

/-- Tag of one machine-trace operation: the staging slot `(smemId, stageIdx, isPack)` it writes,
the staging slot it reads, the output store site `(tensorId, ldParamId, layout)` it writes, and
whether it is a global-memory load. The default tag is that of a wave-private operation. -/
structure MTag where
  smemWrite? : Option (Nat × Nat × Bool) := none
  smemRead? : Option (Nat × Nat) := none
  hbmWrite? : Option (Nat × Nat × MatrixTileSpec) := none
  gload : Bool := false

/-- One item of a tag list, aligned with one item of a trace. -/
inductive MTagItem where
  | op (τ : MTag)
  | barrier

/-- The tile-level tag record of `τ` attached to the operation `op`. -/
def MTag.tagged {NW : Nat} (τ : MTag) (op : BvWgWaveOp NW 32) : TaggedWaveOp NW :=
  { op := op, smemWrite? := τ.smemWrite?, smemRead? := τ.smemRead?, hbmWrite? := τ.hbmWrite?,
    hbmReadTid? := none }

/-- What the tag `τ` asserts about the footprint of operation `o` at workgroup state `S`.

A global load touches only global memory, and only by reading; nothing is asserted about where it
reads. Every other operation satisfies the tile-level footprint contract `TagFpOk` of its tags: a
tagged staging write stays in the acting wave's 512-byte slice of its slot, a tagged staging read
stays in its slot, a tagged store writes addresses of the closed form of its store site, and an
operation without the corresponding tag does not access that memory at all. -/
def MTag.FpOk (hk : HKernel) (NW : Nat) {sites : List (Nat × Nat × MatrixTileSpec)}
    (env : HMatUnrollEnv NW sites) (τ : MTag) (o : WaveOp 32) (S : BvWorkgroupState NW 32) : Prop :=
  if τ.gload = true then
    τ.smemWrite? = none ∧ τ.smemRead? = none ∧ τ.hbmWrite? = none ∧
    ∀ w : Fin NW, (∀ a, ¬ (o.fp (S.waves w)).ldsR a) ∧ (∀ a, ¬ (o.fp (S.waves w)).ldsW a) ∧
      (∀ a, ¬ (o.fp (S.waves w)).hbmW a)
  else TagFpOk hk NW env (τ.tagged (fpOpAt o S))

/-- `TraceTagged hk NW env tr st tags`: the tag list `tags` annotates the trace `tr` run in
lock-step from `st`. Barriers align with barriers, and the tag of each operation is justified
(`MTag.FpOk`) at the lock-step state in which the operation executes. -/
inductive TraceTagged (hk : HKernel) (NW : Nat) {sites : List (Nat × Nat × MatrixTileSpec)}
    (env : HMatUnrollEnv NW sites) :
    MProg 32 → BvWorkgroupState NW 32 → List MTagItem → Prop where
  | nil {st : BvWorkgroupState NW 32} : TraceTagged hk NW env [] st []
  | barrier {tr : MProg 32} {st : BvWorkgroupState NW 32} {tags : List MTagItem} :
      TraceTagged hk NW env tr st tags →
      TraceTagged hk NW env (MItem.barrier :: tr) st (MTagItem.barrier :: tags)
  | op {o : WaveOp 32} {τ : MTag} {tr : MProg 32} {st : BvWorkgroupState NW 32}
      {tags : List MTagItem} :
      τ.FpOk hk NW env o st →
      TraceTagged hk NW env tr (MProg.lockRun [MItem.op o] st) tags →
      TraceTagged hk NW env (MItem.op o :: tr) st (MTagItem.op τ :: tags)

/-- The tag list as input of the two tile-level linear checkers (`checkUnrolledSmem`,
`checkUnrolledHbm`). -/
def MTagItem.tile (NW : Nat) : MTagItem → TaggedProgItem NW
  | .barrier => .barrier
  | .op τ => .atomic (τ.tagged (idWaveOp NW))

/-- Shadow tags for the load/store exclusion: a global load reads, and a global store writes, the
pseudo staging slot `(0, 0)`; `checkUnrolledSmem` on the shadow list then rejects a barrier-free
segment that contains both. -/
def MTagItem.shadow (NW : Nat) : MTagItem → TaggedProgItem NW
  | .barrier => .barrier
  | .op τ =>
      .atomic
        { op := idWaveOp NW
          smemWrite? := if τ.hbmWrite?.isSome then some (0, 0, false) else none
          smemRead? := if τ.gload then some (0, 0) else none }

/-- Shadow program for the load/store exclusion check: a `loadMatrixTile` becomes a read of the
pseudo staging slot `(0, 0)`, a `storeMatrixTile` a write of it, and every other leaf is erased. -/
def HStmt.loadStoreShadow : HStmt → HStmt
  | .seq a b => .seq a.loadStoreShadow b.loadStoreShadow
  | .parGrid tag dims waves b => .parGrid tag dims waves b.loadStoreShadow
  | .forLoop tag id trips b => .forLoop tag id trips b.loadStoreShadow
  | .pipelinedLoop tag id ht p s0 s1 e =>
      .pipelinedLoop tag id ht p.loadStoreShadow s0.loadStoreShadow s1.loadStoreShadow
        e.loadStoreShadow
  | .condBranch tag c t e => .condBranch tag c t.loadStoreShadow e.loadStoreShadow
  | .syncThreads => .syncThreads
  | .loadMatrixTile .. => .loadFromSmem (.vec 0 1) 0 0
  | .storeMatrixTile .. => .stageToSmem 0 (.vec 0 1) 0
  | _ => .skip

/-- Decidable check: no barrier-free segment of `s` (including segments that wrap around a loop
back edge) contains both a `loadMatrixTile` and a `storeMatrixTile`. Implemented by running the
staging-epoch checker on the shadow program. -/
def HStmt.checkLoadStoreEpochs (s : HStmt) : Bool :=
  s.loadStoreShadow.checkBarrierDiscipline

/-- Register-only leaves: they access neither staging memory nor global memory, and all three
epoch checkers are the identity on them. -/
def HStmt.isPrivLeaf : HStmt → Bool
  | .skip | .tileZero _ | .tileMap .. | .tileMapElem .. | .tileRowReduce16 .. | .tileContract .. =>
      true
  | _ => false

/-- `xs` passes the staging-epoch checker whenever the statement `s` does, from any smaller
abstract state, and ends in a smaller abstract state. -/
def SmemSpecFor {NW : Nat} (s : HStmt) (xs : List (TaggedProgItem NW)) : Prop :=
  ∀ stA stB stF : SmemEpochState, PairSub stA stB → s.checkBarrierEpoch stB = some stF →
    ∃ stA', checkUnrolledSmem stA xs = some stA' ∧ PairSub stA' stF

/-- `xs` passes the output-store epoch checker whenever the statement `s` does. -/
def HbmSpecFor {NW : Nat} (s : HStmt) (xs : List (TaggedProgItem NW)) : Prop :=
  ∀ stA stB stF : HbmEpochState, PairSub stA stB → s.checkSameEpochHbm stB = some stF →
    ∃ stA', checkUnrolledHbm stA xs = some stA' ∧ PairSub stA' stF

/-- The tag list `tags` is covered by the three structured checks of the statement `s`: the
staging-epoch check, the output-store epoch check, and the load/store exclusion check. -/
structure TagSpec (NW : Nat) (s : HStmt) (tags : List MTagItem) : Prop where
  smem : SmemSpecFor s (tags.map (MTagItem.tile NW))
  hbm : HbmSpecFor s (tags.map (MTagItem.tile NW))
  shadow : SmemSpecFor s.loadStoreShadow (tags.map (MTagItem.shadow NW))

/-- Tags of the unrolled loop of a `pipelinedLoop` with stages `s0`, `s1` and epilogue `e`,
following the shape of `GTrace.pingPongLoop_iff`: either the exit test (one untagged operation)
followed by the epilogue, or the entry test, one pass over both stages, the counter increment, and
the rest of the loop. -/
inductive LoopTags (NW : Nat) (s0 s1 e : HStmt) : List MTagItem → Prop where
  | exit {te : List MTagItem} : TagSpec NW e te → LoopTags NW s0 s1 e (MTagItem.op {} :: te)
  | iter {t0 t1 rest : List MTagItem} :
      TagSpec NW s0 t0 → TagSpec NW s1 t1 → LoopTags NW s0 s1 e rest →
      LoopTags NW s0 s1 e (MTagItem.op {} :: (t0 ++ t1 ++ MTagItem.op {} :: rest))

end OpLean.High
