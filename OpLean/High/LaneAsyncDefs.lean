/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AsyncLoweringDefs

/-!
# Multi-Wave Scalar & Butterfly-Reduction Trace Tagging: Definitions (`OpLean.High.LaneAsyncDefs`)

Defines the dynamic footprint tags, LDS phase automaton, and lane-window separation predicate for
proving cross-wave data-race freedom (`DrfAlongLockstep`) of lowered multi-wave scalar and
LDS-butterfly-reduction `StrongIR` kernels (Class S):

* `HStmt.storeTileTids`, `LaneWindowsSeparated`: distinct tensors where one is written by
  `storeTile` are either the exact same base pointer (in-place update) or have disjoint workgroup
  lane windows in global memory.
* `SInv`: base register invariant across waves (`s2 = wgX`, pointer SGPR pairs, `u32` SGPRs,
  `v0 = 32 * w + l`).
* `STag`, `STagItem`, `STag.FpOk`, `TraceTaggedS`: per-item dynamic footprint contracts along the
  lock-step trace (`priv`, `hbmRead tid`, `hbmWrite tid`, `ldsOwnW`, `ldsR`).
* `SPhase`, `sTagsOk`: linear epoch phase checker ensuring no barrier-free segment mixes an LDS
  write (`ldsOwnW`) and an LDS read (`ldsR`).
* `HKernel.laneAsyncCheck`: decidable kernel-level check for multi-wave scalar/reduction kernels.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

-- ===========================================================================
-- 1. Store Tensor IDs & Workgroup Lane-Window Separation
-- ===========================================================================

/-- List of tensor indices written by `storeTile` statements inside `s`. -/
def HStmt.storeTileTids : HStmt → List Nat
  | .storeTile _ tid _ _ _ => [tid]
  | .seq a b | .condBranch _ _ a b => a.storeTileTids ++ b.storeTileTids
  | .parGrid _ _ _ b | .forLoop _ _ _ b => b.storeTileTids
  | .pipelinedLoop _ _ _ p s0 s1 e =>
      p.storeTileTids ++ s0.storeTileTids ++ s1.storeTileTids ++ e.storeTileTids
  | _ => []

/-- Distinct tensors of this workgroup where `t'` is written by `storeTile` are either the exact
same base pointer (in-place update, where wave `u₁`'s lanes never collide with wave `u₂ ≠ u₁`'s
lanes) or have disjoint `[wgX * NW * 32 .. (wgX + 1) * NW * 32)` windows in HBM. -/
def LaneWindowsSeparated (hk : HKernel) (NW : Nat) (ptrs : Nat → BitVec 64) (wgX : Nat) : Prop :=
  ∀ t t', t < hk.tensors.length → t' < hk.tensors.length → t ≠ t' →
    t' ∈ hk.body.storeTileTids →
    ptrs t = ptrs t' ∨ ∀ i i', i < NW * 32 → i' < NW * 32 →
      hElemAddr64 (ptrs t) wgX (NW * 32) 0 i ≠ hElemAddr64 (ptrs t') wgX (NW * 32) 0 i'

-- ===========================================================================
-- 2. Base Register Invariant (`SInv`)
-- ===========================================================================

/-- Base machine-register invariant of a multi-wave scalar/reduction workgroup (`W = 32`):
`s2 = wgX`, pointer SGPR pairs hold `ptrs idx`, `s[20 + j] = u32s j`, and `v0 = 32 * w + l`. -/
structure SInv (hk : HKernel) (NW : Nat) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (wgX : Nat) (st : BvWorkgroupState NW 32) : Prop where
  wgX_eq : ∀ w : Fin NW, (st.waves w).sgprs 2 = BitVec.ofNat 32 wgX
  ptrs_eq : ∀ w : Fin NW, ∀ idx, idx < hk.tensors.length →
    bvAddr64 ((st.waves w).sgprs (physPtrSaddr idx))
      ((st.waves w).sgprs (physPtrSaddr idx + 1)) = ptrs idx
  u32s_eq : ∀ w : Fin NW, ∀ j, j < hk.u32Params.length → (st.waves w).sgprs (20 + j) = u32s j
  lane_eq : ∀ w : Fin NW, ∀ l : Fin 32,
    (st.waves w).vgprs l 0 = BitVec.ofNat 32 (w.val * 32 + l.val)

theorem SInv.of_matches {hk : HKernel} {NW : Nat} {ptrs : Nat → BitVec 64}
    {u32s : Nat → BitVec 32} {hst : HWgState NW 32} {st : BvWorkgroupState NW 32}
    (hm : HWgMatchesBv hk NW 32 ptrs u32s hst st) :
    SInv hk NW ptrs u32s hst.wgX st :=
  ⟨hm.wg_eq, hm.ptrs_eq, hm.u32s_eq, hm.lane_eq⟩

-- ===========================================================================
-- 3. Scalar Footprint Tags & Tagged Traces
-- ===========================================================================

/-- Dynamic footprint class of one machine-trace operation in the scalar/reduction fragment. -/
inductive STag where
  | priv
  | hbmRead (tid : Nat)
  | hbmWrite (tid : Nat)
  | ldsOwnW
  | ldsR
  deriving DecidableEq, Repr

/-- One item of a scalar tag list, aligned with one item of an `MProg 32` trace. -/
inductive STagItem where
  | op (τ : STag)
  | barrier
  deriving DecidableEq, Repr

/-- Dynamic footprint contract of `τ : STag` on operation `o` at lock-step state `S`. -/
def STag.FpOk (hk : HKernel) (NW : Nat) (ptrs : Nat → BitVec 64) (wgX : Nat)
    (τ : STag) (o : WaveOp 32) (S : BvWorkgroupState NW 32) : Prop :=
  match τ with
  | .priv =>
      ∀ w : Fin NW, o.fp (S.waves w) = MemFp.empty
  | .hbmRead tid =>
      tid < hk.tensors.length ∧
      ∀ w : Fin NW,
        (∀ a, ¬ (o.fp (S.waves w)).ldsR a) ∧
        (∀ a, ¬ (o.fp (S.waves w)).ldsW a) ∧
        (∀ a, ¬ (o.fp (S.waves w)).hbmW a) ∧
        (∀ a, (o.fp (S.waves w)).hbmR a →
          ∃ l : Fin 32, a = hElemAddr64 (ptrs tid) wgX (NW * 32) 0 (w.val * 32 + l.val))
  | .hbmWrite tid =>
      tid < hk.tensors.length ∧ tid ∈ hk.body.storeTileTids ∧
      ∀ w : Fin NW,
        (∀ a, ¬ (o.fp (S.waves w)).ldsR a) ∧
        (∀ a, ¬ (o.fp (S.waves w)).ldsW a) ∧
        (∀ a, ¬ (o.fp (S.waves w)).hbmR a) ∧
        (∀ a, (o.fp (S.waves w)).hbmW a →
          ∃ l : Fin 32, a = hElemAddr64 (ptrs tid) wgX (NW * 32) 0 (w.val * 32 + l.val))
  | .ldsOwnW =>
      ∀ w : Fin NW,
        (∀ a, ¬ (o.fp (S.waves w)).ldsR a) ∧
        (∀ a, ¬ (o.fp (S.waves w)).hbmR a) ∧
        (∀ a, ¬ (o.fp (S.waves w)).hbmW a) ∧
        (∀ a, (o.fp (S.waves w)).ldsW a → ∃ l : Fin 32, a = 4 * (w.val * 32 + l.val))
  | .ldsR =>
      ∀ w : Fin NW,
        (∀ a, ¬ (o.fp (S.waves w)).ldsW a) ∧
        (∀ a, ¬ (o.fp (S.waves w)).hbmR a) ∧
        (∀ a, ¬ (o.fp (S.waves w)).hbmW a)

/-- `TraceTaggedS hk NW ptrs wgX tr st tags`: `tags` annotates `tr` run in lock-step from `st`,
aligning barriers with barriers and justifying each operation's `STag` at its lock-step state. -/
inductive TraceTaggedS (hk : HKernel) (NW : Nat) (ptrs : Nat → BitVec 64) (wgX : Nat) :
    MProg 32 → BvWorkgroupState NW 32 → List STagItem → Prop where
  | nil {st : BvWorkgroupState NW 32} : TraceTaggedS hk NW ptrs wgX [] st []
  | barrier {tr : MProg 32} {st : BvWorkgroupState NW 32} {tags : List STagItem} :
      TraceTaggedS hk NW ptrs wgX tr st tags →
      TraceTaggedS hk NW ptrs wgX (MItem.barrier :: tr) st (STagItem.barrier :: tags)
  | op {o : WaveOp 32} {τ : STag} {tr : MProg 32} {st : BvWorkgroupState NW 32}
      {tags : List STagItem} :
      τ.FpOk hk NW ptrs wgX o st →
      TraceTaggedS hk NW ptrs wgX tr (MProg.lockRun [MItem.op o] st) tags →
      TraceTaggedS hk NW ptrs wgX (MItem.op o :: tr) st (STagItem.op τ :: tags)

-- ===========================================================================
-- 4. LDS Epoch Phase Automaton (`SPhase`, `sTagsOk`)
-- ===========================================================================

/-- Epoch LDS phase: clean (no LDS access since last barrier), wrote own LDS lanes, or read LDS. -/
inductive SPhase where
  | clean
  | wroteLds
  | readLds
  deriving DecidableEq, Repr

/-- Phase transition for one `STag`: rejects mixing `ldsOwnW` and `ldsR` in the same epoch. -/
def sStepTag (ph : SPhase) : STag → Option SPhase
  | .priv | .hbmRead _ | .hbmWrite _ => some ph
  | .ldsOwnW =>
      match ph with
      | .clean | .wroteLds => some .wroteLds
      | .readLds => none
  | .ldsR =>
      match ph with
      | .clean | .readLds => some .readLds
      | .wroteLds => none

/-- Phase transition for one `STagItem` (`barrier` resets to `.clean`). -/
def sStepItem (ph : SPhase) : STagItem → Option SPhase
  | .barrier => some .clean
  | .op τ => sStepTag ph τ

/-- Linear phase check over a tag sequence. -/
def sTagsOk : SPhase → List STagItem → Option SPhase
  | ph, [] => some ph
  | ph, x :: xs =>
      match sStepItem ph x with
      | some ph' => sTagsOk ph' xs
      | none => none

-- ===========================================================================
-- 5. Decidable Kernel Gate (`HKernel.laneAsyncCheck`)
-- ===========================================================================

/-- Decidable check for multi-wave scalar / butterfly-reduction `StrongIR` kernels. -/
def HKernel.laneAsyncCheck (hk : HKernel) (NW : Nat) : Bool :=
  hk.wfForRefinement NW 32 &&
  (emitAbiLoadPrologue hk).checkAll (fun i => !instrTouchesMem i) (fun _ => true) &&
  !(emitAbiLoadPrologue hk).hasBarrier

end OpLean.High
