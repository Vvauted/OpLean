/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.CompileCore
public import OpLean.Lang.BitVecMachineSem
public import OpLean.AMDGPU.CfgScoreboard

/-!
# Verified Fallthrough-Branch Elision Pass (`OpLean.Lang.BlockCoalesce`)

Zero-Mathlib compiler optimization pass over compiled AMDGPU control-flow graphs (`Cdna3Program`):
* `elideFallthrough`: strips every redundant trailing unconditional `.sBranch nextId` when
  the following block in `blocks` has `id = nextId`.
* `elideFallthrough_preserves_cfgSafe` & `elideFallthrough_preserves_cfgRegSafe`:
  machine-checked proof that eliding fallthrough branches preserves `CfgSafe` and `CfgRegSafe`
  exactly under `toSbCfg`.
* `BvFallthroughCfgExec` + `elideFallthrough_preserves_bvCfgExec`:
  proves exact operational semantics equivalence between `BvCfgExec prog` and hardware
  sequential-PC fallthrough execution on `elideFallthrough prog` for every `compileKernel k`.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

/-- Drops a trailing `.sBranch nid` from an instruction list when the next sequential block is `nid`. -/
def dropTrailingBranch (nid : Nat) : List Cdna3Instr → List Cdna3Instr
  | [] => []
  | [.sBranch tgt] => if tgt == nid then [] else [.sBranch tgt]
  | [x] => [x]
  | x :: y :: rest => x :: dropTrailingBranch nid (y :: rest)

/-- Apply fallthrough branch elision to a single basic block given the optional ID of the next physical block. -/
def elideFallthroughBlock (nextId? : Option Nat) (b : Cdna3Block) : Cdna3Block :=
  match nextId? with
  | some nid => { b with instrs := dropTrailingBranch nid b.instrs }
  | none => b

/-- Map fallthrough branch elision across the sequential list of physical basic blocks. -/
def elideFallthroughBlocks : List Cdna3Block → List Cdna3Block
  | [] => []
  | [b] => [elideFallthroughBlock none b]
  | b :: bNext :: rest =>
      elideFallthroughBlock (some bNext.id) b :: elideFallthroughBlocks (bNext :: rest)

/-- Strip all redundant fallthrough branches (`s_branch BB_{i+1}`) from a compiled AMDGPU program. -/
def elideFallthrough (prog : Cdna3Program) : Cdna3Program :=
  { prog with blocks := elideFallthroughBlocks prog.blocks }

omit [OpLean.Lang.HwFp] in
theorem elideFallthroughBlocks_length (blks : List Cdna3Block) :
    (elideFallthroughBlocks blks).length = blks.length := by
  match blks with
  | [] => rfl
  | [_] => rfl
  | _ :: bNext :: rest =>
      simp only [elideFallthroughBlocks, List.length_cons]
      have ih := elideFallthroughBlocks_length (bNext :: rest)
      simpa using Nat.succ_inj.mpr ih

omit [OpLean.Lang.HwFp] in
theorem elideFallthroughBlocks_getElem? (blks : List Cdna3Block) (i : Nat) :
    (elideFallthroughBlocks blks)[i]? =
      match blks[i]? with
      | none => none
      | some b => some (elideFallthroughBlock (blks[i + 1]?.map (·.id)) b) := by
  match blks, i with
  | [], _ => rfl
  | [_], 0 => rfl
  | [_], _ + 1 => rfl
  | _ :: _ :: _, 0 => rfl
  | _ :: bNext :: rest, k + 1 =>
      simp only [elideFallthroughBlocks, List.getElem?_cons_succ]
      exact elideFallthroughBlocks_getElem? (bNext :: rest) k

-- ---------------------------------------------------------------------------
-- Exact `CfgSafe` / `CfgRegSafe` Preservation Under Fallthrough Elision
-- ---------------------------------------------------------------------------

omit [OpLean.Lang.HwFp] in
private lemma dropTrailingBranch_toSbOps (arch : String) (nid : Nat) (instrs : List Cdna3Instr) :
    ∃ (flag : Bool),
      instrs.map (Cdna3Instr.toSbOpFor arch) =
        (dropTrailingBranch nid instrs).map (Cdna3Instr.toSbOpFor arch) ++
          (if flag then [.valuOrMfma [] []] else []) := by
  match instrs with
  | [] => exact ⟨false, rfl⟩
  | [.sBranch tgt] =>
      by_cases heq : tgt = nid
      · simp [dropTrailingBranch, heq, Cdna3Instr.toSbOpFor]
      · refine ⟨false, ?_⟩
        have hbeq : (tgt == nid) = false := beq_false_of_ne heq
        simp [dropTrailingBranch, hbeq]
  | [.bufferLoad ..] | [.bufferLoadLds ..] | [.bufferStore ..] | [.globalLoad ..]
  | [.globalStore ..] | [.sLoad ..] | [.dsRead ..] | [.dsWrite ..] | [.dsSwizzle ..] | [.vMfma ..]
  | [.vWmma ..] | [.vAlu ..] | [.vAluOp ..] | [.sMovB32 ..] | [.sMovkI32 ..]
  | [.sAddU32 ..] | [.sAddImm1U32 ..] | [.sAddImmU32 ..] | [.sSubU32 ..] | [.sMulI32 ..]
  | [.sLshlB32 ..] | [.sCmpLtU32 ..] | [.sCmpLgZeroU32 ..] | [.sCbranchScc1 ..]
  | [.sCbranchScc0 ..] | [.sWaitcnt ..] | [.sWaitcntVscnt ..] | [.sBarrier]
  | [.sEndpgm] | [.sNop] | [.sWaitcntDepctr _] | [.vNop] =>
      exact ⟨false, by simp [dropTrailingBranch]⟩
  | x :: y :: rest =>
      obtain ⟨flag, ih⟩ := dropTrailingBranch_toSbOps arch nid (y :: rest)
      refine ⟨flag, ?_⟩
      simp only [dropTrailingBranch]
      rw [show (x :: y :: rest).map (Cdna3Instr.toSbOpFor arch) =
        x.toSbOpFor arch :: (y :: rest).map (Cdna3Instr.toSbOpFor arch) from rfl]
      rw [show (x :: dropTrailingBranch nid (y :: rest)).map (Cdna3Instr.toSbOpFor arch) =
        x.toSbOpFor arch :: (dropTrailingBranch nid (y :: rest)).map (Cdna3Instr.toSbOpFor arch) from rfl]
      rw [ih, List.cons_append]

omit [OpLean.Lang.HwFp] in
private lemma foldl_stepNext_dropTrailingBranch (arch : String) (nid : Nat)
    (instrs : List Cdna3Instr) (st : ScoreboardState) :
    ((dropTrailingBranch nid instrs).map (Cdna3Instr.toSbOpFor arch)).foldl stepNext st =
      (instrs.map (Cdna3Instr.toSbOpFor arch)).foldl stepNext st := by
  obtain ⟨flag, hEq⟩ := dropTrailingBranch_toSbOps arch nid instrs
  rw [hEq, List.foldl_append]
  cases flag <;> simp [stepNext]

omit [OpLean.Lang.HwFp] in
private lemma sbTraceSafe_split_append {st st' : ScoreboardState} {xs ys : List SbOp}
    (h : SbTraceSafe st (xs ++ ys) st') :
    ∃ stMid, SbTraceSafe st xs stMid := by
  induction xs generalizing st with
  | nil => exact ⟨st, SbTraceSafe.nil st⟩
  | cons x xr ih =>
      simp only [List.cons_append] at h
      cases h with
      | cons hs hrest =>
          obtain ⟨stMid, hxr⟩ := ih hrest
          exact ⟨stMid, SbTraceSafe.cons hs hxr⟩

omit [OpLean.Lang.HwFp] in
private lemma sbTraceRegSafe_split_append {st st' : ScoreboardState} {xs ys : List SbOp}
    (h : SbTraceRegSafe st (xs ++ ys) st') :
    ∃ stMid, SbTraceRegSafe st xs stMid := by
  induction xs generalizing st with
  | nil => exact ⟨st, SbTraceRegSafe.nil st⟩
  | cons x xr ih =>
      simp only [List.cons_append] at h
      cases h with
      | cons hs hrest =>
          obtain ⟨stMid, hxr⟩ := ih hrest
          exact ⟨stMid, SbTraceRegSafe.cons hs hxr⟩

omit [OpLean.Lang.HwFp] in
private lemma cfgReachable_elideFallthrough_mp (prog : Cdna3Program) :
    ∀ pc st, CfgReachable (elideFallthrough prog).toSbCfg pc st → CfgReachable prog.toSbCfg pc st := by
  intro pc st hr
  induction hr with
  | entry => exact CfgReachable.entry
  | @step pcPrev succ bbPrev stPrev _ hbb hsucc ih =>
      dsimp only [elideFallthrough, Cdna3Program.toSbCfg] at hbb
      rw [List.getElem?_map, elideFallthroughBlocks_getElem?] at hbb
      cases hget : prog.blocks[pcPrev]? with
      | none => rw [hget] at hbb; simp at hbb
      | some origB =>
          rw [hget] at hbb
          simp only [Option.map_some, Option.some.injEq] at hbb
          have hbbOrig : prog.toSbCfg[pcPrev]? = some (origB.toBasicBlockFor prog.arch) := by
            dsimp only [Cdna3Program.toSbCfg]; rw [List.getElem?_map, hget]; rfl
          subst hbb
          have hsucc' : succ ∈ origB.succs := by
            cases hnext : prog.blocks[pcPrev + 1]? <;>
              simp [elideFallthroughBlock, hnext, Cdna3Block.toBasicBlockFor] at hsucc ⊢ <;>
              exact hsucc
          have hstEq : (elideFallthroughBlock (prog.blocks[pcPrev + 1]?.map (·.id)) origB
              |>.toBasicBlockFor prog.arch).ops.foldl stepNext stPrev =
              (origB.toBasicBlockFor prog.arch).ops.foldl stepNext stPrev := by
            cases hnext : prog.blocks[pcPrev + 1]? with
            | none => rfl
            | some nb =>
                simpa [elideFallthroughBlock, Cdna3Block.toBasicBlockFor] using
                  foldl_stepNext_dropTrailingBranch prog.arch nb.id origB.instrs stPrev
          rw [hstEq]
          exact CfgReachable.step ih hbbOrig hsucc'

omit [OpLean.Lang.HwFp] in
theorem elideFallthrough_preserves_cfgSafe {prog : Cdna3Program}
    (hsafe : CfgSafe prog.toSbCfg) : CfgSafe (elideFallthrough prog).toSbCfg := by
  intro pc st bb hreach hbb
  have hreachOrig := cfgReachable_elideFallthrough_mp prog pc st hreach
  dsimp only [elideFallthrough, Cdna3Program.toSbCfg] at hbb
  rw [List.getElem?_map, elideFallthroughBlocks_getElem?] at hbb
  cases hget : prog.blocks[pc]? with
  | none => rw [hget] at hbb; simp at hbb
  | some origB =>
      rw [hget] at hbb
      simp only [Option.map_some, Option.some.injEq] at hbb
      subst hbb
      have hbbOrig : prog.toSbCfg[pc]? = some (origB.toBasicBlockFor prog.arch) := by
        dsimp only [Cdna3Program.toSbCfg]; rw [List.getElem?_map, hget]; rfl
      obtain ⟨st', htr⟩ := hsafe pc st (origB.toBasicBlockFor prog.arch) hreachOrig hbbOrig
      cases hnext : prog.blocks[pc + 1]? with
      | none => exact ⟨st', htr⟩
      | some nb =>
          obtain ⟨flag, hEq⟩ := dropTrailingBranch_toSbOps prog.arch nb.id origB.instrs
          simp only [elideFallthroughBlock, Option.map_some, Cdna3Block.toBasicBlockFor]
          simp only [Cdna3Block.toBasicBlockFor] at htr
          rw [hEq] at htr
          exact sbTraceSafe_split_append htr

omit [OpLean.Lang.HwFp] in
theorem elideFallthrough_preserves_cfgRegSafe {prog : Cdna3Program}
    (hsafe : CfgRegSafe prog.toSbCfg) : CfgRegSafe (elideFallthrough prog).toSbCfg := by
  intro pc st bb hreach hbb
  have hreachOrig := cfgReachable_elideFallthrough_mp prog pc st hreach
  dsimp only [elideFallthrough, Cdna3Program.toSbCfg] at hbb
  rw [List.getElem?_map, elideFallthroughBlocks_getElem?] at hbb
  cases hget : prog.blocks[pc]? with
  | none => rw [hget] at hbb; simp at hbb
  | some origB =>
      rw [hget] at hbb
      simp only [Option.map_some, Option.some.injEq] at hbb
      subst hbb
      have hbbOrig : prog.toSbCfg[pc]? = some (origB.toBasicBlockFor prog.arch) := by
        dsimp only [Cdna3Program.toSbCfg]; rw [List.getElem?_map, hget]; rfl
      obtain ⟨st', htr⟩ := hsafe pc st (origB.toBasicBlockFor prog.arch) hreachOrig hbbOrig
      cases hnext : prog.blocks[pc + 1]? with
      | none => exact ⟨st', htr⟩
      | some nb =>
          obtain ⟨flag, hEq⟩ := dropTrailingBranch_toSbOps prog.arch nb.id origB.instrs
          simp only [elideFallthroughBlock, Option.map_some, Cdna3Block.toBasicBlockFor]
          simp only [Cdna3Block.toBasicBlockFor] at htr
          rw [hEq] at htr
          exact sbTraceRegSafe_split_append htr

-- ---------------------------------------------------------------------------
-- Hardware-Faithful Fallthrough Operational Semantics & Equivalence Proof
-- ---------------------------------------------------------------------------

/-- Execute instructions inside a basic block under real hardware sequential-PC fallthrough semantics:
reaching `[]` falls through to `fallthroughNext?`. -/
def execBvFallthroughBlockInstrs {W : Nat} (fallthroughNext? : Option Nat) :
    List Cdna3Instr → BvWaveState W → BvWaveState W × Option Nat
  | [], st => (st, fallthroughNext?)
  | ins :: rest, st =>
      match ins with
      | .sEndpgm => (st, none)
      | .sBranch tgt => (st, some tgt)
      | .sCbranchScc1 tgt =>
          if st.scc then (st, some tgt) else execBvFallthroughBlockInstrs fallthroughNext? rest st
      | .sCbranchScc0 tgt =>
          if !st.scc then (st, some tgt) else execBvFallthroughBlockInstrs fallthroughNext? rest st
      | _ => execBvFallthroughBlockInstrs fallthroughNext? rest (execBvInstr ins st)

/-- Multi-block CFG transition relation under hardware sequential fallthrough semantics. -/
inductive BvFallthroughCfgSteps {W : Nat} (prog : Cdna3Program) :
    Nat → BvWaveState W → Nat → BvWaveState W → Prop where
  | refl (pc : Nat) (st : BvWaveState W) : BvFallthroughCfgSteps prog pc st pc st
  | step {pc mid dst : Nat} {blk : Cdna3Block} {st st' st'' : BvWaveState W} :
      prog.blocks[pc]? = some blk →
      execBvFallthroughBlockInstrs (prog.blocks[pc + 1]?.map (·.id)) blk.instrs st =
        (st', some mid) →
      BvFallthroughCfgSteps prog mid st' dst st'' →
      BvFallthroughCfgSteps prog pc st dst st''

/-- Whole-kernel execution predicate under hardware sequential fallthrough semantics. -/
def BvFallthroughCfgExec {W : Nat} (prog : Cdna3Program) (st₀ stF : BvWaveState W) : Prop :=
  ∃ exitPc exitBlk stExit,
    BvFallthroughCfgSteps prog 0 st₀ exitPc stExit ∧
    prog.blocks[exitPc]? = some exitBlk ∧
    execBvFallthroughBlockInstrs (prog.blocks[exitPc + 1]?.map (·.id)) exitBlk.instrs stExit =
      (stF, none)

/-- Decidable bounded simulator matching `BvFallthroughCfgExec` for `--self-test` of optimized `.co` programs. -/
def runBvFallthroughProgramAux {W : Nat} (prog : Cdna3Program) :
    Nat → Nat → BvWaveState W → Option (BvWaveState W)
  | 0, _, _ => none
  | fuel + 1, pc, st =>
      match prog.blocks[pc]? with
      | none => none
      | some blk =>
          match execBvFallthroughBlockInstrs (prog.blocks[pc + 1]?.map (·.id)) blk.instrs st with
          | (st', none) => some st'
          | (st', some nxt) => runBvFallthroughProgramAux prog fuel nxt st'

def runBvFallthroughProgram {W : Nat} (prog : Cdna3Program) (fuel : Nat) (st₀ : BvWaveState W) :
    Option (BvWaveState W) :=
  runBvFallthroughProgramAux prog fuel 0 st₀

/-- Every instruction list ending in either `.sEndpgm` or `.sBranch _` never silently falls off `[]`. -/
def EndsInTermOrBranch : List Cdna3Instr → Prop
  | [] => False
  | [.sEndpgm] => True
  | [.sBranch _] => True
  | [_] => False
  | _ :: y :: rest => EndsInTermOrBranch (y :: rest)

def ContiguousBlockIds (prog : Cdna3Program) : Prop :=
  ∀ i, i < prog.blocks.length → ∃ b, prog.blocks[i]? = some b ∧ b.id = i

omit [OpLean.Lang.HwFp] in
private lemma compileStmtAux_blocks_ids :
    ∀ (s : GStmt) (base exitId i : Nat),
      i < (compileStmtAux base exitId s).length →
      ∃ b, (compileStmtAux base exitId s)[i]? = some b ∧ b.id = base + i ∧
        EndsInTermOrBranch b.instrs
  | .skip, base, exitId, i, hi => by
      have hi0 : i = 0 := by simp [compileStmtAux] at hi; omega
      subst hi0
      exact ⟨_, rfl, by simp, by simp [EndsInTermOrBranch]⟩
  | .comment tag, base, exitId, i, hi => by
      have hi0 : i = 0 := by simp [compileStmtAux] at hi; omega
      subst hi0
      exact ⟨_, rfl, by simp, by simp [EndsInTermOrBranch]⟩
  | .seq s₁ s₂, base, exitId, i, hi => by
      simp only [compileStmtAux, List.length_append] at hi ⊢
      by_cases h1 : i < (compileStmtAux base (base + compileStmtLen s₁) s₁).length
      · obtain ⟨b, hb, hid, hterm⟩ :=
          compileStmtAux_blocks_ids s₁ base (base + compileStmtLen s₁) i h1
        exact ⟨b, by rw [List.getElem?_append_left h1]; exact hb, hid, hterm⟩
      · have hle : (compileStmtAux base (base + compileStmtLen s₁) s₁).length ≤ i := by omega
        let j := i - (compileStmtAux base (base + compileStmtLen s₁) s₁).length
        have hjLen : j < (compileStmtAux (base + compileStmtLen s₁) exitId s₂).length := by omega
        obtain ⟨b, hb, hid, hterm⟩ :=
          compileStmtAux_blocks_ids s₂ (base + compileStmtLen s₁) exitId j hjLen
        have hlen1 := compileStmtAux_length s₁ base (base + compileStmtLen s₁)
        refine ⟨b, ?_, by omega, hterm⟩
        rw [List.getElem?_append_right hle]
        exact hb
  | .ifScalar tag cond t e, base, exitId, i, hi => by
      simp only [compileStmtAux, List.length_cons, List.length_append] at hi ⊢
      cases i with
      | zero => exact ⟨_, rfl, by simp, by simp [EndsInTermOrBranch]⟩
      | succ k =>
          by_cases ht : k < (compileStmtAux (base + 1) exitId t).length
          · obtain ⟨b, hb, hid, hterm⟩ := compileStmtAux_blocks_ids t (base + 1) exitId k ht
            refine ⟨b, ?_, by omega, hterm⟩
            simp only [List.getElem?_cons_succ]
            rw [List.getElem?_append_left ht]
            exact hb
          · have hle : (compileStmtAux (base + 1) exitId t).length ≤ k := by omega
            let j := k - (compileStmtAux (base + 1) exitId t).length
            have hj : j < (compileStmtAux (base + 1 + compileStmtLen t) exitId e).length := by omega
            obtain ⟨b, hb, hid, hterm⟩ :=
              compileStmtAux_blocks_ids e (base + 1 + compileStmtLen t) exitId j hj
            have hlent := compileStmtAux_length t (base + 1) exitId
            refine ⟨b, ?_, by omega, hterm⟩
            simp only [List.getElem?_cons_succ]
            rw [List.getElem?_append_right hle]
            exact hb
  | .predSplit tag cond t e, base, exitId, i, hi => by
      simp only [compileStmtAux, List.length_cons, List.length_append] at hi ⊢
      cases i with
      | zero => exact ⟨_, rfl, by simp, by simp [EndsInTermOrBranch]⟩
      | succ k =>
          by_cases ht : k < (compileStmtAux (base + 1) exitId t).length
          · obtain ⟨b, hb, hid, hterm⟩ := compileStmtAux_blocks_ids t (base + 1) exitId k ht
            refine ⟨b, ?_, by omega, hterm⟩
            simp only [List.getElem?_cons_succ]
            rw [List.getElem?_append_left ht]
            exact hb
          · have hle : (compileStmtAux (base + 1) exitId t).length ≤ k := by omega
            let j := k - (compileStmtAux (base + 1) exitId t).length
            have hj : j < (compileStmtAux (base + 1 + compileStmtLen t) exitId e).length := by omega
            obtain ⟨b, hb, hid, hterm⟩ :=
              compileStmtAux_blocks_ids e (base + 1 + compileStmtLen t) exitId j hj
            have hlent := compileStmtAux_length t (base + 1) exitId
            refine ⟨b, ?_, by omega, hterm⟩
            simp only [List.getElem?_cons_succ]
            rw [List.getElem?_append_right hle]
            exact hb
  | .forRange tag iter lim trips body, base, exitId, i, hi => by
      simp only [compileStmtAux, List.length_cons, List.length_append, List.length_nil] at hi ⊢
      cases i with
      | zero => exact ⟨_, rfl, by simp, by simp [EndsInTermOrBranch]⟩
      | succ k =>
          by_cases hb : k < (compileStmtAux (base + 1) (base + 1 + compileStmtLen body) body).length
          · obtain ⟨b, hgb, hid, hterm⟩ :=
              compileStmtAux_blocks_ids body (base + 1) (base + 1 + compileStmtLen body) k hb
            refine ⟨b, ?_, by omega, hterm⟩
            simp only [List.getElem?_cons_succ]
            rw [List.getElem?_append_left hb]
            exact hgb
          · have hlenb := compileStmtAux_length body (base + 1) (base + 1 + compileStmtLen body)
            have hk : k = compileStmtLen body := by omega
            subst hk
            let latchBlk : Cdna3Block := {
              id := base + 1 + compileStmtLen body
              label := s!"BB_{base + 1 + compileStmtLen body}_latch_{tag}"
              instrs := [Cdna3Instr.sAddImm1U32 iter iter, Cdna3Instr.sBranch base]
              succs := [base]
            }
            refine ⟨latchBlk, ?_, by dsimp only [latchBlk]; omega, by simp [latchBlk, EndsInTermOrBranch]⟩
            simp only [List.getElem?_cons_succ]
            rw [List.getElem?_append_right (by omega), hlenb, Nat.sub_self]
            rfl
  | .pingPong tag iter lim halfTrips p p0 p1 ep, base, exitId, i, hi => by
      have hlp : (compileStmtAux base (base + compileStmtLen p) p).length = compileStmtLen p :=
        compileStmtAux_length p base (base + compileStmtLen p)
      have hl0 : (compileStmtAux (base + compileStmtLen p + 1)
          (base + compileStmtLen p + 1 + compileStmtLen p0) p0).length = compileStmtLen p0 :=
        compileStmtAux_length p0 _ _
      have hl1 : (compileStmtAux (base + compileStmtLen p + 1 + compileStmtLen p0)
          (base + compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1) p1).length =
          compileStmtLen p1 :=
        compileStmtAux_length p1 _ _
      simp only [compileStmtAux, List.append_assoc, List.cons_append, List.nil_append] at hi ⊢
      simp only [List.length_append, List.length_cons] at hi
      by_cases hA : i < compileStmtLen p
      · have hAp : i < (compileStmtAux base (base + compileStmtLen p) p).length := by omega
        obtain ⟨b, hb, hid, hterm⟩ := compileStmtAux_blocks_ids p base (base + compileStmtLen p) i hAp
        exact ⟨b, by rw [List.getElem?_append_left hAp]; exact hb, hid, hterm⟩
      · by_cases hB : i = compileStmtLen p
        · subst hB
          let hdrBlk : Cdna3Block := {
            id := base + compileStmtLen p
            label := s!"BB_{base + compileStmtLen p}_pp_hdr_{tag}"
            instrs := [Cdna3Instr.sCmpLtU32 iter lim,
              Cdna3Instr.sCbranchScc1 (base + compileStmtLen p + 1),
              Cdna3Instr.sBranch (base + compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1 + 1)]
            succs := [base + compileStmtLen p + 1,
              base + compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1 + 1]
          }
          refine ⟨hdrBlk, ?_, rfl, by simp [hdrBlk, EndsInTermOrBranch]⟩
          rw [List.getElem?_append_right (by omega), hlp, Nat.sub_self]
          rfl
        · by_cases hC : i < compileStmtLen p + 1 + compileStmtLen p0
          · let j := i - (compileStmtLen p + 1)
            have hj : j < (compileStmtAux (base + compileStmtLen p + 1)
                (base + compileStmtLen p + 1 + compileStmtLen p0) p0).length := by omega
            obtain ⟨b, hb, hid, hterm⟩ :=
              compileStmtAux_blocks_ids p0 (base + compileStmtLen p + 1)
                (base + compileStmtLen p + 1 + compileStmtLen p0) j hj
            refine ⟨b, ?_, by omega, hterm⟩
            rw [List.getElem?_append_right (by omega), hlp,
                show i - compileStmtLen p = j + 1 by omega,
                List.getElem?_cons_succ, List.getElem?_append_left hj]
            exact hb
          · by_cases hD : i < compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1
            · let j := i - (compileStmtLen p + 1 + compileStmtLen p0)
              have hj : j < (compileStmtAux (base + compileStmtLen p + 1 + compileStmtLen p0)
                  (base + compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1) p1).length := by
                omega
              obtain ⟨b, hb, hid, hterm⟩ :=
                compileStmtAux_blocks_ids p1 (base + compileStmtLen p + 1 + compileStmtLen p0)
                  (base + compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1) j hj
              refine ⟨b, ?_, by omega, hterm⟩
              rw [List.getElem?_append_right (by omega), hlp,
                  show i - compileStmtLen p = (compileStmtLen p0 + j) + 1 by omega,
                  List.getElem?_cons_succ,
                  List.getElem?_append_right (by omega), hl0,
                  Nat.add_sub_cancel_left, List.getElem?_append_left hj]
              exact hb
            · by_cases hE : i = compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1
              · subst hE
                let latchBlk : Cdna3Block := {
                  id := base + compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1
                  label := s!"BB_{base + compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1}_pp_latch_{tag}"
                  instrs := [Cdna3Instr.sAddImm1U32 iter iter, Cdna3Instr.sBranch (base + compileStmtLen p)]
                  succs := [base + compileStmtLen p]
                }
                refine ⟨latchBlk, ?_, by dsimp only [latchBlk]; omega, by simp [latchBlk, EndsInTermOrBranch]⟩
                rw [List.getElem?_append_right (by omega), hlp,
                    show compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1 - compileStmtLen p =
                      (compileStmtLen p0 + compileStmtLen p1) + 1 by omega,
                    List.getElem?_cons_succ,
                    List.getElem?_append_right (by omega), hl0,
                    List.getElem?_append_right (by omega), hl1,
                    Nat.add_sub_cancel_left, Nat.sub_self]
                rfl
              · let j := i - (compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1 + 1)
                have hje : j < (compileStmtAux
                    (base + compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1 + 1) exitId ep).length := by
                  omega
                obtain ⟨b, hb, hid, hterm⟩ :=
                  compileStmtAux_blocks_ids ep
                    (base + compileStmtLen p + 1 + compileStmtLen p0 + compileStmtLen p1 + 1) exitId j hje
                refine ⟨b, ?_, by omega, hterm⟩
                rw [List.getElem?_append_right (by omega), hlp,
                    show i - compileStmtLen p = (compileStmtLen p0 + compileStmtLen p1 + j + 1) + 1 by omega,
                    List.getElem?_cons_succ,
                    List.getElem?_append_right (by omega), hl0,
                    List.getElem?_append_right (by omega), hl1,
                    show compileStmtLen p0 + compileStmtLen p1 + j + 1 - compileStmtLen p0 - compileStmtLen p1 =
                      j + 1 by omega,
                    List.getElem?_cons_succ]
                exact hb
  | .ctaGrid _ _ _ body, base, exitId, i, hi =>
      compileStmtAux_blocks_ids body base exitId i hi
  | .call _ body, base, exitId, i, hi =>
      compileStmtAux_blocks_ids body base exitId i hi
  | .letScalar .., base, exitId, i, hi
  | .sLoad .., base, exitId, i, hi
  | .valu .., base, exitId, i, hi
  | .valuOp .., base, exitId, i, hi
  | .mfma .., base, exitId, i, hi
  | .wmma .., base, exitId, i, hi
  | .hbmLoad .., base, exitId, i, hi
  | .hbmLoadToLds .., base, exitId, i, hi
  | .hbmStore .., base, exitId, i, hi
  | .globalLoad .., base, exitId, i, hi
  | .globalStore .., base, exitId, i, hi
  | .ldsRead .., base, exitId, i, hi
  | .ldsWrite .., base, exitId, i, hi
  | .dsSwizzle .., base, exitId, i, hi
  | .waitVm .., base, exitId, i, hi
  | .waitLgkm .., base, exitId, i, hi
  | .waitBoth .., base, exitId, i, hi
  | .waitVs .., base, exitId, i, hi
  | .barrier, base, exitId, i, hi => by
      have hi0 : i = 0 := by simp [compileStmtAux, compileAtomicInstr?] at hi; omega
      subst hi0
      simp only [compileStmtAux]
      refine ⟨_, rfl, by simp, ?_⟩
      simp [branchEnd, EndsInTermOrBranch]

omit [OpLean.Lang.HwFp] in
theorem compileKernel_contiguous_and_terminated (k : GKernel) :
    ContiguousBlockIds (compileKernel k) ∧
    ∀ b ∈ (compileKernel k).blocks, EndsInTermOrBranch b.instrs := by
  have hBody := compileStmtAux_blocks_ids k.body 0 (compileStmtLen k.body)
  have hBodyLen : (compileStmtAux 0 (compileStmtLen k.body) k.body).length = compileStmtLen k.body :=
    compileStmtAux_length k.body 0 (compileStmtLen k.body)
  constructor
  · intro i hi
    dsimp only [compileKernel] at hi ⊢
    rw [List.length_append, hBodyLen, List.length_singleton] at hi
    by_cases h1 : i < compileStmtLen k.body
    · obtain ⟨b, hb, hid, _⟩ := hBody i (by omega)
      exact ⟨b, by rw [List.getElem?_append_left (by omega)]; exact hb, by omega⟩
    · have hiE : i = compileStmtLen k.body := by omega
      subst hiE
      let exitId := compileStmtLen k.body
      let exitBlk : Cdna3Block :=
        { id := exitId, label := s!"BB_{exitId}_endpgm", instrs := [.sEndpgm], succs := [] }
      refine ⟨exitBlk, ?_, rfl⟩
      rw [List.getElem?_append_right (by omega), hBodyLen, Nat.sub_self]
      rfl
  · intro b hb
    dsimp only [compileKernel] at hb
    rcases List.mem_append.mp hb with hIn | hExit
    · obtain ⟨i, hi, heq⟩ := List.mem_iff_getElem.mp hIn
      obtain ⟨b', hb', _, hterm⟩ := hBody i hi
      rw [List.getElem?_eq_getElem hi, heq] at hb'
      injection hb' with hbEq
      subst hbEq
      exact hterm
    · simp only [List.mem_singleton] at hExit
      subst hExit
      simp [EndsInTermOrBranch]

private lemma execBvFallthrough_of_endsInTermOrBranch {W : Nat} (next? : Option Nat)
    (instrs : List Cdna3Instr) (st : BvWaveState W) (ht : EndsInTermOrBranch instrs) :
    execBvFallthroughBlockInstrs next? instrs st = execBvBlockInstrs instrs st := by
  match instrs with
  | [] => exact False.elim ht
  | [.sEndpgm] => simp [execBvFallthroughBlockInstrs, execBvBlockInstrs]
  | [.sBranch tgt] => simp [execBvFallthroughBlockInstrs, execBvBlockInstrs]
  | [x] =>
      cases x <;>
        first
        | exact False.elim ht
        | simp [execBvFallthroughBlockInstrs, execBvBlockInstrs]
  | x :: y :: rest =>
      have ht' : EndsInTermOrBranch (y :: rest) := by simpa [EndsInTermOrBranch] using ht
      cases x with
      | sEndpgm => simp [execBvFallthroughBlockInstrs, execBvBlockInstrs]
      | sBranch tgt => simp [execBvFallthroughBlockInstrs, execBvBlockInstrs]
      | sCbranchScc1 tgt =>
          by_cases hs : st.scc = true
          · simp [execBvFallthroughBlockInstrs, execBvBlockInstrs, hs]
          · have hsf : st.scc = false := Bool.eq_false_iff.mpr hs
            change (if st.scc then (st, some tgt) else execBvFallthroughBlockInstrs next? (y :: rest) st) =
              (if st.scc then (st, some tgt) else execBvBlockInstrs (y :: rest) st)
            rw [hsf]; simp only [Bool.false_eq_true, ↓reduceIte]
            exact execBvFallthrough_of_endsInTermOrBranch next? (y :: rest) st ht'
      | sCbranchScc0 tgt =>
          by_cases hs : st.scc = true
          · change (if !st.scc then (st, some tgt) else execBvFallthroughBlockInstrs next? (y :: rest) st) =
              (if !st.scc then (st, some tgt) else execBvBlockInstrs (y :: rest) st)
            rw [hs]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            exact execBvFallthrough_of_endsInTermOrBranch next? (y :: rest) st ht'
          · simp [execBvFallthroughBlockInstrs, execBvBlockInstrs, hs]
      | _ =>
          simpa [execBvFallthroughBlockInstrs, execBvBlockInstrs] using
            execBvFallthrough_of_endsInTermOrBranch next? (y :: rest) (execBvInstr _ st) ht'

private lemma execBvFallthrough_dropTrailingBranch {W : Nat} (nid : Nat)
    (instrs : List Cdna3Instr) (st : BvWaveState W) (ht : EndsInTermOrBranch instrs) :
    execBvFallthroughBlockInstrs (some nid) (dropTrailingBranch nid instrs) st =
      execBvBlockInstrs instrs st := by
  match instrs with
  | [] => exact False.elim ht
  | [.sEndpgm] => simp [dropTrailingBranch, execBvFallthroughBlockInstrs, execBvBlockInstrs]
  | [.sBranch tgt] =>
      by_cases heq : tgt = nid
      · subst heq; simp [dropTrailingBranch, execBvFallthroughBlockInstrs, execBvBlockInstrs]
      · have hbeq : (tgt == nid) = false := beq_false_of_ne heq
        simp [dropTrailingBranch, hbeq, execBvFallthroughBlockInstrs, execBvBlockInstrs]
  | [x] =>
      cases x with
      | sEndpgm => simp [dropTrailingBranch, execBvFallthroughBlockInstrs, execBvBlockInstrs]
      | sBranch tgt =>
          by_cases heq : tgt = nid
          · subst heq; simp [dropTrailingBranch, execBvFallthroughBlockInstrs, execBvBlockInstrs]
          · have hbeq : (tgt == nid) = false := beq_false_of_ne heq
            simp [dropTrailingBranch, hbeq, execBvFallthroughBlockInstrs, execBvBlockInstrs]
      | _ => simp [EndsInTermOrBranch] at ht
  | x :: y :: rest =>
      have ht' : EndsInTermOrBranch (y :: rest) := by simpa [EndsInTermOrBranch] using ht
      have ih := execBvFallthrough_dropTrailingBranch (W := W) nid (y :: rest)
      cases x with
      | sEndpgm => simp [dropTrailingBranch, execBvFallthroughBlockInstrs, execBvBlockInstrs]
      | sBranch tgt => simp [dropTrailingBranch, execBvFallthroughBlockInstrs, execBvBlockInstrs]
      | sCbranchScc1 tgt =>
          by_cases hs : st.scc = true
          · simp [dropTrailingBranch, execBvFallthroughBlockInstrs, execBvBlockInstrs, hs]
          · have hsf : st.scc = false := Bool.eq_false_iff.mpr hs
            change (if st.scc then (st, some tgt) else
              execBvFallthroughBlockInstrs (some nid) (dropTrailingBranch nid (y :: rest)) st) =
              (if st.scc then (st, some tgt) else execBvBlockInstrs (y :: rest) st)
            rw [hsf]; simp only [Bool.false_eq_true, ↓reduceIte]
            exact ih st ht'
      | sCbranchScc0 tgt =>
          by_cases hs : st.scc = true
          · change (if !st.scc then (st, some tgt) else
              execBvFallthroughBlockInstrs (some nid) (dropTrailingBranch nid (y :: rest)) st) =
              (if !st.scc then (st, some tgt) else execBvBlockInstrs (y :: rest) st)
            rw [hs]; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            exact ih st ht'
          · simp [dropTrailingBranch, execBvFallthroughBlockInstrs, execBvBlockInstrs, hs]
      | _ =>
          simpa [dropTrailingBranch, execBvFallthroughBlockInstrs, execBvBlockInstrs] using
            ih (execBvInstr _ st) ht'

theorem execBvBlock_elide_eq {W : Nat} (prog : Cdna3Program)
    (hTerm : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs)
    (pc : Nat) (st : BvWaveState W) (bOrig bElide : Cdna3Block)
    (hOrig : prog.blocks[pc]? = some bOrig)
    (hElide : (elideFallthrough prog).blocks[pc]? = some bElide) :
    execBvFallthroughBlockInstrs ((elideFallthrough prog).blocks[pc + 1]?.map (·.id)) bElide.instrs st =
      execBvBlockInstrs bOrig.instrs st := by
  have hbTerm : EndsInTermOrBranch bOrig.instrs := hTerm bOrig (List.mem_of_getElem? hOrig)
  dsimp only [elideFallthrough] at hElide ⊢
  rw [elideFallthroughBlocks_getElem?, hOrig] at hElide
  simp only [Option.some.injEq] at hElide
  subst hElide
  cases hNxt : prog.blocks[pc + 1]? with
  | none =>
      have hNxtE : (elideFallthroughBlocks prog.blocks)[pc + 1]? = none := by
        rw [elideFallthroughBlocks_getElem?, hNxt]
      rw [hNxtE]
      exact execBvFallthrough_of_endsInTermOrBranch none bOrig.instrs st hbTerm
  | some nb =>
      have hNxtE : ((elideFallthroughBlocks prog.blocks)[pc + 1]?.map (·.id)) = some nb.id := by
        rw [elideFallthroughBlocks_getElem?, hNxt]
        cases hNxt2 : prog.blocks[pc + 1 + 1]? <;>
          simp [elideFallthroughBlock, Option.map]
      rw [hNxtE]
      exact execBvFallthrough_dropTrailingBranch nb.id bOrig.instrs st hbTerm

theorem bvCfgSteps_iff_fallthrough {W : Nat} (prog : Cdna3Program)
    (hTerm : ∀ b ∈ prog.blocks, EndsInTermOrBranch b.instrs)
    (pc₀ : Nat) (st₀ : BvWaveState W) (pcF : Nat) (stF : BvWaveState W) :
    BvCfgSteps prog pc₀ st₀ pcF stF ↔
      BvFallthroughCfgSteps (elideFallthrough prog) pc₀ st₀ pcF stF := by
  constructor
  · intro h
    induction h with
    | refl _ _ => exact BvFallthroughCfgSteps.refl _ _
    | @step pc mid _ st st' _ blk hblk hex _ ih =>
        have hlt : pc < prog.blocks.length := by
          by_contra hge
          rw [List.getElem?_eq_none (by omega)] at hblk
          cases hblk
        have hltE : pc < (elideFallthrough prog).blocks.length := by
          simpa [elideFallthrough, elideFallthroughBlocks_length] using hlt
        obtain ⟨bElide, hElide⟩ : ∃ be, (elideFallthrough prog).blocks[pc]? = some be :=
          ⟨_, List.getElem?_eq_getElem hltE⟩
        have hexE := execBvBlock_elide_eq prog hTerm pc st blk bElide hblk hElide
        exact BvFallthroughCfgSteps.step hElide (hexE.trans hex) ih
  · intro h
    induction h with
    | refl _ _ => exact BvCfgSteps.refl _ _
    | @step pc mid _ bElide st st' _ hElide hexE _ ih =>
        have hltE : pc < (elideFallthrough prog).blocks.length := by
          by_contra hge
          rw [List.getElem?_eq_none (by omega)] at hElide
          cases hElide
        have hlt : pc < prog.blocks.length := by
          simpa [elideFallthrough, elideFallthroughBlocks_length] using hltE
        obtain ⟨bOrig, hOrig⟩ : ∃ bo, prog.blocks[pc]? = some bo :=
          ⟨_, List.getElem?_eq_getElem hlt⟩
        have hex := (execBvBlock_elide_eq prog hTerm pc st bOrig bElide hOrig hElide).symm.trans hexE
        exact BvCfgSteps.step hOrig hex ih

/-- Machine-checked semantics preservation theorem: fallthrough branch elision yields an identical
machine execution relation `BvFallthroughCfgExec` on every compiled kernel `compileKernel k`. -/
theorem elideFallthrough_preserves_bvCfgExec {W : Nat} (k : GKernel) (st₀ stF : BvWaveState W) :
    BvCfgExec (compileKernel k) st₀ stF ↔
      BvFallthroughCfgExec (elideFallthrough (compileKernel k)) st₀ stF := by
  have hTerm := (compileKernel_contiguous_and_terminated k).2
  constructor
  · rintro ⟨exitPc, exitBlk, stExit, hSteps, hExit, hEnd⟩
    have hlt : exitPc < (compileKernel k).blocks.length := by
      by_contra hge
      rw [List.getElem?_eq_none (by omega)] at hExit
      cases hExit
    have hltE : exitPc < (elideFallthrough (compileKernel k)).blocks.length := by
      simpa [elideFallthrough, elideFallthroughBlocks_length] using hlt
    obtain ⟨bElide, hElide⟩ : ∃ be, (elideFallthrough (compileKernel k)).blocks[exitPc]? = some be :=
      ⟨_, List.getElem?_eq_getElem hltE⟩
    have hEndE := (execBvBlock_elide_eq (compileKernel k) hTerm exitPc stExit exitBlk bElide hExit hElide).trans hEnd
    exact ⟨exitPc, bElide, stExit,
      (bvCfgSteps_iff_fallthrough (compileKernel k) hTerm 0 st₀ exitPc stExit).mp hSteps,
      hElide, hEndE⟩
  · rintro ⟨exitPc, bElide, stExit, hStepsE, hElide, hEndE⟩
    have hltE : exitPc < (elideFallthrough (compileKernel k)).blocks.length := by
      by_contra hge
      rw [List.getElem?_eq_none (by omega)] at hElide
      cases hElide
    have hlt : exitPc < (compileKernel k).blocks.length := by
      simpa [elideFallthrough, elideFallthroughBlocks_length] using hltE
    obtain ⟨bOrig, hOrig⟩ : ∃ bo, (compileKernel k).blocks[exitPc]? = some bo :=
      ⟨_, List.getElem?_eq_getElem hlt⟩
    have hEnd := (execBvBlock_elide_eq (compileKernel k) hTerm exitPc stExit bOrig bElide hOrig hElide).symm.trans hEndE
    exact ⟨exitPc, bOrig, stExit,
      (bvCfgSteps_iff_fallthrough (compileKernel k) hTerm 0 st₀ exitPc stExit).mpr hStepsE,
      hOrig, hEnd⟩

theorem runBvFallthroughProgramAux_sound {W : Nat} (prog : Cdna3Program)
    (fuel pc : Nat) (st stF : BvWaveState W)
    (h : runBvFallthroughProgramAux prog fuel pc st = some stF) :
    ∃ exitPc exitBlk stExit,
      BvFallthroughCfgSteps prog pc st exitPc stExit ∧
      prog.blocks[exitPc]? = some exitBlk ∧
      execBvFallthroughBlockInstrs (prog.blocks[exitPc + 1]?.map (·.id)) exitBlk.instrs stExit =
        (stF, none) := by
  induction fuel generalizing pc st with
  | zero => simp [runBvFallthroughProgramAux] at h
  | succ f ih =>
      unfold runBvFallthroughProgramAux at h
      split at h
      · cases h
      · rename_i blk hblk
        split at h
        · rename_i st' hex
          injection h with hEq
          subst hEq
          exact ⟨pc, blk, st, BvFallthroughCfgSteps.refl pc st, hblk, hex⟩
        · rename_i st' nxt hex
          obtain ⟨exitPc, exitBlk, stExit, hSteps, hExit, hEnd⟩ := ih nxt st' h
          exact ⟨exitPc, exitBlk, stExit,
            BvFallthroughCfgSteps.step hblk hex hSteps, hExit, hEnd⟩

theorem runBvFallthroughProgram_sound {W : Nat} (prog : Cdna3Program) (fuel : Nat)
    (st₀ stF : BvWaveState W) (h : runBvFallthroughProgram prog fuel st₀ = some stF) :
    BvFallthroughCfgExec prog st₀ stF :=
  runBvFallthroughProgramAux_sound prog fuel 0 st₀ stF h

end OpLean.Lang
