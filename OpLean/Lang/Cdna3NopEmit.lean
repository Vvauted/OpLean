/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.Gfx11Emit
public import OpLean.AMDGPU.HardwareHazards

/-!
# gfx942 (CDNA3) `s_nop` Wait States for Emitted Programs (`OpLean.Lang.Cdna3NopEmit`)

`gfx11EmitStage` only handles the gfx1100 software hazards; on every other target its checker
`gfx11HazardCheckProgram` is vacuous. A gfx942 program therefore reached the encoder without any
check of the CDNA3 wait-state hazards that LLVM's `GCNHazardRecognizer` resolves with `s_nop`
(e.g. `v_mfma_f32_16x16x16_bf16 a[0:3], …` immediately followed by `global_store_dword v, a0, …`,
which needs 7 wait states). This file closes that gap for every non-gfx1100 program (the emitter
encodes every non-gfx1100 program with the CDNA3 tables):

1. **IR classifier** `Cdna3Instr.cdna3NopOp`: maps every emitted instruction to the existing
   CDNA3 hazard model `OpLean.AMDGPU.Cdna3NopKind`, with the register footprint the *encoder*
   gives it (`lowerCdna3InstrCdna3`: memory/DS/MFMA data operands follow the `acc` bit, VALU sources
   `agpr`-kind spans are encoded as VGPRs, the MFMA `srcC` register file follows `acc_cd`) and the
   hardware operand widths (`v_mfma_f32_16x16x16_bf16`: 4 dst / 2 A / 2 B / 4 C registers). It is
   chosen at least as strict as LLVM 18 (`GCNHazardRecognizer::checkMAIVALUHazards`,
   `checkMAIHazards90A`, `checkVALUHazards` for `gfx940`/`gfx942`):
   * `v_mfma_f32_16x16x16_bf16` is a 4-pass XDL op (LLVM 18 `gfx942` sched model; `llc` inserts
     `s_nop 6` = 7 wait states before a VALU or VMEM read of its result). It is the only MFMA the
     compiler emits; a program with any other MFMA (or a `v_wmma`) is rejected by
     `cdna3NopCheckProgram` (`Cdna3Instr.cdna3NopModelled`), so no other pass count or
     `srcC`-forwarding rule needs to be trusted;
   * DS instructions are classified with the `vmem` kind, which adds the MFMA-`srcC` WAR check that
     the model's `ds` kind lacks (LLVM's `IsMemOrExport` includes DS);
   * the MFMA `srcC` WAR window is applied whatever the register file of `srcC` (LLVM's
     `IsSMFMAReadAsCFn` does not restrict it to VGPRs);
   * the full-overlap `srcC` exemption (`0` wait states) is the model's same-family rule, which
     LLVM also grants (any full-register overlap, except 2-pass / DGEMM 4x4 producers).
2. **LLVM wait-state counting** (`stepNopNextL`, `CfgNopSafeL`). The model's `stepNopNext` ages the
   pending windows by `passes` at an intervening MFMA; LLVM (`SIInstrInfo::getNumWaitStates`)
   counts every instruction except `s_nop N` (`N + 1`) as one wait state. `stepNopNextL` is
   `stepNopNext` with that LLVM ageing (the MFMA's own windows are unchanged). The program check
   requires **both** `CfgNopSafe` (existing model) and `CfgNopSafeL` (`cdna3NopCheckProgram_sound`).
3. **Insertion pass** `cdna3FixNops`: inserts `s_nop 0` in front of every instruction that is
   unsafe in either model from untrusted inferred block invariants, until it is safe. `s_nop` is an
   identity instruction (`Cdna3Instr.isHzNop`), so the result is related to the input by
   `HzNopBlocks` (`cdna3FixNops_spec`), and the semantic-preservation theorems of
   `OpLean.Lang.Gfx11Emit` apply. The certificate re-runs the checker on the result.
4. **Emission check** `cdna3KernelEmitCheck`, evaluated by `decide +kernel` for every
   `VerifiedKernel` (`VerifiedKernel.cdna3Proof`).
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

-- ===========================================================================
-- 1. IR → `Cdna3NopKind` classifier (encoder register footprint)
-- ===========================================================================

/-- Bit mask of the `n` scoreboard registers `off + base … off + base + n - 1`
(`0…` VGPR, `1000…` AGPR, `2000…` SGPR, as in `GRegSpan.toSbRegs`). -/
def cdna3RegSpanMask (off base n : Nat) : Nat := ((1 <<< n) - 1) <<< (off + base)

/-- Registers a memory / DS / MFMA data operand names in hardware: the `acc` bit selects the AGPR
file iff `r.kind = .agpr` (otherwise `v[base]`); at least `hw` registers (the hardware width). -/
def cdna3VecMask (r : GRegSpan) (hw : Nat) : Nat :=
  cdna3RegSpanMask (if r.kind == .agpr then sbAgprOffset else 0) r.base (max r.count hw)

/-- VGPR/AGPR part of a VALU source: `encodeSrc512Spec` encodes both `vgpr` and `agpr` spans as
`v[base]`; an `agpr` span additionally counts `a[base]` (conservative). -/
def cdna3ValuSrcVecMask (r : GRegSpan) : Nat :=
  match r.kind with
  | .sgpr => 0
  | .vgpr => cdna3RegSpanMask 0 r.base (max r.count 1)
  | .agpr => cdna3RegSpanMask 0 r.base (max r.count 1) ||| cdna3RegSpanMask sbAgprOffset r.base (max r.count 1)

/-- SGPR part of a VALU source. -/
def cdna3ValuSrcSgMask (r : GRegSpan) : Nat :=
  match r.kind with
  | .sgpr => cdna3RegSpanMask sbSgprOffset r.base (max r.count 1)
  | _ => 0

/-- VALU destination: the `vdst` field is always a VGPR; an `agpr` span also counts `a[base]`. -/
def cdna3ValuDstMask (r : GRegSpan) : Nat :=
  cdna3RegSpanMask 0 r.base (max r.count 1) |||
    (if r.kind == .agpr then cdna3RegSpanMask sbAgprOffset r.base (max r.count 1) else 0)

def cdna3GValuSrcVecMask : GValuSrc → Nat
  | .reg r => cdna3ValuSrcVecMask r
  | .imm _ => 0

def cdna3GValuSrcSgMask : GValuSrc → Nat
  | .reg r => cdna3ValuSrcSgMask r
  | .imm _ => 0

/-- `TRANS` VALU ops (`v_exp_f32`, `v_rcp_f32`): `gfx940` has the TRANS→VALU forwarding hazard. -/
def cdna3ValuIsTrans : GValuOp → Bool
  | .exp | .frcp => true
  | _ => false

/-- The MFMA mnemonics whose gfx942 hazard shape is modelled: `v_mfma_f32_16x16x16_bf16` (gfx940
`V_MFMA_F32_16X16X16BF16_1K`, XDL, 4 passes in the LLVM 18 sched model; `D`/`C` 4 registers, `A`/`B`
2 registers), the only MFMA the compiler emits. -/
def cdna3MfmaKnown (m : String) : Bool := m == "v_mfma_f32_16x16x16_bf16"

/-- `(passes, dst registers, A/B registers)` of an MFMA mnemonic on gfx942 (16 passes, 32 / 4
registers for an unmodelled mnemonic; such programs are rejected anyway). -/
def cdna3MfmaShape (m : String) : Nat × Nat × Nat :=
  if cdna3MfmaKnown m then (4, 4, 2) else (16, 32, 4)

/-- Instructions whose CDNA3 hazard view is modelled: everything except an MFMA with an unmodelled
mnemonic and `v_wmma` (not a gfx942 instruction). -/
def Cdna3Instr.cdna3NopModelled : Cdna3Instr → Bool
  | .vMfma m .. => cdna3MfmaKnown m
  | .vWmma .. => false
  | _ => true

/-- The CDNA3 hazard-model view of an emitted instruction (see the module doc). -/
def Cdna3Instr.cdna3NopOp : Cdna3Instr → Cdna3NopKind
  | .bufferLoad w vdata vaddr srsrc soffset =>
      .vmem (cdna3RegSpanMask sbSgprOffset srsrc 4 ||| cdna3RegSpanMask sbSgprOffset soffset 1)
        (cdna3RegSpanMask 0 vaddr 1) (cdna3VecMask vdata w.dwords) 0 0 false
  | .bufferLoadLds _ vaddr srsrc soffset _ =>
      .vmem (cdna3RegSpanMask sbSgprOffset srsrc 4 ||| cdna3RegSpanMask sbSgprOffset soffset 1)
        (cdna3RegSpanMask 0 vaddr 1) 0 0 0 true
  | .bufferStore w vdata vaddr srsrc soffset =>
      let d := cdna3VecMask vdata w.dwords
      .vmem (cdna3RegSpanMask sbSgprOffset srsrc 4 ||| cdna3RegSpanMask sbSgprOffset soffset 1)
        (d ||| cdna3RegSpanMask 0 vaddr 1) 0 (match w with | .b128 => d | _ => 0) 2 false
  | .globalLoad w vdst vaddr saddr _ =>
      .vmem (cdna3RegSpanMask sbSgprOffset saddr 2) (cdna3RegSpanMask 0 vaddr 1)
        (cdna3VecMask vdst w.dwords) 0 0 false
  | .globalStore w vsrc vaddr saddr _ =>
      let d := cdna3VecMask vsrc w.dwords
      .vmem (cdna3RegSpanMask sbSgprOffset saddr 2) (d ||| cdna3RegSpanMask 0 vaddr 1) 0
        (match w with | .b128 => d | _ => 0) 2 false
  | .sLoad .. => .smem
  | .dsRead w vdst addr _ =>
      .vmem 0 (cdna3RegSpanMask 0 addr 1) (cdna3VecMask vdst w.dwords) 0 0 true
  | .dsWrite w addr src _ =>
      .vmem 0 (cdna3RegSpanMask 0 addr 1 ||| cdna3VecMask src w.dwords) 0 0 0 true
  | .dsSwizzle vdst addr _ =>
      .vmem 0 (cdna3RegSpanMask 0 addr 1) (cdna3VecMask vdst 1) 0 0 true
  | .vMfma m vdst srcA srcB accSrc =>
      let sh := cdna3MfmaShape m
      .mfma 1 sh.1 true false false (cdna3VecMask vdst sh.2.1)
        (cdna3VecMask srcA sh.2.2 ||| cdna3VecMask srcB sh.2.2)
        (cdna3VecMask accSrc sh.2.1 ||| cdna3VecMask { accSrc with kind := vdst.kind } sh.2.1) true
  | .vWmma m vdst srcA srcB accSrc =>
      .mfma 2 16 true false false (cdna3VecMask vdst 32)
        (cdna3VecMask srcA 8 ||| cdna3VecMask srcB 8)
        (cdna3VecMask accSrc 32 ||| cdna3VecMask { accSrc with kind := vdst.kind } 32) true
  | .vAlu op dst srcs =>
      .valu (srcs.foldl (fun a r => a ||| cdna3ValuSrcSgMask r) 0) 0
        (srcs.foldl (fun a r => a ||| cdna3ValuSrcVecMask r) 0) (cdna3ValuDstMask dst)
        false (cdna3ValuIsTrans op) false false false false false 0
  | .vAluOp op dst srcs =>
      .valu (srcs.foldl (fun a r => a ||| cdna3GValuSrcSgMask r) 0) 0
        (srcs.foldl (fun a r => a ||| cdna3GValuSrcVecMask r) 0) (cdna3ValuDstMask dst)
        false (cdna3ValuIsTrans op) false false false false false 0
  | .sMovB32 dst _ | .sMovkI32 dst _ | .sAddU32 dst _ _ | .sAddImm1U32 dst _
  | .sAddImmU32 dst _ _ | .sSubU32 dst _ _ | .sMulI32 dst _ _ | .sLshlB32 dst _ _ =>
      .salu (dst == 124)
  | .sCmpLtU32 .. | .sCmpLgZeroU32 _ => .salu false
  | .sNop => .sNop 1
  | .vNop => .valu 0 0 0 0 false false false false false false false 0
  | .sCbranchScc1 _ | .sCbranchScc0 _ | .sBranch _ | .sWaitcnt .. | .sWaitcntVscnt _
  | .sBarrier | .sEndpgm | .sWaitcntDepctr _ => .other

/-- The `NopCfg` of a program: block `i`'s ops are its instructions' hazard views, successors are
block indices (as in `Cdna3Program.toSbCfg`). -/
def Cdna3Program.toNopCfg (p : Cdna3Program) : NopCfg :=
  p.blocks.map fun b => { ops := b.instrs.map Cdna3Instr.cdna3NopOp, succs := b.succs }

-- ===========================================================================
-- 2. LLVM wait-state counting (`stepNopNextL`, `CfgNopSafeL`)
-- ===========================================================================

/-- Wait states an instruction contributes in LLVM (`SIInstrInfo::getNumWaitStates`): `s_nop N`
gives `N + 1` (`.sNop w` stands for `w` wait states), every other instruction one. -/
def nopAgeL : Cdna3NopKind → Nat
  | .sNop w => max 1 w
  | _ => 1

/-- `stepNopNext` with LLVM ageing: the pending windows age by `nopAgeL op` instead of
`op.waitStates` (they differ only for MFMA, `passes` vs `1`); the windows `op` opens are those of
`stepNopNext`. -/
def stepNopNextL (w : NopWheel) (op : Cdna3NopKind) : NopWheel :=
  stepNopNext (List.replicate (op.waitStates - nopAgeL op) emptyNopSlice ++ w) op

def nopBlockSafeL : NopWheel → List Cdna3NopKind → Bool
  | _, [] => true
  | w, op :: rest => stepNopSafe w op && nopBlockSafeL (stepNopNextL w op) rest

def nopRunBlockL (w : NopWheel) (ops : List Cdna3NopKind) : NopWheel :=
  ops.foldl stepNopNextL w

/-- Reachable `(block, wheel)` pairs under LLVM ageing. -/
inductive CfgNopReachableL (cfg : NopCfg) : Nat → NopWheel → Prop where
  | entry : CfgNopReachableL cfg 0 emptyNopWheel
  | step {pc succ : Nat} {bb : NopBasicBlock} {w : NopWheel} :
      CfgNopReachableL cfg pc w → cfg[pc]? = some bb → succ ∈ bb.succs →
      CfgNopReachableL cfg succ (nopRunBlockL w bb.ops)

/-- **Specification (LLVM counting).** Along every CFG path from the entry, every instruction is
issued outside every hazard window opened before it, counting wait states as LLVM does. -/
def CfgNopSafeL (cfg : NopCfg) : Prop :=
  ∀ pc w bb, CfgNopReachableL cfg pc w → cfg[pc]? = some bb → nopBlockSafeL w bb.ops = true

theorem sliceLe_empty_empty : sliceLe emptyNopSlice emptyNopSlice = true := by decide

theorem wheelLe_pad (k : Nat) {w1 w2 : NopWheel} (h : wheelLe w1 w2 = true) :
    wheelLe (List.replicate k emptyNopSlice ++ w1) (List.replicate k emptyNopSlice ++ w2) = true := by
  induction k with
  | zero => simpa using h
  | succ k ih =>
      simp only [List.replicate_succ, List.cons_append, wheelLe, Bool.and_eq_true]
      exact ⟨sliceLe_empty_empty, ih⟩

theorem stepNopNextL_mono {w1 w2 : NopWheel} (op : Cdna3NopKind) (h : wheelLe w1 w2 = true) :
    wheelLe (stepNopNextL w1 op) (stepNopNextL w2 op) = true :=
  stepNopNext_mono op (wheelLe_pad _ h)

theorem nopBlockSafeL_mono : ∀ {w1 w2 : NopWheel} (ops : List Cdna3NopKind),
    wheelLe w1 w2 = true → nopBlockSafeL w2 ops = true → nopBlockSafeL w1 ops = true
  | _, _, [], _, _ => rfl
  | _, _, op :: rest, hle, hs => by
      simp only [nopBlockSafeL, Bool.and_eq_true] at hs ⊢
      exact ⟨stepNopSafe_mono hle hs.1, nopBlockSafeL_mono rest (stepNopNextL_mono op hle) hs.2⟩

theorem nopRunBlockL_mono : ∀ {w1 w2 : NopWheel} (ops : List Cdna3NopKind),
    wheelLe w1 w2 = true → wheelLe (nopRunBlockL w1 ops) (nopRunBlockL w2 ops) = true
  | _, _, [], hle => hle
  | _, _, op :: rest, hle => by
      simp only [nopRunBlockL, List.foldl_cons]
      exact nopRunBlockL_mono rest (stepNopNextL_mono op hle)

/-- Per-block invariant check for `CfgNopSafeL`: block `i + k` (`k`-th element) is safe from
`inv[i + k]` and its output is below the invariant of every successor (all successors in range). -/
def checkNopBlocksL (n : Nat) (inv : List NopWheel) : Nat → List NopBasicBlock → Bool
  | _, [] => true
  | i, bb :: rest =>
      (nopBlockSafeL (inv.getD i emptyNopWheel) bb.ops &&
        bb.succs.all (fun s => decide (s < n) &&
          wheelLe (nopRunBlockL (inv.getD i emptyNopWheel) bb.ops) (inv.getD s emptyNopWheel))) &&
      checkNopBlocksL n inv (i + 1) rest

def checkCfgNopSafeL (cfg : NopCfg) (inv : List NopWheel) : Bool :=
  checkNopBlocksL cfg.length inv 0 cfg

theorem checkNopBlocksL_at {n : Nat} {inv : List NopWheel} :
    ∀ (i : Nat) (bbs : List NopBasicBlock), checkNopBlocksL n inv i bbs = true →
      ∀ k bb, bbs[k]? = some bb →
        nopBlockSafeL (inv.getD (i + k) emptyNopWheel) bb.ops = true ∧
        ∀ s ∈ bb.succs, s < n ∧
          wheelLe (nopRunBlockL (inv.getD (i + k) emptyNopWheel) bb.ops)
            (inv.getD s emptyNopWheel) = true
  | _, [], _, _, _, h => by simp at h
  | i, b :: rest, h, k, bb, hk => by
      simp only [checkNopBlocksL, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
      cases k with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hk
          subst hk
          exact ⟨h.1.1, fun s hs => h.1.2 s hs⟩
      | succ k =>
          simp only [List.getElem?_cons_succ] at hk
          have := checkNopBlocksL_at (i + 1) rest h.2 k bb hk
          rw [show i + (k + 1) = i + 1 + k by omega]
          exact this

/-- **Soundness of the LLVM-counting checker** (any candidate invariants). -/
theorem checkCfgNopSafeL_sound {cfg : NopCfg} {inv : List NopWheel}
    (h : checkCfgNopSafeL cfg inv = true) : CfgNopSafeL cfg := by
  have hat := checkNopBlocksL_at 0 cfg h
  have hlt : ∀ {pc : Nat} {bb : NopBasicBlock}, cfg[pc]? = some bb → pc < cfg.length := by
    intro pc bb hb
    by_contra hge
    rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hb
    cases hb
  have hreach : ∀ pc w, CfgNopReachableL cfg pc w →
      wheelLe w (inv.getD pc emptyNopWheel) = true := by
    intro pc w hr
    induction hr with
    | entry => rfl
    | @step p s bb wP _ hbb hs ih =>
        obtain ⟨_, hsucc⟩ := hat p bb hbb
        simp only [Nat.zero_add] at hsucc
        exact wheelLe_trans (nopRunBlockL_mono bb.ops ih) (hsucc s hs).2
  intro pc w bb hr hbb
  obtain ⟨hsafe, _⟩ := hat pc bb hbb
  simp only [Nat.zero_add] at hsafe
  exact nopBlockSafeL_mono bb.ops (hreach pc w hr) hsafe

-- ===========================================================================
-- 3. Untrusted invariant inference (both countings at once)
-- ===========================================================================

/-- Drop trailing empty slices (keeps the inferred wheels short; the checker re-validates). -/
def nopTrim (w : NopWheel) : NopWheel :=
  (w.reverse.dropWhile (· == emptyNopSlice)).reverse

/-- A pair of wheels: (existing model counting, LLVM counting). -/
abbrev NopPair := NopWheel × NopWheel

def nopPairJoin (a b : NopPair) : NopPair :=
  (nopTrim (wheelJoin a.1 b.1), nopTrim (wheelJoin a.2 b.2))

/-- Non-fall-through CFG edges `(src, dst)` (`dst ≠ src + 1`). -/
def nopJumpEdges (succss : List (List Nat)) : List (Nat × Nat) :=
  succss.zipIdx.flatMap fun (ss, i) => (ss.filter (· != i + 1)).map (i, ·)

/-- One forward (Gauss–Seidel) pass, as `gfx11HzPass`, over blocks of any type `α`. -/
def nopPairPass {α : Type} (succsOf : α → List Nat) (tf : NopPair → α → NopPair)
    (J : List (Nat × Nat)) (oldOuts : List NopPair) :
    List α → Nat → List Nat → NopPair → List NopPair × List NopPair
  | [], _, _, _ => ([], [])
  | b :: bs, i, psuccs, pout =>
      let base : NopPair := if i == 0 then ([], []) else if psuccs.contains i then pout else ([], [])
      let sin := (J.filter (·.2 == i)).foldl (fun acc e => nopPairJoin acc (oldOuts.getD e.1 ([], []))) base
      let sout := tf sin b
      let r := nopPairPass succsOf tf J oldOuts bs (i + 1) (succsOf b) sout
      (sin :: r.1, sout :: r.2)

/-- Forward passes from the out-states `outs` until they are stable or the fuel runs out. -/
def nopPairIter {α : Type} (succsOf : α → List Nat) (tf : NopPair → α → NopPair)
    (bs : List α) (J : List (Nat × Nat)) : Nat → List NopPair → List NopPair
  | 0, outs => outs
  | n + 1, outs =>
      let outs' := (nopPairPass succsOf tf J outs bs 0 [] ([], [])).2
      if outs' == outs then outs else nopPairIter succsOf tf bs J n outs'

/-- Length of the CDNA3 wait-state wheel: the largest wait-state requirement (18, an XDL MFMA
with 16 passes) plus one. A hazard fact lives at most this many wait states. -/
def nopWheelHorizon : Nat := 19

/-- Fuel of the fixed-point iteration over `n` blocks: `nopWheelHorizon · (n + 1)` passes. Every
fact of a wheel expires within `nopWheelHorizon` wait states, so a fact that is still new after a
pass was regenerated inside the loop it travels around; the budget allows one regeneration per
block and wheel slot. The inferred states are untrusted: `cdna3NopCheckCfgWith` re-validates them
(its soundness does not depend on them), so running out of fuel can only make the check fail
(incompleteness). The budget is at least the former four passes. -/
def nopPairFuel (n : Nat) : Nat := nopWheelHorizon * (n + 1)

/-- Inferred block in-states: forward passes until the out-states are stable (at most
`nopPairFuel` passes), then the in-states of a final pass. -/
def nopPairAnalyze {α : Type} (succsOf : α → List Nat) (tf : NopPair → α → NopPair)
    (bs : List α) : List NopPair :=
  let J := nopJumpEdges (bs.map succsOf)
  (nopPairPass succsOf tf J (nopPairIter succsOf tf bs J (nopPairFuel bs.length) (bs.map fun _ => ([], [])))
    bs 0 [] ([], [])).1

def cdna3NopRunPair (w : NopPair) (ops : List Cdna3NopKind) : NopPair :=
  (nopTrim (nopRunBlock w.1 ops), nopTrim (nopRunBlockL w.2 ops))

def cdna3NopInv (cfg : NopCfg) : List NopPair :=
  nopPairAnalyze NopBasicBlock.succs (fun w b => cdna3NopRunPair w b.ops) cfg

-- ===========================================================================
-- 4. The program-level property and checker
-- ===========================================================================

/-- **Program-level CDNA3 wait-state property.** Every program the emitter encodes with the CDNA3
tables (every target except gfx1100) is free of the CDNA3 `s_nop` hazards along every CFG path,
both in the existing model (`CfgNopSafe`) and with LLVM wait-state counting (`CfgNopSafeL`). -/
def Cdna3NopSafe (p : Cdna3Program) : Prop :=
  p.arch ≠ "gfx1100" → CfgNopSafe p.toNopCfg ∧ CfgNopSafeL p.toNopCfg

/-- Check `cfg` against candidate invariants `inv` (any list: soundness does not depend on it). -/
def cdna3NopCheckCfgWith (cfg : NopCfg) (inv : List NopPair) : Bool :=
  checkCfgNopSafe cfg (inv.map Prod.fst) && checkCfgNopSafeL cfg (inv.map Prod.snd)

/-- Program check against candidate invariants `inv`. -/
def cdna3NopCheckProgramWith (p : Cdna3Program) (inv : List NopPair) : Bool :=
  p.arch == "gfx1100" ||
    (p.blocks.all (fun b => b.instrs.all Cdna3Instr.cdna3NopModelled) &&
      cdna3NopCheckCfgWith p.toNopCfg inv)

/-- Decidable program-level checker with inferred invariants. -/
def cdna3NopCheckProgram (p : Cdna3Program) : Bool :=
  cdna3NopCheckProgramWith p (cdna3NopInv p.toNopCfg)

theorem cdna3NopCheckCfgWith_sound {cfg : NopCfg} {inv : List NopPair}
    (h : cdna3NopCheckCfgWith cfg inv = true) : CfgNopSafe cfg ∧ CfgNopSafeL cfg := by
  simp only [cdna3NopCheckCfgWith, Bool.and_eq_true] at h
  exact ⟨checkCfgNopSafe_sound h.1, checkCfgNopSafeL_sound h.2⟩

/-- **Soundness of the program checker** (any candidate invariants). -/
theorem cdna3NopCheckProgramWith_sound {p : Cdna3Program} {inv : List NopPair}
    (h : cdna3NopCheckProgramWith p inv = true) : Cdna3NopSafe p := by
  intro harch
  simp only [cdna3NopCheckProgramWith, Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true] at h
  rcases h with h | h
  · exact absurd h harch
  · exact cdna3NopCheckCfgWith_sound h.2

theorem cdna3NopCheckProgram_sound {p : Cdna3Program}
    (h : cdna3NopCheckProgram p = true) : Cdna3NopSafe p :=
  cdna3NopCheckProgramWith_sound h

-- ===========================================================================
-- 5. The `s_nop` insertion pass
-- ===========================================================================

/-- Number of `s_nop 0` needed in front of `op` from state `w` (at most `fuel`), and the state
after them. -/
def cdna3PadCount : Nat → NopPair → Cdna3NopKind → Nat × NopPair
  | 0, w, _ => (0, w)
  | n + 1, w, op =>
      if stepNopSafe w.1 op && stepNopSafe w.2 op then (0, w)
      else
        let r := cdna3PadCount n (stepNopNext w.1 (.sNop 1), stepNopNextL w.2 (.sNop 1)) op
        (r.1 + 1, r.2)

/-- Insert `s_nop 0` in front of every instruction that is unsafe from state `w`. -/
def cdna3FixInstrs : NopPair → List Cdna3Instr → List Cdna3Instr
  | _, [] => []
  | w, ins :: rest =>
      let op := ins.cdna3NopOp
      let r := cdna3PadCount 24 w op
      List.replicate r.1 .sNop ++ ins :: cdna3FixInstrs (stepNopNext r.2.1 op, stepNopNextL r.2.2 op) rest

def cdna3FixBlocks : List Cdna3Block → List NopPair → List Cdna3Block
  | [], _ => []
  | b :: bs, s :: ss => { b with instrs := cdna3FixInstrs s b.instrs } :: cdna3FixBlocks bs ss
  | b :: bs, [] => b :: cdna3FixBlocks bs []

/-- **The gfx942 emission-stage `s_nop` pass**: the identity on programs that already pass
`cdna3NopCheckProgram` (in particular on every gfx1100 program); otherwise every block is padded
from the invariants inferred for the *unpadded* program. Padding only ages the windows further, so
these invariants remain upper bounds for the padded program's block in-states, and the certificate
(`cdna3EmitCheck`) re-checks the padded program against them. -/
def cdna3FixNops (p : Cdna3Program) : Cdna3Program :=
  if cdna3NopCheckProgram p then p
  else { p with blocks := cdna3FixBlocks p.blocks (cdna3NopInv p.toNopCfg) }

theorem stripHzNops_replicate_sNop (n : Nat) (l : List Cdna3Instr) :
    stripHzNops (List.replicate n .sNop ++ l) = stripHzNops l := by
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [List.replicate_succ, List.cons_append, stripHzNops_cons_of rfl, ih]

theorem stripHzNops_cdna3FixInstrs :
    ∀ (s : NopPair) (l : List Cdna3Instr), stripHzNops (cdna3FixInstrs s l) = stripHzNops l
  | _, [] => rfl
  | s, ins :: rest => by
      simp only [cdna3FixInstrs]
      rw [stripHzNops_replicate_sNop]
      cases h : ins.isHzNop
      · rw [stripHzNops_cons_of_not h, stripHzNops_cons_of_not h, stripHzNops_cdna3FixInstrs]
      · rw [stripHzNops_cons_of h, stripHzNops_cons_of h, stripHzNops_cdna3FixInstrs]

theorem hzNopBlocks_cdna3FixBlocks :
    ∀ (bs : List Cdna3Block) (ss : List NopPair), HzNopBlocks bs (cdna3FixBlocks bs ss)
  | [], _ => ⟨rfl, fun _ _ h => by simp at h⟩
  | b :: bs, s :: ss => by
      obtain ⟨hl, hb⟩ := hzNopBlocks_cdna3FixBlocks bs ss
      refine ⟨by simp [cdna3FixBlocks, hl], ?_⟩
      intro i b₀ hi
      cases i with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
          exact ⟨_, rfl, rfl, rfl, rfl, stripHzNops_cdna3FixInstrs s b.instrs⟩
      | succ i =>
          simp only [List.getElem?_cons_succ] at hi
          obtain ⟨b', h1, h2⟩ := hb i b₀ hi
          exact ⟨b', by simpa [cdna3FixBlocks] using h1, h2⟩
  | b :: bs, [] => by
      obtain ⟨hl, hb⟩ := hzNopBlocks_cdna3FixBlocks bs []
      refine ⟨by simp [cdna3FixBlocks, hl], ?_⟩
      intro i b₀ hi
      cases i with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
          exact ⟨_, rfl, rfl, rfl, rfl, rfl⟩
      | succ i =>
          simp only [List.getElem?_cons_succ] at hi
          obtain ⟨b', h1, h2⟩ := hb i b₀ hi
          exact ⟨b', by simpa [cdna3FixBlocks] using h1, h2⟩

/-- The pass only inserts identity instructions: same metadata, `HzNopBlocks`-related blocks. -/
theorem cdna3FixNops_spec (p : Cdna3Program) :
    ∃ bs', cdna3FixNops p = { p with blocks := bs' } ∧ HzNopBlocks p.blocks bs' := by
  unfold cdna3FixNops
  split
  · exact ⟨p.blocks, rfl, HzNopBlocks.refl _⟩
  · exact ⟨_, rfl, hzNopBlocks_cdna3FixBlocks _ _⟩

theorem cdna3FixNops_eq_self {p : Cdna3Program} (h : cdna3NopCheckProgram p = true) :
    cdna3FixNops p = p := by
  simp [cdna3FixNops, h]

theorem cdna3FixNops_eq_self_of_gfx1100 {p : Cdna3Program} (h : p.arch = "gfx1100") :
    cdna3FixNops p = p :=
  cdna3FixNops_eq_self (by simp [cdna3NopCheckProgram, cdna3NopCheckProgramWith, h])

theorem cdna3FixNops_fields (p : Cdna3Program) :
    (cdna3FixNops p).arch = p.arch ∧ (cdna3FixNops p).wavefrontSize = p.wavefrontSize ∧
    (cdna3FixNops p).abi = p.abi ∧ (cdna3FixNops p).name = p.name ∧
    (cdna3FixNops p).vgprCount = p.vgprCount ∧ (cdna3FixNops p).agprCount = p.agprCount ∧
    (cdna3FixNops p).sgprCount = p.sgprCount ∧ (cdna3FixNops p).ldsBytes = p.ldsBytes ∧
    (cdna3FixNops p).scratchBytes = p.scratchBytes ∧
    (cdna3FixNops p).maxFlatWorkgroupSize = p.maxFlatWorkgroupSize ∧
    (cdna3FixNops p).userSgprPad = p.userSgprPad := by
  obtain ⟨bs', h, _⟩ := cdna3FixNops_spec p
  rw [h]; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem cdna3FixNops_bvFallthroughCfgExec_iff [OpLean.Lang.HwFp] {W : Nat} (p : Cdna3Program)
    (st₀ stF : BvWaveState W) :
    BvFallthroughCfgExec (cdna3FixNops p) st₀ stF ↔ BvFallthroughCfgExec p st₀ stF := by
  obtain ⟨bs', h, hz⟩ := cdna3FixNops_spec p
  rw [h]; exact hzNop_bvFallthroughCfgExec_iff hz st₀ stF

theorem cdna3FixNops_bvWgFallthroughExec_iff [OpLean.Lang.HwFp] {NW W : Nat} (p : Cdna3Program)
    (st₀ stF : BvWorkgroupState NW W) :
    BvWgFallthroughExec (cdna3FixNops p) st₀ stF ↔ BvWgFallthroughExec p st₀ stF := by
  obtain ⟨bs', h, hz⟩ := cdna3FixNops_spec p
  rw [h]; exact hzNop_bvWgFallthroughExec_iff hz st₀ stF

theorem cdna3FixNops_cfgSafe {p : Cdna3Program} (hs : CfgSafe p.toSbCfg) :
    CfgSafe (cdna3FixNops p).toSbCfg := by
  obtain ⟨bs', h, hz⟩ := cdna3FixNops_spec p
  rw [h]; exact hzNop_cfgSafe hz hs

theorem cdna3FixNops_cfgRegSafe {p : Cdna3Program} (hs : CfgRegSafe p.toSbCfg) :
    CfgRegSafe (cdna3FixNops p).toSbCfg := by
  obtain ⟨bs', h, hz⟩ := cdna3FixNops_spec p
  rw [h]; exact hzNop_cfgRegSafe hz hs

-- ===========================================================================
-- 6. The emission check evaluated for every `VerifiedKernel`
-- ===========================================================================

/-- On the program `q = cdna3FixNops p` that is encoded: `q` passes the CDNA3 wait-state checker
(against the invariants inferred for `p`, which `cdna3FixNops` padded from) and the whole-program
encoding check. -/
def cdna3EmitCheck (p : Cdna3Program) : Bool :=
  let q := cdna3FixNops p
  cdna3NopCheckProgramWith q (cdna3NopInv p.toNopCfg) && OpLean.High.checkProgramEncodeBool q

/-- Kernel-level emission check (`VerifiedKernel.cdna3Proof`): vacuous for a gfx1100 kernel (its
encoded program is `gfx11EmitStage …` itself, covered by `gfx11EmitCheck`), `cdna3EmitCheck` of the
emitted program otherwise. Stated on `k.arch` so a gfx1100 kernel costs one string comparison. -/
def cdna3KernelEmitCheck (k : GKernel) : Bool :=
  k.arch == "gfx1100" || cdna3EmitCheck (gfx11EmitStage (elideFallthrough (compileKernel k)))

theorem cdna3EmitCheck_nopSafe {p : Cdna3Program} (h : cdna3EmitCheck p = true) :
    Cdna3NopSafe (cdna3FixNops p) := by
  simp only [cdna3EmitCheck, Bool.and_eq_true] at h
  exact cdna3NopCheckProgramWith_sound h.1

theorem cdna3EmitCheck_encode {p : Cdna3Program} (h : cdna3EmitCheck p = true) :
    OpLean.High.checkProgramEncodeBool (cdna3FixNops p) = true := by
  simp only [cdna3EmitCheck, Bool.and_eq_true] at h
  exact h.2

-- ===========================================================================
-- 7. Unit tests: the LLVM 18 `gfx942` numbers, in the IR view
-- ===========================================================================

/-- `v_mfma_f32_16x16x16_bf16 a[0:3], v[4:5], v[6:7], a[0:3]` (the `tiled_mfma_gemm` tail). -/
def cdna3Test_mfma : Cdna3Instr :=
  .vMfma "v_mfma_f32_16x16x16_bf16" (.a 0 4) (.v 4 2) (.v 6 2) (.a 0 4)

/-- `global_store_dword v24, a0, s[8:9]`. -/
def cdna3Test_storeA0 : Cdna3Instr := .globalStore .b32 (.a 0 1) 24 8 0

/-- `v_mov_b32 v10, v4` (reads the MFMA's `srcA`; not a hazard). -/
def cdna3Test_movSrcA : Cdna3Instr := .vAlu .mov (.v 10 1) [.v 4 1]

def cdna3Test_ops (l : List Cdna3Instr) : List Cdna3NopKind := l.map Cdna3Instr.cdna3NopOp

/-- MFMA → VMEM read of the result: 7 wait states (`s_nop 6` in LLVM 18), in both countings. -/
theorem cdna3_mfma16x16x16bf16_vmem_read_7 :
    nopBlockSafe emptyNopWheel (cdna3Test_ops ([cdna3Test_mfma] ++ List.replicate 6 .sNop ++
      [cdna3Test_storeA0])) = false ∧
    nopBlockSafe emptyNopWheel (cdna3Test_ops ([cdna3Test_mfma] ++ List.replicate 7 .sNop ++
      [cdna3Test_storeA0])) = true ∧
    nopBlockSafeL emptyNopWheel (cdna3Test_ops ([cdna3Test_mfma] ++ List.replicate 6 .sNop ++
      [cdna3Test_storeA0])) = false ∧
    nopBlockSafeL emptyNopWheel (cdna3Test_ops ([cdna3Test_mfma] ++ List.replicate 7 .sNop ++
      [cdna3Test_storeA0])) = true ∧
    nopBlockSafeL emptyNopWheel (cdna3Test_ops [cdna3Test_mfma, cdna3Test_movSrcA]) = true := by
  decide

/-- An intervening independent MFMA counts as one wait state with LLVM counting (the existing
model counts its 4 passes): `mfma; mfma'; s_nop×5; store a0` is accepted by the model but
rejected under LLVM counting, which needs `s_nop×6`. -/
theorem cdna3_intervening_mfma_counts_one_llvm :
    let mf' : Cdna3Instr := .vMfma "v_mfma_f32_16x16x16_bf16" (.a 4 4) (.v 8 2) (.v 10 2) (.a 4 4)
    nopBlockSafe emptyNopWheel (cdna3Test_ops ([cdna3Test_mfma, mf'] ++ List.replicate 3 .sNop ++
      [cdna3Test_storeA0])) = true ∧
    nopBlockSafeL emptyNopWheel (cdna3Test_ops ([cdna3Test_mfma, mf'] ++ List.replicate 5 .sNop ++
      [cdna3Test_storeA0])) = false ∧
    nopBlockSafeL emptyNopWheel (cdna3Test_ops ([cdna3Test_mfma, mf'] ++ List.replicate 6 .sNop ++
      [cdna3Test_storeA0])) = true := by
  decide

/-- `v_exp_f32 v21, v21; v_fma_f32 v20, v21, v14, v20` (the `flash_attention` loop): the gfx940
TRANS forwarding hazard needs one wait state. -/
theorem cdna3_trans_forwarding_1 :
    let e : Cdna3Instr := .vAlu .exp (.v 21 1) [.v 21 1]
    let f : Cdna3Instr := .vAlu .fma (.v 20 1) [.v 21 1, .v 14 1, .v 20 1]
    nopBlockSafeL emptyNopWheel (cdna3Test_ops [e, f]) = false ∧
    nopBlockSafeL emptyNopWheel (cdna3Test_ops [e, .sNop, f]) = true := by
  decide

/-- A DS read overwriting the VGPR `srcC` of a preceding 4-pass XDL MFMA (WAR): 3 wait states
(LLVM `GFX940_XDL4PassReadVgprVALUWarWaitStates`); the model's `ds` kind does not check it. -/
theorem cdna3_ds_srcC_war_3 :
    let mf : Cdna3Instr := .vMfma "v_mfma_f32_16x16x16_bf16" (.a 0 4) (.v 4 2) (.v 6 2) (.v 12 4)
    let rd : Cdna3Instr := .dsRead .b32 (.v 12 1) 30 0
    nopBlockSafeL emptyNopWheel (cdna3Test_ops ([mf] ++ List.replicate 2 .sNop ++ [rd])) = false ∧
    nopBlockSafeL emptyNopWheel (cdna3Test_ops ([mf] ++ List.replicate 3 .sNop ++ [rd])) = true := by
  decide

end OpLean.Lang
