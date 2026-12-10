/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.VerticalSoundness

/-!
# Lane IR: single-wave straight-line kernels (`OpLean.Llm.LaneIR`)

A minimal instruction language for one-wave (wave32) RDNA3 kernels whose lanes compute
independently except for explicit cross-lane `ds_swizzle` exchanges:

* `LInstr.op`     — any `GValuOp` (integer and IEEE-754 binary32 VALU ops) over lane registers,
                    inline constants `0..64`, kernel `u32` parameters (SGPRs), the lane id and
                    the two workgroup ids;
* `LInstr.gload`  — `global_load_b32` at `ptr t + zext(reg a)` (arbitrary per-lane 32-bit byte offset);
* `LInstr.gstore` — `global_store_b32`;
* `LInstr.swz`    — `ds_swizzle_b32` bit-mode lane permutation.

Addresses are ordinary lane values, so 2-D affine (`wgX·xs + wgY·ys + lane·m + off`), broadcast and
strided layouts are all expressible (the "F1/F2/F3" extensions of the LLM design) without touching
`StrongIR`.

The pure lane interpreter `laneRun` is the specification; `LaneKernel.refines` proves **once, for
every lane kernel**, that the compiled `.co` program (`compileKernel`, after `insertAutoSync`)
executed from the AMDHSA initial state ends with exactly the HBM image computed by `laneRun`.
-/

@[expose] public section

namespace OpLean.Llm

open OpLean OpLean.Lang OpLean.AMDGPU OpLean.High

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Syntax and lane semantics
-- ===========================================================================

/-- Operand of a lane instruction. -/
inductive LSrc where
  | reg (r : Nat)
  | imm (k : Nat)
  | u32 (j : Nat)
  | lane
  | wgX
  | wgY
  deriving Repr, DecidableEq, Inhabited

/-- Single-wave lane instruction. -/
inductive LInstr where
  | op (dst : Nat) (o : GValuOp) (srcs : List LSrc)
  | gload (dst tensor addr : Nat)
  | gstore (src tensor addr : Nat)
  | swz (dst src offset : Nat)
  deriving Repr, DecidableEq, Inhabited

abbrev LProg := List LInstr

/-- Launch environment of one workgroup: tensor base pointers, `u32` parameters, workgroup ids. -/
structure LEnv where
  ptrs : Nat → BitVec 64
  u32s : Nat → BitVec 32
  wgX : BitVec 32
  wgY : BitVec 32

/-- Lane-level machine state: HBM and the 32 lane register files. -/
structure LState where
  hbm : BitVec 64 → BitVec 32
  regs : Fin 32 → Nat → BitVec 32

/-- Source lane of `ds_swizzle_b32` bit mode for wave32. -/
def swzLane (off : Nat) (l : Fin 32) : Fin 32 :=
  ⟨dsSwizzleBitMode off l.val % 32, Nat.mod_lt _ (by decide)⟩

def LSrc.eval (env : LEnv) (regs : Fin 32 → Nat → BitVec 32) (l : Fin 32) : LSrc → BitVec 32
  | .reg r => regs l r
  | .imm k => BitVec.ofNat 32 k
  | .u32 j => env.u32s j
  | .lane => BitVec.ofNat 32 l.val
  | .wgX => env.wgX
  | .wgY => env.wgY

def LInstr.step (env : LEnv) (st : LState) : LInstr → LState
  | .op d o srcs =>
      { st with regs := bvSetLaneReg st.regs d (fun l =>
          bvEvalValuOp o ((srcs[0]?.getD (LSrc.imm 0)).eval env st.regs l)
            ((srcs[1]?.getD (LSrc.imm 0)).eval env st.regs l)
            ((srcs[2]?.getD (LSrc.imm 0)).eval env st.regs l)) }
  | .gload d t a =>
      { st with regs := bvSetLaneReg st.regs d (fun l =>
          st.hbm (env.ptrs t + (st.regs l a).zeroExtend 64)) }
  | .gstore s t a =>
      let addr : Fin 32 → BitVec 64 := fun l => env.ptrs t + (st.regs l a).zeroExtend 64
      { st with hbm := bvWriteLanes st.hbm addr (fun l => st.regs l s) }
  | .swz d s off =>
      { st with regs := bvSetLaneReg st.regs d (fun l => st.regs (swzLane off l) s) }

/-- Pure lane interpreter (the specification of every lane kernel). -/
def laneRun (env : LEnv) : LProg → LState → LState
  | [], st => st
  | i :: p, st => laneRun env p (i.step env st)

@[simp] theorem laneRun_nil (env : LEnv) (st : LState) : laneRun env [] st = st := rfl

@[simp] theorem laneRun_cons (env : LEnv) (i : LInstr) (p : LProg) (st : LState) :
    laneRun env (i :: p) st = laneRun env p (i.step env st) := rfl

theorem laneRun_append (env : LEnv) (p q : LProg) (st : LState) :
    laneRun env (p ++ q) st = laneRun env q (laneRun env p st) := by
  induction p generalizing st with
  | nil => rfl
  | cons i p ih => exact ih _

-- ===========================================================================
-- 2. Lowering to `GStmt`
-- ===========================================================================

/-- Lane register `r` lives in `v[lBase + r]`; `v0` = lane id, `v1` = `wgX`, `v2` = `wgY`. -/
abbrev lBase : Nat := 4

def LSrc.lower : LSrc → GValuSrc
  | .reg r => .reg (GRegSpan.v (lBase + r) 1)
  | .imm k => .imm k
  | .u32 j => .reg (GRegSpan.s (20 + j) 1)
  | .lane => .reg (GRegSpan.v 0 1)
  | .wgX => .reg (GRegSpan.v 1 1)
  | .wgY => .reg (GRegSpan.v 2 1)

def LInstr.lower : LInstr → GStmt
  | .op d o srcs => .valuOp (GRegSpan.v (lBase + d) 1) o (srcs.map LSrc.lower) 1
  | .gload d t a => .globalLoad (GRegSpan.v (lBase + d) 1) (lBase + a) (physPtrSaddr t) 0 .b32 1 32
  | .gstore s t a => .globalStore (GRegSpan.v (lBase + s) 1) (lBase + a) (physPtrSaddr t) 0 .b32 1 32
  | .swz d s off => .dsSwizzle (GRegSpan.v (lBase + d) 1) (lBase + s) off

def lowerProg : LProg → GStmt
  | [] => .skip
  | i :: p => .seq i.lower (lowerProg p)

def LSrc.wf (nU : Nat) : LSrc → Bool
  | .u32 j => decide (j < nU)
  | _ => true

/-- Decidable well-formedness of a lane instruction (tensor and parameter indices in range). -/
def LInstr.wf (nT nU : Nat) : LInstr → Bool
  | .op _ _ srcs => srcs.all (LSrc.wf nU)
  | .gload _ t _ => decide (t < nT)
  | .gstore _ t _ => decide (t < nT)
  | .swz _ _ _ => true

-- ===========================================================================
-- 3. Lane-state / machine-state correspondence and the per-instruction step
-- ===========================================================================

/-- Correspondence between the lane state and the `BitVec` wave state. -/
structure LMatch (nT nU : Nat) (env : LEnv) (st : LState) (bv : BvWaveState 32) : Prop where
  hbm_eq : bv.hbm = st.hbm
  regs_eq : ∀ (l : Fin 32) (r : Nat), bv.vgprs l (lBase + r) = st.regs l r
  lane_eq : ∀ l : Fin 32, bv.vgprs l 0 = BitVec.ofNat 32 l.val
  wgX_eq : ∀ l : Fin 32, bv.vgprs l 1 = env.wgX
  wgY_eq : ∀ l : Fin 32, bv.vgprs l 2 = env.wgY
  ptrs_eq : ∀ t, t < nT →
    bvAddr64 (bv.sgprs (physPtrSaddr t)) (bv.sgprs (physPtrSaddr t + 1)) = env.ptrs t
  u32s_eq : ∀ j, j < nU → bv.sgprs (20 + j) = env.u32s j

omit [OpLean.Lang.HwFp] in
theorem LSrc.lower_eval {nT nU : Nat} {env : LEnv} {st : LState} {bv : BvWaveState 32}
    (h : LMatch nT nU env st bv) (s : LSrc) (hs : s.wf nU = true) (l : Fin 32) :
    bvEvalValuSrc bv l s.lower = s.eval env st.regs l := by
  cases s with
  | reg r =>
      simp only [LSrc.lower, LSrc.eval, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v, Nat.add_zero]
      exact h.regs_eq l r
  | imm k => rfl
  | u32 j =>
      simp only [LSrc.wf, decide_eq_true_eq] at hs
      simp only [LSrc.lower, LSrc.eval, bvEvalValuSrc, bvReadSpanDword, GRegSpan.s, Nat.add_zero]
      exact h.u32s_eq j hs
  | lane =>
      simp only [LSrc.lower, LSrc.eval, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v, Nat.add_zero]
      exact h.lane_eq l
  | wgX =>
      simp only [LSrc.lower, LSrc.eval, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v, Nat.add_zero]
      exact h.wgX_eq l
  | wgY =>
      simp only [LSrc.lower, LSrc.eval, bvEvalValuSrc, bvReadSpanDword, GRegSpan.v, Nat.add_zero]
      exact h.wgY_eq l

omit [OpLean.Lang.HwFp] in
theorem map_lower_getD (srcs : List LSrc) (i : Nat) :
    (srcs.map LSrc.lower)[i]?.getD (.imm 0) = (srcs[i]?.getD (.imm 0)).lower := by
  rw [List.getElem?_map]
  cases srcs[i]? <;> rfl

omit [OpLean.Lang.HwFp] in
theorem getD_wf {nU : Nat} (srcs : List LSrc) (h : srcs.all (LSrc.wf nU) = true) (i : Nat) :
    (srcs[i]?.getD (.imm 0)).wf nU = true := by
  cases hi : srcs[i]? with
  | none => rfl
  | some s =>
      simp only [Option.getD_some]
      exact List.all_eq_true.mp h s (List.mem_of_getElem? hi)

/-- Every lane instruction refines its lane semantics (one `GStmt` atomic step). -/
theorem LInstr.lower_wp {nT nU : Nat} (env : LEnv) (i : LInstr) (hi : i.wf nT nU = true)
    (st : LState) (bv : BvWaveState 32) (h : LMatch nT nU env st bv) :
    BvGStmtWP i.lower bv (LMatch nT nU env (i.step env st)) := by
  cases i with
  | op d o srcs =>
      refine BvGStmtWP.atomic bv rfl rfl ?_
      simp only [LInstr.wf] at hi
      simp only [execBvInstr, bvWriteSpanDwords_vgpr1, LInstr.step]
      refine ⟨h.hbm_eq, ?_, ?_, ?_, ?_, h.ptrs_eq, h.u32s_eq⟩
      · intro l r
        dsimp only
        by_cases hr : r = d
        · subst hr
          simp only [bvSetLaneReg_same, map_lower_getD,
            LSrc.lower_eval h _ (getD_wf srcs hi _) l]
        · rw [bvSetLaneReg_of_ne _ _ (show lBase + r ≠ lBase + d by omega), bvSetLaneReg_of_ne _ _ hr, h.regs_eq]
      · intro l; dsimp only; rw [bvSetLaneReg_of_ne _ _ (show (0 : Nat) ≠ lBase + _ by simp only [lBase]; omega)]; exact h.lane_eq l
      · intro l; dsimp only; rw [bvSetLaneReg_of_ne _ _ (show (1 : Nat) ≠ lBase + _ by simp only [lBase]; omega)]; exact h.wgX_eq l
      · intro l; dsimp only; rw [bvSetLaneReg_of_ne _ _ (show (2 : Nat) ≠ lBase + _ by simp only [lBase]; omega)]; exact h.wgY_eq l
  | gload d t a =>
      refine BvGStmtWP.atomic bv rfl rfl ?_
      simp only [LInstr.wf, decide_eq_true_eq] at hi
      simp only [execBvInstr, GWidth.dwords, bvWriteSpanDwords_vgpr1, LInstr.step]
      refine ⟨h.hbm_eq, ?_, ?_, ?_, ?_, h.ptrs_eq, h.u32s_eq⟩
      · intro l r
        dsimp only
        by_cases hr : r = d
        · subst hr
          simp only [bvSetLaneReg_same, h.ptrs_eq t hi, h.regs_eq, h.hbm_eq, Nat.mul_zero,
            BitVec.add_zero]
        · rw [bvSetLaneReg_of_ne _ _ (show lBase + r ≠ lBase + d by omega), bvSetLaneReg_of_ne _ _ hr, h.regs_eq]
      · intro l; dsimp only; rw [bvSetLaneReg_of_ne _ _ (show (0 : Nat) ≠ lBase + _ by simp only [lBase]; omega)]; exact h.lane_eq l
      · intro l; dsimp only; rw [bvSetLaneReg_of_ne _ _ (show (1 : Nat) ≠ lBase + _ by simp only [lBase]; omega)]; exact h.wgX_eq l
      · intro l; dsimp only; rw [bvSetLaneReg_of_ne _ _ (show (2 : Nat) ≠ lBase + _ by simp only [lBase]; omega)]; exact h.wgY_eq l
  | gstore s t a =>
      refine BvGStmtWP.atomic bv rfl rfl ?_
      simp only [LInstr.wf, decide_eq_true_eq] at hi
      simp only [execBvInstr, bvWriteLanesWidth_b32, LInstr.step]
      refine ⟨?_, h.regs_eq, h.lane_eq, h.wgX_eq, h.wgY_eq, h.ptrs_eq, h.u32s_eq⟩
      have hA : (fun l : Fin 32 =>
          bvAddr64 (bv.sgprs (physPtrSaddr t)) (bv.sgprs (physPtrSaddr t + 1)) + BitVec.ofNat 64 0 +
            (bv.vgprs l (lBase + a)).zeroExtend 64) =
          (fun l : Fin 32 => env.ptrs t + (st.regs l a).zeroExtend 64) := by
        funext l
        simp only [h.ptrs_eq t hi, h.regs_eq, BitVec.add_zero]
      have hV : (fun l : Fin 32 => bvReadSpanDword bv (GRegSpan.v (lBase + s) 1) l 0) =
          (fun l : Fin 32 => st.regs l s) := by
        funext l
        simp only [bvReadSpanDword, GRegSpan.v, Nat.add_zero]
        exact h.regs_eq l s
      simp only [hA, hV, h.hbm_eq]
  | swz d s off =>
      refine BvGStmtWP.atomic bv rfl rfl ?_
      simp only [execBvInstr, bvWriteSpanDwords_vgpr1, LInstr.step, Nat.ofNat_pos, ↓reduceDIte]
      refine ⟨h.hbm_eq, ?_, ?_, ?_, ?_, h.ptrs_eq, h.u32s_eq⟩
      · intro l r
        dsimp only
        by_cases hr : r = d
        · subst hr
          simp only [bvSetLaneReg_same]
          exact h.regs_eq _ s
        · rw [bvSetLaneReg_of_ne _ _ (show lBase + r ≠ lBase + d by omega), bvSetLaneReg_of_ne _ _ hr, h.regs_eq]
      · intro l; dsimp only; rw [bvSetLaneReg_of_ne _ _ (show (0 : Nat) ≠ lBase + _ by simp only [lBase]; omega)]; exact h.lane_eq l
      · intro l; dsimp only; rw [bvSetLaneReg_of_ne _ _ (show (1 : Nat) ≠ lBase + _ by simp only [lBase]; omega)]; exact h.wgX_eq l
      · intro l; dsimp only; rw [bvSetLaneReg_of_ne _ _ (show (2 : Nat) ≠ lBase + _ by simp only [lBase]; omega)]; exact h.wgY_eq l

theorem lowerProg_wp {nT nU : Nat} (env : LEnv) :
    ∀ (p : LProg), p.all (LInstr.wf nT nU) = true →
    ∀ (st : LState) (bv : BvWaveState 32), LMatch nT nU env st bv →
      BvGStmtWP (lowerProg p) bv (LMatch nT nU env (laneRun env p st))
  | [], _, st, bv, h => .skip bv h
  | i :: p, hp, st, bv, h => by
      simp only [List.all_cons, Bool.and_eq_true] at hp
      exact .seq _ _ (LInstr.lower_wp env i hp.1 st bv h)
        (fun bv' h' => lowerProg_wp env p hp.2 _ bv' h')

-- ===========================================================================
-- 4. Lane kernels: prologue, `GKernel`, and the generic refinement theorem
-- ===========================================================================

def lanePtrLoads (n : Nat) : List GStmt :=
  (List.range n).map (fun i => GStmt.sLoad (physPtrSaddr i) 2 0 (8 * i))

def laneU32Loads (n m : Nat) : List GStmt :=
  (List.range m).map (fun j => GStmt.sLoad (20 + j % 16) 1 0 (8 * n + 4 * j))

/-- Prologue: copy `wgX`/`wgY` into `v1`/`v2`, then load tensor pointers and `u32` parameters. -/
def lanePrologue (n m : Nat) : GStmt :=
  .seq (.valuOp (GRegSpan.v 1 1) .mov [.reg (GRegSpan.s 2 1)] 0)
    (.seq (.valuOp (GRegSpan.v 2 1) .mov [.reg (GRegSpan.s 3 1)] 0)
      ((lanePtrLoads n ++ laneU32Loads n m).foldl GStmt.seq GStmt.skip))

/-- A single-wave (`blockDim = 32`) RDNA3 kernel over a 2-D grid `X × Y`. -/
structure LaneKernel where
  name : String
  tensors : List TensorLayout
  u32Params : List String
  body : LProg

/-- `HKernel` shell carrying the kernarg layout (`buildAbiConfig`) of a lane kernel. -/
def LaneKernel.shell (k : LaneKernel) : HKernel where
  name := k.name
  arch := "gfx1100"
  dimParams := ["X", "Y"]
  tensors := k.tensors
  u32Params := k.u32Params
  minWaves := 1
  blockDim := (32, 1, 1)
  body := .parGrid "lane_grid" [.param "X", .param "Y"] 1 .skip

def LaneKernel.rawBody (k : LaneKernel) : GStmt :=
  .seq (lanePrologue k.tensors.length k.u32Params.length)
    (.ctaGrid "lane_grid" (.mul (.param "X") (.param "Y")) 1 (lowerProg k.body))

def LaneKernel.toGKernel (k : LaneKernel) : GKernel :=
  let synced := insertAutoSync "gfx1100" k.rawBody
  { name := k.name
    arch := "gfx1100"
    params := ["X", "Y"]
    ldsBytes := 0
    vgprCount := max 8 (((synced.maxVgprUsed + 7) / 8) * 8)
    agprCount := 0
    sgprCount := min rdna3MaxSgprs (max 16 (synced.maxSgprUsed + 2))
    scratchBytes := 0
    wavefrontSize := 32
    maxFlatWorkgroupSize := 256
    body := synced
    abi := buildAbiConfig k.shell }

/-- Decidable well-formedness gate of a lane kernel. -/
def LaneKernel.wf (k : LaneKernel) : Bool :=
  decide (k.tensors.length ≤ 8) && decide (k.u32Params.length ≤ 16) &&
    k.body.all (LInstr.wf k.tensors.length k.u32Params.length)

private theorem mov_step_eq (bv : BvWaveState 32) (dv ss : Nat) :
    execBvInstr (.vAluOp .mov (GRegSpan.v dv 1) [.reg (GRegSpan.s ss 1)]) bv =
      { bv with vgprs := bvSetLaneReg bv.vgprs dv (fun _ => bv.sgprs ss) } := by
  simp [execBvInstr, bvEvalValuOp, bvEvalValuSrc, bvReadSpanDword, GRegSpan.s]

theorem lanePrologue_wp (n m : Nat) (hn : n ≤ 8) (hm : m ≤ 16)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hkaP : ∀ idx < n, kernarg (8 * idx) = (bvSplitPtr64 (ptrs idx)).1 ∧
      kernarg (8 * idx + 4) = (bvSplitPtr64 (ptrs idx)).2)
    (hkaU : ∀ j < m, kernarg (8 * n + 4 * j) = u32s j)
    (hbm : BitVec 64 → BitVec 32) (wgX wgY : BitVec 32) (bv0 : BvWaveState 32)
    (h0 : bv0.sgprs 0 = 0#32) (h1 : bv0.sgprs 1 = 0#32) (h2 : bv0.sgprs 2 = wgX)
    (h3 : bv0.sgprs 3 = wgY) (hK : bv0.kernarg = kernarg) (hH : bv0.hbm = hbm)
    (hV0 : ∀ l : Fin 32, bv0.vgprs l 0 = BitVec.ofNat 32 l.val)
    (hVr : ∀ (l : Fin 32) (r : Nat), bv0.vgprs l (lBase + r) = 0#32) :
    BvGStmtWP (lanePrologue n m) bv0
      (LMatch n m ⟨ptrs, u32s, wgX, wgY⟩ ⟨hbm, fun _ _ => 0#32⟩) := by
  unfold lanePrologue
  let bv1 := execBvInstr (.vAluOp .mov (GRegSpan.v 1 1) [.reg (GRegSpan.s 2 1)]) bv0
  let bv2 := execBvInstr (.vAluOp .mov (GRegSpan.v 2 1) [.reg (GRegSpan.s 3 1)]) bv1
  refine .seq (fun s => s = bv1) _ (.atomic bv0 rfl rfl rfl) ?_
  intro s1 hs1; subst hs1
  refine .seq (fun s => s = bv2) _ (.atomic _ rfl rfl rfl) ?_
  intro s2 hs2; subst hs2
  have hb1 : bv1 = { bv0 with vgprs := bvSetLaneReg bv0.vgprs 1 (fun _ => bv0.sgprs 2) } :=
    mov_step_eq bv0 1 2
  have hb2 : bv2 = { bv1 with vgprs := bvSetLaneReg bv1.vgprs 2 (fun _ => bv1.sgprs 3) } :=
    mov_step_eq bv1 2 3
  have e_hbm : bv2.hbm = hbm := by rw [hb2, hb1]; exact hH
  have e_lds : bv2.lds = bv0.lds := by rw [hb2, hb1]
  have e_ka : bv2.kernarg = kernarg := by rw [hb2, hb1]; exact hK
  have e_sg : bv2.sgprs = bv0.sgprs := by rw [hb2, hb1]
  have e_v : ∀ l r, bv2.vgprs l r =
      bvSetLaneReg (bvSetLaneReg bv0.vgprs 1 (fun _ => wgX)) 2 (fun _ => wgY) l r := by
    intro l r; rw [hb2, hb1]; simp only [h2, h3]
  have hAll : ∀ x ∈ lanePtrLoads n ++ laneU32Loads n m,
      ∃ op ins, x.atomicSbOp? = some op ∧ compileAtomicInstr? x = some ins := by
    intro x hx
    rcases List.mem_append.mp hx with hp | hu
    · simp only [lanePtrLoads, List.mem_map, List.mem_range] at hp
      rcases hp with ⟨i, _, rfl⟩
      exact ⟨_, _, rfl, rfl⟩
    · simp only [laneU32Loads, List.mem_map, List.mem_range] at hu
      rcases hu with ⟨j, _, rfl⟩
      exact ⟨_, _, rfl, rfl⟩
  have hFold := abi_fold_atomic_wp (lanePtrLoads n ++ laneU32Loads n m) bv2 hAll .skip bv2
    (.skip bv2 rfl)
  refine BvGStmtWP.mono hFold ?_
  intro s hs; subst hs
  rw [List.foldl_append]
  have hS0 : bv2.sgprs 0 = 0#32 := by rw [e_sg]; exact h0
  have hS1 : bv2.sgprs 1 = 0#32 := by rw [e_sg]; exact h1
  have hS2 : bv2.sgprs 2 = BitVec.ofNat 32 wgX.toNat := by rw [e_sg, h2, BitVec.ofNat_toNat]; rfl
  have hP := prologue_ptr_loop ptrs kernarg n hn wgX.toNat hkaP bv2 e_ka hS0 hS1 hS2 n (le_refl n)
  simp only [] at hP
  obtain ⟨pH, _, pK, pV, p0, p1, _, _, pPtr⟩ := hP
  have hU := prologue_u32_loop (8 * n) u32s kernarg m hm hkaU _ pK p0 p1 m (le_refl m)
  simp only [] at hU
  obtain ⟨uH, _, _, uV, uLt, uU⟩ := hU
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [lanePtrLoads, laneU32Loads] at *
    rw [uH, pH, e_hbm]
  · intro l r
    simp only [lanePtrLoads, laneU32Loads] at *
    rw [uV, pV, e_v, bvSetLaneReg_of_ne _ _ (show lBase + r ≠ 2 by simp only [lBase]; omega),
      bvSetLaneReg_of_ne _ _ (show lBase + r ≠ 1 by simp only [lBase]; omega), hVr]
  · intro l
    simp only [lanePtrLoads, laneU32Loads] at *
    rw [uV, pV, e_v, bvSetLaneReg_of_ne _ _ (show (0 : Nat) ≠ 2 by omega),
      bvSetLaneReg_of_ne _ _ (show (0 : Nat) ≠ 1 by omega), hV0]
  · intro l
    simp only [lanePtrLoads, laneU32Loads] at *
    rw [uV, pV, e_v, bvSetLaneReg_of_ne _ _ (show (1 : Nat) ≠ 2 by omega), bvSetLaneReg_same]
  · intro l
    simp only [lanePtrLoads, laneU32Loads] at *
    rw [uV, pV, e_v, bvSetLaneReg_same]
  · intro t ht
    have ht8 : t < 8 := by omega
    obtain ⟨hlo, hhi⟩ := physPtrSaddr_lt20 ht8
    simp only [lanePtrLoads, laneU32Loads] at *
    rw [uLt _ (by omega), uLt _ hhi]
    exact pPtr t ht
  · intro j hj
    simp only [lanePtrLoads, laneU32Loads] at *
    exact uU j hj

/-- **Generic lane-kernel refinement.** For every well-formed lane kernel, every launch argument
buffer matching its kernarg layout, every initial HBM and every workgroup id, the compiled program
reaches a final state whose HBM is exactly the lane interpreter's result. -/
theorem LaneKernel.refines (k : LaneKernel) (hwf : k.wf = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches k.shell ptrs u32s kernarg)
    (hbm : BitVec 64 → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec (compileKernel k.toGKernel)
        (abiInitBvWaveState 32 k.toGKernel.abi hbm kernarg wgX wgY wgZ) stF ∧
      stF.hbm = (laneRun ⟨ptrs, u32s, wgX, wgY⟩ k.body ⟨hbm, fun _ _ => 0#32⟩).hbm := by
  simp only [LaneKernel.wf, Bool.and_eq_true, decide_eq_true_eq] at hwf
  obtain ⟨⟨hT, hU⟩, hB⟩ := hwf
  let initBv := abiInitBvWaveState 32 (buildAbiConfig k.shell) hbm kernarg wgX wgY wgZ
  have hPro := lanePrologue_wp k.tensors.length k.u32Params.length hT hU ptrs u32s kernarg
    (fun idx h => hka.1 idx h) (fun j h => hka.2 j h) hbm wgX wgY initBv
    (by simp [initBv, abiInitBvWaveState]) (by simp [initBv, abiInitBvWaveState])
    (by simp [initBv, abiInitBvWaveState, buildAbiConfig])
    (by simp [initBv, abiInitBvWaveState, buildAbiConfig, LaneKernel.shell])
    rfl rfl (fun l => by simp [initBv, abiInitBvWaveState])
    (fun l r => by simp [initBv, abiInitBvWaveState])
  have hRaw : BvGStmtWP k.rawBody initBv (fun bv =>
      bv.hbm = (laneRun ⟨ptrs, u32s, wgX, wgY⟩ k.body ⟨hbm, fun _ _ => 0#32⟩).hbm) :=
    .seq _ _ hPro (fun bv hm => .ctaGrid
      (BvGStmtWP.mono (lowerProg_wp _ k.body hB _ bv hm) (fun s hs => hs.hbm_eq)))
  have hSync := insertAutoSync_preserves_bvExec "gfx1100" hRaw
  exact bvGStmtWP_implies_bvCfgExec k.toGKernel initBv hSync

end OpLean.Llm
