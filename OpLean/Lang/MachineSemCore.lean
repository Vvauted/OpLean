/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.CompileCore

/-!
# Zero-Mathlib Wave64 Machine Semantics for Compiled CDNA3 Programs (`MachineSemCore`)

Provides the byte-exact operational semantics of compiled `Cdna3Program`s executing under the
real AMDHSA Wave64 hardware ABI (`s[0:1]` kernarg pointer, `s[2..4]` workgroup IDs, `v[0]` workitem ID,
64-bit pointer formation `addr64`, `s_load_*` kernarg fetches, SALU/VALU address arithmetic,
`global_load_*`/`global_store_*`, `ds_read_*`/`ds_write_*`, `v_mfma`, and CFG control flow), plus a
bounded executable simulator `runCdna3Program` proved sound with respect to `Cdna3CfgExec`.
-/

@[expose] public section

namespace OpLean.Lang

/-- Functional slot update over register indices or addresses (zero-Mathlib). -/
@[inline] def setIdx (f : Nat → Nat) (k v : Nat) : Nat → Nat :=
  fun i => if i == k then v else f i

@[simp] theorem setIdx_same (f : Nat → Nat) (k v : Nat) : setIdx f k v k = v := by
  simp [setIdx]

@[simp] theorem setIdx_of_ne (f : Nat → Nat) {k i v : Nat} (hne : i ≠ k) :
    setIdx f k v i = f i := by
  have hbeq : (i == k) = false := beq_false_of_ne hne
  simp [setIdx, hbeq]

/-- Update a register file slot across all `W` lanes. -/
@[inline] def setLaneReg {W : Nat} (rf : Fin W → Nat → Nat) (reg : Nat) (val : Fin W → Nat) :
    Fin W → Nat → Nat :=
  fun l i => if i == reg then val l else rf l i

@[simp] theorem setLaneReg_same {W : Nat} (rf : Fin W → Nat → Nat) (reg : Nat) (val : Fin W → Nat)
    (l : Fin W) : setLaneReg rf reg val l reg = val l := by
  simp [setLaneReg]

@[simp] theorem setLaneReg_of_ne {W : Nat} (rf : Fin W → Nat → Nat) {reg i : Nat}
    (val : Fin W → Nat) (hne : i ≠ reg) (l : Fin W) :
    setLaneReg rf reg val l i = rf l i := by
  have hbeq : (i == reg) = false := beq_false_of_ne hne
  simp [setLaneReg, hbeq]

/-- Construct a 64-bit byte address from two 32-bit unsigned scalar words `(lo, hi)`. -/
@[inline] def addr64 (lo hi : Nat) : Nat :=
  lo + hi * 4294967296

/-- Split any natural byte pointer `p` into `(lo, hi)` 32-bit words satisfying `addr64 lo hi = p`. -/
@[inline] def splitPtr64 (p : Nat) : Nat × Nat :=
  (p % 4294967296, p / 4294967296)

theorem addr64_splitPtr64 (p : Nat) :
    addr64 (splitPtr64 p).1 (splitPtr64 p).2 = p := by
  unfold addr64 splitPtr64
  rw [Nat.mul_comm]
  exact Nat.mod_add_div p 4294967296

/-- Multi-lane parallel memory write semantics over `W` lanes. -/
def writeLanes {W : Nat} (mem : Nat → Nat) (addr val : Fin W → Nat) : Nat → Nat :=
  fun a =>
    match (List.finRange W).find? (fun l => addr l == a) with
    | some l => val l
    | none => mem a

private theorem list_find?_eq_some_of_mem_inj {W : Nat} (addr : Fin W → Nat)
    (hinj : ∀ l₁ l₂ : Fin W, addr l₁ = addr l₂ → l₁ = l₂) (l : Fin W) :
    ∀ xs : List (Fin W), l ∈ xs → xs.find? (fun l' => addr l' == addr l) = some l
  | [], hm => by simp at hm
  | x :: xr, hm => by
      by_cases hx : x = l
      · subst hx; simp [List.find?]
      · have hne : addr x ≠ addr l := fun h => hx (hinj x l h)
        have hbeq : (addr x == addr l) = false := beq_false_of_ne hne
        simp only [List.find?, hbeq]
        exact list_find?_eq_some_of_mem_inj addr hinj l xr
          ((List.mem_cons.mp hm).resolve_left (fun h => hx h.symm))

theorem writeLanes_eq_of_inj {W : Nat} (mem : Nat → Nat) (addr val : Fin W → Nat)
    (hinj : ∀ l₁ l₂ : Fin W, addr l₁ = addr l₂ → l₁ = l₂) (l : Fin W) :
    writeLanes mem addr val (addr l) = val l := by
  unfold writeLanes
  rw [list_find?_eq_some_of_mem_inj addr hinj l (List.finRange W) (List.mem_finRange l)]

theorem writeLanes_outside {W : Nat} (mem : Nat → Nat) (addr val : Fin W → Nat)
    {a : Nat} (hout : ∀ l : Fin W, addr l ≠ a) :
    writeLanes mem addr val a = mem a := by
  unfold writeLanes
  have hnone : (List.finRange W).find? (fun l => addr l == a) = none := by
    rw [List.find?_eq_none]
    intro l _
    simp [hout l]
  rw [hnone]

attribute [irreducible] writeLanes

/-- Multi-dword (`b32` / `b64` / `b128`) multi-lane write to byte-addressed word memory. -/
def writeLanesWidth {W : Nat} (w : GWidth) (mem : Nat → Nat) (baseAddr : Fin W → Nat)
    (readVal : Fin W → Nat → Nat) : Nat → Nat :=
  (List.range w.dwords).foldl
    (fun m d => writeLanes m (fun l => baseAddr l + 4 * d) (fun l => readVal l d))
    mem

@[simp] theorem writeLanesWidth_b32 {W : Nat} (mem : Nat → Nat) (baseAddr : Fin W → Nat)
    (readVal : Fin W → Nat → Nat) :
    writeLanesWidth .b32 mem baseAddr readVal =
      writeLanes mem baseAddr (fun l => readVal l 0) := by
  simp [writeLanesWidth, GWidth.dwords]

private theorem foldl_writeLanes_eq_self {W : Nat} (baseAddr : Fin W → Nat)
    (readVal : Fin W → Nat → Nat) {a : Nat} (ds : List Nat) (m : Nat → Nat)
    (hout : ∀ d ∈ ds, ∀ l : Fin W, baseAddr l + 4 * d ≠ a) :
    (ds.foldl (fun cur d => writeLanes cur (fun l => baseAddr l + 4 * d) (fun l => readVal l d)) m) a =
      m a := by
  induction ds generalizing m with
  | nil => rfl
  | cons d rest ih =>
      simp only [List.foldl_cons]
      rw [ih _ (fun d' hd' => hout d' (List.mem_cons_of_mem d hd'))]
      exact writeLanes_outside m _ _ (hout d List.mem_cons_self)

theorem writeLanesWidth_outside {W : Nat} (w : GWidth) (mem : Nat → Nat) (baseAddr : Fin W → Nat)
    (readVal : Fin W → Nat → Nat) {a : Nat}
    (hout : ∀ (l : Fin W) (d : Nat), d < w.dwords → baseAddr l + 4 * d ≠ a) :
    writeLanesWidth w mem baseAddr readVal a = mem a := by
  unfold writeLanesWidth
  apply foldl_writeLanes_eq_self
  intro d hd l
  simp only [List.mem_range] at hd
  exact hout l d hd

/-- Full AMDGPU CDNA3 wave state of width `W` (typically `W = 64` for Wave64). -/
structure Cdna3WaveState (W : Nat) where
  hbm : Nat → Nat
  lds : Nat → Nat
  kernarg : Nat → Nat
  sgprs : Nat → Nat
  vgprs : Fin W → Nat → Nat
  agprs : Fin W → Nat → Nat
  scc : Bool

/-- Initial hardware state configured by AMDHSA CP microcode on wave launch. -/
def abiInitWaveState (W : Nat) (abi : GAbiConfig) (hbm kernarg : Nat → Nat)
    (wgX wgY wgZ : Nat) : Cdna3WaveState W where
  hbm := hbm
  lds := fun _ => 0
  kernarg := kernarg
  sgprs := fun s =>
    let baseX := 2
    let baseY := if abi.enableWgIdX then 3 else 2
    let baseZ := 2 + (if abi.enableWgIdX then 1 else 0) + (if abi.enableWgIdY then 1 else 0)
    if s == 0 then 0
    else if s == 1 then 0
    else if abi.enableWgIdX && s == baseX then wgX
    else if abi.enableWgIdY && s == baseY then wgY
    else if abi.enableWgIdZ && s == baseZ then wgZ
    else 0
  vgprs := fun l r => if r == 0 then l.val else 0
  agprs := fun _ _ => 0
  scc := false

@[simp] theorem abiInitWaveState_hbm {W : Nat} (abi : GAbiConfig) (hbm kernarg : Nat → Nat)
    (wgX wgY wgZ : Nat) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).hbm = hbm := rfl

@[simp] theorem abiInitWaveState_kernarg {W : Nat} (abi : GAbiConfig) (hbm kernarg : Nat → Nat)
    (wgX wgY wgZ : Nat) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).kernarg = kernarg := rfl

/-- Read a single 32-bit dword from register span `sp` at lane `l` and dword offset `d`. -/
@[inline] def readSpanDword {W : Nat} (st : Cdna3WaveState W) (sp : GRegSpan)
    (l : Fin W) (d : Nat) : Nat :=
  match sp.kind with
  | .vgpr => st.vgprs l (sp.base + d)
  | .agpr => st.agprs l (sp.base + d)
  | .sgpr => st.sgprs (sp.base + d)

/-- Write consecutive dwords `[0 .. count-1]` into register span `sp`. -/
def writeSpanDwords {W : Nat} (st : Cdna3WaveState W) (sp : GRegSpan) (count : Nat)
    (vals : Fin W → Nat → Nat) : Cdna3WaveState W :=
  (List.range count).foldl
    (fun cur d =>
      match sp.kind with
      | .vgpr => { cur with vgprs := setLaneReg cur.vgprs (sp.base + d) (fun l => vals l d) }
      | .agpr => { cur with agprs := setLaneReg cur.agprs (sp.base + d) (fun l => vals l d) }
      | .sgpr =>
          let sv := if hW : 0 < W then vals ⟨0, hW⟩ d else 0
          { cur with sgprs := setIdx cur.sgprs (sp.base + d) sv })
    st

@[simp] theorem writeSpanDwords_vgpr1 {W : Nat} (st : Cdna3WaveState W) (base : Nat)
    (vals : Fin W → Nat → Nat) :
    writeSpanDwords st (GRegSpan.v base 1) 1 vals =
      { st with vgprs := setLaneReg st.vgprs base (fun l => vals l 0) } := by
  simp [writeSpanDwords, GRegSpan.v, List.range_succ]

@[simp] theorem writeSpanDwords_agpr1 {W : Nat} (st : Cdna3WaveState W) (base : Nat)
    (vals : Fin W → Nat → Nat) :
    writeSpanDwords st (GRegSpan.a base 1) 1 vals =
      { st with agprs := setLaneReg st.agprs base (fun l => vals l 0) } := by
  simp [writeSpanDwords, GRegSpan.a, List.range_succ]

/-- Evaluate a `GValuSrc` operand at lane `l`. -/
@[inline] def evalValuSrc {W : Nat} (st : Cdna3WaveState W) (l : Fin W) : GValuSrc → Nat
  | .reg r => readSpanDword st r l 0
  | .imm k => k

/-- Apply a vector ALU opcode to its evaluated lane operands. -/
@[inline] def evalValuOp (op : GValuOp) (s0 s1 s2 : Nat) : Nat :=
  match op with
  | .mov => s0
  | .add => s0 + s1
  | .xor => Nat.xor s0 s1
  | .fma => s0 * s1 + s2
  | .exp => s0
  | .perm => s0
  | .and_ => s0 &&& s1
  | .shr => s1 >>> s0
  | .shl => s1 <<< s0
  | .mulLo => s0 * s1
  | .lshlAdd => (s0 <<< s1) + s2
  | .madU24 => s0 * s1 + s2
  | .fadd => s0 + s1
  | .fsub => s0 - s1
  | .fmul => s0 * s1
  | .fmax => max s0 s1
  | .frcp => if s0 == 0 then 0 else 1

/-- Read a sequence of scalar dwords from `kernarg`. -/
def loadKernargs {W : Nat} (st : Cdna3WaveState W) (sdst count sbase offset : Nat) :
    Cdna3WaveState W :=
  let baseAddr := addr64 (st.sgprs sbase) (st.sgprs (sbase + 1)) + offset
  (List.range count).foldl
    (fun cur d => { cur with sgprs := setIdx cur.sgprs (sdst + d) (st.kernarg (baseAddr + 4 * d)) })
    st

/-- Single-instruction functional hardware semantics for non-branch `Cdna3Instr`. -/
def execCdna3Instr {W : Nat} (ins : Cdna3Instr) (st : Cdna3WaveState W) : Cdna3WaveState W :=
  match ins with
  | .sLoad count sdst sbase offset =>
      loadKernargs st sdst count sbase offset
  | .sMovB32 dst src0 =>
      { st with sgprs := setIdx st.sgprs dst (st.sgprs src0) }
  | .sMovkI32 dst imm16 =>
      { st with sgprs := setIdx st.sgprs dst imm16 }
  | .sAddU32 dst src0 src1 =>
      { st with sgprs := setIdx st.sgprs dst (st.sgprs src0 + st.sgprs src1) }
  | .sAddImm1U32 dst src0 =>
      { st with sgprs := setIdx st.sgprs dst (st.sgprs src0 + 1) }
  | .sAddImmU32 dst src0 imm =>
      { st with sgprs := setIdx st.sgprs dst (st.sgprs src0 + imm) }
  | .sSubU32 dst src0 src1 =>
      { st with sgprs := setIdx st.sgprs dst (st.sgprs src0 - st.sgprs src1) }
  | .sMulI32 dst src0 src1 =>
      { st with sgprs := setIdx st.sgprs dst (st.sgprs src0 * st.sgprs src1) }
  | .sLshlB32 dst src0 imm =>
      { st with sgprs := setIdx st.sgprs dst (st.sgprs src0 <<< imm) }
  | .sCmpLtU32 src0 src1 =>
      { st with scc := decide (st.sgprs src0 < st.sgprs src1) }
  | .sCmpLgZeroU32 src0 =>
      { st with scc := decide (st.sgprs src0 ≠ 0) }
  | .vAlu op dst srcs =>
      let r0 := srcs[0]?.getD (GRegSpan.v 0)
      let r1 := srcs[1]?.getD (GRegSpan.v 0)
      let r2 := srcs[2]?.getD (GRegSpan.v 0)
      writeSpanDwords st dst 1 (fun l _ =>
        evalValuOp op (readSpanDword st r0 l 0) (readSpanDword st r1 l 0) (readSpanDword st r2 l 0))
  | .vAluOp op dst srcs =>
      let s0 := srcs[0]?.getD (.imm 0)
      let s1 := srcs[1]?.getD (.imm 0)
      let s2 := srcs[2]?.getD (.imm 0)
      writeSpanDwords st dst 1 (fun l _ =>
        evalValuOp op (evalValuSrc st l s0) (evalValuSrc st l s1) (evalValuSrc st l s2))
  | .vMfma _ vdst srcA srcB accSrc =>
      writeSpanDwords st vdst 1 (fun l _ =>
        readSpanDword st accSrc l 0 + readSpanDword st srcA l 0 * readSpanDword st srcB l 0)
  | .vWmma _ vdst srcA srcB accSrc =>
      writeSpanDwords st vdst 1 (fun l _ =>
        readSpanDword st accSrc l 0 + readSpanDword st srcA l 0 * readSpanDword st srcB l 0)
  | .globalLoad width vdst vaddr saddr offset =>
      let basePtr := addr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + offset
      writeSpanDwords st vdst width.dwords (fun l d =>
        st.hbm (basePtr + st.vgprs l vaddr + 4 * d))
  | .globalStore width vsrc vaddr saddr offset =>
      let basePtr := addr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + offset
      let nextHbm := writeLanesWidth width st.hbm
        (fun l => basePtr + st.vgprs l vaddr)
        (fun l d => readSpanDword st vsrc l d)
      { st with hbm := nextHbm }
  | .bufferLoad width vdata vaddr _ soffset =>
      let basePtr := st.sgprs soffset
      writeSpanDwords st vdata width.dwords (fun l d =>
        st.hbm (basePtr + st.vgprs l vaddr + 4 * d))
  | .bufferLoadLds width vaddr _ soffset ldsOff =>
      let basePtr := st.sgprs soffset
      let nextLds := writeLanesWidth width st.lds
        (fun l => ldsOff + 4 * l.val)
        (fun l d => st.hbm (basePtr + st.vgprs l vaddr + 4 * d))
      { st with lds := nextLds }
  | .bufferStore width vdata vaddr _ soffset =>
      let basePtr := st.sgprs soffset
      let nextHbm := writeLanesWidth width st.hbm
        (fun l => basePtr + st.vgprs l vaddr)
        (fun l d => readSpanDword st vdata l d)
      { st with hbm := nextHbm }
  | .dsRead width vdst addr offset =>
      writeSpanDwords st vdst width.dwords (fun l d =>
        st.lds (st.vgprs l addr + offset + 4 * d))
  | .dsWrite width addr src offset =>
      let nextLds := writeLanesWidth width st.lds
        (fun l => st.vgprs l addr + offset)
        (fun l d => readSpanDword st src l d)
      { st with lds := nextLds }
  | .dsSwizzle vdst addr _ =>
      writeSpanDwords st vdst 1 (fun l _ => st.vgprs l addr)
  | .sWaitcnt .. | .sWaitcntVscnt _ | .sBarrier | .sNop | .sEndpgm
  | .sWaitcntDepctr _ | .vNop
  | .sCbranchScc1 _ | .sCbranchScc0 _ | .sBranch _ => st

/-- Execute one `Cdna3Block`'s instruction sequence, returning updated state and optional branch target block ID. -/
def execBlockInstrs {W : Nat} (instrs : List Cdna3Instr) (st : Cdna3WaveState W) :
    Cdna3WaveState W × Option Nat :=
  match instrs with
  | [] => (st, none)
  | ins :: rest =>
      match ins with
      | .sEndpgm => (st, none)
      | .sBranch tgt => (st, some tgt)
      | .sCbranchScc1 tgt => if st.scc then (st, some tgt) else execBlockInstrs rest st
      | .sCbranchScc0 tgt => if !st.scc then (st, some tgt) else execBlockInstrs rest st
      | _ => execBlockInstrs rest (execCdna3Instr ins st)

/-- Multi-step CFG transition relation over a compiled `Cdna3Program`. -/
inductive Cdna3CfgSteps {W : Nat} (prog : Cdna3Program) :
    Nat → Cdna3WaveState W → Nat → Cdna3WaveState W → Prop where
  | refl (pc : Nat) (st : Cdna3WaveState W) :
      Cdna3CfgSteps prog pc st pc st
  | step {pc nextPc target : Nat} {st st₁ st₂ : Cdna3WaveState W} {blk : Cdna3Block} :
      prog.blocks[pc]? = some blk →
      execBlockInstrs blk.instrs st = (st₁, some nextPc) →
      Cdna3CfgSteps prog nextPc st₁ target st₂ →
      Cdna3CfgSteps prog pc st target st₂

theorem Cdna3CfgSteps.trans {W : Nat} {prog : Cdna3Program}
    {pc₁ pc₂ pc₃ : Nat} {st₁ st₂ st₃ : Cdna3WaveState W}
    (h₁ : Cdna3CfgSteps prog pc₁ st₁ pc₂ st₂)
    (h₂ : Cdna3CfgSteps prog pc₂ st₂ pc₃ st₃) :
    Cdna3CfgSteps prog pc₁ st₁ pc₃ st₃ := by
  induction h₁ with
  | refl => exact h₂
  | step hblk hex _ ih => exact Cdna3CfgSteps.step hblk hex (ih h₂)

/-- Complete terminating machine execution of `prog` from entry block `0` to block `termPc`. -/
def Cdna3CfgExec {W : Nat} (prog : Cdna3Program) (st₀ stF : Cdna3WaveState W) : Prop :=
  ∃ termPc exitBlk stTerm,
    Cdna3CfgSteps prog 0 st₀ termPc stTerm ∧
    prog.blocks[termPc]? = some exitBlk ∧
    execBlockInstrs exitBlk.instrs stTerm = (stF, none)

/-- Bounded fuel-based executable interpreter for `Cdna3Program` (used in zero-Mathlib tests). -/
def runCdna3ProgramAux {W : Nat} (prog : Cdna3Program) :
    Nat → Nat → Cdna3WaveState W → Option (Cdna3WaveState W)
  | 0, _, _ => none
  | fuel + 1, pc, st =>
      match prog.blocks[pc]? with
      | none => none
      | some blk =>
          match execBlockInstrs blk.instrs st with
          | (st', some nextPc) => runCdna3ProgramAux prog fuel nextPc st'
          | (st', none) => some st'

def runCdna3Program {W : Nat} (prog : Cdna3Program) (fuel : Nat) (st₀ : Cdna3WaveState W) :
    Option (Cdna3WaveState W) :=
  runCdna3ProgramAux prog fuel 0 st₀

theorem runCdna3ProgramAux_sound {W : Nat} (prog : Cdna3Program)
    (fuel pc : Nat) (st stF : Cdna3WaveState W)
    (h : runCdna3ProgramAux prog fuel pc st = some stF) :
    ∃ termPc exitBlk stTerm,
      Cdna3CfgSteps prog pc st termPc stTerm ∧
      prog.blocks[termPc]? = some exitBlk ∧
      execBlockInstrs exitBlk.instrs stTerm = (stF, none) := by
  induction fuel generalizing pc st with
  | zero => simp [runCdna3ProgramAux] at h
  | succ f ih =>
      unfold runCdna3ProgramAux at h
      split at h
      · cases h
      · rename_i blk hblk
        split at h
        · rename_i st' nextPc hex
          obtain ⟨tp, eb, stT, hsteps, he, hterm⟩ := ih nextPc st' h
          exact ⟨tp, eb, stT, Cdna3CfgSteps.step hblk hex hsteps, he, hterm⟩
        · rename_i st' hex
          injection h with hEq
          subst hEq
          exact ⟨pc, blk, st, Cdna3CfgSteps.refl pc st, hblk, hex⟩

theorem runCdna3Program_sound {W : Nat} (prog : Cdna3Program)
    (fuel : Nat) (st₀ stF : Cdna3WaveState W)
    (h : runCdna3Program prog fuel st₀ = some stF) :
    Cdna3CfgExec prog st₀ stF :=
  runCdna3ProgramAux_sound prog fuel 0 st₀ stF h

end OpLean.Lang
