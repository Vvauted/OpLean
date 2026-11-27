/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public meta import Lean.Elab.Tactic
public import RoofLean.Lang.CompileSemSound
public import RoofLean.Lang.SymbolicExec.Init

/-!
# Symbolic Execution Engine for `RoofLean.Lang` (`RoofLean.Lang.SymbolicExec.Core`)

Modeled on `cslib-frontier`'s `WordRAM.SymbolicExec` architecture (zero-Mathlib):
* Canonical state update combinators (`updSgpr`, `updVgpr`, `updAgpr`, `updHbm`, `updLds`, `updScc`)
  so symbolic states form flat update spines without unfolding `execCdna3Instr`.
* Downward (`↓`) `@[roof_simps]` pre-simprocs (`reduceSgprs`, `reduceVgprs`, `reduceAgprs`,
  `reduceHbm`, `reduceLds`, `reduceKernarg`, `reduceScc`) that peel one layer at a time in O(1) per
  register write without inspecting inner payload terms.
* Compositional weakest-precondition `RoofWP` over compiled `Cdna3CfgSteps`, plus the `roof_exec`
  and `roof_simp` tactics that automatically step straight-line prologs, epilogs, and decidable
  or split branches while stopping cleanly at `for_range` and `ping_pong` loop boundaries.
-/

@[expose] public section

namespace RoofLean.Lang

open RoofLean.AMDGPU

namespace Cdna3WaveState

@[inline] def updSgpr {W : Nat} (st : Cdna3WaveState W) (r v : Nat) : Cdna3WaveState W :=
  { st with sgprs := setIdx st.sgprs r v }

@[inline] def updVgpr {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) :
    Cdna3WaveState W :=
  { st with vgprs := setLaneReg st.vgprs r val }

@[inline] def updAgpr {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) :
    Cdna3WaveState W :=
  { st with agprs := setLaneReg st.agprs r val }

@[inline] def updHbm {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) : Cdna3WaveState W :=
  { st with hbm := m }

@[inline] def updLds {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) : Cdna3WaveState W :=
  { st with lds := m }

@[inline] def updScc {W : Nat} (st : Cdna3WaveState W) (b : Bool) : Cdna3WaveState W :=
  { st with scc := b }

theorem updSgpr_hbm {W : Nat} (st : Cdna3WaveState W) (r v : Nat) :
    (st.updSgpr r v).hbm = st.hbm := rfl
theorem updSgpr_lds {W : Nat} (st : Cdna3WaveState W) (r v : Nat) :
    (st.updSgpr r v).lds = st.lds := rfl
theorem updSgpr_kernarg {W : Nat} (st : Cdna3WaveState W) (r v : Nat) :
    (st.updSgpr r v).kernarg = st.kernarg := rfl
theorem updSgpr_vgprs {W : Nat} (st : Cdna3WaveState W) (r v : Nat) (l : Fin W) (k : Nat) :
    (st.updSgpr r v).vgprs l k = st.vgprs l k := rfl
theorem updSgpr_agprs {W : Nat} (st : Cdna3WaveState W) (r v : Nat) (l : Fin W) (k : Nat) :
    (st.updSgpr r v).agprs l k = st.agprs l k := rfl
theorem updSgpr_scc {W : Nat} (st : Cdna3WaveState W) (r v : Nat) :
    (st.updSgpr r v).scc = st.scc := rfl
theorem updSgpr_sgprs_of_eq {W : Nat} (st : Cdna3WaveState W) {r d : Nat} (h : r = d) (v : Nat) :
    (st.updSgpr d v).sgprs r = v := by subst h; simp [updSgpr]
theorem updSgpr_sgprs_of_ne {W : Nat} (st : Cdna3WaveState W) {r d : Nat} (h : r ≠ d) (v : Nat) :
    (st.updSgpr d v).sgprs r = st.sgprs r := by simp [updSgpr, setIdx_of_ne _ h]

theorem updVgpr_hbm {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) :
    (st.updVgpr r val).hbm = st.hbm := rfl
theorem updVgpr_lds {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) :
    (st.updVgpr r val).lds = st.lds := rfl
theorem updVgpr_kernarg {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) :
    (st.updVgpr r val).kernarg = st.kernarg := rfl
theorem updVgpr_sgprs {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) (k : Nat) :
    (st.updVgpr r val).sgprs k = st.sgprs k := rfl
theorem updVgpr_agprs {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) (l : Fin W) (k : Nat) :
    (st.updVgpr r val).agprs l k = st.agprs l k := rfl
theorem updVgpr_scc {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) :
    (st.updVgpr r val).scc = st.scc := rfl
theorem updVgpr_vgprs_of_eq {W : Nat} (st : Cdna3WaveState W) (l : Fin W) {r d : Nat}
    (h : r = d) (val : Fin W → Nat) :
    (st.updVgpr d val).vgprs l r = val l := by subst h; simp [updVgpr]
theorem updVgpr_vgprs_of_ne {W : Nat} (st : Cdna3WaveState W) (l : Fin W) {r d : Nat}
    (h : r ≠ d) (val : Fin W → Nat) :
    (st.updVgpr d val).vgprs l r = st.vgprs l r := by simp [updVgpr, setLaneReg_of_ne _ _ h]

theorem updAgpr_hbm {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) :
    (st.updAgpr r val).hbm = st.hbm := rfl
theorem updAgpr_lds {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) :
    (st.updAgpr r val).lds = st.lds := rfl
theorem updAgpr_kernarg {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) :
    (st.updAgpr r val).kernarg = st.kernarg := rfl
theorem updAgpr_sgprs {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) (k : Nat) :
    (st.updAgpr r val).sgprs k = st.sgprs k := rfl
theorem updAgpr_vgprs {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) (l : Fin W) (k : Nat) :
    (st.updAgpr r val).vgprs l k = st.vgprs l k := rfl
theorem updAgpr_scc {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) :
    (st.updAgpr r val).scc = st.scc := rfl
theorem updAgpr_agprs_of_eq {W : Nat} (st : Cdna3WaveState W) (l : Fin W) {r d : Nat}
    (h : r = d) (val : Fin W → Nat) :
    (st.updAgpr d val).agprs l r = val l := by subst h; simp [updAgpr]
theorem updAgpr_agprs_of_ne {W : Nat} (st : Cdna3WaveState W) (l : Fin W) {r d : Nat}
    (h : r ≠ d) (val : Fin W → Nat) :
    (st.updAgpr d val).agprs l r = st.agprs l r := by simp [updAgpr, setLaneReg_of_ne _ _ h]

theorem updHbm_hbm {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) :
    (st.updHbm m).hbm = m := rfl
theorem updHbm_lds {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) :
    (st.updHbm m).lds = st.lds := rfl
theorem updHbm_kernarg {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) :
    (st.updHbm m).kernarg = st.kernarg := rfl
theorem updHbm_sgprs {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) (k : Nat) :
    (st.updHbm m).sgprs k = st.sgprs k := rfl
theorem updHbm_vgprs {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) (l : Fin W) (k : Nat) :
    (st.updHbm m).vgprs l k = st.vgprs l k := rfl
theorem updHbm_agprs {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) (l : Fin W) (k : Nat) :
    (st.updHbm m).agprs l k = st.agprs l k := rfl
theorem updHbm_scc {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) :
    (st.updHbm m).scc = st.scc := rfl

theorem updLds_hbm {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) :
    (st.updLds m).hbm = st.hbm := rfl
theorem updLds_lds {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) :
    (st.updLds m).lds = m := rfl
theorem updLds_kernarg {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) :
    (st.updLds m).kernarg = st.kernarg := rfl
theorem updLds_sgprs {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) (k : Nat) :
    (st.updLds m).sgprs k = st.sgprs k := rfl
theorem updLds_vgprs {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) (l : Fin W) (k : Nat) :
    (st.updLds m).vgprs l k = st.vgprs l k := rfl
theorem updLds_agprs {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) (l : Fin W) (k : Nat) :
    (st.updLds m).agprs l k = st.agprs l k := rfl
theorem updLds_scc {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) :
    (st.updLds m).scc = st.scc := rfl

theorem updScc_hbm {W : Nat} (st : Cdna3WaveState W) (b : Bool) :
    (st.updScc b).hbm = st.hbm := rfl
theorem updScc_lds {W : Nat} (st : Cdna3WaveState W) (b : Bool) :
    (st.updScc b).lds = st.lds := rfl
theorem updScc_kernarg {W : Nat} (st : Cdna3WaveState W) (b : Bool) :
    (st.updScc b).kernarg = st.kernarg := rfl
theorem updScc_sgprs {W : Nat} (st : Cdna3WaveState W) (b : Bool) (k : Nat) :
    (st.updScc b).sgprs k = st.sgprs k := rfl
theorem updScc_vgprs {W : Nat} (st : Cdna3WaveState W) (b : Bool) (l : Fin W) (k : Nat) :
    (st.updScc b).vgprs l k = st.vgprs l k := rfl
theorem updScc_agprs {W : Nat} (st : Cdna3WaveState W) (b : Bool) (l : Fin W) (k : Nat) :
    (st.updScc b).agprs l k = st.agprs l k := rfl
theorem updScc_scc {W : Nat} (st : Cdna3WaveState W) (b : Bool) :
    (st.updScc b).scc = b := rfl

end Cdna3WaveState

attribute [roof_simps]
  Cdna3WaveState.updSgpr_hbm Cdna3WaveState.updSgpr_lds Cdna3WaveState.updSgpr_kernarg
  Cdna3WaveState.updSgpr_vgprs Cdna3WaveState.updSgpr_agprs Cdna3WaveState.updSgpr_scc
  Cdna3WaveState.updVgpr_hbm Cdna3WaveState.updVgpr_lds Cdna3WaveState.updVgpr_kernarg
  Cdna3WaveState.updVgpr_sgprs Cdna3WaveState.updVgpr_agprs Cdna3WaveState.updVgpr_scc
  Cdna3WaveState.updAgpr_hbm Cdna3WaveState.updAgpr_lds Cdna3WaveState.updAgpr_kernarg
  Cdna3WaveState.updAgpr_sgprs Cdna3WaveState.updAgpr_vgprs Cdna3WaveState.updAgpr_scc
  Cdna3WaveState.updHbm_hbm Cdna3WaveState.updHbm_lds Cdna3WaveState.updHbm_kernarg
  Cdna3WaveState.updHbm_sgprs Cdna3WaveState.updHbm_vgprs Cdna3WaveState.updHbm_agprs
  Cdna3WaveState.updHbm_scc
  Cdna3WaveState.updLds_hbm Cdna3WaveState.updLds_lds Cdna3WaveState.updLds_kernarg
  Cdna3WaveState.updLds_sgprs Cdna3WaveState.updLds_vgprs Cdna3WaveState.updLds_agprs
  Cdna3WaveState.updLds_scc
  Cdna3WaveState.updScc_hbm Cdna3WaveState.updScc_lds Cdna3WaveState.updScc_kernarg
  Cdna3WaveState.updScc_sgprs Cdna3WaveState.updScc_vgprs Cdna3WaveState.updScc_agprs
  Cdna3WaveState.updScc_scc

@[roof_simps] theorem addr64_zero : addr64 0 0 = 0 := rfl

@[roof_simps] theorem abiInitWaveState_vgprs_zero {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat) (l : Fin W) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).vgprs l 0 = l.val := rfl

@[roof_simps] theorem abiInitWaveState_vgprs_of_ne {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat) (l : Fin W) {r : Nat} (hne : r ≠ 0) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).vgprs l r = 0 := by
  simp [abiInitWaveState, hne]

@[roof_simps] theorem abiInitWaveState_agprs_apply {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat) (l : Fin W) (r : Nat) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).agprs l r = 0 := rfl

@[roof_simps] theorem abiInitWaveState_lds {W : Nat} (abi : GAbiConfig) (hbm kernarg : Nat → Nat)
    (wgX wgY wgZ : Nat) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).lds = fun _ => 0 := rfl

@[roof_simps] theorem abiInitWaveState_agprs {W : Nat} (abi : GAbiConfig) (hbm kernarg : Nat → Nat)
    (wgX wgY wgZ : Nat) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).agprs = fun _ _ => 0 := rfl

@[roof_simps] theorem abiInitWaveState_vgprs {W : Nat} (abi : GAbiConfig) (hbm kernarg : Nat → Nat)
    (wgX wgY wgZ : Nat) (l : Fin W) (r : Nat) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).vgprs l r =
      if r == 0 then l.val else 0 := rfl

@[roof_simps] theorem abiInitWaveState_sgprs_zero {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).sgprs 0 = 0 := rfl

@[roof_simps] theorem abiInitWaveState_sgprs_one {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).sgprs 1 = 0 := rfl

@[roof_simps] theorem abiInitWaveState_sgprs_two {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat)
    (hx : abi.enableWgIdX = true) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).sgprs 2 = wgX := by
  simp [abiInitWaveState, hx]

@[roof_simps] theorem abiInitWaveState_sgprs_three {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat)
    (hx : abi.enableWgIdX = true) (hy : abi.enableWgIdY = true) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).sgprs 3 = wgY := by
  simp [abiInitWaveState, hx, hy]

theorem abiInitWaveState_sgprs_of_eq_zero {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat) {r : Nat} (h : r = 0) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).sgprs r = 0 := by subst h; rfl

theorem abiInitWaveState_sgprs_of_eq_one {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat) {r : Nat} (h : r = 1) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).sgprs r = 0 := by subst h; rfl

theorem abiInitWaveState_sgprs_of_eq_two {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat) {r : Nat} (h : r = 2)
    (hx : abi.enableWgIdX = true) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).sgprs r = wgX := by
  subst h; simp [abiInitWaveState, hx]

theorem abiInitWaveState_sgprs_of_eq_three {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat) {r : Nat} (h : r = 3)
    (hx : abi.enableWgIdX = true) (hy : abi.enableWgIdY = true) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).sgprs r = wgY := by
  subst h; simp [abiInitWaveState, hx, hy]

theorem abiInitWaveState_vgprs_of_eq_zero {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat) (l : Fin W) {r : Nat} (h : r = 0) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).vgprs l r = l.val := by subst h; rfl

theorem nat_beq_true_of_eq {a b : Nat} (h : a = b) : (a == b) = true := by subst h; simp
theorem nat_beq_false_of_ne {a b : Nat} (h : a ≠ b) : (a == b) = false := beq_false_of_ne h

attribute [roof_simps]
  abiInitWaveState_hbm abiInitWaveState_kernarg addr64_splitPtr64 writeLanesWidth_b32
  beq_iff_eq beq_self_eq_true

@[roof_simps] theorem readSpanDword_vgpr {W : Nat} (st : Cdna3WaveState W) (b cnt : Nat)
    (l : Fin W) (d : Nat) :
    readSpanDword st ⟨.vgpr, b, cnt⟩ l d = st.vgprs l (b + d) := rfl

@[roof_simps] theorem readSpanDword_agpr {W : Nat} (st : Cdna3WaveState W) (b cnt : Nat)
    (l : Fin W) (d : Nat) :
    readSpanDword st ⟨.agpr, b, cnt⟩ l d = st.agprs l (b + d) := rfl

@[roof_simps] theorem readSpanDword_sgpr {W : Nat} (st : Cdna3WaveState W) (b cnt : Nat)
    (l : Fin W) (d : Nat) :
    readSpanDword st ⟨.sgpr, b, cnt⟩ l d = st.sgprs (b + d) := rfl

@[roof_simps] theorem evalValuSrc_reg {W : Nat} (st : Cdna3WaveState W) (l : Fin W) (r : GRegSpan) :
    evalValuSrc st l (.reg r) = readSpanDword st r l 0 := rfl

@[roof_simps] theorem evalValuSrc_imm {W : Nat} (st : Cdna3WaveState W) (l : Fin W) (k : Nat) :
    evalValuSrc st l (.imm k) = k := rfl

@[roof_simps] theorem evalValuOp_mov (s0 s1 s2 : Nat) : evalValuOp .mov s0 s1 s2 = s0 := rfl
@[roof_simps] theorem evalValuOp_add (s0 s1 s2 : Nat) : evalValuOp .add s0 s1 s2 = s0 + s1 := rfl
@[roof_simps] theorem evalValuOp_xor (s0 s1 s2 : Nat) : evalValuOp .xor s0 s1 s2 = Nat.xor s0 s1 := rfl
@[roof_simps] theorem evalValuOp_fma (s0 s1 s2 : Nat) : evalValuOp .fma s0 s1 s2 = s0 * s1 + s2 := rfl
@[roof_simps] theorem evalValuOp_exp (s0 s1 s2 : Nat) : evalValuOp .exp s0 s1 s2 = s0 := rfl
@[roof_simps] theorem evalValuOp_perm (s0 s1 s2 : Nat) : evalValuOp .perm s0 s1 s2 = s0 := rfl
@[roof_simps] theorem evalValuOp_and (s0 s1 s2 : Nat) : evalValuOp .and_ s0 s1 s2 = (s0 &&& s1) := rfl
@[roof_simps] theorem evalValuOp_shr (s0 s1 s2 : Nat) : evalValuOp .shr s0 s1 s2 = (s1 >>> s0) := rfl
@[roof_simps] theorem evalValuOp_shl (s0 s1 s2 : Nat) : evalValuOp .shl s0 s1 s2 = (s1 <<< s0) := rfl
@[roof_simps] theorem evalValuOp_mulLo (s0 s1 s2 : Nat) : evalValuOp .mulLo s0 s1 s2 = s0 * s1 := rfl
@[roof_simps] theorem evalValuOp_lshlAdd (s0 s1 s2 : Nat) :
    evalValuOp .lshlAdd s0 s1 s2 = (s0 <<< s1) + s2 := rfl
@[roof_simps] theorem evalValuOp_madU24 (s0 s1 s2 : Nat) :
    evalValuOp .madU24 s0 s1 s2 = s0 * s1 + s2 := rfl

@[roof_simps] theorem gRegSpan_v_def (b c : Nat) : GRegSpan.v b c = ⟨.vgpr, b, c⟩ := rfl
@[roof_simps] theorem gRegSpan_a_def (b c : Nat) : GRegSpan.a b c = ⟨.agpr, b, c⟩ := rfl
@[roof_simps] theorem gRegSpan_s_def (b c : Nat) : GRegSpan.s b c = ⟨.sgpr, b, c⟩ := rfl

@[roof_simps] theorem nat_xor_eq (a b : Nat) : Nat.xor a b = (a ^^^ b) := rfl

@[roof_simps] theorem nat_shiftRight_eq_div_pow (m n : Nat) : m >>> n = m / 2 ^ n :=
  Nat.shiftRight_eq_div_pow m n

@[roof_simps] theorem nat_and_31_r (x : Nat) : x &&& 31 = x % 32 :=
  Nat.and_two_pow_sub_one_eq_mod x 5
@[roof_simps] theorem nat_and_31_l (x : Nat) : 31 &&& x = x % 32 := by
  rw [Nat.and_comm]; exact Nat.and_two_pow_sub_one_eq_mod x 5

@[roof_simps] theorem nat_and_15_r (x : Nat) : x &&& 15 = x % 16 :=
  Nat.and_two_pow_sub_one_eq_mod x 4
@[roof_simps] theorem nat_and_15_l (x : Nat) : 15 &&& x = x % 16 := by
  rw [Nat.and_comm]; exact Nat.and_two_pow_sub_one_eq_mod x 4

@[roof_simps] theorem nat_and_7_r (x : Nat) : x &&& 7 = x % 8 :=
  Nat.and_two_pow_sub_one_eq_mod x 3
@[roof_simps] theorem nat_and_7_l (x : Nat) : 7 &&& x = x % 8 := by
  rw [Nat.and_comm]; exact Nat.and_two_pow_sub_one_eq_mod x 3

attribute [roof_simps]
  List.getElem?_cons_zero List.getElem?_cons_succ List.getElem?_nil
  Option.getD_some Option.getD_none
  Nat.add_zero Nat.zero_add Nat.mul_zero Nat.zero_mul Nat.mul_one Nat.one_mul
  Nat.shiftLeft_eq
  decide_eq_true_iff decide_eq_false_iff_not
  not_true_eq_false not_false_eq_true

/-! ## Weakest Precondition `RoofWP` Over Compiled `Cdna3CfgSteps` -/

/-- Weakest precondition for executing structured statement `s` inside compiled CFG `prog`
from block `base` to `exitId` starting in hardware state `st`. -/
def RoofWP {W : Nat} (prog : Cdna3Program) (base exitId : Nat)
    (s : GStmt) (st : Cdna3WaveState W) (Q : Cdna3WaveState W → Prop) : Prop :=
  ProgBlocksMatch prog base (compileStmtAux base exitId s) →
    ∃ stF, Cdna3CfgSteps prog base st exitId stF ∧ Q stF

namespace RoofWP

theorem to_cfgExec {W : Nat} (k : GKernel) (st₀ : Cdna3WaveState W)
    (Q : Cdna3WaveState W → Prop)
    (h : RoofWP (compileKernel k) 0 (compileStmtLen k.body) k.body st₀ Q) :
    ∃ stF, Cdna3CfgExec (compileKernel k) st₀ stF ∧ Q stF := by
  obtain ⟨stF, hSteps, hQ⟩ := h (progBlocksMatch_compileKernel k)
  exact ⟨stF, compileKernel_exec_of_body k (fun _ => hSteps), hQ⟩

theorem of_cfgSteps {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s : GStmt} {st stF : Cdna3WaveState W} {Q : Cdna3WaveState W → Prop}
    (hSteps : ProgBlocksMatch prog base (compileStmtAux base exitId s) →
      Cdna3CfgSteps prog base st exitId stF)
    (hQ : Q stF) : RoofWP prog base exitId s st Q :=
  fun hm => ⟨stF, hSteps hm, hQ⟩

theorem mono {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s : GStmt} {st : Cdna3WaveState W} {Q Q' : Cdna3WaveState W → Prop}
    (h : RoofWP prog base exitId s st Q) (hQ : ∀ st', Q st' → Q' st') :
    RoofWP prog base exitId s st Q' := fun hm =>
  let ⟨stF, hs, hq⟩ := h hm
  ⟨stF, hs, hQ stF hq⟩

theorem cut {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s : GStmt} {st : Cdna3WaveState W} {Q : Cdna3WaveState W → Prop}
    (R : Cdna3WaveState W → Prop) (h : RoofWP prog base exitId s st R)
    (hR : ∀ st', R st' → Q st') : RoofWP prog base exitId s st Q :=
  h.mono hR

theorem skip {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {st : Cdna3WaveState W} {Q : Cdna3WaveState W → Prop}
    (h : Q st) : RoofWP prog base exitId .skip st Q :=
  fun hm => ⟨st, compileStmtAux_steps_skip hm st, h⟩

theorem comment {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {st : Cdna3WaveState W} {Q : Cdna3WaveState W → Prop}
    (h : Q st) : RoofWP prog base exitId (.comment tag) st Q :=
  fun hm => ⟨st, compileStmtAux_steps_comment hm st, h⟩

theorem ctaGrid {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {nc : GDimExpr} {w : Nat} {body : GStmt}
    {st : Cdna3WaveState W} {Q : Cdna3WaveState W → Prop}
    (h : RoofWP prog base exitId body st Q) :
    RoofWP prog base exitId (.ctaGrid tag nc w body) st Q :=
  fun hm => h (by simpa [compileStmtAux] using hm)

theorem call {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {nm : String} {body : GStmt} {st : Cdna3WaveState W} {Q : Cdna3WaveState W → Prop}
    (h : RoofWP prog base exitId body st Q) :
    RoofWP prog base exitId (.call nm body) st Q :=
  fun hm => h (by simpa [compileStmtAux] using hm)

theorem seq {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s₁ s₂ : GStmt} {st : Cdna3WaveState W} {Q : Cdna3WaveState W → Prop}
    (h : RoofWP prog base (base + compileStmtLen s₁) s₁ st
      (fun st₁ => RoofWP prog (base + compileStmtLen s₁) exitId s₂ st₁ Q)) :
    RoofWP prog base exitId (.seq s₁ s₂) st Q := by
  intro hm
  obtain ⟨hm₁, hm₂⟩ := match_seq_split hm
  obtain ⟨st₁, hs₁, hRest⟩ := h hm₁
  obtain ⟨st₂, hs₂, hq⟩ := hRest hm₂
  exact ⟨st₂, hs₁.trans hs₂, hq⟩

theorem predSplit {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st : Cdna3WaveState W}
    {Q : Cdna3WaveState W → Prop} {c : Nat}
    (hc : st.sgprs cond = c)
    (hpos : c ≠ 0 → RoofWP prog (base + 1) exitId t (st.updScc true) Q)
    (hneg : c = 0 → RoofWP prog (base + 1 + compileStmtLen t) exitId e (st.updScc false) Q) :
    RoofWP prog base exitId (.predSplit tag cond t e) st Q := by
  intro hm
  by_cases hnz : c ≠ 0
  · obtain ⟨stF, hs, hq⟩ := hpos hnz (by
      simp only [compileStmtAux] at hm
      exact hm.tail.append_left)
    exact ⟨stF, compileStmtAux_steps_predSplit_true hm (by rw [hc]; exact hnz) (fun _ => hs), hq⟩
  · have hz : c = 0 := Classical.byContradiction hnz
    obtain ⟨stF, hs, hq⟩ := hneg hz (by
      simp only [compileStmtAux] at hm
      have h := hm.tail.append_right
      rwa [compileStmtAux_length] at h)
    exact ⟨stF, compileStmtAux_steps_predSplit_false hm (by rw [hc]; exact hz) (fun _ => hs), hq⟩

theorem ifScalar {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st : Cdna3WaveState W}
    {Q : Cdna3WaveState W → Prop} {c : Nat}
    (hc : st.sgprs cond = c)
    (hpos : c ≠ 0 → RoofWP prog (base + 1) exitId t (st.updScc true) Q)
    (hneg : c = 0 → RoofWP prog (base + 1 + compileStmtLen t) exitId e (st.updScc false) Q) :
    RoofWP prog base exitId (.ifScalar tag cond t e) st Q := by
  intro hm
  simp only [compileStmtAux] at hm
  by_cases hnz : c ≠ 0
  · have hmT := hm.tail.append_left
    obtain ⟨stF, hs, hq⟩ := hpos hnz hmT
    have hex : execBlockInstrs
        [.sCmpLgZeroU32 cond, .sCbranchScc1 (base + 1), .sBranch (base + 1 + compileStmtLen t)] st =
        (st.updScc true, some (base + 1)) := by
      simp [execBlockInstrs, execCdna3Instr, Cdna3WaveState.updScc, hc, hnz]
    exact ⟨stF, Cdna3CfgSteps.step hm.head hex hs, hq⟩
  · have hz : c = 0 := Classical.byContradiction hnz
    have hmE := hm.tail.append_right
    rw [compileStmtAux_length] at hmE
    obtain ⟨stF, hs, hq⟩ := hneg hz hmE
    have hex : execBlockInstrs
        [.sCmpLgZeroU32 cond, .sCbranchScc1 (base + 1), .sBranch (base + 1 + compileStmtLen t)] st =
        (st.updScc false, some (base + 1 + compileStmtLen t)) := by
      simp [execBlockInstrs, execCdna3Instr, Cdna3WaveState.updScc, hc, hz]
    exact ⟨stF, Cdna3CfgSteps.step hm.head hex hs, hq⟩

theorem forRange {W : Nat} {prog : Cdna3Program} {base exitId iter lim : Nat}
    {tag : String} {trips : GDimExpr} {body : GStmt} {st₀ : Cdna3WaveState W}
    {Q : Cdna3WaveState W → Prop}
    (Inv : Nat → Cdna3WaveState W → Prop) (n : Nat)
    (hInit : Inv 0 st₀)
    (hStep : ∀ i < n, ∀ st, Inv i st →
      st.sgprs iter < st.sgprs lim ∧
      RoofWP prog (base + 1) (base + 1 + compileStmtLen body) body (st.updScc true)
        (fun st' => Inv (i + 1) (st'.updSgpr iter (st'.sgprs iter + 1))))
    (hDone : ∀ st, Inv n st → ¬ st.sgprs iter < st.sgprs lim)
    (hPost : ∀ stN, Inv n stN → Q (stN.updScc false)) :
    RoofWP prog base exitId (.forRange tag iter lim trips body) st₀ Q := by
  intro hm
  obtain ⟨stN, hInvN, hSteps⟩ := compileStmtAux_steps_forRange hm Inv n st₀ hInit
    (fun i hi st hinv => by
      obtain ⟨hcmp, hwp⟩ := hStep i hi st hinv
      refine ⟨hcmp, ?_⟩
      simp only [compileStmtAux] at hm
      obtain ⟨st', hBodySteps, hNextInv⟩ := hwp hm.tail.append_left
      exact ⟨st', fun _ => hBodySteps,
        by simpa [execCdna3Instr, Cdna3WaveState.updSgpr] using hNextInv⟩)
    hDone
  exact ⟨stN.updScc false, hSteps, hPost stN hInvN⟩

theorem pingPong {W : Nat} {prog : Cdna3Program} {base exitId iter lim : Nat}
    {tag : String} {halfTrips : GDimExpr} {prolog phase0 phase1 epilog : GStmt}
    {st₀ : Cdna3WaveState W} {Q : Cdna3WaveState W → Prop}
    (Inv : Nat → Cdna3WaveState W → Prop) (n : Nat)
    (hProlog : RoofWP prog base (base + compileStmtLen prolog) prolog st₀ (Inv 0))
    (hStep : ∀ i < n, ∀ st, Inv i st →
      st.sgprs iter < st.sgprs lim ∧
      RoofWP prog (base + compileStmtLen prolog + 1)
        (base + compileStmtLen prolog + 1 + compileStmtLen phase0) phase0 (st.updScc true)
        (fun stM =>
          RoofWP prog (base + compileStmtLen prolog + 1 + compileStmtLen phase0)
            (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1)
            phase1 stM
            (fun stN => Inv (i + 1) (stN.updSgpr iter (stN.sgprs iter + 1)))))
    (hDone : ∀ st, Inv n st → ¬ st.sgprs iter < st.sgprs lim)
    (hEpilog : ∀ stN, Inv n stN →
      RoofWP prog
        (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1 + 1)
        exitId epilog (stN.updScc false) Q) :
    RoofWP prog base exitId (.pingPong tag iter lim halfTrips prolog phase0 phase1 epilog) st₀ Q := by
  intro hm
  let hdrId := base + compileStmtLen prolog
  let p0Id := hdrId + 1
  let p1Id := p0Id + compileStmtLen phase0
  let latchId := p1Id + compileStmtLen phase1
  let epiId := latchId + 1
  let blkPr := compileStmtAux base hdrId prolog
  let blk0 := compileStmtAux p0Id p1Id phase0
  let blk1 := compileStmtAux p1Id latchId phase1
  let blkEp := compileStmtAux epiId exitId epilog
  have hlenPr : blkPr.length = compileStmtLen prolog := compileStmtAux_length prolog _ _
  have hlen0 : blk0.length = compileStmtLen phase0 := compileStmtAux_length phase0 _ _
  have hlen1 : blk1.length = compileStmtLen phase1 := compileStmtAux_length phase1 _ _
  let hdrBlk : Cdna3Block :=
    { id := hdrId, label := s!"BB_{hdrId}_pp_hdr_{tag}",
      instrs := [.sCmpLtU32 iter lim, .sCbranchScc1 p0Id, .sBranch epiId],
      succs := [p0Id, epiId] }
  let latchBlk : Cdna3Block :=
    { id := latchId, label := s!"BB_{latchId}_pp_latch_{tag}",
      instrs := [.sAddImm1U32 iter iter, .sBranch hdrId],
      succs := [hdrId] }
  have hm' : ProgBlocksMatch prog base
      (blkPr ++ ([hdrBlk] ++ (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp))))) := by
    simpa [hdrId, p0Id, p1Id, latchId, epiId, blkPr, blk0, blk1, blkEp,
           hdrBlk, latchBlk, compileStmtAux, List.append_assoc] using hm
  have hmPr := hm'.append_left
  have hmRest1 : ProgBlocksMatch prog hdrId ([hdrBlk] ++ (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp)))) := by
    simpa [hdrId, hlenPr] using hm'.append_right
  have hmRest2 : ProgBlocksMatch prog p0Id (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp))) := by
    simpa [p0Id, hdrId] using hmRest1.tail
  have hm0 := hmRest2.append_left
  have hmRest3 : ProgBlocksMatch prog p1Id (blk1 ++ ([latchBlk] ++ blkEp)) := by
    simpa [p1Id, p0Id, hlen0] using hmRest2.append_right
  have hm1 := hmRest3.append_left
  have hmRest4 : ProgBlocksMatch prog latchId ([latchBlk] ++ blkEp) := by
    simpa [latchId, p1Id, hlen1] using hmRest3.append_right
  have hmEp : ProgBlocksMatch prog epiId blkEp := by
    simpa [epiId, latchId] using hmRest4.tail
  obtain ⟨stPr, hPrSteps, hInitInv⟩ := hProlog hmPr
  have hloop : ∀ rem k st, k + rem = n → Inv k st →
      ∃ stN, Inv n stN ∧ Cdna3CfgSteps prog hdrId st epiId (stN.updScc false) := by
    intro rem
    induction rem with
    | zero =>
        intro k st hkr hk
        have hkn : k = n := by omega
        subst hkn
        have hge := hDone st hk
        have hex : execBlockInstrs hdrBlk.instrs st = (st.updScc false, some epiId) := by
          simp [hdrBlk, execBlockInstrs, execCdna3Instr, Cdna3WaveState.updScc, hge]
        exact ⟨st, hk, Cdna3CfgSteps.step hmRest1.head hex (Cdna3CfgSteps.refl _ _)⟩
    | succ r ih =>
        intro k st hkr hk
        have hlt : k < n := by omega
        obtain ⟨hcmp, hwp0⟩ := hStep k hlt st hk
        obtain ⟨stM, h0Steps, hwp1⟩ := hwp0 hm0
        obtain ⟨stN, h1Steps, hNextInv⟩ := hwp1 hm1
        have hexHdr : execBlockInstrs hdrBlk.instrs st = (st.updScc true, some p0Id) := by
          simp [hdrBlk, execBlockInstrs, execCdna3Instr, Cdna3WaveState.updScc, hcmp]
        have hexLatch : execBlockInstrs latchBlk.instrs stN =
            (stN.updSgpr iter (stN.sgprs iter + 1), some hdrId) := by
          simp [latchBlk, execBlockInstrs, execCdna3Instr, Cdna3WaveState.updSgpr]
        obtain ⟨stOut, hInvOut, hRest⟩ := ih (k + 1) (stN.updSgpr iter (stN.sgprs iter + 1)) (by omega) hNextInv
        exact ⟨stOut, hInvOut,
          Cdna3CfgSteps.step hmRest1.head hexHdr
            (h0Steps.trans (h1Steps.trans (Cdna3CfgSteps.step hmRest4.head hexLatch hRest)))⟩
  obtain ⟨stN, hInvN, hLoopSteps⟩ := hloop n 0 stPr (by omega) hInitInv
  obtain ⟨stF, hEpiSteps, hPost⟩ := hEpilog stN hInvN hmEp
  exact ⟨stF, hPrSteps.trans (hLoopSteps.trans hEpiSteps), hPost⟩

section AtomicRules

variable {W : Nat} {prog : Cdna3Program} {base exitId : Nat} {st : Cdna3WaveState W}
  {Q : Cdna3WaveState W → Prop}

theorem atomic {s : GStmt} {op : SbOp} {ins : Cdna3Instr} {st' : Cdna3WaveState W}
    (hop : s.atomicSbOp? = some op) (hins : compileAtomicInstr? s = some ins)
    (hst : execCdna3Instr ins st = st') (h : Q st') :
    RoofWP prog base exitId s st Q :=
  fun hm => ⟨st', hst ▸ compileStmtAux_steps_atomicInstr hop hins hm st, h⟩

theorem waitVm {k : Nat} (h : Q st) : RoofWP prog base exitId (.waitVm k) st Q :=
  atomic (op := .waitcnt k 65535) rfl rfl rfl h

theorem waitLgkm {k : Nat} (h : Q st) : RoofWP prog base exitId (.waitLgkm k) st Q :=
  atomic (op := .waitcnt 65535 k) rfl rfl rfl h

theorem waitBoth {vm lg : Nat} (h : Q st) : RoofWP prog base exitId (.waitBoth vm lg) st Q :=
  atomic (op := .waitcnt vm lg) rfl rfl rfl h

theorem waitVs {k : Nat} (h : Q st) : RoofWP prog base exitId (.waitVs k) st Q :=
  atomic (op := .valuOrMfma [] []) rfl rfl rfl h

theorem barrier (h : Q st) : RoofWP prog base exitId .barrier st Q :=
  atomic (op := .sBarrier) rfl rfl rfl h

theorem sLoad_x1 {sdst sbase offset v : Nat}
    (hv : st.kernarg (addr64 (st.sgprs sbase) (st.sgprs (sbase + 1)) + offset) = v)
    (h : Q (st.updSgpr sdst v)) :
    RoofWP prog base exitId (.sLoad sdst 1 sbase offset) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  simp [execCdna3Instr, loadKernargs, Cdna3WaveState.updSgpr, hv, Nat.add_zero, Nat.mul_zero]

theorem sLoad_x2 {sdst sbase offset v0 v1 : Nat}
    (hv0 : st.kernarg (addr64 (st.sgprs sbase) (st.sgprs (sbase + 1)) + offset) = v0)
    (hv1 : st.kernarg (addr64 (st.sgprs sbase) (st.sgprs (sbase + 1)) + offset + 4) = v1)
    (h : Q ((st.updSgpr sdst v0).updSgpr (sdst + 1) v1)) :
    RoofWP prog base exitId (.sLoad sdst 2 sbase offset) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  simp [execCdna3Instr, loadKernargs, Cdna3WaveState.updSgpr, List.range_succ, hv0, hv1,
    Nat.add_zero, Nat.mul_zero, Nat.mul_one]

theorem sLoad_x4 {sdst sbase offset v0 v1 v2 v3 : Nat}
    (hv0 : st.kernarg (addr64 (st.sgprs sbase) (st.sgprs (sbase + 1)) + offset) = v0)
    (hv1 : st.kernarg (addr64 (st.sgprs sbase) (st.sgprs (sbase + 1)) + offset + 4) = v1)
    (hv2 : st.kernarg (addr64 (st.sgprs sbase) (st.sgprs (sbase + 1)) + offset + 8) = v2)
    (hv3 : st.kernarg (addr64 (st.sgprs sbase) (st.sgprs (sbase + 1)) + offset + 12) = v3)
    (h : Q ((((st.updSgpr sdst v0).updSgpr (sdst + 1) v1).updSgpr (sdst + 2) v2).updSgpr (sdst + 3) v3)) :
    RoofWP prog base exitId (.sLoad sdst 4 sbase offset) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  simp [execCdna3Instr, loadKernargs, Cdna3WaveState.updSgpr, List.range_succ, hv0, hv1, hv2, hv3,
    Nat.add_zero, Nat.mul_zero, Nat.mul_one]

theorem letScalar_mov {dst src0 src1 v : Nat} (hv : st.sgprs src0 = v) (h : Q (st.updSgpr dst v)) :
    RoofWP prog base exitId (.letScalar dst .mov src0 src1) st Q :=
  atomic (op := _) rfl rfl (by simp [execCdna3Instr, Cdna3WaveState.updSgpr, hv]) h

theorem letScalar_movk {dst imm src0 src1 : Nat} (h : Q (st.updSgpr dst imm)) :
    RoofWP prog base exitId (.letScalar dst (.movk imm) src0 src1) st Q :=
  atomic (op := _) rfl rfl (by simp [execCdna3Instr, Cdna3WaveState.updSgpr]) h

theorem letScalar_add {dst src0 src1 v : Nat}
    (hv : st.sgprs src0 + st.sgprs src1 = v) (h : Q (st.updSgpr dst v)) :
    RoofWP prog base exitId (.letScalar dst .add src0 src1) st Q :=
  atomic (op := _) rfl rfl (by simp [execCdna3Instr, Cdna3WaveState.updSgpr, hv]) h

theorem letScalar_sub {dst src0 src1 v : Nat}
    (hv : st.sgprs src0 - st.sgprs src1 = v) (h : Q (st.updSgpr dst v)) :
    RoofWP prog base exitId (.letScalar dst .sub src0 src1) st Q :=
  atomic (op := _) rfl rfl (by simp [execCdna3Instr, Cdna3WaveState.updSgpr, hv]) h

theorem letScalar_mul {dst src0 src1 v : Nat}
    (hv : st.sgprs src0 * st.sgprs src1 = v) (h : Q (st.updSgpr dst v)) :
    RoofWP prog base exitId (.letScalar dst .mul src0 src1) st Q :=
  atomic (op := _) rfl rfl (by simp [execCdna3Instr, Cdna3WaveState.updSgpr, hv]) h

theorem letScalar_shl {dst imm src0 src1 v : Nat}
    (hv : st.sgprs src0 <<< imm = v) (h : Q (st.updSgpr dst v)) :
    RoofWP prog base exitId (.letScalar dst (.shl imm) src0 src1) st Q :=
  atomic (op := _) rfl rfl (by simp [execCdna3Instr, Cdna3WaveState.updSgpr, hv]) h

theorem letScalar_addImm {dst imm src0 src1 v : Nat}
    (hv : st.sgprs src0 + imm = v) (h : Q (st.updSgpr dst v)) :
    RoofWP prog base exitId (.letScalar dst (.addImm imm) src0 src1) st Q :=
  atomic (op := _) rfl rfl (by simp [execCdna3Instr, Cdna3WaveState.updSgpr, hv]) h

theorem letScalar_cmpLt {dst src0 src1 : Nat} {b : Bool}
    (hb : decide (st.sgprs src0 < st.sgprs src1) = b) (h : Q (st.updScc b)) :
    RoofWP prog base exitId (.letScalar dst .cmpLt src0 src1) st Q :=
  atomic (op := _) rfl rfl (by simp [execCdna3Instr, Cdna3WaveState.updScc, hb]) h

theorem valu_v {b cnt : Nat} {op : GValuOp} {srcs : List GRegSpan} {fl : Nat} {val : Fin W → Nat}
    (hv : (fun l : Fin W =>
      evalValuOp op
        (readSpanDword st (srcs[0]?.getD (GRegSpan.v 0)) l 0)
        (readSpanDword st (srcs[1]?.getD (GRegSpan.v 0)) l 0)
        (readSpanDword st (srcs[2]?.getD (GRegSpan.v 0)) l 0)) = val)
    (h : Q (st.updVgpr b val)) :
    RoofWP prog base exitId (.valu ⟨.vgpr, b, cnt⟩ op srcs fl) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  subst hv
  simp [execCdna3Instr, writeSpanDwords, Cdna3WaveState.updVgpr]

theorem valuOp_v {b cnt : Nat} {op : GValuOp} {srcs : List GValuSrc} {fl : Nat} {val : Fin W → Nat}
    (hv : (fun l : Fin W =>
      evalValuOp op
        (evalValuSrc st l (srcs[0]?.getD (.imm 0)))
        (evalValuSrc st l (srcs[1]?.getD (.imm 0)))
        (evalValuSrc st l (srcs[2]?.getD (.imm 0)))) = val)
    (h : Q (st.updVgpr b val)) :
    RoofWP prog base exitId (.valuOp ⟨.vgpr, b, cnt⟩ op srcs fl) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  subst hv
  simp [execCdna3Instr, writeSpanDwords, Cdna3WaveState.updVgpr]

theorem mfma_a {b cnt m n k : Nat} {mn : String} {srcA srcB accSrc : GRegSpan}
    {val : Fin W → Nat}
    (hv : (fun l : Fin W =>
      readSpanDword st accSrc l 0 + readSpanDword st srcA l 0 * readSpanDword st srcB l 0) = val)
    (h : Q (st.updAgpr b val)) :
    RoofWP prog base exitId (.mfma ⟨.agpr, b, cnt⟩ srcA srcB accSrc m n k mn) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  subst hv
  simp [execCdna3Instr, writeSpanDwords, Cdna3WaveState.updAgpr]

theorem mfma_v {b cnt m n k : Nat} {mn : String} {srcA srcB accSrc : GRegSpan}
    {val : Fin W → Nat}
    (hv : (fun l : Fin W =>
      readSpanDword st accSrc l 0 + readSpanDword st srcA l 0 * readSpanDword st srcB l 0) = val)
    (h : Q (st.updVgpr b val)) :
    RoofWP prog base exitId (.mfma ⟨.vgpr, b, cnt⟩ srcA srcB accSrc m n k mn) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  subst hv
  simp [execCdna3Instr, writeSpanDwords, Cdna3WaveState.updVgpr]

theorem globalLoad_b32_v {b cnt vaddr saddr off tx elems : Nat} {val : Fin W → Nat}
    (hv : (fun l : Fin W =>
      st.hbm (addr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + off + st.vgprs l vaddr)) = val)
    (h : Q (st.updVgpr b val)) :
    RoofWP prog base exitId (.globalLoad ⟨.vgpr, b, cnt⟩ vaddr saddr off .b32 tx elems) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  subst hv
  simp [execCdna3Instr, GWidth.dwords, writeSpanDwords, Cdna3WaveState.updVgpr, Nat.mul_zero, Nat.add_zero]

theorem globalLoad_b32_a {b cnt vaddr saddr off tx elems : Nat} {val : Fin W → Nat}
    (hv : (fun l : Fin W =>
      st.hbm (addr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + off + st.vgprs l vaddr)) = val)
    (h : Q (st.updAgpr b val)) :
    RoofWP prog base exitId (.globalLoad ⟨.agpr, b, cnt⟩ vaddr saddr off .b32 tx elems) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  subst hv
  simp [execCdna3Instr, GWidth.dwords, writeSpanDwords, Cdna3WaveState.updAgpr, Nat.mul_zero, Nat.add_zero]

theorem globalStore_b32_v {b cnt vaddr saddr off tx elems ptr : Nat} {voff vdata : Fin W → Nat}
    {m : Nat → Nat}
    (hp : addr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + off = ptr)
    (hv : (fun l : Fin W => st.vgprs l vaddr) = voff)
    (hd : (fun l : Fin W => st.vgprs l b) = vdata)
    (hm : st.hbm = m)
    (h : Q (st.updHbm (writeLanes m (fun l => ptr + voff l) vdata))) :
    RoofWP prog base exitId (.globalStore ⟨.vgpr, b, cnt⟩ vaddr saddr off .b32 tx elems) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  subst hp hv hd hm
  simp [execCdna3Instr, writeLanesWidth_b32, readSpanDword, Cdna3WaveState.updHbm, Nat.add_zero]

theorem globalStore_b32_a {b cnt vaddr saddr off tx elems ptr : Nat} {voff vdata : Fin W → Nat}
    {m : Nat → Nat}
    (hp : addr64 (st.sgprs saddr) (st.sgprs (saddr + 1)) + off = ptr)
    (hv : (fun l : Fin W => st.vgprs l vaddr) = voff)
    (hd : (fun l : Fin W => st.agprs l b) = vdata)
    (hm : st.hbm = m)
    (h : Q (st.updHbm (writeLanes m (fun l => ptr + voff l) vdata))) :
    RoofWP prog base exitId (.globalStore ⟨.agpr, b, cnt⟩ vaddr saddr off .b32 tx elems) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  subst hp hv hd hm
  simp [execCdna3Instr, writeLanesWidth_b32, readSpanDword, Cdna3WaveState.updHbm, Nat.add_zero]

theorem dsRead_b32_v {b cnt addrVgpr off rep : Nat} {sw : GSwizzle} {val : Fin W → Nat}
    (hv : (fun l : Fin W => st.lds (st.vgprs l addrVgpr + off)) = val)
    (h : Q (st.updVgpr b val)) :
    RoofWP prog base exitId (.ldsRead ⟨.vgpr, b, cnt⟩ addrVgpr off .b32 sw rep) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  subst hv
  simp [execCdna3Instr, GWidth.dwords, writeSpanDwords, Cdna3WaveState.updVgpr, Nat.mul_zero, Nat.add_zero]

theorem dsWrite_b32_v {addrVgpr b cnt off rep : Nat} {sw : GSwizzle} {loff vdata : Fin W → Nat}
    {m : Nat → Nat}
    (hv : (fun l : Fin W => st.vgprs l addrVgpr + off) = loff)
    (hd : (fun l : Fin W => st.vgprs l b) = vdata)
    (hm : st.lds = m)
    (h : Q (st.updLds (writeLanes m loff vdata))) :
    RoofWP prog base exitId (.ldsWrite addrVgpr ⟨.vgpr, b, cnt⟩ off .b32 sw rep) st Q := by
  refine atomic (op := _) rfl rfl ?_ h
  subst hv hd hm
  simp [execCdna3Instr, writeLanesWidth_b32, readSpanDword, Cdna3WaveState.updLds, Nat.add_zero]

end AtomicRules

end RoofWP

theorem updSgpr_kernarg_apply {W : Nat} (st : Cdna3WaveState W) (r v off : Nat) :
    (st.updSgpr r v).kernarg off = st.kernarg off := rfl
theorem updVgpr_kernarg_apply {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) (off : Nat) :
    (st.updVgpr r val).kernarg off = st.kernarg off := rfl
theorem updAgpr_kernarg_apply {W : Nat} (st : Cdna3WaveState W) (r : Nat) (val : Fin W → Nat) (off : Nat) :
    (st.updAgpr r val).kernarg off = st.kernarg off := rfl
theorem updHbm_kernarg_apply {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) (off : Nat) :
    (st.updHbm m).kernarg off = st.kernarg off := rfl
theorem updLds_kernarg_apply {W : Nat} (st : Cdna3WaveState W) (m : Nat → Nat) (off : Nat) :
    (st.updLds m).kernarg off = st.kernarg off := rfl
theorem updScc_kernarg_apply {W : Nat} (st : Cdna3WaveState W) (b : Bool) (off : Nat) :
    (st.updScc b).kernarg off = st.kernarg off := rfl

@[roof_simps] theorem abiInitWaveState_scc {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ : Nat) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).scc = false := rfl

theorem abiInitWaveState_kernarg_apply {W : Nat} (abi : GAbiConfig)
    (hbm kernarg : Nat → Nat) (wgX wgY wgZ off : Nat) :
    (abiInitWaveState W abi hbm kernarg wgX wgY wgZ).kernarg off = kernarg off := rfl

attribute [irreducible]
  Cdna3WaveState.updSgpr Cdna3WaveState.updVgpr Cdna3WaveState.updAgpr
  Cdna3WaveState.updHbm Cdna3WaveState.updLds Cdna3WaveState.updScc

/-! ## Downward O(1) Pre-Simprocs and `roof_exec` / `roof_simp` Tactics -/

public meta section

namespace SymbolicExec

open Lean Meta Elab Tactic

/-- Evaluate closed `Nat` expressions cleanly. -/
meta def natValue? (i : Expr) : MetaM (Option Nat) := do
  let i ← instantiateMVars i
  if i.hasFVar || i.hasMVar then return none
  match ← whnfD i with
  | .lit (.natVal k) => return some k
  | v => getNatValue? v

/-- Decide a closed `Prop` without free variables or metavariables. -/
meta def decideClosed? (p : Expr) : MetaM (Option (Option Expr)) := do
  if p.hasFVar || p.hasMVar then return none
  let some inst ← synthInstance? (mkApp (mkConst ``Decidable) p) | return none
  let v ← withAtLeastTransparency .default <| whnf (mkApp2 (mkConst ``Decidable.decide) p inst)
  if v.isConstOf ``Bool.true then
    return some (some (mkApp3 (mkConst ``of_decide_eq_true) p inst
      (mkApp2 (mkConst ``Eq.refl [Level.one]) (mkConst ``Bool) (mkConst ``Bool.true))))
  if v.isConstOf ``Bool.false then return some none
  return none

/-- Syntactic hypothesis lookup without costly unification. -/
meta def assumption? (p : Expr) : MetaM (Option Expr) := do
  let p := p.cleanupAnnotations
  (← getLCtx).findDeclRevM? fun d => do
    if d.isImplementationDetail then return none
    if (← instantiateMVars d.type).cleanupAnnotations == p then return some d.toExpr
    return none

/-- Discharger wrapper combining closed evaluation, syntactic hypothesis lookup, and `tac`. -/
meta def discharge (tac : Simp.Discharge) (p : Expr) : SimpM (Option Expr) := do
  let p ← instantiateMVars p
  if let some r ← decideClosed? p then return r
  if let some h ← assumption? p then return some h
  tac p

/-- Compare two `Nat` register indices `r` and `d` for equality cleanly. -/
meta def natEq? (r d : Expr) : SimpM (Option Expr) := do
  let r ← instantiateMVars r
  let d ← instantiateMVars d
  if r == d then return some (← mkEqRefl r)
  if let (some rv, some dv) := (← natValue? r, ← natValue? d) then
    if rv == dv then
      return some (← mkDecideProof (← mkEq r d))
  return none

/-- Prove `r ≠ d` for `Nat` indices via closed decision, hypothesis (`r ≠ d`, `d ≠ r`), or `omega`. -/
meta def natNe? (r d : Expr) : SimpM (Option Expr) := do
  let r ← instantiateMVars r
  let d ← instantiateMVars d
  let neRD ← mkAppM ``Ne #[r, d]
  match ← decideClosed? neRD with
  | some (some h) => return some h
  | some none => return none
  | none => pure ()
  for q in [neRD, mkNot (← mkEq r d)] do
    if let some h ← assumption? q then return some h
  for q in [← mkAppM ``Ne #[d, r], mkNot (← mkEq d r)] do
    if let some h ← assumption? q then return some (← mkAppM ``Ne.symm #[h])
  if let some h ← Simp.withPreservedCache <| (← Simp.getMethods).discharge? neRD then
    return some h
  return none

meta def chainEq (p1? : Option Expr) (p2 : Expr) : MetaM (Option Expr) := do
  match p1? with
  | none => return some p2
  | some p1 => return some (← mkEqTrans p1 p2)

/-- Downward O(1) reader for `(st.sgprs r)` across canonical state updates and `abiInitWaveState`. -/
meta def reduceSgprsStep (e : Expr) : SimpM Simp.Step := do
  let_expr Cdna3WaveState.sgprs W d0 r := e | return .continue
  let read x := mkApp3 (mkConst ``Cdna3WaveState.sgprs) W x r
  let mut d := d0
  let mut prf? : Option Expr := none
  while true do
    match_expr d with
    | Cdna3WaveState.updSgpr _ x reg v =>
      if let some h ← natEq? r reg then
        let step := mkAppN (mkConst ``Cdna3WaveState.updSgpr_sgprs_of_eq) #[W, x, r, reg, h, v]
        return .visit { expr := v, proof? := ← chainEq prf? step }
      if let some h ← natNe? r reg then
        prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updSgpr_sgprs_of_ne) #[W, x, r, reg, h, v])
        d := x
      else
        break
    | Cdna3WaveState.updVgpr _ x reg val =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updVgpr_sgprs) #[W, x, reg, val, r])
      d := x
    | Cdna3WaveState.updAgpr _ x reg val =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updAgpr_sgprs) #[W, x, reg, val, r])
      d := x
    | Cdna3WaveState.updHbm _ x m =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updHbm_sgprs) #[W, x, m, r])
      d := x
    | Cdna3WaveState.updLds _ x m =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updLds_sgprs) #[W, x, m, r])
      d := x
    | Cdna3WaveState.updScc _ x b =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updScc_sgprs) #[W, x, b, r])
      d := x
    | abiInitWaveState _ abi hbm ka wgX wgY wgZ =>
      if let some h ← natEq? r (mkNatLit 0) then
        let step := mkAppN (mkConst ``abiInitWaveState_sgprs_of_eq_zero) #[W, abi, hbm, ka, wgX, wgY, wgZ, r, h]
        return .done { expr := mkNatLit 0, proof? := ← chainEq prf? step }
      if let some h ← natEq? r (mkNatLit 1) then
        let step := mkAppN (mkConst ``abiInitWaveState_sgprs_of_eq_one) #[W, abi, hbm, ka, wgX, wgY, wgZ, r, h]
        return .done { expr := mkNatLit 0, proof? := ← chainEq prf? step }
      if let some h ← natEq? r (mkNatLit 2) then
        let eqTrue ← mkEq (mkApp (mkConst ``GAbiConfig.enableWgIdX) abi) (mkConst ``Bool.true)
        if let some (some hx) ← decideClosed? eqTrue then
          let step := mkAppN (mkConst ``abiInitWaveState_sgprs_of_eq_two) #[W, abi, hbm, ka, wgX, wgY, wgZ, r, h, hx]
          return .visit { expr := wgX, proof? := ← chainEq prf? step }
      if let some h ← natEq? r (mkNatLit 3) then
        let eqX ← mkEq (mkApp (mkConst ``GAbiConfig.enableWgIdX) abi) (mkConst ``Bool.true)
        let eqY ← mkEq (mkApp (mkConst ``GAbiConfig.enableWgIdY) abi) (mkConst ``Bool.true)
        if let (some (some hx), some (some hy)) := (← decideClosed? eqX, ← decideClosed? eqY) then
          let step := mkAppN (mkConst ``abiInitWaveState_sgprs_of_eq_three) #[W, abi, hbm, ka, wgX, wgY, wgZ, r, h, hx, hy]
          return .visit { expr := wgY, proof? := ← chainEq prf? step }
      break
    | _ => break
  match prf? with
  | none => return .continue
  | some p => return .visit { expr := read d, proof? := some p }

/-- Downward O(1) reader for `(st.vgprs l r)` across canonical state updates and `abiInitWaveState`. -/
meta def reduceVgprsStep (e : Expr) : SimpM Simp.Step := do
  let_expr Cdna3WaveState.vgprs W d0 l r := e | return .continue
  let read x := mkApp4 (mkConst ``Cdna3WaveState.vgprs) W x l r
  let mut d := d0
  let mut prf? : Option Expr := none
  while true do
    match_expr d with
    | Cdna3WaveState.updVgpr _ x reg val =>
      if let some h ← natEq? r reg then
        let step := mkAppN (mkConst ``Cdna3WaveState.updVgpr_vgprs_of_eq) #[W, x, l, r, reg, h, val]
        return .visit { expr := mkApp val l, proof? := ← chainEq prf? step }
      if let some h ← natNe? r reg then
        prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updVgpr_vgprs_of_ne) #[W, x, l, r, reg, h, val])
        d := x
      else
        break
    | Cdna3WaveState.updSgpr _ x reg v =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updSgpr_vgprs) #[W, x, reg, v, l, r])
      d := x
    | Cdna3WaveState.updAgpr _ x reg val =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updAgpr_vgprs) #[W, x, reg, val, l, r])
      d := x
    | Cdna3WaveState.updHbm _ x m =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updHbm_vgprs) #[W, x, m, l, r])
      d := x
    | Cdna3WaveState.updLds _ x m =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updLds_vgprs) #[W, x, m, l, r])
      d := x
    | Cdna3WaveState.updScc _ x b =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updScc_vgprs) #[W, x, b, l, r])
      d := x
    | abiInitWaveState _ abi hbm ka wgX wgY wgZ =>
      if let some h ← natEq? r (mkNatLit 0) then
        let step := mkAppN (mkConst ``abiInitWaveState_vgprs_of_eq_zero) #[W, abi, hbm, ka, wgX, wgY, wgZ, l, r, h]
        return .visit { expr := mkApp2 (mkConst ``Fin.val) W l, proof? := ← chainEq prf? step }
      if let some h ← natNe? r (mkNatLit 0) then
        let step := mkAppN (mkConst ``abiInitWaveState_vgprs_of_ne) #[W, abi, hbm, ka, wgX, wgY, wgZ, l, r, h]
        return .done { expr := mkNatLit 0, proof? := ← chainEq prf? step }
      break
    | _ => break
  match prf? with
  | none => return .continue
  | some p => return .visit { expr := read d, proof? := some p }

/-- Downward O(1) reader for `(st.agprs l r)` across canonical state updates and `abiInitWaveState`. -/
meta def reduceAgprsStep (e : Expr) : SimpM Simp.Step := do
  let_expr Cdna3WaveState.agprs W d0 l r := e | return .continue
  let read x := mkApp4 (mkConst ``Cdna3WaveState.agprs) W x l r
  let mut d := d0
  let mut prf? : Option Expr := none
  while true do
    match_expr d with
    | Cdna3WaveState.updAgpr _ x reg val =>
      if let some h ← natEq? r reg then
        let step := mkAppN (mkConst ``Cdna3WaveState.updAgpr_agprs_of_eq) #[W, x, l, r, reg, h, val]
        return .visit { expr := mkApp val l, proof? := ← chainEq prf? step }
      if let some h ← natNe? r reg then
        prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updAgpr_agprs_of_ne) #[W, x, l, r, reg, h, val])
        d := x
      else
        break
    | Cdna3WaveState.updSgpr _ x reg v =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updSgpr_agprs) #[W, x, reg, v, l, r])
      d := x
    | Cdna3WaveState.updVgpr _ x reg val =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updVgpr_agprs) #[W, x, reg, val, l, r])
      d := x
    | Cdna3WaveState.updHbm _ x m =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updHbm_agprs) #[W, x, m, l, r])
      d := x
    | Cdna3WaveState.updLds _ x m =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updLds_agprs) #[W, x, m, l, r])
      d := x
    | Cdna3WaveState.updScc _ x b =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updScc_agprs) #[W, x, b, l, r])
      d := x
    | abiInitWaveState _ abi hbm ka wgX wgY wgZ =>
      let step := mkAppN (mkConst ``abiInitWaveState_agprs_apply) #[W, abi, hbm, ka, wgX, wgY, wgZ, l, r]
      return .done { expr := mkNatLit 0, proof? := ← chainEq prf? step }
    | _ => break
  match prf? with
  | none => return .continue
  | some p => return .visit { expr := read d, proof? := some p }

/-- Downward O(1) reader for `st.hbm` across canonical state updates and `abiInitWaveState`. -/
meta def reduceHbmStep (e : Expr) : SimpM Simp.Step := do
  let_expr Cdna3WaveState.hbm W d0 := e | return .continue
  let read x := mkApp2 (mkConst ``Cdna3WaveState.hbm) W x
  let mut d := d0
  let mut prf? : Option Expr := none
  while true do
    match_expr d with
    | Cdna3WaveState.updHbm _ x m =>
      let step := mkAppN (mkConst ``Cdna3WaveState.updHbm_hbm) #[W, x, m]
      return .visit { expr := m, proof? := ← chainEq prf? step }
    | Cdna3WaveState.updSgpr _ x r v =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updSgpr_hbm) #[W, x, r, v])
      d := x
    | Cdna3WaveState.updVgpr _ x r val =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updVgpr_hbm) #[W, x, r, val])
      d := x
    | Cdna3WaveState.updAgpr _ x r val =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updAgpr_hbm) #[W, x, r, val])
      d := x
    | Cdna3WaveState.updLds _ x m =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updLds_hbm) #[W, x, m])
      d := x
    | Cdna3WaveState.updScc _ x b =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updScc_hbm) #[W, x, b])
      d := x
    | abiInitWaveState _ abi hbm ka wgX wgY wgZ =>
      let step := mkAppN (mkConst ``abiInitWaveState_hbm) #[W, abi, hbm, ka, wgX, wgY, wgZ]
      return .visit { expr := hbm, proof? := ← chainEq prf? step }
    | _ => break
  match prf? with
  | none => return .continue
  | some p => return .visit { expr := read d, proof? := some p }

/-- Downward O(1) reader for `st.lds` across canonical state updates and `abiInitWaveState`. -/
meta def reduceLdsStep (e : Expr) : SimpM Simp.Step := do
  let_expr Cdna3WaveState.lds W d0 := e | return .continue
  let read x := mkApp2 (mkConst ``Cdna3WaveState.lds) W x
  let mut d := d0
  let mut prf? : Option Expr := none
  while true do
    match_expr d with
    | Cdna3WaveState.updLds _ x m =>
      let step := mkAppN (mkConst ``Cdna3WaveState.updLds_lds) #[W, x, m]
      return .visit { expr := m, proof? := ← chainEq prf? step }
    | Cdna3WaveState.updSgpr _ x r v =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updSgpr_lds) #[W, x, r, v])
      d := x
    | Cdna3WaveState.updVgpr _ x r val =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updVgpr_lds) #[W, x, r, val])
      d := x
    | Cdna3WaveState.updAgpr _ x r val =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updAgpr_lds) #[W, x, r, val])
      d := x
    | Cdna3WaveState.updHbm _ x m =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updHbm_lds) #[W, x, m])
      d := x
    | Cdna3WaveState.updScc _ x b =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updScc_lds) #[W, x, b])
      d := x
    | abiInitWaveState _ abi hbm ka wgX wgY wgZ =>
      let step := mkAppN (mkConst ``abiInitWaveState_lds) #[W, abi, hbm, ka, wgX, wgY, wgZ]
      return .done { expr := Expr.lam `a (mkConst ``Nat) (mkNatLit 0) .default, proof? := ← chainEq prf? step }
    | _ => break
  match prf? with
  | none => return .continue
  | some p => return .visit { expr := read d, proof? := some p }

/-- Downward O(1) reader for `(st.kernarg off)` across canonical state updates and `abiInitWaveState`,
normalizing `off` first so kernarg lookup functions are never duplicated across unsimplified offsets. -/
meta def reduceKernargStep (e : Expr) : SimpM Simp.Step := do
  let .app fn off := e | return .continue
  let_expr Cdna3WaveState.kernarg W d0 := fn | return .continue
  let read x := mkApp (mkApp2 (mkConst ``Cdna3WaveState.kernarg) W x) off
  let mut d := d0
  let mut prf? : Option Expr := none
  while true do
    match_expr d with
    | Cdna3WaveState.updSgpr _ x r v =>
      prf? ← chainEq prf? (mkAppN (mkConst ``updSgpr_kernarg_apply) #[W, x, r, v, off])
      d := x
    | Cdna3WaveState.updVgpr _ x r val =>
      prf? ← chainEq prf? (mkAppN (mkConst ``updVgpr_kernarg_apply) #[W, x, r, val, off])
      d := x
    | Cdna3WaveState.updAgpr _ x r val =>
      prf? ← chainEq prf? (mkAppN (mkConst ``updAgpr_kernarg_apply) #[W, x, r, val, off])
      d := x
    | Cdna3WaveState.updHbm _ x m =>
      prf? ← chainEq prf? (mkAppN (mkConst ``updHbm_kernarg_apply) #[W, x, m, off])
      d := x
    | Cdna3WaveState.updLds _ x m =>
      prf? ← chainEq prf? (mkAppN (mkConst ``updLds_kernarg_apply) #[W, x, m, off])
      d := x
    | Cdna3WaveState.updScc _ x b =>
      prf? ← chainEq prf? (mkAppN (mkConst ``updScc_kernarg_apply) #[W, x, b, off])
      d := x
    | abiInitWaveState _ abi hbm ka wgX wgY wgZ =>
      let offRes ← Simp.simp off
      let hInit := mkAppN (mkConst ``abiInitWaveState_kernarg_apply) #[W, abi, hbm, ka, wgX, wgY, wgZ, off]
      let hFin ← match offRes.proof? with
        | some hoff => mkEqTrans hInit (← mkCongrArg ka hoff)
        | none => pure hInit
      return .visit { expr := mkApp ka offRes.expr, proof? := ← chainEq prf? hFin }
    | _ => break
  match prf? with
  | none => return .continue
  | some p => return .visit { expr := read d, proof? := some p }

/-- Prevent `simp` from traversing inner payload terms of unprojected state update spines. -/
meta def stopStateStep (e : Expr) : SimpM Simp.Step :=
  return .done { expr := e }

/-- Downward O(1) reader for `st.scc` across canonical state updates and `abiInitWaveState`. -/
meta def reduceSccStep (e : Expr) : SimpM Simp.Step := do
  let_expr Cdna3WaveState.scc W d0 := e | return .continue
  let read x := mkApp2 (mkConst ``Cdna3WaveState.scc) W x
  let mut d := d0
  let mut prf? : Option Expr := none
  while true do
    match_expr d with
    | Cdna3WaveState.updScc _ x b =>
      let step := mkAppN (mkConst ``Cdna3WaveState.updScc_scc) #[W, x, b]
      return .done { expr := b, proof? := ← chainEq prf? step }
    | Cdna3WaveState.updSgpr _ x r v =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updSgpr_scc) #[W, x, r, v])
      d := x
    | Cdna3WaveState.updVgpr _ x r val =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updVgpr_scc) #[W, x, r, val])
      d := x
    | Cdna3WaveState.updAgpr _ x r val =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updAgpr_scc) #[W, x, r, val])
      d := x
    | Cdna3WaveState.updHbm _ x m =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updHbm_scc) #[W, x, m])
      d := x
    | Cdna3WaveState.updLds _ x m =>
      prf? ← chainEq prf? (mkAppN (mkConst ``Cdna3WaveState.updLds_scc) #[W, x, m])
      d := x
    | abiInitWaveState _ abi hbm ka wgX wgY wgZ =>
      let step := mkAppN (mkConst ``abiInitWaveState_scc) #[W, abi, hbm, ka, wgX, wgY, wgZ]
      return .done { expr := mkConst ``Bool.false, proof? := ← chainEq prf? step }
    | _ => break
  match prf? with
  | none => return .continue
  | some p => return .visit { expr := read d, proof? := some p }

/-- Downward O(1) `Nat` BEq evaluator `(a == b)` when `a = b` or `a ≠ b` is provable. -/
meta def reduceNatBeqStep (e : Expr) : SimpM Simp.Step := do
  let_expr BEq.beq ty _ a b := e | return .continue
  unless (← whnfR ty).isConstOf ``Nat do return .continue
  if let some h ← natEq? a b then
    return .done { expr := mkConst ``Bool.true, proof? := mkAppN (mkConst ``nat_beq_true_of_eq) #[a, b, h] }
  if let some h ← natNe? a b then
    return .done { expr := mkConst ``Bool.false, proof? := mkAppN (mkConst ``nat_beq_false_of_ne) #[a, b, h] }
  return .continue

end SymbolicExec

simproc ↓ [roof_simps] reduceSgprs (Cdna3WaveState.sgprs _ _) := SymbolicExec.reduceSgprsStep
simproc ↓ [roof_simps] reduceVgprs (Cdna3WaveState.vgprs _ _ _) := SymbolicExec.reduceVgprsStep
simproc ↓ [roof_simps] reduceAgprs (Cdna3WaveState.agprs _ _ _) := SymbolicExec.reduceAgprsStep
simproc ↓ [roof_simps] reduceHbm (Cdna3WaveState.hbm _) := SymbolicExec.reduceHbmStep
simproc ↓ [roof_simps] reduceLds (Cdna3WaveState.lds _) := SymbolicExec.reduceLdsStep
simproc ↓ [roof_simps] reduceKernarg ((Cdna3WaveState.kernarg _) _) := SymbolicExec.reduceKernargStep
simproc ↓ [roof_simps] reduceScc (Cdna3WaveState.scc _) := SymbolicExec.reduceSccStep
simproc ↓ [roof_simps] reduceNatBeq ((_ : Nat) == (_ : Nat)) := SymbolicExec.reduceNatBeqStep
simproc ↓ [roof_simps] stopUpdSgpr (Cdna3WaveState.updSgpr _ _ _) := SymbolicExec.stopStateStep
simproc ↓ [roof_simps] stopUpdVgpr (Cdna3WaveState.updVgpr _ _ _) := SymbolicExec.stopStateStep
simproc ↓ [roof_simps] stopUpdAgpr (Cdna3WaveState.updAgpr _ _ _) := SymbolicExec.stopStateStep
simproc ↓ [roof_simps] stopUpdHbm (Cdna3WaveState.updHbm _ _) := SymbolicExec.stopStateStep
simproc ↓ [roof_simps] stopUpdLds (Cdna3WaveState.updLds _ _) := SymbolicExec.stopStateStep
simproc ↓ [roof_simps] stopUpdScc (Cdna3WaveState.updScc _ _) := SymbolicExec.stopStateStep
simproc ↓ [roof_simps] stopAbiInit (abiInitWaveState _ _ _ _ _ _ _) := SymbolicExec.stopStateStep

namespace SymbolicExec

open Lean Meta Elab Tactic

meta partial def headBetaAll (e : Expr) : Expr :=
  if e.getAppFn.isLambda then headBetaAll e.headBeta else e

meta structure Config where
  ctx : Simp.Context
  simprocs : Simp.SimprocsArray
  simpDischarge : Simp.Discharge
  disch : TSyntax `tactic
  sideGoals : IO.Ref (Array MVarId)
  steps : IO.Ref Nat
  split : Bool

meta def closesWith (tac : TSyntax `tactic) (g : MVarId) : TacticM Bool := do
  let s ← saveState
  try
    if (← evalTacticAt tac g).isEmpty then return true
    s.restore
    return false
  catch _ =>
    s.restore
    return false

meta def simpExpr (cfg : Config) (e : Expr) : MetaM Simp.Result := do
  return (← Lean.Meta.simp e cfg.ctx cfg.simprocs (some cfg.simpDischarge)).1

meta def tryProve (cfg : Config) (prove : MVarId → TacticM Bool) (p : Expr) :
    TacticM (Option Expr × Simp.Result) := do
  let res ← simpExpr cfg p
  if res.expr.isTrue then return (some (← mkOfEqTrue (← res.getProof)), res)
  if res.expr.isFalse then return (none, res)
  let close (h : Expr) : TacticM (Option Expr × Simp.Result) := do
    return (some (← mkEqMPR (← res.getProof) h), res)
  match ← decideClosed? res.expr with
  | some (some h) => return ← close h
  | some none => return (none, res)
  | none => pure ()
  if let some h ← assumption? res.expr then return ← close h
  let g ← mkFreshExprSyntheticOpaqueMVar res.expr
  if ← prove g.mvarId! then return ← close g
  return (none, res)

meta def applyRule (cfg : Config) (g : MVarId) (rule : Name) : MetaM (Array (Name × Expr)) := do
  let c ← mkConstWithFreshMVarLevels rule
  let ty ← inferType c
  let (args, _, concl) ← forallMetaTelescope ty
  unless ← isDefEq concl (← g.getType) do
    throwError "roof_exec: `{rule}` does not apply to goal{indentExpr (← g.getType)}"
  g.assign (mkAppN c args)
  cfg.steps.modify (· + 1)
  let names ← forallTelescope ty fun xs _ => xs.mapM (·.fvarId!.getUserName)
  return names.zip args

meta def evalPremise (cfg : Config) (arg lhs rhs : Expr) : MetaM Unit := do
  let res ← simpExpr cfg lhs
  unless ← isDefEq rhs res.expr do
    throwError "roof_exec: could not evaluate{indentExpr lhs}\nsimplified to{indentExpr res.expr}"
  arg.mvarId!.assign (← res.getProof)

meta def sidePremise (cfg : Config) (tag : Name) (arg : Expr) : TacticM Unit := do
  let ty ← instantiateMVars (← inferType arg)
  let (prf?, res) ← tryProve cfg (closesWith cfg.disch) ty
  match prf? with
  | some prf => arg.mvarId!.assign prf
  | none =>
    let g ← mkFreshExprSyntheticOpaqueMVar res.expr tag
    arg.mvarId!.assign (← mkEqMPR (← res.getProof) g)
    cfg.sideGoals.modify (·.push g.mvarId!)

meta def premiseGoal (arg : Expr) (tag : Name) : MetaM MVarId := do
  let ty ← instantiateMVars (← inferType arg)
  let g ← mkFreshExprSyntheticOpaqueMVar (headBetaAll ty) tag
  arg.mvarId!.assign g
  return g.mvarId!

meta def scalarOpRule? (op : Expr) : MetaM (Option Name) := do
  let op ← whnf op
  match op.getAppFn.constName? with
  | some ``GScalarOp.mov => return some ``RoofWP.letScalar_mov
  | some ``GScalarOp.movk => return some ``RoofWP.letScalar_movk
  | some ``GScalarOp.add => return some ``RoofWP.letScalar_add
  | some ``GScalarOp.sub => return some ``RoofWP.letScalar_sub
  | some ``GScalarOp.mul => return some ``RoofWP.letScalar_mul
  | some ``GScalarOp.shl => return some ``RoofWP.letScalar_shl
  | some ``GScalarOp.addImm => return some ``RoofWP.letScalar_addImm
  | some ``GScalarOp.cmpLt => return some ``RoofWP.letScalar_cmpLt
  | _ => return none

meta def spanKind? (sp : Expr) : MetaM (Option Name) := do
  let sp ← whnf sp
  let kind ← whnf (mkApp (mkConst ``GRegSpan.kind) sp)
  return kind.getAppFn.constName?

meta def widthKind? (w : Expr) : MetaM (Option Name) := do
  let w ← whnf w
  return w.getAppFn.constName?

/-- Dispatch concrete `GStmt` head to its `RoofWP` rule, returning `none` at loops or unsupported ops. -/
meta def stmtRule? (s : Expr) : MetaM (Option Name) := do
  match s.getAppFn.constName? with
  | some ``GStmt.skip => return some ``RoofWP.skip
  | some ``GStmt.comment => return some ``RoofWP.comment
  | some ``GStmt.ctaGrid => return some ``RoofWP.ctaGrid
  | some ``GStmt.call => return some ``RoofWP.call
  | some ``GStmt.seq => return some ``RoofWP.seq
  | some ``GStmt.waitVm => return some ``RoofWP.waitVm
  | some ``GStmt.waitLgkm => return some ``RoofWP.waitLgkm
  | some ``GStmt.waitBoth => return some ``RoofWP.waitBoth
  | some ``GStmt.waitVs => return some ``RoofWP.waitVs
  | some ``GStmt.barrier => return some ``RoofWP.barrier
  | some ``GStmt.sLoad =>
    let cnt ← whnf (s.getArg! 1)
    match ← natValue? cnt with
    | some 1 => return some ``RoofWP.sLoad_x1
    | some 2 => return some ``RoofWP.sLoad_x2
    | some 4 => return some ``RoofWP.sLoad_x4
    | _ => return none
  | some ``GStmt.letScalar =>
    scalarOpRule? (s.getArg! 1)
  | some ``GStmt.valu =>
    match ← spanKind? (s.getArg! 0) with
    | some ``GRegKind.vgpr => return some ``RoofWP.valu_v
    | _ => return none
  | some ``GStmt.valuOp =>
    match ← spanKind? (s.getArg! 0) with
    | some ``GRegKind.vgpr => return some ``RoofWP.valuOp_v
    | _ => return none
  | some ``GStmt.mfma =>
    match ← spanKind? (s.getArg! 0) with
    | some ``GRegKind.agpr => return some ``RoofWP.mfma_a
    | some ``GRegKind.vgpr => return some ``RoofWP.mfma_v
    | _ => return none
  | some ``GStmt.globalLoad =>
    match (← widthKind? (s.getArg! 4), ← spanKind? (s.getArg! 0)) with
    | (some ``GWidth.b32, some ``GRegKind.vgpr) => return some ``RoofWP.globalLoad_b32_v
    | (some ``GWidth.b32, some ``GRegKind.agpr) => return some ``RoofWP.globalLoad_b32_a
    | _ => return none
  | some ``GStmt.globalStore =>
    match (← widthKind? (s.getArg! 4), ← spanKind? (s.getArg! 0)) with
    | (some ``GWidth.b32, some ``GRegKind.vgpr) => return some ``RoofWP.globalStore_b32_v
    | (some ``GWidth.b32, some ``GRegKind.agpr) => return some ``RoofWP.globalStore_b32_a
    | _ => return none
  | some ``GStmt.ldsRead =>
    match (← widthKind? (s.getArg! 3), ← spanKind? (s.getArg! 0)) with
    | (some ``GWidth.b32, some ``GRegKind.vgpr) => return some ``RoofWP.dsRead_b32_v
    | _ => return none
  | some ``GStmt.ldsWrite =>
    match (← widthKind? (s.getArg! 3), ← spanKind? (s.getArg! 1)) with
    | (some ``GWidth.b32, some ``GRegKind.vgpr) => return some ``RoofWP.dsWrite_b32_v
    | _ => return none
  | _ => return none

/-- Ensure register span arguments in `s` expose `⟨kind, base, count⟩` so `isDefEq` matches `RoofWP` rules cleanly. -/
meta def normalizeStmtHead (s : Expr) : MetaM Expr := do
  let s ← whnf s
  match s.getAppFn.constName? with
  | some ``GStmt.valu | some ``GStmt.valuOp | some ``GStmt.mfma | some ``GStmt.wmma
  | some ``GStmt.globalLoad | some ``GStmt.globalStore | some ``GStmt.ldsRead =>
    let args := s.getAppArgs
    let sp0 ← whnf args[0]!
    return mkAppN s.getAppFn (args.set! 0 sp0)
  | some ``GStmt.ldsWrite =>
    let args := s.getAppArgs
    let sp1 ← whnf args[1]!
    return mkAppN s.getAppFn (args.set! 1 sp1)
  | _ => return s

mutual

meta partial def walk (cfg : Config) (g : MVarId) : TacticM (Array MVarId) := g.withContext do
  let tgt := headBetaAll (← instantiateMVars (← g.getType))
  let g ← g.replaceTargetDefEq tgt
  let tgt := tgt.consumeMData
  unless tgt.isAppOfArity ``RoofWP 7 do
    let res ← simpExpr cfg tgt
    if res.expr.isTrue then
      g.assign (← mkOfEqTrue (← res.getProof))
      return #[]
    let g' ← mkFreshExprSyntheticOpaqueMVar res.expr (← g.getTag)
    g.assign (← mkEqMPR (← res.getProof) g')
    if ← closesWith cfg.disch g'.mvarId! then return #[]
    return #[g'.mvarId!]
  let args := tgt.getAppArgs
  let s ← normalizeStmtHead args[4]!
  let g ← g.replaceTargetDefEq (mkAppN tgt.getAppFn (args.set! 4 s))
  match s.getAppFn.constName? with
  | some ``GStmt.predSplit => branch cfg g ``RoofWP.predSplit
  | some ``GStmt.ifScalar => branch cfg g ``RoofWP.ifScalar
  | _ =>
    match ← stmtRule? s with
    | some rule => step cfg g rule
    | none => return #[g]

meta partial def step (cfg : Config) (g : MVarId) (rule : Name) : TacticM (Array MVarId) := do
  let tag ← g.getTag
  let args ← applyRule cfg g rule
  let mut cont := none
  for (n, arg) in args do
    if ← arg.mvarId!.isAssigned then continue
    let ty ← instantiateMVars (← inferType arg)
    unless ← isProp ty do continue
    if n == `h then
      cont := some arg
    else if let some (_, lhs, rhs) := ty.eq? then
      if rhs.hasExprMVar then evalPremise cfg arg lhs rhs else sidePremise cfg n arg
    else
      sidePremise cfg n arg
  let some arg := cont | throwError "roof_exec: `{rule}` has no continuation"
  walk cfg (← premiseGoal arg tag)

meta partial def branch (cfg : Config) (g : MVarId) (rule : Name) : TacticM (Array MVarId) := do
  let tag ← g.getTag
  let saved ← saveState
  let args ← applyRule cfg g rule
  for (n, arg) in args do
    if n == `hc then
      let ty ← instantiateMVars (← inferType arg)
      let some (_, lhs, rhs) := ty.eq? | throwError "roof_exec: unexpected `hc` in `{rule}`"
      evalPremise cfg arg lhs rhs
  let some hpos := args.find? (·.1 == `hpos) |>.map (·.2) | throwError "roof_exec: no `hpos`"
  let some hneg := args.find? (·.1 == `hneg) |>.map (·.2) | throwError "roof_exec: no `hneg`"
  let .forallE _ cond _ _ ← instantiateMVars (← inferType hpos)
    | throwError "roof_exec: unexpected `hpos` type in `{rule}`"
  let take (keep drop : Expr) (contra : Expr → Expr) : TacticM (Array MVarId) := do
    let .forallE _ dom body _ ← instantiateMVars (← inferType keep)
      | throwError "roof_exec: unexpected premise in `{rule}`"
    let .forallE _ ndom nbody _ ← instantiateMVars (← inferType drop)
      | throwError "roof_exec: unexpected premise in `{rule}`"
    drop.mvarId!.assign (← withLocalDeclD `hc ndom fun hc => do
      mkLambdaFVars #[hc] (← mkFalseElim nbody (contra hc)))
    let k ← mkFreshExprSyntheticOpaqueMVar (headBetaAll body) tag
    keep.mvarId!.assign (.lam `hc dom k .default)
    walk cfg k.mvarId!
  match (← tryProve cfg (closesWith cfg.disch) cond).1 with
  | some p => take hpos hneg fun hc => mkApp hc p
  | none =>
    let negCond := (← instantiateMVars (← inferType hneg)).bindingDomain!
    match (← tryProve cfg (closesWith cfg.disch) negCond).1 with
    | some np => take hneg hpos fun hc => mkApp hc np
    | none =>
      unless cfg.split do
        saved.restore
        cfg.steps.modify (· - 1)
        return #[g]
      let (_, gpos) ← (← premiseGoal hpos (tag ++ `pos)).intro `hc
      let (_, gneg) ← (← premiseGoal hneg (tag ++ `neg)).intro `hc
      return (← walk cfg gpos) ++ (← walk cfg gneg)

end

meta def toWP (g : MVarId) : MetaM MVarId := g.withContext do
  let tgt := (headBetaAll (← instantiateMVars (← g.getType))).consumeMData
  if tgt.isAppOfArity ``RoofWP 7 then return g
  let s ← saveState
  try
    let [g'] ← g.apply (← mkConstWithFreshMVarLevels ``RoofWP.to_cfgExec) | failure
    return g'
  catch _ =>
    s.restore
    throwError "roof_exec: expected a `RoofWP` or `∃ stF, Cdna3CfgExec ...` goal, got{indentExpr tgt}"

meta def simpCall (disch : TSyntax ``Lean.Parser.Tactic.tacticSeq) (args : Array Syntax) :
    MacroM (TSyntax `tactic) := do
  let args : Syntax.TSepArray [``Lean.Parser.Tactic.simpStar, ``Lean.Parser.Tactic.simpErase,
    ``Lean.Parser.Tactic.simpLemma] "," := ⟨(Syntax.mkSep args (mkAtom ",")).getArgs⟩
  `(tactic| simp (disch := $disch) only [roof_simps, ↓reduceIte, Nat.reduceAdd, Nat.reduceSub,
    Nat.reduceMul, Nat.reduceDiv, Nat.reduceMod, Nat.reducePow, Nat.reduceLT, Nat.reduceGT,
    Nat.reduceLeDiff, Nat.reduceEqDiff, $args,*])

meta def withSimpContext {α : Type} (disch : TSyntax ``Lean.Parser.Tactic.tacticSeq)
    (args : Array Syntax) (k : Simp.Context → Simp.SimprocsArray → Simp.Discharge → TacticM α) :
    TacticM α := do
  let stx ← liftMacroM <| simpCall disch args
  let { ctx, simprocs, dischargeWrapper, .. } ← mkSimpContext stx (eraseLocal := false)
  dischargeWrapper.with fun tac? =>
    k ctx simprocs (discharge (tac?.getD fun _ => pure none))

meta def dischOf (d? : Option (TSyntax ``Lean.Parser.Tactic.discharger)) :
    MacroM (TSyntax ``Lean.Parser.Tactic.tacticSeq) :=
  match d? with
  | some d => pure ⟨d.raw[3]⟩
  | none => `(Lean.Parser.Tactic.tacticSeq| first | omega | rfl)

end SymbolicExec

/-- `roof_simp [h₁, h₂]` normalizes canonical state reads, register lookups, and address arithmetic
using the pre-indexed `@[roof_simps]` simp set and downward O(1) simprocs. -/
syntax (name := roofSimp) "roof_simp" (Lean.Parser.Tactic.discharger)?
  (" [" (Lean.Parser.Tactic.simpStar <|> Lean.Parser.Tactic.simpErase <|>
    Lean.Parser.Tactic.simpLemma),* "]")? (Lean.Parser.Tactic.location)? : tactic

/-- `roof_exec` symbolically executes straight-line statements and branches of a `RoofWP` (or
`∃ stF, Cdna3CfgExec ...`) goal using O(1) register/memory simprocs, stopping cleanly at
`for_range` and `ping_pong` loops (and at branches when `-split` is passed). -/
syntax (name := roofExec) "roof_exec" Lean.Parser.Tactic.optConfig (Lean.Parser.Tactic.discharger)?
  (" [" (Lean.Parser.Tactic.simpStar <|> Lean.Parser.Tactic.simpErase <|>
    Lean.Parser.Tactic.simpLemma),* "]")? : tactic

open Lean Meta Elab Tactic in
elab_rules : tactic
  | `(tactic| roof_simp $[$d?:discharger]? $[[$args,*]]? $[$loc?:location]?) => do
    let args := args.map (·.getElems.map (·.raw)) |>.getD #[]
    SymbolicExec.withSimpContext (← liftMacroM <| SymbolicExec.dischOf d?) args
      fun ctx simprocs disch =>
        discard <| simpLocation ctx simprocs disch (expandOptLocation (mkOptionalNode loc?))

open Lean Meta Elab Tactic in
elab_rules : tactic
  | `(tactic| roof_exec $cfg:optConfig $[$d?:discharger]? $[[$args,*]]?) => withMainContext do
    let mut split := true
    for item in cfg.raw[0].getArgs do
      match item[0] with
      | `(Lean.Parser.Tactic.negConfigItem| -split) => split := false
      | `(Lean.Parser.Tactic.posConfigItem| +split) => split := true
      | _ => throwErrorAt item "roof_exec: unknown option; only `-split` is supported"
    let userDisch ← liftMacroM <| SymbolicExec.dischOf d?
    let disch ← `(tactic| ($userDisch))
    let args := args.map (·.getElems.map (·.raw)) |>.getD #[]
    SymbolicExec.withSimpContext userDisch args fun ctx simprocs simpDischarge => do
      let sideGoals ← IO.mkRef #[]
      let steps ← IO.mkRef 0
      let cfg : SymbolicExec.Config := { ctx, simprocs, simpDischarge, disch, sideGoals, steps, split }
      let g ← SymbolicExec.toWP (← getMainGoal)
      let mains ← SymbolicExec.walk cfg g
      if (← cfg.steps.get) == 0 then
        let tgt ← instantiateMVars (← g.getType)
        throwError "roof_exec: nothing to execute at{indentExpr tgt}"
      replaceMainGoal (mains ++ (← cfg.sideGoals.get)).toList

end

end RoofLean.Lang
