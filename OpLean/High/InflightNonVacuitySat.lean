/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.InflightNonVacuity
import Lean

/-!
# Satisfiable Hypotheses for the 58-Kernel `vk.emitted` Non-Vacuity Theorems
(`OpLean.High.InflightNonVacuitySat`)

`sat_of% thm` is the existential closure of `nonvac_of% thm` over the data and hypotheses (the
`[HwFp]` instance stays universally quantified); `sat_ref_of% thm` is the same at the reference
floating-point instance `refFp` (used for the 6 integer-WMMA kernels whose hypotheses include
`WmmaIntExact HwFp.wmmaDot`, which holds for `refFp` by `refFp_wmmaIntExact`). For every catalogue
kernel (and the `pack_bf16` element specification) a concrete instance of the hypotheses is given
(kernel arguments via `mkHKernarg`, zero / constant matrices, small concrete sizes), so the
hypotheses of each functional theorem are satisfiable and a complete in-flight run of `vk.emitted`
satisfying the postcondition exists for that instance. `Gfx1100EmittedInflightSatisfiable` packages
them, proved by `oplean_gfx1100_emitted_inflight_satisfiable`.
-/

@[expose] public section

set_option linter.concreteInstances false

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

/-- Canonical kernel-argument buffer of an `HKernel` for given pointers and scalar parameters:
8 bytes per tensor pointer (low, high dword), then one dword per `u32` parameter. -/
def mkHKernarg (hk : HKernel) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) :
    Nat → BitVec 32 := fun n =>
  if n < 8 * hk.tensors.length then
    if n % 8 < 4 then (bvSplitPtr64 (ptrs (n / 8))).1 else (bvSplitPtr64 (ptrs (n / 8))).2
  else u32s ((n - 8 * hk.tensors.length) / 4)

theorem mkHKernarg_matches (hk : HKernel) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) :
    HKernelKernargMatches hk ptrs u32s (mkHKernarg hk ptrs u32s) := by
  refine ⟨fun idx hidx => ⟨?_, ?_⟩, fun j _ => ?_⟩
  · have h1 : 8 * idx < 8 * hk.tensors.length := by omega
    have h2 : 8 * idx % 8 < 4 := by omega
    have h3 : 8 * idx / 8 = idx := by omega
    simp only [mkHKernarg, h1, h2, h3, ↓reduceIte]
  · have h1 : 8 * idx + 4 < 8 * hk.tensors.length := by omega
    have h2 : ¬ (8 * idx + 4) % 8 < 4 := by omega
    have h3 : (8 * idx + 4) / 8 = idx := by omega
    simp only [mkHKernarg, h1, h2, h3, ↓reduceIte]
  · have h1 : ¬ 8 * hk.tensors.length + 4 * j < 8 * hk.tensors.length := by omega
    have h3 : (8 * hk.tensors.length + 4 * j - 8 * hk.tensors.length) / 4 = j := by omega
    simp only [mkHKernarg, h1, h3, ↓reduceIte]

open Lean Meta Elab Term in
private meta def satOf (n : Name) (ref : Bool) : TermElabM Expr := do
  let c ← getConstInfo n
  forallTelescopeReducing c.type fun xs bd => do
    let mut idx : Option Nat := none
    for i in [0:xs.size] do
      let t ← inferType xs[i]!
      if t.getAppFn.isConstOf ``OpLean.Lang.InflightFtRun then idx := some i
    let some i := idx | throwError "sat_of%: no `InflightFtRun` hypothesis in {n}"
    let hRunTy ← inferType xs[i]!
    let stF := hRunTy.appArg!
    let some j := xs.findIdx? (· == stF) | throwError "sat_of%: bad final state"
    unless j + 1 == i do throwError "sat_of%: binders between the final state and the run"
    let inner ← mkForallFVars (xs.extract (i + 1) xs.size) bd
    let conj ← mkAppM ``And #[hRunTy, inner]
    let mut e ← mkAppM ``Exists #[← mkLambdaFVars #[stF] conj]
    let pre := xs.extract 0 j
    let mut start := 0
    if pre.size > 0 then
      let t0 ← inferType pre[0]!
      if t0.isConstOf ``OpLean.Lang.HwFp then start := 1
    for k in (List.range (pre.size - start)).reverse do
      e ← mkAppM ``Exists #[← mkLambdaFVars #[pre[start + k]!] e]
    if start == 1 then
      if ref then
        return e.replaceFVar pre[0]! (mkConst ``OpLean.Lang.refFp)
      else
        mkForallFVars #[pre[0]!] e
    else return e

open Lean Elab Term in
/-- `sat_of% thm`: existential closure of `nonvac_of% thm` (the `[HwFp]` instance stays `∀`). -/
elab "sat_of% " id:ident : term => do satOf (← resolveGlobalConstNoOverload id) false

open Lean Elab Term in
/-- `sat_ref_of% thm`: existential closure of `nonvac_of% thm` at the instance `refFp`. -/
elab "sat_ref_of% " id:ident : term => do satOf (← resolveGlobalConstNoOverload id) true

theorem foldl_keep_nat {α : Type _} (l : List α) (a : Nat) :
    List.foldl (fun (s : Nat) (_ : α) => s) a l = a := by
  induction l generalizing a with
  | nil => rfl
  | cons _ _ ih => exact ih a

/-- Closes the concrete side conditions of the satisfiability witnesses. -/
macro "nv_sat_solve" : tactic => `(tactic| first
  | exact mkHKernarg_matches _ _ _
  | exact refFp_wmmaIntExact
  | (intros; exact Eq.refl _)
  | (unfold LaneWindowsSeparated; intros; exact Or.inl rfl)
  | (intro h; exact absurd h (by decide))
  | (intros; simp [foldl_keep_nat]; done)
  | decide
  | (intros; dsimp only; decide)
  | (intros; dsimp only at *; omega))

end OpLean.High

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Examples OpLean.High.Suite OpLean.High.Auto

/-- Satisfiable instance of the hypotheses of `gemm128Ablation2x4Hoisted1Deep_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem gemm128Ablation2x4Hoisted1Deep_emitted_inflight_sat :
    sat_of% gemm128Ablation2x4Hoisted1Deep_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg gemm128Ablation2x4Hoisted1DeepHK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    gemm128Ablation2x4Hoisted1Deep_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 128) (mkHKernarg gemm128Ablation2x4Hoisted1DeepHK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `multiWaveWmmaGemm128FastRdna3_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem multiWaveWmmaGemm128FastRdna3_emitted_inflight_sat :
    sat_of% multiWaveWmmaGemm128FastRdna3_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg multiWaveWmmaGemm128FastRdna3HK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    multiWaveWmmaGemm128FastRdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 128) (mkHKernarg multiWaveWmmaGemm128FastRdna3HK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem multiWaveWmmaGemm128ReluRdna3_emitted_inflight_sat :
    sat_of% multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg multiWaveWmmaGemm128ReluRdna3HK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    multiWaveWmmaGemm128ReluRdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 128) (mkHKernarg multiWaveWmmaGemm128ReluRdna3HK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_sat :
    sat_of% multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg multiWaveWmmaGemm128ScaleRdna3HK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 128) (mkHKernarg multiWaveWmmaGemm128ScaleRdna3HK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_sat :
    sat_of% multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg multiWaveWmmaGemm128BiasAddRdna3HK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 128) (mkHKernarg multiWaveWmmaGemm128BiasAddRdna3HK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_sat :
    sat_of% multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg multiWaveWmmaGemm128ScaleReluRdna3HK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 128) (mkHKernarg multiWaveWmmaGemm128ScaleReluRdna3HK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `multiWaveWmmaGemm128AffineRdna3_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem multiWaveWmmaGemm128AffineRdna3_emitted_inflight_sat :
    sat_of% multiWaveWmmaGemm128AffineRdna3_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg multiWaveWmmaGemm128AffineRdna3HK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    multiWaveWmmaGemm128AffineRdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 128) (mkHKernarg multiWaveWmmaGemm128AffineRdna3HK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_sat :
    sat_of% multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg multiWaveWmmaGemm128AffineReluRdna3HK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 128) (mkHKernarg multiWaveWmmaGemm128AffineReluRdna3HK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_sat :
    sat_of% multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg multiWaveWmmaGemm128Exp2Rdna3HK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 128) (mkHKernarg multiWaveWmmaGemm128Exp2Rdna3HK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `multiWaveWmmaGemm128SquareRdna3_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem multiWaveWmmaGemm128SquareRdna3_emitted_inflight_sat :
    sat_of% multiWaveWmmaGemm128SquareRdna3_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg multiWaveWmmaGemm128SquareRdna3HK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    multiWaveWmmaGemm128SquareRdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 128) (mkHKernarg multiWaveWmmaGemm128SquareRdna3HK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_sat :
    sat_of% multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg multiWaveWmmaGemm128ClampLowRdna3HK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 128) (mkHKernarg multiWaveWmmaGemm128ClampLowRdna3HK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `multiWaveWmmaGemm64Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem multiWaveWmmaGemm64Rdna3_emitted_inflight_sat :
    sat_ref_of% multiWaveWmmaGemm64Rdna3_emitted_inflight_refines_hbm := by
  exact ⟨(fun _ => 0), (fun _ => 64), (mkHKernarg multiWaveWmmaGemm64Rdna3HK (fun _ => 0) (fun _ => 64)), (by nv_sat_solve), (fun _ => packBf16Pair (natToBf16Bits 0) (natToBf16Bits 0)), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    @multiWaveWmmaGemm64Rdna3_emitted_inflight_nonvacuous OpLean.Lang.refFp (fun _ => 0) (fun _ => 64) (mkHKernarg multiWaveWmmaGemm64Rdna3HK (fun _ => 0) (fun _ => 64)) (by nv_sat_solve) (fun _ => packBf16Pair (natToBf16Bits 0) (natToBf16Bits 0)) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `multiWaveWmmaGemm128Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem multiWaveWmmaGemm128Rdna3_emitted_inflight_sat :
    sat_ref_of% multiWaveWmmaGemm128Rdna3_emitted_inflight_refines_hbm := by
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg multiWaveWmmaGemm128Rdna3HK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair (natToBf16Bits 0) (natToBf16Bits 0)), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    @multiWaveWmmaGemm128Rdna3_emitted_inflight_nonvacuous OpLean.Lang.refFp (fun _ => 0) (fun _ => 128) (mkHKernarg multiWaveWmmaGemm128Rdna3HK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair (natToBf16Bits 0) (natToBf16Bits 0)) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `gemm128Ablation2x4Unhoisted_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem gemm128Ablation2x4Unhoisted_emitted_inflight_sat :
    sat_of% gemm128Ablation2x4Unhoisted_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 128), (mkHKernarg gemm128Ablation2x4UnhoistedHK (fun _ => 0) (fun _ => 128)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    gemm128Ablation2x4Unhoisted_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 128) (mkHKernarg gemm128Ablation2x4UnhoistedHK (fun _ => 0) (fun _ => 128)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `flashAttn2Rdna3_emitted_inflight_refines_hbm_bv` (with its in-flight run). -/
theorem flashAttn2Rdna3_emitted_inflight_sat :
    sat_of% flashAttn2Rdna3_emitted_inflight_refines_hbm_bv := by
  intro _
  exact ⟨(fun _ => 0), (fun i => if i = 2 then 1 else 64), (mkHKernarg flashAttn2Rdna3HK (fun _ => 0) (fun i => if i = 2 then 1 else 64)), (by nv_sat_solve), (fun _ => packBf16Pair 0 0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    flashAttn2Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun i => if i = 2 then 1 else 64) (mkHKernarg flashAttn2Rdna3HK (fun _ => 0) (fun i => if i = 2 then 1 else 64)) (by nv_sat_solve) (fun _ => packBf16Pair 0 0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `doubleBufWmmaGemmRdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem doubleBufWmmaGemmRdna3_emitted_inflight_sat :
    sat_ref_of% doubleBufWmmaGemmRdna3_emitted_inflight_refines_hbm := by
  exact ⟨(fun _ => 0), (fun _ => 16), (mkHKernarg doubleBufWmmaGemmRdna3HK (fun _ => 0) (fun _ => 16)), (by nv_sat_solve), (fun _ => packBf16Pair (natToBf16Bits 0) (natToBf16Bits 0)), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    @doubleBufWmmaGemmRdna3_emitted_inflight_nonvacuous OpLean.Lang.refFp (fun _ => 0) (fun _ => 16) (mkHKernarg doubleBufWmmaGemmRdna3HK (fun _ => 0) (fun _ => 16)) (by nv_sat_solve) (fun _ => packBf16Pair (natToBf16Bits 0) (natToBf16Bits 0)) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `predicatedTailReduceRdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem predicatedTailReduceRdna3_emitted_inflight_sat :
    sat_of% predicatedTailReduceRdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 32), (mkHKernarg predicatedTailReduceRdna3HK (fun _ => 0) (fun _ => 32)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (fun _ => 0), (by nv_sat_solve), (by nv_sat_solve),
    predicatedTailReduceRdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 32) (mkHKernarg predicatedTailReduceRdna3HK (fun _ => 0) (fun _ => 32)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (fun _ => 0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `dualPathReduceRdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem dualPathReduceRdna3_emitted_inflight_sat :
    sat_of% dualPathReduceRdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 32), (mkHKernarg dualPathReduceRdna3HK (fun _ => 0) (fun _ => 32)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve),
    dualPathReduceRdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 32) (mkHKernarg dualPathReduceRdna3HK (fun _ => 0) (fun _ => 32)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem expSumNorm32Fp32Rdna3_emitted_inflight_sat :
    sat_of% expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 32), (mkHKernarg expSumNorm32Fp32Rdna3HK (fun _ => 0) (fun _ => 32)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve),
    expSumNorm32Fp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 32) (mkHKernarg expSumNorm32Fp32Rdna3HK (fun _ => 0) (fun _ => 32)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `tailVecAddU32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem tailVecAddU32Rdna3_emitted_inflight_sat :
    sat_of% tailVecAddU32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 32), (mkHKernarg tailVecAddU32Rdna3HK (fun _ => 0) (fun _ => 32)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve),
    tailVecAddU32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 32) (mkHKernarg tailVecAddU32Rdna3HK (fun _ => 0) (fun _ => 32)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem tailFmaAxpyFp32Rdna3_emitted_inflight_sat :
    sat_of% tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 32), (mkHKernarg tailFmaAxpyFp32Rdna3HK (fun _ => 0) (fun _ => 32)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve),
    tailFmaAxpyFp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 32) (mkHKernarg tailFmaAxpyFp32Rdna3HK (fun _ => 0) (fun _ => 32)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem tailBiasReluFp32Rdna3_emitted_inflight_sat :
    sat_of% tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 32), (mkHKernarg tailBiasReluFp32Rdna3HK (fun _ => 0) (fun _ => 32)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve),
    tailBiasReluFp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 32) (mkHKernarg tailBiasReluFp32Rdna3HK (fun _ => 0) (fun _ => 32)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `tailDotReduceU32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem tailDotReduceU32Rdna3_emitted_inflight_sat :
    sat_of% tailDotReduceU32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 32), (mkHKernarg tailDotReduceU32Rdna3HK (fun _ => 0) (fun _ => 32)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve),
    tailDotReduceU32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 32) (mkHKernarg tailDotReduceU32Rdna3HK (fun _ => 0) (fun _ => 32)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `condAddOrMulU32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem condAddOrMulU32Rdna3_emitted_inflight_sat :
    sat_of% condAddOrMulU32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 32), (mkHKernarg condAddOrMulU32Rdna3HK (fun _ => 0) (fun _ => 32)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve),
    condAddOrMulU32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 32) (mkHKernarg condAddOrMulU32Rdna3HK (fun _ => 0) (fun _ => 32)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `condFaddOrFsubFp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem condFaddOrFsubFp32Rdna3_emitted_inflight_sat :
    sat_of% condFaddOrFsubFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 32), (mkHKernarg condFaddOrFsubFp32Rdna3HK (fun _ => 0) (fun _ => 32)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve),
    condFaddOrFsubFp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 32) (mkHKernarg condFaddOrFsubFp32Rdna3HK (fun _ => 0) (fun _ => 32)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `condFmaOrFmulFp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem condFmaOrFmulFp32Rdna3_emitted_inflight_sat :
    sat_of% condFmaOrFmulFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 32), (mkHKernarg condFmaOrFmulFp32Rdna3HK (fun _ => 0) (fun _ => 32)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve),
    condFmaOrFmulFp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 32) (mkHKernarg condFmaOrFmulFp32Rdna3HK (fun _ => 0) (fun _ => 32)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `condReluOrPassFp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem condReluOrPassFp32Rdna3_emitted_inflight_sat :
    sat_of% condReluOrPassFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 32), (mkHKernarg condReluOrPassFp32Rdna3HK (fun _ => 0) (fun _ => 32)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve),
    condReluOrPassFp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 32) (mkHKernarg condReluOrPassFp32Rdna3HK (fun _ => 0) (fun _ => 32)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve)⟩

end OpLean.High

namespace OpLean.High.Examples

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Examples OpLean.High.Suite OpLean.High.Auto

/-- Satisfiable instance of the hypotheses of `multiWaveFmaReduceRdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem multiWaveFmaReduceRdna3_emitted_inflight_sat :
    sat_of% multiWaveFmaReduceRdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg multiWaveFmaReduceRdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => natToF32Bits 0), (fun _ => 0), (fun _ => 0), (fun _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    multiWaveFmaReduceRdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg multiWaveFmaReduceRdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => natToF32Bits 0) (fun _ => 0) (fun _ => 0) (fun _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

end OpLean.High.Examples

namespace OpLean.High.Suite

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Examples OpLean.High.Suite OpLean.High.Auto

/-- Satisfiable instance of the hypotheses of `expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem expSumNorm64Wg2Fp32Rdna3_emitted_inflight_sat :
    sat_of% expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg expSumNorm64Wg2Fp32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    expSumNorm64Wg2Fp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg expSumNorm64Wg2Fp32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem expSumNorm128Wg4Fp32Rdna3_emitted_inflight_sat :
    sat_of% expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg expSumNorm128Wg4Fp32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    expSumNorm128Wg4Fp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg expSumNorm128Wg4Fp32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_sat :
    sat_of% rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg rmsVarNorm64Wg2Fp32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg rmsVarNorm64Wg2Fp32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_sat :
    sat_of% rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg rmsVarNorm128Wg4Fp32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg rmsVarNorm128Wg4Fp32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem layerNormCore64Wg2Fp32Rdna3_emitted_inflight_sat :
    sat_of% layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg layerNormCore64Wg2Fp32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    layerNormCore64Wg2Fp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg layerNormCore64Wg2Fp32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_sat :
    sat_of% residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg residualRmsVarNorm64Wg2Fp32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg residualRmsVarNorm64Wg2Fp32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_sat :
    sat_of% l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg l2EnergyNorm256Wg8Fp32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg l2EnergyNorm256Wg8Fp32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem wg2WaveAddU32Rdna3_emitted_inflight_sat :
    sat_of% wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg wg2WaveAddU32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    wg2WaveAddU32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg wg2WaveAddU32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem wg4WaveBiasReluFp32Rdna3_emitted_inflight_sat :
    sat_of% wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg wg4WaveBiasReluFp32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    wg4WaveBiasReluFp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg wg4WaveBiasReluFp32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem wg8WaveAxpyFp32Rdna3_emitted_inflight_sat :
    sat_of% wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg wg8WaveAxpyFp32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    wg8WaveAxpyFp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg wg8WaveAxpyFp32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `wg2WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem wg2WaveSumReduceU32Rdna3_emitted_inflight_sat :
    sat_of% wg2WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg wg2WaveSumReduceU32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    wg2WaveSumReduceU32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg wg2WaveSumReduceU32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `wg4WaveDotReduceU32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem wg4WaveDotReduceU32Rdna3_emitted_inflight_sat :
    sat_of% wg4WaveDotReduceU32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg wg4WaveDotReduceU32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    wg4WaveDotReduceU32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg wg4WaveDotReduceU32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `wg4WaveCondReduceU32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem wg4WaveCondReduceU32Rdna3_emitted_inflight_sat :
    sat_of% wg4WaveCondReduceU32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg wg4WaveCondReduceU32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    wg4WaveCondReduceU32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg wg4WaveCondReduceU32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `wg8WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem wg8WaveSumReduceU32Rdna3_emitted_inflight_sat :
    sat_of% wg8WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg wg8WaveSumReduceU32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    wg8WaveSumReduceU32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg wg8WaveSumReduceU32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_sat :
    sat_of% wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 1), (mkHKernarg wg8WaveCondDotOrSumFp32Rdna3HK (fun _ => 0) (fun _ => 1)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve),
    wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 1) (mkHKernarg wg8WaveCondDotOrSumFp32Rdna3HK (fun _ => 0) (fun _ => 1)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve)⟩

end OpLean.High.Suite

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Examples OpLean.High.Suite OpLean.High.Auto

/-- Satisfiable instance of the hypotheses of `allReduceRdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem allReduceRdna3_emitted_inflight_sat :
    sat_of% allReduceRdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(0), (0), (0), (0), (1), (32), (0), (0), (0), (by nv_sat_solve), (fun _ => 0),
    allReduceRdna3_emitted_inflight_nonvacuous (0) (0) (0) (0) (1) (32) (0) (0) (0) (by nv_sat_solve) (fun _ => 0)⟩

/-- Satisfiable instance of the hypotheses of `swizzledTransposeRdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem swizzledTransposeRdna3_emitted_inflight_sat :
    sat_of% swizzledTransposeRdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(1), (1), (0), (0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (fun _ => 0),
    swizzledTransposeRdna3_emitted_inflight_nonvacuous (1) (1) (0) (0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (fun _ => 0)⟩

/-- Satisfiable instance of the hypotheses of `wmmaGemmRdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem wmmaGemmRdna3_emitted_inflight_sat :
    sat_ref_of% wmmaGemmRdna3_emitted_inflight_refines_hbm := by
  exact ⟨(0), (0), (0), (0), (0), (0), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (fun _ => packBf16Pair (natToBf16Bits 0) (natToBf16Bits 0)), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    @wmmaGemmRdna3_emitted_inflight_nonvacuous OpLean.Lang.refFp (0) (0) (0) (0) (0) (0) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (fun _ => packBf16Pair (natToBf16Bits 0) (natToBf16Bits 0)) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `tiledWmmaGemmRdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem tiledWmmaGemmRdna3_emitted_inflight_sat :
    sat_ref_of% tiledWmmaGemmRdna3_emitted_inflight_refines_hbm := by
  exact ⟨(1), (1), (0), (0), (0), (0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (fun _ => packBf16Pair (natToBf16Bits 0) (natToBf16Bits 0)), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    @tiledWmmaGemmRdna3_emitted_inflight_nonvacuous OpLean.Lang.refFp (1) (1) (0) (0) (0) (0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (fun _ => packBf16Pair (natToBf16Bits 0) (natToBf16Bits 0)) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `fusedFmaReduceRdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem fusedFmaReduceRdna3_emitted_inflight_sat :
    sat_of% fusedFmaReduceRdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(1), (0), (0), (0), (0), (0), (1), (0), (0), (by nv_sat_solve), (by nv_sat_solve), (fun _ => 0), (fun _ => 0), (fun _ => 0), (fun _ => natToF32Bits 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    fusedFmaReduceRdna3_emitted_inflight_nonvacuous (1) (0) (0) (0) (0) (0) (1) (0) (0) (by nv_sat_solve) (by nv_sat_solve) (fun _ => 0) (fun _ => 0) (fun _ => 0) (fun _ => natToF32Bits 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `swizzledTranspose64Rdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem swizzledTranspose64Rdna3_emitted_inflight_sat :
    sat_of% swizzledTranspose64Rdna3_emitted_inflight_refines_hbm := by
  intro _
  exact ⟨(1), (1), (0), (0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (fun _ => 0),
    swizzledTranspose64Rdna3_emitted_inflight_nonvacuous (1) (1) (0) (0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (fun _ => 0)⟩

/-- Satisfiable instance of the hypotheses of `industrialWmmaGemmRdna3_emitted_inflight_refines_hbm` (with its in-flight run). -/
theorem industrialWmmaGemmRdna3_emitted_inflight_sat :
    sat_ref_of% industrialWmmaGemmRdna3_emitted_inflight_refines_hbm := by
  exact ⟨(1), (1), (0), (0), (0), (0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (fun _ _ => 0), (fun _ _ => 0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve), (fun _ => packBf16Pair (natToBf16Bits 0) (natToBf16Bits 0)), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    @industrialWmmaGemmRdna3_emitted_inflight_nonvacuous OpLean.Lang.refFp (1) (1) (0) (0) (0) (0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (fun _ _ => 0) (fun _ _ => 0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve) (fun _ => packBf16Pair (natToBf16Bits 0) (natToBf16Bits 0)) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

end OpLean.High

namespace OpLean.Llm

open OpLean OpLean.Lang OpLean.AMDGPU OpLean.High

/-- Satisfiable instance of the hypotheses of `packBf16_emitted_inflight_functional` (with its in-flight run). -/
theorem packBf16_emitted_inflight_sat :
    sat_of% packBf16_emitted_inflight_functional := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 0), (mkHKernarg packBf16LK.shell (fun _ => 0) (fun _ => 0)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0),
    packBf16_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 0) (mkHKernarg packBf16LK.shell (fun _ => 0) (fun _ => 0)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0)⟩

/-- Satisfiable instance of the hypotheses of `packBf16_emitted_inflight_spec` (with its in-flight run). -/
theorem packBf16_spec_emitted_inflight_sat :
    sat_of% packBf16_emitted_inflight_spec := by
  intro _
  exact ⟨(fun _ => 0), (fun i => if i = 4 then 0x7FFF#32 else if i = 5 then 0x07060302#32 else 0), (mkHKernarg packBf16LK.shell (fun _ => 0) (fun i => if i = 4 then 0x7FFF#32 else if i = 5 then 0x07060302#32 else 0)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0), (by nv_sat_solve), (by nv_sat_solve), (by nv_sat_solve),
    packBf16_emitted_inflight_spec_nonvacuous (fun _ => 0) (fun i => if i = 4 then 0x7FFF#32 else if i = 5 then 0x07060302#32 else 0) (mkHKernarg packBf16LK.shell (fun _ => 0) (fun i => if i = 4 then 0x7FFF#32 else if i = 5 then 0x07060302#32 else 0)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0) (by nv_sat_solve) (by nv_sat_solve) (by nv_sat_solve)⟩

/-- Satisfiable instance of the hypotheses of `swiglu_emitted_inflight_functional` (with its in-flight run). -/
theorem swiglu_emitted_inflight_sat :
    sat_of% swiglu_emitted_inflight_functional := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 0), (mkHKernarg swigluLK.shell (fun _ => 0) (fun _ => 0)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0),
    swiglu_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 0) (mkHKernarg swigluLK.shell (fun _ => 0) (fun _ => 0)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0)⟩

/-- Satisfiable instance of the hypotheses of `rope_emitted_inflight_functional` (with its in-flight run). -/
theorem rope_emitted_inflight_sat :
    sat_of% rope_emitted_inflight_functional := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 0), (mkHKernarg ropeLK.shell (fun _ => 0) (fun _ => 0)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0),
    rope_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 0) (mkHKernarg ropeLK.shell (fun _ => 0) (fun _ => 0)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0)⟩

/-- Satisfiable instance of the hypotheses of `resRmsNormC2_emitted_inflight_functional` (with its in-flight run). -/
theorem resRmsNormC2_emitted_inflight_sat :
    sat_of% resRmsNormC2_emitted_inflight_functional := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 0), (mkHKernarg (resRmsNormLK 2).shell (fun _ => 0) (fun _ => 0)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0),
    resRmsNormC2_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 0) (mkHKernarg (resRmsNormLK 2).shell (fun _ => 0) (fun _ => 0)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0)⟩

/-- Satisfiable instance of the hypotheses of `resRmsNormC10_emitted_inflight_functional` (with its in-flight run). -/
theorem resRmsNormC10_emitted_inflight_sat :
    sat_of% resRmsNormC10_emitted_inflight_functional := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 0), (mkHKernarg (resRmsNormLK 10).shell (fun _ => 0) (fun _ => 0)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0),
    resRmsNormC10_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 0) (mkHKernarg (resRmsNormLK 10).shell (fun _ => 0) (fun _ => 0)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0)⟩

/-- Satisfiable instance of the hypotheses of `causalSoftmaxC2_emitted_inflight_functional` (with its in-flight run). -/
theorem causalSoftmaxC2_emitted_inflight_sat :
    sat_of% causalSoftmaxC2_emitted_inflight_functional := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 0), (mkHKernarg (causalSoftmaxLK 2).shell (fun _ => 0) (fun _ => 0)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0),
    causalSoftmaxC2_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 0) (mkHKernarg (causalSoftmaxLK 2).shell (fun _ => 0) (fun _ => 0)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0)⟩

/-- Satisfiable instance of the hypotheses of `causalSoftmaxC4_emitted_inflight_functional` (with its in-flight run). -/
theorem causalSoftmaxC4_emitted_inflight_sat :
    sat_of% causalSoftmaxC4_emitted_inflight_functional := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 0), (mkHKernarg (causalSoftmaxLK 4).shell (fun _ => 0) (fun _ => 0)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0),
    causalSoftmaxC4_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 0) (mkHKernarg (causalSoftmaxLK 4).shell (fun _ => 0) (fun _ => 0)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0)⟩

/-- Satisfiable instance of the hypotheses of `causalSoftmaxC8_emitted_inflight_functional` (with its in-flight run). -/
theorem causalSoftmaxC8_emitted_inflight_sat :
    sat_of% causalSoftmaxC8_emitted_inflight_functional := by
  intro _
  exact ⟨(fun _ => 0), (fun _ => 0), (mkHKernarg (causalSoftmaxLK 8).shell (fun _ => 0) (fun _ => 0)), (by nv_sat_solve), (fun _ => 0), (0), (0), (0),
    causalSoftmaxC8_emitted_inflight_nonvacuous (fun _ => 0) (fun _ => 0) (mkHKernarg (causalSoftmaxLK 8).shell (fun _ => 0) (fun _ => 0)) (by nv_sat_solve) (fun _ => 0) (0) (0) (0)⟩

end OpLean.Llm

namespace OpLean.High

/-- For every one of the 58 catalogue kernels (and the `pack_bf16` element specification), a
concrete instance of the functional theorem's hypotheses together with a complete
`InflightFtRun vk.emitted` run satisfying its postcondition. -/
structure Gfx1100EmittedInflightSatisfiable : Prop where
  h01_gemm128Ablation2x4Hoisted1Deep : sat_of% OpLean.High.gemm128Ablation2x4Hoisted1Deep_emitted_inflight_refines_hbm_bv
  h02_multiWaveWmmaGemm128FastRdna3 : sat_of% OpLean.High.multiWaveWmmaGemm128FastRdna3_emitted_inflight_refines_hbm_bv
  h03_multiWaveWmmaGemm128ReluRdna3 : sat_of% OpLean.High.multiWaveWmmaGemm128ReluRdna3_emitted_inflight_refines_hbm_bv
  h04_multiWaveWmmaGemm128ScaleRdna3 : sat_of% OpLean.High.multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_refines_hbm_bv
  h05_multiWaveWmmaGemm128BiasAddRdna3 : sat_of% OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_refines_hbm_bv
  h06_multiWaveWmmaGemm128ScaleReluRdna3 : sat_of% OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_refines_hbm_bv
  h07_multiWaveWmmaGemm128AffineRdna3 : sat_of% OpLean.High.multiWaveWmmaGemm128AffineRdna3_emitted_inflight_refines_hbm_bv
  h08_multiWaveWmmaGemm128AffineReluRdna3 : sat_of% OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_refines_hbm_bv
  h09_multiWaveWmmaGemm128Exp2Rdna3 : sat_of% OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_refines_hbm_bv
  h10_multiWaveWmmaGemm128SquareRdna3 : sat_of% OpLean.High.multiWaveWmmaGemm128SquareRdna3_emitted_inflight_refines_hbm_bv
  h11_multiWaveWmmaGemm128ClampLowRdna3 : sat_of% OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_refines_hbm_bv
  mu01_multiWaveWmmaGemm64Rdna3 : sat_ref_of% OpLean.High.multiWaveWmmaGemm64Rdna3_emitted_inflight_refines_hbm
  mu02_multiWaveWmmaGemm128Rdna3 : sat_ref_of% OpLean.High.multiWaveWmmaGemm128Rdna3_emitted_inflight_refines_hbm
  mu03_gemm128Ablation2x4Unhoisted : sat_of% OpLean.High.gemm128Ablation2x4Unhoisted_emitted_inflight_refines_hbm_bv
  fa01_flashAttn2Rdna3 : sat_of% OpLean.High.flashAttn2Rdna3_emitted_inflight_refines_hbm_bv
  w01_doubleBufWmmaGemmRdna3 : sat_ref_of% OpLean.High.doubleBufWmmaGemmRdna3_emitted_inflight_refines_hbm
  w02_predicatedTailReduceRdna3 : sat_of% OpLean.High.predicatedTailReduceRdna3_emitted_inflight_refines_hbm
  w03_dualPathReduceRdna3 : sat_of% OpLean.High.dualPathReduceRdna3_emitted_inflight_refines_hbm
  w04_expSumNorm32Fp32Rdna3 : sat_of% OpLean.High.expSumNorm32Fp32Rdna3_emitted_inflight_refines_hbm
  w05_tailVecAddU32Rdna3 : sat_of% OpLean.High.tailVecAddU32Rdna3_emitted_inflight_refines_hbm
  w06_tailFmaAxpyFp32Rdna3 : sat_of% OpLean.High.tailFmaAxpyFp32Rdna3_emitted_inflight_refines_hbm
  w07_tailBiasReluFp32Rdna3 : sat_of% OpLean.High.tailBiasReluFp32Rdna3_emitted_inflight_refines_hbm
  w08_tailDotReduceU32Rdna3 : sat_of% OpLean.High.tailDotReduceU32Rdna3_emitted_inflight_refines_hbm
  w09_condAddOrMulU32Rdna3 : sat_of% OpLean.High.condAddOrMulU32Rdna3_emitted_inflight_refines_hbm
  w10_condFaddOrFsubFp32Rdna3 : sat_of% OpLean.High.condFaddOrFsubFp32Rdna3_emitted_inflight_refines_hbm
  w11_condFmaOrFmulFp32Rdna3 : sat_of% OpLean.High.condFmaOrFmulFp32Rdna3_emitted_inflight_refines_hbm
  w12_condReluOrPassFp32Rdna3 : sat_of% OpLean.High.condReluOrPassFp32Rdna3_emitted_inflight_refines_hbm
  s01_multiWaveFmaReduceRdna3 : sat_of% OpLean.High.Examples.multiWaveFmaReduceRdna3_emitted_inflight_refines_hbm
  s02_expSumNorm64Wg2Fp32Rdna3 : sat_of% OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s03_expSumNorm128Wg4Fp32Rdna3 : sat_of% OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm
  s04_rmsVarNorm64Wg2Fp32Rdna3 : sat_of% OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s05_rmsVarNorm128Wg4Fp32Rdna3 : sat_of% OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_refines_hbm
  s06_layerNormCore64Wg2Fp32Rdna3 : sat_of% OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s07_residualRmsVarNorm64Wg2Fp32Rdna3 : sat_of% OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_refines_hbm
  s08_l2EnergyNorm256Wg8Fp32Rdna3 : sat_of% OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_refines_hbm
  s09_wg2WaveAddU32Rdna3 : sat_of% OpLean.High.Suite.wg2WaveAddU32Rdna3_emitted_inflight_refines_hbm
  s10_wg4WaveBiasReluFp32Rdna3 : sat_of% OpLean.High.Suite.wg4WaveBiasReluFp32Rdna3_emitted_inflight_refines_hbm
  s11_wg8WaveAxpyFp32Rdna3 : sat_of% OpLean.High.Suite.wg8WaveAxpyFp32Rdna3_emitted_inflight_refines_hbm
  s12_wg2WaveSumReduceU32Rdna3 : sat_of% OpLean.High.Suite.wg2WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm
  s13_wg4WaveDotReduceU32Rdna3 : sat_of% OpLean.High.Suite.wg4WaveDotReduceU32Rdna3_emitted_inflight_refines_hbm
  s14_wg4WaveCondReduceU32Rdna3 : sat_of% OpLean.High.Suite.wg4WaveCondReduceU32Rdna3_emitted_inflight_refines_hbm
  s15_wg8WaveSumReduceU32Rdna3 : sat_of% OpLean.High.Suite.wg8WaveSumReduceU32Rdna3_emitted_inflight_refines_hbm
  s16_wg8WaveCondDotOrSumFp32Rdna3 : sat_of% OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_refines_hbm
  lw01_allReduceRdna3 : sat_of% OpLean.High.allReduceRdna3_emitted_inflight_refines_hbm
  lw02_swizzledTransposeRdna3 : sat_of% OpLean.High.swizzledTransposeRdna3_emitted_inflight_refines_hbm
  lw03_wmmaGemmRdna3 : sat_ref_of% OpLean.High.wmmaGemmRdna3_emitted_inflight_refines_hbm
  lw04_tiledWmmaGemmRdna3 : sat_ref_of% OpLean.High.tiledWmmaGemmRdna3_emitted_inflight_refines_hbm
  lm01_fusedFmaReduceRdna3 : sat_of% OpLean.High.fusedFmaReduceRdna3_emitted_inflight_refines_hbm
  lm02_swizzledTranspose64Rdna3 : sat_of% OpLean.High.swizzledTranspose64Rdna3_emitted_inflight_refines_hbm
  lm03_industrialWmmaGemmRdna3 : sat_ref_of% OpLean.High.industrialWmmaGemmRdna3_emitted_inflight_refines_hbm
  llm01_packBf16 : sat_of% OpLean.Llm.packBf16_emitted_inflight_functional
  llm01_packBf16_spec : sat_of% OpLean.Llm.packBf16_emitted_inflight_spec
  llm02_swiglu : sat_of% OpLean.Llm.swiglu_emitted_inflight_functional
  llm03_rope : sat_of% OpLean.Llm.rope_emitted_inflight_functional
  llm04_resRmsNormC2 : sat_of% OpLean.Llm.resRmsNormC2_emitted_inflight_functional
  llm05_resRmsNormC10 : sat_of% OpLean.Llm.resRmsNormC10_emitted_inflight_functional
  llm06_causalSoftmaxC2 : sat_of% OpLean.Llm.causalSoftmaxC2_emitted_inflight_functional
  llm07_causalSoftmaxC4 : sat_of% OpLean.Llm.causalSoftmaxC4_emitted_inflight_functional
  llm08_causalSoftmaxC8 : sat_of% OpLean.Llm.causalSoftmaxC8_emitted_inflight_functional

/-- **Concrete satisfiability of the hypotheses of all 58 `vk.emitted` in-flight theorems.** -/
theorem oplean_gfx1100_emitted_inflight_satisfiable : Gfx1100EmittedInflightSatisfiable where
  h01_gemm128Ablation2x4Hoisted1Deep := @OpLean.High.gemm128Ablation2x4Hoisted1Deep_emitted_inflight_sat
  h02_multiWaveWmmaGemm128FastRdna3 := @OpLean.High.multiWaveWmmaGemm128FastRdna3_emitted_inflight_sat
  h03_multiWaveWmmaGemm128ReluRdna3 := @OpLean.High.multiWaveWmmaGemm128ReluRdna3_emitted_inflight_sat
  h04_multiWaveWmmaGemm128ScaleRdna3 := @OpLean.High.multiWaveWmmaGemm128ScaleRdna3_emitted_inflight_sat
  h05_multiWaveWmmaGemm128BiasAddRdna3 := @OpLean.High.multiWaveWmmaGemm128BiasAddRdna3_emitted_inflight_sat
  h06_multiWaveWmmaGemm128ScaleReluRdna3 := @OpLean.High.multiWaveWmmaGemm128ScaleReluRdna3_emitted_inflight_sat
  h07_multiWaveWmmaGemm128AffineRdna3 := @OpLean.High.multiWaveWmmaGemm128AffineRdna3_emitted_inflight_sat
  h08_multiWaveWmmaGemm128AffineReluRdna3 := @OpLean.High.multiWaveWmmaGemm128AffineReluRdna3_emitted_inflight_sat
  h09_multiWaveWmmaGemm128Exp2Rdna3 := @OpLean.High.multiWaveWmmaGemm128Exp2Rdna3_emitted_inflight_sat
  h10_multiWaveWmmaGemm128SquareRdna3 := @OpLean.High.multiWaveWmmaGemm128SquareRdna3_emitted_inflight_sat
  h11_multiWaveWmmaGemm128ClampLowRdna3 := @OpLean.High.multiWaveWmmaGemm128ClampLowRdna3_emitted_inflight_sat
  mu01_multiWaveWmmaGemm64Rdna3 := @OpLean.High.multiWaveWmmaGemm64Rdna3_emitted_inflight_sat
  mu02_multiWaveWmmaGemm128Rdna3 := @OpLean.High.multiWaveWmmaGemm128Rdna3_emitted_inflight_sat
  mu03_gemm128Ablation2x4Unhoisted := @OpLean.High.gemm128Ablation2x4Unhoisted_emitted_inflight_sat
  fa01_flashAttn2Rdna3 := @OpLean.High.flashAttn2Rdna3_emitted_inflight_sat
  w01_doubleBufWmmaGemmRdna3 := @OpLean.High.doubleBufWmmaGemmRdna3_emitted_inflight_sat
  w02_predicatedTailReduceRdna3 := @OpLean.High.predicatedTailReduceRdna3_emitted_inflight_sat
  w03_dualPathReduceRdna3 := @OpLean.High.dualPathReduceRdna3_emitted_inflight_sat
  w04_expSumNorm32Fp32Rdna3 := @OpLean.High.expSumNorm32Fp32Rdna3_emitted_inflight_sat
  w05_tailVecAddU32Rdna3 := @OpLean.High.tailVecAddU32Rdna3_emitted_inflight_sat
  w06_tailFmaAxpyFp32Rdna3 := @OpLean.High.tailFmaAxpyFp32Rdna3_emitted_inflight_sat
  w07_tailBiasReluFp32Rdna3 := @OpLean.High.tailBiasReluFp32Rdna3_emitted_inflight_sat
  w08_tailDotReduceU32Rdna3 := @OpLean.High.tailDotReduceU32Rdna3_emitted_inflight_sat
  w09_condAddOrMulU32Rdna3 := @OpLean.High.condAddOrMulU32Rdna3_emitted_inflight_sat
  w10_condFaddOrFsubFp32Rdna3 := @OpLean.High.condFaddOrFsubFp32Rdna3_emitted_inflight_sat
  w11_condFmaOrFmulFp32Rdna3 := @OpLean.High.condFmaOrFmulFp32Rdna3_emitted_inflight_sat
  w12_condReluOrPassFp32Rdna3 := @OpLean.High.condReluOrPassFp32Rdna3_emitted_inflight_sat
  s01_multiWaveFmaReduceRdna3 := @OpLean.High.Examples.multiWaveFmaReduceRdna3_emitted_inflight_sat
  s02_expSumNorm64Wg2Fp32Rdna3 := @OpLean.High.Suite.expSumNorm64Wg2Fp32Rdna3_emitted_inflight_sat
  s03_expSumNorm128Wg4Fp32Rdna3 := @OpLean.High.Suite.expSumNorm128Wg4Fp32Rdna3_emitted_inflight_sat
  s04_rmsVarNorm64Wg2Fp32Rdna3 := @OpLean.High.Suite.rmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_sat
  s05_rmsVarNorm128Wg4Fp32Rdna3 := @OpLean.High.Suite.rmsVarNorm128Wg4Fp32Rdna3_emitted_inflight_sat
  s06_layerNormCore64Wg2Fp32Rdna3 := @OpLean.High.Suite.layerNormCore64Wg2Fp32Rdna3_emitted_inflight_sat
  s07_residualRmsVarNorm64Wg2Fp32Rdna3 := @OpLean.High.Suite.residualRmsVarNorm64Wg2Fp32Rdna3_emitted_inflight_sat
  s08_l2EnergyNorm256Wg8Fp32Rdna3 := @OpLean.High.Suite.l2EnergyNorm256Wg8Fp32Rdna3_emitted_inflight_sat
  s09_wg2WaveAddU32Rdna3 := @OpLean.High.Suite.wg2WaveAddU32Rdna3_emitted_inflight_sat
  s10_wg4WaveBiasReluFp32Rdna3 := @OpLean.High.Suite.wg4WaveBiasReluFp32Rdna3_emitted_inflight_sat
  s11_wg8WaveAxpyFp32Rdna3 := @OpLean.High.Suite.wg8WaveAxpyFp32Rdna3_emitted_inflight_sat
  s12_wg2WaveSumReduceU32Rdna3 := @OpLean.High.Suite.wg2WaveSumReduceU32Rdna3_emitted_inflight_sat
  s13_wg4WaveDotReduceU32Rdna3 := @OpLean.High.Suite.wg4WaveDotReduceU32Rdna3_emitted_inflight_sat
  s14_wg4WaveCondReduceU32Rdna3 := @OpLean.High.Suite.wg4WaveCondReduceU32Rdna3_emitted_inflight_sat
  s15_wg8WaveSumReduceU32Rdna3 := @OpLean.High.Suite.wg8WaveSumReduceU32Rdna3_emitted_inflight_sat
  s16_wg8WaveCondDotOrSumFp32Rdna3 := @OpLean.High.Suite.wg8WaveCondDotOrSumFp32Rdna3_emitted_inflight_sat
  lw01_allReduceRdna3 := @OpLean.High.allReduceRdna3_emitted_inflight_sat
  lw02_swizzledTransposeRdna3 := @OpLean.High.swizzledTransposeRdna3_emitted_inflight_sat
  lw03_wmmaGemmRdna3 := @OpLean.High.wmmaGemmRdna3_emitted_inflight_sat
  lw04_tiledWmmaGemmRdna3 := @OpLean.High.tiledWmmaGemmRdna3_emitted_inflight_sat
  lm01_fusedFmaReduceRdna3 := @OpLean.High.fusedFmaReduceRdna3_emitted_inflight_sat
  lm02_swizzledTranspose64Rdna3 := @OpLean.High.swizzledTranspose64Rdna3_emitted_inflight_sat
  lm03_industrialWmmaGemmRdna3 := @OpLean.High.industrialWmmaGemmRdna3_emitted_inflight_sat
  llm01_packBf16 := @OpLean.Llm.packBf16_emitted_inflight_sat
  llm01_packBf16_spec := @OpLean.Llm.packBf16_spec_emitted_inflight_sat
  llm02_swiglu := @OpLean.Llm.swiglu_emitted_inflight_sat
  llm03_rope := @OpLean.Llm.rope_emitted_inflight_sat
  llm04_resRmsNormC2 := @OpLean.Llm.resRmsNormC2_emitted_inflight_sat
  llm05_resRmsNormC10 := @OpLean.Llm.resRmsNormC10_emitted_inflight_sat
  llm06_causalSoftmaxC2 := @OpLean.Llm.causalSoftmaxC2_emitted_inflight_sat
  llm07_causalSoftmaxC4 := @OpLean.Llm.causalSoftmaxC4_emitted_inflight_sat
  llm08_causalSoftmaxC8 := @OpLean.Llm.causalSoftmaxC8_emitted_inflight_sat

end OpLean.High
