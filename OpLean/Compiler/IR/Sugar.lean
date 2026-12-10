/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.Theorem
public import OpLean.Compiler.IR.ScalarComplete

/-!
# Stage-1 shapes as sugar over the IR (`OpLean.Compiler.IR.Sugar`)

The stage-1 `tileWg` spec (the store log of the symbolic evaluator `symStep`) is a consequence of
the IR spec: for every `symStep`-accepted multi-wave program, the reference interpreter succeeds
and its final HBM satisfies the `symStep` store log (`tileWg_spec_of_irSpec`, via
`symStep_wg_sound` and `run_complete_wg`). Combined with `HKernel.compile_sound` this re-derives
the stage-1 `tileWg` end-to-end statement through the single IR theorem
(`tileWg_inflightSound_via_IR`).
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Auto OpLean.Compiler.Language

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

/-- The `symStep` store log of a multi-wave scalar program is a theorem about `HStmt.run`. -/
theorem tileWg_spec_of_irSpec (hk : HKernel) (n : Nat) (L : KLaunch) (aF : Auto.WState)
    (hSym : symStep true hk.body {} = some aF)
    (hB : 4 * (L.wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32) :
    (hk.body.run hk (n + 2) (initOf hk (n + 2) L)).isSome = true ∧
    ∀ h, Spec hk (n + 2) L h →
      StoresWg (n + 2) 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) aF.outs h := by
  have hE := symStep_wg_sound (n + 2) 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) hk hk.body {} aF
    hSym _ _ (initAbsWg (n + 2) 32 L.hbm L.ptrs L.u32s L.wgX) (fun _ h => h.2.2.2.2)
  obtain ⟨t', hr, hQ, _⟩ := run_complete_wg hk n hk.body _ _ hE (initOf hk (n + 2) L) rfl hB
  refine ⟨by rw [hr]; rfl, fun h ⟨t, ht, hh⟩ => ?_⟩
  rw [hr] at ht
  cases ht
  subst hh
  exact hQ

/-- **Stage-1 `tileWg` statement re-derived through the single IR theorem.** -/
theorem tileWg_inflightSound_via_IR (hk : HKernel) (n : Nat) (vk : VerifiedKernel)
    (noteBytes : ByteArray) (hVk : vk.kernel = lowerHKernel hk) (hG : Gates hk (n + 2))
    (aF : Auto.WState) (hSym : symStep true hk.body {} = some aF) (L : KLaunch)
    (hka : HKernelKernargMatches hk L.ptrs L.u32s L.kernarg)
    (hc : classify hk (n + 2) = some .scalarWg)
    (hB : 4 * (L.wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk (n + 2) L.ptrs L.wgX)
    (stLaunch : BvWorkgroupState (n + 2) 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound (n + 2) vk noteBytes stLaunch
      (fun h => StoresWg (n + 2) 32 (initEnv L.hbm L.ptrs L.u32s L.wgX) aF.outs h) := by
  obtain ⟨hSome, hMath⟩ := tileWg_spec_of_irSpec hk n L aF hSym hB
  have hL : LaunchOk hk (n + 2) L := by
    unfold LaunchOk
    refine ⟨hka, hSome, ?_⟩
    rw [hc]
    exact ⟨hB, hSep⟩
  exact InflightSound.mono (HKernel.compile_sound hk (n + 2) vk noteBytes hVk hG L hL stLaunch
    hLaunch) hMath

end OpLean.Compiler.IR
