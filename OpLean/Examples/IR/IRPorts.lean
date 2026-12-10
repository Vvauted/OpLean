/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Examples.IR.IRCatalog

/-!
# Proving math against the IR interpreter: FlashAttention-2 (`OpLean.Examples.IR.IRPorts`)

FlashAttention-2 (`Br = Bc = D = 64`, 4 waves; WMMA, online-softmax row reductions, BF16 LDS
packing, loop-carried accumulator state) is an ordinary IR program. Its math is proved once
against the judgment `HWgMatrixExecWP` (`flashAttn2Rdna3_execWP`, the bit-level online-softmax
recurrence `fa2FinalOut` with the `HwFp` exp / reciprocal model — no claim about real softmax);
`wgEval_complete` + `run_eq_wgEval` transfer it to the reference interpreter `HStmt.run`, and the
ONE theorem `HKernel.compile_sound` lifts it to every in-flight run of the emitted binary.
-/

@[expose] public section

namespace OpLean.Examples.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Examples
open OpLean.Compiler.Language OpLean.Compiler.IR

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

/-- Output address of FlashAttention-2 (`O` = tensor 3, row length 64). -/
abbrev fa2OAddr (L : KLaunch) (r c : Nat) : BitVec 64 :=
  L.ptrs 3 + BitVec.ofNat 64 (4 * ((64 * (L.wgX * (L.u32s 2).toNat + L.wgY) + r) * 64 + c))

set_option maxRecDepth 100000 in
/-- **FlashAttention-2 against the IR interpreter**: under the input layout and bound hypotheses,
the interpreter succeeds, and its final HBM holds the online-softmax recurrence output on the
`64×64` output tile and the initial HBM elsewhere. -/
theorem fa2_run_spec (L : KLaunch) (Qmat Kmat VTmat : Nat → Nat → BitVec 16)
    (hN : (L.u32s 0).toNat = 64 * (L.u32s 2).toNat) (hD : (L.u32s 1).toNat = 64)
    (hInitQ : ∀ r j, r < 64 → 2 * j < 64 →
      L.hbm (L.ptrs 0 + BitVec.ofNat 64 (2 * ((64 * (L.wgX * (L.u32s 2).toNat + L.wgY) + r) * 64 + 2 * j))) =
        packBf16Pair (Qmat (64 * (L.wgX * (L.u32s 2).toNat + L.wgY) + r) (2 * j))
                     (Qmat (64 * (L.wgX * (L.u32s 2).toNat + L.wgY) + r) (2 * j + 1)))
    (hInitK : ∀ kvIdx r j, kvIdx < (L.u32s 2).toNat → r < 64 → 2 * j < 64 →
      L.hbm (L.ptrs 1 + BitVec.ofNat 64 (2 * ((64 * (L.wgX * (L.u32s 2).toNat + kvIdx) + r) * 64 + 2 * j))) =
        packBf16Pair (Kmat (64 * (L.wgX * (L.u32s 2).toNat + kvIdx) + r) (2 * j))
                     (Kmat (64 * (L.wgX * (L.u32s 2).toNat + kvIdx) + r) (2 * j + 1)))
    (hInitVT : ∀ dCol kvIdx j, dCol < 64 → kvIdx < (L.u32s 2).toNat →
        64 * kvIdx ≤ 2 * j → 2 * j < 64 * kvIdx + 64 →
      L.hbm (L.ptrs 2 + BitVec.ofNat 64 (2 * ((64 * L.wgX + dCol) * (64 * (L.u32s 2).toNat) + 2 * j))) =
        packBf16Pair (VTmat (64 * L.wgX + dCol) (2 * j)) (VTmat (64 * L.wgX + dCol) (2 * j + 1)))
    (hBoundQ : 2 * ((64 * (L.wgX * (L.u32s 2).toNat + L.wgY) + 64) * 64 + 64) < 2 ^ 32)
    (hBoundK : 2 * ((64 * (L.wgX * (L.u32s 2).toNat + (L.u32s 2).toNat) + 64) * 64 + 64) < 2 ^ 32)
    (hBoundVT : 2 * ((64 * L.wgX + 64) * (64 * (L.u32s 2).toNat) + (64 * (L.u32s 2).toNat + 16)) < 2 ^ 32)
    (hBoundO : 4 * ((64 * (L.wgX * (L.u32s 2).toNat + L.wgY) + 64) * 64 + 64) < 2 ^ 32) :
    (flashAttn2Rdna3HK.body.run flashAttn2Rdna3HK 4 (initOf flashAttn2Rdna3HK 4 L)).isSome = true ∧
    ∀ h, Spec flashAttn2Rdna3HK 4 L h →
      (∀ r c : Nat, r < 64 → c < 64 →
        h (fa2OAddr L r c) = fa2FinalOut Qmat Kmat VTmat (L.u32s 3) L.wgX L.wgY (L.u32s 2).toNat r c) ∧
      (∀ a : BitVec 64, (∀ r c : Nat, r < 64 → c < 64 → fa2OAddr L r c ≠ a) → h a = L.hbm a) := by
  have hWP := flashAttn2Rdna3_execWP L.ptrs L.u32s L.hbm L.wgX L.wgY Qmat Kmat VTmat hN hD
    hInitQ hInitK hInitVT hBoundQ hBoundK hBoundVT hBoundO
  obtain ⟨m, hm, hQ⟩ := wgEval_complete hWP
  have hfr := (classify_matWg flashAttn2Rdna3_ir_classify).2
  have hrun : flashAttn2Rdna3HK.body.run flashAttn2Rdna3HK 4 (initOf flashAttn2Rdna3HK 4 L) =
      some ((initOf flashAttn2Rdna3HK 4 L).ofMat m) := by
    rw [run_eq_wgEval flashAttn2Rdna3HK 2 _ hfr]
    exact congrArg (Option.map _) hm
  refine ⟨by rw [hrun]; rfl, fun h ⟨t, ht, hh⟩ => ?_⟩
  rw [hrun] at ht
  cases ht
  subst hh
  exact hQ

/-- **FlashAttention-2 end to end through the ONE theorem**: from every `AbiLaunchAgree` hardware
launch state, every complete in-flight run of the emitted `gfx1100` binary writes the
online-softmax recurrence output on the output tile and leaves the rest of HBM unchanged (and a
run exists, no deadlock, ELF certificate — the other conjuncts of `HKernel.compile_sound`). -/
theorem fa2_endToEnd_via_IR (L : KLaunch) (Qmat Kmat VTmat : Nat → Nat → BitVec 16)
    (hka : HKernelKernargMatches flashAttn2Rdna3HK L.ptrs L.u32s L.kernarg)
    (hN : (L.u32s 0).toNat = 64 * (L.u32s 2).toNat) (hD : (L.u32s 1).toNat = 64)
    (hInitQ : ∀ r j, r < 64 → 2 * j < 64 →
      L.hbm (L.ptrs 0 + BitVec.ofNat 64 (2 * ((64 * (L.wgX * (L.u32s 2).toNat + L.wgY) + r) * 64 + 2 * j))) =
        packBf16Pair (Qmat (64 * (L.wgX * (L.u32s 2).toNat + L.wgY) + r) (2 * j))
                     (Qmat (64 * (L.wgX * (L.u32s 2).toNat + L.wgY) + r) (2 * j + 1)))
    (hInitK : ∀ kvIdx r j, kvIdx < (L.u32s 2).toNat → r < 64 → 2 * j < 64 →
      L.hbm (L.ptrs 1 + BitVec.ofNat 64 (2 * ((64 * (L.wgX * (L.u32s 2).toNat + kvIdx) + r) * 64 + 2 * j))) =
        packBf16Pair (Kmat (64 * (L.wgX * (L.u32s 2).toNat + kvIdx) + r) (2 * j))
                     (Kmat (64 * (L.wgX * (L.u32s 2).toNat + kvIdx) + r) (2 * j + 1)))
    (hInitVT : ∀ dCol kvIdx j, dCol < 64 → kvIdx < (L.u32s 2).toNat →
        64 * kvIdx ≤ 2 * j → 2 * j < 64 * kvIdx + 64 →
      L.hbm (L.ptrs 2 + BitVec.ofNat 64 (2 * ((64 * L.wgX + dCol) * (64 * (L.u32s 2).toNat) + 2 * j))) =
        packBf16Pair (VTmat (64 * L.wgX + dCol) (2 * j)) (VTmat (64 * L.wgX + dCol) (2 * j + 1)))
    (hBoundQ : 2 * ((64 * (L.wgX * (L.u32s 2).toNat + L.wgY) + 64) * 64 + 64) < 2 ^ 32)
    (hBoundK : 2 * ((64 * (L.wgX * (L.u32s 2).toNat + (L.u32s 2).toNat) + 64) * 64 + 64) < 2 ^ 32)
    (hBoundVT : 2 * ((64 * L.wgX + 64) * (64 * (L.u32s 2).toNat) + (64 * (L.u32s 2).toNat + 16)) < 2 ^ 32)
    (hBoundO : 4 * ((64 * (L.wgX * (L.u32s 2).toNat + L.wgY) + 64) * 64 + 64) < 2 ^ 32)
    (stLaunch : BvWorkgroupState 4 32)
    (hLaunch : AbiLaunchAgree flashAttn2Rdna3Verified.emitted.userSgprPad
      flashAttn2Rdna3Verified.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    ∀ stF : BvWorkgroupState 4 32, InflightFtRun flashAttn2Rdna3Verified.emitted stLaunch stF →
      (∀ r c : Nat, r < 64 → c < 64 →
        stF.hbm (fa2OAddr L r c) = fa2FinalOut Qmat Kmat VTmat (L.u32s 3) L.wgX L.wgY (L.u32s 2).toNat r c) ∧
      (∀ a : BitVec 64, (∀ r c : Nat, r < 64 → c < 64 → fa2OAddr L r c ≠ a) → stF.hbm a = L.hbm a) := by
  obtain ⟨hSome, hMath⟩ := fa2_run_spec L Qmat Kmat VTmat hN hD hInitQ hInitK hInitVT
    hBoundQ hBoundK hBoundVT hBoundO
  have hL : LaunchOk flashAttn2Rdna3HK 4 L := by
    unfold LaunchOk
    refine ⟨hka, hSome, ?_⟩
    rw [flashAttn2Rdna3_ir_classify]
    exact fa2_storeBounds L.u32s L.wgX L.wgY hN hD hBoundO
  have h := HKernel.compile_sound flashAttn2Rdna3HK 4 flashAttn2Rdna3Verified ByteArray.empty
    flashAttn2Rdna3_ir_compile flashAttn2Rdna3_ir_gates L hL stLaunch hLaunch
  exact fun stF hRun => hMath _ (h.1 stF hRun)

end OpLean.Examples.IR
