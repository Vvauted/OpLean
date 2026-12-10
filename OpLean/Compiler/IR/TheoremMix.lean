/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.TheoremWg
public import OpLean.Compiler.IR.PhaseRace

/-!
# The compositional compiler theorem of the IR (`OpLean.Compiler.IR.TheoremMix`)

`HKernel.compile_sound_mix`: for every multi-wave IR program (`NW = n + 2`) passing the decidable
gates `GatesMix` and every launch meeting `LaunchOkMix`, every complete free-running in-flight run
of the emitted binary ends in the HBM computed by the reference interpreter `HStmt.run`
(`IR.Spec`); a run exists; no deadlock; ELF certificate (`InflightSound`).

* **Semantics: compositional, no fragment dispatch.** ONE machine relation `TMatchesBv`, ONE
  induction over `HStmt` (`lowerHStmt_sim`) for arbitrary mixtures of scalar leaves (`loadTile`,
  `storeTile`, `tileMap`, `tileReduce`) and matrix leaves (`tileZero`, matrix HBM tiles, LDS
  staging, `tileMapElem`, `tileRowReduce16`, `tilePackBf16ToSmem`, WMMA) under `seq`, `parGrid`,
  `condBranch`, `forLoop`, `pipelinedLoop` (`MixKernelOk`), lifted to the whole kernel by
  `lowerHKernel_mix_bvWgGStmtWP`.
* **Race freedom: transitional (A5), from existing checks only** (`MixRace`), each used ONLY to
  produce a race certificate of the lock-step trace, never for the semantics:
  1. `laneAsyncCheck` (scalar / butterfly class, whole body), or
  2. `wgMatFragment` + `KernelAst.MatrixGate` (`HKernel.inflightCheck` or `cfgAsyncCheckG` +
     `crossCheck`; cooperative-matrix class, whole body, hoisted or not), the certificate being
     transported to the lock-step trace by determinism (`LockTraceCert.transfer`), or
  3. `phaseRaceCheck`: the two class analyses composed along barrier-separated phases
     (`lockTraceCert_of_phases`) — this is what admits genuinely mixed programs.
  The unified race gate (M4) replaces `MixRace` later.
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false

/-- **Transitional race gate (A5)**: an existing class check on the whole body, or the
composition of the two class analyses along barrier-separated phases. -/
def MixRace (hk : HKernel) (NW : Nat) : Prop :=
  (hk.laneAsyncCheck NW = true ∧ hasScalarLeaf hk.body = true ∧
    (lowerHKernel hk).inflightCheck NW 32 = true) ∨
  (wgMatFragment hk.body = true ∧ KernelAst.MatrixGate hk NW) ∨
  (phaseRaceCheck hk NW = true ∧ (lowerHKernel hk).inflightCheck NW 32 = true)

/-- **Decidable gates** of the compositional theorem: well-formedness of the (mixed) program,
def-use check of the compiled code, and the transitional race gate. -/
def GatesMix (hk : HKernel) (NW : Nat) : Prop :=
  MixKernelOk hk NW = true ∧ progDefUseOk (compileKernel (lowerHKernel hk)) = true ∧ MixRace hk NW

section Defs

variable [OpLean.Lang.HwFp]

/-- **Launch preconditions** (runtime facts of the launch): kernarg layout, the interpreter does
not fail (decidable by running it), the 32-bit lane-address bound when there are scalar leaves,
separation of the scalar output windows (vacuous without `storeTile`), and the matrix store bounds
(vacuous without `storeMatrixTile`). -/
def LaunchOkMix (hk : HKernel) (NW : Nat) (L : KLaunch) : Prop :=
  HKernelKernargMatches hk L.ptrs L.u32s L.kernarg ∧
  (hk.body.run hk NW (initOf hk NW L)).isSome = true ∧
  (hasScalarLeaf hk.body = true → 4 * (L.wgX * (NW * 32) + NW * 32) < 2 ^ 32) ∧
  LaneWindowsSeparated hk NW L.ptrs L.wgX ∧
  HStoreBoundsOk NW hk.body.storeSites L.u32s L.wgX L.wgY

end Defs

section Sound

variable [OpLean.Lang.HwFp]

/-- **The compositional compiler theorem of the IR** (multi-wave). -/
theorem _root_.OpLean.High.HKernel.compile_sound_mix (hk : HKernel) (n : Nat) (vk : VerifiedKernel)
    (noteBytes : ByteArray) (hVk : vk.kernel = lowerHKernel hk) (hG : GatesMix hk (n + 2))
    (L : KLaunch) (hL : LaunchOkMix hk (n + 2) L) (stLaunch : BvWorkgroupState (n + 2) 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound (n + 2) vk noteBytes stLaunch (Spec hk (n + 2) L) := by
  obtain ⟨hK, hDU0, hR⟩ := hG
  obtain ⟨hka, hS, hBd, hSep, hSB⟩ := hL
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.1 hS
  have hDU : vk.defUseOk = true := by
    show progDefUseOk (compileKernel vk.kernel) = true
    rw [hVk]; exact hDU0
  have hB : sOkOf hk (n + 2) = true →
      4 * (L.wgX * ((n + 2) * 32) + (n + 2) * 32) < 2 ^ 32 := fun h => by
    simp only [sOkOf, Bool.and_eq_true] at h
    exact hBd h.2
  have hWP := lowerHKernel_mix_bvWgGStmtWP hk n hK L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY
    L.wgZ hB t ht
  have hI0 : (lowerHKernel hk).inflightCheck (n + 2) 32 = true := by
    rcases hR with ⟨_, _, hI⟩ | ⟨_, hI | ⟨hC, hW, hT, hX⟩⟩ | ⟨_, hI⟩
    · exact hI
    · exact HKernel.inflightCheck_gkernel hI
    · exact HKernel.cfgAsyncCheckG_gkernelInflightCheck hC hW hT hX
    · exact hI
  have hI : vk.kernel.inflightCheck (n + 2) 32 = true := by rw [hVk]; exact hI0
  have hCert : LockTraceCert (lowerHKernel hk)
      (abiInitBvWorkgroupState (n + 2) 32 (buildAbiConfig hk) L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ))
      (fun bv => TMatchesBv hk (n + 2) t bv) := by
    rcases hR with ⟨hC, hSL, _⟩ | ⟨hfr, hM⟩ | ⟨hP, _⟩
    · exact lockTraceCert_of_scalar_wp hC L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY L.wgZ
        (hBd hSL) hSep hWP
    · have ht' := ht
      rw [run_eq_wgEval hk n hk.body hfr, Option.map_eq_some_iff] at ht'
      obtain ⟨m, hm, _⟩ := ht'
      have hE := wgEval_sound hk (n + 2) _ _ _ hm
      rcases hM with hIc | ⟨hA, _, _, _⟩
      · exact LockTraceCert.transfer (by omega) (lockTraceCert_of_asyncCheck
          (HKernel.cfgAsyncCheck_sound (HKernel.inflightCheck_sound hIc).1).1
          L.ptrs L.u32s L.wgX L.wgY hSB L.kernarg hka L.hbm L.wgZ hE) hWP
      · have hA' : hk.asyncCheckG (n + 2) = true := by
          unfold HKernel.cfgAsyncCheckG at hA
          simp only [Bool.and_eq_true] at hA
          exact hA.1.1
        exact LockTraceCert.transfer (by omega) (lockTraceCert_of_asyncCheckG hA' L.ptrs L.u32s L.wgX L.wgY
          hSB L.kernarg hka
          L.hbm L.wgZ hE) hWP
    · exact lockTraceCert_of_phases hk n hK hP L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY L.wgZ
        ⟨hBd, hSep, hSB⟩ t ht hWP
  exact inflightSound_of_lockTraceCert hk (n + 2) vk noteBytes hVk hI hDU L _ _
    (fun bv hm => ⟨t, ht, hm.hbm_eq⟩) hCert stLaunch hLaunch

end Sound

end OpLean.Compiler.IR
