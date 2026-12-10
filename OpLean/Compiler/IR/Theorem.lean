/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.IR.ScalarWave
public import OpLean.Compiler.Language.Unified

/-!
# The single compiler theorem of the IR (`OpLean.Compiler.IR.Theorem`)

`HKernel.compile_sound`: for every `HStmt` kernel `hk` run with `NW` waves, every
`VerifiedKernel` built from `lowerHKernel hk` that passes the decidable gates `IR.Gates hk NW`,
every launch `L` meeting `IR.LaunchOk hk NW L` and every hardware launch state agreeing with the
ABI: every complete free-running in-flight run of `vk.emitted` ends with the HBM computed by the
reference interpreter `hk.body.run hk NW` (`IR.Spec`); a run exists; the machine never deadlocks;
the ELF certificate holds.

Proof architecture (step 1, "fragment dispatch"): the gates contain a static classifier of the
body into one of the four fragments certified by the existing judgments; on each fragment the
interpreter agrees with the judgment (`run_eq_wgEval`, `run_eq_waveEval`, `run_agree_wg`,
`run_agree_wave`), and the existing lowering theorems lift the judgment to `vk.emitted`. Programs
mixing fragments (e.g. scalar butterfly reductions with WMMA) are not yet accepted by the gates
(milestones M2/M3 in DESIGN.md).
-/

@[expose] public section

namespace OpLean.Compiler.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

set_option linter.concreteInstances false

/-- Initial IR state of a launch. -/
abbrev initOf (hk : HKernel) (NW : Nat) (L : KLaunch) : TState NW :=
  TState.init hk NW L.hbm L.ptrs L.u32s L.wgX L.wgY L.wgZ

section Defs

variable [OpLean.Lang.HwFp]

/-- **Reference semantics of an IR kernel**: the final HBM is the one computed by the
interpreter. -/
def Spec (hk : HKernel) (NW : Nat) (L : KLaunch) (h : BitVec 64 → BitVec 32) : Prop :=
  ∃ t, hk.body.run hk NW (initOf hk NW L) = some t ∧ h = t.hbm

end Defs

/-- The four fragments certified by the existing judgments. -/
inductive IRClass where
  | matWg | matWave | scalarWg | scalarWave
  deriving DecidableEq, Repr

/-- Static (decidable) classifier of a kernel body. -/
def classify (hk : HKernel) (NW : Nat) : Option IRClass :=
  if NW = 1 then
    if waveMatFragment hk.body then some .matWave
    else if waveScalarFragment hk.body then some .scalarWave else none
  else if 2 ≤ NW then
    if wgMatFragment hk.body then some .matWg
    else if wgScalarFragment hk.body then some .scalarWg else none
  else none

/-- **Decidable gates** of the single theorem. -/
def Gates (hk : HKernel) (NW : Nat) : Prop :=
  progDefUseOk (compileKernel (lowerHKernel hk)) = true ∧
  match classify hk NW with
  | some .matWg => KernelAst.MatrixGate hk NW
  | some .matWave =>
      hk.wfForMatrixRefinement = true ∧ (lowerHKernel hk).inflightCheck 1 32 = true
  | some .scalarWg =>
      (lowerHKernel hk).inflightCheck NW 32 = true ∧ hk.laneAsyncCheck NW = true
  | some .scalarWave =>
      hk.ctaThreads = 32 ∧ hk.wfForRefinement 1 hk.ctaThreads = true ∧
      (lowerHKernel hk).inflightCheck 1 32 = true
  | none => False

section Defs2

variable [OpLean.Lang.HwFp]

/-- **Launch preconditions** (runtime facts of the launch): kernarg layout, the interpreter does not
overflow 32-bit addresses (decidable by running it), and per fragment the store / lane-window
bounds and output-window separation. -/
def LaunchOk (hk : HKernel) (NW : Nat) (L : KLaunch) : Prop :=
  HKernelKernargMatches hk L.ptrs L.u32s L.kernarg ∧
  (hk.body.run hk NW (initOf hk NW L)).isSome = true ∧
  match classify hk NW with
  | some .matWg => HStoreBoundsOk NW hk.body.storeSites L.u32s L.wgX L.wgY
  | some .matWave => True
  | some .scalarWg => 4 * (L.wgX * (NW * 32) + NW * 32) < 2 ^ 32 ∧ LaneWindowsSeparated hk NW L.ptrs L.wgX
  | some .scalarWave => 4 * (L.wgX * 32 + 32) < 2 ^ 32
  | none => True

end Defs2

theorem classify_matWg {hk : HKernel} {NW : Nat} (h : classify hk NW = some .matWg) :
    2 ≤ NW ∧ wgMatFragment hk.body = true := by
  unfold classify at h
  split_ifs at h <;> first | exact ⟨by omega, by assumption⟩ | cases h

theorem classify_scalarWg {hk : HKernel} {NW : Nat} (h : classify hk NW = some .scalarWg) :
    2 ≤ NW ∧ wgScalarFragment hk.body = true := by
  unfold classify at h
  split_ifs at h <;> first | exact ⟨by omega, by assumption⟩ | cases h

theorem classify_matWave {hk : HKernel} {NW : Nat} (h : classify hk NW = some .matWave) :
    NW = 1 ∧ waveMatFragment hk.body = true := by
  unfold classify at h
  split_ifs at h <;> first | exact ⟨by assumption, by assumption⟩ | cases h

theorem classify_scalarWave {hk : HKernel} {NW : Nat} (h : classify hk NW = some .scalarWave) :
    NW = 1 ∧ waveScalarFragment hk.body = true := by
  unfold classify at h
  split_ifs at h <;> first | exact ⟨by assumption, by assumption⟩ | cases h

section Sound

variable [OpLean.Lang.HwFp]

theorem InflightSound.mono {NW : Nat} {vk : VerifiedKernel} {nb : ByteArray}
    {st : BvWorkgroupState NW 32} {P Q : (BitVec 64 → BitVec 32) → Prop}
    (h : InflightSound NW vk nb st P) (hPQ : ∀ x, P x → Q x) : InflightSound NW vk nb st Q :=
  ⟨fun stF hR => hPQ _ (h.1 stF hR), h.2.1, h.2.2.1, h.2.2.2⟩

/-- Generic multi-wave scalar lift: any `HWgExec` derivation fixing the final HBM gives the
end-to-end statement (the `symStep`-free core of `tileWg_inflightSound`). -/
theorem scalarWg_inflightSound (hk : HKernel) (NW : Nat) (vk : VerifiedKernel)
    (noteBytes : ByteArray) (hVk : vk.kernel = lowerHKernel hk)
    (hI : vk.kernel.inflightCheck NW 32 = true) (hC : hk.laneAsyncCheck NW = true)
    (hDU : vk.defUseOk = true) (L : KLaunch)
    (hka : HKernelKernargMatches hk L.ptrs L.u32s L.kernarg)
    (hBound : 4 * (L.wgX * (NW * 32) + NW * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated hk NW L.ptrs L.wgX) (hF : BitVec 64 → BitVec 32)
    (hExec : HWgExec hk NW 32 0 hk.body
      ⟨L.hbm, fun _ => 0#32, L.wgX, L.ptrs, L.u32s, fun _ _ _ => 0#32⟩ (fun st => st.hbm = hF))
    (stLaunch : BvWorkgroupState NW 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound NW vk noteBytes stLaunch (fun h => h = hF) := by
  have hCert0 := lockTraceCert_of_wg hC L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY L.wgZ
    hBound hSep hExec
  have habi : vk.compiled.abi = buildAbiConfig hk := by
    show vk.kernel.abi = buildAbiConfig hk
    rw [hVk]; rfl
  have hCert : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ))
      (fun bvF => ∃ hstF : HWgState NW 32, HWgMatchesBv hk NW 32 L.ptrs L.u32s hstF bvF ∧
        hstF.hbm = hF) := by
    rw [habi, hVk]; exact hCert0
  have hLds : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi L.hbm (fun _ => 0#32)
      L.kernarg (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch := by
    simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hLaunch
  have hCertLds : LockTraceCert vk.kernel
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi L.hbm (fun _ => 0#32) L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ))
      (fun bvF => ∃ hstF : HWgState NW 32, HWgMatchesBv hk NW 32 L.ptrs L.u32s hstF bvF ∧
        hstF.hbm = hF) := by
    simpa using hCert
  refine ⟨fun stF hRun => ?_, ?_, fun s hs => inflightFt_progress vk.emitted s hs,
    verifiedKernel_elfCo_sound_emitted vk noteBytes⟩
  · obtain ⟨stF₀, hHbmEq, _, hstF, hm, hSt⟩ :=
      inflightFt_emitted_anyLaunch_of_lockTraceCert vk hI hDU L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) hCert hLaunch hRun
    rw [hHbmEq, hm.hbm_eq]
    exact hSt
  · obtain ⟨stF, hRunEx, _⟩ :=
      inflightFtRun_emitted_anyLaunch_exists vk hI hDU L.hbm (fun _ => 0#32) L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) hCertLds hLds
    exact ⟨stF, hRunEx⟩

/-- **The single compiler theorem of the IR.** -/
theorem _root_.OpLean.High.HKernel.compile_sound (hk : HKernel) (NW : Nat) (vk : VerifiedKernel)
    (noteBytes : ByteArray) (hVk : vk.kernel = lowerHKernel hk) (hG : Gates hk NW)
    (L : KLaunch) (hL : LaunchOk hk NW L) (stLaunch : BvWorkgroupState NW 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound NW vk noteBytes stLaunch (Spec hk NW L) := by
  obtain ⟨hDU0, hGc⟩ := hG
  obtain ⟨hka, hS, hLc⟩ := hL
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.1 hS
  have hDU : vk.defUseOk = true := by
    show progDefUseOk (compileKernel vk.kernel) = true
    rw [hVk]; exact hDU0
  have hSpec : ∀ x, x = t.hbm → Spec hk NW L x := fun x hx => ⟨t, ht, hx⟩
  generalize hc : classify hk NW = c at hGc hLc
  rcases c with _ | c
  · exact hGc.elim
  cases c with
  | matWg =>
      obtain ⟨hNW, hfr⟩ := classify_matWg hc
      obtain ⟨n, rfl⟩ : ∃ n, NW = n + 2 := ⟨NW - 2, by omega⟩
      rw [run_eq_wgEval hk n hk.body hfr, Option.map_eq_some_iff] at ht
      obtain ⟨m, hm, rfl⟩ := ht
      have h := matrixWg_inflightSound (ι := Unit) hk (n + 2) vk noteBytes hVk hGc hDU L hka hLc
        (fun _ => True) (fun _ h => h = m.hbm)
        (fun _ _ => HWgMatrixExecWP.mono (wgEval_sound hk (n + 2) _ _ _ hm)
          (fun x hx => by subst hx; rfl))
        ⟨(), trivial⟩ stLaunch hLaunch
      exact InflightSound.mono h (fun x hx => hSpec x (hx () trivial))
  | matWave =>
      obtain ⟨rfl, hfr⟩ := classify_matWave hc
      obtain ⟨hwf, hI0⟩ := hGc
      have hI : vk.kernel.inflightCheck 1 32 = true := by rw [hVk]; exact hI0
      rw [run_eq_waveEval hk hk.body hfr, Option.map_eq_some_iff] at ht
      obtain ⟨m, hm, rfl⟩ := ht
      obtain ⟨wsF, hCfg, hstF, hH, _, _, hEq⟩ :=
        lowerHKernel_matrix_refines_bvCfgExec_wp (Q := (· = m)) hk vk hVk hwf L.ptrs L.u32s
          L.kernarg hka L.hbm L.wgX L.wgY L.wgZ (waveEval_sound hk _ _ _ hm)
      have h := oneWave_inflightSound vk noteBytes hI hDU L.hbm L.kernarg _ _ _
        (fun x => x = m.hbm) ⟨wsF, hCfg, by rw [hH, hEq]⟩ stLaunch hLaunch
      exact InflightSound.mono h (fun x hx => hSpec x hx)
  | scalarWg =>
      obtain ⟨hNW, hfr⟩ := classify_scalarWg hc
      obtain ⟨n, rfl⟩ : ∃ n, NW = n + 2 := ⟨NW - 2, by omega⟩
      obtain ⟨hI0, hC⟩ := hGc
      obtain ⟨hBound, hSep⟩ := hLc
      have hI : vk.kernel.inflightCheck (n + 2) 32 = true := by rw [hVk]; exact hI0
      have hE := run_agree_wg hk n hk.body hfr _ _ ht
      have h := scalarWg_inflightSound hk (n + 2) vk noteBytes hVk hI hC hDU L hka hBound hSep
        t.hbm (HWgExec.mono hE (fun x hx => by subst hx; rfl)) stLaunch hLaunch
      exact InflightSound.mono h hSpec
  | scalarWave =>
      obtain ⟨rfl, hfr⟩ := classify_scalarWave hc
      obtain ⟨hW, hwf, hI0⟩ := hGc
      have hI : vk.kernel.inflightCheck 1 32 = true := by rw [hVk]; exact hI0
      have hE := run_agree_wave hk hW hk.body hfr _ _ ht
      have hex : ∀ {W : Nat}, hk.ctaThreads = W →
          ∃ wsF : BvWaveState W,
            BvCfgExec vk.compiled
              (abiInitBvWaveState W vk.kernel.abi L.hbm L.kernarg
                (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ)) wsF ∧
            wsF.hbm = t.hbm := by
        intro W hW'
        subst hW'
        obtain ⟨wsF, hCfg, hstF, hH, _, _, hQ⟩ :=
          lowerHKernel_refines_bvCfgExec_wp (Q := fun st => st.hbm = t.hbm) hk vk hVk hwf
            L.ptrs L.u32s L.kernarg hka L.hbm L.wgX L.wgY L.wgZ (by rw [hW]; exact hLc)
            ⟨_, hE, rfl⟩
        exact ⟨wsF, hCfg, hH.trans hQ⟩
      have h := oneWave_inflightSound vk noteBytes hI hDU L.hbm L.kernarg _ _ _
        (fun x => x = t.hbm) (hex hW) stLaunch hLaunch
      exact InflightSound.mono h hSpec

end Sound

end OpLean.Compiler.IR
