/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Examples.IR.IRCatalog
public import OpLean.Compiler.IR.TheoremMix

/-!
# The catalogue through the compositional theorem (`OpLean.Examples.IR.IRCatalogMix`)

`irCatalog_sound_mix`: the end-to-end statement of `irCatalog_sound` (same hypotheses, same
conclusion) for all 43 `StrongIR` catalogue binaries, where every MULTI-WAVE entry (31 of 43) is
derived from the compositional theorem `HKernel.compile_sound_mix` (one lock-step simulation, no
dispatch on fragments for the semantics), and only the single-wave entries still use the
fragment-dispatch theorem `HKernel.compile_sound`.

Still on the dispatch path (12): the single-wave entries (`NW = 1`): 11 scalar kernels (the
predicated-tail kernels use `loadTileTail` / `storeTileTail`, which exist only in the single-wave
judgment) and the double-buffered WMMA GEMM. Reason: the compositional simulation targets the
workgroup judgment `BvWgGStmtWP` with the multi-wave lowering checks (`1 < NW`); single-wave
programs are lowered and proved through `BvCfgExec` (`oneWave_inflightSound`).

Race freedom of the multi-wave entries: the class checks inside `MixRace` (`laneAsyncCheck` for the
16 scalar entries, `KernelAst.MatrixGate` for the 15 matrix entries), exactly the checks the
dispatch theorem used; the gates `GatesMix` and `LaunchOkMix` are derived from `Gates` /
`LaunchOk` plus the kernel-evaluated well-formedness check `MixKernelOk` of every entry.
-/

@[expose] public section

namespace OpLean.Examples.IR

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language OpLean.Compiler.IR

set_option linter.concreteInstances false

theorem wgMatFragment_noScalar :
    ∀ s : HStmt, wgMatFragment s = true → hasScalarLeaf s = false ∧ s.storeTileTids = [] := by
  intro s
  induction s with
  | seq a b iha ihb =>
      intro h
      simp only [wgMatFragment, Bool.and_eq_true] at h
      obtain ⟨h1, h2⟩ := iha h.1
      obtain ⟨h3, h4⟩ := ihb h.2
      simp [hasScalarLeaf, HStmt.storeTileTids, h1, h2, h3, h4]
  | parGrid _ _ _ b ih =>
      intro h
      simp only [wgMatFragment] at h
      obtain ⟨h1, h2⟩ := ih h
      simp [hasScalarLeaf, HStmt.storeTileTids, h1, h2]
  | forLoop _ _ _ b ih =>
      intro h
      simp only [wgMatFragment] at h
      obtain ⟨h1, h2⟩ := ih h
      simp [hasScalarLeaf, HStmt.storeTileTids, h1, h2]
  | pipelinedLoop _ _ _ p s0 s1 e ihp ih0 ih1 ihe =>
      intro h
      simp only [wgMatFragment, Bool.and_eq_true] at h
      obtain ⟨⟨⟨hp, h0⟩, h1⟩, he⟩ := h
      obtain ⟨a1, a2⟩ := ihp hp
      obtain ⟨b1, b2⟩ := ih0 h0
      obtain ⟨c1, c2⟩ := ih1 h1
      obtain ⟨d1, d2⟩ := ihe he
      simp [hasScalarLeaf, HStmt.storeTileTids, a1, a2, b1, b2, c1, c2, d1, d2]
  | _ => intro h; first | exact ⟨rfl, rfl⟩ | (simp [wgMatFragment] at h)

theorem wgScalarFragment_noStoreSites :
    ∀ s : HStmt, wgScalarFragment s = true → s.storeSites = [] := by
  intro s
  induction s with
  | seq a b iha ihb =>
      intro h
      simp only [wgScalarFragment, Bool.and_eq_true] at h
      simp [HStmt.storeSites, iha h.1, ihb h.2]
  | condBranch _ _ a b iha ihb =>
      intro h
      simp only [wgScalarFragment, Bool.and_eq_true] at h
      simp [HStmt.storeSites, iha h.1, ihb h.2]
  | parGrid _ _ _ b ih =>
      intro h
      simp only [wgScalarFragment] at h
      simp [HStmt.storeSites, ih h]
  | _ => intro h; first | rfl | (simp [wgScalarFragment] at h)

/-- The dispatch gates of a multi-wave kernel, plus `MixKernelOk`, give the compositional gates. -/
theorem gatesMix_of_gates {hk : HKernel} {NW : Nat} (h2 : 2 ≤ NW) (hG : Gates hk NW)
    (hM : MixKernelOk hk NW = true)
    (hSL : wgScalarFragment hk.body = true → hasScalarLeaf hk.body = true) : GatesMix hk NW := by
  obtain ⟨hDU, hGc⟩ := hG
  refine ⟨hM, hDU, ?_⟩
  generalize hc : classify hk NW = c at hGc
  rcases c with _ | c
  · exact hGc.elim
  cases c with
  | matWg => exact Or.inr (Or.inl ⟨(classify_matWg hc).2, hGc⟩)
  | scalarWg => exact Or.inl ⟨hGc.2, hSL (classify_scalarWg hc).2, hGc.1⟩
  | matWave => exact absurd (classify_matWave hc).1 (by omega)
  | scalarWave => exact absurd (classify_scalarWave hc).1 (by omega)

section Launch

variable [OpLean.Lang.HwFp]

/-- The dispatch launch conditions of a multi-wave kernel give the compositional ones. -/
theorem launchOkMix_of_launchOk {hk : HKernel} {NW : Nat} {L : KLaunch} (h2 : 2 ≤ NW)
    (hG : Gates hk NW) (hL : LaunchOk hk NW L) : LaunchOkMix hk NW L := by
  obtain ⟨_, hGc⟩ := hG
  obtain ⟨hka, hS, hLc⟩ := hL
  generalize hc : classify hk NW = c at hGc hLc
  rcases c with _ | c
  · exact hGc.elim
  cases c with
  | matWg =>
      obtain ⟨hNS, hNT⟩ := wgMatFragment_noScalar _ (classify_matWg hc).2
      have hSB : HStoreBoundsOk NW hk.body.storeSites L.u32s L.wgX L.wgY := hLc
      refine ⟨hka, hS, ?_, ?_, hSB⟩
      · intro h; rw [hNS] at h; cases h
      · intro t t' _ _ _ hmem
        rw [hNT] at hmem; cases hmem
  | scalarWg =>
      have hNS := wgScalarFragment_noStoreSites _ (classify_scalarWg hc).2
      have hLc' : 4 * (L.wgX * (NW * 32) + NW * 32) < 2 ^ 32 ∧
          LaneWindowsSeparated hk NW L.ptrs L.wgX := hLc
      refine ⟨hka, hS, fun _ => hLc'.1, hLc'.2, ?_⟩
      intro tid ld lay hmem
      rw [hNS] at hmem; cases hmem
  | matWave => exact absurd (classify_matWave hc).1 (by omega)
  | scalarWave => exact absurd (classify_scalarWave hc).1 (by omega)

/-- `HKernel.compile_sound_mix` for any wave count `NW ≥ 2`. -/
theorem compile_sound_mix_ge2 (hk : HKernel) (NW : Nat) (h2 : 2 ≤ NW) (vk : VerifiedKernel)
    (noteBytes : ByteArray) (hVk : vk.kernel = lowerHKernel hk) (hG : GatesMix hk NW)
    (L : KLaunch) (hL : LaunchOkMix hk NW L) (stLaunch : BvWorkgroupState NW 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi L.hbm L.kernarg
      (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch) :
    InflightSound NW vk noteBytes stLaunch (Spec hk NW L) := by
  obtain ⟨n, rfl⟩ : ∃ n, NW = n + 2 := ⟨NW - 2, by omega⟩
  exact HKernel.compile_sound_mix hk n vk noteBytes hVk hG L hL stLaunch hLaunch

end Launch

/-- Per-entry static facts used by the compositional route (closed by kernel evaluation). -/
def irCatalogMixOk : Bool :=
  irCatalog.all (fun e => decide (e.nw < 2) ||
    (MixKernelOk e.hk e.nw && (!wgScalarFragment e.hk.body || hasScalarLeaf e.hk.body)))

set_option maxRecDepth 100000 in
theorem irCatalogMixOk_eq : irCatalogMixOk = true := by decide +kernel

theorem irCatalog_mixOk {e : IREntry} (he : e ∈ irCatalog) (h2 : 2 ≤ e.nw) :
    MixKernelOk e.hk e.nw = true ∧
      (wgScalarFragment e.hk.body = true → hasScalarLeaf e.hk.body = true) := by
  have h := List.all_eq_true.1 irCatalogMixOk_eq e he
  simp only [Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, Bool.not_eq_true'] at h
  rcases h with h | ⟨hM, hS⟩
  · omega
  · refine ⟨hM, fun hW => ?_⟩
    rcases hS with hS | hS
    · rw [hS] at hW; cases hW
    · exact hS

/-- Multi-wave entries of the IR catalogue. -/
def irCatalogMultiWave : List IREntry := irCatalog.filter (fun e => decide (2 ≤ e.nw))

theorem irCatalogMultiWave_length : irCatalogMultiWave.length = 31 := by decide +kernel

section Sound

variable [OpLean.Lang.HwFp]

/-- **Every multi-wave IR-catalogue entry passes the gates of the compositional theorem.** -/
theorem irCatalog_gatesMix {e : IREntry} (he : e ∈ irCatalog) (h2 : 2 ≤ e.nw) :
    GatesMix e.hk e.nw := by
  obtain ⟨_, _, hG⟩ := irCatalog_covered e he
  obtain ⟨hM, hS⟩ := irCatalog_mixOk he h2
  exact gatesMix_of_gates h2 hG hM hS

/-- **The 43-kernel catalogue theorem, re-derived**: the statement of `irCatalog_sound`, where every
multi-wave entry comes from the compositional theorem `HKernel.compile_sound_mix` and only the
single-wave entries from the dispatch theorem `HKernel.compile_sound`. -/
theorem irCatalog_sound_mix (e : IREntry) (he : e ∈ irCatalog) :
    (e.slug, e.nw, e.vk) ∈ gfx1100VerifiedCatalog ∧
    ∀ (noteBytes : ByteArray) (L : KLaunch), LaunchOk e.hk e.nw L →
    ∀ stLaunch : BvWorkgroupState e.nw 32,
      AbiLaunchAgree e.vk.emitted.userSgprPad e.vk.compiled.abi L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch →
      InflightSound e.nw e.vk noteBytes stLaunch (Spec e.hk e.nw L) := by
  obtain ⟨h1, h2, h3⟩ := irCatalog_covered e he
  refine ⟨List.mem_iff_getElem?.mpr ⟨e.idx, h1⟩, fun noteBytes L hL stLaunch hLaunch => ?_⟩
  by_cases hnw : 2 ≤ e.nw
  · exact compile_sound_mix_ge2 e.hk e.nw hnw e.vk noteBytes h2 (irCatalog_gatesMix he hnw) L
      (launchOkMix_of_launchOk hnw h3 hL) stLaunch hLaunch
  · exact HKernel.compile_sound e.hk e.nw e.vk noteBytes h2 h3 L hL stLaunch hLaunch

/-- **Multi-wave sub-catalogue, compositional only**: for every multi-wave entry, the end-to-end
statement from `HKernel.compile_sound_mix` with its own gates and launch conditions. -/
theorem irCatalogMultiWave_sound (e : IREntry) (he : e ∈ irCatalogMultiWave) :
    ∀ (noteBytes : ByteArray) (L : KLaunch), LaunchOkMix e.hk e.nw L →
    ∀ stLaunch : BvWorkgroupState e.nw 32,
      AbiLaunchAgree e.vk.emitted.userSgprPad e.vk.compiled.abi L.hbm L.kernarg
        (BitVec.ofNat 32 L.wgX) (BitVec.ofNat 32 L.wgY) (BitVec.ofNat 32 L.wgZ) stLaunch →
      InflightSound e.nw e.vk noteBytes stLaunch (Spec e.hk e.nw L) := by
  intro noteBytes L hL stLaunch hLaunch
  simp only [irCatalogMultiWave, List.mem_filter, decide_eq_true_eq] at he
  obtain ⟨he, hnw⟩ := he
  obtain ⟨_, h2, _⟩ := irCatalog_covered e he
  exact compile_sound_mix_ge2 e.hk e.nw hnw e.vk noteBytes h2 (irCatalog_gatesMix he hnw) L hL
    stLaunch hLaunch

end Sound

end OpLean.Examples.IR
