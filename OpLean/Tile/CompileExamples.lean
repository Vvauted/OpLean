/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Compile
public import OpLean.Tile.GemmCrossCert

/-!
# The end-to-end theorem on the GEMM (`OpLean.Tile.CompileExamples`)

* `gemm128_{relu,id,affine}_compile_isSome`: the tile compiler accepts the GEMM (`128 × 128` block
  tile, 8 waves, serial K-loop) for the three epilogues — elaboration, lowering, and every gate of
  `Prog.compile` (machine-theorem gates `MixKernelOk`, `progDefUseOk`, `raceGate`; sync, layout, ABI,
  realisability and emission certificates) closed by kernel evaluation.
* **`gemm128_compile_sound`**: for every epilogue and every `vk` with
  `(gemm128 epi).compile = some vk` (the compiler type-checks): every complete in-flight run of `vk.emitted` on block
  `(bx, by)` writes `Tensor.map epi (Tensor.matmul A Bᵀ)` on the block's `128 × 128` tile of `C`
  and leaves every other HBM address unchanged; a run exists; no deadlock; ELF certificate.
* `gemm128_relu_compile_sound`: the same for the compiled ReLU kernel `gemm128ReluVk`, against
  `Tensor.gemm .relu`.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-! ## The gates, by kernel evaluation (one declaration per gate) -/

set_option maxRecDepth 100000

section Gates

variable (hk : HKernel)

/-- The per-gate kernel evaluations of `Prog.compile` for an elaborated kernel, the in-flight
check of the lowered kernel coming from `cfgAsyncCheckG` + `progInflightWf` + `wgpTailCheck` +
the chunked `crossCheck` certificate. -/
theorem compile_isSome_of_parts {p : Prog} (hf : p.front = true) (he : p.elab = some hk)
    (hS : (checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body).isSome = true)
    (hK : MixKernelOk hk p.waves = true) (hD : progDefUseOk (compileKernel (lowerHKernel hk)) = true)
    (hP : phaseRaceCheck hk p.waves = true) (hA : hk.cfgAsyncCheckG p.waves = true)
    (hW : progInflightWf (compileKernel (lowerHKernel hk)) = true)
    (hT : wgpTailCheck (compileKernel (lowerHKernel hk)) = true)
    (hX : crossCheck (compileKernel (lowerHKernel hk)) = true) (hC : CertGates hk) :
    p.compile.isSome = true :=
  Prog.compile_isSome_of hf he hS
    (semGates_of hK hD hP (HKernel.cfgAsyncCheckG_gkernelInflightCheck hA hW hT hX)) hC

end Gates

theorem tileGemmRelu_elab : (gemm128 .relu).elab = some tileGemmRelu_hk := by simp [tileGemmRelu_hk]
theorem tileGemmId_elab : (gemm128 .id).elab = some tileGemmId_hk := by simp [tileGemmId_hk]
theorem tileGemmAffine_elab :
    (gemm128 (.seq (.scale 0) (.seq (.bias 1) .relu))).elab = some tileGemmAffine_hk := by
  simp [tileGemmAffine_hk]

theorem tileGemmRelu_sync :
    (checkSyncAuto (lowerHKernel tileGemmRelu_hk).arch emptyAbs (lowerHKernel tileGemmRelu_hk).body).isSome =
      true := by decide +kernel
theorem tileGemmRelu_mixKernelOk : MixKernelOk tileGemmRelu_hk 8 = true := by decide +kernel
theorem tileGemmRelu_defUse : progDefUseOk (compileKernel (lowerHKernel tileGemmRelu_hk)) = true := by
  decide +kernel
theorem tileGemmRelu_phaseRace : phaseRaceCheck tileGemmRelu_hk 8 = true := by decide +kernel
theorem tileGemmRelu_cfgAsyncG : tileGemmRelu_hk.cfgAsyncCheckG 8 = true := by decide +kernel
theorem tileGemmRelu_progWf : progInflightWf (compileKernel (lowerHKernel tileGemmRelu_hk)) = true := by
  decide +kernel
theorem tileGemmRelu_wgpTail : wgpTailCheck (compileKernel (lowerHKernel tileGemmRelu_hk)) = true := by
  decide +kernel
theorem tileGemmRelu_cert : CertGates tileGemmRelu_hk :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩

theorem gemm128_relu_front : (gemm128 .relu).front = true := by decide +kernel

theorem gemm128_relu_compile_isSome : (gemm128 .relu).compile.isSome = true :=
  compile_isSome_of_parts _ gemm128_relu_front tileGemmRelu_elab tileGemmRelu_sync tileGemmRelu_mixKernelOk tileGemmRelu_defUse
    tileGemmRelu_phaseRace tileGemmRelu_cfgAsyncG tileGemmRelu_progWf tileGemmRelu_wgpTail
    tileGemmRelu_crossCheck tileGemmRelu_cert

theorem tileGemmId_sync :
    (checkSyncAuto (lowerHKernel tileGemmId_hk).arch emptyAbs (lowerHKernel tileGemmId_hk).body).isSome =
      true := by decide +kernel
theorem tileGemmId_mixKernelOk : MixKernelOk tileGemmId_hk 8 = true := by decide +kernel
theorem tileGemmId_defUse : progDefUseOk (compileKernel (lowerHKernel tileGemmId_hk)) = true := by
  decide +kernel
theorem tileGemmId_phaseRace : phaseRaceCheck tileGemmId_hk 8 = true := by decide +kernel
theorem tileGemmId_cfgAsyncG : tileGemmId_hk.cfgAsyncCheckG 8 = true := by decide +kernel
theorem tileGemmId_progWf : progInflightWf (compileKernel (lowerHKernel tileGemmId_hk)) = true := by
  decide +kernel
theorem tileGemmId_wgpTail : wgpTailCheck (compileKernel (lowerHKernel tileGemmId_hk)) = true := by
  decide +kernel
theorem tileGemmId_cert : CertGates tileGemmId_hk :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩

theorem gemm128_id_front : (gemm128 .id).front = true := by decide +kernel

theorem gemm128_id_compile_isSome : (gemm128 .id).compile.isSome = true :=
  compile_isSome_of_parts _ gemm128_id_front tileGemmId_elab tileGemmId_sync tileGemmId_mixKernelOk tileGemmId_defUse
    tileGemmId_phaseRace tileGemmId_cfgAsyncG tileGemmId_progWf tileGemmId_wgpTail
    tileGemmId_crossCheck tileGemmId_cert

theorem tileGemmAffine_sync :
    (checkSyncAuto (lowerHKernel tileGemmAffine_hk).arch emptyAbs
      (lowerHKernel tileGemmAffine_hk).body).isSome = true := by decide +kernel
theorem tileGemmAffine_mixKernelOk : MixKernelOk tileGemmAffine_hk 8 = true := by decide +kernel
theorem tileGemmAffine_defUse : progDefUseOk (compileKernel (lowerHKernel tileGemmAffine_hk)) = true := by
  decide +kernel
theorem tileGemmAffine_phaseRace : phaseRaceCheck tileGemmAffine_hk 8 = true := by decide +kernel
theorem tileGemmAffine_cfgAsyncG : tileGemmAffine_hk.cfgAsyncCheckG 8 = true := by decide +kernel
theorem tileGemmAffine_progWf : progInflightWf (compileKernel (lowerHKernel tileGemmAffine_hk)) = true := by
  decide +kernel
theorem tileGemmAffine_wgpTail : wgpTailCheck (compileKernel (lowerHKernel tileGemmAffine_hk)) = true := by
  decide +kernel
theorem tileGemmAffine_cert : CertGates tileGemmAffine_hk :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩

theorem gemm128_affine_front : (gemm128 (.seq (.scale 0) (.seq (.bias 1) .relu))).front = true := by
  decide +kernel

theorem gemm128_affine_compile_isSome :
    (gemm128 (.seq (.scale 0) (.seq (.bias 1) .relu))).compile.isSome = true :=
  compile_isSome_of_parts _ gemm128_affine_front tileGemmAffine_elab tileGemmAffine_sync tileGemmAffine_mixKernelOk
    tileGemmAffine_defUse tileGemmAffine_phaseRace tileGemmAffine_cfgAsyncG tileGemmAffine_progWf
    tileGemmAffine_wgpTail tileGemmAffine_crossCheck tileGemmAffine_cert

/-- The compiled ReLU GEMM. -/
def gemm128ReluVk : VerifiedKernel := (gemm128 .relu).compile.get gemm128_relu_compile_isSome

theorem gemm128ReluVk_compile : (gemm128 .relu).compile = some gemm128ReluVk := by
  simp [gemm128ReluVk]

section Sound

variable [HwFp]

/-- **End-to-end theorem of the elaborated GEMM** (per workgroup, against the tensor
specification). -/
theorem gemm128_compile_sound (epi : EpilogueAst)
    (vk : VerifiedKernel) (hc : (gemm128 epi).compile = some vk) (L : Launch) (A Bt : Tensor.MatBf16)
    (hA : ∀ i k, i < 128 * L.P 0 → k < 32 * L.P 2 → (L.G 0 (i * (32 * L.P 2) + k)).truncate 16 = A i k)
    (hB : ∀ j k, j < 128 * L.P 1 → k < 32 * L.P 2 → (L.G 1 (j * (32 * L.P 2) + k)).truncate 16 = Bt j k)
    (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch (gemm128 epi) (collectLins (gemm128 epi)) L sz K.hbm K.ptrs K.u32s)
    (hka : TileKernarg (gemm128 epi) K) (hbx : K.wgX < L.P 1) (hby : K.wgY < L.P 0)
    (noteBytes : ByteArray) (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi K.hbm K.kernarg
      (BitVec.ofNat 32 K.wgX) (BitVec.ofNat 32 K.wgY) (BitVec.ofNat 32 K.wgZ) stLaunch) :
    InflightSound 8 vk noteBytes stLaunch (fun h =>
      (∀ r c, r < 128 → c < 128 →
        h (K.ptrs 2 + BitVec.ofNat 64 (4 * ((128 * K.wgY + r) * (128 * L.P 1) + (128 * K.wgX + c)))) =
          Tensor.map (epi.eval L.scalars) (Tensor.matmul A Bt (2 * L.P 2))
            (128 * K.wgY + r) (128 * K.wgX + c)) ∧
      (∀ a, (∀ r c, r < 128 → c < 128 →
          K.ptrs 2 + BitVec.ofNat 64 (4 * ((128 * K.wgY + r) * (128 * L.P 1) + (128 * K.wgX + c))) ≠ a) →
        h a = K.hbm a)) := by
  have hgx : (gemm128 epi).gridX.eval L.P = L.P 1 := by simp [gemm128, lin_param_eval]
  have hgy : (gemm128 epi).gridY.eval L.P = L.P 0 := by simp [gemm128, lin_param_eval]
  have hS := Prog.compile_sound (gemm128 epi) vk hc L (launchPre_of_noFacts _ rfl rfl L) sz K hI hka
    (by rw [hgx]; exact hbx) (by rw [hgy]; exact hby) noteBytes stLaunch hLaunch
  refine InflightSound.mono (fun h hT => ?_) hS
  obtain ⟨st, hst, hout, hfr⟩ := hT
  obtain ⟨st', hst', hval, hdom⟩ := gemm128_block_spec epi L A Bt hA hB K.wgX K.wgY hbx hby
  rw [hst] at hst'
  cases hst'
  refine ⟨fun r c hr hc => hout _ _ _ (hval r c hr hc), fun a ha => hfr a (fun b n hn => ?_)⟩
  obtain ⟨rfl, r, c, hr, hc, rfl⟩ := hdom b n hn
  exact ha r c hr hc

/-- **End-to-end theorem of the compiled ReLU GEMM** against `Tensor.gemm .relu`. -/
theorem gemm128_relu_compile_sound (L : Launch) (A Bt : Tensor.MatBf16)
    (hA : ∀ i k, i < 128 * L.P 0 → k < 32 * L.P 2 → (L.G 0 (i * (32 * L.P 2) + k)).truncate 16 = A i k)
    (hB : ∀ j k, j < 128 * L.P 1 → k < 32 * L.P 2 → (L.G 1 (j * (32 * L.P 2) + k)).truncate 16 = Bt j k)
    (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch (gemm128 .relu) (collectLins (gemm128 .relu)) L sz K.hbm K.ptrs K.u32s)
    (hka : TileKernarg (gemm128 .relu) K) (hbx : K.wgX < L.P 1) (hby : K.wgY < L.P 0)
    (noteBytes : ByteArray) (stLaunch : BvWorkgroupState 8 32)
    (hLaunch : AbiLaunchAgree gemm128ReluVk.emitted.userSgprPad gemm128ReluVk.compiled.abi K.hbm K.kernarg
      (BitVec.ofNat 32 K.wgX) (BitVec.ofNat 32 K.wgY) (BitVec.ofNat 32 K.wgZ) stLaunch) :
    InflightSound 8 gemm128ReluVk noteBytes stLaunch (fun h =>
      (∀ r c, r < 128 → c < 128 →
        h (K.ptrs 2 + BitVec.ofNat 64 (4 * ((128 * K.wgY + r) * (128 * L.P 1) + (128 * K.wgX + c)))) =
          Tensor.gemm .relu A Bt (2 * L.P 2) (128 * K.wgY + r) (128 * K.wgX + c)) ∧
      (∀ a, (∀ r c, r < 128 → c < 128 →
          K.ptrs 2 + BitVec.ofNat 64 (4 * ((128 * K.wgY + r) * (128 * L.P 1) + (128 * K.wgX + c))) ≠ a) →
        h a = K.hbm a)) :=
  InflightSound.mono (fun _ h => ⟨fun r c hr hc => by rw [h.1 r c hr hc]; rfl, h.2⟩)
    (gemm128_compile_sound .relu gemm128ReluVk gemm128ReluVk_compile L A Bt hA hB
      sz K hI hka hbx hby noteBytes stLaunch hLaunch)

end Sound

end OpLean.TileLang
