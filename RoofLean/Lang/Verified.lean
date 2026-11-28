/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.BlockCoalesce
public import RoofLean.Lang.BlockCoalesceWg
public import RoofLean.Lang.CompileSound
public import RoofLean.Lang.Complexity
public import RoofLean.Lang.Semantics

/-!
# Proof-Carrying `VerifiedKernel` Certification Record (`RoofLean.Lang.Verified`)

Packages a `RoofLean.Lang.GKernel` together with its four independent machine-checked proofs:
1. `syncProof`: `GSyncTriple` AMDGPU CDNA3 FIFO scoreboard safety across all paths and loops,
2. `layoutProof`: zero-conflict LDS swizzle and coalesced HBM transaction discipline,
3. `realizeProof`: zero register spill, 64KB LDS limit, register budget, and minimum occupancy,
4. `costProof` & `specProof`: uniform/asymptotic hardware bounds and functional correctness.

Only values of type `VerifiedKernel` are accepted by the `rooflean_emit` ELF64 `.co` emitter.
-/

@[expose] public section

namespace RoofLean.Lang

open RoofLean.AMDGPU

/-- Proof-carrying verified GPU kernel bundle required before `.co` binary emission. -/
structure VerifiedKernel where
  kernel : GKernel
  postSync : AbsScoreboard
  syncProof : GSyncTripleArch kernel.arch emptyAbs kernel.body postSync
  layoutProof : GLayoutSafe kernel.body
  abiProof : GAbiValid kernel
  minWaves : ℕ
  realizeProof : GRealizable kernel minWaves
  costSpec : (String → ℕ) → HardwareCost
  costProof : ∀ env, GCostBound env kernel.body (costSpec env)
  SpecProp : Prop
  specProof : SpecProp

namespace VerifiedKernel

/-- Compiled CDNA3 ELF-ready program derived directly from the verified kernel source. -/
def compiled (vk : VerifiedKernel) : Cdna3Program :=
  compileKernel vk.kernel

/-- Machine-checked proof that the compiled binary's control-flow graph is hazard-free (`CfgSafe`). -/
theorem compiled_cfgSafe (vk : VerifiedKernel) :
    CfgSafe vk.compiled.toSbCfg :=
  compileKernel_toSbCfg_safe vk.kernel vk.syncProof

/-- Machine-checked proof that register hazards (`CfgRegSafe`) are impossible along any path. -/
theorem compiled_cfgRegSafe (vk : VerifiedKernel) :
    CfgRegSafe vk.compiled.toSbCfg :=
  vk.compiled_cfgSafe.to_regSafe

/-- Machine-checked proof of zero scratch spill bytes in the compiled binary. -/
theorem compiled_zeroSpill (vk : VerifiedKernel) :
    vk.compiled.scratchBytes = 0 :=
  compileKernel_zero_spill vk.kernel vk.realizeProof

/-- Machine-checked proof that LDS usage fits MI300X 64KB capacity. -/
theorem compiled_ldsFit (vk : VerifiedKernel) :
    vk.compiled.ldsBytes ≤ cdna3LdsBytesMax :=
  compileKernel_lds_within_mi300x vk.kernel vk.realizeProof

/-- Verified fallthrough-elided program derived from `vk.compiled`. -/
def compiledOptimized (vk : VerifiedKernel) : Cdna3Program :=
  elideFallthrough vk.compiled

/-- Machine-checked proof that fallthrough elision preserves `CfgSafe`. -/
theorem compiledOptimized_cfgSafe (vk : VerifiedKernel) :
    CfgSafe vk.compiledOptimized.toSbCfg :=
  elideFallthrough_preserves_cfgSafe vk.compiled_cfgSafe

/-- Machine-checked proof that fallthrough elision preserves `CfgRegSafe`. -/
theorem compiledOptimized_cfgRegSafe (vk : VerifiedKernel) :
    CfgRegSafe vk.compiledOptimized.toSbCfg :=
  elideFallthrough_preserves_cfgRegSafe vk.compiled_cfgRegSafe

/-- Machine-checked proof that fallthrough elision preserves full bit-exact CFG semantics. -/
theorem compiledOptimized_bvExec_iff {W : Nat} (vk : VerifiedKernel)
    (st₀ stF : BvWaveState W) :
    BvCfgExec vk.compiled st₀ stF ↔ BvFallthroughCfgExec vk.compiledOptimized st₀ stF :=
  elideFallthrough_preserves_bvCfgExec vk.kernel st₀ stF

/-- Machine-checked proof that fallthrough elision preserves schedule-universal multi-wave CFG semantics. -/
theorem compiledOptimized_bvWgExec_iff {NW W : Nat} (vk : VerifiedKernel)
    (st₀ stF : BvWorkgroupState NW W) :
    BvWgExec vk.compiled st₀ stF ↔ BvWgFallthroughExec vk.compiledOptimized st₀ stF :=
  elideFallthrough_preserves_bvWgExec vk.kernel st₀ stF

/-- Machine-checked proof of zero scratch spill bytes in the optimized binary. -/
theorem compiledOptimized_zeroSpill (vk : VerifiedKernel) :
    vk.compiledOptimized.scratchBytes = 0 :=
  vk.compiled_zeroSpill

/-- Machine-checked proof that LDS usage in the optimized binary fits 64KB capacity. -/
theorem compiledOptimized_ldsFit (vk : VerifiedKernel) :
    vk.compiledOptimized.ldsBytes ≤ cdna3LdsBytesMax :=
  vk.compiled_ldsFit

end VerifiedKernel

end RoofLean.Lang
