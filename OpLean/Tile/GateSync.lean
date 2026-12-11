/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AutoSyncTriple
public import OpLean.Tile.GateCross

/-!
# The scoreboard gate of elaborated tile programs is a theorem (`OpLean.Tile.GateSync`)

`syncTriple_of_elab`: for every kernel produced by `Prog.elab`, the synchronised body has a
scoreboard-safety derivation `GSyncTripleArch … emptyAbs body emptyAbs` (`insertAutoSync_triple`:
elaborated bodies have no conditionals and no `pingPong`, `syncFree_of_barClean`), so
`checkSyncAuto` need not be evaluated. `compileToVerifiedKernelT`: the `VerifiedKernel` builder
taking that derivation instead of a `checkSyncAuto` result.
-/

@[expose] public section

namespace OpLean.High

open OpLean.Lang OpLean.AMDGPU

/-- `compileToVerifiedKernel` with the scoreboard derivation supplied as a proof (post-state
`emptyAbs`) instead of a `checkSyncAuto` evaluation. -/
def compileToVerifiedKernelT (hk : HKernel)
    (hSync : GSyncTripleArch (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body emptyAbs)
    (hLayout : checkLayoutSafeBool (lowerHKernel hk).hw (lowerHKernel hk).body = true)
    (hAbi : checkAbiValidBool (lowerHKernel hk) = true)
    (hReal : checkRealizableBool (lowerHKernel hk) hk.minWaves = true)
    (SpecProp : Prop) (specProof : SpecProp)
    (hEmit : gfx11EmitCheck (elideFallthrough (compileKernel (lowerHKernel hk))) = true)
    (hCdna3 : cdna3KernelEmitCheck (lowerHKernel hk) = true) : VerifiedKernel where
  kernel := lowerHKernel hk
  postSync := emptyAbs
  syncProof := hSync
  layoutProof := checkLayoutSafeBool_sound _ _ hLayout
  abiProof := checkAbiValidBool_sound _ hAbi
  minWaves := hk.minWaves
  realizeProof := checkRealizableBool_sound _ _ hReal
  costSpec := fun env => stmtCost env (lowerHKernel hk).body
  costProof := fun _ => GCostBound.of_eq rfl
  SpecProp := SpecProp
  specProof := specProof
  emitProof := hEmit
  cdna3Proof := hCdna3

end OpLean.High

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.High

/-- **The scoreboard proof of every elaborated kernel** (no `checkSyncAuto` evaluation). -/
theorem syncTriple_of_elab {p : Prog} {hk : HKernel} (he : p.elab = some hk) :
    GSyncTripleArch (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body emptyAbs :=
  lowerHKernel_syncTriple (syncFree_of_barClean (barClean_of_elab he))

end OpLean.TileLang
