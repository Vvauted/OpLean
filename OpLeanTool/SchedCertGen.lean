/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.SchedEquiv
public import OpLean.High.SchedCands
public import OpLean.High.InflightCrossCerts
public import OpLean.Lang.InflightWgp

/-!
# Certificate-Module Generator for Rescheduled GEMM Kernels (`OpLeanTool.SchedCertGen`)

`certModule` produces the text of a Lean module that proves the in-flight end-to-end theorem
`<id>_inflight_refines_hbm_bv` for one schedule candidate (a kernel given as a Lean expression,
schedule-equivalent to kernel C or kernel D) from

* `<id>_sched`: `Sched.schedEquivK 8 ref <id>_hk = true` (`decide +kernel`),
* `<id>_sync`, `<id>_cfgAsync`, `<id>_progWf`, `<id>_wgpTail` (`decide +kernel`),
* `<id>_crossCheck`: the chunked `crossCheck` certificate of `OpLean.High.InflightCrossCerts`
  (invariant literal computed here by `xInv`, one `decide +kernel` per chunk of 100 blocks),

and the generic theorems of `OpLean.High.SchedInflight`. Used by `scripts/gen_sched_certs.lean`
(the 49 Track C candidates) and by the RL certification oracle (`lean` request).
-/

@[expose] public section

namespace OpLeanTool.SchedCertGen

open OpLean.Lang OpLean.AMDGPU OpLean.High

/-- The two proved reference schedules. -/
inductive Fam where
  | oneDeep
  | fast
  deriving DecidableEq, Repr

def Fam.refName : Fam → String
  | .oneDeep => "gemm128Ablation2x4Hoisted1DeepHK"
  | .fast => "multiWaveWmmaGemm128FastRdna3HK"

def Fam.refHK : Fam → HKernel
  | .oneDeep => gemm128Ablation2x4Hoisted1DeepHK
  | .fast => multiWaveWmmaGemm128FastRdna3HK

def Fam.thm : Fam → String
  | .oneDeep => "gemm128Ablation1Deep_sched_inflight_refines_hbm_bv"
  | .fast => "gemm128Fast_sched_inflight_refines_hbm_bv"

/-- `K = 16 * (2 * KH + kOff)`. -/
def Fam.kOff : Fam → String
  | .oneDeep => "1"
  | .fast => "2"

def xsStr (x : XState) : String :=
  s!"⟨{x.vm}, {x.lgkm}, {x.vs}, {x.dirty}⟩"

def invStr (inv : List (List XState)) : String :=
  "[" ++ ",\n    ".intercalate (inv.map fun l => "[" ++ ", ".intercalate (l.map xsStr) ++ "]") ++ "]"

def masksStr (ms : List (List Bool)) : String :=
  "[" ++ ",\n   ".intercalate (ms.map fun m => toString m) ++ "]"

/-- Invariant, masks, and number of chunks for the chunked `crossCheck` certificate; `none` if
`crossCheck` fails or its fixpoint is not reached by one pass from the entry state. -/
def chunkData (prog : Cdna3Program) (c : Nat) :
    Option (List (List XState) × List (List Bool) × Nat) :=
  let inv := xInv prog
  let n := prog.blocks.length
  let k := (n + c - 1) / c
  let blocks := prog.blocks.zipIdx
  let accs := (List.range (k + 1)).map fun i => (blocks.take (i * c)).foldl (xIterF prog) (xInit prog)
  if !(xIter prog (xInit prog) == inv) then none
  else if !(xCheck prog inv) then none
  else if inv == xInit prog then none
  else
    let masks := (List.range (k - 1)).map fun i => (accs.getD (i + 1) []).map (fun l => !l.isEmpty)
    if (List.range (k - 1)).all (fun i => maskInv inv (masks.getD i []) == accs.getD (i + 1) []) then
      some (inv, masks, k)
    else none

/-- The decidable side of the candidate's theorem (evaluated, not kernel-checked). -/
def quickCheck (fam : Fam) (hk : HKernel) : List (String × Bool) :=
  let gk := lowerHKernel hk
  let cprog := compileKernel gk
  [ ("schedEquivK", Sched.schedEquivK 8 fam.refHK hk)
  , ("sync", (checkSyncAuto gk.arch emptyAbs gk.body).isSome)
  , ("cfgAsyncCheck", hk.cfgAsyncCheck 8)
  , ("progInflightWf", progInflightWf cprog)
  , ("wgpTailCheck", wgpTailCheck cprog) ]

def chunkSize : Nat := 100

/-- Text of the certificate module for candidate `id` (a Lean identifier), kernel expression
`hkExpr` (must evaluate to `hk`), family `fam`. `none` if a check fails. -/
def certModule (modName id hkExpr : String) (fam : Fam) (hk : HKernel) : Except String String := do
  for (nm, ok) in quickCheck fam hk do
    if !ok then throw s!"{id}: {nm} fails"
  let prog := compileKernel (lowerHKernel hk)
  let some (inv, masks, k) := chunkData prog chunkSize
    | throw s!"{id}: crossCheck certificate not available (check fails or needs more than one pass)"
  let c := chunkSize
  let P := s!"{id}_prog"
  let passes := (List.range k).map fun i =>
    s!"theorem {id}_pass_{i} : (({P}.blocks.zipIdx.drop ({i} * {c})).take {c}).foldl\n" ++
    s!"    (xIterF {P}) ({id}_acc {i}) = {id}_acc ({i} + 1) := by decide +kernel\n"
  let checks := (List.range k).map fun i =>
    s!"theorem {id}_check_{i} : (((List.range {P}.blocks.length).drop ({i} * {c})).take {c}).all\n" ++
    s!"    (xCheckF {P} {id}_xinv) = true := by decide +kernel\n"
  let passAlts := String.join ((List.range k).map fun i => s!"      | {i}, _ => {id}_pass_{i}\n")
  let checkAlts := String.join ((List.range k).map fun i => s!"      | {i}, _ => {id}_check_{i}\n")
  let ko := fam.kOff
  let hdr := "/-\nCopyright (c) 2026 OpLean contributors. All rights reserved.\n" ++
    "Released under Apache 2.0 license.\n-/\n\nmodule\n\n" ++
    "public import OpLean.High.SchedInflight\npublic import OpLean.High.SchedCands\n" ++
    "public import OpLean.High.InflightCrossCerts\n\n" ++
    s!"/-!\n# Certificate for schedule candidate `{id}` (`{modName}`)\n\n" ++
    s!"Generated by `OpLeanTool.SchedCertGen.certModule`. Kernel: `{hkExpr}`; reference: `{fam.refName}`.\n" ++
    s!"{prog.blocks.length} blocks, {k} chunks of {c}.\n-/\n\n" ++
    "@[expose] public section\n\nset_option Elab.async false\nset_option maxRecDepth 16384\n" ++
    "set_option maxHeartbeats 32000000\n\nnamespace OpLean.High.SchedCerts\n\n" ++
    "open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Examples\n\n"
  let body :=
    s!"/-- The candidate kernel. -/\ndef {id}_hk : HKernel := {hkExpr}\n\n" ++
    s!"/-- The compiled candidate. -/\ndef {P} : Cdna3Program := compileKernel (lowerHKernel {id}_hk)\n\n" ++
    s!"/-- Schedule equivalence to the proved reference (`Sched.schedEquivK`). -/\n" ++
    s!"theorem {id}_sched : Sched.schedEquivK 8 {fam.refName} {id}_hk = true := by decide +kernel\n\n" ++
    s!"theorem {id}_sync : (checkSyncAuto (lowerHKernel {id}_hk).arch emptyAbs (lowerHKernel {id}_hk).body).isSome = true := by\n  decide +kernel\n\n" ++
    s!"theorem {id}_cfgAsync : {id}_hk.cfgAsyncCheck 8 = true := by decide +kernel\n\n" ++
    s!"theorem {id}_progWf : progInflightWf (compileKernel (lowerHKernel {id}_hk)) = true := by decide +kernel\n\n" ++
    s!"theorem {id}_wgpTail : wgpTailCheck (compileKernel (lowerHKernel {id}_hk)) = true := by decide +kernel\n\n" ++
    s!"/-- The `crossCheck` invariant (computed by `xInv`). -/\ndef {id}_xinv : List (List XState) :=\n  {invStr inv}\n\n" ++
    s!"/-- Blocks holding their state after each chunk of the first pass. -/\ndef {id}_masks : List (List Bool) :=\n  {masksStr masks}\n\n" ++
    s!"/-- The state of the first pass after `i` chunks. -/\ndef {id}_acc (i : Nat) : List (List XState) :=\n" ++
    s!"  if i = 0 then xInit {P} else if i = {k} then {id}_xinv\n" ++
    s!"  else maskInv {id}_xinv ({id}_masks.getD (i - 1) [])\n\n" ++
    "\n".intercalate passes ++ "\n" ++
    s!"theorem {id}_xIter : xIter {P} (xInit {P}) = {id}_xinv := by\n" ++
    s!"  rw [xIter_of_chunks (prog := {P}) {c} {k} {id}_acc rfl\n" ++
    "    (fun i hi => match i, hi with\n" ++ passAlts ++
    s!"      | _ + {k}, h => absurd h (by omega))\n    (by decide +kernel)]\n  rfl\n\n" ++
    "\n".intercalate checks ++ "\n" ++
    s!"theorem {id}_xCheck : xCheck {P} {id}_xinv = true :=\n" ++
    s!"  xCheck_of_chunks {c} {k} (by decide +kernel)\n" ++
    "    (fun i hi => match i, hi with\n" ++ checkAlts ++
    s!"      | _ + {k}, h => absurd h (by omega))\n    (by decide +kernel)\n\n" ++
    s!"theorem {id}_crossCheck : crossCheck (compileKernel (lowerHKernel {id}_hk)) = true :=\n" ++
    s!"  crossCheck_of (prog := {P}) {id}_xIter (by decide +kernel) {id}_xCheck\n\n" ++
    s!"theorem {id}_inflightCheck : {id}_hk.inflightCheck 8 = true :=\n" ++
    s!"  HKernel.inflightCheck_of {id}_cfgAsync {id}_progWf {id}_wgpTail {id}_crossCheck\n\n" ++
    s!"/-- **In-flight end-to-end correctness of schedule candidate `{id}`** (via `{fam.thm}`). -/\n" ++
    s!"theorem {id}_inflight_refines_hbm_bv [HwFp]\n" ++
    "    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)\n" ++
    s!"    (hka : HKernelKernargMatches {id}_hk ptrs u32s kernarg)\n" ++
    "    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat) (Amat BmatT : Nat → Nat → BitVec 16)\n" ++
    s!"    (hInitA : ∀ r j, r < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + {ko}) →\n" ++
    "      hbmInit (ptrs 0 + BitVec.ofNat 64 (2 * ((128 * wgY + r) * (u32s 0).toNat + 2 * j))) =\n" ++
    "        packBf16Pair (Amat (128 * wgY + r) (2 * j)) (Amat (128 * wgY + r) (2 * j + 1)))\n" ++
    s!"    (hInitB : ∀ c j, c < 128 → 2 * j < 16 * (2 * (u32s 2).toNat + {ko}) →\n" ++
    "      hbmInit (ptrs 1 + BitVec.ofNat 64 (2 * ((128 * wgX + c) * (u32s 0).toNat + 2 * j))) =\n" ++
    "        packBf16Pair (BmatT (128 * wgX + c) (2 * j)) (BmatT (128 * wgX + c) (2 * j + 1)))\n" ++
    s!"    (hBoundA : 2 * ((128 * wgY + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + {ko}) + 16)) < 2 ^ 32)\n" ++
    s!"    (hBoundB : 2 * ((128 * wgX + 128) * (u32s 0).toNat + (16 * (2 * (u32s 2).toNat + {ko}) + 16)) < 2 ^ 32)\n" ++
    "    (hN128 : 128 * wgX + 128 ≤ (u32s 1).toNat)\n" ++
    "    (hBoundC : 4 * ((128 * wgY + 128) * (u32s 1).toNat + (128 * wgX + 128)) < 2 ^ 32) :\n" ++
    "    ∀ stF : BvWorkgroupState 8 32,\n" ++
    s!"      InflightFtRun (elideFallthrough (compileKernel (lowerHKernel {id}_hk)))\n" ++
    s!"        (abiInitBvWorkgroupState 8 32 (buildAbiConfig {id}_hk) hbmInit\n" ++
    "          kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF →\n" ++
    "        (∀ r c : Nat, r < 128 → c < 128 →\n" ++
    "          stF.hbm (ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c)))) =\n" ++
    s!"            wmmaBlockDotBv Amat BmatT (2 * (u32s 2).toNat + {ko}) (128 * wgY + r) (128 * wgX + c)) ∧\n" ++
    "        (∀ a : BitVec 64,\n" ++
    "          (∀ r c : Nat, r < 128 → c < 128 →\n" ++
    "            ptrs 2 + BitVec.ofNat 64 (4 * ((128 * wgY + r) * (u32s 1).toNat + (128 * wgX + c))) ≠ a) →\n" ++
    "          stF.hbm a = hbmInit a) :=\n" ++
    s!"  {fam.thm} {id}_sched {id}_inflightCheck\n" ++
    s!"    (cfgSafe_of_checkSyncAuto_isSome {id}_sync) ptrs u32s kernarg hka hbmInit wgX wgY wgZ Amat BmatT\n" ++
    "    hInitA hInitB hBoundA hBoundB hN128 hBoundC\n\n" ++
    "end OpLean.High.SchedCerts\n"
  return hdr ++ body

/-- Lean list literal of naturals. -/
def natListStr (p : List Nat) : String := "[" ++ ", ".intercalate (p.map toString) ++ "]"

/-- Identifier-safe version of a tag. -/
def identOf (tag : String) : String :=
  String.ofList (tag.toList.map fun ch => if ch.isAlphanum then ch else '_')

/-- Module name for a candidate tag. -/
def modOf (tag : String) : String :=
  "Sc_" ++ identOf tag

end OpLeanTool.SchedCertGen
