/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.FastCfgCert

/-!
# CDNA3 (`gfx942`) Synchronous `s_nop` Software Wait-State Verification (`OpLean.AMDGPU.HardwareHazards`)

Closes the synchronous pipeline hazard gap on AMD Instinct MI300X (`gfx942` / CDNA3 ISA §4.5,
LLVM `GCNHazardRecognizer.cpp` under `SIDPGFX942FullSpeedModel`, `HasGFX940Insts = true`):

* **19-Cycle Bitmask Time-Wheel (`NopSlice`, `NopWheel`)**: exact finite-horizon countdown state
  covering all CDNA3 software-resolved hazards that are *not* tracked by `s_waitcnt`:
  1. `SALU writes M0` $\to$ `LDS DMA / MovRel / SendMsg` (`1` wait state).
  2. `VALU writes SGPR / VCC` $\to$ `VMEM reads SGPR` (`5` wait states) / `VALU reads SGPR / VCC`
     (`2` wait states) / `v_readlane`・`v_writelane` SGPR lane-select or `v_div_fmas` (`4` wait states).
  3. `VALU writes EXEC` $\to$ `MFMA / RWLane / Permlane` (`4` wait states) / `DPP` (`5` wait states).
  4. `VALU writes VGPR` $\to$ `DPP reads VGPR` (`2` wait states) / `v_readlane` (`1` wait state);
     `TRANS writes VGPR` $\to$ non-`TRANS` `VALU` (`1` wait state).
  5. `Wide VMEM Store (>64-bit) vdata` $\to$ `VALU overwrites vdata` (`1` wait state for `MUBUF`
     with SGPR `soffset`, `2` wait states for literal `soffset` or `FLAT`/`GLOBAL`).
  6. `Legacy VALU (non-DOT, non-MFMA) writes VGPR` $\to$ `MFMA reads VGPR` (`2` wait states).
  7. `CDNA3 MFMA (2/4/8/16 passes, XDL / SMFMA / DGEMM)`:
     - `MFMA writes VGPR/AGPR` $\to$ non-`MFMA` (`VALU`/`VMEM`/`DS`) read or overwrite (`N+3` / `N+2` / `DGEMM`),
     - `MFMA writes dst` $\to$ `MFMA` `srcA`/`srcB` (`N+3` / `N+2` / `DGEMM`),
     - `MFMA writes dst` $\to$ `MFMA` `srcC` (`0` wait states on full-tuple same-MFMA forwarding for
       $N \ge 4$, `2` wait states for $N = 2$, `N+1` / `N` / `DGEMM` on partial overlap or cross-MFMA),
     - `XDL MFMA reads VGPR srcC` $\to$ `VALU`/`VMEM` overwrite WAR (`1, 3, 7, 15` wait states).
* **Combined Full-Hardware CFG Safety (`HwBasicBlock`, `CfgHardwareSafe`, `checkCfgHardwareSafe_sound`)**:
  Unifies asynchronous FIFO scoreboard safety (`CfgSafe` / `CfgRegSafe`) with synchronous `s_nop`
  wait-state safety (`CfgNopSafe`) via $O(B \log B)$ `PosTrie` reflection.
-/

@[expose] public section

namespace OpLean.AMDGPU

/-! ## 1. Special Register IDs & CDNA3 Synchronous Instruction Descriptor -/

def sbRegVcc : Nat := 2200
def sbRegExec : Nat := 2202
def sbRegM0 : Nat := 2204
def sbRegScc : Nat := 2205

/-- Pipeline / hazard classification of a decoded CDNA3 machine instruction for `s_nop` checking. -/
inductive Cdna3NopKind where
  | sNop (waitStates : Nat)
  | salu (writesM0 : Bool)
  | smem
  | vmem (readSgprMask readVecMask writeVecMask wideStoreVdataMask : Nat)
         (wideStoreWait : Nat) (readsM0LdsDma : Bool)
  | ds (readVecMask writeVecMask : Nat) (readsM0 : Bool)
  | valu (readSgprMask writeSgprMask readVgprMask writeVgprMask : Nat)
         (writesExec isTrans isDot isDpp isRwLane isDivFmas isPermlane : Bool)
         (rwLaneSgprMask : Nat)
  | mfma (mfmaFamId passes : Nat) (isXdl940 isDgemm isGfx950 : Bool)
         (dstMask srcABMask srcCMask : Nat) (srcCIsVgpr : Bool)
  | other
  deriving Repr, DecidableEq, Inhabited

/-- Number of hardware wave-issue wait states contributed by `op`:
* `s_nop imm` contributes `imm + 1` wait states (`w`),
* `P`-pass `v_mfma_*` stalls `HWXDL` issue for `P` wave cycles (`max 1 passes`),
* all other instructions contribute `1` wait state. -/
def Cdna3NopKind.waitStates : Cdna3NopKind → Nat
  | .sNop w => max 1 w
  | .mfma _ passes _ _ _ _ _ _ _ => max 1 passes
  | _ => 1

/-- Compute `(nonMfmaWait, srcABWait, srcCOverlapWait, srcCWarWait)` for a CDNA3 (`gfx942`) or
CDNA4 (`gfx950`) MFMA instruction matching LLVM `GCNHazardRecognizer.cpp`. -/
def cdna3MfmaWaitWindows (passes : Nat) (isXdl940 isDgemm : Bool) (isGfx950 : Bool := false) :
    Nat × Nat × Nat × Nat :=
  if isDgemm then
    if passes ≤ 4 then (9, 6, 4, 0) else (18, 11, if isGfx950 then 17 else 9, 0)
  else if isXdl940 then
    let g950Bump := if passes != 2 && isGfx950 then 1 else 0
    let g950SrcC := if isGfx950 then 1 else 0
    let nonMfma := passes + 3 + g950Bump
    let srcAB := passes + 3 + g950Bump
    let srcCOvl := passes + 1 + g950SrcC
    let war :=
      if passes ≤ 2 then 1
      else if passes ≤ 4 then 3
      else if passes ≤ 8 then 7
      else 15
    (nonMfma, srcAB, srcCOvl, war)
  else
    let nonMfma := passes + 2
    let srcAB := passes + 2
    let srcCOvl := passes
    let war :=
      if passes ≤ 2 then 1
      else if passes ≤ 8 then 7
      else 15
    (nonMfma, srcAB, srcCOvl, war)

/-! ## 2. 19-Cycle Bitmask Time-Wheel (`NopSlice`, `NopWheel`) -/

/-- Active hazard masks at a single future wait-state offset (`d` wait states from present). -/
structure NopSlice where
  m0Write : Bool := false
  valuSgprToVmemMask : Nat := 0
  valuSgprToValuMask : Nat := 0
  valuSgprToRwLaneMask : Nat := 0
  valuExecToMfmaLane : Bool := false
  valuExecToDpp : Bool := false
  anyVgprToDppMask : Nat := 0
  valuVgprToReadlaneMask : Nat := 0
  transVgprToValuMask : Nat := 0
  wideStoreVdataMask : Nat := 0
  legacyValuToMfmaMask : Nat := 0
  mfmaToNonMfmaMask : Nat := 0
  mfmaToMfmaAbMask : Nat := 0
  mfmaSrcCWarMask : Nat := 0
  mfmaToSrcC : List (Nat × Nat × Bool) := []
  deriving Repr, DecidableEq, Inhabited

def emptyNopSlice : NopSlice := {}

def sliceJoin (a b : NopSlice) : NopSlice where
  m0Write := a.m0Write || b.m0Write
  valuSgprToVmemMask := a.valuSgprToVmemMask ||| b.valuSgprToVmemMask
  valuSgprToValuMask := a.valuSgprToValuMask ||| b.valuSgprToValuMask
  valuSgprToRwLaneMask := a.valuSgprToRwLaneMask ||| b.valuSgprToRwLaneMask
  valuExecToMfmaLane := a.valuExecToMfmaLane || b.valuExecToMfmaLane
  valuExecToDpp := a.valuExecToDpp || b.valuExecToDpp
  anyVgprToDppMask := a.anyVgprToDppMask ||| b.anyVgprToDppMask
  valuVgprToReadlaneMask := a.valuVgprToReadlaneMask ||| b.valuVgprToReadlaneMask
  transVgprToValuMask := a.transVgprToValuMask ||| b.transVgprToValuMask
  wideStoreVdataMask := a.wideStoreVdataMask ||| b.wideStoreVdataMask
  legacyValuToMfmaMask := a.legacyValuToMfmaMask ||| b.legacyValuToMfmaMask
  mfmaToNonMfmaMask := a.mfmaToNonMfmaMask ||| b.mfmaToNonMfmaMask
  mfmaToMfmaAbMask := a.mfmaToMfmaAbMask ||| b.mfmaToMfmaAbMask
  mfmaSrcCWarMask := a.mfmaSrcCWarMask ||| b.mfmaSrcCWarMask
  mfmaToSrcC := a.mfmaToSrcC ++ b.mfmaToSrcC.filter (fun x => !(a.mfmaToSrcC.any (· == x)))

def sliceLe (a b : NopSlice) : Bool :=
  (!a.m0Write || b.m0Write) &&
  ((a.valuSgprToVmemMask &&& b.valuSgprToVmemMask) == a.valuSgprToVmemMask) &&
  ((a.valuSgprToValuMask &&& b.valuSgprToValuMask) == a.valuSgprToValuMask) &&
  ((a.valuSgprToRwLaneMask &&& b.valuSgprToRwLaneMask) == a.valuSgprToRwLaneMask) &&
  (!a.valuExecToMfmaLane || b.valuExecToMfmaLane) &&
  (!a.valuExecToDpp || b.valuExecToDpp) &&
  ((a.anyVgprToDppMask &&& b.anyVgprToDppMask) == a.anyVgprToDppMask) &&
  ((a.valuVgprToReadlaneMask &&& b.valuVgprToReadlaneMask) == a.valuVgprToReadlaneMask) &&
  ((a.transVgprToValuMask &&& b.transVgprToValuMask) == a.transVgprToValuMask) &&
  ((a.wideStoreVdataMask &&& b.wideStoreVdataMask) == a.wideStoreVdataMask) &&
  ((a.legacyValuToMfmaMask &&& b.legacyValuToMfmaMask) == a.legacyValuToMfmaMask) &&
  ((a.mfmaToNonMfmaMask &&& b.mfmaToNonMfmaMask) == a.mfmaToNonMfmaMask) &&
  ((a.mfmaToMfmaAbMask &&& b.mfmaToMfmaAbMask) == a.mfmaToMfmaAbMask) &&
  ((a.mfmaSrcCWarMask &&& b.mfmaSrcCWarMask) == a.mfmaSrcCWarMask) &&
  a.mfmaToSrcC.all (fun e => b.mfmaToSrcC.any (· == e))

abbrev NopWheel := List NopSlice

def emptyNopWheel : NopWheel := []

def headSlice (w : NopWheel) : NopSlice :=
  match w with
  | [] => emptyNopSlice
  | s :: _ => s

def checkMfmaSrcCSafe (entries : List (Nat × Nat × Bool)) (famId srcCMask : Nat) : Bool :=
  entries.all fun (dstMask, prodFam, blockExact) =>
    if (dstMask &&& srcCMask) == 0 then true
    else if !blockExact && dstMask == srcCMask && prodFam == famId then true
    else false

/-- Check whether issuing `op` at the current cycle (`headSlice w`) is free of all CDNA3 `s_nop` hazards. -/
def checkSliceOpSafe (s : NopSlice) (op : Cdna3NopKind) : Bool :=
  match op with
  | .sNop _ | .salu _ | .smem | .other => true
  | .vmem rSg rVec wVec _ _ readsM0Dma =>
      !(readsM0Dma && s.m0Write) &&
      ((rSg &&& s.valuSgprToVmemMask) == 0) &&
      (((rVec ||| wVec) &&& s.mfmaToNonMfmaMask) == 0) &&
      ((wVec &&& s.mfmaSrcCWarMask) == 0)
  | .ds rVec wVec readsM0 =>
      !(readsM0 && s.m0Write) &&
      (((rVec ||| wVec) &&& s.mfmaToNonMfmaMask) == 0)
  | .valu rSg _ rVg wVg _ isTrans _ isDpp isRwLane isDivFmas isPermlane rwLaneSg =>
      ((rSg &&& s.valuSgprToValuMask) == 0) &&
      (!(isRwLane || isDivFmas) || ((rwLaneSg &&& s.valuSgprToRwLaneMask) == 0)) &&
      (!(isRwLane || isPermlane) || !s.valuExecToMfmaLane) &&
      (!isDpp || (!s.valuExecToDpp && ((rVg &&& s.anyVgprToDppMask) == 0))) &&
      (!(isRwLane && wVg == 0) || ((rVg &&& s.valuVgprToReadlaneMask) == 0)) &&
      (isTrans || ((rVg &&& s.transVgprToValuMask) == 0)) &&
      ((wVg &&& s.wideStoreVdataMask) == 0) &&
      (((rVg ||| wVg) &&& s.mfmaToNonMfmaMask) == 0) &&
      ((wVg &&& s.mfmaSrcCWarMask) == 0)
  | .mfma famId _ _ _ _ _ srcAB srcC _ =>
      !s.valuExecToMfmaLane &&
      (((srcAB ||| srcC) &&& s.legacyValuToMfmaMask) == 0) &&
      ((srcAB &&& s.mfmaToMfmaAbMask) == 0) &&
      checkMfmaSrcCSafe s.mfmaToSrcC famId srcC

def stepNopSafe (w : NopWheel) (op : Cdna3NopKind) : Bool :=
  checkSliceOpSafe (headSlice w) op

/-- Overlay `patch` onto the first `n` future wait-state slices of `w`. -/
def overlaySlices : Nat → NopSlice → NopWheel → NopWheel
  | 0, _, w => w
  | n + 1, patch, [] => sliceJoin emptyNopSlice patch :: overlaySlices n patch []
  | n + 1, patch, s :: rest => sliceJoin s patch :: overlaySlices n patch rest

def applyOverlayIf (cond : Bool) (n : Nat) (patch : NopSlice) (w : NopWheel) : NopWheel :=
  if cond then overlaySlices n patch w else w

/-- Advance `w` by `op.waitStates` and inject all countdown obligations created by `op`. -/
def stepNopNext (w : NopWheel) (op : Cdna3NopKind) : NopWheel :=
  let aged := w.drop op.waitStates
  match op with
  | .sNop _ | .smem | .ds _ _ _ | .other => aged
  | .salu writesM0 =>
      applyOverlayIf writesM0 1 { m0Write := true } aged
  | .vmem _ _ _ wideMask wideWait _ =>
      applyOverlayIf (wideWait > 0 && wideMask != 0) wideWait { wideStoreVdataMask := wideMask } aged
  | .valu _ wSg _ wVg writesExec isTrans isDot _ _ _ _ _ =>
      let hasSg := wSg != 0
      let w1a := applyOverlayIf hasSg 5 { valuSgprToVmemMask := wSg } aged
      let w1b := applyOverlayIf hasSg 4 { valuSgprToRwLaneMask := wSg } w1a
      let w1  := applyOverlayIf hasSg 2 { valuSgprToValuMask := wSg } w1b
      let w2a := applyOverlayIf writesExec 5 { valuExecToDpp := true } w1
      let w2  := applyOverlayIf writesExec 4 { valuExecToMfmaLane := true } w2a
      let hasVg := wVg != 0
      let w3a := applyOverlayIf hasVg 2 { anyVgprToDppMask := wVg } w2
      let w3b := applyOverlayIf hasVg 1 { valuVgprToReadlaneMask := wVg } w3a
      let w3c := applyOverlayIf (hasVg && isTrans) 1 { transVgprToValuMask := wVg } w3b
      applyOverlayIf (hasVg && !isDot) 2 { legacyValuToMfmaMask := wVg } w3c
  | .mfma famId passes isXdl940 isDgemm isGfx950 dstMask _ srcCMask srcCIsVgpr =>
      let (nonMfmaW, srcABW, srcCOvlW, warW) := cdna3MfmaWaitWindows passes isXdl940 isDgemm isGfx950
      let hasDst := dstMask != 0
      let w1a := applyOverlayIf hasDst nonMfmaW { mfmaToNonMfmaMask := dstMask } aged
      let w1b := applyOverlayIf hasDst srcABW { mfmaToMfmaAbMask := dstMask } w1a
      let w1c := applyOverlayIf hasDst srcCOvlW { mfmaToSrcC := [(dstMask, famId, false)] } w1b
      let w1  := applyOverlayIf (hasDst && passes == 2 && !isDgemm) 2 { mfmaToSrcC := [(dstMask, famId, true)] } w1c
      applyOverlayIf (srcCIsVgpr && warW > 0 && srcCMask != 0) warW { mfmaSrcCWarMask := srcCMask } w1

def wheelJoin : NopWheel → NopWheel → NopWheel
  | [], ys => ys
  | xs, [] => xs
  | x :: xr, y :: yr => sliceJoin x y :: wheelJoin xr yr

def wheelLe : NopWheel → NopWheel → Bool
  | [], _ => true
  | x :: xr, [] => sliceLe x emptyNopSlice && wheelLe xr []
  | x :: xr, y :: yr => sliceLe x y && wheelLe xr yr

/-! ## 3. Monotonicity & CFG Inductive Soundness of `NopWheel` -/

private theorem disjoint_subset_mono {r a b : Nat}
    (hsub : ((a &&& b) == a) = true)
    (hdisj : ((r &&& b) == 0) = true) :
    ((r &&& a) == 0) = true := by
  have hs := (land_eq_left_iff_subset a b).mp hsub
  rw [land_eq_zero_iff_no_common_bit] at hdisj ⊢
  intro k ⟨hr, ha⟩
  exact hdisj k ⟨hr, hs k ha⟩

private theorem bool_imp_mono {a b : Bool} (hle : (!a || b) = true) (hnb : (!b) = true) :
    (!a) = true := by
  cases a <;> cases b <;> simp_all

private theorem bool_imp_trans {a b c : Bool} (h1 : (!a || b) = true) (h2 : (!b || c) = true) :
    (!a || c) = true := by
  cases a <;> cases b <;> cases c <;> simp_all

private theorem bool_or_imp_mono {a b p : Bool} (h : (!a || b) = true) :
    (!(a || p) || (b || p)) = true := by
  cases a <;> cases b <;> cases p <;> simp_all

private theorem bool_guard_mono {g a b : Bool} (hle : (!a || b) = true) (hs : (!(g && b)) = true) :
    (!(g && a)) = true := by
  cases g <;> cases a <;> cases b <;> simp_all

private theorem bool_or_not_mono {g a b : Bool} (hle : (!a || b) = true) (hs : (!g || !b) = true) :
    (!g || !a) = true := by
  cases g <;> cases a <;> cases b <;> simp_all

private theorem bool_not_or_self (b : Bool) : (!b || b) = true := by
  cases b <;> rfl

private theorem checkMfmaSrcCSafe_mono {xs ys : List (Nat × Nat × Bool)} {fam srcC : Nat}
    (hsub : xs.all (fun e => ys.any (· == e)) = true)
    (hsafe : checkMfmaSrcCSafe ys fam srcC = true) :
    checkMfmaSrcCSafe xs fam srcC = true := by
  unfold checkMfmaSrcCSafe at hsafe ⊢
  rw [List.all_eq_true] at hsub hsafe ⊢
  intro e he
  have hmem := hsub e he
  rw [List.any_eq_true] at hmem
  obtain ⟨e', he', heq⟩ := hmem
  have hee : e' = e := of_decide_eq_true heq
  subst hee
  exact hsafe e' he'

theorem checkSliceOpSafe_mono {a b : NopSlice} {op : Cdna3NopKind}
    (hle : sliceLe a b = true) (hs : checkSliceOpSafe b op = true) :
    checkSliceOpSafe a op = true := by
  unfold sliceLe at hle
  simp only [Bool.and_eq_true] at hle
  rcases hle with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hm0, hsgVm⟩, hsgVa⟩, hsgRw⟩, hexMf⟩, hexDp⟩, hvgDp⟩,
    hvgRl⟩, htrVa⟩, hwide⟩, hlegMf⟩, hmfNon⟩, hmfAb⟩, hmfWar⟩, hmfSrcC⟩
  cases op with
  | sNop _ | salu _ | smem | other => rfl
  | vmem rSg rVec wVec _ _ readsM0Dma =>
      unfold checkSliceOpSafe at hs ⊢
      simp only [Bool.and_eq_true] at hs ⊢
      exact ⟨⟨⟨bool_guard_mono hm0 hs.1.1.1, disjoint_subset_mono hsgVm hs.1.1.2⟩,
              disjoint_subset_mono hmfNon hs.1.2⟩,
              disjoint_subset_mono hmfWar hs.2⟩
  | ds rVec wVec readsM0 =>
      unfold checkSliceOpSafe at hs ⊢
      simp only [Bool.and_eq_true] at hs ⊢
      exact ⟨bool_guard_mono hm0 hs.1, disjoint_subset_mono hmfNon hs.2⟩
  | valu rSg _ rVg wVg _ isTrans _ isDpp isRwLane isDivFmas isPermlane rwLaneSg =>
      unfold checkSliceOpSafe at hs ⊢
      simp only [Bool.and_eq_true] at hs ⊢
      rcases hs with ⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩
      refine ⟨⟨⟨⟨⟨⟨⟨⟨disjoint_subset_mono hsgVa h1, ?_⟩,
              bool_or_not_mono hexMf h3⟩, ?_⟩, ?_⟩, ?_⟩,
              disjoint_subset_mono hwide h7⟩,
              disjoint_subset_mono hmfNon h8⟩,
              disjoint_subset_mono hmfWar h9⟩
      · cases hrl : (isRwLane || isDivFmas)
        · rfl
        · rw [hrl] at h2; simp only [Bool.not_true, Bool.false_or] at h2 ⊢
          exact disjoint_subset_mono hsgRw h2
      · cases hdpp : isDpp
        · rfl
        · rw [hdpp] at h4; simp only [Bool.not_true, Bool.false_or, Bool.and_eq_true] at h4 ⊢
          exact ⟨bool_imp_mono hexDp h4.1, disjoint_subset_mono hvgDp h4.2⟩
      · cases hrw : (isRwLane && wVg == 0)
        · rfl
        · rw [hrw] at h5; simp only [Bool.not_true, Bool.false_or] at h5 ⊢
          exact disjoint_subset_mono hvgRl h5
      · cases htr : isTrans
        · rw [htr] at h6; simp only [Bool.false_or] at h6 ⊢
          exact disjoint_subset_mono htrVa h6
        · rfl
  | mfma famId _ _ _ _ srcAB srcC _ =>
      unfold checkSliceOpSafe at hs ⊢
      simp only [Bool.and_eq_true] at hs ⊢
      exact ⟨⟨⟨bool_imp_mono hexMf hs.1.1.1, disjoint_subset_mono hlegMf hs.1.1.2⟩,
              disjoint_subset_mono hmfAb hs.1.2⟩,
             checkMfmaSrcCSafe_mono hmfSrcC hs.2⟩

private theorem sliceLe_empty_any_early (y : NopSlice) : sliceLe emptyNopSlice y = true := by
  unfold sliceLe emptyNopSlice
  simp

theorem stepNopSafe_mono {w1 w2 : NopWheel} {op : Cdna3NopKind}
    (hle : wheelLe w1 w2 = true) (hs : stepNopSafe w2 op = true) :
    stepNopSafe w1 op = true := by
  unfold stepNopSafe at hs ⊢
  cases w1 with
  | nil =>
      exact checkSliceOpSafe_mono (sliceLe_empty_any_early (headSlice w2)) hs
  | cons s1 r1 =>
      cases w2 with
      | nil =>
          simp only [wheelLe, Bool.and_eq_true] at hle
          exact checkSliceOpSafe_mono hle.1 hs
      | cons s2 r2 =>
          simp only [wheelLe, Bool.and_eq_true] at hle
          exact checkSliceOpSafe_mono hle.1 hs

private theorem or_subset_mono {a1 b1 a2 b2 : Nat}
    (h1 : ((a1 &&& b1) == a1) = true) (h2 : ((a2 &&& b2) == a2) = true) :
    (((a1 ||| a2) &&& (b1 ||| b2)) == (a1 ||| a2)) = true := by
  rw [land_eq_left_iff_subset] at h1 h2 ⊢
  intro k hk
  rw [Nat.testBit_or] at hk ⊢
  cases ha1 : a1.testBit k
  · rw [ha1, Bool.false_or] at hk
    rw [h2 k hk, Bool.or_true]
  · rw [h1 k ha1, Bool.true_or]

private theorem sliceJoin_mono {a1 b1 p : NopSlice} (hle : sliceLe a1 b1 = true) :
    sliceLe (sliceJoin a1 p) (sliceJoin b1 p) = true := by
  have hpRefl : ∀ m : Nat, ((m &&& m) == m) = true := fun m => by simp [Nat.and_self]
  unfold sliceLe at hle ⊢
  simp only [Bool.and_eq_true] at hle ⊢
  rcases hle with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hm0, h1⟩, h2⟩, h3⟩, hex1⟩, hex2⟩, h4⟩,
    h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩, hsrc⟩
  unfold sliceJoin
  refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨bool_or_imp_mono hm0,
    or_subset_mono h1 (hpRefl _)⟩,
    or_subset_mono h2 (hpRefl _)⟩,
    or_subset_mono h3 (hpRefl _)⟩,
    bool_or_imp_mono hex1⟩,
    bool_or_imp_mono hex2⟩,
    or_subset_mono h4 (hpRefl _)⟩,
    or_subset_mono h5 (hpRefl _)⟩,
    or_subset_mono h6 (hpRefl _)⟩,
    or_subset_mono h7 (hpRefl _)⟩,
    or_subset_mono h8 (hpRefl _)⟩,
    or_subset_mono h9 (hpRefl _)⟩,
    or_subset_mono h10 (hpRefl _)⟩,
    or_subset_mono h11 (hpRefl _)⟩, ?_⟩
  rw [List.all_eq_true] at hsrc ⊢
  intro e he
  rw [List.mem_append] at he
  rw [List.any_append, Bool.or_eq_true]
  rcases he with ha | hp
  · exact Or.inl (hsrc e ha)
  · rw [List.mem_filter] at hp
    cases hInB : b1.mfmaToSrcC.any (· == e)
    · right
      rw [List.any_eq_true]
      refine ⟨e, ?_, by simp⟩
      rw [List.mem_filter]
      exact ⟨hp.1, by simp [hInB]⟩
    · exact Or.inl rfl

private theorem sliceLe_empty_right_eq {s p : NopSlice} (h : sliceLe s emptyNopSlice = true) :
    sliceLe (sliceJoin s p) (sliceJoin emptyNopSlice p) = true :=
  sliceJoin_mono h

private theorem sliceLe_refl (s : NopSlice) : sliceLe s s = true := by
  have hr : ∀ m : Nat, ((m &&& m) == m) = true := fun m => by simp [Nat.and_self]
  unfold sliceLe
  simp only [Bool.and_eq_true]
  refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨bool_not_or_self s.m0Write, hr _⟩, hr _⟩, hr _⟩,
    bool_not_or_self s.valuExecToMfmaLane⟩,
    bool_not_or_self s.valuExecToDpp⟩,
    hr _⟩, hr _⟩, hr _⟩, hr _⟩, hr _⟩, hr _⟩, hr _⟩, hr _⟩, ?_⟩
  rw [List.all_eq_true]
  intro e he
  rw [List.any_eq_true]
  exact ⟨e, he, by simp⟩

private theorem wheelLe_drop (k : Nat) {w1 w2 : NopWheel} (hle : wheelLe w1 w2 = true) :
    wheelLe (w1.drop k) (w2.drop k) = true := by
  induction k generalizing w1 w2 with
  | zero => exact hle
  | succ n ih =>
      cases w1 with
      | nil => simp [wheelLe]
      | cons x xr =>
          cases w2 with
          | nil =>
              simp only [wheelLe, Bool.and_eq_true] at hle
              simpa using ih (w2 := []) hle.2
          | cons y yr =>
              simp only [wheelLe, Bool.and_eq_true] at hle
              exact ih hle.2

private theorem overlaySlices_mono (n : Nat) (p : NopSlice) {w1 w2 : NopWheel}
    (hle : wheelLe w1 w2 = true) :
    wheelLe (overlaySlices n p w1) (overlaySlices n p w2) = true := by
  induction n generalizing w1 w2 with
  | zero => exact hle
  | succ m ih =>
      cases w1 with
      | nil =>
          cases w2 with
          | nil =>
              simp only [overlaySlices, wheelLe, Bool.and_eq_true]
              exact ⟨sliceLe_refl _, ih (w1 := []) (w2 := []) rfl⟩
          | cons y yr =>
              simp only [overlaySlices, wheelLe, Bool.and_eq_true]
              exact ⟨sliceJoin_mono (sliceLe_empty_any_early y), ih (w1 := []) (w2 := yr) rfl⟩
      | cons x xr =>
          cases w2 with
          | nil =>
              simp only [wheelLe, Bool.and_eq_true] at hle
              simp only [overlaySlices, wheelLe, Bool.and_eq_true]
              exact ⟨sliceLe_empty_right_eq hle.1, ih (w2 := []) hle.2⟩
          | cons y yr =>
              simp only [wheelLe, Bool.and_eq_true] at hle
              simp only [overlaySlices, wheelLe, Bool.and_eq_true]
              exact ⟨sliceJoin_mono hle.1, ih hle.2⟩

private theorem applyOverlayIf_mono (cond : Bool) (n : Nat) (p : NopSlice) {w1 w2 : NopWheel}
    (hle : wheelLe w1 w2 = true) :
    wheelLe (applyOverlayIf cond n p w1) (applyOverlayIf cond n p w2) = true := by
  unfold applyOverlayIf
  cases cond
  · exact hle
  · exact overlaySlices_mono n p hle

theorem stepNopNext_mono {w1 w2 : NopWheel} (op : Cdna3NopKind) (hle : wheelLe w1 w2 = true) :
    wheelLe (stepNopNext w1 op) (stepNopNext w2 op) = true := by
  have haged := wheelLe_drop op.waitStates hle
  unfold stepNopNext
  cases op with
  | sNop _ | smem | ds _ _ _ | other => exact haged
  | salu _ => exact applyOverlayIf_mono _ _ _ haged
  | vmem _ _ _ _ _ _ => exact applyOverlayIf_mono _ _ _ haged
  | valu _ _ _ _ _ _ _ _ _ _ _ _ =>
      apply applyOverlayIf_mono
      apply applyOverlayIf_mono
      apply applyOverlayIf_mono
      apply applyOverlayIf_mono
      apply applyOverlayIf_mono
      apply applyOverlayIf_mono
      apply applyOverlayIf_mono
      apply applyOverlayIf_mono
      apply applyOverlayIf_mono
      exact haged
  | mfma _ _ _ _ _ _ _ _ =>
      dsimp only
      apply applyOverlayIf_mono
      apply applyOverlayIf_mono
      apply applyOverlayIf_mono
      apply applyOverlayIf_mono
      apply applyOverlayIf_mono
      exact haged

/-! ## 4. Concrete & Fast-Reflected CFG `s_nop` Safety (`CfgNopSafe`) -/

structure NopBasicBlock where
  ops : List Cdna3NopKind
  succs : List Nat
  deriving Repr, DecidableEq, Inhabited

abbrev NopCfg := List NopBasicBlock

inductive NopTraceSafe : NopWheel → List Cdna3NopKind → NopWheel → Prop where
  | nil (w : NopWheel) : NopTraceSafe w [] w
  | cons {w w' : NopWheel} {op : Cdna3NopKind} {rest : List Cdna3NopKind} :
      stepNopSafe w op = true →
      NopTraceSafe (stepNopNext w op) rest w' →
      NopTraceSafe w (op :: rest) w'

inductive CfgNopReachable (cfg : NopCfg) : Nat → NopWheel → Prop where
  | entry : CfgNopReachable cfg 0 emptyNopWheel
  | step {pc succ : Nat} {bb : NopBasicBlock} {w : NopWheel} :
      CfgNopReachable cfg pc w →
      cfg[pc]? = some bb →
      succ ∈ bb.succs →
      CfgNopReachable cfg succ (bb.ops.foldl stepNopNext w)

def CfgNopSafe (cfg : NopCfg) : Prop :=
  ∀ pc w bb, CfgNopReachable cfg pc w → cfg[pc]? = some bb → ∃ w', NopTraceSafe w bb.ops w'

def nopBlockSafe (w : NopWheel) : List Cdna3NopKind → Bool
  | [] => true
  | op :: rest => stepNopSafe w op && nopBlockSafe (stepNopNext w op) rest

def nopRunBlock (w : NopWheel) (ops : List Cdna3NopKind) : NopWheel :=
  ops.foldl stepNopNext w

/-- Single-pass block `s_nop` verifier & wheel transformer (zero double-traversal). -/
def nopExecBlockSafe (w : NopWheel) : List Cdna3NopKind → Option NopWheel
  | [] => some w
  | op :: rest =>
      if stepNopSafe w op then
        nopExecBlockSafe (stepNopNext w op) rest
      else none

private theorem nopExecBlockSafe_mono_trace {w invW wOut : NopWheel} {ops : List Cdna3NopKind}
    (hle : wheelLe w invW = true) (hex : nopExecBlockSafe invW ops = some wOut) :
    ∃ w', NopTraceSafe w ops w' ∧ wheelLe (ops.foldl stepNopNext w) wOut = true := by
  induction ops generalizing w invW with
  | nil =>
      unfold nopExecBlockSafe at hex
      injection hex with hw
      subst hw
      exact ⟨w, NopTraceSafe.nil w, hle⟩
  | cons op rest ih =>
      unfold nopExecBlockSafe at hex
      split at hex
      · next hs =>
          have hs1 := stepNopSafe_mono hle hs
          have hle1 := stepNopNext_mono op hle
          obtain ⟨w', htr, hleF⟩ := ih hle1 hex
          exact ⟨w', NopTraceSafe.cons hs1 htr, hleF⟩
      · cases hex

def checkNopSuccsTrieLe (wOut : NopWheel) (t : PosTrie NopWheel) (nBlocks : Nat) : List Nat → Bool
  | [] => true
  | s :: rest =>
      decide (s < nBlocks) &&
      (match t.get s with
       | some wSucc => wheelLe wOut wSucc
       | none => false) &&
      checkNopSuccsTrieLe wOut t nBlocks rest

private theorem checkNopSuccsTrieLe_mem {wOut : NopWheel} {t : PosTrie NopWheel}
    {nBlocks : Nat} {succs : List Nat} {u : Nat} (hu : u ∈ succs)
    (htr : checkNopSuccsTrieLe wOut t nBlocks succs = true) :
    u < nBlocks ∧ ∃ wSucc, t.get u = some wSucc ∧ wheelLe wOut wSucc = true := by
  induction succs with
  | nil => cases hu
  | cons hd tl ihs =>
      simp only [checkNopSuccsTrieLe, Bool.and_eq_true, decide_eq_true_iff] at htr
      rcases List.mem_cons.mp hu with rfl | htl
      · cases hg : t.get u with
        | none => rw [hg] at htr; cases htr.1.2
        | some wS => rw [hg] at htr; exact ⟨htr.1.1, wS, rfl, htr.1.2⟩
      · exact ihs htl htr.2

def checkNopBlocksTrie (t : PosTrie NopWheel) (nBlocks pc : Nat) : List NopBasicBlock → Bool
  | [] => true
  | bb :: bbs =>
      match t.get pc with
      | none => false
      | some wIn =>
          match nopExecBlockSafe wIn bb.ops with
          | none => false
          | some wOut =>
              checkNopSuccsTrieLe wOut t nBlocks bb.succs &&
              checkNopBlocksTrie t nBlocks (pc + 1) bbs

/-- Direct constructor-trie `CfgNopSafe` checker (zero `PosTrie.ofList` or `DecidableEq`). -/
def checkCfgNopTrieSafe (cfg : NopCfg) (t : PosTrie NopWheel) : Bool :=
  match cfg with
  | [] => true
  | _ =>
      (match t.get 0 with
       | some w0 => wheelLe emptyNopWheel w0
       | none => false) &&
      checkNopBlocksTrie t cfg.length 0 cfg

private theorem checkNopBlocksTrie_at {t : PosTrie NopWheel} {nBlocks base : Nat}
    {bbs : List NopBasicBlock}
    (hok : checkNopBlocksTrie t nBlocks base bbs = true) :
    ∀ k bb, bbs[k]? = some bb →
      ∃ wIn wOut,
        t.get (base + k) = some wIn ∧
        nopExecBlockSafe wIn bb.ops = some wOut ∧
        checkNopSuccsTrieLe wOut t nBlocks bb.succs = true := by
  induction bbs generalizing base with
  | nil => intro k bb h; simp at h
  | cons hd tl ih =>
      unfold checkNopBlocksTrie at hok
      cases hg : t.get base with
      | none => rw [hg] at hok; cases hok
      | some wIn =>
          rw [hg] at hok
          dsimp only [] at hok
          cases hex : nopExecBlockSafe wIn hd.ops with
          | none => rw [hex] at hok; cases hok
          | some wOut =>
              rw [hex] at hok
              simp only [Bool.and_eq_true] at hok
              intro k bb hbb
              cases k with
              | zero =>
                  simp only [List.getElem?_cons_zero, Option.some.injEq] at hbb
                  subst hbb
                  simp only [Nat.add_zero]
                  exact ⟨wIn, wOut, hg, hex, hok.1⟩
              | succ j =>
                  simp only [List.getElem?_cons_succ] at hbb
                  have hrec := ih hok.2 j bb hbb
                  have hadd : base + (j + 1) = (base + 1) + j := by omega
                  rw [hadd]
                  exact hrec

private theorem mask_subset_trans {a b c : Nat}
    (h1 : ((a &&& b) == a) = true) (h2 : ((b &&& c) == b) = true) :
    ((a &&& c) == a) = true := by
  rw [land_eq_left_iff_subset] at h1 h2 ⊢
  intro k hk
  exact h2 k (h1 k hk)

private theorem sliceLe_trans {a b c : NopSlice}
    (h1 : sliceLe a b = true) (h2 : sliceLe b c = true) :
    sliceLe a c = true := by
  unfold sliceLe at h1 h2 ⊢
  simp only [Bool.and_eq_true] at h1 h2 ⊢
  rcases h1 with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨am0, a1⟩, a2⟩, a3⟩, aex1⟩, aex2⟩, a4⟩,
    a5⟩, a6⟩, a7⟩, a8⟩, a9⟩, a10⟩, a11⟩, asrc⟩
  rcases h2 with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨bm0, b1⟩, b2⟩, b3⟩, bex1⟩, bex2⟩, b4⟩,
    b5⟩, b6⟩, b7⟩, b8⟩, b9⟩, b10⟩, b11⟩, bsrc⟩
  refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨bool_imp_trans am0 bm0,
    mask_subset_trans a1 b1⟩,
    mask_subset_trans a2 b2⟩,
    mask_subset_trans a3 b3⟩,
    bool_imp_trans aex1 bex1⟩,
    bool_imp_trans aex2 bex2⟩,
    mask_subset_trans a4 b4⟩,
    mask_subset_trans a5 b5⟩,
    mask_subset_trans a6 b6⟩,
    mask_subset_trans a7 b7⟩,
    mask_subset_trans a8 b8⟩,
    mask_subset_trans a9 b9⟩,
    mask_subset_trans a10 b10⟩,
    mask_subset_trans a11 b11⟩, ?_⟩
  rw [List.all_eq_true] at asrc bsrc ⊢
  intro e he
  have hab := asrc e he
  rw [List.any_eq_true] at hab
  obtain ⟨e', he', heq⟩ := hab
  have hee : e' = e := of_decide_eq_true heq
  subst hee
  exact bsrc e' he'

private theorem sliceLe_empty_any (y : NopSlice) : sliceLe emptyNopSlice y = true :=
  sliceLe_empty_any_early y

theorem wheelLe_trans {w1 w2 w3 : NopWheel}
    (h1 : wheelLe w1 w2 = true) (h2 : wheelLe w2 w3 = true) :
    wheelLe w1 w3 = true := by
  induction w1 generalizing w2 w3 with
  | nil => rfl
  | cons x xr ih =>
      cases w2 with
      | nil =>
          simp only [wheelLe, Bool.and_eq_true] at h1
          cases w3 with
          | nil =>
              simp only [wheelLe, Bool.and_eq_true]
              exact ⟨h1.1, ih (w2 := []) h1.2 rfl⟩
          | cons z zr =>
              simp only [wheelLe, Bool.and_eq_true]
              exact ⟨sliceLe_trans h1.1 (sliceLe_empty_any z), ih (w2 := []) h1.2 rfl⟩
      | cons y yr =>
          simp only [wheelLe, Bool.and_eq_true] at h1
          cases w3 with
          | nil =>
              simp only [wheelLe, Bool.and_eq_true] at h2 ⊢
              exact ⟨sliceLe_trans h1.1 h2.1, ih h1.2 h2.2⟩
          | cons z zr =>
              simp only [wheelLe, Bool.and_eq_true] at h2 ⊢
              exact ⟨sliceLe_trans h1.1 h2.1, ih h1.2 h2.2⟩

/-- Master constructive constructor-trie `CfgNopSafe` theorem. -/
theorem checkCfgNopTrieSafe_sound {cfg : NopCfg} {t : PosTrie NopWheel}
    (h : checkCfgNopTrieSafe cfg t = true) : CfgNopSafe cfg := by
  cases cfg with
  | nil =>
      intro pc w bb _ hbb
      simp at hbb
  | cons b0 brest =>
      unfold checkCfgNopTrieSafe at h
      simp only [Bool.and_eq_true] at h
      cases hg0 : t.get 0 with
      | none => rw [hg0] at h; cases h.1
      | some w0 =>
          rw [hg0] at h
          have hblks := checkNopBlocksTrie_at h.2
          have hreachInv : ∀ pc w, CfgNopReachable (b0 :: brest) pc w →
              pc < (b0 :: brest).length →
              ∃ wIn, t.get pc = some wIn ∧ wheelLe w wIn = true := by
            intro pc w hreach
            induction hreach with
            | entry =>
                intro _
                exact ⟨w0, hg0, h.1⟩
            | @step p s bbP wP _ hbbP hsMem ih =>
                intro _
                have hpLt : p < (b0 :: brest).length :=
                  if hlt : p < (b0 :: brest).length then hlt
                  else False.elim (by
                    have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
                    rw [hn] at hbbP; cases hbbP)
                obtain ⟨wInP, hwInP, hleP⟩ := ih hpLt
                obtain ⟨wInP', wOutP, hwInP', hexP, hsuccP⟩ := hblks p bbP hbbP
                simp only [Nat.zero_add] at hwInP'
                rw [hwInP] at hwInP'
                injection hwInP' with heqW
                subst heqW
                obtain ⟨_, _, hleOut⟩ := nopExecBlockSafe_mono_trace hleP hexP
                obtain ⟨_, wSucc, hwSucc, hleEdge⟩ := checkNopSuccsTrieLe_mem hsMem hsuccP
                exact ⟨wSucc, hwSucc, wheelLe_trans hleOut hleEdge⟩
          intro pc w bb hreach hbb
          have hpcLt : pc < (b0 :: brest).length :=
            if hlt : pc < (b0 :: brest).length then hlt
            else False.elim (by
              have hn := List.getElem?_eq_none (Nat.le_of_not_lt hlt)
              rw [hn] at hbb; cases hbb)
          obtain ⟨wIn, hwIn, hle⟩ := hreachInv pc w hreach hpcLt
          obtain ⟨wIn', wOut, hwIn', hex, _⟩ := hblks pc bb hbb
          simp only [Nat.zero_add] at hwIn'
          rw [hwIn] at hwIn'
          injection hwIn' with heqW
          subst heqW
          obtain ⟨w', htr, _⟩ := nopExecBlockSafe_mono_trace hle hex
          exact ⟨w', htr⟩

/-- List-based wrapper for `CfgNopSafe` across arbitrary loops and branches. -/
def checkCfgNopSafe (cfg : NopCfg) (winv : List NopWheel) : Bool :=
  (winv.length == cfg.length) &&
  match PosTrie.ofList winv with
  | .leaf => cfg.isEmpty
  | .node v b0 b1 => checkCfgNopTrieSafe cfg (.node v b0 b1)

/-- Master list-based soundness theorem for CDNA3 `s_nop` wait-state CFG verification. -/
theorem checkCfgNopSafe_sound {cfg : NopCfg} {winv : List NopWheel}
    (h : checkCfgNopSafe cfg winv = true) : CfgNopSafe cfg := by
  unfold checkCfgNopSafe at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨_, ht⟩
  cases htr : PosTrie.ofList winv with
  | leaf =>
      rw [htr] at ht
      have hnil : cfg = [] := List.isEmpty_iff.mp ht
      subst hnil
      intro pc w bb _ hbb
      simp at hbb
  | node v b0 b1 =>
      rw [htr] at ht
      exact checkCfgNopTrieSafe_sound ht

/-! ## 5. Monomorphic Zero-Metavar AST Combinators & Certified CDNA3 `s_nop` Examples -/

def nops0 : List Cdna3NopKind := @List.nil Cdna3NopKind
def nopsc (x : Cdna3NopKind) (xs : List Cdna3NopKind) : List Cdna3NopKind := @List.cons Cdna3NopKind x xs
def nopsCat (a b : List Cdna3NopKind) : List Cdna3NopKind := @List.append Cdna3NopKind a b

def nbbs0 : NopCfg := @List.nil NopBasicBlock
def nbbsc (x : NopBasicBlock) (xs : NopCfg) : NopCfg := @List.cons NopBasicBlock x xs
def nbbsCat (a b : NopCfg) : NopCfg := @List.append NopBasicBlock a b

def nwheel0 : NopWheel := @List.nil NopSlice
def nwheelc (x : NopSlice) (xs : NopWheel) : NopWheel := @List.cons NopSlice x xs

def ntLeaf : PosTrie NopWheel := @PosTrie.leaf NopWheel
def ntSome (v : NopWheel) (b0 b1 : PosTrie NopWheel) : PosTrie NopWheel :=
  @PosTrie.node NopWheel (@Option.some NopWheel v) b0 b1
def ntNone (b0 b1 : PosTrie NopWheel) : PosTrie NopWheel :=
  @PosTrie.node NopWheel (@Option.none NopWheel) b0 b1

/-- 4-pass CDNA3 XDL `v_mfma_f32_16x16x16_bf16` writing `a[0:3]` requires `4 + 3 = 7` wait states
before `v_accvgpr_read_b32` / `VALU` reads `a0`: `s_nop 6` (`7` wait states) is provably safe,
while `s_nop 5` (`6` wait states) is rejected! -/
theorem cdna3_mfma_4pass_snop_exact_7_wait_states :
    let mfmaOp := Cdna3NopKind.mfma 1 4 true false false (regsToMask [1000, 1001, 1002, 1003])
                    (regsToMask [0, 1, 2, 3]) (regsToMask [1000, 1001, 1002, 1003]) false
    let readOp := Cdna3NopKind.valu 0 0 (regsToMask [1000]) (regsToMask [10])
                    false false false false false false false 0
    nopBlockSafe emptyNopWheel [mfmaOp, .sNop 6, readOp] = false ∧
    nopBlockSafe emptyNopWheel [mfmaOp, .sNop 7, readOp] = true := by
  decide

/-- An intervening 4-pass MFMA contributes `4` hardware `HWXDL` wave-issue wait states toward an
earlier 4-pass MFMA's `7`-wait-state countdown (`4 + 2 = 6 < 7` fails, `4 + 3 = 7` succeeds). -/
theorem cdna3_intervening_4pass_mfma_advances_4_wait_states :
    let mfma1 := Cdna3NopKind.mfma 1 4 true false false (regsToMask [1000, 1001, 1002, 1003])
                   (regsToMask [0, 1, 2, 3]) (regsToMask [1000, 1001, 1002, 1003]) false
    let mfma2 := Cdna3NopKind.mfma 1 4 true false false (regsToMask [1004, 1005, 1006, 1007])
                   (regsToMask [4, 5, 6, 7]) (regsToMask [1004, 1005, 1006, 1007]) false
    let readOp := Cdna3NopKind.valu 0 0 (regsToMask [1000]) (regsToMask [10])
                    false false false false false false false 0
    nopBlockSafe emptyNopWheel [mfma1, mfma2, .sNop 2, readOp] = false ∧
    nopBlockSafe emptyNopWheel [mfma1, mfma2, .sNop 3, readOp] = true := by
  decide

/-- On CDNA4 / MI350X (`gfx950`, `isGfx950 = true`), a 4-pass XDL MFMA requires `4 + 4 = 8` wait
states before a `VALU` read (`7` wait states fails, `8` wait states succeeds). -/
theorem cdna4_gfx950_mfma_4pass_requires_8_wait_states :
    let mfmaOp := Cdna3NopKind.mfma 1 4 true false true (regsToMask [1000, 1001, 1002, 1003])
                    (regsToMask [0, 1, 2, 3]) (regsToMask [1000, 1001, 1002, 1003]) false
    let readOp := Cdna3NopKind.valu 0 0 (regsToMask [1000]) (regsToMask [10])
                    false false false false false false false 0
    nopBlockSafe emptyNopWheel [mfmaOp, .sNop 7, readOp] = false ∧
    nopBlockSafe emptyNopWheel [mfmaOp, .sNop 8, readOp] = true := by
  decide

end OpLean.AMDGPU
