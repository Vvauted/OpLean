/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.Auto.WordSym

/-!
# End-to-end word-kernel automation (`OpLean.High.Auto.WordAuto`)

Chains the verified symbolic evaluator `symStep` (`OpLean.High.Auto.WordSym`) with the generic
lowering theorems `lowerHKernel_refines_bvWgExec` / `lowerHKernel_refines_bvCfgExec_wp`.

For a kernel whose body the evaluator accepts and whose store log is a single store of symbolic
value `v`, the machine-level theorem (lock-step `BvWgExec` / CFG `BvCfgExec`) follows with:
* the hypothesis `symStep … = some …`, closed by `rfl` (kernel evaluation);
* the spec obligation `v.canon (index) = spec`, closed by `simp` with the `oplean_word_simps` set.
The HBM frame clause is always part of the conclusion.

Tactic `oplean_word_auto` packages this: a kernel's functional theorem is proved from its statement.
-/

@[expose] public section

namespace OpLean.High.Auto

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.High.Suite

variable [OpLean.Lang.HwFp]

/-- The symbolic environment of the initial `StrongIR` state of a kernel launch. -/
abbrev initEnv (hbmInit : BitVec 64 → BitVec 32) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (wgX : Nat) : WEnv :=
  { hbm0 := hbmInit, ptrs := ptrs, u32s := u32s, wgX := wgX, loopOff := 0 }

theorem initAbsWg (NW W : Nat) (hbmInit : BitVec 64 → BitVec 32) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (wgX : Nat) :
    WState.AbsWg NW W (initEnv hbmInit ptrs u32s wgX) {}
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ _ => 0#32 } :=
  ⟨rfl, rfl, rfl, fun r v h => by simp [lookupReg] at h, rfl⟩

theorem initAbsWave (W : Nat) (hbmInit : BitVec 64 → BitVec 32) (ptrs : Nat → BitVec 64)
    (u32s : Nat → BitVec 32) (wgX : Nat) :
    WState.AbsWave W (initEnv hbmInit ptrs u32s wgX) {}
      { hbm := hbmInit, lds := fun _ => 0#32, wgX := wgX, ptrs := ptrs, u32s := u32s,
        tregs := fun _ _ => 0#32 } :=
  ⟨rfl, rfl, rfl, fun r v h => by simp [lookupReg] at h, rfl⟩

-- ===========================================================================
-- 1. Multi-wave (`BvWgExec`, all wave interleavings)
-- ===========================================================================

/-- **Symbolic-evaluation soundness, multi-wave, machine level.** If the evaluator accepts the
kernel body with final store log `aF.outs`, the compiled kernel has a lock-step execution whose
final HBM is described by that log (values at the stored addresses + frame elsewhere). -/
theorem symWg_refines_hbm {NW W : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (hVk : vk.kernel = lowerHKernel hk) (hwf : hk.wfForRefinement NW W = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * W) + NW * W) < 2 ^ 32)
    (aF : WState) (hSym : symStep true hk.body {} = some aF) :
    ∃ stF : BvWorkgroupState NW W,
      BvWgExec vk.compiled
        (abiInitBvWorkgroupState NW W vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      StoresWg NW W (initEnv hbmInit ptrs u32s wgX) aF.outs stF.hbm := by
  obtain ⟨stF, hEx, hstF, hm, hQ⟩ :=
    lowerHKernel_refines_bvWgExec (Q := fun st => StoresWg NW W (initEnv hbmInit ptrs u32s wgX) aF.outs st.hbm)
      hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
      (symStep_wg_sound NW W (initEnv hbmInit ptrs u32s wgX) hk hk.body {} aF hSym _ _
        (initAbsWg NW W hbmInit ptrs u32s wgX) (fun _ h => h.2.2.2.2))
  exact ⟨stF, hEx, by rw [hm.hbm_eq]; exact hQ⟩

/-- Single-store corollary with the extracted canonical form and the HBM frame clause. -/
theorem symWg_refines_hbm_single {NW W : Nat} (hk : HKernel) (vk : VerifiedKernel)
    (hVk : vk.kernel = lowerHKernel hk) (hwf : hk.wfForRefinement NW W = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (NW * W) + NW * W) < 2 ^ 32)
    {tid : Nat} {v : WE} (hSym : (symStep true hk.body {}).map WState.outs = some [.full tid v])
    (spec : Fin NW → Fin W → BitVec 32)
    (hSpec : ∀ (w : Fin NW) (l : Fin W),
      v.canonWg NW W (initEnv hbmInit ptrs u32s wgX) (w.val * W + l.val) = spec w l) :
    ∃ stF : BvWorkgroupState NW W,
      BvWgExec vk.compiled
        (abiInitBvWorkgroupState NW W vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ (w : Fin NW) (l : Fin W),
        stF.hbm (hElemAddr64 (ptrs tid) wgX (NW * W) 0 (w.val * W + l.val)) = spec w l) ∧
      (∀ a : BitVec 64,
        (∀ (w : Fin NW) (l : Fin W), a ≠ hElemAddr64 (ptrs tid) wgX (NW * W) 0 (w.val * W + l.val)) →
        stF.hbm a = hbmInit a) := by
  rw [Option.map_eq_some_iff] at hSym
  obtain ⟨aF, hS, hOuts⟩ := hSym
  obtain ⟨stF, hEx, hSt⟩ := symWg_refines_hbm hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ
    hBound aF hS
  rw [hOuts] at hSt
  obtain ⟨h0, hh0, hVal, hFr⟩ := hSt
  refine ⟨stF, hEx, fun w l => ?_, fun a ha => (hFr a ha).trans (congrFun hh0 a)⟩
  rw [hVal w l, evalWg_eq_canonWg NW W _ (Fin.pos l), hSpec w l]

-- ===========================================================================
-- 2. Single wave (`BvCfgExec`)
-- ===========================================================================

theorem symWave_refines_hbm (hk : HKernel) (vk : VerifiedKernel)
    (hVk : vk.kernel = lowerHKernel hk) (hwf : hk.wfForRefinement 1 hk.ctaThreads = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * hk.ctaThreads + hk.ctaThreads) < 2 ^ 32)
    (aF : WState) (hSym : symStep false hk.body {} = some aF) :
    ∃ stF : BvWaveState hk.ctaThreads,
      BvCfgExec vk.compiled
        (abiInitBvWaveState hk.ctaThreads vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      StoresWave hk.ctaThreads (initEnv hbmInit ptrs u32s wgX) aF.outs stF.hbm := by
  obtain ⟨stF, hEx, hstF, hH, _, _, hQ⟩ :=
    lowerHKernel_refines_bvCfgExec_wp
      (Q := fun st => StoresWave hk.ctaThreads (initEnv hbmInit ptrs u32s wgX) aF.outs st.hbm)
      hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound
      (symStep_wave_sound (initEnv hbmInit ptrs u32s wgX) hk hk.body {} aF hSym _ _
        (initAbsWave hk.ctaThreads hbmInit ptrs u32s wgX) (fun _ h => h.2.2.2.2))
  exact ⟨stF, hEx, by rw [hH]; exact hQ⟩

/-- Single full-width store (`storeTile`) corollary (`W` is the kernel's lane count). -/
theorem symWave_refines_hbm_full (hk : HKernel) (vk : VerifiedKernel) {W : Nat} (hW : hk.ctaThreads = W)
    (hVk : vk.kernel = lowerHKernel hk) (hwf : hk.wfForRefinement 1 hk.ctaThreads = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * W + W) < 2 ^ 32)
    {tid : Nat} {v : WE} (hSym : (symStep false hk.body {}).map WState.outs = some [.full tid v])
    (spec : Fin W → BitVec 32)
    (hSpec : ∀ l : Fin W, v.canonWave W (initEnv hbmInit ptrs u32s wgX) l.val = spec l) :
    ∃ stF : BvWaveState W,
      BvCfgExec vk.compiled
        (abiInitBvWaveState W vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ l : Fin W, stF.hbm (hElemAddr64 (ptrs tid) wgX W 0 l.val) = spec l) ∧
      (∀ a : BitVec 64, (∀ l : Fin W, a ≠ hElemAddr64 (ptrs tid) wgX W 0 l.val) →
        stF.hbm a = hbmInit a) := by
  subst hW
  rw [Option.map_eq_some_iff] at hSym
  obtain ⟨aF, hS, hOuts⟩ := hSym
  obtain ⟨stF, hEx, hSt⟩ := symWave_refines_hbm hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ
    hBound aF hS
  rw [hOuts] at hSt
  obtain ⟨h0, hh0, hVal, hFr⟩ := hSt
  have hInj : LaneInj hk.ctaThreads (initEnv hbmInit ptrs u32s wgX) tid hk.ctaThreads :=
    suiteElemAddr64_inj (ptrs tid) wgX hk.ctaThreads 0 (by simpa using hBound)
  refine ⟨stF, hEx, fun l => ?_, fun a ha => (hFr a ha).trans (congrFun hh0 a)⟩
  rw [hVal hInj l, evalWave_eq_canonWave, hSpec l]

/-- Single predicated-tail store (`storeTileTail`) corollary (`W` is the kernel's lane count). -/
theorem symWave_refines_hbm_tail (hk : HKernel) (vk : VerifiedKernel) {W : Nat} (hW : hk.ctaThreads = W)
    (hVk : vk.kernel = lowerHKernel hk) (hwf : hk.wfForRefinement 1 hk.ctaThreads = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * W + W) < 2 ^ 32)
    {tid lenId bs : Nat} {v : WE}
    (hSym : (symStep false hk.body {}).map WState.outs = some [.tail tid lenId bs v])
    (hBs : 4 * (wgX * bs + 0 + W) < 2 ^ 32)
    (spec : Fin W → BitVec 32)
    (hSpec : ∀ l : Fin W, wgX * bs + l.val < (u32s lenId).toNat →
      v.canonWave W (initEnv hbmInit ptrs u32s wgX) l.val = spec l) :
    ∃ stF : BvWaveState W,
      BvCfgExec vk.compiled
        (abiInitBvWaveState W vk.kernel.abi hbmInit kernarg
          (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ)) stF ∧
      (∀ l : Fin W, wgX * bs + l.val < (u32s lenId).toNat →
        stF.hbm (hElemAddr64 (ptrs tid) wgX bs 0 l.val) = spec l) ∧
      (∀ a : BitVec 64,
        (∀ l : Fin W, wgX * bs + l.val < (u32s lenId).toNat →
          a ≠ hElemAddr64 (ptrs tid) wgX bs 0 l.val) →
        stF.hbm a = hbmInit a) := by
  subst hW
  rw [Option.map_eq_some_iff] at hSym
  obtain ⟨aF, hS, hOuts⟩ := hSym
  obtain ⟨stF, hEx, hSt⟩ := symWave_refines_hbm hk vk hVk hwf ptrs u32s kernarg hka hbmInit wgX wgY wgZ
    hBound aF hS
  rw [hOuts] at hSt
  obtain ⟨h0, hh0, hVal, hFr⟩ := hSt
  have hInj : LaneInj hk.ctaThreads (initEnv hbmInit ptrs u32s wgX) tid bs :=
    suiteElemAddr64_inj (ptrs tid) wgX bs 0 hBs
  refine ⟨stF, hEx, fun l hl => ?_, fun a ha => (hFr a ha).trans (congrFun hh0 a)⟩
  rw [hVal hInj l hl, evalWave_eq_canonWave, hSpec l hl]

-- ===========================================================================
-- 3. Spec-side rules (family rules R3/R5/I4 of the design)
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
/-- `.sumU32` butterfly over exactly `n = 2^k` guarded lanes is the wrapped integer sum. -/
theorem butterflyTree_sumU32_guard (f : Nat → BitVec 32) (k n t : Nat) (hn : 2 ^ k = n) (ht : t < n) :
    butterflyTree .sumU32 (fun i => if i < n then f i else 0#32) k t =
      BitVec.ofNat 32 ((List.range n).foldl (fun s i => s + (f i).toNat) 0) := by
  rw [butterflyTree_guard_elim .sumU32 f k n t hn ht, suiteButterflyU32_eq_bv f k t (hn ▸ ht), hn]

omit [OpLean.Lang.HwFp] in
/-- `.sumU32` butterfly at a workgroup thread index covering all `NW * W = 2^k` lanes. -/
theorem butterflyTree_sumU32_wl {NW W : Nat} (f : Nat → BitVec 32) (k : Nat) (w : Fin NW) (l : Fin W)
    (hk : 2 ^ k = NW * W) :
    butterflyTree .sumU32 f k (w.val * W + l.val) =
      BitVec.ofNat 32 ((List.range (2 ^ k)).foldl (fun s i => s + (f i).toNat) 0) :=
  suiteButterflyU32_eq_bv f k _ (hk ▸ wl_lt w l)

omit [OpLean.Lang.HwFp] in
/-- `.sumU32` butterfly at a lane index covering all `W = 2^k` lanes. -/
theorem butterflyTree_sumU32_lane {W : Nat} (f : Nat → BitVec 32) (k : Nat) (l : Fin W)
    (hk : 2 ^ k = W) :
    butterflyTree .sumU32 f k l.val =
      BitVec.ofNat 32 ((List.range (2 ^ k)).foldl (fun s i => s + (f i).toNat) 0) :=
  suiteButterflyU32_eq_bv f k _ (hk ▸ l.isLt)


-- ===========================================================================
-- 3b. Integer-corollary rules (family rule I4 of the design; used as one-line hints)
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
theorem foldl_add_le_self {n i : Nat} (f : Nat → Nat) (hi : i < n) :
    f i ≤ (List.range n).foldl (fun s j => s + f j) 0 := by
  have key : ∀ (xs : List Nat) (a : Nat), a ≤ xs.foldl (fun s j => s + f j) a := by
    intro xs; induction xs with
    | nil => intro a; exact Nat.le_refl a
    | cons x xs ih => intro a; exact Nat.le_trans (Nat.le_add_right a (f x)) (ih (a + f x))
  have mem : ∀ (xs : List Nat) (a : Nat), i ∈ xs → a + f i ≤ xs.foldl (fun s j => s + f j) a := by
    intro xs; induction xs with
    | nil => intro a h; simp at h
    | cons x xs ih =>
        intro a h
        rcases List.mem_cons.mp h with rfl | h'
        · exact key xs (a + f i)
        · exact Nat.le_trans (by omega) (ih (a + f x) h')
  simpa using mem (List.range n) 0 (List.mem_range.mpr hi)

/-- Float `.sum` butterfly over exactly-representable naturals is the exact natural sum. -/
theorem butterflyTree_sum_nat_wl {NW W : Nat} (f : Nat → BitVec 32) (g : Nat → Nat) (k : Nat)
    (w : Fin NW) (l : Fin W) (hk : 2 ^ k = NW * W)
    (hfg : ∀ j < NW * W, f j = natToF32Bits (g j))
    (hSum : (List.range (NW * W)).foldl (fun s j => s + g j) 0 < 2 ^ 24) :
    butterflyTree .sum f k (w.val * W + l.val) =
      natToF32Bits ((List.range (NW * W)).foldl (fun s j => s + g j) 0) := by
  have ht : w.val * W + l.val < 2 ^ k := hk ▸ wl_lt w l
  rw [suiteButterflyTree_congr_lt .sum f (fun j => natToF32Bits (g j)) k
      (fun j hj => hfg j (hk ▸ hj)) k (Nat.le_refl k) _ ht,
    butterflyFloat_eq_nat .sum rfl g k (hk ▸ hSum) k (Nat.le_refl k) _ ht,
    bSumNat_eq_range_sum g k _ ht, hk]

omit [OpLean.Lang.HwFp] in
/-- Wrapped (`ofNat`) sums agree when the summands agree modulo `2^w`. -/
theorem ofNat_foldl_congr (w n : Nat) (f g : Nat → Nat) (h : ∀ i < n, f i % 2 ^ w = g i % 2 ^ w) :
    BitVec.ofNat w ((List.range n).foldl (fun s i => s + f i) 0) =
      BitVec.ofNat w ((List.range n).foldl (fun s i => s + g i) 0) := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      rw [BitVec.ofNat_add, BitVec.ofNat_add, ih (fun i hi => h i (by omega))]
      congr 1
      apply BitVec.eq_of_toNat_eq
      simp only [BitVec.toNat_ofNat]
      exact h n (by omega)

-- ===========================================================================
-- 4. Tactics
-- ===========================================================================

/-- Closes the spec obligation `v.canon (index) = spec` produced by the corollaries above:
unfolds the extracted canonical form and the uninterpreted-op lowering (`evalHMapWord`,
`lowerMapOp`, `bvEvalValuOp`) and applies the butterfly family rules. -/
macro "oplean_word_spec" : tactic => `(tactic| (
  intros
  simp only [WE.canonWg, WE.canonWave, initEnv, evalHMapWord, lowerMapOp, bvEvalValuOp,
    List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, Nat.max_def] at *
  try simp (config := { decide := true }) only [Nat.reducePow, Nat.reduceMul, Nat.reduceLeDiff,
    ite_true, ite_false, ne_eq, not_false_eq_true]
  try simp_all [butterflyTree_sumU32_wl, butterflyTree_sumU32_lane, apply_ite BitVec.toNat]
  ))

/-- Proves a word kernel's machine-level functional theorem (values + HBM frame) from its
statement: runs the verified evaluator by kernel reduction and closes the spec by `oplean_word_spec`. -/
macro "oplean_word_auto" hk:term:max vk:term:max : tactic => `(tactic| first
  | (refine symWg_refines_hbm_single $hk $vk rfl (by decide) _ _ _ (by assumption) _ _ _ _
        (by assumption) (by rfl) _ ?_
     oplean_word_spec)
  | (refine symWave_refines_hbm_tail $hk $vk (by rfl) rfl (by decide) _ _ _ (by assumption) _ _ _ _
        (by assumption) (by rfl) (by first | assumption | simpa using ‹_ < 2 ^ 32›) _ ?_
     oplean_word_spec)
  | (refine symWave_refines_hbm_full $hk $vk (by rfl) rfl (by decide) _ _ _ (by assumption) _ _ _ _
        (by assumption) (by rfl) _ ?_
     oplean_word_spec))

end OpLean.High.Auto
