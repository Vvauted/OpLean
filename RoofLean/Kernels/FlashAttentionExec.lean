/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Core.IR
public import RoofLean.Kernels.FlashAttention

/-!
# TraceExec-Verified FlashAttention Multi-CTA Kernel

Binds the abstract IO-complexity and online-softmax correctness theorems of
`RoofLean.Kernels.FlashAttention` directly to a concrete `KernelOp ℝ` multi-CTA program
over the two-level `GpuState ℝ` (HBM + SMEM) machine via `TraceExec`.

Every FlashAttention theorem derives from ONE unified `TraceExec` derivation of
`flashAttnGridOp`:
* Exact functional equivalence over `ℝ` to un-tiled full `N × N` attention (`exactAttn`).
* Exact `hbmReadElems = N * d + 2 * Tr * N * d` and `hbmWriteElems = N * d`
  (zero quadratic HBM writes, matching `flashAttnCost N d Tr` to the exact integer).
* Exact `flops = 4 * N * N * d`.
* Zero shared memory bank conflicts (`smemExtraReplays = 0`) and 100% coalesced 128B global
  memory transactions (`hbmTransactions * 32 = hbmTotalElems`).
* Strict `Modifies` frame safety outside `[baseO, baseO + N * d)`.
-/

@[expose] public section

namespace RoofLean.Kernels

/-! ## Arithmetic, Warp-Level, and Loop Induction Helpers -/

private lemma rowCol_lt_mul {r c R D : ℕ} (hr : r < R) (hc : c < D) : r * D + c < R * D := by
  have h1 : r + 1 ≤ R := hr
  have h2 : (r + 1) * D ≤ R * D := Nat.mul_le_mul_right D h1
  rw [Nat.add_mul, Nat.one_mul] at h2
  omega

private lemma mul_32bd_mod32 (base k bd w : ℕ) (hb : base % 32 = 0) :
    (base + k * (32 * bd) + w * 32) % 32 = 0 := by
  have hmul : k * (32 * bd) = (k * bd) * 32 := by ring
  rw [hmul]
  omega

private lemma applyLanesAux_eq_at {Val : Type} (mem : ℕ → Val) (n : ℕ)
    (idx : ℕ → ℕ) (val : ℕ → Val)
    (hinj : ∀ i j, i < n → j < n → idx i = idx j → i = j)
    (k : ℕ) (hk : k < n) :
    applyLanesAux mem n idx val (idx k) = val k := by
  induction n with
  | zero => omega
  | succ m ih =>
      unfold applyLanesAux
      by_cases hkm : k = m
      · subst hkm
        simp
      · have hk' : k < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hk) hkm
        have hne : idx k ≠ idx m := fun heq =>
          hkm (hinj k m (Nat.lt_succ_of_lt hk') (Nat.lt_succ_self m) heq)
        rw [Function.update_of_ne hne]
        exact ih (fun i j hi hj h => hinj i j (Nat.lt_succ_of_lt hi) (Nat.lt_succ_of_lt hj) h) hk'

private lemma applyWarpLanes_eq_at {Val : Type} (mem : ℕ → Val)
    (dest : Fin 32 → ℕ) (val : Fin 32 → Val)
    (hinj : Function.Injective dest) (l : Fin 32) :
    applyWarpLanes mem dest val (dest l) = val l := by
  unfold applyWarpLanes
  have hl := l.isLt
  have hres := applyLanesAux_eq_at mem 32
    (fun i => if h : i < 32 then dest ⟨i, h⟩ else 0)
    (fun i => if h : i < 32 then val ⟨i, h⟩ else mem 0)
    (by
      intro i j hi hj heq
      simp only [hi, hj, ↓reduceDIte] at heq
      exact congrArg Fin.val (hinj heq))
    l.val hl
  simpa [hl] using hres

private theorem forLoop_inv_empty {Val : Type} (k : ℕ) (body : ℕ → KernelOp Val)
    (stepCost : HardwareCost) (Inv : ℕ → GpuState Val → Prop)
    (hstep : ∀ i s, i < k → Inv i s →
      ∃ s', TraceExec (body i) s s' stepCost ∅ ∧ Inv (i + 1) s')
    (s₀ : GpuState Val) (h₀ : Inv 0 s₀) :
    ∃ sFinal, TraceExec (.forLoop k body) s₀ sFinal (HardwareCost.repeatN k stepCost) ∅ ∧
      Inv k sFinal := by
  induction k with
  | zero =>
      refine ⟨s₀, ?_, h₀⟩
      rw [HardwareCost.repeatN_zero_eq]
      exact TraceExec.forLoop_zero s₀
  | succ m ih =>
      obtain ⟨sm, hm_tr, hm_inv⟩ := ih (fun i s hi hinv => hstep i s (Nat.lt_succ_of_lt hi) hinv)
      obtain ⟨sFinal, hs_tr, hs_inv⟩ := hstep m sm (Nat.lt_succ_self m) hm_inv
      refine ⟨sFinal, ?_, hs_inv⟩
      rw [HardwareCost.repeatN_succ]
      simpa [Set.empty_union] using TraceExec.forLoop_succ hm_tr hs_tr

private theorem forLoop_inv_write {Val : Type} (k : ℕ) (body : ℕ → KernelOp Val)
    (stepCost : HardwareCost) (Inv : ℕ → GpuState Val → Prop)
    (Wstep Wpref : ℕ → Set ℕ)
    (hW0 : Wpref 0 = ∅)
    (hWsucc : ∀ i, Wpref i ∪ Wstep i = Wpref (i + 1))
    (hstep : ∀ i s, i < k → Inv i s →
      ∃ s', TraceExec (body i) s s' stepCost (Wstep i) ∧ Inv (i + 1) s')
    (s₀ : GpuState Val) (h₀ : Inv 0 s₀) :
    ∃ sFinal, TraceExec (.forLoop k body) s₀ sFinal (HardwareCost.repeatN k stepCost) (Wpref k) ∧
      Inv k sFinal := by
  induction k with
  | zero =>
      refine ⟨s₀, ?_, h₀⟩
      rw [HardwareCost.repeatN_zero_eq, hW0]
      exact TraceExec.forLoop_zero s₀
  | succ m ih =>
      obtain ⟨sm, hm_tr, hm_inv⟩ := ih (fun i s hi hinv => hstep i s (Nat.lt_succ_of_lt hi) hinv)
      obtain ⟨sFinal, hs_tr, hs_inv⟩ := hstep m sm (Nat.lt_succ_self m) hm_inv
      refine ⟨sFinal, ?_, hs_inv⟩
      rw [HardwareCost.repeatN_succ, ← hWsucc m]
      exact TraceExec.forLoop_succ hm_tr hs_tr

private lemma bankOf_add_lane_extraReplays (base : ℕ) (addrs : Fin 32 → ℕ)
    (h : ∀ l : Fin 32, addrs l = base + l.val) :
    extraReplaysOf (fun l => bankOf (addrs l)) = 0 := by
  apply conflictFree_extraReplays_zero
  intro l₁ l₂ heq
  have hval := congrArg Fin.val heq
  unfold bankOf at hval
  dsimp only at hval
  rw [h l₁, h l₂] at hval
  ext
  have hl₁ := l₁.isLt
  have hl₂ := l₂.isLt
  omega

private lemma coalesced_stride32_one_tx (base : ℕ) (hbase : base % 32 = 0)
    (bd row w : ℕ) :
    warpTransactions (fun l : Fin 32 => base + row * (32 * bd) + w * 32 + l.val) = 1 := by
  apply coalesced_aligned_one_tx (base + row * (32 * bd) + w * 32)
  · exact mul_32bd_mod32 base row bd w hbase
  · intro l; omega

/-! ## Disjoint SMEM Region Addressing per CTA -/

def faSmemQ (r col d : ℕ) : ℕ := r * d + col
def faSmemK (Br _Bc d c col : ℕ) : ℕ := Br * d + c * d + col
def faSmemV (Br Bc d c col : ℕ) : ℕ := Br * d + Bc * d + c * d + col
def faSmemBase (Br Bc d : ℕ) : ℕ := Br * d + 2 * Bc * d
def faSmemM (Br Bc d r : ℕ) : ℕ := faSmemBase Br Bc d + r
def faSmemL (Br Bc d r : ℕ) : ℕ := faSmemBase Br Bc d + Br + r
def faSmemAcc (Br Bc d r col : ℕ) : ℕ := faSmemBase Br Bc d + 2 * Br + r * d + col
def faSmemOut (Br Bc d r col : ℕ) : ℕ := faSmemBase Br Bc d + 2 * Br + Br * d + r * d + col

private lemma faSmemQ_lt {Br d r col : ℕ} (hr : r < Br) (hcol : col < d) :
    faSmemQ r col d < Br * d := by
  unfold faSmemQ
  exact rowCol_lt_mul hr hcol

private lemma faSmemK_bounds {Br Bc d c k : ℕ} (hc : c < Bc) (hk : k < d) :
    Br * d ≤ faSmemK Br Bc d c k ∧ faSmemK Br Bc d c k < Br * d + Bc * d := by
  unfold faSmemK
  have h := rowCol_lt_mul hc hk
  omega

private lemma faSmemV_bounds {Br Bc d c k : ℕ} (hc : c < Bc) (hk : k < d) :
    Br * d + Bc * d ≤ faSmemV Br Bc d c k ∧ faSmemV Br Bc d c k < faSmemBase Br Bc d := by
  unfold faSmemV faSmemBase
  have h := rowCol_lt_mul hc hk
  have h2bc : 2 * Bc * d = Bc * d + Bc * d := by ring
  omega

/-! ## Pure-SMEM Online Softmax Compute & Normalize Steps -/

noncomputable def smemTileScore (Br Bc d : ℕ) (smem : ℕ → ℝ) (r c : ℕ) : ℝ :=
  ∑ k : Fin d, smem (faSmemQ r k.val d) * smem (faSmemK Br Bc d c k.val)

noncomputable def rowMaxFromSmem (Br Bc d : ℕ) (_hBc : 0 < Bc) (smem : ℕ → ℝ) (r : ℕ) : ℝ :=
  Fin.foldl Bc (fun acc (c : Fin Bc) => max acc (smemTileScore Br Bc d smem r c.val))
    (smemTileScore Br Bc d smem r 0)

noncomputable def tileExpSum (Br Bc d : ℕ) (smem : ℕ → ℝ) (m_blk : ℝ) (r : ℕ) : ℝ :=
  ∑ c : Fin Bc, Real.exp (smemTileScore Br Bc d smem r c.val - m_blk)

noncomputable def tileAccSum (Br Bc d : ℕ) (smem : ℕ → ℝ) (m_blk : ℝ) (r col : ℕ) : ℝ :=
  ∑ c : Fin Bc,
    Real.exp (smemTileScore Br Bc d smem r c.val - m_blk) * smem (faSmemV Br Bc d c.val col)

/-- Single KV-tile update in SMEM: reads `Q`, `K`, `V` and prior `(m, l, acc)` from SMEM and
updates `(m, l, acc)` across `[0..Br) × [0..d)`. -/
noncomputable def flashKVStep (Br Bc d : ℕ) (hBc : 0 < Bc) (kb : ℕ)
    (smem : ℕ → ℝ) (a : ℕ) : ℝ :=
  let base := faSmemBase Br Bc d
  if a < base then smem a
  else if a < base + Br then
    let r := a - base
    let mb := rowMaxFromSmem Br Bc d hBc smem r
    if kb = 0 then mb else max (smem (faSmemM Br Bc d r)) mb
  else if a < base + 2 * Br then
    let r := a - (base + Br)
    let mb := rowMaxFromSmem Br Bc d hBc smem r
    let lb := tileExpSum Br Bc d smem mb r
    if kb = 0 then lb
    else
      let m_old := smem (faSmemM Br Bc d r)
      let l_old := smem (faSmemL Br Bc d r)
      let m_new := max m_old mb
      l_old * Real.exp (m_old - m_new) + lb * Real.exp (mb - m_new)
  else if a < base + 2 * Br + Br * d then
    let t := a - (base + 2 * Br)
    let r := t / d
    let col := t % d
    let mb := rowMaxFromSmem Br Bc d hBc smem r
    let ab := tileAccSum Br Bc d smem mb r col
    if kb = 0 then ab
    else
      let m_old := smem (faSmemM Br Bc d r)
      let acc_old := smem (faSmemAcc Br Bc d r col)
      let m_new := max m_old mb
      acc_old * Real.exp (m_old - m_new) + ab * Real.exp (mb - m_new)
  else smem a

/-- Epilogue normalization in SMEM: stores `acc[r, col] / l[r]` into `faSmemOut`. -/
noncomputable def flashNormalizeStep (Br Bc d : ℕ) (smem : ℕ → ℝ) (a : ℕ) : ℝ :=
  let outBase := faSmemBase Br Bc d + 2 * Br + Br * d
  if outBase ≤ a ∧ a < outBase + Br * d then
    let t := a - outBase
    let r := t / d
    let col := t % d
    smem (faSmemAcc Br Bc d r col) / smem (faSmemL Br Bc d r)
  else smem a

/-! ## Multi-CTA FlashAttention KernelOp AST -/

/-- Load CTA `tr`'s Q tile `[Br, d]` from HBM into `faSmemQ`. -/
def loadQTileOp (Br bd baseQ tr : ℕ) : KernelOp ℝ :=
  let d := 32 * bd
  .forLoop Br fun r =>
    .forLoop bd fun w =>
      .hbmReadWarp
        (fun l => baseQ + (tr * Br + r) * d + (w * 32 + l.val))
        (fun l => faSmemQ r (w * 32 + l.val) d)

/-- Load KV tile `kb` (`[Bc, d]` K and `[Bc, d]` V) from HBM into `faSmemK` / `faSmemV`. -/
def loadKVTileOp (Br Bc bd baseK baseV kb : ℕ) : KernelOp ℝ :=
  let d := 32 * bd
  .seq
    (.forLoop Bc fun c =>
      .forLoop bd fun w =>
        .hbmReadWarp
          (fun l => baseK + (kb * Bc + c) * d + (w * 32 + l.val))
          (fun l => faSmemK Br Bc d c (w * 32 + l.val)))
    (.forLoop Bc fun c =>
      .forLoop bd fun w =>
        .hbmReadWarp
          (fun l => baseV + (kb * Bc + c) * d + (w * 32 + l.val))
          (fun l => faSmemV Br Bc d c (w * 32 + l.val)))

/-- Store CTA `tr`'s normalized output tile from `faSmemOut` to HBM `O`. -/
def storeOTileOp (Br Bc bd baseO tr : ℕ) : KernelOp ℝ :=
  let d := 32 * bd
  .forLoop Br fun r =>
    .forLoop bd fun w =>
      .hbmWriteWarp
        (fun l => faSmemOut Br Bc d r (w * 32 + l.val))
        (fun l => baseO + (tr * Br + r) * d + (w * 32 + l.val))

/-- Complete FlashAttention CTA program for query block `tr`. -/
noncomputable def flashAttnCtaOp (Br Tc Bc bd : ℕ) (hBc : 0 < Bc)
    (baseQ baseK baseV baseO tr : ℕ) : KernelOp ℝ :=
  let d := 32 * bd
  .seq (loadQTileOp Br bd baseQ tr)
    (.seq
      (.forLoop Tc fun kb =>
        .seq (loadKVTileOp Br Bc bd baseK baseV kb)
          (.seq .barrier
            (.seq (.computeFlops (4 * Br * Bc * d) Bc (flashKVStep Br Bc d hBc kb)) .barrier)))
      (.seq (.computeFlops 0 1 (flashNormalizeStep Br Bc d))
        (storeOTileOp Br Bc bd baseO tr)))

/-- Multi-CTA parallel grid FlashAttention program (`Tr` independent query-block CTAs). -/
noncomputable def flashAttnGridOp (Tr Br Tc Bc bd : ℕ) (hBc : 0 < Bc)
    (baseQ baseK baseV baseO : ℕ) : KernelOp ℝ :=
  .parGrid Tr (flashAttnCtaOp Br Tc Bc bd hBc baseQ baseK baseV baseO)

/-! ## Hardware Cost Specs per Warp / Phase -/

def faReadWarpCost : HardwareCost where
  hbmReadElems := 32
  hbmWriteElems := 0
  hbmTransactions := 1
  smemExtraReplays := 0
  flops := 0
  syncBarriers := 0
  span := 1

def faWriteWarpCost : HardwareCost where
  hbmReadElems := 0
  hbmWriteElems := 32
  hbmTransactions := 1
  smemExtraReplays := 0
  flops := 0
  syncBarriers := 0
  span := 1

def faBarrierCost : HardwareCost where
  hbmReadElems := 0
  hbmWriteElems := 0
  hbmTransactions := 0
  smemExtraReplays := 0
  flops := 0
  syncBarriers := 1
  span := 1

def faComputeCost (nFlops spanCost : ℕ) : HardwareCost where
  hbmReadElems := 0
  hbmWriteElems := 0
  hbmTransactions := 0
  smemExtraReplays := 0
  flops := nFlops
  syncBarriers := 0
  span := spanCost

def flashKVStepCost (Br Bc bd : ℕ) : HardwareCost :=
  let d := 32 * bd
  HardwareCost.seq
    (HardwareCost.seq (HardwareCost.repeatN Bc (HardwareCost.repeatN bd faReadWarpCost))
                      (HardwareCost.repeatN Bc (HardwareCost.repeatN bd faReadWarpCost)))
    (HardwareCost.seq faBarrierCost
      (HardwareCost.seq (faComputeCost (4 * Br * Bc * d) Bc) faBarrierCost))

def flashCtaCost (Br Tc Bc bd : ℕ) : HardwareCost :=
  HardwareCost.seq
    (HardwareCost.repeatN Br (HardwareCost.repeatN bd faReadWarpCost))
    (HardwareCost.seq
      (HardwareCost.repeatN Tc (flashKVStepCost Br Bc bd))
      (HardwareCost.seq (faComputeCost 0 1)
        (HardwareCost.repeatN Br (HardwareCost.repeatN bd faWriteWarpCost))))

/-! ## Generic 2D Tile Read & Write TraceExec Builders -/

private lemma warpTileRead_trace
    (Rows bd : ℕ)
    (hbmAddr : ℕ → ℕ → ℕ)
    (smemAddr : ℕ → ℕ → ℕ)
    (halign : ∀ r w, (hbmAddr r (w * 32)) % 32 = 0)
    (haddr : ∀ r w (l : Fin 32), hbmAddr r (w * 32 + l.val) = hbmAddr r (w * 32) + l.val)
    (hsadd : ∀ r w (l : Fin 32), smemAddr r (w * 32 + l.val) = smemAddr r (w * 32) + l.val)
    (hinj : ∀ r₁ c₁ r₂ c₂, r₁ < Rows → c₁ < 32 * bd → r₂ < Rows → c₂ < 32 * bd →
      smemAddr r₁ c₁ = smemAddr r₂ c₂ → r₁ = r₂ ∧ c₁ = c₂)
    (sInit : GpuState ℝ) :
    ∃ sOut,
      TraceExec
        (.forLoop Rows fun r =>
          .forLoop bd fun w =>
            .hbmReadWarp (fun l => hbmAddr r (w * 32 + l.val))
                         (fun l => smemAddr r (w * 32 + l.val)))
        sInit sOut
        (HardwareCost.repeatN Rows (HardwareCost.repeatN bd faReadWarpCost)) ∅ ∧
      sOut.hbm = sInit.hbm ∧
      (∀ r c, r < Rows → c < 32 * bd → sOut.smem (smemAddr r c) = sInit.hbm (hbmAddr r c)) ∧
      (∀ a, (∀ r c, r < Rows → c < 32 * bd → a ≠ smemAddr r c) → sOut.smem a = sInit.smem a) := by
  let d := 32 * bd
  let OuterInv : ℕ → GpuState ℝ → Prop := fun rBound s =>
    s.hbm = sInit.hbm ∧
    (∀ r c, r < rBound → c < d → s.smem (smemAddr r c) = sInit.hbm (hbmAddr r c)) ∧
    (∀ a, (∀ r c, r < Rows → c < d → a ≠ smemAddr r c) → s.smem a = sInit.smem a)
  have hOuter : ∀ r s, r < Rows → OuterInv r s →
      ∃ s',
        TraceExec
          (.forLoop bd fun w =>
            .hbmReadWarp (fun l => hbmAddr r (w * 32 + l.val))
                         (fun l => smemAddr r (w * 32 + l.val)))
          s s' (HardwareCost.repeatN bd faReadWarpCost) ∅ ∧
        OuterInv (r + 1) s' := by
    intro r sr hr ⟨hhbm_r, hloaded_r, hpres_r⟩
    let InnerInv : ℕ → GpuState ℝ → Prop := fun wBound s =>
      s.hbm = sInit.hbm ∧
      (∀ r₀ c, r₀ < r → c < d → s.smem (smemAddr r₀ c) = sInit.hbm (hbmAddr r₀ c)) ∧
      (∀ w₀ (l : Fin 32), w₀ < wBound →
        s.smem (smemAddr r (w₀ * 32 + l.val)) = sInit.hbm (hbmAddr r (w₀ * 32 + l.val))) ∧
      (∀ a, (∀ r₀ c, r₀ < Rows → c < d → a ≠ smemAddr r₀ c) → s.smem a = sInit.smem a)
    have hInner : ∀ w sw, w < bd → InnerInv w sw →
        ∃ sw',
          TraceExec
            (.hbmReadWarp (fun l => hbmAddr r (w * 32 + l.val))
                         (fun l => smemAddr r (w * 32 + l.val)))
            sw sw' faReadWarpCost ∅ ∧
          InnerInv (w + 1) sw' := by
      intro w sw hw ⟨hhbm_w, hprev_rows, hprev_w, hpres_w⟩
      have htr := TraceExec.hbmReadWarp
        (fun l => hbmAddr r (w * 32 + l.val))
        (fun l => smemAddr r (w * 32 + l.val)) sw
      have hcost :
          ({ hbmReadElems := 32, hbmWriteElems := 0,
             hbmTransactions := warpTransactions (fun l : Fin 32 => hbmAddr r (w * 32 + l.val)),
             smemExtraReplays := extraReplaysOf (fun l : Fin 32 => bankOf (smemAddr r (w * 32 + l.val))),
             flops := 0, syncBarriers := 0, span := 1 } : HardwareCost) = faReadWarpCost := by
        have htx : warpTransactions (fun l : Fin 32 => hbmAddr r (w * 32 + l.val)) = 1 :=
          coalesced_aligned_one_tx (hbmAddr r (w * 32)) (halign r w) _ (haddr r w)
        have hbn : extraReplaysOf (fun l : Fin 32 => bankOf (smemAddr r (w * 32 + l.val))) = 0 :=
          bankOf_add_lane_extraReplays (smemAddr r (w * 32)) _ (hsadd r w)
        ext <;> simp [faReadWarpCost, htx, hbn]
      rw [hcost] at htr
      refine ⟨_, htr, hhbm_w, ?_, ?_, ?_⟩
      · intro r₀ c hr₀ hc
        have hnot : smemAddr r₀ c ∉ Set.range (fun l : Fin 32 => smemAddr r (w * 32 + l.val)) := by
          rintro ⟨l, heq⟩
          have hw_lt : w * 32 + l.val < 32 * bd := by
            have := rowCol_lt_mul hw l.isLt
            omega
          have hpair := hinj r (w * 32 + l.val) r₀ c hr hw_lt (by omega) hc heq
          omega
        dsimp only
        rw [applyWarpLanes_outside _ _ _ _ hnot]
        exact hprev_rows r₀ c hr₀ hc
      · intro w₀ l hw₀
        by_cases heqw : w₀ = w
        · subst heqw
          have hinjL : Function.Injective (fun l : Fin 32 => smemAddr r (w₀ * 32 + l.val)) := by
            intro l₁ l₂ heq
            dsimp only at heq
            rw [hsadd r w₀ l₁, hsadd r w₀ l₂] at heq
            ext; omega
          dsimp only
          rw [applyWarpLanes_eq_at _ _ _ hinjL l, hhbm_w]
        · have hw₀' : w₀ < w := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hw₀) heqw
          have hnot : smemAddr r (w₀ * 32 + l.val) ∉
              Set.range (fun l' : Fin 32 => smemAddr r (w * 32 + l'.val)) := by
            rintro ⟨l', heq⟩
            have hlt1 : w * 32 + l'.val < 32 * bd := by
              have := rowCol_lt_mul hw l'.isLt; omega
            have hlt0 : w₀ * 32 + l.val < 32 * bd := by
              have := rowCol_lt_mul (by omega : w₀ < bd) l.isLt; omega
            have hpair := hinj r (w * 32 + l'.val) r (w₀ * 32 + l.val) hr hlt1 hr hlt0 heq
            omega
          dsimp only
          rw [applyWarpLanes_outside _ _ _ _ hnot]
          exact hprev_w w₀ l hw₀'
      · intro a ha
        have hnot : a ∉ Set.range (fun l : Fin 32 => smemAddr r (w * 32 + l.val)) := by
          rintro ⟨l, rfl⟩
          have hlt : w * 32 + l.val < 32 * bd := by
            have := rowCol_lt_mul hw l.isLt; omega
          exact ha r (w * 32 + l.val) hr hlt rfl
        dsimp only
        rw [applyWarpLanes_outside _ _ _ a hnot]
        exact hpres_w a ha
    have hInitInner : InnerInv 0 sr := ⟨hhbm_r, hloaded_r, fun _ _ h0 => by omega, hpres_r⟩
    obtain ⟨s', hs'_tr, hhbm_s', hprev_s', hcur_s', hpres_s'⟩ :=
      forLoop_inv_empty bd _ faReadWarpCost InnerInv hInner sr hInitInner
    refine ⟨s', hs'_tr, hhbm_s', ?_, hpres_s'⟩
    intro r₀ c hr₀ hc
    by_cases heqr : r₀ = r
    · subst heqr
      let w₀ := c / 32
      let l₀ : Fin 32 := ⟨c % 32, Nat.mod_lt _ (by omega)⟩
      have hw₀_lt : w₀ < bd := by
        dsimp [w₀, d] at *
        exact Nat.div_lt_of_lt_mul hc
      have hc_eq : w₀ * 32 + l₀.val = c := by
        have hdm := Nat.div_add_mod c 32
        rw [Nat.mul_comm] at hdm
        exact hdm
      rw [← hc_eq]
      exact hcur_s' w₀ l₀ hw₀_lt
    · exact hprev_s' r₀ c (by omega) hc
  have hInitOuter : OuterInv 0 sInit := ⟨rfl, fun _ _ h0 => by omega, fun _ _ => rfl⟩
  obtain ⟨sOut, hsOut_tr, hhbm_out, hloaded_out, hpres_out⟩ :=
    forLoop_inv_empty Rows _ (HardwareCost.repeatN bd faReadWarpCost) OuterInv hOuter sInit hInitOuter
  exact ⟨sOut, hsOut_tr, hhbm_out, hloaded_out, hpres_out⟩

private lemma storeOTileOp_trace
    (Br Bc bd baseO tr : ℕ) (halignO : baseO % 32 = 0) (sInit : GpuState ℝ) :
    let d := 32 * bd
    let Wtr := { a | baseO + tr * Br * d ≤ a ∧ a < baseO + (tr + 1) * Br * d }
    ∃ sOut,
      TraceExec (storeOTileOp Br Bc bd baseO tr) sInit sOut
        (HardwareCost.repeatN Br (HardwareCost.repeatN bd faWriteWarpCost)) Wtr ∧
      sOut.smem = sInit.smem ∧
      (∀ r c, r < Br → c < d →
        sOut.hbm (baseO + (tr * Br + r) * d + c) = sInit.smem (faSmemOut Br Bc d r c)) ∧
      (∀ a, a ∉ Wtr → sOut.hbm a = sInit.hbm a) := by
  intro d Wtr
  let Wrow : ℕ → Set ℕ := fun r =>
    { a | baseO + (tr * Br + r) * d ≤ a ∧ a < baseO + (tr * Br + r + 1) * d }
  let WctaPref : ℕ → Set ℕ := fun rBound =>
    { a | baseO + tr * Br * d ≤ a ∧ a < baseO + (tr * Br + rBound) * d }
  have hWcta0 : WctaPref 0 = ∅ := by
    ext a; simp only [WctaPref, Nat.add_zero, Set.mem_empty_iff_false, iff_false]
    intro ⟨h1, h2⟩; omega
  have hWctaSucc : ∀ r, WctaPref r ∪ Wrow r = WctaPref (r + 1) := by
    intro r
    ext a
    simp only [WctaPref, Wrow, Set.mem_union]
    have hmul : (tr * Br + (r + 1)) * d = (tr * Br + r) * d + d := by ring
    have hmul' : (tr * Br + r + 1) * d = (tr * Br + r) * d + d := by ring
    have hle : tr * Br * d ≤ (tr * Br + r) * d := Nat.mul_le_mul_right d (by omega)
    rw [hmul, hmul']
    constructor
    · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩) <;> refine ⟨by omega, by omega⟩
    · intro ⟨h1, h2⟩
      by_cases hlt : a < baseO + (tr * Br + r) * d
      · left; exact ⟨h1, hlt⟩
      · right; exact ⟨by omega, by omega⟩
  let OuterInv : ℕ → GpuState ℝ → Prop := fun rBound s =>
    s.smem = sInit.smem ∧
    (∀ r₀ c, r₀ < rBound → c < d →
      s.hbm (baseO + (tr * Br + r₀) * d + c) = sInit.smem (faSmemOut Br Bc d r₀ c)) ∧
    (∀ a, a ∉ WctaPref rBound → s.hbm a = sInit.hbm a)
  have hOuter : ∀ r sr, r < Br → OuterInv r sr →
      ∃ s',
        TraceExec
          (.forLoop bd fun w =>
            .hbmWriteWarp
              (fun l => faSmemOut Br Bc d r (w * 32 + l.val))
              (fun l => baseO + (tr * Br + r) * d + (w * 32 + l.val)))
          sr s' (HardwareCost.repeatN bd faWriteWarpCost) (Wrow r) ∧
        OuterInv (r + 1) s' := by
    intro r sr hr ⟨hsmem_r, hstored_r, hpres_r⟩
    let Wwarp : ℕ → Set ℕ := fun w =>
      Set.range (fun l : Fin 32 => baseO + (tr * Br + r) * d + (w * 32 + l.val))
    let WrowPref : ℕ → Set ℕ := fun wBound =>
      { a | baseO + (tr * Br + r) * d ≤ a ∧ a < baseO + (tr * Br + r) * d + wBound * 32 }
    have hWrow0 : WrowPref 0 = ∅ := by
      ext a; simp only [WrowPref, Nat.zero_mul, Nat.add_zero, Set.mem_empty_iff_false, iff_false]
      intro ⟨h1, h2⟩; omega
    have hWrowSucc : ∀ w, WrowPref w ∪ Wwarp w = WrowPref (w + 1) := by
      intro w
      ext a
      simp only [WrowPref, Wwarp, Set.mem_union, Set.mem_range]
      have hw1 : (w + 1) * 32 = w * 32 + 32 := by ring
      rw [hw1]
      constructor
      · rintro (⟨h1, h2⟩ | ⟨l, rfl⟩)
        · exact ⟨h1, by omega⟩
        · have hl := l.isLt; exact ⟨by omega, by omega⟩
      · intro ⟨h1, h2⟩
        by_cases hlt : a < baseO + (tr * Br + r) * d + w * 32
        · left; exact ⟨h1, hlt⟩
        · right
          refine ⟨⟨a - (baseO + (tr * Br + r) * d + w * 32), by omega⟩, by dsimp; omega⟩
    let InnerInv : ℕ → GpuState ℝ → Prop := fun wBound s =>
      s.smem = sInit.smem ∧
      (∀ r₀ c, r₀ < r → c < d →
        s.hbm (baseO + (tr * Br + r₀) * d + c) = sInit.smem (faSmemOut Br Bc d r₀ c)) ∧
      (∀ w₀ (l : Fin 32), w₀ < wBound →
        s.hbm (baseO + (tr * Br + r) * d + (w₀ * 32 + l.val)) =
          sInit.smem (faSmemOut Br Bc d r (w₀ * 32 + l.val))) ∧
      (∀ a, a ∉ WctaPref r ∪ WrowPref wBound → s.hbm a = sInit.hbm a)
    have hInner : ∀ w sw, w < bd → InnerInv w sw →
        ∃ sw',
          TraceExec
            (.hbmWriteWarp
              (fun l => faSmemOut Br Bc d r (w * 32 + l.val))
              (fun l => baseO + (tr * Br + r) * d + (w * 32 + l.val)))
            sw sw' faWriteWarpCost (Wwarp w) ∧
          InnerInv (w + 1) sw' := by
      intro w sw hw ⟨hsmem_w, hprev_rows, hprev_w, hpres_w⟩
      have htr := TraceExec.hbmWriteWarp
        (fun l => faSmemOut Br Bc d r (w * 32 + l.val))
        (fun l => baseO + (tr * Br + r) * d + (w * 32 + l.val)) sw
      have hcost :
          ({ hbmReadElems := 0, hbmWriteElems := 32,
             hbmTransactions := warpTransactions (fun l : Fin 32 => baseO + (tr * Br + r) * d + (w * 32 + l.val)),
             smemExtraReplays := extraReplaysOf (fun l : Fin 32 => bankOf (faSmemOut Br Bc d r (w * 32 + l.val))),
             flops := 0, syncBarriers := 0, span := 1 } : HardwareCost) = faWriteWarpCost := by
        have htx : warpTransactions (fun l : Fin 32 => baseO + (tr * Br + r) * d + (w * 32 + l.val)) = 1 := by
          have hfn : (fun l : Fin 32 => baseO + (tr * Br + r) * d + (w * 32 + l.val)) =
              (fun l : Fin 32 => baseO + (tr * Br + r) * (32 * bd) + w * 32 + l.val) := by
            funext l; dsimp only [d]; omega
          rw [hfn]
          exact coalesced_stride32_one_tx baseO halignO bd (tr * Br + r) w
        have hbn : extraReplaysOf (fun l : Fin 32 => bankOf (faSmemOut Br Bc d r (w * 32 + l.val))) = 0 :=
          bankOf_add_lane_extraReplays (faSmemBase Br Bc d + 2 * Br + Br * d + r * d + w * 32) _
            (fun _ => by unfold faSmemOut; omega)
        ext <;> simp [faWriteWarpCost, htx, hbn]
      rw [hcost] at htr
      refine ⟨_, htr, hsmem_w, ?_, ?_, ?_⟩
      · intro r₀ c hr₀ hc
        have hnot : baseO + (tr * Br + r₀) * d + c ∉
            Set.range (fun l : Fin 32 => baseO + (tr * Br + r) * d + (w * 32 + l.val)) := by
          rintro ⟨l, heq⟩
          have hle : (tr * Br + r₀ + 1) * d ≤ (tr * Br + r) * d :=
            Nat.mul_le_mul_right d (by omega)
          have hstep1 : (tr * Br + r₀ + 1) * d = (tr * Br + r₀) * d + d := by ring
          have hw_d : w * 32 + l.val < d := by
            have := rowCol_lt_mul hw l.isLt; dsimp [d]; omega
          dsimp only at heq
          omega
        dsimp only
        rw [applyWarpLanes_outside _ _ _ _ hnot]
        exact hprev_rows r₀ c hr₀ hc
      · intro w₀ l hw₀
        by_cases heqw : w₀ = w
        · subst heqw
          have hinjL : Function.Injective (fun l : Fin 32 => baseO + (tr * Br + r) * d + (w₀ * 32 + l.val)) := by
            intro l₁ l₂ heq
            dsimp only at heq
            have hsub : w₀ * 32 + l₁.val = w₀ * 32 + l₂.val := by omega
            ext; omega
          dsimp only
          rw [applyWarpLanes_eq_at _ _ _ hinjL l, hsmem_w]
        · have hw₀' : w₀ < w := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hw₀) heqw
          have hnot : baseO + (tr * Br + r) * d + (w₀ * 32 + l.val) ∉
              Set.range (fun l' : Fin 32 => baseO + (tr * Br + r) * d + (w * 32 + l'.val)) := by
            rintro ⟨l', heq⟩
            dsimp only at heq
            have hl := l.isLt; have hl' := l'.isLt
            have hle : (w₀ + 1) * 32 ≤ w * 32 := Nat.mul_le_mul_right 32 hw₀'
            have hw1 : (w₀ + 1) * 32 = w₀ * 32 + 32 := by ring
            omega
          dsimp only
          rw [applyWarpLanes_outside _ _ _ _ hnot]
          exact hprev_w w₀ l hw₀'
      · intro a ha
        have hnotinW : a ∉ Set.range (fun l : Fin 32 => baseO + (tr * Br + r) * d + (w * 32 + l.val)) := by
          intro hmem
          apply ha
          right
          rw [← hWrowSucc w]
          exact Or.inr hmem
        have hnotinOld : a ∉ WctaPref r ∪ WrowPref w := by
          rintro (h1 | h1)
          · exact ha (Or.inl h1)
          · apply ha; right; rw [← hWrowSucc w]; exact Or.inl h1
        dsimp only
        rw [applyWarpLanes_outside _ _ _ a hnotinW]
        exact hpres_w a hnotinOld
    have hInitInner : InnerInv 0 sr := by
      refine ⟨hsmem_r, hstored_r, fun _ _ h0 => by omega, ?_⟩
      intro a ha
      apply hpres_r a
      intro hmem
      exact ha (Or.inl hmem)
    obtain ⟨s', hs'_tr, hsmem_s', hprev_s', hcur_s', hpres_s'⟩ :=
      forLoop_inv_write bd _ faWriteWarpCost InnerInv Wwarp WrowPref hWrow0 hWrowSucc
        hInner sr hInitInner
    have hWrow_eq : WrowPref bd = Wrow r := by
      ext a
      simp only [WrowPref, Wrow]
      have hd_eq : bd * 32 = d := by dsimp [d]; ring
      have hmul : (tr * Br + r + 1) * d = (tr * Br + r) * d + d := by ring
      rw [hd_eq, hmul, Nat.add_assoc]
    rw [hWrow_eq] at hs'_tr hpres_s'
    refine ⟨s', hs'_tr, hsmem_s', ?_, ?_⟩
    · intro r₀ c hr₀ hc
      by_cases heqr : r₀ = r
      · subst heqr
        let w₀ := c / 32
        let l₀ : Fin 32 := ⟨c % 32, Nat.mod_lt _ (by omega)⟩
        have hw₀_lt : w₀ < bd := by
          dsimp [w₀, d] at *
          exact Nat.div_lt_of_lt_mul hc
        have hc_eq : w₀ * 32 + l₀.val = c := by
          have hdm := Nat.div_add_mod c 32
          rw [Nat.mul_comm] at hdm
          exact hdm
        rw [← hc_eq]
        exact hcur_s' w₀ l₀ hw₀_lt
      · exact hprev_s' r₀ c (by omega) hc
    · intro a ha
      rw [← hWctaSucc r] at ha
      exact hpres_s' a ha
  have hInitOuter : OuterInv 0 sInit := by
    refine ⟨rfl, fun _ _ h0 => by omega, ?_⟩
    intro a _; rfl
  obtain ⟨sOut, hsOut_tr, hsmem_out, hstored_out, hpres_out⟩ :=
    forLoop_inv_write Br _ (HardwareCost.repeatN bd faWriteWarpCost) OuterInv Wrow WctaPref
      hWcta0 hWctaSucc hOuter sInit hInitOuter
  have hWtr_eq : WctaPref Br = Wtr := by
    ext a
    simp only [WctaPref, Wtr]
    have hmul : (tr * Br + Br) * d = (tr + 1) * Br * d := by ring
    rw [hmul]
  rw [hWtr_eq] at hsOut_tr hpres_out
  exact ⟨sOut, hsOut_tr, hsmem_out, hstored_out, hpres_out⟩

/-! ## Single-CTA End-to-End TraceExec Certification -/

noncomputable def hbmRowBlockMax (s₀ : GpuState ℝ) (baseQ baseK Br Bc d tr r : ℕ)
    (_hBc : 0 < Bc) (kb : ℕ) : ℝ :=
  let score := fun c : ℕ =>
    ∑ k : Fin d, s₀.hbm (baseQ + (tr * Br + r) * d + k.val) * s₀.hbm (baseK + (kb * Bc + c) * d + k.val)
  Fin.foldl Bc (fun acc (c : Fin Bc) => max acc (score c.val)) (score 0)

private lemma cta_trace_certified
    (Tr Br Tc Bc bd baseQ baseK baseV baseO : ℕ)
    (hBr : 0 < Br) (hTc : 0 < Tc) (hBc : 0 < Bc) (hbd : 0 < bd)
    (halignQ : baseQ % 32 = 0) (halignK : baseK % 32 = 0)
    (halignV : baseV % 32 = 0) (halignO : baseO % 32 = 0)
    (s₀ : GpuState ℝ) (tr : Fin Tr) :
    let d := 32 * bd
    let Wtr := { a | baseO + tr.val * Br * d ≤ a ∧ a < baseO + (tr.val + 1) * Br * d }
    let qScore := fun (r : ℕ) (j : Fin (Tc * Bc)) =>
      ∑ k : Fin d, s₀.hbm (baseQ + (tr.val * Br + r) * d + k.val) * s₀.hbm (baseK + j.val * d + k.val)
    let vColAt := fun (col : Fin d) (j : Fin (Tc * Bc)) =>
      s₀.hbm (baseV + j.val * d + col.val)
    ∃ sFinal,
      TraceExec (flashAttnCtaOp Br Tc Bc bd hBc baseQ baseK baseV baseO tr.val) s₀ sFinal
        (flashCtaCost Br Tc Bc bd) Wtr ∧
      (∀ r c, r < Br → ∀ hc : c < d,
        sFinal.hbm (baseO + (tr.val * Br + r) * d + c) =
          exactAttn (qScore r) (vColAt ⟨c, hc⟩)) ∧
      (∀ a, a ∉ Wtr → sFinal.hbm a = s₀.hbm a) := by
  intro d Wtr qScore vColAt
  have hd_pos : 0 < d := by dsimp [d]; omega
  -- Phase 1: load Q tile `[Br, d]` into `faSmemQ`.
  obtain ⟨sQ, hsQ_tr, hhbm_sQ, hQ_loaded, _⟩ :=
    warpTileRead_trace Br bd
      (fun r col => baseQ + (tr.val * Br + r) * d + col)
      (fun r col => faSmemQ r col d)
      (fun r w => mul_32bd_mod32 baseQ (tr.val * Br + r) bd w halignQ)
      (fun r w l => by omega)
      (fun r w l => by unfold faSmemQ; omega)
      (fun r₁ c₁ r₂ c₂ _ hc₁ _ hc₂ heq => by
        unfold faSmemQ at heq
        have hr_eq : r₁ = r₂ := by
          have := congrArg (· / d) heq
          have h1 : (r₁ * d + c₁) / d = r₁ := by
            rw [Nat.add_comm, Nat.add_mul_div_right _ _ hd_pos, Nat.div_eq_of_lt hc₁, Nat.zero_add]
          have h2 : (r₂ * d + c₂) / d = r₂ := by
            rw [Nat.add_comm, Nat.add_mul_div_right _ _ hd_pos, Nat.div_eq_of_lt hc₂, Nat.zero_add]
          omega
        subst hr_eq
        exact ⟨rfl, by omega⟩)
      s₀
  -- Phase 2: `forLoop Tc` over KV tiles.
  let blkMax := fun (r : ℕ) (kb : Fin Tc) =>
    hbmRowBlockMax s₀ baseQ baseK Br Bc d tr.val r hBc kb.val
  let KvInv : ℕ → GpuState ℝ → Prop := fun k s =>
    s.hbm = s₀.hbm ∧
    (∀ r kCol, r < Br → kCol < d →
      s.smem (faSmemQ r kCol d) = s₀.hbm (baseQ + (tr.val * Br + r) * d + kCol)) ∧
    (0 < k → ∀ r col (hcol : col < d), r < Br →
      let st := flashOnlinePrefix hTc (qScore r) (vColAt ⟨col, hcol⟩) (blkMax r) (k - 1)
      s.smem (faSmemM Br Bc d r) = st.m ∧
      s.smem (faSmemL Br Bc d r) = st.l ∧
      s.smem (faSmemAcc Br Bc d r col) = st.acc)
  have hKVStep : ∀ kb sk, kb < Tc → KvInv kb sk →
      ∃ sk',
        TraceExec
          (.seq (loadKVTileOp Br Bc bd baseK baseV kb)
            (.seq .barrier
              (.seq (.computeFlops (4 * Br * Bc * d) Bc (flashKVStep Br Bc d hBc kb)) .barrier)))
          sk sk' (flashKVStepCost Br Bc bd) ∅ ∧
        KvInv (kb + 1) sk' := by
    intro kb sk hkb ⟨hhbm_sk, hQ_sk, hRun_sk⟩
    -- 2a: Load K tile `kb`.
    obtain ⟨skK, hskK_tr, hhbm_skK, hK_loaded, hK_pres⟩ :=
      warpTileRead_trace Bc bd
        (fun c col => baseK + (kb * Bc + c) * d + col)
        (fun c col => faSmemK Br Bc d c col)
        (fun c w => mul_32bd_mod32 baseK (kb * Bc + c) bd w halignK)
        (fun c w l => by omega)
        (fun c w l => by unfold faSmemK; omega)
        (fun c₁ k₁ c₂ k₂ _ hk₁ _ hk₂ heq => by
          unfold faSmemK at heq
          have heq' : c₁ * d + k₁ = c₂ * d + k₂ := by omega
          have hc_eq : c₁ = c₂ := by
            have := congrArg (· / d) heq'
            have h1 : (c₁ * d + k₁) / d = c₁ := by
              rw [Nat.add_comm, Nat.add_mul_div_right _ _ hd_pos, Nat.div_eq_of_lt hk₁, Nat.zero_add]
            have h2 : (c₂ * d + k₂) / d = c₂ := by
              rw [Nat.add_comm, Nat.add_mul_div_right _ _ hd_pos, Nat.div_eq_of_lt hk₂, Nat.zero_add]
            omega
          subst hc_eq
          exact ⟨rfl, by omega⟩)
        sk
    -- 2b: Load V tile `kb`.
    obtain ⟨skV, hskV_tr, hhbm_skV, hV_loaded, hV_pres⟩ :=
      warpTileRead_trace Bc bd
        (fun c col => baseV + (kb * Bc + c) * d + col)
        (fun c col => faSmemV Br Bc d c col)
        (fun c w => mul_32bd_mod32 baseV (kb * Bc + c) bd w halignV)
        (fun c w l => by omega)
        (fun c w l => by unfold faSmemV; omega)
        (fun c₁ k₁ c₂ k₂ _ hk₁ _ hk₂ heq => by
          unfold faSmemV at heq
          have heq' : c₁ * d + k₁ = c₂ * d + k₂ := by omega
          have hc_eq : c₁ = c₂ := by
            have := congrArg (· / d) heq'
            have h1 : (c₁ * d + k₁) / d = c₁ := by
              rw [Nat.add_comm, Nat.add_mul_div_right _ _ hd_pos, Nat.div_eq_of_lt hk₁, Nat.zero_add]
            have h2 : (c₂ * d + k₂) / d = c₂ := by
              rw [Nat.add_comm, Nat.add_mul_div_right _ _ hd_pos, Nat.div_eq_of_lt hk₂, Nat.zero_add]
            omega
          subst hc_eq
          exact ⟨rfl, by omega⟩)
        skK
    -- Preserve Q, K, and prior (m, l, acc) across K/V loads.
    have hQ_skV : ∀ r kCol, r < Br → kCol < d →
        skV.smem (faSmemQ r kCol d) = s₀.hbm (baseQ + (tr.val * Br + r) * d + kCol) := by
      intro r kCol hr hkCol
      have hq := faSmemQ_lt hr hkCol
      rw [hV_pres _ (fun c' k' hc' hk' heq => by
        dsimp only [d] at hq heq
        have hv := (faSmemV_bounds (Br := Br) (d := 32 * bd) hc' hk').1; omega)]
      rw [hK_pres _ (fun c' k' hc' hk' heq => by
        dsimp only [d] at hq heq
        have hk := (faSmemK_bounds (Br := Br) (Bc := Bc) (d := 32 * bd) hc' hk').1; omega)]
      exact hQ_sk r kCol hr hkCol
    have hK_skV : ∀ c kCol, c < Bc → kCol < d →
        skV.smem (faSmemK Br Bc d c kCol) = s₀.hbm (baseK + (kb * Bc + c) * d + kCol) := by
      intro c kCol hc hkCol
      have hk := (faSmemK_bounds (Br := Br) (Bc := Bc) hc hkCol).2
      rw [hV_pres _ (fun c' k' hc' hk' heq => by
        dsimp only [d] at hk heq
        have hv := (faSmemV_bounds (Br := Br) (d := 32 * bd) hc' hk').1; omega)]
      rw [hK_loaded c kCol hc hkCol, hhbm_sk]
    have hV_skV : ∀ c col, c < Bc → col < d →
        skV.smem (faSmemV Br Bc d c col) = s₀.hbm (baseV + (kb * Bc + c) * d + col) := by
      intro c col hc hcol
      rw [hV_loaded c col hc hcol, hhbm_skK, hhbm_sk]
    have h2bc : 2 * Bc * (32 * bd) = Bc * (32 * bd) + Bc * (32 * bd) := by ring
    have hM_pres : ∀ r, r < Br → skV.smem (faSmemM Br Bc d r) = sk.smem (faSmemM Br Bc d r) := by
      intro r _
      have hm : faSmemBase Br Bc (32 * bd) ≤ faSmemM Br Bc d r := by unfold faSmemM; dsimp [d]; omega
      rw [hV_pres _ (fun c' k' hc' hk' heq => by
        dsimp only [d] at hm heq
        have hv := (faSmemV_bounds (Br := Br) (d := 32 * bd) hc' hk').2; omega)]
      rw [hK_pres _ (fun c' k' hc' hk' heq => by
        dsimp only [d] at hm heq
        have hk := (faSmemK_bounds (Br := Br) (Bc := Bc) (d := 32 * bd) hc' hk').2
        unfold faSmemBase at hm; omega)]
    have hL_pres : ∀ r, r < Br → skV.smem (faSmemL Br Bc d r) = sk.smem (faSmemL Br Bc d r) := by
      intro r _
      have hl : faSmemBase Br Bc (32 * bd) ≤ faSmemL Br Bc d r := by unfold faSmemL; dsimp [d]; omega
      rw [hV_pres _ (fun c' k' hc' hk' heq => by
        dsimp only [d] at hl heq
        have hv := (faSmemV_bounds (Br := Br) (d := 32 * bd) hc' hk').2; omega)]
      rw [hK_pres _ (fun c' k' hc' hk' heq => by
        dsimp only [d] at hl heq
        have hk := (faSmemK_bounds (Br := Br) (Bc := Bc) (d := 32 * bd) hc' hk').2
        unfold faSmemBase at hl; omega)]
    have hAcc_pres : ∀ r col, r < Br → col < d →
        skV.smem (faSmemAcc Br Bc d r col) = sk.smem (faSmemAcc Br Bc d r col) := by
      intro r col _ _
      have ha : faSmemBase Br Bc (32 * bd) ≤ faSmemAcc Br Bc d r col := by unfold faSmemAcc; dsimp [d]; omega
      rw [hV_pres _ (fun c' k' hc' hk' heq => by
        dsimp only [d] at ha heq
        have hv := (faSmemV_bounds (Br := Br) (d := 32 * bd) hc' hk').2; omega)]
      rw [hK_pres _ (fun c' k' hc' hk' heq => by
        dsimp only [d] at ha heq
        have hk := (faSmemK_bounds (Br := Br) (Bc := Bc) (d := 32 * bd) hc' hk').2
        unfold faSmemBase at ha; omega)]
    -- Barriers + compute step.
    have hKVLoad : TraceExec (loadKVTileOp Br Bc bd baseK baseV kb) sk skV
        (HardwareCost.seq (HardwareCost.repeatN Bc (HardwareCost.repeatN bd faReadWarpCost))
                          (HardwareCost.repeatN Bc (HardwareCost.repeatN bd faReadWarpCost))) ∅ := by
      have hs := TraceExec.seq hskK_tr hskV_tr
      rw [Set.empty_union] at hs
      exact hs
    have hBar1 : TraceExec .barrier skV skV faBarrierCost ∅ := TraceExec.barrier skV
    have hComp := TraceExec.computeFlops (4 * Br * Bc * d) Bc (flashKVStep Br Bc d hBc kb) skV
    let skComp : GpuState ℝ :=
      { hbm := skV.hbm, smem := flashKVStep Br Bc d hBc kb skV.smem }
    have hBar2 : TraceExec .barrier skComp skComp faBarrierCost ∅ := TraceExec.barrier skComp
    have hBodyTrace :
        TraceExec
          (.seq (loadKVTileOp Br Bc bd baseK baseV kb)
            (.seq .barrier
              (.seq (.computeFlops (4 * Br * Bc * d) Bc (flashKVStep Br Bc d hBc kb)) .barrier)))
          sk skComp (flashKVStepCost Br Bc bd) ∅ := by
      have h3 := TraceExec.seq hComp hBar2
      have h2 := TraceExec.seq hBar1 h3
      have h1 := TraceExec.seq hKVLoad h2
      rw [Set.empty_union, Set.empty_union, Set.empty_union] at h1
      exact h1
    -- Match SMEM score/sum helpers to `FlashAttention.lean` mathematical functions.
    have hscore_eq : ∀ r c, r < Br → c < Bc →
        smemTileScore Br Bc d skV.smem r c =
          ∑ k : Fin d,
            s₀.hbm (baseQ + (tr.val * Br + r) * d + k.val) *
              s₀.hbm (baseK + (kb * Bc + c) * d + k.val) := by
      intro r c hr hc
      unfold smemTileScore
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [hQ_skV r k.val hr k.isLt, hK_skV c k.val hc k.isLt]
    have hmb_eq : ∀ r, r < Br →
        rowMaxFromSmem Br Bc d hBc skV.smem r = blkMax r ⟨kb, hkb⟩ := by
      intro r hr
      unfold rowMaxFromSmem blkMax hbmRowBlockMax
      dsimp only
      have h0 : smemTileScore Br Bc d skV.smem r 0 =
          ∑ k : Fin d, s₀.hbm (baseQ + (tr.val * Br + r) * d + k.val) *
            s₀.hbm (baseK + (kb * Bc + 0) * d + k.val) :=
        hscore_eq r 0 hr hBc
      have hfold : ∀ (n : ℕ) (f₁ f₂ : ℕ → ℝ) (a₁ a₂ : ℝ),
          n ≤ Bc → a₁ = a₂ → (∀ c : ℕ, c < n → f₁ c = f₂ c) →
          Fin.foldl n (fun acc (c : Fin n) => max acc (f₁ c.val)) a₁ =
          Fin.foldl n (fun acc (c : Fin n) => max acc (f₂ c.val)) a₂ := by
        intro n f₁ f₂ a₁ a₂ hn ha hf
        induction n generalizing a₁ a₂ with
        | zero => simp [Fin.foldl_zero, ha]
        | succ m ih =>
            rw [Fin.foldl_succ_last, Fin.foldl_succ_last]
            simp only [Fin.val_castSucc, Fin.val_last]
            rw [ih a₁ a₂ (by omega) ha (fun c hc => hf c (by omega))]
            congr 1
            exact hf m (Nat.lt_succ_self m)
      exact hfold Bc
        (fun c => smemTileScore Br Bc d skV.smem r c)
        (fun c => ∑ k : Fin d,
          s₀.hbm (baseQ + (tr.val * Br + r) * d + k.val) *
            s₀.hbm (baseK + (kb * Bc + c) * d + k.val))
        (smemTileScore Br Bc d skV.smem r 0)
        (∑ k : Fin d, s₀.hbm (baseQ + (tr.val * Br + r) * d + k.val) *
          s₀.hbm (baseK + (kb * Bc + 0) * d + k.val))
        le_rfl h0 (fun c hc => hscore_eq r c hr hc)
    have hlb_eq : ∀ r, r < Br →
        tileExpSum Br Bc d skV.smem (rowMaxFromSmem Br Bc d hBc skV.smem r) r =
          blockExpSum (qScore r) (blkMax r ⟨kb, hkb⟩) ⟨kb, hkb⟩ := by
      intro r hr
      unfold tileExpSum blockExpSum
      rw [hmb_eq r hr]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [hscore_eq r c.val hr c.isLt]
    have hab_eq : ∀ r col (hcol : col < d), r < Br →
        tileAccSum Br Bc d skV.smem (rowMaxFromSmem Br Bc d hBc skV.smem r) r col =
          blockAccSum (qScore r) (vColAt ⟨col, hcol⟩) (blkMax r ⟨kb, hkb⟩) ⟨kb, hkb⟩ := by
      intro r col hcol hr
      unfold tileAccSum blockAccSum
      rw [hmb_eq r hr]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [hscore_eq r c.val hr c.isLt, hV_skV c.val col c.isLt hcol]
    -- Verify `KvInv (kb + 1) skComp`.
    refine ⟨skComp, hBodyTrace, ?_, ?_, ?_⟩
    · exact hhbm_skV.trans (hhbm_skK.trans hhbm_sk)
    · intro r kCol hr hkCol
      change flashKVStep Br Bc d hBc kb skV.smem (faSmemQ r kCol d) = _
      unfold flashKVStep
      have hq_lt : faSmemQ r kCol d < Br * d := faSmemQ_lt hr hkCol
      have hlt : faSmemQ r kCol d < faSmemBase Br Bc d := by
        unfold faSmemBase; omega
      simp only [hlt, ↓reduceIte]
      exact hQ_skV r kCol hr hkCol
    · intro _ r col hcol hr
      simp only [Nat.add_sub_cancel]
      have hM_addr : faSmemBase Br Bc d ≤ faSmemM Br Bc d r ∧
          faSmemM Br Bc d r < faSmemBase Br Bc d + Br := by
        unfold faSmemM; omega
      have hL_addr : faSmemBase Br Bc d + Br ≤ faSmemL Br Bc d r ∧
          faSmemL Br Bc d r < faSmemBase Br Bc d + 2 * Br := by
        unfold faSmemL; omega
      have hAcc_lt1 : ¬ faSmemAcc Br Bc d r col < faSmemBase Br Bc d := by
        unfold faSmemAcc; omega
      have hAcc_lt2 : ¬ faSmemAcc Br Bc d r col < faSmemBase Br Bc d + Br := by
        unfold faSmemAcc; omega
      have hAcc_lt3 : ¬ faSmemAcc Br Bc d r col < faSmemBase Br Bc d + 2 * Br := by
        unfold faSmemAcc; omega
      have hAcc_lt4 : faSmemAcc Br Bc d r col < faSmemBase Br Bc d + 2 * Br + Br * d := by
        unfold faSmemAcc
        have hrc := rowCol_lt_mul hr hcol
        omega
      have ht_div : (faSmemAcc Br Bc d r col - (faSmemBase Br Bc d + 2 * Br)) / d = r := by
        unfold faSmemAcc
        have hsub : faSmemBase Br Bc d + 2 * Br + r * d + col - (faSmemBase Br Bc d + 2 * Br) =
            r * d + col := by omega
        rw [hsub, Nat.add_comm, Nat.add_mul_div_right _ _ hd_pos, Nat.div_eq_of_lt hcol, Nat.zero_add]
      have ht_mod : (faSmemAcc Br Bc d r col - (faSmemBase Br Bc d + 2 * Br)) % d = col := by
        unfold faSmemAcc
        have hsub : faSmemBase Br Bc d + 2 * Br + r * d + col - (faSmemBase Br Bc d + 2 * Br) =
            r * d + col := by omega
        rw [hsub, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol]
      have hm_off : faSmemM Br Bc d r - faSmemBase Br Bc d = r := by unfold faSmemM; omega
      have hl_off : faSmemL Br Bc d r - (faSmemBase Br Bc d + Br) = r := by unfold faSmemL; omega
      by_cases hkb0 : kb = 0
      · subst hkb0
        rw [flashOnlinePrefix.eq_1]
        dsimp only [skComp]
        refine ⟨?_, ?_, ?_⟩
        · unfold flashKVStep
          have hn1 : ¬ faSmemM Br Bc d r < faSmemBase Br Bc d := by omega
          simp only [hn1, hM_addr.2, ↓reduceIte, hm_off]
          exact hmb_eq r hr
        · unfold flashKVStep
          have hn1 : ¬ faSmemL Br Bc d r < faSmemBase Br Bc d := by omega
          have hn2 : ¬ faSmemL Br Bc d r < faSmemBase Br Bc d + Br := by omega
          simp only [hn1, hn2, hL_addr.2, ↓reduceIte, hl_off]
          exact hlb_eq r hr
        · unfold flashKVStep
          simp only [hAcc_lt1, hAcc_lt2, hAcc_lt3, hAcc_lt4, ↓reduceIte, ht_div, ht_mod]
          exact hab_eq r col hcol hr
      · obtain ⟨k', rfl⟩ := Nat.exists_eq_succ_of_ne_zero hkb0
        rw [flashOnlinePrefix.eq_2]
        simp only [hkb, ↓reduceDIte]
        have ih := hRun_sk (Nat.succ_pos k') r col hcol hr
        rw [Nat.succ_sub_one] at ih
        rcases ih with ⟨ih_m, ih_l, ih_acc⟩
        have hne0 : k'.succ ≠ 0 := Nat.succ_ne_zero k'
        dsimp only [skComp]
        refine ⟨?_, ?_, ?_⟩
        · unfold flashKVStep onlineUpdate
          have hn1 : ¬ faSmemM Br Bc d r < faSmemBase Br Bc d := by omega
          simp only [hn1, hM_addr.2, ↓reduceIte, hm_off, hne0]
          rw [hM_pres r hr, ih_m, hmb_eq r hr]
        · unfold flashKVStep onlineUpdate
          have hn1 : ¬ faSmemL Br Bc d r < faSmemBase Br Bc d := by omega
          have hn2 : ¬ faSmemL Br Bc d r < faSmemBase Br Bc d + Br := by omega
          simp only [hn1, hn2, hL_addr.2, ↓reduceIte, hl_off, hne0]
          rw [hlb_eq r hr, hmb_eq r hr, hM_pres r hr, hL_pres r hr, ih_m, ih_l]
          ring
        · unfold flashKVStep onlineUpdate
          simp only [hAcc_lt1, hAcc_lt2, hAcc_lt3, hAcc_lt4, ↓reduceIte, ht_div, ht_mod, hne0]
          rw [hab_eq r col hcol hr, hmb_eq r hr, hM_pres r hr, hAcc_pres r col hr hcol, ih_m, ih_acc]
          ring
  have hKvInit : KvInv 0 sQ := ⟨hhbm_sQ, hQ_loaded, fun h => by omega⟩
  obtain ⟨sAfterKV, hsKV_tr, hhbm_kv, _, hkv_done⟩ :=
    forLoop_inv_empty Tc _ (flashKVStepCost Br Bc bd) KvInv hKVStep sQ hKvInit
  -- Phase 3: Epilogue normalize `acc / l` into `faSmemOut`.
  have hNorm := TraceExec.computeFlops 0 1 (flashNormalizeStep Br Bc d) sAfterKV
  let sNorm : GpuState ℝ := { hbm := sAfterKV.hbm, smem := flashNormalizeStep Br Bc d sAfterKV.smem }
  have hNorm_cost :
      ({ hbmReadElems := 0, hbmWriteElems := 0, hbmTransactions := 0,
         smemExtraReplays := 0, flops := 0, syncBarriers := 0, span := 1 } : HardwareCost) =
        faComputeCost 0 1 := rfl
  rw [hNorm_cost] at hNorm
  have hNorm_exact : ∀ r col (hcol : col < d), r < Br →
      sNorm.smem (faSmemOut Br Bc d r col) = exactAttn (qScore r) (vColAt ⟨col, hcol⟩) := by
    intro r col hcol hr
    have hrun := hkv_done hTc r col hcol hr
    rcases hrun with ⟨_, hm_l, hm_acc⟩
    have hDivEq :
        sAfterKV.smem (faSmemAcc Br Bc d r col) / sAfterKV.smem (faSmemL Br Bc d r) =
          exactAttn (qScore r) (vColAt ⟨col, hcol⟩) := by
      rw [hm_acc, hm_l]
      exact flashAttn_online_eq_exactAttn hTc hBc (qScore r) (vColAt ⟨col, hcol⟩) (blkMax r)
    dsimp only [sNorm]
    unfold flashNormalizeStep
    have hrc := rowCol_lt_mul hr hcol
    have hbounds :
        faSmemBase Br Bc d + 2 * Br + Br * d ≤ faSmemOut Br Bc d r col ∧
        faSmemOut Br Bc d r col < faSmemBase Br Bc d + 2 * Br + Br * d + Br * d := by
      unfold faSmemOut; omega
    have ht_div : (faSmemOut Br Bc d r col - (faSmemBase Br Bc d + 2 * Br + Br * d)) / d = r := by
      unfold faSmemOut
      have hsub : faSmemBase Br Bc d + 2 * Br + Br * d + r * d + col -
          (faSmemBase Br Bc d + 2 * Br + Br * d) = r * d + col := by omega
      rw [hsub, Nat.add_comm, Nat.add_mul_div_right _ _ hd_pos, Nat.div_eq_of_lt hcol, Nat.zero_add]
    have ht_mod : (faSmemOut Br Bc d r col - (faSmemBase Br Bc d + 2 * Br + Br * d)) % d = col := by
      unfold faSmemOut
      have hsub : faSmemBase Br Bc d + 2 * Br + Br * d + r * d + col -
          (faSmemBase Br Bc d + 2 * Br + Br * d) = r * d + col := by omega
      rw [hsub, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol]
    simp only [hbounds, and_self, ↓reduceIte, ht_div, ht_mod]
    exact hDivEq
  -- Phase 4: Store normalized output tile `O` to HBM.
  obtain ⟨sFinal, hsO_tr, _, hO_stored, hO_pres⟩ :=
    storeOTileOp_trace Br Bc bd baseO tr.val halignO sNorm
  have hCtaTrace :
      TraceExec (flashAttnCtaOp Br Tc Bc bd hBc baseQ baseK baseV baseO tr.val) s₀ sFinal
        (flashCtaCost Br Tc Bc bd) Wtr := by
    have h34 := TraceExec.seq hNorm hsO_tr
    have h234 := TraceExec.seq hsKV_tr h34
    have h1234 := TraceExec.seq hsQ_tr h234
    rw [Set.empty_union, Set.empty_union, Set.empty_union] at h1234
    exact h1234
  refine ⟨sFinal, hCtaTrace, ?_, ?_⟩
  · intro r c hr hc
    rw [hO_stored r c hr hc]
    exact hNorm_exact r c hc hr
  · intro a ha
    rw [hO_pres a ha]
    exact congrFun hhbm_kv a

/-! ## Public Top-Level Multi-CTA Grid Certification Theorem -/

private lemma flashCtaCost_eq_components (Tr Br Tc Bc bd N d : ℕ)
    (hN_Q : N = Tr * Br) (hN_K : N = Tc * Bc) (hd : d = 32 * bd) :
    let tot := HardwareCost.parN Tr (flashCtaCost Br Tc Bc bd)
    tot.hbmReadElems = (flashAttnCost N d Tr).hbmReadElems ∧
    tot.hbmWriteElems = (flashAttnCost N d Tr).hbmWriteElems ∧
    tot.flops = (flashAttnCost N d Tr).flops ∧
    tot.smemExtraReplays = 0 ∧
    tot.hbmTransactions * 32 = tot.hbmTotalElems := by
  intro tot
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [tot, flashCtaCost, flashKVStepCost, HardwareCost.parN, HardwareCost.seq,
      HardwareCost.repeatN, faReadWarpCost, faWriteWarpCost, faBarrierCost, faComputeCost,
      flashAttnCost]
    nth_rw 1 [hN_Q]
    rw [hN_K, hd]
    ring
  · simp only [tot, flashCtaCost, flashKVStepCost, HardwareCost.parN, HardwareCost.seq,
      HardwareCost.repeatN, faReadWarpCost, faWriteWarpCost, faBarrierCost, faComputeCost,
      flashAttnCost]
    rw [hN_Q, hd]
    ring
  · simp only [tot, flashCtaCost, flashKVStepCost, HardwareCost.parN, HardwareCost.seq,
      HardwareCost.repeatN, faReadWarpCost, faWriteWarpCost, faBarrierCost, faComputeCost,
      flashAttnCost]
    nth_rw 1 [hN_Q]
    rw [hN_K, hd]
    ring
  · simp only [tot, flashCtaCost, flashKVStepCost, HardwareCost.parN, HardwareCost.seq,
      HardwareCost.repeatN, faReadWarpCost, faWriteWarpCost, faBarrierCost, faComputeCost]
    ring
  · simp only [tot, HardwareCost.hbmTotalElems, flashCtaCost, flashKVStepCost, HardwareCost.parN,
      HardwareCost.seq, HardwareCost.repeatN, faReadWarpCost, faWriteWarpCost, faBarrierCost,
      faComputeCost]
    ring

/-- Complete single-derivation certification of `flashAttnGridOp` via `TraceExec`:
connects concrete multi-CTA execution to exact `ℝ` un-tiled attention (`exactAttn`),
`flashAttnCost` exact IO/FLOP counts (zero quadratic HBM writes), zero SMEM bank conflicts,
100% coalesced global memory transactions, and `Modifies` frame safety outside `O`. -/
theorem flashAttnOp_certified
    (N d Tr Br Tc Bc bd baseQ baseK baseV baseO : ℕ)
    (hTr : 0 < Tr) (hBr : 0 < Br) (hTc : 0 < Tc) (hBc : 0 < Bc) (hbd : 0 < bd)
    (hN_Q : N = Tr * Br) (hN_K : N = Tc * Bc) (hd : d = 32 * bd)
    (halignQ : baseQ % 32 = 0) (halignK : baseK % 32 = 0)
    (halignV : baseV % 32 = 0) (halignO : baseO % 32 = 0)
    (s₀ : GpuState ℝ) :
    let W := { a | baseO ≤ a ∧ a < baseO + N * d }
    ∃ sFinal cost Wexact,
      TraceExec (flashAttnGridOp Tr Br Tc Bc bd hBc baseQ baseK baseV baseO) s₀ sFinal cost Wexact ∧
      Wexact ⊆ W ∧
      Modifies W s₀ sFinal ∧
      cost.hbmReadElems = (flashAttnCost N d Tr).hbmReadElems ∧
      cost.hbmWriteElems = (flashAttnCost N d Tr).hbmWriteElems ∧
      cost.flops = (flashAttnCost N d Tr).flops ∧
      cost.smemExtraReplays = 0 ∧
      cost.hbmTransactions * 32 = cost.hbmTotalElems ∧
      (∀ (qRow : Fin N) (col : Fin d),
        sFinal.hbm (baseO + qRow.val * d + col.val) =
          exactAttn
            (fun j : Fin (Tc * Bc) =>
              ∑ k : Fin d, s₀.hbm (baseQ + qRow.val * d + k.val) *
                           s₀.hbm (baseK + j.val * d + k.val))
            (fun j : Fin (Tc * Bc) =>
              s₀.hbm (baseV + j.val * d + col.val))) := by
  intro W
  have hspec := fun tr : Fin Tr =>
    cta_trace_certified Tr Br Tc Bc bd baseQ baseK baseV baseO
      hBr hTc hBc hbd halignQ halignK halignV halignO s₀ tr
  choose blockOut hblock using hspec
  let S := Br * (32 * bd)
  let blockWrites : Fin Tr → Set ℕ := fun tr =>
    { a | baseO + tr.val * Br * (32 * bd) ≤ a ∧ a < baseO + (tr.val + 1) * Br * (32 * bd) }
  have hbw_eq : ∀ (b : Fin Tr) (a : ℕ),
      a ∈ blockWrites b ↔ baseO + b.val * S ≤ a ∧ a < baseO + b.val * S + S := by
    intro b a
    have h1 : b.val * Br * (32 * bd) = b.val * S := by dsimp [S]; ring
    have h2 : (b.val + 1) * Br * (32 * bd) = b.val * S + S := by dsimp [S]; ring
    change (baseO + b.val * Br * (32 * bd) ≤ a ∧ a < baseO + (b.val + 1) * Br * (32 * bd)) ↔
      (baseO + b.val * S ≤ a ∧ a < baseO + b.val * S + S)
    rw [h1, h2, Nat.add_assoc]
  have hS_pos : 0 < S := by
    have : 0 < 32 * bd := by omega
    exact Nat.mul_pos hBr this
  let sFinal : GpuState ℝ :=
    { hbm := fun a =>
        if _h : baseO ≤ a ∧ a < baseO + N * (32 * bd) then
          let idx := (a - baseO) / S
          if hidx : idx < Tr then (blockOut ⟨idx, hidx⟩).hbm a else s₀.hbm a
        else s₀.hbm a
      smem := s₀.smem }
  have hdisj : ∀ b₁ b₂ : Fin Tr, b₁ ≠ b₂ → Disjoint (blockWrites b₁) (blockWrites b₂) := by
    intro b₁ b₂ hne
    rw [Set.disjoint_left]
    intro a ha₁ ha₂
    rw [hbw_eq] at ha₁ ha₂
    rcases ha₁ with ⟨h1l, h1u⟩
    rcases ha₂ with ⟨h2l, h2u⟩
    have hb : b₁.val ≠ b₂.val := fun h => hne (Fin.ext h)
    have hltgt : b₁.val < b₂.val ∨ b₂.val < b₁.val := Nat.lt_or_gt.mp hb
    rcases hltgt with hlt | hgt
    · have : (b₁.val + 1) * S ≤ b₂.val * S := Nat.mul_le_mul_right S hlt
      have : (b₁.val + 1) * S = b₁.val * S + S := by ring
      omega
    · have : (b₂.val + 1) * S ≤ b₁.val * S := Nat.mul_le_mul_right S hgt
      have : (b₂.val + 1) * S = b₂.val * S + S := by ring
      omega
  have hagree : ∀ b : Fin Tr, ∀ a, a ∈ blockWrites b → sFinal.hbm a = (blockOut b).hbm a := by
    intro b a ha
    rw [hbw_eq] at ha
    rcases ha with ⟨hal, hau⟩
    have hN_S : N * (32 * bd) = Tr * S := by rw [hN_Q]; dsimp [S]; ring
    have ha_in : baseO ≤ a ∧ a < baseO + N * (32 * bd) := by
      have hb1 : b.val + 1 ≤ Tr := b.isLt
      have hmul : (b.val + 1) * S ≤ Tr * S := Nat.mul_le_mul_right S hb1
      have h1 : (b.val + 1) * S = b.val * S + S := by ring
      omega
    have hdiv : (a - baseO) / S = b.val := by
      have heq := Nat.div_add_mod (a - baseO) S
      have hmod := Nat.mod_lt (a - baseO) hS_pos
      have hlt_b : (a - baseO) / S < b.val + 1 := by
        by_contra hc
        have hge : b.val + 1 ≤ (a - baseO) / S := Nat.le_of_not_lt hc
        have := Nat.mul_le_mul_left S hge
        have h1 : S * (b.val + 1) = b.val * S + S := by ring
        omega
      have hgt_b : b.val ≤ (a - baseO) / S := by
        by_contra hc
        have hlt' : (a - baseO) / S + 1 ≤ b.val := Nat.lt_of_not_ge hc
        have := Nat.mul_le_mul_left S hlt'
        have h1 : S * ((a - baseO) / S + 1) = S * ((a - baseO) / S) + S := by ring
        have h2 : S * b.val = b.val * S := by ring
        omega
      omega
    dsimp only [sFinal]
    simp only [ha_in, and_self, ↓reduceDIte, hdiv, b.isLt]
  have hpres : ∀ a, (∀ b : Fin Tr, a ∉ blockWrites b) → sFinal.hbm a = s₀.hbm a := by
    intro a ha
    dsimp only [sFinal]
    split_ifs with h1 h2
    · exfalso
      apply ha ⟨(a - baseO) / S, h2⟩
      rw [hbw_eq]
      dsimp only
      have heq := Nat.div_add_mod (a - baseO) S
      have hmod := Nat.mod_lt (a - baseO) hS_pos
      have hcomm : S * ((a - baseO) / S) = ((a - baseO) / S) * S := by ring
      omega
    · rfl
    · rfl
  have hgrid := TraceExec.parGrid blockOut (fun _ => flashCtaCost Br Tc Bc bd) blockWrites
    (fun b => (hblock b).1) hdisj hagree hpres
  obtain ⟨k, hkTr⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hTr)
  have hfold : Fin.foldl Tr (fun acc (_ : Fin Tr) => HardwareCost.par acc (flashCtaCost Br Tc Bc bd))
      HardwareCost.zero = HardwareCost.parN Tr (flashCtaCost Br Tc Bc bd) := by
    have hparStep : ∀ m (c : HardwareCost),
        HardwareCost.par (HardwareCost.parN m c) c = HardwareCost.parN (m + 1) c := by
      intro m c; ext <;> simp [HardwareCost.par, HardwareCost.parN, Nat.add_mul]
    have hparZero : ∀ c : HardwareCost, HardwareCost.par HardwareCost.zero c = c := by
      intro c; ext <;> simp [HardwareCost.par, HardwareCost.zero]
    have hparOne : ∀ c : HardwareCost, HardwareCost.parN 1 c = c := by
      intro c; ext <;> simp [HardwareCost.parN]
    have hfoldl : ∀ (n m : ℕ) (c : HardwareCost),
        Fin.foldl n (fun a _ => HardwareCost.par a c) (HardwareCost.parN m c) =
          HardwareCost.parN (m + n) c := by
      intro n m c
      induction n with
      | zero => simp [Fin.foldl_zero]
      | succ j ih => rw [Fin.foldl_succ_last, ih, hparStep, Nat.add_assoc]
    subst hkTr
    rw [Fin.foldl_succ, hparZero]
    nth_rw 2 [← hparOne (flashCtaCost Br Tc Bc bd)]
    rw [hfoldl, Nat.add_comm 1 k]
  rw [hfold] at hgrid
  let Wexact := { a | ∃ b : Fin Tr, a ∈ blockWrites b }
  have hWsub : Wexact ⊆ W := by
    intro a ⟨b, ha⟩
    rw [hbw_eq] at ha
    rcases ha with ⟨hal, hau⟩
    have hN_S : N * d = Tr * S := by rw [hN_Q, hd]; dsimp [S]; ring
    have hb1 : b.val + 1 ≤ Tr := b.isLt
    have hmul : (b.val + 1) * S ≤ Tr * S := Nat.mul_le_mul_right S hb1
    have h1 : (b.val + 1) * S = b.val * S + S := by ring
    rw [h1] at hmul
    dsimp only [W]
    rw [hN_S]
    refine ⟨?_, Nat.lt_of_lt_of_le hau ?_⟩
    · exact Nat.le_trans (Nat.le_add_right baseO (b.val * S)) hal
    · have hadd : baseO + (b.val * S + S) ≤ baseO + Tr * S := Nat.add_le_add_left hmul baseO
      omega
  have hMod : Modifies W s₀ sFinal :=
    Modifies.mono hWsub (TraceExec.frame_modifies hgrid)
  obtain ⟨hc1, hc2, hc3, hc4, hc5⟩ := flashCtaCost_eq_components Tr Br Tc Bc bd N d hN_Q hN_K hd
  refine ⟨sFinal, HardwareCost.parN Tr (flashCtaCost Br Tc Bc bd), Wexact,
    hgrid, hWsub, hMod, hc1, hc2, hc3, hc4, hc5, ?_⟩
  intro qRow col
  have hq : qRow.val < Tr * Br := by rw [← hN_Q]; exact qRow.isLt
  let trVal := qRow.val / Br
  let r := qRow.val % Br
  have htr_lt : trVal < Tr := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at hq)
  have hr_lt : r < Br := Nat.mod_lt _ hBr
  have hq_decomp : trVal * Br + r = qRow.val := by
    have hdm := Nat.div_add_mod qRow.val Br
    rw [Nat.mul_comm] at hdm
    exact hdm
  let tr : Fin Tr := ⟨trVal, htr_lt⟩
  have ha_in : baseO + qRow.val * d + col.val ∈ blockWrites tr := by
    rw [hbw_eq]
    have hcol_lt : col.val < 32 * bd := by rw [← hd]; exact col.isLt
    have hq_d : qRow.val * d = tr.val * S + r * (32 * bd) := by
      dsimp [tr, S]; rw [← hq_decomp, hd]; ring
    have hr_hi : r * (32 * bd) + (32 * bd) ≤ S := by
      have hr1 : r + 1 ≤ Br := hr_lt
      have h1 : (r + 1) * (32 * bd) ≤ Br * (32 * bd) := Nat.mul_le_mul_right (32 * bd) hr1
      dsimp [S]; rw [Nat.add_mul, Nat.one_mul] at h1; exact h1
    dsimp only [tr, S] at hq_d ⊢
    omega
  rw [hagree tr _ ha_in]
  have hcta_eq := (hblock tr).2.1 r col.val hr_lt (by rw [← hd]; exact col.isLt)
  dsimp only [tr] at hcta_eq
  rw [hq_decomp, ← hd] at hcta_eq
  exact hcta_eq

end RoofLean.Kernels
