/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Core.Cost
public import RoofLean.Layout.Swizzle
public import Mathlib.Data.Set.Basic

/-!
# Structured Two-Level GPU Kernel IR, TraceExec, and Explicit Footprint Frames

Models a two-level GPU memory hierarchy (`GpuState` with HBM and SMEM), explicit memory
modification frames (`Modifies`), and a structured `KernelOp` intermediate representation.

Every kernel execution has:
* `Exec`: functional state transition semantics.
* `TraceExec`: semantics augmented with accumulated `HardwareCost` (HBM elements,
  128B transactions, SMEM bank-conflict extra replays, FLOPs, barriers, span) and HBM
  write-footprint sets `Set ℕ`.
* `TraceExec.erase`: exact correspondence between traced and untraced execution.
* `TraceExec.frame_modifies`: automatic proof that no HBM address outside the declared
  write footprint is ever modified.
-/

@[expose] public section

namespace RoofLean

/-- Two-level GPU memory state separating global HBM from on-chip shared memory (SMEM). -/
structure GpuState (Val : Type) where
  hbm : ℕ → Val
  smem : ℕ → Val

/-- Explicit memory frame judgment: `s₂.hbm` agrees with `s₁.hbm` outside `allowed`. -/
def Modifies {Val : Type} (allowed : Set ℕ) (s₁ s₂ : GpuState Val) : Prop :=
  ∀ a, a ∉ allowed → s₂.hbm a = s₁.hbm a

namespace Modifies

variable {Val : Type}

theorem refl (allowed : Set ℕ) (s : GpuState Val) : Modifies allowed s s :=
  fun _ _ => rfl

theorem trans {W₁ W₂ : Set ℕ} {s₁ s₂ s₃ : GpuState Val}
    (h₁ : Modifies W₁ s₁ s₂) (h₂ : Modifies W₂ s₂ s₃) :
    Modifies (W₁ ∪ W₂) s₁ s₃ := by
  intro a ha
  have ha₁ : a ∉ W₁ := fun h => ha (Or.inl h)
  have ha₂ : a ∉ W₂ := fun h => ha (Or.inr h)
  rw [h₂ a ha₂, h₁ a ha₁]

theorem mono {W₁ W₂ : Set ℕ} {s₁ s₂ : GpuState Val}
    (hsub : W₁ ⊆ W₂) (h : Modifies W₁ s₁ s₂) : Modifies W₂ s₁ s₂ :=
  fun a ha => h a (fun hmem => ha (hsub hmem))

end Modifies

/-- Apply `n` lane updates `[0..n)` onto a memory map using `idx` and `val`. -/
def applyLanesAux {Val : Type} (mem : ℕ → Val) : ℕ → (ℕ → ℕ) → (ℕ → Val) → (ℕ → Val)
  | 0, _, _ => mem
  | n + 1, idx, val =>
      Function.update (applyLanesAux mem n idx val) (idx n) (val n)

theorem applyLanesAux_outside {Val : Type} (mem : ℕ → Val) (n : ℕ)
    (idx : ℕ → ℕ) (val : ℕ → Val) (a : ℕ)
    (hnot : ∀ i, i < n → a ≠ idx i) :
    applyLanesAux mem n idx val a = mem a := by
  induction n with
  | zero => rfl
  | succ k ih =>
      unfold applyLanesAux
      have hne : a ≠ idx k := hnot k (Nat.lt_succ_self k)
      rw [Function.update_of_ne hne]
      exact ih (fun i hi => hnot i (Nat.lt_succ_of_lt hi))

/-- Apply 32 warp-lane updates to a flat memory function. -/
def applyWarpLanes {Val : Type} (mem : ℕ → Val)
    (idx : Fin 32 → ℕ) (val : Fin 32 → Val) : ℕ → Val :=
  applyLanesAux mem 32
    (fun i => if h : i < 32 then idx ⟨i, h⟩ else 0)
    (fun i => if h : i < 32 then val ⟨i, h⟩ else mem 0)

theorem applyWarpLanes_outside {Val : Type} (mem : ℕ → Val)
    (idx : Fin 32 → ℕ) (val : Fin 32 → Val) (a : ℕ)
    (hnot : a ∉ Set.range idx) :
    applyWarpLanes mem idx val a = mem a := by
  unfold applyWarpLanes
  apply applyLanesAux_outside
  intro i hi
  simp only [hi, ↓reduceDIte]
  intro heq
  exact hnot ⟨⟨i, hi⟩, heq.symm⟩

/-- Structured GPU Kernel Intermediate Representation over a two-level HBM/SMEM machine. -/
inductive KernelOp (Val : Type) where
  | nop
  | hbmReadWarp (addrs : Fin 32 → ℕ) (destSmem : Fin 32 → ℕ)
  | hbmWriteWarp (srcSmem : Fin 32 → ℕ) (addrs : Fin 32 → ℕ)
  | smemLoadWarp (srcSmem : Fin 32 → ℕ) (updateSmem : (Fin 32 → Val) → (ℕ → Val) → (ℕ → Val))
  | smemStoreWarp (destSmem : Fin 32 → ℕ) (vals : GpuState Val → Fin 32 → Val)
  | computeFlops (nFlops spanCost : ℕ) (smemFn : (ℕ → Val) → (ℕ → Val))
  | barrier
  | seq (op₁ op₂ : KernelOp Val)
  | forLoop (iters : ℕ) (body : ℕ → KernelOp Val)
  | parGrid (blocks : ℕ) (blockOp : ℕ → KernelOp Val)

/-- Untraced functional execution semantics for `KernelOp`. -/
inductive Exec {Val : Type} : KernelOp Val → GpuState Val → GpuState Val → Prop where
  | nop (s : GpuState Val) : Exec .nop s s
  | hbmReadWarp (addrs destSmem : Fin 32 → ℕ) (s : GpuState Val) :
      Exec (.hbmReadWarp addrs destSmem) s
        { hbm := s.hbm
          smem := applyWarpLanes s.smem destSmem (fun l => s.hbm (addrs l)) }
  | hbmWriteWarp (srcSmem addrs : Fin 32 → ℕ) (s : GpuState Val) :
      Exec (.hbmWriteWarp srcSmem addrs) s
        { hbm := applyWarpLanes s.hbm addrs (fun l => s.smem (srcSmem l))
          smem := s.smem }
  | smemLoadWarp (srcSmem : Fin 32 → ℕ) (updateSmem : (Fin 32 → Val) → (ℕ → Val) → (ℕ → Val))
      (s : GpuState Val) :
      Exec (.smemLoadWarp srcSmem updateSmem) s
        { hbm := s.hbm
          smem := updateSmem (fun l => s.smem (srcSmem l)) s.smem }
  | smemStoreWarp (destSmem : Fin 32 → ℕ) (vals : GpuState Val → Fin 32 → Val)
      (s : GpuState Val) :
      Exec (.smemStoreWarp destSmem vals) s
        { hbm := s.hbm
          smem := applyWarpLanes s.smem destSmem (vals s) }
  | computeFlops (nFlops spanCost : ℕ) (smemFn : (ℕ → Val) → (ℕ → Val)) (s : GpuState Val) :
      Exec (.computeFlops nFlops spanCost smemFn) s
        { hbm := s.hbm, smem := smemFn s.smem }
  | barrier (s : GpuState Val) : Exec .barrier s s
  | seq {op₁ op₂ : KernelOp Val} {s₁ s₂ s₃ : GpuState Val} :
      Exec op₁ s₁ s₂ → Exec op₂ s₂ s₃ → Exec (.seq op₁ op₂) s₁ s₃
  | forLoop_zero {body : ℕ → KernelOp Val} (s : GpuState Val) :
      Exec (.forLoop 0 body) s s
  | forLoop_succ {k : ℕ} {body : ℕ → KernelOp Val} {s₁ s₂ s₃ : GpuState Val} :
      Exec (.forLoop k body) s₁ s₂ → Exec (body k) s₂ s₃ →
      Exec (.forLoop (k + 1) body) s₁ s₃
  | parGrid {blocks : ℕ} {blockOp : ℕ → KernelOp Val}
      {s₀ sFinal : GpuState Val}
      (blockOut : Fin blocks → GpuState Val)
      (blockWrites : Fin blocks → Set ℕ) :
      (∀ b : Fin blocks, Exec (blockOp b.val) s₀ (blockOut b)) →
      (∀ b₁ b₂ : Fin blocks, b₁ ≠ b₂ → Disjoint (blockWrites b₁) (blockWrites b₂)) →
      (∀ b : Fin blocks, ∀ a, a ∈ blockWrites b → sFinal.hbm a = (blockOut b).hbm a) →
      (∀ a, (∀ b : Fin blocks, a ∉ blockWrites b) → sFinal.hbm a = s₀.hbm a) →
      Exec (.parGrid blocks blockOp) s₀ sFinal

/-- Cost-and-footprint-instrumented execution semantics for `KernelOp`. -/
inductive TraceExec {Val : Type} :
    KernelOp Val → GpuState Val → GpuState Val → HardwareCost → Set ℕ → Prop where
  | nop (s : GpuState Val) :
      TraceExec .nop s s HardwareCost.zero ∅
  | hbmReadWarp (addrs destSmem : Fin 32 → ℕ) (s : GpuState Val) :
      TraceExec (.hbmReadWarp addrs destSmem) s
        { hbm := s.hbm
          smem := applyWarpLanes s.smem destSmem (fun l => s.hbm (addrs l)) }
        { hbmReadElems := 32
          hbmWriteElems := 0
          hbmTransactions := warpTransactions addrs
          smemExtraReplays := extraReplaysOf (fun l => bankOf (destSmem l))
          flops := 0
          syncBarriers := 0
          span := 1 }
        ∅
  | hbmWriteWarp (srcSmem addrs : Fin 32 → ℕ) (s : GpuState Val) :
      TraceExec (.hbmWriteWarp srcSmem addrs) s
        { hbm := applyWarpLanes s.hbm addrs (fun l => s.smem (srcSmem l))
          smem := s.smem }
        { hbmReadElems := 0
          hbmWriteElems := 32
          hbmTransactions := warpTransactions addrs
          smemExtraReplays := extraReplaysOf (fun l => bankOf (srcSmem l))
          flops := 0
          syncBarriers := 0
          span := 1 }
        (Set.range addrs)
  | smemLoadWarp (srcSmem : Fin 32 → ℕ) (updateSmem : (Fin 32 → Val) → (ℕ → Val) → (ℕ → Val))
      (s : GpuState Val) :
      TraceExec (.smemLoadWarp srcSmem updateSmem) s
        { hbm := s.hbm
          smem := updateSmem (fun l => s.smem (srcSmem l)) s.smem }
        { hbmReadElems := 0
          hbmWriteElems := 0
          hbmTransactions := 0
          smemExtraReplays := extraReplaysOf (fun l => bankOf (srcSmem l))
          flops := 0
          syncBarriers := 0
          span := 1 }
        ∅
  | smemStoreWarp (destSmem : Fin 32 → ℕ) (vals : GpuState Val → Fin 32 → Val)
      (s : GpuState Val) :
      TraceExec (.smemStoreWarp destSmem vals) s
        { hbm := s.hbm
          smem := applyWarpLanes s.smem destSmem (vals s) }
        { hbmReadElems := 0
          hbmWriteElems := 0
          hbmTransactions := 0
          smemExtraReplays := extraReplaysOf (fun l => bankOf (destSmem l))
          flops := 0
          syncBarriers := 0
          span := 1 }
        ∅
  | computeFlops (nFlops spanCost : ℕ) (smemFn : (ℕ → Val) → (ℕ → Val)) (s : GpuState Val) :
      TraceExec (.computeFlops nFlops spanCost smemFn) s
        { hbm := s.hbm, smem := smemFn s.smem }
        { hbmReadElems := 0
          hbmWriteElems := 0
          hbmTransactions := 0
          smemExtraReplays := 0
          flops := nFlops
          syncBarriers := 0
          span := spanCost }
        ∅
  | barrier (s : GpuState Val) :
      TraceExec .barrier s s
        { hbmReadElems := 0
          hbmWriteElems := 0
          hbmTransactions := 0
          smemExtraReplays := 0
          flops := 0
          syncBarriers := 1
          span := 1 }
        ∅
  | seq {op₁ op₂ : KernelOp Val} {s₁ s₂ s₃ : GpuState Val}
      {c₁ c₂ : HardwareCost} {W₁ W₂ : Set ℕ} :
      TraceExec op₁ s₁ s₂ c₁ W₁ →
      TraceExec op₂ s₂ s₃ c₂ W₂ →
      TraceExec (.seq op₁ op₂) s₁ s₃ (HardwareCost.seq c₁ c₂) (W₁ ∪ W₂)
  | forLoop_zero {body : ℕ → KernelOp Val} (s : GpuState Val) :
      TraceExec (.forLoop 0 body) s s HardwareCost.zero ∅
  | forLoop_succ {k : ℕ} {body : ℕ → KernelOp Val} {s₁ s₂ s₃ : GpuState Val}
      {c₁ c₂ : HardwareCost} {W₁ W₂ : Set ℕ} :
      TraceExec (.forLoop k body) s₁ s₂ c₁ W₁ →
      TraceExec (body k) s₂ s₃ c₂ W₂ →
      TraceExec (.forLoop (k + 1) body) s₁ s₃ (HardwareCost.seq c₁ c₂) (W₁ ∪ W₂)
  | parGrid {blocks : ℕ} {blockOp : ℕ → KernelOp Val}
      {s₀ sFinal : GpuState Val}
      (blockOut : Fin blocks → GpuState Val)
      (blockCost : Fin blocks → HardwareCost)
      (blockWrites : Fin blocks → Set ℕ) :
      (∀ b : Fin blocks, TraceExec (blockOp b.val) s₀ (blockOut b) (blockCost b) (blockWrites b)) →
      (∀ b₁ b₂ : Fin blocks, b₁ ≠ b₂ → Disjoint (blockWrites b₁) (blockWrites b₂)) →
      (∀ b : Fin blocks, ∀ a, a ∈ blockWrites b → sFinal.hbm a = (blockOut b).hbm a) →
      (∀ a, (∀ b : Fin blocks, a ∉ blockWrites b) → sFinal.hbm a = s₀.hbm a) →
      TraceExec (.parGrid blocks blockOp) s₀ sFinal
        (Fin.foldl blocks (fun acc b => HardwareCost.par acc (blockCost b)) HardwareCost.zero)
        { a | ∃ b : Fin blocks, a ∈ blockWrites b }

/-- Soundness of trace erasure: every cost-instrumented execution corresponds to an `Exec`. -/
theorem TraceExec.erase {Val : Type} {op : KernelOp Val} {s₁ s₂ : GpuState Val}
    {c : HardwareCost} {W : Set ℕ}
    (h : TraceExec op s₁ s₂ c W) : Exec op s₁ s₂ := by
  induction h with
  | nop s => exact Exec.nop s
  | hbmReadWarp addrs destSmem s => exact Exec.hbmReadWarp addrs destSmem s
  | hbmWriteWarp srcSmem addrs s => exact Exec.hbmWriteWarp srcSmem addrs s
  | smemLoadWarp srcSmem updateSmem s => exact Exec.smemLoadWarp srcSmem updateSmem s
  | smemStoreWarp destSmem vals s => exact Exec.smemStoreWarp destSmem vals s
  | computeFlops nFlops spanCost smemFn s => exact Exec.computeFlops nFlops spanCost smemFn s
  | barrier s => exact Exec.barrier s
  | seq _ _ ih₁ ih₂ => exact Exec.seq ih₁ ih₂
  | forLoop_zero s => exact Exec.forLoop_zero s
  | forLoop_succ _ _ ih₁ ih₂ => exact Exec.forLoop_succ ih₁ ih₂
  | parGrid blockOut _ blockWrites _ hdisj hagree hpres ih =>
      exact Exec.parGrid blockOut blockWrites ih hdisj hagree hpres

/-- Frame preservation theorem: `TraceExec` guarantees HBM outside `W` is untouched. -/
theorem TraceExec.frame_modifies {Val : Type} {op : KernelOp Val} {s₁ s₂ : GpuState Val}
    {c : HardwareCost} {W : Set ℕ}
    (h : TraceExec op s₁ s₂ c W) : Modifies W s₁ s₂ := by
  induction h with
  | nop s => exact Modifies.refl _ s
  | hbmReadWarp _ _ s => exact Modifies.refl _ s
  | hbmWriteWarp srcSmem addrs s =>
      intro a ha
      exact applyWarpLanes_outside s.hbm addrs (fun l => s.smem (srcSmem l)) a ha
  | smemLoadWarp _ _ s => exact Modifies.refl _ s
  | smemStoreWarp _ _ s => exact Modifies.refl _ s
  | computeFlops _ _ _ s => exact Modifies.refl _ s
  | barrier s => exact Modifies.refl _ s
  | seq _ _ ih₁ ih₂ => exact Modifies.trans ih₁ ih₂
  | forLoop_zero s => exact Modifies.refl _ s
  | forLoop_succ _ _ ih₁ ih₂ => exact Modifies.trans ih₁ ih₂
  | parGrid _ _ _ _ _ _ hpres =>
      intro a ha
      exact hpres a (fun b hb => ha ⟨b, hb⟩)

/-- Compositional sequential cost rule. -/
theorem TraceExec.seq_cost {Val : Type} {op₁ op₂ : KernelOp Val}
    {s₁ s₂ s₃ : GpuState Val} {c₁ c₂ : HardwareCost} {W₁ W₂ : Set ℕ}
    (h₁ : TraceExec op₁ s₁ s₂ c₁ W₁) (h₂ : TraceExec op₂ s₂ s₃ c₂ W₂) :
    TraceExec (.seq op₁ op₂) s₁ s₃ (HardwareCost.seq c₁ c₂) (W₁ ∪ W₂) :=
  TraceExec.seq h₁ h₂

/-- Constant-body `forLoop` cost collapses cleanly to `HardwareCost.repeatN k stepCost`. -/
theorem TraceExec.forLoop_cost {Val : Type} (k : ℕ) (body : ℕ → KernelOp Val)
    (stepCost : HardwareCost) (s : ℕ → GpuState Val) (W : ℕ → Set ℕ)
    (hstep : ∀ i, i < k → TraceExec (body i) (s i) (s (i + 1)) stepCost (W i)) :
    ∃ Wtot, TraceExec (.forLoop k body) (s 0) (s k) (HardwareCost.repeatN k stepCost) Wtot := by
  induction k with
  | zero =>
      refine ⟨∅, ?_⟩
      rw [HardwareCost.repeatN_zero_eq]
      exact TraceExec.forLoop_zero (s 0)
  | succ m ih =>
      obtain ⟨Wm, hm⟩ := ih (fun i hi => hstep i (Nat.lt_succ_of_lt hi))
      have hm_last := hstep m (Nat.lt_succ_self m)
      refine ⟨Wm ∪ W m, ?_⟩
      rw [HardwareCost.repeatN_succ]
      exact TraceExec.forLoop_succ hm hm_last

private lemma par_parN_step (m : ℕ) (c : HardwareCost) :
    HardwareCost.par (HardwareCost.parN m c) c = HardwareCost.parN (m + 1) c := by
  ext <;> simp [HardwareCost.par, HardwareCost.parN, Nat.add_mul]

private lemma par_zero_eq (c : HardwareCost) :
    HardwareCost.par HardwareCost.zero c = c := by
  ext <;> simp [HardwareCost.par, HardwareCost.zero]

private lemma parN_one_eq (c : HardwareCost) :
    HardwareCost.parN 1 c = c := by
  ext <;> simp [HardwareCost.parN]

private theorem foldl_par_parN (n m : ℕ) (c : HardwareCost) :
    Fin.foldl n (fun a _ => HardwareCost.par a c) (HardwareCost.parN m c) =
      HardwareCost.parN (m + n) c := by
  induction n with
  | zero => simp [Fin.foldl_zero]
  | succ k ih =>
      rw [Fin.foldl_succ_last, ih, par_parN_step, Nat.add_assoc]

/-- Parallel grid cost rule for `blocks ≥ 1` homogeneous CTAs collapses to `HardwareCost.parN`. -/
theorem TraceExec.parGrid_cost {Val : Type} {blocks : ℕ} (hblocks : 0 < blocks)
    {blockOp : ℕ → KernelOp Val} {s₀ sFinal : GpuState Val}
    (blockOut : Fin blocks → GpuState Val)
    (blockCost : HardwareCost)
    (blockWrites : Fin blocks → Set ℕ)
    (hrun : ∀ b : Fin blocks, TraceExec (blockOp b.val) s₀ (blockOut b) blockCost (blockWrites b))
    (hdisj : ∀ b₁ b₂ : Fin blocks, b₁ ≠ b₂ → Disjoint (blockWrites b₁) (blockWrites b₂))
    (hagree : ∀ b : Fin blocks, ∀ a, a ∈ blockWrites b → sFinal.hbm a = (blockOut b).hbm a)
    (hpres : ∀ a, (∀ b : Fin blocks, a ∉ blockWrites b) → sFinal.hbm a = s₀.hbm a) :
    ∃ Wtot, TraceExec (.parGrid blocks blockOp) s₀ sFinal (HardwareCost.parN blocks blockCost) Wtot := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hblocks)
  refine ⟨{ a | ∃ b : Fin (k + 1), a ∈ blockWrites b }, ?_⟩
  have hfold : Fin.foldl (k + 1) (fun acc _ => HardwareCost.par acc blockCost) HardwareCost.zero =
      HardwareCost.parN (k + 1) blockCost := by
    rw [Fin.foldl_succ, par_zero_eq]
    nth_rw 2 [← parN_one_eq blockCost]
    rw [foldl_par_parN, Nat.add_comm 1 k]
  rw [← hfold]
  exact TraceExec.parGrid blockOut (fun _ => blockCost) blockWrites hrun hdisj hagree hpres

end RoofLean
