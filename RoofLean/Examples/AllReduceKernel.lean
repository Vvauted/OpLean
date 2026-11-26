/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.Lang.Syntax
public import RoofLean.Lang.Tactic

/-!
# Verified Kernel 4: Asymmetric Split-Buffer `all_reduce` (`RoofLean.Examples.AllReduceKernel`)

Multi-rank collective reduction kernel featuring asymmetric conditional prefetch branches
(`pred_split "peer_buffer_mode"`):
* `then` branch issues two overlapped peer HBM loads + `wait_vm 1` + partial `v_add` + `wait_vm 0`.
* `else` branch issues one HBM load + `wait_vm 0` + fused `v_fma`.
* `roof_sync_split` verifies both continuations with path-sensitive separation (zero false
  positives compared to unsplit CFG joins).
* `functional_contract` proves exact `GRefinesMath` functional output equality alongside the
  worst-case `HardwareCost` upper bound.
-/

@[expose] public section

namespace RoofLean.Examples

open RoofLean
open RoofLean.AMDGPU
open RoofLean.Lang

roof_kernel AllReduceKernel (N) where
  lds := 4096
  vgpr := 24
  agpr := 0
  sgpr := 24
  body {
    cta_grid "allreduce_grid" ctas (N / 256) waves 4 {
      note "split_peer_buffer_paths"
      pred_split "peer_buffer_mode" s[2]
        then {
          hbm_load v[4:7], addr v[0], rsrc s[4], soff s[12] width b128 tx 16 elems 256
          hbm_load v[8:11], addr v[1], rsrc s[4], soff s[12] width b128 tx 16 elems 256
          wait_vm 1
          v_add v[16], v[16], v[4]
          wait_vm 0
          v_add v[16], v[16], v[8]
        }
        else {
          hbm_load v[12:15], addr v[2], rsrc s[4], soff s[12] width b128 tx 16 elems 256
          wait_vm 0
          v_fma v[16], v[16], v[12], v[13] lane_flops 2
        }
      hbm_store v[16:19], addr v[3], rsrc s[8], soff s[13] width b128 tx 16 elems 256
      wait_vm 0
    }
  }

namespace AllReduceKernel

/-- Path-sensitive scoreboard safety proof across asymmetric branches (`roof_sync` + `roof_sync_split`). -/
theorem sync_safe :
    GSyncTriple emptyAbs AllReduceKernel.body emptyAbs := by
  roof_sync
  · roof_sync_split (post := emptyAbs)
  · roof_sync

theorem layout_safe :
    GLayoutSafe AllReduceKernel.body := by
  roof_layout using [AllReduceKernel.kernel, AllReduceKernel.body]

theorem realizable_8waves :
    GRealizable AllReduceKernel.kernel 8 := by
  roof_layout using [AllReduceKernel.kernel, AllReduceKernel.body]

def costModel (env : String → ℕ) : HardwareCost :=
  let ctas4 := (env "N" / 256) * 4
  { hbmReadElems := 512 * ctas4
    hbmWriteElems := 256 * ctas4
    hbmTransactions := 48 * ctas4
    smemExtraReplays := 0
    flops := 128 * ctas4
    syncBarriers := 0
    span := 5 }

theorem cost_bound (env : String → ℕ) :
    GCostBound env AllReduceKernel.body (costModel env) := by
  unfold costModel
  roof_cost using [AllReduceKernel.body]
  all_goals norm_num
  all_goals exact le_of_eq (by ring)

/-- Concrete reduction machine semantics used for functional refinement proof (`GRefinesMath`). -/
def allReduceSem (peerA peerB peerC scale bias : ℕ) : GSemantics ℕ where
  stepAtomic s st st' :=
    match s with
    | .hbmLoad dst .. =>
        st' =
          if dst.base == 4 then { st with regs := Function.update st.regs 4 peerA }
          else if dst.base == 8 then { st with regs := Function.update st.regs 8 peerB }
          else { st with regs := Function.update st.regs 12 peerC }
    | .valu dst .add srcs _ =>
        let rhs := match srcs[1]? with | some r => st.regs r.base | none => 0
        st' = { st with regs := Function.update st.regs dst.base (st.regs dst.base + rhs) }
    | .valu dst .fma _ _ =>
        st' = { st with regs := Function.update st.regs dst.base (st.regs dst.base * scale + bias) }
    | .hbmStore src .. =>
        st' = { st with hbm := Function.update st.hbm 0 (st.regs src.base) }
    | .waitVm _ | .waitLgkm _ | .waitBoth .. | .barrier | .letScalar .. => st' = st
    | _ => False
  evalCond c st := decide (st.scalars c ≠ 0)

theorem functional_contract (env : String → ℕ) (peerA peerB peerC scale bias : ℕ) :
    (stmtCost (AllReduceKernel.env (env "N")) AllReduceKernel.body).hbmTotalElems ≤
      3072 * (env "N" / 256) ∧
    GRefinesMath (allReduceSem peerA peerB peerC scale bias) env
      (fun st => (st.scalars 2, st.regs 16))
      (fun _ => True)
      (fun p => if p.1 ≠ 0 then p.2 + peerA + peerB else p.2 * scale + bias)
      (fun st' => st'.hbm 0)
      AllReduceKernel.body := by
  constructor
  · have hN : AllReduceKernel.env (env "N") "N" = env "N" := rfl
    simp only [HardwareCost.hbmTotalElems, stmtCost, GDimExpr.eval, AllReduceKernel.body,
               HardwareCost.parN, HardwareCost.seq, HardwareCost.zero, HardwareCost.maxCost, hN]
    norm_num
    omega
  · intro st _
    by_cases hc : st.scalars 2 ≠ 0
    · refine ⟨_, GExec.ctaGrid (GExec.seq (GExec.comment _ st) (GExec.seq
        (GExec.predSplit_true (by simp [allReduceSem, hc])
          (GExec.seq (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl))
          (GExec.seq (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl))
          (GExec.seq (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl))
          (GExec.seq (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl))
          (GExec.seq (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl))
                     (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl))))))))
        (GExec.seq (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl))
                   (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl))))), ?_⟩
      simp [hc, Function.update, GRegSpan.v, Nat.add_assoc]
    · have hc0 : st.scalars 2 = 0 := not_not.mp hc
      refine ⟨_, GExec.ctaGrid (GExec.seq (GExec.comment _ st) (GExec.seq
        (GExec.predSplit_false (by simp [allReduceSem, hc0])
          (GExec.seq (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl))
          (GExec.seq (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl))
                     (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl)))))
        (GExec.seq (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl))
                   (GExec.atomic (by rfl) (by simp [allReduceSem]; rfl))))), ?_⟩
      simp [hc, Function.update, GRegSpan.v]

def verified : VerifiedKernel where
  kernel := AllReduceKernel.kernel
  postSync := emptyAbs
  syncProof := sync_safe
  layoutProof := layout_safe
  minWaves := 8
  realizeProof := realizable_8waves
  costSpec := costModel
  costProof := cost_bound
  SpecProp := ∀ (env : String → ℕ) (peerA peerB peerC scale bias : ℕ),
    (stmtCost (AllReduceKernel.env (env "N")) AllReduceKernel.body).hbmTotalElems ≤
      3072 * (env "N" / 256) ∧
    GRefinesMath (allReduceSem peerA peerB peerC scale bias) env
      (fun st => (st.scalars 2, st.regs 16))
      (fun _ => True)
      (fun p => if p.1 ≠ 0 then p.2 + peerA + peerB else p.2 * scale + bias)
      (fun st' => st'.hbm 0)
      AllReduceKernel.body
  specProof := functional_contract

theorem compiled_cfgSafe : CfgSafe verified.compiled.toSbCfg :=
  verified.compiled_cfgSafe

end AllReduceKernel

end RoofLean.Examples
