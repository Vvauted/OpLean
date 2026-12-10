/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.BitVecMachineSem
public import OpLean.Lang.SymbolicExec.BitVec

/-!
# Multi-Wave Workgroup Operational Semantics & Barrier-Epoch Confluence (`WorkgroupSem`)

Zero-Mathlib workgroup machine semantics `BvWorkgroupState NW W` (`NW` wavefronts × `W` lanes,
sharing `hbm`, `lds`, and `kernarg`) on top of `BitVecMachineSem.BvWaveState W`.

Key capabilities:
* `abiInitBvWorkgroupState`: AMDHSA hardware launch state where wave `w`, lane `l` receives flat
  workitem ID `v[0] = w * W + l` (`block_dim := (NW * W, 1, 1)`).
* Barrier-epoch permutation confluence (`wgEpoch_readOnly_confluent`, `wgEpoch_ldsWrite_confluent`,
  `wgEpoch_hbmWrite_confluent`) across every `ValidWaveSchedule NW sched` (all `NW!` permutations).
* Schedule-universal multi-wave operational semantics (`BvWgEpochStep`, `BvWgSteps`, `BvWgExec`,
  `RoofWgWP`) and compositional lifting lemmas (`roofWgWP_of_readOnly`, `roofWgWP_of_ldsWrite`,
  `roofWgWP_of_hbmWrite`, `compileStmtAux_wg_steps_pingPong`).
* Concrete schedule-parameterized multi-wave simulator `runBvWorkgroupProgram` with soundness
  theorem `runBvWorkgroupProgram_sound`.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU
open OpLean.Lang.SymbolicExec.BitVec

variable [OpLean.Lang.HwFp]

-- ---------------------------------------------------------------------------
-- Multi-Wave Workgroup Machine State & Wave Projection
-- ---------------------------------------------------------------------------

/-- Private architectural register & condition state of a single wavefront (`W` lanes). -/
structure BvWavePriv (W : Nat) where
  sgprs : Nat → BitVec 32
  vgprs : Fin W → Nat → BitVec 32
  agprs : Fin W → Nat → BitVec 32
  scc : Bool

/-- Workgroup-wide bit-exact AMDGPU state (`NW` wavefronts of width `W` sharing `hbm` and `lds`). -/
structure BvWorkgroupState (NW W : Nat) where
  hbm : BitVec 64 → BitVec 32
  lds : Nat → BitVec 32
  kernarg : Nat → BitVec 32
  waves : Fin NW → BvWavePriv W

omit [OpLean.Lang.HwFp] in
theorem BvWavePriv.ext_fields {W : Nat} {a b : BvWavePriv W}
    (hs : a.sgprs = b.sgprs) (hv : a.vgprs = b.vgprs)
    (ha : a.agprs = b.agprs) (hc : a.scc = b.scc) : a = b := by
  cases a; cases b; simp only at hs hv ha hc; subst hs hv ha hc; rfl

omit [OpLean.Lang.HwFp] in
theorem BvWorkgroupState.ext_fields {NW W : Nat} {a b : BvWorkgroupState NW W}
    (hh : a.hbm = b.hbm) (hl : a.lds = b.lds)
    (hk : a.kernarg = b.kernarg) (hw : a.waves = b.waves) : a = b := by
  cases a; cases b; simp only at hh hl hk hw; subst hh hl hk hw; rfl

/-- Project the single-wave hardware view visible to wave `w : Fin NW`. -/
@[inline] def waveView {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) : BvWaveState W where
  hbm := st.hbm
  lds := st.lds
  kernarg := st.kernarg
  sgprs := (st.waves w).sgprs
  vgprs := (st.waves w).vgprs
  agprs := (st.waves w).agprs
  scc := (st.waves w).scc

/-- Extract private registers & condition flag from a `BvWaveState W`. -/
@[inline] def privOfWaveState {W : Nat} (ws : BvWaveState W) : BvWavePriv W where
  sgprs := ws.sgprs
  vgprs := ws.vgprs
  agprs := ws.agprs
  scc := ws.scc

/-- Commit wave `w`'s post-epoch state (`hbm`, `lds`, and wave `w`'s private registers) back
into the shared workgroup state, leaving all other waves' private registers untouched. -/
@[inline] def applyWaveResult {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW)
    (ws : BvWaveState W) : BvWorkgroupState NW W where
  hbm := ws.hbm
  lds := ws.lds
  kernarg := st.kernarg
  waves := fun w' => if w' = w then privOfWaveState ws else st.waves w'

omit [OpLean.Lang.HwFp] in
@[simp] theorem waveView_hbm {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) :
    (waveView st w).hbm = st.hbm := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem waveView_lds {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) :
    (waveView st w).lds = st.lds := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem waveView_kernarg {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) :
    (waveView st w).kernarg = st.kernarg := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem waveView_sgprs {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) :
    (waveView st w).sgprs = (st.waves w).sgprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem waveView_vgprs {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) :
    (waveView st w).vgprs = (st.waves w).vgprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem waveView_agprs {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) :
    (waveView st w).agprs = (st.waves w).agprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem waveView_scc {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) :
    (waveView st w).scc = (st.waves w).scc := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem applyWaveResult_hbm {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW)
    (ws : BvWaveState W) : (applyWaveResult st w ws).hbm = ws.hbm := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem applyWaveResult_lds {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW)
    (ws : BvWaveState W) : (applyWaveResult st w ws).lds = ws.lds := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem applyWaveResult_kernarg {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW)
    (ws : BvWaveState W) : (applyWaveResult st w ws).kernarg = st.kernarg := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem applyWaveResult_waves_same {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW)
    (ws : BvWaveState W) : (applyWaveResult st w ws).waves w = privOfWaveState ws := by
  simp [applyWaveResult]

omit [OpLean.Lang.HwFp] in
theorem applyWaveResult_waves_ne {NW W : Nat} (st : BvWorkgroupState NW W) {w w' : Fin NW}
    (ws : BvWaveState W) (hne : w' ≠ w) :
    (applyWaveResult st w ws).waves w' = st.waves w' := by
  simp [applyWaveResult, hne]

omit [OpLean.Lang.HwFp] in
@[simp] theorem privOfWaveState_sgprs {W : Nat} (ws : BvWaveState W) :
    (privOfWaveState ws).sgprs = ws.sgprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem privOfWaveState_vgprs {W : Nat} (ws : BvWaveState W) :
    (privOfWaveState ws).vgprs = ws.vgprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem privOfWaveState_agprs {W : Nat} (ws : BvWaveState W) :
    (privOfWaveState ws).agprs = ws.agprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem privOfWaveState_scc {W : Nat} (ws : BvWaveState W) :
    (privOfWaveState ws).scc = ws.scc := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem privOfWaveState_waveView {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) :
    privOfWaveState (waveView st w) = st.waves w := rfl

/-- Initial hardware workgroup state configured by AMDHSA CP microcode for `NW` waves of width `W`:
all waves share `hbm`, zeroed `lds`, `kernarg`, and initial scalar WG IDs; wave `w`, lane `l`
receives flat local workitem ID `v[0] = BitVec.ofNat 32 (w.val * W + l.val)`. -/
def abiInitBvWorkgroupState (NW W : Nat) (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) : BvWorkgroupState NW W where
  hbm := hbm
  lds := fun _ => 0#32
  kernarg := kernarg
  waves := fun w =>
    let baseSt := abiInitBvWaveState W abi hbm kernarg wgX wgY wgZ
    { sgprs := baseSt.sgprs
      vgprs := fun l r => if r == 0 then BitVec.ofNat 32 (w.val * W + l.val) else 0#32
      agprs := fun _ _ => 0#32
      scc := false }

omit [OpLean.Lang.HwFp] in
@[simp] theorem abiInitBvWorkgroupState_hbm {NW W : Nat} (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    (abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ).hbm = hbm := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem abiInitBvWorkgroupState_lds {NW W : Nat} (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    (abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ).lds = fun _ => 0#32 := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem abiInitBvWorkgroupState_kernarg {NW W : Nat} (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    (abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ).kernarg = kernarg := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem abiInitBvWorkgroupState_waves_sgprs {NW W : Nat} (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (w : Fin NW) :
    ((abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ).waves w).sgprs =
      (abiInitBvWaveState W abi hbm kernarg wgX wgY wgZ).sgprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem abiInitBvWorkgroupState_waves_vgprs {NW W : Nat} (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (w : Fin NW) (l : Fin W) (r : Nat) :
    ((abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ).waves w).vgprs l r =
      if r == 0 then BitVec.ofNat 32 (w.val * W + l.val) else 0#32 := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem abiInitBvWorkgroupState_waves_agprs {NW W : Nat} (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (w : Fin NW) (l : Fin W) (r : Nat) :
    ((abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ).waves w).agprs l r = 0#32 := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem abiInitBvWorkgroupState_waves_scc {NW W : Nat} (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (w : Fin NW) :
    ((abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ).waves w).scc = false := rfl

omit [OpLean.Lang.HwFp] in
theorem waveView_abiInit {NW W : Nat} (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) (w : Fin NW) :
    waveView (abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ) w =
      { abiInitBvWaveState W abi hbm kernarg wgX wgY wgZ with
        vgprs := fun l r => if r == 0 then BitVec.ofNat 32 (w.val * W + l.val) else 0#32 } := rfl

-- ---------------------------------------------------------------------------
-- Zero-Mathlib `Nodup` List Permutation & Commuting `foldl` Theory
-- ---------------------------------------------------------------------------

/-- A valid wave execution schedule covering every wave `w : Fin NW` exactly once. -/
def ValidWaveSchedule (NW : Nat) (sched : List (Fin NW)) : Prop :=
  sched.Nodup ∧ ∀ w : Fin NW, w ∈ sched

/-- Execute all waves along `sched` across one barrier epoch using per-wave transition `stepWave`. -/
def execWgEpoch {NW W : Nat} (stepWave : Fin NW → BvWaveState W → BvWaveState W)
    (sched : List (Fin NW)) (st : BvWorkgroupState NW W) : BvWorkgroupState NW W :=
  sched.foldl (fun cur w => applyWaveResult cur w (stepWave w (waveView cur w))) st

/-- Remove the first occurrence of `x` from a decidable-equality list. -/
def listRemoveFirst {α : Type} [DecidableEq α] (x : α) : List α → List α
  | [] => []
  | y :: ys => if y = x then ys else y :: listRemoveFirst x ys

omit [OpLean.Lang.HwFp] in
theorem mem_listRemoveFirst_iff {α : Type} [DecidableEq α] {x y : α} {l : List α}
    (hnd : l.Nodup) :
    y ∈ listRemoveFirst x l ↔ y ≠ x ∧ y ∈ l := by
  induction l with
  | nil => simp [listRemoveFirst]
  | cons z zs ih =>
      have ⟨hz, hzs⟩ := List.nodup_cons.mp hnd
      by_cases hzx : z = x
      · subst hzx
        simp only [listRemoveFirst, ↓reduceIte, List.mem_cons]
        constructor
        · intro hy
          refine ⟨?_, Or.inr hy⟩
          rintro rfl
          exact hz hy
        · rintro ⟨hyne, rfl | hy⟩
          · exact False.elim (hyne rfl)
          · exact hy
      · simp only [listRemoveFirst, hzx, ↓reduceIte, List.mem_cons, ih hzs]
        constructor
        · rintro (rfl | ⟨hne, hy⟩)
          · exact ⟨hzx, Or.inl rfl⟩
          · exact ⟨hne, Or.inr hy⟩
        · rintro ⟨hne, rfl | hy⟩
          · exact Or.inl rfl
          · exact Or.inr ⟨hne, hy⟩

omit [OpLean.Lang.HwFp] in
theorem listRemoveFirst_nodup {α : Type} [DecidableEq α] (x : α) {l : List α}
    (hnd : l.Nodup) : (listRemoveFirst x l).Nodup := by
  induction l with
  | nil => simp [listRemoveFirst]
  | cons z zs ih =>
      have ⟨hz, hzs⟩ := List.nodup_cons.mp hnd
      by_cases hzx : z = x
      · simp [listRemoveFirst, hzx, hzs]
      · simp only [listRemoveFirst, hzx, ↓reduceIte]
        rw [List.nodup_cons]
        refine ⟨?_, ih hzs⟩
        intro hmem
        exact hz ((mem_listRemoveFirst_iff hzs).mp hmem).2

omit [OpLean.Lang.HwFp] in
theorem listRemoveFirst_length {α : Type} [DecidableEq α] {x : α} {l : List α}
    (hx : x ∈ l) : (listRemoveFirst x l).length + 1 = l.length := by
  induction l with
  | nil => simp at hx
  | cons z zs ih =>
      by_cases hzx : z = x
      · simp [listRemoveFirst, hzx]
      · simp only [List.mem_cons] at hx
        rcases hx with rfl | hmem
        · exact False.elim (hzx rfl)
        · simp only [listRemoveFirst, hzx, ↓reduceIte, List.length_cons]
          have := ih hmem
          omega

omit [OpLean.Lang.HwFp] in
/-- Pulling a unique element `x ∈ l` to the front of a `foldl` when updates commute on distinct items. -/
theorem foldl_removeFirst_eq {α σ : Type} [DecidableEq α]
    (f : σ → α → σ)
    (hcomm : ∀ a b s, a ≠ b → f (f s a) b = f (f s b) a)
    {x : α} {l : List α} (hx : x ∈ l) (hnd : l.Nodup) (s : σ) :
    l.foldl f s = (listRemoveFirst x l).foldl f (f s x) := by
  induction l generalizing s with
  | nil => simp at hx
  | cons y ys ih =>
      have ⟨hy, hys⟩ := List.nodup_cons.mp hnd
      by_cases hyx : y = x
      · subst hyx
        simp [listRemoveFirst]
      · simp only [List.mem_cons] at hx
        rcases hx with rfl | hmem
        · exact False.elim (hyx rfl)
        · simp only [listRemoveFirst, hyx, ↓reduceIte, List.foldl_cons]
          rw [ih hmem hys (f s y), hcomm y x s hyx]

omit [OpLean.Lang.HwFp] in
private theorem foldl_perm_eq_aux {α σ : Type} [DecidableEq α]
    (f : σ → α → σ)
    (hcomm : ∀ a b s, a ≠ b → f (f s a) b = f (f s b) a) :
    ∀ n (l₁ l₂ : List α),
      l₁.length = n → l₁.Nodup → l₂.Nodup → (∀ a, a ∈ l₁ ↔ a ∈ l₂) →
      ∀ s : σ, l₁.foldl f s = l₂.foldl f s := by
  intro n
  induction n with
  | zero =>
      intro l₁ l₂ hlen _ _ hmem s
      cases l₁ with
      | nil =>
          cases l₂ with
          | nil => rfl
          | cons b _ =>
              have hb : b ∈ ([] : List α) := (hmem b).mpr (by simp)
              simp at hb
      | cons _ _ => simp at hlen
  | succ k ih =>
      intro l₁ l₂ hlen hnd₁ hnd₂ hmem s
      cases l₁ with
      | nil => simp at hlen
      | cons x xs =>
          simp only [List.length_cons] at hlen
          have hkx : xs.length = k := by omega
          have ⟨hx_not_xs, hnd_xs⟩ := List.nodup_cons.mp hnd₁
          have hx_l₂ : x ∈ l₂ := (hmem x).mp (by simp)
          rw [foldl_removeFirst_eq f hcomm hx_l₂ hnd₂ s]
          simp only [List.foldl_cons]
          refine ih xs (listRemoveFirst x l₂) hkx hnd_xs (listRemoveFirst_nodup x hnd₂) ?_ (f s x)
          intro a
          rw [mem_listRemoveFirst_iff hnd₂]
          constructor
          · intro ha
            have hne : a ≠ x := fun heq => hx_not_xs (heq ▸ ha)
            exact ⟨hne, (hmem a).mp (by simp [ha])⟩
          · rintro ⟨hne, hal₂⟩
            have hal₁ := (hmem a).mpr hal₂
            simp only [List.mem_cons] at hal₁
            rcases hal₁ with rfl | hax
            · exact False.elim (hne rfl)
            · exact hax

omit [OpLean.Lang.HwFp] in
/-- Any two `Nodup` lists with identical membership produce the exact same `foldl` result under a
pairwise-commuting update function. -/
theorem foldl_perm_eq {α σ : Type} [DecidableEq α]
    (f : σ → α → σ)
    (hcomm : ∀ a b s, a ≠ b → f (f s a) b = f (f s b) a)
    {l₁ l₂ : List α} (hnd₁ : l₁.Nodup) (hnd₂ : l₂.Nodup) (hmem : ∀ a, a ∈ l₁ ↔ a ∈ l₂)
    (s : σ) :
    l₁.foldl f s = l₂.foldl f s :=
  foldl_perm_eq_aux f hcomm l₁.length l₁ l₂ rfl hnd₁ hnd₂ hmem s

omit [OpLean.Lang.HwFp] in
/-- Any two valid wave schedules yield identical workgroup states once the per-wave epoch transition
commutes on distinct wavefronts. -/
theorem execWgEpoch_perm_eq {NW W : Nat}
    (stepWave : Fin NW → BvWaveState W → BvWaveState W)
    (hcomm : ∀ (a b : Fin NW) (cur : BvWorkgroupState NW W), a ≠ b →
      applyWaveResult (applyWaveResult cur a (stepWave a (waveView cur a))) b
        (stepWave b (waveView (applyWaveResult cur a (stepWave a (waveView cur a))) b)) =
      applyWaveResult (applyWaveResult cur b (stepWave b (waveView cur b))) a
        (stepWave a (waveView (applyWaveResult cur b (stepWave b (waveView cur b))) a)))
    {s₁ s₂ : List (Fin NW)} (hs₁ : ValidWaveSchedule NW s₁) (hs₂ : ValidWaveSchedule NW s₂)
    (st : BvWorkgroupState NW W) :
    execWgEpoch stepWave s₁ st = execWgEpoch stepWave s₂ st :=
  foldl_perm_eq (fun cur w => applyWaveResult cur w (stepWave w (waveView cur w)))
    hcomm hs₁.1 hs₂.1 (fun w => ⟨fun _ => hs₂.2 w, fun _ => hs₁.2 w⟩) st

-- ---------------------------------------------------------------------------
-- Three Barrier-Epoch Confluence + Closed-Form Theorems
-- ---------------------------------------------------------------------------

omit [OpLean.Lang.HwFp] in
private theorem wgEpoch_readOnly_prefix {NW W : Nat}
    (stepWave : Fin NW → BvWaveState W → BvWaveState W)
    (hHbm : ∀ w ws, (stepWave w ws).hbm = ws.hbm)
    (hLds : ∀ w ws, (stepWave w ws).lds = ws.lds)
    (st : BvWorkgroupState NW W) :
    ∀ (rem : List (Fin NW)) (cur : BvWorkgroupState NW W),
      rem.Nodup →
      cur.hbm = st.hbm → cur.lds = st.lds → cur.kernarg = st.kernarg →
      (∀ w, w ∈ rem → cur.waves w = st.waves w) →
      (∀ w, w ∈ rem ∨ cur.waves w = privOfWaveState (stepWave w (waveView st w))) →
      rem.foldl (fun c w => applyWaveResult c w (stepWave w (waveView c w))) cur =
        { st with waves := fun w => privOfWaveState (stepWave w (waveView st w)) } := by
  intro rem
  induction rem with
  | nil =>
      intro cur _ hh hl hk _ hcov
      refine BvWorkgroupState.ext_fields hh hl hk ?_
      funext w
      rcases hcov w with hmem | heq
      · simp at hmem
      · exact heq
  | cons w rest ih =>
      intro cur hnd hh hl hk hrem hcov
      have ⟨hw_not_rest, hnd_rest⟩ := List.nodup_cons.mp hnd
      have hw_cur : cur.waves w = st.waves w := hrem w (by simp)
      have hvw : waveView cur w = waveView st w := by
        simp [waveView, hh, hl, hk, hw_cur]
      simp only [List.foldl_cons, hvw]
      refine ih _ hnd_rest ?_ ?_ ?_ ?_ ?_
      · simp [applyWaveResult, hHbm]
      · simp [applyWaveResult, hLds]
      · simp [applyWaveResult, hk]
      · intro u hu
        have hne : u ≠ w := fun heq => hw_not_rest (heq ▸ hu)
        rw [applyWaveResult_waves_ne _ _ hne]
        exact hrem u (by simp [hu])
      · intro u
        by_cases huw : u = w
        · subst huw
          exact Or.inr (applyWaveResult_waves_same cur u _)
        · rw [applyWaveResult_waves_ne _ _ huw]
          rcases hcov u with hmem | heq
          · simp only [List.mem_cons] at hmem
            rcases hmem with rfl | hru
            · exact False.elim (huw rfl)
            · exact Or.inl hru
          · exact Or.inr heq

omit [OpLean.Lang.HwFp] in
/-- **Read-only / Register-only / HBM+LDS-preserving epoch confluence**:
If every wave preserves `hbm` and `lds`, any valid wave schedule computes the exact same final
workgroup state. -/
theorem wgEpoch_readOnly_confluent {NW W : Nat}
    (stepWave : Fin NW → BvWaveState W → BvWaveState W)
    (hHbm : ∀ w ws, (stepWave w ws).hbm = ws.hbm)
    (hLds : ∀ w ws, (stepWave w ws).lds = ws.lds)
    {sched : List (Fin NW)} (hsched : ValidWaveSchedule NW sched)
    (st : BvWorkgroupState NW W) :
    execWgEpoch stepWave sched st =
      { st with waves := fun w => privOfWaveState (stepWave w (waveView st w)) } :=
  wgEpoch_readOnly_prefix stepWave hHbm hLds st sched st hsched.1 rfl rfl rfl
    (fun _ _ => rfl) (fun w => Or.inl (hsched.2 w))

private noncomputable def mergeOwnedNat {α β γ : Type} (dom : α → γ → Prop) (f : α → γ → β)
    (fallback : γ → β) (xs : List α) (a : γ) : β :=
  match xs with
  | [] => fallback a
  | x :: rest =>
      let _ := Classical.propDecidable (dom x a)
      if dom x a then f x a else mergeOwnedNat dom f fallback rest a

omit [OpLean.Lang.HwFp] in
private theorem wgEpoch_ldsWrite_prefix {NW W : Nat}
    (stepWave : Fin NW → BvWaveState W → BvWaveState W)
    (OwnedLds : Fin NW → Nat → Prop)
    (hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedLds w₁ a → ¬ OwnedLds w₂ a)
    (hHbm : ∀ w ws, (stepWave w ws).hbm = ws.hbm)
    (hLdsFrame : ∀ w ws a, ¬ OwnedLds w a → (stepWave w ws).lds a = ws.lds a)
    (hIndep : ∀ w ws₁ ws₂,
      ws₁.hbm = ws₂.hbm → ws₁.kernarg = ws₂.kernarg →
      ws₁.sgprs = ws₂.sgprs → ws₁.vgprs = ws₂.vgprs →
      ws₁.agprs = ws₂.agprs → ws₁.scc = ws₂.scc →
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedLds w' a) → ws₁.lds a = ws₂.lds a) →
      privOfWaveState (stepWave w ws₁) = privOfWaveState (stepWave w ws₂) ∧
      ∀ a, OwnedLds w a → (stepWave w ws₁).lds a = (stepWave w ws₂).lds a)
    (st : BvWorkgroupState NW W) :
    ∀ (seen rem : List (Fin NW)) (cur : BvWorkgroupState NW W),
      seen.Nodup → rem.Nodup → (∀ u, u ∈ seen → u ∉ rem) →
      (∀ w : Fin NW, w ∈ seen ∨ w ∈ rem) →
      cur.hbm = st.hbm → cur.kernarg = st.kernarg →
      (∀ w, w ∈ rem → cur.waves w = st.waves w) →
      (∀ w, w ∈ seen → cur.waves w = privOfWaveState (stepWave w (waveView st w))) →
      (∀ w a, w ∈ seen → OwnedLds w a → cur.lds a = (stepWave w (waveView st w)).lds a) →
      (∀ a, (∀ w, w ∈ seen → ¬ OwnedLds w a) → cur.lds a = st.lds a) →
      ∃ outLds : Nat → BitVec 32,
        rem.foldl (fun c w => applyWaveResult c w (stepWave w (waveView c w))) cur =
          { hbm := st.hbm
            lds := outLds
            kernarg := st.kernarg
            waves := fun w => privOfWaveState (stepWave w (waveView st w)) } ∧
        (∀ w a, OwnedLds w a → outLds a = (stepWave w (waveView st w)).lds a) ∧
        (∀ a, (∀ w : Fin NW, ¬ OwnedLds w a) → outLds a = st.lds a) := by
  intro seen rem
  induction rem generalizing seen with
  | nil =>
      intro cur _ _ _ hcov hh hk _ hSeenW hSeenL hUnowned
      refine ⟨cur.lds, BvWorkgroupState.ext_fields hh rfl hk ?_, ?_, ?_⟩
      · funext w
        rcases hcov w with hws | hwr
        · exact hSeenW w hws
        · simp at hwr
      · intro w a ha
        rcases hcov w with hws | hwr
        · exact hSeenL w a hws ha
        · simp at hwr
      · intro a ha
        exact hUnowned a (fun w _ => ha w)
  | cons w rest ih =>
      intro cur hndS hndR hdisjSR hcov hh hk hRemW hSeenW hSeenL hUnowned
      have ⟨hw_not_rest, hnd_rest⟩ := List.nodup_cons.mp hndR
      have hw_not_seen : w ∉ seen := fun hws => hdisjSR w hws (by simp)
      have hw_cur : cur.waves w = st.waves w := hRemW w (by simp)
      have ⟨hPrivEq, hLdsEq⟩ := hIndep w (waveView cur w) (waveView st w)
        hh hk (congrArg BvWavePriv.sgprs hw_cur) (congrArg BvWavePriv.vgprs hw_cur)
        (congrArg BvWavePriv.agprs hw_cur) (congrArg BvWavePriv.scc hw_cur)
        (fun a hNotOther => by
          apply hUnowned a
          intro u hus hOwnU
          have hne : u ≠ w := fun heq => hw_not_seen (heq ▸ hus)
          exact hNotOther u hne hOwnU)
      let cur' := applyWaveResult cur w (stepWave w (waveView cur w))
      have hSeen'ND : (w :: seen).Nodup := (List.nodup_cons.mpr ⟨hw_not_seen, hndS⟩)
      have hDisj' : ∀ u, u ∈ w :: seen → u ∉ rest := by
        intro u hu hur
        simp only [List.mem_cons] at hu
        rcases hu with rfl | hus
        · exact hw_not_rest hur
        · exact hdisjSR u hus (by simp [hur])
      have hCov' : ∀ u : Fin NW, u ∈ w :: seen ∨ u ∈ rest := by
        intro u
        rcases hcov u with hus | hur
        · exact Or.inl (by simp [hus])
        · simp only [List.mem_cons] at hur
          rcases hur with rfl | hurest
          · exact Or.inl (by simp)
          · exact Or.inr hurest
      have hh' : cur'.hbm = st.hbm := by
        simp [cur', applyWaveResult, hHbm, hh]
      have hk' : cur'.kernarg = st.kernarg := by
        simp [cur', applyWaveResult, hk]
      have hRemW' : ∀ u, u ∈ rest → cur'.waves u = st.waves u := by
        intro u hur
        have hne : u ≠ w := fun heq => hw_not_rest (heq ▸ hur)
        simp only [cur']
        rw [applyWaveResult_waves_ne _ _ hne]
        exact hRemW u (by simp [hur])
      have hSeenW' : ∀ u, u ∈ w :: seen → cur'.waves u = privOfWaveState (stepWave u (waveView st u)) := by
        intro u hu
        simp only [List.mem_cons] at hu
        rcases hu with rfl | hus
        · simp [cur', hPrivEq]
        · have hne : u ≠ w := fun heq => hw_not_seen (heq ▸ hus)
          simp only [cur']
          rw [applyWaveResult_waves_ne _ _ hne]
          exact hSeenW u hus
      have hSeenL' : ∀ u a, u ∈ w :: seen → OwnedLds u a →
          cur'.lds a = (stepWave u (waveView st u)).lds a := by
        intro u a hu hoa
        simp only [List.mem_cons] at hu
        rcases hu with rfl | hus
        · simp only [cur', applyWaveResult_lds]
          exact hLdsEq a hoa
        · have hne : u ≠ w := fun heq => hw_not_seen (heq ▸ hus)
          have hnotw : ¬ OwnedLds w a := hDisj u w a hne hoa
          simp only [cur', applyWaveResult_lds]
          rw [hLdsFrame w (waveView cur w) a hnotw]
          exact hSeenL u a hus hoa
      have hUnowned' : ∀ a, (∀ u, u ∈ w :: seen → ¬ OwnedLds u a) → cur'.lds a = st.lds a := by
        intro a hna
        have hnotw : ¬ OwnedLds w a := hna w (by simp)
        simp only [cur', applyWaveResult_lds]
        rw [hLdsFrame w (waveView cur w) a hnotw]
        exact hUnowned a (fun u hus => hna u (by simp [hus]))
      exact ih (w :: seen) cur' hSeen'ND hnd_rest hDisj' hCov' hh' hk' hRemW' hSeenW' hSeenL' hUnowned'

omit [OpLean.Lang.HwFp] in
/-- **Disjoint-write LDS epoch confluence + closed form**:
When waves write pairwise-disjoint LDS regions (`OwnedLds`), preserve `hbm`, and do not depend on
other waves' owned LDS locations, every valid schedule produces the exact same final state, updating
each wave's owned LDS slice and preserving all unowned LDS locations. -/
theorem wgEpoch_ldsWrite_confluent {NW W : Nat}
    (stepWave : Fin NW → BvWaveState W → BvWaveState W)
    (OwnedLds : Fin NW → Nat → Prop)
    (hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedLds w₁ a → ¬ OwnedLds w₂ a)
    (hHbm : ∀ w ws, (stepWave w ws).hbm = ws.hbm)
    (hLdsFrame : ∀ w ws a, ¬ OwnedLds w a → (stepWave w ws).lds a = ws.lds a)
    (hIndep : ∀ w ws₁ ws₂,
      ws₁.hbm = ws₂.hbm → ws₁.kernarg = ws₂.kernarg →
      ws₁.sgprs = ws₂.sgprs → ws₁.vgprs = ws₂.vgprs →
      ws₁.agprs = ws₂.agprs → ws₁.scc = ws₂.scc →
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedLds w' a) → ws₁.lds a = ws₂.lds a) →
      privOfWaveState (stepWave w ws₁) = privOfWaveState (stepWave w ws₂) ∧
      ∀ a, OwnedLds w a → (stepWave w ws₁).lds a = (stepWave w ws₂).lds a)
    {sched : List (Fin NW)} (hsched : ValidWaveSchedule NW sched)
    (st : BvWorkgroupState NW W) :
    ∃ outLds : Nat → BitVec 32,
      execWgEpoch stepWave sched st =
        { hbm := st.hbm
          lds := outLds
          kernarg := st.kernarg
          waves := fun w => privOfWaveState (stepWave w (waveView st w)) } ∧
      (∀ w a, OwnedLds w a → outLds a = (stepWave w (waveView st w)).lds a) ∧
      (∀ a, (∀ w : Fin NW, ¬ OwnedLds w a) → outLds a = st.lds a) :=
  wgEpoch_ldsWrite_prefix stepWave OwnedLds hDisj hHbm hLdsFrame hIndep st
    [] sched st List.nodup_nil hsched.1 (fun _ h => by simp at h) (fun w => Or.inr (hsched.2 w))
    rfl rfl (fun _ _ => rfl) (fun _ h => by simp at h) (fun _ _ h => by simp at h)
    (fun _ _ => rfl)

omit [OpLean.Lang.HwFp] in
private theorem wgEpoch_hbmWrite_prefix {NW W : Nat}
    (stepWave : Fin NW → BvWaveState W → BvWaveState W)
    (OwnedHbm : Fin NW → BitVec 64 → Prop)
    (hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedHbm w₁ a → ¬ OwnedHbm w₂ a)
    (hLds : ∀ w ws, (stepWave w ws).lds = ws.lds)
    (hHbmFrame : ∀ w ws a, ¬ OwnedHbm w a → (stepWave w ws).hbm a = ws.hbm a)
    (hIndep : ∀ w ws₁ ws₂,
      ws₁.lds = ws₂.lds → ws₁.kernarg = ws₂.kernarg →
      ws₁.sgprs = ws₂.sgprs → ws₁.vgprs = ws₂.vgprs →
      ws₁.agprs = ws₂.agprs → ws₁.scc = ws₂.scc →
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedHbm w' a) → ws₁.hbm a = ws₂.hbm a) →
      privOfWaveState (stepWave w ws₁) = privOfWaveState (stepWave w ws₂) ∧
      ∀ a, OwnedHbm w a → (stepWave w ws₁).hbm a = (stepWave w ws₂).hbm a)
    (st : BvWorkgroupState NW W) :
    ∀ (seen rem : List (Fin NW)) (cur : BvWorkgroupState NW W),
      seen.Nodup → rem.Nodup → (∀ u, u ∈ seen → u ∉ rem) →
      (∀ w : Fin NW, w ∈ seen ∨ w ∈ rem) →
      cur.lds = st.lds → cur.kernarg = st.kernarg →
      (∀ w, w ∈ rem → cur.waves w = st.waves w) →
      (∀ w, w ∈ seen → cur.waves w = privOfWaveState (stepWave w (waveView st w))) →
      (∀ w a, w ∈ seen → OwnedHbm w a → cur.hbm a = (stepWave w (waveView st w)).hbm a) →
      (∀ a, (∀ w, w ∈ seen → ¬ OwnedHbm w a) → cur.hbm a = st.hbm a) →
      ∃ outHbm : BitVec 64 → BitVec 32,
        rem.foldl (fun c w => applyWaveResult c w (stepWave w (waveView c w))) cur =
          { hbm := outHbm
            lds := st.lds
            kernarg := st.kernarg
            waves := fun w => privOfWaveState (stepWave w (waveView st w)) } ∧
        (∀ w a, OwnedHbm w a → outHbm a = (stepWave w (waveView st w)).hbm a) ∧
        (∀ a, (∀ w : Fin NW, ¬ OwnedHbm w a) → outHbm a = st.hbm a) := by
  intro seen rem
  induction rem generalizing seen with
  | nil =>
      intro cur _ _ _ hcov hl hk _ hSeenW hSeenH hUnowned
      refine ⟨cur.hbm, BvWorkgroupState.ext_fields rfl hl hk ?_, ?_, ?_⟩
      · funext w
        rcases hcov w with hws | hwr
        · exact hSeenW w hws
        · simp at hwr
      · intro w a ha
        rcases hcov w with hws | hwr
        · exact hSeenH w a hws ha
        · simp at hwr
      · intro a ha
        exact hUnowned a (fun w _ => ha w)
  | cons w rest ih =>
      intro cur hndS hndR hdisjSR hcov hl hk hRemW hSeenW hSeenH hUnowned
      have ⟨hw_not_rest, hnd_rest⟩ := List.nodup_cons.mp hndR
      have hw_not_seen : w ∉ seen := fun hws => hdisjSR w hws (by simp)
      have hw_cur : cur.waves w = st.waves w := hRemW w (by simp)
      have ⟨hPrivEq, hHbmEq⟩ := hIndep w (waveView cur w) (waveView st w)
        hl hk (congrArg BvWavePriv.sgprs hw_cur) (congrArg BvWavePriv.vgprs hw_cur)
        (congrArg BvWavePriv.agprs hw_cur) (congrArg BvWavePriv.scc hw_cur)
        (fun a hNotOther => by
          apply hUnowned a
          intro u hus hOwnU
          have hne : u ≠ w := fun heq => hw_not_seen (heq ▸ hus)
          exact hNotOther u hne hOwnU)
      let cur' := applyWaveResult cur w (stepWave w (waveView cur w))
      have hSeen'ND : (w :: seen).Nodup := (List.nodup_cons.mpr ⟨hw_not_seen, hndS⟩)
      have hDisj' : ∀ u, u ∈ w :: seen → u ∉ rest := by
        intro u hu hur
        simp only [List.mem_cons] at hu
        rcases hu with rfl | hus
        · exact hw_not_rest hur
        · exact hdisjSR u hus (by simp [hur])
      have hCov' : ∀ u : Fin NW, u ∈ w :: seen ∨ u ∈ rest := by
        intro u
        rcases hcov u with hus | hur
        · exact Or.inl (by simp [hus])
        · simp only [List.mem_cons] at hur
          rcases hur with rfl | hurest
          · exact Or.inl (by simp)
          · exact Or.inr hurest
      have hl' : cur'.lds = st.lds := by
        simp [cur', applyWaveResult, hLds, hl]
      have hk' : cur'.kernarg = st.kernarg := by
        simp [cur', applyWaveResult, hk]
      have hRemW' : ∀ u, u ∈ rest → cur'.waves u = st.waves u := by
        intro u hur
        have hne : u ≠ w := fun heq => hw_not_rest (heq ▸ hur)
        simp only [cur']
        rw [applyWaveResult_waves_ne _ _ hne]
        exact hRemW u (by simp [hur])
      have hSeenW' : ∀ u, u ∈ w :: seen → cur'.waves u = privOfWaveState (stepWave u (waveView st u)) := by
        intro u hu
        simp only [List.mem_cons] at hu
        rcases hu with rfl | hus
        · simp [cur', hPrivEq]
        · have hne : u ≠ w := fun heq => hw_not_seen (heq ▸ hus)
          simp only [cur']
          rw [applyWaveResult_waves_ne _ _ hne]
          exact hSeenW u hus
      have hSeenH' : ∀ u a, u ∈ w :: seen → OwnedHbm u a →
          cur'.hbm a = (stepWave u (waveView st u)).hbm a := by
        intro u a hu hoa
        simp only [List.mem_cons] at hu
        rcases hu with rfl | hus
        · simp only [cur', applyWaveResult_hbm]
          exact hHbmEq a hoa
        · have hne : u ≠ w := fun heq => hw_not_seen (heq ▸ hus)
          have hnotw : ¬ OwnedHbm w a := hDisj u w a hne hoa
          simp only [cur', applyWaveResult_hbm]
          rw [hHbmFrame w (waveView cur w) a hnotw]
          exact hSeenH u a hus hoa
      have hUnowned' : ∀ a, (∀ u, u ∈ w :: seen → ¬ OwnedHbm u a) → cur'.hbm a = st.hbm a := by
        intro a hna
        have hnotw : ¬ OwnedHbm w a := hna w (by simp)
        simp only [cur', applyWaveResult_hbm]
        rw [hHbmFrame w (waveView cur w) a hnotw]
        exact hUnowned a (fun u hus => hna u (by simp [hus]))
      exact ih (w :: seen) cur' hSeen'ND hnd_rest hDisj' hCov' hl' hk' hRemW' hSeenW' hSeenH' hUnowned'

omit [OpLean.Lang.HwFp] in
/-- **Disjoint-write HBM epoch confluence + closed form**:
When waves write pairwise-disjoint HBM addresses (`OwnedHbm`), preserve `lds`, and do not depend
on other waves' owned HBM addresses, every valid schedule produces the exact same final workgroup
state, updating each wave's owned HBM slice and preserving the entire HBM frame outside `OwnedHbm`. -/
theorem wgEpoch_hbmWrite_confluent {NW W : Nat}
    (stepWave : Fin NW → BvWaveState W → BvWaveState W)
    (OwnedHbm : Fin NW → BitVec 64 → Prop)
    (hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedHbm w₁ a → ¬ OwnedHbm w₂ a)
    (hLds : ∀ w ws, (stepWave w ws).lds = ws.lds)
    (hHbmFrame : ∀ w ws a, ¬ OwnedHbm w a → (stepWave w ws).hbm a = ws.hbm a)
    (hIndep : ∀ w ws₁ ws₂,
      ws₁.lds = ws₂.lds → ws₁.kernarg = ws₂.kernarg →
      ws₁.sgprs = ws₂.sgprs → ws₁.vgprs = ws₂.vgprs →
      ws₁.agprs = ws₂.agprs → ws₁.scc = ws₂.scc →
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedHbm w' a) → ws₁.hbm a = ws₂.hbm a) →
      privOfWaveState (stepWave w ws₁) = privOfWaveState (stepWave w ws₂) ∧
      ∀ a, OwnedHbm w a → (stepWave w ws₁).hbm a = (stepWave w ws₂).hbm a)
    {sched : List (Fin NW)} (hsched : ValidWaveSchedule NW sched)
    (st : BvWorkgroupState NW W) :
    ∃ outHbm : BitVec 64 → BitVec 32,
      execWgEpoch stepWave sched st =
        { hbm := outHbm
          lds := st.lds
          kernarg := st.kernarg
          waves := fun w => privOfWaveState (stepWave w (waveView st w)) } ∧
      (∀ w a, OwnedHbm w a → outHbm a = (stepWave w (waveView st w)).hbm a) ∧
      (∀ a, (∀ w : Fin NW, ¬ OwnedHbm w a) → outHbm a = st.hbm a) :=
  wgEpoch_hbmWrite_prefix stepWave OwnedHbm hDisj hLds hHbmFrame hIndep st
    [] sched st List.nodup_nil hsched.1 (fun _ h => by simp at h) (fun w => Or.inr (hsched.2 w))
    rfl rfl (fun _ _ => rfl) (fun _ h => by simp at h) (fun _ _ h => by simp at h)
    (fun _ _ => rfl)

-- ---------------------------------------------------------------------------
-- Schedule-Universal & Schedule-Specific Workgroup Operational Semantics
-- ---------------------------------------------------------------------------

/-- Hardware multi-wave trace across a wave schedule `sched` from `pc` to `nextPc`: every wave `w`
in `sched` genuinely executes `BvCfgSteps prog pc (waveView cur w) nextPc ws'` and commits via
`applyWaveResult`. -/
inductive BvWgEpochRun {NW W : Nat} (prog : Cdna3Program) (pc nextPc : Nat) :
    List (Fin NW) → BvWorkgroupState NW W → BvWorkgroupState NW W → Prop where
  | nil (st : BvWorkgroupState NW W) :
      BvWgEpochRun prog pc nextPc [] st st
  | cons {w : Fin NW} {rest : List (Fin NW)} {st cur st' : BvWorkgroupState NW W}
      {ws' : BvWaveState W} :
      BvCfgSteps prog pc (waveView st w) nextPc ws' →
      cur = applyWaveResult st w ws' →
      BvWgEpochRun prog pc nextPc rest cur st' →
      BvWgEpochRun prog pc nextPc (w :: rest) st st'

/-- **Schedule-universal** barrier epoch step: `st` reaches `st'` from `pc` to `nextPc` under EVERY
valid wave execution schedule (`∀ sched, ValidWaveSchedule NW sched`). -/
def BvWgEpochStep {NW W : Nat} (prog : Cdna3Program) (pc nextPc : Nat)
    (st st' : BvWorkgroupState NW W) : Prop :=
  ∀ sched : List (Fin NW), ValidWaveSchedule NW sched →
    BvWgEpochRun prog pc nextPc sched st st'

/-- Schedule-universal sequence of multi-wave barrier epochs across a compiled CFG. -/
inductive BvWgSteps {NW W : Nat} (prog : Cdna3Program) :
    Nat → BvWorkgroupState NW W → Nat → BvWorkgroupState NW W → Prop where
  | refl (pc : Nat) (st : BvWorkgroupState NW W) :
      BvWgSteps prog pc st pc st
  | epoch {pc nextPc target : Nat} {st st₁ st₂ : BvWorkgroupState NW W} :
      BvWgEpochStep prog pc nextPc st st₁ →
      BvWgSteps prog nextPc st₁ target st₂ →
      BvWgSteps prog pc st target st₂

theorem BvWgSteps.trans {NW W : Nat} {prog : Cdna3Program}
    {pc₁ pc₂ pc₃ : Nat} {st₁ st₂ st₃ : BvWorkgroupState NW W}
    (h₁ : BvWgSteps prog pc₁ st₁ pc₂ st₂)
    (h₂ : BvWgSteps prog pc₂ st₂ pc₃ st₃) :
    BvWgSteps prog pc₁ st₁ pc₃ st₃ := by
  induction h₁ with
  | refl => exact h₂
  | epoch hep _ ih => exact BvWgSteps.epoch hep (ih h₂)

/-- Complete schedule-universal workgroup execution to terminating `s_endpgm` block. -/
def BvWgExec {NW W : Nat} (prog : Cdna3Program) (st₀ stF : BvWorkgroupState NW W) : Prop :=
  ∃ termPc exitBlk,
    BvWgSteps prog 0 st₀ termPc stF ∧
    prog.blocks[termPc]? = some exitBlk ∧
    ∀ w : Fin NW, execBvBlockInstrs exitBlk.instrs (waveView stF w) = (waveView stF w, none)

-- ---------------------------------------------------------------------------
-- Compositional Lifting & Weakest Precondition (`RoofWgWP`)
-- ---------------------------------------------------------------------------

/-- Weakest precondition over schedule-universal `BvWgSteps` starting from block `base` to `exitId`. -/
def RoofWgWP {NW W : Nat} (prog : Cdna3Program) (base exitId : Nat) (s : GStmt)
    (st : BvWorkgroupState NW W) (Q : BvWorkgroupState NW W → Prop) : Prop :=
  BvProgBlocksMatch prog base (compileStmtAux base exitId s) →
    ∃ stF, BvWgSteps prog base st exitId stF ∧ Q stF

theorem compileKernel_wg_exec_of_exists {NW W : Nat} (k : GKernel)
    (st₀ : BvWorkgroupState NW W) {Q : BvWorkgroupState NW W → Prop}
    (hbody : RoofWgWP (compileKernel k) 0 (compileStmtLen k.body) k.body st₀ Q) :
    ∃ stF, BvWgExec (compileKernel k) st₀ stF ∧ Q stF := by
  obtain ⟨stF, hsteps, hq⟩ := hbody (bvProgBlocksMatch_compileKernel k)
  let exitId := compileStmtLen k.body
  let exitBlk : Cdna3Block :=
    { id := exitId, label := s!"BB_{exitId}_endpgm", instrs := [.sEndpgm], succs := [] }
  have hex : (compileKernel k).blocks[exitId]? = some exitBlk := by
    dsimp only [compileKernel]
    have hlen : (compileStmtAux 0 exitId k.body).length = exitId :=
      compileStmtAux_length k.body 0 exitId
    rw [List.getElem?_append_right (by rw [hlen]; exact Nat.le_refl _), hlen, Nat.sub_self]
    rfl
  refine ⟨stF, ⟨exitId, exitBlk, hsteps, hex, fun w => rfl⟩, hq⟩

theorem roofWgWP_init {NW W : Nat} (k : GKernel) (st₀ : BvWorkgroupState NW W)
    {Q : BvWorkgroupState NW W → Prop}
    (hwp : RoofWgWP (compileKernel k) 0 (compileStmtLen k.body) k.body st₀ Q) :
    ∃ stF, BvWgExec (compileKernel k) st₀ stF ∧ Q stF :=
  compileKernel_wg_exec_of_exists k st₀ hwp

theorem roofWgWP_mono {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat} {s : GStmt}
    {st : BvWorkgroupState NW W} {P Q : BvWorkgroupState NW W → Prop}
    (h : RoofWgWP prog base exitId s st P) (hImpl : ∀ st', P st' → Q st') :
    RoofWgWP prog base exitId s st Q := by
  intro hm
  obtain ⟨stF, hsteps, hp⟩ := h hm
  exact ⟨stF, hsteps, hImpl stF hp⟩

theorem roofWgWP_seq {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {s₁ s₂ : GStmt} {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (h : RoofWgWP prog base (base + compileStmtLen s₁) s₁ st
      (fun st₁ => RoofWgWP prog (base + compileStmtLen s₁) exitId s₂ st₁ Q)) :
    RoofWgWP prog base exitId (.seq s₁ s₂) st Q := by
  intro hm
  simp only [compileStmtAux] at hm
  have hm₁ := hm.append_left
  have hm₂ := hm.append_right
  rw [compileStmtAux_length] at hm₂
  obtain ⟨st₁, hs₁, hwp₂⟩ := h hm₁
  obtain ⟨stF, hs₂, hq⟩ := hwp₂ hm₂
  exact ⟨stF, hs₁.trans hs₂, hq⟩

theorem roofWgWP_ctaGrid {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {nc : GDimExpr} {w : Nat} {body : GStmt}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (h : RoofWgWP prog base exitId body st Q) :
    RoofWgWP prog base exitId (.ctaGrid tag nc w body) st Q :=
  fun hm => h hm

theorem roofWgWP_call {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat} {nm : String}
    {body : GStmt} {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (h : RoofWgWP prog base exitId body st Q) :
    RoofWgWP prog base exitId (.call nm body) st Q :=
  fun hm => h hm

/-- Lift any per-wave HBM+LDS-preserving single-wave CFG transition into a schedule-universal
workgroup epoch step `BvWgEpochStep`. -/
theorem wgEpochStep_of_readOnly {NW W : Nat} {prog : Cdna3Program} {pc nextPc : Nat}
    {st : BvWorkgroupState NW W} (stepOut : Fin NW → BvWaveState W)
    (hSteps : ∀ w : Fin NW, BvCfgSteps prog pc (waveView st w) nextPc (stepOut w))
    (hHbm : ∀ w : Fin NW, (stepOut w).hbm = st.hbm)
    (hLds : ∀ w : Fin NW, (stepOut w).lds = st.lds) :
    BvWgEpochStep prog pc nextPc st
      { st with waves := fun w => privOfWaveState (stepOut w) } := by
  intro sched hsched
  have aux : ∀ (rem : List (Fin NW)) (cur : BvWorkgroupState NW W),
      rem.Nodup → cur.hbm = st.hbm → cur.lds = st.lds → cur.kernarg = st.kernarg →
      (∀ w, w ∈ rem → cur.waves w = st.waves w) →
      (∀ w, w ∈ rem ∨ cur.waves w = privOfWaveState (stepOut w)) →
      BvWgEpochRun prog pc nextPc rem cur
        { st with waves := fun w => privOfWaveState (stepOut w) } := by
    intro rem
    induction rem with
    | nil =>
        intro cur _ hh hl hk _ hcov
        have heq : cur = { st with waves := fun w => privOfWaveState (stepOut w) } := by
          refine BvWorkgroupState.ext_fields hh hl hk ?_
          funext w
          rcases hcov w with hmem | hw
          · simp at hmem
          · exact hw
        subst heq
        exact BvWgEpochRun.nil _
    | cons w rest ih =>
        intro cur hnd hh hl hk hrem hcov
        have ⟨hw_not_rest, hnd_rest⟩ := List.nodup_cons.mp hnd
        have hw_cur : cur.waves w = st.waves w := hrem w (by simp)
        have hvw : waveView cur w = waveView st w := by
          simp [waveView, hh, hl, hk, hw_cur]
        have hstepW : BvCfgSteps prog pc (waveView cur w) nextPc (stepOut w) := by
          rw [hvw]; exact hSteps w
        let cur' := applyWaveResult cur w (stepOut w)
        refine BvWgEpochRun.cons hstepW rfl (ih cur' hnd_rest ?_ ?_ ?_ ?_ ?_)
        · simp [cur', hHbm]
        · simp [cur', hLds]
        · simp [cur', hk]
        · intro u hu
          have hne : u ≠ w := fun heq => hw_not_rest (heq ▸ hu)
          simp only [cur']
          rw [applyWaveResult_waves_ne _ _ hne]
          exact hrem u (by simp [hu])
        · intro u
          by_cases huw : u = w
          · subst huw
            exact Or.inr (applyWaveResult_waves_same cur u _)
          · simp only [cur']
            rw [applyWaveResult_waves_ne _ _ huw]
            rcases hcov u with hmem | hw
            · simp only [List.mem_cons] at hmem
              rcases hmem with rfl | hru
              · exact False.elim (huw rfl)
              · exact Or.inl hru
            · exact Or.inr hw
  exact aux sched st hsched.1 rfl rfl rfl (fun _ _ => rfl) (fun w => Or.inl (hsched.2 w))

theorem roofWgWP_skip {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
    RoofWgWP prog base exitId .skip st Q := by
  intro hm
  have hep := wgEpochStep_of_readOnly (fun w => waveView st w)
    (fun w => compileStmtAux_bv_steps_skip hm (waveView st w)) (fun _ => rfl) (fun _ => rfl)
  exact ⟨st, BvWgSteps.epoch hep (BvWgSteps.refl _ _), h⟩

theorem roofWgWP_comment {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat} {tag : String}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
    RoofWgWP prog base exitId (.comment tag) st Q := by
  intro hm
  have hep := wgEpochStep_of_readOnly (fun w => waveView st w)
    (fun w => compileStmtAux_bv_steps_comment hm (waveView st w)) (fun _ => rfl) (fun _ => rfl)
  exact ⟨st, BvWgSteps.epoch hep (BvWgSteps.refl _ _), h⟩

theorem roofWgWP_barrier {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
    RoofWgWP prog base exitId .barrier st Q := by
  intro hm
  have hep := wgEpochStep_of_readOnly (fun w => waveView st w)
    (fun w => by
      have h1 := compileStmtAux_bv_steps_atomicInstr (s := .barrier) rfl rfl hm (waveView st w)
      simpa [execBvInstr] using h1)
    (fun _ => rfl) (fun _ => rfl)
  exact ⟨st, BvWgSteps.epoch hep (BvWgSteps.refl _ _), h⟩

theorem roofWgWP_waitVm {NW W : Nat} {prog : Cdna3Program} {base exitId k : Nat}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
    RoofWgWP prog base exitId (.waitVm k) st Q := by
  intro hm
  have hep := wgEpochStep_of_readOnly (fun w => waveView st w)
    (fun w => by
      have h1 := compileStmtAux_bv_steps_atomicInstr (s := .waitVm k) rfl rfl hm (waveView st w)
      simpa [execBvInstr] using h1)
    (fun _ => rfl) (fun _ => rfl)
  exact ⟨st, BvWgSteps.epoch hep (BvWgSteps.refl _ _), h⟩

theorem roofWgWP_waitLgkm {NW W : Nat} {prog : Cdna3Program} {base exitId k : Nat}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
    RoofWgWP prog base exitId (.waitLgkm k) st Q := by
  intro hm
  have hep := wgEpochStep_of_readOnly (fun w => waveView st w)
    (fun w => by
      have h1 := compileStmtAux_bv_steps_atomicInstr (s := .waitLgkm k) rfl rfl hm (waveView st w)
      simpa [execBvInstr] using h1)
    (fun _ => rfl) (fun _ => rfl)
  exact ⟨st, BvWgSteps.epoch hep (BvWgSteps.refl _ _), h⟩

theorem roofWgWP_waitBoth {NW W : Nat} {prog : Cdna3Program} {base exitId vm lgkm : Nat}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
    RoofWgWP prog base exitId (.waitBoth vm lgkm) st Q := by
  intro hm
  have hep := wgEpochStep_of_readOnly (fun w => waveView st w)
    (fun w => by
      have h1 := compileStmtAux_bv_steps_atomicInstr (s := .waitBoth vm lgkm) rfl rfl hm (waveView st w)
      simpa [execBvInstr] using h1)
    (fun _ => rfl) (fun _ => rfl)
  exact ⟨st, BvWgSteps.epoch hep (BvWgSteps.refl _ _), h⟩

theorem roofWgWP_waitVs {NW W : Nat} {prog : Cdna3Program} {base exitId k : Nat}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop} (h : Q st) :
    RoofWgWP prog base exitId (.waitVs k) st Q := by
  intro hm
  have hep := wgEpochStep_of_readOnly (fun w => waveView st w)
    (fun w => by
      have h1 := compileStmtAux_bv_steps_atomicInstr (s := .waitVs k) rfl rfl hm (waveView st w)
      simpa [execBvInstr] using h1)
    (fun _ => rfl) (fun _ => rfl)
  exact ⟨st, BvWgSteps.epoch hep (BvWgSteps.refl _ _), h⟩

def dropSeq : Nat → GStmt → GStmt
  | 0, s => s
  | n + 1, .seq _ b => dropSeq n b
  | _, s => s

def takeSeqWith : Nat → GStmt → GStmt → GStmt
  | 0, _, tail => tail
  | n + 1, .seq a b, tail => .seq a (takeSeqWith n b tail)
  | _, s, _ => s

def hasSeqDepth : Nat → GStmt → Bool
  | 0, _ => true
  | n + 1, .seq _ b => hasSeqDepth n b
  | _, _ => false

omit [OpLean.Lang.HwFp] in
theorem takeSeqWith_dropSeq_eq (n : Nat) (s : GStmt) (h : hasSeqDepth n s = true) :
    takeSeqWith n s (dropSeq n s) = s := by
  induction n generalizing s with
  | zero => rfl
  | succ k ih =>
      cases s with
      | seq a b => exact congrArg (GStmt.seq a) (ih b h)
      | _ => simp [hasSeqDepth] at h

omit [OpLean.Lang.HwFp] in
theorem compileStmtAux_seq_assoc (base exitId : Nat) (a b c : GStmt) :
    compileStmtAux base exitId (.seq (.seq a b) c) =
      compileStmtAux base exitId (.seq a (.seq b c)) := by
  simp only [compileStmtAux, compileStmtLen, List.append_assoc, Nat.add_assoc]

def splitSeqAt : Nat → GStmt → GStmt × GStmt
  | 0, s => (.skip, s)
  | 1, .seq a b => (a, b)
  | n + 2, .seq a b =>
      let (p, t) := splitSeqAt (n + 1) b
      (.seq a p, t)
  | _, s => (s, .skip)

omit [OpLean.Lang.HwFp] in
theorem compileStmtAux_splitSeqAt (n base exitId : Nat) (s : GStmt)
    (hn : 0 < n) (hd : hasSeqDepth n s = true) :
    compileStmtAux base exitId (.seq (splitSeqAt n s).1 (splitSeqAt n s).2) =
      compileStmtAux base exitId s := by
  induction n generalizing base s with
  | zero => omega
  | succ k ih =>
      cases k with
      | zero =>
          cases s with
          | seq a b => rfl
          | _ => simp [hasSeqDepth] at hd
      | succ m =>
          cases s with
          | seq a b =>
              have ihb := ih (base + compileStmtLen a) b (by omega) hd
              have hassoc := compileStmtAux_seq_assoc base exitId a (splitSeqAt (m + 1) b).1 (splitSeqAt (m + 1) b).2
              simp only [splitSeqAt] at hassoc ⊢
              rw [hassoc]
              simp only [compileStmtAux]
              congr 1
          | _ => simp [hasSeqDepth] at hd

theorem roofWgWP_splitSeqAt {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    (n : Nat) (s : GStmt) (st : BvWorkgroupState NW W) {Q : BvWorkgroupState NW W → Prop}
    (hn : 0 < n) (hd : hasSeqDepth n s = true)
    (h : RoofWgWP prog base exitId (.seq (splitSeqAt n s).1 (splitSeqAt n s).2) st Q) :
    RoofWgWP prog base exitId s st Q := by
  intro hm
  rw [← compileStmtAux_splitSeqAt n base exitId s hn hd] at hm
  exact h hm

theorem roofBvWP_splitSeqAt {W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    (n : Nat) (s : GStmt) (st : BvWaveState W) {Q : BvWaveState W → Prop}
    (hn : 0 < n) (hd : hasSeqDepth n s = true)
    (h : RoofBvWP prog base exitId (.seq (splitSeqAt n s).1 (splitSeqAt n s).2) st Q) :
    RoofBvWP prog base exitId s st Q := by
  intro hm
  rw [← compileStmtAux_splitSeqAt n base exitId s hn hd] at hm
  exact h hm

/-- Lift independent single-wave `RoofBvWP` proofs whose post-states preserve `hbm` and `lds`
into a schedule-universal `RoofWgWP` workgroup step. -/
theorem roofWgWP_of_readOnly {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat} {s : GStmt}
    {st : BvWorkgroupState NW W} {P : Fin NW → BvWaveState W → Prop}
    {Q : BvWorkgroupState NW W → Prop}
    (hWaves : ∀ w : Fin NW, RoofBvWP prog base exitId s (waveView st w)
      (fun ws => P w ws ∧ ws.hbm = st.hbm ∧ ws.lds = st.lds))
    (hPost : ∀ stepOut : Fin NW → BvWaveState W,
      (∀ w, P w (stepOut w)) → (∀ w, (stepOut w).hbm = st.hbm) → (∀ w, (stepOut w).lds = st.lds) →
      Q { st with waves := fun w => privOfWaveState (stepOut w) }) :
    RoofWgWP prog base exitId s st Q := by
  intro hm
  have hEx : ∀ w : Fin NW, ∃ ws, BvCfgSteps prog base (waveView st w) exitId ws ∧
      P w ws ∧ ws.hbm = st.hbm ∧ ws.lds = st.lds := fun w => hWaves w hm
  let stepOut : Fin NW → BvWaveState W := fun w => Classical.choose (hEx w)
  have hSpec : ∀ w : Fin NW, BvCfgSteps prog base (waveView st w) exitId (stepOut w) ∧
      P w (stepOut w) ∧ (stepOut w).hbm = st.hbm ∧ (stepOut w).lds = st.lds :=
    fun w => Classical.choose_spec (hEx w)
  have hSteps : ∀ w : Fin NW, BvCfgSteps prog base (waveView st w) exitId (stepOut w) :=
    fun w => (hSpec w).1
  have hHbm : ∀ w, (stepOut w).hbm = st.hbm := fun w => (hSpec w).2.2.1
  have hLds : ∀ w, (stepOut w).lds = st.lds := fun w => (hSpec w).2.2.2
  have hP : ∀ w, P w (stepOut w) := fun w => (hSpec w).2.1
  refine ⟨{ st with waves := fun w => privOfWaveState (stepOut w) },
    BvWgSteps.epoch (wgEpochStep_of_readOnly stepOut hSteps hHbm hLds) (BvWgSteps.refl _ _),
    hPost stepOut hP hHbm hLds⟩

/-- Lift disjoint-ownership single-wave `lds_write` executions into a schedule-universal
`BvWgEpochStep` yielding closed-form LDS & private state independent of schedule order. -/
theorem wgEpochStep_of_ldsWrite {NW W : Nat} {prog : Cdna3Program} {pc nextPc : Nat}
    {st : BvWorkgroupState NW W}
    (OwnedLds : Fin NW → Nat → Prop)
    (hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedLds w₁ a → ¬ OwnedLds w₂ a)
    (privOut : Fin NW → BvWavePriv W)
    (ldsOut : Fin NW → Nat → BitVec 32)
    (hWaves : ∀ (w : Fin NW) (ldsCur : Nat → BitVec 32),
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedLds w' a) → ldsCur a = st.lds a) →
      ∃ ws', BvCfgSteps prog pc { waveView st w with lds := ldsCur } nextPc ws' ∧
        ws'.hbm = st.hbm ∧
        (∀ a, ¬ OwnedLds w a → ws'.lds a = ldsCur a) ∧
        privOfWaveState ws' = privOut w ∧
        (∀ a, OwnedLds w a → ws'.lds a = ldsOut w a)) :
    ∃ outLds : Nat → BitVec 32,
      BvWgEpochStep prog pc nextPc st
        { hbm := st.hbm
          lds := outLds
          kernarg := st.kernarg
          waves := privOut } ∧
      (∀ w a, OwnedLds w a → outLds a = ldsOut w a) ∧
      (∀ a, (∀ w : Fin NW, ¬ OwnedLds w a) → outLds a = st.lds a) := by
  let finalLds : Nat → BitVec 32 := mergeOwnedNat OwnedLds ldsOut st.lds (List.finRange NW)
  have hFinalIn : ∀ w a, OwnedLds w a → finalLds a = ldsOut w a := by
    intro w a hoa
    have hmem : ∀ (xs : List (Fin NW)), xs.Nodup → w ∈ xs →
        mergeOwnedNat OwnedLds ldsOut st.lds xs a = ldsOut w a := by
      intro xs hnd hm
      induction xs with
      | nil => simp at hm
      | cons x rest ih =>
          have ⟨_, hnr⟩ := List.nodup_cons.mp hnd
          simp only [List.mem_cons] at hm
          rcases hm with rfl | hr
          · simp [mergeOwnedNat, hoa]
          · dsimp only [mergeOwnedNat]
            split
            · rename_i hox
              by_cases hxw : x = w
              · subst hxw; rfl
              · exact False.elim (hDisj x w a hxw hox hoa)
            · exact ih hnr hr
    exact hmem (List.finRange NW) (List.nodup_finRange NW) (List.mem_finRange w)
  have hFinalOut : ∀ a, (∀ w : Fin NW, ¬ OwnedLds w a) → finalLds a = st.lds a := by
    intro a hna
    have haux : ∀ (xs : List (Fin NW)), mergeOwnedNat OwnedLds ldsOut st.lds xs a = st.lds a := by
      intro xs
      induction xs with
      | nil => rfl
      | cons x rest ih =>
          dsimp only [mergeOwnedNat]
          simp [hna x, ih]
    exact haux (List.finRange NW)
  refine ⟨finalLds, ?_, hFinalIn, hFinalOut⟩
  intro sched hsched
  have aux : ∀ (seen rem : List (Fin NW)) (cur : BvWorkgroupState NW W),
      seen.Nodup → rem.Nodup → (∀ u, u ∈ seen → u ∉ rem) →
      (∀ w : Fin NW, w ∈ seen ∨ w ∈ rem) →
      cur.hbm = st.hbm → cur.kernarg = st.kernarg →
      (∀ w, w ∈ rem → cur.waves w = st.waves w) →
      (∀ w, w ∈ seen → cur.waves w = privOut w) →
      (∀ w a, w ∈ seen → OwnedLds w a → cur.lds a = ldsOut w a) →
      (∀ a, (∀ w, w ∈ seen → ¬ OwnedLds w a) → cur.lds a = st.lds a) →
      BvWgEpochRun prog pc nextPc rem cur
        { hbm := st.hbm, lds := finalLds, kernarg := st.kernarg, waves := privOut } := by
    intro seen rem
    induction rem generalizing seen with
    | nil =>
        intro cur _ _ _ hcov hh hk _ hSW hSL hUn
        have heq : cur = { hbm := st.hbm, lds := finalLds, kernarg := st.kernarg, waves := privOut } := by
          refine BvWorkgroupState.ext_fields hh ?_ hk ?_
          · funext a
            dsimp only
            by_cases hEx : ∃ w, OwnedLds w a
            · obtain ⟨w, hwo⟩ := hEx
              rw [hFinalIn w a hwo]
              rcases hcov w with hws | hwr
              · exact hSL w a hws hwo
              · simp at hwr
            · have hna : ∀ w : Fin NW, ¬ OwnedLds w a := fun w hw => hEx ⟨w, hw⟩
              rw [hFinalOut a hna]
              exact hUn a (fun w _ => hna w)
          · funext w
            rcases hcov w with hws | hwr
            · exact hSW w hws
            · simp at hwr
        subst heq
        exact BvWgEpochRun.nil _
    | cons w rest ih =>
        intro cur hndS hndR hdisjSR hcov hh hk hRemW hSW hSL hUn
        have ⟨hw_not_rest, hnd_rest⟩ := List.nodup_cons.mp hndR
        have hw_not_seen : w ∉ seen := fun hws => hdisjSR w hws (by simp)
        have hw_cur : cur.waves w = st.waves w := hRemW w (by simp)
        have hAgree : ∀ a, (∀ w', w' ≠ w → ¬ OwnedLds w' a) → cur.lds a = st.lds a := by
          intro a hnotOther
          apply hUn a
          intro u hus huo
          have hne : u ≠ w := fun heq => hw_not_seen (heq ▸ hus)
          exact hnotOther u hne huo
        obtain ⟨ws', hStepsW, hHbmW, hLdsFrameW, hPrivW, hLdsOutW⟩ := hWaves w cur.lds hAgree
        have hViewEq : waveView cur w = { waveView st w with lds := cur.lds } := by
          simp [waveView, hh, hk, hw_cur]
        rw [← hViewEq] at hStepsW
        let cur' := applyWaveResult cur w ws'
        refine BvWgEpochRun.cons hStepsW rfl (ih (w :: seen) cur'
          (List.nodup_cons.mpr ⟨hw_not_seen, hndS⟩) hnd_rest ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_)
        · intro u hu hur
          simp only [List.mem_cons] at hu
          rcases hu with rfl | hus
          · exact hw_not_rest hur
          · exact hdisjSR u hus (by simp [hur])
        · intro u
          rcases hcov u with hus | hur
          · exact Or.inl (by simp [hus])
          · simp only [List.mem_cons] at hur
            rcases hur with rfl | hurest
            · exact Or.inl (by simp)
            · exact Or.inr hurest
        · simp [cur', hHbmW]
        · simp [cur', hk]
        · intro u hur
          have hne : u ≠ w := fun heq => hw_not_rest (heq ▸ hur)
          simp only [cur']
          rw [applyWaveResult_waves_ne _ _ hne]
          exact hRemW u (by simp [hur])
        · intro u hu
          simp only [List.mem_cons] at hu
          rcases hu with rfl | hus
          · simp [cur', hPrivW]
          · have hne : u ≠ w := fun heq => hw_not_seen (heq ▸ hus)
            simp only [cur']
            rw [applyWaveResult_waves_ne _ _ hne]
            exact hSW u hus
        · intro u a hu hoa
          simp only [List.mem_cons] at hu
          rcases hu with rfl | hus
          · simp only [cur', applyWaveResult_lds]
            exact hLdsOutW a hoa
          · have hne : u ≠ w := fun heq => hw_not_seen (heq ▸ hus)
            have hnotw : ¬ OwnedLds w a := hDisj u w a hne hoa
            simp only [cur', applyWaveResult_lds]
            rw [hLdsFrameW a hnotw]
            exact hSL u a hus hoa
        · intro a hna
          have hnotw : ¬ OwnedLds w a := hna w (by simp)
          simp only [cur', applyWaveResult_lds]
          rw [hLdsFrameW a hnotw]
          exact hUn a (fun u hus => hna u (by simp [hus]))
  exact aux [] sched st List.nodup_nil hsched.1 (fun _ h => by simp at h)
    (fun w => Or.inr (hsched.2 w)) rfl rfl (fun _ _ => rfl) (fun _ h => by simp at h)
    (fun _ _ h => by simp at h) (fun _ _ => rfl)

/-- Lift disjoint-ownership `lds_write` statement proofs into `RoofWgWP`. -/
theorem roofWgWP_of_ldsWrite {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat} {s : GStmt}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (OwnedLds : Fin NW → Nat → Prop)
    (hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedLds w₁ a → ¬ OwnedLds w₂ a)
    (privOut : Fin NW → BvWavePriv W)
    (ldsOut : Fin NW → Nat → BitVec 32)
    (hWaves : ∀ (w : Fin NW) (ldsCur : Nat → BitVec 32),
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedLds w' a) → ldsCur a = st.lds a) →
      RoofBvWP prog base exitId s { waveView st w with lds := ldsCur } (fun ws' =>
        ws'.hbm = st.hbm ∧
        (∀ a, ¬ OwnedLds w a → ws'.lds a = ldsCur a) ∧
        privOfWaveState ws' = privOut w ∧
        (∀ a, OwnedLds w a → ws'.lds a = ldsOut w a)))
    (hPost : ∀ outLds : Nat → BitVec 32,
      (∀ w a, OwnedLds w a → outLds a = ldsOut w a) →
      (∀ a, (∀ w : Fin NW, ¬ OwnedLds w a) → outLds a = st.lds a) →
      Q { hbm := st.hbm, lds := outLds, kernarg := st.kernarg, waves := privOut }) :
    RoofWgWP prog base exitId s st Q := by
  intro hm
  obtain ⟨outLds, hep, hIn, hOut⟩ :=
    wgEpochStep_of_ldsWrite (prog := prog) (pc := base) (nextPc := exitId) (st := st)
      OwnedLds hDisj privOut ldsOut (fun w ldsCur hAg => hWaves w ldsCur hAg hm)
  exact ⟨_, BvWgSteps.epoch hep (BvWgSteps.refl _ _), hPost outLds hIn hOut⟩

/-- Lift disjoint-ownership single-wave `global_store` / `hbm_store` executions into a
schedule-universal `BvWgEpochStep` yielding closed-form HBM & private state independent of
schedule order. -/
theorem wgEpochStep_of_hbmWrite {NW W : Nat} {prog : Cdna3Program} {pc nextPc : Nat}
    {st : BvWorkgroupState NW W}
    (OwnedHbm : Fin NW → BitVec 64 → Prop)
    (hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedHbm w₁ a → ¬ OwnedHbm w₂ a)
    (privOut : Fin NW → BvWavePriv W)
    (hbmOut : Fin NW → BitVec 64 → BitVec 32)
    (hWaves : ∀ (w : Fin NW) (hbmCur : BitVec 64 → BitVec 32),
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedHbm w' a) → hbmCur a = st.hbm a) →
      ∃ ws', BvCfgSteps prog pc { waveView st w with hbm := hbmCur } nextPc ws' ∧
        ws'.lds = st.lds ∧
        (∀ a, ¬ OwnedHbm w a → ws'.hbm a = hbmCur a) ∧
        privOfWaveState ws' = privOut w ∧
        (∀ a, OwnedHbm w a → ws'.hbm a = hbmOut w a)) :
    ∃ outHbm : BitVec 64 → BitVec 32,
      BvWgEpochStep prog pc nextPc st
        { hbm := outHbm
          lds := st.lds
          kernarg := st.kernarg
          waves := privOut } ∧
      (∀ w a, OwnedHbm w a → outHbm a = hbmOut w a) ∧
      (∀ a, (∀ w : Fin NW, ¬ OwnedHbm w a) → outHbm a = st.hbm a) := by
  let finalHbm : BitVec 64 → BitVec 32 := mergeOwnedNat OwnedHbm hbmOut st.hbm (List.finRange NW)
  have hFinalIn : ∀ w a, OwnedHbm w a → finalHbm a = hbmOut w a := by
    intro w a hoa
    have hmem : ∀ (xs : List (Fin NW)), xs.Nodup → w ∈ xs →
        mergeOwnedNat OwnedHbm hbmOut st.hbm xs a = hbmOut w a := by
      intro xs hnd hm
      induction xs with
      | nil => simp at hm
      | cons x rest ih =>
          have ⟨_, hnr⟩ := List.nodup_cons.mp hnd
          simp only [List.mem_cons] at hm
          rcases hm with rfl | hr
          · simp [mergeOwnedNat, hoa]
          · dsimp only [mergeOwnedNat]
            split
            · rename_i hox
              by_cases hxw : x = w
              · subst hxw; rfl
              · exact False.elim (hDisj x w a hxw hox hoa)
            · exact ih hnr hr
    exact hmem (List.finRange NW) (List.nodup_finRange NW) (List.mem_finRange w)
  have hFinalOut : ∀ a, (∀ w : Fin NW, ¬ OwnedHbm w a) → finalHbm a = st.hbm a := by
    intro a hna
    have haux : ∀ (xs : List (Fin NW)), mergeOwnedNat OwnedHbm hbmOut st.hbm xs a = st.hbm a := by
      intro xs
      induction xs with
      | nil => rfl
      | cons x rest ih =>
          dsimp only [mergeOwnedNat]
          simp [hna x, ih]
    exact haux (List.finRange NW)
  refine ⟨finalHbm, ?_, hFinalIn, hFinalOut⟩
  intro sched hsched
  have aux : ∀ (seen rem : List (Fin NW)) (cur : BvWorkgroupState NW W),
      seen.Nodup → rem.Nodup → (∀ u, u ∈ seen → u ∉ rem) →
      (∀ w : Fin NW, w ∈ seen ∨ w ∈ rem) →
      cur.lds = st.lds → cur.kernarg = st.kernarg →
      (∀ w, w ∈ rem → cur.waves w = st.waves w) →
      (∀ w, w ∈ seen → cur.waves w = privOut w) →
      (∀ w a, w ∈ seen → OwnedHbm w a → cur.hbm a = hbmOut w a) →
      (∀ a, (∀ w, w ∈ seen → ¬ OwnedHbm w a) → cur.hbm a = st.hbm a) →
      BvWgEpochRun prog pc nextPc rem cur
        { hbm := finalHbm, lds := st.lds, kernarg := st.kernarg, waves := privOut } := by
    intro seen rem
    induction rem generalizing seen with
    | nil =>
        intro cur _ _ _ hcov hl hk _ hSW hSH hUn
        have heq : cur = { hbm := finalHbm, lds := st.lds, kernarg := st.kernarg, waves := privOut } := by
          refine BvWorkgroupState.ext_fields ?_ hl hk ?_
          · funext a
            dsimp only
            by_cases hEx : ∃ w, OwnedHbm w a
            · obtain ⟨w, hwo⟩ := hEx
              rw [hFinalIn w a hwo]
              rcases hcov w with hws | hwr
              · exact hSH w a hws hwo
              · simp at hwr
            · have hna : ∀ w : Fin NW, ¬ OwnedHbm w a := fun w hw => hEx ⟨w, hw⟩
              rw [hFinalOut a hna]
              exact hUn a (fun w _ => hna w)
          · funext w
            rcases hcov w with hws | hwr
            · exact hSW w hws
            · simp at hwr
        subst heq
        exact BvWgEpochRun.nil _
    | cons w rest ih =>
        intro cur hndS hndR hdisjSR hcov hl hk hRemW hSW hSH hUn
        have ⟨hw_not_rest, hnd_rest⟩ := List.nodup_cons.mp hndR
        have hw_not_seen : w ∉ seen := fun hws => hdisjSR w hws (by simp)
        have hw_cur : cur.waves w = st.waves w := hRemW w (by simp)
        have hAgree : ∀ a, (∀ w', w' ≠ w → ¬ OwnedHbm w' a) → cur.hbm a = st.hbm a := by
          intro a hnotOther
          apply hUn a
          intro u hus huo
          have hne : u ≠ w := fun heq => hw_not_seen (heq ▸ hus)
          exact hnotOther u hne huo
        obtain ⟨ws', hStepsW, hLdsW, hHbmFrameW, hPrivW, hHbmOutW⟩ := hWaves w cur.hbm hAgree
        have hViewEq : waveView cur w = { waveView st w with hbm := cur.hbm } := by
          simp [waveView, hl, hk, hw_cur]
        rw [← hViewEq] at hStepsW
        let cur' := applyWaveResult cur w ws'
        refine BvWgEpochRun.cons hStepsW rfl (ih (w :: seen) cur'
          (List.nodup_cons.mpr ⟨hw_not_seen, hndS⟩) hnd_rest ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_)
        · intro u hu hur
          simp only [List.mem_cons] at hu
          rcases hu with rfl | hus
          · exact hw_not_rest hur
          · exact hdisjSR u hus (by simp [hur])
        · intro u
          rcases hcov u with hus | hur
          · exact Or.inl (by simp [hus])
          · simp only [List.mem_cons] at hur
            rcases hur with rfl | hurest
            · exact Or.inl (by simp)
            · exact Or.inr hurest
        · simp [cur', hLdsW]
        · simp [cur', hk]
        · intro u hur
          have hne : u ≠ w := fun heq => hw_not_rest (heq ▸ hur)
          simp only [cur']
          rw [applyWaveResult_waves_ne _ _ hne]
          exact hRemW u (by simp [hur])
        · intro u hu
          simp only [List.mem_cons] at hu
          rcases hu with rfl | hus
          · simp [cur', hPrivW]
          · have hne : u ≠ w := fun heq => hw_not_seen (heq ▸ hus)
            simp only [cur']
            rw [applyWaveResult_waves_ne _ _ hne]
            exact hSW u hus
        · intro u a hu hoa
          simp only [List.mem_cons] at hu
          rcases hu with rfl | hus
          · simp only [cur', applyWaveResult_hbm]
            exact hHbmOutW a hoa
          · have hne : u ≠ w := fun heq => hw_not_seen (heq ▸ hus)
            have hnotw : ¬ OwnedHbm w a := hDisj u w a hne hoa
            simp only [cur', applyWaveResult_hbm]
            rw [hHbmFrameW a hnotw]
            exact hSH u a hus hoa
        · intro a hna
          have hnotw : ¬ OwnedHbm w a := hna w (by simp)
          simp only [cur', applyWaveResult_hbm]
          rw [hHbmFrameW a hnotw]
          exact hUn a (fun u hus => hna u (by simp [hus]))
  exact aux [] sched st List.nodup_nil hsched.1 (fun _ h => by simp at h)
    (fun w => Or.inr (hsched.2 w)) rfl rfl (fun _ _ => rfl) (fun _ h => by simp at h)
    (fun _ _ h => by simp at h) (fun _ _ => rfl)

/-- Lift disjoint-ownership HBM write statement proofs into `RoofWgWP`. -/
theorem roofWgWP_of_hbmWrite {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat} {s : GStmt}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (OwnedHbm : Fin NW → BitVec 64 → Prop)
    (hDisj : ∀ w₁ w₂ a, w₁ ≠ w₂ → OwnedHbm w₁ a → ¬ OwnedHbm w₂ a)
    (privOut : Fin NW → BvWavePriv W)
    (hbmOut : Fin NW → BitVec 64 → BitVec 32)
    (hWaves : ∀ (w : Fin NW) (hbmCur : BitVec 64 → BitVec 32),
      (∀ a, (∀ w', w' ≠ w → ¬ OwnedHbm w' a) → hbmCur a = st.hbm a) →
      RoofBvWP prog base exitId s { waveView st w with hbm := hbmCur } (fun ws' =>
        ws'.lds = st.lds ∧
        (∀ a, ¬ OwnedHbm w a → ws'.hbm a = hbmCur a) ∧
        privOfWaveState ws' = privOut w ∧
        (∀ a, OwnedHbm w a → ws'.hbm a = hbmOut w a)))
    (hPost : ∀ outHbm : BitVec 64 → BitVec 32,
      (∀ w a, OwnedHbm w a → outHbm a = hbmOut w a) →
      (∀ a, (∀ w : Fin NW, ¬ OwnedHbm w a) → outHbm a = st.hbm a) →
      Q { hbm := outHbm, lds := st.lds, kernarg := st.kernarg, waves := privOut }) :
    RoofWgWP prog base exitId s st Q := by
  intro hm
  obtain ⟨outHbm, hep, hIn, hOut⟩ :=
    wgEpochStep_of_hbmWrite (prog := prog) (pc := base) (nextPc := exitId) (st := st)
      OwnedHbm hDisj privOut hbmOut (fun w hbmCur hAg => hWaves w hbmCur hAg hm)
  exact ⟨_, BvWgSteps.epoch hep (BvWgSteps.refl _ _), hPost outHbm hIn hOut⟩

/-- Uniform workgroup state transformation updating every wave's `scc` flag. -/
@[inline] def setAllWavesScc {NW W : Nat} (st : BvWorkgroupState NW W) (b : Bool) :
    BvWorkgroupState NW W :=
  { st with waves := fun w => { st.waves w with scc := b } }

omit [OpLean.Lang.HwFp] in
@[simp] theorem setAllWavesScc_hbm {NW W : Nat} (st : BvWorkgroupState NW W) (b : Bool) :
    (setAllWavesScc st b).hbm = st.hbm := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem setAllWavesScc_lds {NW W : Nat} (st : BvWorkgroupState NW W) (b : Bool) :
    (setAllWavesScc st b).lds = st.lds := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem setAllWavesScc_kernarg {NW W : Nat} (st : BvWorkgroupState NW W) (b : Bool) :
    (setAllWavesScc st b).kernarg = st.kernarg := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem setAllWavesScc_waves_sgprs {NW W : Nat} (st : BvWorkgroupState NW W) (b : Bool)
    (w : Fin NW) : ((setAllWavesScc st b).waves w).sgprs = (st.waves w).sgprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem setAllWavesScc_waves_vgprs {NW W : Nat} (st : BvWorkgroupState NW W) (b : Bool)
    (w : Fin NW) : ((setAllWavesScc st b).waves w).vgprs = (st.waves w).vgprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem setAllWavesScc_waves_agprs {NW W : Nat} (st : BvWorkgroupState NW W) (b : Bool)
    (w : Fin NW) : ((setAllWavesScc st b).waves w).agprs = (st.waves w).agprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem setAllWavesScc_waves_scc {NW W : Nat} (st : BvWorkgroupState NW W) (b : Bool)
    (w : Fin NW) : ((setAllWavesScc st b).waves w).scc = b := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem waveView_setAllWavesScc {NW W : Nat} (st : BvWorkgroupState NW W) (b : Bool)
    (w : Fin NW) : waveView (setAllWavesScc st b) w = { waveView st w with scc := b } := rfl

/-- Uniform workgroup state transformation applying `s_add_u32 iter, iter, 1` to every wave
(the carry goes to SCC, as on hardware). -/
@[inline] def bumpAllWavesIter {NW W : Nat} (st : BvWorkgroupState NW W) (iter : Nat) :
    BvWorkgroupState NW W :=
  { st with waves := fun w =>
      { st.waves w with
        sgprs := bvSetIdx (st.waves w).sgprs iter ((st.waves w).sgprs iter + 1#32)
        scc := decide (2 ^ 32 ≤ ((st.waves w).sgprs iter).toNat + 1) } }

omit [OpLean.Lang.HwFp] in
@[simp] theorem bumpAllWavesIter_hbm {NW W : Nat} (st : BvWorkgroupState NW W) (iter : Nat) :
    (bumpAllWavesIter st iter).hbm = st.hbm := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem bumpAllWavesIter_lds {NW W : Nat} (st : BvWorkgroupState NW W) (iter : Nat) :
    (bumpAllWavesIter st iter).lds = st.lds := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem bumpAllWavesIter_kernarg {NW W : Nat} (st : BvWorkgroupState NW W) (iter : Nat) :
    (bumpAllWavesIter st iter).kernarg = st.kernarg := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem bumpAllWavesIter_waves_sgprs {NW W : Nat} (st : BvWorkgroupState NW W) (iter : Nat)
    (w : Fin NW) :
    ((bumpAllWavesIter st iter).waves w).sgprs =
      bvSetIdx (st.waves w).sgprs iter ((st.waves w).sgprs iter + 1#32) := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem bumpAllWavesIter_waves_sgprs_same {NW W : Nat} (st : BvWorkgroupState NW W)
    (iter : Nat) (w : Fin NW) :
    ((bumpAllWavesIter st iter).waves w).sgprs iter = (st.waves w).sgprs iter + 1#32 := by
  simp [bumpAllWavesIter, bvSetIdx_same]

omit [OpLean.Lang.HwFp] in
@[simp] theorem bumpAllWavesIter_waves_sgprs_ne {NW W : Nat} (st : BvWorkgroupState NW W)
    (iter : Nat) (w : Fin NW) {r : Nat} (hne : r ≠ iter) :
    ((bumpAllWavesIter st iter).waves w).sgprs r = (st.waves w).sgprs r := by
  simp [bumpAllWavesIter, bvSetIdx_of_ne _ _ hne]

omit [OpLean.Lang.HwFp] in
@[simp] theorem bumpAllWavesIter_waves_vgprs {NW W : Nat} (st : BvWorkgroupState NW W)
    (iter : Nat) (w : Fin NW) : ((bumpAllWavesIter st iter).waves w).vgprs = (st.waves w).vgprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem bumpAllWavesIter_waves_agprs {NW W : Nat} (st : BvWorkgroupState NW W)
    (iter : Nat) (w : Fin NW) : ((bumpAllWavesIter st iter).waves w).agprs = (st.waves w).agprs := rfl

omit [OpLean.Lang.HwFp] in
@[simp, roof_simps] theorem bumpAllWavesIter_waves_scc {NW W : Nat} (st : BvWorkgroupState NW W)
    (iter : Nat) (w : Fin NW) : ((bumpAllWavesIter st iter).waves w).scc =
      decide (2 ^ 32 ≤ ((st.waves w).sgprs iter).toNat + 1) := rfl

attribute [roof_simps]
  waveView_hbm waveView_lds waveView_kernarg waveView_sgprs waveView_vgprs waveView_agprs waveView_scc
  privOfWaveState_sgprs privOfWaveState_vgprs privOfWaveState_agprs privOfWaveState_scc privOfWaveState_waveView
  abiInitBvWorkgroupState_hbm abiInitBvWorkgroupState_lds abiInitBvWorkgroupState_kernarg
  abiInitBvWorkgroupState_waves_sgprs abiInitBvWorkgroupState_waves_vgprs
  abiInitBvWorkgroupState_waves_agprs abiInitBvWorkgroupState_waves_scc
  setAllWavesScc_hbm setAllWavesScc_lds setAllWavesScc_kernarg
  setAllWavesScc_waves_sgprs setAllWavesScc_waves_vgprs setAllWavesScc_waves_agprs setAllWavesScc_waves_scc
  waveView_setAllWavesScc
  bumpAllWavesIter_hbm bumpAllWavesIter_lds bumpAllWavesIter_kernarg
  bumpAllWavesIter_waves_sgprs bumpAllWavesIter_waves_sgprs_same bumpAllWavesIter_waves_sgprs_ne
  bumpAllWavesIter_waves_vgprs bumpAllWavesIter_waves_agprs bumpAllWavesIter_waves_scc

private theorem wgPingPong_loop_rem {NW W : Nat} {prog : Cdna3Program}
    {hdrId p0Id p1Id latchId epiId iter lim : Nat}
    (hdrBlk latchBlk : Cdna3Block)
    (hhdr : prog.blocks[hdrId]? = some hdrBlk)
    (hhdrIns : hdrBlk.instrs = [.sCmpLtU32 iter lim, .sCbranchScc1 p0Id, .sBranch epiId])
    (hlatch : prog.blocks[latchId]? = some latchBlk)
    (hlatchIns : latchBlk.instrs = [.sAddImm1U32 iter iter, .sBranch hdrId])
    (Inv : Nat → BvWorkgroupState NW W → Prop) (n : Nat)
    (hStep : ∀ i < n, ∀ st, Inv i st →
      (∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim) ∧
      ∃ stM stN,
        BvWgSteps prog p0Id (setAllWavesScc st true) p1Id stM ∧
        BvWgSteps prog p1Id stM latchId stN ∧
        Inv (i + 1) (bumpAllWavesIter stN iter))
    (hDone : ∀ st, Inv n st → ∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim) :
    ∀ rem k st, k + rem = n → Inv k st →
      ∃ stN, Inv n stN ∧ BvWgSteps prog hdrId st epiId (setAllWavesScc stN false) := by
  intro rem
  induction rem with
  | zero =>
      intro k st hkr hk
      have hkn : k = n := by omega
      subst hkn
      have hge := hDone st hk
      have hep : BvWgEpochStep prog hdrId epiId st (setAllWavesScc st false) := by
        have hstep := wgEpochStep_of_readOnly (prog := prog) (pc := hdrId) (nextPc := epiId) (st := st)
          (fun w => { waveView st w with scc := false })
          (fun w => by
            have hgeW := hge w
            have hex : execBvBlockInstrs hdrBlk.instrs (waveView st w) =
                ({ waveView st w with scc := false }, some epiId) := by
              simp [hhdrIns, execBvBlockInstrs, execBvInstr, hgeW]
            exact BvCfgSteps.step hhdr hex (BvCfgSteps.refl _ _))
          (fun _ => rfl) (fun _ => rfl)
        simpa [setAllWavesScc, privOfWaveState] using hstep
      exact ⟨st, hk, BvWgSteps.epoch hep (BvWgSteps.refl _ _)⟩
  | succ r ih =>
      intro k st hkr hk
      have hlt : k < n := by omega
      obtain ⟨hcmp, stM, stN, h0Steps, h1Steps, hnextInv⟩ := hStep k hlt st hk
      have hepHdr : BvWgEpochStep prog hdrId p0Id st (setAllWavesScc st true) := by
        have hstep := wgEpochStep_of_readOnly (prog := prog) (pc := hdrId) (nextPc := p0Id) (st := st)
          (fun w => { waveView st w with scc := true })
          (fun w => by
            have hcmpW := hcmp w
            have hexHdr : execBvBlockInstrs hdrBlk.instrs (waveView st w) =
                ({ waveView st w with scc := true }, some p0Id) := by
              simp [hhdrIns, execBvBlockInstrs, execBvInstr, hcmpW]
            exact BvCfgSteps.step hhdr hexHdr (BvCfgSteps.refl _ _))
          (fun _ => rfl) (fun _ => rfl)
        simpa [setAllWavesScc, privOfWaveState] using hstep
      have hepLatch : BvWgEpochStep prog latchId hdrId stN (bumpAllWavesIter stN iter) := by
        have hstep := wgEpochStep_of_readOnly (prog := prog) (pc := latchId) (nextPc := hdrId) (st := stN)
          (fun w => execBvInstr (.sAddImm1U32 iter iter) (waveView stN w))
          (fun w => by
            have hexLatch : execBvBlockInstrs latchBlk.instrs (waveView stN w) =
                (execBvInstr (.sAddImm1U32 iter iter) (waveView stN w), some hdrId) := by
              simp [hlatchIns, execBvBlockInstrs]
            exact BvCfgSteps.step hlatch hexLatch (BvCfgSteps.refl _ _))
          (fun _ => rfl) (fun _ => rfl)
        simpa [bumpAllWavesIter, privOfWaveState, execBvInstr] using hstep
      obtain ⟨stOut, hInvOut, hRest⟩ := ih (k + 1) (bumpAllWavesIter stN iter) (by omega) hnextInv
      exact ⟨stOut, hInvOut,
        BvWgSteps.epoch hepHdr (h0Steps.trans (h1Steps.trans (BvWgSteps.epoch hepLatch hRest)))⟩

/-- Compositional schedule-universal workgroup rule for `pingPong` with uniform scalar loop
bounds across all waves in the workgroup. -/
theorem compileStmtAux_wg_steps_pingPong {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {iter lim : Nat} {halfTrips : GDimExpr} {prolog phase0 phase1 epilog : GStmt}
    (hm : BvProgBlocksMatch prog base
      (compileStmtAux base exitId (.pingPong tag iter lim halfTrips prolog phase0 phase1 epilog)))
    (Inv : Nat → BvWorkgroupState NW W → Prop) (n : Nat) (st₀ : BvWorkgroupState NW W)
    (hProlog : RoofWgWP prog base (base + compileStmtLen prolog) prolog st₀ (Inv 0))
    (hStep : ∀ i < n, ∀ st, Inv i st →
      (∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim) ∧
      RoofWgWP prog (base + compileStmtLen prolog + 1)
        (base + compileStmtLen prolog + 1 + compileStmtLen phase0) phase0
        (setAllWavesScc st true) (fun stM =>
          RoofWgWP prog (base + compileStmtLen prolog + 1 + compileStmtLen phase0)
            (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1)
            phase1 stM (fun stN => Inv (i + 1) (bumpAllWavesIter stN iter))))
    (hDone : ∀ st, Inv n st → ∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim)
    {P : BvWorkgroupState NW W → Prop}
    (hEpilog : ∀ stN, Inv n stN →
      RoofWgWP prog
        (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1 + 1)
        exitId epilog (setAllWavesScc stN false) P) :
    ∃ stF, BvWgSteps prog base st₀ exitId stF ∧ P stF := by
  let hdrId := base + compileStmtLen prolog
  let p0Id := hdrId + 1
  let p1Id := p0Id + compileStmtLen phase0
  let latchId := p1Id + compileStmtLen phase1
  let epiId := latchId + 1
  let blkPr := compileStmtAux base hdrId prolog
  let blk0 := compileStmtAux p0Id p1Id phase0
  let blk1 := compileStmtAux p1Id latchId phase1
  let blkEp := compileStmtAux epiId exitId epilog
  have hlenPr : blkPr.length = compileStmtLen prolog := compileStmtAux_length prolog _ _
  have hlen0 : blk0.length = compileStmtLen phase0 := compileStmtAux_length phase0 _ _
  have hlen1 : blk1.length = compileStmtLen phase1 := compileStmtAux_length phase1 _ _
  let hdrBlk : Cdna3Block :=
    { id := hdrId, label := s!"BB_{hdrId}_pp_hdr_{tag}",
      instrs := [.sCmpLtU32 iter lim, .sCbranchScc1 p0Id, .sBranch epiId],
      succs := [p0Id, epiId] }
  let latchBlk : Cdna3Block :=
    { id := latchId, label := s!"BB_{latchId}_pp_latch_{tag}",
      instrs := [.sAddImm1U32 iter iter, .sBranch hdrId],
      succs := [hdrId] }
  have hm' : BvProgBlocksMatch prog base
      (blkPr ++ ([hdrBlk] ++ (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp))))) := by
    simpa [hdrId, p0Id, p1Id, latchId, epiId, blkPr, blk0, blk1, blkEp,
           hdrBlk, latchBlk, compileStmtAux, List.append_assoc] using hm
  have hmPr := hm'.append_left
  have hmRest1 : BvProgBlocksMatch prog hdrId ([hdrBlk] ++ (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp)))) := by
    simpa [hdrId, hlenPr] using hm'.append_right
  have hmRest2 : BvProgBlocksMatch prog p0Id (blk0 ++ (blk1 ++ ([latchBlk] ++ blkEp))) := by
    simpa [p0Id, hdrId] using hmRest1.tail
  have hm0 := hmRest2.append_left
  have hmRest3 : BvProgBlocksMatch prog p1Id (blk1 ++ ([latchBlk] ++ blkEp)) := by
    simpa [p1Id, p0Id, hlen0] using hmRest2.append_right
  have hm1 := hmRest3.append_left
  have hmRest4 : BvProgBlocksMatch prog latchId ([latchBlk] ++ blkEp) := by
    simpa [latchId, p1Id, hlen1] using hmRest3.append_right
  have hmEp : BvProgBlocksMatch prog epiId blkEp := by
    simpa [epiId, latchId] using hmRest4.tail
  obtain ⟨stPr, hPrSteps, hInv0⟩ := hProlog hmPr
  have hStep' : ∀ i < n, ∀ st, Inv i st →
      (∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim) ∧
      ∃ stM stN,
        BvWgSteps prog p0Id (setAllWavesScc st true) p1Id stM ∧
        BvWgSteps prog p1Id stM latchId stN ∧
        Inv (i + 1) (bumpAllWavesIter stN iter) := by
    intro i hi st hinv
    obtain ⟨hlt, hwp0⟩ := hStep i hi st hinv
    obtain ⟨stM, h0, hwp1⟩ := hwp0 hm0
    obtain ⟨stN, h1, hinv1⟩ := hwp1 hm1
    exact ⟨hlt, stM, stN, h0, h1, hinv1⟩
  obtain ⟨stN, hInvN, hLoopSteps⟩ :=
    wgPingPong_loop_rem hdrBlk latchBlk hmRest1.head rfl hmRest4.head rfl Inv n hStep' hDone n 0 stPr (Nat.zero_add n) hInv0
  obtain ⟨stF, hEpSteps, hp⟩ := hEpilog stN hInvN hmEp
  exact ⟨stF, hPrSteps.trans (hLoopSteps.trans hEpSteps), hp⟩

theorem roofWgWP_pingPong {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {iter lim : Nat} {halfTrips : GDimExpr} {prolog phase0 phase1 epilog : GStmt}
    (Inv : Nat → BvWorkgroupState NW W → Prop) (n : Nat) (st₀ : BvWorkgroupState NW W)
    (hProlog : RoofWgWP prog base (base + compileStmtLen prolog) prolog st₀ (Inv 0))
    (hStep : ∀ i < n, ∀ st, Inv i st →
      (∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim) ∧
      RoofWgWP prog (base + compileStmtLen prolog + 1)
        (base + compileStmtLen prolog + 1 + compileStmtLen phase0) phase0
        (setAllWavesScc st true) (fun stM =>
          RoofWgWP prog (base + compileStmtLen prolog + 1 + compileStmtLen phase0)
            (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1)
            phase1 stM (fun stN => Inv (i + 1) (bumpAllWavesIter stN iter))))
    (hDone : ∀ st, Inv n st → ∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim)
    {P : BvWorkgroupState NW W → Prop}
    (hEpilog : ∀ stN, Inv n stN →
      RoofWgWP prog
        (base + compileStmtLen prolog + 1 + compileStmtLen phase0 + compileStmtLen phase1 + 1)
        exitId epilog (setAllWavesScc stN false) P) :
    RoofWgWP prog base exitId (.pingPong tag iter lim halfTrips prolog phase0 phase1 epilog) st₀ P :=
  fun hm => compileStmtAux_wg_steps_pingPong hm Inv n st₀ hProlog hStep hDone hEpilog

private theorem wgForRange_loop_rem {NW W : Nat} {prog : Cdna3Program}
    {hdrId bodyId latchId exitId iter lim : Nat}
    (hdrBlk latchBlk : Cdna3Block)
    (hhdr : prog.blocks[hdrId]? = some hdrBlk)
    (hhdrIns : hdrBlk.instrs = [.sCmpLtU32 iter lim, .sCbranchScc1 bodyId, .sBranch exitId])
    (hlatch : prog.blocks[latchId]? = some latchBlk)
    (hlatchIns : latchBlk.instrs = [.sAddImm1U32 iter iter, .sBranch hdrId])
    (Inv : Nat → BvWorkgroupState NW W → Prop) (n : Nat)
    (hStep : ∀ i < n, ∀ st, Inv i st →
      (∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim) ∧
      ∃ st', BvWgSteps prog bodyId (setAllWavesScc st true) latchId st' ∧
             Inv (i + 1) (bumpAllWavesIter st' iter))
    (hDone : ∀ st, Inv n st → ∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim) :
    ∀ rem k st, k + rem = n → Inv k st →
      ∃ stN, Inv n stN ∧ BvWgSteps prog hdrId st exitId (setAllWavesScc stN false) := by
  intro rem
  induction rem with
  | zero =>
      intro k st hkr hk
      have hkn : k = n := by omega
      subst hkn
      have hge := hDone st hk
      have hep : BvWgEpochStep prog hdrId exitId st (setAllWavesScc st false) := by
        have hstep := wgEpochStep_of_readOnly (prog := prog) (pc := hdrId) (nextPc := exitId) (st := st)
          (fun w => { waveView st w with scc := false })
          (fun w => by
            have hgeW := hge w
            have hex : execBvBlockInstrs hdrBlk.instrs (waveView st w) =
                ({ waveView st w with scc := false }, some exitId) := by
              simp [hhdrIns, execBvBlockInstrs, execBvInstr, hgeW]
            exact BvCfgSteps.step hhdr hex (BvCfgSteps.refl _ _))
          (fun _ => rfl) (fun _ => rfl)
        simpa [setAllWavesScc, privOfWaveState] using hstep
      exact ⟨st, hk, BvWgSteps.epoch hep (BvWgSteps.refl _ _)⟩
  | succ r ih =>
      intro k st hkr hk
      have hlt : k < n := by omega
      obtain ⟨hcmp, st', hbodySteps, hnextInv⟩ := hStep k hlt st hk
      have hepHdr : BvWgEpochStep prog hdrId bodyId st (setAllWavesScc st true) := by
        have hstep := wgEpochStep_of_readOnly (prog := prog) (pc := hdrId) (nextPc := bodyId) (st := st)
          (fun w => { waveView st w with scc := true })
          (fun w => by
            have hcmpW := hcmp w
            have hexHdr : execBvBlockInstrs hdrBlk.instrs (waveView st w) =
                ({ waveView st w with scc := true }, some bodyId) := by
              simp [hhdrIns, execBvBlockInstrs, execBvInstr, hcmpW]
            exact BvCfgSteps.step hhdr hexHdr (BvCfgSteps.refl _ _))
          (fun _ => rfl) (fun _ => rfl)
        simpa [setAllWavesScc, privOfWaveState] using hstep
      have hepLatch : BvWgEpochStep prog latchId hdrId st' (bumpAllWavesIter st' iter) := by
        have hstep := wgEpochStep_of_readOnly (prog := prog) (pc := latchId) (nextPc := hdrId) (st := st')
          (fun w => execBvInstr (.sAddImm1U32 iter iter) (waveView st' w))
          (fun w => by
            have hexLatch : execBvBlockInstrs latchBlk.instrs (waveView st' w) =
                (execBvInstr (.sAddImm1U32 iter iter) (waveView st' w), some hdrId) := by
              simp [hlatchIns, execBvBlockInstrs]
            exact BvCfgSteps.step hlatch hexLatch (BvCfgSteps.refl _ _))
          (fun _ => rfl) (fun _ => rfl)
        simpa [bumpAllWavesIter, privOfWaveState, execBvInstr] using hstep
      obtain ⟨stN, hInvN, hRest⟩ := ih (k + 1) (bumpAllWavesIter st' iter) (by omega) hnextInv
      exact ⟨stN, hInvN,
        BvWgSteps.epoch hepHdr (hbodySteps.trans (BvWgSteps.epoch hepLatch hRest))⟩

/-- Compositional schedule-universal workgroup rule for `forRange` with uniform scalar loop
bounds across all waves in the workgroup. -/
theorem compileStmtAux_wg_steps_forRange {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {iter lim : Nat} {trips : GDimExpr} {body : GStmt}
    (hm : BvProgBlocksMatch prog base
      (compileStmtAux base exitId (.forRange tag iter lim trips body)))
    (Inv : Nat → BvWorkgroupState NW W → Prop) (n : Nat) (st₀ : BvWorkgroupState NW W)
    (hInit : Inv 0 st₀)
    (hStep : ∀ i < n, ∀ st, Inv i st →
      (∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim) ∧
      RoofWgWP prog (base + 1) (base + 1 + compileStmtLen body) body
        (setAllWavesScc st true) (fun st' => Inv (i + 1) (bumpAllWavesIter st' iter)))
    (hDone : ∀ st, Inv n st → ∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim) :
    ∃ stN, Inv n stN ∧ BvWgSteps prog base st₀ exitId (setAllWavesScc stN false) := by
  simp only [compileStmtAux] at hm
  have hmTail := hm.tail
  have hmBody := hmTail.append_left
  have hmLatch := hmTail.append_right
  rw [compileStmtAux_length] at hmLatch
  refine wgForRange_loop_rem
    { id := base, label := s!"BB_{base}_loop_{tag}",
      instrs := [.sCmpLtU32 iter lim, .sCbranchScc1 (base + 1), .sBranch exitId],
      succs := [base + 1, exitId] }
    { id := base + 1 + compileStmtLen body,
      label := s!"BB_{base + 1 + compileStmtLen body}_latch_{tag}",
      instrs := [.sAddImm1U32 iter iter, .sBranch base],
      succs := [base] }
    hm.head rfl hmLatch.head rfl Inv n
    (fun i hi st hinv => by
      obtain ⟨hlt, hwp⟩ := hStep i hi st hinv
      obtain ⟨st', hsteps, hinv1⟩ := hwp hmBody
      exact ⟨hlt, st', hsteps, hinv1⟩)
    hDone n 0 st₀ (Nat.zero_add n) hInit

theorem roofWgWP_forRange {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {iter lim : Nat} {trips : GDimExpr} {body : GStmt}
    (Inv : Nat → BvWorkgroupState NW W → Prop) (n : Nat) (st₀ : BvWorkgroupState NW W)
    (hInit : Inv 0 st₀)
    (hStep : ∀ i < n, ∀ st, Inv i st →
      (∀ w : Fin NW, (st.waves w).sgprs iter < (st.waves w).sgprs lim) ∧
      RoofWgWP prog (base + 1) (base + 1 + compileStmtLen body) body
        (setAllWavesScc st true) (fun st' => Inv (i + 1) (bumpAllWavesIter st' iter)))
    (hDone : ∀ st, Inv n st → ∀ w : Fin NW, ¬ (st.waves w).sgprs iter < (st.waves w).sgprs lim)
    {P : BvWorkgroupState NW W → Prop}
    (hPost : ∀ stN, Inv n stN → P (setAllWavesScc stN false)) :
    RoofWgWP prog base exitId (.forRange tag iter lim trips body) st₀ P := by
  intro hm
  obtain ⟨stN, hinv, hsteps⟩ :=
    compileStmtAux_wg_steps_forRange hm Inv n st₀ hInit hStep hDone
  exact ⟨setAllWavesScc stN false, hsteps, hPost stN hinv⟩

theorem compileStmtAux_wg_steps_ifScalar_true {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st₀ : BvWorkgroupState NW W}
    {P : BvWorkgroupState NW W → Prop}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.ifScalar tag cond t e)))
    (hcond : ∀ w : Fin NW, (st₀.waves w).sgprs cond ≠ 0#32)
    (ht : RoofWgWP prog (base + 1) exitId t (setAllWavesScc st₀ true) P) :
    ∃ stF, BvWgSteps prog base st₀ exitId stF ∧ P stF := by
  simp only [compileStmtAux] at hm
  have hmHdr := hm.head
  have hmT := hm.tail.append_left
  have hep : BvWgEpochStep prog base (base + 1) st₀ (setAllWavesScc st₀ true) := by
    have hstep := wgEpochStep_of_readOnly (prog := prog) (pc := base) (nextPc := base + 1) (st := st₀)
      (fun w => { waveView st₀ w with scc := true })
      (fun w => by
        have hcw := hcond w
        have hex : execBvBlockInstrs [.sCmpLgZeroU32 cond, .sCbranchScc1 (base + 1),
            .sBranch (base + 1 + compileStmtLen t)] (waveView st₀ w) =
            ({ waveView st₀ w with scc := true }, some (base + 1)) := by
          simp [execBvBlockInstrs, execBvInstr, hcw]
        exact BvCfgSteps.step hmHdr hex (BvCfgSteps.refl _ _))
      (fun _ => rfl) (fun _ => rfl)
    simpa [setAllWavesScc, privOfWaveState] using hstep
  obtain ⟨stF, hstepsT, hp⟩ := ht hmT
  exact ⟨stF, BvWgSteps.epoch hep hstepsT, hp⟩

theorem compileStmtAux_wg_steps_ifScalar_false {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st₀ : BvWorkgroupState NW W}
    {P : BvWorkgroupState NW W → Prop}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.ifScalar tag cond t e)))
    (hcond : ∀ w : Fin NW, (st₀.waves w).sgprs cond = 0#32)
    (he : RoofWgWP prog (base + 1 + compileStmtLen t) exitId e (setAllWavesScc st₀ false) P) :
    ∃ stF, BvWgSteps prog base st₀ exitId stF ∧ P stF := by
  simp only [compileStmtAux] at hm
  have hmHdr := hm.head
  have hmE := hm.tail.append_right
  rw [compileStmtAux_length] at hmE
  have hep : BvWgEpochStep prog base (base + 1 + compileStmtLen t) st₀ (setAllWavesScc st₀ false) := by
    have hstep := wgEpochStep_of_readOnly (prog := prog) (pc := base)
      (nextPc := base + 1 + compileStmtLen t) (st := st₀)
      (fun w => { waveView st₀ w with scc := false })
      (fun w => by
        have hcw := hcond w
        have hex : execBvBlockInstrs [.sCmpLgZeroU32 cond, .sCbranchScc1 (base + 1),
            .sBranch (base + 1 + compileStmtLen t)] (waveView st₀ w) =
            ({ waveView st₀ w with scc := false }, some (base + 1 + compileStmtLen t)) := by
          simp [execBvBlockInstrs, execBvInstr, hcw]
        exact BvCfgSteps.step hmHdr hex (BvCfgSteps.refl _ _))
      (fun _ => rfl) (fun _ => rfl)
    simpa [setAllWavesScc, privOfWaveState] using hstep
  obtain ⟨stF, hstepsE, hp⟩ := he hmE
  exact ⟨stF, BvWgSteps.epoch hep hstepsE, hp⟩

theorem roofWgWP_ifScalar_true {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (hcond : ∀ w : Fin NW, (st.waves w).sgprs cond ≠ 0#32)
    (ht : RoofWgWP prog (base + 1) exitId t (setAllWavesScc st true) Q) :
    RoofWgWP prog base exitId (.ifScalar tag cond t e) st Q :=
  fun hm => compileStmtAux_wg_steps_ifScalar_true hm hcond ht

theorem roofWgWP_ifScalar_false {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (hcond : ∀ w : Fin NW, (st.waves w).sgprs cond = 0#32)
    (he : RoofWgWP prog (base + 1 + compileStmtLen t) exitId e (setAllWavesScc st false) Q) :
    RoofWgWP prog base exitId (.ifScalar tag cond t e) st Q :=
  fun hm => compileStmtAux_wg_steps_ifScalar_false hm hcond he

theorem roofWgWP_ifScalar {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (hUnif : (∀ w : Fin NW, (st.waves w).sgprs cond ≠ 0#32) ∨
             (∀ w : Fin NW, (st.waves w).sgprs cond = 0#32))
    (hThen : (∀ w : Fin NW, (st.waves w).sgprs cond ≠ 0#32) →
      RoofWgWP prog (base + 1) exitId t (setAllWavesScc st true) Q)
    (hElse : (∀ w : Fin NW, (st.waves w).sgprs cond = 0#32) →
      RoofWgWP prog (base + 1 + compileStmtLen t) exitId e (setAllWavesScc st false) Q) :
    RoofWgWP prog base exitId (.ifScalar tag cond t e) st Q := by
  rcases hUnif with hT | hF
  · exact roofWgWP_ifScalar_true hT (hThen hT)
  · exact roofWgWP_ifScalar_false hF (hElse hF)

theorem compileStmtAux_wg_steps_predSplit_true {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st₀ : BvWorkgroupState NW W}
    {P : BvWorkgroupState NW W → Prop}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.predSplit tag cond t e)))
    (hcond : ∀ w : Fin NW, (st₀.waves w).sgprs cond ≠ 0#32)
    (ht : RoofWgWP prog (base + 1) exitId t (setAllWavesScc st₀ true) P) :
    ∃ stF, BvWgSteps prog base st₀ exitId stF ∧ P stF := by
  simp only [compileStmtAux] at hm
  have hmHdr := hm.head
  have hmT := hm.tail.append_left
  have hep : BvWgEpochStep prog base (base + 1) st₀ (setAllWavesScc st₀ true) := by
    have hstep := wgEpochStep_of_readOnly (prog := prog) (pc := base) (nextPc := base + 1) (st := st₀)
      (fun w => { waveView st₀ w with scc := true })
      (fun w => by
        have hcw := hcond w
        have hex : execBvBlockInstrs [.sCmpLgZeroU32 cond, .sCbranchScc1 (base + 1),
            .sBranch (base + 1 + compileStmtLen t)] (waveView st₀ w) =
            ({ waveView st₀ w with scc := true }, some (base + 1)) := by
          simp [execBvBlockInstrs, execBvInstr, hcw]
        exact BvCfgSteps.step hmHdr hex (BvCfgSteps.refl _ _))
      (fun _ => rfl) (fun _ => rfl)
    simpa [setAllWavesScc, privOfWaveState] using hstep
  obtain ⟨stF, hstepsT, hp⟩ := ht hmT
  exact ⟨stF, BvWgSteps.epoch hep hstepsT, hp⟩

theorem compileStmtAux_wg_steps_predSplit_false {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt} {st₀ : BvWorkgroupState NW W}
    {P : BvWorkgroupState NW W → Prop}
    (hm : BvProgBlocksMatch prog base (compileStmtAux base exitId (.predSplit tag cond t e)))
    (hcond : ∀ w : Fin NW, (st₀.waves w).sgprs cond = 0#32)
    (he : RoofWgWP prog (base + 1 + compileStmtLen t) exitId e (setAllWavesScc st₀ false) P) :
    ∃ stF, BvWgSteps prog base st₀ exitId stF ∧ P stF := by
  simp only [compileStmtAux] at hm
  have hmHdr := hm.head
  have hmE := hm.tail.append_right
  rw [compileStmtAux_length] at hmE
  have hep : BvWgEpochStep prog base (base + 1 + compileStmtLen t) st₀ (setAllWavesScc st₀ false) := by
    have hstep := wgEpochStep_of_readOnly (prog := prog) (pc := base)
      (nextPc := base + 1 + compileStmtLen t) (st := st₀)
      (fun w => { waveView st₀ w with scc := false })
      (fun w => by
        have hcw := hcond w
        have hex : execBvBlockInstrs [.sCmpLgZeroU32 cond, .sCbranchScc1 (base + 1),
            .sBranch (base + 1 + compileStmtLen t)] (waveView st₀ w) =
            ({ waveView st₀ w with scc := false }, some (base + 1 + compileStmtLen t)) := by
          simp [execBvBlockInstrs, execBvInstr, hcw]
        exact BvCfgSteps.step hmHdr hex (BvCfgSteps.refl _ _))
      (fun _ => rfl) (fun _ => rfl)
    simpa [setAllWavesScc, privOfWaveState] using hstep
  obtain ⟨stF, hstepsE, hp⟩ := he hmE
  exact ⟨stF, BvWgSteps.epoch hep hstepsE, hp⟩

theorem roofWgWP_predSplit_true {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (hcond : ∀ w : Fin NW, (st.waves w).sgprs cond ≠ 0#32)
    (ht : RoofWgWP prog (base + 1) exitId t (setAllWavesScc st true) Q) :
    RoofWgWP prog base exitId (.predSplit tag cond t e) st Q :=
  fun hm => compileStmtAux_wg_steps_predSplit_true hm hcond ht

theorem roofWgWP_predSplit_false {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (hcond : ∀ w : Fin NW, (st.waves w).sgprs cond = 0#32)
    (he : RoofWgWP prog (base + 1 + compileStmtLen t) exitId e (setAllWavesScc st false) Q) :
    RoofWgWP prog base exitId (.predSplit tag cond t e) st Q :=
  fun hm => compileStmtAux_wg_steps_predSplit_false hm hcond he

theorem roofWgWP_predSplit {NW W : Nat} {prog : Cdna3Program} {base exitId : Nat}
    {tag : String} {cond : Nat} {t e : GStmt}
    {st : BvWorkgroupState NW W} {Q : BvWorkgroupState NW W → Prop}
    (hUnif : (∀ w : Fin NW, (st.waves w).sgprs cond ≠ 0#32) ∨
             (∀ w : Fin NW, (st.waves w).sgprs cond = 0#32))
    (hThen : (∀ w : Fin NW, (st.waves w).sgprs cond ≠ 0#32) →
      RoofWgWP prog (base + 1) exitId t (setAllWavesScc st true) Q)
    (hElse : (∀ w : Fin NW, (st.waves w).sgprs cond = 0#32) →
      RoofWgWP prog (base + 1 + compileStmtLen t) exitId e (setAllWavesScc st false) Q) :
    RoofWgWP prog base exitId (.predSplit tag cond t e) st Q := by
  rcases hUnif with hT | hF
  · exact roofWgWP_predSplit_true hT (hThen hT)
  · exact roofWgWP_predSplit_false hF (hElse hF)

-- ---------------------------------------------------------------------------
-- Executable Multi-Wave Schedule-Parameterized Simulator + Soundness
-- ---------------------------------------------------------------------------

/-- Schedule-specific lockstep block-to-block workgroup execution. -/
inductive BvWgSchedSteps {NW W : Nat} (prog : Cdna3Program) (sched : List (Fin NW)) :
    Nat → BvWorkgroupState NW W → Nat → BvWorkgroupState NW W → Prop where
  | refl (pc : Nat) (st : BvWorkgroupState NW W) :
      BvWgSchedSteps prog sched pc st pc st
  | step {pc nextPc target : Nat} {st st₁ st₂ : BvWorkgroupState NW W} {blk : Cdna3Block} :
      prog.blocks[pc]? = some blk →
      BvWgEpochRun prog pc nextPc sched st st₁ →
      BvWgSchedSteps prog sched nextPc st₁ target st₂ →
      BvWgSchedSteps prog sched pc st target st₂

/-- Exit block completion trace across wave schedule `sched`. -/
inductive BvWgEpochEnd {NW W : Nat} (blk : Cdna3Block) :
    List (Fin NW) → BvWorkgroupState NW W → BvWorkgroupState NW W → Prop where
  | nil (st : BvWorkgroupState NW W) :
      BvWgEpochEnd blk [] st st
  | cons {w : Fin NW} {rest : List (Fin NW)} {st st' : BvWorkgroupState NW W} {ws' : BvWaveState W} :
      execBvBlockInstrs blk.instrs (waveView st w) = (ws', none) →
      BvWgEpochEnd blk rest (applyWaveResult st w ws') st' →
      BvWgEpochEnd blk (w :: rest) st st'

/-- Schedule-specific complete multi-wave execution to an `s_endpgm` block. -/
def BvWgSchedExec {NW W : Nat} (prog : Cdna3Program) (sched : List (Fin NW))
    (st₀ stF : BvWorkgroupState NW W) : Prop :=
  ∃ termPc exitBlk stTerm,
    BvWgSchedSteps prog sched 0 st₀ termPc stTerm ∧
    prog.blocks[termPc]? = some exitBlk ∧
    BvWgEpochEnd exitBlk sched stTerm stF

/-- Step every wave in `sched` through basic block `blk`, succeeding iff every wave takes the exact
same CFG edge `nextPc?` (either uniform branch target `some npc` or uniform exit `none`). -/
def runWaveBlockSched {NW W : Nat} (blk : Cdna3Block) :
    List (Fin NW) → BvWorkgroupState NW W → Option (Option Nat) →
      Option (BvWorkgroupState NW W × Option Nat)
  | [], st, some target? => some (st, target?)
  | [], _, none => none
  | w :: rest, st, target? =>
      let (ws', next?) := execBvBlockInstrs blk.instrs (waveView st w)
      let st' := applyWaveResult st w ws'
      match target? with
      | none => runWaveBlockSched blk rest st' (some next?)
      | some prevNext? =>
          if next? = prevNext? then
            runWaveBlockSched blk rest st' (some prevNext?)
          else
            none

/-- Bounded-fuel multi-wave CFG simulator running schedule `sched` synchronously across blocks. -/
def runBvWorkgroupProgramAux {NW W : Nat} (prog : Cdna3Program) (sched : List (Fin NW)) :
    Nat → Nat → BvWorkgroupState NW W → Option (BvWorkgroupState NW W)
  | 0, _, _ => none
  | fuel + 1, pc, st =>
      match prog.blocks[pc]? with
      | none => none
      | some blk =>
          match runWaveBlockSched blk sched st none with
          | some (st', some nextPc) => runBvWorkgroupProgramAux prog sched fuel nextPc st'
          | some (st', none) => some st'
          | none => none

/-- Execute a compiled `Cdna3Program` over `NW` waves of width `W` along schedule `sched`. -/
def runBvWorkgroupProgram {NW W : Nat} (prog : Cdna3Program) (fuel : Nat)
    (sched : List (Fin NW)) (st₀ : BvWorkgroupState NW W) :
    Option (BvWorkgroupState NW W) :=
  runBvWorkgroupProgramAux prog sched fuel 0 st₀

private theorem runWaveBlockSched_step_sound {NW W : Nat} {prog : Cdna3Program}
    {pc npc : Nat} {blk : Cdna3Block} (hblk : prog.blocks[pc]? = some blk) :
    ∀ (rem : List (Fin NW)) (st st' : BvWorkgroupState NW W) (t? : Option (Option Nat)),
      runWaveBlockSched blk rem st t? = some (st', some npc) →
      BvWgEpochRun prog pc npc rem st st' := by
  intro rem
  induction rem with
  | nil =>
      intro st st' t? h
      cases t? with
      | none => simp [runWaveBlockSched] at h
      | some target? =>
          simp only [runWaveBlockSched, Option.some.injEq, Prod.mk.injEq] at h
          rcases h with ⟨rfl, rfl⟩
          exact BvWgEpochRun.nil _
  | cons w rest ih =>
      intro st st' t? h
      dsimp only [runWaveBlockSched] at h
      cases t? with
      | none =>
          dsimp only at h
          have h1 := ih (applyWaveResult st w (execBvBlockInstrs blk.instrs (waveView st w)).1)
            st' (some (execBvBlockInstrs blk.instrs (waveView st w)).2) h
          have hn : (execBvBlockInstrs blk.instrs (waveView st w)).2 = some npc := by
            clear h1
            -- recover exact target returned by runWaveBlockSched with initial `some tgt`
            suffices ∀ (xs : List (Fin NW)) (s s' : BvWorkgroupState NW W) (tx : Option Nat),
                runWaveBlockSched blk xs s (some tx) = some (s', some npc) → tx = some npc from
              this rest _ st' _ h
            intro xs
            induction xs with
            | nil =>
                intro s s' tx h0
                simp [runWaveBlockSched] at h0
                exact h0.2
            | cons u us ihu =>
                intro s s' tx h0
                dsimp only [runWaveBlockSched] at h0
                split at h0
                · exact ihu _ s' tx h0
                · cases h0
          have hex : execBvBlockInstrs blk.instrs (waveView st w) =
              ((execBvBlockInstrs blk.instrs (waveView st w)).1, some npc) :=
            Prod.ext rfl hn
          exact BvWgEpochRun.cons (BvCfgSteps.step hblk hex (BvCfgSteps.refl _ _)) rfl h1
      | some prev =>
          dsimp only at h
          split at h
          · rename_i heq
            have h1 := ih _ st' (some prev) h
            have hprev : prev = some npc := by
              suffices ∀ (xs : List (Fin NW)) (s s' : BvWorkgroupState NW W) (tx : Option Nat),
                  runWaveBlockSched blk xs s (some tx) = some (s', some npc) → tx = some npc from
                this rest _ st' prev h
              intro xs
              induction xs with
              | nil =>
                  intro s s' tx h0
                  simp [runWaveBlockSched] at h0
                  exact h0.2
              | cons u us ihu =>
                  intro s s' tx h0
                  dsimp only [runWaveBlockSched] at h0
                  split at h0
                  · exact ihu _ s' tx h0
                  · cases h0
            subst hprev
            have hex : execBvBlockInstrs blk.instrs (waveView st w) =
                ((execBvBlockInstrs blk.instrs (waveView st w)).1, some npc) :=
              Prod.ext rfl heq
            exact BvWgEpochRun.cons (BvCfgSteps.step hblk hex (BvCfgSteps.refl _ _)) rfl h1
          · cases h

private theorem runWaveBlockSched_none_sound {NW W : Nat} (blk : Cdna3Block) :
    ∀ (rem : List (Fin NW)) (st st' : BvWorkgroupState NW W) (t? : Option (Option Nat)),
      runWaveBlockSched blk rem st t? = some (st', none) →
      BvWgEpochEnd blk rem st st' := by
  intro rem
  induction rem with
  | nil =>
      intro st st' t? h
      cases t? with
      | none => simp [runWaveBlockSched] at h
      | some target? =>
          simp only [runWaveBlockSched, Option.some.injEq, Prod.mk.injEq] at h
          rcases h with ⟨rfl, rfl⟩
          exact BvWgEpochEnd.nil _
  | cons w rest ih =>
      intro st st' t? h
      dsimp only [runWaveBlockSched] at h
      cases t? with
      | none =>
          dsimp only at h
          have h1 := ih (applyWaveResult st w (execBvBlockInstrs blk.instrs (waveView st w)).1)
            st' (some (execBvBlockInstrs blk.instrs (waveView st w)).2) h
          have hn : (execBvBlockInstrs blk.instrs (waveView st w)).2 = none := by
            suffices ∀ (xs : List (Fin NW)) (s s' : BvWorkgroupState NW W) (tx : Option Nat),
                runWaveBlockSched blk xs s (some tx) = some (s', none) → tx = none from
              this rest _ st' _ h
            intro xs
            induction xs with
            | nil => intro s s' tx h0; simp [runWaveBlockSched] at h0; exact h0.2
            | cons z zs ihz =>
                intro s s' tx h0
                dsimp only [runWaveBlockSched] at h0
                split at h0
                · exact ihz _ s' tx h0
                · cases h0
          have hex : execBvBlockInstrs blk.instrs (waveView st w) =
              ((execBvBlockInstrs blk.instrs (waveView st w)).1, none) :=
            Prod.ext rfl hn
          exact BvWgEpochEnd.cons hex h1
      | some prev =>
          dsimp only at h
          split at h
          · rename_i heq
            have h1 := ih _ st' (some prev) h
            have hprev : prev = none := by
              suffices ∀ (xs : List (Fin NW)) (s s' : BvWorkgroupState NW W) (tx : Option Nat),
                  runWaveBlockSched blk xs s (some tx) = some (s', none) → tx = none from
                this rest _ st' prev h
              intro xs
              induction xs with
              | nil => intro s s' tx h0; simp [runWaveBlockSched] at h0; exact h0.2
              | cons z zs ihz =>
                  intro s s' tx h0
                  dsimp only [runWaveBlockSched] at h0
                  split at h0
                  · exact ihz _ s' tx h0
                  · cases h0
            subst hprev
            have hex : execBvBlockInstrs blk.instrs (waveView st w) =
                ((execBvBlockInstrs blk.instrs (waveView st w)).1, none) :=
              Prod.ext rfl heq
            exact BvWgEpochEnd.cons hex h1
          · cases h

private theorem runBvWorkgroupProgramAux_sound {NW W : Nat} (prog : Cdna3Program)
    (sched : List (Fin NW)) (fuel pc : Nat) (st stF : BvWorkgroupState NW W)
    (h : runBvWorkgroupProgramAux prog sched fuel pc st = some stF) :
    ∃ termPc exitBlk stTerm,
      BvWgSchedSteps prog sched pc st termPc stTerm ∧
      prog.blocks[termPc]? = some exitBlk ∧
      BvWgEpochEnd exitBlk sched stTerm stF := by
  induction fuel generalizing pc st with
  | zero => simp [runBvWorkgroupProgramAux] at h
  | succ f ih =>
      unfold runBvWorkgroupProgramAux at h
      cases hblk : prog.blocks[pc]? with
      | none => simp [hblk] at h
      | some blk =>
          simp only [hblk] at h
          cases hrun : runWaveBlockSched blk sched st none with
          | none => simp [hrun] at h
          | some res =>
              simp only [hrun] at h
              rcases res with ⟨st', next?⟩
              cases next? with
              | none =>
                  simp only [Option.some.injEq] at h
                  subst h
                  exact ⟨pc, blk, st, BvWgSchedSteps.refl _ _, hblk,
                    runWaveBlockSched_none_sound blk sched st st' none hrun⟩
              | some npc =>
                  obtain ⟨tp, eb, stT, hrest, heb, hterm⟩ := ih npc st' h
                  have hep := runWaveBlockSched_step_sound hblk sched st st' none hrun
                  exact ⟨tp, eb, stT, BvWgSchedSteps.step hblk hep hrest, heb, hterm⟩

/-- Any terminating run of `runBvWorkgroupProgram` certifies a valid concrete schedule trace
`BvWgSchedExec prog sched st₀ stF`. -/
theorem runBvWorkgroupProgram_sound {NW W : Nat} (prog : Cdna3Program) (fuel : Nat)
    (sched : List (Fin NW)) (st₀ stF : BvWorkgroupState NW W)
    (h : runBvWorkgroupProgram prog fuel sched st₀ = some stF) :
    BvWgSchedExec prog sched st₀ stF :=
  runBvWorkgroupProgramAux_sound prog sched fuel 0 st₀ stF h

end OpLean.Lang
