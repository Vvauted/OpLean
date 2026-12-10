/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabCorrect

/-!
# Tile elaboration: grid-level correctness at the IR level (`OpLean.Tile.ElabGrid`)

`irGridRun` runs the elaborated kernel body on the blocks of the grid one after the other (row-major,
as `gridRun`), each block starting from the HBM left by the previous ones. **`elab_grid_correct`**:
for a well-typed program with `p.elab = some hk`, every launch satisfying the launch facts and every
IR launch representing it, the IR grid run succeeds, its final HBM holds every block's write log
of the tile semantics at the output addresses, and the launch HBM at every address no block writes.
The proof composes `elab_correct` over the blocks: the blocks' write sets are disjoint
(`GridDisjoint`, from D2's `grid_defined`), output addresses of distinct elements are distinct
(`addr4_inj`), and outputs never overlap inputs, so each block still sees the launch inputs
(`IRLaunch.of_agree`).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.Language OpLean.High OpLean.Compiler.IR

set_option linter.concreteInstances false

/-- Sequential IR execution of the elaborated kernel over a list of blocks. -/
def irGridRun [HwFp] (hk : HKernel) (NW : Nat) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (wgZ : Nat) : List (Nat × Nat) → (BitVec 64 → BitVec 32) → Option (BitVec 64 → BitVec 32)
  | [], hbm => some hbm
  | b :: bs, hbm => (hk.body.run hk NW (TState.init hk NW hbm ptrs u32s b.1 b.2 wgZ)).bind fun t =>
      irGridRun hk NW ptrs u32s wgZ bs t.hbm

theorem blocks_nodup (gx gy : Nat) : (blocks gx gy).Nodup := by
  unfold blocks
  rw [List.nodup_flatMap]
  refine ⟨fun y _ => (List.nodup_range).map (fun a b h => by simpa using h), ?_⟩
  refine List.Pairwise.imp (R := fun a b => a ≠ b) ?_ (List.nodup_range)
  intro a b hab x hx hx'
  simp only [List.mem_map, List.mem_range] at hx hx'
  obtain ⟨u, -, rfl⟩ := hx
  obtain ⟨u', -, hu⟩ := hx'
  simp only [Prod.mk.injEq] at hu
  exact hab hu.2.symm

variable {p : Prog} {lins : List Lin} {L : Launch} {sz : Nat → Nat} {ptrs : Nat → BitVec 64}
  {u32s : Nat → BitVec 32}

/-- Byte addresses of output elements are injective. -/
theorem addr4_inj {hbm0 : BitVec 64 → BitVec 32} (hI : IRLaunch p lins L sz hbm0 ptrs u32s)
    {b₁ n₁ b₂ n₂ : Nat}
    (h₁ : (∃ B, p.bufs[b₁]? = some B ∧ B.role = .output ∧ B.dt = .f32) ∧ n₁ < sz b₁)
    (h₂ : (∃ B, p.bufs[b₂]? = some B ∧ B.role = .output ∧ B.dt = .f32) ∧ n₂ < sz b₂)
    (heq : addr4 ptrs b₁ n₁ = addr4 ptrs b₂ n₂) : b₁ = b₂ ∧ n₁ = n₂ := by
  obtain ⟨⟨B₁, hB₁, -, hd₁⟩, hn₁⟩ := h₁
  obtain ⟨⟨B₂, hB₂, -, hd₂⟩, hn₂⟩ := h₂
  have o₁ := hI.noOvf b₁ B₁ hB₁
  have o₂ := hI.noOvf b₂ B₂ hB₂
  rw [hd₁, bytes_f32] at o₁
  rw [hd₂, bytes_f32] at o₂
  by_cases hb : b₁ = b₂
  · subst hb
    refine ⟨rfl, ?_⟩
    have := congrArg BitVec.toNat heq
    rw [addr4, addr4, addr_toNat _ _ (by omega), addr_toNat _ _ (by omega)] at this
    omega
  · exfalso
    have hd := hI.disj b₁ b₂ B₁ B₂ hb hB₁ hB₂
    rw [hd₁, hd₂, bytes_f32] at hd
    exact addr_ne _ _ _ _ (by omega) (by omega) (by omega) heq

/-- `IRLaunch` only constrains the HBM at input addresses: it transfers to every HBM agreeing with
the launch HBM outside the output elements. -/
theorem IRLaunch.of_agree {hbm0 hbm : BitVec 64 → BitVec 32} (hI : IRLaunch p lins L sz hbm0 ptrs u32s)
    (hag : ∀ a, (∀ b n, ((∃ B, p.bufs[b]? = some B ∧ B.role = .output ∧ B.dt = .f32) ∧ n < sz b) →
      addr4 ptrs b n ≠ a) → hbm a = hbm0 a) :
    IRLaunch p lins L sz hbm ptrs u32s where
  noOvf := hI.noOvf
  disj := hI.disj
  inF32 := fun b B n hB hr hd hn => by
    rw [hag _ (fun b' n' h' => in_ne_out hI hB hr (by rw [hd, bytes_f32]; omega) h')]
    exact hI.inF32 b B n hB hr hd hn
  inBf16 := fun b B j hB hr hd hj => by
    rw [hag _ (fun b' n' h' => in_ne_out hI hB hr (by rw [hd, bytes_bf16]; omega) h')]
    exact hI.inBf16 b B j hB hr hd hj
  views := hI.views
  params := hI.params
  scalars := hI.scalars

/-- **Grid-level correctness of the elaboration at the IR level.** -/
theorem elab_grid_correct [HwFp] (p : Prog) (hk : HKernel) (he : p.elab = some hk) (hW : WellTyped p)
    (L : Launch) (hL : LaunchPre p L) (sz : Nat → Nat) (hbm0 : BitVec 64 → BitVec 32)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (hI : IRLaunch p (collectLins p) L sz hbm0 ptrs u32s) (wgZ : Nat) :
    ∃ hbmF, irGridRun hk p.waves ptrs u32s wgZ (blocks (p.gridX.eval L.P) (p.gridY.eval L.P)) hbm0 =
        some hbmF ∧
      (∀ blk ∈ blocks (p.gridX.eval L.P) (p.gridY.eval L.P), ∀ st,
        blockRun hwModel p L blk.1 blk.2 = some st → ∀ b n w, st.out b n = some w →
          hbmF (addr4 ptrs b n) = w) ∧
      (∀ a, (∀ blk ∈ blocks (p.gridX.eval L.P) (p.gridY.eval L.P), ∀ st,
          blockRun hwModel p L blk.1 blk.2 = some st → ∀ b n, st.out b n ≠ none → addr4 ptrs b n ≠ a) →
        hbmF a = hbm0 a) := by
  have hdisj := (grid_defined hwModel p L hW hL).2
  generalize hB : blocks (p.gridX.eval L.P) (p.gridY.eval L.P) = Bs at hdisj ⊢
  have hBs : ∀ blk ∈ Bs, blk.1 < p.gridX.eval L.P ∧ blk.2 < p.gridY.eval L.P := by
    intro blk h; rw [← hB] at h; exact mem_blocks.1 h
  have hnd : Bs.Nodup := hB ▸ blocks_nodup _ _
  have hdisj' : ∀ b₁ ∈ Bs, ∀ b₂ ∈ Bs, b₁ ≠ b₂ → ∀ s₁ s₂, blockRun hwModel p L b₁.1 b₁.2 = some s₁ →
      blockRun hwModel p L b₂.1 b₂.2 = some s₂ → ∀ buf n, s₁.out buf n = none ∨ s₂.out buf n = none := by
    intro b₁ h₁ b₂ h₂ hne; rw [← hB] at h₁ h₂; exact hdisj b₁ h₁ b₂ h₂ hne
  clear hdisj hB
  have outOkAll : ∀ blk ∈ Bs, ∀ st, blockRun hwModel p L blk.1 blk.2 = some st → ∀ b n, st.out b n ≠ none →
      (∃ B, p.bufs[b]? = some B ∧ B.role = .output ∧ B.dt = .f32) ∧ n < sz b := by
    intro blk hm st hst b n hn
    obtain ⟨hx, hy⟩ := hBs blk hm
    obtain ⟨st1, _, hst1, -, -, -, hok1⟩ := elab_correct p hk he hW L hL blk.1 blk.2 hx hy sz hbm0 ptrs
      u32s hI wgZ
    rw [hst] at hst1; cases hst1
    exact hok1 b n hn
  suffices key : ∀ (bs : List (Nat × Nat)), (∀ blk ∈ bs, blk ∈ Bs) → bs.Nodup →
      ∀ hbm, IRLaunch p (collectLins p) L sz hbm ptrs u32s →
      ∃ hbmF, irGridRun hk p.waves ptrs u32s wgZ bs hbm = some hbmF ∧
        (∀ blk ∈ bs, ∀ st, blockRun hwModel p L blk.1 blk.2 = some st → ∀ b n w, st.out b n = some w →
          hbmF (addr4 ptrs b n) = w) ∧
        (∀ a, (∀ blk ∈ bs, ∀ st, blockRun hwModel p L blk.1 blk.2 = some st → ∀ b n, st.out b n ≠ none →
          addr4 ptrs b n ≠ a) → hbmF a = hbm a) by
    exact key Bs (fun _ h => h) hnd hbm0 hI
  intro bs
  induction bs with
  | nil => intro _ _ hbm _; exact ⟨hbm, rfl, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl⟩
  | cons blk bs ih =>
      intro hsub hnd' hbm hIh
      obtain ⟨hx, hy⟩ := hBs blk (hsub blk List.mem_cons_self)
      obtain ⟨st, t, hst, ht, hout, hfr, hok⟩ := elab_correct p hk he hW L hL blk.1 blk.2 hx hy sz hbm
        ptrs u32s hIh wgZ
      have hI' : IRLaunch p (collectLins p) L sz t.hbm ptrs u32s :=
        hIh.of_agree fun a ha => hfr a fun b n hn => ha b n (hok b n hn)
      have hnot : blk ∉ bs := (List.nodup_cons.1 hnd').1
      obtain ⟨hbmF, hrun, hval, hfrF⟩ := ih (fun b h => hsub b (List.mem_cons_of_mem _ h))
        (List.nodup_cons.1 hnd').2 t.hbm hI'
      refine ⟨hbmF, by simp only [irGridRun, ht, Option.bind_some, hrun], ?_, ?_⟩
      · intro blk' hmem st' hst' b n w hw
        rcases List.mem_cons.1 hmem with rfl | hmem
        · rw [hst] at hst'; cases hst'
          rw [hfrF _ (fun blk'' hm'' st'' hst'' b'' n'' hn'' heq => ?_)]
          · exact hout b n w hw
          · have hne : blk' ≠ blk'' := fun h => hnot (h ▸ hm'')
            have hw' : st.out b n ≠ none := by rw [hw]; simp
            obtain ⟨rfl, rfl⟩ := addr4_inj hI (outOkAll blk'' (hsub blk'' (List.mem_cons_of_mem _ hm'')) st'' hst'' b'' n'' hn'') (hok b n hw') heq
            rcases hdisj' blk' (hsub blk' List.mem_cons_self) blk'' (hsub blk'' (List.mem_cons_of_mem _ hm''))
              hne st st'' hst hst'' b'' n'' with h | h
            · exact hw' h
            · exact hn'' h
        · exact hval blk' hmem st' hst' b n w hw
      · intro a ha
        rw [hfrF a (fun blk' hm st' hst' b n hn => ha blk' (List.mem_cons_of_mem _ hm) st' hst' b n hn)]
        exact hfr a (fun b n hn => ha blk List.mem_cons_self st hst b n hn)

end OpLean.TileLang
