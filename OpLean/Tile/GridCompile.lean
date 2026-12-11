/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.GateStruct
public import OpLean.Grid.GridCatalog

/-!
# The tile compiler at grid level (`OpLean.Tile.GridCompile`)

D4, task 3: **`Prog.compile_grid_sound`** lifts the per-workgroup end-to-end theorem
`Prog.compile_sound` to every complete *concurrent* execution of the whole grid (`InflightGridExec`:
any interleaving of the in-flight steps of all workgroups of the `gx × gy` grid over one shared
HBM): every block's tile-semantics output is in HBM at the end, every other address is unchanged.

Ingredients (composition of `vkGrid_sound`, i.e. `inflightGrid_sound_of_confined` + pointer
provenance, with the per-workgroup theorem):
* **per-workgroup functional theorem for every admissible initial HBM** (`hFunc` / `hFrame` of the
  grid theorem): `Prog.compile_sound` at the IR launch whose HBM `h` agrees with the real one outside
  the output windows. The IR launch relation `IRLaunch` only constrains `h` at the *input* elements,
  which lie in the input windows (`IRLaunch.congr_inputs`), hence the theorem applies to every such
  `h` — this is where the typing fact "inputs are read-only, outputs never read" enters;
* **disjoint output tiles** (`hDisj`): from the typing (`grid_defined`: no two blocks write the same
  element, `ownedBy_disjoint`), the output contract of the elaboration (`elab_correct`: written
  elements are `f32` output elements inside their buffer) and the disjoint buffer placement of the
  launch (`IRLaunch.disj`): distinct elements have distinct addresses;
* **footprint confinement** of every reachable in-flight state (`hConf`): pointer provenance of the
  emitted binary (`ptrProvCheck` w.r.t. the buffer roles of the program, `tileProvSpec`, a linear
  scan of the binary; the only per-kernel evaluation of this file) and the host placement
  hypothesis `WindowsSeparated` (input windows disjoint from output windows).

`gemm128_grid_sound`: instance for the elaborated GEMM (`relu` epilogue) against
`Tensor.gemm .relu` on every element of every block tile.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language
open OpLean.Grid

set_option linter.concreteInstances false

/-! ## Pointer-provenance specification from the buffer roles -/

/-- Buffers of a given role. -/
def Prog.bufsOf (p : Prog) (r : Role) : List Nat :=
  (List.range p.bufs.length).filter fun b => (p.bufs.getD b default).role = r

/-- Pointer pairs of the elaborated kernel: buffer `b` is loaded into `s[physPtrSaddr b : +1]` from
kernel-argument offset `8 b`; input buffers are read, output buffers written. -/
def tileProvSpec (p : Prog) (preLen : Nat) : PtrProvSpec where
  inPairs := (p.bufsOf .input).map fun b => (physPtrSaddr b, 8 * b)
  outPairs := (p.bufsOf .output).map fun b => (physPtrSaddr b, 8 * b)
  preLen := preLen

theorem mem_bufsOf {p : Prog} {r : Role} {b : Nat} {B : GBuf} (hb : p.bufs[b]? = some B) (hr : B.role = r) :
    b ∈ p.bufsOf r := by
  have hlt := (List.getElem?_eq_some_iff.1 hb).1
  simp only [Prog.bufsOf, List.mem_filter, List.mem_range, decide_eq_true_eq]
  refine ⟨hlt, ?_⟩
  rw [List.getD_eq_getElem?_getD, hb, Option.getD_some, hr]

/-! ## The IR launch only constrains the input elements -/

/-- Input element addresses of an IR launch. -/
def InputAddr (p : Prog) (sz : Nat → Nat) (ptrs : Nat → BitVec 64) (a : BitVec 64) : Prop :=
  ∃ b B n, p.bufs[b]? = some B ∧ B.role = .input ∧ 4 * n < B.dt.bytes * sz b ∧
    a = ptrs b + BitVec.ofNat 64 (4 * n)

theorem IRLaunch.congr_inputs {p : Prog} {lins : List Lin} {L : Launch} {sz : Nat → Nat}
    {h h' : BitVec 64 → BitVec 32} {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32}
    (hI : IRLaunch p lins L sz h ptrs u32s) (hag : ∀ a, InputAddr p sz ptrs a → h' a = h a) :
    IRLaunch p lins L sz h' ptrs u32s where
  noOvf := hI.noOvf
  disj := hI.disj
  inF32 := fun b B n hb hr hd hn => by
    rw [hag _ ⟨b, B, n, hb, hr, by simp [hd, DType.bytes, DType.bits]; omega, rfl⟩]
    exact hI.inF32 b B n hb hr hd hn
  inBf16 := fun b B j hb hr hd hj => by
    rw [hag _ ⟨b, B, j, hb, hr, by simp [hd, DType.bytes, DType.bits]; omega, rfl⟩]
    exact hI.inBf16 b B j hb hr hd hj
  views := hI.views
  params := hI.params
  scalars := hI.scalars

/-! ## Distinct output elements have distinct addresses -/

theorem addr4_inj_launch {p : Prog} {lins : List Lin} {L : Launch} {sz : Nat → Nat}
    {h : BitVec 64 → BitVec 32} {ptrs : Nat → BitVec 64} {u32s : Nat → BitVec 32}
    (hI : IRLaunch p lins L sz h ptrs u32s) {b₁ b₂ n₁ n₂ : Nat} {B₁ B₂ : GBuf}
    (h₁ : p.bufs[b₁]? = some B₁) (h₂ : p.bufs[b₂]? = some B₂) (hd₁ : B₁.dt = .f32) (hd₂ : B₂.dt = .f32)
    (hn₁ : n₁ < sz b₁) (hn₂ : n₂ < sz b₂) (he : addr4 ptrs b₁ n₁ = addr4 ptrs b₂ n₂) :
    b₁ = b₂ ∧ n₁ = n₂ := by
  have o₁ := hI.noOvf b₁ B₁ h₁
  have o₂ := hI.noOvf b₂ B₂ h₂
  rw [hd₁] at o₁; rw [hd₂] at o₂
  simp only [DType.bytes, DType.bits] at o₁ o₂
  have t₁ : (addr4 ptrs b₁ n₁).toNat = (ptrs b₁).toNat + 4 * n₁ := addr_toNat _ _ (by omega)
  have t₂ : (addr4 ptrs b₂ n₂).toNat = (ptrs b₂).toNat + 4 * n₂ := addr_toNat _ _ (by omega)
  have heq : (ptrs b₁).toNat + 4 * n₁ = (ptrs b₂).toNat + 4 * n₂ := by
    rw [← t₁, ← t₂, he]
  by_cases hb : b₁ = b₂
  · subst hb; exact ⟨rfl, by omega⟩
  · have := hI.disj b₁ b₂ B₁ B₂ hb h₁ h₂
    rw [hd₁, hd₂] at this
    simp only [DType.bytes, DType.bits] at this
    omega

/-! ## Grid soundness -/

section Grid

variable [HwFp]

/-- The in-flight check of the lowered kernel is part of the machine gates. -/
theorem inflightCheck_of_gatesMix {hk : HKernel} {n : Nat} (hG : GatesMix hk (n + 2)) :
    (lowerHKernel hk).inflightCheck (n + 2) 32 = true := by
  obtain ⟨-, -, hR⟩ := hG
  rcases hR with ⟨_, _, hI⟩ | ⟨_, hI | ⟨hC, hW, hT, hX⟩⟩ | ⟨_, hI⟩
  · exact hI
  · exact HKernel.inflightCheck_gkernel hI
  · exact HKernel.cfgAsyncCheckG_gkernelInflightCheck hC hW hT hX
  · exact hI

omit [HwFp] in
/-- Block ids of workgroup `g` of the row-major grid. -/
theorem wg2D_lt {gx gy : Nat} (g : Fin (gx * gy)) : (wg2D gx g).1 < gx ∧ (wg2D gx g).2.1 < gy := by
  have hg : g.val < gx * gy := g.isLt
  have hgx : 0 < gx := Nat.pos_of_ne_zero fun h => by
    have h2 : gx * gy = 0 := by rw [h, Nat.zero_mul]
    omega
  simp only [wg2D]
  exact ⟨Nat.mod_lt _ hgx, Nat.div_lt_of_lt_mul hg⟩

omit [HwFp] in
theorem wg2D_inj {gx gy : Nat} {g₁ g₂ : Fin (gx * gy)} (h1 : (wg2D gx g₁).1 = (wg2D gx g₂).1)
    (h2 : (wg2D gx g₁).2.1 = (wg2D gx g₂).2.1) : g₁ = g₂ := by
  simp only [wg2D] at h1 h2
  apply Fin.ext
  rw [← Nat.div_add_mod g₁.val gx, ← Nat.div_add_mod g₂.val gx, h1, h2]

/-- **The tile compiler at grid level.** For a well-typed tile program compiling to `vk`, a tile
launch `L` meeting the launch precondition, an IR launch (buffer placement `ptrs` / sizes `sz`,
initial HBM `hbm₀`, parameters `u32s`, kernel arguments `kernarg`) representing it, buffers inside
their 8 GiB pointer windows, the host placement hypothesis (input windows disjoint from output
windows) and pointer provenance of the emitted binary: **every complete concurrent execution** of the
`gx × gy` grid (`gx = p.gridX`, `gy = p.gridY`, workgroup `g` at block `(g mod gx, g / gx)`) ends
with the tile semantics' output of every block at the output addresses, and every address written
by no block unchanged. -/
theorem Prog.compile_grid_sound (p : Prog) (vk : VerifiedKernel) (hc : p.compile = some vk)
    (L : Launch) (hL : LaunchPre p L) (sz : Nat → Nat)
    (hbm₀ : BitVec 64 → BitVec 32) (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32)
    (hI : IRLaunch p (collectLins p) L sz hbm₀ ptrs u32s)
    (hka : TileKernarg p ⟨ptrs, u32s, kernarg, hbm₀, 0, 0, 0⟩)
    (hsz : ∀ b B, p.bufs[b]? = some B → B.dt.bytes * sz b ≤ 2 ^ 33)
    (preLen : Nat) (hchk : ptrProvCheck vk.emitted (tileProvSpec p preLen) = true)
    (hsep : WindowsSeparated (tileProvSpec p preLen) kernarg 0)
    {gsF : InflightGridState (p.gridX.eval L.P * p.gridY.eval L.P) p.waves 32} (hC : GridComplete gsF)
    (hExec : InflightGridExec vk.emitted
      (gridInit (vkLaunch vk p.waves kernarg (wg2D (p.gridX.eval L.P))) hbm₀) gsF) :
    (∀ bx by_, bx < p.gridX.eval L.P → by_ < p.gridY.eval L.P →
      ∃ st, blockRun hwModel p L bx by_ = some st ∧
        ∀ b n w, st.out b n = some w → gsF.hbm (addr4 ptrs b n) = w) ∧
    (∀ a, (∀ bx by_ st b n, bx < p.gridX.eval L.P → by_ < p.gridY.eval L.P →
        blockRun hwModel p L bx by_ = some st → st.out b n ≠ none → addr4 ptrs b n ≠ a) →
      gsF.hbm a = hbm₀ a) := by
  have hW := (Prog.compile_front hc).1
  obtain ⟨hk, he, hvk, hG, -⟩ := Prog.compile_inv hc
  obtain ⟨c, bd, hcx, -, -⟩ := elab_inv he
  obtain ⟨nW, hn⟩ : ∃ n, p.waves = n + 2 := ⟨p.waves - 2, by have := (mkCtx_ok hcx).waves; omega⟩
  have hIc : vk.kernel.inflightCheck p.waves 32 = true := by
    rw [hvk, hn]; rw [hn] at hG; exact inflightCheck_of_gatesMix hG
  have hkaK : HKernelKernargMatches hk ptrs u32s kernarg := kernarg_of_tile he hka
  have hTlen : hk.tensors.length = p.bufs.length := by
    obtain ⟨c', bd', -, -, rfl⟩ := elab_inv he; simp [ECtx.kernel]
  -- input addresses are outside the output windows
  have hinOut : ∀ a, InputAddr p sz ptrs a → ¬ OutRegion (tileProvSpec p preLen) kernarg 0 a := by
    rintro a ⟨b, B, n, hb, hr, hn', rfl⟩
    have hblt : b < hk.tensors.length := by rw [hTlen]; exact (List.getElem?_eq_some_iff.1 hb).1
    have hpp := provPtr_of_kernarg hkaK hblt
    have hmem : (physPtrSaddr b, 8 * b) ∈ (tileProvSpec p preLen).inPairs :=
      List.mem_map.2 ⟨b, mem_bufsOf hb hr, rfl⟩
    refine notOut_of_inWin hsep hmem ?_
    rw [hpp]
    have := hsz b B hb
    have h4 : 4 * n < 2 ^ 33 := by omega
    exact inWin_ofNat _ h4
  -- the per-block launch
  let gx := p.gridX.eval L.P
  let gy := p.gridY.eval L.P
  let K : (Fin (gx * gy)) → (BitVec 64 → BitVec 32) → KLaunch := fun g h =>
    ⟨ptrs, u32s, kernarg, h, (wg2D gx g).1, (wg2D gx g).2.1, 0⟩
  have hkaG : ∀ g h, TileKernarg p (K g h) := fun _ _ => hka
  have hsound : ∀ (g : Fin (gx * gy)) (h : BitVec 64 → BitVec 32),
      (∀ a, ¬ OutRegion (tileProvSpec p preLen) kernarg 0 a → h a = hbm₀ a) →
      InflightSound p.waves vk ByteArray.empty (vkLaunch vk p.waves kernarg (wg2D gx) g h)
        (TileOut p L (K g h)) := by
    intro g h hadm
    have hIh : IRLaunch p (collectLins p) L sz h ptrs u32s :=
      hI.congr_inputs fun a ha => hadm a (hinOut a ha)
    obtain ⟨hbx, hby⟩ := wg2D_lt g
    exact Prog.compile_sound p vk hc L hL sz (K g h) hIh (hkaG g h) hbx hby ByteArray.empty _
      (abiLaunchAgree_refl _ _ _ _ _ _ _)
  -- tiles and postconditions
  let tile : Fin (gx * gy) → BitVec 64 → Prop := fun g a =>
    ∃ st, blockRun hwModel p L (wg2D gx g).1 (wg2D gx g).2.1 = some st ∧
      ∃ b n, st.out b n ≠ none ∧ addr4 ptrs b n = a
  let Post : Fin (gx * gy) → (BitVec 64 → BitVec 32) → Prop := fun g h =>
    ∀ st, blockRun hwModel p L (wg2D gx g).1 (wg2D gx g).2.1 = some st →
      ∀ b n w, st.out b n = some w → h (addr4 ptrs b n) = w
  have hGD := (grid_defined_hw p L hW hL).2
  have hDisj : ∀ g₁ g₂ a, g₁ ≠ g₂ → tile g₁ a → ¬ tile g₂ a := by
    rintro g₁ g₂ a hne ⟨st₁, h₁, b₁, n₁, ho₁, rfl⟩ ⟨st₂, h₂, b₂, n₂, ho₂, he₂⟩
    obtain ⟨hx₁, hy₁⟩ := wg2D_lt g₁
    obtain ⟨hx₂, hy₂⟩ := wg2D_lt g₂
    obtain ⟨st₁', -, h₁', -, -, -, hok₁⟩ :=
      elab_correct p hk he hW L hL _ _ hx₁ hy₁ sz hbm₀ ptrs u32s hI 0
    obtain ⟨st₂', -, h₂', -, -, -, hok₂⟩ :=
      elab_correct p hk he hW L hL _ _ hx₂ hy₂ sz hbm₀ ptrs u32s hI 0
    rw [h₁] at h₁'; cases h₁'
    rw [h₂] at h₂'; cases h₂'
    obtain ⟨⟨B₁, hB₁, -, hd₁⟩, hn₁⟩ := hok₁ b₁ n₁ ho₁
    obtain ⟨⟨B₂, hB₂, -, hd₂⟩, hn₂⟩ := hok₂ b₂ n₂ ho₂
    obtain ⟨rfl, rfl⟩ := addr4_inj_launch hI hB₂ hB₁ hd₂ hd₁ hn₂ hn₁ he₂
    have hbne : ((wg2D gx g₁).1, (wg2D gx g₁).2.1) ≠ ((wg2D gx g₂).1, (wg2D gx g₂).2.1) := by
      intro heq
      simp only [Prod.mk.injEq] at heq
      exact hne (wg2D_inj heq.1 heq.2)
    rcases hGD _ (mem_blocks.2 ⟨hx₁, hy₁⟩) _ (mem_blocks.2 ⟨hx₂, hy₂⟩) hbne _ _ h₁ h₂ b₂ n₂ with h | h
    · exact ho₁ h
    · exact ho₂ h
  have hPostLocal : ∀ g (h h' : BitVec 64 → BitVec 32), (∀ a, tile g a → h a = h' a) →
      Post g h → Post g h' := by
    intro g h h' hag hP st hst b n w hw
    rw [← hag _ ⟨st, hst, b, n, by rw [hw]; exact Option.some_ne_none w, rfl⟩]
    exact hP st hst b n w hw
  have hFunc : ∀ g stF, InflightFtRun vk.emitted (vkLaunch vk p.waves kernarg (wg2D gx) g hbm₀) stF →
      Post g stF.hbm := by
    intro g stF hRun st hst b n w hw
    obtain ⟨st', hst', hout, -⟩ := (hsound g hbm₀ (fun _ _ => rfl)).1 stF hRun
    have : st' = st := Option.some.inj (hst'.symm.trans hst)
    subst this
    exact hout b n w hw
  have hFrame : ∀ g (h : BitVec 64 → BitVec 32),
      (∀ a, ¬ OutRegion (tileProvSpec p preLen) kernarg 0 a → h a = hbm₀ a) →
      ∀ stF, InflightFtRun vk.emitted (vkLaunch vk p.waves kernarg (wg2D gx) g h) stF →
        ∀ a, ¬ tile g a → stF.hbm a = h a := by
    intro g h hadm stF hRun a hnt
    obtain ⟨st, hst, -, hfr⟩ := (hsound g h hadm).1 stF hRun
    exact hfr a fun b n hn hba => hnt ⟨st, hst, b, n, hn, hba⟩
  obtain ⟨hP, hO⟩ := vkGrid_sound vk hIc (tileProvSpec p preLen) hchk kernarg (wg2D gx) hbm₀ hsep
    tile Post hPostLocal hDisj hFunc hFrame hC hExec
  refine ⟨fun bx by_ hbx hby => ?_, fun a ha => hO a fun g ⟨st, hst, b, n, hn, hba⟩ => ?_⟩
  · obtain ⟨st, hst, -⟩ := block_total hwModel p L hW hL bx by_ hbx hby
    refine ⟨st, hst, fun b n w hw => ?_⟩
    have hgx : 0 < gx := Nat.lt_of_le_of_lt (Nat.zero_le _) hbx
    let g : Fin (gx * gy) := ⟨by_ * gx + bx, by
      have : by_ * gx + bx < by_ * gx + gx := by omega
      calc by_ * gx + bx < (by_ + 1) * gx := by rw [Nat.succ_mul]; exact this
        _ ≤ gy * gx := Nat.mul_le_mul_right _ hby
        _ = gx * gy := Nat.mul_comm _ _⟩
    have e1 : (wg2D gx g).1 = bx := by
      simp only [wg2D, g]; rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hbx]
    have e2 : (wg2D gx g).2.1 = by_ := by
      simp only [wg2D, g]; rw [Nat.add_comm, Nat.add_mul_div_right _ _ hgx, Nat.div_eq_of_lt hbx]; simp
    have := hP g st (by rw [e1, e2]; exact hst) b n w hw
    exact this
  · obtain ⟨hx, hy⟩ := wg2D_lt g
    exact ha _ _ st b n hx hy hst hn hba

end Grid

end OpLean.TileLang
