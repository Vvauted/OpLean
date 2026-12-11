/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.ElabRowCorrect

/-!
# The tile compiler for row programs and its end-to-end theorem (`OpLean.Tile.CompileRow`)

* `Prog.compileR`: row elaboration (`Prog.elabR`), lowering and the verified binary bundle, with
  every gate checked inside (the gates of `Prog.compile`: `semGates`, `CertGates`,
  `checkSyncAuto`).
* `Prog.compileR_sound`: the end-to-end theorem of `Prog.compile_sound` for row programs: every
  complete free-running in-flight run of the emitted binary at a block of the grid writes exactly
  the block's output of the tile semantics (`TileOut`) and nothing else. The launch conditions of
  the machine theorem are discharged: the interpreter succeeds (`elabR_correct`), the 32-bit
  scalar address bound and the lane-window separation of the `storeTile` tensors follow from the
  row views of every buffer (`rOk`) and the IR launch, there are no matrix store sites.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.Language OpLean.High OpLean.Compiler.IR OpLean.Compiler.Language

set_option linter.concreteInstances false

/-- **The tile compiler for row programs.** -/
def Prog.compileR (p : Prog) : Option VerifiedKernel :=
  if p.front = true then
    match p.elabR with
    | none => none
    | some hk =>
        match hS : checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body with
        | none => none
        | some pst =>
            if hG : semGates hk p.waves = true ∧ CertGates hk then
              some (compileToVerifiedKernel hk pst hS hG.2.1 hG.2.2.1 hG.2.2.2.1 True trivial
                hG.2.2.2.2.1 hG.2.2.2.2.2)
            else none
  else none

/-- A compiled program is well-typed and fits `gfx1100`. -/
theorem Prog.compileR_front {p : Prog} {vk : VerifiedKernel} (h : p.compileR = some vk) :
    WellTyped p ∧ Fits gfx1100 p := by
  unfold Prog.compileR at h
  split at h
  · rename_i hf; exact (Prog.front_iff p).1 hf
  · cases h

theorem Prog.compileR_inv {p : Prog} {vk : VerifiedKernel} (h : p.compileR = some vk) :
    ∃ hk, p.elabR = some hk ∧ vk.kernel = lowerHKernel hk ∧ GatesMix hk p.waves ∧ CertGates hk := by
  unfold Prog.compileR at h
  split at h
  · split at h
    · cases h
    · rename_i hk he
      split at h
      · cases h
      · split at h
        · rename_i hG
          cases h
          exact ⟨hk, he, rfl, gatesMix_of_semGates hG.1, hG.2⟩
        · cases h
  · cases h

theorem Prog.compileR_isSome_of {p : Prog} {hk : HKernel} (hf : p.front = true) (he : p.elabR = some hk)
    (hS : (checkSyncAuto (lowerHKernel hk).arch emptyAbs (lowerHKernel hk).body).isSome = true)
    (hG : semGates hk p.waves = true) (hC : CertGates hk) : p.compileR.isSome = true := by
  obtain ⟨pst, hpst⟩ := Option.isSome_iff_exists.1 hS
  unfold Prog.compileR
  simp only [hf, ↓reduceIte, he]
  split
  · rename_i h; rw [h] at hpst; cases hpst
  · rw [dif_pos ⟨hG, hC⟩]; rfl

/-- Kernel-argument layout of a row kernel: one 64-bit pointer per buffer, then the size
parameters `collectLins p` and the kernel scalars of the maps. -/
def TileKernargR (p : Prog) (K : KLaunch) : Prop :=
  (∀ idx, idx < p.bufs.length →
    K.kernarg (8 * idx) = (bvSplitPtr64 (K.ptrs idx)).1 ∧
    K.kernarg (8 * idx + 4) = (bvSplitPtr64 (K.ptrs idx)).2) ∧
  (∀ j, j < (collectLins p).length + p.«body».rScalars →
    K.kernarg (8 * p.bufs.length + 4 * j) = K.u32s j)

theorem kernargR_of_tile {p : Prog} {hk : HKernel} {K : KLaunch} (he : p.elabR = some hk)
    (h : TileKernargR p K) : HKernelKernargMatches hk K.ptrs K.u32s K.kernarg := by
  obtain ⟨-, bd, -, rfl⟩ := elabR_inv he
  have hl : (rKernel p p.«body».rScalars bd).tensors.length = p.bufs.length := by simp [rKernel]
  have hu : (rKernel p p.«body».rScalars bd).u32Params.length =
      (collectLins p).length + p.«body».rScalars := by simp [rKernel]
  exact ⟨fun idx hi => h.1 idx (hl ▸ hi), fun j hj => by rw [hl]; exact h.2 j (hu ▸ hj)⟩

theorem storeSites_seqN (f : Nat → HStmt) (hf : ∀ k, (f k).storeSites = []) :
    ∀ n, (seqN f n).storeSites = []
  | 0 => rfl
  | n + 1 => by simp [seqN, HStmt.storeSites, storeSites_seqN f hf n, hf n]

theorem rExpr_storeSites {p : Prog} {nS stg : Nat} {ops : List Operand} :
    ∀ (e : WordExpr) (nx : Nat) (s : HStmt) (r n : Nat), rExpr p nS stg ops nx e = some (s, r, n) →
      s.storeSites = [] := by
  intro e
  induction e with
  | input k =>
      intro nx s r n h
      simp only [rExpr, Option.map_eq_some_iff, Prod.mk.injEq] at h
      obtain ⟨_, _, rfl, -, -⟩ := h; rfl
  | un op a iha =>
      intro nx s r n h
      simp only [rExpr] at h
      cases ha : rExpr p nS stg ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h; simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, -, -⟩ := h
          simp [HStmt.storeSites, iha nx sa ra n1 ha]
  | bin op a b iha ihb =>
      intro nx s r n h
      simp only [rExpr] at h
      cases ha : rExpr p nS stg ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h; simp only at h
          cases hb : rExpr p nS stg ops n1 b with
          | none => rw [hb] at h; cases h
          | some y =>
              obtain ⟨sb, rb, n2⟩ := y
              rw [hb] at h; simp only [Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, -, -⟩ := h
              simp [HStmt.storeSites, iha nx sa ra n1 ha, ihb n1 sb rb n2 hb]
  | fma a b c iha ihb ihc =>
      intro nx s r n h
      simp only [rExpr] at h
      cases ha : rExpr p nS stg ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h; simp only at h
          cases hb : rExpr p nS stg ops n1 b with
          | none => rw [hb] at h; cases h
          | some y =>
              obtain ⟨sb, rb, n2⟩ := y
              rw [hb] at h; simp only at h
              cases hc : rExpr p nS stg ops n2 c with
              | none => rw [hc] at h; cases h
              | some z =>
                  obtain ⟨sc, rc, n3⟩ := z
                  rw [hc] at h; simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨rfl, -, -⟩ := h
                  simp [HStmt.storeSites, iha nx sa ra n1 ha, ihb n1 sb rb n2 hb, ihc n2 sc rc n3 hc]
  | reduce op a iha =>
      intro nx s r n h
      simp only [rExpr] at h
      cases ha : rExpr p nS stg ops nx a with
      | none => rw [ha] at h; cases h
      | some x =>
          obtain ⟨sa, ra, n1⟩ := x
          rw [ha] at h; simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, -, -⟩ := h
          simp [HStmt.storeSites, iha nx sa ra n1 ha]
  | cond => intro nx s r n h; simp [rExpr] at h

theorem rStmt_storeSites {p : Prog} {nS : Nat} :
    ∀ (s : Stmt) (h : HStmt), rStmt p nS s = some h → h.storeSites = [] := by
  intro s
  induction s with
  | «seq» a b iha ihb =>
      intro h he
      simp only [rStmt, Option.bind_eq_some_iff, Option.map_eq_some_iff] at he
      obtain ⟨x, hx, y, hy, rfl⟩ := he
      simp [HStmt.storeSites, iha x hx, ihb y hy]
  | copy src dst mask =>
      intro h he
      cases src <;> cases dst <;> cases mask <;> simp only [rStmt, reduceCtorEq] at he <;>
        try cases he
      · unfold rLoad at he; split at he
        · split at he
          · cases he; rfl
          · cases he
        · cases he
      · unfold rStore at he; split at he
        · split at he
          · cases he; rfl
          · cases he
        · cases he
  | fill dst w =>
      intro h he
      cases dst <;> simp only [rStmt, reduceCtorEq] at he <;> try cases he
      unfold rFill at he
      split at he
      · split at he
        · cases he; rfl
        · split at he
          · cases he; rfl
          · cases he
      · cases he
  | map dst e ops =>
      intro h he
      simp only [rStmt, rMap] at he
      split at he
      · split at he
        · rename_i s r n hrE
          split at he
          · cases he; simp [HStmt.storeSites, rExpr_storeSites e _ s r n hrE]
          · cases he
        · cases he
      · cases he
  | reduce dst src op dim scratch =>
      intro h he
      cases op <;> cases dim <;> simp only [rStmt, reduceCtorEq] at he <;> try cases he
      unfold rReduce at he
      split at he
      · cases he; rfl
      · cases he
  | _ => intro h he; simp [rStmt] at he <;> (cases he; rfl)

/-! ## The end-to-end theorem -/

section Sound

variable [HwFp]

/-- The launch conditions of the machine theorem hold for elaborated well-typed row programs. -/
theorem launchOkMixR_of_elab (p : Prog) (hk : HKernel) (he : p.elabR = some hk) (hW : WellTyped p)
    (L : Launch) (hL : LaunchPre p L) (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch p (collectLins p) L sz K.hbm K.ptrs K.u32s) (hka : TileKernargR p K)
    (hbx : K.wgX < p.gridX.eval L.P) (hby : K.wgY < p.gridY.eval L.P) :
    LaunchOkMix hk p.waves K := by
  obtain ⟨_, t, _, ht, -⟩ :=
    elabR_correct p hk he hW L hL K.wgX K.wgY hbx hby sz K.hbm K.ptrs K.u32s hI K.wgZ
  obtain ⟨hok, bd, hbd, rfl⟩ := elabR_inv he
  have hO := rOk_spec hok
  -- every buffer has a row view covering the block row
  have hwin : ∀ b, b < p.bufs.length →
      K.wgX * (32 * p.waves) + 32 * p.waves ≤ sz b ∧
        4 * (K.wgX * (32 * p.waves) + 32 * p.waves) < 2 ^ 32 := by
    intro b hb
    obtain ⟨V, hV, hVb, hrv, hle⟩ := hO.views b hb
    have hViews := hI.views V hV
    obtain ⟨-, -, -, -, hrs⟩ := rowView_spec hrv
    rw [hrs, eval_const, hVb] at hViews
    have hrows : K.wgX + 1 ≤ V.rows.eval L.P := by have := hle.eval_le L.P; omega
    have : (K.wgX + 1) * (32 * p.waves) ≤ V.rows.eval L.P * (32 * p.waves) :=
      Nat.mul_le_mul_right _ hrows
    rw [Nat.add_mul, Nat.one_mul] at this
    constructor <;> omega
  refine ⟨kernargR_of_tile he hka, by rw [initOf, ht]; rfl, fun _ => ?_, ?_, ?_⟩
  · have := (hwin 0 hO.bufs).2
    rw [show p.waves * 32 = 32 * p.waves by ring]; exact this
  · intro t₁ t₂ h₁ h₂ hne _
    right
    intro i i' hi hi'
    simp only [rKernel, List.length_map] at h₁ h₂
    obtain ⟨B₁, hB₁⟩ : ∃ B, p.bufs[t₁]? = some B := ⟨_, List.getElem?_eq_getElem h₁⟩
    obtain ⟨B₂, hB₂⟩ : ∃ B, p.bufs[t₂]? = some B := ⟨_, List.getElem?_eq_getElem h₂⟩
    have o₁ := hI.noOvf t₁ B₁ hB₁
    have o₂ := hI.noOvf t₂ B₂ hB₂
    have hd := hI.disj t₁ t₂ B₁ B₂ hne hB₁ hB₂
    rw [hO.f32 t₁ B₁ hB₁, bytes_f32] at o₁ hd
    rw [hO.f32 t₂ B₂ hB₂, bytes_f32] at o₂ hd
    have w₁ := (hwin t₁ h₁).1
    have w₂ := (hwin t₂ h₂).1
    simp only [hElemAddr64]
    rw [show p.waves * 32 = 32 * p.waves from Nat.mul_comm _ _] at hi hi' ⊢
    apply addr_ne _ _ _ _ (by omega) (by omega)
    omega
  · show HStoreBoundsOk p.waves (HStmt.storeSites (.parGrid p.name [.param "GX", .param "GY"] p.waves
      (.seq (rPro p (collectLins p).length p.«body».rScalars) (.seq .syncThreads bd)))) K.u32s K.wgX K.wgY
    have hpro : (rPro p (collectLins p).length p.«body».rScalars).storeSites = [] := by
      simp only [rPro, HStmt.storeSites, List.nil_append]
      exact storeSites_seqN _ (fun _ => rfl) _
    simp only [HStmt.storeSites, hpro, rStmt_storeSites _ bd hbd, List.nil_append, List.append_nil]
    exact hsb_nil

/-- **End-to-end theorem of the tile compiler for row programs (per workgroup).** The statement of
`Prog.compile_sound` for `Prog.compileR`. -/
theorem Prog.compileR_sound (p : Prog) (vk : VerifiedKernel) (hc : p.compileR = some vk)
    (L : Launch) (hL : LaunchPre p L) (sz : Nat → Nat) (K : KLaunch)
    (hI : IRLaunch p (collectLins p) L sz K.hbm K.ptrs K.u32s) (hka : TileKernargR p K)
    (hbx : K.wgX < p.gridX.eval L.P) (hby : K.wgY < p.gridY.eval L.P)
    (noteBytes : ByteArray) (stLaunch : BvWorkgroupState p.waves 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi K.hbm K.kernarg
      (BitVec.ofNat 32 K.wgX) (BitVec.ofNat 32 K.wgY) (BitVec.ofNat 32 K.wgZ) stLaunch) :
    InflightSound p.waves vk noteBytes stLaunch (TileOut p L K) := by
  have hW := (Prog.compileR_front hc).1
  obtain ⟨hk, he, hvk, hG, -⟩ := Prog.compileR_inv hc
  have hLo := launchOkMixR_of_elab p hk he hW L hL sz K hI hka hbx hby
  obtain ⟨st, t, hst, ht, hout, hfr, -⟩ :=
    elabR_correct p hk he hW L hL K.wgX K.wgY hbx hby sz K.hbm K.ptrs K.u32s hI K.wgZ
  have hPost : ∀ h, OpLean.Compiler.IR.Spec hk p.waves K h → TileOut p L K h := by
    rintro h ⟨t', ht', rfl⟩
    have : t' = t := Option.some.inj (ht'.symm.trans ht)
    subst this
    exact ⟨st, hst, hout, hfr⟩
  obtain ⟨hok, -, -, -⟩ := elabR_inv he
  obtain ⟨n, hn⟩ : ∃ n, p.waves = n + 2 := ⟨p.waves - 2, by have := (rOk_spec hok).nw; omega⟩
  revert stLaunch hPost hG hLo
  rw [hn]
  intro stLaunch hLaunch hG hLo hPost
  exact InflightSound.mono hPost
    (HKernel.compile_sound_mix hk n vk noteBytes hvk hG K hLo stLaunch hLaunch)

end Sound

end OpLean.TileLang
