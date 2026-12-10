/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.DefUseCfg
public import OpLean.Lang.DefUseInflight
public import OpLean.High.EmittedProgress
public import OpLean.High.InflightAll

/-!
# Hardware Init-State Fidelity & Any-Launch Soundness on `vk.emitted`
(`OpLean.High.InitFidelity`)

Erases artificial zero-initialization assumptions at the AMDHSA hardware launch boundary
(`InflightFtRun vk.emitted stLaunch stF`):

1. **Non-ABI VGPRs (`v[r ≥ 1]`), non-ABI SGPRs (`s[16…]`), reserved `UserSGPRInit16Bug` padding
   SGPRs (`s[2 .. 1 + vk.emitted.userSgprPad]`), AGPRs (`a[r]`), and `scc`**:
   `AbiLaunchAgree` / `AbiLaunchAgreeLds` constrains ONLY `hbm`, `lds`, `kernarg`, `s[0:1]`
   (`KERNARG_SEGMENT_PTR`), enabled workgroup-ID SGPRs (`s[2 + pad …]`), and `v[0]` (lane ID).
   All other registers and `scc` hold **arbitrary per-wave / per-lane hardware junk**.
2. **Prologue + `DefUse` Two-Run Simulation (`inflightFtRun_emitted_defTransfer`)**:
   Executing `vk.emitted`'s prepended `userSgprPrologue` (`salMovSgprs_userSgprPrologue_defAgree`)
   maps any `AbiLaunchAgreeLds` launch state `stLaunch` to a post-prologue state satisfying
   `InitAgree vk.compiled.abi _ (abiInitBvWorkgroupStateLds ...)`, and `inflightRun_defTransfer`
   transfers any free-running asynchronous in-flight execution `InflightFtRun vk.emitted stLaunch stF`
   to a canonical execution `InflightRun vk.compiled (abiInitBvWorkgroupStateLds ...) stF₀` with
   `stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds`!
3. **Constructive Non-Vacuous Any-Launch Run Existence (`inflightFtRun_emitted_anyLaunch_exists`)**:
   Conversely, `cfgAsyncRun_defTransfer` + `VerifiedKernel.emitted_inflightFtRun_of_cfgAsyncRun_any`
   constructively lifts any `LockTraceCert` / `LockWalk` to a complete emitted-binary run
   `∃ stF, InflightFtRun vk.emitted stLaunch stF ∧ ...` starting from **any** hardware launch state
   `stLaunch` with arbitrary register and `scc` junk!
4. **Arbitrary Initial LDS (`abiLaunchBvWorkgroupStateLds`)**:
   `inflightFtRun_emitted_defTransfer`, `inflightFt_emitted_anyLaunch_anyLds_of_walkCert`, and
   `inflightFt_emitted_anyLaunch_anyLds_of_lockTraceCert` hold for arbitrary `ldsInit : Nat → BitVec 32`;
   moreover, for any LDS-free kernel (`progTouchesLds vk.compiled = false`), final HBM is
   unconditionally independent of `ldsInit` (`inflightFtRun_emitted_noLds_anyLds_transfer`).
5. **58/58 RDNA3 `gfx1100` Catalogue `DefUse` Verification (`gfx1100VerifiedCatalog_all_defUseOk`)**:
   Every single one of the **58** verified `gfx1100` kernels in `gfx1100VerifiedCatalog` passes
   `vk.defUseOk = true` (`defUseCheck` with `inferDefCert`) and therefore enjoys full any-launch
   emitted-binary in-flight soundness without zero-initialized register assumptions.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Arbitrary-Launch Simulation Across `gfx11EmitStage` & `vk.emitted`
-- ===========================================================================

omit [OpLean.Lang.HwFp] in
theorem proWg_eq_salMov {NW W : Nat} (pro : List Cdna3Instr) (st : BvWorkgroupState NW W) :
    proWg pro st =
      { st with «waves» := fun u => { st.waves u with sgprs := salMovSgprs pro (st.waves u).sgprs } } := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext u
  simp [proWg, proWgOn, List.mem_finRange]

omit [OpLean.Lang.HwFp] in
@[simp] theorem abiLaunchBvWorkgroupStateLds_zero (NW W : Nat) (abiCfg : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    abiLaunchBvWorkgroupStateLds 0 NW W abiCfg hbm ldsInit kernarg wgX wgY wgZ =
      abiInitBvWorkgroupStateLds NW W abiCfg hbm ldsInit kernarg wgX wgY wgZ := by
  simp [abiLaunchBvWorkgroupStateLds, abiInitBvWorkgroupStateLds, abiLaunchBvWorkgroupState_zero]

omit [OpLean.Lang.HwFp] in
@[simp] theorem abiInitBvWorkgroupStateLds_zeroLds (NW W : Nat) (abiCfg : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    abiInitBvWorkgroupStateLds NW W abiCfg hbm (fun _ => 0#32) kernarg wgX wgY wgZ =
      abiInitBvWorkgroupState NW W abiCfg hbm kernarg wgX wgY wgZ := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl (funext fun _ => rfl)

omit [OpLean.Lang.HwFp] in
@[simp] theorem abiLaunchBvWorkgroupStateLds_zeroLds (pad NW W : Nat) (abiCfg : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    abiLaunchBvWorkgroupStateLds pad NW W abiCfg hbm (fun _ => 0#32) kernarg wgX wgY wgZ =
      abiLaunchBvWorkgroupState pad NW W abiCfg hbm kernarg wgX wgY wgZ := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl (funext fun _ => rfl)

omit [OpLean.Lang.HwFp] in
/-- Running `postPrologueWg p` on `abiLaunchBvWorkgroupStateLds` yields `abiInitBvWorkgroupStateLds`. -/
theorem postPrologueWg_abiLaunchLds {NW W : Nat} (p : Cdna3Program)
    (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    postPrologueWg p
        (abiLaunchBvWorkgroupStateLds (gfx11UserSgprPad p) NW W p.abi hbm ldsInit kernarg wgX wgY wgZ) =
      abiInitBvWorkgroupStateLds NW W p.abi hbm ldsInit kernarg wgX wgY wgZ := by
  unfold postPrologueWg
  by_cases hz : gfx11UserSgprPad p = 0
  · simp [hz]
  · simp only [hz, ↓reduceIte]
    refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
    funext u
    have hsg := userSgprPrologue_sgprs (gfx11UserSgprPad p) (gfx11UserSgprPad_ge hz) W p.abi
      hbm kernarg wgX wgY wgZ
    dsimp only [abiLaunchBvWorkgroupStateLds, abiInitBvWorkgroupStateLds,
      abiLaunchBvWorkgroupState, abiInitBvWorkgroupState, privOfWaveState]
    rw [hsg]

omit [OpLean.Lang.HwFp] in
/-- Any hardware launch state `stLaunch` agreeing with `abiLaunchBvWorkgroupStateLds` on
`launchDefs (gfx11UserSgprPad p) p.abi` maps under `postPrologueWg p` to a workgroup state
satisfying `InitAgree p.abi _ (abiInitBvWorkgroupStateLds ...)` — erasing arbitrary per-wave junk
in reserved padding SGPRs `s[2 .. 1+pad]` as well as all other non-ABI registers and `scc`. -/
theorem postPrologueWg_initAgree_lds {NW W : Nat} (p : Cdna3Program)
    {hbm : BitVec 64 → BitVec 32} {ldsInit : Nat → BitVec 32}
    {kernarg : Nat → BitVec 32} {wgX wgY wgZ : BitVec 32}
    {stLaunch : BvWorkgroupState NW W}
    (hL : AbiLaunchAgreeLds (gfx11UserSgprPad p) p.abi hbm ldsInit kernarg wgX wgY wgZ stLaunch) :
    InitAgree p.abi (postPrologueWg p stLaunch)
      (abiInitBvWorkgroupStateLds NW W p.abi hbm ldsInit kernarg wgX wgY wgZ) := by
  rw [← postPrologueWg_abiLaunchLds (NW := NW) (W := W) p hbm ldsInit kernarg wgX wgY wgZ]
  unfold postPrologueWg
  by_cases hz : gfx11UserSgprPad p = 0
  · obtain ⟨hH, hLds, hK, hW⟩ := hL
    simp only [hz, ↓reduceIte]
    refine ⟨hH, hLds, hK, fun w => ?_⟩
    simpa [hz, launchDefs_zero] using hW w
  · obtain ⟨hH, hLds, hK, hW⟩ := hL
    simp only [hz, ↓reduceIte]
    refine ⟨hH, hLds, hK, fun w => ?_⟩
    exact salMovSgprs_userSgprPrologue_defAgree (gfx11UserSgprPad p) (gfx11UserSgprPad_ge hz)
      p.abi (hW w)

/-- **Any-launch emission-stage in-flight simulation.** Every complete `InflightFtRun` of
`gfx11EmitStage p` from *any* launch state `stLaunch` simulates to a complete `InflightFtRun` of `p`
from `postPrologueWg p stLaunch`. -/
theorem gfx11EmitStage_inflightFtRun_any {NW W : Nat} (p : Cdna3Program)
    (hne : gfx11UserSgprPad p ≠ 0 → noEntryReentryBool (gfx11FixHazards p) = true)
    {stLaunch stF : BvWorkgroupState NW W}
    (h : InflightFtRun (gfx11EmitStage p) stLaunch stF) :
    InflightFtRun p (postPrologueWg p stLaunch) stF := by
  obtain ⟨bs', hfix, _⟩ := gfx11FixHazards_spec p
  have ha : (gfx11FixHazards p).arch = p.arch := by rw [hfix]
  have hw : (gfx11FixHazards p).wavefrontSize = p.wavefrontSize := by rw [hfix]
  have hb : (gfx11FixHazards p).abi = p.abi := by rw [hfix]
  have hpadEq : gfx11UserSgprPad (gfx11FixHazards p) = gfx11UserSgprPad p := by
    simp only [gfx11UserSgprPad, ha, hw, hb]
  unfold postPrologueWg
  by_cases hz : gfx11UserSgprPad p = 0
  · simp only [hz, ↓reduceIte]
    have he : gfx11EmitStage p = gfx11FixHazards p := by
      unfold gfx11EmitStage; exact addUserSgprPrologue_eq_self (by rw [hpadEq, hz])
    rw [he] at h
    exact gfx11FixHazards_inflightFtRun p h
  · simp only [hz, ↓reduceIte]
    have he : gfx11EmitStage p =
        { (gfx11FixHazards p) with
          userSgprPad := gfx11UserSgprPad p
          blocks := prependEntry (userSgprPrologue (gfx11UserSgprPad p) p.abi)
            (gfx11FixHazards p).blocks } := by
      unfold gfx11EmitStage
      rw [addUserSgprPrologue_eq (by rw [hpadEq]; exact hz)]
      simp only [hpadEq, hb]
    rw [he] at h
    have h1 := prologue_inflightFtRun (p := gfx11FixHazards p)
      (q := { (gfx11FixHazards p) with
        userSgprPad := gfx11UserSgprPad p
        blocks := prependEntry (userSgprPrologue (gfx11UserSgprPad p) p.abi)
          (gfx11FixHazards p).blocks })
      rfl rfl (userSgprPrologue_salMov _ _) (hne hz) h
    rw [proWg_eq_salMov] at h1
    exact gfx11FixHazards_inflightFtRun p h1

/-- **`VerifiedKernel.emitted` → `vk.compiledOptimized` in-flight simulation from ANY launch state.** -/
theorem VerifiedKernel.emitted_inflightFtRun_any {NW W : Nat} (vk : VerifiedKernel)
    {stLaunch stF : BvWorkgroupState NW W}
    (h : InflightFtRun vk.emitted stLaunch stF) :
    InflightFtRun vk.compiledOptimized (postPrologueWg vk.compiledOptimized stLaunch) stF :=
  gfx11EmitStage_inflightFtRun_any vk.compiledOptimized (gfx11EmitCheck_noEntry vk.emitProof) h

/-- **`VerifiedKernel.emitted` → `vk.compiled` in-flight simulation from ANY launch state.** -/
theorem VerifiedKernel.emitted_inflightRun_any {NW W : Nat} (vk : VerifiedKernel)
    {stLaunch stF : BvWorkgroupState NW W}
    (h : InflightFtRun vk.emitted stLaunch stF) :
    InflightRun vk.compiled (postPrologueWg vk.compiledOptimized stLaunch) stF :=
  inflightFtRun_compileKernel vk.kernel (vk.emitted_inflightFtRun_any h)

/-- **`VerifiedKernel.emitted` hardware-faithful launch simulation (`AbiLaunchAgreeLds`).** -/
theorem VerifiedKernel.emitted_inflightRun_anyLaunch {NW W : Nat} (vk : VerifiedKernel)
    {hbm : BitVec 64 → BitVec 32} {ldsInit : Nat → BitVec 32}
    {kernarg : Nat → BitVec 32} {wgX wgY wgZ : BitVec 32}
    {stLaunch stF : BvWorkgroupState NW W}
    (hL : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm ldsInit kernarg
      wgX wgY wgZ stLaunch)
    (hRun : InflightFtRun vk.emitted stLaunch stF) :
    ∃ st₀',
      InitAgree vk.compiled.abi st₀'
        (abiInitBvWorkgroupStateLds NW W vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) ∧
      InflightRun vk.compiled st₀' stF := by
  have hpad : vk.emitted.userSgprPad = gfx11UserSgprPad vk.compiledOptimized :=
    gfx11EmitStage_userSgprPad vk.compiledOptimized rfl
  have habi : vk.compiledOptimized.abi = vk.compiled.abi := rfl
  have hL' : AbiLaunchAgreeLds (gfx11UserSgprPad vk.compiledOptimized) vk.compiledOptimized.abi
      hbm ldsInit kernarg wgX wgY wgZ stLaunch := by
    simpa [hpad, habi] using hL
  exact ⟨postPrologueWg vk.compiledOptimized stLaunch,
    postPrologueWg_initAgree_lds vk.compiledOptimized hL',
    vk.emitted_inflightRun_any hRun⟩

-- ===========================================================================
-- 2. Fast O(N) Sparse-Header `DefUse` Checker & Two-Run Transfer on `vk.emitted`
-- ===========================================================================

/-- All-ones 512-register top `DefSet` for unreachable / loop-header initialization. -/
def topDefSet : DefSet :=
  let m := spanBitMask 0 512
  ⟨m, m, m, true⟩

/-- Lookup `bid` in a sparse association list of non-sequential branch target headers
(typically 0 entries for straight-line kernels, 1–4 entries for loop/conditional kernels). -/
def lookupHeader (headers : List (Nat × DefSet)) (bid : Nat) : Option DefSet :=
  match headers with
  | [] => none
  | (k, v) :: rest => if k == bid then some v else lookupHeader rest bid

/-- Block-entry `DefSet` at block `bid` given optional incoming sequential-predecessor `seqIn`. -/
def blockEntryDef (headers : List (Nat × DefSet)) (bid : Nat) (seqIn : Option DefSet) : DefSet :=
  match lookupHeader headers bid with
  | some hD => hD
  | none => seqIn.getD topDefSet

/-- Check a single block's instructions in O(|instrs|) and compute the optional sequential-entry
`DefSet` passed when the block's final instruction jumps to `bid + 1`. -/
def fastCheckInstrs (archName : String) (n bid : Nat) (headers : List (Nat × DefSet)) :
    List Cdna3Instr → DefSet → Bool × Option DefSet
  | [], _ => (true, none)
  | [ins], cur =>
      let cur' := cur.union (instrDefWrites ins)
      let rdOk := (instrDefReads archName ins).le cur
      match ctrlTarget? ins with
      | none => (rdOk, none)
      | some t =>
          if t == bid + 1 then
            (rdOk && decide (bid + 1 < n), some cur')
          else
            let tgtOk := decide (t < n) &&
              match lookupHeader headers t with
              | some hD => hD.le cur'
              | none => false
            (rdOk && tgtOk, none)
  | ins :: next :: rest, cur =>
      let cur' := cur.union (instrDefWrites ins)
      let rdOk := (instrDefReads archName ins).le cur
      let tgtOk :=
        match ctrlTarget? ins with
        | none => true
        | some t =>
            decide (t < n) &&
              match lookupHeader headers t with
              | some hD => hD.le cur'
              | none => false
      let res := fastCheckInstrs archName n bid headers (next :: rest) cur'
      (rdOk && tgtOk && res.1, res.2)

/-- Single O(N) pass checking all blocks of `prog` against sparse `headers`. -/
def fastCheckBlocks (archName : String) (n : Nat) (headers : List (Nat × DefSet)) :
    Nat → Option DefSet → List Cdna3Block → Bool
  | _, _, [] => true
  | bid, seqIn, blk :: rest =>
      let hdrOk :=
        match lookupHeader headers bid, seqIn with
        | some hD, some sD => hD.le sD
        | _, _ => true
      let inD := blockEntryDef headers bid seqIn
      let res := fastCheckInstrs archName n bid headers blk.instrs inD
      hdrOk && res.1 && fastCheckBlocks archName n headers (bid + 1) res.2 rest

/-- Linear-time sparse-header `DefUse` checker. -/
def fastDefUseCheck (prog : Cdna3Program) (entryD : DefSet)
    (headers : List (Nat × DefSet)) : Bool :=
  fastCheckBlocks prog.arch prog.blocks.length headers 0 (some entryD) prog.blocks

/-- Materialize the full per-block `List DefSet` certificate witnessed by `fastCheckBlocks`. -/
def buildFastCertList (archName : String) (n : Nat) (headers : List (Nat × DefSet)) :
    Nat → Option DefSet → List Cdna3Block → List DefSet
  | _, _, [] => []
  | bid, seqIn, blk :: rest =>
      let inD := blockEntryDef headers bid seqIn
      let res := fastCheckInstrs archName n bid headers blk.instrs inD
      inD :: buildFastCertList archName n headers (bid + 1) res.2 rest

/-- Collect all non-adjacent / mid-block branch target IDs (`0` entries on straight-line kernels!). -/
def collectInstrHeaderIds (n bid : Nat) : List Cdna3Instr → List Nat → List Nat
  | [], acc => acc
  | [ins], acc =>
      match ctrlTarget? ins with
      | some t =>
          if t != bid + 1 && t < n && !(acc.contains t) then t :: acc else acc
      | none => acc
  | ins :: next :: rest, acc =>
      let acc' :=
        match ctrlTarget? ins with
        | some t => if t < n && !(acc.contains t) then t :: acc else acc
        | none => acc
      collectInstrHeaderIds n bid (next :: rest) acc'

def collectHeaderIds (n : Nat) : Nat → List Cdna3Block → List Nat → List Nat
  | _, [], acc => acc
  | bid, blk :: rest, acc =>
      collectHeaderIds n (bid + 1) rest (collectInstrHeaderIds n bid blk.instrs acc)

/-- Update `bid` in a tiny sparse header association list via intersection `oldD ∩ cand`. -/
def meetHeader : List (Nat × DefSet) → Nat → DefSet → List (Nat × DefSet) × Bool
  | [], _, _ => ([], false)
  | (k, oldD) :: rest, bid, cand =>
      if k == bid then
        let newD := oldD.inter cand
        if newD == oldD then ((k, oldD) :: rest, false)
        else ((k, newD) :: rest, true)
      else
        let (rest', ch) := meetHeader rest bid cand
        ((k, oldD) :: rest', ch)

def propFastInstrs (bid : Nat) :
    List Cdna3Instr → DefSet → List (Nat × DefSet) → Bool →
      (List (Nat × DefSet) × Bool) × Option DefSet
  | [], _, hdrs, ch => ((hdrs, ch), none)
  | [ins], cur, hdrs, ch =>
      let cur' := cur.union (instrDefWrites ins)
      match ctrlTarget? ins with
      | none => ((hdrs, ch), none)
      | some t =>
          if t == bid + 1 then ((hdrs, ch), some cur')
          else
            let (hdrs', ch1) := meetHeader hdrs t cur'
            ((hdrs', ch || ch1), none)
  | ins :: next :: rest, cur, hdrs, ch =>
      let cur' := cur.union (instrDefWrites ins)
      let (hdrs1, ch1) :=
        match ctrlTarget? ins with
        | none => (hdrs, ch)
        | some t =>
            let (h', c1) := meetHeader hdrs t cur'
            (h', ch || c1)
      propFastInstrs bid (next :: rest) cur' hdrs1 ch1

def propFastBlocks :
    Nat → Option DefSet → List Cdna3Block → List (Nat × DefSet) → Bool →
      List (Nat × DefSet) × Bool
  | _, _, [], hdrs, ch => (hdrs, ch)
  | bid, seqIn, blk :: rest, hdrs, ch =>
      let (hdrs1, ch1) :=
        match seqIn with
        | some sD =>
            let (h', c1) := meetHeader hdrs bid sD
            (h', ch || c1)
        | none => (hdrs, ch)
      let inD := blockEntryDef hdrs1 bid seqIn
      let ((hdrs2, ch2), nextSeq) := propFastInstrs bid blk.instrs inD hdrs1 ch1
      propFastBlocks (bid + 1) nextSeq rest hdrs2 ch2

/-- Untrusted O(N) sparse-header inference (0 fixpoint iterations when `headerIds = []`!). -/
def inferFastHeaders (prog : Cdna3Program) (entryD : DefSet) : List (Nat × DefSet) :=
  let hIds := (collectHeaderIds prog.blocks.length 0 prog.blocks []).reverse
  if hIds.isEmpty then []
  else
    let initHdrs := hIds.map fun t => (t, if t == 0 then entryD else topDefSet)
    let rec loop : Nat → List (Nat × DefSet) → List (Nat × DefSet)
      | 0, hdrs => hdrs
      | fuel + 1, hdrs =>
          let (hdrs', ch) := propFastBlocks 0 (some entryD) prog.blocks hdrs false
          if ch then loop fuel hdrs' else hdrs'
    loop (hIds.length + 3) initHdrs

omit [OpLean.Lang.HwFp] in
private theorem buildFastCertList_length (archName : String) (n : Nat) (headers : List (Nat × DefSet)) :
    ∀ (bid : Nat) (seqIn : Option DefSet) (blks : List Cdna3Block),
      (buildFastCertList archName n headers bid seqIn blks).length = blks.length
  | _, _, [] => rfl
  | bid, seqIn, blk :: rest => by
      simp [buildFastCertList, buildFastCertList_length archName n headers (bid + 1) _ rest]

omit [OpLean.Lang.HwFp] in
private theorem buildFastCertList_lookupHeader (archName : String) (n : Nat)
    (headers : List (Nat × DefSet)) :
    ∀ (blks : List Cdna3Block) (bid : Nat) (seqIn : Option DefSet) (k : Nat) (hD : DefSet),
      k < blks.length →
      lookupHeader headers (bid + k) = some hD →
      (buildFastCertList archName n headers bid seqIn blks)[k]? = some hD
  | [], _, _, _, _, hk, _ => by simp at hk
  | blk :: rest, bid, seqIn, 0, hD, _, hl => by
      simp only [Nat.add_zero] at hl
      simp [buildFastCertList, blockEntryDef, hl]
  | blk :: rest, bid, seqIn, k + 1, hD, hk, hl => by
      simp only [List.length_cons] at hk
      have ih := buildFastCertList_lookupHeader archName n headers rest (bid + 1)
        (fastCheckInstrs archName n bid headers blk.instrs (blockEntryDef headers bid seqIn)).2
        k hD (by omega) (by rw [show bid + 1 + k = bid + (k + 1) by omega]; exact hl)
      simpa [buildFastCertList] using ih

omit [OpLean.Lang.HwFp] in
private theorem blockEntryDef_le_of_hdrOk (headers : List (Nat × DefSet)) (bid : Nat)
    (sD : DefSet)
    (h : (match lookupHeader headers bid, some sD with
          | some hD, some sD' => hD.le sD'
          | _, _ => true) = true) :
    (blockEntryDef headers bid (some sD)).le sD = true := by
  unfold blockEntryDef
  cases hl : lookupHeader headers bid with
  | none => exact DefSet.le_refl sD
  | some hD => simpa [hl] using h

omit [OpLean.Lang.HwFp] in
private theorem fastCheckInstrs_sound {archName : String} {n : Nat}
    {headers : List (Nat × DefSet)} {cert : Array DefSet}
    (hsz : cert.size = n)
    (hHdrAt : ∀ t hD, t < n → lookupHeader headers t = some hD → cert.getD t DefSet.empty = hD) :
    ∀ (bid : Nat) (instrs : List Cdna3Instr) (cur : DefSet),
      (fastCheckInstrs archName n bid headers instrs cur).1 = true →
      (∀ c', (fastCheckInstrs archName n bid headers instrs cur).2 = some c' →
        bid + 1 < n ∧ (cert.getD (bid + 1) DefSet.empty).le c' = true) →
      checkInstrsDefOk archName cert instrs cur = true
  | _, [], _, _, _ => rfl
  | bid, [ins], cur, hok, hnext => by
      simp only [fastCheckInstrs] at hok hnext
      simp only [checkInstrsDefOk, Bool.and_true]
      cases hct : ctrlTarget? ins with
      | none =>
          simp only [hct] at hok ⊢
          simpa using hok
      | some t =>
          simp only [hct] at hok hnext ⊢
          cases ht : (t == bid + 1) with
          | true =>
              simp only [ht, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hok hnext
              have heqt : t = bid + 1 := beq_iff_eq.1 ht
              subst heqt
              obtain ⟨_, hle_next⟩ := hnext _ rfl
              rw [hsz]
              simp only [hok.1, decide_eq_true hok.2, hle_next, Bool.and_self]
          | false =>
              simp only [ht, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true,
                decide_eq_true_eq] at hok
              obtain ⟨hrd, htn, hlk⟩ := hok
              cases hl : lookupHeader headers t with
              | none => simp [hl] at hlk
              | some hD =>
                  simp only [hl] at hlk
                  rw [hHdrAt t hD htn hl]
                  simp [hrd, hsz, htn, hlk]
  | bid, ins :: next :: rest, cur, hok, hnext => by
      simp only [fastCheckInstrs, Bool.and_eq_true] at hok hnext
      obtain ⟨⟨hrd, htgt⟩, hrest⟩ := hok
      have ih := fastCheckInstrs_sound hsz hHdrAt bid (next :: rest)
        (cur.union (instrDefWrites ins)) hrest hnext
      conv_lhs => unfold checkInstrsDefOk
      simp only [hrd, ih, Bool.true_and, Bool.and_true]
      cases hct : ctrlTarget? ins with
      | none => rfl
      | some t =>
          simp only [hct, Bool.and_eq_true, decide_eq_true_eq] at htgt ⊢
          cases hl : lookupHeader headers t with
          | none => simp [hl] at htgt
          | some hD =>
              simp only [hl] at htgt
              rw [hsz, hHdrAt t hD htgt.1 hl]
              exact ⟨htgt.1, htgt.2⟩

omit [OpLean.Lang.HwFp] in
private theorem fastCheckBlocks_sound {archName : String} {n : Nat}
    {headers : List (Nat × DefSet)} {cert : Array DefSet}
    (hsz : cert.size = n)
    (hHdrAt : ∀ t hD, t < n → lookupHeader headers t = some hD → cert.getD t DefSet.empty = hD) :
    ∀ (blks : List Cdna3Block) (bid : Nat) (seqIn : Option DefSet),
      bid + blks.length = n →
      (∀ k, k < blks.length →
        cert.getD (bid + k) DefSet.empty =
          ((buildFastCertList archName n headers bid seqIn blks)[k]?).getD DefSet.empty) →
      fastCheckBlocks archName n headers bid seqIn blks = true →
      checkBlocksDefOk archName cert bid blks = true
  | [], _, _, _, _, _ => rfl
  | blk :: rest, bid, seqIn, hsum, hcertAt, hok => by
      simp only [fastCheckBlocks, Bool.and_eq_true] at hok
      obtain ⟨⟨hhdr, hblk⟩, hrest⟩ := hok
      have hcert_bid : cert.getD bid DefSet.empty = blockEntryDef headers bid seqIn := by
        have h0 := hcertAt 0 (by simp)
        simpa [buildFastCertList] using h0
      have hnext_ok :
          ∀ c', (fastCheckInstrs archName n bid headers blk.instrs
              (blockEntryDef headers bid seqIn)).2 = some c' →
            bid + 1 < n ∧ (cert.getD (bid + 1) DefSet.empty).le c' = true := by
        intro c' hc'
        cases rest with
        | nil =>
            exfalso
            have hn_eq : bid + 1 = n := by simpa using hsum
            have hlt : bid + 1 < n := by
              clear hcertAt hcert_bid hrest hhdr
              generalize blockEntryDef headers bid seqIn = cur0 at hblk hc'
              generalize blk.instrs = instrs at hblk hc'
              induction instrs generalizing cur0 with
              | nil => simp [fastCheckInstrs] at hc'
              | cons a as iha =>
                  cases as with
                  | nil =>
                      simp only [fastCheckInstrs] at hblk hc'
                      cases hct : ctrlTarget? a with
                      | none => simp [hct] at hc'
                      | some t =>
                          simp only [hct] at hblk hc'
                          split at hc'
                          · rename_i ht
                            simp only [ht, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hblk
                            exact hblk.2
                          · simp at hc'
                  | cons b bs =>
                      simp only [fastCheckInstrs, Bool.and_eq_true] at hblk hc'
                      exact iha _ hblk.2 hc'
            omega
        | cons blk1 rest1 =>
            have hlt : bid + 1 < n := by simp at hsum; omega
            have hcert1 : cert.getD (bid + 1) DefSet.empty =
                blockEntryDef headers (bid + 1) (some c') := by
              have h1 := hcertAt 1 (by simp)
              simpa [buildFastCertList, hc'] using h1
            simp only [fastCheckBlocks, hc', Bool.and_eq_true] at hrest
            rw [hcert1]
            exact ⟨hlt, blockEntryDef_le_of_hdrOk headers (bid + 1) c' hrest.1.1⟩
      have hInstrOk : checkInstrsDefOk archName cert blk.instrs (cert.getD bid DefSet.empty) = true := by
        rw [hcert_bid]
        exact fastCheckInstrs_sound hsz hHdrAt bid blk.instrs _ hblk hnext_ok
      have hRestOk := fastCheckBlocks_sound hsz hHdrAt rest (bid + 1) _
        (by simp at hsum; omega)
        (fun k hk => by
          have hk1 := hcertAt (k + 1) (by simp; omega)
          rw [show bid + 1 + k = bid + (k + 1) by omega]
          simpa [buildFastCertList] using hk1)
        hrest
      simp only [checkBlocksDefOk, hInstrOk, hRestOk, Bool.and_self]

omit [OpLean.Lang.HwFp] in
/-- **Soundness of `fastDefUseCheck` (`fastDefUseCheck_sound`).** Any program passing the linear-time
sparse-header check `fastDefUseCheck prog entryD headers = true` has a concrete `Array DefSet`
certificate passing `defUseCheck prog entryD cert = true`. -/
theorem fastDefUseCheck_sound {prog : Cdna3Program} {entryD : DefSet}
    {headers : List (Nat × DefSet)}
    (h : fastDefUseCheck prog entryD headers = true) :
    ∃ cert : Array DefSet, defUseCheck prog entryD cert = true := by
  let L := buildFastCertList prog.arch prog.blocks.length headers 0 (some entryD) prog.blocks
  let cert : Array DefSet := Array.mk L
  have hlen : L.length = prog.blocks.length :=
    buildFastCertList_length prog.arch prog.blocks.length headers 0 (some entryD) prog.blocks
  have hsz : cert.size = prog.blocks.length := hlen
  have hgetD : ∀ k, cert.getD k DefSet.empty = (L[k]?).getD DefSet.empty := by
    intro k
    unfold Array.getD
    by_cases hk : k < cert.size
    · have hkL : k < L.length := hk
      simp only [hk, ↓reduceDIte, List.getElem?_eq_getElem hkL, Option.getD_some]
      rfl
    · have hkL : ¬ k < L.length := hk
      have hnone : L[k]? = none := List.getElem?_eq_none (Nat.le_of_not_lt hkL)
      simp [hk, hnone]
  have hHdrAt : ∀ t hD, t < prog.blocks.length → lookupHeader headers t = some hD →
      cert.getD t DefSet.empty = hD := by
    intro t hD ht hl
    rw [hgetD t]
    have hsome := buildFastCertList_lookupHeader prog.arch prog.blocks.length headers
      prog.blocks 0 (some entryD) t hD ht (by simpa using hl)
    simp [L, hsome]
  refine ⟨cert, ?_⟩
  simp only [defUseCheck, hsz, beq_self_eq_true, Bool.true_and, Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨?_, ?_⟩
  · intro hpos
    cases hblks : prog.blocks with
    | nil => simp [hblks] at hpos
    | cons b0 bs =>
        have h0 : cert.getD 0 DefSet.empty = blockEntryDef headers 0 (some entryD) := by
          rw [hgetD 0]
          simp [L, hblks, buildFastCertList]
        rw [h0]
        unfold fastDefUseCheck at h
        rw [hblks] at h
        simp only [fastCheckBlocks, Bool.and_eq_true] at h
        exact blockEntryDef_le_of_hdrOk headers 0 entryD h.1.1
  · exact fastCheckBlocks_sound hsz hHdrAt prog.blocks 0 (some entryD) (by simp)
      (fun k _ => by simpa using hgetD k) h

/-- Fast O(N) must-define-before-use check on `prog` from `entryDefs prog.abi`. -/
def progDefUseOk (prog : Cdna3Program) : Bool :=
  fastDefUseCheck prog (entryDefs prog.abi) (inferFastHeaders prog (entryDefs prog.abi))

/-- Decidable must-define-before-use check on `vk.compiled`. -/
def VerifiedKernel.defUseOk (vk : VerifiedKernel) : Bool :=
  progDefUseOk vk.compiled

omit [OpLean.Lang.HwFp] in
theorem progDefUseOk_exists_cert {prog : Cdna3Program} (h : progDefUseOk prog = true) :
    ∃ cert, defUseCheck prog (entryDefs prog.abi) cert = true :=
  fastDefUseCheck_sound h

/-- **Hardware-faithful emitted-binary `DefUse` transfer (`InflightFtRun vk.emitted`, arbitrary `ldsInit`).**
For any `vk : VerifiedKernel` passing `defUseCheck` and `progInflightWf vk.compiled = true`, any
complete free-running asynchronous in-flight execution of `vk.emitted` from **any** hardware launch
state `stLaunch` satisfying `AbiLaunchAgreeLds` (with arbitrary per-wave/per-lane junk in non-ABI
VGPRs, non-ABI SGPRs, reserved `UserSGPRInit16Bug` padding SGPRs, AGPRs, and `scc`, and arbitrary
`ldsInit`) produces the exact same final `hbm` and `lds` as a canonical `InflightRun vk.compiled`
from `abiInitBvWorkgroupStateLds`. -/
theorem inflightFtRun_emitted_defTransfer {NW : Nat} (vk : VerifiedKernel)
    {cert : Array DefSet}
    (hDU : defUseCheck vk.compiled (entryDefs vk.compiled.abi) cert = true)
    (hWf : progInflightWf vk.compiled = true)
    {hbm : BitVec 64 → BitVec 32} {ldsInit : Nat → BitVec 32}
    {kernarg : Nat → BitVec 32} {wgX wgY wgZ : BitVec 32}
    {stLaunch stF : BvWorkgroupState NW 32}
    (hL : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm ldsInit kernarg
      wgX wgY wgZ stLaunch)
    (hRun : InflightFtRun vk.emitted stLaunch stF) :
    ∃ stF₀,
      InflightRun vk.compiled
        (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) stF₀ ∧
      stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds := by
  obtain ⟨st₀', hInit, hRun'⟩ := vk.emitted_inflightRun_anyLaunch hL hRun
  exact inflightRun_defTransfer hDU vk.compiled_cfgSafe hWf (fun _ ins _ => wmmaLanesOk_32 ins)
    hInit hRun'

/-- Specialization of `inflightFtRun_emitted_defTransfer` to `vk.defUseOk = true`. -/
theorem VerifiedKernel.emitted_defTransfer_of_defUseOk {NW : Nat} (vk : VerifiedKernel)
    (hDU : vk.defUseOk = true)
    (hWf : progInflightWf vk.compiled = true)
    {hbm : BitVec 64 → BitVec 32} {ldsInit : Nat → BitVec 32}
    {kernarg : Nat → BitVec 32} {wgX wgY wgZ : BitVec 32}
    {stLaunch stF : BvWorkgroupState NW 32}
    (hL : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm ldsInit kernarg
      wgX wgY wgZ stLaunch)
    (hRun : InflightFtRun vk.emitted stLaunch stF) :
    ∃ stF₀,
      InflightRun vk.compiled
        (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) stF₀ ∧
      stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds := by
  obtain ⟨cert, hCert⟩ := progDefUseOk_exists_cert hDU
  exact inflightFtRun_emitted_defTransfer vk hCert hWf hL hRun

/-- **Constructive forward existence on `vk.emitted` from ANY hardware launch state `stLaunch`.**
Given any `CfgAsyncRun vk.compiled` from `abiInitBvWorkgroupStateLds`, `cfgAsyncRun_defTransfer`
and `VerifiedKernel.emitted_inflightFtRun_of_cfgAsyncRun_any` construct a complete
`InflightFtRun vk.emitted stLaunch stF` with `stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds`! -/
theorem inflightFtRun_emitted_anyLaunch_of_cfgAsyncRun {NW : Nat} (vk : VerifiedKernel)
    {cert : Array DefSet}
    (hDU : defUseCheck vk.compiled (entryDefs vk.compiled.abi) cert = true)
    (hWf : progInflightWf vk.compiled = true)
    {hbm : BitVec 64 → BitVec 32} {ldsInit : Nat → BitVec 32}
    {kernarg : Nat → BitVec 32} {wgX wgY wgZ : BitVec 32}
    {stLaunch stF₀ : BvWorkgroupState NW 32}
    (hL : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm ldsInit kernarg
      wgX wgY wgZ stLaunch)
    (hCfg₀ : CfgAsyncRun vk.compiled
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) stF₀) :
    ∃ stF,
      InflightFtRun vk.emitted stLaunch stF ∧ stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds := by
  have hpad : vk.emitted.userSgprPad = gfx11UserSgprPad vk.compiledOptimized :=
    gfx11EmitStage_userSgprPad vk.compiledOptimized rfl
  have habi : vk.compiledOptimized.abi = vk.compiled.abi := rfl
  have hL' : AbiLaunchAgreeLds (gfx11UserSgprPad vk.compiledOptimized) vk.compiledOptimized.abi
      hbm ldsInit kernarg wgX wgY wgZ stLaunch := by
    simpa [hpad, habi] using hL
  have hInitSymm :
      InitAgree vk.compiled.abi
        (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ)
        (postPrologueWg vk.compiledOptimized stLaunch) := by
    obtain ⟨hH, hLds, hK, hW⟩ := postPrologueWg_initAgree_lds vk.compiledOptimized hL'
    exact ⟨hH.symm, hLds.symm, hK.symm, fun w => (hW w).symm⟩
  obtain ⟨stF, hCfgLaunch, hHbmEq, hLdsEq⟩ :=
    cfgAsyncRun_defTransfer hDU hWf (fun _ ins _ => wmmaLanesOk_32 ins) hInitSymm hCfg₀
  exact ⟨stF, vk.emitted_inflightFtRun_of_cfgAsyncRun_any hWf stLaunch stF hCfgLaunch,
    hHbmEq.symm, hLdsEq.symm⟩

-- ===========================================================================
-- 3. LDS-Read-Free HBM Independence (`progNoLdsRead`)
-- ===========================================================================

/-- Decidable check that no instruction in `prog` reads from LDS (`ds_read*`). For kernels with
`progNoLdsRead prog = true` (all elementwise, pack, SwiGLU, RoPE, and single-pass kernels), final
`hbm` is unconditionally independent of `ldsInit`! -/
def instrReadsLds : Cdna3Instr → Bool
  | .dsRead _ _ _ _ => true
  | _ => false

def progNoLdsRead (prog : Cdna3Program) : Bool :=
  prog.blocks.all fun blk => blk.instrs.all fun ins => !instrReadsLds ins

omit [OpLean.Lang.HwFp] in
private theorem progNoLdsRead_at {prog : Cdna3Program} (h : progNoLdsRead prog = true)
    {p : CfgPos} {ins : Cdna3Instr} (hins : cfgInstrAt prog p = some ins) :
    instrReadsLds ins = false := by
  unfold cfgInstrAt at hins
  cases hb : prog.blocks[p.1]? with
  | none => rw [hb] at hins; cases hins
  | some blk =>
      rw [hb] at hins
      have h1 := List.all_eq_true.1 h blk (List.mem_of_getElem? hb)
      have h2 := List.all_eq_true.1 h1 ins (List.mem_of_getElem? hins)
      simpa using h2

private theorem bvReadSpanDword_with_lds {W : Nat} (v : BvWaveState W) (sp : GRegSpan)
    (l : Fin W) (d : Nat) (lds' : Nat → BitVec 32) :
    bvReadSpanDword { v with «lds» := lds' } sp l d = bvReadSpanDword v sp l d := by
  cases sp.kind <;> rfl

private theorem bvEvalValuSrc_with_lds {W : Nat} (v : BvWaveState W) (l : Fin W)
    (s : GValuSrc) (lds' : Nat → BitVec 32) :
    bvEvalValuSrc { v with «lds» := lds' } l s = bvEvalValuSrc v l s := by
  cases s <;> rfl

private theorem bvWriteSpanDwords_with_lds {W : Nat} (v : BvWaveState W) (sp : GRegSpan)
    (count : Nat) (vals : Fin W → Nat → BitVec 32) (lds' : Nat → BitVec 32) :
    bvWriteSpanDwords { v with «lds» := lds' } sp count vals =
      { bvWriteSpanDwords v sp count vals with «lds» := lds' } := by
  unfold bvWriteSpanDwords
  generalize List.range count = ds
  induction ds generalizing v with
  | nil => rfl
  | cons d rest ih =>
      simp only [List.foldl_cons]
      cases hsk : sp.kind with
      | «vgpr» => simpa [hsk] using ih { v with vgprs := bvSetLaneReg v.vgprs (sp.base + d) (fun l => vals l d) }
      | «agpr» => simpa [hsk] using ih { v with agprs := bvSetLaneReg v.agprs (sp.base + d) (fun l => vals l d) }
      | «sgpr» =>
          simpa [hsk] using ih
            { v with sgprs := bvSetIdx v.sgprs (sp.base + d) (if hW : 0 < W then vals ⟨0, hW⟩ d else 0#32) }

private theorem bvLoadKernargs_with_lds {W : Nat} (v : BvWaveState W)
    (sdst count sbase offset : Nat) (lds' : Nat → BitVec 32) :
    bvLoadKernargs { v with «lds» := lds' } sdst count sbase offset =
      { bvLoadKernargs v sdst count sbase offset with «lds» := lds' } := by
  unfold bvLoadKernargs
  dsimp only
  have hfold : ∀ (ds : List Nat) (u : BvWaveState W) (ka : Nat → BitVec 32) (baseAddr : Nat),
      ds.foldl (fun cur d => { cur with sgprs := bvSetIdx cur.sgprs (sdst + d) (ka (baseAddr + 4 * d)) })
        { u with «lds» := lds' } =
      { ds.foldl (fun cur d => { cur with sgprs := bvSetIdx cur.sgprs (sdst + d) (ka (baseAddr + 4 * d)) })
        u with «lds» := lds' } := by
    intro ds
    induction ds with
    | nil => intro u _ _; rfl
    | cons d rest ih =>
        intro u ka baseAddr
        simp only [List.foldl_cons]
        exact ih { u with sgprs := bvSetIdx u.sgprs (sdst + d) (ka (baseAddr + 4 * d)) } ka baseAddr
  exact hfold (List.range count) v v.kernarg ((bvAddr64 (v.sgprs sbase) (v.sgprs (sbase + 1))).toNat + offset)

private theorem execWmma16x16x16Bf16_with_lds {W : Nat} (v : BvWaveState W)
    (vdst srcA srcB accSrc : GRegSpan) (lds' : Nat → BitVec 32) :
    execWmma16x16x16Bf16 { v with «lds» := lds' } vdst srcA srcB accSrc =
      { execWmma16x16x16Bf16 v vdst srcA srcB accSrc with «lds» := lds' } := by
  unfold execWmma16x16x16Bf16
  split
  · simp [bvWriteSpanDwords_with_lds, bvReadSpanDword_with_lds]
  · rfl

private theorem privWriteSpan_congr {W : Nat} (cur : BvWavePriv W) (sp : GRegSpan) (n : Nat)
    {v₁ v₂ : BvWaveState W}
    (hVg : v₁.vgprs = v₂.vgprs) (hAg : v₁.agprs = v₂.agprs) (hSg : v₁.sgprs = v₂.sgprs) :
    privWriteSpan cur sp n v₁ = privWriteSpan cur sp n v₂ := by
  unfold privWriteSpan
  have hrd : (fun l d => bvReadSpanDword v₁ sp l d) = (fun l d => bvReadSpanDword v₂ sp l d) := by
    funext l d; cases sp.kind <;> simp [bvReadSpanDword, hVg, hAg, hSg]
  rw [hrd]
  have hfold : ∀ (ds : List Nat) (a b : BvWaveState W),
      a.vgprs = b.vgprs → a.agprs = b.agprs → a.sgprs = b.sgprs → a.scc = b.scc →
      privOfWaveState (ds.foldl (fun cur' d =>
        match sp.kind with
        | .vgpr => { cur' with vgprs := bvSetLaneReg cur'.vgprs (sp.base + d) (fun l => bvReadSpanDword v₂ sp l d) }
        | .agpr => { cur' with agprs := bvSetLaneReg cur'.agprs (sp.base + d) (fun l => bvReadSpanDword v₂ sp l d) }
        | .sgpr =>
            let sv := if hW : 0 < W then bvReadSpanDword v₂ sp ⟨0, hW⟩ d else 0#32
            { cur' with sgprs := bvSetIdx cur'.sgprs (sp.base + d) sv }) a) =
      privOfWaveState (ds.foldl (fun cur' d =>
        match sp.kind with
        | .vgpr => { cur' with vgprs := bvSetLaneReg cur'.vgprs (sp.base + d) (fun l => bvReadSpanDword v₂ sp l d) }
        | .agpr => { cur' with agprs := bvSetLaneReg cur'.agprs (sp.base + d) (fun l => bvReadSpanDword v₂ sp l d) }
        | .sgpr =>
            let sv := if hW : 0 < W then bvReadSpanDword v₂ sp ⟨0, hW⟩ d else 0#32
            { cur' with sgprs := bvSetIdx cur'.sgprs (sp.base + d) sv }) b) := by
    intro ds
    induction ds with
    | nil =>
        intro a b hv ha hs hc
        simp [privOfWaveState, hv, ha, hs, hc]
    | cons d rest ih =>
        intro a b hv ha hs hc
        simp only [List.foldl_cons]
        cases hsk : sp.kind with
        | «vgpr» =>
            simpa [hsk] using ih
              { a with vgprs := bvSetLaneReg a.vgprs (sp.base + d) (fun l => bvReadSpanDword v₂ sp l d) }
              { b with vgprs := bvSetLaneReg b.vgprs (sp.base + d) (fun l => bvReadSpanDword v₂ sp l d) }
              (by simp [hv]) ha hs hc
        | «agpr» =>
            simpa [hsk] using ih
              { a with agprs := bvSetLaneReg a.agprs (sp.base + d) (fun l => bvReadSpanDword v₂ sp l d) }
              { b with agprs := bvSetLaneReg b.agprs (sp.base + d) (fun l => bvReadSpanDword v₂ sp l d) }
              hv (by simp [ha]) hs hc
        | «sgpr» =>
            let sv := if hW : 0 < W then bvReadSpanDword v₂ sp ⟨0, hW⟩ d else 0#32
            simpa [hsk] using ih
              { a with sgprs := bvSetIdx a.sgprs (sp.base + d) sv }
              { b with sgprs := bvSetIdx b.sgprs (sp.base + d) sv }
              hv ha (by simp [hs]) hc
  exact hfold (List.range n) _ _ rfl rfl rfl rfl

private theorem execBvInstr_with_lds_noRead {W : Nat} {ins : Cdna3Instr}
    (hnr : instrReadsLds ins = false) (v : BvWaveState W) (lds' : Nat → BitVec 32) :
    (execBvInstr ins { v with «lds» := lds' }).hbm = (execBvInstr ins v).hbm ∧
    (execBvInstr ins { v with «lds» := lds' }).vgprs = (execBvInstr ins v).vgprs ∧
    (execBvInstr ins { v with «lds» := lds' }).agprs = (execBvInstr ins v).agprs ∧
    (execBvInstr ins { v with «lds» := lds' }).sgprs = (execBvInstr ins v).sgprs ∧
    (execBvInstr ins { v with «lds» := lds' }).scc = (execBvInstr ins v).scc := by
  cases ins <;>
    first
    | (simp [instrReadsLds] at hnr; done)
    | (simp [execBvInstr, bvWriteSpanDwords_with_lds, bvReadSpanDword_with_lds, bvEvalValuSrc_with_lds, bvLoadKernargs_with_lds, execWmma16x16x16Bf16_with_lds];
       try (split <;> simp))

private structure NoLdsRel {NW W : Nat} (_archName : String) (s₁ s₂ : InflightState NW W) : Prop where
  pos_eq : s₁.pos = s₂.pos
  hbm_eq : s₁.wg.hbm = s₂.wg.hbm
  kernarg_eq : s₁.wg.kernarg = s₂.wg.kernarg
  waves_eq : s₁.wg.waves = s₂.wg.waves
  pend_rel : ∀ w : Fin NW,
    List.Forall₂
      (fun e₁ e₂ =>
        e₁.ins = e₂.ins ∧ e₁.queue = e₂.queue ∧ e₁.issueRegs = e₂.issueRegs ∧
        instrReadsLds e₁.ins = false ∧
        ((e₁.result = none ∧ e₂.result = none) ∨
         ∃ v₁ v₂, e₁.result = some v₁ ∧ e₂.result = some v₂ ∧
           v₁.vgprs = v₂.vgprs ∧ v₁.agprs = v₂.agprs ∧ v₁.sgprs = v₂.sgprs))
      (s₁.pend w) (s₂.pend w)

private theorem noLdsRel_queueCount {W : Nat} {R : InflightOp W → InflightOp W → Prop}
    (hq : ∀ {a b}, R a b → a.queue = b.queue) (q : MemQueue)
    {L₁ L₂ : List (InflightOp W)} (h : List.Forall₂ R L₁ L₂) :
    queueCount q L₁ = queueCount q L₂ := by
  induction h with
  | nil => rfl
  | @cons a b _ _ hab _ ih =>
      simp only [queueCount, List.filter_cons, hq hab]
      cases (b.queue == q) <;> simp [queueCount] at ih ⊢ <;> omega

private theorem noLdsRel_getElem?_left {α : Type _} {R : α → α → Prop}
    {L₁ L₂ : List α} (h : List.Forall₂ R L₁ L₂) :
    ∀ {i : Nat} {a : α}, L₁[i]? = some a → ∃ b, L₂[i]? = some b ∧ R a b := by
  induction h with
  | nil => intro i _ hg; simp at hg
  | cons hab _ ih =>
      intro i a hg
      cases i with
      | zero => exact ⟨_, rfl, (Option.some.inj hg) ▸ hab⟩
      | succ i' => exact ih hg

private theorem noLdsRel_getElem?_right {α : Type _} {R : α → α → Prop}
    {L₁ L₂ : List α} (h : List.Forall₂ R L₁ L₂) :
    ∀ {i : Nat} {b : α}, L₂[i]? = some b → ∃ a, L₁[i]? = some a ∧ R a b := by
  induction h with
  | nil => intro i _ hg; simp at hg
  | cons hab _ ih =>
      intro i b hg
      cases i with
      | zero => exact ⟨_, rfl, (Option.some.inj hg) ▸ hab⟩
      | succ i' => exact ih hg

private theorem noLdsRel_append_one {α : Type _} {R : α → α → Prop}
    {L₁ L₂ : List α} (h : List.Forall₂ R L₁ L₂) {a b : α} (hab : R a b) :
    List.Forall₂ R (L₁ ++ [a]) (L₂ ++ [b]) := by
  induction h with
  | nil => exact .cons hab .nil
  | cons h0 _ ih => exact .cons h0 ih

private theorem noLdsRel_set {α : Type _} {R : α → α → Prop}
    {L₁ L₂ : List α} (h : List.Forall₂ R L₁ L₂) :
    ∀ (i : Nat) {a' b' : α}, R a' b' → List.Forall₂ R (L₁.set i a') (L₂.set i b') := by
  induction h with
  | nil => intro _ _ _ _; simp
  | cons hab hrest ih =>
      intro i a' b' hr
      cases i with
      | zero => exact .cons hr hrest
      | succ i' => exact .cons hab (ih i' hr)

private theorem noLdsRel_eraseIdx {α : Type _} {R : α → α → Prop}
    {L₁ L₂ : List α} (h : List.Forall₂ R L₁ L₂) :
    ∀ (i : Nat), List.Forall₂ R (L₁.eraseIdx i) (L₂.eraseIdx i) := by
  induction h with
  | nil => intro _; simp
  | cons hab hrest ih =>
      intro i
      cases i with
      | zero => exact hrest
      | succ i' => exact .cons hab (ih i')

/-- For any program with `progNoLdsRead prog = true`, `InflightRun prog` produces the exact same
final `hbm` and wave private registers regardless of the initial `lds` contents! -/
theorem inflightRun_noLdsRead_ldsIndep {NW W : Nat} {prog : Cdna3Program}
    (hNoLds : progNoLdsRead prog = true)
    {st₁ st₂ stF₁ : BvWorkgroupState NW W}
    (hHbm : st₁.hbm = st₂.hbm) (hKa : st₁.kernarg = st₂.kernarg) (hWaves : st₁.waves = st₂.waves)
    (hRun : InflightRun prog st₁ stF₁) :
    ∃ stF₂, InflightRun prog st₂ stF₂ ∧ stF₁.hbm = stF₂.hbm ∧ stF₁.waves = stF₂.waves := by
  have hStep : ∀ {s₁ s₂ s₁' : InflightState NW W},
      NoLdsRel prog.arch s₁ s₂ → InflightStep prog s₁ s₁' →
      ∃ s₂', InflightStep prog s₂ s₂' ∧ NoLdsRel prog.arch s₁' s₂' := by
    intro s₁ s₂ s₁' hRel hs
    cases hs with
    | fallOff w p hp hnone =>
        have hp₂ : s₂.pos w = some p := by rw [← hRel.pos_eq]; exact hp
        exact ⟨_, InflightStep.fallOff s₂ w p hp₂ hnone,
          ⟨by simp [hRel.pos_eq], hRel.hbm_eq, hRel.kernarg_eq, hRel.waves_eq, hRel.pend_rel⟩⟩
    | «barrier» hbar hexist =>
        have hbar₂ : ∀ w p, s₂.pos w = some p → cfgInstrAt prog p = some .sBarrier := by
          rw [← hRel.pos_eq]; exact hbar
        have hexist₂ : ∃ w, s₂.pos w ≠ none := by rw [← hRel.pos_eq]; exact hexist
        exact ⟨_, InflightStep.barrier s₂ hbar₂ hexist₂,
          ⟨by simp [hRel.pos_eq], hRel.hbm_eq, hRel.kernarg_eq, hRel.waves_eq, hRel.pend_rel⟩⟩
    | waitcnt w p vm lgkm hp hins hvm hlg =>
        have hp₂ : s₂.pos w = some p := by rw [← hRel.pos_eq]; exact hp
        have hvm₂ : queueCount .vm (s₂.pend w) ≤ vm := by
          rwa [← noLdsRel_queueCount (fun h => h.2.1) .vm (hRel.pend_rel w)]
        have hlg₂ : queueCount .lgkm (s₂.pend w) ≤ lgkm := by
          rwa [← noLdsRel_queueCount (fun h => h.2.1) .lgkm (hRel.pend_rel w)]
        exact ⟨_, InflightStep.waitcnt s₂ w p vm lgkm hp₂ hins hvm₂ hlg₂,
          ⟨by simp [hRel.pos_eq], hRel.hbm_eq, hRel.kernarg_eq, hRel.waves_eq, hRel.pend_rel⟩⟩
    | waitVs w p k hp hins hvs =>
        have hp₂ : s₂.pos w = some p := by rw [← hRel.pos_eq]; exact hp
        have hvs₂ : queueCount .vs (s₂.pend w) ≤ k := by
          rwa [← noLdsRel_queueCount (fun h => h.2.1) .vs (hRel.pend_rel w)]
        exact ⟨_, InflightStep.waitVs s₂ w p k hp₂ hins hvs₂,
          ⟨by simp [hRel.pos_eq], hRel.hbm_eq, hRel.kernarg_eq, hRel.waves_eq, hRel.pend_rel⟩⟩
    | exec w p ins hp hins hq hsync =>
        have hp₂ : s₂.pos w = some p := by rw [← hRel.pos_eq]; exact hp
        have hnr := progNoLdsRead_at hNoLds hins
        have hv_eq : waveView s₂.wg w = { waveView s₁.wg w with «lds» := s₂.wg.lds } := by
          simp [waveView, hRel.hbm_eq, hRel.kernarg_eq, hRel.waves_eq]
        obtain ⟨hH', hVg', hAg', hSg', hScc'⟩ :=
          execBvInstr_with_lds_noRead hnr (waveView s₁.wg w) s₂.wg.lds
        rw [← hv_eq] at hH' hVg' hAg' hSg' hScc'
        refine ⟨_, InflightStep.exec s₂ w p ins hp₂ hins hq hsync,
          ⟨?_, hH'.symm, hRel.kernarg_eq, ?_, hRel.pend_rel⟩⟩
        · simp [hRel.pos_eq, hScc']
        · funext u
          by_cases hu : u = w
          · subst hu
            simp [applyWaveResult, privOfWaveState, hVg', hAg', hSg', hScc']
          · simp [applyWaveResult, hu, hRel.waves_eq]
    | issue w p ins q hp hins hq =>
        have hp₂ : s₂.pos w = some p := by rw [← hRel.pos_eq]; exact hp
        have hnr := progNoLdsRead_at hNoLds hins
        refine ⟨_, InflightStep.issue s₂ w p ins q hp₂ hins hq,
          ⟨by simp [hRel.pos_eq, hRel.waves_eq], hRel.hbm_eq, hRel.kernarg_eq, hRel.waves_eq, ?_⟩⟩
        intro u
        dsimp only
        by_cases hu : u = w
        · subst hu
          simp only [updWave_self]
          exact noLdsRel_append_one (hRel.pend_rel u)
            ⟨rfl, rfl, by rw [hRel.waves_eq], hnr, Or.inl ⟨rfl, rfl⟩⟩
        · simp only [updWave_ne _ _ hu]; exact hRel.pend_rel u
    | perform w i e₁ hget₁ hpo₁ =>
        obtain ⟨e₂, hget₂, hins, hq_eq, hiss, hnr, hres⟩ :=
          noLdsRel_getElem?_left (hRel.pend_rel w) hget₁
        have he₂_none : e₂.result = none := by
          rcases hres with ⟨_, h2⟩ | ⟨_, _, h1, _, _⟩
          · exact h2
          · rw [hpo₁.1] at h1; cases h1
        have hfp_eq : ∀ {j : Nat} {x₁ x₂ : InflightOp W},
            (s₁.pend w)[j]? = some x₁ → (s₂.pend w)[j]? = some x₂ →
            x₁.ins = x₂.ins → x₁.issueRegs = x₂.issueRegs →
            x₁.fp (s₁.wg.waves w) = x₂.fp (s₂.wg.waves w) := by
          intro j x₁ x₂ _ _ hi his
          simp [InflightOp.fp, InflightOp.operandRegs, hi, his, hRel.waves_eq]
        have hpo₂ : PerformOk (s₂.pend w) (s₂.wg.waves w) i e₂ := by
          refine ⟨he₂_none, fun j hj x₂ hx₂ hx₂_none => ?_⟩
          obtain ⟨x₁, hx₁, hx_ins, _, hx_iss, _, hx_res⟩ :=
            noLdsRel_getElem?_right (hRel.pend_rel w) hx₂
          have hx₁_none : x₁.result = none := by
            rcases hx_res with ⟨h1, _⟩ | ⟨_, _, _, h2, _⟩
            · exact h1
            · rw [hx₂_none] at h2; cases h2
          rw [← hfp_eq hx₁ hx₂ hx_ins hx_iss, ← hfp_eq hget₁ hget₂ hins hiss]
          exact hpo₁.2 j hj x₁ hx₁ hx₁_none
        have hv_eq : wgViewWith s₂.wg (e₂.operandRegs (s₂.wg.waves w)) =
            { wgViewWith s₁.wg (e₁.operandRegs (s₁.wg.waves w)) with «lds» := s₂.wg.lds } := by
          simp [wgViewWith, InflightOp.operandRegs, ← hins, hiss, hRel.waves_eq,
            hRel.hbm_eq, hRel.kernarg_eq]
        obtain ⟨hH', hVg', hAg', hSg', _⟩ :=
          execBvInstr_with_lds_noRead hnr (wgViewWith s₁.wg (e₁.operandRegs (s₁.wg.waves w))) s₂.wg.lds
        have hperf_eq :
            (e₂.perform s₂.wg (s₂.wg.waves w)).hbm = (e₁.perform s₁.wg (s₁.wg.waves w)).hbm ∧
            (e₂.perform s₂.wg (s₂.wg.waves w)).vgprs = (e₁.perform s₁.wg (s₁.wg.waves w)).vgprs ∧
            (e₂.perform s₂.wg (s₂.wg.waves w)).agprs = (e₁.perform s₁.wg (s₁.wg.waves w)).agprs ∧
            (e₂.perform s₂.wg (s₂.wg.waves w)).sgprs = (e₁.perform s₁.wg (s₁.wg.waves w)).sgprs := by
          unfold InflightOp.perform
          rw [← hins, hv_eq]
          exact ⟨hH', hVg', hAg', hSg'⟩
        refine ⟨_, InflightStep.perform s₂ w i e₂ hget₂ hpo₂,
          ⟨hRel.pos_eq, hperf_eq.1.symm, hRel.kernarg_eq, hRel.waves_eq, ?_⟩⟩
        intro u
        dsimp only
        by_cases hu : u = w
        · subst hu
          simp only [updWave_self]
          exact noLdsRel_set (hRel.pend_rel u) i
            ⟨hins, hq_eq, hiss, hnr,
             Or.inr ⟨_, _, rfl, rfl, hperf_eq.2.1.symm, hperf_eq.2.2.1.symm, hperf_eq.2.2.2.symm⟩⟩
        · simp only [updWave_ne _ _ hu]; exact hRel.pend_rel u
    | retire w i e₁ v₁ hget₁ hres₁ hro₁ =>
        obtain ⟨e₂, hget₂, hins, hq_eq, _, _, hres⟩ :=
          noLdsRel_getElem?_left (hRel.pend_rel w) hget₁
        obtain ⟨v₂, hres₂, hVg, hAg, hSg⟩ : ∃ v₂, e₂.result = some v₂ ∧
            v₁.vgprs = v₂.vgprs ∧ v₁.agprs = v₂.agprs ∧ v₁.sgprs = v₂.sgprs := by
          rcases hres with ⟨h1, _⟩ | ⟨v₁', v₂, h1, h2, hv, ha, hs⟩
          · rw [hres₁] at h1; cases h1
          · rw [hres₁] at h1; obtain rfl := Option.some.inj h1; exact ⟨v₂, h2, hv, ha, hs⟩
        have hro₂ : RetireOrderOk (s₂.pend w) i e₂ := by
          unfold RetireOrderOk at hro₁ ⊢
          rw [← hq_eq, ← hins]
          cases hqe : e₁.queue with
          | lgkm =>
              rw [hqe] at hro₁
              rcases hro₁ with hsm | hall
              · exact Or.inl hsm
              · refine Or.inr (fun j hj x₂ hx₂ hxq₂ => ?_)
                obtain ⟨x₁, hx₁, hxi, hxq, _⟩ := noLdsRel_getElem?_right (hRel.pend_rel w) hx₂
                rw [← hxi]; exact hall j hj x₁ hx₁ (hxq.trans hxq₂)
          | vm =>
              rw [hqe] at hro₁
              intro j hj x₂ hx₂
              obtain ⟨x₁, hx₁, _, hxq, _⟩ := noLdsRel_getElem?_right (hRel.pend_rel w) hx₂
              rw [← hxq]; exact hro₁ j hj x₁ hx₁
          | vs =>
              rw [hqe] at hro₁
              intro j hj x₂ hx₂
              obtain ⟨x₁, hx₁, _, hxq, _⟩ := noLdsRel_getElem?_right (hRel.pend_rel w) hx₂
              rw [← hxq]; exact hro₁ j hj x₁ hx₁
        have hret_eq : retireRegs e₁.ins (s₁.wg.waves w) v₁ = retireRegs e₂.ins (s₂.wg.waves w) v₂ := by
          rw [← hins, hRel.waves_eq]
          cases e₁.ins <;> simp [retireRegs, privWriteSpan_congr _ _ _ hVg hAg hSg, hSg]
        refine ⟨_, InflightStep.retire s₂ w i e₂ v₂ hget₂ hres₂ hro₂,
          ⟨hRel.pos_eq, hRel.hbm_eq, hRel.kernarg_eq, ?_, ?_⟩⟩
        · funext u
          dsimp only
          by_cases hu : u = w
          · subst hu; simp [updWave, hret_eq]
          · simp [updWave, hu, hRel.waves_eq]
        · intro u
          dsimp only
          by_cases hu : u = w
          · subst hu; simp only [updWave_self]; exact noLdsRel_eraseIdx (hRel.pend_rel u) i
          · simp only [updWave_ne _ _ hu]; exact hRel.pend_rel u
  have hExec : ∀ {s₁ t₁ s₂ : InflightState NW W},
      NoLdsRel prog.arch s₁ s₂ → InflightExec prog s₁ t₁ →
      ∃ t₂, InflightExec prog s₂ t₂ ∧ NoLdsRel prog.arch t₁ t₂ := by
    intro s₁ t₁ s₂ hRel hex
    induction hex generalizing s₂ with
    | refl => exact ⟨s₂, .refl _, hRel⟩
    | step hs _ ih =>
        obtain ⟨s₂', hs₂', hRel'⟩ := hStep hRel hs
        obtain ⟨t₂, ht₂, hRelF⟩ := ih hRel'
        exact ⟨t₂, .step hs₂' ht₂, hRelF⟩
  have hRel₀ : NoLdsRel prog.arch
      ⟨st₁, fun _ => some (0, 0), fun _ => []⟩
      ⟨st₂, fun _ => some (0, 0), fun _ => []⟩ :=
    ⟨rfl, hHbm, hKa, hWaves, fun _ => .nil⟩
  obtain ⟨⟨stF₂, posF₂, pendF₂⟩, hExec₂, hRelF⟩ := hExec hRel₀ hRun
  have hpos : posF₂ = (fun _ => none) := hRelF.pos_eq.symm
  have hpend : pendF₂ = (fun _ => []) := by
    funext w
    have hw := hRelF.pend_rel w
    dsimp only at hw
    cases hL : pendF₂ w with
    | nil => rfl
    | cons _ _ => rw [hL] at hw; cases hw
  subst hpos hpend
  exact ⟨stF₂, hExec₂, hRelF.hbm_eq, hRelF.waves_eq⟩

end OpLean.Lang

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 4. High-Level Any-Launch Meta-Theorems on `vk.emitted`
-- ===========================================================================

/-- **Any-launch `WalkCert` theorem on `vk.emitted` (arbitrary `ldsInit` + arbitrary register junk).** -/
theorem inflightFt_emitted_anyLaunch_anyLds_of_walkCert {NW : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck NW 32 = true)
    (hDU : vk.defUseOk = true)
    (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW 32 → Prop}
    (hC : WalkCert vk.compiled
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) P) :
    ∀ {stLaunch stF : BvWorkgroupState NW 32},
      AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm ldsInit kernarg
        wgX wgY wgZ stLaunch →
      InflightFtRun vk.emitted stLaunch stF →
      ∃ stF₀, stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds ∧ P stF₀ := by
  intro stLaunch stF hL hRun
  have F := GKernel.inflightCheck_sound hI
  obtain ⟨stF₀, hRun₀, hHbmEq, hLdsEq⟩ :=
    vk.emitted_defTransfer_of_defUseOk hDU F.wf hL hRun
  have hU : CtrlUniform
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) :=
    ctrlUniform_abiInit _ _ _ _ _ _ _ _
  have hP₀ := inflight_of_walkCert hI vk.compiled_cfgSafe hU hC stF₀ hRun₀
  exact ⟨stF₀, hHbmEq, hLdsEq, hP₀⟩

/-- **Any-launch `WalkCert` theorem on `vk.emitted` (`AbiLaunchAgree`).** -/
theorem inflightFt_emitted_anyLaunch_of_walkCert {NW : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck NW 32 = true)
    (hDU : vk.defUseOk = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW 32 → Prop}
    (hC : WalkCert vk.compiled
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbm kernarg wgX wgY wgZ) P) :
    ∀ {stLaunch stF : BvWorkgroupState NW 32},
      AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi hbm kernarg wgX wgY wgZ stLaunch →
      InflightFtRun vk.emitted stLaunch stF →
      ∃ stF₀, stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds ∧ P stF₀ := by
  intro stLaunch stF hL hRun
  have hC' : WalkCert vk.compiled
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm (fun _ => 0#32) kernarg wgX wgY wgZ) P := by
    simpa using hC
  have hL' : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm (fun _ => 0#32)
      kernarg wgX wgY wgZ stLaunch := by
    simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hL
  exact inflightFt_emitted_anyLaunch_anyLds_of_walkCert vk hI hDU hbm (fun _ => 0#32)
    kernarg wgX wgY wgZ hC' hL' hRun

/-- **Any-launch `LockTraceCert` theorem on `vk.emitted` (arbitrary `ldsInit` + arbitrary register junk).** -/
theorem inflightFt_emitted_anyLaunch_anyLds_of_lockTraceCert {NW : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck NW 32 = true)
    (hDU : vk.defUseOk = true)
    (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW 32 → Prop}
    (hC : LockTraceCert vk.kernel
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) P) :
    ∀ {stLaunch stF : BvWorkgroupState NW 32},
      AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm ldsInit kernarg
        wgX wgY wgZ stLaunch →
      InflightFtRun vk.emitted stLaunch stF →
      ∃ stF₀, stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds ∧ P stF₀ := by
  intro stLaunch stF hL hRun
  have F := GKernel.inflightCheck_sound hI
  obtain ⟨stF₀, hRun₀, hHbmEq, hLdsEq⟩ :=
    vk.emitted_defTransfer_of_defUseOk hDU F.wf hL hRun
  have hU : CtrlUniform
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) :=
    ctrlUniform_abiInit _ _ _ _ _ _ _ _
  have hP₀ := inflight_of_lockTraceCert hI vk.compiled_cfgSafe hU hC stF₀ hRun₀
  exact ⟨stF₀, hHbmEq, hLdsEq, hP₀⟩

/-- **Any-launch `LockTraceCert` theorem on `vk.emitted` (`AbiLaunchAgree`).** -/
theorem inflightFt_emitted_anyLaunch_of_lockTraceCert {NW : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck NW 32 = true)
    (hDU : vk.defUseOk = true)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW 32 → Prop}
    (hC : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbm kernarg wgX wgY wgZ) P) :
    ∀ {stLaunch stF : BvWorkgroupState NW 32},
      AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi hbm kernarg wgX wgY wgZ stLaunch →
      InflightFtRun vk.emitted stLaunch stF →
      ∃ stF₀, stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds ∧ P stF₀ := by
  intro stLaunch stF hL hRun
  have hC' : LockTraceCert vk.kernel
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm (fun _ => 0#32) kernarg wgX wgY wgZ) P := by
    simpa using hC
  have hL' : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm (fun _ => 0#32)
      kernarg wgX wgY wgZ stLaunch := by
    simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hL
  exact inflightFt_emitted_anyLaunch_anyLds_of_lockTraceCert vk hI hDU hbm (fun _ => 0#32)
    kernarg wgX wgY wgZ hC' hL' hRun

/-- **Any-launch + Any-LDS `LockTraceCert` theorem for LDS-read-free kernels (`progNoLdsRead`).**
When `progNoLdsRead vk.compiled = true` (e.g. elementwise, pack, SwiGLU, RoPE), even a
zero-LDS `LockTraceCert` discharges **both** arbitrary non-ABI register/`scc`/padding-SGPR junk
**and** arbitrary initial `ldsInit`! -/
theorem inflightFt_emitted_anyLaunch_anyLds_of_noLdsRead {NW : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck NW 32 = true)
    (hDU : vk.defUseOk = true)
    (hNoLds : progNoLdsRead vk.compiled = true)
    (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW 32 → Prop}
    (hC : LockTraceCert vk.kernel
      (abiInitBvWorkgroupState NW 32 vk.compiled.abi hbm kernarg wgX wgY wgZ) P) :
    ∀ {stLaunch stF : BvWorkgroupState NW 32},
      AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm ldsInit kernarg
        wgX wgY wgZ stLaunch →
      InflightFtRun vk.emitted stLaunch stF →
      ∃ stF₀, stF.hbm = stF₀.hbm ∧ P stF₀ := by
  intro stLaunch stF hL hRun
  have F := GKernel.inflightCheck_sound hI
  obtain ⟨stF₁, hRun₁, hHbm₁, _⟩ :=
    vk.emitted_defTransfer_of_defUseOk hDU F.wf hL hRun
  obtain ⟨stF₀, hRun₀, hHbm₀, _⟩ :=
    inflightRun_noLdsRead_ldsIndep hNoLds
      (st₁ := abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ)
      (st₂ := abiInitBvWorkgroupState NW 32 vk.compiled.abi hbm kernarg wgX wgY wgZ)
      rfl rfl rfl hRun₁
  have hP₀ := inflight_of_lockTraceCert hI vk.compiled_cfgSafe
    (ctrlUniform_abiInit _ _ _ _ _ _ _ _) hC stF₀ hRun₀
  exact ⟨stF₀, hHbm₁.trans hHbm₀, hP₀⟩

/-- **Non-vacuous `InflightFtRun vk.emitted` existence from ANY hardware launch state `stLaunch`.** -/
theorem inflightFtRun_emitted_anyLaunch_exists {NW : Nat} (vk : VerifiedKernel)
    (hI : vk.kernel.inflightCheck NW 32 = true)
    (hDU : vk.defUseOk = true)
    (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    {P : BvWorkgroupState NW 32 → Prop}
    (hC : LockTraceCert vk.kernel
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) P)
    {stLaunch : BvWorkgroupState NW 32}
    (hL : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm ldsInit kernarg
      wgX wgY wgZ stLaunch) :
    ∃ stF,
      InflightFtRun vk.emitted stLaunch stF ∧
      ∃ stF₀, stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds ∧ P stF₀ := by
  have F := GKernel.inflightCheck_sound hI
  have hU : CtrlUniform
      (abiInitBvWorkgroupStateLds NW 32 vk.compiled.abi hbm ldsInit kernarg wgX wgY wgZ) :=
    ctrlUniform_abiInit _ _ _ _ _ _ _ _
  obtain ⟨σ, hW⟩ := lockWalk_of_lockTraceCert F.bodyCtrlPure hU hC
  have hCfg₀ := cfgAsyncRun_of_lockWalk F.nwPos hW
  obtain ⟨cert, hCert⟩ := progDefUseOk_exists_cert hDU
  obtain ⟨stF, hEmitRun, _, _⟩ :=
    inflightFtRun_emitted_anyLaunch_of_cfgAsyncRun vk hCert F.wf hL hCfg₀
  exact ⟨stF, hEmitRun,
    inflightFt_emitted_anyLaunch_anyLds_of_lockTraceCert vk hI hDU hbm ldsInit kernarg
      wgX wgY wgZ hC hL hEmitRun⟩

/-- **`HKernel` `StrongIR` → `vk.emitted` in-flight theorem from ANY hardware launch state `stLaunch`
(no zero-initialized non-ABI VGPRs, SGPRs, reserved padding SGPRs, AGPRs, or `scc`).** -/
theorem lowerHKernel_emitted_inflightFt_anyLaunch_of_check {hk : HKernel} {NW : Nat}
    (vk : VerifiedKernel) (hVk : vk.kernel = lowerHKernel hk)
    (hI : hk.inflightCheck NW = true)
    (hDU : vk.defUseOk = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (wgX wgY : Nat)
    (hBounds : HStoreBoundsOk NW hk.body.storeSites u32s wgX wgY)
    (kernarg : Nat → BitVec 32) (hka : HKernelKernargMatches hk ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgZ : Nat) {Q : HWgMatrixState NW → Prop}
    (hExecWP : HWgMatrixExecWP hk NW hk.body
      { hbm := hbmInit
        «lds» := fun _ => 0#32
        wgX := wgX
        wgY := wgY
        ptrs := ptrs
        u32s := u32s
        loopIters := fun _ => 0#32
        loopLims := collectPipelinedLoopLims hk.u32Params u32s hk.body (fun _ => 0#32)
        vregs := fun _ _ _ => 0#32 } Q) :
    ∀ {stLaunch stF : BvWorkgroupState NW 32},
      AbiLaunchAgree vk.emitted.userSgprPad vk.kernel.abi hbmInit kernarg
        (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch →
      InflightFtRun vk.emitted stLaunch stF →
      ∃ hstF : HWgMatrixState NW, stF.hbm = hstF.hbm ∧ stF.lds = hstF.lds ∧ Q hstF := by
  intro stLaunch stF hL hRun
  have hWf : progInflightWf vk.compiled = true := by
    unfold VerifiedKernel.compiled; rw [hVk]
    exact (HKernel.inflightCheck_sound hI).2.1
  have habi : vk.compiled.abi = vk.kernel.abi := rfl
  have hL' : AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbmInit (fun _ => 0#32)
      kernarg (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch := by
    rw [habi]
    simpa [AbiLaunchAgreeLds, AbiLaunchAgree] using hL
  obtain ⟨stF₀, hRun₀, hHbmEq, hLdsEq⟩ :=
    vk.emitted_defTransfer_of_defUseOk hDU hWf hL' hRun
  simp only [abiInitBvWorkgroupStateLds_zeroLds] at hRun₀
  unfold VerifiedKernel.compiled at hRun₀
  rw [hVk] at hRun₀
  obtain ⟨hstF, hH₀, hL₀, hQ⟩ :=
    lowerHKernel_inflight_of_check hI (cfgSafe_of_verified vk hVk) ptrs u32s wgX wgY hBounds
      kernarg hka hbmInit wgZ hExecWP stF₀ hRun₀
  exact ⟨hstF, hHbmEq.trans hH₀, hLdsEq.trans hL₀, hQ⟩

-- ===========================================================================
-- 5. Exhaustive 58-Kernel RDNA3 `gfx1100` Catalogue `DefUse` Verification
-- ===========================================================================

end OpLean.High

namespace OpLean.High

open OpLean.Lang
open OpLean.AMDGPU

section CatalogDefUse

open OpLean.High.Examples
open OpLean.High.Suite

private theorem du_01 : gemm128Ablation2x4Hoisted1DeepVerified.defUseOk = true := by decide +kernel
private theorem du_02 : multiWaveWmmaGemm128FastRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_03 : multiWaveWmmaGemm128ReluRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_04 : multiWaveWmmaGemm128ScaleRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_05 : multiWaveWmmaGemm128BiasAddRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_06 : multiWaveWmmaGemm128ScaleReluRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_07 : multiWaveWmmaGemm128AffineRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_08 : multiWaveWmmaGemm128AffineReluRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_09 : multiWaveWmmaGemm128Exp2Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_10 : multiWaveWmmaGemm128SquareRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_11 : multiWaveWmmaGemm128ClampLowRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_12 : multiWaveWmmaGemm64Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_13 : multiWaveWmmaGemm128Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_14 : gemm128Ablation2x4UnhoistedVerified.defUseOk = true := by decide +kernel
set_option maxRecDepth 200000 in
private theorem du_15 : flashAttn2Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_16 : doubleBufWmmaGemmRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_17 : predicatedTailReduceRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_18 : dualPathReduceRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_19 : expSumNorm32Fp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_20 : tailVecAddU32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_21 : tailFmaAxpyFp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_22 : tailBiasReluFp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_23 : tailDotReduceU32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_24 : condAddOrMulU32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_25 : condFaddOrFsubFp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_26 : condFmaOrFmulFp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_27 : condReluOrPassFp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_28 : multiWaveFmaReduceRdna3Verified.defUseOk = true := by decide +kernel
private theorem du_29 : expSumNorm64Wg2Fp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_30 : expSumNorm128Wg4Fp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_31 : rmsVarNorm64Wg2Fp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_32 : rmsVarNorm128Wg4Fp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_33 : layerNormCore64Wg2Fp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_34 : residualRmsVarNorm64Wg2Fp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_35 : l2EnergyNorm256Wg8Fp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_36 : wg2WaveAddU32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_37 : wg4WaveBiasReluFp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_38 : wg8WaveAxpyFp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_39 : wg2WaveSumReduceU32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_40 : wg4WaveDotReduceU32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_41 : wg4WaveCondReduceU32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_42 : wg8WaveSumReduceU32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_43 : wg8WaveCondDotOrSumFp32Rdna3Verified.defUseOk = true := by decide +kernel
private theorem du_44 : OpLean.Examples.AllReduceRdna3.verified.defUseOk = true := by decide +kernel
private theorem du_45 : OpLean.Examples.SwizzledTransposeRdna3.verified.defUseOk = true := by decide +kernel
private theorem du_46 : OpLean.Examples.WmmaGemmRdna3.verified.defUseOk = true := by decide +kernel
private theorem du_47 : OpLean.Examples.TiledWmmaGemmRdna3.verified.defUseOk = true := by decide +kernel
private theorem du_48 : OpLean.Examples.FusedFmaReduceRdna3.verified.defUseOk = true := by decide +kernel
private theorem du_49 : OpLean.Examples.SwizzledTransposeMultiWaveRdna3.verified.defUseOk = true := by decide +kernel
private theorem du_50 : OpLean.Examples.IndustrialWmmaGemmRdna3.verified.defUseOk = true := by decide +kernel
private theorem du_51 : OpLean.Llm.packBf16Verified.defUseOk = true := by decide +kernel
private theorem du_52 : OpLean.Llm.swigluVerified.defUseOk = true := by decide +kernel
private theorem du_53 : OpLean.Llm.ropeVerified.defUseOk = true := by decide +kernel
private theorem du_54 : OpLean.Llm.resRmsNormC2Verified.defUseOk = true := by decide +kernel
private theorem du_55 : OpLean.Llm.resRmsNormC10Verified.defUseOk = true := by decide +kernel
private theorem du_56 : OpLean.Llm.causalSoftmaxC2Verified.defUseOk = true := by decide +kernel
private theorem du_57 : OpLean.Llm.causalSoftmaxC4Verified.defUseOk = true := by decide +kernel
private theorem du_58 : OpLean.Llm.causalSoftmaxC8Verified.defUseOk = true := by decide +kernel

/-- **Every single one of the 58 verified `gfx1100` RDNA3 kernels in `gfx1100VerifiedCatalog`
passes `vk.defUseOk = true` (`defUseCheck` with `inferDefCert`)**: no kernel reads any non-ABI
VGPR, SGPR, reserved `UserSGPRInit16Bug` padding SGPR, AGPR, or `scc` before defining it. -/
theorem gfx1100VerifiedCatalog_all_defUseOk :
    ∀ e ∈ gfx1100VerifiedCatalog, e.2.2.defUseOk = true := by
  let : OpLean.Lang.HwFp := OpLean.Lang.refFp
  intro e he
  simp only [gfx1100VerifiedCatalog, List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact du_01
  · exact du_02
  · exact du_03
  · exact du_04
  · exact du_05
  · exact du_06
  · exact du_07
  · exact du_08
  · exact du_09
  · exact du_10
  · exact du_11
  · exact du_12
  · exact du_13
  · exact du_14
  · exact du_15
  · exact du_16
  · exact du_17
  · exact du_18
  · exact du_19
  · exact du_20
  · exact du_21
  · exact du_22
  · exact du_23
  · exact du_24
  · exact du_25
  · exact du_26
  · exact du_27
  · exact du_28
  · exact du_29
  · exact du_30
  · exact du_31
  · exact du_32
  · exact du_33
  · exact du_34
  · exact du_35
  · exact du_36
  · exact du_37
  · exact du_38
  · exact du_39
  · exact du_40
  · exact du_41
  · exact du_42
  · exact du_43
  · exact du_44
  · exact du_45
  · exact du_46
  · exact du_47
  · exact du_48
  · exact du_49
  · exact du_50
  · exact du_51
  · exact du_52
  · exact du_53
  · exact du_54
  · exact du_55
  · exact du_56
  · exact du_57
  · exact du_58

end CatalogDefUse

/-- **Master 58-Kernel Hardware-Faithful Launch & Progress Theorem (`vk.emitted`).**
Every entry `(slug, nw, vk)` in the 58-kernel `gfx1100VerifiedCatalog` simultaneously enjoys:
1. `vk.kernel.inflightCheck nw 32 = true` and `vk.defUseOk = true`;
2. Unconditional deadlock-free progress on `vk.emitted` (`inflightFt_progress`);
3. Full any-launch `InflightFtRun vk.emitted` transfer (`inflightFtRun_emitted_defTransfer`) from
   any hardware launch state `stLaunch` satisfying `AbiLaunchAgreeLds` (arbitrary non-ABI register,
   reserved padding SGPR, AGPR, and `scc` junk, plus arbitrary `ldsInit`). -/
theorem gfx1100VerifiedCatalog_emitted_anyLaunch_and_progress [OpLean.Lang.HwFp] :
    ∀ e ∈ gfx1100VerifiedCatalog,
      let nw := e.2.1
      let vk := e.2.2
      vk.kernel.inflightCheck nw 32 = true ∧
      vk.defUseOk = true ∧
      (∀ s : InflightState nw 32,
        (∃ w : Fin nw, s.pos w ≠ none ∨ s.pend w ≠ []) →
        ∃ s', InflightFtStep vk.emitted s s') ∧
      (∀ (hbm : BitVec 64 → BitVec 32) (ldsInit : Nat → BitVec 32)
         (ka : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
         (stLaunch stF : BvWorkgroupState nw 32),
        AbiLaunchAgreeLds vk.emitted.userSgprPad vk.compiled.abi hbm ldsInit ka wgX wgY wgZ
          stLaunch →
        InflightFtRun vk.emitted stLaunch stF →
        ∃ stF₀,
          InflightRun vk.compiled
            (abiInitBvWorkgroupStateLds nw 32 vk.compiled.abi hbm ldsInit ka wgX wgY wgZ) stF₀ ∧
          stF.hbm = stF₀.hbm ∧ stF.lds = stF₀.lds) := by
  intro e he
  have hI := gfx1100VerifiedCatalog_all_inflightCheck e he
  have hDU := gfx1100VerifiedCatalog_all_defUseOk e he
  have F := GKernel.inflightCheck_sound hI
  refine ⟨hI, hDU, fun s hs => inflightFt_progress e.2.2.emitted s hs, ?_⟩
  intro hbm ldsInit ka wgX wgY wgZ stLaunch stF hL hRun
  exact e.2.2.emitted_defTransfer_of_defUseOk hDU F.wf hL hRun

end OpLean.High
