/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.BlockCoalesceWg
public import OpLean.AMDGPU.CfgScoreboard
public import OpLean.AMDGPU.Gfx11Hazards
public import OpLean.AMDGPU.EncodeCheck

/-!
# gfx1100 Emission Stage: Hazard Waits and the User-SGPR Prologue (`OpLean.Lang.Gfx11Emit`)

Two program transformations applied after wait insertion, compilation and fall-through elision,
immediately before encoding:

1. **Hazard waits** (`gfx11FixHazards`). If `gfx11HazardCheckProgram` rejects the program, insert
   `s_waitcnt_depctr 0x0fff` (and, for a `WMMA` hazard, `v_nop`) in front of every instruction that
   is unsafe from the inferred block invariants. Both inserted instructions have the identity
   semantics and an empty scoreboard footprint, so every block's behaviour is unchanged
   (`HzNopBlocks`, `hzNop_bvFallthroughSteps_iff`, `hzNop_cfgSafe`). The inserted waits are
   untrusted: the certificate re-runs `gfx11HazardCheckProgram` on the result.
2. **User-SGPR prologue** (`addUserSgprPrologue`). gfx1100 wave32 needs at least 16 user + system
   SGPRs (LLVM `UserSGPRInit16Bug`, `SIISelLowering::allocateSystemSGPRs`, gfx1100 and gfx1102 in
   wave32): LLVM pads `USER_SGPR_COUNT` with reserved SGPRs so the workgroup ids land in `s15` (x) or
   `s14`/`s15` (x, y). We set `userSgprPad = 14 - #ids` (so the descriptor says `USER_SGPR_COUNT =
   16 - #ids`) and prepend to the entry block `s_mov_b32 s[2+j], s[16-#ids+j]` followed by
   `s_movk_i32 s[16-#ids+j], 0` for every enabled id `j`. Executed from the hardware launch state
   `abiLaunchBvWaveState` (ids at `s[2 + pad …]`), the prologue yields exactly the state
   `abiInitBvWaveState` that every compiler proof starts from (`userSgprPrologue_exec`). The zeroing
   moves exist only so that the two states are equal, not merely equal on the registers the body
   reads.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

-- ===========================================================================
-- 1. Identity instructions
-- ===========================================================================

/-- Identity instructions inserted by the hazard passes: `s_waitcnt_depctr` and `v_nop` (gfx1100,
`gfx11FixHazards`) and `s_nop 0` (gfx942, `OpLean.Lang.cdna3FixNops`). All three have the identity
semantics and an empty scoreboard footprint. -/
def Cdna3Instr.isHzNop : Cdna3Instr → Bool
  | .sWaitcntDepctr _ | .vNop | .sNop => true
  | _ => false

def stripHzNops (l : List Cdna3Instr) : List Cdna3Instr := l.filter (fun i => !i.isHzNop)

theorem execBvInstr_hzNop {W : Nat} {ins : Cdna3Instr} (h : ins.isHzNop = true)
    (st : BvWaveState W) : execBvInstr ins st = st := by
  cases ins <;> simp [Cdna3Instr.isHzNop] at h <;> rfl

omit [OpLean.Lang.HwFp] in
theorem toSbOpFor_hzNop (arch : String) {ins : Cdna3Instr} (h : ins.isHzNop = true) :
    ins.toSbOpFor arch = .valuOrMfma [] [] := by
  cases ins <;> simp [Cdna3Instr.isHzNop] at h <;> rfl

theorem execBvFallthroughBlockInstrs_stripHzNops {W : Nat} (ft : Option Nat) :
    ∀ (l : List Cdna3Instr) (st : BvWaveState W),
      execBvFallthroughBlockInstrs ft (stripHzNops l) st = execBvFallthroughBlockInstrs ft l st
  | [], _ => rfl
  | ins :: rest, st => by
      have ih := fun st' => execBvFallthroughBlockInstrs_stripHzNops (W := W) ft rest st'
      by_cases h : ins.isHzNop = true
      · have hs : stripHzNops (ins :: rest) = stripHzNops rest := by
          simp [stripHzNops, h]
        rw [hs, ih]
        cases ins <;> simp [Cdna3Instr.isHzNop] at h <;> rfl
      · have hs : stripHzNops (ins :: rest) = ins :: stripHzNops rest := by
          simp [stripHzNops, h]
        rw [hs]
        cases ins <;> simp only [execBvFallthroughBlockInstrs, ih]

-- ===========================================================================
-- 2. The hazard-wait pass
-- ===========================================================================

/-- Insert waits in front of every instruction that is unsafe from abstract state `s`:
`s_waitcnt_depctr 0x0fff` if that suffices, else `s_waitcnt_depctr 0x0fff; v_nop`. -/
def gfx11FixInstrs : Gfx11HzState → List Cdna3Instr → List Cdna3Instr
  | _, [] => []
  | s, ins :: rest =>
      let op := ins.gfx11HzOp
      if gfx11StepSafe s op then ins :: gfx11FixInstrs (gfx11StepNext s op) rest
      else
        let s1 := gfx11StepNext s (.depctr 0x0fff)
        if gfx11StepSafe s1 op then
          .sWaitcntDepctr 0x0fff :: ins :: gfx11FixInstrs (gfx11StepNext s1 op) rest
        else
          let s2 := gfx11StepNext s1 (.valu 0 0 false)
          .sWaitcntDepctr 0x0fff :: .vNop :: ins :: gfx11FixInstrs (gfx11StepNext s2 op) rest

omit [OpLean.Lang.HwFp] in
theorem stripHzNops_cons_of {ins : Cdna3Instr} {l : List Cdna3Instr} (h : ins.isHzNop = true) :
    stripHzNops (ins :: l) = stripHzNops l := by
  simp [stripHzNops, h]

omit [OpLean.Lang.HwFp] in
theorem stripHzNops_cons_of_not {ins : Cdna3Instr} {l : List Cdna3Instr} (h : ins.isHzNop = false) :
    stripHzNops (ins :: l) = ins :: stripHzNops l := by
  simp [stripHzNops, h]

omit [OpLean.Lang.HwFp] in
theorem stripHzNops_gfx11FixInstrs :
    ∀ (s : Gfx11HzState) (l : List Cdna3Instr), stripHzNops (gfx11FixInstrs s l) = stripHzNops l
  | _, [] => rfl
  | s, ins :: rest => by
      have ih := fun s' => stripHzNops_gfx11FixInstrs s' rest
      have hd : (Cdna3Instr.sWaitcntDepctr 0x0fff).isHzNop = true := rfl
      have hv : Cdna3Instr.vNop.isHzNop = true := rfl
      simp only [gfx11FixInstrs]
      split
      · cases h : ins.isHzNop
        · rw [stripHzNops_cons_of_not h, stripHzNops_cons_of_not h, ih]
        · rw [stripHzNops_cons_of h, stripHzNops_cons_of h, ih]
      · split
        · rw [stripHzNops_cons_of hd]
          cases h : ins.isHzNop
          · rw [stripHzNops_cons_of_not h, stripHzNops_cons_of_not h, ih]
          · rw [stripHzNops_cons_of h, stripHzNops_cons_of h, ih]
        · rw [stripHzNops_cons_of hd, stripHzNops_cons_of hv]
          cases h : ins.isHzNop
          · rw [stripHzNops_cons_of_not h, stripHzNops_cons_of_not h, ih]
          · rw [stripHzNops_cons_of h, stripHzNops_cons_of h, ih]

/-- Apply `gfx11FixInstrs` to every block from its inferred in-state. -/
def gfx11FixBlocks : List Cdna3Block → List Gfx11HzState → List Cdna3Block
  | [], _ => []
  | b :: bs, s :: ss => { b with instrs := gfx11FixInstrs s b.instrs } :: gfx11FixBlocks bs ss
  | b :: bs, [] => b :: gfx11FixBlocks bs []

/-- Block lists that differ only by inserted identity instructions. -/
def HzNopBlocks (bs bs' : List Cdna3Block) : Prop :=
  bs'.length = bs.length ∧
  ∀ (i : Nat) (b : Cdna3Block), bs[i]? = some b → ∃ b' : Cdna3Block, bs'[i]? = some b' ∧
    b'.id = b.id ∧ b'.label = b.label ∧
    b'.succs = b.succs ∧ stripHzNops b'.instrs = stripHzNops b.instrs

omit [OpLean.Lang.HwFp] in
theorem hzNopBlocks_gfx11FixBlocks :
    ∀ (bs : List Cdna3Block) (ss : List Gfx11HzState), HzNopBlocks bs (gfx11FixBlocks bs ss)
  | [], _ => ⟨rfl, fun _ _ h => by simp at h⟩
  | b :: bs, s :: ss => by
      obtain ⟨hl, hb⟩ := hzNopBlocks_gfx11FixBlocks bs ss
      refine ⟨by simp [gfx11FixBlocks, hl], ?_⟩
      intro i b₀ hi
      cases i with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
          exact ⟨_, rfl, rfl, rfl, rfl, stripHzNops_gfx11FixInstrs s b.instrs⟩
      | succ i =>
          simp only [List.getElem?_cons_succ] at hi
          obtain ⟨b', h1, h2⟩ := hb i b₀ hi
          exact ⟨b', by simpa [gfx11FixBlocks] using h1, h2⟩
  | b :: bs, [] => by
      obtain ⟨hl, hb⟩ := hzNopBlocks_gfx11FixBlocks bs []
      refine ⟨by simp [gfx11FixBlocks, hl], ?_⟩
      intro i b₀ hi
      cases i with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
          exact ⟨_, rfl, rfl, rfl, rfl, rfl⟩
      | succ i =>
          simp only [List.getElem?_cons_succ] at hi
          obtain ⟨b', h1, h2⟩ := hb i b₀ hi
          exact ⟨b', by simpa [gfx11FixBlocks] using h1, h2⟩

omit [OpLean.Lang.HwFp] in
theorem HzNopBlocks.refl (bs : List Cdna3Block) : HzNopBlocks bs bs :=
  ⟨rfl, fun _ b h => ⟨b, h, rfl, rfl, rfl, rfl⟩⟩

/-- The emission-stage hazard pass: the identity on programs that already pass the checker. -/
def gfx11FixHazards (p : Cdna3Program) : Cdna3Program :=
  if gfx11HazardCheckProgram p then p
  else { p with blocks := gfx11FixBlocks p.blocks (gfx11HzAnalyze p.blocks) }

omit [OpLean.Lang.HwFp] in
theorem gfx11FixHazards_eq_self {p : Cdna3Program} (h : gfx11HazardCheckProgram p = true) :
    gfx11FixHazards p = p := by
  simp [gfx11FixHazards, h]

omit [OpLean.Lang.HwFp] in
theorem gfx11FixHazards_spec (p : Cdna3Program) :
    ∃ bs', gfx11FixHazards p = { p with blocks := bs' } ∧ HzNopBlocks p.blocks bs' := by
  unfold gfx11FixHazards
  split
  · exact ⟨p.blocks, rfl, HzNopBlocks.refl _⟩
  · exact ⟨_, rfl, hzNopBlocks_gfx11FixBlocks _ _⟩

-- ===========================================================================
-- 3. Semantic invariance under inserted identity instructions
-- ===========================================================================

section HzNop

variable {p : Cdna3Program} {bs' : List Cdna3Block}

omit [OpLean.Lang.HwFp] in
private theorem hzNop_none {i : Nat} (h : HzNopBlocks p.blocks bs') :
    p.blocks[i]? = none ↔ bs'[i]? = none := by
  simp only [List.getElem?_eq_none_iff, h.1]

omit [OpLean.Lang.HwFp] in
private theorem hzNop_ids (h : HzNopBlocks p.blocks bs') (i : Nat) :
    bs'[i]?.map (·.id) = p.blocks[i]?.map (·.id) := by
  cases hp : p.blocks[i]? with
  | none => rw [(hzNop_none h).mp hp]
  | some b =>
      obtain ⟨b', hb', hid, _⟩ := h.2 i b hp
      rw [hb']; simp [hid]

omit [OpLean.Lang.HwFp] in
private theorem hzNop_block_back (h : HzNopBlocks p.blocks bs') {i : Nat} {b' : Cdna3Block}
    (hb' : bs'[i]? = some b') :
    ∃ b, p.blocks[i]? = some b ∧ b'.id = b.id ∧ b'.label = b.label ∧ b'.succs = b.succs ∧
      stripHzNops b'.instrs = stripHzNops b.instrs := by
  cases hp : p.blocks[i]? with
  | none => rw [(hzNop_none h).mp hp] at hb'; cases hb'
  | some b =>
      obtain ⟨b'', hb'', h2⟩ := h.2 i b hp
      rw [hb'] at hb''; cases hb''
      exact ⟨b, rfl, h2⟩

private theorem exec_eq_of_strip {W : Nat} (ft : Option Nat) {l l' : List Cdna3Instr}
    (h : stripHzNops l' = stripHzNops l) (st : BvWaveState W) :
    execBvFallthroughBlockInstrs ft l' st = execBvFallthroughBlockInstrs ft l st := by
  rw [← execBvFallthroughBlockInstrs_stripHzNops ft l', h, execBvFallthroughBlockInstrs_stripHzNops]

theorem hzNop_bvFallthroughSteps_iff {W : Nat} (h : HzNopBlocks p.blocks bs')
    {pc dst : Nat} {st st' : BvWaveState W} :
    BvFallthroughCfgSteps { p with blocks := bs' } pc st dst st' ↔
      BvFallthroughCfgSteps p pc st dst st' := by
  constructor
  · intro hs
    induction hs with
    | refl => exact .refl _ _
    | @step pc mid dst blk st st' st'' hblk hex _ ih =>
        obtain ⟨b, hb, _, _, _, hstrip⟩ := hzNop_block_back h hblk
        refine .step hb ?_ ih
        rw [← exec_eq_of_strip _ hstrip, ← hzNop_ids h]; exact hex
  · intro hs
    induction hs with
    | refl => exact .refl _ _
    | @step pc mid dst blk st st' st'' hblk hex _ ih =>
        obtain ⟨b', hb', _, _, _, hstrip⟩ := h.2 pc blk hblk
        refine .step hb' ?_ ih
        change execBvFallthroughBlockInstrs (bs'[pc + 1]?.map (·.id)) b'.instrs st = _
        rw [exec_eq_of_strip _ hstrip, hzNop_ids h]; exact hex

theorem hzNop_bvFallthroughCfgExec_iff {W : Nat} (h : HzNopBlocks p.blocks bs')
    (st₀ stF : BvWaveState W) :
    BvFallthroughCfgExec { p with blocks := bs' } st₀ stF ↔ BvFallthroughCfgExec p st₀ stF := by
  constructor
  · rintro ⟨pc, blk, stE, hs, hb, hex⟩
    obtain ⟨b, hb', _, _, _, hstrip⟩ := hzNop_block_back h hb
    refine ⟨pc, b, stE, (hzNop_bvFallthroughSteps_iff h).mp hs, hb', ?_⟩
    rw [← exec_eq_of_strip _ hstrip, ← hzNop_ids h]; exact hex
  · rintro ⟨pc, blk, stE, hs, hb, hex⟩
    obtain ⟨b', hb', _, _, _, hstrip⟩ := h.2 pc blk hb
    refine ⟨pc, b', stE, (hzNop_bvFallthroughSteps_iff h).mpr hs, hb', ?_⟩
    change execBvFallthroughBlockInstrs (bs'[pc + 1]?.map (·.id)) b'.instrs stE = _
    rw [exec_eq_of_strip _ hstrip, hzNop_ids h]; exact hex

private theorem hzNop_epochRun_iff {NW W : Nat} (h : HzNopBlocks p.blocks bs') {pc n : Nat}
    {sched : List (Fin NW)} {st st' : BvWorkgroupState NW W} :
    BvWgFallthroughEpochRun { p with blocks := bs' } pc n sched st st' ↔
      BvWgFallthroughEpochRun p pc n sched st st' := by
  constructor
  · intro hr
    induction hr with
    | nil => exact .nil _
    | cons hs hc _ ih => exact .cons ((hzNop_bvFallthroughSteps_iff h).mp hs) hc ih
  · intro hr
    induction hr with
    | nil => exact .nil _
    | cons hs hc _ ih => exact .cons ((hzNop_bvFallthroughSteps_iff h).mpr hs) hc ih

private theorem hzNop_wgSteps_iff {NW W : Nat} (h : HzNopBlocks p.blocks bs') {pc dst : Nat}
    {st st' : BvWorkgroupState NW W} :
    BvWgFallthroughSteps { p with blocks := bs' } pc st dst st' ↔
      BvWgFallthroughSteps p pc st dst st' := by
  constructor
  · intro hs
    induction hs with
    | refl => exact .refl _ _
    | epoch hep _ ih =>
        exact .epoch (fun sched hv => (hzNop_epochRun_iff h).mp (hep sched hv)) ih
  · intro hs
    induction hs with
    | refl => exact .refl _ _
    | epoch hep _ ih =>
        exact .epoch (fun sched hv => (hzNop_epochRun_iff h).mpr (hep sched hv)) ih

theorem hzNop_bvWgFallthroughExec_iff {NW W : Nat} (h : HzNopBlocks p.blocks bs')
    (st₀ stF : BvWorkgroupState NW W) :
    BvWgFallthroughExec { p with blocks := bs' } st₀ stF ↔ BvWgFallthroughExec p st₀ stF := by
  constructor
  · rintro ⟨pc, blk, hs, hb, hex⟩
    obtain ⟨b, hb', _, _, _, hstrip⟩ := hzNop_block_back h hb
    refine ⟨pc, b, (hzNop_wgSteps_iff h).mp hs, hb', fun w => ?_⟩
    rw [← exec_eq_of_strip _ hstrip, ← hzNop_ids h]; exact hex w
  · rintro ⟨pc, blk, hs, hb, hex⟩
    obtain ⟨b', hb', _, _, _, hstrip⟩ := h.2 pc blk hb
    refine ⟨pc, b', (hzNop_wgSteps_iff h).mpr hs, hb', fun w => ?_⟩
    change execBvFallthroughBlockInstrs (bs'[pc + 1]?.map (·.id)) b'.instrs (waveView stF w) = _
    rw [exec_eq_of_strip _ hstrip, hzNop_ids h]; exact hex w

-- Scoreboard: inserted instructions are `valuOrMfma [] []`, always safe and the identity.

omit [OpLean.Lang.HwFp] in
private theorem sbFold_strip (arch : String) :
    ∀ (l : List Cdna3Instr) (st : ScoreboardState),
      ((stripHzNops l).map (Cdna3Instr.toSbOpFor arch)).foldl stepNext st =
        (l.map (Cdna3Instr.toSbOpFor arch)).foldl stepNext st
  | [], _ => rfl
  | ins :: rest, st => by
      by_cases h : ins.isHzNop = true
      · have hs : stripHzNops (ins :: rest) = stripHzNops rest := by simp [stripHzNops, h]
        rw [hs, sbFold_strip arch rest st]
        simp [toSbOpFor_hzNop arch h, stepNext]
      · have hs : stripHzNops (ins :: rest) = ins :: stripHzNops rest := by simp [stripHzNops, h]
        rw [hs]
        simp only [List.map_cons, List.foldl_cons]
        exact sbFold_strip arch rest _

omit [OpLean.Lang.HwFp] in
private theorem sbSafe_strip (arch : String) :
    ∀ (l : List Cdna3Instr) (st : ScoreboardState),
      (∃ st', SbTraceSafe st ((stripHzNops l).map (Cdna3Instr.toSbOpFor arch)) st') ↔
        (∃ st', SbTraceSafe st (l.map (Cdna3Instr.toSbOpFor arch)) st')
  | [], _ => Iff.rfl
  | ins :: rest, st => by
      by_cases h : ins.isHzNop = true
      · have hs : stripHzNops (ins :: rest) = stripHzNops rest := by simp [stripHzNops, h]
        rw [hs, sbSafe_strip arch rest st, List.map_cons, toSbOpFor_hzNop arch h]
        constructor
        · rintro ⟨st', ht⟩
          refine ⟨st', .cons ?_ ?_⟩
          · simp [stepSafe, stepRegSafe, stepLdsSafe, anyRegPending, ldsReadRegPending]
          · simpa [stepNext] using ht
        · rintro ⟨st', ht⟩
          cases ht with
          | cons _ hr => exact ⟨st', by simpa [stepNext] using hr⟩
      · have hs : stripHzNops (ins :: rest) = ins :: stripHzNops rest := by simp [stripHzNops, h]
        rw [hs, List.map_cons, List.map_cons]
        constructor
        · rintro ⟨st', ht⟩
          cases ht with
          | cons hsafe hr =>
              obtain ⟨st'', hr'⟩ := (sbSafe_strip arch rest _).mp ⟨st', hr⟩
              exact ⟨st'', .cons hsafe hr'⟩
        · rintro ⟨st', ht⟩
          cases ht with
          | cons hsafe hr =>
              obtain ⟨st'', hr'⟩ := (sbSafe_strip arch rest _).mpr ⟨st', hr⟩
              exact ⟨st'', .cons hsafe hr'⟩

omit [OpLean.Lang.HwFp] in
private theorem sbRegSafe_strip (arch : String) :
    ∀ (l : List Cdna3Instr) (st : ScoreboardState),
      (∃ st', SbTraceRegSafe st ((stripHzNops l).map (Cdna3Instr.toSbOpFor arch)) st') ↔
        (∃ st', SbTraceRegSafe st (l.map (Cdna3Instr.toSbOpFor arch)) st')
  | [], _ => Iff.rfl
  | ins :: rest, st => by
      by_cases h : ins.isHzNop = true
      · have hs : stripHzNops (ins :: rest) = stripHzNops rest := by simp [stripHzNops, h]
        rw [hs, sbRegSafe_strip arch rest st, List.map_cons, toSbOpFor_hzNop arch h]
        constructor
        · rintro ⟨st', ht⟩
          refine ⟨st', .cons ?_ ?_⟩
          · simp [stepRegSafe, anyRegPending]
          · simpa [stepNext] using ht
        · rintro ⟨st', ht⟩
          cases ht with
          | cons _ hr => exact ⟨st', by simpa [stepNext] using hr⟩
      · have hs : stripHzNops (ins :: rest) = ins :: stripHzNops rest := by simp [stripHzNops, h]
        rw [hs, List.map_cons, List.map_cons]
        constructor
        · rintro ⟨st', ht⟩
          cases ht with
          | cons hsafe hr =>
              obtain ⟨st'', hr'⟩ := (sbRegSafe_strip arch rest _).mp ⟨st', hr⟩
              exact ⟨st'', .cons hsafe hr'⟩
        · rintro ⟨st', ht⟩
          cases ht with
          | cons hsafe hr =>
              obtain ⟨st'', hr'⟩ := (sbRegSafe_strip arch rest _).mpr ⟨st', hr⟩
              exact ⟨st'', .cons hsafe hr'⟩

omit [OpLean.Lang.HwFp] in
private theorem hzNop_sbBlock (h : HzNopBlocks p.blocks bs') {i : Nat} {b' : Cdna3Block}
    (hb' : bs'[i]? = some b') :
    ∃ b, p.blocks[i]? = some b ∧ b'.succs = b.succs ∧
      (∀ st, (b'.toBasicBlockFor p.arch).ops.foldl stepNext st =
        (b.toBasicBlockFor p.arch).ops.foldl stepNext st) ∧
      (∀ st, (∃ st', SbTraceSafe st (b'.toBasicBlockFor p.arch).ops st') ↔
        (∃ st', SbTraceSafe st (b.toBasicBlockFor p.arch).ops st')) ∧
      (∀ st, (∃ st', SbTraceRegSafe st (b'.toBasicBlockFor p.arch).ops st') ↔
        (∃ st', SbTraceRegSafe st (b.toBasicBlockFor p.arch).ops st')) := by
  obtain ⟨b, hb, _, _, hsucc, hstrip⟩ := hzNop_block_back h hb'
  refine ⟨b, hb, hsucc, fun st => ?_, fun st => ?_, fun st => ?_⟩
  · simp only [Cdna3Block.toBasicBlockFor]
    rw [← sbFold_strip, hstrip, sbFold_strip]
  · simp only [Cdna3Block.toBasicBlockFor]
    rw [← sbSafe_strip, hstrip, sbSafe_strip]
  · simp only [Cdna3Block.toBasicBlockFor]
    rw [← sbRegSafe_strip, hstrip, sbRegSafe_strip]

omit [OpLean.Lang.HwFp] in
private theorem hzNop_reach (h : HzNopBlocks p.blocks bs') {pc : Nat} {st : ScoreboardState}
    (hr : CfgReachable ({ p with blocks := bs' } : Cdna3Program).toSbCfg pc st) :
    CfgReachable p.toSbCfg pc st := by
  induction hr with
  | entry => exact .entry
  | @step pc succ bb st _ hbb hsucc ih =>
      simp only [Cdna3Program.toSbCfg, List.getElem?_map] at hbb
      cases hq : bs'[pc]? with
      | none => rw [hq] at hbb; cases hbb
      | some b' =>
          rw [hq] at hbb; simp only [Option.map_some, Option.some.injEq] at hbb; subst hbb
          obtain ⟨b, hb, hsucc', hfold, _, _⟩ := hzNop_sbBlock h hq
          have hbb' : p.toSbCfg[pc]? = some (b.toBasicBlockFor p.arch) := by
            simp [Cdna3Program.toSbCfg, hb]
          have := CfgReachable.step ih hbb' (by
            simpa [Cdna3Block.toBasicBlockFor, hsucc'] using hsucc)
          rwa [← hfold] at this

omit [OpLean.Lang.HwFp] in
theorem hzNop_cfgSafe (h : HzNopBlocks p.blocks bs') (hs : CfgSafe p.toSbCfg) :
    CfgSafe ({ p with blocks := bs' } : Cdna3Program).toSbCfg := by
  intro pc st bb hr hbb
  simp only [Cdna3Program.toSbCfg, List.getElem?_map] at hbb
  cases hq : bs'[pc]? with
  | none => rw [hq] at hbb; cases hbb
  | some b' =>
      rw [hq] at hbb; simp only [Option.map_some, Option.some.injEq] at hbb; subst hbb
      obtain ⟨b, hb, _, _, hsafe, _⟩ := hzNop_sbBlock h hq
      have hbb' : p.toSbCfg[pc]? = some (b.toBasicBlockFor p.arch) := by
        simp [Cdna3Program.toSbCfg, hb]
      exact (hsafe st).mpr (hs pc st _ (hzNop_reach h hr) hbb')

omit [OpLean.Lang.HwFp] in
theorem hzNop_cfgRegSafe (h : HzNopBlocks p.blocks bs') (hs : CfgRegSafe p.toSbCfg) :
    CfgRegSafe ({ p with blocks := bs' } : Cdna3Program).toSbCfg := by
  intro pc st bb hr hbb
  simp only [Cdna3Program.toSbCfg, List.getElem?_map] at hbb
  cases hq : bs'[pc]? with
  | none => rw [hq] at hbb; cases hbb
  | some b' =>
      rw [hq] at hbb; simp only [Option.map_some, Option.some.injEq] at hbb; subst hbb
      obtain ⟨b, hb, _, _, _, hreg⟩ := hzNop_sbBlock h hq
      have hbb' : p.toSbCfg[pc]? = some (b.toBasicBlockFor p.arch) := by
        simp [Cdna3Program.toSbCfg, hb]
      exact (hreg st).mpr (hs pc st _ (hzNop_reach h hr) hbb')

end HzNop

-- ===========================================================================
-- 4. The user-SGPR prologue (gfx1100 wave32 `UserSGPRInit16Bug`)
-- ===========================================================================

/-- Number of enabled workgroup-id system SGPRs. -/
def numWgIds (abi : GAbiConfig) : Nat :=
  (if abi.enableWgIdX then 1 else 0) + (if abi.enableWgIdY then 1 else 0) +
    (if abi.enableWgIdZ then 1 else 0)

/-- Reserved user SGPRs needed so that `USER_SGPR_COUNT + #ids = 16` on gfx1100 wave32 (the
kernarg pointer occupies `s[0:1]`); `0` on every other target. -/
def gfx11UserSgprPad (p : Cdna3Program) : Nat :=
  if p.arch == "gfx1100" && p.wavefrontSize == 32 then 14 - numWgIds p.abi else 0

/-- Hardware launch state with `pad` reserved user SGPRs: identical to `abiInitBvWaveState`
(which it equals for `pad = 0`) except that the workgroup ids are in `s[2 + pad …]` rather than
`s[2 …]`. Like `abiInitBvWaveState`, it models the registers the CP leaves undefined (here the
reserved user SGPRs `s[2 … 1 + pad]`) as zero.

**Full-wave launch assumption (EXEC = all ones).** `BvWaveState W` has no EXEC mask: every one of
the `W` lanes (`Fin W`, `v0 = lane id`) executes every instruction. The model therefore assumes that
every wave is launched with all `W` lanes active, i.e. the workgroup size is a multiple of the wave
size and the CP sets EXEC to all ones (no partially filled last wave). The state itself does not
check this; it is enforced where launches are fixed: `OpLean.High.GKernel.launchOk NW W`
(`OpLean/High/InflightGeneric.lean`, part of `GKernel.inflightCheck`) requires
`wavefrontSize = W`, `NW * W = reqdWorkgroupSize.1` and `reqdWorkgroupSize.2 = (1, 1)`, and the
emitted code object declares that exact `.reqd_workgroup_size` (`OpLeanTool.AmdgpuCoEmitter`), so a
conforming dispatch launches `NW` full waves. -/
def abiLaunchBvWaveState (pad W : Nat) (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) : BvWaveState W :=
  { abiInitBvWaveState W abi hbm kernarg wgX wgY wgZ with
    sgprs := fun s =>
      let baseX := 2 + pad
      let baseY := if abi.enableWgIdX then 3 + pad else 2 + pad
      let baseZ := 2 + pad + (if abi.enableWgIdX then 1 else 0) + (if abi.enableWgIdY then 1 else 0)
      if s == 0 then 0#32
      else if s == 1 then 0#32
      else if abi.enableWgIdX && s == baseX then wgX
      else if abi.enableWgIdY && s == baseY then wgY
      else if abi.enableWgIdZ && s == baseZ then wgZ
      else 0#32 }

/-- Workgroup launch state: every wave starts from `abiLaunchBvWaveState`'s SGPRs.

Assumes a **full-wave launch**: `NW` waves of `W` active lanes each (EXEC = all ones in every wave;
workgroup size `NW * W`, a multiple of the wave size). See `abiLaunchBvWaveState`; enforced for the
in-flight theorems by `OpLean.High.GKernel.launchOk NW W` (required workgroup size `NW * W`). -/
def abiLaunchBvWorkgroupState (pad NW W : Nat) (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) : BvWorkgroupState NW W :=
  { abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ with
    waves := fun w =>
      { (abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ).waves w with
        sgprs := (abiLaunchBvWaveState pad W abi hbm kernarg wgX wgY wgZ).sgprs } }

/-- The prologue: `s_mov_b32 s[2+j], s[2+pad+j]` then `s_movk_i32 s[2+pad+j], 0` per enabled id. -/
def userSgprPrologue (pad : Nat) (abi : GAbiConfig) : List Cdna3Instr :=
  (List.range (numWgIds abi)).map (fun j => .sMovB32 (2 + j) (2 + pad + j)) ++
    (List.range (numWgIds abi)).map (fun j => .sMovkI32 (2 + pad + j) 0)

/-- Effect of a list of `s_mov_b32` / `s_movk_i32` on the SGPR file. -/
def salMovSgprs : List Cdna3Instr → (Nat → BitVec 32) → (Nat → BitVec 32)
  | [], s => s
  | .sMovB32 dst src :: rest, s => salMovSgprs rest (bvSetIdx s dst (s src))
  | .sMovkI32 dst imm :: rest, s => salMovSgprs rest (bvSetIdx s dst ((BitVec.ofNat 16 imm).signExtend 32))
  | _ :: rest, s => salMovSgprs rest s

def isSalMov : Cdna3Instr → Bool
  | .sMovB32 .. | .sMovkI32 .. => true
  | _ => false

/-- Straight-line execution of a list of instructions. -/
def execBvInstrs {W : Nat} (l : List Cdna3Instr) (st : BvWaveState W) : BvWaveState W :=
  l.foldl (fun s i => execBvInstr i s) st

theorem execBvInstrs_salMov {W : Nat} :
    ∀ (l : List Cdna3Instr) (st : BvWaveState W), l.all isSalMov = true →
      execBvInstrs l st = { st with sgprs := salMovSgprs l st.sgprs }
  | [], _, _ => rfl
  | ins :: rest, st, h => by
      simp only [List.all_cons, Bool.and_eq_true] at h
      obtain ⟨h1, h2⟩ := h
      cases ins <;> simp [isSalMov] at h1
      · exact execBvInstrs_salMov rest (execBvInstr _ st) h2
      · exact execBvInstrs_salMov rest (execBvInstr _ st) h2

omit [OpLean.Lang.HwFp] in
theorem userSgprPrologue_salMov (pad : Nat) (abi : GAbiConfig) :
    (userSgprPrologue pad abi).all isSalMov = true := by
  simp [userSgprPrologue, isSalMov]

omit [OpLean.Lang.HwFp] in
private theorem signExtend_zero16 : (BitVec.ofNat 16 0).signExtend 32 = 0#32 := by decide

omit [OpLean.Lang.HwFp] in
/-- **Prologue correctness.** From the hardware launch state, the prologue produces exactly the
state `abiInitBvWaveState` the compiler's proofs start from. -/
theorem userSgprPrologue_sgprs (pad : Nat) (hpad : 3 ≤ pad) (W : Nat) (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    salMovSgprs (userSgprPrologue pad abi) (abiLaunchBvWaveState pad W abi hbm kernarg wgX wgY wgZ).sgprs =
      (abiInitBvWaveState W abi hbm kernarg wgX wgY wgZ).sgprs := by
  obtain ⟨args, kb, x, y, z, wi, rs⟩ := abi
  funext s
  cases x <;> cases y <;> cases z <;>
    simp [userSgprPrologue, numWgIds, List.range, List.range.loop, salMovSgprs, bvSetIdx,
      abiLaunchBvWaveState, abiInitBvWaveState, signExtend_zero16] <;>
    split_ifs <;> first | rfl | omega

theorem userSgprPrologue_exec (pad : Nat) (hpad : 3 ≤ pad) (W : Nat) (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    execBvInstrs (userSgprPrologue pad abi) (abiLaunchBvWaveState pad W abi hbm kernarg wgX wgY wgZ) =
      abiInitBvWaveState W abi hbm kernarg wgX wgY wgZ := by
  rw [execBvInstrs_salMov _ _ (userSgprPrologue_salMov pad abi),
    userSgprPrologue_sgprs pad hpad]
  rfl

/-- Prepend `pro` to the entry block. -/
def prependEntry (pro : List Cdna3Instr) : List Cdna3Block → List Cdna3Block
  | [] => []
  | b :: bs => { b with instrs := pro ++ b.instrs } :: bs

/-- The emission-stage prologue pass (identity off gfx1100 wave32). -/
def addUserSgprPrologue (p : Cdna3Program) : Cdna3Program :=
  let pad := gfx11UserSgprPad p
  if pad == 0 then p
  else { p with userSgprPad := pad, blocks := prependEntry (userSgprPrologue pad p.abi) p.blocks }

/-- Control never re-enters the entry block, and the entry block is not the exit block:
no successor list and no branch names block 0, no later block has id 0, the program has at least
two blocks, and the entry block contains no `s_endpgm`. -/
def noEntryReentryBool (p : Cdna3Program) : Bool :=
  p.blocks.all (fun b => !b.succs.contains 0 && b.instrs.all (fun i => branchTargetId? i != some 0)) &&
  (p.blocks.drop 1).all (fun b => b.id != 0) &&
  decide (2 ≤ p.blocks.length) &&
  (p.blocks.headD default).instrs.all (fun i => i != .sEndpgm)

omit [OpLean.Lang.HwFp] in
theorem addUserSgprPrologue_eq_self {p : Cdna3Program} (h : gfx11UserSgprPad p = 0) :
    addUserSgprPrologue p = p := by
  simp [addUserSgprPrologue, h]

omit [OpLean.Lang.HwFp] in
theorem addUserSgprPrologue_eq {p : Cdna3Program} (h : gfx11UserSgprPad p ≠ 0) :
    addUserSgprPrologue p =
      { p with
        userSgprPad := gfx11UserSgprPad p
        blocks := prependEntry (userSgprPrologue (gfx11UserSgprPad p) p.abi) p.blocks } := by
  simp [addUserSgprPrologue, h]

-- ===========================================================================
-- 5. Semantics of the prologue
-- ===========================================================================

private theorem exec_some_target {W : Nat} (ft : Option Nat) :
    ∀ (l : List Cdna3Instr) (st st' : BvWaveState W) (m : Nat),
      execBvFallthroughBlockInstrs ft l st = (st', some m) →
      (∃ i ∈ l, branchTargetId? i = some m) ∨ ft = some m
  | [], st, st', m, h => by
      simp only [execBvFallthroughBlockInstrs, Prod.mk.injEq] at h; exact Or.inr h.2
  | ins :: rest, st, st', m, h => by
      have ih := exec_some_target (W := W) ft rest
      have lift : ∀ st₁, execBvFallthroughBlockInstrs ft rest st₁ = (st', some m) →
          (∃ i ∈ ins :: rest, branchTargetId? i = some m) ∨ ft = some m := by
        intro st₁ h1
        rcases ih st₁ st' m h1 with ⟨i, hi, he⟩ | hf
        · exact Or.inl ⟨i, List.mem_cons_of_mem _ hi, he⟩
        · exact Or.inr hf
      cases ins with
      | sEndpgm => simp [execBvFallthroughBlockInstrs] at h
      | sBranch t =>
          simp only [execBvFallthroughBlockInstrs, Prod.mk.injEq, Option.some.injEq] at h
          exact Or.inl ⟨_, List.mem_cons_self, by simp [branchTargetId?, h.2]⟩
      | sCbranchScc1 t =>
          simp only [execBvFallthroughBlockInstrs] at h
          split at h
          · simp only [Prod.mk.injEq, Option.some.injEq] at h
            exact Or.inl ⟨_, List.mem_cons_self, by simp [branchTargetId?, h.2]⟩
          · exact lift _ h
      | sCbranchScc0 t =>
          simp only [execBvFallthroughBlockInstrs] at h
          split at h
          · simp only [Prod.mk.injEq, Option.some.injEq] at h
            exact Or.inl ⟨_, List.mem_cons_self, by simp [branchTargetId?, h.2]⟩
          · exact lift _ h
      | _ => exact lift _ h

private theorem exec_none {W : Nat} (ft : Option Nat) :
    ∀ (l : List Cdna3Instr) (st st' : BvWaveState W),
      execBvFallthroughBlockInstrs ft l st = (st', none) → Cdna3Instr.sEndpgm ∈ l ∨ ft = none
  | [], st, st', h => by
      simp only [execBvFallthroughBlockInstrs, Prod.mk.injEq] at h; exact Or.inr h.2
  | ins :: rest, st, st', h => by
      have lift : ∀ st₁, execBvFallthroughBlockInstrs ft rest st₁ = (st', none) →
          Cdna3Instr.sEndpgm ∈ ins :: rest ∨ ft = none := by
        intro st₁ h1
        rcases exec_none ft rest st₁ st' h1 with hi | hf
        · exact Or.inl (List.mem_cons_of_mem _ hi)
        · exact Or.inr hf
      cases ins with
      | sEndpgm => exact Or.inl List.mem_cons_self
      | sBranch t => simp [execBvFallthroughBlockInstrs] at h
      | sCbranchScc1 t =>
          simp only [execBvFallthroughBlockInstrs] at h
          split at h
          · simp at h
          · exact lift _ h
      | sCbranchScc0 t =>
          simp only [execBvFallthroughBlockInstrs] at h
          split at h
          · simp at h
          · exact lift _ h
      | _ => exact lift _ h

private theorem exec_salMov_prefix {W : Nat} (ft : Option Nat) :
    ∀ (pro l : List Cdna3Instr) (st : BvWaveState W), pro.all isSalMov = true →
      execBvFallthroughBlockInstrs ft (pro ++ l) st =
        execBvFallthroughBlockInstrs ft l (execBvInstrs pro st)
  | [], _, _, _ => rfl
  | ins :: rest, l, st, h => by
      simp only [List.all_cons, Bool.and_eq_true] at h
      obtain ⟨h1, h2⟩ := h
      cases ins <;> simp [isSalMov] at h1
      · exact exec_salMov_prefix ft rest l (execBvInstr _ st) h2
      · exact exec_salMov_prefix ft rest l (execBvInstr _ st) h2

section Prologue

variable {p q : Cdna3Program} {pro : List Cdna3Instr}

omit [OpLean.Lang.HwFp] in
private theorem pre_get0' (hq : q.blocks = prependEntry pro p.blocks) {b' : Cdna3Block}
    (hb : q.blocks[0]? = some b') :
    ∃ b, p.blocks[0]? = some b ∧ b' = { b with instrs := pro ++ b.instrs } := by
  cases hp : p.blocks with
  | nil => rw [hq, hp] at hb; cases hb
  | cons b0 bs =>
      rw [hq, hp] at hb
      simp only [prependEntry, List.getElem?_cons_zero, Option.some.injEq] at hb
      exact ⟨b0, rfl, hb.symm⟩

omit [OpLean.Lang.HwFp] in
private theorem pre_get0 (hq : q.blocks = prependEntry pro p.blocks) {b : Cdna3Block}
    (hb : p.blocks[0]? = some b) : q.blocks[0]? = some { b with instrs := pro ++ b.instrs } := by
  cases hp : p.blocks with
  | nil => rw [hp] at hb; cases hb
  | cons b0 bs =>
      rw [hp] at hb
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hb
      subst hb
      simp [hq, hp, prependEntry]

omit [OpLean.Lang.HwFp] in
private theorem pre_getSucc (hq : q.blocks = prependEntry pro p.blocks) (i : Nat) :
    q.blocks[i + 1]? = p.blocks[i + 1]? := by
  rw [hq]; cases p.blocks <;> simp [prependEntry]

omit [OpLean.Lang.HwFp] in
private theorem pre_get_ne (hq : q.blocks = prependEntry pro p.blocks) {i : Nat} (hi : i ≠ 0) :
    q.blocks[i]? = p.blocks[i]? := by
  obtain ⟨j, rfl⟩ : ∃ j, i = j + 1 := ⟨i - 1, by omega⟩
  exact pre_getSucc hq j

omit [OpLean.Lang.HwFp] in
private theorem pre_ft (hq : q.blocks = prependEntry pro p.blocks) (i : Nat) :
    q.blocks[i + 1]?.map (·.id) = p.blocks[i + 1]?.map (·.id) := by
  rw [pre_getSucc hq]

omit [OpLean.Lang.HwFp] in
theorem noEntry_facts (h : noEntryReentryBool p = true) :
    (∀ b ∈ p.blocks, 0 ∉ b.succs) ∧
    (∀ b ∈ p.blocks, ∀ i ∈ b.instrs, branchTargetId? i ≠ some 0) ∧
    (∀ (i : Nat) (b : Cdna3Block), p.blocks[i + 1]? = some b → b.id ≠ 0) ∧
    2 ≤ p.blocks.length ∧
    (∀ b, p.blocks[0]? = some b → Cdna3Instr.sEndpgm ∉ b.instrs) := by
  simp only [noEntryReentryBool, Bool.and_eq_true] at h
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := h
  rw [List.all_eq_true] at h1 h2
  refine ⟨?_, ?_, ?_, by simpa using h3, ?_⟩
  · intro b hb hz
    have := h1 b hb
    simp [hz] at this
  · intro b hb i hi he
    have := h1 b hb
    simp only [Bool.and_eq_true, List.all_eq_true] at this
    have := this.2 i hi
    simp [he] at this
  · intro i b hb hz
    have hd : (p.blocks.drop 1)[i]? = some b := by
      rw [List.getElem?_drop, Nat.add_comm]; exact hb
    have := h2 b (List.mem_of_getElem? hd)
    simp [hz] at this
  · intro b hb hmem
    cases hp : p.blocks with
    | nil => rw [hp] at hb; cases hb
    | cons b0 bs =>
        rw [hp] at hb h4
        simp only [List.getElem?_cons_zero, Option.some.injEq] at hb
        subst hb
        rw [List.all_eq_true] at h4
        have := h4 _ hmem
        simp at this

private theorem p_mid_ne (hne : noEntryReentryBool p = true) {W : Nat} {pc mid : Nat}
    {blk : Cdna3Block} {st st' : BvWaveState W} (hb : p.blocks[pc]? = some blk)
    (hex : execBvFallthroughBlockInstrs (p.blocks[pc + 1]?.map (·.id)) blk.instrs st =
      (st', some mid)) : mid ≠ 0 := by
  obtain ⟨_, hbr, hid, _, _⟩ := noEntry_facts hne
  intro hm; subst hm
  rcases exec_some_target _ _ _ _ _ hex with ⟨i, hi, he⟩ | hf
  · exact hbr blk (List.mem_of_getElem? hb) i hi he
  · cases hn : p.blocks[pc + 1]? with
    | none => rw [hn] at hf; cases hf
    | some nb =>
        rw [hn] at hf
        simp only [Option.map_some, Option.some.injEq] at hf
        exact hid pc nb hn hf

private theorem p_steps_to0 (hne : noEntryReentryBool p = true) {W : Nat} {pc z : Nat}
    {st st' : BvWaveState W} (hs : BvFallthroughCfgSteps p pc st z st') (hz : z = 0)
    (hpc : pc ≠ 0) : False := by
  induction hs with
  | refl => omega
  | step hb hex _ ih => exact ih hz (p_mid_ne hne hb hex)

private theorem p_steps_0_0 (hne : noEntryReentryBool p = true) {W : Nat}
    {st st' : BvWaveState W} (hs : BvFallthroughCfgSteps p 0 st 0 st') : st' = st := by
  cases hs with
  | refl => rfl
  | step hb hex hrest => exact (p_steps_to0 hne hrest rfl (p_mid_ne hne hb hex)).elim

private theorem q_mid_ne (hq : q.blocks = prependEntry pro p.blocks) (hpro : pro.all isSalMov = true)
    (hne : noEntryReentryBool p = true) {W : Nat} {pc mid : Nat}
    {blk : Cdna3Block} {st st' : BvWaveState W} (hb : q.blocks[pc]? = some blk)
    (hex : execBvFallthroughBlockInstrs (q.blocks[pc + 1]?.map (·.id)) blk.instrs st =
      (st', some mid)) : mid ≠ 0 := by
  rw [pre_ft hq] at hex
  by_cases h0 : pc = 0
  · subst h0
    obtain ⟨b, hb', rfl⟩ := pre_get0' hq hb
    rw [exec_salMov_prefix _ _ _ _ hpro] at hex
    exact p_mid_ne hne hb' hex
  · rw [pre_get_ne hq h0] at hb
    exact p_mid_ne hne hb hex

private theorem q_steps_to0 (hq : q.blocks = prependEntry pro p.blocks) (hpro : pro.all isSalMov = true)
    (hne : noEntryReentryBool p = true) {W : Nat} {pc z : Nat}
    {st st' : BvWaveState W} (hs : BvFallthroughCfgSteps q pc st z st') (hz : z = 0)
    (hpc : pc ≠ 0) : False := by
  induction hs with
  | refl => omega
  | step hb hex _ ih => exact ih hz (q_mid_ne hq hpro hne hb hex)

theorem prologue_steps_ne0 (hq : q.blocks = prependEntry pro p.blocks) (hpro : pro.all isSalMov = true)
    (hne : noEntryReentryBool p = true) {W : Nat} {pc dst : Nat} {st st' : BvWaveState W}
    (hpc : pc ≠ 0) :
    BvFallthroughCfgSteps q pc st dst st' ↔ BvFallthroughCfgSteps p pc st dst st' := by
  constructor
  · intro hs
    induction hs with
    | refl => exact .refl _ _
    | @step pc mid dst blk st st' st'' hb hex _ ih =>
        have hm := q_mid_ne hq hpro hne hb hex
        rw [pre_get_ne hq hpc] at hb
        rw [pre_ft hq] at hex
        exact .step hb hex (ih hm)
  · intro hs
    induction hs with
    | refl => exact .refl _ _
    | @step pc mid dst blk st st' st'' hb hex _ ih =>
        have hm := p_mid_ne hne hb hex
        rw [← pre_get_ne hq hpc] at hb
        rw [← pre_ft hq] at hex
        exact .step hb hex (ih hm)

/-- Steps from the entry block: the prologue variant either stays put or runs the original
program from the post-prologue state. -/
theorem prologue_steps_0 (hq : q.blocks = prependEntry pro p.blocks) (hpro : pro.all isSalMov = true)
    (hne : noEntryReentryBool p = true) {W : Nat} {dst : Nat} {st st' : BvWaveState W} :
    BvFallthroughCfgSteps q 0 st dst st' ↔
      (dst = 0 ∧ st' = st) ∨ (dst ≠ 0 ∧ BvFallthroughCfgSteps p 0 (execBvInstrs pro st) dst st') := by
  constructor
  · intro hs
    cases hs with
    | refl => exact Or.inl ⟨rfl, rfl⟩
    | @step _ mid _ blk _ st1 _ hb hex hrest =>
        have hm := q_mid_ne hq hpro hne hb hex
        obtain ⟨b, hb', rfl⟩ := pre_get0' hq hb
        rw [pre_ft hq, exec_salMov_prefix _ _ _ _ hpro] at hex
        have hrest' := (prologue_steps_ne0 hq hpro hne hm).mp hrest
        refine Or.inr ⟨fun hd => ?_, .step hb' hex hrest'⟩
        exact p_steps_to0 hne hrest' hd hm
  · rintro (⟨rfl, rfl⟩ | ⟨hd, hs⟩)
    · exact .refl _ _
    · cases hs with
      | refl => exact absurd rfl hd
      | @step _ mid _ blk _ st1 _ hb hex hrest =>
          have hm := p_mid_ne hne hb hex
          refine .step (pre_get0 hq hb) ?_ ((prologue_steps_ne0 hq hpro hne hm).mpr hrest)
          rw [pre_ft hq, exec_salMov_prefix _ _ _ _ hpro]; exact hex

/-- **Single-wave prologue equivalence.** Running the prologue variant from state `st` is running
the original program from `execBvInstrs pro st`. -/
theorem prologue_bvFallthroughCfgExec_iff (hq : q.blocks = prependEntry pro p.blocks)
    (hpro : pro.all isSalMov = true) (hne : noEntryReentryBool p = true) {W : Nat}
    (st stF : BvWaveState W) :
    BvFallthroughCfgExec q st stF ↔ BvFallthroughCfgExec p (execBvInstrs pro st) stF := by
  obtain ⟨_, _, _, hlen, hnoEnd⟩ := noEntry_facts hne
  have hft0 : ∃ nb, p.blocks[1]? = some nb := ⟨p.blocks[1], List.getElem?_eq_getElem (by omega)⟩
  constructor
  · rintro ⟨pc, blk, stE, hs, hb, hex⟩
    by_cases h0 : pc = 0
    · subst h0
      obtain ⟨b, hb', rfl⟩ := pre_get0' hq hb
      rw [pre_ft hq, exec_salMov_prefix _ _ _ _ hpro] at hex
      obtain ⟨nb, hnb⟩ := hft0
      rcases exec_none _ _ _ _ hex with hi | hf
      · exact (hnoEnd b hb' hi).elim
      · rw [show (0 : Nat) + 1 = 1 from rfl, hnb] at hf; cases hf
    · rcases (prologue_steps_0 hq hpro hne).mp hs with ⟨hd, _⟩ | ⟨_, hs'⟩
      · exact absurd hd h0
      · rw [pre_get_ne hq h0] at hb
        rw [pre_ft hq] at hex
        exact ⟨pc, blk, stE, hs', hb, hex⟩
  · rintro ⟨pc, blk, stE, hs, hb, hex⟩
    by_cases h0 : pc = 0
    · subst h0
      obtain ⟨nb, hnb⟩ := hft0
      rcases exec_none _ _ _ _ hex with hi | hf
      · exact (hnoEnd blk hb hi).elim
      · rw [show (0 : Nat) + 1 = 1 from rfl, hnb] at hf; cases hf
    · refine ⟨pc, blk, stE, (prologue_steps_0 hq hpro hne).mpr (Or.inr ⟨h0, hs⟩), ?_, ?_⟩
      · rw [pre_get_ne hq h0]; exact hb
      · rw [pre_ft hq]; exact hex

-- Workgroup version.

/-- Apply the SGPR effect of `pro` to the waves in `S`. -/
def proWgOn {NW W : Nat} (pro : List Cdna3Instr) (S : List (Fin NW))
    (st : BvWorkgroupState NW W) : BvWorkgroupState NW W :=
  { st with waves := fun w =>
      if w ∈ S then { st.waves w with sgprs := salMovSgprs pro (st.waves w).sgprs } else st.waves w }

private theorem waveView_proWgOn {NW W : Nat} (hpro : pro.all isSalMov = true) {S : List (Fin NW)}
    {w : Fin NW} (hw : w ∈ S) (st : BvWorkgroupState NW W) :
    waveView (proWgOn pro S st) w = execBvInstrs pro (waveView st w) := by
  rw [execBvInstrs_salMov _ _ hpro]
  simp [waveView, proWgOn, hw]

omit [OpLean.Lang.HwFp] in
private theorem apply_proWgOn {NW W : Nat} {w : Fin NW} {rest : List (Fin NW)} (hw : w ∉ rest)
    (st : BvWorkgroupState NW W) (ws : BvWaveState W) :
    applyWaveResult (proWgOn pro (w :: rest) st) w ws = proWgOn pro rest (applyWaveResult st w ws) := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext w'
  by_cases h : w' = w
  · subst h; simp [applyWaveResult, proWgOn, hw]
  · simp [applyWaveResult, proWgOn, h]

omit [OpLean.Lang.HwFp] in
private theorem proWgOn_nil {NW W : Nat} (st : BvWorkgroupState NW W) : proWgOn pro [] st = st := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext w; simp [proWgOn]

omit [OpLean.Lang.HwFp] in
private theorem proWgOn_congr {NW W : Nat} {S T : List (Fin NW)} (h : ∀ w, w ∈ S ↔ w ∈ T)
    (st : BvWorkgroupState NW W) : proWgOn pro S st = proWgOn pro T st := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext w; simp [proWgOn, h w]

omit [OpLean.Lang.HwFp] in
private theorem applyWaveResult_self {NW W : Nat} (st : BvWorkgroupState NW W) (w : Fin NW) :
    applyWaveResult st w (waveView st w) = st := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext w'
  by_cases h : w' = w
  · subst h; simp [applyWaveResult, privOfWaveState, waveView]
  · simp [applyWaveResult, h]

/-- The SGPR effect of `pro` on every wave. -/
def proWg {NW W : Nat} (pro : List Cdna3Instr) (st : BvWorkgroupState NW W) : BvWorkgroupState NW W :=
  proWgOn pro (List.finRange NW) st

omit [OpLean.Lang.HwFp] in
private theorem proWgOn_valid {NW W : Nat} {sched : List (Fin NW)} (hv : ValidWaveSchedule NW sched)
    (st : BvWorkgroupState NW W) : proWgOn pro sched st = proWg pro st :=
  proWgOn_congr (fun w => ⟨fun _ => List.mem_finRange w, fun _ => hv.2 w⟩) st

private theorem epoch_q_00 (hq : q.blocks = prependEntry pro p.blocks) (hpro : pro.all isSalMov = true)
    (hne : noEntryReentryBool p = true) {NW W : Nat} :
    ∀ {sched : List (Fin NW)} {st st' : BvWorkgroupState NW W},
      BvWgFallthroughEpochRun q 0 0 sched st st' → st' = st := by
  intro sched st st' hr
  induction hr with
  | nil => rfl
  | @cons w rest st cur st' ws' hs hc _ ih =>
      rcases (prologue_steps_0 hq hpro hne).mp hs with ⟨_, rfl⟩ | ⟨hd, _⟩
      · rw [ih, hc, applyWaveResult_self]
      · exact absurd rfl hd

private theorem epoch_p_00 (hne : noEntryReentryBool p = true) {NW W : Nat} :
    ∀ {sched : List (Fin NW)} {st st' : BvWorkgroupState NW W},
      BvWgFallthroughEpochRun p 0 0 sched st st' → st' = st := by
  intro sched st st' hr
  induction hr with
  | nil => rfl
  | @cons w rest st cur st' ws' hs hc _ ih =>
      rw [ih, hc, p_steps_0_0 hne hs, applyWaveResult_self]

private theorem epoch_p_00_mk {NW W : Nat} :
    ∀ (sched : List (Fin NW)) (st : BvWorkgroupState NW W), BvWgFallthroughEpochRun p 0 0 sched st st
  | [], st => .nil st
  | w :: rest, st => .cons (.refl _ _) (applyWaveResult_self st w).symm (epoch_p_00_mk rest st)

private theorem epoch_q_00_mk {NW W : Nat} :
    ∀ (sched : List (Fin NW)) (st : BvWorkgroupState NW W), BvWgFallthroughEpochRun q 0 0 sched st st
  | [], st => .nil st
  | w :: rest, st => .cons (.refl _ _) (applyWaveResult_self st w).symm (epoch_q_00_mk rest st)

private theorem epoch_0n_iff (hq : q.blocks = prependEntry pro p.blocks) (hpro : pro.all isSalMov = true)
    (hne : noEntryReentryBool p = true) {NW W n : Nat} (hn : n ≠ 0) :
    ∀ (sched : List (Fin NW)) (st st' : BvWorkgroupState NW W), sched.Nodup →
      (BvWgFallthroughEpochRun q 0 n sched st st' ↔
        BvWgFallthroughEpochRun p 0 n sched (proWgOn pro sched st) st')
  | [], st, st', _ => by
      rw [proWgOn_nil]
      constructor
      · intro h; cases h; exact .nil _
      · intro h; cases h; exact .nil _
  | w :: rest, st, st', hnd => by
      have hw : w ∉ rest := (List.nodup_cons.mp hnd).1
      have hnd' : rest.Nodup := (List.nodup_cons.mp hnd).2
      constructor
      · intro h
        cases h with
        | cons hs hc hr =>
            rename_i ws'
            rcases (prologue_steps_0 hq hpro hne).mp hs with ⟨hd, _⟩ | ⟨_, hs'⟩
            · exact absurd hd hn
            · refine .cons (ws' := ws') ?_ rfl ?_
              · rw [waveView_proWgOn hpro List.mem_cons_self]; exact hs'
              · rw [apply_proWgOn hw, ← hc]
                exact (epoch_0n_iff hq hpro hne hn rest _ st' hnd').mp hr
      · intro h
        cases h with
        | cons hs hc hr =>
            rename_i ws'
            rw [waveView_proWgOn hpro List.mem_cons_self] at hs
            refine .cons (ws' := ws') ((prologue_steps_0 hq hpro hne).mpr (Or.inr ⟨hn, hs⟩)) rfl ?_
            rw [hc, apply_proWgOn hw] at hr
            exact (epoch_0n_iff hq hpro hne hn rest _ st' hnd').mpr hr

private theorem epoch_ne0_iff (hq : q.blocks = prependEntry pro p.blocks) (hpro : pro.all isSalMov = true)
    (hne : noEntryReentryBool p = true) {NW W pc n : Nat} (hpc : pc ≠ 0) {sched : List (Fin NW)}
    {st st' : BvWorkgroupState NW W} :
    BvWgFallthroughEpochRun q pc n sched st st' ↔ BvWgFallthroughEpochRun p pc n sched st st' := by
  constructor
  · intro hr
    induction hr with
    | nil => exact .nil _
    | cons hs hc _ ih => exact .cons ((prologue_steps_ne0 hq hpro hne hpc).mp hs) hc ih
  · intro hr
    induction hr with
    | nil => exact .nil _
    | cons hs hc _ ih => exact .cons ((prologue_steps_ne0 hq hpro hne hpc).mpr hs) hc ih

omit [OpLean.Lang.HwFp] in
/-- With no waves the SGPR map is the identity. -/
private theorem proWg_zero {W : Nat} (st : BvWorkgroupState 0 W) : proWg pro st = st := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext w; exact w.elim0

/-- An epoch from a non-entry block cannot end at the entry block unless there are no waves. -/
private theorem epoch_to0 (hq : q.blocks = prependEntry pro p.blocks) (hpro : pro.all isSalMov = true)
    (hne : noEntryReentryBool p = true) {NW W pc : Nat} (hpc : pc ≠ 0)
    {st st' : BvWorkgroupState NW W} (hep : BvWgFallthroughEpochStep q pc 0 st st') : NW = 0 := by
  by_contra hNW
  obtain ⟨k, rfl⟩ : ∃ k, NW = k + 1 := ⟨NW - 1, by omega⟩
  have hv : ValidWaveSchedule (k + 1) (List.finRange (k + 1)) :=
    ⟨List.nodup_finRange _, fun w => List.mem_finRange w⟩
  have hr := hep _ hv
  cases hfr : List.finRange (k + 1) with
  | nil => have := List.mem_finRange (0 : Fin (k + 1)); rw [hfr] at this; cases this
  | cons w rest =>
      rw [hfr] at hr
      cases hr with
      | cons hs _ _ => exact q_steps_to0 hq hpro hne hs rfl hpc

private theorem epoch_to0_p (hne : noEntryReentryBool p = true) {NW W pc : Nat} (hpc : pc ≠ 0)
    {st st' : BvWorkgroupState NW W} (hep : BvWgFallthroughEpochStep p pc 0 st st') : NW = 0 := by
  by_contra hNW
  obtain ⟨k, rfl⟩ : ∃ k, NW = k + 1 := ⟨NW - 1, by omega⟩
  have hv : ValidWaveSchedule (k + 1) (List.finRange (k + 1)) :=
    ⟨List.nodup_finRange _, fun w => List.mem_finRange w⟩
  have hr := hep _ hv
  cases hfr : List.finRange (k + 1) with
  | nil => have := List.mem_finRange (0 : Fin (k + 1)); rw [hfr] at this; cases this
  | cons w rest =>
      rw [hfr] at hr
      cases hr with
      | cons hs _ _ => exact p_steps_to0 hne hs rfl hpc

/-- Simulation relation: at the entry block the original program's state is the prologue's image. -/
def proRel {NW W : Nat} (pro : List Cdna3Instr) (pc : Nat) (stq stp : BvWorkgroupState NW W) : Prop :=
  stp = if pc = 0 then proWg pro stq else stq

private theorem wgSteps_q_to_p (hq : q.blocks = prependEntry pro p.blocks) (hpro : pro.all isSalMov = true)
    (hne : noEntryReentryBool p = true) {NW W : Nat} {pc dst : Nat}
    {stq stq' : BvWorkgroupState NW W} (hs : BvWgFallthroughSteps q pc stq dst stq') :
    ∀ stp, proRel pro pc stq stp → ∃ stp', BvWgFallthroughSteps p pc stp dst stp' ∧
      proRel pro dst stq' stp' := by
  induction hs with
  | refl pc st => exact fun stp h => ⟨stp, .refl _ _, h⟩
  | @epoch pc n target st st₁ st₂ hep _ ih =>
      intro stp hrel
      by_cases h0 : pc = 0
      · subst h0
        simp only [proRel, if_pos rfl] at hrel
        subst hrel
        by_cases hn : n = 0
        · subst hn
          have hst : st = st₁ := by
            have hv : ValidWaveSchedule NW (List.finRange NW) :=
              ⟨List.nodup_finRange _, fun w => List.mem_finRange w⟩
            exact (epoch_q_00 hq hpro hne (hep _ hv)).symm
          subst hst
          obtain ⟨stp', h1, h2⟩ := ih (proWg pro st) (by simp [proRel])
          exact ⟨stp', .epoch (fun sched _ => epoch_p_00_mk sched _) h1, h2⟩
        · obtain ⟨stp', h1, h2⟩ := ih st₁ (by simp [proRel, hn])
          refine ⟨stp', .epoch (fun sched hv => ?_) h1, h2⟩
          rw [← proWgOn_valid hv]
          exact (epoch_0n_iff hq hpro hne hn sched st st₁ hv.1).mp (hep sched hv)
      · simp only [proRel, h0, if_false] at hrel
        subst stp
        have hep' : BvWgFallthroughEpochStep p pc n st st₁ :=
          fun sched hv => (epoch_ne0_iff hq hpro hne h0).mp (hep sched hv)
        by_cases hn : n = 0
        · subst hn
          have hNW := epoch_to0 hq hpro hne h0 hep
          subst hNW
          obtain ⟨stp', h1, h2⟩ := ih st₁ (by simp [proRel, proWg_zero])
          exact ⟨stp', .epoch hep' h1, h2⟩
        · obtain ⟨stp', h1, h2⟩ := ih st₁ (by simp [proRel, hn])
          exact ⟨stp', .epoch hep' h1, h2⟩

private theorem wgSteps_p_to_q (hq : q.blocks = prependEntry pro p.blocks) (hpro : pro.all isSalMov = true)
    (hne : noEntryReentryBool p = true) {NW W : Nat} {pc dst : Nat}
    {stp stp' : BvWorkgroupState NW W} (hs : BvWgFallthroughSteps p pc stp dst stp') :
    ∀ stq, proRel pro pc stq stp → ∃ stq', BvWgFallthroughSteps q pc stq dst stq' ∧
      proRel pro dst stq' stp' := by
  induction hs with
  | refl pc st => exact fun stq h => ⟨stq, .refl _ _, h⟩
  | @epoch pc n target st st₁ st₂ hep _ ih =>
      intro stq hrel
      by_cases h0 : pc = 0
      · subst h0
        simp only [proRel, if_pos rfl] at hrel
        subst hrel
        by_cases hn : n = 0
        · subst hn
          have hst : st₁ = proWg pro stq := by
            have hv : ValidWaveSchedule NW (List.finRange NW) :=
              ⟨List.nodup_finRange _, fun w => List.mem_finRange w⟩
            exact epoch_p_00 hne (hep _ hv)
          subst hst
          obtain ⟨stq', h1, h2⟩ := ih stq (by simp [proRel])
          exact ⟨stq', .epoch (fun sched _ => epoch_q_00_mk sched _) h1, h2⟩
        · obtain ⟨stq', h1, h2⟩ := ih st₁ (by simp [proRel, hn])
          refine ⟨stq', .epoch (fun sched hv => ?_) h1, h2⟩
          have := hep sched hv
          rw [← proWgOn_valid hv] at this
          exact (epoch_0n_iff hq hpro hne hn sched stq st₁ hv.1).mpr this
      · simp only [proRel, h0, if_false] at hrel
        subst hrel
        have hep' : BvWgFallthroughEpochStep q pc n st st₁ :=
          fun sched hv => (epoch_ne0_iff hq hpro hne h0).mpr (hep sched hv)
        by_cases hn : n = 0
        · subst hn
          have hNW := epoch_to0_p hne h0 hep
          subst hNW
          obtain ⟨stq', h1, h2⟩ := ih st₁ (by simp [proRel, proWg_zero])
          exact ⟨stq', .epoch hep' h1, h2⟩
        · obtain ⟨stq', h1, h2⟩ := ih st₁ (by simp [proRel, hn])
          exact ⟨stq', .epoch hep' h1, h2⟩

/-- **Workgroup prologue equivalence.** -/
theorem prologue_bvWgFallthroughExec_iff (hq : q.blocks = prependEntry pro p.blocks)
    (hpro : pro.all isSalMov = true) (hne : noEntryReentryBool p = true) {NW W : Nat}
    (st stF : BvWorkgroupState NW W) :
    BvWgFallthroughExec q st stF ↔ BvWgFallthroughExec p (proWg pro st) stF := by
  obtain ⟨_, _, _, hlen, hnoEnd⟩ := noEntry_facts hne
  obtain ⟨nb, hnb⟩ : ∃ nb, p.blocks[1]? = some nb :=
    ⟨p.blocks[1], List.getElem?_eq_getElem (by omega)⟩
  constructor
  · rintro ⟨pc, blk, hs, hb, hex⟩
    obtain ⟨stp', hs', hrel⟩ := wgSteps_q_to_p hq hpro hne hs (proWg pro st) (by simp [proRel])
    by_cases h0 : pc = 0
    · subst h0
      by_cases hNW : NW = 0
      · subst hNW
        obtain ⟨b, hb', rfl⟩ := pre_get0' hq hb
        simp only [proRel, if_pos rfl, proWg_zero] at hrel
        subst hrel
        exact ⟨0, b, hs', hb', fun w => w.elim0⟩
      · obtain ⟨k, rfl⟩ : ∃ k, NW = k + 1 := ⟨NW - 1, by omega⟩
        have h := hex 0
        obtain ⟨b, hb', rfl⟩ := pre_get0' hq hb
        rw [pre_ft hq, exec_salMov_prefix _ _ _ _ hpro] at h
        rcases exec_none _ _ _ _ h with hi | hf
        · exact (hnoEnd b hb' hi).elim
        · rw [show (0 : Nat) + 1 = 1 from rfl, hnb] at hf; cases hf
    · simp only [proRel, h0, if_false] at hrel
      subst hrel
      refine ⟨pc, blk, hs', ?_, fun w => ?_⟩
      · rw [← pre_get_ne hq h0]; exact hb
      · rw [← pre_ft hq]; exact hex w
  · rintro ⟨pc, blk, hs, hb, hex⟩
    obtain ⟨stq', hs', hrel⟩ := wgSteps_p_to_q hq hpro hne hs st (by simp [proRel])
    by_cases h0 : pc = 0
    · subst h0
      by_cases hNW : NW = 0
      · subst hNW
        simp only [proRel, if_pos rfl, proWg_zero] at hrel
        subst hrel
        exact ⟨0, _, hs', pre_get0 hq hb, fun w => w.elim0⟩
      · obtain ⟨k, rfl⟩ : ∃ k, NW = k + 1 := ⟨NW - 1, by omega⟩
        rcases exec_none _ _ _ _ (hex 0) with hi | hf
        · exact (hnoEnd blk hb hi).elim
        · rw [show (0 : Nat) + 1 = 1 from rfl, hnb] at hf; cases hf
    · simp only [proRel, h0, if_false] at hrel
      subst hrel
      refine ⟨pc, blk, hs', ?_, fun w => ?_⟩
      · rw [pre_get_ne hq h0]; exact hb
      · rw [pre_ft hq]; exact hex w

-- Scoreboard.

omit [OpLean.Lang.HwFp] in
private theorem sbOps_prependEntry (arch : String) (hq : q.blocks = prependEntry pro p.blocks)
    (hpro : pro.all isSalMov = true) (st : ScoreboardState) (i : Nat) (b' : Cdna3Block)
    (hb' : q.blocks[i]? = some b') :
    ∃ b, p.blocks[i]? = some b ∧ b'.succs = b.succs ∧
      (b'.toBasicBlockFor arch).ops.foldl stepNext st = (b.toBasicBlockFor arch).ops.foldl stepNext st ∧
      (i ≠ 0 → b' = b) ∧
      (i = 0 → st = ⟨[], [], []⟩ →
        ((∃ st', SbTraceSafe st (b'.toBasicBlockFor arch).ops st') ↔
          (∃ st', SbTraceSafe st (b.toBasicBlockFor arch).ops st')) ∧
        ((∃ st', SbTraceRegSafe st (b'.toBasicBlockFor arch).ops st') ↔
          (∃ st', SbTraceRegSafe st (b.toBasicBlockFor arch).ops st'))) := by
  by_cases h0 : i = 0
  · subst h0
    obtain ⟨b, hb, rfl⟩ := pre_get0' hq hb'
    -- every prologue op is `valuOrMfma`, the identity on the scoreboard and safe on empty queues
    have hops : ∀ ins ∈ pro, ∃ r w, ins.toSbOpFor arch = .valuOrMfma r w := by
      intro ins hi
      have := List.all_eq_true.mp hpro ins hi
      cases ins <;> simp [isSalMov] at this <;> exact ⟨_, _, rfl⟩
    have hfold : ∀ st, (pro.map (Cdna3Instr.toSbOpFor arch)).foldl stepNext st = st := by
      clear hb hq hb'
      induction pro with
      | nil => intro st; rfl
      | cons x xs ih =>
          intro st
          obtain ⟨r, w, hx⟩ := hops x List.mem_cons_self
          simp only [List.map_cons, List.foldl_cons, hx, stepNext]
          exact ih (by simp [List.all_cons] at hpro ⊢; exact hpro.2)
            (fun i hi => hops i (List.mem_cons_of_mem _ hi)) st
    refine ⟨b, hb, rfl, ?_, fun h => absurd rfl h, fun _ hst => ?_⟩
    · simp only [Cdna3Block.toBasicBlockFor, List.map_append, List.foldl_append, hfold]
    · subst hst
      have hpre : ∀ (P : ScoreboardState → List SbOp → ScoreboardState → Prop),
          (∀ s op rest s', stepSafe s op = true → P (stepNext s op) rest s' → P s (op :: rest) s') →
          True := fun _ _ => trivial
      clear hpre
      have hsafe : ∀ xs : List Cdna3Instr, xs.all isSalMov = true → ∀ (ys : List SbOp),
          ((∃ st', SbTraceSafe ⟨[], [], []⟩ (xs.map (Cdna3Instr.toSbOpFor arch) ++ ys) st') ↔
            (∃ st', SbTraceSafe ⟨[], [], []⟩ ys st')) ∧
          ((∃ st', SbTraceRegSafe ⟨[], [], []⟩ (xs.map (Cdna3Instr.toSbOpFor arch) ++ ys) st') ↔
            (∃ st', SbTraceRegSafe ⟨[], [], []⟩ ys st')) := by
        intro xs hxs ys
        induction xs with
        | nil => exact ⟨Iff.rfl, Iff.rfl⟩
        | cons x xs ih =>
            simp only [List.all_cons, Bool.and_eq_true] at hxs
            obtain ⟨ih1, ih2⟩ := ih hxs.2
            have hx : ∃ r w, x.toSbOpFor arch = .valuOrMfma r w := by
              cases x <;> simp [isSalMov] at hxs <;> exact ⟨_, _, rfl⟩
            obtain ⟨r, w, hxe⟩ := hx
            simp only [List.map_cons, List.cons_append, hxe]
            have hs1 : stepSafe ⟨[], [], []⟩ (.valuOrMfma r w) = true := by
              simp [stepSafe, stepRegSafe, stepLdsSafe, anyRegPending, regPendingIn,
                ldsReadRegPending]
            have hs2 : stepRegSafe ⟨[], [], []⟩ (.valuOrMfma r w) = true := by
              simp [stepRegSafe, anyRegPending, regPendingIn]
            refine ⟨⟨fun ⟨st', h⟩ => ?_, fun ⟨st', h⟩ => ?_⟩, ⟨fun ⟨st', h⟩ => ?_, fun ⟨st', h⟩ => ?_⟩⟩
            · cases h with
              | cons _ hr => exact ih1.mp ⟨st', by simpa [stepNext] using hr⟩
            · obtain ⟨st'', h'⟩ := ih1.mpr ⟨st', h⟩
              exact ⟨st'', .cons hs1 (by simpa [stepNext] using h')⟩
            · cases h with
              | cons _ hr => exact ih2.mp ⟨st', by simpa [stepNext] using hr⟩
            · obtain ⟨st'', h'⟩ := ih2.mpr ⟨st', h⟩
              exact ⟨st'', .cons hs2 (by simpa [stepNext] using h')⟩
      simp only [Cdna3Block.toBasicBlockFor, List.map_append]
      exact hsafe pro hpro _
  · rw [pre_get_ne hq h0] at hb'
    exact ⟨b', hb', rfl, rfl, fun _ => rfl, fun h => absurd h h0⟩

omit [OpLean.Lang.HwFp] in
private theorem prologue_reach (arch : String) (hq : q.blocks = prependEntry pro p.blocks)
    (hpro : pro.all isSalMov = true) (hne : noEntryReentryBool p = true)
    {pc : Nat} {st : ScoreboardState}
    (hr : CfgReachable (q.blocks.map (Cdna3Block.toBasicBlockFor arch)) pc st) :
    CfgReachable (p.blocks.map (Cdna3Block.toBasicBlockFor arch)) pc st ∧
      (pc = 0 → st = ⟨[], [], []⟩) := by
  obtain ⟨hsucc0, _, _, _, _⟩ := noEntry_facts hne
  induction hr with
  | entry => exact ⟨.entry, fun _ => rfl⟩
  | @step pc succ bb st _ hbb hsucc ih =>
      rw [List.getElem?_map] at hbb
      cases hqb : q.blocks[pc]? with
      | none => rw [hqb] at hbb; cases hbb
      | some b' =>
          rw [hqb] at hbb; simp only [Option.map_some, Option.some.injEq] at hbb; subst hbb
          obtain ⟨b, hb, hsu, hfold, _, _⟩ := sbOps_prependEntry arch hq hpro st pc b' hqb
          have hbb' : (p.blocks.map (Cdna3Block.toBasicBlockFor arch))[pc]? =
              some (b.toBasicBlockFor arch) := by simp [hb]
          have hsucc' : succ ∈ (b.toBasicBlockFor arch).succs := by
            simpa [Cdna3Block.toBasicBlockFor, hsu] using hsucc
          refine ⟨?_, fun h0 => ?_⟩
          · rw [hfold]; exact CfgReachable.step ih.1 hbb' hsucc'
          · subst h0
            exact (hsucc0 b (List.mem_of_getElem? hb) (by simpa [Cdna3Block.toBasicBlockFor] using hsucc')).elim

omit [OpLean.Lang.HwFp] in
theorem prologue_cfgSafe (hq : q.blocks = prependEntry pro p.blocks) (harch : q.arch = p.arch)
    (hpro : pro.all isSalMov = true) (hne : noEntryReentryBool p = true)
    (hs : CfgSafe p.toSbCfg) : CfgSafe q.toSbCfg := by
  intro pc st bb hr hbb
  simp only [Cdna3Program.toSbCfg, harch] at hr hbb ⊢
  obtain ⟨hr', h0⟩ := prologue_reach p.arch hq hpro hne hr
  rw [List.getElem?_map] at hbb
  cases hqb : q.blocks[pc]? with
  | none => rw [hqb] at hbb; cases hbb
  | some b' =>
      rw [hqb] at hbb; simp only [Option.map_some, Option.some.injEq] at hbb; subst hbb
      obtain ⟨b, hb, _, _, hne0, h0'⟩ := sbOps_prependEntry p.arch hq hpro st pc b' hqb
      have hbb' : (p.blocks.map (Cdna3Block.toBasicBlockFor p.arch))[pc]? =
          some (b.toBasicBlockFor p.arch) := by simp [hb]
      have := hs pc st _ hr' hbb'
      by_cases hp0 : pc = 0
      · exact ((h0' hp0 (h0 hp0)).1).mpr this
      · rw [hne0 hp0]; exact this

omit [OpLean.Lang.HwFp] in
theorem prologue_cfgRegSafe (hq : q.blocks = prependEntry pro p.blocks) (harch : q.arch = p.arch)
    (hpro : pro.all isSalMov = true) (hne : noEntryReentryBool p = true)
    (hs : CfgRegSafe p.toSbCfg) : CfgRegSafe q.toSbCfg := by
  intro pc st bb hr hbb
  simp only [Cdna3Program.toSbCfg, harch] at hr hbb ⊢
  obtain ⟨hr', h0⟩ := prologue_reach p.arch hq hpro hne hr
  rw [List.getElem?_map] at hbb
  cases hqb : q.blocks[pc]? with
  | none => rw [hqb] at hbb; cases hbb
  | some b' =>
      rw [hqb] at hbb; simp only [Option.map_some, Option.some.injEq] at hbb; subst hbb
      obtain ⟨b, hb, _, _, hne0, h0'⟩ := sbOps_prependEntry p.arch hq hpro st pc b' hqb
      have hbb' : (p.blocks.map (Cdna3Block.toBasicBlockFor p.arch))[pc]? =
          some (b.toBasicBlockFor p.arch) := by simp [hb]
      have := hs pc st _ hr' hbb'
      by_cases hp0 : pc = 0
      · exact ((h0' hp0 (h0 hp0)).2).mpr this
      · rw [hne0 hp0]; exact this

end Prologue

-- ===========================================================================
-- 6. The complete emission stage
-- ===========================================================================

/-- **Emission stage** applied to `vk.compiledOptimized`: hazard waits, then (gfx1100 wave32) the
user-SGPR prologue and the padded `USER_SGPR_COUNT`. This is the program `emit-high-co` encodes. -/
def gfx11EmitStage (p : Cdna3Program) : Cdna3Program := addUserSgprPrologue (gfx11FixHazards p)

omit [OpLean.Lang.HwFp] in
theorem abiLaunchBvWaveState_zero (W : Nat) (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    abiLaunchBvWaveState 0 W abi hbm kernarg wgX wgY wgZ = abiInitBvWaveState W abi hbm kernarg wgX wgY wgZ := by
  simp only [abiLaunchBvWaveState, abiInitBvWaveState, Nat.add_zero]

omit [OpLean.Lang.HwFp] in
theorem abiLaunchBvWorkgroupState_zero (NW W : Nat) (abi : GAbiConfig) (hbm : BitVec 64 → BitVec 32)
    (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    abiLaunchBvWorkgroupState 0 NW W abi hbm kernarg wgX wgY wgZ =
      abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ := by
  simp only [abiLaunchBvWorkgroupState, abiLaunchBvWaveState_zero]
  rfl

omit [OpLean.Lang.HwFp] in
theorem proWg_launch (pad : Nat) (hpad : 3 ≤ pad) (NW W : Nat) (abi : GAbiConfig)
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    proWg (userSgprPrologue pad abi) (abiLaunchBvWorkgroupState pad NW W abi hbm kernarg wgX wgY wgZ) =
      abiInitBvWorkgroupState NW W abi hbm kernarg wgX wgY wgZ := by
  refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
  funext w
  simp only [proWg, proWgOn, List.mem_finRange, if_true, abiLaunchBvWorkgroupState]
  rw [userSgprPrologue_sgprs pad hpad]
  rfl

omit [OpLean.Lang.HwFp] in
theorem gfx11UserSgprPad_le (p : Cdna3Program) : gfx11UserSgprPad p ≤ 14 := by
  unfold gfx11UserSgprPad
  split <;> omega

omit [OpLean.Lang.HwFp] in
theorem gfx11UserSgprPad_ge {p : Cdna3Program} (h : gfx11UserSgprPad p ≠ 0) : 3 ≤ gfx11UserSgprPad p := by
  unfold gfx11UserSgprPad at h ⊢
  split at h
  · rename_i hc; simp only [hc, if_true]
    have : numWgIds p.abi ≤ 3 := by unfold numWgIds; split <;> split <;> split <;> omega
    omega
  · exact absurd rfl h

omit [OpLean.Lang.HwFp] in
private theorem fix_fields (p : Cdna3Program) :
    (gfx11FixHazards p).arch = p.arch ∧ (gfx11FixHazards p).wavefrontSize = p.wavefrontSize ∧
    (gfx11FixHazards p).abi = p.abi ∧ (gfx11FixHazards p).userSgprPad = p.userSgprPad := by
  obtain ⟨bs', h, _⟩ := gfx11FixHazards_spec p
  rw [h]; exact ⟨rfl, rfl, rfl, rfl⟩

omit [OpLean.Lang.HwFp] in
theorem gfx11EmitStage_userSgprPad (p : Cdna3Program) (h0 : p.userSgprPad = 0) :
    (gfx11EmitStage p).userSgprPad = gfx11UserSgprPad p := by
  obtain ⟨ha, hw, hb, hu⟩ := fix_fields p
  have hpad : gfx11UserSgprPad (gfx11FixHazards p) = gfx11UserSgprPad p := by
    simp only [gfx11UserSgprPad, ha, hw, hb]
  unfold gfx11EmitStage
  by_cases hz : gfx11UserSgprPad p = 0
  · rw [addUserSgprPrologue_eq_self (by rw [hpad, hz]), hu, h0, hz]
  · rw [addUserSgprPrologue_eq (by rw [hpad]; exact hz), hpad]

/-- **Emission-stage semantics (single wave).** Running the emitted program from the hardware
launch state (workgroup ids at `s[2 + userSgprPad …]`) is running `p` from `abiInitBvWaveState`. -/
theorem gfx11EmitStage_bvExec_iff (p : Cdna3Program) (h0 : p.userSgprPad = 0)
    (hne : gfx11UserSgprPad p ≠ 0 → noEntryReentryBool (gfx11FixHazards p) = true) {W : Nat}
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (stF : BvWaveState W) :
    BvFallthroughCfgExec (gfx11EmitStage p)
        (abiLaunchBvWaveState (gfx11EmitStage p).userSgprPad W p.abi hbm kernarg wgX wgY wgZ) stF ↔
      BvFallthroughCfgExec p (abiInitBvWaveState W p.abi hbm kernarg wgX wgY wgZ) stF := by
  obtain ⟨bs', hfix, hnop⟩ := gfx11FixHazards_spec p
  obtain ⟨ha, hw, hb, _⟩ := fix_fields p
  rw [gfx11EmitStage_userSgprPad p h0]
  have hpadEq : gfx11UserSgprPad (gfx11FixHazards p) = gfx11UserSgprPad p := by
    simp only [gfx11UserSgprPad, ha, hw, hb]
  by_cases hz : gfx11UserSgprPad p = 0
  · rw [hz, abiLaunchBvWaveState_zero]
    have he : gfx11EmitStage p = gfx11FixHazards p := by
      unfold gfx11EmitStage; exact addUserSgprPrologue_eq_self (by rw [hpadEq, hz])
    rw [he, hfix]
    exact hzNop_bvFallthroughCfgExec_iff hnop _ _
  · have he : gfx11EmitStage p =
        { (gfx11FixHazards p) with
          userSgprPad := gfx11UserSgprPad p
          blocks := prependEntry (userSgprPrologue (gfx11UserSgprPad p) p.abi)
            (gfx11FixHazards p).blocks } := by
      unfold gfx11EmitStage
      rw [addUserSgprPrologue_eq (by rw [hpadEq]; exact hz)]; simp only [hpadEq, hb]
    rw [he, prologue_bvFallthroughCfgExec_iff rfl (userSgprPrologue_salMov _ _) (hne hz),
      userSgprPrologue_exec _ (gfx11UserSgprPad_ge hz), hfix]
    exact hzNop_bvFallthroughCfgExec_iff hnop _ _

/-- **Emission-stage semantics (workgroup).** -/
theorem gfx11EmitStage_bvWgExec_iff (p : Cdna3Program) (h0 : p.userSgprPad = 0)
    (hne : gfx11UserSgprPad p ≠ 0 → noEntryReentryBool (gfx11FixHazards p) = true) {NW W : Nat}
    (hbm : BitVec 64 → BitVec 32) (kernarg : Nat → BitVec 32) (wgX wgY wgZ : BitVec 32)
    (stF : BvWorkgroupState NW W) :
    BvWgFallthroughExec (gfx11EmitStage p)
        (abiLaunchBvWorkgroupState (gfx11EmitStage p).userSgprPad NW W p.abi hbm kernarg wgX wgY wgZ) stF ↔
      BvWgFallthroughExec p (abiInitBvWorkgroupState NW W p.abi hbm kernarg wgX wgY wgZ) stF := by
  obtain ⟨bs', hfix, hnop⟩ := gfx11FixHazards_spec p
  obtain ⟨ha, hw, hb, _⟩ := fix_fields p
  rw [gfx11EmitStage_userSgprPad p h0]
  have hpadEq : gfx11UserSgprPad (gfx11FixHazards p) = gfx11UserSgprPad p := by
    simp only [gfx11UserSgprPad, ha, hw, hb]
  by_cases hz : gfx11UserSgprPad p = 0
  · rw [hz, abiLaunchBvWorkgroupState_zero]
    have he : gfx11EmitStage p = gfx11FixHazards p := by
      unfold gfx11EmitStage; exact addUserSgprPrologue_eq_self (by rw [hpadEq, hz])
    rw [he, hfix]
    exact hzNop_bvWgFallthroughExec_iff hnop _ _
  · have he : gfx11EmitStage p =
        { (gfx11FixHazards p) with
          userSgprPad := gfx11UserSgprPad p
          blocks := prependEntry (userSgprPrologue (gfx11UserSgprPad p) p.abi)
            (gfx11FixHazards p).blocks } := by
      unfold gfx11EmitStage
      rw [addUserSgprPrologue_eq (by rw [hpadEq]; exact hz)]; simp only [hpadEq, hb]
    rw [he, prologue_bvWgFallthroughExec_iff rfl (userSgprPrologue_salMov _ _) (hne hz),
      proWg_launch _ (gfx11UserSgprPad_ge hz), hfix]
    exact hzNop_bvWgFallthroughExec_iff hnop _ _

omit [OpLean.Lang.HwFp] in
theorem gfx11EmitStage_cfgSafe (p : Cdna3Program)
    (hne : gfx11UserSgprPad p ≠ 0 → noEntryReentryBool (gfx11FixHazards p) = true) (hs : CfgSafe p.toSbCfg) :
    CfgSafe (gfx11EmitStage p).toSbCfg := by
  obtain ⟨bs', hfix, hnop⟩ := gfx11FixHazards_spec p
  have hs1 : CfgSafe (gfx11FixHazards p).toSbCfg := by rw [hfix]; exact hzNop_cfgSafe hnop hs
  unfold gfx11EmitStage
  by_cases hz : gfx11UserSgprPad (gfx11FixHazards p) = 0
  · rw [addUserSgprPrologue_eq_self hz]; exact hs1
  · rw [addUserSgprPrologue_eq hz]
    have hpadEq : gfx11UserSgprPad (gfx11FixHazards p) = gfx11UserSgprPad p := by
      obtain ⟨ha, hw, hb, _⟩ := fix_fields p
      simp only [gfx11UserSgprPad, ha, hw, hb]
    exact prologue_cfgSafe (p := gfx11FixHazards p) rfl rfl (userSgprPrologue_salMov _ _)
      (hne (by rw [← hpadEq]; exact hz)) hs1

omit [OpLean.Lang.HwFp] in
theorem gfx11EmitStage_cfgRegSafe (p : Cdna3Program)
    (hne : gfx11UserSgprPad p ≠ 0 → noEntryReentryBool (gfx11FixHazards p) = true) (hs : CfgRegSafe p.toSbCfg) :
    CfgRegSafe (gfx11EmitStage p).toSbCfg := by
  obtain ⟨bs', hfix, hnop⟩ := gfx11FixHazards_spec p
  have hs1 : CfgRegSafe (gfx11FixHazards p).toSbCfg := by rw [hfix]; exact hzNop_cfgRegSafe hnop hs
  unfold gfx11EmitStage
  by_cases hz : gfx11UserSgprPad (gfx11FixHazards p) = 0
  · rw [addUserSgprPrologue_eq_self hz]; exact hs1
  · rw [addUserSgprPrologue_eq hz]
    have hpadEq : gfx11UserSgprPad (gfx11FixHazards p) = gfx11UserSgprPad p := by
      obtain ⟨ha, hw, hb, _⟩ := fix_fields p
      simp only [gfx11UserSgprPad, ha, hw, hb]
    exact prologue_cfgRegSafe (p := gfx11FixHazards p) rfl rfl (userSgprPrologue_salMov _ _)
      (hne (by rw [← hpadEq]; exact hz)) hs1

omit [OpLean.Lang.HwFp] in
theorem gfx11EmitStage_fields (p : Cdna3Program) :
    (gfx11EmitStage p).arch = p.arch ∧ (gfx11EmitStage p).wavefrontSize = p.wavefrontSize ∧
    (gfx11EmitStage p).abi = p.abi ∧ (gfx11EmitStage p).name = p.name ∧
    (gfx11EmitStage p).vgprCount = p.vgprCount ∧ (gfx11EmitStage p).agprCount = p.agprCount ∧
    (gfx11EmitStage p).sgprCount = p.sgprCount ∧ (gfx11EmitStage p).ldsBytes = p.ldsBytes ∧
    (gfx11EmitStage p).scratchBytes = p.scratchBytes ∧
    (gfx11EmitStage p).maxFlatWorkgroupSize = p.maxFlatWorkgroupSize := by
  obtain ⟨bs', hfix, _⟩ := gfx11FixHazards_spec p
  unfold gfx11EmitStage
  by_cases hz : gfx11UserSgprPad (gfx11FixHazards p) = 0
  · rw [addUserSgprPrologue_eq_self hz, hfix]; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  · rw [addUserSgprPrologue_eq hz, hfix]; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

-- ===========================================================================
-- 7. Execution-level hazard freedom (bridge to the fall-through semantics)
-- ===========================================================================

/-- Control instructions: `s_endpgm`, `s_branch`, `s_cbranch_scc0/1`. -/
def Cdna3Instr.isCtrl : Cdna3Instr → Bool
  | .sEndpgm | .sBranch _ | .sCbranchScc1 _ | .sCbranchScc0 _ => true
  | _ => false

/-- Unconditional control instructions (`s_endpgm`, `s_branch`): control never passes them. -/
def Cdna3Instr.isUncondCtrl : Cdna3Instr → Bool
  | .sEndpgm | .sBranch _ => true
  | _ => false

omit [OpLean.Lang.HwFp] in
theorem Cdna3Instr.gfx11HzOp_of_isCtrl {ins : Cdna3Instr} (h : ins.isCtrl = true) :
    ins.gfx11HzOp = .other := by
  cases ins <;> simp [Cdna3Instr.isCtrl] at h <;> rfl

omit [OpLean.Lang.HwFp] in
theorem Cdna3Instr.isUncondCtrl_of_not_isCtrl {ins : Cdna3Instr} (h : ins.isCtrl = false) :
    ins.isUncondCtrl = false := by
  cases ins <;> simp_all [Cdna3Instr.isCtrl, Cdna3Instr.isUncondCtrl]

/-- After the first control instruction a block holds only control instructions, so a taken
branch never skips a VALU, `v_nop` or `s_waitcnt_depctr`. -/
def ctrlTailOk : List Cdna3Instr → Bool
  | [] => true
  | i :: rest => if i.isCtrl then rest.all Cdna3Instr.isCtrl else ctrlTailOk rest

omit [OpLean.Lang.HwFp] in
theorem ctrlTailOk_of_all {l : List Cdna3Instr} (h : l.all Cdna3Instr.isCtrl = true) :
    ctrlTailOk l = true := by
  induction l with
  | nil => rfl
  | cons i rest _ =>
      simp only [List.all_cons, Bool.and_eq_true] at h
      simp [ctrlTailOk, h.1, h.2]

/-- Every branch target of the block is listed in `succs`. -/
def branchTargetsInSuccs (succs : List Nat) (l : List Cdna3Instr) : Bool :=
  l.all fun ins => match branchTargetId? ins with
    | some t => succs.contains t
    | none => true

/-- Block well-formedness for the execution bridge: `id = index`, control instructions only at
the tail, every branch target listed in `succs`, and the fall-through successor `i + 1` listed in
`succs` whenever control can fall off the end of the block (no `s_branch`/`s_endpgm`). -/
def gfx11BlockWfBool (n i : Nat) (b : Cdna3Block) : Bool :=
  b.id == i && ctrlTailOk b.instrs && branchTargetsInSuccs b.succs b.instrs &&
    (b.instrs.any Cdna3Instr.isUncondCtrl || !decide (i + 1 < n) || b.succs.contains (i + 1))

def gfx11CfgWfGo (n : Nat) : Nat → List Cdna3Block → Bool
  | _, [] => true
  | i, b :: bs => gfx11BlockWfBool n i b && gfx11CfgWfGo n (i + 1) bs

/-- Decidable CFG well-formedness: the `succs` lists over-approximate the control flow of the
hardware fall-through semantics (`BvFallthroughCfgSteps`). -/
def gfx11CfgWfBool (blocks : List Cdna3Block) : Bool := gfx11CfgWfGo blocks.length 0 blocks

omit [OpLean.Lang.HwFp] in
theorem gfx11CfgWfGo_get {n : Nat} : ∀ (bs : List Cdna3Block) (i k : Nat) (b : Cdna3Block),
    gfx11CfgWfGo n i bs = true → bs[k]? = some b → gfx11BlockWfBool n (i + k) b = true
  | [], _, _, _, _, hk => by simp at hk
  | c :: cs, i, 0, b, h, hk => by
      simp only [gfx11CfgWfGo, Bool.and_eq_true] at h
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hk
      subst hk
      simpa using h.1
  | c :: cs, i, k + 1, b, h, hk => by
      simp only [gfx11CfgWfGo, Bool.and_eq_true] at h
      simp only [List.getElem?_cons_succ] at hk
      have := gfx11CfgWfGo_get cs (i + 1) k b h.2 hk
      rwa [show i + 1 + k = i + (k + 1) by omega] at this

/-- The instructions a wave executes in a block from state `st` (mirrors
`execBvFallthroughBlockInstrs`): everything up to and including the taken branch or `s_endpgm`,
or the whole block if control falls off its end. -/
def bvFallthroughBlockTrace {W : Nat} : List Cdna3Instr → BvWaveState W → List Cdna3Instr
  | [], _ => []
  | ins :: rest, st =>
      match ins with
      | .sEndpgm => [.sEndpgm]
      | .sBranch tgt => [.sBranch tgt]
      | .sCbranchScc1 tgt =>
          if st.scc then [.sCbranchScc1 tgt] else .sCbranchScc1 tgt :: bvFallthroughBlockTrace rest st
      | .sCbranchScc0 tgt =>
          if !st.scc then [.sCbranchScc0 tgt] else .sCbranchScc0 tgt :: bvFallthroughBlockTrace rest st
      | _ => ins :: bvFallthroughBlockTrace rest (execBvInstr ins st)

private theorem trace_cons_nonCtrl {W : Nat} {ins : Cdna3Instr} (h : ins.isCtrl = false)
    (rest : List Cdna3Instr) (st : BvWaveState W) :
    bvFallthroughBlockTrace (ins :: rest) st = ins :: bvFallthroughBlockTrace rest (execBvInstr ins st) := by
  cases ins <;> simp [Cdna3Instr.isCtrl] at h <;> first | rfl | simp [bvFallthroughBlockTrace]

private theorem exec_cons_nonCtrl {W : Nat} (ft : Option Nat) {ins : Cdna3Instr}
    (h : ins.isCtrl = false) (rest : List Cdna3Instr) (st : BvWaveState W) :
    execBvFallthroughBlockInstrs ft (ins :: rest) st =
      execBvFallthroughBlockInstrs ft rest (execBvInstr ins st) := by
  cases ins <;> simp [Cdna3Instr.isCtrl] at h <;> first | rfl | simp [execBvFallthroughBlockInstrs]

omit [OpLean.Lang.HwFp] in
private theorem runOps_allCtrl (s : Gfx11HzState) : ∀ l : List Cdna3Instr,
    l.all Cdna3Instr.isCtrl = true → gfx11RunOps s (l.map Cdna3Instr.gfx11HzOp) = (true, s)
  | [], _ => rfl
  | i :: rest, h => by
      simp only [List.all_cons, Bool.and_eq_true] at h
      simp [gfx11RunOps, Cdna3Instr.gfx11HzOp_of_isCtrl h.1, gfx11StepNext, gfx11StepSafe,
        runOps_allCtrl s rest h.2]

omit [OpLean.Lang.HwFp] in
private theorem runOps_cons_other (s : Gfx11HzState) {ins : Cdna3Instr} (h : ins.isCtrl = true)
    (l : List Cdna3Instr) :
    gfx11RunOps s ((ins :: l).map Cdna3Instr.gfx11HzOp) = gfx11RunOps s (l.map Cdna3Instr.gfx11HzOp) := by
  simp [gfx11RunOps, Cdna3Instr.gfx11HzOp_of_isCtrl h, gfx11StepNext, gfx11StepSafe]

/-- Block-level bridge: running the abstract hazard machine over the executed part of a block
gives the same result as over the whole block (the skipped tail holds only control
instructions), and the block is left only to a listed successor or by falling off its end. -/
private theorem block_trace_run {W : Nat} (succs : List Nat) (ft : Option Nat) :
    ∀ (l : List Cdna3Instr) (st : BvWaveState W) (s : Gfx11HzState),
      ctrlTailOk l = true → branchTargetsInSuccs succs l = true →
      gfx11RunOps s ((bvFallthroughBlockTrace l st).map Cdna3Instr.gfx11HzOp) =
          gfx11RunOps s (l.map Cdna3Instr.gfx11HzOp) ∧
        ∀ st' mid, execBvFallthroughBlockInstrs ft l st = (st', some mid) →
          mid ∈ succs ∨ (ft = some mid ∧ l.any Cdna3Instr.isUncondCtrl = false)
  | [], st, s, _, _ => by
      refine ⟨rfl, fun st' mid h => Or.inr ?_⟩
      simp only [execBvFallthroughBlockInstrs, Prod.mk.injEq] at h
      exact ⟨h.2, rfl⟩
  | ins :: rest, st, s, hc, hb => by
      simp only [branchTargetsInSuccs, List.all_cons, Bool.and_eq_true] at hb
      obtain ⟨hb1, hb2⟩ := hb
      by_cases hctrl : ins.isCtrl = true
      · have hrest : rest.all Cdna3Instr.isCtrl = true := by
          simpa [ctrlTailOk, hctrl] using hc
        have hAll : (ins :: rest).all Cdna3Instr.isCtrl = true := by
          simp [hctrl, hrest]
        have hRun := runOps_allCtrl s (ins :: rest) hAll
        have hIH := block_trace_run succs ft rest st s (ctrlTailOk_of_all hrest) hb2
        cases ins <;> simp [Cdna3Instr.isCtrl] at hctrl
        case sCbranchScc1 tgt =>
          have hmem : tgt ∈ succs := by simpa [branchTargetId?] using hb1
          by_cases hs : st.scc = true
          · have ht : bvFallthroughBlockTrace (.sCbranchScc1 tgt :: rest) st = [.sCbranchScc1 tgt] := by
              simp [bvFallthroughBlockTrace, hs]
            have he : execBvFallthroughBlockInstrs ft (.sCbranchScc1 tgt :: rest) st = (st, some tgt) := by
              simp [execBvFallthroughBlockInstrs, hs]
            refine ⟨?_, fun st' mid h => Or.inl ?_⟩
            · rw [ht, hRun, runOps_allCtrl s [.sCbranchScc1 tgt] rfl]
            · rw [he] at h
              simp only [Prod.mk.injEq, Option.some.injEq] at h
              rw [← h.2]; exact hmem
          · have hs' : st.scc = false := by simpa using hs
            have ht : bvFallthroughBlockTrace (.sCbranchScc1 tgt :: rest) st =
                .sCbranchScc1 tgt :: bvFallthroughBlockTrace rest st := by
              simp [bvFallthroughBlockTrace, hs']
            have he : execBvFallthroughBlockInstrs ft (.sCbranchScc1 tgt :: rest) st =
                execBvFallthroughBlockInstrs ft rest st := by
              simp [execBvFallthroughBlockInstrs, hs']
            refine ⟨?_, fun st' mid h => ?_⟩
            · rw [ht, runOps_cons_other s (ins := .sCbranchScc1 tgt) rfl,
                runOps_cons_other s (ins := .sCbranchScc1 tgt) rfl, hIH.1]
            · rw [he] at h
              rcases hIH.2 st' mid h with h1 | ⟨h1, h2⟩
              · exact Or.inl h1
              · exact Or.inr ⟨h1, by simp [Cdna3Instr.isUncondCtrl, h2]⟩
        case sCbranchScc0 tgt =>
          have hmem : tgt ∈ succs := by simpa [branchTargetId?] using hb1
          by_cases hs : st.scc = false
          · have ht : bvFallthroughBlockTrace (.sCbranchScc0 tgt :: rest) st = [.sCbranchScc0 tgt] := by
              simp [bvFallthroughBlockTrace, hs]
            have he : execBvFallthroughBlockInstrs ft (.sCbranchScc0 tgt :: rest) st = (st, some tgt) := by
              simp [execBvFallthroughBlockInstrs, hs]
            refine ⟨?_, fun st' mid h => Or.inl ?_⟩
            · rw [ht, hRun, runOps_allCtrl s [.sCbranchScc0 tgt] rfl]
            · rw [he] at h
              simp only [Prod.mk.injEq, Option.some.injEq] at h
              rw [← h.2]; exact hmem
          · have hs' : st.scc = true := by simpa using hs
            have ht : bvFallthroughBlockTrace (.sCbranchScc0 tgt :: rest) st =
                .sCbranchScc0 tgt :: bvFallthroughBlockTrace rest st := by
              simp [bvFallthroughBlockTrace, hs']
            have he : execBvFallthroughBlockInstrs ft (.sCbranchScc0 tgt :: rest) st =
                execBvFallthroughBlockInstrs ft rest st := by
              simp [execBvFallthroughBlockInstrs, hs']
            refine ⟨?_, fun st' mid h => ?_⟩
            · rw [ht, runOps_cons_other s (ins := .sCbranchScc0 tgt) rfl,
                runOps_cons_other s (ins := .sCbranchScc0 tgt) rfl, hIH.1]
            · rw [he] at h
              rcases hIH.2 st' mid h with h1 | ⟨h1, h2⟩
              · exact Or.inl h1
              · exact Or.inr ⟨h1, by simp [Cdna3Instr.isUncondCtrl, h2]⟩
        case sBranch tgt =>
          have hmem : tgt ∈ succs := by simpa [branchTargetId?] using hb1
          have ht : bvFallthroughBlockTrace (.sBranch tgt :: rest) st = [.sBranch tgt] := by
            simp [bvFallthroughBlockTrace]
          have he : execBvFallthroughBlockInstrs ft (.sBranch tgt :: rest) st = (st, some tgt) := by
            simp [execBvFallthroughBlockInstrs]
          refine ⟨?_, fun st' mid h => Or.inl ?_⟩
          · rw [ht, hRun, runOps_allCtrl s [.sBranch tgt] rfl]
          · rw [he] at h
            simp only [Prod.mk.injEq, Option.some.injEq] at h
            rw [← h.2]; exact hmem
        case sEndpgm =>
          have ht : bvFallthroughBlockTrace (.sEndpgm :: rest) st = [.sEndpgm] := by
            simp [bvFallthroughBlockTrace]
          refine ⟨?_, fun st' mid h => ?_⟩
          · rw [ht, hRun, runOps_allCtrl s [.sEndpgm] rfl]
          · simp [execBvFallthroughBlockInstrs] at h
      · have hf : ins.isCtrl = false := by simpa using hctrl
        have hc' : ctrlTailOk rest = true := by simpa [ctrlTailOk, hf] using hc
        have hIH := block_trace_run succs ft rest (execBvInstr ins st)
          (gfx11StepNext s ins.gfx11HzOp) hc' hb2
        rw [trace_cons_nonCtrl hf, exec_cons_nonCtrl ft hf]
        refine ⟨?_, fun st' mid h => ?_⟩
        · simp only [List.map_cons, gfx11RunOps, hIH.1]
        · rcases hIH.2 st' mid h with h1 | ⟨h1, h2⟩
          · exact Or.inl h1
          · exact Or.inr ⟨h1, by simp [Cdna3Instr.isUncondCtrl_of_not_isCtrl hf, h2]⟩

/-- Executed-instruction trace of the hardware fall-through CFG semantics: `BvFallthroughCfgSteps`
together with the instructions executed in each block (`bvFallthroughBlockTrace`). -/
inductive BvFallthroughCfgTrace {W : Nat} (prog : Cdna3Program) :
    Nat → BvWaveState W → Nat → BvWaveState W → List Cdna3Instr → Prop where
  | refl (pc : Nat) (st : BvWaveState W) : BvFallthroughCfgTrace prog pc st pc st []
  | step {pc mid dst : Nat} {blk : Cdna3Block} {st st' st'' : BvWaveState W} {tr : List Cdna3Instr} :
      prog.blocks[pc]? = some blk →
      execBvFallthroughBlockInstrs (prog.blocks[pc + 1]?.map (·.id)) blk.instrs st =
        (st', some mid) →
      BvFallthroughCfgTrace prog mid st' dst st'' tr →
      BvFallthroughCfgTrace prog pc st dst st'' (bvFallthroughBlockTrace blk.instrs st ++ tr)

theorem bvFallthroughCfgSteps_iff_trace {W : Nat} {prog : Cdna3Program} {pc dst : Nat}
    {st st' : BvWaveState W} :
    BvFallthroughCfgSteps prog pc st dst st' ↔ ∃ tr, BvFallthroughCfgTrace prog pc st dst st' tr := by
  constructor
  · intro h
    induction h with
    | refl pc st => exact ⟨[], .refl pc st⟩
    | step hb hex _ ih =>
        obtain ⟨tr, htr⟩ := ih
        exact ⟨_, .step hb hex htr⟩
  · rintro ⟨tr, h⟩
    induction h with
    | refl pc st => exact .refl pc st
    | step hb hex _ ih => exact .step hb hex ih

/-- **Execution-level gfx11 hazard freedom.** For every initial state, every instruction sequence a
wave executes under the hardware fall-through semantics (`BvFallthroughCfgSteps`: branch targets and
fall-through ids, leaving a block at the first taken branch), from the entry block through the
executed part of the block it reaches, is free of the gfx11 `VALUTransUse` and `WMMA` hazards.
This is a statement about executed instruction sequences, not about the `succs` metadata. -/
def ExecGfx11HazardFree (p : Cdna3Program) : Prop :=
  ∀ (W : Nat) (st₀ : BvWaveState W) (pc : Nat) (st : BvWaveState W) (tr : List Cdna3Instr)
    (blk : Cdna3Block),
    BvFallthroughCfgTrace p 0 st₀ pc st tr → p.blocks[pc]? = some blk →
    Gfx11HazardFree ((tr ++ bvFallthroughBlockTrace blk.instrs st).map Cdna3Instr.gfx11HzOp)

/-- **Execution bridge.** A passing invariant certificate plus the CFG well-formedness check
imply execution-level hazard freedom. -/
theorem gfx11CheckInv_exec_sound {p : Cdna3Program} {inv : List Gfx11HzState}
    (h : gfx11CheckInv p.blocks inv = true) (hwf : gfx11CfgWfBool p.blocks = true) :
    ExecGfx11HazardFree p := by
  obtain ⟨hentry, hspec⟩ := gfx11CheckInv_spec h
  have hblk : ∀ i b, p.blocks[i]? = some b → gfx11BlockWfBool p.blocks.length i b = true := by
    intro i b hb
    have := gfx11CfgWfGo_get p.blocks 0 i b hwf hb
    simpa using this
  have key : ∀ {W : Nat} {pc : Nat} {st : BvWaveState W} {dst : Nat} {st' : BvWaveState W}
      {tr : List Cdna3Instr}, BvFallthroughCfgTrace p pc st dst st' tr →
      ∀ s : Gfx11HzState, (pc < p.blocks.length → ∃ sI, inv[pc]? = some sI ∧ s.Le sI) →
      (gfx11RunOps s (tr.map Cdna3Instr.gfx11HzOp)).1 = true ∧
      (dst < p.blocks.length → ∃ sI, inv[dst]? = some sI ∧
        (gfx11RunOps s (tr.map Cdna3Instr.gfx11HzOp)).2.Le sI) := by
    intro W pc st dst st' tr htr
    induction htr with
    | refl pc st => intro s hs; exact ⟨rfl, hs⟩
    | @step pc mid dst blk st st' st'' tr hb hex _ ih =>
        intro s hs
        have hpc : pc < p.blocks.length := (List.getElem?_eq_some_iff.mp hb).1
        obtain ⟨sI, hsI, hle⟩ := hs hpc
        obtain ⟨sI', hsI', hrun, hsucc⟩ := hspec pc blk hb
        rw [hsI] at hsI'; cases hsI'
        have hanti := gfx11RunOps_anti hle (gfx11BlockOps blk) hrun
        have hw := hblk pc blk hb
        simp only [gfx11BlockWfBool, Bool.and_eq_true] at hw
        obtain ⟨⟨⟨_, hct⟩, hbt⟩, hft⟩ := hw
        have hB := block_trace_run blk.succs (p.blocks[pc + 1]?.map (·.id)) blk.instrs st s hct hbt
        have hB1 : gfx11RunOps s ((bvFallthroughBlockTrace blk.instrs st).map Cdna3Instr.gfx11HzOp) =
            gfx11RunOps s (gfx11BlockOps blk) := hB.1
        have hmid : mid < p.blocks.length → ∃ sM, inv[mid]? = some sM ∧
            (gfx11RunOps s (gfx11BlockOps blk)).2.Le sM := by
          intro hmidlt
          have hmem : mid ∈ blk.succs := by
            rcases hB.2 st' mid hex with h1 | ⟨h1, h2⟩
            · exact h1
            · cases hnext : p.blocks[pc + 1]? with
              | none => rw [hnext] at h1; simp at h1
              | some nb =>
                  rw [hnext] at h1
                  simp only [Option.map_some, Option.some.injEq] at h1
                  have hnw := hblk (pc + 1) nb hnext
                  simp only [gfx11BlockWfBool, Bool.and_eq_true, beq_iff_eq] at hnw
                  have hmid' : mid = pc + 1 := by rw [← h1]; exact hnw.1.1.1
                  subst hmid'
                  simp only [Bool.or_eq_true] at hft
                  rcases hft with (hu | hn) | hcn
                  · rw [h2] at hu; cases hu
                  · simp at hn; omega
                  · simpa using hcn
          obtain ⟨s', hs', hle'⟩ := hsucc mid hmem hmidlt
          exact ⟨s', hs', hanti.2.trans hle'⟩
        obtain ⟨ih1, ih2⟩ := ih ((gfx11RunOps s (gfx11BlockOps blk)).2) hmid
        rw [List.map_append, gfx11RunOps_append, hB1]
        exact ⟨by simp [hanti.1, ih1], ih2⟩
  intro W st₀ pc st tr blk htr hb
  obtain ⟨k1, k2⟩ := key htr {} hentry
  have hpc : pc < p.blocks.length := (List.getElem?_eq_some_iff.mp hb).1
  obtain ⟨sI, hsI, hle⟩ := k2 hpc
  obtain ⟨sI', hsI', hrun, _⟩ := hspec pc blk hb
  rw [hsI] at hsI'; cases hsI'
  have hanti := gfx11RunOps_anti hle (gfx11BlockOps blk) hrun
  have hw := hblk pc blk hb
  simp only [gfx11BlockWfBool, Bool.and_eq_true] at hw
  have hB := block_trace_run (W := W) blk.succs none blk.instrs st
    (gfx11RunOps {} (tr.map Cdna3Instr.gfx11HzOp)).2 hw.1.1.2 hw.1.2
  have hB1 : gfx11RunOps (gfx11RunOps {} (tr.map Cdna3Instr.gfx11HzOp)).2
      ((bvFallthroughBlockTrace blk.instrs st).map Cdna3Instr.gfx11HzOp) =
      gfx11RunOps (gfx11RunOps {} (tr.map Cdna3Instr.gfx11HzOp)).2 (gfx11BlockOps blk) := hB.1
  apply gfx11RunOps_hazardFree ({} : Gfx11HzState)
  rw [List.map_append, gfx11RunOps_append, hB1]
  simp [k1, hanti.1]

/-- **Execution-level program hazard property** (what the emitted program satisfies): a gfx1100
program runs in wave32 and every executed instruction sequence is hazard-free
(`ExecGfx11HazardFree`). -/
def Gfx11ExecHazardSafe (p : Cdna3Program) : Prop :=
  p.arch = "gfx1100" → p.wavefrontSize = 32 ∧ ExecGfx11HazardFree p

-- ===========================================================================
-- 8. The emission certificate
-- ===========================================================================

/-- **Emission-stage certificate check** (evaluated by `decide +kernel` for every
`VerifiedKernel`, see `VerifiedKernel.emitProof`), on the program `q = gfx11EmitStage p` that is
actually encoded:
* `q` passes the gfx11 hazard checker (`gfx11HazardCheckProgram`);
* if the user-SGPR prologue is added, control never re-enters the entry block that holds it;
* on gfx1100, `q`'s `succs` lists over-approximate the hardware control flow (`gfx11CfgWfBool`),
  so hazard freedom holds for executed instruction sequences (`gfx11EmitCheck_execHazardSafe`);
* `q` passes the whole-program encoding check `checkProgramEncodeBool` (operands restricted to
  those whose meaning the model implements, verified encode/decode round trip);
* the kernarg segment size fits 32 bits and the wavefront size is 32 or 64 (descriptor fields). -/
def gfx11EmitCheck (p : Cdna3Program) : Bool :=
  let q := gfx11EmitStage p
  gfx11HazardCheckProgram q &&
    (gfx11UserSgprPad p == 0 || noEntryReentryBool (gfx11FixHazards p)) &&
    (q.arch != "gfx1100" || gfx11CfgWfBool q.blocks) &&
    OpLean.High.checkProgramEncodeBool q &&
    decide (q.abi.kernargBytes < 2 ^ 32) &&
    (q.wavefrontSize == 32 || q.wavefrontSize == 64)

omit [OpLean.Lang.HwFp] in
theorem gfx11EmitCheck_parts {p : Cdna3Program} (h : gfx11EmitCheck p = true) :
    gfx11HazardCheckProgram (gfx11EmitStage p) = true ∧
    (gfx11UserSgprPad p = 0 ∨ noEntryReentryBool (gfx11FixHazards p) = true) ∧
    ((gfx11EmitStage p).arch = "gfx1100" → gfx11CfgWfBool (gfx11EmitStage p).blocks = true) ∧
    OpLean.High.checkProgramEncodeBool (gfx11EmitStage p) = true ∧
    (gfx11EmitStage p).abi.kernargBytes < 2 ^ 32 ∧
    ((gfx11EmitStage p).wavefrontSize = 32 ∨ (gfx11EmitStage p).wavefrontSize = 64) := by
  simp only [gfx11EmitCheck, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, bne_iff_ne, ne_eq,
    decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩ := h
  refine ⟨h1, h2, fun ha => ?_, h4, h5, h6⟩
  rcases h3 with h3 | h3
  · exact absurd ha h3
  · exact h3

omit [OpLean.Lang.HwFp] in
theorem gfx11EmitCheck_hazardSafe {p : Cdna3Program} (h : gfx11EmitCheck p = true) :
    Gfx11HazardSafe (gfx11EmitStage p) :=
  gfx11HazardCheckProgram_sound (gfx11EmitCheck_parts h).1

/-- The emitted program is hazard-free along every *executed* instruction sequence. -/
theorem gfx11EmitCheck_execHazardSafe {p : Cdna3Program} (h : gfx11EmitCheck p = true) :
    Gfx11ExecHazardSafe (gfx11EmitStage p) := by
  intro harch
  obtain ⟨hz, _, hwf, _⟩ := gfx11EmitCheck_parts h
  simp only [gfx11HazardCheckProgram, harch, bne_self_eq_false, Bool.false_or,
    Bool.and_eq_true, beq_iff_eq] at hz
  exact ⟨hz.1, gfx11CheckInv_exec_sound hz.2 (hwf harch)⟩

omit [OpLean.Lang.HwFp] in
theorem gfx11EmitCheck_noEntry {p : Cdna3Program} (h : gfx11EmitCheck p = true) :
    gfx11UserSgprPad p ≠ 0 → noEntryReentryBool (gfx11FixHazards p) = true := by
  intro hz
  rcases (gfx11EmitCheck_parts h).2.1 with h0 | h1
  · exact absurd h0 hz
  · exact h1

omit [OpLean.Lang.HwFp] in
theorem gfx11EmitCheck_encode {p : Cdna3Program} (h : gfx11EmitCheck p = true) :
    OpLean.High.checkProgramEncodeBool (gfx11EmitStage p) = true :=
  (gfx11EmitCheck_parts h).2.2.2.1

omit [OpLean.Lang.HwFp] in
theorem gfx11EmitCheck_kernarg {p : Cdna3Program} (h : gfx11EmitCheck p = true) :
    (gfx11EmitStage p).abi.kernargBytes < 2 ^ 32 :=
  (gfx11EmitCheck_parts h).2.2.2.2.1

omit [OpLean.Lang.HwFp] in
theorem gfx11EmitCheck_wave {p : Cdna3Program} (h : gfx11EmitCheck p = true) :
    (gfx11EmitStage p).wavefrontSize = 32 ∨ (gfx11EmitStage p).wavefrontSize = 64 :=
  (gfx11EmitCheck_parts h).2.2.2.2.2

end OpLean.Lang
