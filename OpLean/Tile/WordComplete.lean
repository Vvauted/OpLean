/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Compiler.Language.Compile

/-!
# Completeness of the word-kernel compiler w.r.t. its gates (`OpLean.Tile.WordComplete`)

First end-to-end instance of the "if it compiles, it is proved" pattern for the existing
`WordKernelAst` (`OpLean.Language.Ast`) and its compiler `compileWordAst`
(`OpLean.Compiler.Language.Compile`).

* `WordKernelAst.WellFormed w cfg` — a decidable, source-level well-formedness predicate: at most
  7 inputs, at most 16 `u32` parameters, a register budget `regCount w.expr ≤ 40` (the number of
  virtual tile registers `compileWordExpr` allocates, computed on the AST), every input index
  `≤ numInputs`, every condition parameter index `< #u32 parameters`, and a wave count in
  `{1, 2, 4, 8, 16}`.
* `compileWordExpr_next` — the allocator uses exactly `regCount e` registers.
* `laneAsyncCheck_of_wellFormed` — **universal**: `WellFormed w cfg` implies
  `(compileWordAst w cfg suffix).laneAsyncCheck cfg.numWaves = true` for every `w`.
* `launchOk_of_wellFormed` — the launch conjunct of `GKernel.inflightCheck` holds universally.
* `compileWordAst_sound_of_wellFormed` — `compileWordAst_emitted_inflight_anyLaunch_sound` with the
  `laneAsyncCheck` gate and the power-of-two side condition discharged by `WellFormed`.

The remaining gates — the program-level conjuncts of `GKernel.inflightCheck` (`ctrlPure`,
`bodyCtrlPure`, `progInflightWf`, `wgpOk`, `crossOk`) and `defUseOk` — are Boolean analyses of
the *compiled CFG program* `compileKernel (lowerHKernel hk)` (after `insertAutoSync` and the
block-structured backend `compileStmtAux`); `crossOk`, `wgpOk` and `defUseOk` are fixpoint
analyses (`xInv`/`xFix`, `wgpCheck`, `inferFastHeaders`) whose result is not characterised by
any existing lemma. They are stated as explicit hypotheses here; see `~/takeover/tile/DESIGN.md`
(D4) for the plan to replace them by structural theorems.
-/

@[expose] public section

namespace OpLean.Language

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Compiler.Language

/-- Number of virtual tile registers `compileWordExpr` allocates for an expression. -/
def WordExpr.regCount : WordExpr → Nat
  | .input _ => 1
  | .un _ a => a.regCount + 1
  | .bin _ a b => a.regCount + b.regCount + 1
  | .fma a b c => a.regCount + b.regCount + c.regCount + 1
  | .reduce _ a => a.regCount + 1
  | .cond _ t e => max t.regCount e.regCount + 1

/-- Every input index is below `k`. -/
def WordExpr.tidsBelow (k : Nat) : WordExpr → Bool
  | .input tid => decide (tid < k)
  | .un _ a | .reduce _ a => a.tidsBelow k
  | .bin _ a b => a.tidsBelow k && b.tidsBelow k
  | .fma a b c => a.tidsBelow k && b.tidsBelow k && c.tidsBelow k
  | .cond _ t e => t.tidsBelow k && e.tidsBelow k

/-- Every condition parameter index is below `k`. -/
def WordExpr.pidsBelow (k : Nat) : WordExpr → Bool
  | .input _ => true
  | .un _ a | .reduce _ a => a.pidsBelow k
  | .bin _ a b => a.pidsBelow k && b.pidsBelow k
  | .fma a b c => a.pidsBelow k && b.pidsBelow k && c.pidsBelow k
  | .cond pid t e => decide (pid < k) && t.pidsBelow k && e.pidsBelow k

/-- Number of `u32` kernel parameters of the compiled kernel. -/
def WordKernelAst.u32Len (w : WordKernelAst) : Nat :=
  (if w.u32Params.isEmpty then ["n"] else w.u32Params).length

/-- Admissible wave counts (power of two, at most 16). -/
def wavesOk (n : Nat) : Bool := n == 1 || n == 2 || n == 4 || n == 8 || n == 16

/-- **Source-level well-formedness** of a word kernel under a compile configuration. -/
def WordKernelAst.WellFormed (w : WordKernelAst) (cfg : CompileConfig) : Prop :=
  w.numInputs ≤ 7 ∧ w.u32Params.length ≤ regMapU32Slots ∧ w.expr.regCount ≤ regMapVecSlots ∧
    w.expr.tidsBelow (w.numInputs + 1) = true ∧ w.expr.pidsBelow w.u32Len = true ∧
    wavesOk cfg.numWaves = true

instance (w : WordKernelAst) (cfg : CompileConfig) : Decidable (w.WellFormed cfg) := by
  unfold WordKernelAst.WellFormed; infer_instance

/-- The allocator uses exactly `regCount e` registers. -/
theorem compileWordExpr_next (ct stg : Nat) :
    ∀ (e : WordExpr) (n : Nat), (compileWordExpr ct stg n e).next = n + e.regCount
  | .input _, n => rfl
  | .un _ a, n => by
      simp only [compileWordExpr, WordExpr.regCount, compileWordExpr_next ct stg a n]; omega
  | .bin _ a b, n => by
      simp only [compileWordExpr, WordExpr.regCount, compileWordExpr_next ct stg b,
        compileWordExpr_next ct stg a n]; omega
  | .fma a b c, n => by
      simp only [compileWordExpr, WordExpr.regCount, compileWordExpr_next ct stg c,
        compileWordExpr_next ct stg b, compileWordExpr_next ct stg a n]; omega
  | .reduce _ a, n => by
      simp only [compileWordExpr, WordExpr.regCount, compileWordExpr_next ct stg a n]; omega
  | .cond _ t e, n => by
      simp only [compileWordExpr, WordExpr.regCount, compileWordExpr_next ct stg t n,
        compileWordExpr_next ct stg e n]; omega

/-- The destination register is the last allocated one. -/
theorem compileWordExpr_dst (ct stg : Nat) :
    ∀ (e : WordExpr) (n : Nat), (compileWordExpr ct stg n e).dst + 1 = n + e.regCount
  | .input _, n => rfl
  | .un _ a, n => by
      simp only [compileWordExpr, WordExpr.regCount, compileWordExpr_next ct stg a n]; omega
  | .bin _ a b, n => by
      simp only [compileWordExpr, WordExpr.regCount, compileWordExpr_next ct stg b,
        compileWordExpr_next ct stg a n]; omega
  | .fma a b c, n => by
      simp only [compileWordExpr, WordExpr.regCount, compileWordExpr_next ct stg c,
        compileWordExpr_next ct stg b, compileWordExpr_next ct stg a n]; omega
  | .reduce _ a, n => by
      simp only [compileWordExpr, WordExpr.regCount, compileWordExpr_next ct stg a n]; omega
  | .cond _ t e, n => by
      simp only [compileWordExpr, WordExpr.regCount, compileWordExpr_next ct stg t n,
        compileWordExpr_next ct stg e n]; omega

theorem WordExpr.regCount_pos : ∀ e : WordExpr, 1 ≤ e.regCount
  | .input _ => le_rfl
  | .un _ _ | .bin _ _ _ | .fma _ _ _ | .reduce _ _ | .cond _ _ _ => by
      simp only [WordExpr.regCount]; omega

/-- The compiled statement of a word expression passes `HStmt.wfRef` whenever its registers fit
below `40`, its input indices are tensor indices and its condition indices are parameters. -/
theorem compileWordExpr_wfRef (ct stg P U : Nat) (hstg : 1 ≤ stg) :
    ∀ (e : WordExpr) (n : Nat), n + e.regCount ≤ 40 → e.tidsBelow P = true →
      e.pidsBelow U = true → (compileWordExpr ct stg n e).stmt.wfRef stg P U = true
  | .input tid, n, hr, ht, _ => by
      simp only [WordExpr.regCount] at hr
      simp only [WordExpr.tidsBelow, decide_eq_true_eq] at ht
      simp [compileWordExpr, HStmt.wfRef, TileReg.vec, ht]; omega
  | .un op a, n, hr, ht, hp => by
      simp only [WordExpr.regCount] at hr
      simp only [WordExpr.tidsBelow] at ht
      simp only [WordExpr.pidsBelow] at hp
      have ha := compileWordExpr_wfRef ct stg P U hstg a n (by omega) ht hp
      have hd := compileWordExpr_dst ct stg a n
      have hn := compileWordExpr_next ct stg a n
      cases op <;>
        simp [compileWordExpr, HStmt.wfRef, TileReg.vec, ha, wordUnOpToHMapOp] <;> omega
  | .bin op a b, n, hr, ht, hp => by
      simp only [WordExpr.regCount] at hr
      simp only [WordExpr.tidsBelow, Bool.and_eq_true] at ht
      simp only [WordExpr.pidsBelow, Bool.and_eq_true] at hp
      have hb1 := WordExpr.regCount_pos b
      have ha := compileWordExpr_wfRef ct stg P U hstg a n (by omega) ht.1 hp.1
      have hda := compileWordExpr_dst ct stg a n
      have hna := compileWordExpr_next ct stg a n
      have hb := compileWordExpr_wfRef ct stg P U hstg b (compileWordExpr ct stg n a).next
        (by omega) ht.2 hp.2
      have hdb := compileWordExpr_dst ct stg b (compileWordExpr ct stg n a).next
      have hnb := compileWordExpr_next ct stg b (compileWordExpr ct stg n a).next
      cases op <;>
        simp [compileWordExpr, HStmt.wfRef, TileReg.vec, ha, hb, wordBinOpToHMapOp] <;> omega
  | .fma a b c, n, hr, ht, hp => by
      simp only [WordExpr.regCount] at hr
      simp only [WordExpr.tidsBelow, Bool.and_eq_true] at ht
      simp only [WordExpr.pidsBelow, Bool.and_eq_true] at hp
      have hb1 := WordExpr.regCount_pos b
      have hc1 := WordExpr.regCount_pos c
      have ha := compileWordExpr_wfRef ct stg P U hstg a n (by omega) ht.1.1 hp.1.1
      have hda := compileWordExpr_dst ct stg a n
      have hna := compileWordExpr_next ct stg a n
      have hb := compileWordExpr_wfRef ct stg P U hstg b (compileWordExpr ct stg n a).next
        (by omega) ht.1.2 hp.1.2
      have hdb := compileWordExpr_dst ct stg b (compileWordExpr ct stg n a).next
      have hnb := compileWordExpr_next ct stg b (compileWordExpr ct stg n a).next
      have hc := compileWordExpr_wfRef ct stg P U hstg c
        (compileWordExpr ct stg (compileWordExpr ct stg n a).next b).next (by omega) ht.2 hp.2
      have hdc := compileWordExpr_dst ct stg c
        (compileWordExpr ct stg (compileWordExpr ct stg n a).next b).next
      have hnc := compileWordExpr_next ct stg c
        (compileWordExpr ct stg (compileWordExpr ct stg n a).next b).next
      simp [compileWordExpr, HStmt.wfRef, TileReg.vec, ha, hb, hc]; omega
  | .reduce op a, n, hr, ht, hp => by
      simp only [WordExpr.regCount] at hr
      simp only [WordExpr.tidsBelow] at ht
      simp only [WordExpr.pidsBelow] at hp
      have ha := compileWordExpr_wfRef ct stg P U hstg a n (by omega) ht hp
      have hd := compileWordExpr_dst ct stg a n
      have hn := compileWordExpr_next ct stg a n
      simp [compileWordExpr, HStmt.wfRef, TileReg.vec, ha]; omega
  | .cond pid t e, n, hr, ht, hp => by
      simp only [WordExpr.regCount] at hr
      simp only [WordExpr.tidsBelow, Bool.and_eq_true] at ht
      simp only [WordExpr.pidsBelow, Bool.and_eq_true, decide_eq_true_eq] at hp
      have htt := compileWordExpr_wfRef ct stg P U hstg t n (by omega) ht.1 hp.1.2
      have hee := compileWordExpr_wfRef ct stg P U hstg e n (by omega) ht.2 hp.2
      have hdt := compileWordExpr_dst ct stg t n
      have hnt := compileWordExpr_next ct stg t n
      have hde := compileWordExpr_dst ct stg e n
      have hne := compileWordExpr_next ct stg e n
      simp [compileWordExpr, HStmt.wfRef, TileReg.vec, htt, hee, hp.1.1]; omega

/-- A compiled word expression contains no pipelined loop: its loop-init prologue is empty. -/
theorem compileWordExpr_collectInit (ps : List String) (ct stg : Nat) :
    ∀ (e : WordExpr) (n : Nat),
      collectPipelinedLoopInit ps (compileWordExpr ct stg n e).stmt = .skip
  | .input _, _ => rfl
  | .un _ a, n => by
      simp [compileWordExpr, collectPipelinedLoopInit, compileWordExpr_collectInit ps ct stg a n,
        seqSkip]
  | .bin _ a b, n => by
      simp [compileWordExpr, collectPipelinedLoopInit, compileWordExpr_collectInit ps ct stg a n,
        compileWordExpr_collectInit ps ct stg b, seqSkip]
  | .fma a b c, n => by
      simp [compileWordExpr, collectPipelinedLoopInit, compileWordExpr_collectInit ps ct stg a n,
        compileWordExpr_collectInit ps ct stg b, compileWordExpr_collectInit ps ct stg c, seqSkip]
  | .reduce _ a, n => by
      simp [compileWordExpr, collectPipelinedLoopInit, compileWordExpr_collectInit ps ct stg a n,
        seqSkip]
  | .cond _ t e, n => by
      simp [compileWordExpr, collectPipelinedLoopInit, compileWordExpr_collectInit ps ct stg t n,
        compileWordExpr_collectInit ps ct stg e n, seqSkip]

private theorem foldl_seq_checkAll (P : Cdna3Instr → Bool) (Pit : Nat → Bool) :
    ∀ (l : List GStmt) (acc : GStmt), acc.checkAll P Pit = true →
      (∀ x ∈ l, x.checkAll P Pit = true) → (l.foldl .seq acc).checkAll P Pit = true
  | [], acc, h, _ => h
  | x :: xs, acc, h, hx => by
      simp only [List.foldl_cons]
      apply foldl_seq_checkAll P Pit xs
      · simp only [GStmt.checkAll_seq, h, hx x (by simp), Bool.and_self]
      · intro y hy; exact hx y (by simp [hy])

private theorem foldl_seq_hasBarrier :
    ∀ (l : List GStmt) (acc : GStmt), acc.hasBarrier = false →
      (∀ x ∈ l, x.hasBarrier = false) → (l.foldl .seq acc).hasBarrier = false
  | [], acc, h, _ => h
  | x :: xs, acc, h, hx => by
      simp only [List.foldl_cons]
      apply foldl_seq_hasBarrier xs
      · simp only [GStmt.hasBarrier, h, hx x (by simp), Bool.or_self]
      · intro y hy; exact hx y (by simp [hy])

/-- The ABI prologue of a compiled word kernel only issues `s_load`s: it touches no vector/LDS
memory and has no barrier. -/
theorem compileWordAst_prologue (w : WordKernelAst) (cfg : CompileConfig) (suffix : String) :
    (emitAbiLoadPrologue (compileWordAst w cfg suffix)).checkAll
        (fun i => !instrTouchesMem i) (fun _ => true) = true ∧
      (emitAbiLoadPrologue (compileWordAst w cfg suffix)).hasBarrier = false := by
  have hpp : collectPipelinedLoopInit (compileWordAst w cfg suffix).u32Params
      (compileWordAst w cfg suffix).body = .skip := by
    simp [compileWordAst, collectPipelinedLoopInit, compileWordExpr_collectInit, seqSkip]
  have hl : ∀ x ∈ (List.map (fun x : TensorLayout × Nat => GStmt.sLoad (physPtrSaddr x.2) 2 0 (8 * x.2))
        (compileWordAst w cfg suffix).tensors.zipIdx ++
      List.map (fun x : String × Nat =>
        GStmt.sLoad (20 + x.2 % 16) 1 0 (8 * (compileWordAst w cfg suffix).tensors.length + 4 * x.2))
        (compileWordAst w cfg suffix).u32Params.zipIdx),
      x.checkAll (fun i => !instrTouchesMem i) (fun _ => true) = true ∧ x.hasBarrier = false := by
    intro x hx
    simp only [List.mem_append, List.mem_map] at hx
    rcases hx with ⟨y, _, rfl⟩ | ⟨y, _, rfl⟩ <;>
      exact ⟨by simp [GStmt.checkAll, compileAtomicInstr?, instrTouchesMem],
        by simp [GStmt.hasBarrier]⟩
  unfold emitAbiLoadPrologue
  simp only [hpp]
  constructor
  · simp only [GStmt.checkAll_seq, Bool.and_eq_true]
    refine ⟨foldl_seq_checkAll _ _ _ _ rfl (fun x hx => (hl x hx).1), ?_⟩
    simp [compileWordAst]
  · simp only [GStmt.hasBarrier, Bool.or_eq_false_iff]
    refine ⟨foldl_seq_hasBarrier _ _ rfl (fun x hx => (hl x hx).2), ?_⟩
    simp [compileWordAst, GStmt.hasBarrier]

theorem wavesOk_cases {n : Nat} (h : wavesOk n = true) :
    n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 8 ∨ n = 16 := by
  simp only [wavesOk, Bool.or_eq_true, beq_iff_eq] at h
  omega

/-- **Universal `laneAsyncCheck` theorem**: every well-formed word kernel passes the
`laneAsyncCheck` gate (no per-kernel `decide`). -/
theorem laneAsyncCheck_of_wellFormed (w : WordKernelAst) (cfg : CompileConfig) (suffix : String)
    (hw : w.WellFormed cfg) :
    (compileWordAst w cfg suffix).laneAsyncCheck cfg.numWaves = true := by
  obtain ⟨hIn, hU, hR, hT, hP, hW⟩ := hw
  obtain ⟨hpro, hbar⟩ := compileWordAst_prologue w cfg suffix
  have hlog : ∃ stg, Nat.log2 (32 * cfg.numWaves) = stg ∧ 1 ≤ stg ∧ stg < 15 ∧
      cfg.numWaves * 32 = 2 ^ stg ∧ isPow2Bool (cfg.numWaves * 32) = true := by
    rcases wavesOk_cases hW with h | h | h | h | h <;> rw [h] <;> exact ⟨_, rfl, by decide⟩
  obtain ⟨stg, hstg, hstg1, hstg15, hpow, hpow2⟩ := hlog
  have hstg' : Nat.log2 (cfg.numWaves * 32) = stg := by rw [Nat.mul_comm]; exact hstg
  have hpos : 0 < cfg.numWaves := by rcases wavesOk_cases hW with h | h | h | h | h <;> omega
  have hU' : (if w.u32Params.isEmpty then ["n"] else w.u32Params).length ≤ 16 := by
    split <;> simp_all
  have hbody := compileWordExpr_wfRef (32 * cfg.numWaves) stg (w.numInputs + 1) w.u32Len hstg1
    w.expr 0 (by omega) hT hP
  have hdst := compileWordExpr_dst (32 * cfg.numWaves) stg w.expr 0
  unfold HKernel.laneAsyncCheck
  rw [hpro, hbar]
  simp only [HKernel.wfForRefinement, compileWordAst, hstg, hstg', mkWordTensors, HKernel.ctaThreads,
    Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.length_append, List.length_map,
    List.length_range, List.length_singleton, List.all_append, List.all_map, List.all_cons,
    List.all_nil, Bool.not_false, Bool.and_true, Option.isNone_none, List.isEmpty_nil]
  and_intros <;> first
    | exact hpos | exact hU' | exact hpow2 | exact hpow | exact hstg15 | decide | omega | skip
  · simp [List.all_eq_true]
  · simp only [HStmt.wfRef, Bool.and_eq_true]
    refine ⟨by simpa [WordKernelAst.u32Len] using hbody, ?_⟩
    simp only [TileReg.vec]; simp only [Bool.not_false, true_and, beq_self_eq_true, and_true]
    have h40 : (compileWordExpr (32 * cfg.numWaves) stg 0 w.expr).dst < 40 := by omega
    exact ⟨decide_eq_true h40, decide_eq_true (Nat.lt_succ_self _)⟩

/-- The launch conjunct of `GKernel.inflightCheck` holds for every compiled word kernel. -/
theorem launchOk_of_wellFormed (w : WordKernelAst) (cfg : CompileConfig) (suffix : String) :
    (lowerHKernel (compileWordAst w cfg suffix)).launchOk cfg.numWaves 32 = true := by
  simp [GKernel.launchOk, lowerHKernel, compileWordAst, buildAbiConfig, Nat.mul_comm]

/-- **Residual of the `inflightCheck` gate.** For a well-formed word kernel, `GKernel.inflightCheck`
reduces exactly to the analyses of the compiled CFG program (the wave-count and launch conjuncts
are discharged universally). -/
theorem inflightCheck_iff_of_wellFormed (w : WordKernelAst) (cfg : CompileConfig) (suffix : String)
    (hw : w.WellFormed cfg) :
    (lowerHKernel (compileWordAst w cfg suffix)).inflightCheck cfg.numWaves 32 = true ↔
      ((compileKernel (lowerHKernel (compileWordAst w cfg suffix))).ctrlPure = true ∧
        (lowerHKernel (compileWordAst w cfg suffix)).body.checkAll instrCtrlPure (fun _ => true) = true ∧
        progInflightWf (compileKernel (lowerHKernel (compileWordAst w cfg suffix))) = true ∧
        (cfg.numWaves = 1 ∨
          (wgpOk (compileKernel (lowerHKernel (compileWordAst w cfg suffix))) = true ∧
           crossOk (compileKernel (lowerHKernel (compileWordAst w cfg suffix))) = true))) := by
  have hpos : 0 < cfg.numWaves := by
    rcases wavesOk_cases hw.2.2.2.2.2 with h | h | h | h | h <;> omega
  have hL := launchOk_of_wellFormed w cfg suffix
  unfold GKernel.inflightCheck
  rw [hL]
  simp only [Bool.and_true, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, hpos, true_and]
  constructor
  · rintro ⟨⟨⟨a, b⟩, c⟩, d⟩; exact ⟨a, b, c, d⟩
  · rintro ⟨a, b, c, d⟩; exact ⟨⟨⟨a, b⟩, c⟩, d⟩

/-- The power-of-two side condition of `compileWordAst_emitted_inflight_anyLaunch_sound`. -/
theorem wellFormed_pow (w : WordKernelAst) (cfg : CompileConfig) (hw : w.WellFormed cfg) :
    2 ^ (max 1 (Nat.log2 (32 * cfg.numWaves))) = cfg.numWaves * 32 := by
  rcases wavesOk_cases hw.2.2.2.2.2 with h | h | h | h | h <;> rw [h] <;> decide

section Sound

set_option linter.concreteInstances false

variable [OpLean.Lang.HwFp]

/-- **End-to-end soundness from source well-formedness** (gates that are not yet proved
universally — the compiled-program analyses `inflightCheck` and `defUseOk` — remain hypotheses;
`laneAsyncCheck` and the power-of-two condition are discharged by `WellFormed`). -/
theorem compileWordAst_sound_of_wellFormed
    (w : WordKernelAst) (cfg : CompileConfig) (suffix : String) (hw : w.WellFormed cfg)
    (vk : VerifiedKernel) (noteBytes : ByteArray)
    (hVk : vk.kernel = lowerHKernel (compileWordAst w cfg suffix))
    (hI : vk.kernel.inflightCheck cfg.numWaves 32 = true)
    (hDU : vk.defUseOk = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches (compileWordAst w cfg suffix) ptrs u32s kernarg)
    (hbmInit : BitVec 64 → BitVec 32) (wgX wgY wgZ : Nat)
    (hBound : 4 * (wgX * (cfg.numWaves * 32) + cfg.numWaves * 32) < 2 ^ 32)
    (hSep : LaneWindowsSeparated (compileWordAst w cfg suffix) cfg.numWaves ptrs wgX)
    (stLaunch : BvWorkgroupState cfg.numWaves 32)
    (hLaunch : AbiLaunchAgree vk.emitted.userSgprPad vk.compiled.abi hbmInit kernarg
      (BitVec.ofNat 32 wgX) (BitVec.ofNat 32 wgY) (BitVec.ofNat 32 wgZ) stLaunch) :
    let stages := Nat.log2 (32 * cfg.numWaves)
    let inputs : Nat → Nat → BitVec 32 := fun tid j =>
      hbmInit (hElemAddr64 (ptrs tid) wgX (cfg.numWaves * 32) 0 j)
    (∀ stF : BvWorkgroupState cfg.numWaves 32,
      InflightFtRun vk.emitted stLaunch stF →
      (∀ (wave : Fin cfg.numWaves) (l : Fin 32),
        stF.hbm (hElemAddr64 (ptrs w.numInputs) wgX (cfg.numWaves * 32) 0 (wave.val * 32 + l.val)) =
          w.expr.eval stages inputs u32s (wave.val * 32 + l.val)) ∧
      (∀ a : BitVec 64,
        (∀ (wave : Fin cfg.numWaves) (l : Fin 32),
          a ≠ hElemAddr64 (ptrs w.numInputs) wgX (cfg.numWaves * 32) 0 (wave.val * 32 + l.val)) →
        stF.hbm a = hbmInit a)) ∧
    (∃ stF : BvWorkgroupState cfg.numWaves 32, InflightFtRun vk.emitted stLaunch stF) ∧
    (∀ s : InflightState cfg.numWaves 32,
      (∃ wave : Fin cfg.numWaves, s.pos wave ≠ none ∨ s.pend wave ≠ []) →
      ∃ s', InflightFtStep vk.emitted s s') ∧
    Nonempty (VerticalElfCoCertEmitted vk noteBytes) :=
  compileWordAst_emitted_inflight_anyLaunch_sound w cfg suffix vk noteBytes rfl
    (wellFormed_pow w cfg hw) hVk hI (laneAsyncCheck_of_wellFormed w cfg suffix hw) hDU
    ptrs u32s kernarg hka hbmInit wgX wgY wgZ hBound hSep stLaunch hLaunch

end Sound

end OpLean.Language
