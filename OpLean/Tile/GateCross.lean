/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.High.AutoSyncCross
public import OpLean.Tile.ElabCorrect

/-!
# The cross-barrier gate of elaborated tile programs is a theorem (`OpLean.Tile.GateCross`)

Every kernel produced by the tile elaborator `Prog.elab` passes the structured cross-barrier check
`xStructOk` (**`xStructOk_of_elab`**), hence (`OpLean.High.CrossStruct`) every lock-step walk of
its compiled CFG satisfies `crossBarrierOk`: no memory operation is in flight at any `s_barrier`.
This replaces the per-program `crossOk` gate (`crossCheck`: a fixpoint over the compiled CFG; for
the GEMM a chunked certificate of about 15 minutes).

The argument (no typing hypothesis is needed):

* the elaborator emits only the statement shapes `EShape` (`elabS_shape`): `skip`, barriers,
  sequences, serial loops, accumulator zeroing / element maps, LDS fragment loads, WMMA,
  matrix stores, and cooperative HBM loads **always immediately staged to LDS**
  (`loadMatrixTile gReg …; stageToSmem … gReg …`);
* their lowerings issue no `vm` load except the HBM load of such a pair (`noVm`), and the LDS write
  of the pair reads the loaded register, so the wait `insertAutoSync` inserts before it retires the
  load: the abstract `vm` queue is empty again after the pair (`loadStage_sim`), at every barrier,
  and around every loop (`eshape_lower`);
* `barClean` follows (`barClean_of_elab`), and `lowerHKernel_xStructOk`
  (`OpLean.High.AutoSyncCross`) concludes.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Lang OpLean.AMDGPU OpLean.High OpLean.Language OpLean.Compiler.IR

/-! ## 1. The shapes emitted by the elaborator -/

/-- Statement shapes produced by `ECtx.elabS`. -/
inductive EShape : HStmt → Prop
  | skip : EShape .skip
  | sync : EShape .syncThreads
  | seq {a b : HStmt} : EShape a → EShape b → EShape (.seq a b)
  | forLoop {tag : String} {it : Nat} {trips : GDimExpr} {b : HStmt} :
      EShape b → EShape (.forLoop tag it trips b)
  | tileZero (r : TileReg) : EShape (.tileZero r)
  | tileMapElem (r : TileReg) (op : HMapOp) (s0 s1 : HTileSrc) (f : Nat) :
      EShape (.tileMapElem r op s0 s1 f)
  | loadFromSmem (r : TileReg) (sm st : Nat) (w : GWidth) (ws : SmemWaveSel) :
      EShape (.loadFromSmem r sm st w ws)
  | tileContract (a b c d : TileReg) (k : HContractKind) : EShape (.tileContract a b c d k)
  | storeMatrixTile (r : TileReg) (tid ld e tx : Nat) (w : GWidth) (lay : MatrixTileSpec) :
      EShape (.storeMatrixTile r tid ld e tx w lay)
  | pair (dst : TileReg) (tid ld it sc bias : Nat) (byY : Bool) (elems tx : Nat)
      (lay : MatrixTileSpec) (sm st : Nat) :
      EShape (.seq (.loadMatrixTile dst tid ld it sc bias byY elems tx .b128 lay)
        (.stageToSmem sm dst st .b128))

theorem eshape_seqN (f : Nat → HStmt) : ∀ n, (∀ k, k < n → EShape (f k)) → EShape (seqN f n)
  | 0, _ => .skip
  | n + 1, h => .seq (eshape_seqN f n fun k hk => h k (by omega)) (h n (by omega))

theorem eshape_epiStmt (r : TileReg) (nL : Nat) : ∀ e : EpilogueAst, EShape (epiStmt r nL e)
  | .id => .skip
  | .relu => .seq (.tileZero _) (.tileMapElem _ _ _ _ _)
  | .exp2 => .tileMapElem _ _ _ _ _
  | .square => .tileMapElem _ _ _ _ _
  | .scale _ => .seq (.tileMapElem _ _ _ _ _) (.tileMapElem _ _ _ _ _)
  | .bias _ => .seq (.tileMapElem _ _ _ _ _) (.tileMapElem _ _ _ _ _)
  | .clampLo _ => .seq (.tileMapElem _ _ _ _ _) (.tileMapElem _ _ _ _ _)
  | .seq a b => .seq (eshape_epiStmt r nL a) (eshape_epiStmt r nL b)

section Elab

variable {c : ECtx} {p : Prog}

theorem elabLoad_shape {sc : List Nat} {v : Nat} {r col : AExpr} {s : Nat} {h : HStmt}
    (e : c.elabLoad p sc v r col s = some h) : EShape h := by
  unfold ECtx.elabLoad at e
  split at e
  · split at e
    · cases e
      exact eshape_seqN _ _ fun t _ => EShape.pair _ _ _ _ _ _ _ _ _ _ _ _
    · cases e
  · cases e

theorem elabStore_shape {f v : Nat} {r col : AExpr} {h : HStmt}
    (e : c.elabStore p f v r col = some h) : EShape h := by
  unfold ECtx.elabStore at e
  split at e
  · split at e
    · cases e
      exact eshape_seqN _ _ fun k _ => EShape.storeMatrixTile _ _ _ _ _ _ _
    · cases e
  · cases e

theorem elabGemm_shape {a b cc : Nat} {h : HStmt} (e : c.elabGemm a b cc = some h) : EShape h := by
  unfold ECtx.elabGemm at e
  split at e
  · split at e
    · cases e
      refine eshape_seqN _ _ fun t _ => ?_
      exact .seq (eshape_seqN _ _ fun _ _ => .loadFromSmem _ _ _ _ _)
        (.seq (eshape_seqN _ _ fun _ _ => .loadFromSmem _ _ _ _ _)
          (eshape_seqN _ _ fun _ _ => .tileContract _ _ _ _ _))
    · cases e
  · cases e

/-- **The elaborator emits only `EShape` statements.** -/
theorem elabS_shape {nS : Nat} : ∀ (s : Stmt) (sc : List Nat) (h : HStmt),
    c.elabS p nS sc s = some h → EShape h := by
  intro s
  induction s with
  | skip => intro sc h e; simp only [ECtx.elabS, Option.some.injEq] at e; subst e; exact .skip
  | barrier => intro sc h e; simp only [ECtx.elabS, Option.some.injEq] at e; subst e; exact .sync
  | seq a b iha ihb =>
      intro sc h e
      simp only [ECtx.elabS, Option.bind_eq_some_iff, Option.map_eq_some_iff] at e
      obtain ⟨x, hx, y, hy, rfl⟩ := e
      exact .seq (iha _ _ hx) (ihb _ _ hy)
  | loop it trips st body ih =>
      intro sc h e
      simp only [ECtx.elabS] at e
      split at e
      · cases e
      · split at e
        · cases e
        · simp only [Option.bind_eq_some_iff] at e
          obtain ⟨hb, hhb, e⟩ := e
          split at e
          · cases e; exact .forLoop (.seq (ih _ _ hhb) .sync)
          · cases e
  | ite => intro sc h e; simp [ECtx.elabS] at e
  | copy src dst m =>
      intro sc h e
      cases src with
      | view v r col =>
          cases dst with
          | sh s =>
              cases m with
              | false => exact elabLoad_shape (by simpa only [ECtx.elabS] using e)
              | true => simp [ECtx.elabS] at e
          | _ => simp [ECtx.elabS] at e
      | fr f =>
          cases dst with
          | view v r col =>
              cases m with
              | false => exact elabStore_shape (by simpa only [ECtx.elabS] using e)
              | true => simp [ECtx.elabS] at e
          | _ => simp [ECtx.elabS] at e
      | _ => simp [ECtx.elabS] at e
  | fill dst w =>
      intro sc h e
      cases dst with
      | fr f =>
          simp only [ECtx.elabS, Option.bind_eq_some_iff] at e
          obtain ⟨g, -, e⟩ := e
          split at e
          · cases e; exact eshape_seqN _ _ fun _ _ => .tileZero _
          · cases e
      | _ => simp [ECtx.elabS] at e
  | gemm a b cc =>
      intro sc h e
      cases a with
      | sh a =>
          cases b with
          | sh b => exact elabGemm_shape (by simpa only [ECtx.elabS] using e)
          | _ => simp [ECtx.elabS] at e
      | _ => simp [ECtx.elabS] at e
  | map => intro sc h e; simp [ECtx.elabS] at e
  | epi f ep =>
      intro sc h e
      simp only [ECtx.elabS, Option.map_eq_some_iff] at e
      obtain ⟨g, -, rfl⟩ := e
      exact eshape_seqN _ _ fun _ _ => eshape_epiStmt _ _ _
  | reduce => intro sc h e; simp [ECtx.elabS] at e

end Elab

/-! ## 2. Lowerings without `vm` loads -/

theorem noVm_emitZeroVgprSpan : ∀ (n base : Nat), noVm (emitZeroVgprSpan base n) = true
  | 0, _ => rfl
  | 1, _ => rfl
  | n + 2, base => by
      simp only [emitZeroVgprSpan, noVm, Bool.true_and]
      exact noVm_emitZeroVgprSpan (n + 1) (base + 1)

theorem noVm_emitTileMapElemAux (arch : String) (dstBase : Nat) (op : HMapOp) (s0 s1 : HTileSrc)
    (f : Nat) : ∀ (n ele : Nat), noVm (emitTileMapElemAux arch dstBase op s0 s1 f ele n) = true
  | 0, _ => rfl
  | n + 1, ele => by
      simp only [emitTileMapElemAux, noVm, Bool.true_and]
      exact noVm_emitTileMapElemAux arch dstBase op s0 s1 f n (ele + 1)

theorem noVm_emitTileMapElem (arch : String) (r : TileReg) (op : HMapOp) (s0 s1 : HTileSrc)
    (f : Nat) : noVm (emitTileMapElem arch r op s0 s1 f) = true := by
  unfold emitTileMapElem
  dsimp only
  simp only [noVm, noVm_emitTileMapElemAux, Bool.and_true]
  split <;> rfl

theorem noVm_emitMatrixSmemFragAddrSpec (spec : SmemTileSpec) (w : GWidth) (i : Nat)
    (ws : SmemWaveSel) : noVm (emitMatrixSmemFragAddrSpec spec w i ws) = true := by
  unfold emitMatrixSmemFragAddrSpec
  dsimp only
  repeat' split
  all_goals simp [noVm]

theorem noVm_emitLoadFromSmemFrags (dstBase off : Nat) (w : GWidth) (spec : SmemTileSpec)
    (ws : SmemWaveSel) : ∀ (n i : Nat), noVm (emitLoadFromSmemFrags dstBase off w spec ws i n) = true
  | 0, _ => rfl
  | 1, i => by
      simp only [emitLoadFromSmemFrags, noVm, noVm_emitMatrixSmemFragAddrSpec, Bool.and_true]
  | n + 2, i => by
      simp only [emitLoadFromSmemFrags, noVm, noVm_emitMatrixSmemFragAddrSpec, Bool.true_and]
      exact noVm_emitLoadFromSmemFrags dstBase off w spec ws (n + 1) (i + 1)

theorem noVm_emitStoreMatrixElemsAux (accBase sAddr sStride elems tx : Nat) :
    ∀ (n i : Nat), noVm (emitStoreMatrixElemsAux accBase sAddr sStride elems tx i n) = true
  | 0, _ => rfl
  | 1, _ => rfl
  | n + 2, i => by
      simp only [emitStoreMatrixElemsAux, noVm, Bool.true_and]
      exact noVm_emitStoreMatrixElemsAux accBase sAddr sStride elems tx (n + 1) (i + 1)

theorem noVm_emitMatrixStoreAddrSpec (lay : MatrixTileSpec) (ld : Nat) :
    noVm (emitMatrixStoreAddrSpec lay ld) = true := by
  unfold emitMatrixStoreAddrSpec
  dsimp only
  repeat' split
  all_goals simp [noVm]

theorem noVm_emitConst32 (d t c : Nat) : noVm (emitConst32 d t c) = true := by
  unfold emitConst32
  split <;> simp [noVm]

theorem noVm_emitMatrixTileAddrSpec (lay : MatrixTileSpec) (ld it sc bias : Nat) (byY : Bool) :
    noVm (emitMatrixTileAddrSpec lay ld it sc bias byY) = true := by
  unfold emitMatrixTileAddrSpec emitScalarMulConst
  dsimp only
  repeat' split
  all_goals simp [noVm, noVm_emitConst32]

theorem noVm_emitMatrixSmemWriteAddrSpec (spec : SmemTileSpec) (w : GWidth) :
    noVm (emitMatrixSmemWriteAddrSpec spec w) = true ∧
      (emitMatrixSmemWriteAddrSpec spec w).hasBarrier = false := by
  unfold emitMatrixSmemWriteAddrSpec
  dsimp only
  split <;> simp [noVm, GStmt.hasBarrier]

theorem noVm_emitLoopInit (i l : Nat) (trips : GDimExpr) (u32 : List String) :
    noVm (emitLoopInit i l trips u32) = true := by
  unfold emitLoopInit
  dsimp only
  repeat' split
  all_goals simp [noVm]

/-! ## 3. The lowered shapes keep the abstract `vm` queue empty -/

/-- What `insertAutoSyncAux` does on a lowered shape: clean barriers, empty abstract `vm` queue
after it, blank overflow slots. -/
def VmGood (g : GStmt) : Prop :=
  ∀ sb : AbsScoreboard, NoOvf sb → sb.vm.front = [] →
    barClean "gfx1100" sb g = true ∧ (insertAutoSyncAux "gfx1100" sb g).2.vm.front = [] ∧
      NoOvf (insertAutoSyncAux "gfx1100" sb g).2

theorem vmGood_of_noVm {g : GStmt} (hn : noVm g = true) : VmGood g := by
  intro sb hO h0
  obtain ⟨c, p, o⟩ := noVm_sim g sb hn hO (Or.inl h0)
  rw [h0, List.prefix_nil] at p
  exact ⟨c, p, o⟩

theorem vmGood_seq {a b : GStmt} (ha : VmGood a) (hb : VmGood b) : VmGood (.seq a b) := by
  intro sb hO h0
  obtain ⟨c1, p1, o1⟩ := ha sb hO h0
  obtain ⟨c2, p2, o2⟩ := hb _ o1 p1
  refine ⟨by simp [barClean, c1, c2], ?_, ?_⟩
  · simp only [insertAutoSyncAux]; exact p2
  · simp only [insertAutoSyncAux]; exact o2

theorem vmGood_forRange {tag : String} {i l : Nat} {trips : GDimExpr} {b : GStmt} (hb : VmGood b) :
    VmGood (.forRange tag i l trips b) := by
  intro sb hO h0
  have hD : (drainAllWait sb).2 = emptyAbs := rfl
  obtain ⟨c, -, -⟩ := hb emptyAbs noOvf_emptyAbs rfl
  refine ⟨by simp only [barClean]; rw [hD]; exact c, ?_, ?_⟩
  · simp only [insertAutoSyncAux]; rw [hD]; rfl
  · simp only [insertAutoSyncAux]; rw [hD]; exact noOvf_emptyAbs

theorem vmGood_ctaGrid {tag : String} {n : GDimExpr} {w : Nat} {b : GStmt} (hb : VmGood b) :
    VmGood (.ctaGrid tag n w b) := by
  intro sb hO h0
  obtain ⟨c, p, o⟩ := hb sb hO h0
  exact ⟨by simpa [barClean] using c, by simpa [insertAutoSyncAux] using p,
    by simpa [insertAutoSyncAux] using o⟩

theorem toSbRegs_b128_ne (r : GRegSpan) :
    ({ r with count := GWidth.b128.dwords } : GRegSpan).toSbRegs ≠ [] := by
  simp [GRegSpan.toSbRegs, GWidth.dwords]

/-- **Lowered shapes** (`hoist? = none`, `gfx1100`). -/
theorem eshape_lower {h : HStmt} (hs : EShape h) (ct : Nat) (tens : List TensorLayout)
    (u32 : List String) (smems : List SmemTileSpec) :
    ∀ li : List (Nat × Nat), VmGood (lowerHStmtRawAux "gfx1100" ct tens u32 smems li h none) := by
  induction hs with
  | skip => intro li; exact vmGood_of_noVm rfl
  | sync => intro li; exact vmGood_of_noVm rfl
  | seq _ _ iha ihb => intro li; exact vmGood_seq (iha li) (ihb li)
  | forLoop _ ih =>
      intro li
      simp only [lowerHStmtRawAux]
      exact vmGood_seq (vmGood_of_noVm (noVm_emitLoopInit _ _ _ _)) (vmGood_forRange (ih _))
  | tileZero r =>
      intro li
      simp only [lowerHStmtRawAux]
      exact vmGood_of_noVm (noVm_emitZeroVgprSpan _ _)
  | tileMapElem r op s0 s1 f =>
      intro li
      simp only [lowerHStmtRawAux]
      exact vmGood_of_noVm (noVm_emitTileMapElem _ _ _ _ _ _)
  | loadFromSmem r sm st w ws =>
      intro li
      have key : VmGood (if (lookupSmemTile smems sm).usesMatrixFragLayout w then
          emitLoadFromSmemFrags (physTileReg "gfx1100" r).base ((lookupSmemTile smems sm).stageOffset st)
            w (lookupSmemTile smems sm) ws 0 ((lookupSmemTile smems sm).loadFragCount w)
        else .ldsRead { physTileReg "gfx1100" r with count := w.dwords } 3
          ((lookupSmemTile smems sm).stageOffset st) w (lookupSmemTile smems sm).swizzle
          (lookupSmemTile smems sm).bankReplays) := by
        apply vmGood_of_noVm
        split
        · exact noVm_emitLoadFromSmemFrags _ _ _ _ _ _ _
        · rfl
      exact key
  | tileContract a b c d k =>
      intro li
      simp only [lowerHStmtRawAux]
      apply vmGood_of_noVm
      cases k <;> rfl
  | storeMatrixTile r tid ld e tx w lay =>
      intro li
      simp only [lowerHStmtRawAux]
      apply vmGood_of_noVm
      simp only [noVm, noVm_emitMatrixStoreAddrSpec, noVm_emitStoreMatrixElemsAux, Bool.and_self]
  | pair dst tid ld it sc bias byY elems tx lay sm st =>
      intro li
      have key : VmGood (.seq (.seq (emitMatrixTileAddrSpec lay ld it sc bias byY)
          (.globalLoad { physTileReg "gfx1100" dst with count := GWidth.b128.dwords } 4
            (physPtrSaddr tid) 0 .b128 tx elems))
          (if (lookupSmemTile smems sm).usesMatrixFragLayout .b128 then
            .seq (emitMatrixSmemWriteAddrSpec (lookupSmemTile smems sm) .b128)
              (.ldsWrite 4 { physTileReg "gfx1100" dst with count := GWidth.b128.dwords }
                ((lookupSmemTile smems sm).stageOffset st) .b128 (lookupSmemTile smems sm).swizzle
                (lookupSmemTile smems sm).bankReplays)
          else .ldsWrite 3 { physTileReg "gfx1100" dst with count := GWidth.b128.dwords }
            ((lookupSmemTile smems sm).stageOffset st) .b128 (lookupSmemTile smems sm).swizzle
            (lookupSmemTile smems sm).bankReplays)) := by
        intro sb hO h0
        refine loadStage_sim (noVm_emitMatrixTileAddrSpec _ _ _ _ _ _) _ _ _ _ _ _ ?_ hO h0
        intro sb' hO' hp
        split
        · obtain ⟨hn, hb⟩ := noVm_emitMatrixSmemWriteAddrSpec (lookupSmemTile smems sm) .b128
          exact addrLdsWrite_sim (toSbRegs_b128_ne _) hn hb _ _ _ _ _ sb' hO' hp
        · exact ldsWrite_after_load_sim (toSbRegs_b128_ne _) _ _ _ _ _ hO' hp
      exact key

/-! ## 4. The elaborated kernels -/

theorem noVm_foldl_seq : ∀ (l : List GStmt) (acc : GStmt), noVm acc = true →
    (∀ s ∈ l, noVm s = true) → noVm (l.foldl .seq acc) = true
  | [], _, h, _ => h
  | s :: l, acc, h, hl => by
      simp only [List.foldl_cons]
      exact noVm_foldl_seq l _ (by simp [noVm, h, hl s List.mem_cons_self])
        (fun t ht => hl t (List.mem_cons_of_mem _ ht))

theorem noVm_seqSkip {a b : GStmt} (ha : noVm a = true) (hb : noVm b = true) :
    noVm (seqSkip a b) = true := by
  unfold seqSkip
  split
  · exact hb
  · exact ha
  · simp [noVm, ha, hb]

theorem noVm_collectPipelinedLoopInit (u32 : List String) :
    ∀ h : HStmt, noVm (collectPipelinedLoopInit u32 h) = true := by
  intro h
  induction h with
  | seq a b iha ihb => exact noVm_seqSkip iha ihb
  | condBranch _ _ a b iha ihb => exact noVm_seqSkip iha ihb
  | parGrid _ _ _ b ih => exact ih
  | forLoop _ _ _ b ih => exact ih
  | pipelinedLoop => exact noVm_emitLoopInit _ _ _ _
  | _ => rfl

theorem noVm_prologue {hk : HKernel} (hh : hk.hoistMatrixAddrs = none) :
    noVm (emitAbiLoadPrologue hk) = true := by
  have hF : ∀ l : List GStmt, (∀ s ∈ l, noVm s = true) → noVm (l.foldl .seq .skip) = true :=
    fun l hl => noVm_foldl_seq l _ rfl hl
  unfold emitAbiLoadPrologue
  simp only [hh, noVm, Bool.and_eq_true]
  and_intros
  all_goals first
    | exact noVm_collectPipelinedLoopInit _ _
    | (apply hF
       intro s hs
       simp only [List.mem_append, List.mem_map] at hs
       rcases hs with ⟨x, _, rfl⟩ | ⟨x, _, rfl⟩ <;> rfl)
    | (split <;> rfl)
    | rfl
    | trivial

/-- **`barClean` for every elaborated kernel.** -/
theorem barClean_of_elab {p : Prog} {hk : HKernel} (he : p.elab = some hk) :
    barClean hk.arch emptyAbs (lowerHKernelRaw hk) = true := by
  obtain ⟨c, bd, -, hb, hkeq⟩ := elab_inv he
  have hS := elabS_shape p.body [] bd hb
  have ha : hk.arch = "gfx1100" := by subst hkeq; rfl
  have hh : hk.hoistMatrixAddrs = none := by subst hkeq; rfl
  have hbody : hk.body = .parGrid p.name [.param "GX", .param "GY"] p.waves bd := by subst hkeq; rfl
  have hG : VmGood (lowerHKernelRaw hk) := by
    simp only [lowerHKernelRaw]
    rw [ha, hh, hbody]
    exact vmGood_seq (vmGood_of_noVm (noVm_prologue hh)) (vmGood_ctaGrid (eshape_lower hS _ _ _ _ []))
  rw [ha]
  exact (hG emptyAbs noOvf_emptyAbs rfl).1

/-- **The structured cross-barrier check holds for every elaborated kernel** (no per-program
evaluation). -/
theorem xStructOk_of_elab {p : Prog} {hk : HKernel} (he : p.elab = some hk) :
    (lowerHKernel hk).xStructOk = true :=
  lowerHKernel_xStructOk (barClean_of_elab he)

end OpLean.TileLang
