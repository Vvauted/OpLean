/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Lang.InflightWave
public import OpLean.Lang.InflightCross
public import OpLean.Lang.AsyncReduction

/-!
# The Workgroup Link for In-Flight Memory Operations (`OpLean.Lang.InflightGroup`)

Proves the workgroup link `inflightWorkgroupLink : InflightWorkgroupLink NW W prog` of
`InflightDefs` (no hypothesis beyond those of the statement; `progInflightWf` excludes
zero-dword `s_load`s, see `InflightWave`).

## Method

* **All-waves flush** (`flushAll`, section 3): perform and retire every in-flight entry of every
  wave, waves in index order, entries in issue order. Flushes of two different waves commute when
  their unperformed entries do not conflict (`flushAux_comm_ne`, from the one-entry commutation
  `flushStep_comm_ne`: an unperformed entry is "commit its write footprint, then retire"); hence,
  under `PendNC`, the flush may put any wave first (`flushL_front`) or last (`flushL_back`).
* **Control pass** (section 7): a shadow immediate run (`CInv`: same positions, the scalar
  registers of each flushed wave, the condition flags) follows every in-flight step by zero or one
  `CfgAsyncStep`; scalar registers of a flush do not depend on memory (`flushAux_sgprs_congr`,
  control purity). So a complete in-flight run gives a complete `CfgAsyncRun` and, by
  `cfgAsyncRun_lockWalk`, the finite lock-step walk `σ` (`inflightRun_lockWalk`).
* **Memory pass** (section 8), for that `σ` and under `DrfInflightAlongLockstep`: invariant `MInv`
  * per wave the single-wave invariant (`WaveInvU`: `EntryOk`, `PairOk`, embedding into a
    reachable scoreboard state);
  * wave `u` has executed `σ.take (n u)` and stands where the walk is after `n u` steps;
  * `TagInv`: every in-flight entry of `u` is tagged by its index `k` in `σ`, its footprint is the
    footprint of `σ[k]` at the lock-step state before `k`, and the tags embed into the flight
    bookkeeping `tq` of `InflightCross` before `n u` (`TagEmbed`, the tag analogue of `Embed`), so
    `n u ≤ flightEnd σ k` (`le_flightEnd_of_hasTag`): every pending entry is inside its flight
    interval, while all waves are in the same epoch. `DrfInflightAlongLockstep` therefore
    separates the unperformed entries of different waves (`pendNC_of_tagInv`);
  * `LockInv` (the invariant of `AsyncReduction`, restated) for `flushAll s` and the counters `n`.
  `exec` and `issue` advance `flushAll` by one immediate step of the acting wave (the new entry is
  flushed last: `flushAll_exec`, `flushAll_issue`), `perform` and `retire` leave it unchanged (the
  acting wave is flushed first: `flushAll_front_eq` with `perform_flush_eq`, `retire_flush_eq`),
  waits and barriers only advance the counters. At the end nothing is in flight and every wave has
  executed all of `σ`, so the final state is the lock-step final state (`minv_final`).
* `inflightWorkgroupLink` combines both passes.
-/

@[expose] public section

namespace OpLean.Lang

open OpLean.AMDGPU

variable [OpLean.Lang.HwFp]

/-! ## 1. The per-wave invariant -/

section PerWave

variable {NW W : Nat}

/-- `WaveInv` of `InflightWave` for wave `u` of a workgroup. -/
structure WaveInvU (prog : Cdna3Program) (s : InflightState NW W) (u : Fin NW) : Prop where
  ok : ∀ e ∈ s.pend u, EntryOk prog.arch e
  pw : (s.pend u).Pairwise (PairOk prog.arch)
  sb : ∀ p, s.pos u = some p → ∃ Q, SbAt prog p Q ∧ Embed prog.arch Q (s.pend u)

omit [OpLean.Lang.HwFp] in
theorem waveInvU_init (prog : Cdna3Program) (st₀ : BvWorkgroupState NW W) (u : Fin NW) :
    WaveInvU prog ⟨st₀, fun _ => some (0, 0), fun _ => []⟩ u where
  ok := by simp
  pw := List.Pairwise.nil
  sb := by
    intro p hp
    simp only [Option.some.injEq] at hp
    subst hp
    exact ⟨⟨[], [], []⟩, ⟨⟨[], [], []⟩, CfgReachable.entry, by simp⟩, Embed.empty _⟩

omit [OpLean.Lang.HwFp] in
theorem waveInvU_congr {prog : Cdna3Program} {s s' : InflightState NW W} {u : Fin NW}
    (h : WaveInvU prog s u) (hp : s'.pend u = s.pend u) (hq : s'.pos u = s.pos u) :
    WaveInvU prog s' u :=
  ⟨by rw [hp]; exact h.ok, by rw [hp]; exact h.pw, by rw [hp, hq]; exact h.sb⟩

omit [OpLean.Lang.HwFp] in
/-- What the retirement order and the pairwise conditions say about the entries older than a
retiring entry. -/
theorem retire_split {arch : String} {pend : List (InflightOp W)} {i : Nat} {e : InflightOp W}
    {pre post : List (InflightOp W)} (hsplit : pend = pre ++ e :: post) (hlen : pre.length = i)
    (hpw : pend.Pairwise (PairOk arch)) (hro : RetireOrderOk pend i e) :
    (e.queue = .lgkm → isSmemInstr e.ins = true ∨
        ∀ x ∈ pre, x.queue = .lgkm → isSmemInstr x.ins = true) ∧
    (e.queue ≠ .lgkm → ∀ x ∈ pre, x.queue ≠ e.queue) ∧
    (∀ x ∈ pre, RegDisj (instrWriteRegs arch x.ins) (instrWriteRegs arch e.ins)) := by
  have hidx : ∀ x ∈ pre, ∃ j < i, pend[j]? = some x := fun x hx => by
    obtain ⟨j, hj, hjx⟩ := index_of_mem_pre (L := e :: post) hx
    exact ⟨j, hlen ▸ hj, by rw [hsplit]; exact hjx⟩
  have hord : (e.queue = .lgkm → isSmemInstr e.ins = true ∨
        ∀ x ∈ pre, x.queue = .lgkm → isSmemInstr x.ins = true) ∧
      (e.queue ≠ .lgkm → ∀ x ∈ pre, x.queue ≠ e.queue) := by
    unfold RetireOrderOk at hro
    constructor
    · intro hq
      rw [hq] at hro
      (try simp only at hro)
      rcases hro with h | h
      · exact Or.inl h
      · exact Or.inr fun x hx hxq => by
          obtain ⟨j, hj, hjx⟩ := hidx x hx
          exact h j hj x hjx hxq
    · intro hq x hx
      obtain ⟨j, hj, hjx⟩ := hidx x hx
      cases hqe : e.queue
      · rw [hqe] at hro; (try simp only at hro); exact hro j hj x hjx
      · exact absurd hqe hq
      · rw [hqe] at hro; (try simp only at hro); exact hro j hj x hjx
  rw [hsplit] at hpw
  refine ⟨hord.1, hord.2, fun x hx => ?_⟩
  rcases (pw_before hpw rfl x hx).ww with h | ⟨hxv, hev⟩
  · exact h
  · exact absurd (hxv.trans hev.symm) (hord.2 (by rw [hev]; decide) x hx)

/-- The per-wave invariant is preserved by every step (of any wave). -/
theorem step_waveInvU {prog : Cdna3Program} (hsafe : CfgSafe prog.toSbCfg)
    (hwf : progInflightWf prog = true)
    {s s' : InflightState NW W} (hinv : ∀ u, WaveInvU prog s u) (hst : InflightStep prog s s') :
    ∀ u, WaveInvU prog s' u := by
  intro u
  cases hst with
  | exec w p ins hpos hi hq hsync =>
    by_cases hu : u = w
    · subst hu
      obtain ⟨Q, hsb, hE⟩ := (hinv u).sb p hpos
      refine ⟨(hinv u).ok, (hinv u).pw, fun p' hp' => ?_⟩
      simp only [updWave_self] at hp'
      exact ⟨Q, by simpa [stepNext_nonMem hq hsync] using sbAt_succ hwf hsb hi hp', hE⟩
    · exact waveInvU_congr (hinv u) rfl (updWave_ne _ _ hu)
  | issue w p ins q hpos hi hq =>
    by_cases hu : u = w
    · subst hu
      obtain ⟨Q, hsb, hE⟩ := (hinv u).sb p hpos
      obtain ⟨hwfi, hsli⟩ := instr_wf_of_cfgInstrAt hwf hi
      have hxok : EntryOk prog.arch
          ({ ins := ins, queue := q, issueRegs := s.wg.waves u } : InflightOp W) := ⟨hq, hwfi, hsli⟩
      have hnew := pairOk_new hE (hinv u).ok hxok (sbAt_safe hsafe hsb hi)
      refine ⟨?_, ?_, fun p' hp' => ?_⟩
      · simp only [updWave_self, List.mem_append, List.mem_singleton]
        rintro e (he | rfl)
        · exact (hinv u).ok e he
        · exact hxok
      · simp only [updWave_self]
        exact List.pairwise_append.2 ⟨(hinv u).pw, List.pairwise_singleton _ _,
          fun a ha b hb => by simp only [List.mem_singleton] at hb; subst hb; exact hnew a ha⟩
      · simp only [updWave_self] at hp' ⊢
        refine ⟨_, sbAt_succ hwf hsb hi hp', ?_⟩
        rw [stepNext_issue hq hwfi Q]
        exact hE.issue ({ ins := ins, queue := q, issueRegs := s.wg.waves u } : InflightOp W)
    · exact waveInvU_congr (hinv u) (updWave_ne _ _ hu) (updWave_ne _ _ hu)
  | waitcnt w p vm lgkm hpos hi hvm hlg =>
    by_cases hu : u = w
    · subst hu
      obtain ⟨Q, hsb, hE⟩ := (hinv u).sb p hpos
      refine ⟨(hinv u).ok, (hinv u).pw, fun p' hp' => ?_⟩
      simp only [updWave_self, Option.some.injEq] at hp'
      subst hp'
      exact ⟨_, sbAt_next hsb hi, hE.waitcnt hvm hlg⟩
    · exact waveInvU_congr (hinv u) rfl (updWave_ne _ _ hu)
  | waitVs w p k hpos hi hvs =>
    by_cases hu : u = w
    · subst hu
      obtain ⟨Q, hsb, hE⟩ := (hinv u).sb p hpos
      refine ⟨(hinv u).ok, (hinv u).pw, fun p' hp' => ?_⟩
      simp only [updWave_self, Option.some.injEq] at hp'
      subst hp'
      exact ⟨_, sbAt_next hsb hi, hE.waitVs hvs⟩
    · exact waveInvU_congr (hinv u) rfl (updWave_ne _ _ hu)
  | perform w i e hget hpo =>
    by_cases hu : u = w
    · subst hu
      obtain ⟨pre, post, hsplit, hlen⟩ := split_of_getElem? hget
      have hset : (s.pend u).set i { e with result := some (e.perform s.wg (s.wg.waves u)) } =
          pre ++ { e with result := some (e.perform s.wg (s.wg.waves u)) } :: post := by
        rw [hsplit, ← hlen, set_mid]
      have hok := (hinv u).ok
      have hpw := (hinv u).pw
      rw [hsplit] at hok hpw
      have hkeys : ∀ q, pendKeys prog.arch q (s.pend u) =
          pendKeys prog.arch q
            (pre ++ { e with result := some (e.perform s.wg (s.wg.waves u)) } :: post) :=
        fun q => by
          rw [hsplit]
          exact (pendKeys_mid (e := e)
            (e' := { e with result := some (e.perform s.wg (s.wg.waves u)) }) pre post rfl rfl).symm
      refine ⟨?_, ?_, fun p' hp' => ?_⟩
      · simp only [updWave_self, hset, List.mem_append, List.mem_cons]
        rintro x (hx | rfl | hx)
        · exact hok x (by simp [hx])
        · exact ⟨(hok e (by simp)).queue, (hok e (by simp)).wf, (hok e (by simp)).sload⟩
        · exact hok x (by simp [hx])
      · simp only [updWave_self, hset]
        rw [List.pairwise_append, List.pairwise_cons] at hpw ⊢
        obtain ⟨h1, ⟨h2, h3⟩, h4⟩ := hpw
        refine ⟨h1, ⟨fun b hb => ?_, h3⟩, fun a ha b hb => ?_⟩
        · exact ⟨(h2 b hb).ww, (h2 b hb).wr, (h2 b hb).rw⟩
        · simp only [List.mem_cons] at hb
          rcases hb with rfl | hb
          · have h5 := h4 a ha e (by simp)
            exact ⟨h5.ww, h5.wr, h5.rw⟩
          · exact h4 a ha b (by simp [hb])
      · obtain ⟨Q, hsb, hE⟩ := (hinv u).sb p' hp'
        simp only [updWave_self, hset]
        exact ⟨Q, hsb, hE.congr hkeys⟩
    · exact waveInvU_congr (hinv u) (updWave_ne _ _ hu) rfl
  | retire w i e v hget hres hro =>
    by_cases hu : u = w
    · subst hu
      obtain ⟨pre, post, hsplit, hlen⟩ := split_of_getElem? hget
      have herase : (s.pend u).eraseIdx i = pre ++ post := by rw [hsplit, ← hlen, eraseIdx_mid]
      obtain ⟨hlg, hfifo, -⟩ := retire_split hsplit hlen (hinv u).pw hro
      have hok := (hinv u).ok
      have hpw := (hinv u).pw
      rw [hsplit] at hok hpw
      refine ⟨?_, ?_, fun p' hp' => ?_⟩
      · simp only [updWave_self, herase]
        intro x hx
        simp only [List.mem_append] at hx
        exact hok x (by rcases hx with hx | hx <;> simp [hx])
      · simp only [updWave_self, herase]
        exact hpw.sublist (List.Sublist.append (List.Sublist.refl pre) (List.sublist_cons_self e post))
      · obtain ⟨Q, hsb, hE⟩ := (hinv u).sb p' hp'
        simp only [updWave_self, herase]
        rw [hsplit] at hE
        exact ⟨Q, hsb, hE.erase pre post hok hlg hfifo⟩
    · exact waveInvU_congr (hinv u) (updWave_ne _ _ hu) rfl
  | fallOff w p hpos hi =>
    by_cases hu : u = w
    · subst hu
      refine ⟨(hinv u).ok, (hinv u).pw, fun p' hp' => ?_⟩
      simp at hp'
    · exact waveInvU_congr (hinv u) rfl (updWave_ne _ _ hu)
  | barrier hbar _ =>
    refine ⟨(hinv u).ok, (hinv u).pw, fun p' hp' => ?_⟩
    cases hpu : s.pos u with
    | none => simp [hpu] at hp'
    | some pu =>
      simp only [hpu, Option.map_some, Option.some.injEq] at hp'
      subst hp'
      obtain ⟨Q, hsb, hE⟩ := (hinv u).sb pu hpu
      exact ⟨Q, sbAt_next hsb (hbar u pu hpu), hE⟩

/-- **Perform** leaves the flush of the performing wave unchanged. -/
theorem perform_flush_eq {prog : Cdna3Program} {s : InflightState NW W} {w : Fin NW}
    (hinv : WaveInvU prog s w) {i : Nat} {e : InflightOp W} (hget : (s.pend w)[i]? = some e)
    (hpo : PerformOk (s.pend w) (s.wg.waves w) i e) :
    flushAux w { s.wg with hbm := (e.perform s.wg (s.wg.waves w)).hbm,
                           lds := (e.perform s.wg (s.wg.waves w)).lds }
        ((s.pend w).set i { e with result := some (e.perform s.wg (s.wg.waves w)) }) =
      flushAux w s.wg (s.pend w) := by
  obtain ⟨pre, post, hsplit, hlen⟩ := split_of_getElem? hget
  have hok := hinv.ok
  have hpw := hinv.pw
  rw [hsplit] at hok hpw
  rw [hsplit, ← hlen, set_mid]
  refine flushAux_perform w s.wg hok hpw hpo.1 (fun x hx hr => ?_)
  obtain ⟨j, hj, hjx⟩ := index_of_mem_pre (L := e :: post) hx
  exact hpo.2 j (hlen ▸ hj) x (by rw [hsplit]; exact hjx) hr

/-- **Retire** leaves the flush of the retiring wave unchanged. -/
theorem retire_flush_eq {prog : Cdna3Program} {s : InflightState NW W} {w : Fin NW}
    (hinv : WaveInvU prog s w) {i : Nat} {e : InflightOp W} {v : BvWaveState W}
    (hget : (s.pend w)[i]? = some e) (hres : e.result = some v)
    (hro : RetireOrderOk (s.pend w) i e) :
    flushAux w (retireAt w e.ins v s.wg) ((s.pend w).eraseIdx i) = flushAux w s.wg (s.pend w) := by
  obtain ⟨pre, post, hsplit, hlen⟩ := split_of_getElem? hget
  obtain ⟨-, -, hww⟩ := retire_split hsplit hlen hinv.pw hro
  have hok := hinv.ok
  have hpw := hinv.pw
  rw [hsplit] at hok hpw
  rw [hsplit, ← hlen, eraseIdx_mid]
  exact flushAux_retire w s.wg hok hpw hres hww

end PerWave

/-! ## 2. Flushes of different waves commute -/

section Cross

variable {NW W : Nat}

omit [OpLean.Lang.HwFp] in
theorem MemFp.Conflict.symm' {a b : MemFp} (h : MemFp.Conflict a b) : MemFp.Conflict b a := by
  rcases h with ⟨x, h1, h2 | h2⟩ | ⟨x, h1, h2⟩ | ⟨x, h1, h2 | h2⟩ | ⟨x, h1, h2⟩
  · exact Or.inr (Or.inl ⟨x, h1, h2⟩)
  · exact Or.inl ⟨x, h2, Or.inr h1⟩
  · exact Or.inl ⟨x, h1, Or.inl h2⟩
  · exact Or.inr (Or.inr (Or.inr ⟨x, h1, h2⟩))
  · exact Or.inr (Or.inr (Or.inl ⟨x, h2, Or.inr h1⟩))
  · exact Or.inr (Or.inr (Or.inl ⟨x, h1, Or.inl h2⟩))

omit [OpLean.Lang.HwFp] in
theorem not_conflict_symm {a b : MemFp} (h : ¬ MemFp.Conflict a b) : ¬ MemFp.Conflict b a :=
  fun h' => h h'.symm'

theorem perform_setWaves (e : InflightOp W) (Y : BvWorkgroupState NW W)
    (ws : Fin NW → BvWavePriv W) (c : BvWavePriv W) :
    e.perform { Y with waves := ws } c = e.perform Y c := rfl

/-- Flushing an entry of wave `u` commutes with overwriting the registers of another wave. -/
theorem flushStep_setWave_ne {w u : Fin NW} (hu : u ≠ w) (R : BvWavePriv W)
    (Y : BvWorkgroupState NW W) (e : InflightOp W) :
    flushStep u { Y with waves := updWave Y.waves w R } e =
      { flushStep u Y e with waves := updWave (flushStep u Y e).waves w R } := by
  have hw : updWave Y.waves w R u = Y.waves u := updWave_ne _ _ hu
  cases hr : e.result with
  | some v =>
    rw [flushStep_some hr, flushStep_some hr]
    refine BvWorkgroupState.ext_fields rfl rfl rfl ?_
    funext x
    show updWave (updWave Y.waves w R) u (retireRegs e.ins (updWave Y.waves w R u) v) x =
      updWave (updWave Y.waves u (retireRegs e.ins (Y.waves u) v)) w R x
    rw [hw]
    by_cases hx : x = u
    · subst hx; simp [updWave, hu]
    · by_cases hx' : x = w
      · subst hx'; simp [updWave, hx]
      · simp [updWave, hx, hx']
  | none =>
    rw [flushStep_none hr, flushStep_none hr]
    refine BvWorkgroupState.ext_fields ?_ ?_ rfl ?_
    · show (e.perform { Y with waves := updWave Y.waves w R } (updWave Y.waves w R u)).hbm = _
      rw [hw, perform_setWaves]
    · show (e.perform { Y with waves := updWave Y.waves w R } (updWave Y.waves w R u)).lds = _
      rw [hw, perform_setWaves]
    · funext x
      show updWave (updWave Y.waves w R) u
          (retireRegs e.ins (updWave Y.waves w R u)
            (e.perform { Y with waves := updWave Y.waves w R } (updWave Y.waves w R u))) x =
        updWave (updWave Y.waves u (retireRegs e.ins (Y.waves u) (e.perform Y (Y.waves u)))) w R x
      rw [hw, perform_setWaves]
      by_cases hx : x = u
      · subst hx; simp [updWave, hu]
      · by_cases hx' : x = w
        · subst hx'; simp [updWave, hx]
        · simp [updWave, hx, hx']

theorem flushStep_waves_ne {u w : Fin NW} (hu : u ≠ w) (Y : BvWorkgroupState NW W)
    (e : InflightOp W) : (flushStep w Y e).waves u = Y.waves u := by
  rw [flushStep_waves, updWave_ne _ _ hu]

theorem flushStep_retireAt_ne {w u : Fin NW} (hu : u ≠ w) (ins : Cdna3Instr) (v : BvWaveState W)
    (Y : BvWorkgroupState NW W) (e : InflightOp W) :
    flushStep w (retireAt u ins v Y) e = retireAt u ins v (flushStep w Y e) := by
  unfold retireAt
  rw [flushStep_setWave_ne (Ne.symm hu), flushStep_waves_ne hu]

open Classical in
theorem flushStep_eq_commit {u : Fin NW} (Y : BvWorkgroupState NW W) {e : InflightOp W}
    (hr : e.result = none) :
    flushStep u Y e = retireAt u e.ins (e.perform Y (Y.waves u))
      (commitFp (e.fp (Y.waves u)) (e.perform Y (Y.waves u)) Y) := by
  rw [flushStep_none hr]
  refine BvWorkgroupState.ext_fields ?_ ?_ rfl rfl
  · funext a
    show (e.perform Y (Y.waves u)).hbm a =
      if (e.fp (Y.waves u)).hbmW a then (e.perform Y (Y.waves u)).hbm a else Y.hbm a
    by_cases ha : (e.fp (Y.waves u)).hbmW a
    · rw [ite_pos' ha]
    · rw [ite_neg' ha]; exact e.perform_hbm_frame Y _ a ha
  · funext a
    show (e.perform Y (Y.waves u)).lds a =
      if (e.fp (Y.waves u)).ldsW a then (e.perform Y (Y.waves u)).lds a else Y.lds a
    by_cases ha : (e.fp (Y.waves u)).ldsW a
    · rw [ite_pos' ha]
    · rw [ite_neg' ha]; exact e.perform_lds_frame Y _ a ha

open Classical in
omit [OpLean.Lang.HwFp] in
theorem commitFp_congr (m : MemFp) {v₁ v₂ : BvWaveState W} (Y : BvWorkgroupState NW W)
    (hL : ∀ a, m.ldsW a → v₁.lds a = v₂.lds a) (hH : ∀ a, m.hbmW a → v₁.hbm a = v₂.hbm a) :
    commitFp m v₁ Y = commitFp m v₂ Y := by
  refine BvWorkgroupState.ext_fields ?_ ?_ rfl rfl
  · funext a
    show (if m.hbmW a then v₁.hbm a else Y.hbm a) = (if m.hbmW a then v₂.hbm a else Y.hbm a)
    by_cases ha : m.hbmW a
    · rw [ite_pos' ha, ite_pos' ha, hH a ha]
    · rw [ite_neg' ha, ite_neg' ha]
  · funext a
    show (if m.ldsW a then v₁.lds a else Y.lds a) = (if m.ldsW a then v₂.lds a else Y.lds a)
    by_cases ha : m.ldsW a
    · rw [ite_pos' ha, ite_pos' ha, hL a ha]
    · rw [ite_neg' ha, ite_neg' ha]

omit [OpLean.Lang.HwFp] in
theorem retireAt_congr (u : Fin NW) (ins : Cdna3Instr) {v₁ v₂ : BvWaveState W}
    (Y : BvWorkgroupState NW W) (h : ∀ cur, retireRegs ins cur v₁ = retireRegs ins cur v₂) :
    retireAt u ins v₁ Y = retireAt u ins v₂ Y := by
  unfold retireAt; rw [h]

open Classical in
omit [OpLean.Lang.HwFp] in
theorem commitFp_waves (m : MemFp) (v : BvWaveState W) (Y : BvWorkgroupState NW W) :
    (commitFp m v Y).waves = Y.waves := rfl

/-- **Two entries of different waves commute** when they do not conflict (or one has
performed). -/
theorem flushStep_comm_ne {arch : String} {u w : Fin NW} (hu : u ≠ w) {e e' : InflightOp W}
    (he : EntryOk arch e) (he' : EntryOk arch e') (Y : BvWorkgroupState NW W)
    (hnc : e.result = none → e'.result = none →
      ¬ MemFp.Conflict (e.fp (Y.waves u)) (e'.fp (Y.waves w))) :
    flushStep w (flushStep u Y e) e' = flushStep u (flushStep w Y e') e := by
  cases hr : e.result with
  | some v =>
    rw [flushStep_some hr, flushStep_some hr]
    exact flushStep_retireAt_ne hu _ _ _ _
  | none =>
    cases hr' : e'.result with
    | some v' =>
      rw [flushStep_some (e := e') hr', flushStep_some (e := e') hr']
      exact (flushStep_retireAt_ne (Ne.symm hu) _ _ _ _).symm
    | none =>
      have hnc' := hnc hr hr'
      have hZu : (flushStep w Y e').waves u = Y.waves u := flushStep_waves_ne hu Y e'
      rw [flushStep_eq_commit Y hr, flushStep_retireAt_ne hu,
        flushStep_commit_comm w he' _ _ Y (fun _ => not_conflict_symm hnc'),
        flushStep_eq_commit (flushStep w Y e') hr, hZu]
      -- the entry of `u` reads nothing `e'` writes
      have hLr : ∀ a, (e.fp (Y.waves u)).ldsR a → Y.lds a = (flushStep w Y e').lds a := by
        intro a ha
        rw [flushStep_none hr']
        exact (e'.perform_lds_frame Y _ a (fun hw => hnc' (Or.inr (Or.inl ⟨a, hw, ha⟩)))).symm
      have hHr : ∀ a, (e.fp (Y.waves u)).hbmR a → Y.hbm a = (flushStep w Y e').hbm a := by
        intro a ha
        rw [flushStep_none hr']
        exact (e'.perform_hbm_frame Y _ a
          (fun hw => hnc' (Or.inr (Or.inr (Or.inr ⟨a, hw, ha⟩))))).symm
      obtain ⟨pR, mL, mH⟩ := e.perform_agreeMem (Y₁ := Y) (Y₂ := flushStep w Y e')
        (c₁ := Y.waves u) (c₂ := Y.waves u) he (flushStep_kernarg w Y e').symm
        (fun _ => ⟨fun n _ => SbRegEq.refl _ n, rfl⟩) hLr hHr
      rw [commitFp_congr _ _ mL mH]
      exact retireAt_congr _ _ _ pR

/-- An entry of wave `w` commutes with the flush of the entries of another wave `u`. -/
theorem flushAux_flushStep_comm_ne {arch : String} {u w : Fin NW} (hu : u ≠ w)
    {e' : InflightOp W} (he' : EntryOk arch e') :
    ∀ (Lu : List (InflightOp W)) (Y : BvWorkgroupState NW W), (∀ x ∈ Lu, EntryOk arch x) →
    Lu.Pairwise (PairOk arch) →
    (∀ x ∈ Lu, x.result = none → e'.result = none →
      ¬ MemFp.Conflict (x.fp (Y.waves u)) (e'.fp (Y.waves w))) →
    flushStep w (flushAux u Y Lu) e' = flushAux u (flushStep w Y e') Lu := by
  intro Lu Y hok hpw hnc
  refine (flushAux_comm u (fun Z => flushStep w Z e')
    (fun Z x => x.result = none → e'.result = none →
      ¬ MemFp.Conflict (x.fp (Z.waves u)) (e'.fp (Z.waves w))) Lu Y ?_ ?_).symm
  · intro pre x post hL
    have hxL : x ∈ Lu := by rw [hL]; simp
    have hfp : x.fp ((flushAux u Y pre).waves u) = x.fp (Y.waves u) :=
      fp_flushAux u Y (fun y hy => hok y (by rw [hL]; simp [hy])) (hok x hxL) (pw_before hpw hL)
    rw [hfp, flushAux_waves_ne u (Ne.symm hu)]
    exact hnc x hxL
  · intro Z x hx hP
    exact (flushStep_comm_ne hu (hok x hx) he' Z hP).symm

/-- **The flushes of two different waves commute** when their unperformed entries do not
conflict. -/
theorem flushAux_comm_ne {arch : String} {u w : Fin NW} (hu : u ≠ w)
    (Lu : List (InflightOp W)) (hoku : ∀ x ∈ Lu, EntryOk arch x) (hpwu : Lu.Pairwise (PairOk arch)) :
    ∀ (Lw : List (InflightOp W)) (Y : BvWorkgroupState NW W), (∀ x ∈ Lw, EntryOk arch x) →
    Lw.Pairwise (PairOk arch) →
    (∀ x ∈ Lu, ∀ y ∈ Lw, x.result = none → y.result = none →
      ¬ MemFp.Conflict (x.fp (Y.waves u)) (y.fp (Y.waves w))) →
    flushAux w (flushAux u Y Lu) Lw = flushAux u (flushAux w Y Lw) Lu
  | [], _, _, _, _ => rfl
  | y :: rest, Y, hokw, hpww, hnc => by
      have hy : EntryOk arch y := hokw y List.mem_cons_self
      rw [flushAux_cons, flushAux_flushStep_comm_ne hu hy Lu Y hoku hpwu
        (fun x hx => hnc x hx y List.mem_cons_self), flushAux_cons]
      refine flushAux_comm_ne hu Lu hoku hpwu rest (flushStep w Y y)
        (fun x hx => hokw x (List.mem_cons_of_mem _ hx)) (List.pairwise_cons.1 hpww).2 ?_
      intro x hx z hz hxr hzr
      have hz' : z.fp ((flushStep w Y y).waves w) = z.fp (Y.waves w) := by
        have := fp_flushAux w Y (pre := [y]) (x := z) (fun t ht => by
          simp only [List.mem_singleton] at ht; subst ht; exact hy)
          (hokw z (List.mem_cons_of_mem _ hz))
          (fun t ht => by
            simp only [List.mem_singleton] at ht; subst ht
            exact (List.pairwise_cons.1 hpww).1 z hz)
        simpa using this
      rw [hz', flushStep_waves_ne hu]
      exact hnc x hx z (List.mem_cons_of_mem _ hz) hxr hzr

end Cross

/-! ## 3. The all-waves flush -/

section FlushAll

variable {NW W : Nat}

/-- Flush the waves `ws` in order, each with its in-flight list `p u`. -/
def flushL (ws : List (Fin NW)) (Y : BvWorkgroupState NW W) (p : Fin NW → List (InflightOp W)) :
    BvWorkgroupState NW W :=
  ws.foldl (fun Z u => flushAux u Z (p u)) Y

/-- The immediate-semantics workgroup state an in-flight state stands for: every in-flight entry
of every wave performed and retired (waves in index order, entries in issue order). -/
def flushAll (s : InflightState NW W) : BvWorkgroupState NW W :=
  flushL (List.finRange NW) s.wg s.pend

@[simp] theorem flushL_nil (Y : BvWorkgroupState NW W) (p : Fin NW → List (InflightOp W)) :
    flushL [] Y p = Y := rfl

@[simp] theorem flushL_cons (u : Fin NW) (ws : List (Fin NW)) (Y : BvWorkgroupState NW W)
    (p : Fin NW → List (InflightOp W)) : flushL (u :: ws) Y p = flushL ws (flushAux u Y (p u)) p :=
  rfl

theorem flushL_append (a b : List (Fin NW)) (Y : BvWorkgroupState NW W)
    (p : Fin NW → List (InflightOp W)) : flushL (a ++ b) Y p = flushL b (flushL a Y p) p :=
  List.foldl_append ..

theorem flushL_waves_ne {u : Fin NW} (p : Fin NW → List (InflightOp W)) :
    ∀ (ws : List (Fin NW)) (Y : BvWorkgroupState NW W), u ∉ ws → (flushL ws Y p).waves u = Y.waves u
  | [], _, _ => rfl
  | v :: ws, Y, h => by
      rw [flushL_cons, flushL_waves_ne p ws _ (fun h' => h (List.mem_cons_of_mem _ h')),
        flushAux_waves_ne v (fun h' => h (h' ▸ List.mem_cons_self))]

theorem flushL_kernarg (p : Fin NW → List (InflightOp W)) :
    ∀ (ws : List (Fin NW)) (Y : BvWorkgroupState NW W), (flushL ws Y p).kernarg = Y.kernarg
  | [], _ => rfl
  | v :: ws, Y => by rw [flushL_cons, flushL_kernarg p ws, flushAux_kernarg]

theorem flushL_congr {p₁ p₂ : Fin NW → List (InflightOp W)} :
    ∀ (ws : List (Fin NW)) (Y : BvWorkgroupState NW W), (∀ u ∈ ws, p₁ u = p₂ u) →
      flushL ws Y p₁ = flushL ws Y p₂
  | [], _, _ => rfl
  | v :: ws, Y, h => by
      rw [flushL_cons, flushL_cons, h v List.mem_cons_self]
      exact flushL_congr ws _ (fun u hu => h u (List.mem_cons_of_mem _ hu))

theorem flushL_empty (Y : BvWorkgroupState NW W) :
    ∀ ws : List (Fin NW), flushL ws Y (fun _ => []) = Y
  | [] => rfl
  | _ :: ws => flushL_empty Y ws

/-- Well-formed, pairwise compatible in-flight lists. -/
def PendOk (arch : String) (p : Fin NW → List (InflightOp W)) : Prop :=
  ∀ u, (∀ e ∈ p u, EntryOk arch e) ∧ (p u).Pairwise (PairOk arch)

/-- Unperformed entries of different waves do not conflict (footprints at the registers `Y`). -/
def PendNC (Y : BvWorkgroupState NW W) (p : Fin NW → List (InflightOp W)) : Prop :=
  ∀ u v, u ≠ v → ∀ x ∈ p u, ∀ y ∈ p v, x.result = none → y.result = none →
    ¬ MemFp.Conflict (x.fp (Y.waves u)) (y.fp (Y.waves v))

/-- The flush of a list of entries of wave `w` commutes with the flush of other waves. -/
theorem flushAux_flushL_comm {arch : String} (p : Fin NW → List (InflightOp W)) (w : Fin NW)
    (Lw : List (InflightOp W)) (hokw : ∀ x ∈ Lw, EntryOk arch x) (hpww : Lw.Pairwise (PairOk arch))
    (hok : PendOk arch p) :
    ∀ (ws : List (Fin NW)) (Y : BvWorkgroupState NW W), ws.Nodup → w ∉ ws →
    (∀ v ∈ ws, ∀ x ∈ p v, ∀ y ∈ Lw, x.result = none → y.result = none →
      ¬ MemFp.Conflict (x.fp (Y.waves v)) (y.fp (Y.waves w))) →
    flushAux w (flushL ws Y p) Lw = flushL ws (flushAux w Y Lw) p
  | [], _, _, _, _ => rfl
  | v :: ws, Y, hnd, hw, hnc => by
      have hvw : v ≠ w := fun h => hw (h ▸ List.mem_cons_self)
      have hnd' := List.nodup_cons.1 hnd
      rw [flushL_cons, flushAux_flushL_comm p w Lw hokw hpww hok ws (flushAux v Y (p v)) hnd'.2
        (fun h => hw (List.mem_cons_of_mem _ h)), flushL_cons,
        flushAux_comm_ne hvw (p v) (hok v).1 (hok v).2 Lw Y hokw hpww
          (hnc v List.mem_cons_self)]
      intro v' hv' x hx y hy hxr hyr
      have hv'v : v' ≠ v := fun h => hnd'.1 (h ▸ hv')
      rw [flushAux_waves_ne v hv'v, flushAux_waves_ne v (Ne.symm hvw)]
      exact hnc v' (List.mem_cons_of_mem _ hv') x hx y hy hxr hyr

omit [OpLean.Lang.HwFp] in
theorem finRange_split (w : Fin NW) :
    ∃ a b : List (Fin NW), List.finRange NW = a ++ w :: b := List.append_of_mem (List.mem_finRange w)

/-- **Wave `w` first.** -/
theorem flushL_front {arch : String} {p : Fin NW → List (InflightOp W)} {Y : BvWorkgroupState NW W}
    (hok : PendOk arch p) (hnc : PendNC Y p) {w : Fin NW} {a b : List (Fin NW)}
    (hnd : (a ++ w :: b).Nodup) :
    flushL (a ++ w :: b) Y p = flushL (a ++ b) (flushAux w Y (p w)) p := by
  have hnd' := List.nodup_append.1 hnd
  have hwa : w ∉ a := fun h => hnd'.2.2 w h w List.mem_cons_self rfl
  rw [flushL_append, flushL_cons, flushAux_flushL_comm p w (p w) (hok w).1 (hok w).2 hok a Y
    hnd'.1 hwa (fun v hv x hx y hy => hnc v w (fun h => hwa (h ▸ hv)) x hx y hy),
    ← flushL_append]

/-- **Wave `w` last.** -/
theorem flushL_back {arch : String} {p : Fin NW → List (InflightOp W)} {Y : BvWorkgroupState NW W}
    (hok : PendOk arch p) (hnc : PendNC Y p) {w : Fin NW} {a b : List (Fin NW)}
    (hnd : (a ++ w :: b).Nodup) :
    flushL (a ++ w :: b) Y p = flushAux w (flushL (a ++ b) Y p) (p w) := by
  have hnd' := List.nodup_append.1 hnd
  have hwa : w ∉ a := fun h => hnd'.2.2 w h w List.mem_cons_self rfl
  have hwb : w ∉ b := (List.nodup_cons.1 hnd'.2.1).1
  have hb : b.Nodup := (List.nodup_cons.1 hnd'.2.1).2
  rw [flushL_append, flushL_cons, flushL_append,
    flushAux_flushL_comm p w (p w) (hok w).1 (hok w).2 hok b (flushL a Y p) hb hwb]
  intro v hv x hx y hy
  have hva : v ∉ a := fun h => hnd'.2.2 v h v (List.mem_cons_of_mem _ hv) rfl
  rw [flushL_waves_ne p a Y hva, flushL_waves_ne p a Y hwa]
  exact hnc v w (fun h => hwb (h ▸ hv)) x hx y hy

end FlushAll


/-! ## 4. Flight ends, tags, and race freedom -/

section Tags

omit [OpLean.Lang.HwFp] in
theorem flightEnd_ge (arch : String) (σ : List Cdna3Instr) (k : Nat) : k ≤ flightEnd arch σ k := by
  unfold flightEnd
  cases hf : List.find? (fun x => x.1 == k) (flightEndsAux arch {} 0 σ) with
  | none =>
    simp only
    split
    · rename_i hs
      cases hk : σ[k]? with
      | none => rw [hk] at hs; simp at hs
      | some i => exact Nat.le_of_lt (List.getElem?_eq_some_iff.1 hk).1
    · exact Nat.le_refl _
  | some x =>
    simp only
    have hm := List.mem_of_find?_eq_some hf
    have hp := List.find?_some hf
    simp only [beq_iff_eq] at hp
    obtain ⟨x1, x2⟩ := x
    simp only at hp
    subst hp
    obtain ⟨i, hi, rfl, hr⟩ := (mem_flightEndsAux arch σ {} 0 x1 x2).1 hm
    obtain ⟨⟨e, he, hek⟩, -⟩ := mem_removedTags.1 hr
    have := (tq_entry arch σ i (by omega) e he).1
    omega

omit [OpLean.Lang.HwFp] in
/-- An operation whose tag is still in the bookkeeping before index `n` is guaranteed retired
only at or after `n`. -/
theorem le_flightEnd_of_hasTag (arch : String) (σ : List Cdna3Instr) {n k : Nat}
    (hn : n ≤ σ.length) (h : HasTag (tq arch σ n) k) : n ≤ flightEnd arch σ k := by
  obtain ⟨te, hte, htk⟩ := h
  have hent := tq_entry arch σ n hn te hte
  unfold flightEnd
  cases hf : List.find? (fun x => x.1 == k) (flightEndsAux arch {} 0 σ) with
  | none =>
    simp only
    split
    · exact hn
    · rename_i hs
      exfalso; apply hs
      rw [← htk, hent.2.1]; simpa using hent.2.2
  | some x =>
    simp only
    have hm := List.mem_of_find?_eq_some hf
    have hp := List.find?_some hf
    simp only [beq_iff_eq] at hp
    obtain ⟨x1, x2⟩ := x
    simp only at hp
    subst hp
    obtain ⟨i, hi, rfl, hr⟩ := (mem_flightEndsAux arch σ {} 0 x1 x2).1 hm
    obtain ⟨⟨e, he, hek⟩, hno⟩ := mem_removedTags.1 hr
    have hki := (tq_entry arch σ i (by omega) e he).1
    refine Nat.le_of_not_lt fun hlt => hno ?_
    exact ⟨te, tq_mono arch σ (b := i + 1) n (by omega) hn te hte (by omega), htk⟩

theorem op_of_cfgItem {W : Nat} {σ : List Cdna3Instr} {k : Nat} {o : WaveOp W}
    (h : (σ.map (cfgItem (W := W)))[k]? = some (.op o)) :
    ∃ i, σ[k]? = some i ∧ i ≠ .sBarrier ∧ o = instrOp i := by
  rw [List.getElem?_map] at h
  cases hk : σ[k]? with
  | none => rw [hk] at h; cases h
  | some i =>
    rw [hk] at h
    by_cases hb : i = .sBarrier
    · subst hb; simp [cfgItem] at h
    · rw [Option.map_some, cfgItem_eq_op hb] at h
      exact ⟨i, rfl, hb, (MItem.op.inj (Option.some.inj h)).symm⟩

/-- Race freedom over flight intervals implies same-epoch race freedom. -/
theorem drfAlong_of_drfInflight {NW W : Nat} {arch : String} {σ : List Cdna3Instr}
    {st₀ : BvWorkgroupState NW W} (h : DrfInflightAlongLockstep arch σ st₀) :
    DrfAlongLockstep (σ.map (cfgItem (W := W))) st₀ := by
  intro k₁ k₂ o₁ o₂ u₁ u₂ h₁ h₂ he hu
  obtain ⟨i₁, hi₁, -, rfl⟩ := op_of_cfgItem h₁
  obtain ⟨i₂, hi₂, -, rfl⟩ := op_of_cfgItem h₂
  rw [← instrEpochOf_eq_epochOf (W := W) σ k₁, ← instrEpochOf_eq_epochOf (W := W) σ k₂] at he
  have hc := h k₁ k₂ i₁ i₂ u₁ u₂ hi₁ hi₂ hu
    (by rw [he]; exact instrEpochOf_mono σ (flightEnd_ge arch σ k₂))
    (by rw [← he]; exact instrEpochOf_mono σ (flightEnd_ge arch σ k₁))
  simp only [instrOp]
  exact ⟨fun a hw hr => hc (Or.inl ⟨a, hw, hr⟩),
    fun a hw hr => hc (Or.inr (Or.inr (Or.inl ⟨a, hw, hr⟩)))⟩

variable {W : Nat}

/-- Tags of the entries of queue `q` of a tagged in-flight list. -/
def tkeys (q : MemQueue) (T : List (Nat × InflightOp W)) : List Nat :=
  (T.filter (fun ke => ke.2.queue == q)).map Prod.fst

/-- The tagged in-flight entries embed into the tag bookkeeping `t`: per queue they are the
newest tags (`vm`, `vs`; `lgkm` while it holds no SMEM tag), and the `lgkm` tags are among the
`lgkm` tags of `t`. -/
structure TagEmbed (t : TagQueues) (T : List (Nat × InflightOp W)) : Prop where
  vm : ∃ pre, t.vm.map TagEntry.idx = pre ++ tkeys .vm T
  vs : ∃ pre, t.vs.map TagEntry.idx = pre ++ tkeys .vs T
  lgkm : t.lgkm.any (fun e => isSmemInstr e.ins) = false →
    ∃ pre, t.lgkm.map TagEntry.idx = pre ++ tkeys .lgkm T
  lgkmMem : ∀ k ∈ tkeys .lgkm T, k ∈ t.lgkm.map TagEntry.idx

omit [OpLean.Lang.HwFp] in
theorem mem_tkeys {q : MemQueue} {T : List (Nat × InflightOp W)} {k : Nat} :
    k ∈ tkeys q T ↔ ∃ e, (k, e) ∈ T ∧ e.queue = q := by
  simp [tkeys]

omit [OpLean.Lang.HwFp] in
theorem queueCount_tkeys (q : MemQueue) (T : List (Nat × InflightOp W)) :
    queueCount q (T.map Prod.snd) = (tkeys q T).length := by
  simp [queueCount, tkeys, List.filter_map, Function.comp_def]

omit [OpLean.Lang.HwFp] in
theorem TagEmbed.empty : TagEmbed (W := W) {} [] :=
  ⟨⟨[], rfl⟩, ⟨[], rfl⟩, fun _ => ⟨[], rfl⟩, fun _ h => by simp [tkeys] at h⟩

omit [OpLean.Lang.HwFp] in
theorem TagEmbed.hasTag {t : TagQueues} {T : List (Nat × InflightOp W)} (h : TagEmbed t T)
    {k : Nat} {e : InflightOp W} (hke : (k, e) ∈ T) : HasTag t k := by
  have hk : k ∈ tkeys e.queue T := mem_tkeys.2 ⟨e, hke, rfl⟩
  have fromList : ∀ l : List TagEntry, k ∈ l.map TagEntry.idx → (∀ x ∈ l, x ∈ t.all) →
      HasTag t k := fun l hl hsub => by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hl
    exact ⟨x, hsub x hx, rfl⟩
  cases hq : e.queue <;> rw [hq] at hk
  · obtain ⟨pre, hp⟩ := h.vm
    exact fromList t.vm (by rw [hp]; exact List.mem_append_right _ hk)
      (fun x hx => by simp [TagQueues.all, hx])
  · exact fromList t.lgkm (h.lgkmMem k hk) (fun x hx => by simp [TagQueues.all, hx])
  · obtain ⟨pre, hp⟩ := h.vs
    exact fromList t.vs (by rw [hp]; exact List.mem_append_right _ hk)
      (fun x hx => by simp [TagQueues.all, hx])

/-- Append a tag to queue `q`. -/
def tpush (q : MemQueue) (t : TagQueues) (te : TagEntry) : TagQueues :=
  match q with
  | .vm => { t with vm := t.vm ++ [te] }
  | .lgkm => { t with lgkm := t.lgkm ++ [te] }
  | .vs => { t with vs := t.vs ++ [te] }

omit [OpLean.Lang.HwFp] in
theorem tagStep_issue {arch : String} {t : TagQueues} {k : Nat} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) : tagStep arch t k ins = tpush q t ⟨k, ins⟩ := by
  unfold tagStep
  split
  · simp [hwQueue?] at hq
  · simp [hwQueue?] at hq
  · rw [hq]; cases q <;> rfl

omit [OpLean.Lang.HwFp] in
theorem tagStep_of_hwQueue_none {arch : String} {t : TagQueues} {k : Nat} {ins : Cdna3Instr}
    (hq : hwQueue? arch ins = none) (h1 : ∀ vm lgkm, ins ≠ .sWaitcnt vm lgkm)
    (h2 : ∀ n, ins ≠ .sWaitcntVscnt n) : tagStep arch t k ins = t := by
  unfold tagStep
  split
  · exact absurd rfl (h1 _ _)
  · exact absurd rfl (h2 _)
  · rw [hq]

omit [OpLean.Lang.HwFp] in
theorem tkeys_append_same {q : MemQueue} (T : List (Nat × InflightOp W)) {k : Nat}
    {x : InflightOp W} (hx : x.queue = q) : tkeys q (T ++ [(k, x)]) = tkeys q T ++ [k] := by
  simp [tkeys, List.filter_append, hx]

omit [OpLean.Lang.HwFp] in
theorem tkeys_append_other {q : MemQueue} (T : List (Nat × InflightOp W)) {k : Nat}
    {x : InflightOp W} (hx : x.queue ≠ q) : tkeys q (T ++ [(k, x)]) = tkeys q T := by
  simp [tkeys, List.filter_append, hx]

omit [OpLean.Lang.HwFp] in
theorem TagEmbed.push {t : TagQueues} {T : List (Nat × InflightOp W)} (hE : TagEmbed t T)
    (k : Nat) (ins : Cdna3Instr) (x : InflightOp W) :
    TagEmbed (tpush x.queue t ⟨k, ins⟩) (T ++ [(k, x)]) := by
  obtain ⟨⟨pv, hv⟩, ⟨ps, hs⟩, hl, hm⟩ := hE
  cases hq : x.queue
  · refine ⟨⟨pv, ?_⟩, ⟨ps, ?_⟩, ?_, ?_⟩
    · simp [tpush, hv, tkeys_append_same T hq]
    · simp [tpush, hs, tkeys_append_other T (x := x) (q := .vs) (by simp [hq])]
    · simpa [tpush, tkeys_append_other T (x := x) (q := .lgkm) (by simp [hq])] using hl
    · simpa [tpush, tkeys_append_other T (x := x) (q := .lgkm) (by simp [hq])] using hm
  · refine ⟨⟨pv, ?_⟩, ⟨ps, ?_⟩, ?_, ?_⟩
    · simp [tpush, hv, tkeys_append_other T (x := x) (q := .vm) (by simp [hq])]
    · simp [tpush, hs, tkeys_append_other T (x := x) (q := .vs) (by simp [hq])]
    · intro h
      simp only [tpush, List.any_append, Bool.or_eq_false_iff] at h
      obtain ⟨pl, hpl⟩ := hl h.1
      exact ⟨pl, by simp [tpush, hpl, tkeys_append_same T hq]⟩
    · intro y hy
      rw [tkeys_append_same T hq] at hy
      simp only [tpush, List.mem_append, List.mem_singleton, List.map_append, List.map_cons,
        List.map_nil] at hy ⊢
      rcases hy with hy | hy
      · exact Or.inl (hm y hy)
      · exact Or.inr hy
  · refine ⟨⟨pv, ?_⟩, ⟨ps, ?_⟩, ?_, ?_⟩
    · simp [tpush, hv, tkeys_append_other T (x := x) (q := .vm) (by simp [hq])]
    · simp [tpush, hs, tkeys_append_same T hq]
    · simpa [tpush, tkeys_append_other T (x := x) (q := .lgkm) (by simp [hq])] using hl
    · simpa [tpush, tkeys_append_other T (x := x) (q := .lgkm) (by simp [hq])] using hm

omit [OpLean.Lang.HwFp] in
theorem drop_suffix_map {α β : Type _} (f : α → β) (l : List α) (pre K : List β)
    (hl : l.map f = pre ++ K) (k : Nat) (hk : K.length ≤ k) :
    ∃ p, (l.drop (l.length - k)).map f = p ++ K := by
  have hlen : l.length = (pre ++ K).length := by rw [← hl, List.length_map]
  rw [List.map_drop, hl, hlen]
  exact drop_suffix pre K k hk

omit [OpLean.Lang.HwFp] in
theorem TagEmbed.waitcnt {t : TagQueues} {T : List (Nat × InflightOp W)} (hE : TagEmbed t T)
    {vm lgkm : Nat} (hvm : queueCount .vm (T.map Prod.snd) ≤ vm)
    (hlg : queueCount .lgkm (T.map Prod.snd) ≤ lgkm) :
    TagEmbed { t with vm := t.vm.drop (t.vm.length - vm), lgkm := tagWaitLgkm lgkm t.lgkm } T := by
  rw [queueCount_tkeys] at hvm hlg
  obtain ⟨⟨pv, hv⟩, hs, hl, hm⟩ := hE
  refine ⟨drop_suffix_map _ _ _ _ hv _ hvm, hs, ?_, ?_⟩
  · simp only [tagWaitLgkm]
    split
    · next h =>
      have : lgkm = 0 := by simpa using h
      subst this
      have : tkeys .lgkm T = [] := List.eq_nil_of_length_eq_zero (by omega)
      intro _; exact ⟨[], by simp [this]⟩
    · split
      · intro h; exact hl h
      · next _ h =>
        have h' : t.lgkm.any (fun e => isSmemInstr e.ins) = false := by simpa using h
        obtain ⟨pl, hpl⟩ := hl h'
        intro _
        exact drop_suffix_map _ _ _ _ hpl _ hlg
  · simp only [tagWaitLgkm]
    split
    · next h =>
      have : lgkm = 0 := by simpa using h
      subst this
      have : tkeys .lgkm T = [] := List.eq_nil_of_length_eq_zero (by omega)
      rw [this]; intro y hy; simp at hy
    · split
      · exact hm
      · next _ h =>
        have h' : t.lgkm.any (fun e => isSmemInstr e.ins) = false := by simpa using h
        obtain ⟨pl, hpl⟩ := hl h'
        obtain ⟨p, hp⟩ := drop_suffix_map _ _ _ _ hpl _ hlg
        rw [hp]
        exact fun y hy => List.mem_append_right _ hy

omit [OpLean.Lang.HwFp] in
theorem TagEmbed.waitVs {t : TagQueues} {T : List (Nat × InflightOp W)} (hE : TagEmbed t T)
    {k : Nat} (hvs : queueCount .vs (T.map Prod.snd) ≤ k) :
    TagEmbed { t with vs := t.vs.drop (t.vs.length - k) } T := by
  rw [queueCount_tkeys] at hvs
  obtain ⟨hv, ⟨ps, hs⟩, hl, hm⟩ := hE
  exact ⟨hv, drop_suffix_map _ _ _ _ hs _ hvs, hl, hm⟩

omit [OpLean.Lang.HwFp] in
theorem tkeys_mid {q : MemQueue} (pre post : List (Nat × InflightOp W)) (k : Nat)
    {e e' : InflightOp W} (hq : e'.queue = e.queue) :
    tkeys q (pre ++ (k, e') :: post) = tkeys q (pre ++ (k, e) :: post) := by
  simp only [tkeys, List.filter_append, List.filter_cons, hq]
  split <;> simp

omit [OpLean.Lang.HwFp] in
theorem TagEmbed.congr {t : TagQueues} {T₁ T₂ : List (Nat × InflightOp W)}
    (h : ∀ q, tkeys q T₁ = tkeys q T₂) (hE : TagEmbed t T₁) : TagEmbed t T₂ := by
  obtain ⟨hv, hs, hl, hm⟩ := hE
  exact ⟨by rw [← h]; exact hv, by rw [← h]; exact hs, by rw [← h]; exact hl,
    by rw [← h]; exact hm⟩

omit [OpLean.Lang.HwFp] in
theorem tkeys_erase_other {q : MemQueue} (pre post : List (Nat × InflightOp W)) {k : Nat}
    {e : InflightOp W} (hq : e.queue ≠ q) :
    tkeys q (pre ++ post) = tkeys q (pre ++ (k, e) :: post) := by
  simp [tkeys, List.filter_append, hq]

omit [OpLean.Lang.HwFp] in
theorem tkeys_erase_first {q : MemQueue} (pre post : List (Nat × InflightOp W)) {k : Nat}
    {e : InflightOp W} (hq : e.queue = q) (hpre : ∀ x ∈ pre, x.2.queue ≠ q) :
    tkeys q (pre ++ (k, e) :: post) = k :: tkeys q (pre ++ post) := by
  have : pre.filter (fun x => x.2.queue == q) = [] :=
    List.filter_eq_nil_iff.2 (fun x hx => by simpa using hpre x hx)
  simp [tkeys, List.filter_append, hq, this]

omit [OpLean.Lang.HwFp] in
theorem TagEmbed.smem {t : TagQueues} {T : List (Nat × InflightOp W)} (hE : TagEmbed t T)
    (hins : ∀ ke ∈ T, ∀ te ∈ t.lgkm, te.idx = ke.1 → te.ins = ke.2.ins)
    {k : Nat} {e : InflightOp W} (hke : (k, e) ∈ T) (hq : e.queue = .lgkm)
    (hs : isSmemInstr e.ins = true) : t.lgkm.any (fun e => isSmemInstr e.ins) = true := by
  have hk : k ∈ tkeys .lgkm T := mem_tkeys.2 ⟨e, hke, hq⟩
  obtain ⟨te, hte, htk⟩ := List.mem_map.1 (hE.lgkmMem k hk)
  exact List.any_eq_true.2 ⟨te, hte, by rw [hins _ hke te hte htk]; exact hs⟩

omit [OpLean.Lang.HwFp] in
/-- Retiring an entry allowed by the retirement order keeps the tag embedding. -/
theorem TagEmbed.erase {t : TagQueues} (pre post : List (Nat × InflightOp W)) {k : Nat}
    {e : InflightOp W} (hE : TagEmbed t (pre ++ (k, e) :: post))
    (hins : ∀ ke ∈ pre ++ (k, e) :: post, ∀ te ∈ t.lgkm, te.idx = ke.1 → te.ins = ke.2.ins)
    (hlg : e.queue = .lgkm → isSmemInstr e.ins = true ∨
        ∀ x ∈ pre, x.2.queue = .lgkm → isSmemInstr x.2.ins = true)
    (hfifo : e.queue ≠ .lgkm → ∀ x ∈ pre, x.2.queue ≠ e.queue) :
    TagEmbed t (pre ++ post) := by
  have shift : ∀ q, e.queue = q → (∀ x ∈ pre, x.2.queue ≠ q) → ∀ L : List Nat,
      (∃ p, L = p ++ tkeys q (pre ++ (k, e) :: post)) → ∃ p, L = p ++ tkeys q (pre ++ post) := by
    intro q hq hpre L ⟨p, hp⟩
    refine ⟨p ++ [k], ?_⟩
    rw [hp, tkeys_erase_first pre post hq hpre]
    simp
  have keep : ∀ q, e.queue ≠ q → tkeys q (pre ++ post) = tkeys q (pre ++ (k, e) :: post) :=
    fun q hq => tkeys_erase_other pre post hq
  have sub : ∀ q y, y ∈ tkeys q (pre ++ post) → y ∈ tkeys q (pre ++ (k, e) :: post) := by
    intro q y hy
    obtain ⟨x, hx, hxq⟩ := mem_tkeys.1 hy
    refine mem_tkeys.2 ⟨x, ?_, hxq⟩
    simp only [List.mem_append, List.mem_cons] at hx ⊢
    rcases hx with hx | hx
    · exact Or.inl hx
    · exact Or.inr (Or.inr hx)
  have fifo : ∀ q, q ≠ .lgkm → e.queue = q → ∀ x ∈ pre, x.2.queue ≠ q := by
    intro q hql hq
    have := hfifo (by rw [hq]; exact hql)
    rwa [hq] at this
  refine ⟨?_, ?_, ?_, fun y hy => hE.lgkmMem y (sub _ y hy)⟩
  · by_cases hq : e.queue = .vm
    · exact shift _ hq (fifo _ (by decide) hq) _ hE.vm
    · rw [keep _ hq]; exact hE.vm
  · by_cases hq : e.queue = .vs
    · exact shift _ hq (fifo _ (by decide) hq) _ hE.vs
    · rw [keep _ hq]; exact hE.vs
  · intro hsm
    by_cases hq : e.queue = .lgkm
    · have hpre : ∀ x ∈ pre, x.2.queue ≠ .lgkm := by
        intro x hx hxq
        rcases hlg hq with h | h
        · have := hE.smem hins (k := k) (e := e) (by simp) hq h
          rw [hsm] at this; exact Bool.false_ne_true this
        · have hxm : x ∈ pre ++ (k, e) :: post := List.mem_append_left _ hx
          have := hE.smem hins (k := x.1) (e := x.2) hxm hxq (h x hx hxq)
          rw [hsm] at this; exact Bool.false_ne_true this
      exact shift _ hq hpre _ (hE.lgkm hsm)
    · rw [keep _ hq]; exact hE.lgkm hsm

end Tags

/-! ## 5. The lock-step invariant (as in `AsyncReduction`) -/

section LockInvSec

/-- Invariant relating an asynchronous state `⟨wg, pcs⟩` to the lock-step run: all waves are in
the same segment; kernel arguments are the initial ones; each wave's private state is the
lock-step one at its program counter; a shared cell that no other wave writes anywhere in the
current segment has, for wave `w`, the lock-step value at `w`'s program counter. -/
structure LockInv {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W)
    (wg : BvWorkgroupState NW W) (pcs : Fin NW → Nat) : Prop where
  epoch : ∀ u w, MProg.epochOf p (pcs u) = MProg.epochOf p (pcs w)
  kernarg : wg.kernarg = st₀.kernarg
  waves : ∀ w, wg.waves w = (MProg.lockAt p st₀ (pcs w)).waves w
  lds : ∀ a w,
    (∀ k o u, p[k]? = some (MItem.op o) → MProg.epochOf p k = MProg.epochOf p (pcs w) → u ≠ w →
      ¬ (o.fp ((MProg.lockAt p st₀ k).waves u)).ldsW a) →
    wg.lds a = (MProg.lockAt p st₀ (pcs w)).lds a
  hbm : ∀ a w,
    (∀ k o u, p[k]? = some (MItem.op o) → MProg.epochOf p k = MProg.epochOf p (pcs w) → u ≠ w →
      ¬ (o.fp ((MProg.lockAt p st₀ k).waves u)).hbmW a) →
    wg.hbm a = (MProg.lockAt p st₀ (pcs w)).hbm a

omit [OpLean.Lang.HwFp] in
theorem LockInv.init {NW W : Nat} (p : MProg W) (st₀ : BvWorkgroupState NW W) :
    LockInv p st₀ st₀ (fun _ : Fin NW => 0) where
  epoch _ _ := rfl
  kernarg := rfl
  waves _ := rfl
  lds _ _ _ := rfl
  hbm _ _ _ := rfl

omit [OpLean.Lang.HwFp] in
/-- When all waves are at the same position, the asynchronous state is the lock-step state. -/
theorem LockInv.eq_lockAt {NW W : Nat} {p : MProg W} {st₀ wg : BvWorkgroupState NW W}
    {pcs : Fin NW → Nat} (hNW : 0 < NW) (hDrf : DrfAlongLockstep p st₀)
    (hInv : LockInv p st₀ wg pcs) {b : Nat} (hb : ∀ w, pcs w = b) :
    wg = MProg.lockAt p st₀ b := by
  refine BvWorkgroupState.ext_fields ?_ ?_ ?_ ?_
  · funext a
    by_cases hW : ∃ k o, ∃ u : Fin NW, p[k]? = some (MItem.op o) ∧
        MProg.epochOf p k = MProg.epochOf p b ∧ (o.fp ((MProg.lockAt p st₀ k).waves u)).hbmW a
    · obtain ⟨k, o, u, hk, hke, hwr⟩ := hW
      have h := hInv.hbm a u (by
        intro k' o' u' hk' hke' hne hwr'
        rw [hb u] at hke'
        exact (hDrf k k' o o' u u' hk hk' (hke.trans hke'.symm) (Ne.symm hne)).2 a hwr
          (Or.inr hwr'))
      rw [hb u] at h
      exact h
    · have h := hInv.hbm a ⟨0, hNW⟩ (by
        intro k' o' u' hk' hke' _ hwr'
        rw [hb] at hke'
        exact hW ⟨k', o', u', hk', hke', hwr'⟩)
      rw [hb] at h
      exact h
  · funext a
    by_cases hW : ∃ k o, ∃ u : Fin NW, p[k]? = some (MItem.op o) ∧
        MProg.epochOf p k = MProg.epochOf p b ∧ (o.fp ((MProg.lockAt p st₀ k).waves u)).ldsW a
    · obtain ⟨k, o, u, hk, hke, hwr⟩ := hW
      have h := hInv.lds a u (by
        intro k' o' u' hk' hke' hne hwr'
        rw [hb u] at hke'
        exact (hDrf k k' o o' u u' hk hk' (hke.trans hke'.symm) (Ne.symm hne)).1 a hwr
          (Or.inr hwr'))
      rw [hb u] at h
      exact h
    · have h := hInv.lds a ⟨0, hNW⟩ (by
        intro k' o' u' hk' hke' _ hwr'
        rw [hb] at hke'
        exact hW ⟨k', o', u', hk', hke', hwr'⟩)
      rw [hb] at h
      exact h
  · rw [hInv.kernarg, MProg.lockAt_kernarg]
  · funext w
    rw [hInv.waves w, hb w]

omit [OpLean.Lang.HwFp] in
/-- A wave executing its current operation preserves the invariant. -/
theorem LockInv.waveStep {NW W : Nat} {p : MProg W} {st₀ wg : BvWorkgroupState NW W}
    {pcs : Fin NW → Nat} (hDrf : DrfAlongLockstep p st₀) (hInv : LockInv p st₀ wg pcs)
    {w : Fin NW} {o : WaveOp W} (hk : p[pcs w]? = some (.op o)) (hoLoc : o.Local) :
    LockInv p st₀ (applyWaveResult wg w (o.step (waveView wg w)))
      (updatePc pcs w (pcs w + 1)) := by
  obtain ⟨_, hSW, hSLW, hSLF, hSHW, hSHF⟩ := MProg.lockAt_succ_op_of_drf p st₀ hDrf hk hoLoc
  have hEp : MProg.epochOf p (pcs w + 1) = MProg.epochOf p (pcs w) := MProg.epochOf_succ_op p hk
  -- the acting wave's view agrees with its lock-step view wherever it looks
  have hPriv : privOfWaveState (waveView wg w) =
      privOfWaveState (waveView (MProg.lockAt p st₀ (pcs w)) w) := hInv.waves w
  have hKern : (waveView wg w).kernarg = (waveView (MProg.lockAt p st₀ (pcs w)) w).kernarg := by
    show wg.kernarg = (MProg.lockAt p st₀ (pcs w)).kernarg
    rw [hInv.kernarg, MProg.lockAt_kernarg]
  have hfp : o.fp (privOfWaveState (waveView wg w)) =
      o.fp ((MProg.lockAt p st₀ (pcs w)).waves w) := by
    rw [hPriv]; rfl
  have hRdL : ∀ a, (o.fp (privOfWaveState (waveView wg w))).ldsR a →
      (waveView wg w).lds a = (waveView (MProg.lockAt p st₀ (pcs w)) w).lds a := by
    intro a ha
    rw [hfp] at ha
    exact hInv.lds a w (fun k' o' u hk' hke hne hwr =>
      (hDrf k' (pcs w) o' o u w hk' hk hke hne).1 a hwr (Or.inl ha))
  have hRdH : ∀ a, (o.fp (privOfWaveState (waveView wg w))).hbmR a →
      (waveView wg w).hbm a = (waveView (MProg.lockAt p st₀ (pcs w)) w).hbm a := by
    intro a ha
    rw [hfp] at ha
    exact hInv.hbm a w (fun k' o' u hk' hke hne hwr =>
      (hDrf k' (pcs w) o' o u w hk' hk hke hne).2 a hwr (Or.inl ha))
  obtain ⟨hStepPriv, hStepL, hStepH⟩ := hoLoc.dep _ _ hPriv hKern hRdL hRdH
  have hFrL : ∀ a, ¬ (o.fp ((MProg.lockAt p st₀ (pcs w)).waves w)).ldsW a →
      (o.step (waveView wg w)).lds a = wg.lds a := by
    intro a ha
    exact hoLoc.lds_frame (waveView wg w) a (by rw [hfp]; exact ha)
  have hFrH : ∀ a, ¬ (o.fp ((MProg.lockAt p st₀ (pcs w)).waves w)).hbmW a →
      (o.step (waveView wg w)).hbm a = wg.hbm a := by
    intro a ha
    exact hoLoc.hbm_frame (waveView wg w) a (by rw [hfp]; exact ha)
  have hEpAll : ∀ x, MProg.epochOf p (updatePc pcs w (pcs w + 1) x) = MProg.epochOf p (pcs w) := by
    intro x
    by_cases hx : x = w
    · rw [hx, updatePc_self, hEp]
    · rw [updatePc_ne _ _ hx]
      exact hInv.epoch x w
  refine ⟨?_, hInv.kernarg, ?_, ?_, ?_⟩
  · intro u v
    rw [hEpAll u, hEpAll v]
  · intro u
    by_cases hu : u = w
    · rw [hu, updatePc_self, applyWaveResult_waves_same, hSW w]
      exact hStepPriv
    · rw [updatePc_ne _ _ hu, applyWaveResult_waves_ne _ _ hu]
      exact hInv.waves u
  · intro a u hP
    show (o.step (waveView wg w)).lds a = _
    by_cases hu : u = w
    · have hP' : ∀ k' o' u', p[k']? = some (MItem.op o') →
          MProg.epochOf p k' = MProg.epochOf p (pcs w) → u' ≠ w →
          ¬ (o'.fp ((MProg.lockAt p st₀ k').waves u')).ldsW a := by
        intro k' o' u' hk' hke hne
        exact hP k' o' u' hk' (by rw [hEpAll u]; exact hke) (by rw [hu]; exact hne)
      rw [hu, updatePc_self]
      by_cases hwr : (o.fp ((MProg.lockAt p st₀ (pcs w)).waves w)).ldsW a
      · rw [hSLW w a hwr]
        exact hStepL a (by rw [hfp]; exact hwr)
      · have hno : ∀ u', ¬ (o.fp ((MProg.lockAt p st₀ (pcs w)).waves u')).ldsW a := by
          intro u'
          by_cases hu' : u' = w
          · rw [hu']; exact hwr
          · exact hP' (pcs w) o u' hk rfl hu'
        rw [hFrL a hwr, hSLF a hno]
        exact hInv.lds a w hP'
    · have hP' : ∀ k' o' u', p[k']? = some (MItem.op o') →
          MProg.epochOf p k' = MProg.epochOf p (pcs u) → u' ≠ u →
          ¬ (o'.fp ((MProg.lockAt p st₀ k').waves u')).ldsW a := by
        intro k' o' u' hk' hke hne
        exact hP k' o' u' hk' (by rw [updatePc_ne _ _ hu]; exact hke) hne
      have hnw : ¬ (o.fp ((MProg.lockAt p st₀ (pcs w)).waves w)).ldsW a :=
        hP' (pcs w) o w hk (hInv.epoch w u) (Ne.symm hu)
      rw [updatePc_ne _ _ hu, hFrL a hnw]
      exact hInv.lds a u hP'
  · intro a u hP
    show (o.step (waveView wg w)).hbm a = _
    by_cases hu : u = w
    · have hP' : ∀ k' o' u', p[k']? = some (MItem.op o') →
          MProg.epochOf p k' = MProg.epochOf p (pcs w) → u' ≠ w →
          ¬ (o'.fp ((MProg.lockAt p st₀ k').waves u')).hbmW a := by
        intro k' o' u' hk' hke hne
        exact hP k' o' u' hk' (by rw [hEpAll u]; exact hke) (by rw [hu]; exact hne)
      rw [hu, updatePc_self]
      by_cases hwr : (o.fp ((MProg.lockAt p st₀ (pcs w)).waves w)).hbmW a
      · rw [hSHW w a hwr]
        exact hStepH a (by rw [hfp]; exact hwr)
      · have hno : ∀ u', ¬ (o.fp ((MProg.lockAt p st₀ (pcs w)).waves u')).hbmW a := by
          intro u'
          by_cases hu' : u' = w
          · rw [hu']; exact hwr
          · exact hP' (pcs w) o u' hk rfl hu'
        rw [hFrH a hwr, hSHF a hno]
        exact hInv.hbm a w hP'
    · have hP' : ∀ k' o' u', p[k']? = some (MItem.op o') →
          MProg.epochOf p k' = MProg.epochOf p (pcs u) → u' ≠ u →
          ¬ (o'.fp ((MProg.lockAt p st₀ k').waves u')).hbmW a := by
        intro k' o' u' hk' hke hne
        exact hP k' o' u' hk' (by rw [updatePc_ne _ _ hu]; exact hke) hne
      have hnw : ¬ (o.fp ((MProg.lockAt p st₀ (pcs w)).waves w)).hbmW a :=
        hP' (pcs w) o w hk (hInv.epoch w u) (Ne.symm hu)
      rw [updatePc_ne _ _ hu, hFrH a hnw]
      exact hInv.hbm a u hP'

omit [OpLean.Lang.HwFp] in
/-- Passing a barrier preserves the invariant. -/
theorem LockInv.barrierStep {NW W : Nat} {p : MProg W} {st₀ wg : BvWorkgroupState NW W}
    {pcs : Fin NW → Nat} (hNW : 0 < NW) (hDrf : DrfAlongLockstep p st₀)
    (hInv : LockInv p st₀ wg pcs) {b : Nat} (hk : p[b]? = some .barrier)
    (hAll : ∀ w, pcs w = b) : LockInv p st₀ wg (fun _ : Fin NW => b + 1) := by
  have hEq : wg = MProg.lockAt p st₀ (b + 1) := by
    rw [MProg.lockAt_succ_barrier p st₀ hk]
    exact hInv.eq_lockAt hNW hDrf hAll
  exact
    { epoch := fun _ _ => rfl
      kernarg := hInv.kernarg
      waves := fun w => by rw [← hEq]
      lds := fun a _ _ => by rw [← hEq]
      hbm := fun a _ _ => by rw [← hEq] }

end LockInvSec


/-! ## 6. The all-waves flush along the events -/

section FlushEventsAll

variable {NW W : Nat}

theorem applyInstr_nonMem {arch : String} {F : Cdna3Instr} (hF : hwQueue? arch F = none)
    (w : Fin NW) (Y : BvWorkgroupState NW W) :
    applyInstr w F Y =
      { Y with waves := updWave Y.waves w (privOfWaveState (execBvInstr F (waveView Y w))) } := by
  have hm := execBvInstr_mem_of_hwQueue_none hF (waveView Y w)
  exact BvWorkgroupState.ext_fields hm.1 hm.2.1 rfl rfl

theorem execBvInstr_priv_nonMem {arch : String} {F : Cdna3Instr} (hF : hwQueue? arch F = none)
    {v₁ v₂ : BvWaveState W} (hp : privOfWaveState v₁ = privOfWaveState v₂)
    (hk : v₁.kernarg = v₂.kernarg) :
    privOfWaveState (execBvInstr F v₁) = privOfWaveState (execBvInstr F v₂) := by
  have hfp := (execBvInstr_mem_of_hwQueue_none hF v₁).2.2
  exact ((instrOp_local (W := W) F).dep v₁ v₂ hp hk
    (fun a h => by simp [instrOp, hfp, MemFp.empty] at h)
    (fun a h => by simp [instrOp, hfp, MemFp.empty] at h)).1

theorem flushStep_applyInstr_ne {arch : String} {F : Cdna3Instr} (hF : hwQueue? arch F = none)
    {u w : Fin NW} (hu : u ≠ w) (Y : BvWorkgroupState NW W) (e : InflightOp W) :
    flushStep u (applyInstr w F Y) e = applyInstr w F (flushStep u Y e) := by
  have h : privOfWaveState (execBvInstr F (waveView (flushStep u Y e) w)) =
      privOfWaveState (execBvInstr F (waveView Y w)) :=
    execBvInstr_priv_nonMem hF
      (by rw [privOfWaveState_waveView, privOfWaveState_waveView,
        flushStep_waves_ne (Ne.symm hu)])
      (flushStep_kernarg u Y e)
  rw [applyInstr_nonMem hF, applyInstr_nonMem hF, flushStep_setWave_ne hu, h]

theorem flushAux_applyInstr_ne {arch : String} {F : Cdna3Instr} (hF : hwQueue? arch F = none)
    {u w : Fin NW} (hu : u ≠ w) (L : List (InflightOp W)) (Y : BvWorkgroupState NW W) :
    flushAux u (applyInstr w F Y) L = applyInstr w F (flushAux u Y L) :=
  flushAux_comm u (applyInstr w F) (fun _ _ => True) L Y (fun _ _ _ _ => trivial)
    (fun Z x _ _ => flushStep_applyInstr_ne hF hu Z x)

theorem flushL_applyInstr {arch : String} {F : Cdna3Instr} (hF : hwQueue? arch F = none)
    {w : Fin NW} (p : Fin NW → List (InflightOp W)) :
    ∀ (ws : List (Fin NW)) (Y : BvWorkgroupState NW W), w ∉ ws →
      flushL ws (applyInstr w F Y) p = applyInstr w F (flushL ws Y p)
  | [], _, _ => rfl
  | v :: ws, Y, h => by
      rw [flushL_cons, flushAux_applyInstr_ne hF (by rintro rfl; exact h List.mem_cons_self) (p v) Y,
        flushL_applyInstr hF p ws _ (fun h' => h (List.mem_cons_of_mem _ h')), flushL_cons]

theorem flushAll_split (s : InflightState NW W) {w : Fin NW} {a b : List (Fin NW)}
    (hs : List.finRange NW = a ++ w :: b) :
    flushAll s = flushL b (flushAux w (flushL a s.wg s.pend) (s.pend w)) s.pend := by
  unfold flushAll; rw [hs, flushL_append, flushL_cons]

omit [OpLean.Lang.HwFp] in
theorem finRange_nodup_split {w : Fin NW} {a b : List (Fin NW)}
    (hs : List.finRange NW = a ++ w :: b) : w ∉ a ∧ w ∉ b ∧ (a ++ w :: b).Nodup := by
  have hnd : (a ++ w :: b).Nodup := hs ▸ List.nodup_finRange NW
  have hnd' := List.nodup_append.1 hnd
  exact ⟨fun h => hnd'.2.2 w h w List.mem_cons_self rfl, (List.nodup_cons.1 hnd'.2.1).1, hnd⟩

omit [OpLean.Lang.HwFp] in
theorem mem_ab_ne {w : Fin NW} {a b : List (Fin NW)} (hwa : w ∉ a) (hwb : w ∉ b) {u : Fin NW}
    (hu : u ∈ a ++ b) : u ≠ w := by
  rintro rfl
  rcases List.mem_append.1 hu with h | h
  · exact hwa h
  · exact hwb h

theorem flushAll_kernarg (s : InflightState NW W) : (flushAll s).kernarg = s.wg.kernarg :=
  flushL_kernarg _ _ _

theorem flushAll_regsAgree {arch : String} (s : InflightState NW W) (w : Fin NW)
    (hok : ∀ e ∈ s.pend w, EntryOk arch e) {regs : List Nat}
    (hd : ∀ e ∈ s.pend w, RegDisj (instrWriteRegs arch e.ins) regs) :
    RegsAgree regs ((flushAll s).waves w) (s.wg.waves w) := by
  obtain ⟨a, b, hs⟩ := finRange_split w
  obtain ⟨hwa, hwb, -⟩ := finRange_nodup_split hs
  rw [flushAll_split s hs, flushL_waves_ne _ b _ hwb]
  have := flushAux_regsAgree w (s.pend w) (flushL a s.wg s.pend) hok hd
  rwa [flushL_waves_ne _ a _ hwa] at this

theorem flushAll_scc (s : InflightState NW W) (w : Fin NW) :
    ((flushAll s).waves w).scc = (s.wg.waves w).scc := by
  obtain ⟨a, b, hs⟩ := finRange_split w
  obtain ⟨hwa, hwb, -⟩ := finRange_nodup_split hs
  rw [flushAll_split s hs, flushL_waves_ne _ b _ hwb, flushAux_scc, flushL_waves_ne _ a _ hwa]

/-- **Exec** on the all-waves flush. -/
theorem flushAll_exec {arch : String} {F : Cdna3Instr} (hF : hwQueue? arch F = none)
    (hwfF : instrInflightWf arch F = true) {s s' : InflightState NW W} {w : Fin NW}
    (hwg : s'.wg = applyInstr w F s.wg) (hp : s'.pend = s.pend)
    (hok : ∀ e ∈ s.pend w, EntryOk arch e)
    (hd : ∀ e ∈ s.pend w, RegDisj (instrWriteRegs arch e.ins) (instrReadRegs arch F) ∧
      RegDisj (instrWriteRegs arch e.ins) (instrWriteRegs arch F) ∧
      (readsRegsAtPerform e.ins = true →
        RegDisj (instrWriteRegs arch F) (instrReadRegs arch e.ins))) :
    flushAll s' = applyInstr w F (flushAll s) := by
  obtain ⟨a, b, hs⟩ := finRange_split w
  obtain ⟨hwa, hwb, -⟩ := finRange_nodup_split hs
  rw [flushAll_split s' hs, flushAll_split s hs, hwg, hp, flushL_applyInstr hF _ a _ hwa,
    flushAux_applyInstr w hF hwfF (s.pend w) hok hd, flushL_applyInstr hF _ b _ hwb]

/-- **Issue** on the all-waves flush: the new entry is flushed last. -/
theorem flushAll_issue {arch : String} {s s' : InflightState NW W} {w : Fin NW}
    {x : InflightOp W} (hwg : s'.wg = s.wg) (hp : s'.pend = updWave s.pend w (s.pend w ++ [x]))
    (hok : PendOk arch s.pend) (hok' : PendOk arch s'.pend) (hnc : PendNC s.wg s.pend)
    (hnc' : PendNC s'.wg s'.pend) : flushAll s' = flushStep w (flushAll s) x := by
  obtain ⟨a, b, hs⟩ := finRange_split w
  obtain ⟨hwa, hwb, hnd⟩ := finRange_nodup_split hs
  have hab : ∀ u ∈ a ++ b, s'.pend u = s.pend u := fun u hu => by
    rw [hp, updWave_ne _ _ (mem_ab_ne hwa hwb hu)]
  unfold flushAll
  rw [hs, flushL_back hok' hnc' hnd, flushL_back hok hnc hnd, hwg, flushL_congr _ _ hab, hp,
    updWave_self, flushAux_append, flushAux_cons, flushAux_nil]

/-- Steps that leave the flush of the acting wave unchanged leave the all-waves flush unchanged
(the acting wave is flushed first). -/
theorem flushAll_front_eq {arch : String} {s s' : InflightState NW W} {w : Fin NW}
    (hp : ∀ u, u ≠ w → s'.pend u = s.pend u)
    (hw : flushAux w s'.wg (s'.pend w) = flushAux w s.wg (s.pend w))
    (hok : PendOk arch s.pend) (hok' : PendOk arch s'.pend) (hnc : PendNC s.wg s.pend)
    (hnc' : PendNC s'.wg s'.pend) : flushAll s' = flushAll s := by
  obtain ⟨a, b, hs⟩ := finRange_split w
  obtain ⟨hwa, hwb, hnd⟩ := finRange_nodup_split hs
  have hab : ∀ u ∈ a ++ b, s'.pend u = s.pend u := fun u hu => hp u (mem_ab_ne hwa hwb hu)
  unfold flushAll
  rw [hs, flushL_front hok' hnc' hnd, flushL_front hok hnc hnd, hw, flushL_congr _ _ hab]

/-! ### Scalar registers of a flush depend on no memory -/

omit [OpLean.Lang.HwFp] in
theorem instrCtrlPure_of_hwQueue {arch : String} {ins : Cdna3Instr} {q : MemQueue}
    (hq : hwQueue? arch ins = some q) (hwf : instrInflightWf arch ins = true) :
    instrCtrlPure ins = true := by
  cases ins <;> simp_all [hwQueue?, instrInflightWf, instrCtrlPure, GRegSpan.vecWf]

theorem resAt_sgprs {arch : String} {e : InflightOp W} (he : EntryOk arch e)
    {Y₁ Y₂ : BvWorkgroupState NW W} {c₁ c₂ : BvWavePriv W} (hk : Y₁.kernarg = Y₂.kernarg)
    (hc : c₁.sgprs = c₂.sgprs) (hs : c₁.scc = c₂.scc) :
    (e.resAt Y₁ c₁).sgprs = (e.resAt Y₂ c₂).sgprs := by
  unfold InflightOp.resAt
  cases e.result with
  | some v => rfl
  | none =>
    have hop : (e.operandRegs c₁).sgprs = (e.operandRegs c₂).sgprs ∧
        (e.operandRegs c₁).scc = (e.operandRegs c₂).scc := by
      unfold InflightOp.operandRegs
      split
      · exact ⟨hc, hs⟩
      · exact ⟨rfl, rfl⟩
    exact (execBvInstr_ctrl_of_pure (instrCtrlPure_of_hwQueue he.queue he.wf)
      (v₁ := wgViewWith Y₁ (e.operandRegs c₁)) (v₂ := wgViewWith Y₂ (e.operandRegs c₂))
      hop.1 hop.2 hk).1

/-- The scalar registers after flushing a wave depend only on its scalar registers, its condition
flag and the kernel arguments (not on memory or vector registers). -/
theorem flushAux_sgprs_congr {arch : String} (u : Fin NW) :
    ∀ (L : List (InflightOp W)) (Y₁ Y₂ : BvWorkgroupState NW W), (∀ e ∈ L, EntryOk arch e) →
    (Y₁.waves u).sgprs = (Y₂.waves u).sgprs → (Y₁.waves u).scc = (Y₂.waves u).scc →
    Y₁.kernarg = Y₂.kernarg →
    ((flushAux u Y₁ L).waves u).sgprs = ((flushAux u Y₂ L).waves u).sgprs
  | [], _, _, _, hs, _, _ => hs
  | e :: L, Y₁, Y₂, hok, hs, hc, hk => by
      have he := hok e List.mem_cons_self
      refine flushAux_sgprs_congr u L _ _ (fun x hx => hok x (List.mem_cons_of_mem _ hx)) ?_ ?_
        (by rw [flushStep_kernarg, flushStep_kernarg, hk])
      · rw [flushStep_waves, flushStep_waves, updWave_self, updWave_self]
        funext r
        rw [retireRegs_sgprs he.queue he.wf, retireRegs_sgprs he.queue he.wf,
          resAt_sgprs he hk hs hc, hs]
      · rw [flushStep_waves, flushStep_waves, updWave_self, updWave_self, retireRegs_scc,
          retireRegs_scc, hc]

end FlushEventsAll

/-! ## 7. The control pass: an in-flight run follows the lock-step walk -/

section Control

variable {NW W : Nat}

/-- An immediate state `c` shadowing the control of an in-flight state `s`: same positions,
kernel arguments, and per wave the scalar registers of the flushed wave and the condition flag. -/
structure CInv (prog : Cdna3Program) (s : InflightState NW W) (c : CfgAsyncState NW W) : Prop where
  wave : ∀ u, WaveInvU prog s u
  pos : c.pos = s.pos
  ker : c.wg.kernarg = s.wg.kernarg
  sg : ∀ u, (c.wg.waves u).sgprs = ((flushAux u s.wg (s.pend u)).waves u).sgprs
  sc : ∀ u, (c.wg.waves u).scc = (s.wg.waves u).scc

theorem flushAux_sgprs_frame {arch : String} {s s' : InflightState NW W} {u : Fin NW}
    (hok : ∀ e ∈ s.pend u, EntryOk arch e) (hw : s'.wg.waves u = s.wg.waves u)
    (hk : s'.wg.kernarg = s.wg.kernarg) (hp : s'.pend u = s.pend u) :
    ((flushAux u s'.wg (s'.pend u)).waves u).sgprs = ((flushAux u s.wg (s.pend u)).waves u).sgprs := by
  rw [hp]
  exact flushAux_sgprs_congr u _ _ _ hok (by rw [hw]) (by rw [hw]) hk

theorem cstep {prog : Cdna3Program} (hsafe : CfgSafe prog.toSbCfg)
    (hwf : progInflightWf prog = true)
    (hC : prog.ctrlPure = true) {s s' : InflightState NW W} {c : CfgAsyncState NW W}
    (hI : CInv prog s c) (hst : InflightStep prog s s') :
    ∃ c', CInv prog s' c' ∧ (c' = c ∨ CfgAsyncStep prog c c') := by
  have hwave' := step_waveInvU hsafe hwf hI.wave hst
  have hcpos : ∀ w, c.pos w = s.pos w := fun w => by rw [hI.pos]
  cases hst with
  | exec w p ins hpos hi hq hsync =>
    obtain ⟨Q, hsb, hE⟩ := (hI.wave w).sb p hpos
    have hwfi := (instr_wf_of_cfgInstrAt hwf hi).1
    have hd := nonMem_disj hE (hI.wave w).ok hq hsync (sbAt_safe hsafe hsb hi)
    have hP := cfgInstrAt_ctrlPure hi hC
    have hne : ins ≠ .sBarrier := by rintro rfl; simp [isSyncInstr] at hsync
    -- control purity against the flushed wave
    have hpure := execBvInstr_ctrl_of_pure hP (v₁ := waveView c.wg w)
      (v₂ := waveView (flushAux w s.wg (s.pend w)) w) (hI.sg w)
      (by simp only [waveView_scc]; rw [hI.sc w, flushAux_scc])
      (by simp only [waveView_kernarg]; rw [hI.ker, flushAux_kernarg])
    have hscc := exec_scc_flushAux w hq hwfi (s.pend w) (hI.wave w).ok (fun e he => (hd e he).1) s.wg
    have hsc : (execBvInstr ins (waveView c.wg w)).scc = (execBvInstr ins (waveView s.wg w)).scc :=
      hpure.2.trans hscc
    refine ⟨_, ⟨hwave', ?_, ?_, fun u => ?_, fun u => ?_⟩,
      Or.inr (CfgAsyncStep.wave c w p ins (by rw [hcpos]; exact hpos) hi hne)⟩
    · funext u
      show (if u = w then cfgSucc p ins (execBvInstr ins (waveView c.wg w)).scc else c.pos u) =
        updWave s.pos w (cfgSucc p ins (execBvInstr ins (waveView s.wg w)).scc) u
      by_cases hu : u = w
      · subst hu; rw [ite_pos' rfl, updWave_self, hsc]
      · rw [ite_neg' hu, updWave_ne _ _ hu, hcpos]
    · show (applyWaveResult c.wg w _).kernarg = (applyWaveResult s.wg w _).kernarg
      simp only [applyWaveResult_kernarg]; exact hI.ker
    · by_cases hu : u = w
      · subst hu
        show ((applyWaveResult c.wg u (execBvInstr ins (waveView c.wg u))).waves u).sgprs =
          ((flushAux u (applyInstr u ins s.wg) (s.pend u)).waves u).sgprs
        rw [applyWaveResult_waves_same, flushAux_applyInstr u hq hwfi (s.pend u) (hI.wave u).ok hd]
        simp only [applyInstr, applyWaveResult_waves_same, privOfWaveState_sgprs]
        exact hpure.1
      · show ((applyWaveResult c.wg w _).waves u).sgprs =
          ((flushAux u (applyInstr w ins s.wg) (s.pend u)).waves u).sgprs
        rw [applyWaveResult_waves_ne _ _ hu]
        refine (hI.sg u).trans (flushAux_sgprs_frame (s' := { s with
            wg := applyInstr w ins s.wg }) (hI.wave u).ok ?_ rfl rfl).symm
        exact applyWaveResult_waves_ne _ _ hu
    · by_cases hu : u = w
      · subst hu
        show ((applyWaveResult c.wg u _).waves u).scc = ((applyWaveResult s.wg u _).waves u).scc
        rw [applyWaveResult_waves_same, applyWaveResult_waves_same]
        exact hsc
      · show ((applyWaveResult c.wg w _).waves u).scc = ((applyWaveResult s.wg w _).waves u).scc
        rw [applyWaveResult_waves_ne _ _ hu, applyWaveResult_waves_ne _ _ hu]
        exact hI.sc u
  | issue w p ins q hpos hi hq =>
    obtain ⟨Q, hsb, hE⟩ := (hI.wave w).sb p hpos
    obtain ⟨hwfi, hsli⟩ := instr_wf_of_cfgInstrAt hwf hi
    have hxok : EntryOk prog.arch
        ({ ins := ins, queue := q, issueRegs := s.wg.waves w } : InflightOp W) := ⟨hq, hwfi, hsli⟩
    have hnew := pairOk_new hE (hI.wave w).ok hxok (sbAt_safe hsafe hsb hi)
    have hP := cfgInstrAt_ctrlPure hi hC
    have hne : ins ≠ .sBarrier := by rintro rfl; simp [hwQueue?] at hq
    have hpure := execBvInstr_ctrl_of_pure hP (v₁ := waveView c.wg w)
      (v₂ := waveView (flushAux w s.wg (s.pend w)) w) (hI.sg w)
      (by simp only [waveView_scc]; rw [hI.sc w, flushAux_scc])
      (by simp only [waveView_kernarg]; rw [hI.ker, flushAux_kernarg])
    have hframe := execBvInstr_scc_frame ins (waveView c.wg w)
      (instrWritesScc_eq_false_of_hwQueue hq)
    have hR : RegsAgree (instrReadRegs prog.arch ins) (s.wg.waves w)
        ((flushAux w s.wg (s.pend w)).waves w) :=
      (flushAux_regsAgree w (s.pend w) s.wg (hI.wave w).ok (fun e he => (hnew e he).wr)).symm'
    have hC' : (s.wg.waves w).scc = ((flushAux w s.wg (s.pend w)).waves w).scc :=
      (flushAux_scc w (s.pend w) s.wg).symm
    refine ⟨_, ⟨hwave', ?_, ?_, fun u => ?_, fun u => ?_⟩,
      Or.inr (CfgAsyncStep.wave c w p ins (by rw [hcpos]; exact hpos) hi hne)⟩
    · funext u
      show (if u = w then cfgSucc p ins (execBvInstr ins (waveView c.wg w)).scc else c.pos u) =
        updWave s.pos w (cfgSucc p ins (s.wg.waves w).scc) u
      by_cases hu : u = w
      · subst hu; rw [ite_pos' rfl, updWave_self, hframe, waveView_scc, hI.sc u]
      · rw [ite_neg' hu, updWave_ne _ _ hu, hcpos]
    · show (applyWaveResult c.wg w _).kernarg = s.wg.kernarg
      simp only [applyWaveResult_kernarg]; exact hI.ker
    · by_cases hu : u = w
      · subst hu
        show ((applyWaveResult c.wg u (execBvInstr ins (waveView c.wg u))).waves u).sgprs =
          ((flushAux u s.wg (updWave s.pend u (s.pend u ++
            [{ ins := ins, queue := q, issueRegs := s.wg.waves u }]) u)).waves u).sgprs
        rw [applyWaveResult_waves_same, updWave_self, flushAux_append, flushAux_cons, flushAux_nil,
          flushStep_issue hq hwfi u _ (s.wg.waves u) hR hC', applyWaveResult_waves_same]
        exact hpure.1
      · show ((applyWaveResult c.wg w _).waves u).sgprs =
          ((flushAux u s.wg (updWave s.pend w _ u)).waves u).sgprs
        rw [applyWaveResult_waves_ne _ _ hu, updWave_ne _ _ hu]
        exact hI.sg u
    · by_cases hu : u = w
      · subst hu
        show ((applyWaveResult c.wg u _).waves u).scc = (s.wg.waves u).scc
        rw [applyWaveResult_waves_same, privOfWaveState_scc, hframe, waveView_scc]
        exact hI.sc u
      · show ((applyWaveResult c.wg w _).waves u).scc = (s.wg.waves u).scc
        rw [applyWaveResult_waves_ne _ _ hu]
        exact hI.sc u
  | waitcnt w p vm lgkm hpos hi hvm hlg =>
    have h := CfgAsyncStep.wave c w p _ (by rw [hcpos]; exact hpos) hi (by simp)
    rw [show execBvInstr (Cdna3Instr.sWaitcnt vm lgkm) (waveView c.wg w) = waveView c.wg w from rfl,
      applyWaveResult_waveView'] at h
    refine ⟨_, ?_, Or.inr h⟩
    refine ⟨hwave', ?_, hI.ker, hI.sg, hI.sc⟩
    funext u
    show (if u = w then cfgSucc p (.sWaitcnt vm lgkm) (waveView c.wg w).scc else c.pos u) =
      updWave s.pos w (some (p.1, p.2 + 1)) u
    by_cases hu : u = w
    · subst hu; rw [ite_pos' rfl, updWave_self]; rfl
    · rw [ite_neg' hu, updWave_ne _ _ hu, hcpos]
  | waitVs w p k hpos hi hvs =>
    have h := CfgAsyncStep.wave c w p _ (by rw [hcpos]; exact hpos) hi (by simp)
    rw [show execBvInstr (Cdna3Instr.sWaitcntVscnt k) (waveView c.wg w) = waveView c.wg w from rfl,
      applyWaveResult_waveView'] at h
    refine ⟨_, ?_, Or.inr h⟩
    refine ⟨hwave', ?_, hI.ker, hI.sg, hI.sc⟩
    funext u
    show (if u = w then cfgSucc p (.sWaitcntVscnt k) (waveView c.wg w).scc else c.pos u) =
      updWave s.pos w (some (p.1, p.2 + 1)) u
    by_cases hu : u = w
    · subst hu; rw [ite_pos' rfl, updWave_self]; rfl
    · rw [ite_neg' hu, updWave_ne _ _ hu, hcpos]
  | perform w i e hget hpo =>
    refine ⟨c, ⟨hwave', hI.pos, hI.ker, fun u => ?_, hI.sc⟩, Or.inl rfl⟩
    by_cases hu : u = w
    · subst hu
      show _ = ((flushAux u { s.wg with hbm := _, lds := _ } (updWave s.pend u _ u)).waves u).sgprs
      rw [updWave_self, perform_flush_eq (hI.wave u) hget hpo]
      exact hI.sg u
    · refine (hI.sg u).trans (flushAux_sgprs_frame (s' := { s with
          wg := { s.wg with hbm := (e.perform s.wg (s.wg.waves w)).hbm,
                            lds := (e.perform s.wg (s.wg.waves w)).lds }
          pend := updWave s.pend w
            ((s.pend w).set i { e with result := some (e.perform s.wg (s.wg.waves w)) }) })
        (hI.wave u).ok rfl rfl (updWave_ne _ _ hu)).symm
  | retire w i e v hget hres hro =>
    refine ⟨c, ⟨hwave', hI.pos, hI.ker, fun u => ?_, fun u => ?_⟩, Or.inl rfl⟩
    · by_cases hu : u = w
      · subst hu
        show _ = ((flushAux u (retireAt u e.ins v s.wg) (updWave s.pend u _ u)).waves u).sgprs
        rw [updWave_self, retire_flush_eq (hI.wave u) hget hres hro]
        exact hI.sg u
      · refine (hI.sg u).trans (flushAux_sgprs_frame (s' := { s with
            wg := retireAt w e.ins v s.wg
            pend := updWave s.pend w ((s.pend w).eraseIdx i) })
          (hI.wave u).ok (updWave_ne _ _ hu) rfl (updWave_ne _ _ hu)).symm
    · by_cases hu : u = w
      · subst hu
        show _ = (updWave s.wg.waves u (retireRegs e.ins (s.wg.waves u) v) u).scc
        rw [updWave_self, retireRegs_scc]
        exact hI.sc u
      · show _ = (updWave s.wg.waves w _ u).scc
        rw [updWave_ne _ _ hu]
        exact hI.sc u
  | fallOff w p hpos hi =>
    refine ⟨_, ?_, Or.inr (CfgAsyncStep.fallOff c w p (by rw [hcpos]; exact hpos) hi)⟩
    refine ⟨hwave', ?_, hI.ker, hI.sg, hI.sc⟩
    funext u
    show (if u = w then none else c.pos u) = updWave s.pos w none u
    by_cases hu : u = w
    · subst hu; rw [ite_pos' rfl, updWave_self]
    · rw [ite_neg' hu, updWave_ne _ _ hu, hcpos]
  | barrier hbar hexist =>
    refine ⟨_, ?_, Or.inr (CfgAsyncStep.barrier c
      (fun w p hp => hbar w p (by rw [← hcpos]; exact hp))
      (let ⟨w₁, hw₁⟩ := hexist; ⟨w₁, by rw [hcpos]; exact hw₁⟩))⟩
    exact ⟨hwave', by funext w; dsimp only; rw [hcpos], hI.ker, hI.sg, hI.sc⟩

theorem cexec {prog : Cdna3Program} (hsafe : CfgSafe prog.toSbCfg)
    (hwf : progInflightWf prog = true)
    (hC : prog.ctrlPure = true) {s t : InflightState NW W} (h : InflightExec prog s t) :
    ∀ c, CInv prog s c → ∃ c', CInv prog t c' ∧ CfgAsyncExec prog c c' := by
  induction h with
  | refl => exact fun c hc => ⟨c, hc, CfgAsyncExec.refl _⟩
  | step hst _ ih =>
    intro c hc
    obtain ⟨c₁, hc₁, h₁⟩ := cstep hsafe hwf hC hc hst
    obtain ⟨c₂, hc₂, h₂⟩ := ih c₁ hc₁
    rcases h₁ with rfl | h₁
    · exact ⟨c₂, hc₂, h₂⟩
    · exact ⟨c₂, hc₂, CfgAsyncExec.step h₁ h₂⟩

/-- **Control.** Every complete in-flight run has a shadow complete immediate run with the same
control flow; hence (`cfgAsyncRun_lockWalk`) the lock-step walk from `(0, 0)` is finite. -/
theorem inflightRun_lockWalk {prog : Cdna3Program} (hNW : 0 < NW) (hC : prog.ctrlPure = true)
    (hsafe : CfgSafe prog.toSbCfg) (hwf : progInflightWf prog = true)
    {st₀ stF : BvWorkgroupState NW W}
    (hU : ∀ w w' : Fin NW, (st₀.waves w).sgprs = (st₀.waves w').sgprs ∧
      (st₀.waves w).scc = (st₀.waves w').scc)
    (hrun : InflightRun prog st₀ stF) :
    ∃ σ : List Cdna3Instr, LockWalk prog (some (0, 0)) st₀ σ := by
  have hI : CInv prog ⟨st₀, fun _ => some (0, 0), fun _ => []⟩ ⟨st₀, fun _ => some (0, 0)⟩ :=
    ⟨waveInvU_init prog st₀, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
  obtain ⟨c', hc', hex⟩ := cexec hsafe hwf hC hrun _ hI
  have hpos : c'.pos = fun _ => none := hc'.pos
  obtain ⟨wg', pos'⟩ := c'
  simp only at hpos
  subst hpos
  obtain ⟨σ, hσ, -⟩ := cfgAsyncRun_lockWalk hNW prog hC hU hex
  exact ⟨σ, hσ⟩

end Control


/-! ## 8. The memory pass: under race freedom the run ends in the lock-step state -/

section Memory

variable {NW W : Nat}

/-- Tag part of the memory invariant: wave `u` has executed the first `n u` instructions of the
walk `σ`; every in-flight entry of `u` is tagged by its index in `σ` (`T u`), its footprint is the
one of the lock-step run at that index, and the tags embed into the bookkeeping `tq` before
`n u`. -/
structure TagInv (prog : Cdna3Program) (σ : List Cdna3Instr) (st₀ : BvWorkgroupState NW W)
    (s : InflightState NW W) (n : Fin NW → Nat) (T : Fin NW → List (Nat × InflightOp W)) :
    Prop where
  len : ∀ u, n u ≤ σ.length
  ep : ∀ u v, instrEpochOf σ (n u) = instrEpochOf σ (n v)
  snd : ∀ u, (T u).map Prod.snd = s.pend u
  tag : ∀ u, ∀ ke ∈ T u, ke.1 < n u ∧ σ[ke.1]? = some ke.2.ins ∧
    (ke.2.result = none → ke.2.fp (s.wg.waves u) =
      instrFp ke.2.ins ((MProg.lockAt (σ.map (cfgItem (W := W))) st₀ ke.1).waves u))
  emb : ∀ u, TagEmbed (tq prog.arch σ (n u)) (T u)

/-- **Race freedom of the in-flight entries.** Every pending entry is still in its flight
interval, all waves are in the same epoch, so `DrfInflightAlongLockstep` separates the unperformed
entries of different waves. -/
theorem pendNC_of_tagInv {prog : Cdna3Program} {σ : List Cdna3Instr}
    {st₀ : BvWorkgroupState NW W} {s : InflightState NW W} {n : Fin NW → Nat}
    {T : Fin NW → List (Nat × InflightOp W)} (hdrf : DrfInflightAlongLockstep prog.arch σ st₀)
    (h : TagInv prog σ st₀ s n T) : PendNC s.wg s.pend := by
  intro u v huv x hx y hy hxr hyr
  rw [← h.snd u] at hx
  rw [← h.snd v] at hy
  obtain ⟨⟨k, x'⟩, hkx, rfl⟩ := List.mem_map.1 hx
  obtain ⟨⟨k', y'⟩, hky, rfl⟩ := List.mem_map.1 hy
  obtain ⟨hk, hσk, hfk⟩ := h.tag u _ hkx
  obtain ⟨hk', hσk', hfk'⟩ := h.tag v _ hky
  simp only at hk hσk hfk hk' hσk' hfk' hxr hyr ⊢
  rw [hfk hxr, hfk' hyr]
  have hfe := le_flightEnd_of_hasTag prog.arch σ (h.len u) ((h.emb u).hasTag hkx)
  have hfe' := le_flightEnd_of_hasTag prog.arch σ (h.len v) ((h.emb v).hasTag hky)
  exact hdrf k k' x'.ins y'.ins u v hσk hσk' huv
    (Nat.le_trans (instrEpochOf_mono σ (Nat.le_of_lt hk)) (by rw [h.ep u v]; exact instrEpochOf_mono σ hfe'))
    (Nat.le_trans (instrEpochOf_mono σ (Nat.le_of_lt hk')) (by rw [h.ep v u]; exact instrEpochOf_mono σ hfe))

theorem tagInv_ins {prog : Cdna3Program} {σ : List Cdna3Instr}
    {st₀ : BvWorkgroupState NW W} {s : InflightState NW W} {n : Fin NW → Nat}
    {T : Fin NW → List (Nat × InflightOp W)} (h : TagInv prog σ st₀ s n T) (u : Fin NW) :
    ∀ ke ∈ T u, ∀ te ∈ (tq prog.arch σ (n u)).lgkm, te.idx = ke.1 → te.ins = ke.2.ins := by
  intro ke hke te hte hidx
  have h1 := (tq_entry prog.arch σ (n u) (h.len u) te (by simp [TagQueues.all, hte])).2.1
  have h2 := (h.tag u ke hke).2.1
  rw [hidx, h2] at h1
  exact (Option.some.inj h1).symm

/-- The memory invariant. -/
structure MInv (prog : Cdna3Program) (σ : List Cdna3Instr) (st₀ : BvWorkgroupState NW W)
    (s : InflightState NW W) (n : Fin NW → Nat) (T : Fin NW → List (Nat × InflightOp W)) :
    Prop where
  wave : ∀ u, WaveInvU prog s u
  pos : ∀ u, LockWalk prog (s.pos u) (MProg.lockAt (σ.map (cfgItem (W := W))) st₀ (n u))
    (σ.drop (n u))
  tags : TagInv prog σ st₀ s n T
  lock : LockInv (σ.map (cfgItem (W := W))) st₀ (flushAll s) n

theorem walk_step {prog : Cdna3Program} {p : CfgPos} {L : BvWorkgroupState NW W}
    {l : List Cdna3Instr} {ins : Cdna3Instr} (h : LockWalk prog (some p) L l)
    (hi : cfgInstrAt prog p = some ins) :
    ∃ b rest, l = ins :: rest ∧ (∀ u : Fin NW, ((MProg.lockRun [cfgItem ins] L).waves u).scc = b) ∧
      LockWalk prog (cfgSucc p ins b) (MProg.lockRun [cfgItem ins] L) rest := by
  cases h with
  | fallOff _ _ hn => rw [hn] at hi; cases hi
  | step _ ins' b _ hi' hb hw => rw [hi] at hi'; cases hi'; exact ⟨b, _, rfl, hb, hw⟩

theorem walk_fallOff {prog : Cdna3Program} {p : CfgPos} {L : BvWorkgroupState NW W}
    {l : List Cdna3Instr} (h : LockWalk prog (some p) L l) (hi : cfgInstrAt prog p = none) :
    l = [] := by
  cases h with
  | fallOff => rfl
  | step _ _ _ _ hi' => rw [hi] at hi'; cases hi'

theorem walk_none {prog : Cdna3Program} {L : BvWorkgroupState NW W} {l : List Cdna3Instr}
    (h : LockWalk prog none L l) : l = [] := by
  cases h; rfl

omit [OpLean.Lang.HwFp] in
theorem drop_eq_cons {σ : List Cdna3Instr} {n : Nat} {x : Cdna3Instr} {r : List Cdna3Instr}
    (h : σ.drop n = x :: r) : σ[n]? = some x ∧ σ.drop (n + 1) = r := by
  have hn : n < σ.length := by
    refine Nat.lt_of_not_le fun hc => ?_
    rw [List.drop_eq_nil_of_le hc] at h; cases h
  have h2 := List.drop_eq_getElem_cons hn
  rw [h] at h2
  injection h2 with h3 h4
  exact ⟨by rw [List.getElem?_eq_getElem hn, h3], h4.symm⟩

theorem lockAt_succ_item {σ : List Cdna3Instr} (st₀ : BvWorkgroupState NW W) {n : Nat}
    {ins : Cdna3Instr} (h : σ[n]? = some ins) :
    MProg.lockAt (σ.map (cfgItem (W := W))) st₀ (n + 1) =
      MProg.lockRun [cfgItem ins] (MProg.lockAt (σ.map (cfgItem (W := W))) st₀ n) := by
  rw [MProg.lockAt_succ _ st₀ (x := cfgItem ins) (by rw [List.getElem?_map, h]; rfl)]
  rfl

omit [OpLean.Lang.HwFp] in
theorem ep_update {σ : List Cdna3Instr} {n : Fin NW → Nat}
    (hep : ∀ u v, instrEpochOf σ (n u) = instrEpochOf σ (n v)) {w : Fin NW} {ins : Cdna3Instr}
    (h : σ[n w]? = some ins) (hne : ins ≠ .sBarrier) :
    ∀ u v, instrEpochOf σ (updatePc n w (n w + 1) u) = instrEpochOf σ (updatePc n w (n w + 1) v) := by
  have hs : ∀ u, instrEpochOf σ (updatePc n w (n w + 1) u) = instrEpochOf σ (n u) := by
    intro u
    by_cases hu : u = w
    · subst hu; rw [updatePc_self, instrEpochOf_succ, h]; simp [hne]
    · rw [updatePc_ne _ _ hu]
  intro u v; rw [hs, hs]; exact hep u v

omit [OpLean.Lang.HwFp] in
theorem len_update {σ : List Cdna3Instr} {n : Fin NW → Nat} (hlen : ∀ u, n u ≤ σ.length)
    {w : Fin NW} (hlt : n w < σ.length) : ∀ u, updatePc n w (n w + 1) u ≤ σ.length := by
  intro u
  by_cases hu : u = w
  · subst hu; rw [updatePc_self]; omega
  · rw [updatePc_ne _ _ hu]; exact hlen u

omit [OpLean.Lang.HwFp] in
theorem lt_update {n : Fin NW → Nat} {w u : Fin NW} {k : Nat} (h : k < n u) :
    k < updatePc n w (n w + 1) u := by
  by_cases hu : u = w
  · subst hu; rw [updatePc_self]; omega
  · rw [updatePc_ne _ _ hu]; exact h

theorem flushAll_congr {s s' : InflightState NW W} (hwg : s'.wg = s.wg) (hp : s'.pend = s.pend) :
    flushAll s' = flushAll s := by
  unfold flushAll; rw [hwg, hp]

/-- **Exec.** -/
theorem mstep_exec {prog : Cdna3Program} (hsafe : CfgSafe prog.toSbCfg)
    (hwf : progInflightWf prog = true)
    {σ : List Cdna3Instr} {st₀ : BvWorkgroupState NW W}
    (hdrf : DrfInflightAlongLockstep prog.arch σ st₀)
    {s s' : InflightState NW W} {n : Fin NW → Nat} {T : Fin NW → List (Nat × InflightOp W)}
    (h : MInv prog σ st₀ s n T) (hwave' : ∀ u, WaveInvU prog s' u)
    {w : Fin NW} {p : CfgPos} {ins : Cdna3Instr}
    (hpos : s.pos w = some p) (hi : cfgInstrAt prog p = some ins)
    (hq : hwQueue? prog.arch ins = none) (hsync : isSyncInstr ins = false)
    (hwg : s'.wg = applyInstr w ins s.wg)
    (hpos' : s'.pos = updWave s.pos w (cfgSucc p ins (execBvInstr ins (waveView s.wg w)).scc))
    (hpend : s'.pend = s.pend) :
    MInv prog σ st₀ s' (updatePc n w (n w + 1)) T := by
  have hD := drfAlong_of_drfInflight (W := W) hdrf
  obtain ⟨Q, hsb, hE⟩ := (h.wave w).sb p hpos
  have hwfi := (instr_wf_of_cfgInstrAt hwf hi).1
  have hd := nonMem_disj hE (h.wave w).ok hq hsync (sbAt_safe hsafe hsb hi)
  have hne : ins ≠ .sBarrier := by rintro rfl; simp [isSyncInstr] at hsync
  have hw0 := h.pos w
  rw [hpos] at hw0
  obtain ⟨b, rest, hdrop, hb, hrest⟩ := walk_step hw0 hi
  obtain ⟨hσn, hdrop'⟩ := drop_eq_cons hdrop
  have hlt : n w < σ.length := (List.getElem?_eq_some_iff.1 hσn).1
  have hk : (σ.map (cfgItem (W := W)))[n w]? = some (.op (instrOp ins)) := by
    rw [List.getElem?_map, hσn, Option.map_some, cfgItem_eq_op hne]
  have hflush : flushAll s' = applyInstr w ins (flushAll s) :=
    flushAll_exec hq hwfi hwg hpend (h.wave w).ok hd
  have hL : LockInv (σ.map (cfgItem (W := W))) st₀ (flushAll s') (updatePc n w (n w + 1)) := by
    rw [hflush]; exact h.lock.waveStep hD hk (instrOp_local ins)
  have hscc : (execBvInstr ins (waveView s.wg w)).scc = b := by
    have h1 := hL.waves w
    rw [updatePc_self, lockAt_succ_item st₀ hσn, hflush] at h1
    rw [← hb w, ← h1]
    simp only [applyInstr, applyWaveResult_waves_same, privOfWaveState_scc]
    have hfp := (execBvInstr_mem_of_hwQueue_none hq (waveView (flushAll s) w)).2.2
    have hra : InstrReadAgree prog.arch ins (waveView (flushAll s) w) (waveView s.wg w) :=
      { regs := flushAll_regsAgree s w (h.wave w).ok (fun e he => (hd e he).1)
        scc := flushAll_scc s w
        kernarg := flushAll_kernarg s
        ldsR := fun a h => by rw [hfp] at h; exact h.elim
        hbmR := fun a h => by rw [hfp] at h; exact h.elim }
    exact ((execBvInstr_agree_preserved hwfi (instrWmmaSrcVgpr_of_wf hwfi) hra).2.2.2).symm
  refine ⟨hwave', fun u => ?_, ⟨len_update h.tags.len hlt, ep_update h.tags.ep hσn hne,
    fun u => by rw [hpend]; exact h.tags.snd u, fun u ke hke => ?_, fun u => ?_⟩, hL⟩
  · rw [hpos']
    by_cases hu : u = w
    · subst hu
      rw [updWave_self, updatePc_self, lockAt_succ_item st₀ hσn, hdrop', hscc]
      exact hrest
    · rw [updWave_ne _ _ hu, updatePc_ne _ _ hu]
      exact h.pos u
  · obtain ⟨h1, h2, h3⟩ := h.tags.tag u ke hke
    refine ⟨lt_update h1, h2, fun hr => ?_⟩
    rw [← h3 hr, hwg]
    by_cases hu : u = w
    · subst hu
      have he : ke.2 ∈ s.pend u := by rw [← h.tags.snd u]; exact List.mem_map_of_mem hke
      simp only [applyInstr, applyWaveResult_waves_same]
      exact ke.2.fp_congr ((h.wave u).ok _ he) (fun hr' m hm =>
        execBvInstr_sbRegEq_of_not_mem_writeRegs hwfi _ (fun hm' => (hd _ he).2.2 hr' m hm' hm))
    · simp only [applyInstr, applyWaveResult_waves_ne _ _ hu]
  · by_cases hu : u = w
    · subst hu
      rw [updatePc_self, tq_succ prog.arch σ hlt]
      have : σ[n u] = ins := by
        rw [List.getElem?_eq_getElem hlt] at hσn; exact Option.some.inj hσn
      rw [this, tagStep_of_hwQueue_none hq (by rintro _ _ rfl; simp [isSyncInstr] at hsync)
        (by rintro _ rfl; simp [isSyncInstr] at hsync)]
      exact h.tags.emb u
    · rw [updatePc_ne _ _ hu]; exact h.tags.emb u

/-- **Issue.** -/
theorem mstep_issue {prog : Cdna3Program} (hsafe : CfgSafe prog.toSbCfg)
    (hwf : progInflightWf prog = true)
    {σ : List Cdna3Instr} {st₀ : BvWorkgroupState NW W}
    (hdrf : DrfInflightAlongLockstep prog.arch σ st₀)
    {s s' : InflightState NW W} {n : Fin NW → Nat} {T : Fin NW → List (Nat × InflightOp W)}
    (h : MInv prog σ st₀ s n T) (hwave' : ∀ u, WaveInvU prog s' u)
    {w : Fin NW} {p : CfgPos} {ins : Cdna3Instr} {q : MemQueue}
    (hpos : s.pos w = some p) (hi : cfgInstrAt prog p = some ins)
    (hq : hwQueue? prog.arch ins = some q)
    (hwg : s'.wg = s.wg) (hpos' : s'.pos = updWave s.pos w (cfgSucc p ins (s.wg.waves w).scc))
    (hpend : s'.pend = updWave s.pend w
      (s.pend w ++ [{ ins := ins, queue := q, issueRegs := s.wg.waves w }])) :
    MInv prog σ st₀ s' (updatePc n w (n w + 1))
      (updWave T w (T w ++ [(n w, { ins := ins, queue := q, issueRegs := s.wg.waves w })])) := by
  have hD := drfAlong_of_drfInflight (W := W) hdrf
  obtain ⟨Q, hsb, hE⟩ := (h.wave w).sb p hpos
  obtain ⟨hwfi, hsli⟩ := instr_wf_of_cfgInstrAt hwf hi
  have hxok : EntryOk prog.arch
      ({ ins := ins, queue := q, issueRegs := s.wg.waves w } : InflightOp W) := ⟨hq, hwfi, hsli⟩
  have hnew := pairOk_new hE (h.wave w).ok hxok (sbAt_safe hsafe hsb hi)
  have hne : ins ≠ .sBarrier := by rintro rfl; simp [hwQueue?] at hq
  have hw0 := h.pos w
  rw [hpos] at hw0
  obtain ⟨b, rest, hdrop, hb, hrest⟩ := walk_step hw0 hi
  obtain ⟨hσn, hdrop'⟩ := drop_eq_cons hdrop
  have hlt : n w < σ.length := (List.getElem?_eq_some_iff.1 hσn).1
  have hk : (σ.map (cfgItem (W := W)))[n w]? = some (.op (instrOp ins)) := by
    rw [List.getElem?_map, hσn, Option.map_some, cfgItem_eq_op hne]
  have hR : RegsAgree (instrReadRegs prog.arch ins) (s.wg.waves w) ((flushAll s).waves w) :=
    (flushAll_regsAgree s w (h.wave w).ok (fun e he => (hnew e he).wr)).symm'
  have hC : (s.wg.waves w).scc = ((flushAll s).waves w).scc := (flushAll_scc s w).symm
  have hfpx : ({ ins := ins, queue := q, issueRegs := s.wg.waves w } : InflightOp W).fp
      (s.wg.waves w) = instrFp ins ((MProg.lockAt (σ.map (cfgItem (W := W))) st₀ (n w)).waves w) := by
    have : ({ ins := ins, queue := q, issueRegs := s.wg.waves w } : InflightOp W).fp (s.wg.waves w) =
        instrFp ins (s.wg.waves w) := by
      unfold InflightOp.fp InflightOp.operandRegs; split <;> rfl
    rw [this, instrFp_congr hwfi hR, h.lock.waves w]
  have htags : TagInv prog σ st₀ s' (updatePc n w (n w + 1))
      (updWave T w (T w ++ [(n w, { ins := ins, queue := q, issueRegs := s.wg.waves w })])) := by
    refine ⟨len_update h.tags.len hlt, ep_update h.tags.ep hσn hne, fun u => ?_,
      fun u ke hke => ?_, fun u => ?_⟩
    · rw [hpend]
      by_cases hu : u = w
      · subst hu; rw [updWave_self, updWave_self, List.map_append, h.tags.snd u]; rfl
      · rw [updWave_ne _ _ hu, updWave_ne _ _ hu]; exact h.tags.snd u
    · rw [hwg]
      by_cases hu : u = w
      · subst hu
        rw [updWave_self] at hke
        rcases List.mem_append.1 hke with hke | hke
        · obtain ⟨h1, h2, h3⟩ := h.tags.tag u ke hke
          exact ⟨lt_update h1, h2, h3⟩
        · simp only [List.mem_singleton] at hke; subst hke
          exact ⟨by rw [updatePc_self]; omega, hσn, fun _ => hfpx⟩
      · rw [updWave_ne _ _ hu] at hke
        obtain ⟨h1, h2, h3⟩ := h.tags.tag u ke hke
        exact ⟨lt_update h1, h2, h3⟩
    · by_cases hu : u = w
      · subst hu
        rw [updatePc_self, updWave_self, tq_succ prog.arch σ hlt]
        have : σ[n u] = ins := by
          rw [List.getElem?_eq_getElem hlt] at hσn; exact Option.some.inj hσn
        rw [this, tagStep_issue hq]
        exact (h.tags.emb u).push (n u) ins
          ({ ins := ins, queue := q, issueRegs := s.wg.waves u } : InflightOp W)
      · rw [updatePc_ne _ _ hu, updWave_ne _ _ hu]; exact h.tags.emb u
  have hok : PendOk prog.arch s.pend := fun u => ⟨(h.wave u).ok, (h.wave u).pw⟩
  have hok' : PendOk prog.arch s'.pend := fun u => ⟨(hwave' u).ok, (hwave' u).pw⟩
  have hflush : flushAll s' =
      applyWaveResult (flushAll s) w (execBvInstr ins (waveView (flushAll s) w)) := by
    rw [flushAll_issue hwg hpend hok hok' (pendNC_of_tagInv hdrf h.tags)
      (pendNC_of_tagInv hdrf htags), flushStep_issue hq hwfi w (flushAll s) (s.wg.waves w) hR hC]
  have hL : LockInv (σ.map (cfgItem (W := W))) st₀ (flushAll s') (updatePc n w (n w + 1)) := by
    rw [hflush]; exact h.lock.waveStep hD hk (instrOp_local ins)
  have hscc : (s.wg.waves w).scc = b := by
    have h1 := hL.waves w
    rw [updatePc_self, lockAt_succ_item st₀ hσn, hflush, applyWaveResult_waves_same] at h1
    rw [← hb w, ← h1, privOfWaveState_scc,
      execBvInstr_scc_frame ins _ (instrWritesScc_eq_false_of_hwQueue hq), waveView_scc, ← hC]
  refine ⟨hwave', fun u => ?_, htags, hL⟩
  rw [hpos']
  by_cases hu : u = w
  · subst hu
    rw [updWave_self, updatePc_self, lockAt_succ_item st₀ hσn, hdrop', hscc]
    exact hrest
  · rw [updWave_ne _ _ hu, updatePc_ne _ _ hu]
    exact h.pos u

/-- **Waits** (`s_waitcnt`, `s_waitcnt_vscnt`). -/
theorem mstep_wait {prog : Cdna3Program}
    {σ : List Cdna3Instr} {st₀ : BvWorkgroupState NW W}
    (hdrf : DrfInflightAlongLockstep prog.arch σ st₀)
    {s s' : InflightState NW W} {n : Fin NW → Nat} {T : Fin NW → List (Nat × InflightOp W)}
    (h : MInv prog σ st₀ s n T) (hwave' : ∀ u, WaveInvU prog s' u)
    {w : Fin NW} {p : CfgPos} {ins : Cdna3Instr}
    (hpos : s.pos w = some p) (hi : cfgInstrAt prog p = some ins) (hne : ins ≠ .sBarrier)
    (hid : ∀ v : BvWaveState W, execBvInstr ins v = v)
    (hsucc : ∀ b, cfgSucc p ins b = some (p.1, p.2 + 1))
    (hemb : TagEmbed (tagStep prog.arch (tq prog.arch σ (n w)) (n w) ins) (T w))
    (hwg : s'.wg = s.wg) (hpos' : s'.pos = updWave s.pos w (some (p.1, p.2 + 1)))
    (hpend : s'.pend = s.pend) :
    MInv prog σ st₀ s' (updatePc n w (n w + 1)) T := by
  have hD := drfAlong_of_drfInflight (W := W) hdrf
  have hw0 := h.pos w
  rw [hpos] at hw0
  obtain ⟨b, rest, hdrop, hb, hrest⟩ := walk_step hw0 hi
  obtain ⟨hσn, hdrop'⟩ := drop_eq_cons hdrop
  have hlt : n w < σ.length := (List.getElem?_eq_some_iff.1 hσn).1
  have hk : (σ.map (cfgItem (W := W)))[n w]? = some (.op (instrOp ins)) := by
    rw [List.getElem?_map, hσn, Option.map_some, cfgItem_eq_op hne]
  have hL : LockInv (σ.map (cfgItem (W := W))) st₀ (flushAll s') (updatePc n w (n w + 1)) := by
    have := h.lock.waveStep hD hk (instrOp_local ins)
    simp only [instrOp, hid, applyWaveResult_waveView'] at this
    rw [flushAll_congr hwg hpend]; exact this
  refine ⟨hwave', fun u => ?_, ⟨len_update h.tags.len hlt, ep_update h.tags.ep hσn hne,
    fun u => by rw [hpend]; exact h.tags.snd u, fun u ke hke => ?_, fun u => ?_⟩, hL⟩
  · rw [hpos']
    by_cases hu : u = w
    · subst hu
      rw [updWave_self, updatePc_self, lockAt_succ_item st₀ hσn, hdrop', ← hsucc b]
      exact hrest
    · rw [updWave_ne _ _ hu, updatePc_ne _ _ hu]
      exact h.pos u
  · obtain ⟨h1, h2, h3⟩ := h.tags.tag u ke hke
    exact ⟨lt_update h1, h2, by rw [hwg]; exact h3⟩
  · by_cases hu : u = w
    · subst hu
      rw [updatePc_self, tq_succ prog.arch σ hlt]
      have : σ[n u] = ins := by
        rw [List.getElem?_eq_getElem hlt] at hσn; exact Option.some.inj hσn
      rw [this]
      exact hemb
    · rw [updatePc_ne _ _ hu]; exact h.tags.emb u

/-- **Perform.** -/
theorem mstep_perform {prog : Cdna3Program}
    {σ : List Cdna3Instr} {st₀ : BvWorkgroupState NW W}
    (hdrf : DrfInflightAlongLockstep prog.arch σ st₀)
    {s s' : InflightState NW W} {n : Fin NW → Nat} {T : Fin NW → List (Nat × InflightOp W)}
    (h : MInv prog σ st₀ s n T) (hwave' : ∀ u, WaveInvU prog s' u)
    {w : Fin NW} {i : Nat} {e : InflightOp W} (hget : (s.pend w)[i]? = some e)
    (hpo : PerformOk (s.pend w) (s.wg.waves w) i e)
    (hwg : s'.wg = { s.wg with hbm := (e.perform s.wg (s.wg.waves w)).hbm,
                               lds := (e.perform s.wg (s.wg.waves w)).lds })
    (hpos' : s'.pos = s.pos)
    (hpend : s'.pend = updWave s.pend w
      ((s.pend w).set i { e with result := some (e.perform s.wg (s.wg.waves w)) })) :
    ∃ T', MInv prog σ st₀ s' n T' := by
  have hT0 : ((T w).map Prod.snd)[i]? = some e := by rw [h.tags.snd w]; exact hget
  rw [List.getElem?_map] at hT0
  obtain ⟨⟨k, e0⟩, hT, he0⟩ := Option.map_eq_some_iff.1 hT0
  simp only at he0
  subst he0
  obtain ⟨Tpre, Tpost, hTs, hTl⟩ := split_of_getElem? hT
  have hset : (T w).set i (k, { e0 with result := some (e0.perform s.wg (s.wg.waves w)) }) =
      Tpre ++ (k, { e0 with result := some (e0.perform s.wg (s.wg.waves w)) }) :: Tpost := by
    rw [hTs, ← hTl, set_mid]
  have hmemT : (k, e0) ∈ T w := List.mem_of_getElem? hT
  have htags : TagInv prog σ st₀ s' n (updWave T w
      ((T w).set i (k, { e0 with result := some (e0.perform s.wg (s.wg.waves w)) }))) := by
    refine ⟨h.tags.len, h.tags.ep, fun u => ?_, fun u ke hke => ?_, fun u => ?_⟩
    · rw [hpend]
      by_cases hu : u = w
      · subst hu; rw [updWave_self, updWave_self, List.map_set, h.tags.snd u]
      · rw [updWave_ne _ _ hu, updWave_ne _ _ hu]; exact h.tags.snd u
    · have hwv : s'.wg.waves = s.wg.waves := by rw [hwg]
      rw [hwv]
      by_cases hu : u = w
      · subst hu
        rw [updWave_self, hset] at hke
        rcases List.mem_append.1 hke with hke | hke
        · exact h.tags.tag u ke (by rw [hTs]; exact List.mem_append_left _ hke)
        · rcases List.mem_cons.1 hke with rfl | hke
          · obtain ⟨h1, h2, -⟩ := h.tags.tag u _ hmemT
            exact ⟨h1, h2, fun hr => by simp at hr⟩
          · exact h.tags.tag u ke (by rw [hTs]; simp [hke])
      · rw [updWave_ne _ _ hu] at hke
        exact h.tags.tag u ke hke
    · by_cases hu : u = w
      · subst hu
        rw [updWave_self, hset]
        have := h.tags.emb u
        rw [hTs] at this
        exact this.congr (fun q => (tkeys_mid (e := e0)
          (e' := { e0 with result := some (e0.perform s.wg (s.wg.waves u)) }) Tpre Tpost k rfl).symm)
      · rw [updWave_ne _ _ hu]; exact h.tags.emb u
  have hok : PendOk prog.arch s.pend := fun u => ⟨(h.wave u).ok, (h.wave u).pw⟩
  have hok' : PendOk prog.arch s'.pend := fun u => ⟨(hwave' u).ok, (hwave' u).pw⟩
  have hflush : flushAll s' = flushAll s := by
    refine flushAll_front_eq (w := w) (fun u hu => by rw [hpend, updWave_ne _ _ hu]) ?_ hok hok'
      (pendNC_of_tagInv hdrf h.tags) (pendNC_of_tagInv hdrf htags)
    rw [hwg, hpend, updWave_self]
    exact perform_flush_eq (h.wave w) hget hpo
  refine ⟨_, hwave', fun u => by rw [hpos']; exact h.pos u, htags, by rw [hflush]; exact h.lock⟩

/-- **Retire.** -/
theorem mstep_retire {prog : Cdna3Program}
    {σ : List Cdna3Instr} {st₀ : BvWorkgroupState NW W}
    (hdrf : DrfInflightAlongLockstep prog.arch σ st₀)
    {s s' : InflightState NW W} {n : Fin NW → Nat} {T : Fin NW → List (Nat × InflightOp W)}
    (h : MInv prog σ st₀ s n T) (hwave' : ∀ u, WaveInvU prog s' u)
    {w : Fin NW} {i : Nat} {e : InflightOp W} {v : BvWaveState W}
    (hget : (s.pend w)[i]? = some e) (hres : e.result = some v)
    (hro : RetireOrderOk (s.pend w) i e)
    (hwg : s'.wg = retireAt w e.ins v s.wg) (hpos' : s'.pos = s.pos)
    (hpend : s'.pend = updWave s.pend w ((s.pend w).eraseIdx i)) :
    ∃ T', MInv prog σ st₀ s' n T' := by
  have hT0 : ((T w).map Prod.snd)[i]? = some e := by rw [h.tags.snd w]; exact hget
  rw [List.getElem?_map] at hT0
  obtain ⟨⟨k, e0⟩, hT, he0⟩ := Option.map_eq_some_iff.1 hT0
  simp only at he0
  subst he0
  obtain ⟨Tpre, Tpost, hTs, hTl⟩ := split_of_getElem? hT
  have hpw := (h.wave w).pw
  have hokw := (h.wave w).ok
  have hpsplit : s.pend w = Tpre.map Prod.snd ++ e0 :: Tpost.map Prod.snd := by
    rw [← h.tags.snd w, hTs]; simp
  have hplen : (Tpre.map Prod.snd).length = i := by rw [List.length_map, hTl]
  obtain ⟨hlg, hfifo, -⟩ := retire_split hpsplit hplen hpw hro
  rw [hpsplit] at hpw hokw
  have he : EntryOk prog.arch e0 := hokw e0 (by simp)
  have hTerase : (T w).eraseIdx i = Tpre ++ Tpost := by rw [hTs, ← hTl, eraseIdx_mid]
  have htags : TagInv prog σ st₀ s' n (updWave T w ((T w).eraseIdx i)) := by
    refine ⟨h.tags.len, h.tags.ep, fun u => ?_, fun u ke hke => ?_, fun u => ?_⟩
    · rw [hpend]
      by_cases hu : u = w
      · subst hu
        rw [updWave_self, updWave_self, hTerase, hpsplit, ← hplen, eraseIdx_mid, List.map_append]
      · rw [updWave_ne _ _ hu, updWave_ne _ _ hu]; exact h.tags.snd u
    · by_cases hu : u = w
      · subst hu
        rw [updWave_self, hTerase] at hke
        have hke' : ke ∈ T u := by
          rw [hTs]; rcases List.mem_append.1 hke with h' | h' <;> simp [h']
        obtain ⟨h1, h2, h3⟩ := h.tags.tag u ke hke'
        refine ⟨h1, h2, fun hr => ?_⟩
        rw [← h3 hr, hwg]
        show ke.2.fp (updWave s.wg.waves u (retireRegs e0.ins (s.wg.waves u) v) u) = _
        rw [updWave_self]
        have hdisj : readsRegsAtPerform ke.2.ins = true →
            RegDisj (instrWriteRegs prog.arch e0.ins) (instrReadRegs prog.arch ke.2.ins) := by
          intro hr'
          rcases List.mem_append.1 hke with h' | h'
          · exact (pw_before hpw rfl ke.2 (List.mem_map_of_mem h')).rw hr'
          · exact ((List.pairwise_cons.1 (List.pairwise_append.1 hpw).2.1).1 ke.2
              (List.mem_map_of_mem h')).wr
        have hkeok : EntryOk prog.arch ke.2 := hokw ke.2 (by
          rcases List.mem_append.1 hke with h' | h'
          · exact List.mem_append_left _ (List.mem_map_of_mem h')
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ (List.mem_map_of_mem h')))
        exact ke.2.fp_congr hkeok (fun hr' m hm =>
          retireRegs_sbRegEq_of_not_mem_writeRegs he.queue he.wf _ _
            (fun hm' => hdisj hr' m hm' hm))
      · rw [updWave_ne _ _ hu] at hke
        obtain ⟨h1, h2, h3⟩ := h.tags.tag u ke hke
        refine ⟨h1, h2, fun hr => ?_⟩
        rw [← h3 hr, hwg]
        show ke.2.fp (updWave s.wg.waves w _ u) = _
        rw [updWave_ne _ _ hu]
    · by_cases hu : u = w
      · subst hu
        rw [updWave_self, hTerase]
        have hE := h.tags.emb u
        have hins := tagInv_ins h.tags u
        rw [hTs] at hE hins
        refine hE.erase Tpre Tpost hins (fun hq => ?_) (fun hq x hx => ?_)
        · rcases hlg hq with h' | h'
          · exact Or.inl h'
          · exact Or.inr fun x hx hxq => h' x.2 (List.mem_map_of_mem hx) hxq
        · exact hfifo hq x.2 (List.mem_map_of_mem hx)
      · rw [updWave_ne _ _ hu]; exact h.tags.emb u
  have hok : PendOk prog.arch s.pend := fun u => ⟨(h.wave u).ok, (h.wave u).pw⟩
  have hok' : PendOk prog.arch s'.pend := fun u => ⟨(hwave' u).ok, (hwave' u).pw⟩
  have hflush : flushAll s' = flushAll s := by
    refine flushAll_front_eq (w := w) (fun u hu => by rw [hpend, updWave_ne _ _ hu]) ?_ hok hok'
      (pendNC_of_tagInv hdrf h.tags) (pendNC_of_tagInv hdrf htags)
    rw [hwg, hpend, updWave_self]
    exact retire_flush_eq (h.wave w) hget hres hro
  refine ⟨_, hwave', fun u => by rw [hpos']; exact h.pos u, htags, by rw [hflush]; exact h.lock⟩

/-- **Falling off.** -/
theorem mstep_fallOff {prog : Cdna3Program}
    {σ : List Cdna3Instr} {st₀ : BvWorkgroupState NW W}
    {s s' : InflightState NW W} {n : Fin NW → Nat} {T : Fin NW → List (Nat × InflightOp W)}
    (h : MInv prog σ st₀ s n T) (hwave' : ∀ u, WaveInvU prog s' u)
    {w : Fin NW} {p : CfgPos} (hpos : s.pos w = some p) (hi : cfgInstrAt prog p = none)
    (hwg : s'.wg = s.wg) (hpos' : s'.pos = updWave s.pos w none) (hpend : s'.pend = s.pend) :
    MInv prog σ st₀ s' n T := by
  refine ⟨hwave', fun u => ?_, ⟨h.tags.len, h.tags.ep, fun u => by rw [hpend]; exact h.tags.snd u,
    fun u ke hke => by rw [hwg]; exact h.tags.tag u ke hke, h.tags.emb⟩,
    by rw [flushAll_congr hwg hpend]; exact h.lock⟩
  rw [hpos']
  by_cases hu : u = w
  · subst hu
    have hw0 := h.pos u
    rw [hpos] at hw0
    rw [updWave_self, walk_fallOff hw0 hi]
    exact LockWalk.halted _
  · rw [updWave_ne _ _ hu]; exact h.pos u

/-- **Barrier.** -/
theorem mstep_barrier {prog : Cdna3Program} (hNW : 0 < NW)
    {σ : List Cdna3Instr} {st₀ : BvWorkgroupState NW W}
    (hdrf : DrfInflightAlongLockstep prog.arch σ st₀)
    {s s' : InflightState NW W} {n : Fin NW → Nat} {T : Fin NW → List (Nat × InflightOp W)}
    (h : MInv prog σ st₀ s n T) (hwave' : ∀ u, WaveInvU prog s' u)
    (hbar : ∀ w p, s.pos w = some p → cfgInstrAt prog p = some .sBarrier)
    (hexist : ∃ w, s.pos w ≠ none)
    (hwg : s'.wg = s.wg) (hpos' : s'.pos = fun w => (s.pos w).map fun p => (p.1, p.2 + 1))
    (hpend : s'.pend = s.pend) :
    ∃ n', MInv prog σ st₀ s' n' T := by
  have hD := drfAlong_of_drfInflight (W := W) hdrf
  let w0 : Fin NW := ⟨0, hNW⟩
  obtain ⟨w₁, hw₁⟩ := hexist
  have ⟨p₁, hp₁⟩ : ∃ p, s.pos w₁ = some p := by
    cases h1 : s.pos w₁ with
    | none => exact absurd h1 hw₁
    | some p => exact ⟨p, rfl⟩
  have hw1_pos := h.pos w₁
  rw [hp₁] at hw1_pos
  obtain ⟨_, _, hdrop₁, -, -⟩ := walk_step hw1_pos (hbar w₁ p₁ hp₁)
  have hσb₁ : σ[n w₁]? = some .sBarrier := (drop_eq_cons hdrop₁).1
  have hlt₁ : n w₁ < σ.length := (List.getElem?_eq_some_iff.1 hσb₁).1
  have hallSome : ∀ u, (s.pos u).isSome = true := by
    intro u
    cases hpu : s.pos u with
    | some _ => rfl
    | none =>
        exfalso
        have hwu := h.pos u
        rw [hpu] at hwu
        generalize hdrop : σ.drop (n u) = d at hwu
        cases hwu with
        | halted _ =>
            have hge : σ.length ≤ n u := List.drop_eq_nil_iff.1 hdrop
            have := instrEpochOf_lt_of_barrier σ hσb₁ (by omega : n w₁ < n u)
            have := h.tags.ep w₁ u
            omega
  let ps : Fin NW → CfgPos := fun w => (s.pos w).getD (0, 0)
  have hall : ∀ w, s.pos w = some (ps w) := by
    intro w
    have hsw := hallSome w
    dsimp only [ps]
    cases hpw : s.pos w with
    | none => rw [hpw] at hsw; cases hsw
    | some _ => rfl
  have hbar' : ∀ w, cfgInstrAt prog (ps w) = some .sBarrier := fun w => hbar w (ps w) (hall w)
  have hpos'' : s'.pos = fun w => some ((ps w).1, (ps w).2 + 1) := by
    rw [hpos']; funext w; simp [hall w]
  have hwk : ∀ w, ∃ b rest, σ.drop (n w) = .sBarrier :: rest ∧
      LockWalk prog (cfgSucc (ps w) .sBarrier b)
        (MProg.lockRun [cfgItem .sBarrier] (MProg.lockAt (σ.map (cfgItem (W := W))) st₀ (n w)))
        rest := by
    intro w
    have hw0 := h.pos w
    rw [hall w] at hw0
    obtain ⟨b, rest, hdrop, -, hrest⟩ := walk_step hw0 (hbar' w)
    exact ⟨b, rest, hdrop, hrest⟩
  have hσb : ∀ w, σ[n w]? = some .sBarrier := fun w => by
    obtain ⟨b, rest, hdrop, -⟩ := hwk w
    exact (drop_eq_cons hdrop).1
  have heq : ∀ w, n w = n w0 := by
    intro w
    rcases Nat.lt_trichotomy (n w) (n w0) with hlt | hlt | hlt
    · have := instrEpochOf_lt_of_barrier σ (hσb w) hlt
      have := h.tags.ep w w0
      omega
    · exact hlt
    · have := instrEpochOf_lt_of_barrier σ (hσb w0) hlt
      have := h.tags.ep w w0
      omega
  have hlt : n w0 < σ.length := (List.getElem?_eq_some_iff.1 (hσb w0)).1
  have hk : (σ.map (cfgItem (W := W)))[n w0]? = some .barrier := by
    rw [List.getElem?_map, hσb w0]; rfl
  refine ⟨fun _ => n w0 + 1, hwave', fun u => ?_, ⟨fun _ => hlt, fun _ _ => rfl,
    fun u => by rw [hpend]; exact h.tags.snd u, fun u ke hke => ?_, fun u => ?_⟩, ?_⟩
  · obtain ⟨b, rest, hdrop, hrest⟩ := hwk u
    rw [heq u] at hdrop hrest
    rw [hpos'', lockAt_succ_item st₀ (hσb w0), (drop_eq_cons hdrop).2]
    exact hrest
  · obtain ⟨h1, h2, h3⟩ := h.tags.tag u ke hke
    refine ⟨by rw [← heq u]; omega, h2, by rw [hwg]; exact h3⟩
  · show TagEmbed (tq prog.arch σ (n w0 + 1)) (T u)
    rw [tq_succ prog.arch σ hlt]
    have : σ[n w0] = .sBarrier := by
      have h' := hσb w0
      rw [List.getElem?_eq_getElem hlt] at h'; exact Option.some.inj h'
    rw [this, tagStep_of_hwQueue_none rfl (by intro _ _ h; cases h) (by intro _ h; cases h)]
    have := h.tags.emb u
    rwa [heq u] at this
  · rw [flushAll_congr hwg hpend]
    exact h.lock.barrierStep hNW hD hk heq

theorem mstep {prog : Cdna3Program} (hNW : 0 < NW) (hsafe : CfgSafe prog.toSbCfg)
    (hwf : progInflightWf prog = true)
    {σ : List Cdna3Instr} {st₀ : BvWorkgroupState NW W}
    (hdrf : DrfInflightAlongLockstep prog.arch σ st₀)
    {s s' : InflightState NW W} {n : Fin NW → Nat} {T : Fin NW → List (Nat × InflightOp W)}
    (h : MInv prog σ st₀ s n T) (hst : InflightStep prog s s') :
    ∃ n' T', MInv prog σ st₀ s' n' T' := by
  have hwave' := step_waveInvU hsafe hwf h.wave hst
  cases hst with
  | exec w p ins hpos hi hq hsync =>
    exact ⟨_, _, mstep_exec hsafe hwf hdrf h hwave' hpos hi hq hsync rfl rfl rfl⟩
  | issue w p ins q hpos hi hq =>
    exact ⟨_, _, mstep_issue hsafe hwf hdrf h hwave' hpos hi hq rfl rfl rfl⟩
  | waitcnt w p vm lgkm hpos hi hvm hlg =>
    refine ⟨_, _, mstep_wait hdrf h hwave' hpos hi (by simp) (fun _ => rfl) (fun _ => rfl)
      ?_ rfl rfl rfl⟩
    exact (h.tags.emb w).waitcnt (by rw [h.tags.snd w]; exact hvm) (by rw [h.tags.snd w]; exact hlg)
  | waitVs w p k hpos hi hvs =>
    refine ⟨_, _, mstep_wait hdrf h hwave' hpos hi (by simp) (fun _ => rfl) (fun _ => rfl)
      ?_ rfl rfl rfl⟩
    exact (h.tags.emb w).waitVs (by rw [h.tags.snd w]; exact hvs)
  | perform w i e hget hpo =>
    obtain ⟨T', hT'⟩ := mstep_perform hdrf h hwave' hget hpo rfl rfl rfl
    exact ⟨_, _, hT'⟩
  | retire w i e v hget hres hro =>
    obtain ⟨T', hT'⟩ := mstep_retire hdrf h hwave' hget hres hro rfl rfl rfl
    exact ⟨_, _, hT'⟩
  | fallOff w p hpos hi =>
    exact ⟨_, _, mstep_fallOff h hwave' hpos hi rfl rfl rfl⟩
  | barrier hbar hexist =>
    obtain ⟨n', hn'⟩ := mstep_barrier hNW hdrf h hwave' hbar hexist rfl rfl rfl
    exact ⟨_, _, hn'⟩

theorem mexec {prog : Cdna3Program} (hNW : 0 < NW) (hsafe : CfgSafe prog.toSbCfg)
    (hwf : progInflightWf prog = true)
    {σ : List Cdna3Instr} {st₀ : BvWorkgroupState NW W}
    (hdrf : DrfInflightAlongLockstep prog.arch σ st₀)
    {s t : InflightState NW W} (hex : InflightExec prog s t) :
    ∀ n T, MInv prog σ st₀ s n T → ∃ n' T', MInv prog σ st₀ t n' T' := by
  induction hex with
  | refl => exact fun n T h => ⟨n, T, h⟩
  | step hst _ ih =>
    intro n T h
    obtain ⟨n₁, T₁, h₁⟩ := mstep hNW hsafe hwf hdrf h hst
    exact ih n₁ T₁ h₁

theorem minv_init {prog : Cdna3Program} {σ : List Cdna3Instr} {st₀ : BvWorkgroupState NW W}
    (hW : LockWalk prog (some (0, 0)) st₀ σ) :
    MInv prog σ st₀ ⟨st₀, fun _ => some (0, 0), fun _ => []⟩ (fun _ => 0) (fun _ => []) := by
  refine ⟨waveInvU_init prog st₀, fun _ => hW, ⟨fun _ => Nat.zero_le _, fun _ _ => rfl,
    fun _ => rfl, fun _ ke hke => by simp at hke, fun _ => ?_⟩, ?_⟩
  · show TagEmbed (tagBefore prog.arch {} 0 σ 0) []
    rw [tagBefore_zero]; exact TagEmbed.empty
  · show LockInv _ st₀ (flushL (List.finRange NW) st₀ (fun _ => [])) _
    rw [flushL_empty]
    exact LockInv.init _ st₀

theorem minv_final {prog : Cdna3Program} (hNW : 0 < NW) {σ : List Cdna3Instr}
    {st₀ stF : BvWorkgroupState NW W} (hD : DrfAlongLockstep (σ.map (cfgItem (W := W))) st₀)
    {n : Fin NW → Nat} {T : Fin NW → List (Nat × InflightOp W)}
    (h : MInv prog σ st₀ ⟨stF, fun _ => none, fun _ => []⟩ n T) :
    stF = MProg.lockRun (σ.map (cfgItem (W := W))) st₀ := by
  have hn : ∀ u, n u = σ.length := by
    intro u
    have h1 := walk_none (h.pos u)
    have h2 := h.tags.len u
    have : σ.length ≤ n u := by
      rcases Nat.lt_or_ge (n u) σ.length with hlt | hge
      · rw [List.drop_eq_getElem_cons hlt] at h1; cases h1
      · exact hge
    omega
  have hL := h.lock
  have hF : flushAll (⟨stF, fun _ => none, fun _ => []⟩ : InflightState NW W) = stF :=
    flushL_empty stF _
  rw [hF] at hL
  rw [hL.eq_lockAt hNW hD (b := σ.length) hn,
    MProg.lockAt_of_length_le _ st₀ (by simp)]

end Memory

/-! ## 9. The workgroup link -/

/-- **Workgroup link.** -/
theorem inflightWorkgroupLink (NW W : Nat) (prog : Cdna3Program) :
    InflightWorkgroupLink NW W prog := by
  intro hNW hC hsafe hwf st₀ stF hU hrun
  obtain ⟨σ, hσ⟩ := inflightRun_lockWalk hNW hC hsafe hwf hU hrun
  refine ⟨σ, hσ, fun hdrf => ?_⟩
  obtain ⟨n, T, hI⟩ := mexec hNW hsafe hwf hdrf hrun _ _ (minv_init hσ)
  exact minv_final hNW (drfAlong_of_drfInflight hdrf) hI

end OpLean.Lang
