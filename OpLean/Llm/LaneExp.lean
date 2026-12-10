/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Llm.LaneIR

/-!
# Lane expression DSL and its verified compiler (`OpLean.Llm.LaneExp`)

Functional-proof automation for single-wave kernels. A kernel is written as an `LStmt`: a sequence
of `let`-bindings of per-lane expressions (`LExp`: VALU ops, loads at computed addresses, `u32`
parameters, lane/workgroup ids, and `ds_swizzle` lane exchanges) and stores. Its meaning is the
denotation `LStmt.den`, a pure function from the initial HBM to the final HBM.

`compileS` turns an `LStmt` into lane instructions (stack-style register allocation, operand
materialization for encodability). `compileS_spec` proves once that the compiled code computes the
denotation; combined with `LaneKernel.refines` this gives, for every kernel written in the DSL,
`final HBM of the compiled .co program = LStmt.den …` with no per-kernel proof
(`LaneKernel.ofStmt_refines`).
-/

@[expose] public section

namespace OpLean.Llm

open OpLean OpLean.Lang OpLean.AMDGPU OpLean.High

variable [OpLean.Lang.HwFp]

abbrev LVal := Fin 32 → BitVec 32

-- ===========================================================================
-- 1. Syntax and denotation
-- ===========================================================================

inductive LExp where
  | var (i : Nat)
  | imm (k : Nat)
  | u32 (j : Nat)
  | lane
  | wgX
  | wgY
  | op1 (o : GValuOp) (a : LExp)
  | op2 (o : GValuOp) (a b : LExp)
  | op3 (o : GValuOp) (a b c : LExp)
  | load (t : Nat) (addr : LExp)
  | swz (off : Nat) (a : LExp)
  deriving Repr, DecidableEq, Inhabited

/-- Per-lane value of an expression (`ctx` holds the values of bound variables, by level). -/
def LExp.den (env : LEnv) (hbm : BitVec 64 → BitVec 32) (ctx : List LVal) : LExp → LVal
  | .var i => ctx[i]?.getD (fun _ => 0#32)
  | .imm k => fun _ => BitVec.ofNat 32 k
  | .u32 j => fun _ => env.u32s j
  | .lane => fun l => BitVec.ofNat 32 l.val
  | .wgX => fun _ => env.wgX
  | .wgY => fun _ => env.wgY
  | .op1 o a => fun l => bvEvalValuOp o (a.den env hbm ctx l) (BitVec.ofNat 32 0) (BitVec.ofNat 32 0)
  | .op2 o a b => fun l =>
      bvEvalValuOp o (a.den env hbm ctx l) (b.den env hbm ctx l) (BitVec.ofNat 32 0)
  | .op3 o a b c => fun l =>
      bvEvalValuOp o (a.den env hbm ctx l) (b.den env hbm ctx l) (c.den env hbm ctx l)
  | .load t a => fun l => hbm (env.ptrs t + (a.den env hbm ctx l).zeroExtend 64)
  | .swz off a => fun l => a.den env hbm ctx (swzLane off l)

def LExp.scoped (n : Nat) : LExp → Bool
  | .var i => decide (i < n)
  | .op1 _ a => a.scoped n
  | .op2 _ a b => a.scoped n && b.scoped n
  | .op3 _ a b c => a.scoped n && b.scoped n && c.scoped n
  | .load _ a => a.scoped n
  | .swz _ a => a.scoped n
  | _ => true

inductive LStmt where
  | done
  | bind (e : LExp) (k : LStmt)
  | store (t : Nat) (addr val : LExp) (k : LStmt)
  deriving Repr, DecidableEq, Inhabited

/-- Final HBM of a lane program: bindings are evaluated in order, stores update HBM. -/
def LStmt.den (env : LEnv) : List LVal → (BitVec 64 → BitVec 32) → LStmt → (BitVec 64 → BitVec 32)
  | _, hbm, .done => hbm
  | ctx, hbm, .bind e k => LStmt.den env (ctx ++ [e.den env hbm ctx]) hbm k
  | ctx, hbm, .store t a v k =>
      LStmt.den env ctx
        (bvWriteLanes hbm (fun l => env.ptrs t + (a.den env hbm ctx l).zeroExtend 64)
          (v.den env hbm ctx)) k

def LStmt.scoped : Nat → LStmt → Bool
  | _, .done => true
  | n, .bind e k => e.scoped n && k.scoped (n + 1)
  | n, .store _ a v k => a.scoped n && v.scoped n && k.scoped n

-- ===========================================================================
-- 2. Compiler
-- ===========================================================================

def LSrc.isV : LSrc → Bool
  | .reg _ | .lane | .wgX | .wgY => true
  | _ => false

def LSrc.isS : LSrc → Bool
  | .u32 _ => true
  | _ => false

/-- VOP2-encoded ops: `src1` must be a VGPR. -/
def vop2Class : GValuOp → Bool
  | .add | .xor | .and_ | .shr | .shl | .fadd | .fsub | .fmul | .fmax => true
  | _ => false

/-- Materialize operand `s` into register `r` when `b` holds. -/
def optMat (b : Bool) (s : LSrc) (r : Nat) : LProg × LSrc :=
  if b then ([.op r .mov [s]], .reg r) else ([], s)

/-- Plain lane-register operand (addresses, swizzle sources, bound variables). -/
def matR (s : LSrc) (r : Nat) : LProg × Nat :=
  match s with
  | .reg x => ([], x)
  | _ => ([.op r .mov [s]], r)

def compOp1 (o : GValuOp) (r : Nat) (ca : LProg × LSrc) : LProg × LSrc :=
  (ca.1 ++ [.op r o [ca.2]], .reg r)

def compOp2 (o : GValuOp) (r : Nat) (ca cb : LProg × LSrc) : LProg × LSrc :=
  let mb := optMat ((vop2Class o && !cb.2.isV) || (ca.2.isS && cb.2.isS)) cb.2 (r + 1)
  (ca.1 ++ cb.1 ++ mb.1 ++ [.op r o [ca.2, mb.2]], .reg r)

def compOp3 (o : GValuOp) (r : Nat) (ca cb cc : LProg × LSrc) : LProg × LSrc :=
  let mb := optMat (ca.2.isS && cb.2.isS) cb.2 (r + 1)
  let mc := optMat ((ca.2.isS || mb.2.isS) && cc.2.isS) cc.2 (r + 2)
  (ca.1 ++ cb.1 ++ mb.1 ++ cc.1 ++ mc.1 ++ [.op r o [ca.2, mb.2, mc.2]], .reg r)

def compLoad (t r : Nat) (ca : LProg × LSrc) : LProg × LSrc :=
  let ma := matR ca.2 r
  (ca.1 ++ ma.1 ++ [.gload r t ma.2], .reg r)

def compSwz (off r : Nat) (ca : LProg × LSrc) : LProg × LSrc :=
  let ma := matR ca.2 r
  (ca.1 ++ ma.1 ++ [.swz r ma.2 off], .reg r)

/-- Compile an expression using temporaries `≥ r`; returns code and the result operand. -/
def compileE (ctx : List Nat) : Nat → LExp → LProg × LSrc
  | _, .var i => ([], .reg (ctx[i]?.getD 0))
  | _, .imm k => ([], .imm k)
  | _, .u32 j => ([], .u32 j)
  | _, .lane => ([], .lane)
  | _, .wgX => ([], .wgX)
  | _, .wgY => ([], .wgY)
  | r, .op1 o a => compOp1 o r (compileE ctx r a)
  | r, .op2 o a b => compOp2 o r (compileE ctx r a) (compileE ctx (r + 1) b)
  | r, .op3 o a b c =>
      compOp3 o r (compileE ctx r a) (compileE ctx (r + 1) b) (compileE ctx (r + 2) c)
  | r, .load t a => compLoad t r (compileE ctx r a)
  | r, .swz off a => compSwz off r (compileE ctx r a)

/-- Compile a statement; bound variable `i` lives in register `ctx[i]`, temporaries are `≥ r`. -/
def compileS (ctx : List Nat) : Nat → LStmt → LProg
  | _, .done => []
  | r, .bind e k =>
      let ce := compileE ctx r e
      let m := matR ce.2 r
      ce.1 ++ m.1 ++ compileS (ctx ++ [m.2]) (r + 1) k
  | r, .store t a v k =>
      let ca := compileE ctx r a
      let ma := matR ca.2 r
      let cv := compileE ctx (r + 1) v
      let mv := matR cv.2 (r + 1)
      ca.1 ++ ma.1 ++ cv.1 ++ mv.1 ++ [.gstore mv.2 t ma.2] ++ compileS ctx r k

-- ===========================================================================
-- 3. Compiler correctness
-- ===========================================================================

/-- Bound variable `i` is held in register `ctx[i] < r` with lane values `vals[i]`. -/
def CtxOk (ctx : List Nat) (vals : List LVal) (r : Nat) (regs : Fin 32 → Nat → BitVec 32) : Prop :=
  ctx.length = vals.length ∧
  ∀ i, i < ctx.length → ctx[i]?.getD 0 < r ∧
    ∀ l, regs l (ctx[i]?.getD 0) = (vals[i]?.getD (fun _ => 0#32)) l

omit [OpLean.Lang.HwFp] in
theorem CtxOk.mono {ctx : List Nat} {vals : List LVal} {r r' : Nat} {regs : Fin 32 → Nat → BitVec 32}
    (h : CtxOk ctx vals r regs) (hr : r ≤ r') : CtxOk ctx vals r' regs :=
  ⟨h.1, fun i hi => ⟨Nat.lt_of_lt_of_le (h.2 i hi).1 hr, (h.2 i hi).2⟩⟩

omit [OpLean.Lang.HwFp] in
theorem CtxOk.frame {ctx : List Nat} {vals : List LVal} {r : Nat} {regs regs' : Fin 32 → Nat → BitVec 32}
    (h : CtxOk ctx vals r regs) (hf : ∀ l x, x < r → regs' l x = regs l x) :
    CtxOk ctx vals r regs' :=
  ⟨h.1, fun i hi => ⟨(h.2 i hi).1, fun l => by rw [hf l _ (h.2 i hi).1]; exact (h.2 i hi).2 l⟩⟩

omit [OpLean.Lang.HwFp] in
@[simp] theorem LSrc.eval_reg (env : LEnv) (regs : Fin 32 → Nat → BitVec 32) (l : Fin 32) (r : Nat) :
    (LSrc.reg r).eval env regs l = regs l r := rfl

omit [OpLean.Lang.HwFp] in
@[simp] theorem LSrc.eval_imm (env : LEnv) (regs : Fin 32 → Nat → BitVec 32) (l : Fin 32) (k : Nat) :
    (LSrc.imm k).eval env regs l = BitVec.ofNat 32 k := rfl

def LSrc.regLe (r : Nat) : LSrc → Prop
  | .reg x => x ≤ r
  | _ => True

omit [OpLean.Lang.HwFp] in
theorem LSrc.eval_frame (env : LEnv) {r : Nat} {regs regs' : Fin 32 → Nat → BitVec 32}
    (s : LSrc) (hs : s.regLe r) (hf : ∀ l x, x ≤ r → regs' l x = regs l x) (l : Fin 32) :
    s.eval env regs' l = s.eval env regs l := by
  cases s with
  | reg x => exact hf l x hs
  | _ => rfl

omit [OpLean.Lang.HwFp] in
theorem LSrc.regLe_mono {r r' : Nat} (s : LSrc) (hs : s.regLe r) (hr : r ≤ r') : s.regLe r' := by
  cases s with
  | reg x => exact Nat.le_trans hs hr
  | _ => trivial

@[simp] theorem step_op_hbm (env : LEnv) (st : LState) (d : Nat) (o : GValuOp) (srcs : List LSrc) :
    (LInstr.step env st (.op d o srcs)).hbm = st.hbm := rfl

theorem step_op_ne (env : LEnv) (st : LState) (d : Nat) (o : GValuOp) (srcs : List LSrc)
    (l : Fin 32) {x : Nat} (hx : x ≠ d) :
    (LInstr.step env st (.op d o srcs)).regs l x = st.regs l x := by
  simp only [LInstr.step]; exact bvSetLaneReg_of_ne _ _ hx l

theorem step_op_same (env : LEnv) (st : LState) (d : Nat) (o : GValuOp) (srcs : List LSrc)
    (l : Fin 32) :
    (LInstr.step env st (.op d o srcs)).regs l d =
      bvEvalValuOp o ((srcs[0]?.getD (LSrc.imm 0)).eval env st.regs l)
        ((srcs[1]?.getD (LSrc.imm 0)).eval env st.regs l)
        ((srcs[2]?.getD (LSrc.imm 0)).eval env st.regs l) := by
  simp only [LInstr.step, bvSetLaneReg_same]

theorem optMat_spec (env : LEnv) (b : Bool) (s : LSrc) (r : Nat) (st : LState) :
    (laneRun env (optMat b s r).1 st).hbm = st.hbm ∧
    (∀ l x, x ≠ r → (laneRun env (optMat b s r).1 st).regs l x = st.regs l x) ∧
    (∀ l, (optMat b s r).2.eval env (laneRun env (optMat b s r).1 st).regs l = s.eval env st.regs l) ∧
    (s.regLe r → (optMat b s r).2.regLe r) := by
  cases b with
  | false => exact ⟨rfl, fun _ _ _ => rfl, fun _ => rfl, id⟩
  | true =>
      refine ⟨rfl, fun l x hx => step_op_ne env st r .mov [s] l hx, fun l => ?_, fun _ => ?_⟩
      · simp only [optMat, ↓reduceIte, laneRun_cons, laneRun_nil, LSrc.eval, step_op_same]
        simp [bvEvalValuOp]
      · simp only [optMat, ↓reduceIte, LSrc.regLe]; exact Nat.le_refl r

theorem matR_spec (env : LEnv) (s : LSrc) (r : Nat) (st : LState) :
    (laneRun env (matR s r).1 st).hbm = st.hbm ∧
    (∀ l x, x ≠ r → (laneRun env (matR s r).1 st).regs l x = st.regs l x) ∧
    (∀ l, (laneRun env (matR s r).1 st).regs l (matR s r).2 = s.eval env st.regs l) ∧
    (s.regLe r → (matR s r).2 ≤ r) := by
  cases s with
  | reg x => exact ⟨rfl, fun _ _ _ => rfl, fun _ => rfl, id⟩
  | _ =>
      refine ⟨rfl, fun l x hx => step_op_ne env st r .mov _ l hx, fun l => ?_, fun _ => Nat.le_refl r⟩
      simp only [matR, laneRun_cons, laneRun_nil, step_op_same]
      simp [bvEvalValuOp]

/-- Correctness of compiling `e` with temporaries `≥ r` from state `st`. -/
def CompOk (env : LEnv) (vals : List LVal) (r : Nat) (st : LState) (e : LExp)
    (c : LProg × LSrc) : Prop :=
  (laneRun env c.1 st).hbm = st.hbm ∧
  (∀ l x, x < r → (laneRun env c.1 st).regs l x = st.regs l x) ∧
  c.2.regLe r ∧
  ∀ l, c.2.eval env (laneRun env c.1 st).regs l = e.den env st.hbm vals l

theorem compOp1_ok (env : LEnv) (ctx : List Nat) (vals : List LVal) (o : GValuOp) (a : LExp)
    (r : Nat) (ca : LProg × LSrc)
    (hA : ∀ st : LState, CtxOk ctx vals r st.regs → CompOk env vals r st a ca)
    (st : LState) (hctx : CtxOk ctx vals r st.regs) :
    CompOk env vals r st (.op1 o a) (compOp1 o r ca) := by
  obtain ⟨a1, a2, _, a4⟩ := hA st hctx
  simp only [CompOk, compOp1, laneRun_append, laneRun_cons, laneRun_nil]
  refine ⟨by rw [step_op_hbm, a1], fun l x hx => ?_, Nat.le_refl r, fun l => ?_⟩
  · rw [step_op_ne _ _ _ _ _ l (by omega), a2 l x hx]
  · simp only [LSrc.eval_reg, LSrc.eval_imm, step_op_same, List.getElem?_cons_zero, List.getElem?_cons_succ,
      List.getElem?_nil, Option.getD_some, Option.getD_none, a4, LExp.den]

theorem compOp2_ok (env : LEnv) (ctx : List Nat) (vals : List LVal) (o : GValuOp) (a b : LExp)
    (r : Nat) (ca cb : LProg × LSrc)
    (hA : ∀ st : LState, CtxOk ctx vals r st.regs → CompOk env vals r st a ca)
    (hB : ∀ st : LState, CtxOk ctx vals (r + 1) st.regs → CompOk env vals (r + 1) st b cb)
    (st : LState) (hctx : CtxOk ctx vals r st.regs) :
    CompOk env vals r st (.op2 o a b) (compOp2 o r ca cb) := by
  obtain ⟨a1, a2, a3, a4⟩ := hA st hctx
  have hctx1 := (hctx.frame a2).mono (Nat.le_succ r)
  obtain ⟨b1, b2, b3, b4⟩ := hB _ hctx1
  obtain ⟨m1, m2, m3, _⟩ := optMat_spec env ((vop2Class o && !cb.2.isV) || (ca.2.isS && cb.2.isS))
    cb.2 (r + 1) (laneRun env cb.1 (laneRun env ca.1 st))
  simp only [CompOk, compOp2, laneRun_append, laneRun_cons, laneRun_nil]
  refine ⟨by rw [step_op_hbm, m1, b1, a1], fun l x hx => ?_, Nat.le_refl r, fun l => ?_⟩
  · rw [step_op_ne _ _ _ _ _ l (by omega), m2 l x (by omega), b2 l x (by omega), a2 l x hx]
  · simp only [LSrc.eval_reg, LSrc.eval_imm, step_op_same, List.getElem?_cons_zero, List.getElem?_cons_succ,
      List.getElem?_nil, Option.getD_some, Option.getD_none, LExp.den]
    rw [m3 l, b4 l, a1,
      LSrc.eval_frame env ca.2 a3 (fun l x hx => by rw [m2 l x (by omega), b2 l x (by omega)]) l,
      a4 l]

theorem compOp3_ok (env : LEnv) (ctx : List Nat) (vals : List LVal) (o : GValuOp) (a b c : LExp)
    (r : Nat) (ca cb cc : LProg × LSrc)
    (hA : ∀ st : LState, CtxOk ctx vals r st.regs → CompOk env vals r st a ca)
    (hB : ∀ st : LState, CtxOk ctx vals (r + 1) st.regs → CompOk env vals (r + 1) st b cb)
    (hC : ∀ st : LState, CtxOk ctx vals (r + 2) st.regs → CompOk env vals (r + 2) st c cc)
    (st : LState) (hctx : CtxOk ctx vals r st.regs) :
    CompOk env vals r st (.op3 o a b c) (compOp3 o r ca cb cc) := by
  obtain ⟨a1, a2, a3, a4⟩ := hA st hctx
  set st1 := laneRun env ca.1 st with hst1
  have hctx1 := (hctx.frame a2).mono (Nat.le_succ r)
  obtain ⟨b1, b2, b3, b4⟩ := hB st1 hctx1
  set st2 := laneRun env cb.1 st1 with hst2
  set mb := optMat (ca.2.isS && cb.2.isS) cb.2 (r + 1) with hmb
  obtain ⟨m1, m2, m3, m4⟩ := optMat_spec env (ca.2.isS && cb.2.isS) cb.2 (r + 1) st2
  set st3 := laneRun env mb.1 st2 with hst3
  have hctx3 : CtxOk ctx vals (r + 2) st3.regs :=
    (hctx.frame (fun l x hx => by
      rw [m2 l x (by omega), b2 l x (by omega), a2 l x hx])).mono (by omega)
  obtain ⟨c1, c2, c3, c4⟩ := hC st3 hctx3
  set st4 := laneRun env cc.1 st3 with hst4
  set mc := optMat ((ca.2.isS || mb.2.isS) && cc.2.isS) cc.2 (r + 2) with hmc
  obtain ⟨n1, n2, n3, _⟩ := optMat_spec env ((ca.2.isS || mb.2.isS) && cc.2.isS) cc.2 (r + 2) st4
  set st5 := laneRun env mc.1 st4 with hst5
  have hfr5 : ∀ l x, x ≤ r + 1 → st5.regs l x = st3.regs l x := fun l x hx => by
    rw [n2 l x (by omega), c2 l x (by omega)]
  have e_hbm : st5.hbm = st.hbm := by rw [n1, c1, m1, b1, a1]
  simp only [CompOk, compOp3, laneRun_append, laneRun_cons, laneRun_nil]
  rw [← hmb, ← hst1, ← hst2, ← hst3, ← hst4, ← hmc, ← hst5]
  refine ⟨by rw [step_op_hbm, e_hbm], fun l x hx => ?_, Nat.le_refl r, fun l => ?_⟩
  · rw [step_op_ne _ _ _ _ _ l (by omega), hfr5 l x (by omega), m2 l x (by omega),
      b2 l x (by omega), a2 l x hx]
  · simp only [LSrc.eval_reg, LSrc.eval_imm, step_op_same, List.getElem?_cons_zero, List.getElem?_cons_succ,
      List.getElem?_nil, Option.getD_some, Option.getD_none, LExp.den]
    have eA : ca.2.eval env st5.regs l = a.den env st.hbm vals l := by
      rw [LSrc.eval_frame env ca.2 a3 (fun l x hx => by
        rw [hfr5 l x (by omega), m2 l x (by omega), b2 l x (by omega)]) l]
      exact a4 l
    have eB : mb.2.eval env st5.regs l = b.den env st.hbm vals l := by
      rw [LSrc.eval_frame env mb.2 (m4 b3) hfr5 l, m3 l, b4 l, a1]
    have eC : mc.2.eval env st5.regs l = c.den env st.hbm vals l := by
      rw [n3 l, c4 l, m1, b1, a1]
    rw [eA, eB, eC]

theorem compLoad_ok (env : LEnv) (ctx : List Nat) (vals : List LVal) (t : Nat) (a : LExp)
    (r : Nat) (ca : LProg × LSrc)
    (hA : ∀ st : LState, CtxOk ctx vals r st.regs → CompOk env vals r st a ca)
    (st : LState) (hctx : CtxOk ctx vals r st.regs) :
    CompOk env vals r st (.load t a) (compLoad t r ca) := by
  obtain ⟨a1, a2, a3, a4⟩ := hA st hctx
  obtain ⟨m1, m2, m3, _⟩ := matR_spec env ca.2 r (laneRun env ca.1 st)
  simp only [CompOk, compLoad, laneRun_append, laneRun_cons, laneRun_nil]
  refine ⟨by simp only [LInstr.step]; rw [m1, a1], fun l x hx => ?_, Nat.le_refl r, fun l => ?_⟩
  · simp only [LInstr.step]
    rw [bvSetLaneReg_of_ne _ _ (show x ≠ r by omega), m2 l x (by omega), a2 l x hx]
  · simp only [LSrc.eval_reg, LInstr.step, bvSetLaneReg_same, LExp.den]
    rw [m1, a1, m3 l, a4 l]

theorem compSwz_ok (env : LEnv) (ctx : List Nat) (vals : List LVal) (off : Nat) (a : LExp)
    (r : Nat) (ca : LProg × LSrc)
    (hA : ∀ st : LState, CtxOk ctx vals r st.regs → CompOk env vals r st a ca)
    (st : LState) (hctx : CtxOk ctx vals r st.regs) :
    CompOk env vals r st (.swz off a) (compSwz off r ca) := by
  obtain ⟨a1, a2, a3, a4⟩ := hA st hctx
  obtain ⟨m1, m2, m3, _⟩ := matR_spec env ca.2 r (laneRun env ca.1 st)
  simp only [CompOk, compSwz, laneRun_append, laneRun_cons, laneRun_nil]
  refine ⟨by simp only [LInstr.step]; rw [m1, a1], fun l x hx => ?_, Nat.le_refl r, fun l => ?_⟩
  · simp only [LInstr.step]
    rw [bvSetLaneReg_of_ne _ _ (show x ≠ r by omega), m2 l x (by omega), a2 l x hx]
  · simp only [LSrc.eval_reg, LInstr.step, bvSetLaneReg_same, LExp.den]
    rw [m3 _, a4 _]

theorem compileE_spec (env : LEnv) (ctx : List Nat) (vals : List LVal) :
    ∀ (e : LExp) (r : Nat) (st : LState), e.scoped ctx.length = true →
      CtxOk ctx vals r st.regs → CompOk env vals r st e (compileE ctx r e) := by
  intro e
  induction e with
  | var i =>
      intro r st hsc hctx
      simp only [LExp.scoped, decide_eq_true_eq] at hsc
      obtain ⟨hlt, hval⟩ := hctx.2 i hsc
      exact ⟨rfl, fun _ _ _ => rfl, Nat.le_of_lt hlt, fun l => hval l⟩
  | imm k => intro r st _ _; exact ⟨rfl, fun _ _ _ => rfl, trivial, fun _ => rfl⟩
  | u32 j => intro r st _ _; exact ⟨rfl, fun _ _ _ => rfl, trivial, fun _ => rfl⟩
  | lane => intro r st _ _; exact ⟨rfl, fun _ _ _ => rfl, trivial, fun _ => rfl⟩
  | wgX => intro r st _ _; exact ⟨rfl, fun _ _ _ => rfl, trivial, fun _ => rfl⟩
  | wgY => intro r st _ _; exact ⟨rfl, fun _ _ _ => rfl, trivial, fun _ => rfl⟩
  | op1 o a iha =>
      intro r st hsc hctx
      simp only [LExp.scoped] at hsc
      exact compOp1_ok env ctx vals o a r _ (fun st' h => iha r st' hsc h) st hctx
  | op2 o a b iha ihb =>
      intro r st hsc hctx
      simp only [LExp.scoped, Bool.and_eq_true] at hsc
      exact compOp2_ok env ctx vals o a b r _ _ (fun st' h => iha r st' hsc.1 h)
        (fun st' h => ihb (r + 1) st' hsc.2 h) st hctx
  | op3 o a b c iha ihb ihc =>
      intro r st hsc hctx
      simp only [LExp.scoped, Bool.and_eq_true] at hsc
      exact compOp3_ok env ctx vals o a b c r _ _ _ (fun st' h => iha r st' hsc.1.1 h)
        (fun st' h => ihb (r + 1) st' hsc.1.2 h) (fun st' h => ihc (r + 2) st' hsc.2 h) st hctx
  | load t a iha =>
      intro r st hsc hctx
      simp only [LExp.scoped] at hsc
      exact compLoad_ok env ctx vals t a r _ (fun st' h => iha r st' hsc h) st hctx
  | swz off a iha =>
      intro r st hsc hctx
      simp only [LExp.scoped] at hsc
      exact compSwz_ok env ctx vals off a r _ (fun st' h => iha r st' hsc h) st hctx

omit [OpLean.Lang.HwFp] in
theorem CtxOk.push {ctx : List Nat} {vals : List LVal} {r x : Nat} {regs : Fin 32 → Nat → BitVec 32}
    (h : CtxOk ctx vals r regs) (v : LVal) (hx : x ≤ r) (hv : ∀ l, regs l x = v l) :
    CtxOk (ctx ++ [x]) (vals ++ [v]) (r + 1) regs := by
  refine ⟨by simp [h.1], fun i hi => ?_⟩
  simp only [List.length_append, List.length_singleton] at hi
  by_cases hil : i < ctx.length
  · have hiv : i < vals.length := h.1 ▸ hil
    rw [List.getElem?_append_left hil, List.getElem?_append_left hiv]
    exact ⟨Nat.lt_succ_of_lt (h.2 i hil).1, (h.2 i hil).2⟩
  · have hi' : i = ctx.length := by omega
    have hiv : i = vals.length := h.1 ▸ hi'
    subst hi'
    rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
      List.getElem?_append_right (Nat.le_of_eq hiv.symm), show ctx.length - vals.length = 0 by omega]
    simp only [List.getElem?_cons_zero, Option.getD_some]
    exact ⟨Nat.lt_succ_of_le hx, hv⟩

theorem compileS_spec (env : LEnv) :
    ∀ (s : LStmt) (ctx : List Nat) (vals : List LVal) (r : Nat) (st : LState),
      s.scoped ctx.length = true → CtxOk ctx vals r st.regs →
      (laneRun env (compileS ctx r s) st).hbm = s.den env vals st.hbm := by
  intro s
  induction s with
  | done => intro ctx vals r st _ _; rfl
  | bind e k ih =>
      intro ctx vals r st hsc hctx
      simp only [LStmt.scoped, Bool.and_eq_true] at hsc
      obtain ⟨e1, e2, e3, e4⟩ := compileE_spec env ctx vals e r st hsc.1 hctx
      set st1 := laneRun env (compileE ctx r e).1 st with hst1
      obtain ⟨m1, m2, m3, m4⟩ := matR_spec env (compileE ctx r e).2 r st1
      set st2 := laneRun env (matR (compileE ctx r e).2 r).1 st1 with hst2
      have hctx2 : CtxOk (ctx ++ [(matR (compileE ctx r e).2 r).2])
          (vals ++ [e.den env st.hbm vals]) (r + 1) st2.regs :=
        (hctx.frame (fun l x hx => by rw [m2 l x (by omega), e2 l x hx])).push _ (m4 e3)
          (fun l => by rw [m3 l, e4 l])
      have hk := ih _ _ (r + 1) st2 (by simpa using hsc.2) hctx2
      simp only [compileS, laneRun_append, LStmt.den]
      rw [← hst1, ← hst2, hk, m1, e1]
  | store t a v k ih =>
      intro ctx vals r st hsc hctx
      simp only [LStmt.scoped, Bool.and_eq_true] at hsc
      obtain ⟨a1, a2, a3, a4⟩ := compileE_spec env ctx vals a r st hsc.1.1 hctx
      set st1 := laneRun env (compileE ctx r a).1 st with hst1
      obtain ⟨m1, m2, m3, m4⟩ := matR_spec env (compileE ctx r a).2 r st1
      set st2 := laneRun env (matR (compileE ctx r a).2 r).1 st1 with hst2
      have hctx2 : CtxOk ctx vals (r + 1) st2.regs :=
        (hctx.frame (fun l x hx => by rw [m2 l x (by omega), a2 l x hx])).mono (Nat.le_succ r)
      obtain ⟨v1, v2, v3, v4⟩ := compileE_spec env ctx vals v (r + 1) st2 hsc.1.2 hctx2
      set st3 := laneRun env (compileE ctx (r + 1) v).1 st2 with hst3
      obtain ⟨n1, n2, n3, _⟩ := matR_spec env (compileE ctx (r + 1) v).2 (r + 1) st3
      set st4 := laneRun env (matR (compileE ctx (r + 1) v).2 (r + 1)).1 st3 with hst4
      have hA : ∀ l, st4.regs l (matR (compileE ctx r a).2 r).2 = a.den env st.hbm vals l := by
        intro l
        have hle := m4 a3
        rw [n2 l _ (by omega), v2 l _ (by omega), m3 l, a4 l]
      have hV : ∀ l, st4.regs l (matR (compileE ctx (r + 1) v).2 (r + 1)).2 =
          v.den env st.hbm vals l := by
        intro l; rw [n3 l, v4 l, m1, a1]
      have hH : st4.hbm = st.hbm := by rw [n1, v1, m1, a1]
      have hctx5 : CtxOk ctx vals r st4.regs :=
        hctx.frame (fun l x hx => by
          rw [n2 l x (by omega), v2 l x (by omega), m2 l x (by omega), a2 l x hx])
      simp only [compileS, laneRun_append, laneRun_cons, laneRun_nil, LStmt.den]
      rw [← hst1, ← hst2, ← hst3, ← hst4]
      rw [ih ctx vals r (LInstr.step env st4 (.gstore (matR (compileE ctx (r + 1) v).2 (r + 1)).2 t
        (matR (compileE ctx r a).2 r).2)) hsc.2 hctx5]
      simp only [LInstr.step]
      rw [hH]
      congr 2
      · funext l; rw [hA l]
      · funext l; rw [hV l]

-- ===========================================================================
-- 4. Kernels from statements
-- ===========================================================================

/-- The lane kernel compiled from a statement. -/
def LaneKernel.ofStmt (name : String) (tensors : List TensorLayout) (u32Params : List String)
    (s : LStmt) : LaneKernel :=
  { name := name, tensors := tensors, u32Params := u32Params, body := compileS [] 0 s }

/-- Decidable gate for a statement kernel: scoping plus the instruction-level gate. -/
def LaneKernel.stmtWf (k : LaneKernel) (s : LStmt) : Bool :=
  s.scoped 0 && k.wf

/-- **Zero-proof functional correctness.** For a statement kernel passing the decidable gate, the
compiled program's final HBM is the statement's denotation. -/
theorem LaneKernel.ofStmt_refines (name : String) (tensors : List TensorLayout)
    (u32Params : List String) (s : LStmt)
    (hwf : (LaneKernel.ofStmt name tensors u32Params s).stmtWf s = true)
    (ptrs : Nat → BitVec 64) (u32s : Nat → BitVec 32) (kernarg : Nat → BitVec 32)
    (hka : HKernelKernargMatches (LaneKernel.ofStmt name tensors u32Params s).shell ptrs u32s kernarg)
    (hbm : BitVec 64 → BitVec 32) (wgX wgY wgZ : BitVec 32) :
    ∃ stF : BvWaveState 32,
      BvCfgExec (compileKernel (LaneKernel.ofStmt name tensors u32Params s).toGKernel)
        (abiInitBvWaveState 32 (LaneKernel.ofStmt name tensors u32Params s).toGKernel.abi hbm kernarg
          wgX wgY wgZ) stF ∧
      stF.hbm = s.den ⟨ptrs, u32s, wgX, wgY⟩ [] hbm := by
  simp only [LaneKernel.stmtWf, Bool.and_eq_true] at hwf
  obtain ⟨stF, hCfg, hH⟩ := LaneKernel.refines _ hwf.2 ptrs u32s kernarg hka hbm wgX wgY wgZ
  refine ⟨stF, hCfg, ?_⟩
  rw [hH]
  exact compileS_spec ⟨ptrs, u32s, wgX, wgY⟩ s [] [] 0 ⟨hbm, fun _ _ => 0#32⟩ hwf.1
    ⟨rfl, fun i hi => absurd hi (Nat.not_lt_zero _)⟩

end OpLean.Llm
