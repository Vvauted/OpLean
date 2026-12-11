/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Semantics
public import OpLean.AMDGPU.HwTarget

/-!
# Tile language: type system (`OpLean.Tile.Typing`)

* **Statement typing** `HasType p σ Γ s Γ'` (declarative, inductive): `σ` = loop iterators in
  scope with their trip counts, `Γ` / `Γ'` = on-chip buffers definitely initialised before / after
  `s` (definite initialisation; reading a buffer requires it in `Γ`). Leaf side conditions
  `LeafOk` (decidable propositions): declared buffers and views, roles (global reads only from
  inputs, writes only to outputs), dtype conversions (`CvtOk`) and MMA dtypes (`MmaOk`), shapes,
  layouts (WMMA operand/accumulator layouts, row/column-vector partners, writable distributions),
  **in-bounds** accesses for unmasked global tiles (`InDim`: the affine origin's upper bound over
  the grid and the trip counts, plus the extent, is below the view's symbolic dimension —
  coefficient-wise, possibly through one launch fact), **ownership** of output stores (`OwnOk`:
  the block writes only inside its own tile of the output view), gather obligations.
* **Effects and race freedom** `RaceFree p`: per wave, every leaf has read/write effects on shared
  buffers and output views as rectangles with affine origins (`effects`); within each barrier
  epoch (`Stmt.epochs`: maximal barrier-free straight-line runs; loops, conditionals and
  cross-wave reductions are implicit barriers) no write of one wave overlaps an access of another
  wave (`Rect.Disj`, exact for rectangles with the same symbolic origin).
* **Resources** `Budget p`: fragment VGPRs + 32 reserved + WMMA operand / staging VGPRs `8·(1 + opRows + opCols)` `≤ 256` per lane, operand registers addressable, shared `≤ 64 KiB`.
* **Program well-formedness** `ProgOk p`: wave count, fragment layouts vs wave grid and shapes,
  output views injective (`cs = 1`, `cols ≤ rs`), written through a single view, whose ownership
  covers every non-trivial grid axis.
* `WellTyped p` and the decidable checker `typeCheck p`, with **`typeCheck_iff`**.
* `LaunchPre p L`: the launch-time facts and gather obligations hold.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Language

/-! ## Helpers -/

/-- Option-guarded proposition. -/
def OptP {α : Type} (o : Option α) (P : α → Prop) : Prop :=
  match o with
  | some a => P a
  | none => False

instance {α : Type} (o : Option α) (P : α → Prop) [∀ a, Decidable (P a)] : Decidable (OptP o P) := by
  cases o <;> dsimp only [OptP] <;> infer_instance

theorem OptP.elim {α : Type} {o : Option α} {P : α → Prop} (h : OptP o P) : ∃ a, o = some a ∧ P a := by
  cases o with
  | none => exact absurd h id
  | some a => exact ⟨a, rfl, h⟩

/-- On-chip buffers. -/
inductive Buf where
  | sh (i : Nat)
  | fr (i : Nat)
  deriving Repr, DecidableEq, Inhabited

abbrev Scope := List (Nat × Lin)
abbrev Ctx := List Buf

def wavesOk (n : Nat) : Prop := n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 8 ∨ n = 16

/-- `a ≤ b` coefficient-wise, directly or through one launch fact. -/
def LeF (facts : List (Lin × Lin)) (a b : Lin) : Prop :=
  Lin.Le a b ∨ ∃ f ∈ facts, Lin.Le a f.1 ∧ Lin.Le f.2 b

instance (facts : List (Lin × Lin)) (a b : Lin) : Decidable (LeF facts a b) := by
  dsimp only [LeF]; infer_instance

theorem LeF.eval_le {facts : List (Lin × Lin)} {a b : Lin} (h : LeF facts a b) {P : Nat → Nat}
    (hf : ∀ f ∈ facts, f.1.eval P ≤ f.2.eval P) : a.eval P ≤ b.eval P := by
  rcases h with h | ⟨f, hf', h1, h2⟩
  · exact h.eval_le P
  · exact (h1.eval_le P).trans ((hf f hf').trans (h2.eval_le P))

/-- **In-bounds**: `e + ext ≤ d` for every block of the grid and every iterator value of scope
`σ` (under the launch facts). -/
def InDim (p : Prog) (σ : Scope) (e : AExpr) (ext : Nat) (d : Lin) : Prop :=
  OptP (e.hi p.gridX p.gridY σ) fun h =>
    LeF p.facts (Lin.add h (Lin.const ext)) (Lin.add d (Lin.const e.slack))

instance (p : Prog) (σ : Scope) (e : AExpr) (ext : Nat) (d : Lin) : Decidable (InDim p σ e ext d) := by
  dsimp only [InDim]; infer_instance

theorem InDim.bound {p : Prog} {σ : Scope} {e : AExpr} {ext : Nat} {d : Lin} (h : InDim p σ e ext d)
    {P : Nat → Nat} (hf : ∀ f ∈ p.facts, f.1.eval P ≤ f.2.eval P) {bx by_ : Nat} {I : Nat → Nat}
    (hr : AExpr.InRange P p.gridX p.gridY σ bx by_ I) : e.eval bx by_ I + ext ≤ d.eval P := by
  obtain ⟨hh, hhi, hle⟩ := OptP.elim h
  have h1 := AExpr.eval_add_slack_le hhi hr
  have h2 := hle.eval_le hf
  rw [Lin.eval_add, Lin.eval_add, Lin.eval_const, Lin.eval_const] at h2
  omega

/-- Every iterator with a nonzero coefficient is in scope. -/
def VarsOk (σ : Scope) (e : AExpr) : Prop := (AExpr.tripsOf σ 0 e.its).isSome = true

/-- Ownership of a store along one axis of an output view. -/
def OwnOk (p : Prog) (σ : Scope) (o : Own) (e : AExpr) (ext : Nat) : Prop :=
  match o with
  | .full => e.cx = 0 ∧ e.cy = 0
  | .tile .x T => e.cx = T ∧ e.cy = 0 ∧ InDim p σ { e with cx := 0 } ext (Lin.const T)
  | .tile .y T => e.cy = T ∧ e.cx = 0 ∧ InDim p σ { e with cy := 0 } ext (Lin.const T)

instance (p : Prog) (σ : Scope) (o : Own) (e : AExpr) (ext : Nat) : Decidable (OwnOk p σ o e ext) := by
  rcases o with _ | ⟨_ | _, T⟩ <;> dsimp only [OwnOk] <;> infer_instance

/-- Implemented dtype conversions (extension point). -/
def CvtOk (s d : DType) : Prop := s = d ∨ (s = .bf16 ∧ d = .f32) ∨ (s = .f32 ∧ d = .bf16)

/-- Implemented MMA dtype triples (extension point: `f16`, `i8 → i32`). -/
def MmaOk (a b c : DType) : Prop := a = .bf16 ∧ b = .bf16 ∧ c = .f32

instance (s d : DType) : Decidable (CvtOk s d) := by dsimp only [CvtOk]; infer_instance
instance (a b c : DType) : Decidable (MmaOk a b c) := by dsimp only [MmaOk]; infer_instance

/-- `n` is a power of two. -/
def PowTwo (n : Nat) : Prop := 2 ^ Nat.log2 n = n

instance (n : Nat) : Decidable (PowTwo n) := by dsimp only [PowTwo]; infer_instance

/-! ## Layouts -/

/-- Writable (non-replicated) distributions. -/
def FLayout.Writable : FLayout → Prop
  | .blk _ _ | .wmma .c _ _ => True
  | _ => False

instance (l : FLayout) : Decidable l.Writable := by
  rcases l with ⟨_, _⟩ | ⟨_ | _ | _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | _ <;> dsimp only [FLayout.Writable] <;> infer_instance

/-- Per-wave owned region `(row offset, col offset, height, width)` of an `R × C` fragment. -/
def FLayout.region (l : FLayout) (R C w : Nat) : Nat × Nat × Nat × Nat :=
  match l with
  | .blk wr wc | .wmma .c wr wc => ((w / wc) * (R / wr), (w % wc) * (C / wc), R / wr, C / wc)
  | .wmma .a wr wc | .rowv wr wc => ((w / wc) * (R / wr), 0, R / wr, C)
  | .wmma .b _ wc => ((w % wc) * (R / wc), 0, R / wc, C)
  | .colv _ wc => (0, (w % wc) * (C / wc), R, C / wc)
  | .rep => (0, 0, R, C)

/-- Well-formedness of a fragment declaration for a workgroup of `waves` waves. -/
def FBuf.WF (waves : Nat) (f : FBuf) : Prop :=
  match f.layout with
  | .blk wr wc => wr * wc = waves ∧ f.rows % wr = 0 ∧ f.cols % wc = 0
  | .wmma .a wr wc => wr * wc = waves ∧ f.rows % (16 * wr) = 0 ∧ f.cols % 16 = 0
  | .wmma .b wr wc => wr * wc = waves ∧ f.rows % (16 * wc) = 0 ∧ f.cols % 16 = 0
  | .wmma .c wr wc => wr * wc = waves ∧ f.rows % (16 * wr) = 0 ∧ f.cols % (16 * wc) = 0
  | .rowv wr wc => wr * wc = waves ∧ f.rows % wr = 0 ∧ f.cols = 1
  | .colv wr wc => wr * wc = waves ∧ f.cols % wc = 0 ∧ f.rows = 1
  | .rep => True

instance (waves : Nat) (f : FBuf) : Decidable (f.WF waves) := by
  rcases f with ⟨R, C, dt, ⟨_, _⟩ | ⟨_ | _ | _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | _⟩ <;> dsimp only [FBuf.WF] <;> infer_instance

/-- VGPRs per lane of a fragment. -/
def FBuf.vgprs (f : FBuf) : Nat :=
  match f.layout with
  | .wmma .a wr _ => f.rows / (16 * wr) * (f.cols / 16) * 8
  | .wmma .b _ wc => f.rows / (16 * wc) * (f.cols / 16) * 8
  | .wmma .c wr wc => f.rows / (16 * wr) * (f.cols / (16 * wc)) * 8
  | .blk wr wc => (f.rows / wr * (f.cols / wc) + 31) / 32
  -- C-layout row vector: a lane holds every other row of its wave's rows (`wmmaRowOf`)
  | .rowv wr _ => (f.rows / wr + 1) / 2
  | .colv _ wc => f.cols / wc
  | .rep => f.rows * f.cols

def SBuf.bytes (s : SBuf) : Nat := s.rows * s.cols * s.dt.bytes

/-- Row-vector partner layouts of a distribution (`R × 1` operands broadcast along rows). -/
def RowPartner : FLayout → FLayout → Prop
  | .blk wr wc, l | .wmma .c wr wc, l | .rowv wr wc, l => l = .rowv wr wc
  | _, _ => False

/-- Column-vector partner layouts. -/
def ColPartner : FLayout → FLayout → Prop
  | .blk wr wc, l | .wmma .c wr wc, l | .colv wr wc, l => l = .colv wr wc
  | _, _ => False

instance (a b : FLayout) : Decidable (RowPartner a b) := by
  rcases a with ⟨_, _⟩ | ⟨_ | _ | _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | _ <;> dsimp only [RowPartner] <;> infer_instance
instance (a b : FLayout) : Decidable (ColPartner a b) := by
  rcases a with ⟨_, _⟩ | ⟨_ | _ | _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | _ <;> dsimp only [ColPartner] <;> infer_instance

/-! ## Word expressions -/

def wInputsBelow (k : Nat) : WordExpr → Prop
  | .input t => t < k
  | .un _ a | .reduce _ a => wInputsBelow k a
  | .bin _ a b => wInputsBelow k a ∧ wInputsBelow k b
  | .fma a b c => wInputsBelow k a ∧ wInputsBelow k b ∧ wInputsBelow k c
  | .cond _ t e => wInputsBelow k t ∧ wInputsBelow k e

instance wInputsBelow.dec (k : Nat) : (e : WordExpr) → Decidable (wInputsBelow k e)
  | .input t => by dsimp only [wInputsBelow]; infer_instance
  | .un _ a | .reduce _ a => by dsimp only [wInputsBelow]; exact wInputsBelow.dec k a
  | .bin _ a b => by
      dsimp only [wInputsBelow]; haveI := wInputsBelow.dec k a; haveI := wInputsBelow.dec k b; infer_instance
  | .fma a b c => by
      dsimp only [wInputsBelow]; haveI := wInputsBelow.dec k a; haveI := wInputsBelow.dec k b
      haveI := wInputsBelow.dec k c; infer_instance
  | .cond _ t e => by
      dsimp only [wInputsBelow]; haveI := wInputsBelow.dec k t; haveI := wInputsBelow.dec k e; infer_instance

def wHasReduce : WordExpr → Bool
  | .input _ => false
  | .un _ a => wHasReduce a
  | .reduce _ _ => true
  | .bin _ a b => wHasReduce a || wHasReduce b
  | .fma a b c => wHasReduce a || wHasReduce b || wHasReduce c
  | .cond _ t e => wHasReduce t || wHasReduce e

/-! ## Leaf side conditions -/

namespace Prog

variable (p : Prog) (σ : Scope) (Γ : Ctx)

/-- Readable source location. -/
def SrcOk (mask : Bool) (R C : Nat) : Loc → Prop
  | .sh s => s < p.shared.length ∧ Buf.sh s ∈ Γ
  | .fr f => f < p.frags.length ∧ Buf.fr f ∈ Γ
  | .view v r c => OptP (p.viewBuf v) fun VB => VB.2.role = .input ∧
      (mask = true ∨ (InDim p σ r R VB.1.rows ∧ InDim p σ c C VB.1.cols))
  | .gather v idx ir ic c => OptP (p.viewBuf v) fun VB => OptP (p.viewBuf idx) fun XB =>
      VB.2.role = .input ∧ XB.2.role = .input ∧ InDim p σ ir R XB.1.rows ∧
      InDim p σ ic 1 XB.1.cols ∧ (mask = true ∨ (InDim p σ c C VB.1.cols ∧ (v, idx) ∈ p.gathers))

instance (mask : Bool) (R C : Nat) (l : Loc) : Decidable (p.SrcOk σ Γ mask R C l) := by
  cases l <;> dsimp only [SrcOk] <;> infer_instance

/-- Writable destination location. -/
def DstOk (mask : Bool) (R C : Nat) : Loc → Prop
  | .sh s => s < p.shared.length
  | .fr f => f < p.frags.length
  | .view v r c => OptP (p.viewBuf v) fun VB => VB.2.role = .output ∧
      (mask = true ∨ (InDim p σ r R VB.1.rows ∧ InDim p σ c C VB.1.cols)) ∧
      OwnOk p σ VB.1.ownR r R ∧ OwnOk p σ VB.1.ownC c C
  | .gather .. => False

instance (mask : Bool) (R C : Nat) (l : Loc) : Decidable (p.DstOk σ mask R C l) := by
  cases l <;> dsimp only [DstOk] <;> infer_instance

/-- Distribution of a copy over the waves is realisable. -/
def CopyDistOk (R : Nat) : Loc → Loc → Prop
  | .fr f, .fr g => (p.frags[f]?).map (·.layout) = (p.frags[g]?).map (·.layout)
  | .fr _, _ => True
  | _, .fr g => OptP p.frags[g]? fun F => F.layout.Writable
  | _, _ => R % p.waves = 0

instance (R : Nat) (d s : Loc) : Decidable (p.CopyDistOk R d s) := by
  cases d <;> cases s <;> dsimp only [CopyDistOk] <;> infer_instance

/-- Initialised on-chip operand. -/
def OnChipIn : Loc → Prop
  | .sh s => Buf.sh s ∈ Γ
  | .fr f => Buf.fr f ∈ Γ
  | _ => False

instance (l : Loc) : Decidable (OnChipIn Γ l) := by cases l <;> dsimp only [OnChipIn] <;> infer_instance

/-- Layout of a fragment operand. -/
def OpLayout : Loc → FLayout → Prop
  | .fr f, l => OptP p.frags[f]? fun F => F.layout = l
  | .sh _, _ => True
  | _, _ => False

instance (a : Loc) (l : FLayout) : Decidable (p.OpLayout a l) := by
  cases a <;> dsimp only [OpLayout] <;> infer_instance

def GemmLayoutOk (a b : Loc) (Fc : FBuf) : Prop :=
  match Fc.layout with
  | .wmma .c wr wc => p.OpLayout a (.wmma .a wr wc) ∧ p.OpLayout b (.wmma .b wr wc)
  | _ => False

instance (a b : Loc) (Fc : FBuf) : Decidable (p.GemmLayoutOk a b Fc) := by
  rcases Fc with ⟨R, C, dt, ⟨_, _⟩ | ⟨_ | _ | _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | _⟩ <;> dsimp only [GemmLayoutOk] <;> infer_instance

def BcastOk (Fd F : FBuf) : Bcast → Prop
  | .full => F.rows = Fd.rows ∧ F.cols = Fd.cols ∧ F.layout = Fd.layout
  | .row => F.rows = Fd.rows ∧ F.cols = 1 ∧ (F.layout = .rep ∨ RowPartner Fd.layout F.layout)
  | .col => F.cols = Fd.cols ∧ F.rows = 1 ∧ (F.layout = .rep ∨ ColPartner Fd.layout F.layout)

instance (Fd F : FBuf) (b : Bcast) : Decidable (BcastOk Fd F b) := by
  cases b <;> dsimp only [BcastOk] <;> infer_instance

def OperandOk (Fd : FBuf) : Operand → Prop
  | .fr f bc => Buf.fr f ∈ Γ ∧ OptP p.frags[f]? fun F => F.dt.isWord = true ∧ BcastOk Fd F bc
  | _ => True

instance (Fd : FBuf) (o : Operand) : Decidable (p.OperandOk Γ Fd o) := by
  cases o <;> dsimp only [OperandOk] <;> infer_instance

/-- Scratch buffer of a cross-wave reduction. -/
def ScratchOk (need : Bool) (n : Nat) : Option Nat → Prop
  | some s => OptP p.shared[s]? fun S => S.dt = .f32 ∧ n ≤ S.rows * S.cols
  | none => need = false

instance (need : Bool) (n : Nat) (o : Option Nat) : Decidable (p.ScratchOk need n o) := by
  cases o <;> dsimp only [ScratchOk] <;> infer_instance

/-- Shapes of a reduction. -/
def RedShapeOk (Fs Fd : FBuf) : RedDim → Prop
  | .rows => Fd.rows = Fs.rows ∧ Fd.cols = 1 ∧ PowTwo Fs.cols
  | .cols => Fd.cols = Fs.cols ∧ Fd.rows = 1 ∧ PowTwo Fs.rows

instance (Fs Fd : FBuf) (dim : RedDim) : Decidable (RedShapeOk Fs Fd dim) := by
  cases dim <;> dsimp only [RedShapeOk] <;> infer_instance

/-- Layouts of a reduction (result partner layout, scratch for cross-wave reductions). -/
def RedLayoutOk (Fs Fd : FBuf) (scratch : Option Nat) : FLayout → RedDim → Prop
  | .blk wr wc, .rows | .wmma .c wr wc, .rows =>
      (Fd.layout = .rowv wr wc ∨ Fd.layout = .rep) ∧
        p.ScratchOk (decide (1 < wc)) (Fs.rows * wc) scratch
  | .blk wr wc, .cols | .wmma .c wr wc, .cols =>
      (Fd.layout = .colv wr wc ∨ Fd.layout = .rep) ∧
        p.ScratchOk (decide (1 < wr)) (Fs.cols * wr) scratch
  | .rep, _ => Fd.layout = .rep ∧ p.ScratchOk false 0 scratch
  | _, _ => False

instance (Fs Fd : FBuf) (scratch : Option Nat) (l : FLayout) (dim : RedDim) :
    Decidable (p.RedLayoutOk Fs Fd scratch l dim) := by
  rcases l with ⟨_, _⟩ | ⟨_ | _ | _, _, _⟩ | ⟨_, _⟩ | ⟨_, _⟩ | _ <;> cases dim <;> dsimp only [RedLayoutOk] <;> infer_instance

def ReduceOk (Fs Fd : FBuf) (dim : RedDim) (scratch : Option Nat) : Prop :=
  RedShapeOk Fs Fd dim ∧ p.RedLayoutOk Fs Fd scratch Fs.layout dim

instance (Fs Fd : FBuf) (dim : RedDim) (scratch : Option Nat) :
    Decidable (p.ReduceOk Fs Fd dim scratch) := by
  dsimp only [ReduceOk]; infer_instance

end Prog

/-- Leaf statements. -/
def Stmt.isLeaf : Stmt → Bool
  | .copy .. | .fill .. | .gemm .. | .map .. | .epi .. | .reduce .. => true
  | _ => false

/-- Side conditions of a leaf statement. -/
def LeafOk (p : Prog) (σ : Scope) (Γ : Ctx) : Stmt → Prop
  | .copy src dst mask =>
      OptP (p.copyShape src dst) fun RC => OptP (p.locDt src) fun ds => OptP (p.locDt dst) fun dd =>
        p.SrcOk σ Γ mask RC.1 RC.2 src ∧ p.DstOk σ mask RC.1 RC.2 dst ∧ CvtOk ds dd ∧
        (p.locShape src = none ∨ p.locShape src = some RC) ∧ p.CopyDistOk RC.1 dst src
  | .fill dst _ =>
      OptP (p.locShape dst) fun RC => p.DstOk σ false RC.1 RC.2 dst ∧
        (match dst with
         | .sh _ => RC.1 % p.waves = 0
         | _ => True)
  | .gemm a b c =>
      OptP (p.locShape a) fun MK => OptP (p.locShape b) fun NK => OptP (p.locDt a) fun da =>
        OptP (p.locDt b) fun db => OptP p.frags[c]? fun Fc =>
          Prog.OnChipIn Γ a ∧ Prog.OnChipIn Γ b ∧ Buf.fr c ∈ Γ ∧ MK.2 = NK.2 ∧ MK.2 % 16 = 0 ∧
          Fc.rows = MK.1 ∧ Fc.cols = NK.1 ∧ MmaOk da db Fc.dt ∧ p.GemmLayoutOk a b Fc
  | .map dst e ops =>
      OptP p.frags[dst]? fun Fd => Fd.dt.isWord = true ∧ wInputsBelow ops.length e ∧
        (wHasReduce e = true → 2 ≤ Fd.cols ∧ PowTwo Fd.cols) ∧ ∀ o ∈ ops, p.OperandOk Γ Fd o
  | .epi f _ => OptP p.frags[f]? fun F => F.dt.isWord = true ∧ Buf.fr f ∈ Γ
  | .reduce dst src _ dim scratch =>
      OptP p.frags[src]? fun Fs => OptP p.frags[dst]? fun Fd =>
        Buf.fr src ∈ Γ ∧ Fs.dt.isWord = true ∧ Fd.dt.isWord = true ∧ p.ReduceOk Fs Fd dim scratch
  | _ => False

instance (p : Prog) (σ : Scope) (Γ : Ctx) (s : Stmt) : Decidable (LeafOk p σ Γ s) := by
  cases s with
  | fill dst w => cases dst <;> dsimp only [LeafOk] <;> infer_instance
  | _ => dsimp only [LeafOk]; infer_instance

/-- Context after writing a location. -/
def Loc.outCtx (Γ : Ctx) : Loc → Ctx
  | .sh s => Γ.insert (.sh s)
  | .fr f => Γ.insert (.fr f)
  | _ => Γ

/-- Context after a leaf. -/
def leafOut : Stmt → Ctx → Ctx
  | .copy _ dst _, Γ => dst.outCtx Γ
  | .fill dst _, Γ => dst.outCtx Γ
  | .map dst _ _, Γ => Γ.insert (.fr dst)
  | .reduce dst _ _ _ (some s), Γ => (Γ.insert (.fr dst)).filter (· ≠ .sh s)
  | .reduce dst _ _ _ none, Γ => Γ.insert (.fr dst)
  | _, Γ => Γ

/-- Uniform conditions are well scoped. -/
def CondOk (σ : Scope) : Cond → Prop
  | .le a b => VarsOk σ a ∧ VarsOk σ b
  | .lt a _ => VarsOk σ a

instance (σ : Scope) (c : Cond) : Decidable (CondOk σ c) := by
  cases c <;> dsimp only [CondOk, VarsOk] <;> infer_instance

/-! ## Statement typing -/

/-- **Declarative statement typing** `σ; Γ ⊢ s ⊣ Γ'`. -/
inductive HasType (p : Prog) : Scope → Ctx → Stmt → Ctx → Prop where
  | skip {σ Γ} : HasType p σ Γ .skip Γ
  | barrier {σ Γ} : HasType p σ Γ .barrier Γ
  | seq {σ Γ Γ₁ Γ₂ a b} : HasType p σ Γ a Γ₁ → HasType p σ Γ₁ b Γ₂ → HasType p σ Γ (.seq a b) Γ₂
  | loop {σ Γ Γ' it trips st body} : it ∉ σ.map Prod.fst →
      HasType p ((it, trips) :: σ) Γ body Γ' → (∀ x ∈ Γ, x ∈ Γ') →
      HasType p σ Γ (.loop it trips st body) Γ
  | ite {σ Γ Γ₁ Γ₂ c t e} : CondOk σ c → HasType p σ Γ t Γ₁ → HasType p σ Γ e Γ₂ →
      HasType p σ Γ (.ite c t e) (Γ₁.filter (· ∈ Γ₂))
  | leaf {σ Γ s} : s.isLeaf = true → LeafOk p σ Γ s → HasType p σ Γ s (leafOut s Γ)

/-- **Decidable statement checker.** -/
def check (p : Prog) : Scope → Ctx → Stmt → Option Ctx
  | _, Γ, .skip => some Γ
  | _, Γ, .barrier => some Γ
  | σ, Γ, .seq a b => (check p σ Γ a).bind fun Γ₁ => check p σ Γ₁ b
  | σ, Γ, .loop it trips _ body =>
      if it ∉ σ.map Prod.fst then
        match check p ((it, trips) :: σ) Γ body with
        | some Γ' => if ∀ x ∈ Γ, x ∈ Γ' then some Γ else none
        | none => none
      else none
  | σ, Γ, .ite c t e =>
      if CondOk σ c then
        match check p σ Γ t, check p σ Γ e with
        | some Γ₁, some Γ₂ => some (Γ₁.filter (· ∈ Γ₂))
        | _, _ => none
      else none
  | σ, Γ, s@(.copy ..) | σ, Γ, s@(.fill ..) | σ, Γ, s@(.gemm ..) | σ, Γ, s@(.map ..)
  | σ, Γ, s@(.epi ..) | σ, Γ, s@(.reduce ..) =>
      if LeafOk p σ Γ s then some (leafOut s Γ) else none

theorem check_leaf (p : Prog) (σ : Scope) (Γ Γ' : Ctx) (s : Stmt) (hs : s.isLeaf = true) :
    check p σ Γ s = some Γ' ↔ (LeafOk p σ Γ s ∧ leafOut s Γ = Γ') := by
  cases s <;> simp_all [check, Stmt.isLeaf]

theorem leaf_cases {s : Stmt} (hs : s.isLeaf = true) {p σ Γ Γ'} (h : HasType p σ Γ s Γ') :
    LeafOk p σ Γ s ∧ leafOut s Γ = Γ' := by
  cases h with
  | leaf _ hl => exact ⟨hl, rfl⟩
  | _ => simp [Stmt.isLeaf] at hs

/-- **The checker decides the declarative statement typing.** -/
theorem check_iff (p : Prog) : ∀ (s : Stmt) (σ : Scope) (Γ Γ' : Ctx),
    check p σ Γ s = some Γ' ↔ HasType p σ Γ s Γ'
  | .skip, σ, Γ, Γ' => by
      simp only [check, Option.some.injEq]
      constructor
      · rintro rfl; exact .skip
      · intro h; cases h with
        | skip => rfl
        | leaf hs _ => simp [Stmt.isLeaf] at hs
  | .barrier, σ, Γ, Γ' => by
      simp only [check, Option.some.injEq]
      constructor
      · rintro rfl; exact .barrier
      · intro h; cases h with
        | barrier => rfl
        | leaf hs _ => simp [Stmt.isLeaf] at hs
  | .seq a b, σ, Γ, Γ' => by
      simp only [check, Option.bind_eq_some_iff]
      constructor
      · rintro ⟨Γ₁, h1, h2⟩
        exact .seq ((check_iff p a σ Γ Γ₁).1 h1) ((check_iff p b σ Γ₁ Γ').1 h2)
      · intro h; cases h with
        | seq h1 h2 => exact ⟨_, (check_iff p a σ Γ _).2 h1, (check_iff p b σ _ Γ').2 h2⟩
        | leaf hs _ => simp [Stmt.isLeaf] at hs
  | .loop it trips st body, σ, Γ, Γ' => by
      simp only [check]
      constructor
      · intro h
        split at h
        · rename_i hit
          split at h
          · rename_i Γb hb
            split at h
            · rename_i hsub
              simp only [Option.some.injEq] at h; subst h
              exact .loop hit ((check_iff p body _ Γ Γb).1 hb) hsub
            · simp at h
          · simp at h
        · simp at h
      · intro h; cases h with
        | loop hit hb hsub =>
            rw [if_pos hit, (check_iff p body _ Γ _).2 hb]
            simp only [if_pos hsub]
        | leaf hs _ => simp [Stmt.isLeaf] at hs
  | .ite c t e, σ, Γ, Γ' => by
      simp only [check]
      constructor
      · intro h
        split at h
        · rename_i hc
          split at h
          · rename_i Γ₁ Γ₂ h1 h2
            simp only [Option.some.injEq] at h; subst h
            exact .ite hc ((check_iff p t σ Γ Γ₁).1 h1) ((check_iff p e σ Γ Γ₂).1 h2)
          · simp at h
        · simp at h
      · intro h; cases h with
        | ite hc h1 h2 =>
            rw [if_pos hc, (check_iff p t σ Γ _).2 h1, (check_iff p e σ Γ _).2 h2]
        | leaf hs _ => simp [Stmt.isLeaf] at hs
  | .copy a b m, σ, Γ, Γ' => leaf_iff p _ σ Γ Γ' rfl
  | .fill a b, σ, Γ, Γ' => leaf_iff p _ σ Γ Γ' rfl
  | .gemm a b c, σ, Γ, Γ' => leaf_iff p _ σ Γ Γ' rfl
  | .map a b c, σ, Γ, Γ' => leaf_iff p _ σ Γ Γ' rfl
  | .epi a b, σ, Γ, Γ' => leaf_iff p _ σ Γ Γ' rfl
  | .reduce a b c d e, σ, Γ, Γ' => leaf_iff p _ σ Γ Γ' rfl
where
  leaf_iff (p : Prog) (s : Stmt) (σ : Scope) (Γ Γ' : Ctx) (hs : s.isLeaf = true) :
      check p σ Γ s = some Γ' ↔ HasType p σ Γ s Γ' := by
    rw [check_leaf p σ Γ Γ' s hs]
    constructor
    · rintro ⟨hl, rfl⟩; exact .leaf hs hl
    · exact leaf_cases hs

/-! ## Effects and race freedom -/

/-- Memory spaces tracked by the effect system: shared buffers and output buffers (through a
view; inputs are read-only and fragments are private). -/
inductive Space where
  | sh (s : Nat)
  | gl (buf view : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- Certainly different memory. -/
def Space.apart : Space → Space → Bool
  | .sh a, .sh b => a != b
  | .gl a _, .gl b _ => a != b
  | _, _ => true

/-- A rectangle of a memory space with affine origin. -/
structure Rect where
  sp : Space
  r : AExpr
  c : AExpr
  h : Nat
  w : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Symbolic (non-constant) part of an affine index. -/
def AExpr.sym (e : AExpr) : AExpr := { e with c := 0 }

def AExpr.shift (e : AExpr) (d : Nat) : AExpr := { e with c := e.c + d }

/-- **Disjointness** of two effect rectangles for every block and iterator value: different
memory, or the same view/buffer with equal symbolic origins and constant-separated extents. -/
def Rect.Disj (a b : Rect) : Prop :=
  a.sp.apart b.sp = true ∨
  (a.sp = b.sp ∧ a.r.sym = b.r.sym ∧ a.c.sym = b.c.sym ∧
    (a.r.c + a.h ≤ b.r.c ∨ b.r.c + b.h ≤ a.r.c ∨ a.c.c + a.w ≤ b.c.c ∨ b.c.c + b.w ≤ a.c.c))

instance (a b : Rect) : Decidable (a.Disj b) := by dsimp only [Rect.Disj]; infer_instance

/-- Cells of a rectangle under block ids and iterator values. -/
def Rect.Cell (a : Rect) (bx by_ : Nat) (I : Nat → Nat) (sp : Space) (i j : Nat) : Prop :=
  a.sp = sp ∧ a.r.eval bx by_ I ≤ i ∧ i < a.r.eval bx by_ I + a.h ∧
    a.c.eval bx by_ I ≤ j ∧ j < a.c.eval bx by_ I + a.w

theorem AExpr.eval_sym (e : AExpr) (bx by_ : Nat) (I : Nat → Nat) :
    e.eval bx by_ I = e.c + e.sym.eval bx by_ I := by
  simp [AExpr.eval, AExpr.sym]; omega

/-- **Soundness of `Rect.Disj`**: disjoint rectangles share no cell, for every block and every
iterator valuation (for the same space; `apart` spaces are different memory). -/
theorem Rect.Disj.sound {a b : Rect} (h : a.Disj b) (hsp : a.sp.apart b.sp = false)
    (bx by_ : Nat) (I : Nat → Nat) (sp : Space) (i j : Nat) :
    ¬ (a.Cell bx by_ I sp i j ∧ b.Cell bx by_ I sp i j) := by
  rintro ⟨⟨-, ha1, ha2, ha3, ha4⟩, ⟨-, hb1, hb2, hb3, hb4⟩⟩
  rcases h with h | ⟨-, hr, hc, hsep⟩
  · rw [h] at hsp; exact absurd hsp (by simp)
  · rw [AExpr.eval_sym a.r, hr] at ha1 ha2
    rw [AExpr.eval_sym a.c, hc] at ha3 ha4
    rw [AExpr.eval_sym b.r] at hb1 hb2
    rw [AExpr.eval_sym b.c] at hb3 hb4
    omega

namespace Prog

variable (p : Prog)

/-- Per-wave region of a copy: the fragment's distribution if an endpoint is a fragment, else a
cooperative row split over the waves. -/
def copyRegion (src dst : Loc) (R C w : Nat) : Nat × Nat × Nat × Nat :=
  match dst, src with
  | .fr f, _ | _, .fr f =>
      match p.frags[f]? with
      | some F => F.layout.region R C w
      | none => (0, 0, R, C)
  | _, _ => (w * (R / p.waves), 0, R / p.waves, C)

/-- Effect rectangle of a location for a region (`none`: untracked). -/
def locRect (l : Loc) (reg : Nat × Nat × Nat × Nat) : Option Rect :=
  match l with
  | .sh s => some ⟨.sh s, AExpr.k reg.1, AExpr.k reg.2.1, reg.2.2.1, reg.2.2.2⟩
  | .view v r c =>
      match p.viewBuf v with
      | some (V, B) =>
          if B.role = .output then some ⟨.gl V.buf v, r.shift reg.1, c.shift reg.2.1, reg.2.2.1, reg.2.2.2⟩
          else none
      | none => none
  | _ => none

/-- **Per-wave effects** `(reads, writes)` of wave `w` executing a leaf. -/
def effects : Stmt → Nat → List Rect × List Rect
  | .copy src dst _, w =>
      match p.copyShape src dst with
      | some (R, C) =>
          let reg := p.copyRegion src dst R C w
          ((p.locRect src reg).toList, (p.locRect dst reg).toList)
      | none => ([], [])
  | .fill dst _, w =>
      match p.locShape dst with
      | some (R, C) => ([], (p.locRect dst (w * (R / p.waves), 0, R / p.waves, C)).toList)
      | none => ([], [])
  | .gemm a b c, w =>
      match p.frags[c]?, p.locShape a, p.locShape b with
      | some Fc, some (M, K), some (N, _) =>
          match Fc.layout with
          | .wmma .c wr wc =>
              ((p.locRect a ((w / wc) * (M / wr), 0, M / wr, K)).toList ++
                (p.locRect b ((w % wc) * (N / wc), 0, N / wc, K)).toList, [])
          | _ => ([], [])
      | _, _, _ => ([], [])
  | _, _ => ([], [])

/-- **Race freedom of one barrier epoch**: no write of a wave meets an access of another wave. -/
def EpochOk (e : List Stmt) : Prop :=
  ∀ s₁ ∈ e, ∀ s₂ ∈ e, ∀ w₁, w₁ < p.waves → ∀ w₂, w₂ < p.waves → w₁ ≠ w₂ →
    ∀ r₁ ∈ (p.effects s₁ w₁).2, ∀ r₂ ∈ (p.effects s₂ w₂).1 ++ (p.effects s₂ w₂).2, r₁.Disj r₂

instance (e : List Stmt) : Decidable (p.EpochOk e) := by dsimp only [EpochOk]; infer_instance

end Prog

/-- Straight-line items of a statement (`none` = barrier / control-flow boundary). -/
def Stmt.flat : Stmt → List (Option Stmt)
  | .skip => []
  | .seq a b => a.flat ++ b.flat
  | .barrier | .loop .. | .ite .. => [none]
  | .reduce _ _ _ _ (some _) => [none]
  | .map d e ops => if wHasReduce e then [none] else [some (.map d e ops)]
  | s => [some s]

/-- Maximal barrier-free runs. -/
def splitRuns : List (Option Stmt) → List Stmt → List (List Stmt)
  | [], cur => [cur]
  | none :: xs, cur => cur :: splitRuns xs []
  | some s :: xs, cur => splitRuns xs (cur ++ [s])

/-- Epochs nested in loops and branches. -/
def Stmt.inner : Stmt → List (List Stmt)
  | .seq a b => a.inner ++ b.inner
  | .loop _ _ _ body => splitRuns body.flat [] ++ body.inner
  | .ite _ t e => splitRuns t.flat [] ++ t.inner ++ splitRuns e.flat [] ++ e.inner
  | _ => []

/-- **Barrier epochs** of a statement. -/
def Stmt.epochs (s : Stmt) : List (List Stmt) := splitRuns s.flat [] ++ s.inner

/-- Race freedom of a program. -/
def RaceFree (p : Prog) : Prop := ∀ e ∈ p.body.epochs, p.EpochOk e

instance (p : Prog) : Decidable (RaceFree p) := by dsimp only [RaceFree]; infer_instance

/-! ## Program-level conditions -/

def Own.usesAxis : Own → Axis → Bool
  | .tile a _, b => a == b
  | .full, _ => false

/-- A per-block base stride `S` separates the blocks' views (row stride a constant `k`, view
extent `k · rows ≤ S`). -/
def SepBy (rs rows S : Lin) : Prop :=
  match rs with
  | [k] => Lin.Le (Lin.smul k rows) S
  | _ => False

instance (rs rows S : Lin) : Decidable (SepBy rs rows S) := by
  rcases rs with _ | ⟨k, _ | _⟩ <;> dsimp only [SepBy] <;> infer_instance

/-- Output views: injective row-major-like (`cs = 1`, `cols ≤ rs`); every non-trivial grid axis
is covered by the ownership spec (block stride zero) or separates the blocks by a block stride. -/
def OutViewOk (p : Prog) (v : GView) : Prop :=
  v.cs = Lin.const 1 ∧ Lin.Le v.cols v.rs ∧
  (p.gridX = Lin.const 1 ∨ (v.bxs = [] ∧ (v.ownR.usesAxis .x = true ∨ v.ownC.usesAxis .x = true)) ∨
    (v.bys = [] ∧ SepBy v.rs v.rows v.bxs)) ∧
  (p.gridY = Lin.const 1 ∨ (v.bys = [] ∧ (v.ownR.usesAxis .y = true ∨ v.ownC.usesAxis .y = true)) ∨
    (v.bxs = [] ∧ SepBy v.rs v.rows v.bys))

instance (p : Prog) (v : GView) : Decidable (OutViewOk p v) := by dsimp only [OutViewOk]; infer_instance

/-- **Program well-formedness.** -/
def ProgOk (p : Prog) : Prop :=
  wavesOk p.waves ∧ (∀ f ∈ p.frags, f.WF p.waves) ∧
  (∀ v ∈ p.views, OptP p.bufs[v.buf]? fun B => B.role = .output → OutViewOk p v) ∧
  (∀ b, b < p.bufs.length → OptP p.bufs[b]? fun B =>
    B.role = .output → (p.views.filter (·.buf == b)).length ≤ 1)

instance (p : Prog) : Decidable (ProgOk p) := by dsimp only [ProgOk, wavesOk]; infer_instance

/-- WMMA sub-tile rows per wave of a fragment (`0` for the other layouts). -/
def FBuf.subRows (f : FBuf) : Nat :=
  match f.layout with
  | .wmma _ wr _ => f.rows / (16 * wr)
  | _ => 0

/-- WMMA sub-tile columns per wave of a fragment (`0` for the other layouts). -/
def FBuf.subCols (f : FBuf) : Nat :=
  match f.layout with
  | .wmma _ _ wc => f.cols / (16 * wc)
  | _ => 0

/-- WMMA operand rows / columns of the program's GEMMs (widest fragment). -/
def Prog.opRows (p : Prog) : Nat := (p.frags.map FBuf.subRows).foldr max 0
def Prog.opCols (p : Prog) : Nat := (p.frags.map FBuf.subCols).foldr max 0

/-- **Resource budget**: fragment VGPRs + 32 reserved (addresses, loop counters, …) + the staging
and WMMA operand VGPRs `8·(1 + opRows + opCols)` (one `A` operand per sub-tile row, one `B` operand
per sub-tile column, HBM staging / epilogue registers) `≤ gfx1100.vgprs` per lane; operand registers
addressable (`opRows + opCols ≤ regMapOperandSlots`); shared memory `≤ gfx1100.ldsBytes`. The `32` reserved
VGPRs and the operand slots are implementation limits of the fixed register map (`RegMapLimits`). -/
def Budget (p : Prog) : Prop :=
  (p.frags.map FBuf.vgprs).sum + regMapReservedVgprs + 8 * (1 + p.opRows + p.opCols) ≤ OpLean.AMDGPU.gfx1100.vgprs ∧
    p.opRows + p.opCols ≤ regMapOperandSlots ∧
    (p.shared.map SBuf.bytes).sum ≤ OpLean.AMDGPU.gfx1100.ldsBytes

instance (p : Prog) : Decidable (Budget p) := by dsimp only [Budget]; infer_instance

/-- **Well-typed program.** -/
def WellTyped (p : Prog) : Prop :=
  ProgOk p ∧ (∃ Γ, HasType p [] [] p.body Γ) ∧ RaceFree p ∧ Budget p

/-- **The decidable type checker.** -/
def Prog.typeCheck (p : Prog) : Bool :=
  decide (ProgOk p) && (check p [] [] p.body).isSome && decide (RaceFree p) && decide (Budget p)

theorem Prog.typeCheck_iff (p : Prog) : p.typeCheck = true ↔ WellTyped p := by
  unfold Prog.typeCheck WellTyped
  simp only [Bool.and_eq_true, decide_eq_true_eq, Option.isSome_iff_exists, check_iff]
  constructor
  · rintro ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩; exact ⟨h1, h2, h3, h4⟩
  · rintro ⟨h1, h2, h3, h4⟩; exact ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩

/-- **Launch precondition**: launch facts and gather obligations. -/
def LaunchPre (p : Prog) (L : Launch) : Prop :=
  (∀ f ∈ p.facts, f.1.eval L.P ≤ f.2.eval L.P) ∧
  ∀ g ∈ p.gathers, OptP (p.viewBuf g.1) fun VB => OptP (p.viewBuf g.2) fun XB =>
    ∀ bx by_ i j, XB.1.Inb L.P i j → (L.G XB.1.buf (XB.1.elem L.P bx by_ i j)).toNat < VB.1.rows.eval L.P

end OpLean.TileLang
