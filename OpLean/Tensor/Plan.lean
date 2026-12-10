/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tensor.Spec
public import OpLean.Grid.GridSound

/-!
# Host plans over tensor buffers (`OpLean.Tensor.Plan`)

A **host plan** is a sequence of kernel launches (`Node`s) over named tensor buffers. Each buffer
`b` is a typed matrix view (`Buffer`: view + element type, with its footprint and encoding
predicate `Buffer.Holds`); several names may share memory (buffer reuse). Each node reads its
input buffers, writes its output buffer, has a tensor-level operator `op` (a function of the
environment of tensor values) and an execution relation `exec` on HBMs — for a kernel launch,
`GridRun`: *any complete concurrent grid execution of the emitted binary*.

* `Node.Realizes`: whenever the HBM holds the node's inputs, every execution ends with the output
  buffer holding `op env`, and changes nothing outside the output footprint (the tensor theorems
  of `GemmTensor` / `LaneTensor` give exactly this).
* `evalPlan`: the **dataflow (denotational) semantics** — fold the operators over the environment.
* `Live`: live-buffer analysis (a buffer is live before a node if the node reads it, or it is live
  after the node and is not the node's output).
* `LifetimeOK`: the **aliasing / lifetime condition** — each node's output footprint is disjoint
  from every *other* buffer that is live after it. Buffers whose lifetimes do not overlap may share
  memory.

`plan_sound`: if every node realises its operator and the plan satisfies `LifetimeOK`, then from
any initial HBM holding the plan's live-in buffers, **every** execution of the plan's launches
ends with every requested output buffer holding the value computed by the dataflow semantics,
i.e. the composition of the operator specifications; `plan_frame`: memory outside all output
footprints is unchanged.
-/

@[expose] public section

namespace OpLean.Tensor

open OpLean.Lang
open OpLean.Grid

/-- A typed tensor value. -/
inductive TVal where
  | f32 (T : MatF32)
  | bf16 (T : MatBf16)

/-- A tensor buffer: a matrix view and its element type. -/
structure Buffer where
  view : MatView
  dtype : DType

/-- Footprint of a buffer. -/
def Buffer.foot (b : Buffer) : BitVec 64 → Prop :=
  match b.dtype with
  | .f32 => footF32 b.view
  | .bf16x2 => footBf16 b.view

/-- The HBM holds the tensor value `v` in buffer `b` (element types must agree). -/
def Buffer.Holds (b : Buffer) (h : HBM) : TVal → Prop
  | .f32 T => b.dtype = .f32 ∧ HoldsF32 h b.view T
  | .bf16 T => b.dtype = .bf16x2 ∧ HoldsBf16 h b.view T

theorem Buffer.holds_congr {b : Buffer} {h h' : HBM} {v : TVal}
    (hag : ∀ a, b.foot a → h a = h' a) (hH : b.Holds h v) : b.Holds h' v := by
  cases v with
  | f32 T =>
      obtain ⟨hd, hT⟩ := hH
      refine ⟨hd, holdsF32_congr (fun a ha => hag a ?_) hT⟩
      simp only [Buffer.foot, hd]; exact ha
  | bf16 T =>
      obtain ⟨hd, hT⟩ := hH
      refine ⟨hd, holdsBf16_congr (fun a ha => hag a ?_) hT⟩
      simp only [Buffer.foot, hd]; exact ha

/-- One node of a host plan (one kernel launch). -/
structure Node (B : Type) where
  ins : List B
  out : B
  op : (B → TVal) → TVal
  exec : HBM → HBM → Prop

/-- The node's launch realises its operator on buffers `buf`. -/
def Node.Realizes {B : Type} (buf : B → Buffer) (n : Node B) : Prop :=
  ∀ (h h' : HBM) (env : B → TVal), n.exec h h' → (∀ b ∈ n.ins, (buf b).Holds h (env b)) →
    (buf n.out).Holds h' (n.op env) ∧ ∀ a, ¬ (buf n.out).foot a → h' a = h a

/-- Executions of a plan: the launches run one after the other, each from the HBM the previous
one left. -/
def Execs {B : Type} : List (Node B) → HBM → HBM → Prop
  | [], h, h' => h' = h
  | n :: ns, h, h'' => ∃ h', n.exec h h' ∧ Execs ns h' h''

variable {B : Type} [DecidableEq B]

/-- **Dataflow semantics** of a plan on an environment of tensor values. -/
def evalPlan : List (Node B) → (B → TVal) → (B → TVal)
  | [], env => env
  | n :: ns, env => evalPlan ns (Function.update env n.out (n.op env))

/-- Live buffers before a plan suffix, given the requested outputs `outs`. -/
def Live (outs : List B) : List (Node B) → B → Prop
  | [], b => b ∈ outs
  | n :: ns, b => b ∈ n.ins ∨ (b ≠ n.out ∧ Live outs ns b)

/-- **Aliasing / lifetime condition**: each node's output footprint is disjoint from every other
buffer that is live after it. -/
def LifetimeOK (buf : B → Buffer) (outs : List B) : List (Node B) → Prop
  | [] => True
  | n :: ns => (∀ b, Live outs ns b → b ≠ n.out → ∀ a, (buf n.out).foot a → ¬ (buf b).foot a) ∧
      LifetimeOK buf outs ns

/-- **Soundness of host plans**: every execution of the launches yields, in every requested output
buffer, the dataflow (composed-operator) value. -/
theorem plan_sound (buf : B → Buffer) (outs : List B) :
    ∀ (ns : List (Node B)), (∀ n ∈ ns, n.Realizes buf) → LifetimeOK buf outs ns →
    ∀ (h₀ hN : HBM) (env₀ : B → TVal),
      (∀ b, Live outs ns b → (buf b).Holds h₀ (env₀ b)) → Execs ns h₀ hN →
      ∀ b ∈ outs, (buf b).Holds hN (evalPlan ns env₀ b)
  | [], _, _, h₀, hN, env₀, hInit, hE, b, hb => by
      simp only [Execs] at hE
      subst hE
      exact hInit b hb
  | n :: ns, hR, ⟨hL, hLs⟩, h₀, hN, env₀, hInit, ⟨h₁, hE₁, hEs⟩, b, hb => by
      obtain ⟨hOut, hFr⟩ := hR n (List.mem_cons_self) h₀ h₁ env₀ hE₁
        (fun b' hb' => hInit b' (Or.inl hb'))
      refine plan_sound buf outs ns (fun n' hn' => hR n' (List.mem_cons_of_mem _ hn')) hLs h₁ hN
        _ ?_ hEs b hb
      intro b' hb'
      by_cases he : b' = n.out
      · subst he
        simp only [Function.update_self]
        exact hOut
      · rw [Function.update_of_ne he]
        exact Buffer.holds_congr (fun a ha => (hFr a (fun hOa => hL b' hb' he a hOa ha)).symm)
          (hInit b' (Or.inr ⟨he, hb'⟩))

/-- **Frame of host plans** (from realisation): memory outside the footprints of all launched
outputs is unchanged by every execution. -/
theorem plan_frame_of_realizes (buf : B → Buffer) (outs : List B) :
    ∀ (ns : List (Node B)), (∀ n ∈ ns, n.Realizes buf) → LifetimeOK buf outs ns →
    ∀ (h₀ hN : HBM) (env₀ : B → TVal),
      (∀ b, Live outs ns b → (buf b).Holds h₀ (env₀ b)) → Execs ns h₀ hN →
      ∀ a, (∀ n ∈ ns, ¬ (buf n.out).foot a) → hN a = h₀ a
  | [], _, _, h₀, hN, env₀, _, hE, a, _ => by simp only [Execs] at hE; rw [hE]
  | n :: ns, hR, ⟨hL, hLs⟩, h₀, hN, env₀, hInit, ⟨h₁, hE₁, hEs⟩, a, ha => by
      obtain ⟨hOut, hFr⟩ := hR n (List.mem_cons_self) h₀ h₁ env₀ hE₁
        (fun b' hb' => hInit b' (Or.inl hb'))
      rw [plan_frame_of_realizes buf outs ns (fun n' hn' => hR n' (List.mem_cons_of_mem _ hn')) hLs
        h₁ hN (Function.update env₀ n.out (n.op env₀)) ?_ hEs a
        (fun n' hn' => ha n' (List.mem_cons_of_mem _ hn'))]
      · exact hFr a (ha n List.mem_cons_self)
      · intro b' hb'
        by_cases he : b' = n.out
        · subst he
          simp only [Function.update_self]
          exact hOut
        · rw [Function.update_of_ne he]
          exact Buffer.holds_congr (fun a ha => (hFr a (fun hOa => hL b' hb' he a hOa ha)).symm)
            (hInit b' (Or.inr ⟨he, hb'⟩))

/-- **Frame of host plans**: memory outside the footprints of all launched outputs is unchanged. -/
theorem plan_frame (buf : B → Buffer) :
    ∀ (ns : List (Node B)), (∀ n ∈ ns, ∀ (h h' : HBM), n.exec h h' →
        ∀ a, ¬ (buf n.out).foot a → h' a = h a) →
    ∀ (h₀ hN : HBM), Execs ns h₀ hN → ∀ a, (∀ n ∈ ns, ¬ (buf n.out).foot a) → hN a = h₀ a
  | [], _, h₀, hN, hE, a, _ => by simp only [Execs] at hE; rw [hE]
  | n :: ns, hR, h₀, hN, ⟨h₁, hE₁, hEs⟩, a, ha => by
      rw [plan_frame buf ns (fun n' hn' => hR n' (List.mem_cons_of_mem _ hn')) h₁ hN hEs a
        (fun n' hn' => ha n' (List.mem_cons_of_mem _ hn'))]
      exact hR n List.mem_cons_self h₀ h₁ hE₁ a (ha n List.mem_cons_self)

variable [HwFp]

/-- The execution relation of a kernel launch: **any complete concurrent grid execution** of the
program `prog` from the launch states `launch g h`. -/
def GridRun {N NW : Nat} (prog : Cdna3Program)
    (launch : Fin N → HBM → BvWorkgroupState NW 32) (h h' : HBM) : Prop :=
  ∃ gsF : InflightGridState N NW 32, GridComplete gsF ∧ InflightGridExec prog (gridInit launch h) gsF ∧
    gsF.hbm = h'

end OpLean.Tensor
