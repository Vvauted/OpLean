/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Language.Eval

/-!
# `gpu_program` High-Level Frontend (`OpLean.Language.Syntax`)

Ported directly from `Vvauted/Complexity`'s `source_program` frontend:
- `gpu_program Name where ... end_gpu_program` opens a dedicated namespace `Name` with
  `OpLean.Language`, `OpLean.Language.Gpu`, and `OpLean.Language.Tile` in scope.
- `pureOp` / `sliceBuf_spec` provide clean opaque-friendly equations so algorithm authors
  (human or LLM prover) write idiomatic Lean `do`-notation over borrowed `Buffer` / `MatrixBuf` /
  `SmemBuf` / `Tile2D` handles with ZERO registers, lanes, LDS byte offsets, or `2^32` bounds!
-/

@[expose] public section

namespace OpLean.Language

/-- High-level `gpu_program P where ... end_gpu_program` container (analogous to
`Vvauted/Complexity`'s `source_program`), completely independent of the compiler backend. -/
syntax (name := gpuProgramCmd)
  "gpu_program " ident " where " command* "end_gpu_program" : command

@[macro gpuProgramCmd] meta def expandGpuProgram : Lean.Macro
  | `(gpu_program $name where $cmds:command* end_gpu_program) => do
      let openCmds : Array Lean.Syntax :=
        #[← `(namespace $name),
          ← `(open OpLean.Language),
          ← `(open OpLean.Language.Gpu),
          ← `(open OpLean.Language.Tile)]
      let closeCmd : Array Lean.Syntax := #[← `(end $name)]
      pure (Lean.mkNullNode (openCmds ++ cmds.map (·.raw) ++ closeCmd))
  | _ => Lean.Macro.throwUnsupported

/-- Helper combinator for pure function lifting into `GpuM` with automatic `GpuTriple` rule. -/
def pureOp {α : Type} (v : α) : GpuM α := pure v

@[simp] theorem pureOp_eq {α : Type} (v : α) : pureOp v = pure v := rfl

theorem pureOp_spec {α : Type} (v : α) (P : GpuHeap → Prop) :
    GpuTriple P (pureOp v) (fun a h => P h ∧ a = v) :=
  gpuTriple_pure (fun _ hs => ⟨hs, rfl⟩)

/-- Helper combinator for `Buffer.slice?` inside `GpuM` with automatic `Buffer.contents_slice`! -/
theorem sliceBuf_spec {τ : ScalarTy} (b : Buffer τ) (subOff subLen : Nat) (arr : Array τ.Den)
    (hfit : subOff + subLen ≤ b.len) :
    GpuTriple
      (fun h => b.Contents h arr)
      (Gpu.sliceBuf b subOff subLen)
      (fun s h =>
        b.Contents h arr ∧
        b.slice? subOff subLen = some s ∧
        s.Contents h (arr.extract subOff (subOff + subLen))) := by
  intro h hc
  let s : Buffer τ := { objId := b.objId, offset := b.offset + subOff, len := subLen }
  have hs : b.slice? subOff subLen = some s := by
    simp [Buffer.slice?, hfit, s]
  refine ⟨s, h, ?_, hc, hs, Buffer.contents_slice hc hs⟩
  simp only [GpuM.run, Gpu.sliceBuf, ExceptT.mk, ExceptT.run, hs]

end OpLean.Language
