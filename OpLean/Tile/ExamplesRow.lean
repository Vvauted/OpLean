/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.CompileRow
public import OpLean.Tile.Examples

/-!
# Row programs: RMSNorm and softmax that compile (`OpLean.Tile.ExamplesRow`)

The row-geometry versions of `rmsNorm256` / `softmax256` (`OpLean.Tile.Examples`): one row of 256
`f32` words per workgroup indexed by `bx`, 8 waves (one word per lane). Their bodies are the
originals' dataflow:

* `rmsNormRow256`: `sq = x²`, the cross-wave row `reduce` (per-lane butterfly sum, shared scratch),
  `y = x · rcp(r + eps) · w` with the reduced `1 × 1` vector broadcast by `.row` and `eps` a kernel
  scalar. Differences to `rmsNorm256`: 8 waves instead of 4 (one element per lane), row = `bx`
  instead of `by`, the weight a full `M × 256` matrix instead of a zero-stride broadcast view.
* `softmaxRow256`: `y = exp2(x - s) · rcp(Σ exp2(x - s))` with the shift `s` an input matrix (the
  `softmaxShift` / `exp_sum_norm` form). Difference to `softmax256`: the shift is an input instead
  of the in-kernel `f32` max reduction (the IR has no max butterfly leaf).

See `~/takeover/d3c/NOTES.md` for what the originals still need (a strided / multi-element and a
broadcast scalar load leaf, a max butterfly leaf, each with its machine-level simulation).
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Language

/-- RMSNorm over rows of 256 (`rmsNormW` dataflow), row `bx`, 8 waves. -/
def rmsNormRow256 : Prog where
  name := "tile_rmsnorm256_row"
  «waves» := 8
  gridX := prm 0
  gridY := Lin.const 1
  bufs := [⟨"X", .f32, .input⟩, ⟨"W", .f32, .input⟩, ⟨"Y", .f32, .output⟩]
  views :=
    [ { buf := 0, rows := prm 0, cols := Lin.const 256, rs := Lin.const 256 }
    , { buf := 1, rows := prm 0, cols := Lin.const 256, rs := Lin.const 256 }
    , { buf := 2, rows := prm 0, cols := Lin.const 256, rs := Lin.const 256, ownR := .tile .x 1 } ]
  shared := [⟨1, 8, .f32, .rowMajor⟩]
  frags :=
    [ ⟨1, 256, .f32, .blk 1 8⟩, ⟨1, 256, .f32, .blk 1 8⟩, ⟨1, 256, .f32, .blk 1 8⟩
    , ⟨1, 1, .f32, .rep⟩, ⟨1, 256, .f32, .blk 1 8⟩ ]
  «body» := Stmt.seqs
    [ .copy (.view 0 { cx := 1 } {}) (.fr 0)
    , .copy (.view 1 { cx := 1 } {}) (.fr 1)
    , .map 2 (.bin .fmul (.input 0) (.input 0)) [.fr 0]
    , .reduce 3 2 (.word .fsum) .rows (some 0)
    , .map 4 (.bin .fmul (.bin .fmul (.input 0) (.un .rcp (.bin .fadd (.input 1) (.input 2))))
        (.input 3)) [.fr 0, .fr 3 .row, .scalar 0, .fr 1]
    , .copy (.fr 4) (.view 2 { cx := 1 } {}) ]

/-- Softmax with an explicit shift over rows of 256 (`softmaxShift` dataflow), row `bx`, 8 waves. -/
def softmaxRow256 : Prog where
  name := "tile_softmax256_row"
  «waves» := 8
  gridX := prm 0
  gridY := Lin.const 1
  bufs := [⟨"X", .f32, .input⟩, ⟨"S", .f32, .input⟩, ⟨"Y", .f32, .output⟩]
  views :=
    [ { buf := 0, rows := prm 0, cols := Lin.const 256, rs := Lin.const 256 }
    , { buf := 1, rows := prm 0, cols := Lin.const 256, rs := Lin.const 256 }
    , { buf := 2, rows := prm 0, cols := Lin.const 256, rs := Lin.const 256, ownR := .tile .x 1 } ]
  shared := []
  frags := [⟨1, 256, .f32, .blk 1 8⟩, ⟨1, 256, .f32, .blk 1 8⟩, ⟨1, 256, .f32, .blk 1 8⟩]
  «body» :=
    let e : WordExpr := .un .exp2 (.bin .fsub (.input 0) (.input 1))
    Stmt.seqs
    [ .copy (.view 0 { cx := 1 } {}) (.fr 0)
    , .copy (.view 1 { cx := 1 } {}) (.fr 1)
    , .map 2 (.bin .fmul e (.un .rcp (.reduce .fsum e))) [.fr 0, .fr 1]
    , .copy (.fr 2) (.view 2 { cx := 1 } {}) ]

theorem rmsNormRow256_typeCheck : rmsNormRow256.typeCheck = true := by decide +kernel
theorem softmaxRow256_typeCheck : softmaxRow256.typeCheck = true := by decide +kernel

theorem rmsNormRow256_elabR_isSome : rmsNormRow256.elabR.isSome = true := by decide +kernel
theorem softmaxRow256_elabR_isSome : softmaxRow256.elabR.isSome = true := by decide +kernel

/-- The original examples do not elaborate onto the row fragment either (`rmsNorm256`: 4 waves, row
`by`, zero-stride weight view; `softmax256`: `f32` max reduction). -/
theorem rmsNorm256_elabR_none : rmsNorm256.elabR = none := by decide +kernel
theorem softmax256_elabR_none : softmax256.elabR = none := by decide +kernel

end OpLean.TileLang
