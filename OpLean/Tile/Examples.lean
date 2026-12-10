/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Tile.Typing

/-!
# Tile language: validation programs (`OpLean.Tile.Examples`)

Four kernels written as typed tile programs, each type-checked by kernel evaluation
(`decide +kernel` on `Prog.typeCheck`, hence `WellTyped` by `Prog.typeCheck_iff`):

* `gemm128 epi` — the `128 × 128`-tile BF16 → F32 GEMM with an `EpilogueAst` epilogue on 8 waves
  (2 × 4 WMMA wave grid, K-steps of 32 through two shared tiles), mirroring
  `multi_wave_wmma_gemm128_fast` (`mkFastGemm128Body`): `M = 128·P0`, `N = 128·P1`, `K = 32·P2`,
  grid `P1 × P0`, `Bᵀ` given `N × K`.
* `rmsNorm256` — RMS normalisation of rows of 256 (`x · rcp(Σ x² + eps) · w`, the `rmsNormW`
  dataflow; weights broadcast over rows by a zero-stride view), 4 waves, cross-wave row sum
  through a shared scratch buffer.
* `softmax256` — row softmax of rows of 256 (`exp2(x - max) · rcp(Σ exp2(x - max))`): `f32` max
  reduction, then one element-wise map whose `WordExpr.reduce` is the row all-reduce.
* `flashAttn2` — FlashAttention-2 (`Br = Bc = 64`, `d = 64`, 4 waves, grid heads × query blocks,
  multi-head views by per-block base strides): `S = Q Kᵀ`, online softmax with loop-carried
  fragments `m`, `l`, `O`, `P` packed to bf16 in shared, `O += P V`, final `O · rcp(l)`.
-/

@[expose] public section

namespace OpLean.TileLang

open OpLean.Language

/-- Shorthand for the size parameter `P i` with coefficient `k`. -/
abbrev prm (i : Nat) (k : Nat := 1) : Lin := Lin.param i k

/-! ## 1. GEMM 128 × 128 with epilogue -/

/-- The output view of `gemm128` (`C : M × N`, row-major, block `(bx, by)` owns tile `(by, bx)`). -/
def gemm128CView : GView :=
  { buf := 2, rows := prm 0 128, cols := prm 1 128, rs := prm 1 128,
    ownR := .tile .y 128, ownC := .tile .x 128 }

/-- K-loop body of `gemm128`: stage the `A` and `Bᵀ` K-slices in shared, barrier, WMMA. -/
def gemm128LoopBody : Stmt := Stmt.seqs
  [ .copy (.view 0 { cy := 128 } (AExpr.iter 0 32)) (.sh 0)
  , .copy (.view 1 { cx := 128 } (AExpr.iter 0 32)) (.sh 1)
  , .barrier
  , .gemm (.sh 0) (.sh 1) 0 ]

/-- `C = epi(A · B)` (`A : M × K`, `Bᵀ : N × K`, bf16; `C : M × N`, f32), one `128 × 128` tile per
block, 8 waves on a 2 × 4 WMMA grid. -/
def gemm128 (epi : EpilogueAst) : Prog where
  name := "tile_gemm128"
  waves := 8
  gridX := prm 1
  gridY := prm 0
  bufs := [⟨"A", .bf16, .input⟩, ⟨"B", .bf16, .input⟩, ⟨"C", .f32, .output⟩]
  views :=
    [ { buf := 0, rows := prm 0 128, cols := prm 2 32, rs := prm 2 32 }
    , { buf := 1, rows := prm 1 128, cols := prm 2 32, rs := prm 2 32 }
    , gemm128CView ]
  shared := [⟨128, 32, .bf16, .xorSwizzle 3⟩, ⟨128, 32, .bf16, .xorSwizzle 3⟩]
  frags := [⟨128, 128, .f32, .wmma .c 2 4⟩]
  body := Stmt.seqs
    [ .fill (.fr 0) 0
    , .loop 0 (prm 2) 2 gemm128LoopBody
    , .epi 0 epi
    , .copy (.fr 0) (.view 2 { cy := 128 } { cx := 128 }) ]

theorem gemm128_relu_typeCheck : (gemm128 .relu).typeCheck = true := by decide +kernel
theorem gemm128_id_typeCheck : (gemm128 .id).typeCheck = true := by decide +kernel
theorem gemm128_affine_typeCheck :
    (gemm128 (.seq (.scale 0) (.seq (.bias 1) .relu))).typeCheck = true := by decide +kernel

theorem gemm128_wellTyped (epi : EpilogueAst) (h : (gemm128 epi).typeCheck = true) :
    WellTyped (gemm128 epi) := (Prog.typeCheck_iff _).1 h

/-! ## 2. RMSNorm rows of 256 -/

/-- `y = x · rcp(Σ_row x² + eps) · w` (rows of 256; `eps` = kernel scalar 0; `w` one row broadcast
to all rows by a zero row stride), one row per block, 4 waves. -/
def rmsNorm256 : Prog where
  name := "tile_rmsnorm256"
  waves := 4
  gridX := Lin.const 1
  gridY := prm 0
  bufs := [⟨"X", .f32, .input⟩, ⟨"W", .f32, .input⟩, ⟨"Y", .f32, .output⟩]
  views :=
    [ { buf := 0, rows := prm 0, cols := Lin.const 256, rs := Lin.const 256 }
    , { buf := 1, rows := prm 0, cols := Lin.const 256, rs := [] }
    , { buf := 2, rows := prm 0, cols := Lin.const 256, rs := Lin.const 256, ownR := .tile .y 1 } ]
  shared := [⟨1, 4, .f32, .rowMajor⟩]
  frags :=
    [ ⟨1, 256, .f32, .blk 1 4⟩, ⟨1, 256, .f32, .blk 1 4⟩, ⟨1, 256, .f32, .blk 1 4⟩
    , ⟨1, 1, .f32, .rep⟩, ⟨1, 256, .f32, .blk 1 4⟩ ]
  body := Stmt.seqs
    [ .copy (.view 0 { cy := 1 } {}) (.fr 0)
    , .copy (.view 1 { cy := 1 } {}) (.fr 1)
    , .map 2 (.bin .fmul (.input 0) (.input 0)) [.fr 0]
    , .reduce 3 2 (.word .fsum) .rows (some 0)
    , .map 4 (.bin .fmul (.bin .fmul (.input 0) (.un .rcp (.bin .fadd (.input 1) (.input 2))))
        (.input 3)) [.fr 0, .fr 3 .row, .scalar 0, .fr 1]
    , .copy (.fr 4) (.view 2 { cy := 1 } {}) ]

theorem rmsNorm256_typeCheck : rmsNorm256.typeCheck = true := by decide +kernel

/-! ## 3. Softmax rows of 256 -/

/-- `y = exp2(x - m) · rcp(Σ_row exp2(x - m))`, `m` = row max (`f32` max tree through shared
scratch); the row sum is the all-reduce `WordExpr.reduce` inside the map. -/
def softmax256 : Prog where
  name := "tile_softmax256"
  waves := 4
  gridX := Lin.const 1
  gridY := prm 0
  bufs := [⟨"X", .f32, .input⟩, ⟨"Y", .f32, .output⟩]
  views :=
    [ { buf := 0, rows := prm 0, cols := Lin.const 256, rs := Lin.const 256 }
    , { buf := 1, rows := prm 0, cols := Lin.const 256, rs := Lin.const 256, ownR := .tile .y 1 } ]
  shared := [⟨1, 4, .f32, .rowMajor⟩]
  frags := [⟨1, 256, .f32, .blk 1 4⟩, ⟨1, 1, .f32, .rep⟩, ⟨1, 256, .f32, .blk 1 4⟩]
  body :=
    let e : WordExpr := .un .exp2 (.bin .fsub (.input 0) (.input 1))
    Stmt.seqs
    [ .copy (.view 0 { cy := 1 } {}) (.fr 0)
    , .reduce 1 0 .fmax .rows (some 0)
    , .map 2 (.bin .fmul e (.un .rcp (.reduce .fsum e))) [.fr 0, .fr 1 .row]
    , .copy (.fr 2) (.view 1 { cy := 1 } {}) ]

theorem softmax256_typeCheck : softmax256.typeCheck = true := by decide +kernel

/-! ## 4. FlashAttention-2 -/

/-- FlashAttention-2 forward, one `64 × 64` query block per block (`bx` = head, `by` = query
block), `T = P1` key blocks of 64 (`N = 64 T`), `d = 64`, 4 waves (4 × 1 WMMA grid). Inputs `Q`,
`K` (`N × 64` per head), `Vᵀ` (`64 × N` per head), bf16; output `O` (`N × 64` per head), f32.
The `log2 e / √d` factor is folded into `Q` by the host (as in `Tensor.attention`). -/
def flashAttn2 : Prog where
  name := "tile_flash_attn2"
  waves := 4
  gridX := prm 0
  gridY := prm 1
  bufs := [⟨"Q", .bf16, .input⟩, ⟨"K", .bf16, .input⟩, ⟨"Vt", .bf16, .input⟩, ⟨"O", .f32, .output⟩]
  views :=
    [ { buf := 0, rows := prm 1 64, cols := Lin.const 64, rs := Lin.const 64, bxs := prm 1 4096 }
    , { buf := 1, rows := prm 1 64, cols := Lin.const 64, rs := Lin.const 64, bxs := prm 1 4096 }
    , { buf := 2, rows := Lin.const 64, cols := prm 1 64, rs := prm 1 64, bxs := prm 1 4096 }
    , { buf := 3, rows := prm 1 64, cols := Lin.const 64, rs := Lin.const 64, bxs := prm 1 4096,
        ownR := .tile .y 64 } ]
  shared := [⟨64, 64, .bf16, .xorSwizzle 3⟩, ⟨64, 64, .bf16, .xorSwizzle 3⟩, ⟨64, 64, .bf16, .xorSwizzle 3⟩]
  frags :=
    [ ⟨64, 64, .bf16, .wmma .a 4 1⟩   -- 0 q
    , ⟨64, 64, .f32, .wmma .c 4 1⟩    -- 1 s / p
    , ⟨64, 64, .f32, .wmma .c 4 1⟩    -- 2 o
    , ⟨64, 1, .f32, .rowv 4 1⟩        -- 3 m
    , ⟨64, 1, .f32, .rowv 4 1⟩        -- 4 l
    , ⟨64, 1, .f32, .rowv 4 1⟩        -- 5 m_cur
    , ⟨64, 1, .f32, .rowv 4 1⟩        -- 6 m_new
    , ⟨64, 1, .f32, .rowv 4 1⟩        -- 7 alpha
    , ⟨64, 1, .f32, .rowv 4 1⟩ ]      -- 8 l_cur
  body := Stmt.seqs
    [ .copy (.view 0 { cy := 64 } {}) (.fr 0)
    , .fill (.fr 2) 0
    , .fill (.fr 3) 0xFF800000#32
    , .fill (.fr 4) 0
    , .loop 0 (prm 1) 2 (Stmt.seqs
        [ .copy (.view 1 (AExpr.iter 0 64) {}) (.sh 0)
        , .copy (.view 2 {} (AExpr.iter 0 64)) (.sh 1)
        , .barrier
        , .fill (.fr 1) 0
        , .gemm (.fr 0) (.sh 0) 1
        , .reduce 5 1 .fmax .rows
        , .map 6 (.bin .fmax (.input 0) (.input 1)) [.fr 3, .fr 5]
        , .map 1 (.un .exp2 (.bin .fsub (.input 0) (.input 1))) [.fr 1, .fr 6 .row]
        , .reduce 8 1 (.word .fsum) .rows
        , .map 7 (.un .exp2 (.bin .fsub (.input 0) (.input 1))) [.fr 3, .fr 6]
        , .map 4 (.bin .fadd (.bin .fmul (.input 0) (.input 1)) (.input 2)) [.fr 4, .fr 7, .fr 8]
        , .map 2 (.bin .fmul (.input 0) (.input 1)) [.fr 2, .fr 7 .row]
        , .copy (.fr 1) (.sh 2)
        , .gemm (.sh 2) (.sh 1) 2
        , .map 3 (.input 0) [.fr 6] ])
    , .map 2 (.bin .fmul (.input 0) (.un .rcp (.input 1))) [.fr 2, .fr 4 .row]
    , .copy (.fr 2) (.view 3 { cy := 64 } {}) ]

theorem flashAttn2_typeCheck : flashAttn2.typeCheck = true := by decide +kernel

/-! ## Negative examples (the checker rejects) -/

/-- The GEMM without the barrier between the cooperative shared stores and the WMMA reads: a
cross-wave read/write race on the shared tiles. -/
def gemm128NoBarrier : Prog :=
  { gemm128 .id with
    body := Stmt.seqs
      [ .fill (.fr 0) 0
      , .loop 0 (prm 2) 2 (Stmt.seqs
          [ .copy (.view 0 { cy := 128 } (AExpr.iter 0 32)) (.sh 0)
          , .copy (.view 1 { cx := 128 } (AExpr.iter 0 32)) (.sh 1)
          , .gemm (.sh 0) (.sh 1) 0 ])
      , .copy (.fr 0) (.view 2 { cy := 128 } { cx := 128 }) ] }

theorem gemm128NoBarrier_rejected : gemm128NoBarrier.typeCheck = false := by decide +kernel

/-- The GEMM reading `A` one tile past the end of `K` (`32·k + 32` columns): out of bounds. -/
def gemm128OOB : Prog :=
  { gemm128 .id with
    body := Stmt.seqs
      [ .fill (.fr 0) 0
      , .loop 0 (prm 2) 2 (Stmt.seqs
          [ .copy (.view 0 { cy := 128 } (AExpr.iter 0 32 32)) (.sh 0)
          , .copy (.view 1 { cx := 128 } (AExpr.iter 0 32)) (.sh 1)
          , .barrier
          , .gemm (.sh 0) (.sh 1) 0 ])
      , .copy (.fr 0) (.view 2 { cy := 128 } { cx := 128 }) ] }

theorem gemm128OOB_rejected : gemm128OOB.typeCheck = false := by decide +kernel

/-- The GEMM storing every block's tile at the same place (`C[0, 0]`): ownership violated. -/
def gemm128Overlap : Prog :=
  { gemm128 .id with
    body := Stmt.seqs
      [ .fill (.fr 0) 0
      , .copy (.fr 0) (.view 2 {} {}) ] }

theorem gemm128Overlap_rejected : gemm128Overlap.typeCheck = false := by decide +kernel

/-- Reading the accumulator before initialising it. -/
def gemm128Uninit : Prog :=
  { gemm128 .id with
    body := .copy (.fr 0) (.view 2 { cy := 128 } { cx := 128 }) }

theorem gemm128Uninit_rejected : gemm128Uninit.typeCheck = false := by decide +kernel

end OpLean.TileLang

namespace OpLean.TileLang

/-! Each negative example is rejected for the intended reason (and only that one). -/

theorem gemm128NoBarrier_reason :
    ¬ RaceFree gemm128NoBarrier ∧ ProgOk gemm128NoBarrier ∧
      (check gemm128NoBarrier [] [] gemm128NoBarrier.body).isSome = true := by decide +kernel

theorem gemm128OOB_reason :
    RaceFree gemm128OOB ∧ ProgOk gemm128OOB ∧ (check gemm128OOB [] [] gemm128OOB.body) = none := by
  decide +kernel

theorem gemm128Overlap_reason :
    RaceFree gemm128Overlap ∧ ProgOk gemm128Overlap ∧
      (check gemm128Overlap [] [] gemm128Overlap.body) = none := by decide +kernel

theorem gemm128Uninit_reason :
    RaceFree gemm128Uninit ∧ ProgOk gemm128Uninit ∧
      (check gemm128Uninit [] [] gemm128Uninit.body) = none := by decide +kernel

/-- The race of `gemm128NoBarrier` is in the loop body epoch: wave 0's cooperative store to the
shared `A` tile meets the WMMA reads of the other waves (epochs: `[fill]`, `[store]`, loop body). -/
theorem gemm128NoBarrier_epochs :
    (gemm128NoBarrier.body.epochs.map List.length) = [1, 1, 3] := by decide +kernel

end OpLean.TileLang
