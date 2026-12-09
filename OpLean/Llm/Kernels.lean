/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.Llm.LaneExp

/-!
# LLM inference lane kernels (`OpLean.Llm.Kernels`)

Single-wave RDNA3 kernels written in the lane expression DSL. Together with the verified fast GEMM
(`multi_wave_wmma_gemm128_fast_rdna3`) they cover a Llama-family prefill:

| kernel | op | grid |
|---|---|---|
| `res_rmsnorm_bf16_c{C}` | `h' = h + r` (fp32), `xn = bf16_rne(g · (h' · rsqrt(mean(h'²) + eps)))` | `1 × rows` |
| `rope_bf16`             | interleaved-pair RoPE from fp32 cos/sin tables → bf16, any 2-D layout | `heads × T` |
| `pack_bf16`             | fp32 → bf16 RNE, 2-D affine re-layout (V^T cast, O head merge) | `chunks × rows` |
| `swiglu_bf16`           | `silu(a) · u` → bf16 (`a · rcp(1 + exp2(-a·log2 e))`) | `chunks × rows` |
| `causal_softmax_bf16_c{C}` | causal mask (query position `wgY + qOff`), base-2 softmax, bf16 P | `heads × rows` |

Each lane owns the element pair `(2l, 2l+1)` of a 64-element chunk, so a bf16-packed output dword is
produced by one lane (`v_perm_b32` after the RNE bias `x + 0x7FFF + ((x >> 16) & 1)`).
Constants that are not inline (`> 64`) are kernel `u32` parameters. `rsqrt` is an integer seed plus
three Newton steps (IEEE add/mul only, no transcendental).

Every kernel's functional theorem is an instance of `LaneKernel.ofStmt_refines`: the compiled
program's final HBM equals the statement's denotation.
-/

@[expose] public section

namespace OpLean.Llm

open OpLean OpLean.Lang OpLean.AMDGPU OpLean.High

-- ===========================================================================
-- 1. Builder (de Bruijn levels) and expression helpers
-- ===========================================================================

/-- Statement builder: given the number of bound variables so far, produce the rest. -/
abbrev LB := Nat → LStmt

def LB.run (b : LB) : LStmt := b 0

/-- Bind `e`; the continuation receives the variable's level. -/
def lbind (e : LExp) (k : Nat → LB) : LB := fun n => .bind e (k n (n + 1))

def lstore (t : Nat) (a v : LExp) (k : LB) : LB := fun n => .store t a v (k n)

def ldone : LB := fun _ => .done

namespace E

abbrev v (i : Nat) : LExp := .var i
abbrev c (j : Nat) : LExp := .u32 j
abbrev add (a b : LExp) : LExp := .op2 .add a b
abbrev mul (a b : LExp) : LExp := .op2 .mulLo a b
abbrev bxor (a b : LExp) : LExp := .op2 .xor a b
abbrev band (a b : LExp) : LExp := .op2 .and_ a b
abbrev shr (k : Nat) (a : LExp) : LExp := .op2 .shr (.imm k) a
abbrev shl (k : Nat) (a : LExp) : LExp := .op2 .shl (.imm k) a
abbrev fadd (a b : LExp) : LExp := .op2 .fadd a b
abbrev fsub (a b : LExp) : LExp := .op2 .fsub a b
abbrev fmul (a b : LExp) : LExp := .op2 .fmul a b
abbrev fmax (a b : LExp) : LExp := .op2 .fmax a b
abbrev fma (a b d : LExp) : LExp := .op3 .fma a b d
abbrev exp2 (a : LExp) : LExp := .op1 .exp a
abbrev rcp (a : LExp) : LExp := .op1 .frcp a
abbrev perm (a b s : LExp) : LExp := .op3 .perm a b s
abbrev ld (t : Nat) (a : LExp) : LExp := .load t a

/-- Affine word index `wgX·xs + wgY·ys + lane·2^sh`. -/
def aff (xs ys : LExp) (sh : Nat) : LExp :=
  add (add (mul .wgX xs) (mul .wgY ys)) (if sh = 0 then .lane else shl sh .lane)

/-- RNE bias `((x >> 16) & 1) + (c7fff + x)`; its high half is `bf16_rne(x)`. -/
def rne (c7fff x : LExp) : LExp := add (band (.imm 1) (shr 16 x)) (add c7fff x)

/-- `ds_swizzle` xor-butterfly offsets for wave32 (`xor_mask << 10 | and_mask 0x1F`). -/
def swzXor (k : Nat) : Nat := (k <<< 10) ||| 0x1F

end E

open E

/-- Wave32 xor-butterfly all-reduce with VALU op `o` (5 `ds_swizzle` stages). -/
def butterflyB (o : GValuOp) (x : Nat) (k : Nat → LB) : LB :=
  lbind (.op2 o (v x) (.swz (swzXor 1) (v x))) fun b1 =>
  lbind (.op2 o (v b1) (.swz (swzXor 2) (v b1))) fun b2 =>
  lbind (.op2 o (v b2) (.swz (swzXor 4) (v b2))) fun b3 =>
  lbind (.op2 o (v b3) (.swz (swzXor 8) (v b3))) fun b4 =>
  lbind (.op2 o (v b4) (.swz (swzXor 16) (v b4))) fun b5 =>
  k b5

/-- Pack two fp32 lane values `x0` (even element) and `x1` (odd element) into a bf16x2 dword
(RNE) and store it at byte offset `addr` of tensor `t`. -/
def storePackB (t : Nat) (addr : LExp) (c7fff sel : LExp) (x0 x1 : Nat) (k : LB) : LB :=
  lbind (rne c7fff (v x0)) fun t0 =>
  lbind (rne c7fff (v x1)) fun t1 =>
  lstore t addr (perm (v t1) (v t0) sel) k

-- ===========================================================================
-- 2. pack_bf16: fp32 → bf16 RNE with 2-D affine layouts
-- ===========================================================================

/-- tensors: `0 IN` (fp32), `1 OUT` (bf16x2); u32: `0 xsIn 1 ysIn` (fp32 words),
`2 xsOut 3 ysOut` (bf16x2 words), `4 c7FFF = 0x7FFF`, `5 sel = 0x07060302`.
`OUT[wgX·xsOut + wgY·ysOut + l] = bf16x2(IN[wgX·xsIn + wgY·ysIn + 2l], IN[… + 2l + 1])`. -/
def packBf16Stmt : LStmt := LB.run <|
  lbind (shl 2 (aff (c 0) (c 1) 1)) fun ia =>
  lbind (ld 0 (v ia)) fun x0 =>
  lbind (ld 0 (add (.imm 4) (v ia))) fun x1 =>
  storePackB 1 (shl 2 (aff (c 2) (c 3) 0)) (c 4) (c 5) x0 x1 ldone

def packBf16Tensors : List TensorLayout :=
  [ { name := "IN", dims := [], strides := [], elemBytes := 4, readOnly := true }
  , { name := "OUT", dims := [], strides := [], elemBytes := 2 } ]

def packBf16LK : LaneKernel :=
  LaneKernel.ofStmt "pack_bf16_rdna3" packBf16Tensors
    ["xs_in", "ys_in", "xs_out", "ys_out", "c7fff", "sel"] packBf16Stmt

-- ===========================================================================
-- 3. swiglu_bf16
-- ===========================================================================

/-- tensors: `0 A` (gate, fp32), `1 U` (up, fp32), `2 OUT` (bf16x2); u32: `0 xsIn 1 ysIn`,
`2 xsOut 3 ysOut`, `4 negLog2e = 0xBFB8AA3B`, `5 one = 0x3F800000`, `6 c7FFF`, `7 sel`.
`OUT = bf16x2(a · rcp(1 + exp2(negLog2e · a)) · u)` element-wise. -/
def swigluStmt : LStmt := LB.run <|
  lbind (shl 2 (aff (c 0) (c 1) 1)) fun ia =>
  lbind (ld 0 (v ia)) fun a0 =>
  lbind (ld 0 (add (.imm 4) (v ia))) fun a1 =>
  lbind (fmul (fmul (v a0) (rcp (fadd (c 5) (exp2 (fmul (c 4) (v a0)))))) (ld 1 (v ia))) fun y0 =>
  lbind (fmul (fmul (v a1) (rcp (fadd (c 5) (exp2 (fmul (c 4) (v a1))))))
    (ld 1 (add (.imm 4) (v ia)))) fun y1 =>
  storePackB 2 (shl 2 (aff (c 2) (c 3) 0)) (c 6) (c 7) y0 y1 ldone

def swigluTensors : List TensorLayout :=
  [ { name := "A", dims := [], strides := [], elemBytes := 4, readOnly := true }
  , { name := "U", dims := [], strides := [], elemBytes := 4, readOnly := true }
  , { name := "OUT", dims := [], strides := [], elemBytes := 2 } ]

def swigluLK : LaneKernel :=
  LaneKernel.ofStmt "swiglu_bf16_rdna3" swigluTensors
    ["xs_in", "ys_in", "xs_out", "ys_out", "neg_log2e", "one", "c7fff", "sel"] swigluStmt

-- ===========================================================================
-- 4. rope_bf16
-- ===========================================================================

/-- tensors: `0 X` (fp32), `1 CS` (fp32 interleaved `(cos, sin)` per pair), `2 OUT` (bf16x2);
u32: `0 xsIn 1 ysIn`, `2 ysCs` (CS row stride, row = wgY), `3 xsOut 4 ysOut`, `5 c7FFF`, `6 sel`.
For the pair `(x0, x1)` of lane `l`: `y0 = x0·c − x1·s`, `y1 = x0·s + x1·c` (HF order). -/
def ropeStmt : LStmt := LB.run <|
  lbind (shl 2 (aff (c 0) (c 1) 1)) fun ia =>
  lbind (ld 0 (v ia)) fun x0 =>
  lbind (ld 0 (add (.imm 4) (v ia))) fun x1 =>
  lbind (shl 2 (add (mul .wgY (c 2)) (shl 1 .lane))) fun ca =>
  lbind (ld 1 (v ca)) fun cs =>
  lbind (ld 1 (add (.imm 4) (v ca))) fun sn =>
  lbind (fsub (fmul (v x0) (v cs)) (fmul (v x1) (v sn))) fun y0 =>
  lbind (fadd (fmul (v x0) (v sn)) (fmul (v x1) (v cs))) fun y1 =>
  storePackB 2 (shl 2 (aff (c 3) (c 4) 0)) (c 5) (c 6) y0 y1 ldone

def ropeTensors : List TensorLayout :=
  [ { name := "X", dims := [], strides := [], elemBytes := 4, readOnly := true }
  , { name := "CS", dims := [], strides := [], elemBytes := 4, readOnly := true }
  , { name := "OUT", dims := [], strides := [], elemBytes := 2 } ]

def ropeLK : LaneKernel :=
  LaneKernel.ofStmt "rope_bf16_rdna3" ropeTensors
    ["xs_in", "ys_in", "ys_cs", "xs_out", "ys_out", "c7fff", "sel"] ropeStmt

-- ===========================================================================
-- 5. res_rmsnorm_bf16 (C chunks of 64 elements per row)
-- ===========================================================================

/-- Chunk loop of the residual RMSNorm: per chunk `y = h + r` (stored to `HOUT`), sum of squares. -/
def rmsChunksB : Nat → (ro k256 : Nat) → List (Nat × Nat) → Option Nat →
    (List (Nat × Nat) → Nat → LB) → LB
  | 0, _, _, ys, ss, k => k ys.reverse (ss.getD 0)
  | n + 1, ro, k256, ys, ss, k =>
    lbind (fadd (ld 0 (v ro)) (ld 1 (v ro))) fun y0 =>
    lbind (fadd (ld 0 (add (.imm 4) (v ro))) (ld 1 (add (.imm 4) (v ro)))) fun y1 =>
    lstore 3 (v ro) (v y0) <|
    lstore 3 (add (.imm 4) (v ro)) (v y1) <|
    lbind (match ss with
      | none => fmul (v y0) (v y0)
      | some s => fma (v y0) (v y0) (v s)) fun s0 =>
    lbind (fma (v y1) (v y1) (v s0)) fun s1 =>
    lbind (add (v k256) (v ro)) fun ro' =>
    rmsChunksB n ro' k256 ((y0, y1) :: ys) (some s1) k

/-- Output loop: `xn = bf16x2(((y · rs) · g))` per chunk. -/
def rmsOutB (rs go xo k256 k128 : Nat) : List (Nat × Nat) → LB
  | [] => ldone
  | (y0, y1) :: ys =>
    lbind (fmul (fmul (v y0) (v rs)) (ld 2 (v go))) fun o0 =>
    lbind (fmul (fmul (v y1) (v rs)) (ld 2 (add (.imm 4) (v go)))) fun o1 =>
    storePackB 4 (v xo) (c 8) (c 9) o0 o1 <|
    lbind (add (v k256) (v go)) fun go' =>
    lbind (add (v k128) (v xo)) fun xo' =>
    rmsOutB rs go' xo' k256 k128 ys

/-- One Newton step for `rsqrt`: `y ← y · (1.5 − hm · (y · y))`. -/
def newtonB (y hm : Nat) (k : Nat → LB) : LB :=
  lbind (fmul (v y) (fsub (c 6) (fmul (v hm) (fmul (v y) (v y))))) k

/-- tensors: `0 H`, `1 R`, `2 G` (gain, fp32 `[64C]`), `3 HOUT` (fp32), `4 XN` (bf16x2);
u32: `0 ld` (fp32 row stride, words), `1 ldo` (XN row stride, words), `2 invD = fp32(1/D)`,
`3 eps`, `4 magicP1 = 0x5F375A88`, `5 half = 0x3F000000`, `6 threeHalves = 0x3FC00000`,
`7 allOnes = 0xFFFFFFFF`, `8 c7FFF`, `9 sel`. Row = `wgY`. -/
def resRmsNormStmt (C : Nat) : LStmt := LB.run <|
  lbind (shl 2 (add (mul .wgY (c 0)) (shl 1 .lane))) fun ro =>
  lbind (shl 8 (.imm 1)) fun k256 =>
  rmsChunksB C ro k256 [] none fun ys ss =>
  butterflyB .fadd ss fun S =>
  lbind (fma (v S) (c 2) (c 3)) fun m =>
  lbind (add (c 4) (bxor (c 7) (shr 1 (v m)))) fun y0 =>
  lbind (fmul (c 5) (v m)) fun hm =>
  newtonB y0 hm fun y1 =>
  newtonB y1 hm fun y2 =>
  newtonB y2 hm fun rs =>
  lbind (shl 3 .lane) fun go =>
  lbind (shl 2 (add (mul .wgY (c 1)) .lane)) fun xo =>
  lbind (shl 7 (.imm 1)) fun k128 =>
  rmsOutB rs go xo k256 k128 ys

def resRmsNormTensors : List TensorLayout :=
  [ { name := "H", dims := [], strides := [], elemBytes := 4, readOnly := true }
  , { name := "R", dims := [], strides := [], elemBytes := 4, readOnly := true }
  , { name := "G", dims := [], strides := [], elemBytes := 4, readOnly := true }
  , { name := "HOUT", dims := [], strides := [], elemBytes := 4 }
  , { name := "XN", dims := [], strides := [], elemBytes := 2 } ]

def resRmsNormLK (C : Nat) : LaneKernel :=
  LaneKernel.ofStmt s!"res_rmsnorm_bf16_c{C}_rdna3" resRmsNormTensors
    ["ld", "ldo", "inv_d", "eps", "magic_p1", "half", "three_halves", "all_ones", "c7fff", "sel"]
    (resRmsNormStmt C)

-- ===========================================================================
-- 6. causal_softmax_bf16 (C chunks of 64 keys per row)
-- ===========================================================================

/-- Masked, scaled score of key index var `kk` at byte offset expression `addr`:
`allowed ↔ k ≤ q` (top bit of `k + (−q−1)` clear) → `scale·s`, else `−inf`. -/
def maskedB (nq kk : Nat) (kOff : Nat) (addr : LExp) (k : Nat → LB) : LB :=
  lbind (add (c 4) (shr 31 (add (v nq) (if kOff = 0 then v kk else add (.imm kOff) (v kk)))))
    fun bm =>
  lbind (add (band (bxor (c 4) (v bm)) (fmul (c 2) (ld 0 addr))) (band (c 3) (v bm))) k

def smChunksB : Nat → (so kk nq k256 : Nat) → List (Nat × Nat) → Option Nat →
    (List (Nat × Nat) → Nat → LB) → LB
  | 0, _, _, _, _, xs, mx, k => k xs.reverse (mx.getD 0)
  | n + 1, so, kk, nq, k256, xs, mx, k =>
    maskedB nq kk 0 (v so) fun x0 =>
    maskedB nq kk 1 (add (.imm 4) (v so)) fun x1 =>
    lbind (match mx with
      | none => fmax (v x0) (v x1)
      | some m => fmax (fmax (v m) (v x0)) (v x1)) fun m' =>
    lbind (add (v k256) (v so)) fun so' =>
    lbind (add (.imm 64) (v kk)) fun kk' =>
    smChunksB n so' kk' nq k256 ((x0, x1) :: xs) (some m') k

def smExpB (M : Nat) : List (Nat × Nat) → List (Nat × Nat) → Option Nat →
    (List (Nat × Nat) → Nat → LB) → LB
  | [], ps, sm, k => k ps.reverse (sm.getD 0)
  | (x0, x1) :: xs, ps, sm, k =>
    lbind (exp2 (fsub (v x0) (v M))) fun p0 =>
    lbind (exp2 (fsub (v x1) (v M))) fun p1 =>
    lbind (match sm with
      | none => fadd (v p0) (v p1)
      | some s => fadd (fadd (v s) (v p0)) (v p1)) fun s' =>
    smExpB M xs ((p0, p1) :: ps) (some s') k

def smOutB (r po k128 : Nat) : List (Nat × Nat) → LB
  | [] => ldone
  | (p0, p1) :: ps =>
    lbind (fmul (v p0) (v r)) fun q0 =>
    lbind (fmul (v p1) (v r)) fun q1 =>
    storePackB 1 (v po) (c 5) (c 6) q0 q1 <|
    lbind (add (v k128) (v po)) fun po' =>
    smOutB r po' k128 ps

/-- tensors: `0 S` (fp32 scores), `1 P` (bf16x2 probabilities); u32: `0 ld` (S row stride, words),
`1 ldo` (P row stride, words), `2 scaleLog2e` (fp32), `3 ninf = 0xFF800000`,
`4 allOnes = 0xFFFFFFFF`, `5 c7FFF`, `6 sel`, `7 qOff`, `8 xsIn`, `9 xsOut` (per-head strides).
Row `wgY` of head `wgX`; query position `q = wgY + qOff`; key `k` is masked iff `k > q`. -/
def causalSoftmaxStmt (C : Nat) : LStmt := LB.run <|
  lbind (shl 2 (aff (c 8) (c 0) 1)) fun so =>
  lbind (bxor (c 4) (add (c 7) .wgY)) fun nq =>
  lbind (shl 1 .lane) fun kk =>
  lbind (shl 8 (.imm 1)) fun k256 =>
  smChunksB C so kk nq k256 [] none fun xs mx =>
  butterflyB .fmax mx fun M =>
  smExpB M xs [] none fun ps sm =>
  butterflyB .fadd sm fun L =>
  lbind (rcp (v L)) fun r =>
  lbind (shl 2 (aff (c 9) (c 1) 0)) fun po =>
  lbind (shl 7 (.imm 1)) fun k128 =>
  smOutB r po k128 ps

def causalSoftmaxTensors : List TensorLayout :=
  [ { name := "S", dims := [], strides := [], elemBytes := 4, readOnly := true }
  , { name := "P", dims := [], strides := [], elemBytes := 2 } ]

def causalSoftmaxLK (C : Nat) : LaneKernel :=
  LaneKernel.ofStmt s!"causal_softmax_bf16_c{C}_rdna3" causalSoftmaxTensors
    ["ld", "ldo", "scale_log2e", "ninf", "all_ones", "c7fff", "sel", "q_off", "xs_in", "xs_out"]
    (causalSoftmaxStmt C)

end OpLean.Llm
