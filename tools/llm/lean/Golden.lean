import OpLean.Llm.Verified
open OpLean OpLean.Lang OpLean.Llm

/-- LCG -> random normal-range fp32 words. -/
def lcg (s : UInt64) : UInt64 := s * 6364136223846793005 + 1442695040888963407

def genMem (n : Nat) (seed : UInt64) : Array UInt32 := Id.run do
  let mut a : Array UInt32 := Array.mkEmpty n
  let mut s := seed
  for _ in [0:n] do
    s := lcg s
    let r : UInt32 := (s >>> 20).toUInt32
    let sign : UInt32 := (r >>> 31) &&& 1
    let ex : UInt32 := (120 : UInt32) + ((r >>> 23) &&& (15 : UInt32)) % (15 : UInt32)
    let mant : UInt32 := r &&& 0x7FFFFF
    a := a.push ((sign <<< 31) ||| (ex <<< 23) ||| mant)
  return a

def memFn (a : Array UInt32) : BitVec 64 → BitVec 32 := fun addr =>
  let i := addr.toNat / 4
  if h : i < a.size then BitVec.ofNat 32 (a[i]'h).toNat else 0#32

structure Cfg where
  name : String
  stmt : LStmt
  ptrs : List Nat
  u32s : List Nat
  memWords : Nat
  wgs : List (Nat × Nat)
  outWords : Nat → Nat → List Nat

def wordBytes (b : ByteArray) (w : UInt32) : ByteArray :=
  (((b.push (w &&& 0xFF).toUInt8).push ((w >>> 8) &&& 0xFF).toUInt8).push
    ((w >>> 16) &&& 0xFF).toUInt8).push ((w >>> 24) &&& 0xFF).toUInt8

def runCfg (c : Cfg) (seed : UInt64) : IO Unit := do
  let mem := genMem c.memWords seed
  IO.FS.writeBinFile s!"/home/vvauted/expansion/llm/golden/{c.name}.mem" (mem.foldl wordBytes ByteArray.empty)
  let mut lines : Array String := #[]
  for (x, y) in c.wgs do
    let env : LEnv := ⟨fun t => BitVec.ofNat 64 (c.ptrs.getD t 0), fun j => BitVec.ofNat 32 (c.u32s.getD j 0),
      BitVec.ofNat 32 x, BitVec.ofNat 32 y⟩
    let hbm' := c.stmt.den env [] (memFn mem)
    for w in c.outWords x y do
      lines := lines.push s!"[{x},{y},{w},{(hbm' (BitVec.ofNat 64 (4 * w))).toNat}]"
  let js := "{\"name\":\"" ++ c.name ++ "\",\"ptrs\":" ++ toString c.ptrs ++ ",\"u32\":" ++
    toString c.u32s ++ ",\"out\":[" ++ ",".intercalate lines.toList ++ "]}"
  IO.FS.writeFile s!"/home/vvauted/expansion/llm/golden/{c.name}.json" js
  IO.println s!"{c.name}: {lines.size} words"

def c7 : Nat := 0x7FFF
def sel : Nat := 0x07060302

def cfgs : List Cfg := [
  { name := "pack_bf16_rdna3", stmt := packBf16Stmt, ptrs := [0, 16384], u32s := [64, 256, 32, 128, c7, sel],
    memWords := 6144, wgs := [(1, 2), (3, 0)],
    outWords := fun x y => (List.range 32).map fun l => 4096 + 32 * x + 128 * y + l },
  { name := "swiglu_bf16_rdna3", stmt := swigluStmt, ptrs := [0, 4096, 16384],
    u32s := [64, 256, 32, 128, 0xBFB8AA3B, 0x3F800000, c7, sel],
    memWords := 6144, wgs := [(1, 2), (2, 3)],
    outWords := fun x y => (List.range 32).map fun l => 4096 + 32 * x + 128 * y + l },
  { name := "rope_bf16_rdna3", stmt := ropeStmt, ptrs := [0, 4096, 16384],
    u32s := [64, 256, 64, 512, 32, c7, sel],
    memWords := 6144, wgs := [(1, 2), (3, 1)],
    outWords := fun x y => (List.range 32).map fun l => 4096 + 512 * x + 32 * y + l },
  { name := "res_rmsnorm_bf16_c2_rdna3", stmt := resRmsNormStmt 2, ptrs := [0, 2048, 4096, 8192, 12288],
    u32s := [128, 64, 0x3C000000, 0x3727C5AC, 0x5F375A87, 0x3F000000, 0x3FC00000, 0xFFFFFFFF, c7, sel],
    memWords := 4096, wgs := [(0, 1), (0, 3)],
    outWords := fun _ y => ((List.range 128).map fun i => 2048 + 128 * y + i) ++
      ((List.range 64).map fun i => 3072 + 64 * y + i) },
  { name := "causal_softmax_bf16_c2_rdna3", stmt := causalSoftmaxStmt 2, ptrs := [0, 131072],
    u32s := [128, 64, 0x3E38AA3B, 0xFF800000, 0xFFFFFFFF, c7, sel, 0, 8192, 4096],
    memWords := 49152, wgs := [(0, 0), (0, 5), (1, 77), (1, 127)],
    outWords := fun x y => (List.range 64).map fun i => 32768 + 4096 * x + 64 * y + i } ]

def main : IO Unit := do
  IO.FS.createDirAll "/home/vvauted/expansion/llm/golden"
  let mut seed : UInt64 := 12345
  for c in cfgs do
    runCfg c seed
    seed := lcg seed

#eval main
