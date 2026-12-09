import OpLean.Llm.Verified
open OpLean OpLean.Lang OpLean.Llm

def opName : GValuOp → String
  | .mov => "mov" | .add => "add" | .xor => "xor" | .fma => "fma" | .exp => "exp" | .perm => "perm"
  | .and_ => "and" | .shr => "shr" | .shl => "shl" | .mulLo => "mullo" | .lshlAdd => "lshladd"
  | .madU24 => "madu24" | .fadd => "fadd" | .fsub => "fsub" | .fmul => "fmul" | .fmax => "fmax" | .frcp => "frcp"

partial def expJ : LExp → String
  | .var i => s!"[\"var\",{i}]"
  | .imm k => s!"[\"imm\",{k}]"
  | .u32 j => s!"[\"u32\",{j}]"
  | .lane => "[\"lane\"]"
  | .wgX => "[\"wgx\"]"
  | .wgY => "[\"wgy\"]"
  | .op1 o a => s!"[\"op\",\"{opName o}\",{expJ a}]"
  | .op2 o a b => s!"[\"op\",\"{opName o}\",{expJ a},{expJ b}]"
  | .op3 o a b c => s!"[\"op\",\"{opName o}\",{expJ a},{expJ b},{expJ c}]"
  | .load t a => s!"[\"load\",{t},{expJ a}]"
  | .swz off a => s!"[\"swz\",{off},{expJ a}]"

partial def stmtJ : LStmt → List String
  | .done => []
  | .bind e k => s!"[\"bind\",{expJ e}]" :: stmtJ k
  | .store t a v k => s!"[\"store\",{t},{expJ a},{expJ v}]" :: stmtJ k

def kJ (k : LaneKernel) (s : LStmt) : String :=
  let ts := ",".intercalate (k.tensors.map (fun t => s!"\"{t.name}\""))
  let us := ",".intercalate (k.u32Params.map (fun u => s!"\"{u}\""))
  "{\"name\":\"" ++ k.name ++ "\",\"tensors\":[" ++ ts ++ "],\"u32\":[" ++ us ++ "],\"ninstr\":" ++ toString k.body.length ++ ",\"stmt\":[\n" ++ ",\n".intercalate (stmtJ s) ++ "]}"

def all : List (LaneKernel × LStmt) :=
  [(packBf16LK, packBf16Stmt), (swigluLK, swigluStmt), (ropeLK, ropeStmt),
   (resRmsNormLK 2, resRmsNormStmt 2), (resRmsNormLK 10, resRmsNormStmt 10),
   (causalSoftmaxLK 2, causalSoftmaxStmt 2), (causalSoftmaxLK 4, causalSoftmaxStmt 4),
   (causalSoftmaxLK 8, causalSoftmaxStmt 8)]

def main : IO Unit := do
  for (k, s) in all do
    IO.FS.writeFile s!"/home/vvauted/expansion/llm/runtime/kernels/{k.name}.json" (kJ k s)
  IO.println "ok"
#eval main
