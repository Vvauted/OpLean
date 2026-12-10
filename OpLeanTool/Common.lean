/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Lean.Data.Json
import OpLean.AMDGPU.Cdna3DecodeCore
import OpLeanTool.ProcWrap

namespace OpLeanTool

def trimStr (s : String) : String :=
  s.trimAscii.toString

def dropStr (s : String) (n : Nat) : String :=
  (s.drop n).toString

def takeStr (s : String) (n : Nat) : String :=
  (s.take n).toString

def dropEndStr (s : String) (n : Nat) : String :=
  let cs := s.toList
  String.ofList (cs.take (cs.length - n))

def takeEndStr (s : String) (n : Nat) : String :=
  let cs := s.toList
  String.ofList (cs.drop (cs.length - n))

def dropRightWhile (s : String) (p : Char → Bool) : String :=
  String.ofList (s.toList.reverse.dropWhile p |>.reverse)

def dropLeftWhile (s : String) (p : Char → Bool) : String :=
  String.ofList (s.toList.dropWhile p)

def splitOnce? (s sep : String) : Option (String × String) :=
  if sep.isEmpty then none
  else
    match s.splitOn sep with
    | [] | [_] => none
    | head :: rest => some (head, sep.intercalate rest)

def findSubstr? (haystack needle : String) : Option Nat :=
  if needle.isEmpty then some 0
  else
    match haystack.splitOn needle with
    | [] | [_] => none
    | head :: _ => some head.length

def splitWs (s : String) : List String :=
  go s.toList [] []
where
  go : List Char → List Char → List String → List String
    | [], cur, acc =>
        let acc' := if cur.isEmpty then acc else String.ofList cur.reverse :: acc
        acc'.reverse
    | c :: cs, cur, acc =>
        if c == ' ' || c == '\t' || c == '\n' || c == '\r' then
          let acc' := if cur.isEmpty then acc else String.ofList cur.reverse :: acc
          go cs [] acc'
        else
          go cs (c :: cur) acc

def splitFirstWs (s : String) : String × String :=
  let t := dropLeftWhile s (fun c => c == ' ' || c == '\t' || c == '\r')
  let headChars := t.toList.takeWhile (fun c => c != ' ' && c != '\t' && c != '\r' && c != '\n')
  let restChars := t.toList.dropWhile (fun c => c != ' ' && c != '\t' && c != '\r' && c != '\n')
  let rest := trimStr (String.ofList restChars)
  (String.ofList headChars, rest)

def stripCBlockComments (s : String) : String :=
  let bs := s.toUTF8
  let n := bs.size
  let rec loop (i : Nat) (inBlk : Bool) (out : ByteArray) : ByteArray :=
    if i >= n then out
    else if inBlk then
      let b := bs.get! i
      if b == 42 && i + 1 < n && bs.get! (i + 1) == 47 then -- "*/"
        loop (i + 2) false out
      else if b == 10 then -- preserve '\n'
        loop (i + 1) true (out.push 10)
      else
        loop (i + 1) true out
    else
      let b := bs.get! i
      if b == 47 && i + 1 < n && bs.get! (i + 1) == 42 then -- "/*"
        loop (i + 2) true out
      else
        loop (i + 1) false (out.push b)
  match String.fromUTF8? (loop 0 false ByteArray.empty) with
  | some res => res
  | none => s

def stripLineComment (s delim : String) : String × String :=
  match splitOnce? s delim with
  | some (lhs, rhs) => (trimStr lhs, trimStr rhs)
  | none => (trimStr s, "")

def hexDigit? (c : Char) : Option Nat :=
  if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c && c ≤ 'f' then some (10 + c.toNat - 'a'.toNat)
  else if 'A' ≤ c && c ≤ 'F' then some (10 + c.toNat - 'A'.toNat)
  else none

def parseHexNat? (s : String) : Option Nat :=
  let t := trimStr s
  let body :=
    if t.startsWith "0x" || t.startsWith "0X" then dropStr t 2
    else t
  if body.isEmpty then none
  else
    body.toList.foldlM (fun acc c =>
      hexDigit? c |>.map (fun d => acc * 16 + d)) 0

def parseBinNat? (s : String) : Option Nat :=
  let t := trimStr s
  let body :=
    if t.startsWith "0b" || t.startsWith "0B" then dropStr t 2
    else t
  if body.isEmpty then none
  else
    body.toList.foldlM (fun acc c =>
      if c == '0' then some (acc * 2)
      else if c == '1' then some (acc * 2 + 1)
      else none) 0

def parseNatLit? (s : String) : Option Nat :=
  let t := trimStr s
  if t.isEmpty then none
  else if t.startsWith "0x" || t.startsWith "0X" then
    parseHexNat? t
  else if t.all Char.isDigit then
    t.toNat?
  else
    none

def parseIntLit? (s : String) : Option Int :=
  let t := trimStr s
  if t.isEmpty then none
  else if t.startsWith "-" then
    let rest := dropStr t 1
    parseNatLit? rest |>.map (fun v => -(Int.ofNat v))
  else if t.startsWith "+" then
    let rest := dropStr t 1
    parseNatLit? rest |>.map Int.ofNat
  else
    parseNatLit? t |>.map Int.ofNat

def isIntLit (s : String) : Bool :=
  (parseIntLit? s).isSome

def sanitizeIdent (name : String) : String :=
  let mapped := String.ofList (name.toList.map fun c =>
    if c.isAlphanum || c == '_' then c else '_')
  if mapped.isEmpty then "k_"
  else match mapped.toList.head? with
    | some c => if c.isDigit then s!"k_{mapped}" else mapped
    | none => "k_"

def hexChars : Array Char :=
  #['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f']

def toHexAux (n : Nat) (acc : List Char) : List Char :=
  if h : n = 0 then
    if acc.isEmpty then ['0'] else acc
  else
    let d := hexChars[n % 16]!
    have hlt : n / 16 < n := Nat.div_lt_self (Nat.pos_of_ne_zero h) (by decide)
    toHexAux (n / 16) (d :: acc)
termination_by n

def toHex (n : Nat) : String :=
  String.ofList (toHexAux n [])

def toHexPad (n width : Nat) : String :=
  let s := toHex n
  if s.length >= width then s
  else String.ofList (List.replicate (width - s.length) '0') ++ s

def formatFixed (x : Float) (decimals : Nat) : String := Id.run do
  if x.isNaN then return "nan"
  if x.isInf then return if x < 0.0 then "-inf" else "inf"
  let neg := x < 0.0
  let ax := Float.abs x
  let mut scale : Float := 1.0
  for _ in List.range decimals do
    scale := scale * 10.0
  let rounded : Nat := (Float.round (ax * scale)).toUInt64.toNat
  let scaleNat : Nat := Nat.pow 10 decimals
  let intPart := rounded / scaleNat
  let fracPart := rounded % scaleNat
  let sign := if neg && rounded > 0 then "-" else ""
  if decimals == 0 then
    return s!"{sign}{intPart}"
  let fracRaw := toString fracPart
  let pad := if fracRaw.length < decimals then String.ofList (List.replicate (decimals - fracRaw.length) '0') else ""
  return s!"{sign}{intPart}.{pad}{fracRaw}"

def jsonFloat (x : Float) : Lean.Json :=
  match Lean.JsonNumber.fromFloat? x with
  | .inr jn => Lean.Json.num jn
  | .inl _ => Lean.Json.num 0

def jsonOptNat : Option Nat → Lean.Json
  | none => Lean.Json.null
  | some n => Lean.Json.num n

def jsonOptStr : Option String → Lean.Json
  | none => Lean.Json.null
  | some s => Lean.Json.str s

def dedupNat (xs : List Nat) : List Nat :=
  let rec go (seen : List Nat) : List Nat → List Nat
    | [] => seen.reverse
    | y :: ys => if seen.contains y then go seen ys else go (y :: seen) ys
  go [] xs

def splitTopArgs (argStr : String) : List String :=
  let rec go (chars : List Char) (cur : List Char) (dBrace dBrack : Nat) (acc : List String) : List String :=
    match chars with
    | [] =>
        let item := trimStr (String.ofList cur.reverse)
        let acc' := if item.isEmpty then acc else item :: acc
        acc'.reverse
    | c :: rest =>
        if c == ',' && dBrace == 0 && dBrack == 0 then
          let item := trimStr (String.ofList cur.reverse)
          let acc' := if item.isEmpty then acc else item :: acc
          go rest [] dBrace dBrack acc'
        else
          let dBrace' := if c == '{' then dBrace + 1 else if c == '}' then dBrace - 1 else dBrace
          let dBrack' := if c == '[' then dBrack + 1 else if c == ']' then dBrack - 1 else dBrack
          go rest (c :: cur) dBrace' dBrack' acc
  go argStr.toList [] 0 0 []

def endsWithCi (s suf : String) : Bool :=
  s.toLower.endsWith suf.toLower

def checkGranlundMontgomeryMsg (d m shift : Nat) : Except String Unit :=
  if d == 0 || d ≥ 2 ^ 32 then
    .error s!"divisor d={d} out of (0, 2^32)"
  else if m ≥ 2 ^ 32 then
    .error s!"magic m={m} out of [0, 2^32)"
  else
    let p : Nat := 2 ^ (32 + shift)
    let prod : Nat := d * m
    if prod < p then
      .error s!"Granlund-Montgomery lower bound violated: d*m = {prod} < 2^(32+{shift}) = {p} (magic m={m} under-approximates ceil(2^{32 + shift}/{d}))"
    else
      let errTerm : Nat := (2 ^ 32 - 1) * (prod - p)
      if errTerm ≥ p then
        .error s!"Granlund-Montgomery upper error bound violated: (2^32 - 1)*(d*m - 2^{32 + shift}) = {errTerm} >= 2^{32 + shift} = {p}"
      else
        let _ok := OpLean.AMDGPU.checkGranlundMontgomeryBool d m shift
        .ok ()

private def resolveLakeCmd : IO String := do
  try
    let chk ← IO.Process.output { cmd := "lake", args := #["--version"] }
    if chk.exitCode == 0 then return "lake"
  catch _ => pure ()
  if let some home ← IO.getEnv "HOME" then
    let elanLake := System.FilePath.mk home / ".elan" / "bin" / "lake"
    if (← elanLake.pathExists) then
      return elanLake.toString
  return "lake"

def resolveLakeLeanEnv (repoRoot : System.FilePath) : IO (Option (String × String)) := do
  let lakeCmd ← resolveLakeCmd
  try
    let lpOut ← IO.Process.output {
      cmd := lakeCmd
      args := #["env", "printenv", "LEAN_PATH"]
      cwd := some repoRoot
    }
    let whOut ← IO.Process.output {
      cmd := lakeCmd
      args := #["env", "which", "lean"]
      cwd := some repoRoot
    }
    let lp := trimStr lpOut.stdout
    let bin := trimStr whOut.stdout
    if lpOut.exitCode == 0 && whOut.exitCode == 0 && !lp.isEmpty && !bin.isEmpty then
      return some (bin, lp)
    else
      return none
  catch _ =>
    return none

def runLeanCertWithEnv (certPath repoRoot : System.FilePath)
    (cachedEnv? : Option (String × String) := none) : IO (Bool × String) := do
  let absCert ←
    if certPath.isAbsolute then pure certPath
    else do
      let cwd ← IO.currentDir
      pure (cwd / certPath)
  match cachedEnv? with
  | some (leanBin, leanPath) =>
      let out ← wrappedOutput {
        cmd := leanBin
        args := #[absCert.toString]
        cwd := some repoRoot
        env := #[("LEAN_PATH", some leanPath)]
      }
      let combined := trimStr (out.stdout ++ "\n" ++ out.stderr)
      return (out.exitCode == 0, combined)
  | none =>
      let leanPath? ← IO.getEnv "LEAN_PATH"
      let useDirect := match leanPath? with | some p => !p.isEmpty | none => false
      let lakeCmd ← resolveLakeCmd
      let out ←
        if useDirect then
          wrappedOutput {
            cmd := "lean"
            args := #[absCert.toString]
            cwd := some repoRoot
          }
        else
          wrappedOutput {
            cmd := lakeCmd
            args := #["env", "lean", absCert.toString]
            cwd := some repoRoot
          }
      let combined := trimStr (out.stdout ++ "\n" ++ out.stderr)
      return (out.exitCode == 0, combined)

def runLeanCert (certPath repoRoot : System.FilePath) : IO (Bool × String) :=
  runLeanCertWithEnv certPath repoRoot none

private def findLakeRootUp (start : System.FilePath) (depth : Nat := 6) : IO (Option System.FilePath) := do
  let mut cur : System.FilePath := start
  for _ in List.range depth do
    if (← (cur / "lakefile.toml").pathExists) then
      return some cur
    match cur.parent with
    | some p => cur := p
    | none => break
  return none

def discoverRepoRoot : IO System.FilePath := do
  let cwd ← IO.currentDir
  if let some r ← findLakeRootUp cwd 4 then
    return r
  let app ← IO.appPath
  if let some r ← findLakeRootUp app 6 then
    return r
  return cwd

end OpLeanTool
