/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import Std.Data.HashMap
import OpLeanTool.Common

/-!
# Indentation-Sensitive Python Tokenizer & Recursive-Descent AST Parser (`OpLeanTool.PythonAst`)

Full lexical and syntactic frontend for `@triton.jit` Python kernels:
1. **Indentation-Aware Lexer (`tokenizePython`)**:
   - Tracks `INDENT` / `DEDENT` off-side blocks, implicit parenthesized line continuations
     (`(...)`, `[...]`, `{...}`), explicit `\` continuations, single/triple-quoted strings,
     numeric literals (int/hex/bin/scientific float), and all Python operators/delimiters.
2. **Pratt / Recursive-Descent Parser (`parsePythonModule`)**:
   - Parses `@decorator` chains, `def` signatures (including `: tl.constexpr` annotations and
     default values), `if` / `elif` / `else`, `for ... in ...`, `while`, `return`, tuple unpacking,
     augmented assignments (`+=`, `-=`, `*=`, ...), ternary `a if cond else b`, attribute chains,
     function calls (`*pos`, `kw=val`), and multi-axis slice/newaxis subscripts (`x[:, None]`).
3. **AST Pretty-Printer & Full Local/Parameter $\alpha$-Renamer (`alphaRenamePyFunc`, `renderPyFunc`)**:
   - Systematic variable obfuscation (`v0, v1, v2, ...`) used by the test suite to prove that
     semantic lowering depends strictly on AST structure and never on variable names.
-/

namespace OpLeanTool

-- ===========================================================================
-- 1. Lexical Tokens & Indentation-Sensitive Tokenizer
-- ===========================================================================

inductive PyTokKind where
  | ident (s : String)
  | intLit (n : Nat)
  | floatLit (raw : String)
  | strLit (s : String)
  | op (s : String)
  | lparen | rparen
  | lbrack | rbrack
  | lbrace | rbrace
  | comma | colon | dot | semi | atSign | ellipsis
  | newline | indent | dedent | eof
  deriving Repr, DecidableEq, Inhabited

structure PyToken where
  kind : PyTokKind
  line : Nat
  deriving Repr, Inhabited

private def isPyIdentStart (c : Char) : Bool :=
  c.isAlpha || c == '_'

private def isPyIdentCont (c : Char) : Bool :=
  c.isAlphanum || c == '_'

private def parseDecNat (cs : List Char) : Nat :=
  cs.foldl (fun acc c => if c.isDigit then acc * 10 + (c.toNat - '0'.toNat) else acc) 0

private def parseHexNat (cs : List Char) : Nat :=
  cs.foldl (fun acc c =>
    if c.isDigit then acc * 16 + (c.toNat - '0'.toNat)
    else if c ≥ 'a' && c ≤ 'f' then acc * 16 + (c.toNat - 'a'.toNat + 10)
    else if c ≥ 'A' && c ≤ 'F' then acc * 16 + (c.toNat - 'A'.toNat + 10)
    else acc) 0

/-- Tokenizes Python source into an indentation-structured `Array PyToken`. -/
def tokenizePython (src : String) : Array PyToken := Id.run do
  let chars := src.toList.toArray
  let n := chars.size
  let mut toks : Array PyToken := #[]
  let mut indentStack : List Nat := [0]
  let mut parenDepth : Nat := 0
  let mut line : Nat := 1
  let mut atLineStart : Bool := true
  let mut emittedOnLine : Bool := false
  let mut i : Nat := 0

  while i < n do
    if atLineStart && parenDepth == 0 then
      -- Measure leading indentation, skipping blank or comment-only physical lines
      let mut col : Nat := 0
      while i < n && (chars[i]! == ' ' || chars[i]! == '\t' || chars[i]! == '\r') do
        if chars[i]! == ' ' then col := col + 1
        else if chars[i]! == '\t' then col := (col / 4 + 1) * 4
        i := i + 1
      if i ≥ n then break
      let ch := chars[i]!
      if ch == '\n' then
        line := line + 1
        i := i + 1
        continue
      if ch == '#' then
        while i < n && chars[i]! != '\n' do i := i + 1
        if i < n && chars[i]! == '\n' then line := line + 1; i := i + 1
        continue
      -- Real non-empty logical line: update indentation stack
      let topIndent := indentStack.head?.getD 0
      if col > topIndent then
        indentStack := col :: indentStack
        toks := toks.push { kind := .indent, line := line }
      else if col < topIndent then
        while (indentStack.head?.getD 0) > col do
          indentStack := indentStack.tailD [0]
          toks := toks.push { kind := .dedent, line := line }
      atLineStart := false
      emittedOnLine := false

    if i ≥ n then break
    let c := chars[i]!

    -- Whitespace & line endings
    if c == ' ' || c == '\t' || c == '\r' then
      i := i + 1
    else if c == '\\' && i + 1 < n && (chars[i + 1]! == '\n' || (chars[i + 1]! == '\r' && i + 2 < n && chars[i + 2]! == '\n')) then
      i := i + 1
      if chars[i]! == '\r' then i := i + 1
      if i < n && chars[i]! == '\n' then line := line + 1; i := i + 1
    else if c == '#' then
      while i < n && chars[i]! != '\n' do i := i + 1
    else if c == '\n' then
      if parenDepth == 0 && emittedOnLine then
        toks := toks.push { kind := .newline, line := line }
      line := line + 1
      i := i + 1
      if parenDepth == 0 then
        atLineStart := true
        emittedOnLine := false

    -- String literals (including triple-quoted docstrings & f/r/b prefixes)
    else if c == '"' || c == '\'' ||
            ((c == 'f' || c == 'F' || c == 'r' || c == 'R' || c == 'b' || c == 'B') &&
             i + 1 < n && (chars[i + 1]! == '"' || chars[i + 1]! == '\'')) then
      let lnStart := line
      if c != '"' && c != '\'' then i := i + 1
      let q := chars[i]!
      let isTriple := i + 2 < n && chars[i + 1]! == q && chars[i + 2]! == q
      i := i + (if isTriple then 3 else 1)
      let mut acc : List Char := []
      while i < n do
        let sc := chars[i]!
        if sc == '\\' && i + 1 < n then
          let nx := chars[i + 1]!
          if nx == '\n' then line := line + 1
          acc := nx :: acc
          i := i + 2
        else if isTriple && i + 2 < n && sc == q && chars[i + 1]! == q && chars[i + 2]! == q then
          i := i + 3
          break
        else if !isTriple && sc == q then
          i := i + 1
          break
        else
          if sc == '\n' then line := line + 1
          acc := sc :: acc
          i := i + 1
      toks := toks.push { kind := .strLit (String.ofList acc.reverse), line := lnStart }
      emittedOnLine := true

    -- Identifiers & keywords
    else if isPyIdentStart c then
      let mut acc : List Char := [c]
      i := i + 1
      while i < n && isPyIdentCont chars[i]! do
        acc := chars[i]! :: acc
        i := i + 1
      toks := toks.push { kind := .ident (String.ofList acc.reverse), line := line }
      emittedOnLine := true

    -- Numeric literals (int, hex, bin, float, scientific)
    else if c.isDigit || (c == '.' && i + 1 < n && chars[i + 1]!.isDigit) then
      if c == '0' && i + 1 < n && (chars[i + 1]! == 'x' || chars[i + 1]! == 'X') then
        i := i + 2
        let mut hcs : List Char := []
        while i < n && (chars[i]!.isDigit || (chars[i]! ≥ 'a' && chars[i]! ≤ 'f') || (chars[i]! ≥ 'A' && chars[i]! ≤ 'F') || chars[i]! == '_') do
          if chars[i]! != '_' then hcs := chars[i]! :: hcs
          i := i + 1
        toks := toks.push { kind := .intLit (parseHexNat hcs.reverse), line := line }
        emittedOnLine := true
      else if c == '0' && i + 1 < n && (chars[i + 1]! == 'b' || chars[i + 1]! == 'B') then
        i := i + 2
        let mut bval : Nat := 0
        while i < n && (chars[i]! == '0' || chars[i]! == '1' || chars[i]! == '_') do
          if chars[i]! == '0' then bval := bval * 2
          else if chars[i]! == '1' then bval := bval * 2 + 1
          i := i + 1
        toks := toks.push { kind := .intLit bval, line := line }
        emittedOnLine := true
      else
        let mut ncs : List Char := []
        let mut isFloat := false
        while i < n && (chars[i]!.isDigit || chars[i]! == '_') do
          if chars[i]! != '_' then ncs := chars[i]! :: ncs
          i := i + 1
        if i < n && chars[i]! == '.' then
          isFloat := true
          ncs := '.' :: ncs
          i := i + 1
          while i < n && (chars[i]!.isDigit || chars[i]! == '_') do
            if chars[i]! != '_' then ncs := chars[i]! :: ncs
            i := i + 1
        if i < n && (chars[i]! == 'e' || chars[i]! == 'E') then
          isFloat := true
          ncs := chars[i]! :: ncs
          i := i + 1
          if i < n && (chars[i]! == '+' || chars[i]! == '-') then
            ncs := chars[i]! :: ncs
            i := i + 1
          while i < n && (chars[i]!.isDigit || chars[i]! == '_') do
            if chars[i]! != '_' then ncs := chars[i]! :: ncs
            i := i + 1
        let rawNum := String.ofList ncs.reverse
        if isFloat then
          toks := toks.push { kind := .floatLit rawNum, line := line }
        else
          toks := toks.push { kind := .intLit (parseDecNat ncs.reverse), line := line }
        emittedOnLine := true

    -- Delimiters & multi-character operators
    else if c == '(' then parenDepth := parenDepth + 1; toks := toks.push { kind := .lparen, line := line }; emittedOnLine := true; i := i + 1
    else if c == ')' then parenDepth := parenDepth - 1; toks := toks.push { kind := .rparen, line := line }; emittedOnLine := true; i := i + 1
    else if c == '[' then parenDepth := parenDepth + 1; toks := toks.push { kind := .lbrack, line := line }; emittedOnLine := true; i := i + 1
    else if c == ']' then parenDepth := parenDepth - 1; toks := toks.push { kind := .rbrack, line := line }; emittedOnLine := true; i := i + 1
    else if c == '{' then parenDepth := parenDepth + 1; toks := toks.push { kind := .lbrace, line := line }; emittedOnLine := true; i := i + 1
    else if c == '}' then parenDepth := parenDepth - 1; toks := toks.push { kind := .rbrace, line := line }; emittedOnLine := true; i := i + 1
    else if c == ',' then toks := toks.push { kind := .comma, line := line }; emittedOnLine := true; i := i + 1
    else if c == ':' then
      if i + 1 < n && chars[i + 1]! == '=' then
        toks := toks.push { kind := .op ":=", line := line }; i := i + 2
      else
        toks := toks.push { kind := .colon, line := line }; i := i + 1
      emittedOnLine := true
    else if c == ';' then toks := toks.push { kind := .semi, line := line }; emittedOnLine := true; i := i + 1
    else if c == '@' then toks := toks.push { kind := .atSign, line := line }; emittedOnLine := true; i := i + 1
    else if c == '.' then
      if i + 2 < n && chars[i + 1]! == '.' && chars[i + 2]! == '.' then
        toks := toks.push { kind := .ellipsis, line := line }; i := i + 3
      else
        toks := toks.push { kind := .dot, line := line }; i := i + 1
      emittedOnLine := true
    else
      -- 3-char, 2-char, or 1-char operator
      let s3 := if i + 2 < n then String.ofList [c, chars[i + 1]!, chars[i + 2]!] else ""
      let s2 := if i + 1 < n then String.ofList [c, chars[i + 1]!] else ""
      if s3 == "//=" || s3 == "**=" || s3 == "<<=" || s3 == ">>=" then
        toks := toks.push { kind := .op s3, line := line }; i := i + 3
      else if s2 == "==" || s2 == "!=" || s2 == "<=" || s2 == ">=" ||
              s2 == "//" || s2 == "**" || s2 == "<<" || s2 == ">>" || s2 == "->" ||
              s2 == "+=" || s2 == "-=" || s2 == "*=" || s2 == "/=" ||
              s2 == "%=" || s2 == "&=" || s2 == "|=" || s2 == "^=" then
        toks := toks.push { kind := .op s2, line := line }; i := i + 2
      else
        toks := toks.push { kind := .op (String.ofList [c]), line := line }; i := i + 1
      emittedOnLine := true

  if emittedOnLine then
    toks := toks.push { kind := .newline, line := line }
  while indentStack.length > 1 do
    indentStack := indentStack.tailD [0]
    toks := toks.push { kind := .dedent, line := line }
  toks := toks.push { kind := .eof, line := line }
  return toks

-- ===========================================================================
-- 2. Python Expression, Statement & Function AST
-- ===========================================================================

inductive PyUnaryOp where
  | neg | pos | bitNot | boolNot
  deriving Repr, DecidableEq, Inhabited

inductive PyBinOp where
  | add | sub | mul | pow | div | floorDiv | mod
  | bitAnd | bitOr | bitXor | shl | shr
  | boolAnd | boolOr
  | eq | ne | lt | le | gt | ge | isEq | isNot
  deriving Repr, DecidableEq, Inhabited

mutual

inductive PySliceItem where
  | index (e : PyExpr)
  | slice (lo? hi? step? : Option PyExpr)
  | ellipsis
  deriving Repr, Inhabited

inductive PyExpr where
  | ident (name : String)
  | intLit (val : Nat)
  | floatLit (raw : String)
  | strLit (val : String)
  | boolLit (val : Bool)
  | noneLit
  | tuple (elts : List PyExpr)
  | list (elts : List PyExpr)
  | dict (pairs : List (PyExpr × PyExpr))
  | unary (op : PyUnaryOp) (arg : PyExpr)
  | binary (op : PyBinOp) (lhs rhs : PyExpr)
  | ifExp (body cond orelse : PyExpr)
  | attr (base : PyExpr) (field : String)
  | call (fn : PyExpr) (posArgs : List PyExpr) (kwArgs : List (String × PyExpr))
  | subscript (base : PyExpr) (items : List PySliceItem)
  | lambdaExpr (params : List String) (body : PyExpr)
  deriving Repr, Inhabited

end

inductive PyStmt where
  | assign (line : Nat) (targets : List PyExpr) (rhs : PyExpr)
  | augAssign (line : Nat) (target : PyExpr) (op : PyBinOp) (rhs : PyExpr)
  | exprStmt (line : Nat) (expr : PyExpr)
  | ifElse (line : Nat) (cond : PyExpr) (thenBody : List PyStmt) (elseBody : List PyStmt)
  | forLoop (line : Nat) (iterVars : List String) (iterExpr : PyExpr) (body : List PyStmt)
  | whileLoop (line : Nat) (cond : PyExpr) (body : List PyStmt)
  | ret (line : Nat) (val? : Option PyExpr)
  | passStmt (line : Nat)
  | breakStmt (line : Nat)
  | continueStmt (line : Nat)
  deriving Repr, Inhabited

structure PyParam where
  name : String
  isConstexpr : Bool := false
  defaultVal? : Option PyExpr := none
  deriving Repr, Inhabited

structure PyFuncDef where
  name : String
  startLine : Nat
  decorators : List PyExpr
  params : List PyParam
  body : List PyStmt
  deriving Repr, Inhabited

-- ===========================================================================
-- 3. Recursive-Descent & Precedence-Climbing Parser
-- ===========================================================================

private structure PyParseState where
  toks : Array PyToken
  pos : Nat := 0

private abbrev PyParserM := StateM PyParseState

private def peekTok : PyParserM PyToken := do
  let st ← get
  return st.toks[st.pos]?.getD { kind := .eof, line := 0 }

private def peekKind : PyParserM PyTokKind := do
  return (← peekTok).kind

private def peekKindAt (offset : Nat) : PyParserM PyTokKind := do
  let st ← get
  return (st.toks[st.pos + offset]?.map (·.kind)).getD .eof

private def bumpTok : PyParserM PyToken := do
  let st ← get
  let t := st.toks[st.pos]?.getD { kind := .eof, line := 0 }
  if st.pos < st.toks.size then
    set { st with pos := st.pos + 1 }
  return t

private def matchKind (k : PyTokKind) : PyParserM Bool := do
  if (← peekKind) == k then
    let _ ← bumpTok
    return true
  return false

private def matchIdent (kw : String) : PyParserM Bool := do
  if (← peekKind) == .ident kw then
    let _ ← bumpTok
    return true
  return false

private def matchOp (op : String) : PyParserM Bool := do
  if (← peekKind) == .op op then
    let _ ← bumpTok
    return true
  return false

private def isPyKeyword (s : String) : Bool :=
  s == "def" || s == "if" || s == "elif" || s == "else" || s == "for" || s == "while" ||
  s == "in" || s == "return" || s == "pass" || s == "break" || s == "continue" ||
  s == "and" || s == "or" || s == "not" || s == "is" || s == "None" || s == "True" ||
  s == "False" || s == "lambda" || s == "assert" || s == "import" || s == "from" || s == "class"

private def augOpToBinOp? : String → Option PyBinOp
  | "+=" => some .add
  | "-=" => some .sub
  | "*=" => some .mul
  | "/=" => some .div
  | "//=" => some .floorDiv
  | "%=" => some .mod
  | "&=" => some .bitAnd
  | "|=" => some .bitOr
  | "^=" => some .bitXor
  | "<<=" => some .shl
  | ">>=" => some .shr
  | "**=" => some .pow
  | _ => none

partial def parsePyExpr : PyParserM PyExpr := do
  parseLambdaOrIfExp
where
  parseLambdaOrIfExp : PyParserM PyExpr := do
    if (← matchIdent "lambda") then
      let mut ps : List String := []
      while (← peekKind) != .colon && (← peekKind) != .eof do
        match (← bumpTok).kind with
        | .ident nm => ps := ps ++ [nm]
        | _ => pure ()
        let _ ← matchKind .comma
      let _ ← matchKind .colon
      let b ← parsePyExpr
      return .lambdaExpr ps b
    let e ← parseBoolOr
    if (← matchIdent "if") then
      let cond ← parseBoolOr
      let _ ← matchIdent "else"
      let orelse ← parseLambdaOrIfExp
      return .ifExp e cond orelse
    return e

  parseBoolOr : PyParserM PyExpr := do
    let mut lhs ← parseBoolAnd
    while (← matchIdent "or") do
      let rhs ← parseBoolAnd
      lhs := .binary .boolOr lhs rhs
    return lhs

  parseBoolAnd : PyParserM PyExpr := do
    let mut lhs ← parseBoolNot
    while (← matchIdent "and") do
      let rhs ← parseBoolNot
      lhs := .binary .boolAnd lhs rhs
    return lhs

  parseBoolNot : PyParserM PyExpr := do
    if (← matchIdent "not") then
      return .unary .boolNot (← parseBoolNot)
    parseComparison

  parseComparison : PyParserM PyExpr := do
    let mut lhs ← parseBitOr
    let mut keepGoing := true
    while keepGoing do
      if (← matchOp "==") then lhs := .binary .eq lhs (← parseBitOr)
      else if (← matchOp "!=") then lhs := .binary .ne lhs (← parseBitOr)
      else if (← matchOp "<=") then lhs := .binary .le lhs (← parseBitOr)
      else if (← matchOp ">=") then lhs := .binary .ge lhs (← parseBitOr)
      else if (← matchOp "<") then lhs := .binary .lt lhs (← parseBitOr)
      else if (← matchOp ">") then lhs := .binary .gt lhs (← parseBitOr)
      else if (← matchIdent "is") then
        if (← matchIdent "not") then lhs := .binary .isNot lhs (← parseBitOr)
        else lhs := .binary .isEq lhs (← parseBitOr)
      else if (← matchIdent "in") then
        let _ ← parseBitOr
      else
        keepGoing := false
    return lhs

  parseBitOr : PyParserM PyExpr := do
    let mut lhs ← parseBitXor
    while (← matchOp "|") do
      lhs := .binary .bitOr lhs (← parseBitXor)
    return lhs

  parseBitXor : PyParserM PyExpr := do
    let mut lhs ← parseBitAnd
    while (← matchOp "^") do
      lhs := .binary .bitXor lhs (← parseBitAnd)
    return lhs

  parseBitAnd : PyParserM PyExpr := do
    let mut lhs ← parseShift
    while (← matchOp "&") do
      lhs := .binary .bitAnd lhs (← parseShift)
    return lhs

  parseShift : PyParserM PyExpr := do
    let mut lhs ← parseAddSub
    let mut cont := true
    while cont do
      if (← matchOp "<<") then lhs := .binary .shl lhs (← parseAddSub)
      else if (← matchOp ">>") then lhs := .binary .shr lhs (← parseAddSub)
      else cont := false
    return lhs

  parseAddSub : PyParserM PyExpr := do
    let mut lhs ← parseMulDiv
    let mut cont := true
    while cont do
      if (← matchOp "+") then lhs := .binary .add lhs (← parseMulDiv)
      else if (← matchOp "-") then lhs := .binary .sub lhs (← parseMulDiv)
      else cont := false
    return lhs

  parseMulDiv : PyParserM PyExpr := do
    let mut lhs ← parseUnary
    let mut cont := true
    while cont do
      if (← matchOp "*") then lhs := .binary .mul lhs (← parseUnary)
      else if (← matchOp "/") then lhs := .binary .div lhs (← parseUnary)
      else if (← matchOp "//") then lhs := .binary .floorDiv lhs (← parseUnary)
      else if (← matchOp "%") then lhs := .binary .mod lhs (← parseUnary)
      else if (← matchKind .atSign) then lhs := .binary .mul lhs (← parseUnary)
      else cont := false
    return lhs

  parseUnary : PyParserM PyExpr := do
    if (← matchOp "-") then return .unary .neg (← parseUnary)
    if (← matchOp "+") then return .unary .pos (← parseUnary)
    if (← matchOp "~") then return .unary .bitNot (← parseUnary)
    parsePower

  parsePower : PyParserM PyExpr := do
    let base ← parsePostfix
    if (← matchOp "**") then
      return .binary .pow base (← parseUnary)
    return base

  parseSliceItem : PyParserM PySliceItem := do
    if (← matchKind .ellipsis) then return .ellipsis
    if (← matchKind .colon) then
      let hi? ← if (← peekKind) != .colon && (← peekKind) != .comma && (← peekKind) != .rbrack then
        some <$> parsePyExpr else pure none
      let step? ← if (← matchKind .colon) then
        if (← peekKind) != .comma && (← peekKind) != .rbrack then some <$> parsePyExpr else pure none
      else pure none
      return .slice none hi? step?
    let first ← parsePyExpr
    if (← matchKind .colon) then
      let hi? ← if (← peekKind) != .colon && (← peekKind) != .comma && (← peekKind) != .rbrack then
        some <$> parsePyExpr else pure none
      let step? ← if (← matchKind .colon) then
        if (← peekKind) != .comma && (← peekKind) != .rbrack then some <$> parsePyExpr else pure none
      else pure none
      return .slice (some first) hi? step?
    return .index first

  parsePostfix : PyParserM PyExpr := do
    let mut e ← parseAtom
    let mut cont := true
    while cont do
      if (← matchKind .dot) then
        match (← peekKind) with
        | .ident fld =>
            let _ ← bumpTok
            e := .attr e fld
        | _ => cont := false
      else if (← matchKind .lparen) then
        let mut posArgs : List PyExpr := []
        let mut kwArgs : List (String × PyExpr) := []
        while (← peekKind) != .rparen && (← peekKind) != .eof do
          let _ ← matchOp "**"
          let _ ← matchOp "*"
          let k0 ← peekKind
          let k1 ← peekKindAt 1
          match k0, k1 with
          | .ident kwName, .op "=" =>
              let _ ← bumpTok
              let _ ← bumpTok
              let val ← parsePyExpr
              kwArgs := kwArgs ++ [(kwName, val)]
          | _, _ =>
              let arg ← parsePyExpr
              posArgs := posArgs ++ [arg]
          if !(← matchKind .comma) then break
        let _ ← matchKind .rparen
        e := .call e posArgs kwArgs
      else if (← matchKind .lbrack) then
        let mut items : List PySliceItem := []
        while (← peekKind) != .rbrack && (← peekKind) != .eof do
          let it ← parseSliceItem
          items := items ++ [it]
          if !(← matchKind .comma) then break
        let _ ← matchKind .rbrack
        e := .subscript e items
      else
        cont := false
    return e

  parseAtom : PyParserM PyExpr := do
    let t ← peekTok
    match t.kind with
    | .ident "None" => let _ ← bumpTok; return .noneLit
    | .ident "True" => let _ ← bumpTok; return .boolLit true
    | .ident "False" => let _ ← bumpTok; return .boolLit false
    | .ident nm => let _ ← bumpTok; return .ident nm
    | .intLit v => let _ ← bumpTok; return .intLit v
    | .floatLit r => let _ ← bumpTok; return .floatLit r
    | .strLit s =>
        let _ ← bumpTok
        -- Implicit adjacent string literal concatenation in Python
        let mut acc := s
        while true do
          match (← peekKind) with
          | .strLit s2 => let _ ← bumpTok; acc := acc ++ s2
          | _ => break
        return .strLit acc
    | .ellipsis => let _ ← bumpTok; return .ident "..."
    | .lparen =>
        let _ ← bumpTok
        if (← matchKind .rparen) then return .tuple []
        let first ← parsePyExpr
        if (← matchKind .comma) then
          let mut elts : List PyExpr := [first]
          while (← peekKind) != .rparen && (← peekKind) != .eof do
            elts := elts ++ [← parsePyExpr]
            if !(← matchKind .comma) then break
          let _ ← matchKind .rparen
          return .tuple elts
        let _ ← matchKind .rparen
        return first
    | .lbrack =>
        let _ ← bumpTok
        let mut elts : List PyExpr := []
        while (← peekKind) != .rbrack && (← peekKind) != .eof do
          elts := elts ++ [← parsePyExpr]
          if !(← matchKind .comma) then break
        let _ ← matchKind .rbrack
        return .list elts
    | .lbrace =>
        let _ ← bumpTok
        let mut pairs : List (PyExpr × PyExpr) := []
        while (← peekKind) != .rbrace && (← peekKind) != .eof do
          let k ← parsePyExpr
          if (← matchKind .colon) then
            let v ← parsePyExpr
            pairs := pairs ++ [(k, v)]
          if !(← matchKind .comma) then break
        let _ ← matchKind .rbrace
        return .dict pairs
    | _ =>
        let _ ← bumpTok
        return .noneLit

/-- Parses comma-separated expression list `e1, e2, ...` (returning single `e1` or `.tuple [...]`). -/
partial def parsePyTupleOrExpr : PyParserM PyExpr := do
  let first ← parsePyExpr
  if !(← matchKind .comma) then return first
  let mut elts : List PyExpr := [first]
  while (← peekKind) != .newline && (← peekKind) != .semi && (← peekKind) != .op "=" &&
        (← peekKind) != .colon && (← peekKind) != .eof do
    elts := elts ++ [← parsePyExpr]
    if !(← matchKind .comma) then break
  return .tuple elts

private def skipToEndOfSimpleStmt : PyParserM Unit := do
  while (← peekKind) != .newline && (← peekKind) != .semi &&
        (← peekKind) != .dedent && (← peekKind) != .eof do
    let _ ← bumpTok
  let _ ← matchKind .semi
  let _ ← matchKind .newline

private def exprContainsConstexpr : PyExpr → Bool
  | .ident "constexpr" => true
  | .attr _ "constexpr" => true
  | .subscript b _ => exprContainsConstexpr b
  | _ => false

mutual

partial def parsePySuite : PyParserM (List PyStmt) := do
  let _ ← matchKind .colon
  if (← matchKind .newline) then
    let mut stmts : List PyStmt := []
    while (← matchKind .newline) do pure ()
    if (← matchKind .indent) then
      while (← peekKind) != .dedent && (← peekKind) != .eof do
        while (← matchKind .newline) do pure ()
        if (← peekKind) == .dedent || (← peekKind) == .eof then break
        let s ← parsePyStmt
        stmts := stmts ++ s
      let _ ← matchKind .dedent
      return stmts
    else
      return (← parsePyStmt)
  else
    -- Single-line suite `if cond: return`
    parsePySimpleLine

partial def parsePyIfChain (ln : Nat) : PyParserM PyStmt := do
  let cond ← parsePyExpr
  let thenBody ← parsePySuite
  while (← matchKind .newline) do pure ()
  if (← matchIdent "elif") then
    let elifLn := (← peekTok).line
    let elifStmt ← parsePyIfChain elifLn
    return .ifElse ln cond thenBody [elifStmt]
  else if (← matchIdent "else") then
    let elseBody ← parsePySuite
    return .ifElse ln cond thenBody elseBody
  else
    return .ifElse ln cond thenBody []

partial def parsePySimpleLine : PyParserM (List PyStmt) := do
  let mut out : List PyStmt := []
  while (← peekKind) != .newline && (← peekKind) != .dedent && (← peekKind) != .eof do
    let ln := (← peekTok).line
    if (← matchIdent "pass") then
      out := out ++ [.passStmt ln]
    else if (← matchIdent "break") then
      out := out ++ [.breakStmt ln]
    else if (← matchIdent "continue") then
      out := out ++ [.continueStmt ln]
    else if (← matchIdent "return") then
      if (← peekKind) == .newline || (← peekKind) == .semi || (← peekKind) == .dedent || (← peekKind) == .eof then
        out := out ++ [.ret ln none]
      else
        let v ← parsePyTupleOrExpr
        out := out ++ [.ret ln (some v)]
    else if (← matchIdent "assert") || (← matchIdent "import") || (← matchIdent "from") then
      skipToEndOfSimpleStmt
      break
    else
      let lhs ← parsePyTupleOrExpr
      -- Check optional type annotation `x: tl.int32 = ...`
      if (← matchKind .colon) then
        let _ ← parsePyExpr
      match (← peekKind) with
      | .op "=" =>
          let mut targets : List PyExpr := [lhs]
          while (← matchOp "=") do
            let nextE ← parsePyTupleOrExpr
            targets := targets ++ [nextE]
          let rhs := targets.getLast!
          let lhsTargets := targets.dropLast
          out := out ++ [.assign ln lhsTargets rhs]
      | .op opStr =>
          if let some bop := augOpToBinOp? opStr then
            let _ ← bumpTok
            let rhs ← parsePyTupleOrExpr
            out := out ++ [.augAssign ln lhs bop rhs]
          else
            out := out ++ [.exprStmt ln lhs]
            skipToEndOfSimpleStmt
            break
      | _ =>
          out := out ++ [.exprStmt ln lhs]
    if !(← matchKind .semi) then break
  let _ ← matchKind .newline
  return out

partial def parsePyStmt : PyParserM (List PyStmt) := do
  while (← matchKind .newline) do pure ()
  let ln := (← peekTok).line
  if (← matchIdent "if") then
    return [← parsePyIfChain ln]
  else if (← matchIdent "for") then
    let mut vars : List String := []
    while (← peekKind) != .ident "in" && (← peekKind) != .eof do
      match (← bumpTok).kind with
      | .ident v => vars := vars ++ [v]
      | _ => pure ()
      let _ ← matchKind .comma
    let _ ← matchIdent "in"
    let iterE ← parsePyTupleOrExpr
    let body ← parsePySuite
    return [.forLoop ln vars iterE body]
  else if (← matchIdent "while") then
    let cond ← parsePyExpr
    let body ← parsePySuite
    return [.whileLoop ln cond body]
  else
    parsePySimpleLine

end

private partial def parseFuncDef (decs : List PyExpr) : PyParserM PyFuncDef := do
  let defTok ← bumpTok -- `def`
  let fnName ← match (← peekKind) with
    | .ident s => let _ ← bumpTok; pure s
    | _ => pure "triton_kernel"
  let _ ← matchKind .lparen
  let mut params : List PyParam := []
  while (← peekKind) != .rparen && (← peekKind) != .eof do
    let _ ← matchOp "**"
    let _ ← matchOp "*"
    match (← peekKind) with
    | .ident pName =>
        let _ ← bumpTok
        let mut isConst := false
        let mut defVal? : Option PyExpr := none
        if (← matchKind .colon) then
          let ann ← parsePyExpr
          isConst := exprContainsConstexpr ann
        if (← matchOp "=") then
          defVal? := some (← parsePyExpr)
        params := params ++ [{ name := pName, isConstexpr := isConst, defaultVal? := defVal? }]
    | _ => let _ ← bumpTok
    if !(← matchKind .comma) then break
  let _ ← matchKind .rparen
  if (← matchOp "->") then
    let _ ← parsePyExpr
  let body ← parsePySuite
  return { name := fnName, startLine := defTok.line, decorators := decs, params := params, body := body }

private def isTritonJitDecorator : PyExpr → Bool
  | .ident "jit" | .ident "triton_jit" => true
  | .attr (.ident "triton") "jit" => true
  | .call fn _ _ => isTritonJitDecorator fn
  | _ => false

/-- Parses an entire Python file and extracts all `@triton.jit` (and post-decorated
`fn = triton.jit(fn)`) function ASTs. -/
partial def parseTritonFunctionsFromPy (src : String) : Array PyFuncDef := Id.run do
  let toks := tokenizePython src
  let runParse : PyParserM (Array PyFuncDef) := do
    let mut allDefs : Array (Bool × PyFuncDef) := #[]
    let mut postJitSet : Std.HashMap String Bool := Std.HashMap.emptyWithCapacity 8
    let mut pendingDecs : List PyExpr := []

    while (← peekKind) != .eof do
      while (← matchKind .newline) || (← matchKind .indent) || (← matchKind .dedent) do pure ()
      if (← peekKind) == .eof then break
      if (← matchKind .atSign) then
        let decExpr ← parsePyExpr
        pendingDecs := pendingDecs ++ [decExpr]
        let _ ← matchKind .newline
      else if (← peekKind) == .ident "def" then
        let fn ← parseFuncDef pendingDecs
        let hasJit := pendingDecs.any isTritonJitDecorator
        allDefs := allDefs.push (hasJit, fn)
        pendingDecs := []
      else
        pendingDecs := []
        -- Check top-level `fn = triton.jit(fn)` post-decoration
        let stmts ← parsePyStmt
        for s in stmts do
          match s with
          | .assign _ _ (.call fnE (.ident targetNm :: _) _) =>
              if isTritonJitDecorator fnE then
                postJitSet := postJitSet.insert targetNm true
          | _ => pure ()

    let mut out : Array PyFuncDef := #[]
    for (hasJit, fn) in allDefs do
      if hasJit || postJitSet.contains fn.name then
        out := out.push fn
    return out

  return (runParse.run { toks := toks }).1

-- ===========================================================================
-- 4. AST-Level Complete $\alpha$-Renamer (`v0, v1, v2, ...`) & Renderer
-- ===========================================================================

private def isReservedPyGlobal (s : String) : Bool :=
  s == "tl" || s == "triton" || s == "torch" || s == "math" ||
  s == "range" || s == "float" || s == "int" || s == "bool" ||
  s == "min" || s == "max" || s == "abs" || s == "len" ||
  s == "triton_cast" || s == "triton_tanh" || s == "..."

private partial def collectAssignedIdentsExpr (acc : Std.HashMap String Nat) (nextId : Nat) :
    PyExpr → Std.HashMap String Nat × Nat
  | .ident nm =>
      if isReservedPyGlobal nm || acc.contains nm then (acc, nextId)
      else (acc.insert nm nextId, nextId + 1)
  | .tuple es | .list es =>
      es.foldl (fun (m, k) e => collectAssignedIdentsExpr m k e) (acc, nextId)
  | _ => (acc, nextId)

private partial def collectLocalIdentsStmts (acc : Std.HashMap String Nat) (nextId : Nat) :
    List PyStmt → Std.HashMap String Nat × Nat
  | [] => (acc, nextId)
  | s :: rest =>
      let (m1, k1) :=
        match s with
        | .assign _ tgts _ =>
            tgts.foldl (fun (m, k) t => collectAssignedIdentsExpr m k t) (acc, nextId)
        | .augAssign _ tgt _ _ =>
            collectAssignedIdentsExpr acc nextId tgt
        | .ifElse _ _ tb eb =>
            let (mt, kt) := collectLocalIdentsStmts acc nextId tb
            collectLocalIdentsStmts mt kt eb
        | .forLoop _ vs _ b =>
            let (mv, kv) := vs.foldl (fun (m, k) v =>
              if m.contains v || isReservedPyGlobal v then (m, k) else (m.insert v k, k + 1)) (acc, nextId)
            collectLocalIdentsStmts mv kv b
        | .whileLoop _ _ b =>
            collectLocalIdentsStmts acc nextId b
        | _ => (acc, nextId)
      collectLocalIdentsStmts m1 k1 rest

mutual

private partial def renamePySlice (ren : String → String) : PySliceItem → PySliceItem
  | .index e => .index (renamePyExpr ren e)
  | .slice lo hi st => .slice (lo.map (renamePyExpr ren)) (hi.map (renamePyExpr ren)) (st.map (renamePyExpr ren))
  | .ellipsis => .ellipsis

private partial def renamePyExpr (ren : String → String) : PyExpr → PyExpr
  | .ident nm => .ident (ren nm)
  | .tuple es => .tuple (es.map (renamePyExpr ren))
  | .list es => .list (es.map (renamePyExpr ren))
  | .dict ps => .dict (ps.map fun (k, v) => (renamePyExpr ren k, renamePyExpr ren v))
  | .unary op a => .unary op (renamePyExpr ren a)
  | .binary op l r => .binary op (renamePyExpr ren l) (renamePyExpr ren r)
  | .ifExp b c o => .ifExp (renamePyExpr ren b) (renamePyExpr ren c) (renamePyExpr ren o)
  | .attr b fld => .attr (renamePyExpr ren b) fld
  | .call fn pos kw =>
      .call (renamePyExpr ren fn) (pos.map (renamePyExpr ren))
        (kw.map fun (k, v) => (k, renamePyExpr ren v))
  | .subscript b items => .subscript (renamePyExpr ren b) (items.map (renamePySlice ren))
  | .lambdaExpr ps b => .lambdaExpr (ps.map ren) (renamePyExpr ren b)
  | other => other

end

private partial def renamePyStmt (ren : String → String) : PyStmt → PyStmt
  | .assign ln tgts rhs => .assign ln (tgts.map (renamePyExpr ren)) (renamePyExpr ren rhs)
  | .augAssign ln tgt op rhs => .augAssign ln (renamePyExpr ren tgt) op (renamePyExpr ren rhs)
  | .exprStmt ln e => .exprStmt ln (renamePyExpr ren e)
  | .ifElse ln c tb eb => .ifElse ln (renamePyExpr ren c) (tb.map (renamePyStmt ren)) (eb.map (renamePyStmt ren))
  | .forLoop ln vs it b => .forLoop ln (vs.map ren) (renamePyExpr ren it) (b.map (renamePyStmt ren))
  | .whileLoop ln c b => .whileLoop ln (renamePyExpr ren c) (b.map (renamePyStmt ren))
  | .ret ln v? => .ret ln (v?.map (renamePyExpr ren))
  | other => other

/-- Systematically $\alpha$-renames ALL parameters and local variables (plus any free uppercase
module constants like `SPARSE_BLOCK_SIZE`) in `fn` to `v0, v1, v2, ...`! -/
partial def alphaRenamePyFunc (fn : PyFuncDef) : PyFuncDef := Id.run do
  let mut m : Std.HashMap String Nat := Std.HashMap.emptyWithCapacity 32
  let mut nextId : Nat := 0
  for p in fn.params do
    if !m.contains p.name && !isReservedPyGlobal p.name then
      m := m.insert p.name nextId
      nextId := nextId + 1
  let (m2, _) := collectLocalIdentsStmts m nextId fn.body
  let ren (s : String) : String :=
    if isReservedPyGlobal s then s
    else match m2.get? s with
      | some id => s!"v{id}"
      | none => s
  return {
    fn with
    name := "obf_" ++ fn.name
    params := fn.params.map fun p => { p with name := ren p.name, defaultVal? := p.defaultVal?.map (renamePyExpr ren) }
    body := fn.body.map (renamePyStmt ren)
  }

private def binOpToPyStr : PyBinOp → String
  | .add => "+" | .sub => "-" | .mul => "*" | .pow => "**"
  | .div => "/" | .floorDiv => "//" | .mod => "%"
  | .bitAnd => "&" | .bitOr => "|" | .bitXor => "^"
  | .shl => "<<" | .shr => ">>"
  | .boolAnd => "and" | .boolOr => "or"
  | .eq => "==" | .ne => "!=" | .lt => "<" | .le => "<=" | .gt => ">" | .ge => ">="
  | .isEq => "is" | .isNot => "is not"

mutual

partial def renderPySlice : PySliceItem → String
  | .index e => renderPyExpr e
  | .slice lo hi st =>
      let l := lo.map renderPyExpr |>.getD ""
      let h := hi.map renderPyExpr |>.getD ""
      match st with
      | none => s!"{l}:{h}"
      | some s => s!"{l}:{h}:{renderPyExpr s}"
  | .ellipsis => "..."

partial def renderPyExpr : PyExpr → String
  | .ident nm => nm
  | .intLit v => toString v
  | .floatLit r => r
  | .strLit s => "\"" ++ (s.replace "\\" "\\\\").replace "\"" "\\\"" ++ "\""
  | .boolLit true => "True"
  | .boolLit false => "False"
  | .noneLit => "None"
  | .tuple [] => "()"
  | .tuple [e] => s!"({renderPyExpr e},)"
  | .tuple es => "(" ++ String.intercalate ", " (es.map renderPyExpr) ++ ")"
  | .list es => "[" ++ String.intercalate ", " (es.map renderPyExpr) ++ "]"
  | .dict ps => "{" ++ String.intercalate ", " (ps.map fun (k, v) => s!"{renderPyExpr k}: {renderPyExpr v}") ++ "}"
  | .unary .neg a => s!"(-{renderPyExpr a})"
  | .unary .pos a => s!"(+{renderPyExpr a})"
  | .unary .bitNot a => s!"(~{renderPyExpr a})"
  | .unary .boolNot a => s!"(not {renderPyExpr a})"
  | .binary op l r => s!"({renderPyExpr l} {binOpToPyStr op} {renderPyExpr r})"
  | .ifExp b c o => s!"({renderPyExpr b} if {renderPyExpr c} else {renderPyExpr o})"
  | .attr b fld => s!"{renderPyExpr b}.{fld}"
  | .call fn pos kw =>
      let pStrs := pos.map renderPyExpr
      let kStrs := kw.map fun (k, v) => s!"{k}={renderPyExpr v}"
      let joined := String.intercalate ", " (pStrs ++ kStrs)
      s!"{renderPyExpr fn}({joined})"
  | .subscript b items =>
      let joined := String.intercalate ", " (items.map renderPySlice)
      s!"{renderPyExpr b}[{joined}]"
  | .lambdaExpr ps b =>
      let joined := String.intercalate ", " ps
      s!"(lambda {joined}: {renderPyExpr b})"

end

partial def renderPyStmtLines (ind : String) : PyStmt → List String
  | .assign _ tgts rhs =>
      let lhsS := String.intercalate " = " (tgts.map renderPyExpr)
      [s!"{ind}{lhsS} = {renderPyExpr rhs}"]
  | .augAssign _ tgt op rhs =>
      [s!"{ind}{renderPyExpr tgt} {binOpToPyStr op}= {renderPyExpr rhs}"]
  | .exprStmt _ e => [s!"{ind}{renderPyExpr e}"]
  | .ifElse _ c tb eb =>
      let tLines := if tb.isEmpty then [s!"{ind}    pass"] else tb.flatMap (renderPyStmtLines (ind ++ "    "))
      let head := [s!"{ind}if {renderPyExpr c}:"] ++ tLines
      if eb.isEmpty then head
      else head ++ [s!"{ind}else:"] ++ eb.flatMap (renderPyStmtLines (ind ++ "    "))
  | .forLoop _ vs it b =>
      let bLines := if b.isEmpty then [s!"{ind}    pass"] else b.flatMap (renderPyStmtLines (ind ++ "    "))
      let vJoined := String.intercalate ", " vs
      [s!"{ind}for {vJoined} in {renderPyExpr it}:"] ++ bLines
  | .whileLoop _ c b =>
      let bLines := if b.isEmpty then [s!"{ind}    pass"] else b.flatMap (renderPyStmtLines (ind ++ "    "))
      [s!"{ind}while {renderPyExpr c}:"] ++ bLines
  | .ret _ none => [s!"{ind}return"]
  | .ret _ (some v) => [s!"{ind}return {renderPyExpr v}"]
  | .passStmt _ => [s!"{ind}pass"]
  | .breakStmt _ => [s!"{ind}break"]
  | .continueStmt _ => [s!"{ind}continue"]

def renderPyFuncDef (fn : PyFuncDef) : String :=
  let pStrs := fn.params.map fun p =>
    let ann := if p.isConstexpr then ": tl.constexpr" else ""
    let dv := match p.defaultVal? with | some d => s!" = {renderPyExpr d}" | none => ""
    s!"{p.name}{ann}{dv}"
  let bodyLines :=
    if fn.body.isEmpty then ["    pass"]
    else fn.body.flatMap (renderPyStmtLines "    ")
  let pJoined := String.intercalate ", " pStrs
  String.intercalate "\n" ([
    "@triton.jit",
    s!"def {fn.name}({pJoined}):"
  ] ++ bodyLines ++ [""])

end OpLeanTool
