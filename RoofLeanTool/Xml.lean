/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

import RoofLeanTool.Common

namespace RoofLeanTool

structure XmlAttr where
  name : String
  value : String
  deriving Repr, Inhabited

inductive XmlNode where
  | elem (tag : String) (attrs : Array XmlAttr) (children : Array XmlNode)
  | text (content : String)
  deriving Repr, Inhabited

namespace XmlNode

def tagName? : XmlNode → Option String
  | .elem tag _ _ => some tag
  | .text _ => none

def getAttr? (n : XmlNode) (key : String) : Option String :=
  match n with
  | .elem _ attrs _ => (attrs.find? (fun a => a.name == key)).map (·.value)
  | .text _ => none

def directText : XmlNode → String
  | .text s => s
  | .elem _ _ children =>
      String.join (children.toList.filterMap fun c =>
        match c with
        | .text s => some s
        | _ => none)

def findChildren (n : XmlNode) (tag : String) : Array XmlNode :=
  match n with
  | .text _ => #[]
  | .elem _ _ children =>
      children.filter fun c =>
        match c with
        | .elem t _ _ => t == tag
        | _ => false

def findChild? (n : XmlNode) (tag : String) : Option XmlNode :=
  match n with
  | .text _ => none
  | .elem _ _ children =>
      children.find? fun c =>
        match c with
        | .elem t _ _ => t == tag
        | _ => false

def findText? (n : XmlNode) (tag : String) : Option String :=
  (n.findChild? tag).map (·.directText)

def findPath? (n : XmlNode) : List String → Option XmlNode
  | [] => some n
  | p :: ps =>
      match n.findChild? p with
      | some c => c.findPath? ps
      | none => none

def findPathText? (n : XmlNode) (path : List String) : Option String :=
  (n.findPath? path).map (·.directText)

partial def findAllPath (n : XmlNode) : List String → Array XmlNode
  | [] => #[n]
  | [p] => n.findChildren p
  | p :: ps =>
      let kids := n.findChildren p
      kids.foldl (fun acc c => acc ++ c.findAllPath ps) #[]

def childElements : XmlNode → Array XmlNode
  | .text _ => #[]
  | .elem _ _ children =>
      children.filter fun c =>
        match c with
        | .elem _ _ _ => true
        | .text _ => false

end XmlNode

private def isSpaceByte (b : UInt8) : Bool :=
  b == 32 || b == 9 || b == 10 || b == 13

private def isNameStartByte (b : UInt8) : Bool :=
  (65 ≤ b && b ≤ 90) || (97 ≤ b && b ≤ 122) || b == 95 || b == 58 || b ≥ 128

private def isNameCharByte (b : UInt8) : Bool :=
  isNameStartByte b || (48 ≤ b && b ≤ 57) || b == 45 || b == 46

private partial def decodeXmlEntitiesGo : List Char → List Char → String
  | [], acc => String.ofList acc.reverse
  | '&' :: rest, acc =>
      match splitOnce? (String.ofList rest) ";" with
      | none => String.ofList (acc.reverse ++ ['&'] ++ rest)
      | some (ent, after) =>
          let decoded? : Option Char :=
            if ent == "amp" then some '&'
            else if ent == "lt" then some '<'
            else if ent == "gt" then some '>'
            else if ent == "quot" then some '"'
            else if ent == "apos" then some '\''
            else if ent.startsWith "#x" || ent.startsWith "#X" then
              (parseHexNat? (dropStr ent 2)).map Char.ofNat
            else if ent.startsWith "#" then
              ((dropStr ent 1).toNat?).map Char.ofNat
            else none
          match decoded? with
          | some ch => decodeXmlEntitiesGo after.toList (ch :: acc)
          | none => decodeXmlEntitiesGo rest ('&' :: acc)
  | c :: rest, acc => decodeXmlEntitiesGo rest (c :: acc)

private def decodeXmlEntities (s : String) : String :=
  if !(s.contains '&') then s
  else decodeXmlEntitiesGo s.toList []

private structure XmlState where
  bs : ByteArray
  pos : Nat
  n : Nat

private def sliceString (bs : ByteArray) (s e : Nat) : String :=
  if e ≤ s then ""
  else
    let sub := bs.extract s e
    match String.fromUTF8? sub with
    | some str => str
    | none => String.ofList ((sub.toList).map (fun b => Char.ofNat b.toNat))

private partial def skipWsGo (st : XmlState) (p : Nat) : Nat :=
  if p < st.n && isSpaceByte (st.bs.get! p) then skipWsGo st (p + 1) else p

private def skipWs (st : XmlState) : XmlState :=
  { st with pos := skipWsGo st st.pos }

private def startsAt (bs : ByteArray) (pos : Nat) (pat : ByteArray) : Bool :=
  if pos + pat.size > bs.size then false
  else
    let rec check (k : Nat) : Bool :=
      if k ≥ pat.size then true
      else if bs.get! (pos + k) == pat.get! k then check (k + 1)
      else false
    check 0

private partial def findBytesGo (bs pat : ByteArray) (limit p : Nat) : Option Nat :=
  if p + pat.size > limit then none
  else if startsAt bs p pat then some p
  else findBytesGo bs pat limit (p + 1)

private def findBytes (bs : ByteArray) (fromPos : Nat) (pat : ByteArray) : Option Nat :=
  findBytesGo bs pat bs.size fromPos

private def patCommentEnd : ByteArray := "-->".toUTF8
private def patCdataStart : ByteArray := "<![CDATA[".toUTF8
private def patCdataEnd : ByteArray := "]]>".toUTF8
private def patPiEnd : ByteArray := "?>".toUTF8
private def patCommentStart : ByteArray := "<!--".toUTF8

private partial def readNameGo (st : XmlState) (p : Nat) : Nat :=
  if p < st.n && isNameCharByte (st.bs.get! p) then readNameGo st (p + 1) else p

private def readName (st : XmlState) : Except String (String × XmlState) :=
  let s := st.pos
  if s ≥ st.n || !isNameCharByte (st.bs.get! s) then
    .error s!"XML: expected identifier at byte offset {s}"
  else
    let e := readNameGo st s
    .ok (sliceString st.bs s e, { st with pos := e })

private def skipMiscItem (st : XmlState) : Except String (Option XmlState) := do
  let st := skipWs st
  if st.pos + 2 ≤ st.n && st.bs.get! st.pos == 60 then -- '<'
    let next := st.bs.get! (st.pos + 1)
    if next == 63 then -- "<?"
      match findBytes st.bs (st.pos + 2) patPiEnd with
      | some endPos => return some { st with pos := endPos + 2 }
      | none => .error s!"XML: unterminated processing instruction at {st.pos}"
    else if startsAt st.bs st.pos patCommentStart then -- "<!--"
      match findBytes st.bs (st.pos + 4) patCommentEnd with
      | some endPos => return some { st with pos := endPos + 3 }
      | none => .error s!"XML: unterminated comment at {st.pos}"
    else if next == 33 && !startsAt st.bs st.pos patCdataStart then -- "<!DOCTYPE ..."
      let rec scanEnd (p : Nat) (inBrack : Bool) : Nat :=
        if p ≥ st.n then st.n
        else
          let b := st.bs.get! p
          if b == 91 then scanEnd (p + 1) true
          else if b == 93 then scanEnd (p + 1) false
          else if b == 62 && !inBrack then p + 1
          else scanEnd (p + 1) inBrack
      return some { st with pos := scanEnd (st.pos + 2) false }
    else return none
  else return none

private partial def skipProlog (st : XmlState) : Except String XmlState := do
  match (← skipMiscItem st) with
  | some st' => skipProlog st'
  | none => return skipWs st

private def parseAttrs (st : XmlState) : Except String (Array XmlAttr × XmlState) := do
  let mut cur := st
  let mut attrs : Array XmlAttr := #[]
  repeat do
    cur := skipWs cur
    if cur.pos ≥ cur.n then
      throw s!"XML: unexpected EOF inside start tag attributes"
    let b := cur.bs.get! cur.pos
    if b == 62 || (b == 47 && cur.pos + 1 < cur.n && cur.bs.get! (cur.pos + 1) == 62) then
      break
    let (aname, st1) ← readName cur
    let st2 := skipWs st1
    if st2.pos ≥ st2.n || st2.bs.get! st2.pos != 61 then -- '='
      throw s!"XML: expected '=' after attribute '{aname}' at {st2.pos}"
    let st3 := skipWs { st2 with pos := st2.pos + 1 }
    if st3.pos ≥ st3.n then
      throw s!"XML: expected quote for attribute '{aname}'"
    let q := st3.bs.get! st3.pos
    if q != 34 && q != 39 then
      throw s!"XML: expected quote after '=' for attribute '{aname}' at {st3.pos}"
    let valStart := st3.pos + 1
    let rec findQuote (p : Nat) (hasAmp : Bool) : Except String (Nat × Bool) :=
      if p ≥ st3.n then .error s!"XML: unterminated attribute '{aname}'"
      else
        let c := st3.bs.get! p
        if c == q then .ok (p, hasAmp)
        else findQuote (p + 1) (hasAmp || c == 38)
    let (valEnd, hasAmp) ← findQuote valStart false
    let rawVal := sliceString st3.bs valStart valEnd
    let val := if hasAmp then decodeXmlEntities rawVal else rawVal
    attrs := attrs.push ⟨aname, val⟩
    cur := { st3 with pos := valEnd + 1 }
  return (attrs, cur)

private partial def parseElement (st : XmlState) : Except String (XmlNode × XmlState) := do
  if st.pos ≥ st.n || st.bs.get! st.pos != 60 then
    throw s!"XML: expected '<' at {st.pos}"
  let st1 := { st with pos := st.pos + 1 }
  let (tag, st2) ← readName st1
  let (attrs, st3) ← parseAttrs st2
  if st3.pos + 1 < st3.n && st3.bs.get! st3.pos == 47 && st3.bs.get! (st3.pos + 1) == 62 then
    return (.elem tag attrs #[], { st3 with pos := st3.pos + 2 })
  if st3.pos ≥ st3.n || st3.bs.get! st3.pos != 62 then
    throw s!"XML: expected '>' closing <{tag}> at {st3.pos}"
  let mut cur : XmlState := { st3 with pos := st3.pos + 1 }
  let mut children : Array XmlNode := #[]
  repeat do
    if cur.pos ≥ cur.n then
      throw s!"XML: unexpected EOF before </{tag}>"
    if cur.bs.get! cur.pos == 60 then -- '<'
      if cur.pos + 1 < cur.n && cur.bs.get! (cur.pos + 1) == 47 then -- "</"
        let stClose := { cur with pos := cur.pos + 2 }
        let (closeTag, stClose1) ← readName stClose
        let stClose2 := skipWs stClose1
        if closeTag != tag then
          throw s!"XML: mismatched closing tag </{closeTag}> for <{tag}> at {cur.pos}"
        if stClose2.pos ≥ stClose2.n || stClose2.bs.get! stClose2.pos != 62 then
          throw s!"XML: expected '>' after </{closeTag}>"
        cur := { stClose2 with pos := stClose2.pos + 1 }
        break
      else if startsAt cur.bs cur.pos patCommentStart then
        match findBytes cur.bs (cur.pos + 4) patCommentEnd with
        | some endPos => cur := { cur with pos := endPos + 3 }
        | none => throw s!"XML: unterminated comment inside <{tag}>"
      else if startsAt cur.bs cur.pos patCdataStart then
        match findBytes cur.bs (cur.pos + patCdataStart.size) patCdataEnd with
        | some endPos =>
            let txt := sliceString cur.bs (cur.pos + patCdataStart.size) endPos
            children := children.push (.text txt)
            cur := { cur with pos := endPos + 3 }
        | none => throw s!"XML: unterminated CDATA inside <{tag}>"
      else if cur.pos + 1 < cur.n && cur.bs.get! (cur.pos + 1) == 63 then
        match findBytes cur.bs (cur.pos + 2) patPiEnd with
        | some endPos => cur := { cur with pos := endPos + 2 }
        | none => throw s!"XML: unterminated PI inside <{tag}>"
      else
        let (child, curNext) ← parseElement cur
        children := children.push child
        cur := curNext
    else
      let txtStart := cur.pos
      let rec scanText (p : Nat) (hasAmp : Bool) : Nat × Bool :=
        if p ≥ cur.n || cur.bs.get! p == 60 then (p, hasAmp)
        else scanText (p + 1) (hasAmp || cur.bs.get! p == 38)
      let (txtEnd, hasAmp) := scanText txtStart false
      let rawTxt := sliceString cur.bs txtStart txtEnd
      let txt := if hasAmp then decodeXmlEntities rawTxt else rawTxt
      if !txt.isEmpty then
        children := children.push (.text txt)
      cur := { cur with pos := txtEnd }
  return (.elem tag attrs children, cur)

def parseXml (bs : ByteArray) : Except String XmlNode := do
  -- Skip optional UTF-8 BOM
  let start :=
    if bs.size ≥ 3 && bs.get! 0 == 0xEF && bs.get! 1 == 0xBB && bs.get! 2 == 0xBF then 3 else 0
  let st0 : XmlState := { bs := bs, pos := start, n := bs.size }
  let st1 ← skipProlog st0
  let (root, _) ← parseElement st1
  return root

end RoofLeanTool
