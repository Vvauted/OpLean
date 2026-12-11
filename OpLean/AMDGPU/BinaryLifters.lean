/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.Cdna3FullIsaSpec
public import OpLean.AMDGPU.Cdna3DecodeCore
public import OpLean.AMDGPU.HardwareHazards
public import OpLean.AMDGPU.Completeness

/-!
# Zero-TCB In-Kernel CDNA3 Binary-to-CFG Lifter & End-to-End Hardware Certification

Closes the front-end binary lifting trust boundary (`ByteArray` / `.text` 32-bit machine words
$\to$ `SbCfg × NopCfg` $\to$ `CfgSafe ∧ CfgNopSafe`) completely inside Lean 4's kernel:

1. **`decodeOneCdna3` & `decodeWordStream`**: Total, pure-`Init` machine-code decoder driven by
   `cdna3KernelEncodings` (`PosTrie`-indexed official GPUOpen CDNA3 ISA table), rejecting any
   undecoded word, truncated 64-bit word, scratch spill instruction, or indirect branch.
2. **`liftWordsToCfgs`**: $O(I \log I)$ verified CFG constructor using `PosTrie` PC resolution,
   mergesorted basic-block leaders, single-pass instruction slicing, and 64-op block chunking,
   rejecting any unresolved PC-relative branch target.
3. **`checkBinaryFullHardwareSafe_sound` & `checkBinaryRegAndNopSafe_sound`**: End-to-end theorems
   certifying raw `.co` `.text` machine words for BOTH asynchronous FIFO scoreboard safety
   (`CfgSafe` / `CfgRegSafe`) AND synchronous CDNA3 `s_nop` wait-state safety (`CfgNopSafe`).
-/

@[expose] public section

namespace OpLean.AMDGPU

def kSbAgprOffset : Nat := sbAgprOffset
def kSbSgprOffset : Nat := sbSgprOffset

-- `kSbSmemNoDstTag` (= 2511, defined in `ScoreboardCore`) is the pseudo-register written by an
-- SMEM instruction with no SGPR destination so `pendingHasSmem` treats it as out-of-order SMEM
-- while `stepRegSafe` skips WAW checks on it.

/-! ## 1. Pure Bitfield Helpers & Instruction Flag Accessors -/

@[inline] def testFlag (flags bit : Nat) : Bool :=
  ((flags >>> bit) &&& 1) != 0

def dedupKeepOrder (xs : List Nat) : List Nat :=
  let rec go (seen : List Nat) : List Nat → List Nat
    | [] => seen.reverse
    | y :: ys => if seen.contains y then go seen ys else go (y :: seen) ys
  go [] xs

def regRangeCapped (base count cap : Nat) : List Nat :=
  (List.range count).filterMap fun i =>
    if base + i ≤ cap then some (base + i) else none

def decodeSregRange (code count : Nat) : List Nat :=
  if code ≤ 101 then regRangeCapped code count 101 else []

def decodeVsrcVdst (code count widthBits : Nat) (isAcc allow512 : Bool) :
    List Nat × List Nat × List Nat :=
  if allow512 then
    if code ≤ 101 && widthBits == 9 then
      ([], [], regRangeCapped code count 101)
    else if 256 ≤ code && code ≤ 511 && widthBits == 9 then
      let xs := regRangeCapped (code - 256) count 255
      if isAcc then ([], xs, []) else (xs, [], [])
    else if widthBits == 8 then
      let xs := regRangeCapped code count 255
      if isAcc then ([], xs, []) else (xs, [], [])
    else ([], [], [])
  else if widthBits == 8 then
    let xs := regRangeCapped code count 255
    if isAcc then ([], xs, []) else (xs, [], [])
  else if code ≤ 101 then
    ([], [], regRangeCapped code count 101)
  else if 256 ≤ code && code ≤ 511 then
    let xs := regRangeCapped (code - 256) count 255
    if isAcc then ([], xs, []) else (xs, [], [])
  else ([], [], [])

def evalKCond (c : KCond) (enc : KEncSpec) (q : Nat) : Bool :=
  match c with
  | .always => true
  | .ssrc0Ne255 => ((q >>> enc.ssrc0Off) &&& 0xFF) != 255
  | .ssrc0Eq255 => ((q >>> enc.ssrc0Off) &&& 0xFF) == 255
  | .ssrc01Ne255 =>
      (((q >>> enc.ssrc0Off) &&& 0xFF) != 255) && (((q >>> enc.ssrc1Off) &&& 0xFF) != 255)
  | .ssrc0Eq255Ne1 =>
      (((q >>> enc.ssrc0Off) &&& 0xFF) == 255) && (((q >>> enc.ssrc1Off) &&& 0xFF) != 255)
  | .ssrc0Ne255Eq1 =>
      (((q >>> enc.ssrc0Off) &&& 0xFF) != 255) && (((q >>> enc.ssrc1Off) &&& 0xFF) == 255)
  | .ssrc01Eq255 =>
      (((q >>> enc.ssrc0Off) &&& 0xFF) == 255) && (((q >>> enc.ssrc1Off) &&& 0xFF) == 255)
  | .src0Normal =>
      let v := (q >>> enc.src0Off) &&& enc.src0Mask
      v != 249 && v != 250 && v != 255
  | .src0Eq255 => ((q >>> enc.src0Off) &&& enc.src0Mask) == 255
  | .src0Eq250 => ((q >>> enc.src0Off) &&& enc.src0Mask) == 250
  | .src0Eq249 => ((q >>> enc.src0Off) &&& enc.src0Mask) == 249

/-! ## 2. Single-Instruction & Full-Stream Kernel Decoder -/

structure LiftedInstr where
  pc : Nat
  size : Nat
  sbOp : SbOp
  nopOp : Cdna3NopKind
  isBranch : Bool
  isCondBranch : Bool
  isIndBranch : Bool
  isTerminator : Bool
  isScratch : Bool
  branchTarget : Option Nat
  deriving Repr, DecidableEq, Inhabited

structure OpAccum where
  rVg : List Nat := []
  wVg : List Nat := []
  rAg : List Nat := []
  wAg : List Nat := []
  rSg : List Nat := []
  wSg : List Nat := []
  nopRSgMask : Nat := 0
  nopWSgMask : Nat := 0
  rwLaneSgMask : Nat := 0
  writesExec : Bool := false
  writesM0 : Bool := false
  readsM0 : Bool := false
  wideVdataMask : Nat := 0
  mfmaDstMask : Nat := 0
  mfmaAbMask : Nat := 0
  mfmaSrcCMask : Nat := 0
  mfmaSrcCIsVgpr : Bool := false

def sgprCodeSpecialMask (code : Nat) : Nat × Bool × Bool :=
  if code ≤ 101 then (1 <<< (code + kSbSgprOffset), false, false)
  else if code == 106 || code == 107 then (1 <<< sbRegVcc, false, false)
  else if code == 124 then (0, false, true)
  else if code == 126 || code == 127 then (0, true, false)
  else (0, false, false)

def decodeOpsLoop (enc : KEncSpec) (ins : KInstrSpec) (q : Nat)
    (accGlobal accCd : Nat) (ldsBit glcSc0 isAtomic hasIncDec : Bool) :
    List KOpSpec → OpAccum → OpAccum
  | [], acc => acc
  | op :: rest, .mk rVg0 wVg0 rAg0 wAg0 rSg0 wSg0 nRSg0 nWSg0 rwLSg0 wEx0 wM00 rM00 wideM0 mDst0 mAb0 mSrcC0 mSrcVg0 =>
      if op.isImplicit then
        let acc' : OpAccum := match op.role with
          | .vcc =>
              let m := 1 <<< sbRegVcc
              .mk rVg0 wVg0 rAg0 wAg0 rSg0 wSg0
                (if op.isInput then nRSg0 ||| m else nRSg0)
                (if op.isOutput then nWSg0 ||| m else nWSg0)
                rwLSg0 wEx0 wM00 rM00 wideM0 mDst0 mAb0 mSrcC0 mSrcVg0
          | .exec =>
              .mk rVg0 wVg0 rAg0 wAg0 rSg0 wSg0 nRSg0 nWSg0 rwLSg0
                (wEx0 || op.isOutput) wM00 rM00 wideM0 mDst0 mAb0 mSrcC0 mSrcVg0
          | .m0 =>
              .mk rVg0 wVg0 rAg0 wAg0 rSg0 wSg0 nRSg0 nWSg0 rwLSg0 wEx0
                (wM00 || op.isOutput) (rM00 || op.isInput) wideM0 mDst0 mAb0 mSrcC0 mSrcVg0
          | _ =>
              .mk rVg0 wVg0 rAg0 wAg0 rSg0 wSg0 nRSg0 nWSg0 rwLSg0 wEx0 wM00 rM00 wideM0 mDst0 mAb0 mSrcC0 mSrcVg0
        decodeOpsLoop enc ins q accGlobal accCd ldsBit glcSc0 isAtomic hasIncDec rest acc'
      else
        let mutRegCnt? : Option Nat :=
          match op.fkind with
          | .vaddrMubuf =>
              let oBit := if ((q >>> enc.offenOff) &&& 1) != 0 then 1 else 0
              let iBit := if ((q >>> enc.idxenOff) &&& 1) != 0 then 1 else 0
              if oBit + iBit == 0 then none else some (oBit + iBit)
          | .addrFlat =>
              let saddr := if enc.hasSaddr then (q >>> enc.saddrOff) &&& enc.saddrMask else 0x7F
              if saddr != 0x7F && saddr != 0x7C then some 1 else some op.regCnt
          | _ => some op.regCnt
        match mutRegCnt? with
        | none =>
            decodeOpsLoop enc ins q accGlobal accCd ldsBit glcSc0 isAtomic hasIncDec rest
              (.mk rVg0 wVg0 rAg0 wAg0 rSg0 wSg0 nRSg0 nWSg0 rwLSg0 wEx0 wM00 rM00 wideM0 mDst0 mAb0 mSrcC0 mSrcVg0)
        | some regCnt =>
            let fmask := (1 <<< op.bitCnt) - 1
            let val := (q >>> op.bitOff) &&& fmask
            if ldsBit && op.fkind == .vdata && op.isOutput && op.role == .vgprOrAcc then
              decodeOpsLoop enc ins q accGlobal accCd ldsBit glcSc0 isAtomic hasIncDec rest
                (.mk rVg0 wVg0 rAg0 wAg0 rSg0 wSg0 nRSg0 nWSg0 rwLSg0 wEx0 wM00 rM00 wideM0 mDst0 mAb0 mSrcC0 mSrcVg0)
            else
              let tup : List Nat × List Nat × List Nat × Nat × Bool × Bool × Nat :=
                match op.role with
                | .sbase => ([], [], decodeSregRange (val <<< 1) (max 2 regCnt), 0, false, false, 0)
                | .srsrc => ([], [], decodeSregRange (val <<< 2) (max 4 regCnt), 0, false, false, 0)
                | .accvgpr =>
                    match decodeVsrcVdst val regCnt op.bitCnt true true with
                    | (_, ag, _) => ([], ag, [], 0, false, false, 0)
                | .vgpr =>
                    match decodeVsrcVdst val regCnt op.bitCnt false enc.isVop3Fam with
                    | (vg, _, _) => (vg, [], [], 0, false, false, 0)
                | .vgprOrAcc =>
                    let isAcc :=
                      if enc.isMfmaEnc then
                        if op.fkind == .vdst || op.fkind == .src2 then accCd != 0
                        else if op.fkind == .src0 then (accGlobal &&& 0x1) != 0
                        else if op.fkind == .src1 then (accGlobal &&& 0x2) != 0
                        else false
                      else if enc.isDs || enc.isMubufOrMtbuf || enc.isFlatFam then
                        (accGlobal != 0) && (op.fkind == .vdst || op.fkind == .vdata ||
                          op.fkind == .data0 || op.fkind == .data1)
                      else false
                    match decodeVsrcVdst val regCnt op.bitCnt isAcc enc.isVop3Fam with
                    | (vg, ag, _) => (vg, ag, [], 0, false, false, 0)
                | .vgprOrLds =>
                    if !ldsBit then
                      match decodeVsrcVdst val regCnt op.bitCnt false false with
                      | (vg, _, _) => (vg, [], [], 0, false, false, 0)
                    else ([], [], [], 0, false, false, 0)
                | .soffsetSmem =>
                    if enc.hasSoffEn && ((q >>> enc.soffEnOff) &&& 1) == 0 then
                      ([], [], [], 0, false, false, 0)
                    else
                      let sg := decodeSregRange val regCnt
                      match sgprCodeSpecialMask val with
                      | (sm, ex, m0) => ([], [], sg, sm, ex, m0, 0)
                | .sreg =>
                    let sg := decodeSregRange val regCnt
                    match sgprCodeSpecialMask val with
                    | (sm, ex, m0) => ([], [], sg, sm, ex, m0, 0)
                | .laneselSgpr =>
                    let sg := decodeSregRange val regCnt
                    match sgprCodeSpecialMask val with
                    | (sm, ex, m0) =>
                        ([], [], sg, sm, ex, m0, regsToMask (sg.map (· + kSbSgprOffset)) ||| sm)
                | .srcValu =>
                    match decodeVsrcVdst val regCnt op.bitCnt false enc.isVop3Fam with
                    | (vg, ag, sg) =>
                        let sp :=
                          if (enc.isVop3Fam && op.bitCnt == 9) || !enc.isVop3Fam then
                            sgprCodeSpecialMask val
                          else (0, false, false)
                        match sp with
                        | (sm, ex, m0) => (vg, ag, sg, sm, ex, m0, 0)
                | .vcc => ([], [], [], 1 <<< sbRegVcc, false, false, 0)
                | .exec => ([], [], [], 0, true, false, 0)
                | .m0 => ([], [], [], 0, false, true, 0)
                | .scc => ([], [], [], 0, false, false, 0)

              match tup with
              | (curVg, curAg, curSg, specSgMask, specExec, specM0, laneSgM) =>
                  let isAtomData :=
                    isAtomic && !glcSc0 &&
                    (op.fkind == .vdst || op.fkind == .vdata || op.fkind == .sdata || op.fkind == .data0)
                  let opOut := if isAtomData then false else op.isOutput
                  let opIn :=
                    if isAtomData && (op.fkind == .vdst || (enc.isSmem && hasIncDec)) then false
                    else op.isInput

                  let sgMask := regsToMask (curSg.map (· + kSbSgprOffset)) ||| specSgMask
                  let vecMask := regsToMask curVg ||| regsToMask (curAg.map (· + kSbAgprOffset))
                  let isWideStoreData :=
                    testFlag ins.flags 2 && !isAtomic && regCnt > 2 &&
                    (op.fkind == .vdata || op.fkind == .data0)

                  let acc1 : OpAccum := .mk
                    (if opIn then rVg0 ++ curVg else rVg0)
                    (if opOut then wVg0 ++ curVg else wVg0)
                    (if opIn then rAg0 ++ curAg else rAg0)
                    (if opOut then wAg0 ++ curAg else wAg0)
                    (if opIn then rSg0 ++ curSg else rSg0)
                    (if opOut then wSg0 ++ curSg else wSg0)
                    (if opIn then nRSg0 ||| sgMask else nRSg0)
                    (if opOut then nWSg0 ||| sgMask else nWSg0)
                    (rwLSg0 ||| laneSgM)
                    (wEx0 || (opOut && specExec))
                    (wM00 || (opOut && specM0))
                    (rM00 || (opIn && specM0))
                    (if isWideStoreData then wideM0 ||| regsToMask curVg else wideM0)
                    (if enc.isMfmaEnc && op.fkind == .vdst then vecMask else mDst0)
                    (if enc.isMfmaEnc && (op.fkind == .src0 || op.fkind == .src1) then mAb0 ||| vecMask else mAb0)
                    (if enc.isMfmaEnc && op.fkind == .src2 then vecMask else mSrcC0)
                    (if enc.isMfmaEnc && op.fkind == .src2 then !curVg.isEmpty else mSrcVg0)
                  decodeOpsLoop enc ins q accGlobal accCd ldsBit glcSc0 isAtomic hasIncDec rest acc1

def findMatchingInstr (enc : KEncSpec) (q : Nat) : List KInstrSpec → Option KInstrSpec
  | [] => none
  | ins :: rest =>
      if evalKCond ins.cond enc q then some ins else findMatchingInstr enc q rest

def matchEncodings (w0 w1 : Nat) (hasW1 : Bool) (pc : Nat) (isGfx950 : Bool := false) :
    List KEncSpec → Option LiftedInstr
  | [] => none
  | enc :: rest =>
      if (w0 &&& enc.fixedMask) != enc.fixedVal then
        matchEncodings w0 w1 hasW1 pc isGfx950 rest
      else if enc.bitCount == 64 && !hasW1 then
        matchEncodings w0 w1 hasW1 pc isGfx950 rest
      else
        let q := if enc.bitCount == 64 then w0 ||| (w1 <<< 32) else w0
        let opVal := (w0 >>> enc.opOff) &&& enc.opMask
        match PosTrie.getAux 10 opVal enc.opTrie with
        | none => matchEncodings w0 w1 hasW1 pc isGfx950 rest
        | some cands =>
            match findMatchingInstr enc q cands with
            | none => matchEncodings w0 w1 hasW1 pc isGfx950 rest
            | some ins =>
                let accGlobal := if enc.accMask != 0 then (q >>> enc.accOff) &&& enc.accMask else 0
                let accCd := if enc.hasAccCd then (q >>> enc.accCdOff) &&& enc.accCdMask else 0
                let ldsBit := enc.isMubufOrMtbuf && enc.hasLds && (((q >>> enc.ldsOff) &&& 1) != 0)
                let glcSc0 := enc.hasGlcSc0 && (((q >>> enc.glcSc0Off) &&& 1) != 0)
                let isAtomic := testFlag ins.flags 12
                let hasIncDec := testFlag ins.flags 13
                match decodeOpsLoop enc ins q accGlobal accCd ldsBit glcSc0 isAtomic hasIncDec ins.operands {} with
                | .mk rVg0 wVg0 rAg0 wAg0 rSg0 wSg0 nRSg0 nWSg0 rwLSg0 wEx0 wM00 rM00 wideM0 mDst0 mAb0 mSrcC0 mSrcVg0 =>
                    let extraFlatSg : List Nat :=
                      if enc.isFlatFam && enc.hasSaddr then
                        let saddr := (q >>> enc.saddrOff) &&& enc.saddrMask
                        if saddr ≤ 101 then [saddr, saddr + 1] else []
                      else []
                    let rv := dedupKeepOrder rVg0
                    let wv := dedupKeepOrder wVg0
                    let ra := dedupKeepOrder rAg0
                    let wa := dedupKeepOrder wAg0
                    let rs := dedupKeepOrder (rSg0 ++ extraFlatSg)
                    let ws := dedupKeepOrder wSg0
                    let rSb := rv ++ ra.map (· + kSbAgprOffset) ++ rs.map (· + kSbSgprOffset)
                    let wSb := wv ++ wa.map (· + kSbAgprOffset) ++ ws.map (· + kSbSgprOffset)

                    let readsLds := testFlag ins.flags 0
                    let writesLds := testFlag ins.flags 1
                    let writesHbm := testFlag ins.flags 2
                    let isScratch := testFlag ins.flags 3
                    let isBranch := testFlag ins.flags 4
                    let isCondBranch := testFlag ins.flags 5
                    let isIndBranch := testFlag ins.flags 6
                    let isTerminator := testFlag ins.flags 7
                    let isMfma := testFlag ins.flags 8
                    let isWaitcnt := testFlag ins.flags 9
                    let isBarrier := testFlag ins.flags 10
                    let isSNop := testFlag ins.flags 11

                    let simm16 := if enc.hasSimm16 then (q >>> enc.simm16Off) &&& enc.simm16Mask else 0
                    let waitTup :=
                      if isWaitcnt && enc.hasSimm16 then decodeWaitcntSimm16 simm16
                      else (65535, 65535, 7)
                    -- SMEM without an SGPR destination: tag the LGKM entry as SMEM (out of order).
                    let wSbLgkm :=
                      if ins.group == .smem && ws.isEmpty then wSb ++ [kSbSmemNoDstTag] else wSb
                    match waitTup with
                    | (waitVm, waitLg, _) =>
                        let sbOp : SbOp :=
                          if isWaitcnt then .waitcnt waitVm waitLg
                          else if isBarrier then .sBarrier
                          else match ins.counter with
                            | .vmcnt =>
                                if ldsBit && wSb.isEmpty then .issueVmLds rSb
                                else .issueVm rSb wSb writesHbm
                            | .lgkmcnt => .issueLgkm rSb wSbLgkm readsLds writesLds
                            | _ => .valuOrMfma rSb wSb

                        let rVecMask := regsToMask rv ||| regsToMask (ra.map (· + kSbAgprOffset))
                        let wVecMask := regsToMask wv ||| regsToMask (wa.map (· + kSbAgprOffset))
                        let rSgFullMask := nRSg0 ||| regsToMask (extraFlatSg.map (· + kSbSgprOffset))
                        let wideWait : Nat :=
                          if wideM0 == 0 then 0
                          else if enc.isMubufOrMtbuf && enc.hasSoff then
                            let soffCode := (q >>> enc.soffOff) &&& enc.soffMask
                            if soffCode ≤ 101 then 1 else 2
                          else 2

                        let nopOp : Cdna3NopKind :=
                          if isSNop then .sNop ((simm16 &&& 0xF) + 1)
                          else if isMfma then
                            .mfma ins.mfmaFamId ins.mfmaPasses ins.mfmaXdl940 ins.mfmaDgemm isGfx950
                              mDst0 mAb0 mSrcC0 mSrcVg0
                          else match ins.group with
                            | .salu => .salu wM00
                            | .smem => .smem
                            | .vmem => .vmem rSgFullMask rVecMask wVecMask wideM0 wideWait (ldsBit || writesLds)
                            | .ds => .ds rVecMask wVecMask rM00
                            | .valu =>
                                if ldsBit then
                                  .vmem rSgFullMask rVecMask wVecMask 0 0 true
                                else
                                  .valu rSgFullMask nWSg0 rVecMask wVecMask
                                    (wEx0 || testFlag ins.flags 22)
                                    (testFlag ins.flags 16) (testFlag ins.flags 17)
                                    (testFlag ins.flags 18) (testFlag ins.flags 19)
                                    (testFlag ins.flags 20) (testFlag ins.flags 21)
                                    rwLSg0
                            | .other => .other

                        let bt? : Option Nat :=
                          if isBranch && !isIndBranch && enc.hasSimm16 then
                            some (decodeBranchTarget pc simm16)
                          else none
                        -- Rejected (no sound scoreboard lifting): a FLAT-segment instruction
                        -- (`SEG = 0`, `flat_*`) may access LDS as well as memory; it is counted in
                        -- both `vmcnt` and `lgkmcnt` and can decrement them out of order (LLVM
                        -- `SIInsertWaitcnts` then forces `vmcnt(0)`/`lgkmcnt(0)`), which no single
                        -- `SbOp` (one queue, FIFO vm queue) models soundly. `global_*`/`scratch_*`
                        -- (`SEG ≠ 0`) are lifted as VMEM. SMEM instructions without an SGPR
                        -- destination are lifted as SMEM via `kSbSmemNoDstTag` above.
                        let isFlatSeg := enc.isFlatFam && ((w0 >>> 14) &&& 3) == 0
                        if isFlatSeg then none else
                        some {
                          pc := pc
                          size := enc.bitCount / 8
                          sbOp := sbOp
                          nopOp := nopOp
                          isBranch := isBranch
                          isCondBranch := isCondBranch
                          isIndBranch := isIndBranch
                          isTerminator := isTerminator
                          isScratch := isScratch
                          branchTarget := bt?
                        }

/-- Decode one 32/64-bit CDNA3/CDNA4 machine instruction at `pc`. -/
def decodeOneCdna3 (w0 w1 : Nat) (hasW1 : Bool) (pc : Nat) (isGfx950 : Bool := false) : Option LiftedInstr :=
  matchEncodings w0 w1 hasW1 pc isGfx950 cdna3KernelEncodings

/-- Decode an entire `.text` stream of 32-bit little-endian words, rejecting undecoded words,
truncated 64-bit instructions, scratch spills, and indirect branches. -/
def decodeWordStream (words : List Nat) (baseVaddr : Nat) (isGfx950 : Bool := false) : Option (List LiftedInstr) :=
  let rec go (ws : List Nat) (pc : Nat) (acc : List LiftedInstr) : Option (List LiftedInstr) :=
    match ws with
    | [] => some acc.reverse
    | [w0] =>
        match decodeOneCdna3 w0 0 false pc isGfx950 with
        | none => none
        | some ins =>
            if ins.size != 4 || ins.isScratch || ins.isIndBranch then none
            else some (ins :: acc).reverse
    | w0 :: w1 :: rest =>
        match decodeOneCdna3 w0 w1 true pc isGfx950 with
        | none => none
        | some ins =>
            if ins.isScratch || ins.isIndBranch then none
            else if ins.size == 8 then
              let pc' := pc + 8
              if pc' == 0 then none else go rest pc' (ins :: acc)
            else
              let pc' := pc + 4
              if pc' == 0 then none else go (w1 :: rest) pc' (ins :: acc)
  go words baseVaddr []

/-! ## 3. Pure $O(I \log I)$ Mergesort, Basic-Block Partitioning & 64-Op Splitting -/

def mergeDedupFuel : Nat → List Nat → List Nat → List Nat
  | 0, xs, ys => xs ++ ys
  | _ + 1, [], ys => ys
  | _ + 1, xs, [] => xs
  | fuel + 1, x :: xr, y :: yr =>
      if x < y then x :: mergeDedupFuel fuel xr (y :: yr)
      else if y < x then y :: mergeDedupFuel fuel (x :: xr) yr
      else x :: mergeDedupFuel fuel xr yr

def mergeDedup (xs ys : List Nat) : List Nat :=
  mergeDedupFuel (xs.length + ys.length + 1) xs ys

def mergePairs : List (List Nat) → List (List Nat)
  | [] => []
  | [a] => [a]
  | a :: b :: rest => mergeDedup a b :: mergePairs rest

def mergeAll (fuel : Nat) : List (List Nat) → List Nat
  | [] => []
  | [a] => a
  | xs =>
      match fuel with
      | 0 => xs.foldl mergeDedup []
      | f + 1 => mergeAll f (mergePairs xs)

def sortDedupNat (xs : List Nat) : List Nat :=
  mergeAll 24 (xs.map (fun x => [x]))

def buildPcTrie : Nat → PosTrie Nat → List LiftedInstr → PosTrie Nat
  | _, t, [] => t
  | idx, t, ins :: rest =>
      buildPcTrie (idx + 1) (PosTrie.insertAux 22 ins.pc idx t) rest

def collectLeaders (nIns : Nat) (pcTrie : PosTrie Nat) :
    Nat → List LiftedInstr → List Nat → Option (List Nat)
  | _, [], acc => some acc
  | idx, ins :: rest, acc =>
      if ins.isBranch || ins.isTerminator then
        let acc1 := if idx + 1 < nIns then (idx + 1) :: acc else acc
        match ins.branchTarget with
        | none => collectLeaders nIns pcTrie (idx + 1) rest acc1
        | some bt =>
            match PosTrie.getAux 22 bt pcTrie with
            | none => none
            | some tIdx => collectLeaders nIns pcTrie (idx + 1) rest (tIdx :: acc1)
      else
        collectLeaders nIns pcTrie (idx + 1) rest acc

def buildLeaderTrie : Nat → PosTrie Nat → List Nat → PosTrie Nat
  | _, t, [] => t
  | bi, t, startI :: rest =>
      buildLeaderTrie (bi + 1) (PosTrie.insertAux 20 startI bi t) rest

def takeSpan : Nat → List LiftedInstr → List LiftedInstr × List LiftedInstr
  | 0, xs => ([], xs)
  | _ + 1, [] => ([], [])
  | k + 1, x :: xs =>
      match takeSpan k xs with
      | (hd, tl) => (x :: hd, tl)

def sliceRawBlocks (pcTrie leaderTrie : PosTrie Nat) (nIns : Nat) :
    List Nat → List LiftedInstr → List (List LiftedInstr × List Nat)
  | [], _ => []
  | [_], rem =>
      let endI := nIns
      let slice := rem
      let succs :=
        match slice.getLast? with
        | none => []
        | some last =>
            if last.isTerminator then []
            else if last.isBranch then
              let s1 := match last.branchTarget.bind (fun bt => PosTrie.getAux 22 bt pcTrie)
                              |>.bind (fun tIdx => PosTrie.getAux 20 tIdx leaderTrie) with
                        | some b => [b] | none => []
              if last.isCondBranch then
                match PosTrie.getAux 20 endI leaderTrie with
                | some ft => if s1.contains ft then s1 else s1 ++ [ft]
                | none => s1
              else s1
            else
              match PosTrie.getAux 20 endI leaderTrie with
              | some ft => [ft] | none => []
      [(slice, succs)]
  | startI :: nextI :: restL, rem =>
      let span := nextI - startI
      match takeSpan span rem with
      | (slice, rem') =>
          let endI := nextI
          let succs :=
            match slice.getLast? with
            | none => []
            | some last =>
                if last.isTerminator then []
                else if last.isBranch then
                  let s1 := match last.branchTarget.bind (fun bt => PosTrie.getAux 22 bt pcTrie)
                                  |>.bind (fun tIdx => PosTrie.getAux 20 tIdx leaderTrie) with
                            | some b => [b] | none => []
                  if last.isCondBranch then
                    match PosTrie.getAux 20 endI leaderTrie with
                    | some ft => if s1.contains ft then s1 else s1 ++ [ft]
                    | none => s1
                  else s1
                else
                  match PosTrie.getAux 20 endI leaderTrie with
                  | some ft => [ft] | none => []
          (slice, succs) :: sliceRawBlocks pcTrie leaderTrie nIns (nextI :: restL) rem'

def chunkList {α : Type} (maxOps : Nat) : Nat → List α → List (List α)
  | 0, xs => if xs.isEmpty then [] else [xs]
  | fuel + 1, xs =>
      if xs.length ≤ maxOps then [xs]
      else
        let hd := xs.take maxOps
        let tl := xs.drop maxOps
        hd :: chunkList maxOps fuel tl

def buildChunkMapping (maxOps : Nat) :
    Nat → Nat → PosTrie Nat → List (List LiftedInstr × List Nat) →
    PosTrie Nat × List (List LiftedInstr × Option (List Nat) × Nat)
  | _, _, firstTrie, [] => (firstTrie, [])
  | origIdx, curIdx, firstTrie, (ins, succs) :: rest =>
      let t' := PosTrie.insertAux 20 origIdx curIdx firstTrie
      let chunks := chunkList maxOps (ins.length + 1) ins
      let rec attachChunks (cIdx : Nat) : List (List LiftedInstr) →
          Nat × List (List LiftedInstr × Option (List Nat) × Nat)
        | [] => (cIdx, [])
        | [lastC] => (cIdx + 1, [(lastC, some succs, cIdx + 1)])
        | c :: cs =>
            match attachChunks (cIdx + 1) cs with
            | (endIdx, tailRes) => (endIdx, (c, none, cIdx + 1) :: tailRes)
      match attachChunks curIdx chunks with
      | (nextCurIdx, curChunks) =>
          match buildChunkMapping maxOps (origIdx + 1) nextCurIdx t' rest with
          | (finalTrie, restChunks) => (finalTrie, curChunks ++ restChunks)

@[inline] def withStrictTrie {α β : Type} (t : PosTrie α) (k : PosTrie α → β) : β :=
  match t with
  | .leaf => k .leaf
  | .node v l r => k (.node v l r)

/-- Lift raw 32-bit little-endian CDNA3/CDNA4 `.text` words into verified `(SbCfg × NopCfg)`, matching
`cfgFromDecodedKernel` (`maxBlockOps = 64`) block-for-block. -/
def liftWordsToCfgs (words : List Nat) (baseVaddr : Nat) (isGfx950 : Bool := false) : Option (SbCfg × NopCfg) :=
  match decodeWordStream words baseVaddr isGfx950 with
  | none => none
  | some instrs =>
      let nIns := instrs.length
      if nIns == 0 then some ([], [])
      else
        withStrictTrie (buildPcTrie 0 .leaf instrs) fun pcTrie =>
          match collectLeaders nIns pcTrie 0 instrs [0] with
          | none => none
          | some rawLeaders =>
              let sortedLeaders := sortDedupNat rawLeaders
              withStrictTrie (buildLeaderTrie 0 .leaf sortedLeaders) fun leaderTrie =>
                let rawBlocks := sliceRawBlocks pcTrie leaderTrie nIns sortedLeaders instrs
                match buildChunkMapping 64 0 0 .leaf rawBlocks with
                | (firstTrie, preBlocks) =>
                    withStrictTrie firstTrie fun fTrie =>
                      let sbBlocks : SbCfg := preBlocks.map fun (cIns, origSuccs?, nxtIdx) =>
                        let succs := match origSuccs? with
                          | none => [nxtIdx]
                          | some os => os.filterMap (fun s => PosTrie.getAux 20 s fTrie)
                        { ops := cIns.map (·.sbOp), succs := succs }
                      let nopBlocks : NopCfg := preBlocks.map fun (cIns, origSuccs?, nxtIdx) =>
                        let succs := match origSuccs? with
                          | none => [nxtIdx]
                          | some os => os.filterMap (fun s => PosTrie.getAux 20 s fTrie)
                        { ops := cIns.map (·.nopOp), succs := succs }
                      some (sbBlocks, nopBlocks)

/-! ## 4. End-to-End Zero-TCB Binary Certification Theorems -/

/-- Decidable end-to-end checker: decodes `words` into `(sbCfg, nopCfg)` and verifies BOTH full
scoreboard + LDS safety (`CfgSafe sbCfg`) AND CDNA3 `s_nop` safety (`CfgNopSafe nopCfg`). -/
def checkBinaryFullHardwareSafe (words : List Nat) (baseVaddr : Nat)
    (minv : List MaskScoreboard) (winv : List NopWheel) : Bool :=
  match liftWordsToCfgs words baseVaddr with
  | none => false
  | some (sbCfg, nopCfg) =>
      checkCfgMaskSafe sbCfg minv && checkCfgNopSafe nopCfg winv

/-- Decidable end-to-end checker: decodes `words` into `(sbCfg, nopCfg)` and verifies BOTH
unconditional register RAW/WAW safety (`CfgRegSafe sbCfg`) AND CDNA3 `s_nop` safety (`CfgNopSafe nopCfg`). -/
def checkBinaryRegAndNopSafe (words : List Nat) (baseVaddr : Nat)
    (minv : List MaskScoreboard) (winv : List NopWheel) : Bool :=
  match liftWordsToCfgs words baseVaddr with
  | none => false
  | some (sbCfg, nopCfg) =>
      checkCfgMaskRegSafe sbCfg minv && checkCfgNopSafe nopCfg winv

/-- Master Zero-TCB Binary Theorem (Full `CfgSafe` + `CfgNopSafe`):
Starting directly from the literal 32-bit `.text` machine words of a `.co` ELF binary, proves
that every instruction decodes cleanly without spills or indirect jumps, every branch resolves,
and all paths across unbounded loop iterations satisfy `CfgSafe` and `CfgNopSafe`. -/
theorem checkBinaryFullHardwareSafe_sound
    {words : List Nat} {baseVaddr : Nat}
    {minv : List MaskScoreboard} {winv : List NopWheel}
    (hok : checkBinaryFullHardwareSafe words baseVaddr minv winv = true) :
    ∃ sbCfg nopCfg,
      liftWordsToCfgs words baseVaddr = some (sbCfg, nopCfg) ∧
      CfgSafe sbCfg ∧ CfgNopSafe nopCfg := by
  unfold checkBinaryFullHardwareSafe at hok
  cases hlift : liftWordsToCfgs words baseVaddr with
  | none => rw [hlift] at hok; cases hok
  | some pair =>
      rcases pair with ⟨sbCfg, nopCfg⟩
      rw [hlift] at hok
      simp only [Bool.and_eq_true] at hok
      exact ⟨sbCfg, nopCfg, rfl, checkCfgMaskSafe_sound hok.1, checkCfgNopSafe_sound hok.2⟩

/-- Decidable end-to-end checker: decodes `words` into `(sbCfg, nopCfg)` and verifies full
asynchronous scoreboard + LDS safety (`CfgSafe sbCfg`) directly from `.text` machine words. -/
def checkBinarySbSafe (words : List Nat) (baseVaddr : Nat)
    (minv : List MaskScoreboard) : Bool :=
  match liftWordsToCfgs words baseVaddr with
  | none => false
  | some (sbCfg, _) => checkCfgMaskSafe sbCfg minv

/-- Decidable end-to-end checker: decodes `words` into `(sbCfg, nopCfg)` and verifies
unconditional register RAW/WAW safety (`CfgRegSafe sbCfg`) directly from `.text` machine words. -/
def checkBinarySbRegSafe (words : List Nat) (baseVaddr : Nat)
    (minv : List MaskScoreboard) : Bool :=
  match liftWordsToCfgs words baseVaddr with
  | none => false
  | some (sbCfg, _) => checkCfgMaskRegSafe sbCfg minv

/-- Master Zero-TCB Binary Scoreboard Theorem (`CfgSafe`). -/
theorem checkBinarySbSafe_sound
    {words : List Nat} {baseVaddr : Nat}
    {minv : List MaskScoreboard}
    (hok : checkBinarySbSafe words baseVaddr minv = true) :
    ∃ sbCfg nopCfg,
      liftWordsToCfgs words baseVaddr = some (sbCfg, nopCfg) ∧
      CfgSafe sbCfg := by
  unfold checkBinarySbSafe at hok
  cases hlift : liftWordsToCfgs words baseVaddr with
  | none => rw [hlift] at hok; cases hok
  | some pair =>
      rcases pair with ⟨sbCfg, nopCfg⟩
      rw [hlift] at hok
      exact ⟨sbCfg, nopCfg, rfl, checkCfgMaskSafe_sound hok⟩

/-- Master Zero-TCB Binary Scoreboard Theorem (`CfgRegSafe`). -/
theorem checkBinarySbRegSafe_sound
    {words : List Nat} {baseVaddr : Nat}
    {minv : List MaskScoreboard}
    (hok : checkBinarySbRegSafe words baseVaddr minv = true) :
    ∃ sbCfg nopCfg,
      liftWordsToCfgs words baseVaddr = some (sbCfg, nopCfg) ∧
      CfgRegSafe sbCfg := by
  unfold checkBinarySbRegSafe at hok
  cases hlift : liftWordsToCfgs words baseVaddr with
  | none => rw [hlift] at hok; cases hok
  | some pair =>
      rcases pair with ⟨sbCfg, nopCfg⟩
      rw [hlift] at hok
      exact ⟨sbCfg, nopCfg, rfl, checkCfgMaskRegSafe_sound hok⟩

/-- Master Zero-TCB Binary Theorem (`CfgRegSafe` + `CfgNopSafe`). -/
theorem checkBinaryRegAndNopSafe_sound
    {words : List Nat} {baseVaddr : Nat}
    {minv : List MaskScoreboard} {winv : List NopWheel}
    (hok : checkBinaryRegAndNopSafe words baseVaddr minv winv = true) :
    ∃ sbCfg nopCfg,
      liftWordsToCfgs words baseVaddr = some (sbCfg, nopCfg) ∧
      CfgRegSafe sbCfg ∧ CfgNopSafe nopCfg := by
  unfold checkBinaryRegAndNopSafe at hok
  cases hlift : liftWordsToCfgs words baseVaddr with
  | none => rw [hlift] at hok; cases hok
  | some pair =>
      rcases pair with ⟨sbCfg, nopCfg⟩
      rw [hlift] at hok
      simp only [Bool.and_eq_true] at hok
      exact ⟨sbCfg, nopCfg, rfl, checkCfgMaskRegSafe_sound hok.1, checkCfgNopSafe_sound hok.2⟩

/-! ### Constructor-Trie Zero-TCB Binary Certification Theorems -/

def checkBinaryFullHardwareTrieSafe (words : List Nat) (baseVaddr : Nat)
    (tMask : PosTrie MaskScoreboard) (tNop : PosTrie NopWheel) : Bool :=
  match liftWordsToCfgs words baseVaddr with
  | none => false
  | some (sbCfg, nopCfg) =>
      checkCfgTrieSafe sbCfg tMask && checkCfgNopTrieSafe nopCfg tNop

def checkBinaryRegAndNopTrieSafe (words : List Nat) (baseVaddr : Nat)
    (tMask : PosTrie MaskScoreboard) (tNop : PosTrie NopWheel) : Bool :=
  match liftWordsToCfgs words baseVaddr with
  | none => false
  | some (sbCfg, nopCfg) =>
      checkCfgTrieRegSafe sbCfg tMask && checkCfgNopTrieSafe nopCfg tNop

def checkBinarySbTrieSafe (words : List Nat) (baseVaddr : Nat)
    (tMask : PosTrie MaskScoreboard) : Bool :=
  match liftWordsToCfgs words baseVaddr with
  | none => false
  | some (sbCfg, _) => checkCfgTrieSafe sbCfg tMask

def checkBinarySbRegTrieSafe (words : List Nat) (baseVaddr : Nat)
    (tMask : PosTrie MaskScoreboard) : Bool :=
  match liftWordsToCfgs words baseVaddr with
  | none => false
  | some (sbCfg, _) => checkCfgTrieRegSafe sbCfg tMask

theorem checkBinaryFullHardwareTrieSafe_sound
    {words : List Nat} {baseVaddr : Nat}
    {tMask : PosTrie MaskScoreboard} {tNop : PosTrie NopWheel}
    (hok : checkBinaryFullHardwareTrieSafe words baseVaddr tMask tNop = true) :
    ∃ sbCfg nopCfg,
      liftWordsToCfgs words baseVaddr = some (sbCfg, nopCfg) ∧
      CfgSafe sbCfg ∧ CfgNopSafe nopCfg := by
  unfold checkBinaryFullHardwareTrieSafe at hok
  cases hlift : liftWordsToCfgs words baseVaddr with
  | none => rw [hlift] at hok; cases hok
  | some pair =>
      rcases pair with ⟨sbCfg, nopCfg⟩
      rw [hlift] at hok
      simp only [Bool.and_eq_true] at hok
      exact ⟨sbCfg, nopCfg, rfl, checkCfgTrieSafe_sound hok.1, checkCfgNopTrieSafe_sound hok.2⟩

theorem checkBinaryRegAndNopTrieSafe_sound
    {words : List Nat} {baseVaddr : Nat}
    {tMask : PosTrie MaskScoreboard} {tNop : PosTrie NopWheel}
    (hok : checkBinaryRegAndNopTrieSafe words baseVaddr tMask tNop = true) :
    ∃ sbCfg nopCfg,
      liftWordsToCfgs words baseVaddr = some (sbCfg, nopCfg) ∧
      CfgRegSafe sbCfg ∧ CfgNopSafe nopCfg := by
  unfold checkBinaryRegAndNopTrieSafe at hok
  cases hlift : liftWordsToCfgs words baseVaddr with
  | none => rw [hlift] at hok; cases hok
  | some pair =>
      rcases pair with ⟨sbCfg, nopCfg⟩
      rw [hlift] at hok
      simp only [Bool.and_eq_true] at hok
      exact ⟨sbCfg, nopCfg, rfl, checkCfgTrieRegSafe_sound hok.1, checkCfgNopTrieSafe_sound hok.2⟩

theorem checkBinarySbTrieSafe_sound
    {words : List Nat} {baseVaddr : Nat}
    {tMask : PosTrie MaskScoreboard}
    (hok : checkBinarySbTrieSafe words baseVaddr tMask = true) :
    ∃ sbCfg nopCfg,
      liftWordsToCfgs words baseVaddr = some (sbCfg, nopCfg) ∧
      CfgSafe sbCfg := by
  unfold checkBinarySbTrieSafe at hok
  cases hlift : liftWordsToCfgs words baseVaddr with
  | none => rw [hlift] at hok; cases hok
  | some pair =>
      rcases pair with ⟨sbCfg, nopCfg⟩
      rw [hlift] at hok
      exact ⟨sbCfg, nopCfg, rfl, checkCfgTrieSafe_sound hok⟩

theorem checkBinarySbRegTrieSafe_sound
    {words : List Nat} {baseVaddr : Nat}
    {tMask : PosTrie MaskScoreboard}
    (hok : checkBinarySbRegTrieSafe words baseVaddr tMask = true) :
    ∃ sbCfg nopCfg,
      liftWordsToCfgs words baseVaddr = some (sbCfg, nopCfg) ∧
      CfgRegSafe sbCfg := by
  unfold checkBinarySbRegTrieSafe at hok
  cases hlift : liftWordsToCfgs words baseVaddr with
  | none => rw [hlift] at hok; cases hok
  | some pair =>
      rcases pair with ⟨sbCfg, nopCfg⟩
      rw [hlift] at hok
      exact ⟨sbCfg, nopCfg, rfl, checkCfgTrieRegSafe_sound hok⟩

end OpLean.AMDGPU
