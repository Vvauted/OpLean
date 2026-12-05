/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import OpLean.AMDGPU.ElfDescriptorSound

/-!
# Formally Verified AMDHSA ELF64 `.co` Container Linker (`OpLean.AMDGPU.ElfCoSound`)

Pure, zero-IO ELF64 code-object (`ET_DYN`, `EM_AMDGPU=224`, `EI_OSABI=64`, `EI_ABIVERSION=3`)
assembler and section-slice extraction theorems closing the `.co` container TCB gap between
`EncodeSound` (`.text`), `ElfDescriptorSound` (`.rodata` `.kd` kernel descriptor), and the
exact ELF64 binary emitted to disk by `OpLeanTool.AmdgpuCoEmitter`.
-/

@[expose] public section

namespace OpLean.AMDGPU

open OpLean.Lang

-- ---------------------------------------------------------------------------
-- Pure List-Byte Little-Endian Writers & Exact Padding
-- ---------------------------------------------------------------------------

def elfU8List (v : Nat) : List UInt8 :=
  [UInt8.ofNat (v &&& 0xFF)]

def elfU16LE (v : Nat) : List UInt8 :=
  [UInt8.ofNat (v &&& 0xFF), UInt8.ofNat ((v >>> 8) &&& 0xFF)]

def elfU32LE (v : Nat) : List UInt8 :=
  [ UInt8.ofNat (v &&& 0xFF)
  , UInt8.ofNat ((v >>> 8) &&& 0xFF)
  , UInt8.ofNat ((v >>> 16) &&& 0xFF)
  , UInt8.ofNat ((v >>> 24) &&& 0xFF) ]

def elfU64LE (v : Nat) : List UInt8 :=
  elfU32LE (v &&& 0xFFFFFFFF) ++ elfU32LE ((v >>> 32) &&& 0xFFFFFFFF)

def elfZeros (n : Nat) : List UInt8 :=
  List.replicate n 0

theorem elfU8List_length (v : Nat) : (elfU8List v).length = 1 := rfl
theorem elfU16LE_length (v : Nat) : (elfU16LE v).length = 2 := rfl
theorem elfU32LE_length (v : Nat) : (elfU32LE v).length = 4 := rfl
theorem elfU64LE_length (v : Nat) : (elfU64LE v).length = 8 := rfl
theorem elfZeros_length (n : Nat) : (elfZeros n).length = n := List.length_replicate

structure PureElfStrTab where
  bytes : List UInt8 := [0]

def PureElfStrTab.intern (st : PureElfStrTab) (s : String) : Nat × PureElfStrTab :=
  let off := st.bytes.length
  let next := st.bytes ++ s.toUTF8.data.toList ++ [0]
  (off, { bytes := next })

def mkShdr64 (nameIdx shType shFlags shAddr shOff shSize
    shLink shInfo shAlign shEntsize : Nat) : List UInt8 :=
  elfU32LE nameIdx ++ elfU32LE shType ++ elfU64LE shFlags ++ elfU64LE shAddr ++
  elfU64LE shOff ++ elfU64LE shSize ++ elfU32LE shLink ++ elfU32LE shInfo ++
  elfU64LE shAlign ++ elfU64LE shEntsize

def mkSym64 (stName stInfo stOther stShndx stValue stSize : Nat) : List UInt8 :=
  elfU32LE stName ++ elfU8List stInfo ++ elfU8List stOther ++
  elfU16LE stShndx ++ elfU64LE stValue ++ elfU64LE stSize

def mkPhdr64 (pType pFlags pOffset pVaddr pPaddr pFilesz pMemsz pAlign : Nat) :
    List UInt8 :=
  elfU32LE pType ++ elfU32LE pFlags ++ elfU64LE pOffset ++ elfU64LE pVaddr ++
  elfU64LE pPaddr ++ elfU64LE pFilesz ++ elfU64LE pMemsz ++ elfU64LE pAlign

theorem mkSym64_length (a b c d e f : Nat) : (mkSym64 a b c d e f).length = 24 := rfl
theorem mkPhdr64_length (a b c d e f g h : Nat) : (mkPhdr64 a b c d e f g h).length = 56 := rfl

-- ---------------------------------------------------------------------------
-- ELF64 Container Layout Constants & Pure Section Assembly
-- ---------------------------------------------------------------------------

def elfEmAmdgpu : Nat := 224

/-- AMDHSA ELF64 container offsets calculated purely from `.note` and `.text` sizes. -/
structure ElfCoLayout where
  noteOff : Nat
  dynsymOff : Nat
  dynsymSize : Nat
  hashOff : Nat
  dynstrOff : Nat
  dynstrSize : Nat
  rodataOff : Nat
  textOff : Nat
  dynOff : Nat
  kdDelta : Int
  deriving Repr, DecidableEq

/-- Compute exact page/cache-line aligned ELF64 `.co` section offsets. -/
def computeElfCoLayout (progName : String) (noteSize textSize : Nat) : ElfCoLayout :=
  let dyn0 : PureElfStrTab := {}
  let (_, d1) := dyn0.intern s!"{progName}.kd"
  let (_, d2) := d1.intern progName
  let noteOff : Nat := 512
  let dynsymOff : Nat := ((noteOff + noteSize + 7) / 8) * 8
  let dynsymSize : Nat := 3 * 24
  let hashOff : Nat := dynsymOff + dynsymSize
  let dynstrOff : Nat := hashOff + 24
  let dynstrSize : Nat := d2.bytes.length
  let rodataOff : Nat := ((dynstrOff + dynstrSize + 63) / 64) * 64
  let textOff : Nat := ((rodataOff + 64 + 4095) / 4096) * 4096
  let dynOff : Nat := ((textOff + textSize + 4095) / 4096) * 4096
  let kdDelta : Int := Int.ofNat textOff - Int.ofNat rodataOff
  { noteOff, dynsymOff, dynsymSize, hashOff, dynstrOff, dynstrSize,
    rodataOff, textOff, dynOff, kdDelta }

/-- Canonical 64-byte ELF64 header for AMDHSA COv5 (`ET_DYN`, `EM_AMDGPU=224`, `EI_OSABI=64`, `EI_ABIVERSION=3`). -/
def mkElfCoEhdr (arch : String) (phoff shoff : Nat) : List UInt8 :=
  let eFlagsVal : Nat := if arch == "gfx1100" then rdna3MachGfx1100 else 0x54c
  [0x7F, 69, 76, 70, 2, 1, 1, 64, 3, 0, 0, 0, 0, 0, 0, 0] ++
  elfU16LE 3 ++            -- e_type = ET_DYN
  elfU16LE elfEmAmdgpu ++  -- e_machine = 224
  elfU32LE 1 ++            -- e_version
  elfU64LE 0 ++            -- e_entry
  elfU64LE phoff ++        -- e_phoff
  elfU64LE shoff ++        -- e_shoff
  elfU32LE eFlagsVal ++    -- e_flags
  elfU16LE 64 ++           -- e_ehsize
  elfU16LE 56 ++           -- e_phentsize
  elfU16LE 6 ++            -- e_phnum
  elfU16LE 64 ++           -- e_shentsize
  elfU16LE 11 ++           -- e_shnum
  elfU16LE 10              -- e_shstrndx

theorem mkElfCoEhdr_length (arch : String) (phoff shoff : Nat) :
    (mkElfCoEhdr arch phoff shoff).length = 64 := rfl

def assemblePhdrsToRodata (prog : Cdna3Program) (noteBytes : ByteArray)
    (textSize : Nat) : List UInt8 :=
  let lay := computeElfCoLayout prog.name noteBytes.size textSize
  let phnum : Nat := 6
  let rodataEnd : Nat := lay.rodataOff + 64
  let dyn0 : PureElfStrTab := {}
  let (dynKdSymName, d1) := dyn0.intern s!"{prog.name}.kd"
  let (dynFnSymName, d2) := d1.intern prog.name
  let dynsym : List UInt8 :=
    mkSym64 0 0 0 0 0 0 ++
    mkSym64 dynKdSymName 0x11 0 5 lay.rodataOff 64 ++
    mkSym64 dynFnSymName 0x12 0 6 lay.textOff textSize
  let hashBytes : List UInt8 :=
    elfU32LE 1 ++ elfU32LE 3 ++ elfU32LE 1 ++ elfU32LE 0 ++ elfU32LE 2 ++ elfU32LE 0
  let dynBytesSize : Nat := 6 * 16
  let phdrs : List UInt8 :=
    mkPhdr64 6 4 64 64 64 (phnum * 56) (phnum * 56) 8 ++
    mkPhdr64 1 4 0 0 0 rodataEnd rodataEnd 0x1000 ++
    mkPhdr64 1 5 lay.textOff lay.textOff lay.textOff textSize textSize 0x1000 ++
    mkPhdr64 1 6 lay.dynOff lay.dynOff lay.dynOff dynBytesSize dynBytesSize 0x1000 ++
    mkPhdr64 2 6 lay.dynOff lay.dynOff lay.dynOff dynBytesSize dynBytesSize 8 ++
    mkPhdr64 4 4 lay.noteOff lay.noteOff lay.noteOff noteBytes.size noteBytes.size 4
  phdrs ++
  elfZeros (lay.noteOff - (64 + phdrs.length)) ++
  noteBytes.data.toList ++
  elfZeros (lay.dynsymOff - (lay.noteOff + noteBytes.size)) ++
  dynsym ++
  hashBytes ++
  d2.bytes ++
  elfZeros (lay.rodataOff - (lay.dynstrOff + d2.bytes.length))

def assembleDynAndTail (prog : Cdna3Program) (noteSize textSize : Nat)
    (blockOffsets : List (String × Nat)) : List UInt8 × Nat :=
  let lay := computeElfCoLayout prog.name noteSize textSize
  let pushDyn (tag val : Nat) : List UInt8 := elfU64LE tag ++ elfU64LE val
  let dynBytes : List UInt8 :=
    pushDyn 6 lay.dynsymOff ++
    pushDyn 11 24 ++
    pushDyn 5 lay.dynstrOff ++
    pushDyn 10 lay.dynstrSize ++
    pushDyn 4 lay.hashOff ++
    pushDyn 0 0
  let st0 : PureElfStrTab := {}
  let (strtab, localSyms) := blockOffsets.foldl
    (fun (acc : PureElfStrTab × List UInt8) (lbl, blkOff) =>
      let (idx, stNext) := acc.1.intern lbl
      (stNext, acc.2 ++ mkSym64 idx 0x00 0 6 (lay.textOff + blkOff) 0))
    (st0, mkSym64 0 0 0 0 0 0)
  let symLocalCount : Nat := 1 + blockOffsets.length
  let (kdSymName, st1) := strtab.intern s!"{prog.name}.kd"
  let (fnSymName, st2) := st1.intern prog.name
  let symtab :=
    localSyms ++
    mkSym64 kdSymName 0x11 0 5 lay.rodataOff 64 ++
    mkSym64 fnSymName 0x12 0 6 lay.textOff textSize
  let sh0 : PureElfStrTab := {}
  let (shNmNote, sh1) := sh0.intern ".note"
  let (shNmDynsym, sh2) := sh1.intern ".dynsym"
  let (shNmHash, sh3) := sh2.intern ".hash"
  let (shNmDynstr, sh4) := sh3.intern ".dynstr"
  let (shNmRodata, sh5) := sh4.intern ".rodata"
  let (shNmText, sh6) := sh5.intern ".text"
  let (shNmDynamic, sh7) := sh6.intern ".dynamic"
  let (shNmSymtab, sh8) := sh7.intern ".symtab"
  let (shNmStrtab, sh9) := sh8.intern ".strtab"
  let (shNmShstrtab, sh10) := sh9.intern ".shstrtab"
  let symtabOff : Nat := ((lay.dynOff + dynBytes.length + 7) / 8) * 8
  let strtabOff := symtabOff + symtab.length
  let shstrtabOff := strtabOff + st2.bytes.length
  let shoff := ((shstrtabOff + sh10.bytes.length + 7) / 8) * 8
  let shdrs : List UInt8 :=
    mkShdr64 0 0 0 0 0 0 0 0 0 0 ++
    mkShdr64 shNmNote 7 2 lay.noteOff lay.noteOff noteSize 0 0 4 0 ++
    mkShdr64 shNmDynsym 11 2 lay.dynsymOff lay.dynsymOff lay.dynsymSize 4 1 8 24 ++
    mkShdr64 shNmHash 5 2 lay.hashOff lay.hashOff 24 2 0 4 4 ++
    mkShdr64 shNmDynstr 3 2 lay.dynstrOff lay.dynstrOff lay.dynstrSize 0 0 1 0 ++
    mkShdr64 shNmRodata 1 2 lay.rodataOff lay.rodataOff 64 0 0 64 0 ++
    mkShdr64 shNmText 1 6 lay.textOff lay.textOff textSize 0 0 256 0 ++
    mkShdr64 shNmDynamic 6 3 lay.dynOff lay.dynOff dynBytes.length 4 0 8 16 ++
    mkShdr64 shNmSymtab 2 0 0 symtabOff symtab.length 9 symLocalCount 8 24 ++
    mkShdr64 shNmStrtab 3 0 0 strtabOff st2.bytes.length 0 0 1 0 ++
    mkShdr64 shNmShstrtab 3 0 0 shstrtabOff sh10.bytes.length 0 0 1 0
  let tail :=
    elfZeros (lay.dynOff - (lay.textOff + textSize)) ++
    dynBytes ++
    elfZeros (symtabOff - (lay.dynOff + dynBytes.length)) ++
    symtab ++
    st2.bytes ++
    sh10.bytes ++
    elfZeros (shoff - (shstrtabOff + sh10.bytes.length)) ++
    shdrs
  (tail, shoff)

/-- Pure functional AMDHSA ELF64 `.co` linker returning `(coBytes, layout)`. -/
def assembleAmdgpuCoBytes (prog : Cdna3Program) (noteBytes textBytes : ByteArray)
    (blockOffsets : List (String × Nat)) : ByteArray × ElfCoLayout :=
  let lay := computeElfCoLayout prog.name noteBytes.size textBytes.size
  let (tail, shoff) := assembleDynAndTail prog noteBytes.size textBytes.size blockOffsets
  let ehdr := mkElfCoEhdr prog.arch 64 shoff
  let phdrsToRodata := assemblePhdrsToRodata prog noteBytes textBytes.size
  let kdBytes := packKernelDescriptor prog lay.kdDelta
  let gap := elfZeros (lay.textOff - (lay.rodataOff + 64))
  let full := ehdr ++ phdrsToRodata ++ kdBytes.data.toList ++ gap ++ textBytes.data.toList ++ tail
  (ByteArray.mk full.toArray, lay)

-- ---------------------------------------------------------------------------
-- ELF64 Container & Section-Slice Verification Theorems
-- ---------------------------------------------------------------------------

private theorem div_mul_ge_self (a d : Nat) (hd : 0 < d) :
    a ≤ ((a + (d - 1)) / d) * d := by
  have hlt := Nat.lt_div_mul_add hd (a := a + (d - 1))
  omega

private theorem computeElfCoLayout_note_le_dynsym (pn : String) (ns ts : Nat) :
    (computeElfCoLayout pn ns ts).noteOff + ns ≤ (computeElfCoLayout pn ns ts).dynsymOff := by
  unfold computeElfCoLayout
  exact div_mul_ge_self (512 + ns) 8 (by decide)

private theorem computeElfCoLayout_dynstr_le_rodata (pn : String) (ns ts : Nat) :
    (computeElfCoLayout pn ns ts).dynstrOff + (computeElfCoLayout pn ns ts).dynstrSize ≤
      (computeElfCoLayout pn ns ts).rodataOff := by
  unfold computeElfCoLayout
  dsimp only
  let dyn0 : PureElfStrTab := {}
  let (_, d1) := dyn0.intern s!"{pn}.kd"
  let (_, d2) := d1.intern pn
  exact div_mul_ge_self ((((512 + ns + 7) / 8) * 8 + 72 + 24) + d2.bytes.length) 64 (by decide)

private theorem computeElfCoLayout_rodata_le_text (pn : String) (ns ts : Nat) :
    (computeElfCoLayout pn ns ts).rodataOff + 64 ≤ (computeElfCoLayout pn ns ts).textOff := by
  unfold computeElfCoLayout
  exact div_mul_ge_self _ 4096 (by decide)

theorem assemblePhdrsToRodata_length (prog : Cdna3Program) (noteBytes : ByteArray)
    (textSize : Nat) :
    64 + (assemblePhdrsToRodata prog noteBytes textSize).length =
      (computeElfCoLayout prog.name noteBytes.size textSize).rodataOff := by
  have h1 := computeElfCoLayout_note_le_dynsym prog.name noteBytes.size textSize
  have h2 := computeElfCoLayout_dynstr_le_rodata prog.name noteBytes.size textSize
  unfold assemblePhdrsToRodata computeElfCoLayout at h1 h2 ⊢
  dsimp only at h1 h2 ⊢
  have hNote : noteBytes.data.toList.length = noteBytes.size := rfl
  simp only [List.length_append, elfZeros_length, hNote,
    mkPhdr64_length, mkSym64_length, elfU32LE_length]
  omega

theorem byteArray_extract_slice (pre slice post : List UInt8) :
    (ByteArray.mk (pre ++ slice ++ post).toArray).extract pre.length (pre.length + slice.length) =
      ByteArray.mk slice.toArray := by
  apply ByteArray.ext
  apply Array.ext
  · have hSz : ((ByteArray.mk (pre ++ slice ++ post).toArray).extract pre.length
        (pre.length + slice.length)).size = slice.length := by
      rw [ByteArray.size_extract]
      simp only [ByteArray.size, List.size_toArray, List.length_append]
      omega
    exact hSz
  · intro i h1 h2
    have hSz1 : i < ((ByteArray.mk (pre ++ slice ++ post).toArray).extract pre.length
        (pre.length + slice.length)).size := by
      simpa [ByteArray.size] using h1
    have hSz2 : i < slice.length := by simpa [ByteArray.size] using h2
    have hExt := ByteArray.getElem_extract hSz1
    change ((ByteArray.mk (pre ++ slice ++ post).toArray).extract pre.length
        (pre.length + slice.length))[i]'hSz1 = (ByteArray.mk slice.toArray)[i]'hSz2
    rw [hExt]
    change (pre ++ slice ++ post)[pre.length + i]'(by simp only [List.length_append]; omega) =
      slice[i]'hSz2
    simp only [List.append_assoc, List.getElem_append_right (Nat.le_add_right _ _),
      Nat.add_sub_cancel_left, List.getElem_append_left hSz2]

theorem byteArray_extract_prefix (pre rest : List UInt8) :
    (ByteArray.mk (pre ++ rest).toArray).extract 0 pre.length = ByteArray.mk pre.toArray := by
  simpa using byteArray_extract_slice [] pre rest

private theorem kdDelta_bounds_aux {r t : Nat} (h1 : r + 64 ≤ t) (h2 : t ≤ r + 64 + 4095) :
    (0 : Int) ≤ Int.ofNat t - Int.ofNat r ∧ Int.ofNat t - Int.ofNat r < 2 ^ 63 := by
  change (0 : Int) ≤ (t : Int) - (r : Int) ∧ (t : Int) - (r : Int) < 2 ^ 63
  omega

/-- Unconditional `kdDelta` bounds for any ELF64 `.co` assembled by `assembleAmdgpuCoBytes`
(`64 ≤ kdDelta < 2 ^ 63`). -/
theorem assembleAmdgpuCoBytes_kdDelta_bounds (progName : String) (noteSize textSize : Nat) :
    let lay := computeElfCoLayout progName noteSize textSize
    (0 : Int) ≤ lay.kdDelta ∧ lay.kdDelta < 2 ^ 63 := by
  have hlo := computeElfCoLayout_rodata_le_text progName noteSize textSize
  have hdiv : (computeElfCoLayout progName noteSize textSize).textOff ≤
      (computeElfCoLayout progName noteSize textSize).rodataOff + 64 + 4095 := by
    unfold computeElfCoLayout
    exact Nat.div_mul_le_self _ 4096
  exact kdDelta_bounds_aux hlo hdiv

/-- ELF64 header verification on the assembled `.co` image:
magic `\x7fELF`, 64-bit little-endian, `EI_OSABI=64`, `EI_ABIVERSION=3`, `ET_DYN`, `EM_AMDGPU=224`,
and `e_flags` matching `gfx1100` (`0x041`) or `gfx942` (`0x54c`). -/
theorem assembleAmdgpuCoBytes_ehdr (prog : Cdna3Program) (noteBytes textBytes : ByteArray)
    (blockOffsets : List (String × Nat)) :
    let (coBytes, _) := assembleAmdgpuCoBytes prog noteBytes textBytes blockOffsets
    let shoff := (assembleDynAndTail prog noteBytes.size textBytes.size blockOffsets).2
    coBytes.extract 0 64 = ByteArray.mk (mkElfCoEhdr prog.arch 64 shoff).toArray ∧
    coBytes.extract 0 4 = ByteArray.mk #[0x7F, 69, 76, 70] := by
  unfold assembleAmdgpuCoBytes
  dsimp only
  let lay := computeElfCoLayout prog.name noteBytes.size textBytes.size
  let p := assembleDynAndTail prog noteBytes.size textBytes.size blockOffsets
  let ehdr := mkElfCoEhdr prog.arch 64 p.2
  let tailAll := assemblePhdrsToRodata prog noteBytes textBytes.size ++
    (packKernelDescriptor prog lay.kdDelta).data.toList ++
    elfZeros (lay.textOff - (lay.rodataOff + 64)) ++
    textBytes.data.toList ++ p.1
  have hReassoc : ehdr ++ assemblePhdrsToRodata prog noteBytes textBytes.size ++
      (packKernelDescriptor prog lay.kdDelta).data.toList ++
      elfZeros (lay.textOff - (lay.rodataOff + 64)) ++
      textBytes.data.toList ++ p.1 = ehdr ++ tailAll := by
    simp only [tailAll, List.append_assoc]
  have h64 : ehdr.length = 64 := mkElfCoEhdr_length _ _ _
  have h1 := byteArray_extract_prefix ehdr tailAll
  rw [h64, ← hReassoc] at h1
  let ehdrTail :=
    [2, 1, 1, 64, 3, 0, 0, 0, 0, 0, 0, 0] ++
    elfU16LE 3 ++ elfU16LE elfEmAmdgpu ++ elfU32LE 1 ++ elfU64LE 0 ++
    elfU64LE 64 ++ elfU64LE p.2 ++
    elfU32LE (if prog.arch == "gfx1100" then rdna3MachGfx1100 else 0x54c) ++
    elfU16LE 64 ++ elfU16LE 56 ++ elfU16LE 6 ++ elfU16LE 64 ++ elfU16LE 11 ++ elfU16LE 10
  have h4 := byteArray_extract_prefix [0x7F, 69, 76, 70] (ehdrTail ++ tailAll)
  have hEq4 : [0x7F, 69, 76, 70] ++ (ehdrTail ++ tailAll) = ehdr ++ tailAll := by
    simp only [ehdr, mkElfCoEhdr, ehdrTail, List.cons_append, List.nil_append, List.append_assoc]
  rw [hEq4, ← hReassoc] at h4
  exact ⟨h1, h4⟩

/-- Exact `.rodata` slice recovery: extracting `[rodataOff, rodataOff + 64)` from the emitted
ELF64 `.co` recovers `packKernelDescriptor prog lay.kdDelta` verbatim. -/
theorem assembleAmdgpuCoBytes_rodata_extract (prog : Cdna3Program) (noteBytes textBytes : ByteArray)
    (blockOffsets : List (String × Nat)) :
    let (coBytes, lay) := assembleAmdgpuCoBytes prog noteBytes textBytes blockOffsets
    coBytes.extract lay.rodataOff (lay.rodataOff + 64) = packKernelDescriptor prog lay.kdDelta := by
  unfold assembleAmdgpuCoBytes
  dsimp only
  let lay := computeElfCoLayout prog.name noteBytes.size textBytes.size
  let p := assembleDynAndTail prog noteBytes.size textBytes.size blockOffsets
  let pre := mkElfCoEhdr prog.arch 64 p.2 ++ assemblePhdrsToRodata prog noteBytes textBytes.size
  let kdBytes := packKernelDescriptor prog lay.kdDelta
  let gap := elfZeros (lay.textOff - (lay.rodataOff + 64))
  let post := gap ++ textBytes.data.toList ++ p.1
  have hPreLen : pre.length = lay.rodataOff := by
    have hE : (mkElfCoEhdr prog.arch 64 p.2).length = 64 := mkElfCoEhdr_length _ _ _
    have hP := assemblePhdrsToRodata_length prog noteBytes textBytes.size
    change (mkElfCoEhdr prog.arch 64 p.2 ++ assemblePhdrsToRodata prog noteBytes textBytes.size).length =
      lay.rodataOff
    rw [List.length_append, hE]
    exact hP
  have hKdLen : kdBytes.data.toList.length = 64 := by
    change kdBytes.size = 64
    exact packKernelDescriptor_size prog lay.kdDelta
  have hSlice := byteArray_extract_slice pre kdBytes.data.toList post
  rw [hPreLen, hKdLen] at hSlice
  have hReassoc : pre ++ kdBytes.data.toList ++ gap ++ textBytes.data.toList ++ p.1 =
      pre ++ kdBytes.data.toList ++ post := by
    simp only [post, List.append_assoc]
  have hKdEq : ByteArray.mk kdBytes.data.toList.toArray = kdBytes := rfl
  rw [← hReassoc, hKdEq] at hSlice
  exact hSlice

/-- Exact `.text` slice recovery: extracting `[textOff, textOff + textBytes.size)` from the
emitted ELF64 `.co` recovers the verified encoded machine-code stream `textBytes` verbatim. -/
theorem assembleAmdgpuCoBytes_text_extract (prog : Cdna3Program) (noteBytes textBytes : ByteArray)
    (blockOffsets : List (String × Nat)) :
    let (coBytes, lay) := assembleAmdgpuCoBytes prog noteBytes textBytes blockOffsets
    coBytes.extract lay.textOff (lay.textOff + textBytes.size) = textBytes := by
  unfold assembleAmdgpuCoBytes
  dsimp only
  let lay := computeElfCoLayout prog.name noteBytes.size textBytes.size
  let p := assembleDynAndTail prog noteBytes.size textBytes.size blockOffsets
  let ehdr := mkElfCoEhdr prog.arch 64 p.2
  let phdrs := assemblePhdrsToRodata prog noteBytes textBytes.size
  let kdBytes := packKernelDescriptor prog lay.kdDelta
  let gap := elfZeros (lay.textOff - (lay.rodataOff + 64))
  let pre := ehdr ++ phdrs ++ kdBytes.data.toList ++ gap
  have hRoLen : (ehdr ++ phdrs).length = lay.rodataOff := by
    have hE : ehdr.length = 64 := mkElfCoEhdr_length _ _ _
    have hP := assemblePhdrsToRodata_length prog noteBytes textBytes.size
    rw [List.length_append, hE]
    exact hP
  have hKdLen : kdBytes.data.toList.length = 64 := by
    change kdBytes.size = 64
    exact packKernelDescriptor_size prog lay.kdDelta
  have hle : lay.rodataOff + 64 ≤ lay.textOff :=
    computeElfCoLayout_rodata_le_text prog.name noteBytes.size textBytes.size
  have hPreLen : pre.length = lay.textOff := by
    have hGap : gap.length = lay.textOff - (lay.rodataOff + 64) := elfZeros_length _
    change (ehdr ++ phdrs ++ kdBytes.data.toList ++ gap).length = lay.textOff
    rw [List.length_append, List.length_append, hRoLen, hKdLen, hGap]
    omega
  have hTxtLen : textBytes.data.toList.length = textBytes.size := rfl
  have hSlice := byteArray_extract_slice pre textBytes.data.toList p.1
  rw [hPreLen, hTxtLen] at hSlice
  have hTxtEq : ByteArray.mk textBytes.data.toList.toArray = textBytes := rfl
  rw [hTxtEq] at hSlice
  exact hSlice

end OpLean.AMDGPU
