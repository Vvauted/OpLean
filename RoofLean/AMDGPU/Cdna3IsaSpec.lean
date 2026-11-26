/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.AMDGPU.ScoreboardCore

/-!
# Auto-Generated Official AMD CDNA3 (`gfx942`) Machine-Readable ISA Specification

Generated mechanically by `RoofLeanTool/GenCdna3Isa.lean` (`lake exe rooflean gen-cdna3-isa`) from AMD's official GPUOpen XML
(amdgpu_isa_cdna3.xml, release 2026-02-20, schema 1.1.1,
license MIT, SHA-256 `af24feb95c9230a87f694c814b0035e7448a57f8503b059f0282dba1e5f20d9c`).
-/

@[expose] public section

namespace RoofLean.AMDGPU

def cdna3SpecArch : String := "AMD CDNA 3"
def cdna3SpecReleaseDate : String := "2026-02-20"
def cdna3SpecSchemaVersion : String := "1.1.1"
def cdna3SpecXmlSha256 : String := "af24feb95c9230a87f694c814b0035e7448a57f8503b059f0282dba1e5f20d9c"
def cdna3OfficialInstrCount : Nat := 1150

/-- Scoreboard wait counter or synchronization kind derived from the official XML spec. -/
inductive WaitCounterKind where
  | none
  | vmcnt
  | lgkmcnt
  | waitcnt
  | barrier
  deriving Repr, DecidableEq

/-- Hardware functional group derived from official XML `<FunctionalGroup>` and `<Subgroup>`. -/
inductive Cdna3FuncGroup where
  | salu
  | smem
  | valu
  | mfma
  | vmem
  | lds
  | scratch
  | branch
  | other
  deriving Repr, DecidableEq

/-- Machine-readable per-instruction hazard and counter metadata for CDNA3 (`gfx942`). -/
structure Cdna3InstrMeta where
  mnemonic : String
  group : Cdna3FuncGroup
  counter : WaitCounterKind
  readsLds : Bool
  writesLds : Bool
  writesHbm : Bool
  isScratch : Bool
  isBranch : Bool
  isTerminator : Bool
  isMfma : Bool
  deriving Repr, DecidableEq

def mkCdna3Entry (m : String) (g : Cdna3FuncGroup) (c : WaitCounterKind)
    (rl wl wh sc br term mf : Bool) : Cdna3InstrMeta :=
  ⟨m, g, c, rl, wl, wh, sc, br, term, mf⟩

def scratchInv (info : Cdna3InstrMeta) : Bool :=
  !info.isScratch || (info.group == .scratch && info.counter == .vmcnt)

def findInChunk (m : String) : List Cdna3InstrMeta → Option Cdna3InstrMeta
  | [] => Option.none
  | e :: es => if e.mnemonic == m then some e else findInChunk m es

def findInChunks (m : String) : List (List Cdna3InstrMeta) → Option Cdna3InstrMeta
  | [] => Option.none
  | c :: cs =>
      match findInChunk m c with
      | some e => some e
      | Option.none => findInChunks m cs

theorem findInChunk_scratchInv (c : List Cdna3InstrMeta)
    (hall : c.all scratchInv = true) (m : String) (info : Cdna3InstrMeta)
    (h : findInChunk m c = some info) :
    info.isScratch = true → info.group = .scratch ∧ info.counter = .vmcnt := by
  induction c with
  | nil => simp [findInChunk] at h
  | cons e es ih =>
      simp only [List.all_cons, Bool.and_eq_true] at hall
      unfold findInChunk at h
      by_cases heq : (e.mnemonic == m) = true
      · simp [heq] at h
        cases h
        intro hsc
        have hok := hall.1
        unfold scratchInv at hok
        simp [hsc] at hok
        exact hok
      · simp [heq] at h
        exact ih hall.2 h

theorem findInChunks_scratchInv (cs : List (List Cdna3InstrMeta))
    (hall : cs.all (fun c => c.all scratchInv) = true) (m : String) (info : Cdna3InstrMeta)
    (h : findInChunks m cs = some info) :
    info.isScratch = true → info.group = .scratch ∧ info.counter = .vmcnt := by
  induction cs with
  | nil => simp [findInChunks] at h
  | cons c cs' ih =>
      simp only [List.all_cons, Bool.and_eq_true] at hall
      unfold findInChunks at h
      cases hfind : findInChunk m c with
      | some e =>
          rw [hfind] at h
          cases h
          exact findInChunk_scratchInv c hall.1 m info hfind
      | none =>
          rw [hfind] at h
          exact ih hall.2 h

def cdna3Chunk_0 : List Cdna3InstrMeta := [
  mkCdna3Entry "global_load_dwordx4" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_dwordx4" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "ds_read_b128" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_write_b128" .lds .lgkmcnt false true false false false false false,
  mkCdna3Entry "s_load_dwordx4" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "scratch_load_dword" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "v_mfma_f32_16x16x16_bf16" .mfma .none false false false false false false true,
  mkCdna3Entry "s_waitcnt" .salu .waitcnt false false false false false false false,
  mkCdna3Entry "s_barrier" .salu .barrier false false false false false false false,
  mkCdna3Entry "s_cbranch_scc1" .branch .none false false false false true false false,
  mkCdna3Entry "buffer_atomic_add" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_add_f32" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_add_f64" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_add_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_and" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_and_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_cmpswap" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_cmpswap_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_dec" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_dec_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_inc" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_inc_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_max_f64" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_min_f64" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_or" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_or_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_pk_add_f16" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_smax" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_smax_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_smin" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_smin_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_sub" .vmem .vmcnt false false true false false false false
]
theorem cdna3Chunk_0_scratchInv : cdna3Chunk_0.all scratchInv = true := by decide

def cdna3Chunk_1 : List Cdna3InstrMeta := [
  mkCdna3Entry "buffer_atomic_sub_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_swap" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_swap_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_umax" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_umax_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_umin" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_umin_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_xor" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_atomic_xor_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_inv" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_dword" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_dwordx2" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_dwordx3" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_format_d16_hi_x" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_format_d16_x" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_format_d16_xy" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_format_d16_xyz" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_format_d16_xyzw" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_format_x" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_format_xy" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_format_xyz" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_format_xyzw" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_sbyte" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_sbyte_d16" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_sbyte_d16_hi" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_short_d16" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_short_d16_hi" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_sshort" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_ubyte" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_ubyte_d16" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_ubyte_d16_hi" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "buffer_load_ushort" .vmem .vmcnt false false false false false false false
]
theorem cdna3Chunk_1_scratchInv : cdna3Chunk_1.all scratchInv = true := by decide

def cdna3Chunk_2 : List Cdna3InstrMeta := [
  mkCdna3Entry "buffer_store_byte" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_byte_d16_hi" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_dword" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_dwordx2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_dwordx3" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_dwordx4" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_format_d16_hi_x" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_format_d16_x" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_format_d16_xy" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_format_d16_xyz" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_format_d16_xyzw" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_format_x" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_format_xy" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_format_xyz" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_format_xyzw" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_short" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_store_short_d16_hi" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "buffer_wbl2" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "ds_add_f32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_add_f64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_add_rtn_f32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_add_rtn_f64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_add_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_add_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_add_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_add_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_and_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_and_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_and_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_and_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_append" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_bpermute_b32" .lds .lgkmcnt false false false false false false false
]
theorem cdna3Chunk_2_scratchInv : cdna3Chunk_2.all scratchInv = true := by decide

def cdna3Chunk_3 : List Cdna3InstrMeta := [
  mkCdna3Entry "ds_cmpst_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_cmpst_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_cmpst_f32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_cmpst_f64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_cmpst_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_cmpst_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_cmpst_rtn_f32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_cmpst_rtn_f64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_condxchg32_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_consume" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_dec_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_dec_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_dec_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_dec_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_gws_barrier" .lds .lgkmcnt false false false false false false false,
  mkCdna3Entry "ds_gws_init" .lds .lgkmcnt false false false false false false false,
  mkCdna3Entry "ds_gws_sema_br" .lds .lgkmcnt false false false false false false false,
  mkCdna3Entry "ds_gws_sema_p" .lds .lgkmcnt false false false false false false false,
  mkCdna3Entry "ds_gws_sema_release_all" .lds .lgkmcnt false false false false false false false,
  mkCdna3Entry "ds_gws_sema_v" .lds .lgkmcnt false false false false false false false,
  mkCdna3Entry "ds_inc_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_inc_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_inc_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_inc_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_max_f32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_max_f64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_max_i32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_max_i64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_max_rtn_f32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_max_rtn_f64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_max_rtn_i32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_max_rtn_i64" .lds .lgkmcnt true true false false false false false
]
theorem cdna3Chunk_3_scratchInv : cdna3Chunk_3.all scratchInv = true := by decide

def cdna3Chunk_4 : List Cdna3InstrMeta := [
  mkCdna3Entry "ds_max_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_max_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_max_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_max_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_min_f32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_min_f64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_min_i32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_min_i64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_min_rtn_f32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_min_rtn_f64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_min_rtn_i32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_min_rtn_i64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_min_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_min_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_min_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_min_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_mskor_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_mskor_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_mskor_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_mskor_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_nop" .lds .lgkmcnt false false false false false false false,
  mkCdna3Entry "ds_or_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_or_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_or_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_or_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_permute_b32" .lds .lgkmcnt false false false false false false false,
  mkCdna3Entry "ds_pk_add_bf16" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_pk_add_f16" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_pk_add_rtn_bf16" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_pk_add_rtn_f16" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_read2_b32" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read2_b64" .lds .lgkmcnt true false false false false false false
]
theorem cdna3Chunk_4_scratchInv : cdna3Chunk_4.all scratchInv = true := by decide

def cdna3Chunk_5 : List Cdna3InstrMeta := [
  mkCdna3Entry "ds_read2st64_b32" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read2st64_b64" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_addtid_b32" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_b32" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_b64" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_b96" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_i16" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_i8" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_i8_d16" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_i8_d16_hi" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_u16" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_u16_d16" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_u16_d16_hi" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_u8" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_u8_d16" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_read_u8_d16_hi" .lds .lgkmcnt true false false false false false false,
  mkCdna3Entry "ds_rsub_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_rsub_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_rsub_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_rsub_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_sub_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_sub_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_sub_u32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_sub_u64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_swizzle_b32" .lds .lgkmcnt false false false false false false false,
  mkCdna3Entry "ds_wrap_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_write2_b32" .lds .lgkmcnt false true false false false false false,
  mkCdna3Entry "ds_write2_b64" .lds .lgkmcnt false true false false false false false,
  mkCdna3Entry "ds_write2st64_b32" .lds .lgkmcnt false true false false false false false,
  mkCdna3Entry "ds_write2st64_b64" .lds .lgkmcnt false true false false false false false,
  mkCdna3Entry "ds_write_addtid_b32" .lds .lgkmcnt false true false false false false false,
  mkCdna3Entry "ds_write_b16" .lds .lgkmcnt false true false false false false false
]
theorem cdna3Chunk_5_scratchInv : cdna3Chunk_5.all scratchInv = true := by decide

def cdna3Chunk_6 : List Cdna3InstrMeta := [
  mkCdna3Entry "ds_write_b16_d16_hi" .lds .lgkmcnt false true false false false false false,
  mkCdna3Entry "ds_write_b32" .lds .lgkmcnt false true false false false false false,
  mkCdna3Entry "ds_write_b64" .lds .lgkmcnt false true false false false false false,
  mkCdna3Entry "ds_write_b8" .lds .lgkmcnt false true false false false false false,
  mkCdna3Entry "ds_write_b8_d16_hi" .lds .lgkmcnt false true false false false false false,
  mkCdna3Entry "ds_write_b96" .lds .lgkmcnt false true false false false false false,
  mkCdna3Entry "ds_wrxchg2_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_wrxchg2_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_wrxchg2st64_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_wrxchg2st64_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_wrxchg_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_wrxchg_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_xor_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_xor_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_xor_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "ds_xor_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkCdna3Entry "flat_atomic_add" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_add_f32" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_add_f64" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_add_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_and" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_and_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_cmpswap" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_cmpswap_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_dec" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_dec_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_inc" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_inc_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_max_f64" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_min_f64" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_or" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_or_x2" .vmem .vmcnt false false true false false false false
]
theorem cdna3Chunk_6_scratchInv : cdna3Chunk_6.all scratchInv = true := by decide

def cdna3Chunk_7 : List Cdna3InstrMeta := [
  mkCdna3Entry "flat_atomic_pk_add_bf16" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_pk_add_f16" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_smax" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_smax_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_smin" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_smin_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_sub" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_sub_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_swap" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_swap_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_umax" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_umax_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_umin" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_umin_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_xor" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_atomic_xor_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_load_dword" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_dwordx2" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_dwordx3" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_dwordx4" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_sbyte" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_sbyte_d16" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_sbyte_d16_hi" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_short_d16" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_short_d16_hi" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_sshort" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_ubyte" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_ubyte_d16" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_ubyte_d16_hi" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_load_ushort" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "flat_store_byte" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_store_byte_d16_hi" .vmem .vmcnt false false true false false false false
]
theorem cdna3Chunk_7_scratchInv : cdna3Chunk_7.all scratchInv = true := by decide

def cdna3Chunk_8 : List Cdna3InstrMeta := [
  mkCdna3Entry "flat_store_dword" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_store_dwordx2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_store_dwordx3" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_store_dwordx4" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_store_short" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "flat_store_short_d16_hi" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_add" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_add_f32" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_add_f64" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_add_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_and" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_and_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_cmpswap" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_cmpswap_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_dec" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_dec_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_inc" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_inc_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_max_f64" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_min_f64" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_or" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_or_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_pk_add_bf16" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_pk_add_f16" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_smax" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_smax_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_smin" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_smin_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_sub" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_sub_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_swap" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_swap_x2" .vmem .vmcnt false false true false false false false
]
theorem cdna3Chunk_8_scratchInv : cdna3Chunk_8.all scratchInv = true := by decide

def cdna3Chunk_9 : List Cdna3InstrMeta := [
  mkCdna3Entry "global_atomic_umax" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_umax_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_umin" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_umin_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_xor" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_atomic_xor_x2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_load_dword" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_dwordx2" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_dwordx3" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_lds_dword" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_lds_sbyte" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_lds_sshort" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_lds_ubyte" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_lds_ushort" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_sbyte" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_sbyte_d16" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_sbyte_d16_hi" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_short_d16" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_short_d16_hi" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_sshort" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_ubyte" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_ubyte_d16" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_ubyte_d16_hi" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_load_ushort" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "global_store_byte" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_store_byte_d16_hi" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_store_dword" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_store_dwordx2" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_store_dwordx3" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_store_dwordx4" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_store_short" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "global_store_short_d16_hi" .vmem .vmcnt false false true false false false false
]
theorem cdna3Chunk_9_scratchInv : cdna3Chunk_9.all scratchInv = true := by decide

def cdna3Chunk_10 : List Cdna3InstrMeta := [
  mkCdna3Entry "s_abs_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_absdiff_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_add_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_add_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_addc_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_addk_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_and_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_and_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_and_saveexec_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_andn1_saveexec_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_andn1_wrexec_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_andn2_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_andn2_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_andn2_saveexec_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_andn2_wrexec_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_ashr_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_ashr_i64" .salu .none false false false false false false false,
  mkCdna3Entry "s_atc_probe" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atc_probe_buffer" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_add" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_add_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_and" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_and_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_cmpswap" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_cmpswap_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_dec" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_dec_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_inc" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_inc_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_or" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_or_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_smax" .smem .lgkmcnt false false false false false false false
]
theorem cdna3Chunk_10_scratchInv : cdna3Chunk_10.all scratchInv = true := by decide

def cdna3Chunk_11 : List Cdna3InstrMeta := [
  mkCdna3Entry "s_atomic_smax_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_smin" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_smin_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_sub" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_sub_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_swap" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_swap_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_umax" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_umax_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_umin" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_umin_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_xor" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_atomic_xor_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_bcnt0_i32_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_bcnt0_i32_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_bcnt1_i32_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_bcnt1_i32_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_bfe_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_bfe_i64" .salu .none false false false false false false false,
  mkCdna3Entry "s_bfe_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_bfe_u64" .salu .none false false false false false false false,
  mkCdna3Entry "s_bfm_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_bfm_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_bitcmp0_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_bitcmp0_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_bitcmp1_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_bitcmp1_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_bitreplicate_b64_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_bitset0_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_bitset0_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_bitset1_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_bitset1_b64" .salu .none false false false false false false false
]
theorem cdna3Chunk_11_scratchInv : cdna3Chunk_11.all scratchInv = true := by decide

def cdna3Chunk_12 : List Cdna3InstrMeta := [
  mkCdna3Entry "s_branch" .branch .none false false false false true false false,
  mkCdna3Entry "s_brev_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_brev_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_add" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_add_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_and" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_and_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_cmpswap" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_cmpswap_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_dec" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_dec_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_inc" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_inc_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_or" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_or_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_smax" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_smax_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_smin" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_smin_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_sub" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_sub_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_swap" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_swap_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_umax" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_umax_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_umin" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_umin_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_xor" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_atomic_xor_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_load_dword" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_load_dwordx16" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_load_dwordx2" .smem .lgkmcnt false false false false false false false
]
theorem cdna3Chunk_12_scratchInv : cdna3Chunk_12.all scratchInv = true := by decide

def cdna3Chunk_13 : List Cdna3InstrMeta := [
  mkCdna3Entry "s_buffer_load_dwordx4" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_load_dwordx8" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_store_dword" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_store_dwordx2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_buffer_store_dwordx4" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_call_b64" .branch .none false false false false true false false,
  mkCdna3Entry "s_cbranch_cdbgsys" .branch .none false false false false true false false,
  mkCdna3Entry "s_cbranch_cdbgsys_and_user" .branch .none false false false false true false false,
  mkCdna3Entry "s_cbranch_cdbgsys_or_user" .branch .none false false false false true false false,
  mkCdna3Entry "s_cbranch_cdbguser" .branch .none false false false false true false false,
  mkCdna3Entry "s_cbranch_execnz" .branch .none false false false false true false false,
  mkCdna3Entry "s_cbranch_execz" .branch .none false false false false true false false,
  mkCdna3Entry "s_cbranch_g_fork" .branch .none false false false false true false false,
  mkCdna3Entry "s_cbranch_i_fork" .branch .none false false false false true false false,
  mkCdna3Entry "s_cbranch_join" .branch .none false false false false true false false,
  mkCdna3Entry "s_cbranch_scc0" .branch .none false false false false true false false,
  mkCdna3Entry "s_cbranch_vccnz" .branch .none false false false false true false false,
  mkCdna3Entry "s_cbranch_vccz" .branch .none false false false false true false false,
  mkCdna3Entry "s_cmov_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmov_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmovk_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_eq_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_eq_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_eq_u64" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_ge_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_ge_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_gt_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_gt_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_le_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_le_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_lg_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_lg_u32" .salu .none false false false false false false false
]
theorem cdna3Chunk_13_scratchInv : cdna3Chunk_13.all scratchInv = true := by decide

def cdna3Chunk_14 : List Cdna3InstrMeta := [
  mkCdna3Entry "s_cmp_lg_u64" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_lt_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmp_lt_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmpk_eq_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmpk_eq_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmpk_ge_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmpk_ge_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmpk_gt_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmpk_gt_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmpk_le_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmpk_le_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmpk_lg_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmpk_lg_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmpk_lt_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cmpk_lt_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cselect_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_cselect_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_dcache_discard" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_dcache_discard_x2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_dcache_inv" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_dcache_inv_vol" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_dcache_wb" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_dcache_wb_vol" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_decperflevel" .salu .none false false false false false false false,
  mkCdna3Entry "s_endpgm" .other .none false false false false false true false,
  mkCdna3Entry "s_endpgm_ordered_ps_done" .other .none false false false false false true false,
  mkCdna3Entry "s_endpgm_saved" .other .none false false false false false true false,
  mkCdna3Entry "s_ff0_i32_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_ff0_i32_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_ff1_i32_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_ff1_i32_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_flbit_i32" .salu .none false false false false false false false
]
theorem cdna3Chunk_14_scratchInv : cdna3Chunk_14.all scratchInv = true := by decide

def cdna3Chunk_15 : List Cdna3InstrMeta := [
  mkCdna3Entry "s_flbit_i32_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_flbit_i32_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_flbit_i32_i64" .salu .none false false false false false false false,
  mkCdna3Entry "s_getpc_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_getreg_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_icache_inv" .salu .none false false false false false false false,
  mkCdna3Entry "s_incperflevel" .salu .none false false false false false false false,
  mkCdna3Entry "s_load_dword" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_load_dwordx16" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_load_dwordx2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_load_dwordx8" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_lshl1_add_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_lshl2_add_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_lshl3_add_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_lshl4_add_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_lshl_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_lshl_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_lshr_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_lshr_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_max_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_max_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_memrealtime" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_memtime" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_min_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_min_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_mov_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_mov_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_movk_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_movreld_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_movreld_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_movrels_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_movrels_b64" .salu .none false false false false false false false
]
theorem cdna3Chunk_15_scratchInv : cdna3Chunk_15.all scratchInv = true := by decide

def cdna3Chunk_16 : List Cdna3InstrMeta := [
  mkCdna3Entry "s_mul_hi_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_mul_hi_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_mul_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_mulk_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_nand_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_nand_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_nand_saveexec_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_nop" .other .none false false false false false false false,
  mkCdna3Entry "s_nor_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_nor_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_nor_saveexec_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_not_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_not_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_or_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_or_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_or_saveexec_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_orn1_saveexec_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_orn2_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_orn2_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_orn2_saveexec_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_pack_hh_b32_b16" .salu .none false false false false false false false,
  mkCdna3Entry "s_pack_lh_b32_b16" .salu .none false false false false false false false,
  mkCdna3Entry "s_pack_ll_b32_b16" .salu .none false false false false false false false,
  mkCdna3Entry "s_quadmask_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_quadmask_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_rfe_b64" .branch .none false false false false true false false,
  mkCdna3Entry "s_rfe_restore_b64" .branch .none false false false false true false false,
  mkCdna3Entry "s_scratch_load_dword" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_scratch_load_dwordx2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_scratch_load_dwordx4" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_scratch_store_dword" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_scratch_store_dwordx2" .smem .lgkmcnt false false false false false false false
]
theorem cdna3Chunk_16_scratchInv : cdna3Chunk_16.all scratchInv = true := by decide

def cdna3Chunk_17 : List Cdna3InstrMeta := [
  mkCdna3Entry "s_scratch_store_dwordx4" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_sendmsg" .salu .none false false false false false false false,
  mkCdna3Entry "s_sendmsghalt" .salu .none false false false false false false false,
  mkCdna3Entry "s_set_gpr_idx_idx" .salu .none false false false false false false false,
  mkCdna3Entry "s_set_gpr_idx_mode" .salu .none false false false false false false false,
  mkCdna3Entry "s_set_gpr_idx_off" .salu .none false false false false false false false,
  mkCdna3Entry "s_set_gpr_idx_on" .salu .none false false false false false false false,
  mkCdna3Entry "s_set_valu_coexec_mode" .salu .none false false false false false false false,
  mkCdna3Entry "s_sethalt" .other .none false false false false false false false,
  mkCdna3Entry "s_setkill" .other .none false false false false false false false,
  mkCdna3Entry "s_setpc_b64" .branch .none false false false false true false false,
  mkCdna3Entry "s_setprio" .other .none false false false false false false false,
  mkCdna3Entry "s_setreg_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_setreg_imm32_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_setvskip" .other .none false false false false false false false,
  mkCdna3Entry "s_sext_i32_i16" .salu .none false false false false false false false,
  mkCdna3Entry "s_sext_i32_i8" .salu .none false false false false false false false,
  mkCdna3Entry "s_sleep" .other .none false false false false false false false,
  mkCdna3Entry "s_store_dword" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_store_dwordx2" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_store_dwordx4" .smem .lgkmcnt false false false false false false false,
  mkCdna3Entry "s_sub_i32" .salu .none false false false false false false false,
  mkCdna3Entry "s_sub_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_subb_u32" .salu .none false false false false false false false,
  mkCdna3Entry "s_swappc_b64" .branch .none false false false false true false false,
  mkCdna3Entry "s_trap" .branch .none false false false false true false false,
  mkCdna3Entry "s_ttracedata" .salu .none false false false false false false false,
  mkCdna3Entry "s_wakeup" .salu .none false false false false false false false,
  mkCdna3Entry "s_wqm_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_wqm_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_xnor_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_xnor_b64" .salu .none false false false false false false false
]
theorem cdna3Chunk_17_scratchInv : cdna3Chunk_17.all scratchInv = true := by decide

def cdna3Chunk_18 : List Cdna3InstrMeta := [
  mkCdna3Entry "s_xnor_saveexec_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_xor_b32" .salu .none false false false false false false false,
  mkCdna3Entry "s_xor_b64" .salu .none false false false false false false false,
  mkCdna3Entry "s_xor_saveexec_b64" .salu .none false false false false false false false,
  mkCdna3Entry "scratch_load_dwordx2" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_dwordx3" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_dwordx4" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_lds_dword" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_lds_sbyte" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_lds_sshort" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_lds_ubyte" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_lds_ushort" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_sbyte" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_sbyte_d16" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_sbyte_d16_hi" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_short_d16" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_short_d16_hi" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_sshort" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_ubyte" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_ubyte_d16" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_ubyte_d16_hi" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_load_ushort" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_store_byte" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_store_byte_d16_hi" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_store_dword" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_store_dwordx2" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_store_dwordx3" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_store_dwordx4" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_store_short" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "scratch_store_short_d16_hi" .scratch .vmcnt false false false true false false false,
  mkCdna3Entry "tbuffer_load_format_d16_x" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "tbuffer_load_format_d16_xy" .vmem .vmcnt false false false false false false false
]
theorem cdna3Chunk_18_scratchInv : cdna3Chunk_18.all scratchInv = true := by decide

def cdna3Chunk_19 : List Cdna3InstrMeta := [
  mkCdna3Entry "tbuffer_load_format_d16_xyz" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "tbuffer_load_format_d16_xyzw" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "tbuffer_load_format_x" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "tbuffer_load_format_xy" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "tbuffer_load_format_xyz" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "tbuffer_load_format_xyzw" .vmem .vmcnt false false false false false false false,
  mkCdna3Entry "tbuffer_store_format_d16_x" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "tbuffer_store_format_d16_xy" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "tbuffer_store_format_d16_xyz" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "tbuffer_store_format_d16_xyzw" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "tbuffer_store_format_x" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "tbuffer_store_format_xy" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "tbuffer_store_format_xyz" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "tbuffer_store_format_xyzw" .vmem .vmcnt false false true false false false false,
  mkCdna3Entry "v_accvgpr_mov_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_accvgpr_read" .valu .none false false false false false false false,
  mkCdna3Entry "v_accvgpr_write" .valu .none false false false false false false false,
  mkCdna3Entry "v_add3_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_add_co_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_add_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_add_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_add_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_add_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_add_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_add_lshl_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_add_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_add_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_addc_co_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_alignbit_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_alignbyte_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_and_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_and_or_b32" .valu .none false false false false false false false
]
theorem cdna3Chunk_19_scratchInv : cdna3Chunk_19.all scratchInv = true := by decide

def cdna3Chunk_20 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_ashrrev_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_ashrrev_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_ashrrev_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_bcnt_u32_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_bfe_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_bfe_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_bfi_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_bfm_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_bfrev_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_ceil_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_ceil_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_ceil_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_clrexcp" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_class_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_class_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_class_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_eq_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_eq_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_eq_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_eq_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_eq_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_eq_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_eq_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_eq_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_eq_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_f_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_f_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_f_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_f_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_f_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_f_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_f_u16" .valu .none false false false false false false false
]
theorem cdna3Chunk_20_scratchInv : cdna3Chunk_20.all scratchInv = true := by decide

def cdna3Chunk_21 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_cmp_f_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_f_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ge_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ge_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ge_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ge_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ge_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ge_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ge_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ge_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ge_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_gt_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_gt_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_gt_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_gt_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_gt_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_gt_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_gt_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_gt_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_gt_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_le_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_le_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_le_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_le_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_le_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_le_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_le_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_le_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_le_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_lg_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_lg_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_lg_f64" .valu .none false false false false false false false
]
theorem cdna3Chunk_21_scratchInv : cdna3Chunk_21.all scratchInv = true := by decide

def cdna3Chunk_22 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_cmp_lt_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_lt_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_lt_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_lt_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_lt_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_lt_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_lt_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_lt_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_lt_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ne_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ne_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ne_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ne_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ne_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ne_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_neq_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_neq_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_neq_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_nge_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_nge_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_nge_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ngt_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ngt_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_ngt_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_nle_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_nle_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_nle_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_nlg_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_nlg_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_nlg_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_nlt_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_nlt_f32" .valu .none false false false false false false false
]
theorem cdna3Chunk_22_scratchInv : cdna3Chunk_22.all scratchInv = true := by decide

def cdna3Chunk_23 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_cmp_nlt_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_o_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_o_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_o_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_t_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_t_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_t_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_t_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_t_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_t_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_tru_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_tru_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_tru_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_u_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_u_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmp_u_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_class_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_class_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_class_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_eq_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_eq_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_eq_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_eq_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_eq_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_eq_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_eq_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_eq_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_eq_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_f_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_f_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_f_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_f_i16" .valu .none false false false false false false false
]
theorem cdna3Chunk_23_scratchInv : cdna3Chunk_23.all scratchInv = true := by decide

def cdna3Chunk_24 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_cmpx_f_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_f_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_f_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_f_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_f_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ge_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ge_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ge_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ge_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ge_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ge_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ge_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ge_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ge_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_gt_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_gt_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_gt_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_gt_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_gt_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_gt_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_gt_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_gt_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_gt_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_le_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_le_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_le_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_le_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_le_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_le_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_le_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_le_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_le_u64" .valu .none false false false false false false false
]
theorem cdna3Chunk_24_scratchInv : cdna3Chunk_24.all scratchInv = true := by decide

def cdna3Chunk_25 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_cmpx_lg_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_lg_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_lg_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_lt_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_lt_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_lt_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_lt_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_lt_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_lt_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_lt_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_lt_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_lt_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ne_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ne_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ne_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ne_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ne_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ne_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_neq_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_neq_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_neq_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_nge_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_nge_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_nge_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ngt_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ngt_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_ngt_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_nle_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_nle_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_nle_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_nlg_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_nlg_f32" .valu .none false false false false false false false
]
theorem cdna3Chunk_25_scratchInv : cdna3Chunk_25.all scratchInv = true := by decide

def cdna3Chunk_26 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_cmpx_nlg_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_nlt_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_nlt_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_nlt_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_o_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_o_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_o_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_t_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_t_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_t_i64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_t_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_t_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_t_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_tru_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_tru_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_tru_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_u_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_u_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cmpx_u_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cndmask_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cos_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cos_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cubeid_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cubema_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cubesc_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cubetc_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f16_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f16_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f16_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f32_bf8" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f32_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f32_f64" .valu .none false false false false false false false
]
theorem cdna3Chunk_26_scratchInv : cdna3Chunk_26.all scratchInv = true := by decide

def cdna3Chunk_27 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_cvt_f32_fp8" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f32_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f32_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f32_ubyte0" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f32_ubyte1" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f32_ubyte2" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f32_ubyte3" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f64_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f64_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_f64_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_flr_i32_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_i16_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_i32_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_i32_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_norm_i16_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_norm_u16_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_off_f32_i4" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pk_bf8_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pk_f32_bf8" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pk_f32_fp8" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pk_fp8_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pk_i16_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pk_u16_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pk_u8_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pkaccum_u8_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pknorm_i16_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pknorm_i16_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pknorm_u16_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pknorm_u16_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_pkrtz_f16_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_rpi_i32_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_sr_bf8_f32" .valu .none false false false false false false false
]
theorem cdna3Chunk_27_scratchInv : cdna3Chunk_27.all scratchInv = true := by decide

def cdna3Chunk_28 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_cvt_sr_fp8_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_u16_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_u32_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_cvt_u32_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_div_fixup_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_div_fixup_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_div_fixup_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_div_fixup_legacy_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_div_fmas_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_div_fmas_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_div_scale_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_div_scale_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_dot2_f32_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_dot2_i32_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_dot2_u32_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_dot2c_f32_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_dot2c_i32_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_dot4_i32_i8" .valu .none false false false false false false false,
  mkCdna3Entry "v_dot4_u32_u8" .valu .none false false false false false false false,
  mkCdna3Entry "v_dot4c_i32_i8" .valu .none false false false false false false false,
  mkCdna3Entry "v_dot8_i32_i4" .valu .none false false false false false false false,
  mkCdna3Entry "v_dot8_u32_u4" .valu .none false false false false false false false,
  mkCdna3Entry "v_dot8c_i32_i4" .valu .none false false false false false false false,
  mkCdna3Entry "v_exp_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_exp_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_ffbh_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_ffbh_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_ffbl_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_floor_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_floor_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_floor_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_fma_f16" .valu .none false false false false false false false
]
theorem cdna3Chunk_28_scratchInv : cdna3Chunk_28.all scratchInv = true := by decide

def cdna3Chunk_29 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_fma_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_fma_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_fma_legacy_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_fmaak_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_fmac_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_fmac_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_fmamk_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_fract_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_fract_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_fract_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_frexp_exp_i16_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_frexp_exp_i32_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_frexp_exp_i32_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_frexp_mant_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_frexp_mant_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_frexp_mant_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_ldexp_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_ldexp_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_ldexp_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_lerp_u8" .valu .none false false false false false false false,
  mkCdna3Entry "v_log_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_log_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_lshl_add_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_lshl_add_u64" .valu .none false false false false false false false,
  mkCdna3Entry "v_lshl_or_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_lshlrev_b16" .valu .none false false false false false false false,
  mkCdna3Entry "v_lshlrev_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_lshlrev_b64" .valu .none false false false false false false false,
  mkCdna3Entry "v_lshrrev_b16" .valu .none false false false false false false false,
  mkCdna3Entry "v_lshrrev_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_lshrrev_b64" .valu .none false false false false false false false,
  mkCdna3Entry "v_mac_f16" .valu .none false false false false false false false
]
theorem cdna3Chunk_29_scratchInv : cdna3Chunk_29.all scratchInv = true := by decide

def cdna3Chunk_30 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_mad_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_i32_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_i32_i24" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_i64_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_legacy_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_legacy_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_legacy_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_mix_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_mixhi_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_mixlo_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_u32_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_u32_u24" .valu .none false false false false false false false,
  mkCdna3Entry "v_mad_u64_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_madak_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_madmk_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_max3_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_max3_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_max3_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_max3_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_max3_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_max3_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_max_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_max_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_max_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_max_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_max_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_max_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_max_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_mbcnt_hi_u32_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_mbcnt_lo_u32_b32" .valu .none false false false false false false false
]
theorem cdna3Chunk_30_scratchInv : cdna3Chunk_30.all scratchInv = true := by decide

def cdna3Chunk_31 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_med3_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_med3_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_med3_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_med3_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_med3_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_med3_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_mfma_f32_16x16x16_f16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_16x16x1_4b_f32" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_16x16x32_bf8_bf8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_16x16x32_bf8_fp8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_16x16x32_fp8_bf8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_16x16x32_fp8_fp8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_16x16x4_4b_bf16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_16x16x4_4b_f16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_16x16x4_f32" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_16x16x8_xf32" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_32x32x16_bf8_bf8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_32x32x16_bf8_fp8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_32x32x16_fp8_bf8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_32x32x16_fp8_fp8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_32x32x1_2b_f32" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_32x32x2_f32" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_32x32x4_2b_bf16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_32x32x4_2b_f16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_32x32x4_xf32" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_32x32x8_bf16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_32x32x8_f16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_4x4x1_16b_f32" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_4x4x4_16b_bf16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f32_4x4x4_16b_f16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f64_16x16x4_f64" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_f64_4x4x4_4b_f64" .mfma .none false false false false false false true
]
theorem cdna3Chunk_31_scratchInv : cdna3Chunk_31.all scratchInv = true := by decide

def cdna3Chunk_32 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_mfma_i32_16x16x32_i8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_i32_16x16x4_4b_i8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_i32_32x32x16_i8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_i32_32x32x4_2b_i8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_mfma_i32_4x4x4_16b_i8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_min3_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_min3_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_min3_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_min3_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_min3_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_min3_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_min_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_min_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_min_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_min_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_min_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_min_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_min_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_mov_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_mov_b64" .valu .none false false false false false false false,
  mkCdna3Entry "v_mqsad_pk_u16_u8" .valu .none false false false false false false false,
  mkCdna3Entry "v_mqsad_u32_u8" .valu .none false false false false false false false,
  mkCdna3Entry "v_msad_u8" .valu .none false false false false false false false,
  mkCdna3Entry "v_mul_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_mul_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_mul_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_mul_hi_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_mul_hi_i32_i24" .valu .none false false false false false false false,
  mkCdna3Entry "v_mul_hi_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_mul_hi_u32_u24" .valu .none false false false false false false false,
  mkCdna3Entry "v_mul_i32_i24" .valu .none false false false false false false false,
  mkCdna3Entry "v_mul_legacy_f32" .valu .none false false false false false false false
]
theorem cdna3Chunk_32_scratchInv : cdna3Chunk_32.all scratchInv = true := by decide

def cdna3Chunk_33 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_mul_lo_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_mul_lo_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_mul_u32_u24" .valu .none false false false false false false false,
  mkCdna3Entry "v_nop" .valu .none false false false false false false false,
  mkCdna3Entry "v_not_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_or3_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_or_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_pack_b32_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_perm_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_add_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_add_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_add_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_add_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_ashrrev_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_fma_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_fma_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_fmac_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_lshlrev_b16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_lshrrev_b16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_mad_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_mad_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_max_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_max_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_max_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_min_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_min_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_min_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_mov_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_mul_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_mul_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_mul_lo_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_pk_sub_i16" .valu .none false false false false false false false
]
theorem cdna3Chunk_33_scratchInv : cdna3Chunk_33.all scratchInv = true := by decide

def cdna3Chunk_34 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_pk_sub_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_qsad_pk_u16_u8" .valu .none false false false false false false false,
  mkCdna3Entry "v_rcp_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_rcp_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_rcp_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_rcp_iflag_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_readfirstlane_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_readlane_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_rndne_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_rndne_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_rndne_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_rsq_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_rsq_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_rsq_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_sad_hi_u8" .valu .none false false false false false false false,
  mkCdna3Entry "v_sad_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_sad_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_sad_u8" .valu .none false false false false false false false,
  mkCdna3Entry "v_sat_pk_u8_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_screen_partition_4se_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_sin_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_sin_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_smfmac_f32_16x16x32_bf16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_smfmac_f32_16x16x32_f16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_smfmac_f32_16x16x64_bf8_bf8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_smfmac_f32_16x16x64_bf8_fp8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_smfmac_f32_16x16x64_fp8_bf8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_smfmac_f32_16x16x64_fp8_fp8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_smfmac_f32_32x32x16_bf16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_smfmac_f32_32x32x16_f16" .mfma .none false false false false false false true,
  mkCdna3Entry "v_smfmac_f32_32x32x32_bf8_bf8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_smfmac_f32_32x32x32_bf8_fp8" .mfma .none false false false false false false true
]
theorem cdna3Chunk_34_scratchInv : cdna3Chunk_34.all scratchInv = true := by decide

def cdna3Chunk_35 : List Cdna3InstrMeta := [
  mkCdna3Entry "v_smfmac_f32_32x32x32_fp8_bf8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_smfmac_f32_32x32x32_fp8_fp8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_smfmac_i32_16x16x64_i8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_smfmac_i32_32x32x32_i8" .mfma .none false false false false false false true,
  mkCdna3Entry "v_sqrt_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_sqrt_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_sqrt_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_sub_co_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_sub_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_sub_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_sub_i16" .valu .none false false false false false false false,
  mkCdna3Entry "v_sub_i32" .valu .none false false false false false false false,
  mkCdna3Entry "v_sub_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_sub_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_subb_co_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_subbrev_co_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_subrev_co_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_subrev_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_subrev_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_subrev_u16" .valu .none false false false false false false false,
  mkCdna3Entry "v_subrev_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_swap_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_trig_preop_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_trunc_f16" .valu .none false false false false false false false,
  mkCdna3Entry "v_trunc_f32" .valu .none false false false false false false false,
  mkCdna3Entry "v_trunc_f64" .valu .none false false false false false false false,
  mkCdna3Entry "v_writelane_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_xad_u32" .valu .none false false false false false false false,
  mkCdna3Entry "v_xnor_b32" .valu .none false false false false false false false,
  mkCdna3Entry "v_xor_b32" .valu .none false false false false false false false
]
theorem cdna3Chunk_35_scratchInv : cdna3Chunk_35.all scratchInv = true := by decide

def cdna3AllChunks : List (List Cdna3InstrMeta) := [
  cdna3Chunk_0,
  cdna3Chunk_1,
  cdna3Chunk_2,
  cdna3Chunk_3,
  cdna3Chunk_4,
  cdna3Chunk_5,
  cdna3Chunk_6,
  cdna3Chunk_7,
  cdna3Chunk_8,
  cdna3Chunk_9,
  cdna3Chunk_10,
  cdna3Chunk_11,
  cdna3Chunk_12,
  cdna3Chunk_13,
  cdna3Chunk_14,
  cdna3Chunk_15,
  cdna3Chunk_16,
  cdna3Chunk_17,
  cdna3Chunk_18,
  cdna3Chunk_19,
  cdna3Chunk_20,
  cdna3Chunk_21,
  cdna3Chunk_22,
  cdna3Chunk_23,
  cdna3Chunk_24,
  cdna3Chunk_25,
  cdna3Chunk_26,
  cdna3Chunk_27,
  cdna3Chunk_28,
  cdna3Chunk_29,
  cdna3Chunk_30,
  cdna3Chunk_31,
  cdna3Chunk_32,
  cdna3Chunk_33,
  cdna3Chunk_34,
  cdna3Chunk_35
]

theorem cdna3AllChunks_scratchInv : cdna3AllChunks.all (fun c => c.all scratchInv) = true := by
  simp only [cdna3AllChunks, List.all_cons, List.all_nil, Bool.and_true]
  simp only [cdna3Chunk_0_scratchInv, cdna3Chunk_1_scratchInv, cdna3Chunk_2_scratchInv, cdna3Chunk_3_scratchInv, cdna3Chunk_4_scratchInv, cdna3Chunk_5_scratchInv, cdna3Chunk_6_scratchInv, cdna3Chunk_7_scratchInv, cdna3Chunk_8_scratchInv, cdna3Chunk_9_scratchInv, cdna3Chunk_10_scratchInv, cdna3Chunk_11_scratchInv, cdna3Chunk_12_scratchInv, cdna3Chunk_13_scratchInv, cdna3Chunk_14_scratchInv, cdna3Chunk_15_scratchInv, cdna3Chunk_16_scratchInv, cdna3Chunk_17_scratchInv, cdna3Chunk_18_scratchInv, cdna3Chunk_19_scratchInv, cdna3Chunk_20_scratchInv, cdna3Chunk_21_scratchInv, cdna3Chunk_22_scratchInv, cdna3Chunk_23_scratchInv, cdna3Chunk_24_scratchInv, cdna3Chunk_25_scratchInv, cdna3Chunk_26_scratchInv, cdna3Chunk_27_scratchInv, cdna3Chunk_28_scratchInv, cdna3Chunk_29_scratchInv, cdna3Chunk_30_scratchInv, cdna3Chunk_31_scratchInv, cdna3Chunk_32_scratchInv, cdna3Chunk_33_scratchInv, cdna3Chunk_34_scratchInv, cdna3Chunk_35_scratchInv, Bool.true_and]

def cdna3AliasChunk_0 : List (String × String) := [
  ("buffer_invl2", "buffer_inv"),
  ("v_accvgpr_read_b32", "v_accvgpr_read"),
  ("v_accvgpr_write_b32", "v_accvgpr_write"),
  ("v_mfma_f32_16x16x16bf16", "v_mfma_f32_16x16x16_bf16"),
  ("v_mfma_f32_16x16x16bf16_1k", "v_mfma_f32_16x16x16_bf16"),
  ("v_mfma_f32_16x16x16f16", "v_mfma_f32_16x16x16_f16"),
  ("v_mfma_f32_16x16x1f32", "v_mfma_f32_16x16x1_4b_f32"),
  ("v_mfma_f32_16x16x32bf8bf8", "v_mfma_f32_16x16x32_bf8_bf8"),
  ("v_mfma_f32_16x16x32bf8fp8", "v_mfma_f32_16x16x32_bf8_fp8"),
  ("v_mfma_f32_16x16x32fp8bf8", "v_mfma_f32_16x16x32_fp8_bf8"),
  ("v_mfma_f32_16x16x32fp8fp8", "v_mfma_f32_16x16x32_fp8_fp8"),
  ("v_mfma_f32_16x16x4bf16", "v_mfma_f32_16x16x4_4b_bf16"),
  ("v_mfma_f32_16x16x4bf16_1k", "v_mfma_f32_16x16x4_4b_bf16"),
  ("v_mfma_f32_16x16x4f16", "v_mfma_f32_16x16x4_4b_f16"),
  ("v_mfma_f32_16x16x4f32", "v_mfma_f32_16x16x4_f32"),
  ("v_mfma_f32_16x16x8xf32", "v_mfma_f32_16x16x8_xf32"),
  ("v_mfma_f32_32x32x16bf8bf8", "v_mfma_f32_32x32x16_bf8_bf8"),
  ("v_mfma_f32_32x32x16bf8fp8", "v_mfma_f32_32x32x16_bf8_fp8"),
  ("v_mfma_f32_32x32x16fp8bf8", "v_mfma_f32_32x32x16_fp8_bf8"),
  ("v_mfma_f32_32x32x16fp8fp8", "v_mfma_f32_32x32x16_fp8_fp8"),
  ("v_mfma_f32_32x32x1f32", "v_mfma_f32_32x32x1_2b_f32"),
  ("v_mfma_f32_32x32x2f32", "v_mfma_f32_32x32x2_f32"),
  ("v_mfma_f32_32x32x4bf16_1k", "v_mfma_f32_32x32x4_2b_bf16"),
  ("v_mfma_f32_32x32x4f16", "v_mfma_f32_32x32x4_2b_f16"),
  ("v_mfma_f32_32x32x4xf32", "v_mfma_f32_32x32x4_xf32"),
  ("v_mfma_f32_32x32x8bf16", "v_mfma_f32_32x32x8_bf16"),
  ("v_mfma_f32_32x32x8bf16_1k", "v_mfma_f32_32x32x8_bf16"),
  ("v_mfma_f32_32x32x8f16", "v_mfma_f32_32x32x8_f16"),
  ("v_mfma_f32_4x4x1f32", "v_mfma_f32_4x4x1_16b_f32"),
  ("v_mfma_f32_4x4x4bf16", "v_mfma_f32_4x4x4_16b_bf16"),
  ("v_mfma_f32_4x4x4bf16_1k", "v_mfma_f32_4x4x4_16b_bf16"),
  ("v_mfma_f32_4x4x4f16", "v_mfma_f32_4x4x4_16b_f16")
]
def cdna3AliasChunk_1 : List (String × String) := [
  ("v_mfma_f64_16x16x4f64", "v_mfma_f64_16x16x4_f64"),
  ("v_mfma_f64_4x4x4f64", "v_mfma_f64_4x4x4_4b_f64"),
  ("v_mfma_i32_16x16x32i8", "v_mfma_i32_16x16x32_i8"),
  ("v_mfma_i32_16x16x4i8", "v_mfma_i32_16x16x4_4b_i8"),
  ("v_mfma_i32_32x32x16i8", "v_mfma_i32_32x32x16_i8"),
  ("v_mfma_i32_32x32x4i8", "v_mfma_i32_32x32x4_2b_i8"),
  ("v_mfma_i32_4x4x4i8", "v_mfma_i32_4x4x4_16b_i8"),
  ("v_smfmac_f32_16x16x32bf16", "v_smfmac_f32_16x16x32_bf16"),
  ("v_smfmac_f32_16x16x32f16", "v_smfmac_f32_16x16x32_f16"),
  ("v_smfmac_f32_16x16x64bf8bf8", "v_smfmac_f32_16x16x64_bf8_bf8"),
  ("v_smfmac_f32_16x16x64bf8fp8", "v_smfmac_f32_16x16x64_bf8_fp8"),
  ("v_smfmac_f32_16x16x64fp8bf8", "v_smfmac_f32_16x16x64_fp8_bf8"),
  ("v_smfmac_f32_16x16x64fp8fp8", "v_smfmac_f32_16x16x64_fp8_fp8"),
  ("v_smfmac_f32_32x32x16bf16", "v_smfmac_f32_32x32x16_bf16"),
  ("v_smfmac_f32_32x32x16f16", "v_smfmac_f32_32x32x16_f16"),
  ("v_smfmac_f32_32x32x32bf8bf8", "v_smfmac_f32_32x32x32_bf8_bf8"),
  ("v_smfmac_f32_32x32x32bf8fp8", "v_smfmac_f32_32x32x32_bf8_fp8"),
  ("v_smfmac_f32_32x32x32fp8bf8", "v_smfmac_f32_32x32x32_fp8_bf8"),
  ("v_smfmac_f32_32x32x32fp8fp8", "v_smfmac_f32_32x32x32_fp8_fp8"),
  ("v_smfmac_i32_16x16x64i8", "v_smfmac_i32_16x16x64_i8"),
  ("v_smfmac_i32_32x32x32i8", "v_smfmac_i32_32x32x32_i8")
]
def cdna3AliasChunks : List (List (String × String)) := [
  cdna3AliasChunk_0,
  cdna3AliasChunk_1
]

def findAliasInChunk (m : String) : List (String × String) → Option String
  | [] => Option.none
  | (al, ca) :: rest => if al == m then some ca else findAliasInChunk m rest

def findAliasInChunks (m : String) : List (List (String × String)) → Option String
  | [] => Option.none
  | c :: cs =>
      match findAliasInChunk m c with
      | some ca => some ca
      | Option.none => findAliasInChunks m cs

def canonicalMnemonic (m : String) : String :=
  match findAliasInChunks m cdna3AliasChunks with
  | some ca => ca
  | Option.none => m

/-- Look up official AMD CDNA3 (`gfx942`) instruction metadata by assembly mnemonic. -/
def lookupCdna3Spec (mnemonic : String) : Option Cdna3InstrMeta :=
  findInChunks (canonicalMnemonic mnemonic) cdna3AllChunks

/-- Universal consistency across ALL 1,150 official CDNA3 XML instructions: any scratch
memory instruction belongs to group `.scratch` and retires on hardware `vmcnt`. -/
theorem cdna3_meta_to_sb_preserves_scratch (mnemonic : String) (info : Cdna3InstrMeta)
    (h : lookupCdna3Spec mnemonic = some info) (hsc : info.isScratch = true) :
    info.group = .scratch ∧ info.counter = .vmcnt := by
  unfold lookupCdna3Spec at h
  exact findInChunks_scratchInv cdna3AllChunks cdna3AllChunks_scratchInv
    (canonicalMnemonic mnemonic) info h hsc

/-- Official-spec counter classification theorems verified against GPUOpen CDNA3 XML. -/
theorem lookup_global_load_dwordx4_vmcnt :
    (lookupCdna3Spec "global_load_dwordx4").map (·.counter) = some .vmcnt := by decide

theorem lookup_buffer_load_dwordx4_vmcnt :
    (lookupCdna3Spec "buffer_load_dwordx4").map (·.counter) = some .vmcnt := by decide

theorem lookup_ds_read_b128_lgkmcnt :
    (lookupCdna3Spec "ds_read_b128").map (fun x => (x.counter, x.readsLds, x.writesLds)) =
      some (.lgkmcnt, true, false) := by decide

theorem lookup_ds_write_b128_lgkmcnt :
    (lookupCdna3Spec "ds_write_b128").map (fun x => (x.counter, x.readsLds, x.writesLds)) =
      some (.lgkmcnt, false, true) := by decide

theorem lookup_s_load_dwordx4_lgkmcnt :
    (lookupCdna3Spec "s_load_dwordx4").map (·.counter) = some .lgkmcnt := by decide

theorem lookup_scratch_load_dword_scratch :
    (lookupCdna3Spec "scratch_load_dword").map (fun x => (x.group, x.counter, x.isScratch)) =
      some (.scratch, .vmcnt, true) := by decide

theorem lookup_v_mfma_bf16_mfma :
    (lookupCdna3Spec "v_mfma_f32_16x16x16_bf16").map (fun x => (x.group, x.isMfma, x.counter)) =
      some (.mfma, true, .none) := by decide

theorem lookup_s_waitcnt_wait :
    (lookupCdna3Spec "s_waitcnt").map (·.counter) = some .waitcnt := by decide

theorem lookup_s_barrier_barrier :
    (lookupCdna3Spec "s_barrier").map (·.counter) = some .barrier := by decide

theorem lookup_s_cbranch_scc1_branch :
    (lookupCdna3Spec "s_cbranch_scc1").map (fun x => (x.group, x.isBranch)) =
      some (.branch, true) := by decide

end RoofLean.AMDGPU
