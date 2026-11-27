/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public import RoofLean.AMDGPU.ScoreboardCore
public import RoofLean.AMDGPU.Cdna3IsaSpec

/-!
# Auto-Generated Official AMD RDNA3 (`gfx1100`) Machine-Readable ISA Specification

Generated mechanically by `RoofLeanTool/GenCdna3Isa.lean` (`lake exe rooflean gen-rdna3-isa`) from AMD's official GPUOpen XML
(amdgpu_isa_rdna3.xml, release 2026-02-20, schema 1.1.1,
license MIT, SHA-256 `6eee5f8737172adf08c0e7d5994ea916e9555b9c23ccb9ec80d9ee38678733b4`).
-/

@[expose] public section

namespace RoofLean.AMDGPU

def rdna3SpecArch : String := "AMD RDNA 3"
def rdna3SpecReleaseDate : String := "2026-02-20"
def rdna3SpecSchemaVersion : String := "1.1.1"
def rdna3SpecXmlSha256 : String := "6eee5f8737172adf08c0e7d5994ea916e9555b9c23ccb9ec80d9ee38678733b4"
def rdna3OfficialInstrCount : Nat := 1148

/-- Hardware functional group derived from official RDNA3 XML `<FunctionalGroup>` and `<Subgroup>`. -/
inductive Rdna3FuncGroup where
  | salu
  | smem
  | valu
  | wmma
  | vmem
  | lds
  | scratch
  | branch
  | other
  deriving Repr, DecidableEq

/-- Machine-readable per-instruction hazard and counter metadata for RDNA3 (`gfx1100`). -/
structure Rdna3InstrMeta where
  mnemonic : String
  group : Rdna3FuncGroup
  counter : WaitCounterKind
  readsLds : Bool
  writesLds : Bool
  writesHbm : Bool
  isScratch : Bool
  isBranch : Bool
  isTerminator : Bool
  isWmma : Bool
  deriving Repr, DecidableEq

def mkRdna3Entry (m : String) (g : Rdna3FuncGroup) (c : WaitCounterKind)
    (rl wl wh sc br term wm : Bool) : Rdna3InstrMeta :=
  ⟨m, g, c, rl, wl, wh, sc, br, term, wm⟩

def rdna3ScratchInv (info : Rdna3InstrMeta) : Bool :=
  !info.isScratch || (info.group == .scratch && info.counter == .vmcnt)

def rdna3FindInChunk (m : String) : List Rdna3InstrMeta → Option Rdna3InstrMeta
  | [] => Option.none
  | e :: es => if e.mnemonic == m then some e else rdna3FindInChunk m es

def rdna3FindInChunks (m : String) : List (List Rdna3InstrMeta) → Option Rdna3InstrMeta
  | [] => Option.none
  | c :: cs =>
      match rdna3FindInChunk m c with
      | some e => some e
      | Option.none => rdna3FindInChunks m cs

theorem rdna3FindInChunk_scratchInv (c : List Rdna3InstrMeta)
    (hall : c.all rdna3ScratchInv = true) (m : String) (info : Rdna3InstrMeta)
    (h : rdna3FindInChunk m c = some info) :
    info.isScratch = true → info.group = .scratch ∧ info.counter = .vmcnt := by
  induction c with
  | nil => simp [rdna3FindInChunk] at h
  | cons e es ih =>
      simp only [List.all_cons, Bool.and_eq_true] at hall
      unfold rdna3FindInChunk at h
      by_cases heq : (e.mnemonic == m) = true
      · simp [heq] at h
        cases h
        intro hsc
        have hok := hall.1
        unfold rdna3ScratchInv at hok
        simp [hsc] at hok
        exact hok
      · simp [heq] at h
        exact ih hall.2 h

theorem rdna3FindInChunks_scratchInv (cs : List (List Rdna3InstrMeta))
    (hall : cs.all (fun c => c.all rdna3ScratchInv) = true) (m : String) (info : Rdna3InstrMeta)
    (h : rdna3FindInChunks m cs = some info) :
    info.isScratch = true → info.group = .scratch ∧ info.counter = .vmcnt := by
  induction cs with
  | nil => simp [rdna3FindInChunks] at h
  | cons c cs' ih =>
      simp only [List.all_cons, Bool.and_eq_true] at hall
      unfold rdna3FindInChunks at h
      cases hfind : rdna3FindInChunk m c with
      | some e =>
          rw [hfind] at h
          cases h
          exact rdna3FindInChunk_scratchInv c hall.1 m info hfind
      | none =>
          rw [hfind] at h
          exact ih hall.2 h

def rdna3Chunk_0 : List Rdna3InstrMeta := [
  mkRdna3Entry "global_load_b128" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_b32" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_store_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "ds_load_b128" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_store_b128" .lds .lgkmcnt false true false false false false false,
  mkRdna3Entry "s_load_b128" .smem .lgkmcnt false false false false false false false,
  mkRdna3Entry "scratch_load_b32" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "v_wmma_f32_16x16x16_bf16" .wmma .none false false false false false false true,
  mkRdna3Entry "s_waitcnt" .salu .waitcnt false false false false false false false,
  mkRdna3Entry "s_waitcnt_vscnt" .salu .none false false false false false false false,
  mkRdna3Entry "s_barrier" .salu .barrier false false false false false false false,
  mkRdna3Entry "s_cbranch_scc1" .branch .none false false false false true false false,
  mkRdna3Entry "buffer_atomic_add_f32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_add_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_add_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_and_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_and_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_cmpswap_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_cmpswap_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_cmpswap_f32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_csub_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_dec_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_dec_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_inc_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_inc_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_max_f32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_max_i32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_max_i64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_max_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_max_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_min_f32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_min_i32" .vmem .vmcnt false false true false false false false
]
theorem rdna3Chunk_0_scratchInv : rdna3Chunk_0.all rdna3ScratchInv = true := by decide

def rdna3Chunk_1 : List Rdna3InstrMeta := [
  mkRdna3Entry "buffer_atomic_min_i64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_min_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_min_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_or_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_or_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_sub_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_sub_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_swap_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_swap_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_xor_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_atomic_xor_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_gl0_inv" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_gl1_inv" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_b128" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_b32" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_b64" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_b96" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_d16_b16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_d16_format_x" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_d16_format_xy" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_d16_format_xyz" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_d16_format_xyzw" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_d16_hi_b16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_d16_hi_format_x" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_d16_hi_i8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_d16_hi_u8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_d16_i8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_d16_u8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_format_x" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_format_xy" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_format_xyz" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_format_xyzw" .vmem .vmcnt false false false false false false false
]
theorem rdna3Chunk_1_scratchInv : rdna3Chunk_1.all rdna3ScratchInv = true := by decide

def rdna3Chunk_2 : List Rdna3InstrMeta := [
  mkRdna3Entry "buffer_load_i16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_i8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_u16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_load_u8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "buffer_store_b128" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_b16" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_b8" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_b96" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_d16_format_x" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_d16_format_xy" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_d16_format_xyz" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_d16_format_xyzw" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_d16_hi_b16" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_d16_hi_b8" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_d16_hi_format_x" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_format_x" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_format_xy" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_format_xyz" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "buffer_store_format_xyzw" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "ds_add_f32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_add_gs_reg_rtn" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_add_rtn_f32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_add_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_add_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_add_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_add_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_and_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_and_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_and_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_and_rtn_b64" .lds .lgkmcnt true true false false false false false
]
theorem rdna3Chunk_2_scratchInv : rdna3Chunk_2.all rdna3ScratchInv = true := by decide

def rdna3Chunk_3 : List Rdna3InstrMeta := [
  mkRdna3Entry "ds_append" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_bpermute_b32" .lds .lgkmcnt false false false false false false false,
  mkRdna3Entry "ds_bvh_stack_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_cmpstore_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_cmpstore_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_cmpstore_f32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_cmpstore_f64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_cmpstore_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_cmpstore_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_cmpstore_rtn_f32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_cmpstore_rtn_f64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_condxchg32_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_consume" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_dec_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_dec_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_dec_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_dec_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_gws_barrier" .lds .lgkmcnt false false false false false false false,
  mkRdna3Entry "ds_gws_init" .lds .lgkmcnt false false false false false false false,
  mkRdna3Entry "ds_gws_sema_br" .lds .lgkmcnt false false false false false false false,
  mkRdna3Entry "ds_gws_sema_p" .lds .lgkmcnt false false false false false false false,
  mkRdna3Entry "ds_gws_sema_release_all" .lds .lgkmcnt false false false false false false false,
  mkRdna3Entry "ds_gws_sema_v" .lds .lgkmcnt false false false false false false false,
  mkRdna3Entry "ds_inc_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_inc_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_inc_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_inc_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_load_2addr_b32" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_2addr_b64" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_2addr_stride64_b32" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_2addr_stride64_b64" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_addtid_b32" .lds .lgkmcnt true false false false false false false
]
theorem rdna3Chunk_3_scratchInv : rdna3Chunk_3.all rdna3ScratchInv = true := by decide

def rdna3Chunk_4 : List Rdna3InstrMeta := [
  mkRdna3Entry "ds_load_b32" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_b64" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_b96" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_i16" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_i8" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_i8_d16" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_i8_d16_hi" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_u16" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_u16_d16" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_u16_d16_hi" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_u8" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_u8_d16" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_load_u8_d16_hi" .lds .lgkmcnt true false false false false false false,
  mkRdna3Entry "ds_max_f32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_max_f64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_max_i32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_max_i64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_max_rtn_f32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_max_rtn_f64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_max_rtn_i32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_max_rtn_i64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_max_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_max_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_max_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_max_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_min_f32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_min_f64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_min_i32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_min_i64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_min_rtn_f32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_min_rtn_f64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_min_rtn_i32" .lds .lgkmcnt true true false false false false false
]
theorem rdna3Chunk_4_scratchInv : rdna3Chunk_4.all rdna3ScratchInv = true := by decide

def rdna3Chunk_5 : List Rdna3InstrMeta := [
  mkRdna3Entry "ds_min_rtn_i64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_min_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_min_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_min_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_min_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_mskor_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_mskor_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_mskor_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_mskor_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_nop" .lds .lgkmcnt false false false false false false false,
  mkRdna3Entry "ds_or_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_or_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_or_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_or_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_ordered_count" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_permute_b32" .lds .lgkmcnt false false false false false false false,
  mkRdna3Entry "ds_rsub_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_rsub_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_rsub_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_rsub_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_store_2addr_b32" .lds .lgkmcnt false true false false false false false,
  mkRdna3Entry "ds_store_2addr_b64" .lds .lgkmcnt false true false false false false false,
  mkRdna3Entry "ds_store_2addr_stride64_b32" .lds .lgkmcnt false true false false false false false,
  mkRdna3Entry "ds_store_2addr_stride64_b64" .lds .lgkmcnt false true false false false false false,
  mkRdna3Entry "ds_store_addtid_b32" .lds .lgkmcnt false true false false false false false,
  mkRdna3Entry "ds_store_b16" .lds .lgkmcnt false true false false false false false,
  mkRdna3Entry "ds_store_b16_d16_hi" .lds .lgkmcnt false true false false false false false,
  mkRdna3Entry "ds_store_b32" .lds .lgkmcnt false true false false false false false,
  mkRdna3Entry "ds_store_b64" .lds .lgkmcnt false true false false false false false,
  mkRdna3Entry "ds_store_b8" .lds .lgkmcnt false true false false false false false,
  mkRdna3Entry "ds_store_b8_d16_hi" .lds .lgkmcnt false true false false false false false,
  mkRdna3Entry "ds_store_b96" .lds .lgkmcnt false true false false false false false
]
theorem rdna3Chunk_5_scratchInv : rdna3Chunk_5.all rdna3ScratchInv = true := by decide

def rdna3Chunk_6 : List Rdna3InstrMeta := [
  mkRdna3Entry "ds_storexchg_2addr_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_storexchg_2addr_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_storexchg_2addr_stride64_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_storexchg_2addr_stride64_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_storexchg_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_storexchg_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_sub_gs_reg_rtn" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_sub_rtn_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_sub_rtn_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_sub_u32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_sub_u64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_swizzle_b32" .lds .lgkmcnt false false false false false false false,
  mkRdna3Entry "ds_wrap_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_xor_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_xor_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_xor_rtn_b32" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "ds_xor_rtn_b64" .lds .lgkmcnt true true false false false false false,
  mkRdna3Entry "exp" .other .none false false false false false false false,
  mkRdna3Entry "flat_atomic_add_f32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_add_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_add_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_and_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_and_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_cmpswap_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_cmpswap_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_cmpswap_f32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_dec_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_dec_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_inc_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_inc_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_max_f32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_max_i32" .vmem .vmcnt false false true false false false false
]
theorem rdna3Chunk_6_scratchInv : rdna3Chunk_6.all rdna3ScratchInv = true := by decide

def rdna3Chunk_7 : List Rdna3InstrMeta := [
  mkRdna3Entry "flat_atomic_max_i64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_max_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_max_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_min_f32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_min_i32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_min_i64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_min_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_min_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_or_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_or_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_sub_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_sub_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_swap_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_swap_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_xor_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_atomic_xor_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_load_b128" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_b32" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_b64" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_b96" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_d16_b16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_d16_hi_b16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_d16_hi_i8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_d16_hi_u8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_d16_i8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_d16_u8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_i16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_i8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_u16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_load_u8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "flat_store_b128" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_store_b16" .vmem .vmcnt false false true false false false false
]
theorem rdna3Chunk_7_scratchInv : rdna3Chunk_7.all rdna3ScratchInv = true := by decide

def rdna3Chunk_8 : List Rdna3InstrMeta := [
  mkRdna3Entry "flat_store_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_store_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_store_b8" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_store_b96" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_store_d16_hi_b16" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "flat_store_d16_hi_b8" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_add_f32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_add_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_add_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_and_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_and_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_cmpswap_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_cmpswap_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_cmpswap_f32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_csub_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_dec_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_dec_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_inc_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_inc_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_max_f32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_max_i32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_max_i64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_max_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_max_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_min_f32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_min_i32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_min_i64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_min_u32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_min_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_or_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_or_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_sub_u32" .vmem .vmcnt false false true false false false false
]
theorem rdna3Chunk_8_scratchInv : rdna3Chunk_8.all rdna3ScratchInv = true := by decide

def rdna3Chunk_9 : List Rdna3InstrMeta := [
  mkRdna3Entry "global_atomic_sub_u64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_swap_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_swap_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_xor_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_atomic_xor_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_load_addtid_b32" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_b64" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_b96" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_d16_b16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_d16_hi_b16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_d16_hi_i8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_d16_hi_u8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_d16_i8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_d16_u8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_i16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_i8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_u16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_load_u8" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "global_store_addtid_b32" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_store_b128" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_store_b16" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_store_b64" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_store_b8" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_store_b96" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_store_d16_hi_b16" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "global_store_d16_hi_b8" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_atomic_add" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_atomic_and" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_atomic_cmpswap" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_atomic_dec" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_atomic_inc" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_atomic_or" .vmem .vmcnt false false true false false false false
]
theorem rdna3Chunk_9_scratchInv : rdna3Chunk_9.all rdna3ScratchInv = true := by decide

def rdna3Chunk_10 : List Rdna3InstrMeta := [
  mkRdna3Entry "image_atomic_smax" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_atomic_smin" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_atomic_sub" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_atomic_swap" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_atomic_umax" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_atomic_umin" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_atomic_xor" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_bvh64_intersect_ray" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_bvh_intersect_ray" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_b" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_b_cl" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_c" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_c_b" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_c_b_cl" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_c_cl" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_c_l" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_c_lz" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_c_lz_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_cl" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_l" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_lz" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_lz_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_gather4h" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_get_lod" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_get_resinfo" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_load" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_load_mip" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_load_mip_pck" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_load_mip_pck_sgn" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_load_pck" .vmem .vmcnt false false false false false false false
]
theorem rdna3Chunk_10_scratchInv : rdna3Chunk_10.all rdna3ScratchInv = true := by decide

def rdna3Chunk_11 : List Rdna3InstrMeta := [
  mkRdna3Entry "image_load_pck_sgn" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_msaa_load" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_b" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_b_cl" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_b_cl_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_b_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_b" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_b_cl" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_b_cl_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_b_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_cl" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_cl_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_d" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_d_cl" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_d_cl_g16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_d_cl_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_d_cl_o_g16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_d_g16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_d_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_d_o_g16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_l" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_l_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_lz" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_lz_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_c_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_cl" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_cl_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_d" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_d_cl" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_d_cl_g16" .vmem .vmcnt false false false false false false false
]
theorem rdna3Chunk_11_scratchInv : rdna3Chunk_11.all rdna3ScratchInv = true := by decide

def rdna3Chunk_12 : List Rdna3InstrMeta := [
  mkRdna3Entry "image_sample_d_cl_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_d_cl_o_g16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_d_g16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_d_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_d_o_g16" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_l" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_l_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_lz" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_lz_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_sample_o" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_store" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "image_store_mip" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_store_mip_pck" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "image_store_pck" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "lds_direct_load" .valu .none false false false false false false false,
  mkRdna3Entry "lds_param_load" .valu .none false false false false false false false,
  mkRdna3Entry "s_abs_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_absdiff_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_add_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_add_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_addc_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_addk_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_not0_saveexec_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_not0_saveexec_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_not0_wrexec_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_not0_wrexec_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_not1_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_not1_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_not1_saveexec_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_not1_saveexec_b64" .salu .none false false false false false false false
]
theorem rdna3Chunk_12_scratchInv : rdna3Chunk_12.all rdna3ScratchInv = true := by decide

def rdna3Chunk_13 : List Rdna3InstrMeta := [
  mkRdna3Entry "s_and_not1_wrexec_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_not1_wrexec_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_saveexec_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_and_saveexec_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_ashr_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_ashr_i64" .salu .none false false false false false false false,
  mkRdna3Entry "s_bcnt0_i32_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_bcnt0_i32_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_bcnt1_i32_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_bcnt1_i32_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_bfe_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_bfe_i64" .salu .none false false false false false false false,
  mkRdna3Entry "s_bfe_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_bfe_u64" .salu .none false false false false false false false,
  mkRdna3Entry "s_bfm_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_bfm_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_bitcmp0_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_bitcmp0_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_bitcmp1_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_bitcmp1_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_bitreplicate_b64_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_bitset0_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_bitset0_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_bitset1_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_bitset1_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_branch" .branch .none false false false false true false false,
  mkRdna3Entry "s_brev_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_brev_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_buffer_load_b128" .smem .lgkmcnt false false false false false false false,
  mkRdna3Entry "s_buffer_load_b256" .smem .lgkmcnt false false false false false false false,
  mkRdna3Entry "s_buffer_load_b32" .smem .lgkmcnt false false false false false false false,
  mkRdna3Entry "s_buffer_load_b512" .smem .lgkmcnt false false false false false false false
]
theorem rdna3Chunk_13_scratchInv : rdna3Chunk_13.all rdna3ScratchInv = true := by decide

def rdna3Chunk_14 : List Rdna3InstrMeta := [
  mkRdna3Entry "s_buffer_load_b64" .smem .lgkmcnt false false false false false false false,
  mkRdna3Entry "s_call_b64" .branch .none false false false false true false false,
  mkRdna3Entry "s_cbranch_cdbgsys" .branch .none false false false false true false false,
  mkRdna3Entry "s_cbranch_cdbgsys_and_user" .branch .none false false false false true false false,
  mkRdna3Entry "s_cbranch_cdbgsys_or_user" .branch .none false false false false true false false,
  mkRdna3Entry "s_cbranch_cdbguser" .branch .none false false false false true false false,
  mkRdna3Entry "s_cbranch_execnz" .branch .none false false false false true false false,
  mkRdna3Entry "s_cbranch_execz" .branch .none false false false false true false false,
  mkRdna3Entry "s_cbranch_scc0" .branch .none false false false false true false false,
  mkRdna3Entry "s_cbranch_vccnz" .branch .none false false false false true false false,
  mkRdna3Entry "s_cbranch_vccz" .branch .none false false false false true false false,
  mkRdna3Entry "s_clause" .other .none false false false false false false false,
  mkRdna3Entry "s_cls_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cls_i32_i64" .salu .none false false false false false false false,
  mkRdna3Entry "s_clz_i32_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_clz_i32_u64" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmov_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmov_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmovk_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_eq_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_eq_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_eq_u64" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_ge_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_ge_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_gt_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_gt_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_le_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_le_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_lg_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_lg_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_lg_u64" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmp_lt_i32" .salu .none false false false false false false false
]
theorem rdna3Chunk_14_scratchInv : rdna3Chunk_14.all rdna3ScratchInv = true := by decide

def rdna3Chunk_15 : List Rdna3InstrMeta := [
  mkRdna3Entry "s_cmp_lt_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmpk_eq_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmpk_eq_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmpk_ge_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmpk_ge_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmpk_gt_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmpk_gt_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmpk_le_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmpk_le_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmpk_lg_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmpk_lg_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmpk_lt_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cmpk_lt_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_code_end" .branch .none false false false false true false false,
  mkRdna3Entry "s_cselect_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_cselect_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_ctz_i32_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_ctz_i32_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_dcache_inv" .smem .lgkmcnt false false false false false false false,
  mkRdna3Entry "s_decperflevel" .branch .none false false false false true false false,
  mkRdna3Entry "s_delay_alu" .other .none false false false false false false false,
  mkRdna3Entry "s_denorm_mode" .salu .none false false false false false false false,
  mkRdna3Entry "s_endpgm" .other .none false false false false false true false,
  mkRdna3Entry "s_endpgm_ordered_ps_done" .other .none false false false false false true false,
  mkRdna3Entry "s_endpgm_saved" .other .none false false false false false true false,
  mkRdna3Entry "s_getpc_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_getreg_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_gl1_inv" .smem .lgkmcnt false false false false false false false,
  mkRdna3Entry "s_icache_inv" .branch .none false false false false true false false,
  mkRdna3Entry "s_incperflevel" .branch .none false false false false true false false,
  mkRdna3Entry "s_load_b256" .smem .lgkmcnt false false false false false false false,
  mkRdna3Entry "s_load_b32" .smem .lgkmcnt false false false false false false false
]
theorem rdna3Chunk_15_scratchInv : rdna3Chunk_15.all rdna3ScratchInv = true := by decide

def rdna3Chunk_16 : List Rdna3InstrMeta := [
  mkRdna3Entry "s_load_b512" .smem .lgkmcnt false false false false false false false,
  mkRdna3Entry "s_load_b64" .smem .lgkmcnt false false false false false false false,
  mkRdna3Entry "s_lshl1_add_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_lshl2_add_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_lshl3_add_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_lshl4_add_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_lshl_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_lshl_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_lshr_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_lshr_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_max_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_max_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_min_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_min_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_mov_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_mov_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_movk_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_movreld_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_movreld_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_movrels_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_movrels_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_movrelsd_2_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_mul_hi_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_mul_hi_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_mul_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_mulk_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_nand_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_nand_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_nand_saveexec_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_nand_saveexec_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_nop" .other .none false false false false false false false,
  mkRdna3Entry "s_nor_b32" .salu .none false false false false false false false
]
theorem rdna3Chunk_16_scratchInv : rdna3Chunk_16.all rdna3ScratchInv = true := by decide

def rdna3Chunk_17 : List Rdna3InstrMeta := [
  mkRdna3Entry "s_nor_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_nor_saveexec_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_nor_saveexec_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_not_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_not_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_or_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_or_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_or_not0_saveexec_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_or_not0_saveexec_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_or_not1_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_or_not1_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_or_not1_saveexec_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_or_not1_saveexec_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_or_saveexec_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_or_saveexec_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_pack_hh_b32_b16" .salu .none false false false false false false false,
  mkRdna3Entry "s_pack_hl_b32_b16" .salu .none false false false false false false false,
  mkRdna3Entry "s_pack_lh_b32_b16" .salu .none false false false false false false false,
  mkRdna3Entry "s_pack_ll_b32_b16" .salu .none false false false false false false false,
  mkRdna3Entry "s_quadmask_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_quadmask_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_rfe_b64" .branch .none false false false false true false false,
  mkRdna3Entry "s_round_mode" .salu .none false false false false false false false,
  mkRdna3Entry "s_sendmsg" .other .none false false false false false false false,
  mkRdna3Entry "s_sendmsg_rtn_b32" .other .none false false false false false false false,
  mkRdna3Entry "s_sendmsg_rtn_b64" .other .none false false false false false false false,
  mkRdna3Entry "s_sendmsghalt" .other .none false false false false false false false,
  mkRdna3Entry "s_set_inst_prefetch_distance" .other .none false false false false false false false,
  mkRdna3Entry "s_sethalt" .other .none false false false false false false false,
  mkRdna3Entry "s_setkill" .other .none false false false false false false false,
  mkRdna3Entry "s_setpc_b64" .branch .none false false false false true false false,
  mkRdna3Entry "s_setprio" .branch .none false false false false true false false
]
theorem rdna3Chunk_17_scratchInv : rdna3Chunk_17.all rdna3ScratchInv = true := by decide

def rdna3Chunk_18 : List Rdna3InstrMeta := [
  mkRdna3Entry "s_setreg_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_setreg_imm32_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_sext_i32_i16" .salu .none false false false false false false false,
  mkRdna3Entry "s_sext_i32_i8" .salu .none false false false false false false false,
  mkRdna3Entry "s_sleep" .other .none false false false false false false false,
  mkRdna3Entry "s_sub_i32" .salu .none false false false false false false false,
  mkRdna3Entry "s_sub_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_subb_u32" .salu .none false false false false false false false,
  mkRdna3Entry "s_swappc_b64" .branch .none false false false false true false false,
  mkRdna3Entry "s_trap" .branch .none false false false false true false false,
  mkRdna3Entry "s_ttracedata" .branch .none false false false false true false false,
  mkRdna3Entry "s_ttracedata_imm" .branch .none false false false false true false false,
  mkRdna3Entry "s_version" .other .none false false false false false false false,
  mkRdna3Entry "s_wait_event" .other .none false false false false false false false,
  mkRdna3Entry "s_wait_idle" .other .none false false false false false false false,
  mkRdna3Entry "s_waitcnt_depctr" .other .none false false false false false false false,
  mkRdna3Entry "s_waitcnt_expcnt" .other .none false false false false false false false,
  mkRdna3Entry "s_waitcnt_lgkmcnt" .other .none false false false false false false false,
  mkRdna3Entry "s_waitcnt_vmcnt" .other .none false false false false false false false,
  mkRdna3Entry "s_wakeup" .branch .none false false false false true false false,
  mkRdna3Entry "s_wqm_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_wqm_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_xnor_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_xnor_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_xnor_saveexec_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_xnor_saveexec_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_xor_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_xor_b64" .salu .none false false false false false false false,
  mkRdna3Entry "s_xor_saveexec_b32" .salu .none false false false false false false false,
  mkRdna3Entry "s_xor_saveexec_b64" .salu .none false false false false false false false,
  mkRdna3Entry "scratch_load_b128" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_load_b64" .scratch .vmcnt false false false true false false false
]
theorem rdna3Chunk_18_scratchInv : rdna3Chunk_18.all rdna3ScratchInv = true := by decide

def rdna3Chunk_19 : List Rdna3InstrMeta := [
  mkRdna3Entry "scratch_load_b96" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_load_d16_b16" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_load_d16_hi_b16" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_load_d16_hi_i8" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_load_d16_hi_u8" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_load_d16_i8" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_load_d16_u8" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_load_i16" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_load_i8" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_load_u16" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_load_u8" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_store_b128" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_store_b16" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_store_b32" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_store_b64" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_store_b8" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_store_b96" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_store_d16_hi_b16" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "scratch_store_d16_hi_b8" .scratch .vmcnt false false false true false false false,
  mkRdna3Entry "tbuffer_load_d16_format_x" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "tbuffer_load_d16_format_xy" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "tbuffer_load_d16_format_xyz" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "tbuffer_load_d16_format_xyzw" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "tbuffer_load_format_x" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "tbuffer_load_format_xy" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "tbuffer_load_format_xyz" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "tbuffer_load_format_xyzw" .vmem .vmcnt false false false false false false false,
  mkRdna3Entry "tbuffer_store_d16_format_x" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "tbuffer_store_d16_format_xy" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "tbuffer_store_d16_format_xyz" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "tbuffer_store_d16_format_xyzw" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "tbuffer_store_format_x" .vmem .vmcnt false false true false false false false
]
theorem rdna3Chunk_19_scratchInv : rdna3Chunk_19.all rdna3ScratchInv = true := by decide

def rdna3Chunk_20 : List Rdna3InstrMeta := [
  mkRdna3Entry "tbuffer_store_format_xy" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "tbuffer_store_format_xyz" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "tbuffer_store_format_xyzw" .vmem .vmcnt false false true false false false false,
  mkRdna3Entry "v_add3_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_add_co_ci_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_add_co_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_add_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_add_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_add_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_add_lshl_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_add_nc_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_add_nc_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_add_nc_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_add_nc_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_alignbit_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_alignbyte_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_and_b16" .valu .none false false false false false false false,
  mkRdna3Entry "v_and_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_and_or_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_ashrrev_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_ashrrev_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_ashrrev_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_bcnt_u32_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_bfe_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_bfe_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_bfi_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_bfm_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_bfrev_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_ceil_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_ceil_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_ceil_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cls_i32" .valu .none false false false false false false false
]
theorem rdna3Chunk_20_scratchInv : rdna3Chunk_20.all rdna3ScratchInv = true := by decide

def rdna3Chunk_21 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_clz_i32_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_class_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_class_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_class_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_eq_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_eq_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_eq_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_eq_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_eq_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_eq_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_eq_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_eq_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_eq_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_f_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_f_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_f_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_f_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_f_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_f_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_f_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ge_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ge_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ge_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ge_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ge_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ge_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ge_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ge_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ge_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_gt_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_gt_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_gt_f64" .valu .none false false false false false false false
]
theorem rdna3Chunk_21_scratchInv : rdna3Chunk_21.all rdna3ScratchInv = true := by decide

def rdna3Chunk_22 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_cmp_gt_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_gt_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_gt_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_gt_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_gt_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_gt_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_le_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_le_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_le_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_le_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_le_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_le_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_le_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_le_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_le_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_lg_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_lg_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_lg_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_lt_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_lt_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_lt_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_lt_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_lt_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_lt_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_lt_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_lt_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_lt_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ne_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ne_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ne_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ne_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ne_u32" .valu .none false false false false false false false
]
theorem rdna3Chunk_22_scratchInv : rdna3Chunk_22.all rdna3ScratchInv = true := by decide

def rdna3Chunk_23 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_cmp_ne_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_neq_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_neq_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_neq_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_nge_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_nge_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_nge_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ngt_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ngt_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_ngt_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_nle_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_nle_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_nle_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_nlg_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_nlg_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_nlg_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_nlt_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_nlt_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_nlt_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_o_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_o_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_o_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_t_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_t_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_t_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_t_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_t_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_t_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_t_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_u_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_u_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmp_u_f64" .valu .none false false false false false false false
]
theorem rdna3Chunk_23_scratchInv : rdna3Chunk_23.all rdna3ScratchInv = true := by decide

def rdna3Chunk_24 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_cmpx_class_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_class_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_class_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_eq_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_eq_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_eq_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_eq_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_eq_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_eq_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_eq_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_eq_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_eq_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_f_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_f_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_f_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_f_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_f_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_f_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_f_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ge_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ge_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ge_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ge_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ge_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ge_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ge_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ge_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ge_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_gt_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_gt_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_gt_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_gt_i16" .valu .none false false false false false false false
]
theorem rdna3Chunk_24_scratchInv : rdna3Chunk_24.all rdna3ScratchInv = true := by decide

def rdna3Chunk_25 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_cmpx_gt_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_gt_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_gt_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_gt_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_gt_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_le_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_le_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_le_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_le_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_le_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_le_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_le_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_le_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_le_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_lg_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_lg_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_lg_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_lt_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_lt_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_lt_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_lt_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_lt_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_lt_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_lt_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_lt_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_lt_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ne_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ne_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ne_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ne_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ne_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ne_u64" .valu .none false false false false false false false
]
theorem rdna3Chunk_25_scratchInv : rdna3Chunk_25.all rdna3ScratchInv = true := by decide

def rdna3Chunk_26 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_cmpx_neq_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_neq_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_neq_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_nge_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_nge_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_nge_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ngt_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ngt_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_ngt_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_nle_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_nle_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_nle_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_nlg_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_nlg_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_nlg_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_nlt_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_nlt_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_nlt_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_o_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_o_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_o_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_t_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_t_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_t_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_t_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_t_i64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_t_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_t_u64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_u_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_u_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cmpx_u_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cndmask_b16" .valu .none false false false false false false false
]
theorem rdna3Chunk_26_scratchInv : rdna3Chunk_26.all rdna3ScratchInv = true := by decide

def rdna3Chunk_27 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_cndmask_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cos_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cos_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_ctz_i32_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cubeid_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cubema_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cubesc_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cubetc_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f16_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f16_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f16_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f32_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f32_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f32_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f32_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f32_ubyte0" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f32_ubyte1" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f32_ubyte2" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f32_ubyte3" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f64_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f64_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_f64_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_floor_i32_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_i16_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_i32_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_i32_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_i32_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_nearest_i32_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_norm_i16_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_norm_u16_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_off_f32_i4" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_pk_i16_f32" .valu .none false false false false false false false
]
theorem rdna3Chunk_27_scratchInv : rdna3Chunk_27.all rdna3ScratchInv = true := by decide

def rdna3Chunk_28 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_cvt_pk_i16_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_pk_norm_i16_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_pk_norm_i16_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_pk_norm_u16_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_pk_norm_u16_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_pk_rtz_f16_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_pk_u16_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_pk_u16_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_pk_u8_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_u16_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_u32_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_u32_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_cvt_u32_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_div_fixup_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_div_fixup_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_div_fixup_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_div_fmas_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_div_fmas_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_div_scale_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_div_scale_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_dot2_bf16_bf16" .valu .none false false false false false false false,
  mkRdna3Entry "v_dot2_f16_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_dot2_f32_bf16" .valu .none false false false false false false false,
  mkRdna3Entry "v_dot2_f32_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_dot2acc_f32_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_dot4_i32_iu8" .valu .none false false false false false false false,
  mkRdna3Entry "v_dot4_u32_u8" .valu .none false false false false false false false,
  mkRdna3Entry "v_dot8_i32_iu4" .valu .none false false false false false false false,
  mkRdna3Entry "v_dot8_u32_u4" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_add_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_add_nc_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_and_b32" .valu .none false false false false false false false
]
theorem rdna3Chunk_28_scratchInv : rdna3Chunk_28.all rdna3ScratchInv = true := by decide

def rdna3Chunk_29 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_dual_cndmask_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_dot2acc_f32_bf16" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_dot2acc_f32_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_fmaak_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_fmac_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_fmamk_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_lshlrev_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_max_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_min_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_mov_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_mul_dx9_zero_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_mul_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_sub_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_dual_subrev_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_exp_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_exp_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_floor_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_floor_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_floor_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_fma_dx9_zero_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_fma_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_fma_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_fma_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_fma_mix_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_fma_mixhi_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_fma_mixlo_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_fmaak_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_fmaak_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_fmac_dx9_zero_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_fmac_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_fmac_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_fmamk_f16" .valu .none false false false false false false false
]
theorem rdna3Chunk_29_scratchInv : rdna3Chunk_29.all rdna3ScratchInv = true := by decide

def rdna3Chunk_30 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_fmamk_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_fract_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_fract_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_fract_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_frexp_exp_i16_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_frexp_exp_i32_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_frexp_exp_i32_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_frexp_mant_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_frexp_mant_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_frexp_mant_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_interp_p10_f16_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_interp_p10_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_interp_p10_rtz_f16_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_interp_p2_f16_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_interp_p2_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_interp_p2_rtz_f16_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_ldexp_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_ldexp_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_ldexp_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_lerp_u8" .valu .none false false false false false false false,
  mkRdna3Entry "v_log_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_log_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_lshl_add_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_lshl_or_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_lshlrev_b16" .valu .none false false false false false false false,
  mkRdna3Entry "v_lshlrev_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_lshlrev_b64" .valu .none false false false false false false false,
  mkRdna3Entry "v_lshrrev_b16" .valu .none false false false false false false false,
  mkRdna3Entry "v_lshrrev_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_lshrrev_b64" .valu .none false false false false false false false,
  mkRdna3Entry "v_mad_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_mad_i32_i16" .valu .none false false false false false false false
]
theorem rdna3Chunk_30_scratchInv : rdna3Chunk_30.all rdna3ScratchInv = true := by decide

def rdna3Chunk_31 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_mad_i32_i24" .valu .none false false false false false false false,
  mkRdna3Entry "v_mad_i64_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_mad_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_mad_u32_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_mad_u32_u24" .valu .none false false false false false false false,
  mkRdna3Entry "v_mad_u64_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_max3_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_max3_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_max3_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_max3_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_max3_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_max3_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_max_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_max_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_max_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_max_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_max_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_max_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_max_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_maxmin_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_maxmin_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_maxmin_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_maxmin_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_mbcnt_hi_u32_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_mbcnt_lo_u32_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_med3_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_med3_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_med3_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_med3_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_med3_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_med3_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_min3_f16" .valu .none false false false false false false false
]
theorem rdna3Chunk_31_scratchInv : rdna3Chunk_31.all rdna3ScratchInv = true := by decide

def rdna3Chunk_32 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_min3_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_min3_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_min3_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_min3_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_min3_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_min_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_min_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_min_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_min_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_min_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_min_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_min_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_minmax_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_minmax_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_minmax_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_minmax_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_mov_b16" .valu .none false false false false false false false,
  mkRdna3Entry "v_mov_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_movreld_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_movrels_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_movrelsd_2_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_movrelsd_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_mqsad_pk_u16_u8" .valu .none false false false false false false false,
  mkRdna3Entry "v_mqsad_u32_u8" .valu .none false false false false false false false,
  mkRdna3Entry "v_msad_u8" .valu .none false false false false false false false,
  mkRdna3Entry "v_mul_dx9_zero_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_mul_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_mul_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_mul_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_mul_hi_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_mul_hi_i32_i24" .valu .none false false false false false false false,
  mkRdna3Entry "v_mul_hi_u32" .valu .none false false false false false false false
]
theorem rdna3Chunk_32_scratchInv : rdna3Chunk_32.all rdna3ScratchInv = true := by decide

def rdna3Chunk_33 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_mul_hi_u32_u24" .valu .none false false false false false false false,
  mkRdna3Entry "v_mul_i32_i24" .valu .none false false false false false false false,
  mkRdna3Entry "v_mul_lo_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_mul_lo_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_mul_u32_u24" .valu .none false false false false false false false,
  mkRdna3Entry "v_mullit_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_nop" .valu .none false false false false false false false,
  mkRdna3Entry "v_not_b16" .valu .none false false false false false false false,
  mkRdna3Entry "v_not_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_or3_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_or_b16" .valu .none false false false false false false false,
  mkRdna3Entry "v_or_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_pack_b32_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_perm_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_permlane16_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_permlane64_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_permlanex16_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_pipeflush" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_add_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_add_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_add_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_ashrrev_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_fma_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_fmac_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_lshlrev_b16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_lshrrev_b16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_mad_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_mad_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_max_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_max_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_max_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_min_f16" .valu .none false false false false false false false
]
theorem rdna3Chunk_33_scratchInv : rdna3Chunk_33.all rdna3ScratchInv = true := by decide

def rdna3Chunk_34 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_pk_min_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_min_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_mul_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_mul_lo_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_sub_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_pk_sub_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_qsad_pk_u16_u8" .valu .none false false false false false false false,
  mkRdna3Entry "v_rcp_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_rcp_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_rcp_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_rcp_iflag_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_readfirstlane_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_readlane_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_rndne_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_rndne_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_rndne_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_rsq_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_rsq_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_rsq_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_sad_hi_u8" .valu .none false false false false false false false,
  mkRdna3Entry "v_sad_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_sad_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_sad_u8" .valu .none false false false false false false false,
  mkRdna3Entry "v_sat_pk_u8_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_sin_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_sin_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_sqrt_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_sqrt_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_sqrt_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_sub_co_ci_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_sub_co_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_sub_f16" .valu .none false false false false false false false
]
theorem rdna3Chunk_34_scratchInv : rdna3Chunk_34.all rdna3ScratchInv = true := by decide

def rdna3Chunk_35 : List Rdna3InstrMeta := [
  mkRdna3Entry "v_sub_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_sub_nc_i16" .valu .none false false false false false false false,
  mkRdna3Entry "v_sub_nc_i32" .valu .none false false false false false false false,
  mkRdna3Entry "v_sub_nc_u16" .valu .none false false false false false false false,
  mkRdna3Entry "v_sub_nc_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_subrev_co_ci_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_subrev_co_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_subrev_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_subrev_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_subrev_nc_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_swap_b16" .valu .none false false false false false false false,
  mkRdna3Entry "v_swap_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_swaprel_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_trig_preop_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_trunc_f16" .valu .none false false false false false false false,
  mkRdna3Entry "v_trunc_f32" .valu .none false false false false false false false,
  mkRdna3Entry "v_trunc_f64" .valu .none false false false false false false false,
  mkRdna3Entry "v_wmma_bf16_16x16x16_bf16" .wmma .none false false false false false false true,
  mkRdna3Entry "v_wmma_f16_16x16x16_f16" .wmma .none false false false false false false true,
  mkRdna3Entry "v_wmma_f32_16x16x16_f16" .wmma .none false false false false false false true,
  mkRdna3Entry "v_wmma_i32_16x16x16_iu4" .wmma .none false false false false false false true,
  mkRdna3Entry "v_wmma_i32_16x16x16_iu8" .wmma .none false false false false false false true,
  mkRdna3Entry "v_writelane_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_xad_u32" .valu .none false false false false false false false,
  mkRdna3Entry "v_xnor_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_xor3_b32" .valu .none false false false false false false false,
  mkRdna3Entry "v_xor_b16" .valu .none false false false false false false false,
  mkRdna3Entry "v_xor_b32" .valu .none false false false false false false false
]
theorem rdna3Chunk_35_scratchInv : rdna3Chunk_35.all rdna3ScratchInv = true := by decide

def rdna3AllChunks : List (List Rdna3InstrMeta) := [
  rdna3Chunk_0,
  rdna3Chunk_1,
  rdna3Chunk_2,
  rdna3Chunk_3,
  rdna3Chunk_4,
  rdna3Chunk_5,
  rdna3Chunk_6,
  rdna3Chunk_7,
  rdna3Chunk_8,
  rdna3Chunk_9,
  rdna3Chunk_10,
  rdna3Chunk_11,
  rdna3Chunk_12,
  rdna3Chunk_13,
  rdna3Chunk_14,
  rdna3Chunk_15,
  rdna3Chunk_16,
  rdna3Chunk_17,
  rdna3Chunk_18,
  rdna3Chunk_19,
  rdna3Chunk_20,
  rdna3Chunk_21,
  rdna3Chunk_22,
  rdna3Chunk_23,
  rdna3Chunk_24,
  rdna3Chunk_25,
  rdna3Chunk_26,
  rdna3Chunk_27,
  rdna3Chunk_28,
  rdna3Chunk_29,
  rdna3Chunk_30,
  rdna3Chunk_31,
  rdna3Chunk_32,
  rdna3Chunk_33,
  rdna3Chunk_34,
  rdna3Chunk_35
]

theorem rdna3AllChunks_scratchInv : rdna3AllChunks.all (fun c => c.all rdna3ScratchInv) = true := by
  simp only [rdna3AllChunks, List.all_cons, List.all_nil, Bool.and_true]
  simp only [rdna3Chunk_0_scratchInv, rdna3Chunk_1_scratchInv, rdna3Chunk_2_scratchInv, rdna3Chunk_3_scratchInv, rdna3Chunk_4_scratchInv, rdna3Chunk_5_scratchInv, rdna3Chunk_6_scratchInv, rdna3Chunk_7_scratchInv, rdna3Chunk_8_scratchInv, rdna3Chunk_9_scratchInv, rdna3Chunk_10_scratchInv, rdna3Chunk_11_scratchInv, rdna3Chunk_12_scratchInv, rdna3Chunk_13_scratchInv, rdna3Chunk_14_scratchInv, rdna3Chunk_15_scratchInv, rdna3Chunk_16_scratchInv, rdna3Chunk_17_scratchInv, rdna3Chunk_18_scratchInv, rdna3Chunk_19_scratchInv, rdna3Chunk_20_scratchInv, rdna3Chunk_21_scratchInv, rdna3Chunk_22_scratchInv, rdna3Chunk_23_scratchInv, rdna3Chunk_24_scratchInv, rdna3Chunk_25_scratchInv, rdna3Chunk_26_scratchInv, rdna3Chunk_27_scratchInv, rdna3Chunk_28_scratchInv, rdna3Chunk_29_scratchInv, rdna3Chunk_30_scratchInv, rdna3Chunk_31_scratchInv, rdna3Chunk_32_scratchInv, rdna3Chunk_33_scratchInv, rdna3Chunk_34_scratchInv, rdna3Chunk_35_scratchInv, Bool.true_and]

def rdna3AliasChunk_0 : List (String × String) := [
  ("buffer_atomic_add", "buffer_atomic_add_u32"),
  ("buffer_atomic_add_x2", "buffer_atomic_add_u64"),
  ("buffer_atomic_and", "buffer_atomic_and_b32"),
  ("buffer_atomic_and_x2", "buffer_atomic_and_b64"),
  ("buffer_atomic_cmpswap", "buffer_atomic_cmpswap_b32"),
  ("buffer_atomic_cmpswap_x2", "buffer_atomic_cmpswap_b64"),
  ("buffer_atomic_csub", "buffer_atomic_csub_u32"),
  ("buffer_atomic_dec", "buffer_atomic_dec_u32"),
  ("buffer_atomic_dec_x2", "buffer_atomic_dec_u64"),
  ("buffer_atomic_fcmpswap", "buffer_atomic_cmpswap_f32"),
  ("buffer_atomic_fmax", "buffer_atomic_max_f32"),
  ("buffer_atomic_fmin", "buffer_atomic_min_f32"),
  ("buffer_atomic_inc", "buffer_atomic_inc_u32"),
  ("buffer_atomic_inc_x2", "buffer_atomic_inc_u64"),
  ("buffer_atomic_or", "buffer_atomic_or_b32"),
  ("buffer_atomic_or_x2", "buffer_atomic_or_b64"),
  ("buffer_atomic_smax", "buffer_atomic_max_i32"),
  ("buffer_atomic_smax_x2", "buffer_atomic_max_i64"),
  ("buffer_atomic_smin", "buffer_atomic_min_i32"),
  ("buffer_atomic_smin_x2", "buffer_atomic_min_i64"),
  ("buffer_atomic_sub", "buffer_atomic_sub_u32"),
  ("buffer_atomic_sub_x2", "buffer_atomic_sub_u64"),
  ("buffer_atomic_swap", "buffer_atomic_swap_b32"),
  ("buffer_atomic_swap_x2", "buffer_atomic_swap_b64"),
  ("buffer_atomic_umax", "buffer_atomic_max_u32"),
  ("buffer_atomic_umax_x2", "buffer_atomic_max_u64"),
  ("buffer_atomic_umin", "buffer_atomic_min_u32"),
  ("buffer_atomic_umin_x2", "buffer_atomic_min_u64"),
  ("buffer_atomic_xor", "buffer_atomic_xor_b32"),
  ("buffer_atomic_xor_x2", "buffer_atomic_xor_b64"),
  ("buffer_load_dword", "buffer_load_b32"),
  ("buffer_load_dwordx2", "buffer_load_b64")
]
def rdna3AliasChunk_1 : List (String × String) := [
  ("buffer_load_dwordx3", "buffer_load_b96"),
  ("buffer_load_dwordx4", "buffer_load_b128"),
  ("buffer_load_format_d16_hi_x", "buffer_load_d16_hi_format_x"),
  ("buffer_load_format_d16_x", "buffer_load_d16_format_x"),
  ("buffer_load_format_d16_xy", "buffer_load_d16_format_xy"),
  ("buffer_load_format_d16_xyz", "buffer_load_d16_format_xyz"),
  ("buffer_load_format_d16_xyzw", "buffer_load_d16_format_xyzw"),
  ("buffer_load_sbyte", "buffer_load_i8"),
  ("buffer_load_sbyte_d16", "buffer_load_d16_i8"),
  ("buffer_load_sbyte_d16_hi", "buffer_load_d16_hi_i8"),
  ("buffer_load_short_d16", "buffer_load_d16_b16"),
  ("buffer_load_short_d16_hi", "buffer_load_d16_hi_b16"),
  ("buffer_load_sshort", "buffer_load_i16"),
  ("buffer_load_ubyte", "buffer_load_u8"),
  ("buffer_load_ubyte_d16", "buffer_load_d16_u8"),
  ("buffer_load_ubyte_d16_hi", "buffer_load_d16_hi_u8"),
  ("buffer_load_ushort", "buffer_load_u16"),
  ("buffer_store_byte", "buffer_store_b8"),
  ("buffer_store_byte_d16_hi", "buffer_store_d16_hi_b8"),
  ("buffer_store_dword", "buffer_store_b32"),
  ("buffer_store_dwordx2", "buffer_store_b64"),
  ("buffer_store_dwordx3", "buffer_store_b96"),
  ("buffer_store_dwordx4", "buffer_store_b128"),
  ("buffer_store_format_d16_hi_x", "buffer_store_d16_hi_format_x"),
  ("buffer_store_format_d16_x", "buffer_store_d16_format_x"),
  ("buffer_store_format_d16_xy", "buffer_store_d16_format_xy"),
  ("buffer_store_format_d16_xyz", "buffer_store_d16_format_xyz"),
  ("buffer_store_format_d16_xyzw", "buffer_store_d16_format_xyzw"),
  ("buffer_store_short", "buffer_store_b16"),
  ("buffer_store_short_d16_hi", "buffer_store_d16_hi_b16"),
  ("ds_cmpst_b32", "ds_cmpstore_b32"),
  ("ds_cmpst_b64", "ds_cmpstore_b64")
]
def rdna3AliasChunk_2 : List (String × String) := [
  ("ds_cmpst_f32", "ds_cmpstore_f32"),
  ("ds_cmpst_f64", "ds_cmpstore_f64"),
  ("ds_cmpst_rtn_b32", "ds_cmpstore_rtn_b32"),
  ("ds_cmpst_rtn_b64", "ds_cmpstore_rtn_b64"),
  ("ds_cmpst_rtn_f32", "ds_cmpstore_rtn_f32"),
  ("ds_cmpst_rtn_f64", "ds_cmpstore_rtn_f64"),
  ("ds_read2_b32", "ds_load_2addr_b32"),
  ("ds_read2_b64", "ds_load_2addr_b64"),
  ("ds_read2st64_b32", "ds_load_2addr_stride64_b32"),
  ("ds_read2st64_b64", "ds_load_2addr_stride64_b64"),
  ("ds_read_addtid_b32", "ds_load_addtid_b32"),
  ("ds_read_b128", "ds_load_b128"),
  ("ds_read_b32", "ds_load_b32"),
  ("ds_read_b64", "ds_load_b64"),
  ("ds_read_b96", "ds_load_b96"),
  ("ds_read_i16", "ds_load_i16"),
  ("ds_read_i8", "ds_load_i8"),
  ("ds_read_i8_d16", "ds_load_i8_d16"),
  ("ds_read_i8_d16_hi", "ds_load_i8_d16_hi"),
  ("ds_read_u16", "ds_load_u16"),
  ("ds_read_u16_d16", "ds_load_u16_d16"),
  ("ds_read_u16_d16_hi", "ds_load_u16_d16_hi"),
  ("ds_read_u8", "ds_load_u8"),
  ("ds_read_u8_d16", "ds_load_u8_d16"),
  ("ds_read_u8_d16_hi", "ds_load_u8_d16_hi"),
  ("ds_write2_b32", "ds_store_2addr_b32"),
  ("ds_write2_b64", "ds_store_2addr_b64"),
  ("ds_write2st64_b32", "ds_store_2addr_stride64_b32"),
  ("ds_write2st64_b64", "ds_store_2addr_stride64_b64"),
  ("ds_write_addtid_b32", "ds_store_addtid_b32"),
  ("ds_write_b128", "ds_store_b128"),
  ("ds_write_b16", "ds_store_b16")
]
def rdna3AliasChunk_3 : List (String × String) := [
  ("ds_write_b16_d16_hi", "ds_store_b16_d16_hi"),
  ("ds_write_b32", "ds_store_b32"),
  ("ds_write_b64", "ds_store_b64"),
  ("ds_write_b8", "ds_store_b8"),
  ("ds_write_b8_d16_hi", "ds_store_b8_d16_hi"),
  ("ds_write_b96", "ds_store_b96"),
  ("ds_wrxchg2_rtn_b32", "ds_storexchg_2addr_rtn_b32"),
  ("ds_wrxchg2_rtn_b64", "ds_storexchg_2addr_rtn_b64"),
  ("ds_wrxchg2st64_rtn_b32", "ds_storexchg_2addr_stride64_rtn_b32"),
  ("ds_wrxchg2st64_rtn_b64", "ds_storexchg_2addr_stride64_rtn_b64"),
  ("ds_wrxchg_rtn_b32", "ds_storexchg_rtn_b32"),
  ("ds_wrxchg_rtn_b64", "ds_storexchg_rtn_b64"),
  ("flat_atomic_add", "flat_atomic_add_u32"),
  ("flat_atomic_add_x2", "flat_atomic_add_u64"),
  ("flat_atomic_and", "flat_atomic_and_b32"),
  ("flat_atomic_and_x2", "flat_atomic_and_b64"),
  ("flat_atomic_cmpswap", "flat_atomic_cmpswap_b32"),
  ("flat_atomic_cmpswap_x2", "flat_atomic_cmpswap_b64"),
  ("flat_atomic_dec", "flat_atomic_dec_u32"),
  ("flat_atomic_dec_x2", "flat_atomic_dec_u64"),
  ("flat_atomic_fcmpswap", "flat_atomic_cmpswap_f32"),
  ("flat_atomic_fmax", "flat_atomic_max_f32"),
  ("flat_atomic_fmin", "flat_atomic_min_f32"),
  ("flat_atomic_inc", "flat_atomic_inc_u32"),
  ("flat_atomic_inc_x2", "flat_atomic_inc_u64"),
  ("flat_atomic_or", "flat_atomic_or_b32"),
  ("flat_atomic_or_x2", "flat_atomic_or_b64"),
  ("flat_atomic_smax", "flat_atomic_max_i32"),
  ("flat_atomic_smax_x2", "flat_atomic_max_i64"),
  ("flat_atomic_smin", "flat_atomic_min_i32"),
  ("flat_atomic_smin_x2", "flat_atomic_min_i64"),
  ("flat_atomic_sub", "flat_atomic_sub_u32")
]
def rdna3AliasChunk_4 : List (String × String) := [
  ("flat_atomic_sub_x2", "flat_atomic_sub_u64"),
  ("flat_atomic_swap", "flat_atomic_swap_b32"),
  ("flat_atomic_swap_x2", "flat_atomic_swap_b64"),
  ("flat_atomic_umax", "flat_atomic_max_u32"),
  ("flat_atomic_umax_x2", "flat_atomic_max_u64"),
  ("flat_atomic_umin", "flat_atomic_min_u32"),
  ("flat_atomic_umin_x2", "flat_atomic_min_u64"),
  ("flat_atomic_xor", "flat_atomic_xor_b32"),
  ("flat_atomic_xor_x2", "flat_atomic_xor_b64"),
  ("flat_load_dword", "flat_load_b32"),
  ("flat_load_dwordx2", "flat_load_b64"),
  ("flat_load_dwordx3", "flat_load_b96"),
  ("flat_load_dwordx4", "flat_load_b128"),
  ("flat_load_sbyte", "flat_load_i8"),
  ("flat_load_sbyte_d16", "flat_load_d16_i8"),
  ("flat_load_sbyte_d16_hi", "flat_load_d16_hi_i8"),
  ("flat_load_short_d16", "flat_load_d16_b16"),
  ("flat_load_short_d16_hi", "flat_load_d16_hi_b16"),
  ("flat_load_sshort", "flat_load_i16"),
  ("flat_load_ubyte", "flat_load_u8"),
  ("flat_load_ubyte_d16", "flat_load_d16_u8"),
  ("flat_load_ubyte_d16_hi", "flat_load_d16_hi_u8"),
  ("flat_load_ushort", "flat_load_u16"),
  ("flat_store_byte", "flat_store_b8"),
  ("flat_store_byte_d16_hi", "flat_store_d16_hi_b8"),
  ("flat_store_dword", "flat_store_b32"),
  ("flat_store_dwordx2", "flat_store_b64"),
  ("flat_store_dwordx3", "flat_store_b96"),
  ("flat_store_dwordx4", "flat_store_b128"),
  ("flat_store_short", "flat_store_b16"),
  ("flat_store_short_d16_hi", "flat_store_d16_hi_b16"),
  ("global_atomic_add", "global_atomic_add_u32")
]
def rdna3AliasChunk_5 : List (String × String) := [
  ("global_atomic_add_x2", "global_atomic_add_u64"),
  ("global_atomic_and", "global_atomic_and_b32"),
  ("global_atomic_and_x2", "global_atomic_and_b64"),
  ("global_atomic_cmpswap", "global_atomic_cmpswap_b32"),
  ("global_atomic_cmpswap_x2", "global_atomic_cmpswap_b64"),
  ("global_atomic_csub", "global_atomic_csub_u32"),
  ("global_atomic_dec", "global_atomic_dec_u32"),
  ("global_atomic_dec_x2", "global_atomic_dec_u64"),
  ("global_atomic_fcmpswap", "global_atomic_cmpswap_f32"),
  ("global_atomic_fmax", "global_atomic_max_f32"),
  ("global_atomic_fmin", "global_atomic_min_f32"),
  ("global_atomic_inc", "global_atomic_inc_u32"),
  ("global_atomic_inc_x2", "global_atomic_inc_u64"),
  ("global_atomic_or", "global_atomic_or_b32"),
  ("global_atomic_or_x2", "global_atomic_or_b64"),
  ("global_atomic_smax", "global_atomic_max_i32"),
  ("global_atomic_smax_x2", "global_atomic_max_i64"),
  ("global_atomic_smin", "global_atomic_min_i32"),
  ("global_atomic_smin_x2", "global_atomic_min_i64"),
  ("global_atomic_sub", "global_atomic_sub_u32"),
  ("global_atomic_sub_x2", "global_atomic_sub_u64"),
  ("global_atomic_swap", "global_atomic_swap_b32"),
  ("global_atomic_swap_x2", "global_atomic_swap_b64"),
  ("global_atomic_umax", "global_atomic_max_u32"),
  ("global_atomic_umax_x2", "global_atomic_max_u64"),
  ("global_atomic_umin", "global_atomic_min_u32"),
  ("global_atomic_umin_x2", "global_atomic_min_u64"),
  ("global_atomic_xor", "global_atomic_xor_b32"),
  ("global_atomic_xor_x2", "global_atomic_xor_b64"),
  ("global_load_dword", "global_load_b32"),
  ("global_load_dword_addtid", "global_load_addtid_b32"),
  ("global_load_dwordx2", "global_load_b64")
]
def rdna3AliasChunk_6 : List (String × String) := [
  ("global_load_dwordx3", "global_load_b96"),
  ("global_load_dwordx4", "global_load_b128"),
  ("global_load_sbyte", "global_load_i8"),
  ("global_load_sbyte_d16", "global_load_d16_i8"),
  ("global_load_sbyte_d16_hi", "global_load_d16_hi_i8"),
  ("global_load_short_d16", "global_load_d16_b16"),
  ("global_load_short_d16_hi", "global_load_d16_hi_b16"),
  ("global_load_sshort", "global_load_i16"),
  ("global_load_ubyte", "global_load_u8"),
  ("global_load_ubyte_d16", "global_load_d16_u8"),
  ("global_load_ubyte_d16_hi", "global_load_d16_hi_u8"),
  ("global_load_ushort", "global_load_u16"),
  ("global_store_byte", "global_store_b8"),
  ("global_store_byte_d16_hi", "global_store_d16_hi_b8"),
  ("global_store_dword", "global_store_b32"),
  ("global_store_dword_addtid", "global_store_addtid_b32"),
  ("global_store_dwordx2", "global_store_b64"),
  ("global_store_dwordx3", "global_store_b96"),
  ("global_store_dwordx4", "global_store_b128"),
  ("global_store_short", "global_store_b16"),
  ("global_store_short_d16_hi", "global_store_d16_hi_b16"),
  ("s_andn1_saveexec_b32", "s_and_not0_saveexec_b32"),
  ("s_andn1_saveexec_b64", "s_and_not0_saveexec_b64"),
  ("s_andn1_wrexec_b32", "s_and_not0_wrexec_b32"),
  ("s_andn1_wrexec_b64", "s_and_not0_wrexec_b64"),
  ("s_andn2_b32", "s_and_not1_b32"),
  ("s_andn2_b64", "s_and_not1_b64"),
  ("s_andn2_saveexec_b32", "s_and_not1_saveexec_b32"),
  ("s_andn2_saveexec_b64", "s_and_not1_saveexec_b64"),
  ("s_andn2_wrexec_b32", "s_and_not1_wrexec_b32"),
  ("s_andn2_wrexec_b64", "s_and_not1_wrexec_b64"),
  ("s_buffer_load_dword", "s_buffer_load_b32")
]
def rdna3AliasChunk_7 : List (String × String) := [
  ("s_buffer_load_dwordx16", "s_buffer_load_b512"),
  ("s_buffer_load_dwordx2", "s_buffer_load_b64"),
  ("s_buffer_load_dwordx4", "s_buffer_load_b128"),
  ("s_buffer_load_dwordx8", "s_buffer_load_b256"),
  ("s_ff1_i32_b32", "s_ctz_i32_b32"),
  ("s_ff1_i32_b64", "s_ctz_i32_b64"),
  ("s_flbit_i32", "s_cls_i32"),
  ("s_flbit_i32_b32", "s_clz_i32_u32"),
  ("s_flbit_i32_b64", "s_clz_i32_u64"),
  ("s_flbit_i32_i64", "s_cls_i32_i64"),
  ("s_inst_prefetch", "s_set_inst_prefetch_distance"),
  ("s_load_dword", "s_load_b32"),
  ("s_load_dwordx16", "s_load_b512"),
  ("s_load_dwordx2", "s_load_b64"),
  ("s_load_dwordx4", "s_load_b128"),
  ("s_load_dwordx8", "s_load_b256"),
  ("s_orn1_saveexec_b32", "s_or_not0_saveexec_b32"),
  ("s_orn1_saveexec_b64", "s_or_not0_saveexec_b64"),
  ("s_orn2_b32", "s_or_not1_b32"),
  ("s_orn2_b64", "s_or_not1_b64"),
  ("s_orn2_saveexec_b32", "s_or_not1_saveexec_b32"),
  ("s_orn2_saveexec_b64", "s_or_not1_saveexec_b64"),
  ("scratch_load_dword", "scratch_load_b32"),
  ("scratch_load_dwordx2", "scratch_load_b64"),
  ("scratch_load_dwordx3", "scratch_load_b96"),
  ("scratch_load_dwordx4", "scratch_load_b128"),
  ("scratch_load_sbyte", "scratch_load_i8"),
  ("scratch_load_sbyte_d16", "scratch_load_d16_i8"),
  ("scratch_load_sbyte_d16_hi", "scratch_load_d16_hi_i8"),
  ("scratch_load_short_d16", "scratch_load_d16_b16"),
  ("scratch_load_short_d16_hi", "scratch_load_d16_hi_b16"),
  ("scratch_load_sshort", "scratch_load_i16")
]
def rdna3AliasChunk_8 : List (String × String) := [
  ("scratch_load_ubyte", "scratch_load_u8"),
  ("scratch_load_ubyte_d16", "scratch_load_d16_u8"),
  ("scratch_load_ubyte_d16_hi", "scratch_load_d16_hi_u8"),
  ("scratch_load_ushort", "scratch_load_u16"),
  ("scratch_store_byte", "scratch_store_b8"),
  ("scratch_store_byte_d16_hi", "scratch_store_d16_hi_b8"),
  ("scratch_store_dword", "scratch_store_b32"),
  ("scratch_store_dwordx2", "scratch_store_b64"),
  ("scratch_store_dwordx3", "scratch_store_b96"),
  ("scratch_store_dwordx4", "scratch_store_b128"),
  ("scratch_store_short", "scratch_store_b16"),
  ("scratch_store_short_d16_hi", "scratch_store_d16_hi_b16"),
  ("tbuffer_load_format_d16_x", "tbuffer_load_d16_format_x"),
  ("tbuffer_load_format_d16_xy", "tbuffer_load_d16_format_xy"),
  ("tbuffer_load_format_d16_xyz", "tbuffer_load_d16_format_xyz"),
  ("tbuffer_load_format_d16_xyzw", "tbuffer_load_d16_format_xyzw"),
  ("tbuffer_store_format_d16_x", "tbuffer_store_d16_format_x"),
  ("tbuffer_store_format_d16_xy", "tbuffer_store_d16_format_xy"),
  ("tbuffer_store_format_d16_xyz", "tbuffer_store_d16_format_xyz"),
  ("tbuffer_store_format_d16_xyzw", "tbuffer_store_d16_format_xyzw"),
  ("v_add3_nc_u32", "v_add3_u32"),
  ("v_cmp_tru_f16", "v_cmp_t_f16"),
  ("v_cmp_tru_f32", "v_cmp_t_f32"),
  ("v_cmp_tru_f64", "v_cmp_t_f64"),
  ("v_cmp_tru_i32", "v_cmp_t_i32"),
  ("v_cmp_tru_i64", "v_cmp_t_i64"),
  ("v_cmp_tru_u32", "v_cmp_t_u32"),
  ("v_cmp_tru_u64", "v_cmp_t_u64"),
  ("v_cmpx_tru_f16", "v_cmpx_t_f16"),
  ("v_cmpx_tru_f32", "v_cmpx_t_f32"),
  ("v_cmpx_tru_f64", "v_cmpx_t_f64"),
  ("v_cmpx_tru_i32", "v_cmpx_t_i32")
]
def rdna3AliasChunk_9 : List (String × String) := [
  ("v_cmpx_tru_i64", "v_cmpx_t_i64"),
  ("v_cmpx_tru_u32", "v_cmpx_t_u32"),
  ("v_cmpx_tru_u64", "v_cmpx_t_u64"),
  ("v_cvt_flr_i32_f32", "v_cvt_floor_i32_f32"),
  ("v_cvt_pknorm_i16_f16", "v_cvt_pk_norm_i16_f16"),
  ("v_cvt_pknorm_i16_f32", "v_cvt_pk_norm_i16_f32"),
  ("v_cvt_pknorm_u16_f16", "v_cvt_pk_norm_u16_f16"),
  ("v_cvt_pknorm_u16_f32", "v_cvt_pk_norm_u16_f32"),
  ("v_cvt_pkrtz_f16_f32", "v_cvt_pk_rtz_f16_f32"),
  ("v_cvt_rpi_i32_f32", "v_cvt_nearest_i32_f32"),
  ("v_dot2c_f32_f16", "v_dot2acc_f32_f16"),
  ("v_dot4_i32_i8", "v_dot4_i32_iu8"),
  ("v_dot8_i32_i4", "v_dot8_i32_iu4"),
  ("v_ffbh_i32", "v_cls_i32"),
  ("v_ffbh_u32", "v_clz_i32_u32"),
  ("v_ffbl_b32", "v_ctz_i32_b32"),
  ("v_fma_legacy_f32", "v_fma_dx9_zero_f32"),
  ("v_fmac_legacy_f32", "v_fmac_dx9_zero_f32"),
  ("v_interp_p2_new_f32", "v_interp_p2_f32"),
  ("v_mul_legacy_f32", "v_mul_dx9_zero_f32"),
  ("v_xor_add_u32", "v_xad_u32")
]
def rdna3AliasChunks : List (List (String × String)) := [
  rdna3AliasChunk_0,
  rdna3AliasChunk_1,
  rdna3AliasChunk_2,
  rdna3AliasChunk_3,
  rdna3AliasChunk_4,
  rdna3AliasChunk_5,
  rdna3AliasChunk_6,
  rdna3AliasChunk_7,
  rdna3AliasChunk_8,
  rdna3AliasChunk_9
]

def rdna3FindAliasInChunk (m : String) : List (String × String) → Option String
  | [] => Option.none
  | (al, ca) :: rest => if al == m then some ca else rdna3FindAliasInChunk m rest

def rdna3FindAliasInChunks (m : String) : List (List (String × String)) → Option String
  | [] => Option.none
  | c :: cs =>
      match rdna3FindAliasInChunk m c with
      | some ca => some ca
      | Option.none => rdna3FindAliasInChunks m cs

def rdna3CanonicalMnemonic (m : String) : String :=
  match rdna3FindAliasInChunks m rdna3AliasChunks with
  | some ca => ca
  | Option.none => m

/-- Look up official AMD RDNA3 (`gfx1100`) instruction metadata by assembly mnemonic. -/
def lookupRdna3Spec (mnemonic : String) : Option Rdna3InstrMeta :=
  rdna3FindInChunks (rdna3CanonicalMnemonic mnemonic) rdna3AllChunks

/-- Universal consistency across all 1148 official RDNA3 XML instructions: any scratch
memory instruction belongs to group `.scratch` and retires on hardware `vmcnt`. -/
theorem rdna3_meta_to_sb_preserves_scratch (mnemonic : String) (info : Rdna3InstrMeta)
    (h : lookupRdna3Spec mnemonic = some info) (hsc : info.isScratch = true) :
    info.group = .scratch ∧ info.counter = .vmcnt := by
  unfold lookupRdna3Spec at h
  exact rdna3FindInChunks_scratchInv rdna3AllChunks rdna3AllChunks_scratchInv
    (rdna3CanonicalMnemonic mnemonic) info h hsc

/-- Official-spec counter classification theorems verified against GPUOpen RDNA3 XML. -/
theorem lookup_global_load_b128_vmcnt :
    (lookupRdna3Spec "global_load_b128").map (·.counter) = some .vmcnt := by decide

theorem lookup_global_load_b32_vmcnt :
    (lookupRdna3Spec "global_load_b32").map (·.counter) = some .vmcnt := by decide

theorem lookup_global_store_b32_vmcnt :
    (lookupRdna3Spec "global_store_b32").map (fun x => (x.counter, x.writesHbm)) =
      some (.vmcnt, true) := by decide

theorem lookup_ds_load_b128_lgkmcnt :
    (lookupRdna3Spec "ds_load_b128").map (fun x => (x.counter, x.readsLds, x.writesLds)) =
      some (.lgkmcnt, true, false) := by decide

theorem lookup_ds_store_b128_lgkmcnt :
    (lookupRdna3Spec "ds_store_b128").map (fun x => (x.counter, x.readsLds, x.writesLds)) =
      some (.lgkmcnt, false, true) := by decide

theorem lookup_s_load_b128_lgkmcnt :
    (lookupRdna3Spec "s_load_b128").map (·.counter) = some .lgkmcnt := by decide

theorem lookup_scratch_load_b32_scratch :
    (lookupRdna3Spec "scratch_load_b32").map (fun x => (x.group, x.counter, x.isScratch)) =
      some (.scratch, .vmcnt, true) := by decide

theorem lookup_v_wmma_f32_16x16x16_bf16 :
    (lookupRdna3Spec "v_wmma_f32_16x16x16_bf16").map (fun x => (x.group, x.isWmma, x.counter)) =
      some (.wmma, true, .none) := by decide

theorem lookup_s_waitcnt_rdna3 :
    (lookupRdna3Spec "s_waitcnt").map (·.counter) = some .waitcnt := by decide

theorem lookup_s_waitcnt_vscnt :
    (lookupRdna3Spec "s_waitcnt_vscnt").map (fun x => (x.group, x.counter)) =
      some (.salu, .none) := by decide

theorem lookup_s_barrier_rdna3 :
    (lookupRdna3Spec "s_barrier").map (·.counter) = some .barrier := by decide

theorem lookup_s_cbranch_scc1_rdna3 :
    (lookupRdna3Spec "s_cbranch_scc1").map (fun x => (x.group, x.isBranch)) =
      some (.branch, true) := by decide

end RoofLean.AMDGPU
