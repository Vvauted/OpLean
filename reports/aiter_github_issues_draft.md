# Upstream `ROCm/aiter` (`gfx942`) GitHub Issue Drafts

- **Target Repository**: `https://github.com/ROCm/aiter`
- **Audited Commit**: `5bb98ce` (`hsa/gfx942`, MI300X / CDNA3 precompiled HSACO corpus)
- **Verification**: All five issues below survived independent adversarial red-team verification (binary instruction-word & ELF `.kd` decoding, CFG/dominator reachability, scalar guard & `EXEC` mask tracking, register bank (`VGPR` vs `AGPR`) bit checking, and AMD CDNA3 ISA asynchronous `s_waitcnt` + synchronous `s_nop` pipeline rules).
- **Pre-/Post-Open-Source Filing Note**:
  - **Stealth mode (before flipping `RoofLean` public)**: Copy-paste the Title + Body verbatim as written — every claim is self-contained and reproducible directly from `ROCm/aiter`'s `hsa/gfx942/*.co` binaries via `llvm-objdump` and the public AMD Instinct MI300/CDNA3 ISA Reference Guide.
  - **Open-source attribution (after flipping `Vvauted/RoofLean` public)**: Optionally append at the bottom of each issue:
    > *Found via static abstract-scoreboard CFG verification over `hsa/gfx942/*.co` with [RoofLean](https://github.com/Vvauted/RoofLean) (Lean 4).*

---

## Issue 1 — `fmha_v3_bwd` `dq_convert` Missing `s_waitcnt lgkmcnt(0)` (24 Kernels)

### Title
```text
[Bug][gfx942][fmha_v3_bwd] Missing s_waitcnt lgkmcnt(0) between ds_read_b32 and buffer_store_dword in all 24 bwd_hd*_dq_convert_*.co kernels
```

### Body
````markdown
### Summary

All **24** precompiled `gfx942` FlashAttention v3 backward `dq_convert` kernels under `hsa/gfx942/fmha_v3_bwd/` (commit `5bb98ce`) omit `s_waitcnt lgkmcnt(...)` between intra-wave LDS transpose loads (`ds_read_b32`) and global output stores (`buffer_store_dword`) using those destination VGPRs as `vdata`.

Instead, only `s_barrier` + `s_nop 1` + 5 scalar/vector address ALU instructions separate `ds_read_b32 v16/v17` from `buffer_store_dword v16/v17`. Per the **AMD Instinct MI300 / CDNA3 Shader ISA Reference Guide**, hardware provides **no automatic VGPR dependency interlock** between asynchronous `DS` (`lgkmcnt`) loads and `VMEM` (`buffer_store_*`) consumers, and `s_barrier` synchronizes wavefront execution within a workgroup **without** draining in-flight `lgkmcnt` VGPR writebacks.

Moreover, the `ds_read_b32` instructions exhibit a deterministic **2-way LDS bank conflict**, further extending `DS` read return latency across the tiny 6-instruction window.

### Affected Kernels (24 `.co` files in `hsa/gfx942/fmha_v3_bwd/`)

Every combination of `{hd64, hd128, hd192} × {bf16_rtna, bf16_rtne, bf16_rtz, fp16} × {non-group, _group}`:
- `bwd_hd64_dq_convert_{bf16_rtna,bf16_rtne,bf16_rtz,fp16}{,_group}.co` (8 kernels; 2 stages/kernel = 4 unawaited stores each)
- `bwd_hd128_dq_convert_{bf16_rtna,bf16_rtne,bf16_rtz,fp16}{,_group}.co` (8 kernels; 4 stages/kernel = 8 unawaited stores each)
- `bwd_hd192_dq_convert_{bf16_rtna,bf16_rtne,bf16_rtz,fp16}{,_group}.co` (8 kernels; 6 stages/kernel = 12 unawaited stores each)

All 24 kernels are acyclic (`0` loops; `0` branches in the 12 non-group kernels, `1` early-exit tile guard in the 12 `_group` kernels; `.reqd_workgroup_size = [256, 1, 1]`, 4 wavefronts/workgroup).

### Disassembly Walkthrough (`bwd_hd128_dq_convert_bf16_rtna.co`, Stage 1)

Prior to Stage 1 (`0x23a0`), `s_waitcnt vmcnt(0)` drains the `dq_acc` `global_load_dwordx4` loads, fp32-to-bf16 rounding packs results into `v16` and `v17`, and each wave transposes within its own disjoint 1 KB LDS region (`s25 = (tid_x >> 6) * 1024`, `m0 = s25`):

```asm
; Write packed bf16 pairs to per-wave LDS region and drain LDS write visibility
0x23bc: d8040000 00001014   ds_write_b32 v20, v16
0x23c4: d8040000 00001115   ds_write_b32 v21, v17
0x23cc: bf8c007f            s_waitcnt lgkmcnt(0)
0x23d0: bf8a0000            s_barrier

; ... 13 VALU ops computing transposed read addresses v20, v21 ...
; Issue transposed LDS loads back into v16, v17 (2-way LDS bank conflict):
0x2408: d8d80000 10000014   ds_read_b32 v16, v20          ; lgkmcnt = 1 (writes v16)
0x2410: d8d80000 11000015   ds_read_b32 v17, v21          ; lgkmcnt = 2 (writes v17)

; BUG: s_barrier + s_nop 1 + 5 ALU ops do NOT wait on lgkmcnt!
0x2418: bf8a0000            s_barrier                     ; does NOT drain lgkmcnt
0x241c: bf800001            s_nop 1
0x2420: 9106ff06 00000200   s_add_i32 s6, s6, 0x200
0x2428: 8b0dff0c 00000100   s_and_b32 s13, s12, 0x100
0x242c: 820d0d06            s_sub_i32 s13, s13, s6
0x2430: 680f070d            v_add_u32 v7, vcc, s13, v7

; Global stores read v16 and v17 while lgkmcnt == 2 (v16, v17 still in flight!):
0x2434: e0700000 80041007   buffer_store_dword v16, v7, s[16:19], 0 offen
0x2440: e0700080 80041107   buffer_store_dword v17, v7, s[16:19], 0 offen offset:128

; ... address setup for Stage 2 ...
; Too late: lgkmcnt(0) only appears AFTER buffer_store_dword has already sampled v16/v17!
0x2470: bf8c007f            s_waitcnt lgkmcnt(0)
```

Identical unawaited `ds_read_b32 -> buffer_store_dword` windows repeat in Stage 2 (`0x24dc/0x24e4 -> 0x2508/0x2514`), Stage 3 (`0x25b0/0x25b8 -> 0x25dc/0x25e8`), and Stage 4 (`0x2688/0x2690 -> 0x26a8/0x26b4`, where Stage 4 omits `s_waitcnt lgkmcnt(0)` before `s_endpgm` altogether).

### Data-Corruption Impact

`ds_write_b32` writes per-lane transposed offsets `(tid/16)*16 + (tid%16)*64` while `ds_read_b32` reads `(tid%32)*32 + (tid/32)*4`. Half of the 64 lanes (`32/64` lanes) swap data across distinct lanes via LDS; if `buffer_store_dword` samples `v16`/`v17` before `ds_read_b32` commits, pre-transpose bf16 `dQ` elements are written to global HBM.

*(Note: because `s25 = (tid_x >> 6) * 1024` partitions LDS strictly per wavefront, the two `s_barrier` instructions at `0x23d0` and `0x2418` are also redundant for cross-wave synchronization.)*

### Suggested Fix

Insert `s_waitcnt lgkmcnt(0)` between `ds_read_b32 v17, v21` (`0x2410`) and `buffer_store_dword v16, ...` (`0x2434`) in every stage across the `dq_convert` generator/templates (and optionally remove the two redundant intra-wave `s_barrier`s per stage, recovering barrier latency while making the kernel race-free).
````

---

## Issue 2 — `fmha_v4_fwd` Sparse / SOL `label_anti_drain0_shared` Unawaited VMEM Race & FP8 `NaN` Poisoning (8 Kernels)

### Title
```text
[Bug][gfx942][fmha_v4_fwd] Missing vmcnt(0) on 0-KV-block path into label_anti_drain0_shared causes VMEM RAW/WAW hazard and FP8 NaN poisoning in 8 sparse/SOL kernels
```

### Body
````markdown
### Summary

In all **8** sparse and SOL FlashAttention v4 forward kernels under `hsa/gfx942/fmha_v4_fwd/MI300/` (commit `5bb98ce`), when a valid query tile (`s7 > 0`) encounters **0 active KV blocks** (`s78 == 0`, e.g., an empty sparse LUT row `lut_count[tile] == 0` or `0` remaining active SOL blocks), control branches directly from the prologue into the shared `label_anti_drain0_shared` tail after `s_waitcnt vmcnt(4)` instead of `s_waitcnt vmcnt(0)`.

Because the prologue issues **8** `buffer_load_dword*` operations (`4` LDS direct loads + `4` VGPR loads into `v196..v199` / `v224..v231`), `s_waitcnt vmcnt(4)` drains only the 4 older LDS loads and leaves the **4 newer VGPR loads in flight** when `label_anti_drain0_shared` immediately reads and overwrites those same VGPRs with `v_perm_b32` / `v_pk_mul_f32`.

On MI300X (`gfx942`, `E4M3FNUZ` / `E5M2FNUZ`), this is **not** benign even when attention scores `P` are masked to `0.0`: uninitialized physical VGPRs left behind by prior waves frequently contain IEEE-754 `-0.0f` (`0x80000000`) or `-1.0f` (`0xbf800000`), whose `0x80` byte is the exact **`E4M3FNUZ` / `E5M2FNUZ` `NaN` encoding** on `gfx942`, and `0.0 * NaN = NaN` inside `v_mfma_f32_32x32x16_fp8_fp8` permanently poisons the output tile.

### Affected Kernels (8 `.co` files in `hsa/gfx942/fmha_v4_fwd/MI300/`)

- `fwd_hd128_bf16_sparse_256x64.co`
- `fwd_hd128_bf16_sol_256x64.co`
- `fwd_hd128_bf16fp8_sparse_256x64.co`
- `fwd_hd128_bf16fp8_sol_256x64.co`
- `fwd_hd128_fp8_sparse_256x64.co`
- `fwd_hd128_fp8_sol_256x64.co`
- `fwd_hd128_i8fp8_sparse_256x64.co`
- `fwd_hd128_i8fp8_sol_256x64.co`

*(Note: The 4 dense siblings `fwd_hd128_{bf16,bf16fp8,fp8,i8fp8}_256x64.co` share the same instruction template at `label_anti_drain0_shared`, but set `s38 = s_kv_seq_len + step` after an early exit on `s_kv_seq_len <= 0`, making the `0`-iteration bypass dynamically unreachable in the dense variants. In the 8 `_sparse_` and `_sol_` variants, `s38` is computed from `s78` (`lut_count` / remaining blocks) while the early exit only checks `s7 <= 0`, making `s78 == 0 && s7 > 0` dynamically reachable.)*

### Reachability & Disassembly Walkthrough (`fwd_hd128_bf16fp8_sparse_256x64.co`)

1. **Prologue explicitly supports `s78 == 0` while `s7 > 0`**:
   - Early-exit guard at `0x3cf8` checks `s_cmp_le_i32 s7, 0` (`s_q_seq_len <= 0`), **not** `s78 <= 0`.
   - At `0x39b4..0x39dc`, the prologue loads `s78 = lut_count[tile]` (`s_load_dword s78, s[4:5], 0x0`) and explicitly guards LUT pointer dereference for `s78 == 0` (`s_cmp_gt_i32 s78, 0` -> `s_cselect_b32`, clamping to `0` when `s78 == 0`).
   - At `0x3a98..0x3aa8`, loop bound `s38 = (s78 << 6) + 32 = 32` and counter `s39 = 0`.
2. **Prologue issues 8 VMEM loads (`4` LDS + `4` VGPR into `v196..v199`)**:
   - `0x3ed8..0x3f38`: 4× `buffer_load_dword ... lds` (`vmcnt` entries `#0..#3`, oldest).
   - `0x3f58..0x3fa0`: 4× `buffer_load_dwordx4` / `buffer_load_dword` writing `v196..v199` (`vmcnt` entries `#4..#7`, newest; `v196..v199` have no prior initialization in the kernel).
3. **Counter advances and `s_waitcnt vmcnt(4)` branches to `label_anti_drain0_shared`**:
   ```asm
   0x43f4: 80272720            s_add_i32 s39, s39, 32        ; s39 = 32
   ...
   0x4408: bf8c0f74            s_waitcnt vmcnt(4)            ; drains #0..#3 ONLY; v196..v199 (#4..#7) remain in flight!
   0x4410: bf042627            s_cmp_lt_i32 s39, s38         ; 32 < 32 -> SCC = 0 (when s78 == 0)
   0x4414: bf840a37            s_cbranch_scc0 0x6cf4         ; jumps to label_anti_drain0_shared!
   ```
4. **`label_anti_drain0_shared` (`0x6cf4`) immediately reads & overwrites `v196..v199` without waiting**:
   ```asm
   0x6cf4: d28c0018 04fe89c4   v_perm_b32 v24, v197, v196, v127  ; RAW hazard on in-flight/uninitialized v196, v197
   0x6cfc: d28c0019 04fe89c4   v_perm_b32 v25, v197, v196, v126
   0x6d04: d28c001a 04fe8dc6   v_perm_b32 v26, v199, v198, v127  ; RAW hazard on in-flight/uninitialized v198, v199
   0x6d0c: d28c001b 04fe8dc6   v_perm_b32 v27, v199, v198, v126
   0x6d14: d28c00c4 04fa8118   v_perm_b32 v196, v24, v25, v126   ; VMEM->VALU WAW race on v196!
   0x6d1c: d28c00c5 04fe8118   v_perm_b32 v197, v24, v25, v127   ; VMEM->VALU WAW race on v197!
   0x6d24: d28c00c6 04fa851a   v_perm_b32 v198, v26, v27, v126   ; VMEM->VALU WAW race on v198!
   0x6d2c: d28c00c7 04fe851a   v_perm_b32 v199, v26, v27, v127   ; VMEM->VALU WAW race on v199!
   ```
   `v196..v199` are then written to V-tile LDS (`ds_write_b64`) and fed into `v_mfma_f32_32x32x16_fp8_fp8` (`0x7108..0x71f8`) before epilogue global stores.

### Suggested Fix

Either:
1. Add an early-exit / zero-output fast path when `s78 <= 0` in the `_sparse_` and `_sol_` variants before issuing speculative KV tile loads, **or**
2. Emit `s_waitcnt vmcnt(0)` at the `s_cbranch_scc0` bypass edge entering `label_anti_drain0_shared` when skipping the main loop from the prologue (`s78 == 0`).
````

---

## Issue 3 — `fmoe` `192`-Wide `g1u1` Off-by-One VGPR Collision (`v44`) & Missing `s_waitcnt` (88 Kernels)

### Title
```text
[Bug][gfx942][fmoe] Off-by-one VGPR allocation collision on v44 causes unawaited VMEM->VALU WAW race in 88 192-wide g1u1 kernels
```

### Body
````markdown
### Summary

**88** `192`-wide `g1u1` fused-MoE (`fmoe`) precompiled kernels under `hsa/gfx942/` (commit `5bb98ce`: `80` `*32x192*.co` + `8` `*subGU_192*.co`) contain an off-by-one VGPR allocation collision on **`v44`**:

1. An asynchronous `buffer_load_dword v44, v11, s[32:35], 0 offen` issues a VMEM load targeting VGPR `v44`.
2. Before the next `s_waitcnt vmcnt(12)` (`69` instructions later, straight-line code with `0` branches and `0` `EXEC` mask changes), epilogue setup overwrites **`v44`** (`v_lshrrev_b32 v44, 4, v2` and `v_and_b32 v44, 15, v2`) to compute permanent LDS swizzle base offsets **`v3`** and **`v4`**, which are reused **96 times** across the epilogue (`ds_write_b64 -> ds_read_b32 -> global_atomic_pk_add_bf16`).

### Cross-Tile Comparison Proving Off-by-One Allocation Bug at `N = 192`

Comparing sibling `fmoe_bf16_pertokenFp8_g1u1_gelu_1tg_32x{128,192,256,320}.co` binaries shows that the scratch VGPR allocator shifted by `+2` per `+64` tile width between `192`, `256`, and `320`, but failed to advance between `128` and `192` when the activation load bank grew by 1 VGPR:

| Tile Width | Final Activation `buffer_load_dword` VGPRs | Epilogue Scratch VGPR (`v_lshrrev_b32` / `v_and_b32`) | Status |
| :--- | :--- | :--- | :--- |
| `32x128` | `v42`, `v43` | `v44` | Disjoint (`43 < 44`) |
| **`32x192` / `subGU_192`** | `v43`, **`v44`** | **`v44`** | **COLLISION (`v44 == v44`)** |
| `32x256` | `v44`, `v45` | `v46` | Disjoint (`45 < 46`) |
| `32x320` | `v47`, `v48` | `v50` | Disjoint (`48 < 50`) |

### Disassembly Walkthrough (`fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_gelu_1tg_32x192.co`)

```asm
; Async VMEM load targeting VGPR v44 (MUBUF word1 bit[23] ACC=0 -> VGPR v44, NOT a44):
0x3348: e0501000 80082c0b   buffer_load_dword v44, v11, s[32:35], 0 offen
; ... 12 subsequent MUBUF loads (0x3350..0x33fc), MFMAs, and ALU ops; ZERO s_waitcnt ...

; Epilogue LDS base computation overwrites v44 while 0x3348 is still in flight (vmcnt >= 13!):
0x350c: 2c880004            v_lshrrev_b32 v44, 4, v2          ; VMEM->VALU WAW race on v44!
0x3510: 0c0658ff 00000022   v_mul_i32_i24 v3, 34, v44         ; permanent LDS write base v3
0x3518: 2688048f            v_and_b32 v44, 15, v2             ; second VALU overwrite of v44!
0x351c: 0c5a5882            v_mul_i32_i24 v45, 2, v44
0x3520: 68065b03            v_add_u32 v3, vcc, v3, v45
0x3524: 2c880203            v_lshrrev_b32 v44, 1, v3
0x3528: 26880281            v_and_b32 v44, 1, v2
0x352c: 2e8a0584            v_lshlrev_b32 v45, 4, v44
0x3530: 68885b02            v_add_u32 v44, vcc, v2, v45
0x3534: 0c0858ff 00000022   v_mul_i32_i24 v4, 34, v44         ; permanent LDS read base v4

; Too late: s_waitcnt vmcnt(12) (draining 0x3348 as the 13th-newest VMEM op) is 6 instructions AFTER v3/v4!
0x354c: bf8c0f7c            s_waitcnt vmcnt(12)
```

### Hardware Behavior Note (Deterministic OOB `0`-Writeback Still Races on VGPR `v44`)

In `32x192`, `s[32:35]` has `NUM_RECORDS = s34 = 768` (`M_tile * 24 = 32 * 24`) while `v11 = 1024 + (tid & 63) * 16` (`1024..2044`) with `IDXEN = 0, OFFEN = 1`. Even though hardware range-checks `0x3348` as out-of-bounds on every lane, **GFX9/CDNA3 MUBUF out-of-bounds loads still asynchronously return `0x00000000` to the destination VGPR (`v44`) through the TA/TD return FIFO (`vmcnt`)** with **zero hardware VMEM→VALU hazard interlock**.

Under heavy HBM/L2/TA-TD contention or CWSR wave trap/resume between `0x3348` and `0x3534`, the delayed `0x00000000` writeback into `v44` clobbers `v2 >> 4` (nonzero for lanes `16..63`, `48/64` lanes) or `v2 & 15` (nonzero for `60/64` lanes), corrupting `v3` or `v4` across all 96 subsequent `ds_write_b64 -> ds_read_b32 -> global_atomic_pk_add_bf16` output atomic stores.

### Affected Kernels (88 `.co` files under `hsa/gfx942/`)

- **43** `192`-wide `g1u1` kernels in `hsa/gfx942/fmoe/gelu/` (`40` `*32x192.co` + `3` `*subGU_192.co`)
- **43** `192`-wide `g1u1` kernels in `hsa/gfx942/fmoe/silu/` (`40` `*32x192.co` + `3` `*subGU_192.co`)
- **2** `192`-wide `g1u1` kernels in `hsa/gfx942/` root (`fmoe_fp8_g1u1_multix_subGU_192.co`, `fmoe_int8_g1u1_multix_subGU_192.co`)

### Suggested Fix

1. Fix the `g1u1` epilogue scratch VGPR base formula for `N = 192` so epilogue temporaries start at `v45` (above the `v43..v44` activation load pair, matching `32x128`/`32x256`/`32x320`), **and**
2. Avoid emitting the dead out-of-bounds `v11` (`offset >= 1024 > 768`) MUBUF loads in `32x192`, saving unnecessary VMEM issue slots per tile.
````

---

## Issue 4 — Corrupted AMDHSA `.kd` `kernel_code_entry_byte_offset` (`0x2f80` Mid-Instruction Entry vs `0x2f00` `.text`) in 2 `fmoe` `16x128_*_pf3.co` Kernels

### Title
```text
[Bug][gfx942][fmoe] Hardcoded 0x1100 kernel_code_entry_byte_offset in 2 16x128_*_pf3.co .kd descriptors jumps into the middle of a 64-bit s_load_dword instruction at 0x2f80
```

### Body
````markdown
### Summary

Two precompiled `gfx942` fused-MoE HSACO binaries in `hsa/gfx942/fmoe/silu/` (commit `5bb98ce`) contain a corrupted AMDHSA Kernel Descriptor (`.kd`) `kernel_code_entry_byte_offset` (`kd + 0x10`):

- `hsa/gfx942/fmoe/silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_flat_pf3.co`
- `hsa/gfx942/fmoe/silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_emsort_16x128_pf3.co`

In both ELF binaries (which contain zero `.rela` or `DT_RELA` relocations), `.rodata` (`*.kd`) is placed at virtual address `0x1e80` while `.text` (`STT_FUNC`) starts at `0x2f00` (`0x2f00 - 0x1e80 = 0x1080`). However, `kernel_code_entry_byte_offset` at `kd + 0x10` is hardcoded to `0x1100` (`4352`), causing hardware CP/SPI dispatch (`kd_vaddr + kernel_code_entry_byte_offset = 0x1e80 + 0x1100 = 0x2f80`) to enter at **`0x2f80`** — **4 bytes into the middle of an 8-byte `s_load_dword` instruction (`0x2f7c..0x2f83`)** — while skipping all `128` bytes of prologue initialization (`0x2f00..0x2f7f`).

### ELF Section, Symbol & `.kd` Byte Proof

Comparing the normal sibling `fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_pf3.co` against the two broken binaries:

| Binary (`hsa/gfx942/fmoe/silu/`) | `.rodata` (`*.kd` `st_value`) | `.text` (`STT_FUNC` `st_value`) | `kd + 0x10` (`entry_byte_offset`) | Hardware Dispatch PC (`kd + delta`) |
| :--- | :--- | :--- | :--- | :--- |
| `..._16x128_pf3.co` (OK) | `0x11c0` | `0x2200` | `0x1040` | `0x2200` (`== STT_FUNC`) |
| **`..._16x128_flat_pf3.co` (BUG)** | **`0x1e80`** | **`0x2f00`** | **`0x1100`** | **`0x2f80` (`!= 0x2f00`)** |
| **`..._emsort_16x128_pf3.co` (BUG)** | **`0x1e80`** | **`0x2f00`** | **`0x1100`** | **`0x2f80` (`!= 0x2f00`)** |

In `..._emsort_16x128_pf3.co`, `.text` around `0x2f74..0x2f88` and the persistent worker back-edge at `0xc7a8` are:

```asm
; Persistent worker loop target label_0074 = 0x2f74 (inside skipped [0x2f00..0x2f7f] prologue!):
0x2f74: c0020e80 000001b0   s_load_dword s58, s[0:1], 0x1b0
0x2f7c: c0020e40 000001a0   s_load_dword s57, s[0:1], 0x1a0   ; <-- 0x2f80 is the upper 32-bit word 0x000001a0!
0x2f84: bf8cc07f            s_waitcnt lgkmcnt(0)
...
0xc7a8: bf84d9f2            s_cbranch_scc0 0x2f74             ; jumps back to 0x2f74 (< 0x2f80)
```

Similarly, in `..._16x128_flat_pf3.co`, `0x2f1c..0x2f7b` contains all `s_load_dwordx2` / `s_load_dword` kernarg pointer loads (`offsets 0x00..0xc0`), and `0x2f7c` is `c0020f40 000000d0` (`s_load_dword s61, s[0:1], 0xd0`), so dispatching at `0x2f80` executes `0x000000d0` as a VOP2 instruction with all kernarg base pointers uninitialized.

### Suggested Fix

Emit `.kd` via `.amdhsa_kernel <sym>` (so `llvm-mc` / `ld.lld` resolves `kernel_code_entry_byte_offset` via `R_AMDGPU_REL64` relative to `.rodata`), or recompute `STT_FUNC - kd_vaddr` (`0x1080`) whenever `.note` / `.dynsym` shifts `.rodata` to `0x1e80`.
````

---

## Issue 5 — Missing CDNA3 (`gfx942`) Software `s_nop` Wait States in Hand-Written Assembly Kernels (`allreduce_*`, `pa`, `mla`, `fmoe`, `i8gemm`)

### Title
```text
[Bug][gfx942] Missing software s_nop wait states for VALU->SGPR->VMEM (allreduce_*_N8192), VGPR->DPP & MFMA->VALU (pa/mla), M0->LDS DMA, and gfx942 VALU->SGPR->VALU hazards
```

### Body
````markdown
### Summary

Unlike `amdclang++` C++ HIP compilation (which runs LLVM's `GCNHazardRecognizer` pass), precompiled hand-written assembly `.co` kernels (and multi-instruction `asm volatile` blocks) in `hsa/gfx942/` (commit `5bb98ce`) are assembled directly with `llvm-mc`, which performs **no software `s_nop` hazard insertion**.

Auditing all `1,506` `hsa/gfx942/*.co` binaries against the **AMD Instinct MI300 / CDNA3 Shader ISA Reference Guide (§4.5, Software-Resolved Hazards)** and LLVM `GCNHazardRecognizer` (`SIDPGFX942FullSpeedModel`, `HasGFX940Insts = true`) identifies four concrete classes of missing `s_nop` wait states:

### 1. Critical: `VALU writes SGPR -> VMEM reads SGPR` (`2` Wait States Instead of Mandatory `5`) in 3 `allreduce_*_N8192.co` Kernels (`56` Sites)

Per CDNA3 ISA §4.5 and `GCNHazardRecognizer::checkVMEMHazards` (`VmemSgprWaitStates = 5` on all GFX9/CDNA targets), a VMEM instruction reading an `srsrc` / `soffset` SGPR written by a VALU instruction (`v_readlane_b32`) requires **5 wait states**.

In `hsa/gfx942/allreduce_layernorm_N8192.co` (16 sites), `hsa/gfx942/allreduce_rmsnorm_N8192.co` (16 sites), and `hsa/gfx942/allreduce_rmsnorm_qnt_N8192.co` (24 sites), `v_readlane_b32` writes the lower 32 bits of the 64-bit IPC peer buffer descriptor **`s8`** (`s[8:11]`), followed by only **2** SALU instructions before `buffer_store_dwordx4` reads `s[8:11]`:

```asm
; allreduce_layernorm_N8192.co @ 0x374c..0x3770 (repeated 16x; same pattern @ 0x3820..0x3844 in allreduce_rmsnorm_qnt_N8192.co):
0x374c: d2890009 000143eb   v_readlane_b32 s9, v235, 33                     ; VALU writes s9 (ptr hi)
0x3754: d2890008 000141eb   v_readlane_b32 s8, v235, 32                     ; VALU writes s8 (ptr lo)
0x375c: 8609ff09 0000ffff   s_and_b32 s9, s9, 0x0000ffff                    ; wait state #1
0x3764: 8709ff09 00040000   s_or_b32 s9, s9, 0x00040000                     ; wait state #2 (3 short of 5!)
0x376c: e07c1000 8002c4dc   buffer_store_dwordx4 v[196:199], v220, s[8:11], 0 offen ; reads stale s8!
```

**Fix**: Insert `s_nop 2` (+3 wait states, reaching 5 total) before `buffer_store_dwordx4`.

### 2. `VALU writes VGPR -> DPP reads VGPR` (`0` Wait States Instead of `2`) & `4-Pass XDL MFMA -> VALU` (`5` Wait States Instead of `7`) in `pa` / `mla` / `fmoe`

- **DPP Hazard (`DppVgprWaitStates = 2`, `119` kernels / `5,118` sites)**: e.g. in `hsa/gfx942/pa/pa_bf16_pertokenFp8_gqa10_1tg_4w_qlen4_msk1.co`:
  ```asm
  0x220c: 7fc002c1            v_mov_b32_e32 v224, -1.0
  0x2210: 7fc002fa ff0908e0   v_mov_b32_dpp v224, v224 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1 ; 0 wait states (needs s_nop 1)!
  ```
- **4-Pass XDL MFMA Hazard (`NumPasses + 3 = 7` wait states on `gfx942`, `150` kernels / `3,680` sites)**: On `gfx942`, `v_mfma_f32_16x16x32_fp8_fp8` (`Write4PassMAI`, `is_gfx940_xdl = 1`) requires **7 instruction wait states** (`GCNHazardRecognizer::GFX940_XDL_N_PassWriteVgprVALUMemExpReadWaitStates(4, false) = 7`, where each subsequent instruction other than `s_nop` counts as 1 instruction wait state in `SIInstrInfo::getNumWaitStates`). In `pa_bf16_pertokenFp8_gqa10_1tg_4w_qlen4_msk1.co` (`0x2da4 -> 0x2dd0`), only 5 instructions (4 MFMAs + 1 `s_waitcnt`) separate `v_mfma_f32_16x16x32_fp8_fp8 v[44:47], ...` from `v_or_b32_dpp v36, v44, v36`.

### 3. `SALU writes M0 -> VMEM LDS DMA` (`0` Wait States Instead of `1`, `1,198` Kernels / `22,504` Sites)

On GFX9/CDNA3 (`hasReadM0LdsDmaHazard() == true`, `ReadM0WaitStates = 1`), SALU writes to `m0` require **1 wait state** (`s_nop 0` or an independent instruction) before `buffer_load_dword ... lds`. Both hand-written ASM generators (`fmoe`, `pa`, `mla`, `bf16gemm`) and inline-ASM C++ kernels (e.g. `hsa/gfx942/i8gemm/I8gemm_bf16_perTokenI8_BpreShuffle_112x256.co` at `0x231c: s_mov_b32 m0, s44 -> 0x2320: buffer_load_dword v184, s[8:11], 0 offen lds`) issue `buffer_load_dword ... lds` at 0 wait states after writing `m0`.

### 4. `gfx942` Removed Hardware Interlock: `VALU writes SGPR/VCC -> VALU reads SGPR/VCC` (`0–1` Wait States Instead of `2`, `1,126` Kernels / `139,488` Sites)

Unlike `gfx90a` (MI250X), `gfx942` (MI300X, `HasGFX940Insts = true`, `hasVDecCoExecHazard() == true`) removed hardware interlocks when a VALU instruction writes an SGPR/VCC and a subsequent VALU instruction reads it, requiring **`VALUWriteSGPRVALUReadWaitstates = 2`**. Hand-written kernels ported from `gfx90a` omit these wait states, e.g.:
- `hsa/gfx942/topksoftmax/topksoftmax_12x128x4.co` (`0x1ef0 -> 0x1ef8`): `v_readlane_b32 s20, v4, 0` immediately followed (`0` wait states) by `v_mov_b32 v30, s20`.
- `hsa/gfx942/all_reduce.co` (`0x29d8 -> 0x29e0 -> 0x29e8`): `v_cmp_u_f32 s[92:93], v40, v40` -> 1 VALU (`v_add3_u32`) -> `v_cndmask_b32 v60, v56, v58, s[92:93]` (`1` wait state instead of `2`).
````
