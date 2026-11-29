# Upstream `ROCm/aiter` (`gfx942`) GitHub Issue Drafts

- **Target Repository**: `https://github.com/ROCm/aiter`
- **Audited Commit**: `5bb98ce` (`hsa/gfx942`, MI300X / CDNA3 precompiled HSACO corpus; verified unchanged on `main` through `b4d0133`)
- **Verification**: All five issues below survived independent byte-for-byte ELF/disassembly red-team verification against the `.co` binaries in `hsa/gfx942/`, official GPUOpen CDNA3 ISA XML (`amdgpu_isa_cdna3.xml`), Linux `amdgpu` `gc_9_4_3` register headers (`COMPUTE_PGM_LO`), and upstream LLVM `GCNHazardRecognizer.cpp` / `SIInstrInfo.cpp`.
- **Filing Status**: All 5 issues filed upstream on `ROCm/aiter`:
  1. **[#8890](https://github.com/ROCm/aiter/issues/8890)** — **Issue 1** (`fmha_v3_bwd` `dq_convert` missing `s_waitcnt lgkmcnt(0)` — 24 kernels, unconditional straight-line data race)
  2. **[#8891](https://github.com/ROCm/aiter/issues/8891)** — **Issue 2** (`fmha_v4_fwd` `256x64` sparse/SOL missing `s_waitcnt vmcnt(0)` on `0`-KV-block path & FP8 `0x80` `NaN` poisoning — 8 kernels)
  3. **[#8892](https://github.com/ROCm/aiter/issues/8892)** — **Issue 3** (`fmoe` `192`-wide `g1u1` off-by-one VGPR collision on `v44` — 88 kernels)
  4. **[#8893](https://github.com/ROCm/aiter/issues/8893)** — **Issue 5** (`gfx942` missing software `s_nop` wait states, led by `allreduce_*_N8192` `VALU -> SGPR -> VMEM`)
  5. **[#8894](https://github.com/ROCm/aiter/issues/8894)** — **Issue 4** *(ABI & Tooling Severity)* (`fmoe` `16x128_*_pf3.co` hardcoded `0x1100` `.kd` entry offset -> `0x2f80` AMDHSA 256B ABI violation, currently masked on silicon only by `COMPUTE_PGM_LO >> 8` low-byte truncation)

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

Instead, only `s_barrier` + `s_nop 1` + 5–6 scalar/vector ALU instructions (`7–8` instructions total) separate `ds_read_b32 v16/v17` (or `v18/v19`) from `buffer_store_dword`. Per the **AMD Instinct MI300 / CDNA3 Shader ISA Reference Guide**, hardware provides **no automatic VGPR dependency interlock** between asynchronous `DS` (`lgkmcnt`) loads and `VMEM` (`buffer_store_*`) consumers, and `s_barrier` synchronizes wavefront execution within a workgroup **without** draining in-flight `lgkmcnt` VGPR writebacks.

Moreover, every `ds_read_b32` in these stages exhibits a deterministic **2-way LDS bank conflict**, further extending `DS` read return latency across the 7–8 instruction window.

### Affected Kernels (24 `.co` files in `hsa/gfx942/fmha_v3_bwd/`)

Every combination of `{hd64, hd128, hd192} × {bf16_rtna, bf16_rtne, bf16_rtz, fp16} × {non-group, _group}`:
- `bwd_hd64_dq_convert_{bf16_rtna,bf16_rtne,bf16_rtz,fp16}{,_group}.co` (8 kernels; 4 stages/kernel = 8 unawaited stores each)
- `bwd_hd128_dq_convert_{bf16_rtna,bf16_rtne,bf16_rtz,fp16}{,_group}.co` (8 kernels; 8 stages/kernel = 16 unawaited stores each)
- `bwd_hd192_dq_convert_{bf16_rtna,bf16_rtne,bf16_rtz,fp16}{,_group}.co` (8 kernels; 12 stages/kernel = 24 unawaited stores each)

All 24 kernels are acyclic (`0` loops; `0` branches in the 12 non-group kernels, `1` early-exit tile guard in the 12 `_group` kernels; `.reqd_workgroup_size = [256, 1, 1]`, 4 wavefronts/workgroup).

### Disassembly Walkthrough (`bwd_hd128_dq_convert_bf16_rtna.co`, Stage 1)

Prior to Stage 1, `0x231c: bf8c0000` (`s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)`) drains the `dq_acc` `buffer_load_dwordx4` loads, fp32-to-bf16 rounding packs results into `v16` and `v17`, and each wave transposes within its own disjoint 1 KB LDS region (`s25 = (tid_x >> 6) * 1024`, added into `v20`/`v21`):

```asm
; Write packed bf16 pairs to per-wave LDS region:
0x23bc: d81a0000 00001014   ds_write_b32 v20, v16
0x23c4: d81a0000 00001115   ds_write_b32 v21, v17
0x23cc: bf8a0000            s_barrier

; ... 11 VALU ops (0x23d0..0x2404) computing transposed read addresses v20, v21 ...
; Issue transposed LDS loads back into v16, v17 (2-way LDS bank conflict):
0x2408: d86c0000 10000014   ds_read_b32 v16, v20          ; lgkmcnt = 1 (writes v16)
0x2410: d86c0000 11000015   ds_read_b32 v17, v21          ; lgkmcnt = 2 (writes v17)

; BUG: s_barrier + s_nop 1 + 5 ALU ops do NOT wait on lgkmcnt!
0x2418: bf8a0000            s_barrier                     ; does NOT drain lgkmcnt
0x241c: bf800001            s_nop 1
0x2420: 9219800b            s_mul_i32 s25, s11, 0
0x2424: 8e198219            s_lshl_b32 s25, s25, 2
0x2428: 8e1a8780            s_lshl_b32 s26, 0, 7
0x242c: 680e0c19            v_add_u32 v7, s25, v6
0x2430: 680e0e1a            v_add_u32 v7, s26, v7

; Global stores read v16 and v17 while lgkmcnt >= 2 (v16, v17 still in flight!):
0x2434: e0701000 80041007   buffer_store_dword v16, v7, s[16:19], 0 offen
0x243c: 680e0e0b            v_add_u32 v7, s11, v7
0x2440: e0701000 80041107   buffer_store_dword v17, v7, s[16:19], 0 offen

; ... Stage 2 buffer_load_dwordx4 setup (0x2448..0x2468) ...
; Too late: s_waitcnt only appears AFTER buffer_store_dword has already sampled v16/v17!
0x2470: bf8c0000            s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
```

Identical unawaited `ds_read_b32 -> buffer_store_dword` windows repeat across all 8 stages:
- Stage 1 (`v16/v17`): `0x2408/0x2410 -> 0x2434/0x2440`
- Stage 2 (`v18/v19`): `0x255c/0x2564 -> 0x258c/0x2598`
- Stage 3 (`v16/v17`): `0x26ac/0x26b4 -> 0x26d8/0x26e4`
- Stage 4 (`v18/v19`): `0x2800/0x2808 -> 0x2830/0x283c`
- Stage 5 (`v16/v17`): `0x2950/0x2958 -> 0x297c/0x2988`
- Stage 6 (`v18/v19`): `0x2aa4/0x2aac -> 0x2ad4/0x2ae0`
- Stage 7 (`v16/v17`): `0x2bf4/0x2bfc -> 0x2c20/0x2c2c`
- Stage 8 (`v18/v19`): `0x2d48/0x2d50 -> 0x2d78/0x2d84` (with `s_waitcnt` at `0x2d90` *after* both stores)

### Data-Corruption Impact

With intra-wave lane `tid = tid_x & 63`, `ds_write_b32` writes per-lane offsets `s25 + 4*tid` (`v16`) and `s25 + 256 + 4*tid` (`v17`), while `ds_read_b32` reads `s25 + 256*((tid>>4)&1) + 128*(tid>>5) + 4*(tid&15)` (`v16`) and `+ 64` (`v17`). For each `ds_read_b32`, `32/64` lanes read cross-lane transposed values (`64/64` lanes swap at least one of `(v16, v17)`); if `buffer_store_dword` samples `v16`/`v17` before `ds_read_b32` commits, pre-transpose `dQ` elements are written to global HBM.

*(Note: because `s25 = (tid_x >> 6) * 1024` partitions LDS strictly per wavefront, `s_waitcnt lgkmcnt(0)` is also needed between `ds_write_b32` (`0x23c4`) and `ds_read_b32` (`0x2408`), whereas the two `s_barrier` instructions at `0x23cc` and `0x2418` are redundant for cross-wave synchronization.)*

### Suggested Fix

Insert `s_waitcnt lgkmcnt(0)` before `ds_read_b32` (after `ds_write_b32`) and between `ds_read_b32` (`0x2410`) and `buffer_store_dword` (`0x2434`) in every stage across the `dq_convert` generator/templates (and optionally remove the redundant intra-wave `s_barrier`s).

*Found via static abstract-scoreboard CFG verification over `hsa/gfx942/*.co` with [OpLean](https://github.com/Vvauted/OpLean) (Lean 4).*
````

---

## Issue 2 — `fmha_v4_fwd` `256x64` Sparse / SOL `label_anti_drain0_shared` Unawaited VMEM Race & `NaN` Poisoning (8 Kernels)

### Title
```text
[Bug][gfx942][fmha_v4_fwd] Missing vmcnt(0) on 0-KV-block path into label_anti_drain0_shared causes VMEM RAW/WAW hazard and FP8 NaN poisoning in all 8 256x64 sparse/SOL kernels
```

### Body
````markdown
### Summary

In all **8 `256x64`** sparse and SOL FlashAttention v4 forward kernels under `hsa/gfx942/fmha_v4_fwd/MI300/` (commit `5bb98ce`), when total `s_kv_seq_len > 0` (`s7 > 0`) and a query tile encounters **0 active KV blocks** (`s78 == 0`, e.g., an empty sparse LUT row `lut_count[tile] == 0` or `0` remaining active SOL blocks), control branches directly from the prologue into the shared `label_anti_drain0_shared` tail after draining only the 4 older LDS loads (`s_waitcnt vmcnt(4)` or `s_waitcnt vmcnt(8)`) instead of `s_waitcnt vmcnt(0)`.

Specifically:
- In the **2** `bf16fp8` kernels (`fwd_hd128_bf16fp8_{sparse,sol}_256x64.co`), the prologue issues **8** `buffer_load_dword` ops (`4` LDS + `4` VGPR into `v196..v199`) and executes `s_waitcnt vmcnt(4)`, leaving **4 VGPR loads in flight**.
- In the **6** `bf16`, `fp8`, and `i8fp8` kernels (`fwd_hd128_{bf16,fp8,i8fp8}_{sparse,sol}_256x64.co`), the prologue issues **12** `buffer_load_dword` ops (`4` LDS + `8` VGPR into `v196..v199, v204..v207` or `v212..v215, v220..v223`) and executes `s_waitcnt vmcnt(8)`, leaving **8 VGPR loads in flight**.

In all 8 kernels, `label_anti_drain0_shared` immediately reads and overwrites those in-flight, previously uninitialized VGPRs with `v_perm_b32`. Even when attention scores `P` are masked to `0.0`, this is **not** benign: in the 6 FP8 variants on MI300X (`gfx942`, `E4M3FNUZ` / `E5M2FNUZ`), uninitialized physical VGPRs left behind by prior waves frequently contain IEEE-754 `-0.0f` (`0x80000000`) or `-1.0f` (`0xbf800000`), whose `0x80` byte is the exact **`E4M3FNUZ` / `E5M2FNUZ` `NaN` encoding** (`0.0 * NaN = NaN` in `v_mfma_f32_32x32x16_fp8_fp8`), and any BF16 `NaN` residue likewise poisons `v_mfma_f32_32x32x8_bf16` in the 2 `bf16` variants.

### Affected Kernels (8 `.co` files in `hsa/gfx942/fmha_v4_fwd/MI300/`)

- `fwd_hd128_bf16_sparse_256x64.co`
- `fwd_hd128_bf16_sol_256x64.co`
- `fwd_hd128_bf16fp8_sparse_256x64.co`
- `fwd_hd128_bf16fp8_sol_256x64.co`
- `fwd_hd128_fp8_sparse_256x64.co`
- `fwd_hd128_fp8_sol_256x64.co`
- `fwd_hd128_i8fp8_sparse_256x64.co`
- `fwd_hd128_i8fp8_sol_256x64.co`

*(Note: The 4 dense siblings `fwd_hd128_{bf16,bf16fp8,fp8,i8fp8}.co` share the same `label_anti_drain0_shared` template, but compute `s38 = s7 + 32` after an early exit on `s7 <= 0` (`s_kv_seq_len <= 0`), making the `0`-iteration bypass dynamically unreachable in the dense variants. In the 8 `_sparse_` and `_sol_` `256x64` variants, `s38` is computed from per-tile `s78` while the early exit at `0x3cf8` only checks `s7 <= 0`, so `s7 > 0 && s78 == 0` is dynamically reachable.)*

### Reachability & Disassembly Walkthrough (`fwd_hd128_bf16fp8_sparse_256x64.co`)

1. **Prologue explicitly supports `s78 == 0` while `s7 > 0`**:
   - At `0x37b0..0x37cc`, the prologue loads per-tile `s78 = lut_count[tile]` (`0x37b0: c00013a5 00000059 s_load_dword s78, s[74:75], s89`) and explicitly guards LUT pointer indexing for `s78 == 0` (`0x37c8: bf07804e s_cmp_lg_u32 s78, 0` -> `0x37cc: 85298029 s_cselect_b32 s41, s41, 0`).
   - At `0x3a98..0x3aa8`, loop bound `s38 = (s78 << 6) + 32 = 32` (`0x3a98: 8e26864e`, `0x3aa4: 812626a0`) and counter `s39 = 0` (`0x3aa8: bea70080`).
   - Early-exit guard at `0x3cf8: bf0b8007` checks `s_cmp_le_u32 s7, 0` (`s_kv_seq_len <= 0`), **not** `s78 == 0`.
2. **Prologue issues 8 `buffer_load_dword` ops (`4` LDS + `4` VGPR into `v196..v199`)**:
   - `0x3ed8..0x3f38`: 4× `buffer_load_dword v0, v4..v7, s[12:15], s60 offen lds` (`vmcnt` entries `#0..#3`, oldest).
   - `0x3f58..0x3fa0`: 4× `buffer_load_dword v196..v199, v8..v11, s[16:19], s35 offen` (`vmcnt` entries `#4..#7`, newest; `v196..v199` have zero prior writes).
3. **Counter advances and `s_waitcnt vmcnt(4)` branches to `label_anti_drain0_shared`**:
   ```asm
   0x43f4: b7270020            s_addk_i32 s39, 0x20          ; s39 = 32
   ...
   0x4408: bf8c0f74            s_waitcnt vmcnt(4)            ; drains #0..#3 ONLY; v196..v199 (#4..#7) remain in flight!
   0x440c: bf8a0000            s_barrier
   0x4410: bf042627            s_cmp_lt_i32 s39, s38         ; 32 < 32 -> SCC = 0 (when s78 == 0)
   0x4414: bf840a37            s_cbranch_scc0 0x6cf4         ; jumps to label_anti_drain0_shared!
   ```
4. **`label_anti_drain0_shared` (`0x6cf4`) immediately reads & overwrites `v196..v199` without waiting**:
   ```asm
   0x6cf4: d1ed0010 017b89c5   v_perm_b32 v16, v197, v196, s94   ; RAW hazard on in-flight/uninitialized v196, v197
   0x6cfc: d1ed0011 017f89c5   v_perm_b32 v17, v197, v196, s95
   0x6d04: d1ed0012 017b8dc7   v_perm_b32 v18, v199, v198, s94   ; RAW hazard on in-flight/uninitialized v198, v199
   0x6d0c: d1ed0013 017f8dc7   v_perm_b32 v19, v199, v198, s95
   0x6d14: d1ed00c4 00ca2112   v_perm_b32 v196, v18, v16, s50    ; VMEM->VALU WAW race on v196!
   0x6d1c: d1ed00c5 00c62112   v_perm_b32 v197, v18, v16, s49    ; VMEM->VALU WAW race on v197!
   0x6d24: d1ed00c6 00ca2313   v_perm_b32 v198, v19, v17, s50    ; VMEM->VALU WAW race on v198!
   0x6d2c: d1ed00c7 00c62313   v_perm_b32 v199, v19, v17, s49    ; VMEM->VALU WAW race on v199!
   ```
   `v196..v199` are then written to V-tile LDS via 4× `ds_write_b32` (`0x6d34..0x6d4c`) and fed into 8× `v_mfma_f32_32x32x16_fp8_fp8` (`0x6d80..0x6e3c`) before jumping (`0x6e44: s_branch 0x77c0`) to the global store epilogue.

### Suggested Fix

Either:
1. Add an early-exit / zero-output fast path when `s78 == 0` in the `256x64` `_sparse_` and `_sol_` variants before issuing speculative KV tile loads, **or**
2. Emit `s_waitcnt vmcnt(0)` on the `s78 == 0` bypass path before entering `label_anti_drain0_shared` (and zero-initialize the V-tile VGPRs so stale `0x80` FP8 `NaN` bytes cannot enter MFMA).

*Found via static abstract-scoreboard CFG verification over `hsa/gfx942/*.co` with [OpLean](https://github.com/Vvauted/OpLean) (Lean 4).*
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

**88** `192`-wide `g1u1` fused-MoE (`fmoe`) precompiled kernels under `hsa/gfx942/` (commit `5bb98ce`: `80` `*g1u1*32x192.co` + `8` `*g1u1*subGU_192*.co` across `fmoe/gelu/`, `fmoe/silu/`, and root `multix`) contain an off-by-one VGPR allocation collision on **`v44`**:

1. An asynchronous `buffer_load_dword v44, v11, s[32:35], 0 offen` (`0x3348`) issues a VMEM load targeting VGPR `v44`, followed by `22` additional MUBUF loads (`0x3350..0x343c`).
2. Before the next `s_waitcnt vmcnt(12)` (`0x354c`, `98` instructions after `0x3348`, straight-line code with `0` branches and `0` `EXEC` mask changes), address setup at `0x350c..0x3534` overwrites **`v44`** (`v_lshrrev_b32 v44, 4, v0`, `v_and_b32 v44, 15, v0`, `v_lshrrev_b32 v44, 1, v0`) while `vmcnt >= 23` to compute permanent LDS swizzle base offsets **`v3`** and **`v4`**, which are reused across **`96` static epilogue LDS instructions** (`32` `ds_write_b64` + `64` `ds_read_b32`) feeding **`64` static `global_atomic_pk_add_bf16`** output stores.

### Cross-Tile Comparison Proving Off-by-One Allocation Bug at `N = 192`

Comparing sibling `fmoe_bf16_pertokenFp8_g1u1_gelu_1tg_32x{128,192,256,320}.co` binaries shows that the scratch VGPR base advanced above the activation load bank for `128`, `256`, and `320`, but failed to advance between `128` and `192` when the activation load bank grew by 1 VGPR:

| Tile Width | Final Activation `buffer_load_dword` VGPRs | Scratch VGPR (`v_lshrrev_b32` / `v_and_b32`) | Status |
| :--- | :--- | :--- | :--- |
| `32x128` | `v42`, `v43` (`0x333c`, `0x3344`) | `v44` (`0x34a8`) | Disjoint (`43 < 44`) |
| **`32x192` / `subGU_192`** | `v43`, **`v44`** (`0x3340`, `0x3348`) | **`v44`** (`0x350c`) | **COLLISION (`v44 == v44`)** |
| `32x256` | `v44`, `v45` (`0x3344`, `0x334c`) | `v46` (`0x3570`) | Disjoint (`45 < 46`) |
| `32x320` | `v47`, `v48` (`0x3348`, `0x3350`) | `v50` (`0x35d4`) | Disjoint (`48 < 50`) |

### Disassembly Walkthrough (`fmoe/gelu/fmoe_bf16_pertokenFp8_g1u1_gelu_1tg_32x192.co`)

```asm
; Async VMEM load targeting VGPR v44 (MUBUF word1 bit[23] ACC=0 -> VGPR v44, NOT a44):
0x3348: e0501000 80082c0b   buffer_load_dword v44, v11, s[32:35], 0 offen
; ... 22 subsequent MUBUF loads (0x3350..0x343c: 2 VGPR + 8 LDS + 12 AGPR dwordx4)
;     and v_mov_b32 zero-inits (0x344c..0x3508); ZERO s_waitcnt ...

; Permanent LDS swizzle base setup overwrites v44 while 0x3348 is still in flight (vmcnt >= 23!):
0x350c: 20580084            v_lshrrev_b32 v44, 4, v0          ; VMEM->VALU WAW race on v44!
0x3510: 0c0658a2            v_mul_i32_i24 v3, 34, v44         ; permanent LDS write base v3
0x3514: 2658008f            v_and_b32 v44, 15, v0             ; second VALU overwrite of v44!
0x3518: 0c5a5882            v_mul_i32_i24 v45, 2, v44
0x351c: 6806072d            v_add_u32 v3, v45, v3
0x3520: 923cff07 00000088   s_mul_i32 s60, s7, 0x88
0x3528: 6806063c            v_add_u32 v3, s60, v3
0x352c: 24060682            v_lshlrev_b32 v3, 2, v3
0x3530: 20580081            v_lshrrev_b32 v44, 1, v0          ; third VALU overwrite of v44!
0x3534: 0c0858a2            v_mul_i32_i24 v4, 34, v44         ; permanent LDS read base v4
0x3538: 265a0081            v_and_b32 v45, 1, v0
0x353c: 6808092d            v_add_u32 v4, v45, v4
0x3540: 923c8207            s_mul_i32 s60, s7, 2
0x3544: 6808083c            v_add_u32 v4, s60, v4
0x3548: 24080882            v_lshlrev_b32 v4, 2, v4

; Too late: s_waitcnt vmcnt(12) (draining 0x3348 as the 23rd-newest VMEM op) is AFTER v3/v4!
0x354c: bf8c0f7c            s_waitcnt vmcnt(12)
```

### Hardware Behavior Note (Deterministic OOB `0`-Writeback Still Races on VGPR `v44`)

In `32x192`, `s[32:35]` has `NUM_RECORDS = s34 = 768` (`0x2e50: s_mov_b32 s34, 0x300`) while `v11 = 1024 + v10` spans `1024..2044` across the 256-thread workgroup (`IDXEN = 0, OFFEN = 1`). Even though hardware range-checks `0x3348` as out-of-bounds on every lane, **GFX9/CDNA3 MUBUF out-of-bounds loads still asynchronously return `0x00000000` to the destination VGPR (`v44`) through the TA/TD return FIFO (`vmcnt`)** with **zero hardware VMEM→VALU hazard interlock**.

Under heavy HBM/L2/TA-TD contention or CWSR wave trap/resume between `0x3348` and `0x3534`, a delayed `0x00000000` writeback into `v44` clobbers `v0 >> 4` (nonzero on `48/64` lanes), `v0 & 15` (nonzero on `60/64` lanes), or `v0 >> 1` (nonzero on `62/64` lanes), permanently corrupting `v3` or `v4` across the GEMM2 epilogue `ds_write_b64 -> ds_read_b32 -> global_atomic_pk_add_bf16` reductions.

### Affected Kernels (88 `.co` files under `hsa/gfx942/`)

- **43** kernels in `hsa/gfx942/fmoe/gelu/` (`40` `*g1u1*32x192.co` + `3` `*g1u1*subGU_192*.co`)
- **43** kernels in `hsa/gfx942/fmoe/silu/` (`40` `*g1u1*32x192.co` + `3` `*g1u1*subGU_192*.co`)
- **2** kernels in `hsa/gfx942/` root (`fmoe_fp8_g1u1_multix_subGU_192.co`, `fmoe_int8_g1u1_multix_subGU_192.co`)

### Suggested Fix

1. Fix the `g1u1` scratch VGPR base formula for `N = 192` so `v3`/`v4` setup temporaries start at `v45` (above the `v43..v44` activation load pair, matching `32x128`/`32x256`/`32x320`), **and**
2. Avoid emitting the dead out-of-bounds `v11` (`offset >= 1024 > 768`) MUBUF loads in `32x192`, saving unnecessary VMEM issue slots per tile.

*Found via static abstract-scoreboard CFG verification over `hsa/gfx942/*.co` with [OpLean](https://github.com/Vvauted/OpLean) (Lean 4).*
````

---

## Issue 4 — Malformed AMDHSA `.kd` `kernel_code_entry_byte_offset` (`0x1100` vs `0x1080`, Nominal `0x2f80` Entry) in 2 `fmoe` `16x128_*_pf3.co` Kernels

### Title
```text
[Bug][gfx942][fmoe] Hardcoded 0x1100 kernel_code_entry_byte_offset in 2 16x128_*_pf3.co .kd descriptors violates AMDHSA 256B entry alignment (0x2f80 vs 0x2f00 .text)
```

### Body
````markdown
### Summary

Two precompiled `gfx942` fused-MoE HSACO binaries in `hsa/gfx942/fmoe/silu/` (commit `5bb98ce`, active in `fmoe_bf16_blockscaleFp8_g1u1_silu.csv` and `a8w8_blockscale_tuned_fmoe_glm5_1.csv`) contain a malformed AMDHSA Kernel Descriptor (`.kd`) `kernel_code_entry_byte_offset` (`kd + 0x10`):

- `hsa/gfx942/fmoe/silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_flat_pf3.co`
- `hsa/gfx942/fmoe/silu/fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_emsort_16x128_pf3.co`

In both ELF64 binaries (`0` `.rela` sections and `0` `DT_RELA` dynamic tags), `.rodata` (`*.kd`) is placed at virtual address `0x1e80` while `.text` (`STT_FUNC`) starts at `0x2f00` (`0x2f00 - 0x1e80 = 0x1080`). However, `kernel_code_entry_byte_offset` at `kd + 0x10` is hardcoded to `0x1100` (`4352`), making the nominal AMDHSA entry address `kd_vaddr + kernel_code_entry_byte_offset = 0x1e80 + 0x1100 = 0x2f80` — **violating the AMDHSA 256-byte entry alignment specification** and pointing **4 bytes into the middle of an 8-byte `s_load_dword` instruction (`0x2f7c..0x2f83`)**.

### ELF Section, Symbol & `.kd` Byte Proof

Comparing the normal sibling `fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_pf3.co` against the two malformed binaries:

| Binary (`hsa/gfx942/fmoe/silu/`) | `.rodata` (`*.kd` `st_value`) | `.text` (`STT_FUNC` `st_value`) | `kd + 0x10` (`entry_byte_offset`) | Nominal Entry (`kd + delta`) |
| :--- | :--- | :--- | :--- | :--- |
| `..._16x128_pf3.co` (OK) | `0x11c0` | `0x2200` | `0x1040` | `0x2200` (`== STT_FUNC`, 256B-aligned) |
| **`..._16x128_flat_pf3.co` (BUG)** | **`0x1e80`** | **`0x2f00`** | **`0x1100`** | **`0x2f80` (`!= 0x2f00`, `% 256 == 128`)** |
| **`..._emsort_16x128_pf3.co` (BUG)** | **`0x1e80`** | **`0x2f00`** | **`0x1100`** | **`0x2f80` (`!= 0x2f00`, `% 256 == 128`)** |

In `..._emsort_16x128_pf3.co`, `.text` around `0x2f74..0x2f88` and the persistent worker back-edge at `0xc7a8` are:

```asm
0x2f74: c0020e80 000001b0   s_load_dword s58, s[0:1], 0x1b0   ; label_0074 persistent loop target
0x2f7c: c0020e40 000001a0   s_load_dword s57, s[0:1], 0x1a0   ; <-- 0x2f80 is the upper 32-bit word 0x000001a0!
0x2f84: bf8cc07f            s_waitcnt lgkmcnt(0)
...
0xc7a8: bf84d9f2            s_cbranch_scc0 0x2f74
```

### Why Current Silicon Masks It — and Why It Is a Build/Tooling Landmine

1. **Accidental masking via `COMPUTE_PGM_LO >> 8`**: On `gc_9_4_3` (`gfx942`), hardware `COMPUTE_PGM_LO` / `COMPUTE_PGM_HI` stores only bits `[47:8]` of the entry VA (`pgm_va >> 8`). Because `PT_LOAD` is `0x1000` page-aligned and `.rodata` happened to land at `0x1e80` (`low8 = 0x80`), `(base + 0x1e80 + 0x1100) >> 8 = (base + 0x2f80) >> 8 == (base + 0x2f00) >> 8`, silently truncating the `+0x80` error back to `0x2f00`.
2. **128-byte carry cliff into `0x3000`**: If `.note` / `.dynstr` grows by just `128` bytes in a future rebuild so `.rodata` shifts from `0x1e80` to `0x1f00` while `.text` stays at `0x2f00` (or `low8 + offset_err >= 0x100`), `(base + 0x1f00 + 0x1100) >> 8 = (base + 0x3000) >> 8`, which **carries into bit 8** and causes hardware SQ to enter at `0x3000` — skipping the first 256 bytes of `.text` (all kernarg loads) on real silicon.
3. **Debugger / profiler / verifier breakage**: Any host tool (`ROCgdb`, `amd-dbgapi`, binary analyzers) resolving `&kd + kernel_code_entry_byte_offset` per the AMDHSA ABI specification decodes `0x2f80` mid-instruction.

### Suggested Fix

Emit `.kd` via `.amdhsa_kernel <sym>` so `llvm-mc` / `ld.lld` resolves `KernelCodeSymbol@REL64 - KernelDescriptorSymbol` statically at link time rather than hardcoding `0x1100`.

*Found via zero-TCB ELF/machine-word CFG verification over `hsa/gfx942/*.co` with [OpLean](https://github.com/Vvauted/OpLean) (Lean 4).*
````

---

## Issue 5 — Missing CDNA3 (`gfx942`) Software `s_nop` Wait States in Hand-Written Assembly Kernels (`allreduce_*`, `pa`, `mla`, `fmoe`, `i8gemm`)

### Title
```text
[Bug][gfx942] Missing software s_nop wait states for VALU->SGPR->VMEM (allreduce_*_N8192), VGPR->DPP & MFMA->VALU (pa/mla/flatmm), M0->LDS DMA, and gfx942 VALU->SGPR->VALU hazards
```

### Body
````markdown
### Summary

Unlike `amdclang++` C++ HIP compilation (which runs LLVM's `GCNHazardRecognizer` pass), precompiled hand-written assembly `.co` kernels (and multi-instruction `asm volatile` blocks) in `hsa/gfx942/` (commit `5bb98ce`) are assembled directly with `llvm-mc`, which performs **no software `s_nop` hazard insertion**.

Auditing all `1,506` `hsa/gfx942/*.co` binaries against the **AMD Instinct MI300 / CDNA3 Shader ISA Reference Guide (§4.5 / Ch. 7, Manually Inserted Wait States)** and LLVM `GCNHazardRecognizer` (`SIDPGFX942FullSpeedModel`, `HasGFX940Insts = true`) identifies four concrete classes of missing `s_nop` wait states:

### 1. Critical: `VALU writes SGPR -> VMEM reads SGPR` (`2` Wait States Instead of Mandatory `5`) in 3 `allreduce_*_N8192.co` Kernels (`56` Sites)

Per CDNA3 ISA §4.5 Table 11 (*"VALU writes SGPR -> VMEM reads that SGPR: 5"*) and `GCNHazardRecognizer::checkVMEMHazards` (`VmemSgprWaitStates = 5`), a VMEM instruction reading an `srsrc` / `soffset` SGPR written by a VALU instruction (`v_readlane_b32`) requires **5 wait states** (and SALU ops on other SGPRs do not mitigate the pending VALU write to `s8`).

In `hsa/gfx942/allreduce_layernorm_N8192.co` (16 sites), `hsa/gfx942/allreduce_rmsnorm_N8192.co` (16 sites), and `hsa/gfx942/allreduce_rmsnorm_qnt_N8192.co` (24 sites), `v_readlane_b32` writes the lower 32 bits of the IPC peer buffer descriptor **`s8`** (`s[8:11]`), followed by only **2** SALU instructions modifying `s9` before `buffer_store_dwordx4` reads `s[8:11]`:

```asm
; allreduce_layernorm_N8192.co & allreduce_rmsnorm_N8192.co @ 0x374c..0x3770 (16x each; @ 0x3820..0x3844 in allreduce_rmsnorm_qnt_N8192.co, 24x):
0x374c: d2890009 000143eb   v_readlane_b32 s9, v235, 33                     ; VALU writes s9 (ptr hi)
0x3754: d2890008 000141eb   v_readlane_b32 s8, v235, 32                     ; VALU writes s8 (ptr lo)
0x375c: 8609ff09 0000ffff   s_and_b32 s9, s9, 0x0000ffff                    ; wait state #1
0x3764: 8709ff09 00040000   s_or_b32 s9, s9, 0x00040000                     ; wait state #2 (3 short of 5!)
0x376c: e07c1000 8002c4dc   buffer_store_dwordx4 v[196:199], v220, s[8:11], 0 offen ; reads stale s8!
```

**Fix**: Insert `s_nop 2` (+3 wait states, reaching 5 total) before `buffer_store_dwordx4`.

### 2. `VALU writes VGPR -> DPP reads VGPR` (`0` Wait States Instead of `2`) & `4/8-Pass XDL MFMA -> VALU` (`5` Wait States Instead of `7` / `11`)

- **DPP Hazard (`DppVgprWaitStates = 2`, `119` kernels / `5,118` sites)**: e.g. in `hsa/gfx942/pa/pa_bf16_pertokenFp8_gqa10_1tg_4w_qlen4_msk1.co`:
  ```asm
  0x220c: 7fc002c1            v_mov_b32_e32 v224, -1.0
  0x2210: 7fc002fa ff0908e0   v_mov_b32_dpp v224, v224 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1 ; 0 wait states (needs s_nop 1)!
  ```
- **4/8-Pass XDL MFMA -> VALU Hazard (`NumPasses + 3 = 7` / `11` wait states on `gfx942`; `150` kernels / `3,680` sites under LLVM `SIInstrInfo::getNumWaitStates`, of which `113` kernels / `2,758` sites remain genuine hardware hazards even counting `P`-pass MFMA issue intervals as `P` cycles)**:
  - In `hsa/gfx942/pa/pa_bf16_pertokenFp8_gqa10_1tg_4w_qlen4_msk1.co` (`0x2dc4 -> 0x2df0`, **0 intervening MFMAs**): `0x2dc4: d3f30030 1cc22d36 v_mfma_f32_16x16x32_fp8_fp8 v[48:51], a[54:55], a[22:23], v[48:51]` is separated by only **5 wait states** (`1` `s_waitcnt vmcnt(16)` + `4` `v_or_b32_dpp` on `v36..v39`) from `0x2df0: 285050fa ff091830 v_or_b32_dpp v40, v48, v40 ...` (needs **7** wait states).
  - In `hsa/gfx942/flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32.co` (`0x2380 -> 0x2398`, **0 `s_waitcnt`**):
    ```asm
    0x2380: d3f30038 1ce28d06   v_mfma_f32_16x16x32_fp8_fp8 v[56:59], a[6:7], a[70:71], v[56:59] ; writes v[56:59]
    0x2388: d3f3003c 1a028108   v_mfma_f32_16x16x32_fp8_fp8 v[60:63], a[8:9], a[64:65], 0        ; +4 HW cycles (1 LLVM)
    0x2390: e05c1400 80851404   buffer_load_dwordx4 a[20:23], v4, s[20:23], 0 offen offset:1024  ; +1 HW cycle  (1 LLVM)
    0x2398: 7681c138            v_fmac_f32_e32 v64, v56, v224                                    ; 5 HW wait states < 7!
    ```

### 3. `SALU writes M0 -> VMEM LDS DMA` (`0` Wait States Instead of `1`, `1,198` Kernels / `22,504` Sites)

On GFX9/CDNA3 (`GCNSubtarget::hasReadM0LdsDmaHazard() == true`, `ReadM0WaitStates = 1`), SALU writes to `m0` require **1 wait state** (`s_nop 0` or an independent instruction) before `MUBUF` / `FLAT` `lds=1` DMA loads. Both hand-written ASM generators (`fmoe`, `pa`, `mla`, `bf16gemm`) and multi-instruction `asm volatile` blocks in C++ HIP kernels (e.g. `hsa/gfx942/i8gemm/I8gemm_bf16_perTokenI8_BpreShuffle_112x256.co` at `0x231c: befc002c s_mov_b32 m0, s44` -> `0x2320: e0511000 800200b8 buffer_load_dword v184, s[8:11], 0 offen lds`) issue `buffer_load_dword ... lds` at 0 wait states after writing `m0`.

### 4. `gfx942` Removed Hardware Interlock: `VALU writes SGPR/VCC -> VALU reads SGPR/VCC` (`0–1` Wait States Instead of `2`, `1,126` Kernels / `139,488` Sites)

Unlike `gfx90a` (MI250X), `gfx942` (MI300X, `HasGFX940Insts = true`, `hasVDecCoExecHazard() == true`) removed hardware interlocks when a VALU instruction writes an SGPR/VCC and a subsequent VALU instruction reads it, requiring **`VALUWriteSGPRVALUReadWaitstates = 2`**. Hand-written kernels ported from `gfx90a` omit these wait states, e.g.:
- `hsa/gfx942/topksoftmax/topksoftmax_12x128x4.co` (`0x1ef0 -> 0x1ef8`): `0x1ef0: d2890014 00017f04` (`v_readlane_b32 s20, v4, 63`) immediately followed (`0` wait states) by `0x1ef8: 7e3c0214` (`v_mov_b32_e32 v30, s20`).
- `hsa/gfx942/all_reduce.co` (`0x29d8 -> 0x29e0 -> 0x29e8`): `0x29d8: d048005c 00025128` (`v_cmp_u_f32_e64 s[92:93], v40, v40`) -> 1 VALU (`0x29e0: v_add3_u32 v56, v40, v59, 1`) -> `0x29e8: d100003c 01727538` (`v_cndmask_b32_e64 v60, v56, v58, s[92:93]`, `1` wait state instead of `2`).

*Found via static synchronous pipeline hazard verification over `hsa/gfx942/*.co` with [OpLean](https://github.com/Vvauted/OpLean) (Lean 4).*
````
