# OpLean

**Formal verification of GPU operators and machine-code binaries in pure Lean 4 — zero `sorry`, zero `native_decide`, zero external SMT solvers.**

To saturate modern accelerators (AMD MI300X `gfx942`, RDNA3 `gfx1100`, NVIDIA Hopper `sm_90a`), production LLM operators — FlashAttention v3/v4, Fused MoE, PagedAttention, MLA, AllReduce — increasingly bypass C++ compilers and ship hand-scheduled assembly or precompiled ELF `.co` binaries. On these architectures, **hardware provides no automatic hazard interlocks** for asynchronous memory FIFOs (`s_waitcnt` / `mbarrier`) or cross-pipeline register reads (`s_nop`). A missing wait state does not trap; under HBM contention or boundary tile shapes, it silently corrupts tensors or poisons outputs with `NaN`.

**OpLean** brings machine-checked mathematical guarantees directly to GPU machine code in two directions:

- **Binary Decompilation & Hazard Auditing** — Lifts raw precompiled AMDHSA `.co` machine words (and Hopper PTX) into Lean 4's kernel, either constructively proving hardware hazard freedom (`CfgSafe` / `CfgRegSafe` / `CfgNopSafe`) across all cyclic control-flow paths, or synthesizing a concrete counterexample execution trace (`¬ CfgRegSafe`).
- **Proof-Carrying `.co` Synthesis** — Compiles a typed GPU operator DSL (`OpLean.Lang`) directly to executable AMDHSA COv5 ELF64 binaries (`oplean emit-co`), carrying end-to-end proofs of BitVec64 + IEEE-754 BF16/FP32 functional refinement, conflict-free XOR-swizzled LDS layouts, Roofline HBM traffic bounds, and byte-level instruction encoding soundness.

---

## OpLean in Action

### 1. Prove a Production `.co` Binary Safe — and Relax Conservative `s_waitcnt` Stalls

```text
$ oplean audit-amdgpu tests/corpus/aiter_gfx942/all_reduce.co --check-relax
[oplean] PROVED: allreduce_kernel_func (co, CfgSafe)
  decode=100.00%, instrs=763, blocks=97, loops=4, waves/simd=1 (used_pot=4), lds=65536B, scratch=0B
  [RELAXABLE_WAITCNT] blk=0 0x20b0: s_waitcnt lgkmcnt(0) -> s_waitcnt lgkmcnt(4)
  [RELAXABLE_WAITCNT] blk=53 0x2af8: s_waitcnt vmcnt(7) -> s_waitcnt nop
  [RELAXABLE_WAITCNT] blk=53 0x2b08: s_waitcnt vmcnt(6) -> s_waitcnt nop
  ...
  lean_cert=/tmp/oplean_out/all_reduce_cfg_cert.lean (checked=true, 6.074s)
```

OpLean checks both the original `.co` CFG and the relaxed `s_waitcnt` CFG inside Lean 4's kernel (`Eq.refl true`), guaranteeing that loosening those stalls introduces zero RAW/WAW or LDS barrier races.

### 2. Pinpoint Unawaited Register Races with Verified Counterexample Paths

```text
$ oplean audit-amdgpu tests/corpus/aiter_gfx942/fwd_hd128_bf16_causal_rtz.co
[oplean] FAIL: _ZN5aiter30fmha_fwd_hd128_bf16_causal_rtzE (co, FAIL)
  decode=100.00%, instrs=2486, blocks=68, loops=3, waves/simd=2 (used_pot=2), lds=65536B, scratch=0B
  [AMDGPU_WAITCNT_HAZARD] 0x6204: Hazard at block 53 (BB_36_61fc) 0x6204 `v_perm_b32`:
    pending [v229, v228] via path [0, 4, 5, 6, 7, ..., 33, 34, 52, 53].
```

Because OpLean's scoreboard domain satisfies `MOP = MFP` (`Completeness.lean`), every flagged register hazard comes with an executable `FailWitness` path replayed inside Lean to prove `¬ CfgRegSafe` — **zero abstract-interpretation false positives**.

---

## Bidirectional Architecture

```text
  [1] BINARY AUDIT PATH (gfx942 MI300X .co / gfx1100 .co / sm_90a PTX)
  ====================================================================
  Precompiled .co (.text words & .kd)
        │
        ├──► In-Kernel 32-bit Word Decoder & CFG Lifter (Cdna3FullIsaSpec / BinaryLifters)
        │          │
        │          ├──► PROVED ──► Constructive PosTrie Invariant (FastCfgCert / HardwareHazards)
        │          │               Checked by Lean 4 Kernel ([propext, Quot.sound])
        │          │               + Monotone s_waitcnt Relaxation Re-Verification
        │          │
        │          └──► FAIL   ──► Concrete Path Witness Replay (Completeness)
        │                          Machine-Checked Refutation Theorem (¬ CfgRegSafe)
        │
  ═══════════════════════════════════════ LEAN 4 KERNEL ═══════════════════════════════════════
        │
  [2] VERIFIED SYNTHESIS PATH (OpLean.Lang DSL -> Live GPU Silicon)
  ====================================================================
  OpLean.Lang Kernel Spec
        │
        ├──► Weakest-Precondition Proofs: BitVec64 / IEEE-754 BF16->FP32 Workgroup Refinement
        ├──► Memory & Cost Proofs:        2D XOR Swizzle (0 Bank Conflicts) + Roofline Bounds
        ├──► Pipeline & Binary Proofs:    CfgSafe + EncodeSound + ElfDescriptorSound (.kd)
        │
        └──► `oplean emit-co` ──► AMDHSA COv5 ELF64 (.co) ──► Live RX 7900 XT (hipModuleLaunchKernel)
```

---

## Case Study: Auditing All 1,506 MI300X (`gfx942`) Kernels in `ROCm/aiter`

OpLean audited the entire precompiled MI300X HSACO corpus of [`ROCm/aiter`](https://github.com/ROCm/aiter) (commit `5bb98ce`, `hsa/gfx942`, `1,506` `.co` binaries across FlashAttention v3/v4, PagedAttention, MLA, Fused MoE, BF16/FP8/INT8 GEMM, and AllReduce). Full per-family tables are in [`reports/mi300x_aiter_full_scan.md`](reports/mi300x_aiter_full_scan.md).

| Metric | Result | Formal / Engineering Meaning |
|---|---:|---|
| Instruction decode (`amdgpu_isa_cdna3.xml`, 1,150 ops) | **100.0%** (`1,506 / 1,506`) | Zero unparsed words across all 32 CDNA3 encodings |
| Passing kernels proved in Lean 4's kernel | **100.0%** (`1,145 / 1,145`) | `619` `CfgSafe` + `526` `CfgRegSafe` (`97` also `CfgNopSafe`); `0` errors |
| Zero-TCB `.text` -> CFG equivalence (`BinaryLifters`) | **99.80%** (`1,503 / 1,506`) | **100%** of `PROVED` kernels lift directly from raw 32-bit words inside Lean |
| `FAIL` kernels with verified counterexample path | **100.0%** (`359 / 359`) | **15,887 / 15,887** hazard sites verified via `checkRegFailWitness` (`¬ CfgRegSafe`) |
| `s_waitcnt` optimization candidates (`DEAD` + `RELAXABLE`) | **12,064** sites (`1,093` `.co`) | `2,151` dead waits + `9,913` relaxable waits |
| Synchronous CDNA3 `s_nop` hazard sites (`HardwareHazards`) | **170,846** sites (`1,361` `.co`) | Software-resolved wait states per CDNA3 ISA §4.5 & LLVM `GCNHazardRecognizer` |

### Five Classes of Real Upstream Bugs Uncovered

With abstract-domain false positives mathematically eliminated (`MOP = MFP`), checking scalar branch reachability on OpLean's `FailWitness` traces isolated **five distinct classes of genuine production bugs** (full disassembly proofs in [`reports/aiter_github_issues_draft.md`](reports/aiter_github_issues_draft.md)):

1. **`fmha_v3_bwd/*dq_convert*.co` (24 kernels — Unawaited `DS -> VMEM` RAW)**
   Every stage issues 2-way bank-conflicted `ds_read_b32 v16/v17` transpose loads followed only by `s_barrier` + `s_nop 1` + 5 ALU ops before `buffer_store_dword v16/v17` (`s_waitcnt lgkmcnt(0)` is placed *after* the global stores, or omitted before `s_endpgm`). Because `s_barrier` does not drain `lgkmcnt`, `32/64` lanes risk storing pre-transpose `dQ` values.
2. **`fmha_v4_fwd` Sparse / SOL `256x64` (8 kernels — Missing `vmcnt(0)` & FP8 `NaN` Poisoning)**
   When a valid query tile (`s7 > 0`) has `0` active KV blocks (`s78 == 0`, explicitly permitted by prologue clamping), `0x4408: s_waitcnt vmcnt(4)` drains only 4 older LDS loads and jumps to `label_anti_drain0_shared` while 4 VGPR loads (`v196..v199`) remain in flight. On `gfx942`, leftover `-0.0f` (`0x80000000`) or `-1.0f` (`0xbf800000`) in physical VGPRs contains byte `0x80` — the exact **`E4M3FNUZ` / `E5M2FNUZ` `NaN` encoding** — causing `v_mfma_f32_32x32x16_fp8_fp8` (`0.0 * NaN = NaN`) to poison the output tile.
3. **`fmoe` `32x192` & `subGU_192` `g1u1` (88 kernels — Off-by-One VGPR Collision on `v44`)**
   Cross-tile comparison (`32x128`: `v43` vs `v44`; `32x192`: **`v44` vs `v44`**; `32x256`: `v45` vs `v46`) exposes an off-by-one scratch-VGPR base formula at `N = 192`. Even when `buffer_load_dword v44` is out-of-bounds (`s34 = 768 < v11`), CDNA3 MUBUF range checks still asynchronously write `0x00000000` back to `v44` via `vmcnt`, racing against epilogue `v_lshrrev_b32 v44` / `v_and_b32 v44` computing permanent LDS swizzle bases `v3`/`v4` across 96 downstream `global_atomic_pk_add_bf16` stores.
4. **`fmoe` `16x128_{flat_,emsort_}pf3.co` (2 kernels — Corrupted `.kd` Mid-Instruction Entry `0x2f80`)**
   `.rodata` (`*.kd`) sits at `0x1e80` and `.text` (`STT_FUNC`) at `0x2f00` (`delta = 0x1080`), yet `kernel_code_entry_byte_offset` (`kd + 0x10`) is hardcoded to `0x1100`. Hardware dispatch (`0x1e80 + 0x1100 = 0x2f80`) enters **4 bytes into the middle of an 8-byte `s_load_dword` instruction** (`0x2f7c..0x2f83`), skipping 128 bytes of kernarg pointer loads. Caught automatically by `BinaryLifters` and `AMDGPU_KD_ENTRY_MISMATCH`.
5. **Missing `gfx942` Software `s_nop` Wait States (`allreduce_*_N8192.co`, `pa`, `mla`, `fmoe`)**
   `llvm-mc` inserts zero software `s_nop`s for hand-written assembly. Most critically, `allreduce_{layernorm,rmsnorm,rmsnorm_qnt}_N8192.co` (`3` kernels / `56` sites) place only `2` SALU ops instead of the mandatory **`5` wait states** (`AMDGPU_SNOP_VALU_SGPR_VMEM`) between `v_readlane_b32 s8` (IPC peer buffer descriptor) and `buffer_store_dwordx4 ..., s[8:11]`, alongside missing wait states for `VALU -> DPP` (`2`), 4-pass XDL `MFMA -> VALU` (`7`), `M0 -> LDS DMA` (`1`), and `gfx942`'s removed `VALU SGPR -> VALU` interlock (`2`).

---

## Proof-Carrying `.co` Synthesis on Live RDNA3 Silicon

Beyond auditing external binaries, OpLean compiles verified `OpLean.Lang` kernels into standalone ELF64 `.co` objects (`oplean emit-co`) and executes them on **AMD Radeon RX 7900 XT (`gfx1100`, Wave32)** via [`hip_runner/`](hip_runner/README.md):

| Synthesized Kernel (`gfx1100` / `gfx942`) | Verified Properties in Lean 4 | Silicon Verification (`RX 7900 XT`) |
|---|---|---|
| `AllReduceRdna3` / `AllReduceKernel` | BitVec64 HBM refinement, 40B kernarg ABI, `CfgSafe` | Bit-exact (`N = 4096`) |
| `SwizzledTransposeRdna3` & `MultiWave64` | 2D XOR swizzle (`0` LDS bank conflicts), multi-wave WG sync | Bit-exact (`64×128`, `64×64` 4-wave) |
| `WmmaGemmRdna3` & `TiledWmmaGemmRdna3` | IEEE-754 BF16->FP32 `v_wmma`, multi-CTA `ping_pong` K-loop | Bit-exact (`2048×2048×1024`, `7.71 TFLOPS`) |
| `IndustrialWmmaGemmRdna3` | 8 waves/CTA `128×128×32` WMMA, `8×` HBM read compression, fallthrough opt | Emitted & re-audited `PROVED` |
| `FusedFmaReduceRdna3` | Fused elementwise FMA + 128-lane LDS butterfly reduction | Emitted & re-audited `PROVED` |

---

## Formal Guarantees & Explicit Trust Boundary

OpLean separates what is mathematically proved inside Lean 4's kernel from what lies outside the model:

| Verification Layer | Key Theorem (`OpLean.AMDGPU` / `OpLean.Lang`) | Axioms Used | Trust Boundary (TCB) |
|---|---|---|---|
| **Asynchronous Scoreboard & Barriers** | `checkCfgTrieSafe_sound`, `checkCfgTrieRegSafe_sound` | `[propext, Quot.sound]` | Zero-Mathlib `Init` core; models `vmcnt`/`lgkmcnt` FIFOs + CDNA3 `FeatureVmemWriteVgprInOrder` |
| **Synchronous `s_nop` Hazards** | `checkCfgNopTrieSafe_sound` | `[propext, Quot.sound]` | Models `gfx942` (`SIDPGFX942FullSpeedModel`) countdown wait states per CDNA3 ISA §4.5 |
| **Zero-TCB Binary Lifting** | `checkBinaryFullHardwareTrieSafe_sound`, `checkBinarySbRegTrieSafe_sound` | `[propext, Quot.sound]` | `--certify-binary` removes host ELF/disassembler from TCB; trusts only Lean kernel + 32-bit ISA spec |
| **Counterexample Completeness** | `checkRegFailWitness_not_cfgRegSafe`, `checkAuditRegCertificate_dichotomy` | `[propext, Quot.sound]` | Exact `MOP = MFP` merge; a `FAIL` witness proves a real CFG race modulo scalar branch reachability |
| **DSL -> `.co` Compilation** | `industrialWmmaGemm_rdna3_opt_wg_refines_hbm`, `encodeProgramRdna3Verified_ok_sound` | `[propext, Classical.choice, Quot.sound]` | End-to-end workgroup HBM refinement + instruction word & 64-byte `.kd` descriptor encoding |

**Explicitly outside the binary-auditor model (current scope limits):**
- **Scalar predicate reachability**: Binary CFG auditing treats `s_cbranch_*` conditions conservatively as non-deterministic; `oplean export-llm` emits a machine-checked `¬ CfgRegSafe` stub so humans or LLMs only need to check scalar feasibility along the reported `FailWitness` path.
- **Cross-workgroup HBM memory ordering**: Scoreboard proofs certify per-wavefront register (`VGPR`/`AGPR`/`SGPR`) and intra-workgroup LDS `s_barrier` safety, not system-scope `glc`/`sc0`/`sc1` atomic memory consistency across distinct workgroups.
- **Indirect branches**: Binaries containing `s_setpc_b64` / `s_swappc_b64` (`2 / 1,506` in `aiter`) are soundly rejected (`AMDGPU_INDIRECT_BRANCH`) rather than issued closed-world CFG certificates.

---

## Quick Start

### 1. Build & Run Regression Suite

Requires [elan](https://github.com/leanprover/elan) (automatically selects Lean `v4.29.0-rc2` via `lean-toolchain`).

```bash
lake exe cache get   # optional: download prebuilt Mathlib4 .olean cache
lake build
lake test            # runs all 28 end-to-end tests (decoders, DSL .co emitter, live Lean certs)
lake env lean OpLean/AxiomsCheck.lean
```

### 2. Audit AMDGPU `.co` Binaries & Assembly

```bash
# Audit a single MI300X (.co or .s) kernel, re-prove relaxed s_waitcnts, and certify raw .text words:
.lake/build/bin/oplean audit-amdgpu tests/corpus/aiter_gfx942/all_reduce.co \
  --check-relax --certify-binary

# Scan a full directory of .co binaries with parallel striped Live-Lean batch verification:
.lake/build/bin/oplean scan-amdgpu-corpus tests/corpus/aiter_gfx942 \
  --check-relax --report /tmp/audit_report.md --json-out /tmp/audit_results.json

# Export a counterexample bundle (including a Lean-checked `¬ CfgRegSafe` theorem) for a FAIL kernel:
.lake/build/bin/oplean export-llm tests/corpus/aiter_gfx942/fwd_hd128_bf16_causal_rtz.co \
  --out /tmp/llm_bundle
```

### 3. Emit Proof-Carrying `.co` Kernels & Verify Hopper PTX

```bash
# List and emit verified RDNA3 / CDNA3 ELF64 .co binaries + SHA-256 certification manifest:
.lake/build/bin/oplean emit-co --list
.lake/build/bin/oplean emit-co --all --out /tmp/verified_co --manifest /tmp/verified_co/manifest.json

# Verify NVIDIA Hopper (sm_90a) TMA + mbarrier phase-parity synchronization in PTX:
.lake/build/bin/oplean verify-ptx tests/fixtures/hopper_gemm_ok.ptx

# Verify Granlund-Montgomery fast integer division lowering & compute Roofline bounds:
.lake/build/bin/oplean verify-opt tests/fixtures/div96_naive.ptx tests/fixtures/div96_fast.ptx
.lake/build/bin/oplean bounds --kernel flash_attention --N 4096 --d 128 --Br 64
```

---

## Repository Layout

```text
OpLean/
├── Core/                      # Roofline arithmetic intensity, HBM/LDS cost models, SIMT IR
├── Layout/                    # 2D XOR swizzling injectivity & zero-bank-conflict theorems
├── Sync/                      # Hopper SM90 mbarrier parity & TMA expect_tx state machines
├── Kernels/                   # Functional Transpose, Tiled GEMM, and online FlashAttention specs
├── Opt/                       # Granlund-Montgomery fast div/mod, 128-bit vectorization, fusion
├── AMDGPU/                    # CDNA3 (gfx942) & RDNA3 (gfx1100) ISA codecs and binary verifiers
│   ├── ScoreboardCore.lean    # Zero-Mathlib vmcnt/lgkmcnt FIFO & CfgSafe / CfgRegSafe specs
│   ├── FastCfgCert.lean       # Constructive UInt64 MaskSlot + PosTrie O(log B) reflection engine
│   ├── Completeness.lean      # Exact MOP = MFP merge distributivity & FailWitness refutation
│   ├── HardwareHazards.lean   # Synchronous CDNA3 s_nop wait-state countdown verifier
│   ├── Cdna3FullIsaSpec.lean  # Pure in-kernel 32-bit CDNA3 machine-word decoder
│   ├── BinaryLifters.lean     # Zero-TCB raw .text word -> (SbCfg, NopCfg) lifter & soundness
│   ├── EncodeSound.lean       # Byte-level instruction encoding roundtrip theorems
│   └── ElfDescriptorSound.lean# AMDHSA COv5 64-byte kernel descriptor (.kd) soundness
├── Lang/                      # Verified GPU DSL, Weakest-Precondition tactics, BitVec64/WG proofs
├── Examples/                  # 11 end-to-end verified CDNA3 & RDNA3 kernels
└── AxiomsCheck.lean           # `#print axioms` audit across all exported theorems
OpLeanTool/                    # CLI (`oplean`), ELF64 .co parser/emitter, XML ISA gen, 28 tests
hip_runner/                    # Standalone C++17 HIP loader for running emitted .co on GPU silicon
reports/                       # Full 1,506-kernel MI300X audit report & upstream issue writeups
specs/amdgpu/                  # Machine-readable CDNA3 & RDNA3 ISA tables from official GPUOpen XML
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
