# OpLean

**Formal verification of GPU operators and machine-code binaries in pure Lean 4 — from Roofline & LDS bank-conflict bounds down to raw AMDHSA `.co` machine words.**

OpLean is a self-contained Lean 4 verification engine and compiler toolchain for GPU systems. Every proof is checked directly by Lean 4's kernel with **zero `sorry`**, **zero `native_decide`**, and **zero external SMT solvers**.

It operates in two directions:

1. **Binary Decompilation & Hazard Verification (`gfx942` MI300X, `gfx1100` RDNA3, `sm_90a` PTX)** — Decodes production precompiled ELF `.co` binaries against official GPUOpen ISA specifications, constructs cyclic control-flow graphs inside Lean's kernel, and either emits a constructive safety proof (`CfgSafe` / `CfgRegSafe` / `CfgNopSafe`) or synthesizes a concrete counterexample execution path (`¬ CfgRegSafe`).
2. **Proof-Gated `.co` Synthesis (`OpLean.Lang`)** — Compiles a typed GPU kernel DSL directly to executable AMDHSA COv5 ELF64 binaries (`oplean emit-co`), carrying machine-checked proofs of BitVec64 + IEEE-754 BF16/FP32 functional refinement, conflict-free XOR-swizzled LDS layouts, Roofline HBM traffic bounds, and binary encoding soundness.

---

## Production Scale: Auditing 1,506 MI300X (`gfx942`) Kernels in `ROCm/aiter`

OpLean audited the entire precompiled MI300X HSACO corpus of [`ROCm/aiter`](https://github.com/ROCm/aiter) (commit `5bb98ce`, `hsa/gfx942`, `1,506` `.co` binaries across FlashAttention v3/v4, PagedAttention, MLA, Fused MoE, BF16/FP8/INT8 GEMM, and AllReduce). Full tables and disassembly writeups are in [`reports/mi300x_aiter_full_scan.md`](reports/mi300x_aiter_full_scan.md).

| Metric | Result | Guarantee |
|---|---:|---|
| Instructions decoded (`amdgpu_isa_cdna3.xml`, 1,150 ops) | **100.0%** (`1,506 / 1,506` `.co`) | Zero unparsed words across 32 encodings |
| Passing kernels proved in Lean 4's kernel | **100.0%** (`1,145 / 1,145`) | `Eq.refl true`, `[propext, Quot.sound]` only (0 `Classical.choice`) |
| Zero-TCB `.text` -> CFG equivalence (`BinaryLifters`) | **99.80%** (`1,503 / 1,506`) | **100%** of `PROVED` kernels lift directly from raw 32-bit words inside Lean |
| Flagged `FAIL` kernels with verified counterexample path | **100.0%** (`359 / 359`) | **15,887 / 15,887** hazard sites verified via `checkRegFailWitness` (`¬ CfgRegSafe`) |
| `s_waitcnt` optimization candidates (`DEAD` + `RELAXABLE`) | **12,064** sites (`1,093` kernels) | Relaxed CFGs re-proved race-free via `--check-relax` |
| Synchronous CDNA3 `s_nop` hazard sites (`HardwareHazards`) | **170,846** sites (`1,361` kernels) | CDNA3 ISA §4.5 & LLVM `GCNHazardRecognizer` (`gfx942`) |

### Real Upstream Bugs Found

Because OpLean's scoreboard domain satisfies `MOP = MFP` (`Completeness.lean`), flagged register hazards have **zero abstract-interpretation false positives** — every warning corresponds to a concrete CFG path, leaving only scalar branch reachability to check. Scanning `hsa/gfx942` uncovered five distinct classes of real production bugs ([`reports/aiter_github_issues_draft.md`](reports/aiter_github_issues_draft.md)):

- **`fmha_v3_bwd/*dq_convert*.co` (24 kernels)** — Missing `s_waitcnt lgkmcnt(0)` between 2-way bank-conflicted `ds_read_b32` transpose loads and `buffer_store_dword` global stores (`s_barrier` does not drain `lgkmcnt`).
- **`fmha_v4_fwd` Sparse / SOL `256x64` (8 kernels)** — `0`-KV-block branch executes `s_waitcnt vmcnt(4)` instead of `vmcnt(0)` before jumping to `label_anti_drain0_shared`, racing on in-flight VGPRs and triggering `gfx942` `E4M3FNUZ` `0x80` (`-0.0f` / `-1.0f`) -> `NaN` output poisoning (`0.0 * NaN = NaN`).
- **`fmoe` `32x192` & `subGU_192` `g1u1` (88 kernels)** — Off-by-one scratch VGPR allocation at tile width `N = 192` collides epilogue LDS swizzle base temporaries (`v_lshrrev_b32 v44`) with an in-flight `buffer_load_dword v44` (`VMEM -> VALU` WAW race).
- **`fmoe` `16x128_{flat_,emsort_}pf3.co` (2 kernels)** — Hardcoded `0x1100` `kernel_code_entry_byte_offset` in `.kd` dispatches hardware execution to `0x2f80` — **4 bytes into the middle of an 8-byte `s_load_dword` instruction** (`0x2f7c..0x2f83`), skipping 128 bytes of kernarg initialization.
- **Hand-written ASM `gfx942` `s_nop` hazards (`allreduce_*_N8192.co`, `pa`, `mla`, `fmoe`)** — Including 56 sites in 3 `allreduce_*_N8192.co` kernels with only 2 SALU instructions instead of the mandatory **5 wait states** between `v_readlane_b32 s8` (IPC buffer descriptor) and `buffer_store_dwordx4 ..., s[8:11]`.

---

## Core Guarantees & Trust Boundary

OpLean is designed around three formal guarantees for binary auditing:

1. **Constructive O(log B) Kernel Reflection (`FastCfgCert.lean`)**
   Propositional scoreboard semantics live in a zero-Mathlib `Init`-only core (`ScoreboardCore.lean`). Certificates represent inductive loop invariants as pre-built `.node` constructor `PosTrie`s over compact 3-field `UInt64` register masks, proving `10,223`-instruction / `174`-block kernels (including `s_waitcnt` relaxation) inside Lean 4's kernel in `~24s` using only `[propext, Quot.sound]`.
2. **Zero-TCB In-Kernel Binary Lifting (`Cdna3FullIsaSpec.lean`, `BinaryLifters.lean`)**
   With `--certify-binary`, the host ELF parser and disassembler are removed from the Trusted Computing Base: Lean's kernel decodes raw little-endian `UInt32` `.text` words, resolves `SIMM16` branch targets, rejects indirect jumps, and proves asynchronous `s_waitcnt` (`vmcnt`/`lgkmcnt` + CDNA3 `FeatureVmemWriteVgprInOrder`) and synchronous `s_nop` safety directly over the machine-word array.
3. **Exact `MOP = MFP` & Counterexample Witnesses (`Completeness.lean`)**
   Slot bitmask union distributes strictly over FIFO `push`, `take` (`s_waitcnt`), and hazard queries (`slotHasReg_slotJoin`, `exactQueueJoin_push`, `exactQueueJoin_take`). Every `FAIL` verdict is paired with a concrete `FailWitness` checked by `checkRegFailWitness_not_cfgRegSafe : checkRegFailWitness cfg w = true → ¬ CfgRegSafe cfg` (`checkAuditRegCertificate_dichotomy`).

---

## Quick Start

### Build & Run Test Suite

Requires [elan](https://github.com/leanprover/elan) (automatically selects Lean `v4.29.0-rc2` from `lean-toolchain`).

```bash
lake exe cache get   # optional: fetch prebuilt Mathlib cache
lake build
lake test            # runs all 28 end-to-end regression tests
lake env lean OpLean/AxiomsCheck.lean
```

### Audit AMDGPU `.co` Binaries or Assembly

```bash
# Audit a single MI300X (.co or .s) kernel, verify s_waitcnt relaxations, and run Zero-TCB binary proof:
.lake/build/bin/oplean audit-amdgpu tests/corpus/aiter_gfx942/all_reduce.co \
  --check-relax --certify-binary

# Scan an entire directory of .co binaries with parallel striped Live-Lean verification:
.lake/build/bin/oplean scan-amdgpu-corpus tests/corpus/aiter_gfx942 \
  --check-relax --report /tmp/audit_report.md --json-out /tmp/audit_results.json

# Export a counterexample bundle (with machine-checked `¬ CfgRegSafe` theorem) for a FAIL kernel:
.lake/build/bin/oplean export-llm tests/corpus/aiter_gfx942/fwd_hd128_bf16_causal_rtz.co \
  --out /tmp/llm_bundle
```

### Synthesize & Execute Proof-Carrying RDNA3 (`gfx1100`) `.co` Kernels

OpLean compiles verified `OpLean.Lang` kernels (`AllReduce`, `SwizzledTranspose`, `WmmaGemm`, multi-CTA `TiledWmmaGemm`, 8-wave `IndustrialWmmaGemm`, `FusedFmaReduce`) directly into executable ELF64 `.co` objects tested bit-exact on **AMD Radeon RX 7900 XT (`gfx1100`)**:

```bash
.lake/build/bin/oplean emit-co --list
.lake/build/bin/oplean emit-co --all --out /tmp/verified_co --manifest /tmp/verified_co/manifest.json
```

See [`hip_runner/README.md`](hip_runner/README.md) for launching the emitted `.co` binaries on ROCm hardware via `hipModuleLaunchKernel`.

### NVIDIA Hopper (`sm_90a`) PTX & Roofline Utilities

```bash
# Verify Hopper TMA + mbarrier parity / expect_tx synchronization in PTX:
.lake/build/bin/oplean verify-ptx tests/fixtures/hopper_gemm_ok.ptx

# Verify Granlund-Montgomery fast integer division lowering:
.lake/build/bin/oplean verify-opt tests/fixtures/div96_naive.ptx tests/fixtures/div96_fast.ptx

# Compute analytical tiled GEMM / FlashAttention HBM Roofline bounds:
.lake/build/bin/oplean bounds --kernel flash_attention --N 4096 --d 128 --Br 64
```

---

## Repository Structure

```text
OpLean/
├── Core/          # Roofline arithmetic intensity, HBM/LDS traffic cost models, SIMT IR
├── Layout/        # 2D XOR swizzling injectivity & zero-bank-conflict theorems
├── Sync/          # Hopper SM90 mbarrier phase-parity & TMA expect_tx state machines
├── Kernels/       # Verified Transpose, Tiled GEMM, and online-softmax FlashAttention specs
├── Opt/           # Granlund-Montgomery fast div/mod, 128-bit vectorization, kernel fusion
├── AMDGPU/        # CDNA3 (gfx942) & RDNA3 (gfx1100) ISA specs, codecs, and binary verifiers
│   ├── ScoreboardCore.lean    # Zero-Mathlib asynchronous vmcnt/lgkmcnt & CFG safety specs
│   ├── FastCfgCert.lean       # Constructive UInt64 MaskSlot + PosTrie reflection engine
│   ├── Completeness.lean      # Exact MOP = MFP merge distributivity & FailWitness refutation
│   ├── HardwareHazards.lean   # Synchronous CDNA3 s_nop wait-state countdown verifier
│   ├── Cdna3FullIsaSpec.lean  # Pure in-kernel 32-bit CDNA3 machine-word decoder
│   ├── BinaryLifters.lean     # Zero-TCB raw .text word -> (SbCfg, NopCfg) lifter & theorems
│   ├── EncodeSound.lean       # Byte-level instruction encoding roundtrip proofs
│   └── ElfDescriptorSound.lean# AMDHSA COv5 64-byte kernel descriptor (.kd) soundness
├── Lang/          # Verified GPU kernel DSL, Weakest-Precondition tactics, BitVec64/WG refinement
├── Examples/      # 11 end-to-end verified CDNA3 & RDNA3 kernels
└── AxiomsCheck.lean # `#print axioms` audit across all exported theorems
OpLeanTool/      # CLI frontend (`oplean`), ELF64 .co parser, XML ISA generator, 28-test suite
hip_runner/        # Standalone C++17 HIP loader for running emitted .co binaries on GPU hardware
reports/           # Full 1,506-kernel MI300X audit report & verified upstream bug writeups
specs/amdgpu/      # Machine-readable CDNA3 & RDNA3 ISA tables derived from official GPUOpen XML
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
