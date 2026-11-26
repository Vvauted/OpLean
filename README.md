# RoofLean

**Formal GPU Kernel Correctness, Dual-Backend (NVIDIA SM90 PTX + Open-Source AMD CDNA3 `gfx942` Official-XML Native ISA), Constant-Factor Optimization, and Hardware Complexity Certification in Lean 4.**

RoofLean bridges the gap between shallow static kernel checkers, serial CPU complexity formalizations, and heavyweight concrete PTX proof efforts by certifying **functional correctness**, **memory safety/synchronization**, **verified constant-factor optimizations**, **official-XML-driven open-source AMDGPU CDNA3 binary/CFG auditing (`s_waitcnt` cyclic loop invariants, zero spills, wave64 occupancy, multi-width LDS swizzles)**, and **hardware complexity bounds** (HBM I/O traffic, 128B sector coalescing, 32-bank SMEM/LDS conflicts, Roofline arithmetic intensity) inside Lean 4 without `sorry`, custom axioms, `bv_decide`, or `native_decide`.

---

## Why RoofLean? (Comparison vs. Existing Tools)

| Framework | Target & Scope Verified | Quantifier Coverage | Hardware Complexity & Roofline | Constant-Factor Optimizations | Async Sync / Native Machine ISA |
| --- | --- | --- | --- | --- | --- |
| **`facebookresearch/lean_kernel_verify` (LKV)** | Memory bounds, hangs, barrier protocol, reuse | Concrete case-file inputs (`native_decide`) | None | None | Phase-ledger heuristic (unproved in Lean) |
| **`VeriInfra-Lab/VeriTile`** | Triton-DSL functional refinement & safety | Parametric | None | None | None |
| **`TensorLean`** | PTX functional equivalence + FP tolerance + race-freedom | Concrete PTX instances (~10 min/kernel via Z3/cvc5) | None | Empirical check only | PTX simulation (no AMDGPU native ISA) |
| **`cslib-community/cslib-frontier`** | Serial WordRAM / TM complexity & algorithms | Parametric | Serial steps / WordRAM only (no GPU/HBM) | Asymptotic only | None |
| **`RoofLean` (v0.4, this repo)** | **Dual backend: SM90 PTX + Official-XML Open-Source AMD CDNA3 `gfx942` `.s`/`.co` ELF + unified `TraceExec` HBM/SMEM kernels** | **Universal parametric (`∀ M, N, K, B, S ≥ 2`, `∀ x : BitVec 32`) + Sound Cyclic CFG Invariants** | **Exact HBM I/O compression, `N²` elimination, 0-bank-conflict `b32`/`b64`/`b128` XOR swizzle, Roofline AI** | **Fast DivMod (4× cycles), `LDG.128`/`dwordx4` (4× instr/cycles/`vmcnt`), Fusion, Max-Plus Pipelining, Waitcnt Relaxation** | **Parametric SM90 `mbarrier` + Official-XML CDNA3 FIFO scoreboard (`CfgSafe`/`CfgRegSafe` over loops & branches) & zero-spill occupancy** |

---

## Architecture

```
RoofLean/
├── Core/
│   ├── Cost.lean                  # HardwareCost algebra (seq/par/repeatN/parN) & Roofline AI scaling
│   └── IR.lean                    # Two-level GPU state (HBM/SMEM), Modifies frames, KernelOp, TraceExec
├── Machine/
│   └── SimtMachine.lean           # BitVec 32/64 32-lane SIMT warp register/HBM/SMEM machine & exact-count compiler
├── AMDGPU/
│   ├── Scoreboard.lean            # Open-source gfx942 s_waitcnt vmcnt/lgkmcnt FIFO scoreboard + DMA issueVmLds
│   ├── Cdna3.lean                 # Wave64 SGPR/VGPR/AGPR machine, occupancy, 2-phase LDS swizzle, zero-spill proof
│   ├── Cdna3IsaSpec.lean          # Auto-generated from AMD GPUOpen CDNA 3 XML (1,150 instrs, 32 encodings)
│   ├── CfgScoreboard.lean         # Formally proved CFG + loop-invariant scoreboard verifier (`CfgSafe`/`CfgRegSafe`)
│   └── LdsAudit.lean              # Multi-width CDNA3 LDS bank conflict algebra (`b32`/`b64`/`b128`, 2/4/8 phases)
├── Layout/
│   └── Swizzle.lean               # 32-bank SMEM conflict algebra, BitVec XOR swizzle, 128B coalescing
├── Sync/
│   └── MBarrier.lean              # Hopper SM90 circular-buffer mbarrier soundness (RAW/WAR/parity/tx)
├── Kernels/
│   ├── Transpose.lean             # Certified 32x32 XOR-swizzled transpose (TraceExec + 0 bank conflicts)
│   ├── TiledGemm.lean             # Any CommSemiring GEMM equiv + B-fold HBM compression + AI gain
│   ├── TiledGemmExec.lean         # Unified TraceExec proof connecting tiled GEMM AST to matmulSpec + HBM + Modifies
│   ├── FlashAttention.lean        # Real.exp online-softmax equiv + zero N^2 HBM writes separation
│   └── FlashAttentionExec.lean    # Unified TraceExec multi-CTA FlashAttention proof over GpuState ℝ
├── Opt/
│   └── ConstantOpt.lean           # Verified BitVec 32 Fast DivMod, LDG.128, Kernel Fusion, Max-Plus Pipelining
└── AxiomsCheck.lean               # #print axioms audit across all 54 certified theorems (v0.1 – v0.4)

specs/amdgpu/cdna3_isa_table.json  # Structured CDNA3 ISA spec & encodings extracted from GPUOpen official XML
frontend/
├── ptx_parser.py                  # NVIDIA SM90 PTX mbarrier & XOR-swizzle analyzer
├── ptx_to_simt.py                 # Instruction-level PTX -> SimtInstr lowering & differential opt verifier
├── amdgpu_parser.py               # Straight-line LLVM gfx942 .s parser & differential opt verifier
├── amdgpu_co_decoder.py           # Pure-Python ELF64 + MsgPack + GPUOpen-XML CDNA3 `.co` binary decoder
├── amdgpu_cfg.py                  # Cyclic CFG scoreboard fixpoint solver, waitcnt relaxation scanner, LDS audit, Lean emitter
├── emit_lean.py                   # Lean certificate emitter for SM90 PTX & parameterized kernels
└── rooflean_cli.py                # CLI: verify-ptx, certify-kernel, lower-ptx, verify-opt, verify-amdgpu*, audit-amdgpu, scan-amdgpu-corpus

scripts/gen_cdna3_isa.py           # Official GPUOpen AMD CDNA3 XML -> JSON + Cdna3IsaSpec.lean generator
tests/corpus/aiter_gfx942/         # Unmodified MI300X `.co` binaries from ROCm/aiter + PROVENANCE.json
reports/mi300x_aiter_audit.md      # Live Lean 4 audit report across 5 production ROCm/aiter MI300X kernels
```

---

## Observed Production `ROCm/aiter` MI300X (`.co`) Audit Results

Full details in `reports/mi300x_aiter_audit.md`:

| Kernel File (`hsa/gfx942/`) | Decode | Instrs | Blocks (Loops) | Scratch | CFG Proof | Lean 4 Verdict |
|---|---:|---:|---:|---:|---|---|
| `all_reduce.co` | 100.0% (763/763) | 763 | 97 (4) | 0B | `NONE` (path-insensitive join) | `FAIL` |
| `allreduce_rmsnorm_N8192.co` | 100.0% (1437/1437) | 1437 | 108 (4) | 0B | `NONE` (path-insensitive join) | `FAIL` |
| `bf16gemm_fp32bf16_tn_32x64_bshuffle_splitk.co` | 100.0% (1159/1159) | 1159 | 55 (2) | 0B | `CfgRegSafe` | **`PROVED` (18.5s)** |
| `flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32.co` | 100.0% (1375/1375) | 1375 | 29 (1) | 0B | `CfgRegSafe` | **`PROVED` (11.3s)** |
| `fwd_hd128_bf16_causal_rtz.co` | 100.0% (2486/2486) | 2486 | 68 (3) | 0B | `NONE` (parity-merged ping-pong) | `FAIL` |

---

## Verification in WSL (Lean 4.36 + Python 3.12)

```bash
cd ~/rooflean

# 1. Build entire Lean library
lake build

# 2. Audit theorem axioms across all 54 theorems (only propext, Classical.choice, Quot.sound)
lake env lean RoofLean/AxiomsCheck.lean

# 3. Audit real ROCm/aiter MI300X .co binaries & cyclic .s kernels in Lean 4
python3 -m frontend.rooflean_cli scan-amdgpu-corpus tests/corpus/aiter_gfx942 --check-relax --report /tmp/mi300x_audit.md
python3 -m frontend.rooflean_cli audit-amdgpu tests/fixtures/mi300x_cfg_gemm_loop_ok.s
python3 -m frontend.rooflean_cli audit-amdgpu tests/fixtures/mi300x_cfg_loop_waitcnt_bug.s
python3 -m frontend.rooflean_cli audit-amdgpu tests/fixtures/mi300x_cfg_redundant_waitcnt.s --check-relax
python3 -m frontend.rooflean_cli audit-amdgpu tests/fixtures/mi300x_lds_conflict_bug.s

# 4. Straight-line SM90 PTX & CDNA3 .s checks + differential opt checks
python3 -m frontend.rooflean_cli verify-amdgpu tests/fixtures/mi300x_gemm_ok.s
python3 -m frontend.rooflean_cli verify-amdgpu-opt tests/fixtures/mi300x_load_scalar4.s tests/fixtures/mi300x_load_vec128.s
python3 -m frontend.rooflean_cli verify-ptx tests/fixtures/hopper_gemm_ok.ptx
python3 -m frontend.rooflean_cli verify-opt tests/fixtures/div96_naive.ptx tests/fixtures/div96_fast.ptx

# 5. Run full unit & live Lean certificate test suite
python3 -m unittest discover -s tests -v
```
