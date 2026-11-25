# RoofLean

**Formal GPU Kernel Correctness, Dual-Backend (NVIDIA SM90 PTX + Open-Source AMD CDNA3 `gfx942` Native ISA), Constant-Factor Optimization, and Hardware Complexity Certification in Lean 4.**

RoofLean bridges the gap between shallow static kernel checkers, serial CPU complexity formalizations, and heavyweight concrete PTX proof efforts by certifying **functional correctness**, **memory safety/synchronization**, **verified constant-factor optimizations**, **open-source AMDGPU native machine execution (`s_waitcnt`, zero register spilling, wave64 occupancy)**, and **hardware complexity bounds** (HBM I/O traffic, 128B sector coalescing, 32-bank SMEM/LDS conflicts, Roofline arithmetic intensity) inside Lean 4 without `sorry`, custom axioms, `bv_decide`, or `native_decide`.

---

## Why RoofLean? (Comparison vs. Existing Tools)

| Framework | Target & Scope Verified | Quantifier Coverage | Hardware Complexity & Roofline | Constant-Factor Optimizations | Async Sync / Native Machine ISA |
| --- | --- | --- | --- | --- | --- |
| **`facebookresearch/lean_kernel_verify` (LKV)** | Memory bounds, hangs, barrier protocol, reuse | Concrete case-file inputs (`native_decide`) | None | None | Phase-ledger heuristic (unproved in Lean) |
| **`VeriInfra-Lab/VeriTile`** | Triton-DSL functional refinement & safety | Parametric | None | None | None |
| **`TensorLean`** | PTX functional equivalence + FP tolerance + race-freedom | Concrete PTX instances (~10 min/kernel via Z3/cvc5) | None | Empirical check only | PTX simulation (no AMDGPU native ISA) |
| **`cslib-community/cslib-frontier`** | Serial WordRAM / TM complexity & algorithms | Parametric | Serial steps / WordRAM only (no GPU/HBM) | Asymptotic only | None |
| **`RoofLean` (v0.3, this repo)** | **Dual backend: SM90 PTX + Open-Source AMD CDNA3 `gfx942` native `.s` + unified `TraceExec` HBM/SMEM kernels** | **Universal parametric (`∀ M, N, K, B, S ≥ 2`, `∀ x : BitVec 32`)** | **Exact HBM I/O compression, `N²` elimination, 0-bank-conflict XOR swizzle, Roofline AI** | **Fast DivMod (4× cycles), `LDG.128`/`dwordx4` (4× instr/cycles/`vmcnt`), Fusion, Max-Plus Pipelining** | **Parametric SM90 `mbarrier` + exact AMDGPU `s_waitcnt vmcnt/lgkmcnt` FIFO scoreboard & zero-spill occupancy** |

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
│   ├── Scoreboard.lean            # Open-source gfx942 s_waitcnt vmcnt/lgkmcnt FIFO scoreboard + double-buf proof
│   └── Cdna3.lean                 # Wave64 SGPR/VGPR/AGPR machine, occupancy, 2-phase LDS swizzle, zero-spill proof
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
└── AxiomsCheck.lean               # #print axioms audit across all 42 certified theorems (v0.1 + v0.2 + v0.3)

frontend/
├── ptx_parser.py                  # NVIDIA SM90 PTX mbarrier & XOR-swizzle analyzer
├── ptx_to_simt.py                 # Instruction-level PTX -> SimtInstr lowering & differential opt verifier
├── amdgpu_parser.py               # Open-source LLVM gfx942 .s assembly parser, scoreboard & occupancy verifier
├── emit_lean.py                   # Lean certificate emitter for SM90 PTX & parameterized kernels
└── rooflean_cli.py                # CLI: verify-ptx, certify-kernel, lower-ptx, verify-opt, verify-amdgpu, verify-amdgpu-opt

kernels/                           # Runnable Hopper CUDA (-arch=sm_90), AMD HIP (-offload-arch=gfx942), and Triton kernels
scripts/                           # Nsight Compute (ncu) counter reconciliation harness
tests/                             # SM90 PTX & gfx942 .s fixtures + live Lean 4 end-to-end test suite
```

---

## Verification in WSL (Lean 4.36 + Python 3.12)

```bash
cd ~/rooflean

# 1. Build entire Lean library
lake build

# 2. Audit theorem axioms across all 42 theorems (only propext, Classical.choice, Quot.sound)
lake env lean RoofLean/AxiomsCheck.lean

# 3. Verify Open-Source AMD CDNA3 (gfx942) native assembly & differential opts
python3 -m frontend.rooflean_cli verify-amdgpu tests/fixtures/mi300x_gemm_ok.s
python3 -m frontend.rooflean_cli verify-amdgpu tests/fixtures/mi300x_waitcnt_bug.s
python3 -m frontend.rooflean_cli verify-amdgpu tests/fixtures/mi300x_spill_bug.s
python3 -m frontend.rooflean_cli verify-amdgpu-opt tests/fixtures/mi300x_load_scalar4.s tests/fixtures/mi300x_load_vec128.s
python3 -m frontend.rooflean_cli verify-amdgpu-opt tests/fixtures/mi300x_div96_fast.s tests/fixtures/mi300x_div96_fast.s --divisor 96

# 4. Verify SM90 PTX files, SimtProg lowering & differential PTX optimizations
python3 -m frontend.rooflean_cli verify-ptx tests/fixtures/hopper_gemm_ok.ptx
python3 -m frontend.rooflean_cli lower-ptx tests/fixtures/div96_fast.ptx
python3 -m frontend.rooflean_cli verify-opt tests/fixtures/div96_naive.ptx tests/fixtures/div96_fast.ptx
python3 -m frontend.rooflean_cli verify-opt tests/fixtures/ldg_scalar4.ptx tests/fixtures/ldg_vec128.ptx

# 5. Run full unit & live Lean certificate test suite
python3 -m unittest discover -s tests -v
```

---

## Running & Profiling on H100 (`sm_90`) and MI300X (`gfx942`)

### NVIDIA H100 (`sm_90`)
```bash
mkdir -p build
nvcc -O3 -arch=sm_90 kernels/transpose_sm90.cu -o build/transpose_sm90
./build/transpose_sm90 --variant all --M 4096 --N 4096
python3 -c 'import json; print(json.dumps({"kernel":"transpose","M":4096,"N":4096,"elem_bytes":4}))' > /tmp/trans_spec.json
python3 scripts/ncu_reconcile.py --spec /tmp/trans_spec.json -- \
  ./build/transpose_sm90 --variant smem_swizzle --M 4096 --N 4096 --iters 1 --warmup 0
python3 kernels/tiled_gemm_triton.py --M 2048 --N 2048 --K 2048 --variant all
python3 kernels/flash_attn_triton.py --N 4096 --d 128 --variant all
```

### AMD MI300X (`gfx942` + Open-Source LLVM/HIP)
```bash
hipcc --offload-arch=gfx942 -O3 -S kernels/transpose_amdgpu.hip -o /tmp/transpose_gfx942.s
python3 -m frontend.rooflean_cli verify-amdgpu /tmp/transpose_gfx942.s
```
