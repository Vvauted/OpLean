# RoofLean

**Formal GPU Kernel Correctness, Hopper Synchronization, and Hardware Complexity Certification in Lean 4.**

RoofLean bridges the gap between shallow static kernel checkers and heavyweight PTX-level proof efforts by certifying **functional correctness**, **memory safety/synchronization**, and **hardware complexity bounds** (HBM I/O traffic, 128B sector coalescing, 32-bank SMEM conflicts, Roofline arithmetic intensity) inside Lean 4 without `sorry`, custom axioms, or `native_decide`.

---

## Why RoofLean? (Comparison vs. Existing Tools)

| Framework | Scope Verified | Quantifier Coverage | Hardware Complexity & Roofline | Hopper SM90 Async (`mbarrier`) |
| --- | --- | --- | --- | --- |
| **`facebookresearch/lean_kernel_verify` (LKV)** | Memory bounds, hangs, barrier protocol, reuse | Concrete case-file inputs (`native_decide`) | None | Phase-ledger heuristic (unproved in Lean) |
| **`VeriInfra-Lab/VeriTile`** | Triton-DSL functional refinement & safety | Parametric | None | None |
| **`TensorLean`** | PTX functional equivalence + FP tolerance + race-freedom | Concrete PTX instances (~10 min/kernel via Z3/cvc5) | None | PTX simulation |
| **`cslib-community/cslib-frontier`** | Serial WordRAM / TM complexity & algorithms | Parametric | Serial steps / WordRAM only (no GPU/HBM) | None |
| **`RoofLean` (this repo)** | **Functional correctness + frame safety + HBM I/O + 0-bank-conflict + SM90 `mbarrier`** | **Universal parametric (`∀ M, N, K, B, S ≥ 2`)** | **Exact HBM I/O compression, `N²` elimination, 0-bank-conflict XOR swizzle, Roofline AI** | **Proved deadlock/RAW/WAR-free for all `S ≥ 2`, `K`** |

---

## Architecture

```
RoofLean/
├── Core/
│   ├── Cost.lean              # HardwareCost algebra (seq/par/repeatN/parN) & Roofline AI scaling
│   └── IR.lean                # Two-level GPU state (HBM/SMEM), Modifies frames, KernelOp, TraceExec
├── Layout/
│   └── Swizzle.lean           # 32-bank SMEM conflict algebra, BitVec XOR swizzle, 128B coalescing
├── Sync/
│   └── MBarrier.lean          # Hopper SM90 circular-buffer mbarrier soundness (RAW/WAR/parity/tx)
├── Kernels/
│   ├── Transpose.lean         # Certified 32x32 XOR-swizzled transpose (TraceExec + 0 bank conflicts)
│   ├── TiledGemm.lean         # Any CommSemiring GEMM equiv + B-fold HBM compression + AI gain
│   └── FlashAttention.lean    # Real.exp online-softmax equiv + zero N^2 HBM writes separation
└── AxiomsCheck.lean           # #print axioms audit across 19 main theorems

frontend/                      # Pure Python 3.12 stdlib SM90 PTX analyzer & Lean cert CLI
kernels/                       # Runnable Hopper CUDA (-arch=sm_90) & Triton kernels
scripts/                       # Nsight Compute (ncu) counter reconciliation harness
tests/                         # SM90 PTX fixtures & live Lean end-to-end test suite
```

---

## Verification in WSL (Lean 4.36 + Python 3.12)

```bash
cd ~/rooflean

# 1. Build entire Lean library
lake build

# 2. Audit theorem axioms (only propext, Classical.choice, Quot.sound)
lake env lean RoofLean/AxiomsCheck.lean

# 3. Verify SM90 PTX files via CLI + live Lean certificate check
python3 -m frontend.rooflean_cli verify-ptx tests/fixtures/hopper_gemm_ok.ptx
python3 -m frontend.rooflean_cli verify-ptx tests/fixtures/hopper_mbarrier_bug.ptx

# 4. Run full unit & live Lean certificate test suite
python3 -m unittest discover -s tests -v
```

---

## Running & Profiling on H100 (`sm_90`)

Copy `~/rooflean` to your `H100 × 2` container, then run real kernels and reconcile Nsight Compute hardware counters directly against RoofLean's certified bounds:

```bash
# 1. Compile and benchmark 32x32 Transpose (naive vs smem_naive vs smem_swizzle)
mkdir -p build
nvcc -O3 -arch=sm_90 kernels/transpose_sm90.cu -o build/transpose_sm90
./build/transpose_sm90 --variant all --M 4096 --N 4096

# 2. Reconcile H100 NCU DRAM & shared-memory bank-conflict counters against Lean bounds
python3 -c 'import json; print(json.dumps({"kernel":"transpose","M":4096,"N":4096,"elem_bytes":4}))' > /tmp/trans_spec.json
python3 scripts/ncu_reconcile.py --spec /tmp/trans_spec.json -- \
  ./build/transpose_sm90 --variant smem_swizzle --M 4096 --N 4096 --iters 1 --warmup 0

# 3. Benchmark Triton Tiled GEMM and FlashAttention on H100
python3 kernels/tiled_gemm_triton.py --M 2048 --N 2048 --K 2048 --variant all
python3 kernels/flash_attn_triton.py --N 4096 --d 128 --variant all
```
