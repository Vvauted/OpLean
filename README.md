# OpLean

OpLean is a compiler from tile programs to AMD GPU machine code, written in Lean 4, together with proofs that the generated binaries are correct.

The proofs are about the emitted bytes and a machine model close to the hardware: waves run independently and synchronise only at `s_barrier`, memory instructions complete asynchronously and are ordered by `s_waitcnt`, and registers start with unspecified contents. All theorems depend only on Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`); there is no `sorry`, no `native_decide` and no external solver. [`OpLean/AxiomsCheck.lean`](OpLean/AxiomsCheck.lean) lists every audited theorem (about 1,500).

The main target is RDNA3 (gfx1100); generated kernels are tested on a Radeon RX 7900 XT. CDNA3 (gfx942) is partially supported.

## How the proofs fit together

```
tensor program        operator specs, schedules, host plans          OpLean/Tensor
      |
typed tile program    shared buffers, fragments, copy, gemm,         OpLean/Tile
      |               map, reduce, loops
core IR (HStmt)       reference interpreter HStmt.run                OpLean/Compiler/IR
      |
machine code          ELF .co, asynchronous machine model            OpLean/Lang, OpLean/AMDGPU
      |
launch grid           all workgroups, any interleaving               OpLean/Grid
      |
real numbers          rounding error bounds                          OpLean/Numerics
```

Some of the theorems at each level:

- `Prog.compile_sound`: if a well-typed tile program compiles, every complete run of the emitted binary writes exactly what the tile semantics says, and nothing else. The statement is per workgroup, and so far the compiler handles only the GEMM fragment of the tile language.
- `HKernel.compile_sound_mix`: compiler correctness for core-IR programs, including programs that mix matrix (WMMA) code, scalar code and cross-wave reductions through LDS.
- `oplean_gfx1100_emitted_inflight_sound_and_nonvacuous`: all 58 kernels in the gfx1100 catalogue are correct on the emitted binary, and for each one a complete run is shown to exist.
- `*_grid_sound`: the whole grid computes the expected result, e.g. `C = epi(A·B)` for the GEMM kernels, under any interleaving of workgroups.
- `*_tensor_sound`, `chain_sound`: tensor-level statements, including a five-kernel pipeline (GEMM, RMSNorm, bias + ReLU, axpy, softmax).
- `*_endToEnd`: the output of the binary is within a stated ε of the real-number specification.

## Assumptions

What has to be trusted is the machine model: the instruction semantics, the model of in-flight memory operations, and a few named assumptions about the hardware that are passed as hypotheses, never as axioms:

- `v_rcp_f32`, `v_exp_f32` and the WMMA dot product are left abstract (`[HwFp]`); error bounds assume documented accuracy (`RcpAcc`, `Exp2Acc`, `WmmaDotAcc`);
- for integer inputs, WMMA is exact (`WmmaIntExact`);
- host buffers do not overlap (`WindowsSeparated`).

Opcodes and encodings have been checked against AMD's machine-readable ISA description, and instruction semantics against the pseudo-code in the RDNA3 ISA guide. The kernel suite passes bit-exactly on the RX 7900 XT. Litmus tests for the memory-model assumptions are written but not yet fully evaluated.

## Problems found

Working through the proofs turned up a number of issues:

- more than twenty mistakes in our own machine model (for example missing SCC updates, wrong sign extension in `s_movk_i32`, and a scoreboard rule that waited on the wrong counter for `buffer_store`); fixing them did not change any emitted code;
- one kernel that read an uninitialised register; its earlier proof only went through because the model initialised registers to zero;
- missing wait states after MFMA and `v_exp_f32` in two gfx942 kernels;
- errors in the pseudo-code of the RDNA3 ISA guide, and a disagreement between the guide and LLVM on whether gfx11 needs a wait after transcendental instructions.

## Performance

On the shapes we measured, the verified 128×128 bf16 GEMM reaches 0.93 to 1.15 times the throughput of hipBLASLt on the RX 7900 XT.

## Status

Done: correctness of the 58 catalogue kernels on the emitted binaries, grid-level and tensor-level theorems, rounding error bounds, compositional core-IR compiler theorem, and the typed tile language with end-to-end correctness for GEMM.

In progress: compiling the rest of the tile language (RMSNorm, softmax, FlashAttention-2), proving that every well-typed program compiles, deriving race freedom from the type system, and bounding the cost of the generated code.

Planned: arbitrary shapes and more data types, a TileLang front end, and a `torch.compile` backend.

## Building

You need [elan](https://github.com/leanprover/elan); the Lean version is pinned in `lean-toolchain`.

```bash
lake exe cache get                       # optional, prebuilt Mathlib
lake build
lake env lean OpLean/AxiomsCheck.lean    # print the axioms of every audited theorem
```

The largest certificate modules need about 12 GB of memory.

Examples with the command-line tool:

```bash
.lake/build/bin/oplean emit-high-co --list
.lake/build/bin/oplean emit-high-co double_buf_wmma_gemm_rdna3 --out /tmp/wmma_gemm.co
.lake/build/bin/oplean emit-co --all --out /tmp/verified_co --manifest /tmp/verified_co/manifest.json
.lake/build/bin/oplean audit-amdgpu tests/corpus/aiter_gfx942/all_reduce.co --check-relax --certify-binary
.lake/build/bin/oplean audit-triton path/to/kernel.py
.lake/build/bin/oplean audit-universal path/to/kernel.ptx --hw-spec specs/hardware/nvidia_sm90a.json
```

The Triton and PTX auditors are static checkers; their model of NVIDIA's asynchronous instructions has not been proved against an operational semantics.

## Reports

- [`reports/strong_ir_automated_proof_gap.md`](reports/strong_ir_automated_proof_gap.md): high-level IR and automated lowering
- [`reports/nvidia_triton_open_source_bugs.md`](reports/nvidia_triton_open_source_bugs.md): Triton and PTX audits of vLLM, SGLang, FlagGems, FlashInfer and Liger-Kernel
- [`reports/hopper_sm90_open_source_audit.md`](reports/hopper_sm90_open_source_audit.md): Hopper WGMMA/TMA audits
- [`reports/mi300x_aiter_full_scan.md`](reports/mi300x_aiter_full_scan.md): scan of the ROCm/aiter code objects

## Layout

```text
OpLean/
  Tensor/     tensors, layouts, operator specs, schedules, host plans
  Tile/       typed tile language; Triton/MLIR semantics
  Compiler/   source ASTs, core-IR semantics, compiler theorems
  High/       StrongIR (HStmt), lowering, refinement, kernel catalogue
  Lang/       machine semantics, asynchronous and in-flight models
  Grid/       grid semantics and grid-level theorems
  Numerics/   floating-point rounding and error bounds
  AMDGPU/     ISA tables, encoder, decoder, ELF certificates, hazards
  ...         Hardware, Sync, Layout, Kernels, Opt, Core, Machine, Examples
OpLeanTool/   command-line tool, ELF emitter, tests
hip_runner/   HIP host program for running emitted .co files
specs/        hardware specs and ISA tables
reports/      audit reports
```

## License

Apache 2.0, see [`LICENSE`](LICENSE).
