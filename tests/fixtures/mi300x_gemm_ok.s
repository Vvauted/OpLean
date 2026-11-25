.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text
.globl mi300x_gemm_ok
.p2align 8
.type mi300x_gemm_ok,@function
mi300x_gemm_ok:
    ; Prefetch tile 0 into v[0:3]
    global_load_dwordx4 v[0:3], v[10:11], off
    ; Advance pointer and issue overlapped prefetch for tile 1 into v[4:7]
    v_add_u32 v12, v12, v13
    global_load_dwordx4 v[4:7], v[12:13], off
    ; Wait until only tile 1 remains in flight (vmcnt(1)), consuming tile 0 safely
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[2:3], a[0:3]
    ; Drain tile 1 and compute second MFMA block
    s_waitcnt vmcnt(0)
    v_mfma_f32_16x16x16_bf16 a[0:3], v[4:5], v[6:7], a[0:3]
    ; Swizzled LDS staging write + proper lgkmcnt drain before barrier
    ds_write_b128 v14, v[8:11]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_endpgm

.amdhsa_kernel mi300x_gemm_ok
    .amdhsa_group_segment_fixed_size 16384
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_accum_offset 64
    .amdhsa_next_free_vgpr 96
    .amdhsa_next_free_sgpr 32
.end_amdhsa_kernel
