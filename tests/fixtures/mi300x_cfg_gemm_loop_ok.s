; RoofLean v0.4 fixture: cyclic double-buffered CDNA3 GEMM loop (CfgSafe)
.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text
.globl mi300x_cfg_gemm_loop_ok
.p2align 8
.amdhsa_kernel mi300x_cfg_gemm_loop_ok
.amdhsa_next_free_vgpr 32
.amdhsa_accum_offset 16
.amdhsa_next_free_sgpr 16
.amdhsa_group_segment_fixed_size 32768
.amdhsa_private_segment_fixed_size 0
mi300x_cfg_gemm_loop_ok:
    s_mov_b32 s4, 8
    global_load_dwordx4 v[0:3], v[8:9], off
.Lloop:
    global_load_dwordx4 v[4:7], v[8:9], off
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[2:3], a[0:3]
    global_load_dwordx4 v[0:3], v[8:9], off
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16_bf16 a[0:3], v[4:5], v[6:7], a[0:3]
    s_addk_i32 s4, -1
    s_cmp_gt_i32 s4, 0
    s_cbranch_scc1 .Lloop
.Lepilogue:
    s_waitcnt vmcnt(0)
    v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[2:3], a[0:3]
    s_endpgm
