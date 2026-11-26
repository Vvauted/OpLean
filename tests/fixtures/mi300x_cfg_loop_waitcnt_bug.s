; RoofLean v0.4 fixture: loop-carried back-edge RAW hazard (iteration 0 safe, back-edge unsafe)
.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text
.globl mi300x_cfg_loop_waitcnt_bug
.p2align 8
.amdhsa_kernel mi300x_cfg_loop_waitcnt_bug
.amdhsa_next_free_vgpr 24
.amdhsa_accum_offset 12
.amdhsa_next_free_sgpr 16
.amdhsa_group_segment_fixed_size 16384
.amdhsa_private_segment_fixed_size 0
mi300x_cfg_loop_waitcnt_bug:
    s_mov_b32 s4, 4
    s_waitcnt vmcnt(0) lgkmcnt(0)
.Lloop_bug:
    v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[2:3], a[0:3]
    global_load_dwordx4 v[0:3], v[8:9], off
    s_addk_i32 s4, -1
    s_cmp_gt_i32 s4, 0
    s_cbranch_scc1 .Lloop_bug
    s_waitcnt vmcnt(0)
    s_endpgm
