.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text
.globl mi300x_waitcnt_bug
mi300x_waitcnt_bug:
    global_load_dwordx4 v[0:3], v[10:11], off
    global_load_dwordx4 v[4:7], v[12:13], off
    ; BUG: vmcnt(2) keeps BOTH tile 0 (v[0:3]) and tile 1 in flight -> RAW hazard at v_mfma!
    s_waitcnt vmcnt(2)
    v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[2:3], a[0:3]
    s_waitcnt vmcnt(0)
    s_endpgm

.amdhsa_kernel mi300x_waitcnt_bug
    .amdhsa_group_segment_fixed_size 16384
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_accum_offset 64
    .amdhsa_next_free_vgpr 96
    .amdhsa_next_free_sgpr 32
.end_amdhsa_kernel
