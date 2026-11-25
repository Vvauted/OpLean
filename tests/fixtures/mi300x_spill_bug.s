.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text
.globl mi300x_spill_bug
mi300x_spill_bug:
    v_mov_b32 v0, 7
    scratch_store_dword v15, v0
    s_waitcnt vmcnt(0)
    s_endpgm

.amdhsa_kernel mi300x_spill_bug
    .amdhsa_group_segment_fixed_size 4096
    .amdhsa_private_segment_fixed_size 16
    .amdhsa_accum_offset 64
    .amdhsa_next_free_vgpr 96
    .amdhsa_next_free_sgpr 32
.end_amdhsa_kernel
