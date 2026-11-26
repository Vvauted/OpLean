; RoofLean v0.4 fixture: unswizzled 128B per-lane LDS stride triggering 8-way bank conflict on ds_read_b128
.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text
.globl mi300x_lds_conflict_bug
.p2align 8
.amdhsa_kernel mi300x_lds_conflict_bug
.amdhsa_next_free_vgpr 16
.amdhsa_next_free_sgpr 12
.amdhsa_group_segment_fixed_size 16384
.amdhsa_private_segment_fixed_size 0
mi300x_lds_conflict_bug:
    v_lshlrev_b32 v2, 7, v0
    ds_read_b128 v[4:7], v2 offset:0
    s_waitcnt lgkmcnt(0)
    s_endpgm
