.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text
.globl mi300x_div96_bad
mi300x_div96_bad:
    v_mul_hi_u32 v1, v0, 2863311530
    v_lshrrev_b32 v1, 6, v1
    s_endpgm

.amdhsa_kernel mi300x_div96_bad
    .amdhsa_next_free_vgpr 8
    .amdhsa_next_free_sgpr 8
.end_amdhsa_kernel
