.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text
.globl mi300x_load_vec128
mi300x_load_vec128:
    global_load_dwordx4 v[0:3], v[4:5], off
    s_waitcnt vmcnt(0)
    s_endpgm

.amdhsa_kernel mi300x_load_vec128
    .amdhsa_next_free_vgpr 16
    .amdhsa_next_free_sgpr 16
.end_amdhsa_kernel
