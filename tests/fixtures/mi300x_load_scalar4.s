.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text
.globl mi300x_load_scalar4
mi300x_load_scalar4:
    global_load_dword v0, v[4:5], off
    global_load_dword v1, v[6:7], off
    global_load_dword v2, v[8:9], off
    global_load_dword v3, v[10:11], off
    s_waitcnt vmcnt(0)
    s_endpgm

.amdhsa_kernel mi300x_load_scalar4
    .amdhsa_next_free_vgpr 16
    .amdhsa_next_free_sgpr 16
.end_amdhsa_kernel
