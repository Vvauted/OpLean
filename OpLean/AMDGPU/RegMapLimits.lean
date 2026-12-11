/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

/-!
# Slot counts of the fixed register map (`OpLean.AMDGPU.RegMapLimits`)

The lowering assigns registers by a fixed map (`physTileReg`, `physLoopIterSgpr`, `physPtrSaddr`,
`emitAbiLoadPrologue`, `physCondSgpr`; `tileRegBase` in the refinement proofs):

* vector tile register `r` ↦ `v[tileVecBase + 4·(r % tileVecSlots)]`,
* accumulator tile register `r` ↦ `v[tileAccBase + 8·(r % tileAccSlots)]` on gfx1100,
* buffer pointer `t` ↦ `s[4 + 2·(t % ptrSlots)]`, `u32` parameter `j` ↦ `s[20 + j % u32ParamSlots]`,
* loop iterator `it` ↦ `s[40 + 2·(it % loopSlots)]` (limit in the next SGPR),
* condition `c` beyond the parameters ↦ `s[84 + c % condSlots]`.

These counts are **implementation limits, not hardware limits**; every one of them is to be removed
by the allocation certificate (audit `LIMITS.md` §0.1/§0.2, items R1/S1). They are named here so
that they are visible and greppable. Each is a term macro that elaborates to its literal, so the
existing `omega` / `decide` proofs over the map are unaffected (a `def` would be an opaque atom
for `omega`).
-/

@[expose] public section

namespace OpLean.AMDGPU

/-- Vector tile-register slots of the fixed VGPR map (`v[8 + 4·(r % 40)]`).
Implementation limit, to be removed by the allocation certificate. -/
macro "tileVecSlots" : term => `((40 : Nat))

/-- Accumulator tile-register slots of the fixed gfx1100 VGPR map (`v[16 + 8·(r % 28)]`).
Implementation limit, to be removed by the allocation certificate. -/
macro "tileAccSlots" : term => `((28 : Nat))

/-- First VGPR of the vector tile-register map (`v0 … v7` are scratch).
Implementation limit, to be removed by the allocation certificate. -/
macro "tileVecBase" : term => `((8 : Nat))

/-- First VGPR of the gfx1100 accumulator tile-register map.
Implementation limit, to be removed by the allocation certificate. -/
macro "tileAccBase" : term => `((16 : Nat))

/-- VGPR watermark of the fixed map: end of the last accumulator slot,
`tileAccBase + 8·tileAccSlots = 240`. Implementation limit, to be removed by the allocation
certificate. -/
macro "tileVgprWatermark" : term => `((240 : Nat))

/-- VGPRs the typing budget reserves besides fragments and operands (`v0 … v15` plus map slack).
Implementation limit, to be removed by the allocation certificate. -/
macro "tileReservedVgprs" : term => `((32 : Nat))

/-- Addressable WMMA operand slots (`opRows + opCols`): the operand vector ids `2 + 2·k` stay below
`tileVecSlots`. Implementation limit, to be removed by the allocation certificate. -/
macro "tileOperandSlots" : term => `((18 : Nat))

/-- Buffer-pointer SGPR pairs of the fixed SGPR map (`s[4 + 2·(t % 8)]`).
Implementation limit, to be removed by the allocation certificate. -/
macro "ptrSlots" : term => `((8 : Nat))

/-- `u32` parameter SGPRs of the fixed SGPR map (`s[20 + j % 16]`).
Implementation limit, to be removed by the allocation certificate. -/
macro "u32ParamSlots" : term => `((16 : Nat))

/-- Loop counter / limit SGPR pairs of the fixed SGPR map (`s[40 + 2·(it % 18)]`).
Implementation limit, to be removed by the allocation certificate. -/
macro "loopSlots" : term => `((18 : Nat))

/-- Fallback condition SGPRs of the fixed SGPR map (`s[84 + c % 16]`).
Implementation limit, to be removed by the allocation certificate. -/
macro "condSlots" : term => `((16 : Nat))

theorem tileVgprWatermark_eq : tileVgprWatermark = tileAccBase + 8 * tileAccSlots := rfl

end OpLean.AMDGPU
