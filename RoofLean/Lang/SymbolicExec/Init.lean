/-
Copyright (c) 2026 RoofLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

module

public meta import Lean.Meta.Tactic.Simp.Attr
public meta import Lean.Meta.Tactic.Simp.RegisterCommand

/-!
# `@[roof_simps]` Simp Attribute Registration (`RoofLean.Lang.SymbolicExec.Init`)

Declared in a standalone module so downstream files (`SymbolicExec.Core`, `SymbolicExec.Frame`,
`SymbolicExec.BitVec`) can tag lemmas and downward `simproc`s with `@[roof_simps]` while the
attribute extension is pre-indexed once at load time.
-/

public meta section

/-- The `roof_simps` simp set normalizes canonical register, memory, and address expressions across
symbolic execution (`roof_exec` / `roof_bv_exec`) and invariant frame transport (`roof_frame`). -/
register_simp_attr roof_simps

end
