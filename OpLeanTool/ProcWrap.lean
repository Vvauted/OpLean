/-
Copyright (c) 2026 OpLean contributors. All rights reserved.
Released under Apache 2.0 license.
-/

/-!
# Memory-capped child processes (`OpLeanTool.ProcWrap`)

Lean elaboration of certificate files and the proof-gated emitter can each take several GB of
memory. On machines where several such processes may run at once, an unwrapped
`IO.Process.output` can exhaust host memory. Every heavy child process spawned by the CLI and by
the test driver (`oplean_test`) therefore goes through `wrapSpawnArgs`, which prefixes the command
with a wrapper:

* `OPLEAN_PROC_WRAPPER` set to a non-empty value other than `none`: the value, split on spaces,
  is used as the wrapper prefix (for example `"systemd-run --user --scope -q -p MemoryMax=5G"`
  or `"/home/me/bin/leanrun light"`);
* `OPLEAN_PROC_WRAPPER=none`: no wrapper (the child runs directly);
* unset: `$HOME/bin/leanrun light` if that file exists (the shared-slot, 5 GB-capped runner used
  in the development environment), otherwise no wrapper.

The wrapper runs the child with the same working directory and environment (`systemd-run
--scope` and `leanrun` both inherit the caller's environment), so `LEAN_PATH` settings pass
through unchanged.
-/

namespace OpLeanTool

/-- Wrapper prefix (command words) for heavy child processes, see the module docstring. -/
def procWrapperPrefix : IO (List String) := do
  match ← IO.getEnv "OPLEAN_PROC_WRAPPER" with
  | some v =>
      let ws := (v.splitOn " ").filter (fun w => !w.isEmpty)
      if ws.isEmpty || ws == ["none"] then return [] else return ws
  | none =>
      match ← IO.getEnv "HOME" with
      | some home =>
          let lr := System.FilePath.mk home / "bin" / "leanrun"
          if ← lr.pathExists then return [lr.toString, "light"] else return []
      | none => return []

/-- Prefix the command of `a` with the memory wrapper (`procWrapperPrefix`). -/
def wrapSpawnArgs (a : IO.Process.SpawnArgs) : IO IO.Process.SpawnArgs := do
  match ← procWrapperPrefix with
  | [] => return a
  | w :: ws => return { a with cmd := w, args := (ws.toArray.push a.cmd) ++ a.args }

/-- `IO.Process.output` through the memory wrapper. -/
def wrappedOutput (a : IO.Process.SpawnArgs) : IO IO.Process.Output := do
  IO.Process.output (← wrapSpawnArgs a)

end OpLeanTool
