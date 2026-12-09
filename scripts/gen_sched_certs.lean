import OpLeanTool.SchedCertGen

/-!
Generates `OpLean/High/SchedCerts/Sc_<tag>.lean` (one certificate module per Track C schedule
candidate, `~/frontier/trackC/lean/Variants2.lean`) and `OpLean/High/SchedCertsAll.lean`.
Run from the repository root:
  `lake env lean --run scripts/gen_sched_certs.lean [tag ...]`
(no tags: all 49 candidates).
-/

open OpLean.High OpLeanTool.SchedCertGen

def posPairs : List (Nat × Nat) :=
  let ps := [4, 6, 9, 10, 12, 14]
  ps.flatMap (fun a => (ps.filter (fun b => a ≤ b)).map (fun b => (a, b)))

/-- (tag, kernel expression, family, kernel), in Variants2 order. -/
def cands : List (String × String × Fam × HKernel) :=
  [ ("d_ref", "SchedCands.mk2Deep \"multi_wave_wmma_gemm128_fast_rdna3\" 0 10 10", .fast,
      SchedCands.mk2Deep "multi_wave_wmma_gemm128_fast_rdna3" 0 10 10) ] ++
  ([0, 4].flatMap fun g => posPairs.map fun (a, b) =>
      let t := s!"c_g{g}_s{a}_{b}"
      let nm := "tc_" ++ t.drop 2
      (t, s!"SchedCands.mk1Deep \"{nm}\" {g} {a} {b}", Fam.oneDeep, SchedCands.mk1Deep nm g a b)) ++
  ([4, 6, 9, 10, 12, 14].map fun p =>
      let t := s!"d_g0_s{p}_{p}"
      (t, s!"SchedCands.mk2Deep \"tc_{t}\" 0 {p} {p}", Fam.fast, SchedCands.mk2Deep ("tc_" ++ t) 0 p p))

def main (args : List String) : IO UInt32 := do
  IO.FS.createDirAll "OpLean/High/SchedCerts"
  let sel := if args.isEmpty then cands else cands.filter (fun c => args.contains c.1)
  let mut mods : List String := []
  let mut bad := 0
  for (tag, expr, fam, hk) in sel do
    let id := "sc_" ++ identOf tag
    let m := modOf tag
    let t0 ← IO.monoMsNow
    match certModule s!"OpLean.High.SchedCerts.{m}" id expr fam hk with
    | .ok txt =>
        IO.FS.writeFile s!"OpLean/High/SchedCerts/{m}.lean" txt
        mods := mods ++ [m]
        IO.println s!"ok {tag} {(← IO.monoMsNow) - t0} ms"
    | .error e =>
        bad := bad + 1
        IO.println s!"FAIL {e}"
  if args.isEmpty then
    let all := "module\n\n" ++ String.join (mods.map fun m => s!"public import OpLean.High.SchedCerts.{m}\n") ++
      "\n/-! All Track C schedule-candidate certificates (`scripts/gen_sched_certs.lean`). -/\n"
    IO.FS.writeFile "OpLean/High/SchedCertsAll.lean" all
    let ax := "import OpLean.High.SchedCertsAll\n\n/-! Axiom audit of the 49 schedule-candidate theorems. -/\n\n" ++
      String.join (sel.map fun c => s!"#print axioms OpLean.High.SchedCerts.sc_{identOf c.1}_inflight_refines_hbm_bv\n")
    IO.FS.writeFile "scripts/SchedCertsAxioms.lean" ax
  return (if bad == 0 then 0 else 1)
