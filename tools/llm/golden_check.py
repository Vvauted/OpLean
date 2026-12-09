"""V0: Python interpreter of the exported ASTs vs Lean evaluation of LStmt.den (golden/*.json)."""
import json, os, sys, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lanesem
G = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "golden")
tot = bad = 0
for f in sorted(glob.glob(os.path.join(G, "*.json"))):
    g = json.load(open(f))
    mem = np.fromfile(f[:-5] + ".mem", dtype=np.uint32)
    wgs = sorted({(o[0], o[1]) for o in g["out"]})
    arena = mem.copy()
    lanesem.run(g["name"], arena, g["ptrs"], g["u32"], (0, 0), wgs=wgs)
    n = sum(1 for o in g["out"] if int(arena[o[2]]) != o[3])
    tot += len(g["out"]); bad += n
    print(f"{g[name]}: {len(g[out])} words, {n} mismatches")
print(f"V0 total {tot} words, {bad} mismatches")
