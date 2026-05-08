#!/usr/bin/env python
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--outroot", required=True, help="Seed directory, e.g. .../tiny_fixedT0_3seed/seed0")
args = ap.parse_args()

outroot = Path(args.outroot)

# Keep this in sync with run_tiny_fixedT0_3seed_noanchor.sh.
# The full variant directory was renamed to full_fixedT0_noanchor_noleak;
# older summarizer versions still expected full_fixedT0_noanchor.
paths = {
    "full": outroot / "full_fixedT0_noanchor_noleak" / "summary.json",
    "noalign": outroot / "noalign_fixedT0_noanchor_15" / "summary.json",
    "rescue": outroot / "rescue_fixedT0_noanchor_from_noalign_15" / "summary.json",
}

rows = []
missing = []
for name, p in paths.items():
    if not p.exists():
        missing.append(str(p))
        continue
    s = json.load(open(p))
    I0 = float(s["teacher_I_selected"])
    align = float(s["final_align_raw"])
    tau = float(s["config"].get("safe_tau", 0.1))
    rows.append({
        "variant": name,
        "I0": I0,
        "align": align,
        "fixed_T0_Gtau": I0 - align - tau,
        "student_mi": float(s["final_student_mi_raw"]),
        "dynamic_Icur": float(s["teacher_I_current"]),
        "dynamic_saved_Gtau": float(s["final_margin_tau_raw"]),
        "psnr": float(s["final_psnr"]),
        "probe": float(s["linear_probe"]),
        "lambda_anchor": s["config"].get("lambda_anchor"),
        "fixed_teacher_target": s["config"].get("fixed_teacher_target"),
    })

if missing:
    print("[summarize_fixedT0_seed] missing files:")
    for p in missing:
        print("  -", p)
    raise FileNotFoundError("Missing Tiny fixed-T0 summary files; see paths above.")

out = outroot / "fixedT0_seed_summary.json"
json.dump(rows, open(out, "w"), indent=2)
print(json.dumps(rows, indent=2))
print(f"[saved] {out}")
