#!/usr/bin/env python
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

ap = argparse.ArgumentParser()
ap.add_argument("outroot", help="Tiny fixed-T0 run root, e.g. .../tiny_fixedT0_3seed")
args = ap.parse_args()

outroot = Path(args.outroot)
if not outroot.exists():
    raise FileNotFoundError(f"outroot not found: {outroot}")

def make_seed_summary(seed_dir: Path):
    summary_path = seed_dir / "fixedT0_seed_summary.json"
    if summary_path.exists():
        return json.load(open(summary_path))

    variants = {
        "full": seed_dir / "full_fixedT0_noanchor_noleak" / "summary.json",
        "noalign": seed_dir / "noalign_fixedT0_noanchor_15" / "summary.json",
        "rescue": seed_dir / "rescue_fixedT0_noanchor_from_noalign_15" / "summary.json",
    }
    rows = []
    for name, p in variants.items():
        if not p.exists():
            print("[collect_fixedT0] missing", p)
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
    if rows:
        json.dump(rows, open(summary_path, "w"), indent=2)
    return rows

all_rows = []
for seed_dir in sorted(outroot.glob("seed*")):
    if not seed_dir.is_dir():
        continue
    rows = make_seed_summary(seed_dir)
    for row in rows:
        r = dict(row)
        r["seed"] = seed_dir.name
        all_rows.append(r)

if not all_rows:
    raise RuntimeError(f"No Tiny fixed-T0 rows found under {outroot}")

json.dump(all_rows, open(outroot / "fixedT0_3seed_all_rows.json", "w"), indent=2)

variants = ["full", "noalign", "rescue"]
metrics = ["align", "fixed_T0_Gtau", "student_mi", "psnr", "probe"]

summary = {}
for v in variants:
    rows = [r for r in all_rows if r["variant"] == v]
    if not rows:
        continue
    summary[v] = {}
    for m in metrics:
        vals = [float(r[m]) for r in rows if m in r and r[m] is not None]
        if not vals:
            continue
        summary[v][m + "_mean"] = mean(vals)
        summary[v][m + "_std"] = stdev(vals) if len(vals) > 1 else 0.0
        summary[v][m + "_n"] = len(vals)

json.dump(summary, open(outroot / "fixedT0_3seed_summary_stats.json", "w"), indent=2)

# Also write a compact CSV without pandas dependency.
csv_path = outroot / "fixedT0_3seed_all_rows.csv"
keys = ["seed", "variant", "I0", "align", "fixed_T0_Gtau", "student_mi", "dynamic_Icur", "dynamic_saved_Gtau", "psnr", "probe", "lambda_anchor", "fixed_teacher_target"]
with open(csv_path, "w") as f:
    f.write(",".join(keys) + "\n")
    for r in all_rows:
        f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")

print("[saved]", outroot / "fixedT0_3seed_all_rows.json")
print("[saved]", outroot / "fixedT0_3seed_summary_stats.json")
print("[saved]", csv_path)
print(json.dumps(summary, indent=2))
